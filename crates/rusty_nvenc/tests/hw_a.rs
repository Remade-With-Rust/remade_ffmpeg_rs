//! Rate control on a real GPU: constant quality, QP limits, lookahead and two
//! passes. As `hardware.rs`, every test is `#[ignore]`d for CI:
//!
//! ```sh
//! cargo test -p rusty_nvenc --test hw_a -- --ignored --test-threads 1 --nocapture
//! ```
//!
//! That the options do what FFmpeg's do, byte for byte, is checked by
//! `tools/nvenc/gate_rate.sh`.

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use rusty_nvenc::{
    Bitrate, Codec, Config, Encoder, Error, Frame, Lookahead, MultiPass, Packet, PictureType,
    Preset, RateControl, TargetQuality, WatchedEncoder,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const CODECS: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];

/// Moving texture with noise; from frame `cut` on a different scene.
fn clip(frames: usize, cut: usize) -> Vec<Vec<u8>> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut seed = 0x1234_5678u32;
    (0..frames)
        .map(|t| {
            let mut f = vec![128u8; w * h * 3 / 2];
            for y in 0..h {
                for x in 0..w {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let v = if t < cut {
                        (x + 2 * t) / 2 + y / 3
                    } else {
                        255 - (x / 8 + 3 * t) % 16 * 12 - y / 16
                    };
                    f[y * w + x] = (v as u8).wrapping_add((seed >> 28) as u8).clamp(16, 235);
                }
            }
            f
        })
        .collect()
}

fn config(codec: Codec) -> Config {
    let mut c = match codec {
        Codec::H264 => Config::h264(WIDTH, HEIGHT),
        Codec::Hevc => Config::hevc(WIDTH, HEIGHT),
        _ => Config::av1(WIDTH, HEIGHT),
    };
    c.preset = Preset::P1;
    c.b_frames = Some(0);
    c.gop_length = Some(Config::INFINITE_GOP);
    c
}

fn vbr(average: u32) -> RateControl {
    RateControl::vbr(average, average * 2)
}

/// Encodes `clip`, changing the rate control before the frames named, and
/// says how many frames had gone in when the first packet came out.
fn run(
    c: &Config,
    clip: &[Vec<u8>],
    changes: &[(usize, RateControl)],
) -> Result<(Vec<Packet>, usize), Error> {
    let mut encoder = Encoder::new(c)?;
    let (mut packets, mut first) = (Vec::new(), clip.len());
    for (i, data) in clip.iter().enumerate() {
        for (_, rc) in changes.iter().filter(|(at, _)| *at == i) {
            encoder.reconfigure(*rc)?;
        }
        if let Some(p) = encoder.encode(&Frame::from_nv12(data, WIDTH, HEIGHT, i as u64)?)? {
            first = first.min(i + 1);
            packets.push(p);
        }
    }
    encoder.finish()?;
    while let Some(p) = encoder.receive_packet()? {
        packets.push(p);
    }
    let mut seen: Vec<u32> = packets.iter().map(|p| p.frame_index).collect();
    seen.sort_unstable();
    assert!(
        seen.into_iter().eq(0..clip.len() as u32),
        "every frame once"
    );
    Ok((packets, first))
}

fn encode(c: &Config, clip: &[Vec<u8>]) -> Vec<Packet> {
    run(c, clip, &[]).expect("encodes").0
}

fn stream(packets: &[Packet]) -> Vec<u8> {
    packets.iter().flat_map(|p| p.data.clone()).collect()
}

fn size(packets: &[Packet]) -> usize {
    packets.iter().map(|p| p.data.len()).sum()
}

/// Our own decoders read every picture (AV1 is decoded by the gates).
fn assert_decodes(codec: Codec, packets: &[Packet]) {
    let data = stream(packets);
    let decoded = match codec {
        Codec::H264 => rusty_h264::Decoder::new()
            .decode_stream(&data)
            .expect("rusty_h264 decodes")
            .len(),
        Codec::Hevc => {
            let mut d = rusty_h265::Decoder::new();
            d.push_annexb(&data, None).expect("rusty_h265 decodes");
            d.flush();
            std::iter::from_fn(|| d.next_frame().ok()).count()
        }
        _ => return,
    };
    assert_eq!(decoded, packets.len());
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn constant_quality_follows_the_target_and_the_ceiling() {
    let clip = clip(40, 20);
    for codec in CODECS {
        let mut c = config(codec);
        let mut at = |q: TargetQuality, aq: bool| {
            c.rate_control = RateControl::ConstantQuality(q);
            c.spatial_aq = aq.then_some(8);
            let packets = encode(&c, &clip);
            assert_decodes(codec, &packets);
            packets
        };
        let sizes: Vec<usize> = [18, 26, 34]
            .map(|q| size(&at(TargetQuality::new(q), false)))
            .into();
        let half = size(&at(TargetQuality::from_256ths(26 * 256 + 128), false));
        let (kbps, limit) = (|bytes: usize| bytes * 8 * 30 / 40 / 1000, 1_000_000);
        let mut capped = TargetQuality::new(18);
        capped.max_bitrate = Some(limit);
        let mut strict = capped;
        strict.vbv_buffer_size = Some(limit / 2);
        let capped = size(&at(capped, false));
        let strict = size(&at(strict, false));
        assert!(strict < capped, "a small buffer: {strict}, {capped}");
        let aq = at(TargetQuality::new(26), true);
        println!(
            "{codec}: target 18/26/34 {sizes:?} bytes, 26.5 {half}, 18 under 1 Mbit/s {capped} \
             ({} instead of {} kbit/s), 26 with AQ {}",
            kbps(capped),
            kbps(sizes[0]),
            size(&aq)
        );
        assert!(sizes[0] > sizes[1] && sizes[1] > sizes[2]);
        assert!(half < sizes[1] && half > sizes[2], "the fraction counts");
        assert!(kbps(sizes[0]) > 2000, "the ceiling has something to do");
        // Over so short a clip the buffer lets it run above the ceiling.
        assert!(kbps(capped) < 1600, "the ceiling holds");
        assert_ne!(size(&aq), sizes[1], "AQ is on");
    }
    // The largest targets are taken, too.
    for (codec, q) in [(Codec::H264, 51), (Codec::Hevc, 51), (Codec::Av1, 63)] {
        let mut c = config(codec);
        c.rate_control = RateControl::constant_quality(q);
        assert!(size(&encode(&c, &clip)) > 0);
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn qp_limits_bound_every_picture() {
    let clip = clip(30, 15);
    for codec in CODECS {
        let (low, high) = if codec == Codec::Av1 {
            (120, 90)
        } else {
            (30, 22)
        };
        let mut c = config(codec);
        let mut qps = |bitrate: u32, set: &dyn Fn(&mut Bitrate)| {
            let mut b = Bitrate::new(bitrate);
            b.vbv_buffer_size = Some(bitrate);
            set(&mut b);
            c.rate_control = RateControl::Cbr(b);
            let packets = encode(&c, &clip);
            assert_decodes(codec, &packets);
            let qp = packets.iter().map(|p| p.average_qp);
            (qp.clone().min().unwrap(), qp.max().unwrap(), size(&packets))
        };
        // Bits to spare: without a floor the QP goes under it.
        let free = qps(20_000_000, &|_| {});
        let floor = qps(20_000_000, &|b| b.min_qp = Some((low, low, low)));
        // Far too few bits: without a cap the QP goes over it.
        let poor = qps(300_000, &|_| {});
        let cap = qps(300_000, &|b| b.max_qp = Some((high, high, high)));
        println!("{codec}: (min, max, bytes) free {free:?}, min_qp {low} {floor:?}; poor {poor:?}, max_qp {high} {cap:?}");
        assert!(free.0 < u32::from(low) && floor.0 >= u32::from(low));
        assert!(floor.2 < free.2);
        assert!(poor.1 > u32::from(high) && cap.1 <= u32::from(high));
        assert!(cap.2 > poor.2);
        // On a running encoder a limit can be moved and taken away.
        let mut b = Bitrate::new(20_000_000);
        b.vbv_buffer_size = Some(b.average);
        let unsaid = RateControl::Cbr(b);
        b.min_qp = Some((0, 0, 0));
        let free = RateControl::Cbr(b);
        b.min_qp = Some((low, low, low));
        c.rate_control = RateControl::Cbr(b);
        let half = low / 2;
        b.min_qp = Some((half, half, half));
        let halved = RateControl::Cbr(b);
        let mut b = Bitrate::new(300_000);
        b.vbv_buffer_size = Some(b.average);
        let top = c.max_qp();
        b.max_qp = Some((top, top, top));
        let poor = RateControl::Cbr(b);
        b.max_qp = Some((high, high, high));
        let lowest = |c: &Config, after| -> (u32, u32) {
            let packets = run(c, &clip, &[(15, after)]).expect("encodes").0;
            let qp = |p: &[Packet]| p.iter().map(|p| p.average_qp).min().unwrap();
            let (with, without) = packets.split_at(15);
            (qp(with), qp(without))
        };
        let moved = lowest(&c, halved);
        let gone = lowest(&c, free);
        let kept = lowest(&c, unsaid);
        assert!(kept.1 >= u32::from(low), "None keeps it: {kept:?}");
        c.rate_control = RateControl::Cbr(b);
        let packets = run(&c, &clip, &[(15, poor)]).expect("encodes").0;
        let highest = |p: &[Packet]| p.iter().map(|p| p.average_qp).max().unwrap();
        let uncapped = (highest(&packets[..15]), highest(&packets[15..]));
        println!("{codec}: lowest QP before and after: min_qp halved {moved:?}, gone {gone:?}; highest, max_qp gone {uncapped:?}");
        assert!(moved.0 >= u32::from(low) && moved.1 >= u32::from(half));
        assert!(moved.1 < u32::from(low) && gone.1 < u32::from(half));
        assert!(uncapped.0 <= u32::from(high) && uncapped.1 > u32::from(high));
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn lookahead_works_on_a_fast_preset() {
    const CUT: usize = 25;
    let clip = clip(50, CUT);
    for codec in CODECS {
        let mut c = config(codec);
        c.rate_control = vbr(1_500_000);
        assert_eq!(Encoder::new(&c).expect("P1").lookahead(), 0);
        let plain = encode(&c, &clip);
        for b in [0, 2] {
            for depth in [1, 8, Lookahead::MAX_DEPTH - 2] {
                c.b_frames = Some(b);
                c.lookahead = Some(Lookahead::new(depth));
                c.output_delay = None;
                let encoder = Encoder::new(&c).expect("lookahead");
                assert_eq!(encoder.lookahead(), u32::from(depth));
                assert_eq!(
                    encoder.output_delay(),
                    Config::REORDER_OUTPUT_DELAY as usize
                );
                drop(encoder);
                let (packets, _) = run(&c, &clip, &[]).expect("encodes");
                assert_decodes(codec, &packets);
                // The delay moves packets, not bytes, and lookahead comes on
                // top of it.
                c.output_delay = Some(0);
                let (eager, first) = run(&c, &clip, &[]).expect("encodes");
                assert_eq!(stream(&eager), stream(&packets));
                assert!(first > usize::from(depth), "{first} frames for {depth}");
            }
        }
        // With no B-frames and an infinite GOP the only intra picture after
        // the first is the one lookahead puts at the cut.
        c.b_frames = Some(0);
        let intra = |packets: &[Packet]| -> Vec<u32> {
            packets
                .iter()
                .filter(|p| matches!(p.picture_type, PictureType::I | PictureType::Idr))
                .map(|p| p.frame_index)
                .collect()
        };
        let mut l = Lookahead::new(8);
        c.lookahead = Some(l);
        let adaptive = intra(&encode(&c, &clip));
        l.adaptive_i = false;
        c.lookahead = Some(l);
        let fixed = encode(&c, &clip);
        println!("{codec}: cut at {CUT}; intra pictures {adaptive:?}, adaptive_i off {:?}, no lookahead {:?}", intra(&fixed), intra(&plain));
        assert_eq!(adaptive, [0, CUT as u32]);
        assert_eq!(intra(&fixed), [0]);
        assert_eq!(intra(&plain), [0]);
        assert_ne!(stream(&fixed), stream(&plain));
        // The preset's own B-frames count against the largest depth.
        c.b_frames = None;
        c.preset = Preset::P4;
        c.lookahead = Some(Lookahead::new(Lookahead::MAX_DEPTH));
        assert_eq!(c.validate(), Ok(()));
        let refused = Encoder::new(&c).map(|_| ());
        assert!(matches!(refused, Err(Error::InvalidConfig { .. })));
        c.b_frames = Some(0);
        assert!(size(&encode(&c, &clip)) > 0);
        // And it can be turned off where the preset has it on, which is only
        // for H.264.
        c.preset = Preset::P7;
        c.lookahead = None;
        let preset = Encoder::new(&c).expect("P7").lookahead();
        assert_eq!(preset > 0, codec == Codec::H264);
        c.lookahead = Some(Lookahead::OFF);
        assert_eq!(Encoder::new(&c).expect("P7").lookahead(), 0);
        assert_decodes(codec, &encode(&c, &clip));
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn two_passes_survive_a_reconfiguration() {
    let clip = clip(40, 15);
    let (before, after) = (vbr(1_500_000), vbr(700_000));
    for codec in CODECS {
        let mut c = config(codec);
        c.rate_control = before;
        let changed = |passes| {
            c.multi_pass = passes;
            stream(&run(&c, &clip, &[(20, after)]).expect("encodes").0)
        };
        let [none, one, quarter, full] = [
            None,
            Some(MultiPass::Disabled),
            Some(MultiPass::QuarterResolution),
            Some(MultiPass::FullResolution),
        ]
        .map(changed);
        assert_eq!(none, one, "one pass is the default");
        assert!(quarter != one && full != one && full != quarter);
        // Changed to the settings it already has, a two-pass encoder must go
        // on exactly as if nobody had called: a lost second pass shows here.
        c.multi_pass = Some(MultiPass::FullResolution);
        let same = run(&c, &clip, &[(5, before)]).expect("encodes").0;
        assert_eq!(stream(&same), stream(&encode(&c, &clip)));
        // A constant QP pauses them, and they are there again afterwards.
        let paused = |passes| {
            let mut c = c.clone();
            c.multi_pass = passes;
            let changes = [(10, RateControl::const_qp(30)), (20, before)];
            run(&c, &clip, &changes).expect("encodes").0
        };
        let (two, one_pass) = (paused(Some(MultiPass::FullResolution)), paused(None));
        assert!(two[10..20].iter().all(|p| p.average_qp == 30));
        assert_ne!(stream(&two[20..]), stream(&one_pass[20..]));
        println!(
            "{codec}: {} {} {} bytes",
            one.len(),
            quarter.len(),
            full.len()
        );
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn constant_quality_and_bitrates_change_into_each_other() {
    let clip = clip(60, 60);
    let part = |packets: &[Packet], range: std::ops::Range<u32>| -> usize {
        packets
            .iter()
            .filter(|p| range.contains(&p.frame_index))
            .map(|p| p.data.len())
            .sum()
    };
    for codec in CODECS {
        let mut c = config(codec);
        let quality = |q| RateControl::constant_quality(q);
        c.rate_control = quality(20);
        let changes = [(20, quality(36)), (40, quality(20))];
        let q = run(&c, &clip, &changes).expect("quality to quality").0;
        let sizes = [part(&q, 5..20), part(&q, 25..40), part(&q, 45..60)];
        c.rate_control = vbr(400_000);
        let changes = [(20, quality(20)), (40, vbr(400_000))];
        let v = run(&c, &clip, &changes)
            .expect("bitrate to quality and back")
            .0;
        let mixed = [part(&v, 5..20), part(&v, 25..40), part(&v, 45..60)];
        println!(
            "{codec}: target 20/36/20 {sizes:?}, 400k/target 20/400k {mixed:?} bytes for 15 frames"
        );
        assert!(sizes[0] > sizes[1] * 2 && sizes[2] > sizes[1] * 2);
        assert!(mixed[1] > mixed[0] * 2 && mixed[1] > mixed[2] * 2);
        assert_decodes(codec, &v);
        // A target the codec does not have is refused before the driver.
        let mut encoder = Encoder::new(&c).expect("encoder");
        // Neither a limit nor the target follows into a constant QP.
        let mut limited = TargetQuality::new(20);
        limited.max_qp = Some((22, 22, 22));
        c.rate_control = RateControl::ConstantQuality(limited);
        let changes = [(20, RateControl::const_qp(40)), (40, quality(20))];
        let p = run(&c, &clip, &changes).expect("to a constant QP").0;
        let qps: Vec<u32> = p.iter().map(|p| p.average_qp).collect();
        assert!(qps[20..40].iter().all(|&qp| qp == 40), "{codec}: {qps:?}");
        assert!(qps[40..].iter().all(|&qp| qp <= 22), "{codec}: {qps:?}");
        // Nor through a resize while the constant QP runs.
        let mut sized = Encoder::new(&c).expect("encoder");
        sized
            .reconfigure(RateControl::const_qp(40))
            .expect("constant QP");
        let mut p = sized.resize(WIDTH, HEIGHT).expect("resizes");
        for (i, data) in clip.iter().take(10).enumerate() {
            let frame = Frame::from_nv12(data, WIDTH, HEIGHT, i as u64).expect("frame");
            p.extend(sized.encode(&frame).expect("encodes"));
        }
        sized.finish().expect("finishes");
        while let Some(packet) = sized.receive_packet().expect("receives") {
            p.push(packet);
        }
        let qps: Vec<u32> = p.iter().map(|p| p.average_qp).collect();
        assert!(
            qps.len() == 10 && qps.iter().all(|&qp| qp == 40),
            "{codec}: {qps:?}"
        );
        let refused = encoder.reconfigure(quality(64));
        assert!(matches!(refused, Err(Error::InvalidConfig { .. })));
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_watched_encoder_takes_the_same_options() {
    let clip = clip(40, 20);
    let mut c = config(Codec::Hevc);
    c.lookahead = Some(Lookahead::new(8));
    c.multi_pass = Some(MultiPass::QuarterResolution);
    c.rate_control = RateControl::constant_quality(28);
    let change = RateControl::constant_quality(35);
    let plain = run(&c, &clip, &[(20, change)]).expect("encodes").0;
    let mut watched = WatchedEncoder::new(&c, std::time::Duration::from_secs(20)).expect("watched");
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        if i == 20 {
            watched.reconfigure(change).expect("reconfigures");
        }
        let frame = Frame::from_nv12(data, WIDTH, HEIGHT, i as u64).expect("frame");
        packets.extend(watched.encode(&frame).expect("encodes"));
    }
    watched.finish().expect("finishes");
    while let Some(p) = watched.receive_packet().expect("receives") {
        packets.push(p);
    }
    assert_eq!(stream(&packets), stream(&plain));
}

/// `seq_level_idx` of an AV1 stream without timing information.
fn av1_level(packets: &[Packet]) -> u8 {
    // A temporal delimiter, then the sequence header with a one-byte size.
    let data = &packets[0].data;
    assert_eq!((data[0], data[1], data[2]), (0x12, 0, 0x0a));
    data[4 + 3] >> 3
}

/// Whether libaom, by way of FFmpeg, decodes the stream without an error.
fn libaom_decodes(packets: &[Packet]) -> bool {
    let file = std::env::temp_dir().join(format!("rusty_nvenc_{}.obu", std::process::id()));
    std::fs::write(&file, stream(packets)).expect("a temporary file");
    let out = std::process::Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-c:v",
            "libaom-av1",
            "-i",
        ])
        .arg(&file)
        .args(["-f", "null", "-"])
        .output()
        .expect("this test needs FFmpeg with libaom on the PATH");
    std::fs::remove_file(&file).expect("removed");
    out.status.success() && out.stderr.is_empty()
}

/// At a low target quality the driver names a level that AV1 does not define,
/// and libaom refuses the stream. An explicit level makes it decodable.
#[test]
#[ignore = "needs an NVIDIA GPU and driver, and FFmpeg with libaom"]
fn an_av1_level_makes_a_low_target_quality_decodable() {
    let clip = clip(12, 6);
    let mut c = config(Codec::Av1);
    c.rate_control = RateControl::constant_quality(20);
    let auto = encode(&c, &clip);
    c.av1.level = Some(13);
    let set = encode(&c, &clip);
    let (auto_ok, set_ok) = (libaom_decodes(&auto), libaom_decodes(&set));
    println!(
        "target 20: level {} by the driver, decodes: {auto_ok}; level {} set, decodes: {set_ok}",
        av1_level(&auto),
        av1_level(&set)
    );
    assert_eq!(av1_level(&set), 13);
    assert!(set_ok);
    assert!(av1_level(&auto) > 19 && !auto_ok, "the trap is still there");
}
