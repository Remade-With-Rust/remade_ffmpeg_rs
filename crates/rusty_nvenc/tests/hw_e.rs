//! The features of NVENC API 12.2 and 13.0 on a real GPU: the temporal filter,
//! lookahead levels and the ultra-high-quality tuning, and that everything an
//! encoder does (reordering, reconfiguring, resizing, textures) also works in a
//! session of those versions.
//!
//! ```sh
//! cargo test -p rusty_nvenc --test hw_e -- --ignored --test-threads 1
//! ```

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::sync::Arc;
use std::time::Duration;

use rusty_nvenc::{
    ApiVersion, Codec, Config, CudaContext, Driver, Encoder, Error, Frame, Lookahead,
    LookaheadLevel, Packet, PixelFormat, Preset, RateControl, Sample, Session, Tuning,
    WatchedEncoder,
};

const W: usize = 640;
const H: usize = 360;

/// A moving gradient with a block crossing it, under noise that differs in
/// every frame: what the temporal filter is for. NV12, tight rows.
fn clip(frames: usize) -> Vec<Vec<u8>> {
    let mut seed = 0x1234_5678u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 28) as u8
    };
    (0..frames)
        .map(|t| {
            let mut f = vec![128u8; W * H * 3 / 2];
            for y in 0..H {
                for x in 0..W {
                    let block = (x + 3 * t) % W < 64 && (100..164).contains(&y);
                    let v = if block { 180 } else { (x + 2 * t) / 5 + y / 4 };
                    f[y * W + x] = (v as u8).clamp(16, 200) + noise();
                }
            }
            f
        })
        .collect()
}

fn base(codec: Codec) -> Config {
    let (w, h) = (W as u32, H as u32);
    let mut c = match codec {
        Codec::H264 => Config::h264(w, h),
        Codec::Hevc => Config::hevc(w, h),
        _ => Config::av1(w, h),
    };
    c.rate_control = RateControl::const_qp(if codec == Codec::Av1 { 110 } else { 27 });
    c
}

fn uhq(codec: Codec) -> Config {
    let mut c = base(codec);
    c.tuning = Tuning::UltraHighQuality;
    c
}

fn filter(codec: Codec) -> Config {
    let mut c = base(codec);
    c.b_frames = Some(4);
    c.temporal_filter = Some(true);
    c
}

/// Sends the clip, takes each packet as soon as there is one, and checks the
/// accounting: every frame once, its timestamp carried, decode order.
fn encode<S: Sample>(e: &mut Encoder, clip: &[Vec<S>]) -> Result<Vec<Packet>, Error> {
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let (y, uv) = data.split_at(W * H);
        let frame = Frame {
            y,
            y_stride: W,
            uv,
            uv_stride: W,
            pts: 100 + i as u64,
            duration: 1,
            force_keyframe: false,
        };
        packets.extend(e.encode(&frame)?);
    }
    e.finish()?;
    while let Some(p) = e.receive_packet()? {
        packets.push(p);
    }
    account(&packets, clip.len());
    Ok(packets)
}

fn account(packets: &[Packet], frames: usize) {
    let mut pts: Vec<u64> = packets.iter().map(|p| p.pts).collect();
    pts.sort_unstable();
    assert_eq!(pts, (100..100 + frames as u64).collect::<Vec<_>>());
    assert!(packets[0].keyframe);
    assert!(packets.windows(2).all(|w| w[0].dts < w[1].dts));
    assert!(packets.iter().all(|p| p.dts <= p.pts as i64));
}

fn run(config: &Config, clip: &[Vec<u8>]) -> Vec<Packet> {
    encode(&mut Encoder::new(config).expect("encoder"), clip).expect("encode")
}

fn bytes(packets: &[Packet]) -> Vec<u8> {
    packets.iter().flat_map(|p| p.data.clone()).collect()
}

/// Decodes the stream with our own decoder: (pictures, luma PSNR in dB, depth).
fn decode(codec: Codec, packets: &[Packet], clip: &[Vec<u8>]) -> (usize, f64, u8) {
    let mut lumas: Vec<Vec<u8>> = Vec::new();
    let mut depth = 8;
    match codec {
        Codec::H264 => {
            let frames = rusty_h264::Decoder::new()
                .decode_stream(&bytes(packets))
                .expect("rusty_h264 decodes the stream");
            lumas.extend(frames.into_iter().map(|f| f.y.to_vec()));
        }
        Codec::Hevc => {
            let mut d = rusty_h265::Decoder::new();
            d.push_annexb(&bytes(packets), None).expect("rusty_h265");
            d.flush();
            while let Ok(f) = d.next_frame() {
                depth = f.bit_depth();
                let (x0, y0, _, _) = f.picture.crop;
                let p = &f.picture.planes[0];
                lumas.push(
                    (0..H)
                        .flat_map(|y| &p.data[(y0 + y) * p.stride + x0..][..W])
                        .map(|&v| (v >> (depth - 8)) as u8)
                        .collect(),
                );
            }
        }
        _ => {
            use rusty_av1d::PlanarImageComponent::Y;
            let mut settings = rusty_av1d::Settings::new();
            settings.set_n_threads(1);
            settings.set_max_frame_delay(1);
            let mut d = rusty_av1d::Decoder::with_settings(&settings).expect("rusty_av1d");
            for p in packets {
                d.send_data(p.data.clone().into_boxed_slice(), None, None, None)
                    .expect("rusty_av1d takes the packet");
                while let Ok(pic) = d.get_picture() {
                    depth = pic.bits_per_component().expect("depth").0;
                    let (data, stride) = (pic.plane(Y), pic.stride(Y) as usize);
                    let at = |x: usize, y: usize| match depth {
                        8 => data[y * stride + x],
                        _ => {
                            let i = y * stride + 2 * x;
                            (u16::from_le_bytes([data[i], data[i + 1]]) >> 2) as u8
                        }
                    };
                    lumas.push((0..W * H).map(|i| at(i % W, i / W)).collect());
                }
            }
        }
    }
    let sse: f64 = lumas
        .iter()
        .zip(clip)
        .flat_map(|(a, b)| a.iter().zip(b))
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    let n = (lumas.len() * W * H) as f64;
    (lumas.len(), 10.0 * (255.0 * 255.0 * n / sse).log10(), depth)
}

/// The size of every picture our decoders find in the stream.
fn sizes(codec: Codec, packets: &[Packet]) -> Vec<(usize, usize)> {
    if codec == Codec::H264 {
        let frames = rusty_h264::Decoder::new()
            .decode_stream(&bytes(packets))
            .expect("rusty_h264 decodes the stream");
        return frames.iter().map(|f| (f.width, f.height)).collect();
    }
    let mut d = rusty_h265::Decoder::new();
    d.push_annexb(&bytes(packets), None).expect("rusty_h265");
    d.flush();
    std::iter::from_fn(|| d.next_frame().ok().map(|f| (f.width, f.height))).collect()
}

/// Encodes with and without a feature: both decode whole, and the feature
/// changes the stream.
fn takes_effect(name: &str, with: &Config, without: &Config, clip: &[Vec<u8>]) {
    let (a, b) = (run(with, clip), run(without, clip));
    let (n, db, _) = decode(with.codec, &a, clip);
    let (m, db0, _) = decode(without.codec, &b, clip);
    let (a, b) = (bytes(&a), bytes(&b));
    println!(
        "{name}: {} bytes {db:.2} dB, without {} bytes {db0:.2} dB",
        a.len(),
        b.len()
    );
    assert_eq!((n, m), (clip.len(), clip.len()), "{name}: pictures");
    assert!(db > 30.0, "{name}: {db:.2} dB");
    assert_ne!(a, b, "{name}: the option changed nothing");
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn temporal_filter_takes_effect_on_every_codec() {
    let clip = clip(40);
    for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
        let with = filter(codec);
        let mut without = with.clone();
        without.temporal_filter = None;
        takes_effect(&format!("filter {codec}"), &with, &without, &clip);
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn ultra_high_quality_takes_effect() {
    let clip = clip(60);
    for codec in [Codec::Hevc, Codec::Av1] {
        takes_effect(&format!("uhq {codec}"), &uhq(codec), &base(codec), &clip);
    }
    // The filter it brings can be turned off again.
    let mut off = uhq(Codec::Hevc);
    off.temporal_filter = Some(false);
    takes_effect("uhq without its filter", &off, &uhq(Codec::Hevc), &clip);
}

/// With B-frames that leave no room for it, the tuning's filter is off, and
/// the encoder works as if it had been turned off by name.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn ultra_high_quality_works_without_b_frames() {
    let clip = clip(40);
    for codec in [Codec::Hevc, Codec::Av1] {
        let mut c = uhq(codec);
        c.b_frames = Some(0);
        let packets = run(&c, &clip);
        let (n, db, _) = decode(codec, &packets, &clip);
        assert_eq!(n, clip.len(), "{codec}");
        assert!(db > 30.0, "{codec}: {db:.2} dB");
        c.temporal_filter = Some(false);
        assert_eq!(bytes(&packets), bytes(&run(&c, &clip)), "{codec}");
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn lookahead_takes_effect() {
    let clip = clip(60);
    for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
        let mut with = base(codec);
        with.rate_control = RateControl::vbr(1_500_000, 3_000_000);
        let without = with.clone();
        with.lookahead = Some(Lookahead::new(16));
        takes_effect(&format!("lookahead {codec}"), &with, &without, &clip);
    }
}

/// The level is only a hint: levels 0 to 2 may give the stream of level 0 on a
/// clip this small. Level 3 may not be the same as no level.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn lookahead_level_takes_effect() {
    let clip = clip(60);
    for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
        let mut with = base(codec);
        with.rate_control = RateControl::vbr(1_500_000, 3_000_000);
        with.lookahead = Some(Lookahead::new(16));
        let without = with.clone();
        with.lookahead_level = Some(LookaheadLevel::Level3);
        takes_effect(&format!("level 3 {codec}"), &with, &without, &clip);
    }
}

/// With lookahead or this tuning some packets are announced before they are
/// finished; the encoder hands out only finished ones. Collect as early as it
/// allows, at every output delay, and compare the bytes.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn packets_are_only_handed_out_when_finished() {
    let clip = clip(50);
    for codec in [Codec::H264, Codec::Hevc, Codec::Av1] {
        for b_frames in [4, 5, 7] {
            let mut c = filter(codec);
            c.b_frames = Some(b_frames);
            if codec == Codec::Hevc && b_frames > 5 {
                continue; // The GPU's limit for HEVC.
            }
            let late = bytes(&run(&c, &clip));
            c.output_delay = Some(0);
            assert_eq!(bytes(&run(&c, &clip)), late, "{codec}, {b_frames}");
            c.lookahead = Some(Lookahead::new(3));
            run(&c, &clip);
        }
    }
    for codec in [Codec::Hevc, Codec::Av1] {
        for preset in [Preset::P1, Preset::P4, Preset::P7] {
            let mut c = uhq(codec);
            c.preset = preset;
            let late = bytes(&run(&c, &clip));
            c.output_delay = Some(0);
            assert_eq!(bytes(&run(&c, &clip)), late, "{codec} {preset}");
        }
        for level in [LookaheadLevel::Level1, LookaheadLevel::Auto] {
            let mut c = filter(codec);
            (c.lookahead, c.lookahead_level) = (Some(Lookahead::new(27)), Some(level));
            c.output_delay = Some(0);
            run(&c, &clip);
        }
    }
}

/// 10-bit input and 10-bit output: the depth is a different field from API
/// 12.2 on, and a wrong one shows as a wrong stream depth or a ruined picture.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn ten_bit_works_above_12_1() {
    let clip = clip(30);
    let p010: Vec<Vec<u16>> = clip
        .iter()
        .map(|f| f.iter().map(|&v| u16::from(v) << 8).collect())
        .collect();
    for codec in [Codec::Hevc, Codec::Av1] {
        let mut c = uhq(codec);
        c.pixel_format = PixelFormat::P010;
        let packets = encode(&mut Encoder::new(&c).expect("encoder"), &p010).expect("encode");
        let (n, db, depth) = decode(codec, &packets, &clip);
        assert_eq!((n, depth), (30, 10), "{codec}");
        assert!(db > 30.0, "{codec}: {db:.2} dB");
    }
    let mut c = uhq(Codec::Av1);
    c.av1.high_bit_depth = Some(true);
    let packets = run(&c, &clip);
    let (n, db, depth) = decode(Codec::Av1, &packets, &clip);
    assert_eq!((n, depth), (30, 10));
    assert!(db > 30.0, "10-bit AV1 from 8-bit input: {db:.2} dB");
}

/// From 12.2 on the reconfiguration struct has its flags elsewhere. A new
/// bitrate must take effect without a keyframe; a new size must reset the
/// encoder and start with one.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn reconfigure_and_resize_work_above_12_1() {
    let clip = clip(60);
    for mut c in [filter(Codec::H264), filter(Codec::Hevc), uhq(Codec::Hevc)] {
        let name = format!("{} {:?}", c.codec, c.tuning);
        c.rate_control = RateControl::vbr(4_000_000, 6_000_000);
        c.gop_length = Some(Config::INFINITE_GOP);
        // The last 20 frames, with and without a lower bitrate from frame 30
        // on. (Lookahead encodes frames that were already sent by the new one.)
        let mut tail = [0; 2];
        for (lower, tail) in tail.iter_mut().enumerate() {
            let mut e = Encoder::new(&c).expect("encoder");
            let mut packets = Vec::new();
            for (i, data) in clip.iter().enumerate() {
                if i == 30 && lower == 1 {
                    e.reconfigure(RateControl::vbr(400_000, 600_000))
                        .expect("reconfigure");
                }
                let f = Frame::from_nv12(data, W as u32, H as u32, 100 + i as u64).unwrap();
                packets.extend(e.encode(&f).expect("encode"));
            }
            e.finish().unwrap();
            while let Some(p) = e.receive_packet().unwrap() {
                packets.push(p);
            }
            account(&packets, 60);
            assert_eq!(packets.iter().filter(|p| p.keyframe).count(), 1, "{name}");
            let last = packets.iter().filter(|p| p.pts >= 140);
            *tail = last.map(|p| p.data.len()).sum();
        }
        println!("{name}: 20 frames in {} bytes, or {}", tail[0], tail[1]);
        assert!(tail[1] * 3 < tail[0], "{name}: {tail:?}");

        let mut e = Encoder::new(&c).expect("encoder");
        let mut old = Vec::new();
        for (i, data) in clip[..20].iter().enumerate() {
            let f = Frame::from_nv12(data, W as u32, H as u32, 100 + i as u64).unwrap();
            old.extend(e.encode(&f).expect("encode"));
        }
        old.extend(e.resize(480, 270).expect("resize"));
        assert_eq!(old.len(), 20, "{name}: the old size comes out whole");
        let small = vec![90u8; 480 * 270 * 3 / 2];
        let mut new = Vec::new();
        for i in 20..40 {
            let f = Frame::from_nv12(&small, 480, 270, 100 + i).unwrap();
            new.extend(e.encode(&f).expect("encode at the new size"));
        }
        e.finish().unwrap();
        while let Some(p) = e.receive_packet().unwrap() {
            new.push(p);
        }
        assert_eq!(new.len(), 20, "{name}");
        assert!(new[0].keyframe, "{name}: the new size starts with an IDR");
        assert_eq!(sizes(c.codec, &new), [(480, 270); 20], "{name}");
    }
}

/// A session of 12.1 handed to an encoder that needs more is replaced by one
/// on the same driver and context; one that needs no more stays as it is.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn an_older_session_is_reopened_when_needed() {
    let clip = clip(20);
    let driver = Arc::new(Driver::load().expect("driver"));
    let cuda = Arc::new(CudaContext::create(0).expect("context"));
    let open = || Session::open(driver.clone(), cuda.clone()).expect("session");
    let plain = open();
    assert_eq!(plain.api_version(), ApiVersion::REQUIRED);
    // It is only asked for the capabilities of its own version.
    let caps = plain.capabilities(Codec::Hevc).expect("capabilities");
    let count = rusty_nvenc::abi::NV_ENC_CAPS_EXPOSED_COUNT.0;
    assert!(caps.iter().count() <= count as usize);
    assert_eq!(caps.max_lookahead_level(), 0);
    drop(plain);
    for c in [uhq(Codec::Hevc), filter(Codec::H264), base(Codec::Hevc)] {
        let mut e = Encoder::with_session(open(), &c).expect("encoder");
        let shared = bytes(&encode(&mut e, &clip).expect("encode"));
        assert_eq!(shared, bytes(&run(&c, &clip)));
    }

    let newer = Session::open_with_api(driver.clone(), cuda.clone(), ApiVersion::V13_0)
        .expect("a session of API 13.0");
    assert_eq!(newer.api_version(), ApiVersion::V13_0);
    assert_eq!(newer.driver().api_version(), ApiVersion::V13_0);
    let caps = newer.capabilities(Codec::Hevc).expect("capabilities");
    assert!(caps.supports_temporal_filter());
    assert!(caps.max_lookahead_level() >= 1);
    // A plain configuration gives the same bytes in a newer session.
    let mut e = Encoder::with_session(newer, &base(Codec::Hevc)).expect("encoder");
    let through_13 = bytes(&encode(&mut e, &clip).expect("encode"));
    assert_eq!(through_13, bytes(&run(&base(Codec::Hevc), &clip)));

    let none = ApiVersion {
        major: 12,
        minor: 3,
    };
    assert!(matches!(
        Session::open_with_api(driver.clone(), cuda.clone(), none),
        Err(Error::InvalidCall { .. })
    ));
}

/// The driver opens only sessions of the version last asked for in the process.
/// Encoders of three versions, opened and run at the same time on threads of
/// their own, must not disturb each other, nor change a byte.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn encoders_of_different_versions_run_side_by_side() {
    let clip = clip(12);
    let configs = [base(Codec::H264), filter(Codec::Hevc), filter(Codec::Av1)];
    let alone: Vec<_> = configs.iter().map(|c| bytes(&run(c, &clip))).collect();
    let barrier = std::sync::Barrier::new(configs.len());
    std::thread::scope(|s| {
        for (c, alone) in configs.iter().zip(&alone) {
            let (clip, barrier) = (&clip, &barrier);
            s.spawn(move || {
                for _ in 0..4 {
                    barrier.wait();
                    assert_eq!(bytes(&run(c, clip)), *alone, "{}", c.codec);
                }
            });
        }
    });
}

/// What the preset does not bring is an error, not an option without effect.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_preset_without_what_the_feature_needs_is_refused() {
    // HEVC P4 has three B-frames and no lookahead.
    let mut c = base(Codec::Hevc);
    c.temporal_filter = Some(true);
    assert!(matches!(Encoder::new(&c), Err(Error::InvalidConfig { .. })));
    let mut c = base(Codec::Hevc);
    c.lookahead_level = Some(LookaheadLevel::Level1);
    assert!(matches!(Encoder::new(&c), Err(Error::InvalidConfig { .. })));
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_watched_encoder_takes_them_too() {
    let clip = clip(40);
    let c = uhq(Codec::Hevc);
    let mut e = WatchedEncoder::new(&c, Duration::from_secs(20)).expect("watched encoder");
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let f = Frame::from_nv12(data, W as u32, H as u32, 100 + i as u64).unwrap();
        packets.extend(e.encode(&f).expect("encode"));
    }
    e.finish().expect("finish");
    while let Some(p) = e.receive_packet().expect("receive") {
        packets.push(p);
    }
    assert_eq!(bytes(&packets), bytes(&run(&c, &clip)));
}

/// Direct3D 11 input registers its textures with another newer struct.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn direct3d_11_input_works_above_12_1() {
    let clip = clip(40);
    let device = rusty_nvenc::D3d11Device::create().expect("device");
    for c in [uhq(Codec::Hevc), uhq(Codec::Av1), filter(Codec::H264)] {
        let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
        let packets = encode(&mut e, &clip).expect("encode");
        assert_eq!(bytes(&packets), bytes(&run(&c, &clip)), "{}", c.codec);
    }
}
