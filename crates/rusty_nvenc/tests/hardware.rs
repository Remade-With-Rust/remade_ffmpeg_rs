//! The session, the capability queries and the encoder on a real GPU.
//!
//! Every test here is `#[ignore]`d: CI has no GPU. Run them on a machine with
//! an NVIDIA GPU with
//!
//! ```sh
//! cargo test -p rusty_nvenc --release --features fault-injection --test hardware -- --ignored --test-threads 1 --nocapture
//! ```
//!
//! The negative controls need the `fault-injection` feature; without it they
//! are not built.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::sync::Arc;

use rusty_nvenc::abi;
use rusty_nvenc::{
    BufferFormat, Codec, Config, CudaContext, Driver, Encoder, EntropyCoding, Error, Frame, Packet,
    PictureType, Preset, Profile, RateControl, Session,
};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FRAMES: usize = 30;

/// A clip no encoder gets for free: a diagonal gradient that moves two
/// pixels a frame, a block that moves the other way, and deterministic noise
/// in the low bits. NV12, tight rows.
fn clip(frames: usize) -> Vec<Vec<u8>> {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut seed = 0x1234_5678u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 29) as u8
    };
    (0..frames)
        .map(|t| {
            let mut f = vec![0u8; w * h * 3 / 2];
            for y in 0..h {
                for x in 0..w {
                    let mut v = ((x + 2 * t) / 2 + y / 3) as u8;
                    let (bx, by) = (w - 80 - 3 * t, 100 + t);
                    if (bx..bx + 64).contains(&x) && (by..by + 64).contains(&y) {
                        v = 235 - (x - bx) as u8;
                    }
                    f[y * w + x] = v.wrapping_add(noise()).clamp(16, 235);
                }
            }
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    f[w * h + y * w + 2 * x] = (96 + (x + t) / 4) as u8;
                    f[w * h + y * w + 2 * x + 1] = (160 - (y + t) / 4) as u8;
                }
            }
            f
        })
        .collect()
}

fn config() -> Config {
    let mut c = Config::h264(WIDTH, HEIGHT);
    c.rate_control = RateControl::const_qp(22);
    c.gop_length = Some(10);
    c.b_frames = Some(0);
    c
}

/// Encodes a clip, collecting each packet as soon as it is ready.
fn encode_with(encoder: &mut Encoder, clip: &[Vec<u8>]) -> Result<Vec<Packet>, Error> {
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, 100 + i as u64)?;
        frame.duration = 1;
        if let Some(p) = encoder.encode(&frame)? {
            packets.push(p);
        }
    }
    encoder.finish()?;
    while let Some(p) = encoder.receive_packet()? {
        packets.push(p);
    }
    Ok(packets)
}

fn encode(config: &Config, clip: &[Vec<u8>]) -> Result<Vec<Packet>, Error> {
    encode_with(&mut Encoder::new(config)?, clip)
}

fn stream(packets: &[Packet]) -> Vec<u8> {
    packets
        .iter()
        .flat_map(|p| p.data.iter().copied())
        .collect()
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sse: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    if sse == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0 * 255.0 * a.len() as f64 / sse).log10()
}

/// Decodes a stream with our own H.264 decoder and returns the worst
/// per-frame PSNR against the source, for luma and for chroma.
fn decode_and_score(stream: &[u8], clip: &[Vec<u8>]) -> (usize, f64, f64) {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let decoded = rusty_h264::Decoder::new()
        .decode_stream(stream)
        .expect("rusty_h264 decodes the stream");
    let (mut luma, mut chroma) = (f64::INFINITY, f64::INFINITY);
    for (f, src) in decoded.iter().zip(clip) {
        assert_eq!((f.width, f.height), (w, h));
        luma = luma.min(psnr(&src[..w * h], &f.y));
        let (u, v): (Vec<u8>, Vec<u8>) = src[w * h..].chunks_exact(2).map(|p| (p[0], p[1])).unzip();
        chroma = chroma.min(psnr(&u, &f.u)).min(psnr(&v, &f.v));
    }
    (decoded.len(), luma, chroma)
}

fn has_nal(data: &[u8], nal_type: u8) -> bool {
    data.windows(4)
        .any(|w| w[..3] == [0, 0, 1] && w[3] & 0x1f == nal_type)
}

/// The floor for this clip at QP 22. A healthy encode measures about 42 dB
/// luma and 46 dB chroma; a wrong pitch or a wrong plane layout measures
/// under 15 dB.
const FLOOR_DB: f64 = 36.0;

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn capabilities_describe_this_gpu() {
    let driver = Arc::new(Driver::load().expect("NVIDIA encode driver"));
    let cuda = Arc::new(CudaContext::create(0).expect("CUDA context on GPU 0"));
    let session = Session::open(driver, cuda).expect("encode session");
    let codecs = session.codecs().expect("codec list");
    assert!(codecs.contains(&Codec::H264), "{codecs:?}");
    for &codec in &codecs {
        let caps = session.capabilities(codec).expect("capabilities");
        println!(
            "{codec}: {}x{}..{}x{}, {} B-frames, 10-bit {}, 4:4:4 {}, lossless {}, {:?}",
            caps.min_width(),
            caps.min_height(),
            caps.max_width(),
            caps.max_height(),
            caps.max_b_frames(),
            caps.supports_10bit(),
            caps.supports_yuv444(),
            caps.supports_lossless(),
            caps.profiles
        );
        assert_eq!(caps.codec, codec);
        assert_eq!(caps.presets, Preset::ALL, "API 12.1 has exactly P1 to P7");
        assert!(caps.input_formats.contains(&BufferFormat::NV12));
        assert!(caps.profiles.contains(&Profile::Auto));
        assert!(caps.unknown_guids.is_empty(), "{:?}", caps.unknown_guids);
        assert!(caps.supports_size(1920, 1080));
        assert!(caps.min_width() < caps.max_width() && caps.min_height() < caps.max_height());
        // The driver answered every capability this API version defines.
        assert_eq!(caps.iter().count(), 55);
        // The bulk query and the single query are the same call underneath.
        assert_eq!(
            session.capability(codec, abi::NV_ENC_CAPS_WIDTH_MAX).ok(),
            caps.get(abi::NV_ENC_CAPS_WIDTH_MAX)
        );
        // 10-bit input is offered exactly where 10-bit encoding is.
        let ten_bit_input = caps
            .input_formats
            .contains(&BufferFormat(abi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT));
        assert_eq!(ten_bit_input, caps.supports_10bit(), "{codec}");
    }
    let h264 = session.capabilities(Codec::H264).expect("H.264");
    assert!(h264.profiles.contains(&Profile::H264High));
    assert!(h264.supports_cabac());
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn encodes_a_stream_our_decoder_reads() {
    let clip = clip(FRAMES);
    let packets = encode(&config(), &clip).expect("encode");

    // Frame accounting.
    assert_eq!(packets.len(), FRAMES);
    for (i, p) in packets.iter().enumerate() {
        assert_eq!(p.frame_index as usize, i, "decode order is input order");
        assert_eq!((p.pts, p.duration), (100 + i as u64, 1));
        assert_eq!(p.dts, p.pts as i64, "no B-frames: decoded when shown");
        assert_eq!(p.keyframe, i % 10 == 0, "frame {i}: an IDR every 10 frames");
        assert_eq!(p.keyframe, p.picture_type == PictureType::Idr);
        assert_eq!(
            p.keyframe,
            has_nal(&p.data, 5),
            "frame {i}: flag matches the slice type"
        );
        assert_eq!(
            p.keyframe,
            has_nal(&p.data, 7),
            "frame {i}: SPS rides on keyframes only"
        );
        assert!(has_nal(&p.data, 1) || has_nal(&p.data, 5));
        assert_eq!(p.average_qp, 22, "frame {i}: constant QP");
    }

    let (decoded, luma, chroma) = decode_and_score(&stream(&packets), &clip);
    println!("decoded {decoded} frames, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB");
    assert_eq!(decoded, FRAMES);
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn the_same_input_gives_the_same_bytes() {
    let clip = clip(FRAMES);
    let first = stream(&encode(&config(), &clip).expect("first encode"));
    let second = stream(&encode(&config(), &clip).expect("second encode"));
    assert!(first == second, "{} vs {} bytes", first.len(), second.len());
    // And a different QP gives different bytes: the comparison can fail.
    let mut other = config();
    other.rate_control = RateControl::const_qp(30);
    let third = stream(&encode(&other, &clip).expect("third encode"));
    assert!(third.len() < first.len(), "QP 30 is smaller than QP 22");
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn parameter_sets_match_the_stream() {
    let clip = clip(2);
    let mut encoder = Encoder::new(&config()).expect("encoder");
    let sets = encoder.parameter_sets().expect("parameter sets");
    let packets = encode_with(&mut encoder, &clip).expect("encode");
    assert!(has_nal(&sets, 7) && has_nal(&sets, 8) && !has_nal(&sets, 5));
    // The first packet starts with the same SPS and PPS.
    assert!(
        packets[0].data.starts_with(&sets),
        "{:02x?} vs {:02x?}",
        &sets,
        &packets[0].data[..sets.len().min(packets[0].data.len())]
    );
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_stride_wider_than_the_frame_changes_nothing() {
    let clip = clip(6);
    let tight = stream(&encode(&config(), &clip).expect("tight"));

    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let stride = w + 48;
    let mut encoder = Encoder::new(&config()).expect("encoder");
    let mut out = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        // Pad bytes hold a value the picture never has at a row end.
        let mut padded = vec![0xA5u8; stride * (h + h / 2)];
        for row in 0..h + h / 2 {
            padded[row * stride..row * stride + w].copy_from_slice(&data[row * w..(row + 1) * w]);
        }
        let frame = Frame {
            y: &padded[..stride * h],
            y_stride: stride,
            uv: &padded[stride * h..],
            uv_stride: stride,
            pts: 100 + i as u64,
            duration: 1,
            force_keyframe: false,
        };
        out.extend(encoder.encode(&frame).expect("encode"));
    }
    encoder.finish().expect("finish");
    while let Some(p) = encoder.receive_packet().expect("drain") {
        out.push(p);
    }
    assert!(stream(&out) == tight, "padding leaked into the picture");
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn forcing_a_keyframe_gives_an_idr() {
    let clip = clip(8);
    let mut encoder = Encoder::new(&config()).expect("encoder");
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, i as u64).expect("frame");
        frame.force_keyframe = i == 5;
        packets.extend(encoder.encode(&frame).expect("encode"));
    }
    let keys: Vec<usize> = (0..packets.len())
        .filter(|&i| packets[i].keyframe)
        .collect();
    assert_eq!(keys, [0, 5]);
    assert!(has_nal(&packets[5].data, 5) && has_nal(&packets[5].data, 7));
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn cavlc_baseline_is_what_was_asked_for() {
    let clip = clip(6);
    let mut c = config();
    c.profile = Profile::H264Baseline;
    c.h264.entropy_coding = Some(EntropyCoding::Cavlc);
    let packets = encode(&c, &clip).expect("encode");
    let data = stream(&packets);
    // SPS: start code, header byte 0x67, then profile_idc.
    let sps = data
        .windows(4)
        .position(|w| w == [0, 0, 1, 0x67])
        .expect("SPS");
    assert_eq!(data[sps + 4], 66, "Baseline profile_idc");
    let (decoded, luma, chroma) = decode_and_score(&data, &clip);
    assert_eq!(decoded, 6);
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");
}

/// With B-frames the driver holds frames back and returns them out of input
/// order; every frame still comes out exactly once, with its own timestamp.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn b_frames_reorder_and_account() {
    let clip = clip(FRAMES);
    let mut c = config();
    c.b_frames = Some(2);
    c.gop_length = Some(30);
    let mut encoder = Encoder::new(&c).expect("encoder");
    assert_eq!(encoder.b_frames(), 2);
    let packets = encode_with(&mut encoder, &clip).expect("encode");
    assert_eq!(packets.len(), FRAMES);
    let mut order: Vec<u32> = packets.iter().map(|p| p.frame_index).collect();
    assert!(
        order.windows(2).any(|w| w[0] > w[1]),
        "nothing was reordered: {order:?}"
    );
    for (k, p) in packets.iter().enumerate() {
        assert_eq!(p.pts, 100 + u64::from(p.frame_index));
        // Decode timestamps: the input timestamps, two frames back.
        assert_eq!(p.dts, 100 + k as i64 - 2, "packet {k}");
        assert!(
            p.dts <= p.pts as i64,
            "packet {k}: decoded after it is shown"
        );
    }
    order.sort_unstable();
    assert_eq!(order, (0..FRAMES as u32).collect::<Vec<_>>());
    assert!(packets.iter().any(|p| p.picture_type == PictureType::B));
    assert!(packets[0].keyframe);

    let (decoded, luma, chroma) = decode_and_score(&stream(&packets), &clip);
    println!("B-frames: decoded {decoded}, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB");
    assert_eq!(decoded, FRAMES);
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");
}

/// Presets P6 and P7 turn on the driver's lookahead: it holds back a run of
/// frames before it encodes the first, so "output ready" covers only the
/// frames that have left the lookahead. Collecting every packet as early as
/// possible, with and without B-frames, must give every frame exactly once,
/// and the same stream as collecting everything at the end.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn lookahead_presets_hand_out_only_finished_pictures() {
    const N: usize = 75;
    let clip = clip(N);
    for preset in [Preset::P6, Preset::P7] {
        for b_frames in [0, 1, 2, 3] {
            let mut c = config();
            c.preset = preset;
            c.b_frames = Some(b_frames);
            c.gop_length = Some(17);
            let what = format!("{} with {b_frames} B-frames", preset.name());

            // Eager: after every frame, take everything that is ready, with
            // no output delay, so that the newest announced picture is
            // locked every time.
            c.output_delay = Some(0);
            let mut encoder = Encoder::new(&c).expect("encoder");
            let mut eager = Vec::new();
            for (i, data) in clip.iter().enumerate() {
                let frame = Frame::from_nv12(data, WIDTH, HEIGHT, i as u64).expect("frame");
                encoder
                    .send_frame(&frame)
                    .unwrap_or_else(|e| panic!("{what}: send {i}: {e}"));
                while let Some(p) = encoder
                    .receive_packet()
                    .unwrap_or_else(|e| panic!("{what}: receive after frame {i}: {e}"))
                {
                    eager.push(p);
                }
            }
            encoder.finish().expect("finish");
            while let Some(p) = encoder.receive_packet().expect("drain") {
                eager.push(p);
            }
            let mut order: Vec<u32> = eager.iter().map(|p| p.frame_index).collect();
            order.sort_unstable();
            assert_eq!(order, (0..N as u32).collect::<Vec<_>>(), "{what}");
            // Decode timestamps rise by one frame per packet and are never
            // after presentation, whatever the lookahead reorders or cuts.
            for (k, p) in eager.iter().enumerate() {
                assert_eq!(p.dts, k as i64 - i64::from(b_frames), "{what}: packet {k}");
                assert!(p.dts <= p.pts as i64, "{what}: packet {k} pts {}", p.pts);
            }

            // One packet per frame sent, the rest at the end, with the
            // default output delay.
            c.output_delay = None;
            let late = encode(&c, &clip).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(stream(&eager), stream(&late), "{what}");

            let (decoded, luma, chroma) = decode_and_score(&stream(&eager), &clip);
            assert_eq!(decoded, N, "{what}");
            assert!(
                luma >= FLOOR_DB && chroma >= FLOOR_DB,
                "{what}: {luma} {chroma}"
            );
        }
    }
}

/// The output delay decides when a packet comes out and nothing else: the
/// stream and every packet's fields are the same at any delay, and a caller
/// who takes all it can after each frame is left holding exactly the delay.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn the_output_delay_moves_packets_not_bytes() {
    let clip = clip(FRAMES);
    let describe = |packets: &[Packet]| -> Vec<(u32, u64, i64, u64, bool, PictureType, u32)> {
        packets
            .iter()
            .map(|p| {
                (
                    p.frame_index,
                    p.pts,
                    p.dts,
                    p.duration,
                    p.keyframe,
                    p.picture_type,
                    p.average_qp,
                )
            })
            .collect()
    };
    assert_eq!(
        Encoder::new(&config()).expect("encoder").output_delay(),
        Config::DEFAULT_OUTPUT_DELAY as usize
    );
    for (preset, b_frames) in [
        (Preset::P1, 0),
        (Preset::P4, 2),
        (Preset::P6, 1),
        (Preset::P7, 3),
    ] {
        let mut c = config();
        c.preset = preset;
        c.b_frames = Some(b_frames);
        c.gop_length = Some(17);
        c.output_delay = Some(0);
        let reference = encode(&c, &clip).expect("reference");
        assert_eq!(reference.len(), FRAMES);
        for delay in [1, 2, 3, 7, Config::MAX_OUTPUT_DELAY] {
            let what = format!("{} with {b_frames} B-frames, delay {delay}", preset.name());
            c.output_delay = Some(delay);
            let mut encoder = Encoder::new(&c).expect("encoder");
            assert_eq!(encoder.output_delay(), delay as usize, "{what}");
            let mut packets = Vec::new();
            for (i, data) in clip.iter().enumerate() {
                let mut frame =
                    Frame::from_nv12(data, WIDTH, HEIGHT, 100 + i as u64).expect("frame");
                frame.duration = 1;
                encoder
                    .send_frame(&frame)
                    .unwrap_or_else(|e| panic!("{what}: send {i}: {e}"));
                while let Some(p) = encoder
                    .receive_packet()
                    .unwrap_or_else(|e| panic!("{what}: receive after frame {i}: {e}"))
                {
                    packets.push(p);
                }
                let held = encoder.frames_sent() - encoder.packets_received();
                assert!(
                    held >= delay.min(i as u32 + 1),
                    "{what}: {held} held after frame {i}"
                );
                if b_frames == 0 && preset == Preset::P1 {
                    // Nothing else holds frames back: exactly the delay.
                    assert_eq!(held, delay.min(i as u32 + 1), "{what}: frame {i}");
                }
            }
            encoder.finish().expect("finish");
            while let Some(p) = encoder.receive_packet().expect("drain") {
                packets.push(p);
            }
            assert_eq!(describe(&packets), describe(&reference), "{what}");
            assert!(stream(&packets) == stream(&reference), "{what}: bytes");
        }
    }
}

/// A caller who never collects packets is told so, loses nothing, and gets
/// the same stream once it does collect.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_full_queue_is_an_error_not_a_loss() {
    let clip = clip(FRAMES);
    let reference = stream(&encode(&config(), &clip).expect("reference"));

    // No output delay: draining then empties the encoder, which makes the
    // arithmetic below exact.
    let mut undelayed = config();
    undelayed.output_delay = Some(0);
    let mut encoder = Encoder::new(&undelayed).expect("encoder");
    let capacity = encoder.free_slots();
    assert!(capacity >= 2);
    let mut packets = Vec::new();
    let mut refusals = 0;
    for (i, data) in clip.iter().enumerate() {
        let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, 100 + i as u64).expect("frame");
        frame.duration = 1;
        match encoder.send_frame(&frame) {
            Ok(()) => {}
            Err(Error::QueueFull) => {
                refusals += 1;
                assert_eq!(encoder.free_slots(), 0);
                assert_eq!(i % capacity, 0, "full exactly every `capacity` frames");
                while let Some(p) = encoder.receive_packet().expect("receive") {
                    packets.push(p);
                }
                assert_eq!(encoder.free_slots(), capacity);
                encoder.send_frame(&frame).expect("room again");
            }
            Err(e) => panic!("{e}"),
        }
    }
    encoder.finish().expect("finish");
    while let Some(p) = encoder.receive_packet().expect("drain") {
        packets.push(p);
    }
    assert_eq!(refusals, (FRAMES - 1) / capacity);
    assert_eq!(
        (encoder.frames_sent(), encoder.packets_received()),
        (30, 30)
    );
    assert!(stream(&packets) == reference);
    // Finished: no more frames, and `finish` again is harmless.
    let frame = Frame::from_nv12(&clip[0], WIDTH, HEIGHT, 0).expect("frame");
    assert!(matches!(
        encoder.send_frame(&frame),
        Err(Error::InvalidCall { .. })
    ));
    assert_eq!(encoder.finish(), Ok(()));
    assert_eq!(encoder.receive_packet().expect("empty"), None);
}

/// The scenario that used to kill the process: with B-frames the driver
/// keeps a frame back, and the encoder is dropped while it does, without
/// `finish`. Releasing the buffers of a frame the driver still held was a
/// use-after-free inside the driver (SIGSEGV in `nvEncDestroyEncoder`).
/// The encoder now flushes the driver before it releases anything held.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn dropping_with_frames_held_by_the_driver() {
    let clip = clip(6);
    for (b_frames, frames) in [(2, 2), (2, 3), (3, 4), (4, 6), (1, 2)] {
        let mut c = config();
        c.b_frames = Some(b_frames);
        c.gop_length = Some(30);
        let mut encoder = Encoder::new(&c).expect("encoder");
        let mut received = 0;
        for data in clip.iter().take(frames) {
            let frame = Frame::from_nv12(data, WIDTH, HEIGHT, 0).expect("frame");
            encoder.send_frame(&frame).expect("send");
            received += usize::from(encoder.receive_packet().expect("receive").is_some());
        }
        // The point of the test: the driver is holding at least one frame.
        assert!(
            received < frames,
            "{b_frames} B-frames: nothing was held back"
        );
        drop(encoder);
    }
}

/// Drops encoders at random points of random streams: any number of
/// B-frames, any output delay, any number of frames sent, packets collected or not, finished
/// or not, drained or not. No sequence of safe calls followed by a drop may
/// crash, and an encoder made afterwards must still give the reference
/// bytes. `NVENC_STRESS` sets the number of rounds (default 60).
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn dropping_at_random_points_never_crashes() {
    let rounds: u32 = std::env::var("NVENC_STRESS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let clip = clip(FRAMES);
    let reference = stream(&encode(&config(), &clip).expect("reference"));
    let mut seed = 0x9E37_79B9u32;
    let mut next = |bound: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % bound
    };
    let mut held_drops = 0;
    for round in 0..rounds {
        let mut c = config();
        let b_frames = next(5);
        c.b_frames = Some(b_frames);
        // The driver wants a GOP longer than one P distance.
        c.gop_length = Some(b_frames + 2 + next(40));
        let frames = next(14) as usize;
        let receive_one_in = 1 + next(4);
        // Any output delay: it decides how many announced pictures are
        // still unread when the encoder goes.
        c.output_delay = Some(next(5));
        let mut encoder = Encoder::new(&c).expect("encoder");
        let (mut sent, mut received) = (0u32, 0u32);
        for data in clip.iter().take(frames) {
            let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, u64::from(sent)).expect("frame");
            frame.force_keyframe = next(9) == 0;
            match encoder.send_frame(&frame) {
                Ok(()) => sent += 1,
                Err(Error::QueueFull) => {
                    received += u32::from(encoder.receive_packet().expect("receive").is_some());
                }
                Err(e) => panic!("round {round}: {e}"),
            }
            if next(receive_one_in) == 0 {
                received += u32::from(encoder.receive_packet().expect("receive").is_some());
            }
        }
        if next(3) == 0 {
            encoder.finish().expect("finish");
            for _ in 0..next(16) {
                received += u32::from(encoder.receive_packet().expect("drain").is_some());
            }
        }
        assert!(received <= sent, "round {round}: more packets than frames");
        held_drops += u32::from(received < sent);
        drop(encoder);
        if round % 15 == 14 {
            assert!(
                stream(&encode(&config(), &clip).expect("after drops")) == reference,
                "round {round}: the encoder after the drops differs"
            );
        }
    }
    println!("{rounds} rounds, {held_drops} dropped with frames not yet received");
    assert!(
        held_drops > rounds / 4,
        "the rounds did not exercise held frames"
    );
}

/// Dropping an encoder that still holds frames (mapped inputs, pending
/// outputs) releases everything; the next encoder is unaffected.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn dropping_mid_stream_releases_everything() {
    let clip = clip(FRAMES);
    let reference = stream(&encode(&config(), &clip).expect("reference"));
    for round in 0..20 {
        let mut c = config();
        c.b_frames = Some(if round % 2 == 0 { 2 } else { 0 });
        let mut encoder = Encoder::new(&c).expect("encoder");
        for data in clip.iter().take(1 + round % 4) {
            let frame = Frame::from_nv12(data, WIDTH, HEIGHT, 0).expect("frame");
            encoder.send_frame(&frame).expect("send");
        }
        // No `finish`, no `receive_packet`.
    }
    assert!(stream(&encode(&config(), &clip).expect("after")) == reference);
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn bad_input_is_a_typed_error() {
    let clip = clip(1);
    // No output delay, so that the good frame's packet comes straight back.
    let mut undelayed = config();
    undelayed.output_delay = Some(0);
    let mut encoder = Encoder::new(&undelayed).expect("encoder");
    let good = Frame::from_nv12(&clip[0], WIDTH, HEIGHT, 0).expect("frame");

    let mut short = good;
    short.y = &good.y[..good.y.len() - 1];
    assert!(matches!(
        encoder.send_frame(&short),
        Err(Error::InvalidFrame { .. })
    ));
    let mut narrow = good;
    narrow.uv_stride = WIDTH as usize - 2;
    assert!(matches!(
        encoder.send_frame(&narrow),
        Err(Error::InvalidFrame { .. })
    ));
    let mut wide = good;
    wide.y_stride = WIDTH as usize + 16;
    assert!(matches!(
        encoder.send_frame(&wide),
        Err(Error::InvalidFrame { .. })
    ));
    // None of the refusals used up a surface or counted as a frame.
    assert_eq!(encoder.frames_sent(), 0);
    let free = encoder.free_slots();
    assert!(encoder.encode(&good).expect("good frame").is_some());
    assert_eq!(encoder.free_slots(), free);

    // Configurations this GPU cannot do.
    let mut tiny = Config::h264(64, 64);
    tiny.b_frames = Some(0);
    assert!(matches!(
        Encoder::new(&tiny),
        Err(Error::UnsupportedConfig { .. })
    ));
    let mut many_b = config();
    many_b.gop_length = Some(250);
    many_b.b_frames = Some(64);
    assert!(matches!(
        Encoder::new(&many_b),
        Err(Error::UnsupportedConfig { .. })
    ));
    // And one no GPU can do.
    let mut odd = config();
    odd.width = 641;
    assert!(matches!(
        Encoder::new(&odd),
        Err(Error::InvalidConfig { .. })
    ));
    let mut no_gpu = config();
    no_gpu.device = 63;
    assert!(matches!(Encoder::new(&no_gpu), Err(Error::Cuda { .. })));
}

/// `Encoder: Send`: built on one thread, fed on a second, drained on a
/// third, with no context left current anywhere in between.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn an_encoder_moves_between_threads() {
    let clip = Arc::new(clip(FRAMES));
    let reference = stream(&encode(&config(), &clip).expect("reference"));

    let mut encoder = std::thread::spawn(|| Encoder::new(&config()).expect("encoder"))
        .join()
        .expect("builder thread");
    let fed = Arc::clone(&clip);
    let (mut encoder, mut packets) = std::thread::spawn(move || {
        let mut packets = Vec::new();
        for (i, data) in fed.iter().enumerate() {
            let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, 100 + i as u64).expect("frame");
            frame.duration = 1;
            packets.extend(encoder.encode(&frame).expect("encode"));
        }
        (encoder, packets)
    })
    .join()
    .expect("feeder thread");
    encoder.finish().expect("finish");
    while let Some(p) = encoder.receive_packet().expect("drain") {
        packets.push(p);
    }
    std::thread::spawn(move || drop(encoder))
        .join()
        .expect("dropper thread");
    assert!(stream(&packets) == reference);
}

/// `Driver: Sync` and `CudaContext: Sync`: several encoders on several
/// threads share one driver and one context, each with its own session, and
/// each produces the reference stream.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn encoders_on_several_threads_share_a_driver_and_a_context() {
    let clip = Arc::new(clip(FRAMES));
    let reference = Arc::new(stream(&encode(&config(), &clip).expect("reference")));
    let driver = Arc::new(Driver::load().expect("driver"));
    let cuda = Arc::new(CudaContext::create(0).expect("context"));

    let workers: Vec<_> = (0..3)
        .map(|_| {
            let (driver, cuda) = (Arc::clone(&driver), Arc::clone(&cuda));
            let (clip, reference) = (Arc::clone(&clip), Arc::clone(&reference));
            std::thread::spawn(move || {
                for _ in 0..3 {
                    let session =
                        Session::open(Arc::clone(&driver), Arc::clone(&cuda)).expect("session");
                    let mut encoder = Encoder::with_session(session, &config()).expect("encoder");
                    let packets = encode_with(&mut encoder, &clip).expect("encode");
                    assert!(stream(&packets) == *reference);
                }
            })
        })
        .collect();
    for w in workers {
        w.join().expect("worker");
    }
    // The context is still usable from this thread afterwards.
    let (free, total) = cuda.memory_info().expect("memory info");
    assert!(free <= total && total > 0);
}

/// The negative controls: one deliberate mistake at a time in what is sent
/// to the driver. Each must end in a typed error or in a stream whose
/// quality gate fails. A control that passed the gates would mean the gates
/// cannot see that mistake.
#[cfg(feature = "fault-injection")]
mod negative_controls {
    use super::*;
    use rusty_nvenc::{Fault, Status};

    // The numbers of `Passed` are only ever printed, through `Debug`.
    #[allow(dead_code)]
    #[derive(Debug)]
    enum Outcome {
        TypedError(Error),
        QualityCollapse { luma: f64, chroma: f64 },
        Passed { luma: f64, chroma: f64 },
    }

    fn run(fault: Fault) -> Outcome {
        let clip = clip(6);
        let mut c = config();
        c.fault = Some(fault);
        match encode(&c, &clip) {
            Err(e) => Outcome::TypedError(e),
            Ok(packets) => {
                let (decoded, luma, chroma) = decode_and_score(&stream(&packets), &clip);
                assert_eq!(decoded, 6);
                if luma < FLOOR_DB || chroma < FLOOR_DB {
                    Outcome::QualityCollapse { luma, chroma }
                } else {
                    Outcome::Passed { luma, chroma }
                }
            }
        }
    }

    /// Whether `e` is the driver refusing a struct version in `call`.
    fn is_invalid_version(e: &Error, call: &str) -> bool {
        matches!(e, Error::Driver { call: c, status, .. }
            if *c == call && *status == Status(abi::NV_ENC_ERR_INVALID_VERSION))
    }

    /// A struct version without the header's marker bits, with another API
    /// version, or zero, is refused by name.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_wrong_struct_version_is_a_typed_error() {
        let init = abi::NV_ENC_INITIALIZE_PARAMS_VER;
        let pic = abi::NV_ENC_PIC_PARAMS_VER;
        let cases = [
            (Fault::InitializeParamsVersion(0), "nvEncInitializeEncoder"),
            (
                Fault::InitializeParamsVersion(init & !(1 << 31)),
                "nvEncInitializeEncoder",
            ),
            (
                Fault::InitializeParamsVersion(init ^ (1 << 24)),
                "nvEncInitializeEncoder",
            ),
            (
                Fault::InitializeParamsVersion(init ^ 1),
                "nvEncInitializeEncoder",
            ),
            (
                Fault::InitializeParamsVersion(init | (0x3f << 16)),
                "nvEncInitializeEncoder",
            ),
            (Fault::ConfigVersion(0), "nvEncInitializeEncoder"),
            (
                Fault::ConfigVersion(abi::NV_ENC_CONFIG_VER & !(1 << 31)),
                "nvEncInitializeEncoder",
            ),
            (Fault::PicParamsVersion(0), "nvEncEncodePicture"),
            (
                Fault::PicParamsVersion(pic & !(1 << 31)),
                "nvEncEncodePicture",
            ),
            (Fault::PicParamsVersion(pic ^ 1), "nvEncEncodePicture"),
        ];
        for (fault, call) in cases {
            match run(fault) {
                Outcome::TypedError(e) => {
                    println!("{fault:?}: {e}");
                    assert!(is_invalid_version(&e, call), "{fault:?}: {e:?}");
                }
                other => panic!("{fault:?} was not refused: {other:?}"),
            }
        }
    }

    /// What the driver does NOT refuse: a struct revision one away from the
    /// right one. This driver (API 13.1) takes revisions 5 and 7 of the
    /// initialise and picture structs where 12.1 says 6, and encodes
    /// normally. So the driver's version check is not a layout check: the
    /// layout proof in `abi::layout` is the only thing that is.
    ///
    /// This test records the behaviour; it fails if a driver starts
    /// refusing, which would be worth knowing too.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_neighbouring_struct_revision_is_accepted_by_this_driver() {
        for fault in [
            Fault::InitializeParamsVersion(abi::NV_ENC_INITIALIZE_PARAMS_VER + (1 << 16)),
            Fault::InitializeParamsVersion(abi::NV_ENC_INITIALIZE_PARAMS_VER - (1 << 16)),
            Fault::PicParamsVersion(abi::NV_ENC_PIC_PARAMS_VER + (1 << 16)),
        ] {
            let outcome = run(fault);
            println!("{fault:?}: {outcome:?}");
            assert!(
                matches!(outcome, Outcome::Passed { .. }),
                "{fault:?}: {outcome:?}"
            );
        }
    }

    /// A wrong pitch or a wrong plane layout at registration is either
    /// refused or wrecks the picture, and the PSNR gate sees it.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_wrong_pitch_or_layout_cannot_pass_the_quality_gate() {
        let pitch = Encoder::new(&config()).expect("encoder").input_pitch();
        println!("real surface pitch for width {WIDTH}: {pitch}");
        assert!(
            pitch > WIDTH,
            "this control needs a pitch wider than the frame"
        );
        for fault in [
            // The frame width instead of the real pitch: the classic mistake.
            Fault::RegisterPitch(WIDTH),
            Fault::RegisterPitch(pitch / 2),
            Fault::RegisterPitch(pitch + 64),
            Fault::RegisterAsIyuv,
        ] {
            let outcome = run(fault);
            println!("{fault:?}: {outcome:?}");
            match outcome {
                Outcome::TypedError(_) => {}
                Outcome::QualityCollapse { luma, chroma } => {
                    assert!(luma.min(chroma) < 20.0, "{fault:?}: not a clear collapse");
                }
                Outcome::Passed { .. } => panic!("{fault:?} passed the quality gate"),
            }
        }
        // Luma alone would not have caught the plane layout: the luma plane
        // of NV12 and of IYUV is the same. The gate is per plane for this.
        match run(Fault::RegisterAsIyuv) {
            Outcome::QualityCollapse { luma, chroma } => {
                assert!(luma >= FLOOR_DB && chroma < 20.0, "{luma} {chroma}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// `inputPitch` of the per-picture parameters is not load-bearing for a
    /// registered CUDA surface: the driver uses the pitch given at
    /// registration. Recorded so that nobody relies on it as a check.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn the_per_picture_pitch_is_ignored_for_registered_surfaces() {
        let clip = clip(6);
        let reference = stream(&encode(&config(), &clip).expect("reference"));
        for pitch in [WIDTH, 4096] {
            let mut c = config();
            c.fault = Some(Fault::PicParamsPitch(pitch));
            assert!(
                stream(&encode(&c, &clip).expect("encode")) == reference,
                "{pitch}"
            );
        }
    }
}
