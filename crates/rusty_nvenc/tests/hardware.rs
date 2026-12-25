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

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::sync::Arc;

use rusty_nvenc::abi;
use rusty_nvenc::{
    Bitrate, BufferFormat, Codec, Config, CudaContext, Driver, Encoder, EntropyCoding, Error,
    Frame, Packet, PictureType, PixelFormat, Preset, Profile, RateControl, Sample, Session,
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

/// The same settings for HEVC.
fn hevc_config() -> Config {
    let mut c = Config::hevc(WIDTH, HEIGHT);
    c.rate_control = RateControl::const_qp(22);
    c.gop_length = Some(10);
    c.b_frames = Some(0);
    c
}

/// The same settings for HEVC Main 10 from P010 frames.
fn main10_config() -> Config {
    let mut c = hevc_config();
    c.pixel_format = PixelFormat::P010;
    c
}

/// The clip at 10 bits, in P010: each 8-bit sample becomes the top eight of
/// ten bits, and the two below carry deterministic noise, so the low bits
/// hold content an 8-bit path would lose.
fn clip10(frames: usize) -> Vec<Vec<u16>> {
    let mut seed = 0x2468_ACE1u32;
    clip(frames)
        .into_iter()
        .map(|f| {
            f.into_iter()
                .map(|v| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let ten = (u16::from(v) << 2) | (seed >> 30) as u16;
                    ten << 6
                })
                .collect()
        })
        .collect()
}

/// A frame over one tight NV12 or P010 picture of the test size.
fn frame_of<S: Sample>(data: &[S], pts: u64) -> Frame<'_, S> {
    let luma = (WIDTH * HEIGHT) as usize;
    Frame {
        y: &data[..luma],
        y_stride: WIDTH as usize,
        uv: &data[luma..],
        uv_stride: WIDTH as usize,
        pts,
        duration: 1,
        force_keyframe: false,
    }
}

/// [`encode_with`] for frames of either sample type.
fn encode_any<S: Sample>(encoder: &mut Encoder, clip: &[Vec<S>]) -> Result<Vec<Packet>, Error> {
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        if let Some(p) = encoder.encode(&frame_of(data, 100 + i as u64))? {
            packets.push(p);
        }
    }
    encoder.finish()?;
    while let Some(p) = encoder.receive_packet()? {
        packets.push(p);
    }
    Ok(packets)
}

/// PSNR of two planes of `bits`-bit samples.
fn psnr_bits(a: &[u16], b: &[u16], bits: u32) -> f64 {
    assert_eq!(a.len(), b.len());
    let sse: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum();
    if sse == 0.0 {
        return f64::INFINITY;
    }
    let peak = f64::from((1u32 << bits) - 1);
    10.0 * (peak * peak * a.len() as f64 / sse).log10()
}

/// Decodes an HEVC stream with our own HEVC decoder and returns the number
/// of pictures, their bit depth, and the worst per-frame PSNR against the
/// source for luma and for chroma. `source` holds plain sample values (8-bit,
/// or 10-bit already shifted down from P010), NV12 layout.
fn hevc_decode_and_score(stream: &[u8], source: &[Vec<u16>]) -> (usize, u8, f64, f64) {
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut decoder = rusty_h265::Decoder::new();
    decoder
        .push_annexb(stream, None)
        .expect("rusty_h265 decodes the stream");
    decoder.flush();
    let (mut n, mut depth) = (0usize, 0u8);
    let (mut luma, mut chroma) = (f64::INFINITY, f64::INFINITY);
    while let Ok(f) = decoder.next_frame() {
        let src = &source[n];
        assert_eq!((f.width, f.height), (w, h));
        depth = f.bit_depth();
        let bits = u32::from(depth);
        let p = &f.picture;
        let (cx, cy, _, _) = p.crop;
        let plane = |k: usize, pw: usize, ph: usize, x0: usize, y0: usize| -> Vec<u16> {
            let pl = &p.planes[k];
            (0..ph)
                .flat_map(|y| pl.data[(y0 + y) * pl.stride + x0..][..pw].to_vec())
                .collect()
        };
        luma = luma.min(psnr_bits(&src[..w * h], &plane(0, w, h, cx, cy), bits));
        let (u, v): (Vec<u16>, Vec<u16>) =
            src[w * h..].chunks_exact(2).map(|q| (q[0], q[1])).unzip();
        let du = plane(1, w / 2, h / 2, cx / 2, cy / 2);
        let dv = plane(2, w / 2, h / 2, cx / 2, cy / 2);
        chroma = chroma
            .min(psnr_bits(&u, &du, bits))
            .min(psnr_bits(&v, &dv, bits));
        n += 1;
    }
    (n, depth, luma, chroma)
}

/// The 8-bit clip as plain sample values.
fn widen(clip: &[Vec<u8>]) -> Vec<Vec<u16>> {
    clip.iter()
        .map(|f| f.iter().map(|&v| u16::from(v)).collect())
        .collect()
}

/// The P010 clip as its 10-bit sample values.
fn ten_bits(clip: &[Vec<u16>]) -> Vec<Vec<u16>> {
    clip.iter()
        .map(|f| f.iter().map(|&v| v >> 6).collect())
        .collect()
}

/// The HEVC NAL unit types in an Annex B buffer.
fn hevc_nal_types(data: &[u8]) -> Vec<u8> {
    data.windows(4)
        .filter(|w| w[..3] == [0, 0, 1])
        .map(|w| (w[3] >> 1) & 0x3f)
        .collect()
}

/// HEVC NAL unit types: IDR (with and without leading pictures), VPS, SPS.
const HEVC_IDR: [u8; 2] = [19, 20];
const HEVC_VPS: u8 = 32;
const HEVC_SPS: u8 = 33;

/// The general_profile_idc of the first HEVC SPS in a stream.
fn hevc_profile_idc(data: &[u8]) -> u8 {
    let at = data
        .windows(4)
        .position(|w| w[..3] == [0, 0, 1] && (w[3] >> 1) & 0x3f == HEVC_SPS)
        .expect("SPS");
    // Start code, two header bytes, the VPS id / sub-layer byte, then
    // profile_space(2) tier(1) profile_idc(5).
    data[at + 3 + 3] & 0x1f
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
    let hevc = session.capabilities(Codec::Hevc).expect("HEVC");
    assert!(hevc.profiles.contains(&Profile::HevcMain));
    assert!(hevc.profiles.contains(&Profile::HevcMain10));
    assert!(hevc.supports_10bit());
    assert!(hevc.max_b_frames() >= 1, "this GPU has HEVC B-frames");
    for caps in [&h264, &hevc] {
        // The reported minimum is exclusive for both codecs (plan section 14).
        let (w, h) = (caps.min_width(), caps.min_height());
        assert!(!caps.supports_size(w, h + 1) && !caps.supports_size(w + 1, h));
        assert!(caps.supports_size(w + 1, h + 1));
    }
    // AV1 is RTX 40 series and later; this dev GPU (RTX 4060) has it.
    if codecs.contains(&Codec::Av1) {
        let av1 = session.capabilities(Codec::Av1).expect("AV1");
        assert!(av1.profiles.contains(&Profile::Av1Main));
        assert!(av1.supports_10bit());
        // The driver takes 130x66, whatever minimum it reports (plan 15.4).
        assert!(av1.min_width() >= 130 && av1.min_height() >= 66);
        assert!(av1.supports_size(130, 66));
        assert!(!av1.supports_size(129, 66) && !av1.supports_size(130, 65));
        assert!(av1.max_b_frames_flat_gop() <= 7);
    }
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

/// Pictures that code larger than a raw frame (full-range noise at QP 10,
/// at 1080p) come out whole and decode, for H.264 and HEVC.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn pictures_larger_than_a_raw_frame_come_out_whole() {
    let (w, h) = (1920u32, 1080u32);
    let raw = (w * h * 3 / 2) as usize;
    let mut seed = 0x9e37_79b9u32;
    let frames: Vec<Vec<u8>> = (0..4)
        .map(|_| {
            (0..raw)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    (seed >> 24) as u8
                })
                .collect()
        })
        .collect();
    let mut h264 = Config::h264(w, h);
    h264.rate_control = RateControl::const_qp(10);
    let mut hevc = Config::hevc(w, h);
    hevc.rate_control = RateControl::const_qp(10);
    for (name, mut config) in [("h264", h264), ("hevc", hevc)] {
        config.gop_length = Some(30);
        config.b_frames = Some(0);
        let mut encoder = Encoder::new(&config).expect("encoder");
        let mut packets = Vec::new();
        for (i, data) in frames.iter().enumerate() {
            let frame = Frame::from_nv12(data, w, h, i as u64).expect("frame");
            if let Some(p) = encoder.encode(&frame).expect("encode") {
                packets.push(p);
            }
        }
        encoder.finish().expect("finish");
        while let Some(p) = encoder.receive_packet().expect("drain") {
            packets.push(p);
        }
        assert_eq!(packets.len(), frames.len(), "{name}");
        let largest = packets.iter().map(|p| p.data.len()).max().unwrap_or(0);
        assert!(
            largest > raw,
            "{name}: the test must reach pictures over one raw frame ({largest} <= {raw})"
        );
        if name == "h264" {
            // A cut-short picture still decodes without an error, with the
            // missing part concealed, so the check is the pixels: at QP 10
            // every picture must match its source closely.
            let decoded = rusty_h264::Decoder::new()
                .decode_stream(&stream(&packets))
                .expect("rusty_h264 decodes the oversized pictures");
            assert_eq!(decoded.len(), frames.len());
            let luma = (w * h) as usize;
            for (i, (f, src)) in decoded.iter().zip(&frames).enumerate() {
                let y = psnr(&src[..luma], &f.y);
                assert!(
                    y > 30.0,
                    "h264 picture {i}: luma PSNR {y:.2} dB, the picture is not whole"
                );
            }
        }
    }
}

/// `receive_packet_with` lends exactly the packets `receive_packet` hands
/// out: same bytes, same timestamps and metadata, same order, for each
/// codec with B-frames (decode timestamps differ from presentation ones).
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn borrowed_packets_are_the_owned_packets() {
    type Meta = (Vec<u8>, u64, i64, u64, bool, PictureType, u32, u32);
    let clip = clip(FRAMES);
    let mut h264 = config();
    h264.b_frames = Some(2);
    let mut hevc = hevc_config();
    hevc.b_frames = Some(2);
    let mut av1 = av1_config();
    av1.b_frames = Some(2);
    for (name, config) in [("h264", h264), ("hevc", hevc), ("av1", av1)] {
        let owned: Vec<Meta> = encode(&config, &clip)
            .expect("owned encode")
            .into_iter()
            .map(|p| {
                let meta = (
                    p.pts,
                    p.dts,
                    p.duration,
                    p.keyframe,
                    p.picture_type,
                    p.frame_index,
                    p.average_qp,
                );
                (
                    p.data, meta.0, meta.1, meta.2, meta.3, meta.4, meta.5, meta.6,
                )
            })
            .collect();
        let mut encoder = Encoder::new(&config).expect("encoder");
        let lend = |p: rusty_nvenc::PacketRef<'_>| -> Meta {
            (
                p.data.to_vec(),
                p.pts,
                p.dts,
                p.duration,
                p.keyframe,
                p.picture_type,
                p.frame_index,
                p.average_qp,
            )
        };
        let mut borrowed = Vec::new();
        for (i, data) in clip.iter().enumerate() {
            let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, 100 + i as u64).expect("frame");
            frame.duration = 1;
            encoder.send_frame(&frame).expect("send");
            if let Some(m) = encoder.receive_packet_with(lend).expect("receive") {
                borrowed.push(m);
            }
        }
        encoder.finish().expect("finish");
        while let Some(m) = encoder.receive_packet_with(lend).expect("drain") {
            borrowed.push(m);
        }
        assert_eq!(owned.len(), FRAMES, "{name}: one packet per frame");
        assert!(
            owned == borrowed,
            "{name}: borrowed packets differ from owned ones"
        );
    }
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
    let clip8 = clip(6);
    let clip10 = clip10(6);
    for base in [
        config(),
        hevc_config(),
        main10_config(),
        av1_config(),
        av1_10bit_config(),
    ] {
        for (b_frames, frames) in [(2, 2), (2, 3), (3, 4), (4, 6), (1, 2)] {
            let mut c = base.clone();
            c.b_frames = Some(b_frames);
            c.gop_length = Some(30);
            let mut encoder = Encoder::new(&c).expect("encoder");
            let mut received = 0;
            for i in 0..frames {
                if c.pixel_format == PixelFormat::P010 {
                    encoder.send_frame(&frame_of(&clip10[i], 0)).expect("send");
                } else {
                    encoder.send_frame(&frame_of(&clip8[i], 0)).expect("send");
                }
                received += usize::from(encoder.receive_packet().expect("receive").is_some());
            }
            // The point of the test: the driver is holding at least one frame.
            assert!(
                received < frames,
                "{} {:?}, {b_frames} B-frames: nothing was held back",
                c.codec,
                c.pixel_format
            );
            drop(encoder);
        }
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
    let clip10 = clip10(FRAMES);
    let reference = stream(&encode(&config(), &clip).expect("reference"));
    let hevc_reference = stream(
        &encode_any(
            &mut Encoder::new(&main10_config()).expect("encoder"),
            &clip10,
        )
        .expect("HEVC reference"),
    );
    let mut av1_held = av1_10bit_config();
    av1_held.b_frames = Some(3);
    av1_held.gop_length = Some(30);
    let av1_reference = stream(
        &encode_any(&mut Encoder::new(&av1_held).expect("encoder"), &clip10)
            .expect("AV1 reference"),
    );
    let mut seed = 0x9E37_79B9u32;
    let mut next = |bound: u32| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) % bound
    };
    let mut held_drops = 0;
    let mut per_kind = [0u32; 5];
    for round in 0..rounds {
        // H.264, HEVC Main, HEVC Main 10, AV1 8-bit or AV1 10-bit, at random.
        let kind = next(5) as usize;
        per_kind[kind] += 1;
        let mut c = [
            config(),
            hevc_config(),
            main10_config(),
            av1_config(),
            av1_10bit_config(),
        ][kind]
            .clone();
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
        for i in 0..frames {
            let force_keyframe = next(9) == 0;
            let result = if c.pixel_format == PixelFormat::P010 {
                let mut frame = frame_of(&clip10[i], u64::from(sent));
                frame.force_keyframe = force_keyframe;
                encoder.send_frame(&frame)
            } else {
                let mut frame = frame_of(&clip[i], u64::from(sent));
                frame.force_keyframe = force_keyframe;
                encoder.send_frame(&frame)
            };
            match result {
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
            let mut after = Encoder::new(&main10_config()).expect("encoder");
            assert!(
                stream(&encode_any(&mut after, &clip10).expect("after drops")) == hevc_reference,
                "round {round}: the HEVC encoder after the drops differs"
            );
            let mut after = Encoder::new(&av1_held).expect("encoder");
            assert!(
                stream(&encode_any(&mut after, &clip10).expect("after drops")) == av1_reference,
                "round {round}: the AV1 encoder after the drops differs"
            );
        }
    }
    println!(
        "{rounds} rounds ({} H.264, {} HEVC Main, {} HEVC Main 10, {} AV1 8-bit, {} AV1 10-bit), {held_drops} dropped with frames not yet received",
        per_kind[0], per_kind[1], per_kind[2], per_kind[3], per_kind[4]
    );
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
        let mut c = match round % 3 {
            2 => hevc_config(),
            1 => av1_config(),
            _ => config(),
        };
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

    /// The struct version checks hold for an HEVC session as well, 8-bit
    /// and 10-bit.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_wrong_struct_version_is_a_typed_error_for_hevc() {
        let clip8 = clip(6);
        let clip10 = clip10(6);
        for base in [hevc_config(), main10_config()] {
            for (fault, call) in [
                (Fault::InitializeParamsVersion(0), "nvEncInitializeEncoder"),
                (
                    Fault::ConfigVersion(abi::NV_ENC_CONFIG_VER & !(1 << 31)),
                    "nvEncInitializeEncoder",
                ),
                (
                    Fault::PicParamsVersion(abi::NV_ENC_PIC_PARAMS_VER ^ 1),
                    "nvEncEncodePicture",
                ),
            ] {
                let mut c = base.clone();
                c.fault = Some(fault);
                let result = Encoder::new(&c).and_then(|mut e| {
                    if c.pixel_format == PixelFormat::P010 {
                        encode_any(&mut e, &clip10)
                    } else {
                        encode_any(&mut e, &clip8)
                    }
                });
                match result {
                    Err(e) => {
                        println!("HEVC {:?} {fault:?}: {e}", c.pixel_format);
                        assert!(is_invalid_version(&e, call), "{fault:?}: {e:?}");
                    }
                    Ok(_) => panic!("HEVC {:?} {fault:?} was not refused", c.pixel_format),
                }
            }
        }
    }

    /// A bit depth in the HEVC configuration that is not the input's: each
    /// one ends in a typed error or a stream the 10-bit quality gate fails,
    /// never in a stream that passes. Recorded per case, because what the
    /// driver does with each is not documented.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_wrong_hevc_bit_depth_cannot_pass() {
        let clip8 = clip(6);
        let clip10 = clip10(6);
        for (ten, depth_minus_8) in [(true, 0), (false, 2), (true, 1), (true, 4), (false, 7)] {
            let mut c = if ten { main10_config() } else { hevc_config() };
            c.fault = Some(Fault::HevcBitDepthMinus8(depth_minus_8));
            let result = Encoder::new(&c).and_then(|mut e| {
                if ten {
                    encode_any(&mut e, &clip10)
                } else {
                    encode_any(&mut e, &clip8)
                }
            });
            let what = format!(
                "{}-bit input, pixelBitDepthMinus8 {depth_minus_8}",
                if ten { 10 } else { 8 }
            );
            match result {
                Err(e) => println!("{what}: typed error: {e}"),
                Ok(packets) => {
                    let data = stream(&packets);
                    let mut decoder = rusty_h265::Decoder::new();
                    let decoded = decoder.push_annexb(&data, None);
                    decoder.flush();
                    let depth = decoder.next_frame().map(|f| f.bit_depth()).ok();
                    let (n, depth2, luma, chroma) = if decoded.is_ok() && depth.is_some() {
                        let source = if ten {
                            ten_bits(&clip10)
                        } else {
                            widen(&clip8)
                        };
                        let r = std::panic::catch_unwind(|| hevc_decode_and_score(&data, &source));
                        r.unwrap_or((0, 0, 0.0, 0.0))
                    } else {
                        (0, 0, 0.0, 0.0)
                    };
                    let want = if ten { 10 } else { 8 };
                    println!("{what}: encoded; decoded {n} pictures at {depth2} bits, PSNR {luma:.2} / {chroma:.2} dB");
                    assert!(
                        depth2 != want || luma < FLOOR_DB || chroma < FLOOR_DB,
                        "{what}: passed the gates"
                    );
                }
            }
        }
    }

    /// The struct version checks hold for an AV1 session, 8-bit and 10-bit.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_wrong_struct_version_is_a_typed_error_for_av1() {
        let clip8 = clip(6);
        let clip10 = clip10(6);
        for base in [av1_config(), av1_10bit_config()] {
            for (fault, call) in [
                (Fault::InitializeParamsVersion(0), "nvEncInitializeEncoder"),
                (
                    Fault::ConfigVersion(abi::NV_ENC_CONFIG_VER & !(1 << 31)),
                    "nvEncInitializeEncoder",
                ),
                (
                    Fault::PicParamsVersion(abi::NV_ENC_PIC_PARAMS_VER ^ 1),
                    "nvEncEncodePicture",
                ),
            ] {
                let mut c = base.clone();
                c.fault = Some(fault);
                let result = Encoder::new(&c).and_then(|mut e| {
                    if c.pixel_format == PixelFormat::P010 {
                        encode_any(&mut e, &clip10)
                    } else {
                        encode_any(&mut e, &clip8)
                    }
                });
                match result {
                    Err(e) => {
                        println!("AV1 {:?} {fault:?}: {e}", c.pixel_format);
                        assert!(is_invalid_version(&e, call), "{fault:?}: {e:?}");
                    }
                    Ok(_) => panic!("AV1 {:?} {fault:?} was not refused", c.pixel_format),
                }
            }
        }
    }

    /// An input bit depth in the AV1 configuration that is not the
    /// surfaces': each one ends in a typed error or a stream the quality
    /// gate fails, never in a stream that passes. Recorded per case.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn a_wrong_av1_input_bit_depth_cannot_pass() {
        let clip8 = clip(6);
        let clip10 = clip10(6);
        for (ten, depth_minus_8) in [(true, 0), (false, 2), (true, 1), (true, 4), (false, 7)] {
            let mut c = if ten {
                av1_10bit_config()
            } else {
                av1_config()
            };
            c.fault = Some(Fault::Av1InputBitDepthMinus8(depth_minus_8));
            let result = Encoder::new(&c).and_then(|mut e| {
                if ten {
                    encode_any(&mut e, &clip10)
                } else {
                    encode_any(&mut e, &clip8)
                }
            });
            let what = format!(
                "AV1 {}-bit input, inputPixelBitDepthMinus8 {depth_minus_8}",
                if ten { 10 } else { 8 }
            );
            match result {
                Err(e) => println!("{what}: typed error: {e}"),
                Ok(packets) => {
                    let source = if ten {
                        ten_bits(&clip10)
                    } else {
                        widen(&clip8)
                    };
                    let r = std::panic::catch_unwind(|| av1_decode_and_score(&packets, &source));
                    let (n, depth, luma, chroma) = r.unwrap_or((0, 0, 0.0, 0.0));
                    let want = if ten { 10 } else { 8 };
                    println!("{what}: encoded; decoded {n} pictures at {depth} bits, PSNR {luma:.2} / {chroma:.2} dB");
                    assert!(
                        n != 6 || depth != want || luma < FLOOR_DB || chroma < FLOOR_DB,
                        "{what}: passed the gates"
                    );
                }
            }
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

/// HEVC Main from NV12: frame accounting, keyframes on IDR pictures with
/// their parameter sets, and our own HEVC decoder reads it.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_encodes_a_stream_our_decoder_reads() {
    let clip = clip(FRAMES);
    let packets = encode(&hevc_config(), &clip).expect("encode");
    assert_eq!(packets.len(), FRAMES);
    for (i, p) in packets.iter().enumerate() {
        let nals = hevc_nal_types(&p.data);
        assert_eq!(p.frame_index as usize, i, "decode order is input order");
        assert_eq!((p.pts, p.duration), (100 + i as u64, 1));
        assert_eq!(p.dts, p.pts as i64);
        assert_eq!(p.keyframe, i % 10 == 0, "frame {i}: an IDR every 10 frames");
        assert_eq!(p.keyframe, p.picture_type == PictureType::Idr);
        assert_eq!(
            p.keyframe,
            nals.iter().any(|t| HEVC_IDR.contains(t)),
            "frame {i}: {nals:?}"
        );
        assert_eq!(p.keyframe, nals.contains(&HEVC_VPS), "frame {i}: {nals:?}");
        assert_eq!(p.keyframe, nals.contains(&HEVC_SPS), "frame {i}: {nals:?}");
        assert!(nals.iter().any(|&t| t < 32), "frame {i}: no slice");
        assert_eq!(p.average_qp, 22, "frame {i}: constant QP");
    }
    let data = stream(&packets);
    assert_eq!(hevc_profile_idc(&data), 1, "Main");
    let (decoded, depth, luma, chroma) = hevc_decode_and_score(&data, &widen(&clip));
    println!("HEVC: decoded {decoded} {depth}-bit frames, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB");
    assert_eq!((decoded, depth), (FRAMES, 8));
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");
    // Deterministic, and not the H.264 stream.
    assert!(stream(&encode(&hevc_config(), &clip).expect("again")) == data);
    assert!(stream(&encode(&config(), &clip).expect("H.264")) != data);
}

/// HEVC Main 10 from P010: the stream is Main 10, decodes as 10-bit, and the
/// ten bits survive (the PSNR is measured at 10 bits against the 10-bit
/// source). Frames of the wrong sample type are refused before anything is
/// sent, and a stride wider than the frame changes nothing.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_main10_from_p010_decodes_as_10_bit() {
    let clip = clip10(FRAMES);
    let mut encoder = Encoder::new(&main10_config()).expect("encoder");
    assert_eq!(encoder.pixel_format(), PixelFormat::P010);
    assert!(encoder.input_pitch() >= 2 * WIDTH, "two bytes a sample");
    // An 8-bit frame is not taken by a 10-bit encoder.
    let eight = clip_nv12_frame();
    assert!(matches!(
        encoder.send_frame(&Frame::from_nv12(&eight, WIDTH, HEIGHT, 0).expect("frame")),
        Err(Error::InvalidFrame { .. })
    ));
    assert_eq!(encoder.frames_sent(), 0);
    let packets = encode_any(&mut encoder, &clip).expect("encode");
    assert_eq!(packets.len(), FRAMES);
    let data = stream(&packets);
    assert_eq!(hevc_profile_idc(&data), 2, "Main 10");
    let (decoded, depth, luma, chroma) = hevc_decode_and_score(&data, &ten_bits(&clip));
    println!("Main 10: decoded {decoded} {depth}-bit frames, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB (10-bit peak)");
    assert_eq!((decoded, depth), (FRAMES, 10));
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");

    // And a 10-bit frame is not taken by an 8-bit encoder.
    let mut eight_bit = Encoder::new(&hevc_config()).expect("8-bit encoder");
    assert!(matches!(
        eight_bit.send_frame(&frame_of(&clip[0], 0)),
        Err(Error::InvalidFrame { .. })
    ));

    // Padding past the row end, in samples, leaks nothing.
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let stride = w + 24;
    let mut encoder = Encoder::new(&main10_config()).expect("encoder");
    let mut padded_out = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let mut padded = vec![0xA5A5u16; stride * (h + h / 2)];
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
        padded_out.extend(encoder.encode(&frame).expect("encode"));
    }
    encoder.finish().expect("finish");
    while let Some(p) = encoder.receive_packet().expect("drain") {
        padded_out.push(p);
    }
    assert!(
        stream(&padded_out) == data,
        "padding leaked into the picture"
    );
}

/// One tight NV12 frame of the test size.
fn clip_nv12_frame() -> Vec<u8> {
    clip(1).remove(0)
}

/// HEVC with B-frames, 8 and 10 bits: reordered, every frame once, decode
/// timestamps the input timestamps shifted back by the B-frame count.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_b_frames_reorder_and_account() {
    let clip8 = clip(FRAMES);
    let clip10 = clip10(FRAMES);
    for (ten, b_frames) in [(false, 2), (false, 4), (true, 3), (true, 1)] {
        let mut c = if ten { main10_config() } else { hevc_config() };
        c.b_frames = Some(b_frames);
        c.gop_length = Some(30);
        let what = format!("{}-bit, {b_frames} B-frames", if ten { 10 } else { 8 });
        let mut encoder = Encoder::new(&c).expect("encoder");
        assert_eq!(encoder.b_frames(), b_frames);
        let packets = if ten {
            encode_any(&mut encoder, &clip10)
        } else {
            encode_any(&mut encoder, &clip8)
        }
        .expect("encode");
        assert_eq!(packets.len(), FRAMES, "{what}");
        let mut order: Vec<u32> = packets.iter().map(|p| p.frame_index).collect();
        assert!(
            order.windows(2).any(|w| w[0] > w[1]),
            "{what}: nothing reordered"
        );
        for (k, p) in packets.iter().enumerate() {
            assert_eq!(p.pts, 100 + u64::from(p.frame_index), "{what}");
            assert_eq!(
                p.dts,
                100 + k as i64 - i64::from(b_frames),
                "{what}: packet {k}"
            );
            assert!(p.dts <= p.pts as i64, "{what}: packet {k}");
        }
        order.sort_unstable();
        assert_eq!(order, (0..FRAMES as u32).collect::<Vec<_>>(), "{what}");
        assert!(
            packets.iter().any(|p| p.picture_type == PictureType::B),
            "{what}"
        );
        let source = if ten {
            ten_bits(&clip10)
        } else {
            widen(&clip8)
        };
        let (decoded, depth, luma, chroma) = hevc_decode_and_score(&stream(&packets), &source);
        println!(
            "HEVC {what}: decoded {decoded}, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB"
        );
        assert_eq!(
            (decoded, depth),
            (FRAMES, if ten { 10 } else { 8 }),
            "{what}"
        );
        assert!(
            luma >= FLOOR_DB && chroma >= FLOOR_DB,
            "{what}: {luma} {chroma}"
        );
    }
}

/// HEVC with the lookahead presets, with and without B-frames: collecting
/// every packet as early as possible gives every frame once, the decode
/// timestamps of the rule, and the same stream as collecting late.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_lookahead_presets_hand_out_only_finished_pictures() {
    const N: usize = 75;
    let clip8 = clip(N);
    let clip10 = clip10(N);
    for preset in [Preset::P6, Preset::P7] {
        for b_frames in [0, 1, 2, 3] {
            // Alternate the bit depth so both meet every B-frame count
            // across the two presets.
            let ten = (b_frames % 2 == 1) == (preset == Preset::P6);
            let mut c = if ten { main10_config() } else { hevc_config() };
            c.preset = preset;
            c.b_frames = Some(b_frames);
            c.gop_length = Some(17);
            let what = format!(
                "HEVC {} {}-bit with {b_frames} B-frames",
                preset.name(),
                if ten { 10 } else { 8 }
            );
            let run = |c: &Config, eager: bool| -> Vec<Packet> {
                let mut encoder = Encoder::new(c).expect("encoder");
                let mut out = Vec::new();
                for i in 0..N {
                    let sent = if ten {
                        encoder.send_frame(&frame_of(&clip10[i], i as u64))
                    } else {
                        encoder.send_frame(&frame_of(&clip8[i], i as u64))
                    };
                    sent.unwrap_or_else(|e| panic!("{what}: send {i}: {e}"));
                    while eager || encoder.free_slots() == 0 {
                        match encoder
                            .receive_packet()
                            .unwrap_or_else(|e| panic!("{what}: receive after {i}: {e}"))
                        {
                            Some(p) => out.push(p),
                            None => break,
                        }
                    }
                }
                encoder.finish().expect("finish");
                while let Some(p) = encoder.receive_packet().expect("drain") {
                    out.push(p);
                }
                out
            };
            c.output_delay = Some(0);
            let eager = run(&c, true);
            let mut order: Vec<u32> = eager.iter().map(|p| p.frame_index).collect();
            order.sort_unstable();
            assert_eq!(order, (0..N as u32).collect::<Vec<_>>(), "{what}");
            for (k, p) in eager.iter().enumerate() {
                assert_eq!(p.dts, k as i64 - i64::from(b_frames), "{what}: packet {k}");
                assert!(p.dts <= p.pts as i64, "{what}: packet {k}");
            }
            c.output_delay = None;
            let late = run(&c, false);
            assert!(stream(&eager) == stream(&late), "{what}");
            let source = if ten {
                ten_bits(&clip10)
            } else {
                widen(&clip8)
            };
            let (decoded, _, luma, chroma) = hevc_decode_and_score(&stream(&eager), &source);
            assert_eq!(decoded, N, "{what}");
            assert!(
                luma >= FLOOR_DB && chroma >= FLOOR_DB,
                "{what}: {luma} {chroma}"
            );
        }
    }
}

/// For HEVC too, the output delay moves packets and not bytes.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_output_delay_moves_packets_not_bytes() {
    let clip8 = clip(FRAMES);
    let clip10 = clip10(FRAMES);
    for (ten, preset, b_frames) in [
        (false, Preset::P1, 0),
        (true, Preset::P4, 2),
        (false, Preset::P7, 3),
        (true, Preset::P6, 1),
    ] {
        let mut c = if ten { main10_config() } else { hevc_config() };
        c.preset = preset;
        c.b_frames = Some(b_frames);
        c.gop_length = Some(17);
        let run = |c: &Config| -> Vec<Packet> {
            let mut encoder = Encoder::new(c).expect("encoder");
            if ten {
                encode_any(&mut encoder, &clip10)
            } else {
                encode_any(&mut encoder, &clip8)
            }
            .expect("encode")
        };
        let key = |p: &Packet| {
            (
                p.frame_index,
                p.pts,
                p.dts,
                p.keyframe,
                p.picture_type,
                p.data.clone(),
            )
        };
        c.output_delay = Some(0);
        let reference: Vec<_> = run(&c).iter().map(key).collect();
        for delay in [1, 5, Config::MAX_OUTPUT_DELAY] {
            c.output_delay = Some(delay);
            let got: Vec<_> = run(&c).iter().map(key).collect();
            assert!(
                got == reference,
                "{} {ten} {b_frames} B-frames, delay {delay}",
                preset.name()
            );
        }
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_parameter_sets_match_the_stream() {
    for c in [hevc_config(), main10_config()] {
        let mut encoder = Encoder::new(&c).expect("encoder");
        let sets = encoder.parameter_sets().expect("parameter sets");
        let types = hevc_nal_types(&sets);
        assert_eq!(types, [32, 33, 34], "VPS, SPS, PPS");
        let packets = if c.pixel_format == PixelFormat::P010 {
            encode_any(&mut encoder, &clip10(2))
        } else {
            encode_any(&mut encoder, &clip(2))
        }
        .expect("encode");
        assert!(packets[0]
            .data
            .windows(sets.len())
            .any(|w| w == sets.as_slice()));
    }
}

/// Configurations no GPU takes, and ones this GPU does not, for HEVC.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn hevc_configurations_refused_are_typed_errors() {
    // 10-bit H.264 and 10-bit Main: wrong anywhere.
    let mut ten_bit_h264 = config();
    ten_bit_h264.pixel_format = PixelFormat::P010;
    assert!(matches!(
        Encoder::new(&ten_bit_h264),
        Err(Error::InvalidConfig { .. })
    ));
    let mut ten_bit_main = main10_config();
    ten_bit_main.profile = Profile::HevcMain;
    assert!(matches!(
        Encoder::new(&ten_bit_main),
        Err(Error::InvalidConfig { .. })
    ));
    let mut frext = hevc_config();
    frext.profile = Profile::HevcFrext;
    assert!(matches!(
        Encoder::new(&frext),
        Err(Error::InvalidConfig { .. })
    ));
    // Past this GPU's limits, at the limit and one step past.
    for ten in [false, true] {
        let base = if ten { main10_config() } else { hevc_config() };
        let mut tiny = base.clone();
        (tiny.width, tiny.height) = (128, 34);
        assert!(matches!(
            Encoder::new(&tiny),
            Err(Error::UnsupportedConfig { .. })
        ));
        (tiny.width, tiny.height) = (130, 32);
        assert!(matches!(
            Encoder::new(&tiny),
            Err(Error::UnsupportedConfig { .. })
        ));
        (tiny.width, tiny.height) = (130, 34);
        Encoder::new(&tiny).expect("the smallest size this driver takes");
        let mut many_b = base.clone();
        many_b.gop_length = Some(60);
        many_b.b_frames = Some(5);
        Encoder::new(&many_b).expect("five B-frames, this GPU's HEVC limit");
        many_b.b_frames = Some(6);
        assert!(matches!(
            Encoder::new(&many_b),
            Err(Error::UnsupportedConfig { .. })
        ));
    }
    // An 8-bit stream signalled Main 10 is legal HEVC and what FFmpeg makes
    // of `-profile:v main10` with NV12 input: it encodes, at 8 bits.
    let mut main10_8bit = hevc_config();
    main10_8bit.profile = Profile::HevcMain10;
    let clip = clip(4);
    let data = stream(&encode(&main10_8bit, &clip).expect("Main 10 at 8 bits"));
    assert_eq!(hevc_profile_idc(&data), 2);
    let (decoded, depth, luma, _) = hevc_decode_and_score(&data, &widen(&clip));
    assert_eq!((decoded, depth), (4, 8));
    assert!(luma >= FLOOR_DB);
}

// ---- AV1 ---------------------------------------------------------------

/// The quantizer index of the AV1 tests: about the quality of QP 22 for
/// H.264 and HEVC on this clip.
const AV1_QP: u8 = 90;

/// AV1 at the test size, the settings of [`config`] otherwise.
fn av1_config() -> Config {
    let mut c = Config::av1(WIDTH, HEIGHT);
    c.rate_control = RateControl::const_qp(AV1_QP);
    c.gop_length = Some(10);
    c.b_frames = Some(0);
    c
}

/// AV1 from P010 frames: a 10-bit stream.
fn av1_10bit_config() -> Config {
    let mut c = av1_config();
    c.pixel_format = PixelFormat::P010;
    c
}

/// AV1 OBU types used below.
const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;

/// The OBUs of a low-overhead AV1 buffer: (type, whole OBU). Every OBU must
/// carry its size.
fn av1_obus(data: &[u8]) -> Vec<(u8, &[u8])> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let start = i;
        let header = data[i];
        assert_eq!(header & 0x80, 0, "forbidden bit");
        assert_ne!(header & 0x02, 0, "every OBU has a size field");
        i += 1 + usize::from(header & 0x04 != 0);
        let (mut size, mut shift) = (0usize, 0);
        loop {
            let b = data[i];
            i += 1;
            size |= usize::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
        }
        out.push(((header >> 3) & 0x0f, &data[start..i + size]));
        i += size;
    }
    assert_eq!(i, data.len(), "the last OBU ends with the buffer");
    out
}

/// The payload of a whole OBU (after its header, extension and size).
fn obu_payload(obu: &[u8]) -> &[u8] {
    let mut i = 1 + usize::from(obu[0] & 0x04 != 0);
    while obu[i] & 0x80 != 0 {
        i += 1;
    }
    &obu[i + 1..]
}

/// What one AV1 packet shows: (frames shown, whether one is a key frame).
/// A temporal unit shows exactly one frame. The first header bits are
/// `show_existing_frame`, `frame_type` (0 key), `show_frame`.
fn av1_shown(data: &[u8]) -> (usize, bool) {
    let (mut shown, mut key) = (0, false);
    for (kind, obu) in av1_obus(data) {
        if kind == OBU_FRAME || kind == OBU_FRAME_HEADER {
            let b = obu_payload(obu)[0];
            if b & 0x80 != 0 {
                shown += 1;
            } else if b & 0x10 != 0 {
                shown += 1;
                key |= (b >> 5) & 3 == 0;
            }
        }
    }
    (shown, key)
}

fn av1_has(data: &[u8], kind: u8) -> bool {
    av1_obus(data).iter().any(|(k, _)| *k == kind)
}

/// Decodes AV1 packets (one temporal unit each) with `rusty_av1d`, strict,
/// and returns the number of pictures, their bit depth, and the worst
/// per-frame PSNR against the source (plain sample values at the stream's
/// bit depth, NV12 layout) for luma and chroma.
fn av1_decode_and_score(packets: &[Packet], source: &[Vec<u16>]) -> (usize, u8, f64, f64) {
    use rusty_av1d::{PlanarImageComponent as C, Rav1dError};
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let mut settings = rusty_av1d::Settings::new();
    settings.set_n_threads(1);
    settings.set_max_frame_delay(1);
    settings.set_strict_std_compliance(true);
    let mut decoder = rusty_av1d::Decoder::with_settings(&settings).expect("rusty_av1d");
    let (mut n, mut depth) = (0usize, 0u8);
    let (mut luma, mut chroma) = (f64::INFINITY, f64::INFINITY);
    let mut score = |decoder: &mut rusty_av1d::Decoder| -> bool {
        let picture = match decoder.get_picture() {
            Ok(p) => p,
            Err(Rav1dError::TryAgain) => return false,
            Err(e) => panic!("rusty_av1d: picture {n}: {e:?}"),
        };
        assert_eq!(
            (picture.width() as usize, picture.height() as usize),
            (w, h)
        );
        depth = picture.bits_per_component().expect("bit depth").0;
        let bits = u32::from(depth);
        let plane = |c: C, pw: usize, ph: usize| -> Vec<u16> {
            let (data, stride) = (picture.plane(c), picture.stride(c) as usize);
            (0..ph)
                .flat_map(|y| {
                    let row = &data[y * stride..];
                    (0..pw).map(move |x| {
                        if bits > 8 {
                            u16::from_le_bytes([row[2 * x], row[2 * x + 1]])
                        } else {
                            u16::from(row[x])
                        }
                    })
                })
                .collect()
        };
        let src = &source[n];
        luma = luma.min(psnr_bits(&src[..w * h], &plane(C::Y, w, h), bits));
        let (u, v): (Vec<u16>, Vec<u16>) =
            src[w * h..].chunks_exact(2).map(|q| (q[0], q[1])).unzip();
        chroma = chroma
            .min(psnr_bits(&u, &plane(C::U, w / 2, h / 2), bits))
            .min(psnr_bits(&v, &plane(C::V, w / 2, h / 2), bits));
        n += 1;
        true
    };
    for (k, p) in packets.iter().enumerate() {
        let mut sent = decoder.send_data(p.data.clone().into_boxed_slice(), None, None, None);
        loop {
            while score(&mut decoder) {}
            match sent {
                Ok(()) => break,
                Err(Rav1dError::TryAgain) => sent = decoder.send_pending_data(),
                Err(e) => panic!("rusty_av1d: packet {k}: {e:?}"),
            }
        }
    }
    while score(&mut decoder) {}
    (n, depth, luma, chroma)
}

/// AV1 from NV12: frame accounting, key frames with the sequence header in
/// front, one shown frame per packet, and our own AV1 decoder reads it.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_encodes_a_stream_our_decoder_reads() {
    let clip = clip(FRAMES);
    let packets = encode(&av1_config(), &clip).expect("encode");
    assert_eq!(packets.len(), FRAMES);
    for (i, p) in packets.iter().enumerate() {
        let kinds: Vec<u8> = av1_obus(&p.data).iter().map(|(k, _)| *k).collect();
        let (shown, key) = av1_shown(&p.data);
        assert_eq!(p.frame_index as usize, i, "decode order is input order");
        assert_eq!((p.pts, p.duration), (100 + i as u64, 1));
        assert_eq!(p.dts, p.pts as i64);
        assert_eq!(kinds[0], OBU_TEMPORAL_DELIMITER, "frame {i}: {kinds:?}");
        assert_eq!(shown, 1, "frame {i}: a temporal unit shows one frame");
        assert_eq!(p.keyframe, i % 10 == 0, "frame {i}: a key frame every 10");
        assert_eq!(p.keyframe, p.picture_type == PictureType::Idr);
        assert_eq!(p.keyframe, key, "frame {i}: {kinds:?}");
        assert_eq!(
            p.keyframe,
            kinds.contains(&OBU_SEQUENCE_HEADER),
            "frame {i}: the sequence header rides on key frames only"
        );
    }
    let (decoded, depth, luma, chroma) = av1_decode_and_score(&packets, &widen(&clip));
    println!("AV1: decoded {decoded} {depth}-bit frames, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB, average QP {:?}",
        packets.iter().map(|p| p.average_qp).collect::<Vec<_>>());
    assert_eq!((decoded, depth), (FRAMES, 8));
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");
    // Deterministic, and not the HEVC stream.
    let data = stream(&packets);
    assert!(stream(&encode(&av1_config(), &clip).expect("again")) == data);
    assert!(stream(&encode(&hevc_config(), &clip).expect("HEVC")) != data);
}

/// AV1 at 10 bits, from P010 and (high bit depth) from NV12: decoded as
/// 10-bit, the ten bits survive; frames of the wrong sample type are
/// refused before anything is sent; a padded stride changes nothing.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_10bit_decodes_as_10_bit() {
    let clip = clip10(FRAMES);
    let mut encoder = Encoder::new(&av1_10bit_config()).expect("encoder");
    assert_eq!(encoder.pixel_format(), PixelFormat::P010);
    assert!(encoder.input_pitch() >= 2 * WIDTH, "two bytes a sample");
    let eight = clip_nv12_frame();
    assert!(matches!(
        encoder.send_frame(&Frame::from_nv12(&eight, WIDTH, HEIGHT, 0).expect("frame")),
        Err(Error::InvalidFrame { .. })
    ));
    assert_eq!(encoder.frames_sent(), 0);
    let packets = encode_any(&mut encoder, &clip).expect("encode");
    let data = stream(&packets);
    let (decoded, depth, luma, chroma) = av1_decode_and_score(&packets, &ten_bits(&clip));
    println!("AV1 10-bit: decoded {decoded} {depth}-bit frames, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB (10-bit peak)");
    assert_eq!((decoded, depth), (FRAMES, 10));
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");

    let mut eight_bit = Encoder::new(&av1_config()).expect("8-bit encoder");
    assert!(matches!(
        eight_bit.send_frame(&frame_of(&clip[0], 0)),
        Err(Error::InvalidFrame { .. })
    ));

    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    let stride = w + 24;
    let mut encoder = Encoder::new(&av1_10bit_config()).expect("encoder");
    let mut padded_out = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let mut padded = vec![0xA5A5u16; stride * (h + h / 2)];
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
        padded_out.extend(encoder.encode(&frame).expect("encode"));
    }
    encoder.finish().expect("finish");
    while let Some(p) = encoder.receive_packet().expect("drain") {
        padded_out.push(p);
    }
    assert!(
        stream(&padded_out) == data,
        "padding leaked into the picture"
    );

    // A 10-bit stream from 8-bit frames (FFmpeg's -highbitdepth).
    let clip8 = self::clip(FRAMES);
    let mut high = av1_config();
    high.av1.high_bit_depth = Some(true);
    let mut encoder = Encoder::new(&high).expect("high bit depth");
    assert_eq!(encoder.pixel_format(), PixelFormat::Nv12);
    let packets = encode_with(&mut encoder, &clip8).expect("encode");
    let scaled: Vec<Vec<u16>> = widen(&clip8)
        .into_iter()
        .map(|f| f.into_iter().map(|v| v << 2).collect())
        .collect();
    let (decoded, depth, luma, chroma) = av1_decode_and_score(&packets, &scaled);
    println!(
        "AV1 high bit depth from NV12: {decoded} {depth}-bit frames, {luma:.2} / {chroma:.2} dB"
    );
    assert_eq!((decoded, depth), (FRAMES, 10));
    assert!(luma >= FLOOR_DB && chroma >= FLOOR_DB, "{luma} {chroma}");
}

/// AV1 with B-frames (hidden frames shown later): every packet still shows
/// exactly one frame, packets come in input order, and decode timestamps
/// equal presentation timestamps (FFmpeg's `av1_nvenc` too). 7 is the
/// flat-GOP limit.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_b_frames_hide_frames_and_account() {
    let clip8 = clip(FRAMES);
    let clip10 = clip10(FRAMES);
    for (ten, b_frames) in [(false, 2), (false, 7), (true, 3), (true, 1)] {
        let mut c = if ten {
            av1_10bit_config()
        } else {
            av1_config()
        };
        c.b_frames = Some(b_frames);
        c.gop_length = Some(30);
        let what = format!("AV1 {}-bit, {b_frames} B-frames", if ten { 10 } else { 8 });
        let mut encoder = Encoder::new(&c).expect("encoder");
        assert_eq!(encoder.b_frames(), b_frames);
        let packets = if ten {
            encode_any(&mut encoder, &clip10)
        } else {
            encode_any(&mut encoder, &clip8)
        }
        .expect("encode");
        assert_eq!(packets.len(), FRAMES, "{what}");
        // Unlike H.264 and HEVC, AV1 packets come out in input order: the
        // future frame is coded hidden inside an earlier temporal unit and
        // shown later by a `show_existing_frame` header.
        let order: Vec<u32> = packets.iter().map(|p| p.frame_index).collect();
        assert_eq!(order, (0..FRAMES as u32).collect::<Vec<_>>(), "{what}");
        let (mut hidden, mut existing) = (0, 0);
        for p in &packets {
            for (kind, obu) in av1_obus(&p.data) {
                if kind == OBU_FRAME || kind == OBU_FRAME_HEADER {
                    let b = obu_payload(obu)[0];
                    existing += usize::from(b & 0x80 != 0);
                    hidden += usize::from(b & 0x80 == 0 && b & 0x10 == 0);
                }
            }
        }
        assert!(
            hidden > 0 && existing > 0,
            "{what}: {hidden} hidden, {existing} shown later"
        );
        for (k, p) in packets.iter().enumerate() {
            assert_eq!(p.pts, 100 + u64::from(p.frame_index), "{what}");
            // In input order, so decoded when shown (FFmpeg's `av1_nvenc`
            // gives the same: its framecrc has dts = pts with B-frames).
            assert_eq!(p.dts, p.pts as i64, "{what}: packet {k}");
            assert_eq!(p.dts, 100 + k as i64, "{what}: packet {k}");
            assert_eq!(av1_shown(&p.data).0, 1, "{what}: packet {k}");
            assert_eq!(p.keyframe, av1_shown(&p.data).1, "{what}: packet {k}");
        }
        assert!(
            packets.iter().any(|p| p.picture_type == PictureType::B),
            "{what}"
        );
        let source = if ten {
            ten_bits(&clip10)
        } else {
            widen(&clip8)
        };
        let (decoded, depth, luma, chroma) = av1_decode_and_score(&packets, &source);
        println!("{what}: decoded {decoded}, worst PSNR luma {luma:.2} dB, chroma {chroma:.2} dB");
        assert_eq!(
            (decoded, depth),
            (FRAMES, if ten { 10 } else { 8 }),
            "{what}"
        );
        assert!(
            luma >= FLOOR_DB && chroma >= FLOOR_DB,
            "{what}: {luma} {chroma}"
        );
    }
}

/// AV1 with the lookahead presets, with and without B-frames: collecting
/// every packet as early as possible gives every frame once, the decode
/// timestamps of the rule, and the same stream as collecting late.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_lookahead_presets_hand_out_only_finished_pictures() {
    const N: usize = 75;
    let clip8 = clip(N);
    let clip10 = clip10(N);
    for preset in [Preset::P6, Preset::P7] {
        for b_frames in [0, 1, 2, 3] {
            let ten = (b_frames % 2 == 1) == (preset == Preset::P6);
            let mut c = if ten {
                av1_10bit_config()
            } else {
                av1_config()
            };
            c.preset = preset;
            c.b_frames = Some(b_frames);
            c.gop_length = Some(17);
            let what = format!(
                "AV1 {} {}-bit with {b_frames} B-frames",
                preset.name(),
                if ten { 10 } else { 8 }
            );
            let run = |c: &Config, eager: bool| -> Vec<Packet> {
                let mut encoder = Encoder::new(c).expect("encoder");
                let mut out = Vec::new();
                for i in 0..N {
                    let sent = if ten {
                        encoder.send_frame(&frame_of(&clip10[i], i as u64))
                    } else {
                        encoder.send_frame(&frame_of(&clip8[i], i as u64))
                    };
                    sent.unwrap_or_else(|e| panic!("{what}: send {i}: {e}"));
                    while eager || encoder.free_slots() == 0 {
                        match encoder
                            .receive_packet()
                            .unwrap_or_else(|e| panic!("{what}: receive after {i}: {e}"))
                        {
                            Some(p) => out.push(p),
                            None => break,
                        }
                    }
                }
                encoder.finish().expect("finish");
                while let Some(p) = encoder.receive_packet().expect("drain") {
                    out.push(p);
                }
                out
            };
            c.output_delay = Some(0);
            let eager = run(&c, true);
            let mut order: Vec<u32> = eager.iter().map(|p| p.frame_index).collect();
            order.sort_unstable();
            assert_eq!(order, (0..N as u32).collect::<Vec<_>>(), "{what}");
            for (k, p) in eager.iter().enumerate() {
                assert_eq!(p.frame_index as usize, k, "{what}: input order");
                assert_eq!(p.dts, p.pts as i64, "{what}: packet {k}");
                assert_eq!(av1_shown(&p.data).0, 1, "{what}: packet {k}");
            }
            c.output_delay = None;
            let late = run(&c, false);
            assert!(stream(&eager) == stream(&late), "{what}");
            let source = if ten {
                ten_bits(&clip10)
            } else {
                widen(&clip8)
            };
            let (decoded, _, luma, chroma) = av1_decode_and_score(&eager, &source);
            assert_eq!(decoded, N, "{what}");
            assert!(
                luma >= FLOOR_DB && chroma >= FLOOR_DB,
                "{what}: {luma} {chroma}"
            );
        }
    }
}

/// For AV1 too, the output delay moves packets and not bytes.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_output_delay_moves_packets_not_bytes() {
    let clip8 = clip(FRAMES);
    let clip10 = clip10(FRAMES);
    for (ten, preset, b_frames) in [
        (false, Preset::P1, 0),
        (true, Preset::P4, 2),
        (false, Preset::P7, 3),
        (true, Preset::P6, 1),
    ] {
        let mut c = if ten {
            av1_10bit_config()
        } else {
            av1_config()
        };
        c.preset = preset;
        c.b_frames = Some(b_frames);
        c.gop_length = Some(17);
        let run = |c: &Config| -> Vec<Packet> {
            let mut encoder = Encoder::new(c).expect("encoder");
            if ten {
                encode_any(&mut encoder, &clip10)
            } else {
                encode_any(&mut encoder, &clip8)
            }
            .expect("encode")
        };
        let key = |p: &Packet| {
            (
                p.frame_index,
                p.pts,
                p.dts,
                p.keyframe,
                p.picture_type,
                p.data.clone(),
            )
        };
        c.output_delay = Some(0);
        let reference: Vec<_> = run(&c).iter().map(key).collect();
        for delay in [1, 5, Config::MAX_OUTPUT_DELAY] {
            c.output_delay = Some(delay);
            let got: Vec<_> = run(&c).iter().map(key).collect();
            assert!(
                got == reference,
                "AV1 {} {ten} {b_frames} B-frames, delay {delay}",
                preset.name()
            );
        }
    }
}

/// The sequence header `parameter_sets` returns is the one in the stream,
/// whole, and a forced key frame carries it too.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_parameter_sets_and_forced_key_frames() {
    for c in [av1_config(), av1_10bit_config()] {
        let mut encoder = Encoder::new(&c).expect("encoder");
        let header = encoder.parameter_sets().expect("sequence header");
        let obus = av1_obus(&header);
        assert_eq!(obus.len(), 1, "one OBU");
        assert_eq!(obus[0].0, OBU_SEQUENCE_HEADER);
        // seq_profile 0: Main.
        assert_eq!(obu_payload(obus[0].1)[0] >> 5, 0);
        let packets = if c.pixel_format == PixelFormat::P010 {
            encode_any(&mut encoder, &clip10(2))
        } else {
            encode_any(&mut encoder, &clip(2))
        }
        .expect("encode");
        let in_stream: Vec<&[u8]> = av1_obus(&packets[0].data)
            .into_iter()
            .filter(|(k, _)| *k == OBU_SEQUENCE_HEADER)
            .map(|(_, o)| o)
            .collect();
        assert_eq!(in_stream, [header.as_slice()]);
    }
    let clip = clip(8);
    let mut encoder = Encoder::new(&av1_config()).expect("encoder");
    let mut packets = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let mut frame = Frame::from_nv12(data, WIDTH, HEIGHT, i as u64).expect("frame");
        frame.force_keyframe = i == 5;
        packets.extend(encoder.encode(&frame).expect("encode"));
    }
    encoder.finish().expect("finish");
    while let Some(p) = encoder.receive_packet().expect("drain") {
        packets.push(p);
    }
    let keys: Vec<usize> = (0..packets.len())
        .filter(|&i| packets[i].keyframe)
        .collect();
    assert_eq!(keys, [0, 5]);
    assert!(av1_shown(&packets[5].data).1 && av1_has(&packets[5].data, OBU_SEQUENCE_HEADER));
}

/// The AV1 options reach the stream: timing information and a colour description change the
/// sequence header only.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_options_reach_the_stream() {
    use rusty_nvenc::Av1Color;
    let clip = clip(6);
    let header = |packets: &[Packet]| -> Vec<u8> {
        av1_obus(&packets[0].data)
            .into_iter()
            .find(|(k, _)| *k == OBU_SEQUENCE_HEADER)
            .map(|(_, o)| o.to_vec())
            .expect("sequence header")
    };
    let pictures = |packets: &[Packet]| -> Vec<u8> {
        packets
            .iter()
            .flat_map(|p| {
                av1_obus(&p.data)
                    .into_iter()
                    .filter(|(k, _)| *k != OBU_SEQUENCE_HEADER)
                    .flat_map(|(_, o)| o.to_vec())
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let base = encode(&av1_config(), &clip).expect("base");
    // The preset's colour description is FFmpeg's: unspecified, limited.
    let mut c = av1_config();
    c.av1.color = Some(Av1Color::UNSPECIFIED);
    assert!(stream(&encode(&c, &clip).expect("unspecified")) == stream(&base));

    for (what, change) in [
        (
            "timing info",
            (|c: &mut Config| c.av1.timing_info = Some(true)) as fn(&mut Config),
        ),
        ("BT.709 colour", |c: &mut Config| {
            c.av1.color = Some(Av1Color::new(1, 1, 1, false))
        }),
        ("full range", |c: &mut Config| {
            c.av1.color = Some(Av1Color::new(2, 2, 2, true))
        }),
    ] {
        let mut c = av1_config();
        change(&mut c);
        let got = encode(&c, &clip).expect(what);
        assert!(
            header(&got) != header(&base),
            "{what}: the sequence header changes"
        );
        if what != "timing info" {
            assert!(
                pictures(&got) == pictures(&base),
                "{what}: and nothing else"
            );
        }
        let (decoded, _, luma, _) = av1_decode_and_score(&got, &widen(&clip));
        assert_eq!(decoded, 6, "{what}");
        assert!(luma >= FLOOR_DB, "{what}");
    }
}

/// Configurations no GPU takes, and ones this GPU does not, for AV1.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn av1_configurations_refused_are_typed_errors() {
    let invalid = |c: &Config| matches!(Encoder::new(c), Err(Error::InvalidConfig { .. }));
    let unsupported = |c: &Config| matches!(Encoder::new(c), Err(Error::UnsupportedConfig { .. }));
    let mut c = av1_config();
    c.profile = Profile::HevcMain;
    assert!(invalid(&c));
    let mut c = av1_config();
    c.hevc.slices = Some(1);
    assert!(invalid(&c));
    let mut c = hevc_config();
    c.av1.timing_info = Some(true);
    assert!(invalid(&c));
    // The whole quantizer index range is AV1's.
    let mut c = av1_config();
    c.rate_control = RateControl::const_qp(255);
    let packets = encode(&c, &clip(2)).expect("QP 255");
    assert_eq!(packets.len(), 2);
    // The driver's real minimum (130x66, under the 192x128 it reports), at
    // the limit and one step past, 8- and 10-bit; and the flat-GOP B-frame
    // limit of 7, under the 31 it reports.
    for base in [av1_config(), av1_10bit_config()] {
        let mut tiny = base.clone();
        (tiny.width, tiny.height) = (130, 66);
        Encoder::new(&tiny).expect("the smallest size this driver takes");
        (tiny.width, tiny.height) = (128, 66);
        assert!(unsupported(&tiny));
        (tiny.width, tiny.height) = (130, 64);
        assert!(unsupported(&tiny));
        let mut many_b = base.clone();
        many_b.gop_length = Some(60);
        many_b.b_frames = Some(7);
        Encoder::new(&many_b).expect("seven B-frames");
        many_b.b_frames = Some(8);
        assert!(unsupported(&many_b));
    }
}

/// Issue #304's acceptance configuration: HEVC at a target bitrate under CBR
/// with a one-frame VBV, preset P1, ultra-low-latency tuning, an infinite
/// GOP, no B-frames, zero reorder delay.
fn low_latency_hevc(bitrate: u32) -> Config {
    let mut c = Config::hevc(WIDTH, HEIGHT);
    c.preset = Preset::P1;
    c.tuning = rusty_nvenc::Tuning::UltraLowLatency;
    let mut b = Bitrate::new(bitrate);
    b.vbv_buffer_size = b.one_frame_vbv(c.frame_rate);
    c.rate_control = RateControl::Cbr(b);
    c.gop_length = Some(Config::INFINITE_GOP);
    c.b_frames = Some(0);
    c.zero_reorder_delay = Some(true);
    c
}

/// The acceptance case end to end: every `encode` call returns its own
/// packet, keyframes come exactly where asked and nowhere else, no non-key
/// picture exceeds the one-frame VBV, and the stream decodes, also from each
/// forced IDR on.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn low_latency_hevc_with_idr_on_demand() {
    let config = low_latency_hevc(1_500_000);
    let vbv = config
        .rate_control
        .bitrate()
        .and_then(|b| b.vbv_buffer_size)
        .expect("a VBV");
    assert_eq!(vbv, 50_000, "1.5 Mbit/s at 30 fps");
    let source = clip(40);
    let forced = [9usize, 23];
    let mut encoder = Encoder::new(&config).expect("encoder");
    assert_eq!(
        (
            encoder.gop_length(),
            encoder.b_frames(),
            encoder.output_delay()
        ),
        (Config::INFINITE_GOP, 0, 0)
    );
    let mut packets = Vec::new();
    for (i, data) in source.iter().enumerate() {
        let mut frame = frame_of(data, i as u64);
        frame.force_keyframe = forced.contains(&i);
        let p = encoder
            .encode(&frame)
            .expect("encode")
            .expect("a packet for every frame at output delay 0");
        assert_eq!(p.frame_index as usize, i, "packets in input order");
        packets.push(p);
    }
    encoder.finish().expect("finish");
    assert!(encoder.receive_packet().expect("drain").is_none());
    for p in &packets {
        let i = p.frame_index as usize;
        let want_key = i == 0 || forced.contains(&i);
        assert_eq!(p.keyframe, want_key, "frame {i}");
        assert_eq!(p.picture_type == PictureType::Idr, want_key, "frame {i}");
        let types = hevc_nal_types(&p.data);
        assert_eq!(
            types.iter().any(|t| HEVC_IDR.contains(t)),
            want_key,
            "frame {i}: {types:?}"
        );
    }
    // NVENC does not hold pictures strictly inside a one-frame buffer
    // (keyframes overshoot it by design, P pictures by a few per cent once
    // the rate controller reaches the target; FFmpeg's stream is the same
    // bytes). A buffer that was ignored would show as pictures at several
    // times its size.
    let worst = packets
        .iter()
        .filter(|p| !p.keyframe)
        .map(|p| p.data.len() * 8)
        .max()
        .expect("non-key pictures");
    println!("largest non-key picture: {worst} bits, VBV {vbv}");
    assert!(
        worst as f64 <= 1.5 * f64::from(vbv),
        "{worst} bits, VBV {vbv}"
    );
    let wide = widen(&source);
    let (n, depth, luma, _) = hevc_decode_and_score(&stream(&packets), &wide);
    assert_eq!((n, depth), (source.len(), 8));
    assert!(luma > 25.0, "luma {luma:.2} dB");
    for &k in &forced {
        let (n, _, luma, _) = hevc_decode_and_score(&stream(&packets[k..]), &wide[k..]);
        assert_eq!(n, source.len() - k, "decoding from the IDR at {k}");
        assert!(luma > 25.0, "from {k}: luma {luma:.2} dB");
    }
}

/// `Encoder::reconfigure` changes the bitrate in place: no new session, no
/// keyframe at the switch, and the stream spends more after a raise.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn reconfigure_changes_the_bitrate_in_place() {
    let source = clip(60);
    let mut encoder = Encoder::new(&low_latency_hevc(400_000)).expect("encoder");
    let mut sizes = Vec::new();
    for (i, data) in source.iter().enumerate() {
        if i == 30 {
            let mut b = Bitrate::new(3_000_000);
            b.vbv_buffer_size = b.one_frame_vbv((30, 1));
            encoder
                .reconfigure(RateControl::Cbr(b))
                .expect("reconfigure");
        }
        let p = encoder
            .encode(&frame_of(data, i as u64))
            .expect("encode")
            .expect("packet");
        assert_eq!(p.keyframe, i == 0, "frame {i}: no keyframe at the switch");
        sizes.push(p.data.len());
    }
    // Leave the first frames (the IDR, the rate controller settling) and
    // the frames right after the switch out of the comparison.
    let before: usize = sizes[10..30].iter().sum();
    let after: usize = sizes[40..60].iter().sum();
    println!("20 frames before: {before} bytes, after: {after} bytes");
    assert!(after > 2 * before, "before {before}, after {after}");

    // A QP the codec does not have and a bad bitrate are refused before the
    // driver sees them; the encoder goes on.
    assert!(matches!(
        encoder.reconfigure(RateControl::const_qp(52)),
        Err(Error::InvalidConfig { .. })
    ));
    assert!(matches!(
        encoder.reconfigure(RateControl::cbr(0)),
        Err(Error::InvalidConfig { .. })
    ));
    assert!(encoder
        .encode(&frame_of(&source[0], 99))
        .expect("encode")
        .is_some());
    encoder.finish().expect("finish");
    assert!(matches!(
        encoder.reconfigure(RateControl::cbr(1_000_000)),
        Err(Error::InvalidCall { .. })
    ));
}

/// A constant QP changes in place too, and lands exactly on the next frame:
/// the pictures report the new QP, and the stream still decodes.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn reconfigure_changes_a_constant_qp_in_place() {
    let source = clip(40);
    for mut config in [config(), hevc_config()] {
        config.gop_length = Some(Config::INFINITE_GOP);
        config.output_delay = Some(0);
        config.rate_control = RateControl::const_qp(20);
        let mut encoder = Encoder::new(&config).expect("encoder");
        let mut sizes = Vec::new();
        for (i, data) in source.iter().enumerate() {
            if i == 20 {
                encoder
                    .reconfigure(RateControl::const_qp(38))
                    .expect("reconfigure");
            }
            let p = encoder
                .encode(&frame_of(data, i as u64))
                .expect("encode")
                .expect("packet");
            assert_eq!(p.keyframe, i == 0, "frame {i}: no keyframe at the switch");
            assert_eq!(p.average_qp, if i < 20 { 20 } else { 38 }, "frame {i}");
            sizes.push(p.data.len());
        }
        let (before, after) = (sizes[19], sizes[20]);
        println!(
            "{}: {before} bytes at QP 20, {after} at QP 38",
            config.codec
        );
        assert!(after < before / 2, "{before} then {after}");
    }
}

/// The watched encoder: the same stream as the plain one, and a stuck encode
/// that ends in a timeout, after which nothing waits.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_watched_encoder_gives_the_same_stream() {
    use std::time::Duration;
    let source = clip(30);
    let limit = Duration::from_secs(10);
    let mut c = config();
    c.b_frames = Some(2);
    let want = encode_any(&mut Encoder::new(&c).expect("encoder"), &source).expect("encode");
    let mut e = rusty_nvenc::WatchedEncoder::new(&c, limit).expect("watched");
    let mut got = Vec::new();
    for (i, data) in source.iter().enumerate() {
        got.extend(e.encode(&frame_of(data, 100 + i as u64)).expect("encode"));
    }
    e.finish().expect("finish");
    while let Some(p) = e.receive_packet().expect("packet") {
        got.push(p);
    }
    assert_eq!(got, want);

    #[cfg(feature = "fault-injection")]
    {
        let mut c = config();
        c.output_delay = Some(0);
        c.fault = Some(rusty_nvenc::Fault::StuckEncode(3));
        let mut e = rusty_nvenc::WatchedEncoder::new(&c, limit).expect("watched");
        e.set_limit(Duration::from_millis(200));
        for data in &source[..3] {
            assert!(e.encode(&frame_of(data, 0)).expect("encode").is_some());
        }
        let start = std::time::Instant::now();
        assert_eq!(e.encode(&frame_of(&source[3], 0)), Err(Error::Timeout));
        assert_eq!(e.encode(&frame_of(&source[4], 0)), Err(Error::Timeout));
        assert_eq!(e.finish(), Err(Error::Timeout));
        drop(e);
        assert!(
            start.elapsed() < Duration::from_millis(400),
            "{:?}",
            start.elapsed()
        );
    }
}

/// A watched encoder resized down, up and back, fed from CPU memory: every
/// packet is the plain encoder's. (The worker used to split each frame at the
/// configuration's size, so any resize ended the stream.)
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_watched_encoder_resizes() {
    let sizes = [(640usize, 360usize), (320, 180), (960, 540), (640, 360)];
    for b in [0u32, 2] {
        let mut c = Config::hevc(640, 360);
        c.b_frames = Some(b);
        c.max_size = Some((960, 540));
        let mut plain = Encoder::new(&c).expect("encoder");
        let limit = std::time::Duration::from_secs(10);
        let mut watched = rusty_nvenc::WatchedEncoder::new(&c, limit).expect("watched");
        let (mut want, mut got, mut pts) = (Vec::new(), Vec::new(), 0u64);
        for (k, &(w, h)) in sizes.iter().enumerate() {
            let size = (w as u32, h as u32);
            if k > 0 {
                want.extend(plain.resize(size.0, size.1).expect("resize"));
                got.extend(watched.resize(size.0, size.1).expect("watched resize"));
            }
            for t in 0..8 {
                let f = sized_frame(w, h, t);
                let frame = Frame::from_nv12(&f, size.0, size.1, pts).expect("frame");
                want.extend(plain.encode(&frame).expect("encode"));
                got.extend(watched.encode(&frame).expect("watched encode"));
                pts += 1;
            }
        }
        plain.finish().expect("finish");
        watched.finish().expect("watched finish");
        while let Some(p) = plain.receive_packet().expect("packet") {
            want.push(p);
        }
        while let Some(p) = watched.receive_packet().expect("watched packet") {
            got.push(p);
        }
        assert_eq!(want.len(), 32, "b{b}: every frame once");
        assert_eq!(got, want, "b{b}");
    }
}

/// A resize that is refused loses no packet. Refused for its size, before
/// anything was disturbed, the stream is the one without the attempt; refused
/// by the driver, after the pictures in flight were taken out, they come out
/// next, in order.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn a_refused_resize_keeps_every_packet() {
    fn run(c: &Config, refuse: Option<(u32, u32)>) -> Vec<Packet> {
        let mut e = Encoder::new(c).expect("encoder");
        let mut packets = Vec::new();
        for t in 0..20u64 {
            if let (10, Some((w, h))) = (t, refuse) {
                assert!(e.resize(w, h).is_err(), "the resize must be refused");
                assert_eq!((e.width(), e.height()), (640, 360));
                assert_eq!(e.packets_received() as usize, packets.len());
            }
            let f = sized_frame(640, 360, t as usize);
            let frame = Frame::from_nv12(&f, 640, 360, t).expect("frame");
            packets.extend(e.encode(&frame).expect("encode"));
        }
        e.finish().expect("finish");
        while let Some(p) = e.receive_packet().expect("packet") {
            packets.push(p);
        }
        assert_eq!(e.packets_received(), 20);
        packets
    }
    for codec in [rusty_nvenc::Codec::H264, rusty_nvenc::Codec::Hevc] {
        for b in [0u32, 2] {
            let mut c = match codec {
                rusty_nvenc::Codec::H264 => Config::h264(640, 360),
                _ => Config::hevc(640, 360),
            };
            c.b_frames = Some(b);
            c.max_size = Some((640, 360));
            let want = run(&c, None);
            assert_eq!(run(&c, Some((1280, 720))), want, "{codec} b{b}");

            #[cfg(feature = "fault-injection")]
            {
                c.fault = Some(rusty_nvenc::Fault::ResizeRefused);
                let got = run(&c, Some((320, 180)));
                // The stream was ended to empty the encoder, so the bytes
                // after it may differ; the frames may not.
                let mut frames: Vec<u64> = got.iter().map(|p| p.pts).collect();
                frames.sort_unstable();
                assert_eq!(frames, (0..20).collect::<Vec<_>>(), "{codec} b{b}");
                assert!(got.windows(2).all(|p| p[0].dts < p[1].dts), "{codec} b{b}");
            }
        }
    }
}

/// Variable bitrate with a ceiling holds roughly to its average and decodes.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn vbr_with_a_ceiling_encodes_and_decodes() {
    let source = clip(60);
    let mut config = low_latency_hevc(1_000_000);
    let mut b = Bitrate::new(1_000_000);
    b.max = Some(2_000_000);
    b.vbv_buffer_size = Some(200_000);
    config.rate_control = RateControl::Vbr(b);
    config.tuning = rusty_nvenc::Tuning::LowLatency;
    let packets = encode(&config, &source).expect("encode");
    assert_eq!(packets.len(), source.len());
    let (n, _, luma, _) = hevc_decode_and_score(&stream(&packets), &widen(&source));
    assert_eq!(n, source.len());
    assert!(luma > 25.0, "luma {luma:.2} dB");
    let bits: usize = packets[1..].iter().map(|p| p.data.len() * 8).sum();
    let rate = bits as f64 * 30.0 / (packets.len() - 1) as f64;
    println!("VBR: {rate:.0} bit/s for a 1 Mbit/s average, 2 Mbit/s ceiling");
    assert!(rate < 2_000_000.0 * 1.1, "{rate}");
}

/// A moving gradient at any size, NV12.
fn sized_frame(w: usize, h: usize, t: usize) -> Vec<u8> {
    let mut f = vec![128u8; w * h * 3 / 2];
    for y in 0..h {
        for x in 0..w {
            f[y * w + x] = (((x + 3 * t) * 255 / w + y * 200 / h) % 220 + 16) as u8;
        }
    }
    f
}

/// `Encoder::resize`: smaller, then larger than at the start, within the
/// maximum size, with and without B-frames. Every frame comes out once, the
/// first picture of each size is an IDR, decode timestamps keep rising, and
/// the whole stream decodes with each picture at its size.
#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn resize_changes_the_picture_size_in_place() {
    let sizes = [(640usize, 360usize), (320, 180), (960, 540)];
    for codec in [rusty_nvenc::Codec::H264, rusty_nvenc::Codec::Hevc] {
        for b in [0u32, 2] {
            let mut c = match codec {
                rusty_nvenc::Codec::H264 => Config::h264(640, 360),
                _ => Config::hevc(640, 360),
            };
            c.rate_control = RateControl::const_qp(24);
            c.gop_length = Some(Config::INFINITE_GOP);
            c.b_frames = Some(b);
            c.max_size = Some((960, 540));
            let mut e = Encoder::new(&c).expect("encoder");
            let (mut packets, mut keys_at, mut index) = (Vec::new(), Vec::new(), 0u64);
            for (k, &(w, h)) in sizes.iter().enumerate() {
                if k > 0 {
                    packets.extend(e.resize(w as u32, h as u32).expect("resize"));
                    keys_at.push(index);
                    assert_eq!((e.width(), e.height()), (w as u32, h as u32));
                }
                for t in 0..12 {
                    let f = sized_frame(w, h, t);
                    let frame = Frame::from_nv12(&f, w as u32, h as u32, index).expect("frame");
                    packets.extend(e.encode(&frame).expect("encode"));
                    index += 1;
                }
            }
            e.finish().expect("finish");
            while let Some(p) = e.receive_packet().expect("packet") {
                packets.push(p);
            }
            assert_eq!(packets.len(), 36, "{codec} b{b}: every frame once");
            for k in &keys_at {
                let p = packets.iter().find(|p| p.pts == *k).expect("packet");
                assert!(p.keyframe, "{codec} b{b}: frame {k} starts a new size");
            }
            let dts: Vec<i64> = packets.iter().map(|p| p.dts).collect();
            assert!(
                dts.windows(2).all(|w| w[0] < w[1]),
                "{codec} b{b}: dts {dts:?}"
            );
            let stream: Vec<u8> = packets.iter().flat_map(|p| p.data.clone()).collect();
            let got: Vec<(usize, usize)> = match codec {
                rusty_nvenc::Codec::H264 => rusty_h264::Decoder::new()
                    .decode_stream(&stream)
                    .expect("decode")
                    .iter()
                    .map(|f| (f.width, f.height))
                    .collect(),
                _ => {
                    let mut d = rusty_h265::Decoder::new();
                    d.push_annexb(&stream, None).expect("decode");
                    d.flush();
                    let mut v = Vec::new();
                    while let Ok(f) = d.next_frame() {
                        v.push((f.width, f.height));
                    }
                    v
                }
            };
            let want: Vec<(usize, usize)> = sizes.iter().flat_map(|&s| [s; 12]).collect();
            assert_eq!(got, want, "{codec} b{b}");
            println!("{codec} b{b}: 3 sizes, {} bytes, decodes", stream.len());
        }
    }
    // Refused: odd, and above the maximum. The encoder goes on.
    let mut c = Config::h264(640, 360);
    c.b_frames = Some(0);
    c.output_delay = Some(0);
    let mut e = Encoder::new(&c).expect("encoder");
    assert!(matches!(
        e.resize(641, 360),
        Err(Error::InvalidConfig { .. })
    ));
    assert!(matches!(
        e.resize(2560, 1440),
        Err(Error::InvalidConfig { .. })
    ));
    let f = sized_frame(640, 360, 0);
    assert!(e
        .encode(&Frame::from_nv12(&f, 640, 360, 0).expect("frame"))
        .expect("encode")
        .is_some());
}
