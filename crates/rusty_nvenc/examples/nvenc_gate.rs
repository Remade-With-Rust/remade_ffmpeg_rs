//! The stream gates of `docs/plans/nvenc-enc.md` section 5.2, for one clip.
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_gate -- \
//!     clip.nv12 1280 720 out/clip --qp 23 --gop 30 --bf 0
//! cargo run --release -p rusty_nvenc --example nvenc_gate -- \
//!     clip.p010 1280 720 out/clip --codec hevc --p010 --qp 23
//! ```
//!
//! It encodes a raw NV12 file (or, with `--p010`, a raw little-endian P010
//! file) on the GPU and checks, in its own code:
//!
//! - **frame accounting**: one packet per frame, every frame index exactly
//!   once, timestamps carried through, the keyframe flag set exactly on the
//!   packets that hold an IDR slice, and (without B-frames) an IDR exactly
//!   every `gop` frames;
//! - **our decoder accepts the stream**: `rusty_h264` or `rusty_h265`
//!   decodes every picture, at the input's bit depth;
//! - **quality**: PSNR of the decoded pictures against the source, per plane,
//!   against a floor.
//!
//! It writes `<prefix>.h264` or `<prefix>.hevc` (the stream) and
//! `<prefix>.dec.yuv` (what our decoder made of it, planar 4:2:0: bytes for
//! 8-bit, little-endian 16-bit samples for 10-bit, FFmpeg's `yuv420p` and
//! `yuv420p10le`), so that a script can hand the same stream to FFmpeg and
//! compare the two decodes byte for byte.
//!
//! The last lines of output are `key=value` pairs for scripts. Exit status:
//! 0 all gates pass, 1 a gate failed, 2 the encoder returned an error.
//!
//! Helper modes work on files and need no GPU:
//!
//! ```sh
//! nvenc_gate decode <in.h264> <out.yuv>             # rusty_h264, planar 4:2:0 out
//! nvenc_gate decode-hevc <in.hevc> <out.yuv>        # rusty_h265, planar 4:2:0 out
//! nvenc_gate psnr <src.nv12> <width> <height> <decoded.yuv>
//! nvenc_gate psnr10 <src.p010> <width> <height> <decoded.yuv>
//! ```

use std::process::ExitCode;

use rusty_nvenc::{
    Codec, Config, Encoder, EntropyCoding, Error, Frame, Packet, PictureType, PixelFormat, Preset,
    Profile, RateControl, Sample, Tuning,
};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

struct Args {
    input: String,
    /// HEVC rather than H.264.
    hevc: bool,
    /// The input file is P010 (16-bit little-endian samples), not NV12.
    p010: bool,
    width: u32,
    height: u32,
    prefix: String,
    config: Config,
    frames: Option<usize>,
    min_psnr: f64,
    /// Extra bytes at the end of every source row, to exercise a stride
    /// larger than the width.
    stride_pad: usize,
    /// Send frames without collecting packets until the encoder is full.
    late: bool,
    /// Tell the encoder the rows are this many bytes further apart (or, if
    /// negative, closer) than they are: a caller's wrong stride. The data
    /// does not move.
    lie_stride: i64,
}

fn usage() -> ! {
    eprintln!(
        "usage: nvenc_gate <in.nv12|in.p010> <width> <height> <out-prefix> [--codec h264|hevc] \
         [--p010] [--qp N] [--preset p1..p7] \
         [--tune hq|ll|ull] [--gop N] [--bf N] [--profile baseline|main|high|main10|auto] \
         [--aud on|off] \
         [--entropy cabac|cavlc] [--t8x8 on|off] [--pic-timing on|off] \
         [--bitstream-restriction on|off] [--slices N] [--fps N] [--frames N] [--min-psnr DB] \
         [--stride-pad BYTES] [--lie-stride BYTES] [--late] [--output-delay N] \n         [--fault NAME[=N]]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let (Some(input), Some(w), Some(h), Some(prefix)) =
        (it.next(), it.next(), it.next(), it.next())
    else {
        usage()
    };
    let (Ok(width), Ok(height)) = (w.parse(), h.parse()) else {
        usage()
    };
    // The codec and the input format decide the configuration everything
    // else is written over, so they are read first.
    let rest: Vec<String> = it.collect();
    let hevc = rest.windows(2).any(|w| w[0] == "--codec" && w[1] == "hevc");
    let p010 = rest.iter().any(|a| a == "--p010");
    let mut config = if hevc {
        Config::hevc(width, height)
    } else {
        Config::h264(width, height)
    };
    if p010 {
        config.pixel_format = PixelFormat::P010;
    }
    let mut it = rest.into_iter();
    let mut args = Args {
        input,
        hevc,
        p010,
        width,
        height,
        prefix,
        config,
        frames: None,
        min_psnr: 35.0,
        stride_pad: 0,
        late: false,
        lie_stride: 0,
    };
    while let Some(flag) = it.next() {
        if flag == "--late" {
            args.late = true;
            continue;
        }
        if flag == "--p010" {
            continue;
        }
        let Some(value) = it.next() else { usage() };
        let number = || value.parse::<u32>().unwrap_or_else(|_| usage());
        match flag.as_str() {
            "--qp" => args.config.rate_control = RateControl::const_qp(number() as u8),
            "--preset" => {
                args.config.preset = *Preset::ALL
                    .iter()
                    .find(|p| p.name() == value)
                    .unwrap_or_else(|| usage());
            }
            "--tune" => {
                args.config.tuning = match value.as_str() {
                    "hq" => Tuning::HighQuality,
                    "ll" => Tuning::LowLatency,
                    "ull" => Tuning::UltraLowLatency,
                    _ => usage(),
                };
            }
            "--codec" => {
                if !matches!(value.as_str(), "h264" | "hevc") {
                    usage()
                }
            }
            "--gop" => args.config.gop_length = Some(number()),
            "--bf" => args.config.b_frames = Some(number()),
            "--profile" => {
                args.config.profile = match (value.as_str(), args.hevc) {
                    ("baseline", false) => Profile::H264Baseline,
                    ("main", false) => Profile::H264Main,
                    ("high", false) => Profile::H264High,
                    ("main", true) => Profile::HevcMain,
                    ("main10", true) => Profile::HevcMain10,
                    ("auto", _) => Profile::Auto,
                    _ => usage(),
                };
            }
            "--entropy" => {
                args.config.h264.entropy_coding = Some(match value.as_str() {
                    "cabac" => EntropyCoding::Cabac,
                    "cavlc" => EntropyCoding::Cavlc,
                    _ => usage(),
                });
            }
            "--t8x8" => args.config.h264.transform_8x8 = Some(value == "on"),
            "--pic-timing" if args.hevc => {
                args.config.hevc.picture_timing_sei = Some(value == "on");
            }
            "--pic-timing" => args.config.h264.picture_timing_sei = Some(value == "on"),
            "--aud" => args.config.hevc.access_unit_delimiters = Some(value == "on"),
            "--bitstream-restriction" => {
                args.config.h264.bitstream_restriction = Some(value == "on");
            }
            "--slices" if args.hevc => args.config.hevc.slices = Some(number()),
            "--slices" => args.config.h264.slices = Some(number()),
            "--fps" => args.config.frame_rate = (number(), 1),
            "--output-delay" => args.config.output_delay = Some(number()),
            "--frames" => args.frames = Some(number() as usize),
            "--min-psnr" => args.min_psnr = value.parse().unwrap_or_else(|_| usage()),
            "--stride-pad" => args.stride_pad = number() as usize,
            "--lie-stride" => args.lie_stride = value.parse().unwrap_or_else(|_| usage()),
            "--fault" => set_fault(&mut args.config, &value),
            _ => usage(),
        }
    }
    args
}

#[cfg(feature = "fault-injection")]
fn set_fault(config: &mut Config, spec: &str) {
    use rusty_nvenc::Fault;
    // The number may be decimal or, for version words, hexadecimal.
    let number = |n: &str| match n.strip_prefix("0x") {
        Some(hex) => u32::from_str_radix(hex, 16).unwrap_or_else(|_| usage()),
        None => n.parse::<u32>().unwrap_or_else(|_| usage()),
    };
    let (name, n) = match spec.split_once('=') {
        Some((name, n)) => (name, number(n)),
        None => (spec, 0),
    };
    config.fault = Some(match name {
        "init-version" => Fault::InitializeParamsVersion(n),
        "config-version" => Fault::ConfigVersion(n),
        "pic-version" => Fault::PicParamsVersion(n),
        "register-pitch" => Fault::RegisterPitch(n),
        "pic-pitch" => Fault::PicParamsPitch(n),
        "register-iyuv" => Fault::RegisterAsIyuv,
        "hevc-depth" => Fault::HevcBitDepthMinus8(n),
        _ => usage(),
    });
}

#[cfg(not(feature = "fault-injection"))]
fn set_fault(_config: &mut Config, _spec: &str) {
    eprintln!("--fault needs the crate built with --features fault-injection");
    std::process::exit(2)
}

/// The NAL unit type in the first header byte: five bits for H.264, the six
/// after the forbidden bit for HEVC.
fn nal_type(header: u8, hevc: bool) -> u8 {
    if hevc {
        (header >> 1) & 0x3f
    } else {
        header & 0x1f
    }
}

/// The NAL unit types of one codec that matter here.
struct NalKinds {
    idr: &'static [u8],
    sps: u8,
    pps: u8,
    /// HEVC's video parameter set; none for H.264.
    vps: Option<u8>,
    hevc: bool,
}

impl NalKinds {
    fn new(hevc: bool) -> Self {
        if hevc {
            // IDR_W_RADL and IDR_N_LP; VPS, SPS, PPS.
            Self {
                idr: &[19, 20],
                sps: 33,
                pps: 34,
                vps: Some(32),
                hevc,
            }
        } else {
            Self {
                idr: &[5],
                sps: 7,
                pps: 8,
                vps: None,
                hevc,
            }
        }
    }

    fn is_slice(&self, t: u8) -> bool {
        if self.hevc {
            // Every VCL type.
            t < 32
        } else {
            t == 1 || t == 5
        }
    }
}

/// The NAL unit types in an Annex B buffer, in order.
fn nal_types(data: &[u8], hevc: bool) -> Vec<u8> {
    let mut types = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if let Some(header) = data.get(i + 3) {
                types.push(nal_type(*header, hevc));
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    types
}

/// The payloads (header bytes included) of the NAL units of one type.
fn nal_payloads(data: &[u8], wanted: u8, hevc: bool) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &start) in starts.iter().enumerate() {
        let mut end = starts.get(k + 1).map_or(data.len(), |next| next - 3);
        // A four-byte start code leaves one zero belonging to the next unit.
        while end > start && data[end - 1] == 0 {
            end -= 1;
        }
        if data
            .get(start)
            .is_some_and(|&h| nal_type(h, hevc) == wanted)
        {
            out.push(&data[start..end]);
        }
    }
    out
}

/// PSNR in dB of two equally long planes of `bits`-bit samples; infinite for
/// identical ones.
fn psnr(a: &[u16], b: &[u16], bits: u32) -> f64 {
    assert_eq!(a.len(), b.len());
    let sse: u64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = i64::from(x) - i64::from(y);
            (d * d) as u64
        })
        .sum();
    if sse == 0 {
        return f64::INFINITY;
    }
    let mse = sse as f64 / a.len() as f64;
    let peak = f64::from((1u32 << bits) - 1);
    10.0 * (peak * peak / mse).log10()
}

struct Gates {
    failed: Vec<String>,
}

impl Gates {
    fn check(&mut self, ok: bool, what: impl FnOnce() -> String) {
        if !ok {
            let what = what();
            println!("GATE FAIL: {what}");
            self.failed.push(what);
        }
    }
}

fn encode<S: Sample>(
    args: &Args,
    source: &[S],
    frame_samples: usize,
    n: usize,
    pad: S,
) -> Result<(Encoder, Vec<Packet>), Error> {
    let (w, h) = (args.width as usize, args.height as usize);
    let mut encoder = Encoder::new(&args.config)?;
    let mut packets = Vec::with_capacity(n);

    // With a stride pad, each frame is laid out again with padded rows filled
    // with a value no picture row has, so reading a pad sample shows up as
    // lost quality.
    let stride = w + args.stride_pad;
    let mut padded = vec![pad; stride * (h + h / 2)];

    for i in 0..n {
        let raw = &source[i * frame_samples..(i + 1) * frame_samples];
        let mut frame = if args.stride_pad == 0 {
            Frame {
                y: &raw[..w * h],
                y_stride: w,
                uv: &raw[w * h..],
                uv_stride: w,
                pts: i as u64,
                duration: 0,
                force_keyframe: false,
            }
        } else {
            for row in 0..h + h / 2 {
                padded[row * stride..row * stride + w]
                    .copy_from_slice(&raw[row * w..(row + 1) * w]);
            }
            Frame {
                y: &padded[..stride * h],
                y_stride: stride,
                uv: &padded[stride * h..],
                uv_stride: stride,
                pts: i as u64,
                duration: 0,
                force_keyframe: false,
            }
        };
        frame.pts = 1000 + 40 * i as u64;
        frame.duration = 40;
        let lie = |stride: usize| usize::try_from(stride as i64 + args.lie_stride).unwrap_or(0);
        frame.y_stride = lie(frame.y_stride);
        frame.uv_stride = lie(frame.uv_stride);

        if args.late {
            // Collect only when the encoder says it is full.
            loop {
                match encoder.send_frame(&frame) {
                    Ok(()) => break,
                    Err(Error::QueueFull) => {
                        while let Some(p) = encoder.receive_packet()? {
                            packets.push(p);
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        } else if let Some(p) = encoder.encode(&frame)? {
            packets.push(p);
        }
    }
    encoder.finish()?;
    while let Some(p) = encoder.receive_packet()? {
        packets.push(p);
    }
    Ok((encoder, packets))
}

/// Samples of a raw file: bytes for 8-bit, little-endian pairs for 10-bit,
/// as plain numbers. A 10-bit source in P010 is shifted down to its ten
/// bits; a decoded 10-bit picture already holds them in the low bits.
fn samples(data: &[u8], ten_bit: bool, p010: bool) -> Vec<u16> {
    if ten_bit {
        data.chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) >> if p010 { 6 } else { 0 })
            .collect()
    } else {
        data.iter().map(|&b| u16::from(b)).collect()
    }
}

/// Mean and worst-frame PSNR of planar 4:2:0 pictures against an NV12 (or,
/// with `ten_bit`, P010) source, per plane, over the frames both hold.
fn psnr_report(
    source: &[u8],
    decoded: &[u8],
    w: usize,
    h: usize,
    ten_bit: bool,
) -> ([f64; 3], [f64; 3], usize, usize) {
    let bits = if ten_bit { 10 } else { 8 };
    let source = samples(source, ten_bit, true);
    let decoded = samples(decoded, ten_bit, false);
    let frame_samples = w * h * 3 / 2;
    let n = (source.len() / frame_samples).min(decoded.len() / frame_samples);
    let (mut sum, mut worst) = ([0f64; 3], [f64::INFINITY; 3]);
    let mut worst_frame = 0usize;
    let (mut su, mut sv) = (vec![0u16; w * h / 4], vec![0u16; w * h / 4]);
    for i in 0..n {
        let raw = &source[i * frame_samples..(i + 1) * frame_samples];
        let dec = &decoded[i * frame_samples..(i + 1) * frame_samples];
        for (k, pair) in raw[w * h..].chunks_exact(2).enumerate() {
            su[k] = pair[0];
            sv[k] = pair[1];
        }
        let (dy, dc) = dec.split_at(w * h);
        let (du, dv) = dc.split_at(w * h / 4);
        let p = [
            psnr(&raw[..w * h], dy, bits),
            psnr(&su, du, bits),
            psnr(&sv, dv, bits),
        ];
        if p[0] < worst[0] {
            worst_frame = i;
        }
        for c in 0..3 {
            // An identical plane is capped so the mean stays finite.
            sum[c] += p[c].min(100.0);
            worst[c] = worst[c].min(p[c]);
        }
    }
    let count = n.max(1) as f64;
    (
        [sum[0] / count, sum[1] / count, sum[2] / count],
        worst,
        worst_frame,
        n,
    )
}

/// Decodes an HEVC stream with `rusty_h265`: the pictures as planar 4:2:0
/// (bytes for 8-bit, little-endian 16-bit samples above), their number, and
/// the bit depth of the first. A decoder error on any NAL unit is a failure.
fn decode_hevc(stream: &[u8]) -> Result<(Vec<u8>, usize, u8), String> {
    let mut decoder = rusty_h265::Decoder::new();
    decoder
        .push_annexb(stream, None)
        .map_err(|e| format!("{e:?}"))?;
    decoder.flush();
    let (mut yuv, mut frames, mut depth) = (Vec::new(), 0usize, 0u8);
    while let Ok(frame) = decoder.next_frame() {
        if frames == 0 {
            depth = frame.bit_depth();
        } else if frame.bit_depth() != depth {
            return Err(format!(
                "picture {frames} has bit depth {} after {depth}",
                frame.bit_depth()
            ));
        }
        frame.write_yuv(&mut yuv);
        frames += 1;
    }
    Ok((yuv, frames, depth))
}

/// `nvenc_gate decode`, `decode-hevc`, `psnr` and `psnr10`.
fn helper_mode(mode: &str, rest: &[String]) -> ExitCode {
    let read = |path: &String| {
        std::fs::read(path).unwrap_or_else(|e| {
            eprintln!("cannot read {path}: {e}");
            std::process::exit(2)
        })
    };
    match (mode, rest) {
        ("decode", [input, output]) => {
            let stream = read(input);
            match rusty_h264::Decoder::new().decode_stream(&stream) {
                Ok(frames) => {
                    let mut yuv = Vec::new();
                    for f in &frames {
                        yuv.extend_from_slice(&f.y);
                        yuv.extend_from_slice(&f.u);
                        yuv.extend_from_slice(&f.v);
                    }
                    if let Err(e) = std::fs::write(output, &yuv) {
                        eprintln!("cannot write {output}: {e}");
                        return ExitCode::from(2);
                    }
                    println!("decoded={}", frames.len());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    println!("rusty_h264_error={e:?}");
                    ExitCode::from(1)
                }
            }
        }
        ("decode-hevc", [input, output]) => match decode_hevc(&read(input)) {
            Ok((yuv, frames, depth)) => {
                if let Err(e) = std::fs::write(output, &yuv) {
                    eprintln!("cannot write {output}: {e}");
                    return ExitCode::from(2);
                }
                println!("decoded={frames}");
                println!("bit_depth={depth}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                println!("rusty_h265_error={e}");
                ExitCode::from(1)
            }
        },
        ("psnr" | "psnr10", [source, w, h, decoded]) => {
            let (Ok(w), Ok(h)) = (w.parse::<usize>(), h.parse::<usize>()) else {
                usage()
            };
            let (mean, worst, worst_frame, n) =
                psnr_report(&read(source), &read(decoded), w, h, mode == "psnr10");
            println!("frames={n}");
            println!("psnr_y={:.4}", mean[0]);
            println!("psnr_u={:.4}", mean[1]);
            println!("psnr_v={:.4}", mean[2]);
            println!("psnr_y_min={:.4}", worst[0]);
            println!("psnr_y_min_frame={worst_frame}");
            ExitCode::SUCCESS
        }
        _ => usage(),
    }
}

fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if let Some(mode) = raw
        .first()
        .filter(|m| matches!(m.as_str(), "decode" | "decode-hevc" | "psnr" | "psnr10"))
    {
        return helper_mode(mode, &raw[1..]);
    }
    let args = parse_args();
    let (w, h) = (args.width as usize, args.height as usize);
    let sample_bytes = if args.p010 { 2 } else { 1 };
    let frame_samples = w * h * 3 / 2;
    let frame_bytes = frame_samples * sample_bytes;
    let source = match std::fs::read(&args.input) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("cannot read {}: {e}", args.input);
            return ExitCode::from(2);
        }
    };
    let n = (source.len() / frame_bytes).min(args.frames.unwrap_or(usize::MAX));
    if n == 0 {
        eprintln!(
            "{} holds no whole {w}x{h} {} frame",
            args.input,
            if args.p010 { "P010" } else { "NV12" }
        );
        return ExitCode::from(2);
    }

    let encoded = if args.p010 {
        let source16: Vec<u16> = source
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect();
        encode(&args, &source16, frame_samples, n, 0xA5A5u16)
    } else {
        encode(&args, &source, frame_samples, n, 0xA5u8)
    };
    let (encoder, packets) = match encoded {
        Ok(done) => done,
        Err(e) => {
            println!("ENCODE ERROR: {e}");
            println!("error={e:?}");
            return ExitCode::from(2);
        }
    };
    let (gop, b_frames) = (encoder.gop_length(), encoder.b_frames());
    println!(
        "encoder: {} {w}x{h} {:?}, gop {gop}, {b_frames} B-frames, surface pitch {}, {} frames sent, {} packets",
        if args.hevc { "HEVC" } else { "H.264" },
        encoder.pixel_format(),
        encoder.input_pitch(),
        encoder.frames_sent(),
        encoder.packets_received()
    );
    let kinds = NalKinds::new(args.hevc);
    let hevc = args.hevc;

    let mut gates = Gates { failed: Vec::new() };

    // ---- Gate 4: frame accounting -------------------------------------
    gates.check(packets.len() == n, || {
        format!("{n} frames in, {} packets out", packets.len())
    });
    let mut seen = vec![0u32; n];
    for p in &packets {
        if let Some(count) = seen.get_mut(p.frame_index as usize) {
            *count += 1;
        }
        gates.check(
            p.pts == 1000 + 40 * u64::from(p.frame_index) && p.duration == 40,
            || {
                format!(
                    "frame {} came back with pts {} duration {}",
                    p.frame_index, p.pts, p.duration
                )
            },
        );
    }
    gates.check(seen.iter().all(|&c| c == 1), || {
        "some frame index is missing or repeated in the output".to_owned()
    });
    // Decode timestamps: the frames' timestamps in input order, shifted
    // back by the B-frame count; so rising, and never after presentation.
    for (k, p) in packets.iter().enumerate() {
        let expected = 1000 + 40 * (k as i64 - i64::from(b_frames));
        gates.check(
            p.dts == expected && u64::try_from(p.dts).is_ok_and(|dts| dts <= p.pts),
            || {
                format!(
                    "packet {k} (frame {}) has dts {} with pts {}; expected dts {expected}",
                    p.frame_index, p.dts, p.pts
                )
            },
        );
    }
    if b_frames == 0 {
        gates.check(
            packets
                .windows(2)
                .all(|p| p[0].frame_index + 1 == p[1].frame_index),
            || "without B-frames the packets must come out in input order".to_owned(),
        );
    }
    let mut last_keyframe: Option<u32> = None;
    let mut idr_packets = 0usize;
    let mut types = [0usize; 4];
    for p in &packets {
        let nals = nal_types(&p.data, hevc);
        let has_idr = nals.iter().any(|t| kinds.idr.contains(t));
        let slices = nals.iter().filter(|&&t| kinds.is_slice(t)).count();
        idr_packets += usize::from(has_idr);
        match p.picture_type {
            PictureType::Idr => types[0] += 1,
            PictureType::I => types[1] += 1,
            PictureType::P => types[2] += 1,
            PictureType::B => types[3] += 1,
            _ => {}
        }
        gates.check(p.keyframe == has_idr, || {
            format!(
                "frame {}: keyframe flag {} but NAL types {nals:?}",
                p.frame_index, p.keyframe
            )
        });
        gates.check(slices >= 1, || {
            format!(
                "frame {}: packet holds no slice (NAL types {nals:?})",
                p.frame_index
            )
        });
        if has_idr {
            let vps = kinds.vps.is_none_or(|v| nals.contains(&v));
            gates.check(
                vps && nals.contains(&kinds.sps) && nals.contains(&kinds.pps),
                || {
                    format!(
                        "frame {}: IDR without its parameter sets ({nals:?})",
                        p.frame_index
                    )
                },
            );
        }
        // The keyframe distance is an upper bound, not a schedule: with
        // lookahead (presets P6 and P7) the driver adds keyframes of its own
        // at scene changes, and FFmpeg's stream has the same ones. Without
        // B-frames the packets are in frame order, so the gap can be
        // measured here.
        if b_frames == 0 && gop != u32::MAX {
            if p.keyframe {
                last_keyframe = Some(p.frame_index);
            }
            gates.check(
                last_keyframe.is_some_and(|k| p.frame_index - k < gop),
                || {
                    format!(
                        "frame {}: no keyframe within the keyframe distance of {gop} (last at {last_keyframe:?})",
                        p.frame_index
                    )
                },
            );
        }
    }
    gates.check(packets.first().is_some_and(|p| p.keyframe), || {
        "the first packet is not a keyframe".to_owned()
    });

    let stream: Vec<u8> = packets
        .iter()
        .flat_map(|p| p.data.iter().copied())
        .collect();
    let stream_path = format!("{}.{}", args.prefix, if hevc { "hevc" } else { "h264" });
    if let Err(e) = std::fs::write(&stream_path, &stream) {
        eprintln!("cannot write {stream_path}: {e}");
        return ExitCode::from(2);
    }

    // The parameter sets the encoder reports are the ones in the stream.
    let (sps, pps) = (
        nal_payloads(&stream, kinds.sps, hevc),
        nal_payloads(&stream, kinds.pps, hevc),
    );
    let vps = kinds.vps.map(|v| nal_payloads(&stream, v, hevc));
    match encoder.parameter_sets() {
        Ok(sets) => {
            let (set_sps, set_pps) = (
                nal_payloads(&sets, kinds.sps, hevc),
                nal_payloads(&sets, kinds.pps, hevc),
            );
            let set_vps = kinds.vps.map(|v| nal_payloads(&sets, v, hevc));
            let vps_ok = match (&vps, &set_vps) {
                (Some(a), Some(b)) => b.len() == 1 && a.first() == b.first(),
                _ => true,
            };
            gates.check(
                vps_ok
                    && set_sps.len() == 1
                    && set_pps.len() == 1
                    && sps.first() == set_sps.first()
                    && pps.first() == set_pps.first(),
                || "parameter_sets() differs from the parameter sets in the stream".to_owned(),
            );
        }
        Err(e) => gates.check(false, || format!("parameter_sets() failed: {e}")),
    }
    // profile_idc: H.264, the byte after the NAL header; HEVC, the low five
    // bits of the first profile_tier_level byte, after the two-byte header
    // and the VPS id / sub-layer byte.
    let profile_idc = sps.first().map_or(0, |s| {
        if hevc {
            s.get(3).map_or(0, |b| b & 0x1f)
        } else {
            s.get(1).copied().unwrap_or(0)
        }
    });
    // pps_id and sps_id are both 0 here (one bit each as ue(v)), so the
    // entropy_coding_mode_flag is the third bit of the PPS payload.
    let cabac = hevc
        || pps
            .first()
            .and_then(|p| p.get(1))
            .is_some_and(|b| b & 0xC0 == 0xC0 && b & 0x20 != 0);
    println!(
        "stream: {} bytes, profile_idc {profile_idc}, {}, {} IDR / {} I / {} P / {} B",
        stream.len(),
        if cabac { "CABAC" } else { "CAVLC" },
        types[0],
        types[1],
        types[2],
        types[3]
    );

    // ---- Gate 1: our decoder accepts the stream ------------------------
    let ten_bit = args.p010;
    let (yuv, decoded_frames) = if hevc {
        match decode_hevc(&stream) {
            Ok((yuv, frames, depth)) => {
                let want = if ten_bit { 10 } else { 8 };
                gates.check(depth == want, || {
                    format!("rusty_h265 decoded {depth}-bit pictures, expected {want}-bit")
                });
                (yuv, frames)
            }
            Err(e) => {
                println!("GATE FAIL: rusty_h265 refused the stream: {e}");
                println!("rusty_h265_error={e}");
                println!("gates=FAIL");
                return ExitCode::from(1);
            }
        }
    } else {
        let decoded = match rusty_h264::Decoder::new().decode_stream(&stream) {
            Ok(frames) => frames,
            Err(e) => {
                println!("GATE FAIL: rusty_h264 refused the stream: {e}");
                println!("rusty_h264_error={e:?}");
                println!("gates=FAIL");
                return ExitCode::from(1);
            }
        };
        gates.check(
            decoded.iter().all(|f| f.width == w && f.height == h),
            || "rusty_h264 decoded a picture of another size".to_owned(),
        );
        let mut yuv = Vec::with_capacity(decoded.len() * frame_bytes);
        for f in &decoded {
            yuv.extend_from_slice(&f.y);
            yuv.extend_from_slice(&f.u);
            yuv.extend_from_slice(&f.v);
        }
        (yuv, decoded.len())
    };
    gates.check(decoded_frames == n, || {
        format!("our decoder decoded {decoded_frames} pictures from {n} frames")
    });
    gates.check(yuv.len() == n * frame_bytes, || {
        format!(
            "our decoder's pictures hold {} bytes, {n} frames of {w}x{h} hold {}",
            yuv.len(),
            n * frame_bytes
        )
    });
    let dec_path = format!("{}.dec.yuv", args.prefix);
    if let Err(e) = std::fs::write(&dec_path, &yuv) {
        eprintln!("cannot write {dec_path}: {e}");
        return ExitCode::from(2);
    }

    // ---- Gate 3: PSNR against the source -------------------------------
    let (mean, worst, worst_frame, _) = psnr_report(&source, &yuv, w, h, ten_bit);
    println!(
        "psnr: mean Y {:.3} U {:.3} V {:.3} dB; worst frame Y {:.3} (frame {worst_frame}) U {:.3} V {:.3}; floor {:.1}",
        mean[0], mean[1], mean[2], worst[0], worst[1], worst[2], args.min_psnr
    );
    gates.check(worst[0] >= args.min_psnr, || {
        format!(
            "worst luma PSNR {:.3} dB is under the floor {:.1}",
            worst[0], args.min_psnr
        )
    });
    gates.check(worst[1].min(worst[2]) >= args.min_psnr, || {
        format!(
            "worst chroma PSNR {:.3} dB is under the floor {:.1}",
            worst[1].min(worst[2]),
            args.min_psnr
        )
    });

    println!("codec={}", if hevc { Codec::Hevc } else { Codec::H264 });
    println!("bit_depth={}", if ten_bit { 10 } else { 8 });
    println!("stream_path={stream_path}");
    println!("frames={n}");
    println!("packets={}", packets.len());
    println!("bytes={}", stream.len());
    println!("idr={idr_packets}");
    println!("gop={gop}");
    println!("b_frames={b_frames}");
    println!("profile_idc={profile_idc}");
    println!("cabac={}", u8::from(cabac));
    println!("decoded={decoded_frames}");
    println!("psnr_y={:.4}", mean[0]);
    println!("psnr_u={:.4}", mean[1]);
    println!("psnr_v={:.4}", mean[2]);
    println!("psnr_y_min={:.4}", worst[0]);
    if gates.failed.is_empty() {
        println!("gates=PASS");
        ExitCode::SUCCESS
    } else {
        println!("gates=FAIL ({})", gates.failed.len());
        ExitCode::from(1)
    }
}
