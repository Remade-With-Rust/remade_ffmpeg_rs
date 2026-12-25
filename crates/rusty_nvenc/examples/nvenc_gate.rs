//! The stream gates of `docs/plans/nvenc-enc.md` section 5.2, for one clip.
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_gate -- \
//!     clip.nv12 1280 720 out/clip --qp 23 --gop 30 --bf 0
//! cargo run --release -p rusty_nvenc --example nvenc_gate -- \
//!     clip.p010 1280 720 out/clip --codec hevc --p010 --qp 23
//! cargo run --release -p rusty_nvenc --example nvenc_gate -- \
//!     clip.nv12 1280 720 out/clip --codec av1 --qp 100
//! ```
//!
//! It encodes a raw NV12 file (or, with `--p010`, a raw little-endian P010
//! file) on the GPU and checks, in its own code:
//!
//! - **frame accounting**: one packet per frame, every frame index exactly
//!   once, timestamps carried through, the keyframe flag set exactly on the
//!   packets that hold an IDR slice (AV1: a shown key frame), and (without
//!   B-frames) an IDR exactly every `gop` frames; for AV1 also exactly one
//!   shown frame per packet (a temporal unit);
//! - **our decoder accepts the stream**: `rusty_h264`, `rusty_h265` or
//!   `rusty_av1d` decodes every picture, at the stream's bit depth;
//! - **quality**: PSNR of the decoded pictures against the source, per plane,
//!   against a floor.
//!
//! It writes `<prefix>.h264`, `<prefix>.hevc` or `<prefix>.obu` (the stream;
//! AV1 as low-overhead OBUs, one temporal unit per packet) and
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
//! nvenc_gate decode-av1 <in.obu> <out.yuv>          # rusty_av1d, planar 4:2:0 out
//! nvenc_gate psnr <src.nv12> <width> <height> <decoded.yuv>
//! nvenc_gate psnr10 <src.p010> <width> <height> <decoded.yuv>
//! nvenc_gate psnr8to10 <src.nv12> <width> <height> <decoded10.yuv>
//! ```

use std::process::ExitCode;

use rusty_nvenc::{
    Av1Color, Bitrate, Config, ContentLight, Encoder, EntropyCoding, Error, Frame, HdrMetadata,
    IntraRefresh, Lookahead, LookaheadLevel, MasteringDisplay, MultiPass, Packet, PictureType,
    PixelFormat, Preset, Profile, RateControl, Sample, TargetQuality, Tuning,
};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

struct Args {
    input: String,
    /// HEVC rather than H.264.
    hevc: bool,
    /// AV1 rather than H.264.
    av1: bool,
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
    /// Frames to send with `force_keyframe` set.
    force_idr: Vec<usize>,
    /// Bitrate rate control: `cbr` or `vbr`, applied after the flags.
    rc: Option<String>,
    bitrate: Option<u32>,
    maxrate: Option<u32>,
    bufsize: Option<u32>,
    /// `--init-qp I,P,B`: the rate controller's starting QPs.
    init_qp: Option<(u8, u8, u8)>,
    /// `--qmin I,P,B` and `--qmax I,P,B`: the rate controller's QP limits.
    qmin: Option<(u8, u8, u8)>,
    qmax: Option<(u8, u8, u8)>,
    /// `--cq Q` (`24` or `24.5`): constant quality instead of a bitrate.
    cq: Option<TargetQuality>,
    /// `--reconfigure FRAME:BITRATE:BUFSIZE`: change the rate control in
    /// place before sending that frame.
    reconfigure: Option<(usize, u32, u32)>,
    /// Fail the run if a non-key picture exceeds the VBV buffer.
    vbv_strict: bool,
    /// `--encode-only`: stop once the stream is written and its packets are
    /// checked, before anything is decoded (gates 1 and 4 are not run).
    encode_only: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: nvenc_gate <in.nv12|in.p010> <width> <height> <out-prefix> [--codec h264|hevc|av1] \
         [--p010] [--qp N] [--preset p1..p7] \
         [--timing-info on|off] [--highbitdepth on|off] \
         [--color unspecified|P,T,M,FULL] [--av1-level SEQ_LEVEL_IDX] \
         [--tune hq|ll|ull|uhq] [--gop N] [--bf N] [--profile baseline|main|high|main10|auto] \
         [--aud on|off] \
         [--entropy cabac|cavlc] [--t8x8 on|off] [--pic-timing on|off] \
         [--bitstream-restriction on|off] [--slices N] [--fps N] [--frames N] [--min-psnr DB] \
         [--stride-pad BYTES] [--lie-stride BYTES] [--late] [--output-delay N] \n         [--rc cbr|vbr --bitrate BPS [--maxrate BPS] [--bufsize BITS|1frame]] [--zerolatency on|off] [--init-qp I,P,B] \n         [--cq Q [--maxrate BPS] [--bufsize BITS]] [--qmin I,P,B] [--qmax I,P,B] [--multipass disabled|qres|fullres] \n         [--lookahead N [--scenecut on|off] [--b-adapt on|off] [--lookahead-level 0..3|auto]] [--tf on|off] [--spatial-aq 0..15] [--temporal-aq on|off] \n         [--bp-sei on|off] [--force-idr N,M,...] [--reconfigure FRAME:BPS:BUFSIZE] [--vbv-strict] [--encode-only] [--gop N|inf] \n         [--hdr p3] [--refs N] [--intra-refresh PERIOD,COUNT,0|1] \n         [--fault NAME[=N]]"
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
    let av1 = rest.windows(2).any(|w| w[0] == "--codec" && w[1] == "av1");
    let p010 = rest.iter().any(|a| a == "--p010");
    let mut config = if hevc {
        Config::hevc(width, height)
    } else if av1 {
        Config::av1(width, height)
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
        av1,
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
        force_idr: Vec::new(),
        rc: None,
        bitrate: None,
        maxrate: None,
        bufsize: None,
        init_qp: None,
        qmin: None,
        qmax: None,
        cq: None,
        reconfigure: None,
        vbv_strict: false,
        encode_only: false,
    };
    let mut one_frame_vbv = false;
    while let Some(flag) = it.next() {
        if flag == "--late" {
            args.late = true;
            continue;
        }
        if flag == "--p010" {
            continue;
        }
        if flag == "--encode-only" {
            args.encode_only = true;
            continue;
        }
        if flag == "--vbv-strict" {
            args.vbv_strict = true;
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
                    "uhq" => Tuning::UltraHighQuality,
                    _ => usage(),
                };
            }
            "--codec" => {
                if !matches!(value.as_str(), "h264" | "hevc" | "av1") {
                    usage()
                }
            }
            "--gop" if value == "inf" => args.config.gop_length = Some(Config::INFINITE_GOP),
            "--gop" => args.config.gop_length = Some(number()),
            "--rc" => {
                if !matches!(value.as_str(), "cbr" | "vbr") {
                    usage()
                }
                args.rc = Some(value);
            }
            "--bitrate" => args.bitrate = Some(number()),
            "--maxrate" => args.maxrate = Some(number()),
            "--bufsize" if value == "1frame" => one_frame_vbv = true,
            "--bufsize" => args.bufsize = Some(number()),
            "--init-qp" => args.init_qp = Some(three_qps(&value)),
            "--qmin" => args.qmin = Some(three_qps(&value)),
            "--qmax" => args.qmax = Some(three_qps(&value)),
            "--cq" => {
                let q: f64 = value.parse().unwrap_or_else(|_| usage());
                args.cq = Some(TargetQuality::from_256ths((q * 256.0) as u16));
            }
            "--multipass" => {
                args.config.multi_pass = Some(match value.as_str() {
                    "disabled" => MultiPass::Disabled,
                    "qres" => MultiPass::QuarterResolution,
                    "fullres" => MultiPass::FullResolution,
                    _ => usage(),
                });
            }
            "--lookahead" => args.config.lookahead = Some(Lookahead::new(number() as u16)),
            "--scenecut" | "--b-adapt" => {
                let Some(l) = &mut args.config.lookahead else {
                    usage()
                };
                *(if flag == "--scenecut" {
                    &mut l.adaptive_i
                } else {
                    &mut l.adaptive_b
                }) = value == "on";
            }
            "--spatial-aq" => args.config.spatial_aq = Some(number() as u8),
            "--temporal-aq" => args.config.temporal_aq = Some(value == "on"),
            "--zerolatency" => args.config.zero_reorder_delay = Some(value == "on"),
            "--bp-sei" if args.hevc => args.config.hevc.buffering_period_sei = Some(value == "on"),
            "--bp-sei" => args.config.h264.buffering_period_sei = Some(value == "on"),
            "--force-idr" => {
                args.force_idr = value
                    .split(',')
                    .map(|t| t.parse().unwrap_or_else(|_| usage()))
                    .collect();
            }
            "--reconfigure" => {
                let v: Vec<u32> = value
                    .split(':')
                    .map(|t| t.parse().unwrap_or_else(|_| usage()))
                    .collect();
                let [f, b, s] = v[..] else { usage() };
                args.reconfigure = Some((f as usize, b, s));
            }
            "--lookahead-level" => {
                args.config.lookahead_level = Some(match value.as_str() {
                    "0" => LookaheadLevel::Level0,
                    "1" => LookaheadLevel::Level1,
                    "2" => LookaheadLevel::Level2,
                    "3" => LookaheadLevel::Level3,
                    "auto" => LookaheadLevel::Auto,
                    _ => usage(),
                });
            }
            "--tf" => args.config.temporal_filter = Some(value == "on"),
            "--bf" => args.config.b_frames = Some(number()),
            "--profile" => {
                args.config.profile = match (value.as_str(), args.hevc, args.av1) {
                    ("main", _, true) => Profile::Av1Main,
                    ("baseline", false, false) => Profile::H264Baseline,
                    ("main", false, false) => Profile::H264Main,
                    ("high", false, false) => Profile::H264High,
                    ("main", true, _) => Profile::HevcMain,
                    ("main10", true, _) => Profile::HevcMain10,
                    ("auto", _, _) => Profile::Auto,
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
            "--av1-level" => args.config.av1.level = Some(number() as u8),
            "--timing-info" => args.config.av1.timing_info = Some(value == "on"),
            "--highbitdepth" => args.config.av1.high_bit_depth = Some(value == "on"),
            "--color" => {
                args.config.color = Some(if value == "unspecified" {
                    Av1Color::UNSPECIFIED
                } else {
                    let v: Vec<u32> = value
                        .split(',')
                        .map(|t| t.parse().unwrap_or_else(|_| usage()))
                        .collect();
                    let [p, t, m, r] = v[..] else { usage() };
                    Av1Color::new(p, t, m, r != 0)
                });
            }
            // P3 primaries, 1000 cd/m2 at the brightest and 0.005 at the
            // darkest, content up to 1000 and 400 on average.
            "--hdr" if value == "p3" => {
                args.config.hdr = Some(HdrMetadata::new(
                    Some(MasteringDisplay::display_p3(10_000_000, 50)),
                    Some(ContentLight::new(1000, 400)),
                ));
            }
            "--refs" => args.config.reference_frames = Some(number()),
            "--intra-refresh" => {
                let v: Vec<u32> = value
                    .split(',')
                    .map(|t| t.parse().unwrap_or_else(|_| usage()))
                    .collect();
                let [period, count, exact] = v[..] else {
                    usage()
                };
                let mut refresh = IntraRefresh::new(period, count);
                refresh.exact = exact != 0;
                args.config.intra_refresh = Some(refresh);
                args.config.gop_length = None;
            }
            "--output-delay" => args.config.output_delay = Some(number()),
            "--frames" => args.frames = Some(number() as usize),
            "--min-psnr" => args.min_psnr = value.parse().unwrap_or_else(|_| usage()),
            "--stride-pad" => args.stride_pad = number() as usize,
            "--lie-stride" => args.lie_stride = value.parse().unwrap_or_else(|_| usage()),
            "--fault" => set_fault(&mut args.config, &value),
            _ => usage(),
        }
    }
    if let Some(rc) = &args.rc {
        let Some(average) = args.bitrate else { usage() };
        let mut b = Bitrate::new(average);
        b.max = args.maxrate;
        if one_frame_vbv {
            args.bufsize = b.one_frame_vbv(args.config.frame_rate);
        }
        b.vbv_buffer_size = args.bufsize;
        b.initial_qp = args.init_qp;
        b.min_qp = args.qmin;
        b.max_qp = args.qmax;
        args.config.rate_control = if rc == "cbr" {
            RateControl::Cbr(b)
        } else {
            RateControl::Vbr(b)
        };
    }
    if let Some(mut q) = args.cq {
        q.max_bitrate = args.maxrate;
        q.vbv_buffer_size = args.bufsize;
        q.initial_qp = args.init_qp;
        q.min_qp = args.qmin;
        q.max_qp = args.qmax;
        args.config.rate_control = RateControl::ConstantQuality(q);
    }
    args
}

/// `I,P,B`, or one number for all three.
fn three_qps(value: &str) -> (u8, u8, u8) {
    let v: Vec<u8> = value
        .split(',')
        .map(|t| t.parse().unwrap_or_else(|_| usage()))
        .collect();
    match v[..] {
        [q] => (q, q, q),
        [i, p, b] => (i, p, b),
        _ => usage(),
    }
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
        "av1-input-depth" => Fault::Av1InputBitDepthMinus8(n),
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

/// AV1 OBU types that matter here (AV1 specification, 6.2.2).
const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;
const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;

/// One OBU of a low-overhead AV1 stream.
struct Obu<'a> {
    kind: u8,
    /// The whole OBU: header, size field and payload.
    bytes: &'a [u8],
    payload: &'a [u8],
}

/// The OBUs of a low-overhead AV1 buffer, in order. Every OBU must carry a
/// size field (NVENC's and FFmpeg's framing); anything else is an error.
fn obus(data: &[u8]) -> Result<Vec<Obu<'_>>, String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let start = i;
        let header = data[i];
        i += 1;
        if header & 0x80 != 0 {
            return Err(format!("OBU at byte {start}: forbidden bit set"));
        }
        let kind = (header >> 3) & 0x0f;
        if header & 0x04 != 0 {
            i += 1; // the extension byte
        }
        if header & 0x02 == 0 {
            return Err(format!("OBU at byte {start}: no size field"));
        }
        let (mut size, mut shift) = (0usize, 0u32);
        loop {
            let Some(&b) = data.get(i) else {
                return Err(format!("OBU at byte {start}: size field cut short"));
            };
            i += 1;
            size |= usize::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
            if shift > 56 {
                return Err(format!("OBU at byte {start}: size field too long"));
            }
        }
        let Some(end) = i.checked_add(size).filter(|&e| e <= data.len()) else {
            return Err(format!("OBU at byte {start}: runs past the end"));
        };
        out.push(Obu {
            kind,
            bytes: &data[start..end],
            payload: &data[i..end],
        });
        i = end;
    }
    Ok(out)
}

/// What one AV1 packet holds.
struct Av1Unit {
    kinds: Vec<u8>,
    /// Frames shown by this temporal unit (a frame with `show_frame`, or a
    /// `show_existing_frame` header). A temporal unit shows exactly one.
    shown: usize,
    /// Frame headers (in frame and frame-header OBUs).
    frames: usize,
    /// A shown key frame.
    key: bool,
    starts_with_td: bool,
}

/// The frame headers of one AV1 packet. The first bits of an uncompressed
/// header are `show_existing_frame`, then `frame_type` (0 is a key frame)
/// and `show_frame`; that holds whenever the sequence header does not use
/// `reduced_still_picture_header`, which NVENC never sets.
fn av1_unit(data: &[u8]) -> Result<Av1Unit, String> {
    let units = obus(data)?;
    let mut unit = Av1Unit {
        kinds: units.iter().map(|o| o.kind).collect(),
        shown: 0,
        frames: 0,
        key: false,
        starts_with_td: units
            .first()
            .is_some_and(|o| o.kind == OBU_TEMPORAL_DELIMITER),
    };
    for o in units
        .iter()
        .filter(|o| matches!(o.kind, OBU_FRAME | OBU_FRAME_HEADER))
    {
        let Some(&b) = o.payload.first() else {
            return Err("empty frame header".to_owned());
        };
        unit.frames += 1;
        if b & 0x80 != 0 {
            unit.shown += 1; // show_existing_frame
        } else if b & 0x10 != 0 {
            unit.shown += 1;
            unit.key |= (b >> 5) & 0x03 == 0;
        }
    }
    Ok(unit)
}

/// The sequence header OBUs of an AV1 buffer, whole.
fn sequence_headers(data: &[u8]) -> Vec<&[u8]> {
    obus(data)
        .map(|v| {
            v.into_iter()
                .filter(|o| o.kind == OBU_SEQUENCE_HEADER)
                .map(|o| o.bytes)
                .collect()
        })
        .unwrap_or_default()
}

/// A raw low-overhead AV1 stream cut into temporal units, each starting at
/// a temporal delimiter. A stream without delimiters is one unit.
fn temporal_units(data: &[u8]) -> Result<Vec<&[u8]>, String> {
    let units = obus(data)?;
    let mut cuts: Vec<usize> = units
        .iter()
        .filter(|o| o.kind == OBU_TEMPORAL_DELIMITER)
        .map(|o| o.bytes.as_ptr() as usize - data.as_ptr() as usize)
        .collect();
    if cuts.first() != Some(&0) {
        cuts.insert(0, 0);
    }
    cuts.push(data.len());
    Ok(cuts
        .windows(2)
        .map(|w| &data[w[0]..w[1]])
        .filter(|u| !u.is_empty())
        .collect())
}

/// Decodes AV1 temporal units with `rusty_av1d` (strict, one thread, no
/// frame delay): the pictures as planar 4:2:0 (bytes for 8-bit,
/// little-endian 16-bit samples above), their number, and the bit depth of
/// the first. Any decoder error is a failure.
fn decode_av1(units: &[&[u8]]) -> Result<(Vec<u8>, usize, u8), String> {
    use rusty_av1d::{PlanarImageComponent as C, Rav1dError};
    let mut settings = rusty_av1d::Settings::new();
    settings.set_n_threads(1);
    settings.set_max_frame_delay(1);
    settings.set_strict_std_compliance(true);
    let mut decoder =
        rusty_av1d::Decoder::with_settings(&settings).map_err(|e| format!("open: {e:?}"))?;
    let (mut yuv, mut frames, mut depth) = (Vec::new(), 0usize, 0u8);
    let mut take = |decoder: &mut rusty_av1d::Decoder| -> Result<bool, String> {
        let picture = match decoder.get_picture() {
            Ok(p) => p,
            Err(Rav1dError::TryAgain) => return Ok(false),
            Err(e) => return Err(format!("picture {frames}: {e:?}")),
        };
        let bits = picture.bits_per_component().map_or(0, |b| b.0);
        if frames == 0 {
            depth = bits;
        } else if bits != depth {
            return Err(format!(
                "picture {frames} has bit depth {bits} after {depth}"
            ));
        }
        let bytes = if bits > 8 { 2 } else { 1 };
        let (w, h) = (picture.width() as usize, picture.height() as usize);
        for (c, cw, ch) in [
            (C::Y, w, h),
            (C::U, w.div_ceil(2), h.div_ceil(2)),
            (C::V, w.div_ceil(2), h.div_ceil(2)),
        ] {
            let stride = picture.stride(c) as usize;
            let plane = picture.plane(c);
            for row in 0..ch {
                yuv.extend_from_slice(&plane[row * stride..row * stride + cw * bytes]);
            }
        }
        frames += 1;
        Ok(true)
    };
    for (k, unit) in units.iter().enumerate() {
        let mut sent = decoder.send_data(unit.to_vec().into_boxed_slice(), None, None, None);
        let mut rounds = 0;
        loop {
            while take(&mut decoder)? {}
            match sent {
                Ok(()) => break,
                Err(Rav1dError::TryAgain) if rounds < 64 => {
                    rounds += 1;
                    sent = decoder.send_pending_data();
                }
                Err(e) => return Err(format!("temporal unit {k}: {e:?}")),
            }
        }
    }
    while take(&mut decoder)? {}
    Ok((yuv, frames, depth))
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
        frame.force_keyframe = args.force_idr.contains(&i);
        if let Some((at, bitrate, bufsize)) = args.reconfigure {
            if at == i {
                let mut b = Bitrate::new(bitrate);
                b.vbv_buffer_size = Some(bufsize);
                b.max = args.maxrate.map(|m| m.max(bitrate));
                let rc = if args.rc.as_deref() == Some("vbr") {
                    RateControl::Vbr(b)
                } else {
                    RateControl::Cbr(b)
                };
                encoder.reconfigure(rc)?;
            }
        }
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
/// with `source_ten_bit`, P010) source, per plane, over the frames both
/// hold. The pictures are 10-bit with `ten_bit`; an 8-bit source is then
/// scaled up to 10 bits (an AV1 high-bit-depth stream from NV12 input).
fn psnr_report(
    source: &[u8],
    decoded: &[u8],
    w: usize,
    h: usize,
    source_ten_bit: bool,
    ten_bit: bool,
) -> ([f64; 3], [f64; 3], usize, usize) {
    let bits = if ten_bit { 10 } else { 8 };
    let mut source = samples(source, source_ten_bit, true);
    if ten_bit && !source_ten_bit {
        source.iter_mut().for_each(|s| *s <<= 2);
    }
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
        ("decode-av1", [input, output]) => {
            let stream = read(input);
            let decoded = temporal_units(&stream).and_then(|units| decode_av1(&units));
            match decoded {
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
                    println!("rusty_av1d_error={e}");
                    ExitCode::from(1)
                }
            }
        }
        ("psnr" | "psnr10" | "psnr8to10", [source, w, h, decoded]) => {
            let (Ok(w), Ok(h)) = (w.parse::<usize>(), h.parse::<usize>()) else {
                usage()
            };
            let (mean, worst, worst_frame, n) = psnr_report(
                &read(source),
                &read(decoded),
                w,
                h,
                mode == "psnr10",
                mode != "psnr",
            );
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

/// On a thread with room: an unoptimised build of the AV1 decoder needs more
/// stack than the main thread has on Windows.
fn main() -> ExitCode {
    let gate = std::thread::Builder::new().stack_size(64 << 20).spawn(run);
    gate.ok()
        .and_then(|t| t.join().ok())
        .unwrap_or(ExitCode::from(101))
}

fn run() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if let Some(mode) = raw.first().filter(|m| {
        matches!(
            m.as_str(),
            "decode" | "decode-hevc" | "decode-av1" | "psnr" | "psnr10" | "psnr8to10"
        )
    }) {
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
        if args.hevc {
            "HEVC"
        } else if args.av1 {
            "AV1"
        } else {
            "H.264"
        },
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
    // AV1 packets stay in input order even with B-frames: the future frame
    // travels hidden inside an earlier temporal unit.
    let in_order = b_frames == 0 || args.av1;
    // Decode timestamps: the frames' timestamps in input order, shifted
    // back by the B-frame count (H.264, HEVC; AV1 not at all, as FFmpeg's
    // `av1_nvenc`); so rising, and never after presentation.
    let shift = if args.av1 { 0 } else { i64::from(b_frames) };
    for (k, p) in packets.iter().enumerate() {
        let expected = 1000 + 40 * (k as i64 - shift);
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
    if in_order {
        gates.check(
            packets
                .windows(2)
                .all(|p| p[0].frame_index + 1 == p[1].frame_index),
            || "without B-frames, and for AV1, the packets must come out in input order".to_owned(),
        );
    }
    let mut last_keyframe: Option<u32> = None;
    let mut idr_packets = 0usize;
    let mut types = [0usize; 4];
    let mut td_packets = 0usize;
    for p in &packets {
        let (nals, has_idr, slices, has_sets) = if args.av1 {
            match av1_unit(&p.data) {
                Ok(u) => {
                    gates.check(u.shown == 1, || {
                        format!(
                            "frame {}: packet shows {} frames, a temporal unit shows one (OBU types {:?})",
                            p.frame_index, u.shown, u.kinds
                        )
                    });
                    td_packets += usize::from(u.starts_with_td);
                    let seq = u.kinds.contains(&OBU_SEQUENCE_HEADER);
                    (u.kinds, u.key, u.frames, seq)
                }
                Err(e) => {
                    gates.check(false, || format!("frame {}: bad OBUs: {e}", p.frame_index));
                    (Vec::new(), false, 0, false)
                }
            }
        } else {
            let nals = nal_types(&p.data, hevc);
            let has_idr = nals.iter().any(|t| kinds.idr.contains(t));
            let slices = nals.iter().filter(|&&t| kinds.is_slice(t)).count();
            let vps = kinds.vps.is_none_or(|v| nals.contains(&v));
            let sets = vps && nals.contains(&kinds.sps) && nals.contains(&kinds.pps);
            (nals, has_idr, slices, sets)
        };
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
            gates.check(has_sets, || {
                format!(
                    "frame {}: IDR without its parameter sets ({nals:?})",
                    p.frame_index
                )
            });
        }
        // The keyframe distance is an upper bound, not a schedule: with
        // lookahead (presets P6 and P7) the driver adds keyframes of its own
        // at scene changes, and FFmpeg's stream has the same ones. Without
        // B-frames (and always for AV1) the packets are in frame order, so
        // the gap can be measured here.
        if in_order && gop != u32::MAX {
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
    let ext = if hevc {
        "hevc"
    } else if args.av1 {
        "obu"
    } else {
        "h264"
    };
    let stream_path = format!("{}.{ext}", args.prefix);
    if let Err(e) = std::fs::write(&stream_path, &stream) {
        eprintln!("cannot write {stream_path}: {e}");
        return ExitCode::from(2);
    }

    // The parameter sets the encoder reports are the ones in the stream.
    let (profile_idc, cabac) = if args.av1 {
        // Every sequence header in the stream is the same, and it is what
        // `parameter_sets()` returns.
        let headers = sequence_headers(&stream);
        gates.check(
            !headers.is_empty() && headers.iter().all(|h| *h == headers[0]),
            || format!("{} sequence headers, not all the same", headers.len()),
        );
        match encoder.parameter_sets() {
            Ok(sets) => gates.check(headers.first().is_some_and(|h| **h == sets[..]), || {
                "parameter_sets() differs from the sequence header in the stream".to_owned()
            }),
            Err(e) => gates.check(false, || format!("parameter_sets() failed: {e}")),
        }
        // seq_profile: the first three bits of the sequence header payload.
        let profile = headers
            .first()
            .and_then(|h| obus(h).ok())
            .and_then(|o| o.first().and_then(|o| o.payload.first().copied()))
            .map_or(0, |b| b >> 5);
        (profile, false)
    } else {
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
        // profile_idc: H.264, the byte after the NAL header; HEVC, the low
        // five bits of the first profile_tier_level byte, after the two-byte
        // header and the VPS id / sub-layer byte.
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
        (profile_idc, cabac)
    };
    println!(
        "stream: {} bytes, profile_idc {profile_idc}, {}, {} IDR / {} I / {} P / {} B{}",
        stream.len(),
        if args.av1 {
            "OBU"
        } else if cabac {
            "CABAC"
        } else {
            "CAVLC"
        },
        types[0],
        types[1],
        types[2],
        types[3],
        if args.av1 {
            format!(
                ", {td_packets} of {} packets start with a temporal delimiter",
                packets.len()
            )
        } else {
            String::new()
        }
    );

    if args.av1 && args.config.av1.timing_info != Some(true) {
        // Without timing information it is the top of the fourth byte.
        let level = sequence_headers(&stream)
            .first()
            .and_then(|h| obus(h).ok())
            .and_then(|o| o.first().and_then(|o| o.payload.get(3).copied()));
        println!("seq_level_idx={}", level.map_or(255, |b| b >> 3));
    }
    if args.encode_only {
        println!("encode_only={} frames", packets.len());
        return ExitCode::from(u8::from(!gates.failed.is_empty()));
    }

    // ---- Gate 1: our decoder accepts the stream ------------------------
    let source_ten_bit = args.p010;
    let ten_bit = args.config.stream_bit_depth() == 10;
    let decoded_bytes = if ten_bit { 2 } else { 1 } * frame_samples;
    let (yuv, decoded_frames) = if hevc || args.av1 {
        let (name, decoded) = if hevc {
            ("rusty_h265", decode_hevc(&stream))
        } else {
            let units: Vec<&[u8]> = packets.iter().map(|p| &p.data[..]).collect();
            ("rusty_av1d", decode_av1(&units))
        };
        match decoded {
            Ok((yuv, frames, depth)) => {
                let want = if ten_bit { 10 } else { 8 };
                gates.check(depth == want, || {
                    format!("{name} decoded {depth}-bit pictures, expected {want}-bit")
                });
                (yuv, frames)
            }
            Err(e) => {
                println!("GATE FAIL: {name} refused the stream: {e}");
                println!("{name}_error={e}");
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
    gates.check(yuv.len() == n * decoded_bytes, || {
        format!(
            "our decoder's pictures hold {} bytes, {n} frames of {w}x{h} hold {}",
            yuv.len(),
            n * decoded_bytes
        )
    });
    let dec_path = format!("{}.dec.yuv", args.prefix);
    if let Err(e) = std::fs::write(&dec_path, &yuv) {
        eprintln!("cannot write {dec_path}: {e}");
        return ExitCode::from(2);
    }

    // ---- Gate 3: PSNR against the source -------------------------------
    let (mean, worst, worst_frame, _) = psnr_report(&source, &yuv, w, h, source_ten_bit, ten_bit);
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

    // ---- Forced keyframes: on the frame asked for, and decodable from ---
    let mut extra_keyframes = 0usize;
    for p in &packets {
        let asked = args.force_idr.contains(&(p.frame_index as usize));
        if p.keyframe && p.frame_index != 0 && !asked {
            extra_keyframes += 1;
        }
    }
    for &k in &args.force_idr {
        let Some(pos) = packets.iter().position(|p| p.frame_index as usize == k) else {
            gates.check(false, || format!("forced keyframe {k}: no such frame"));
            continue;
        };
        let p = &packets[pos];
        gates.check(p.keyframe && p.picture_type == PictureType::Idr, || {
            format!(
                "forced keyframe {k}: the packet is {:?}, keyframe {}",
                p.picture_type, p.keyframe
            )
        });
        // The stream cut at that packet decodes on its own, to the same
        // pictures the whole stream gave from there on.
        let tail = &packets[pos..];
        let decoded = if hevc {
            let bytes: Vec<u8> = tail.iter().flat_map(|p| p.data.iter().copied()).collect();
            decode_hevc(&bytes).map(|(yuv, frames, _)| (yuv, frames))
        } else if args.av1 {
            let units: Vec<&[u8]> = tail.iter().map(|p| &p.data[..]).collect();
            decode_av1(&units).map(|(yuv, frames, _)| (yuv, frames))
        } else {
            let bytes: Vec<u8> = tail.iter().flat_map(|p| p.data.iter().copied()).collect();
            rusty_h264::Decoder::new()
                .decode_stream(&bytes)
                .map(|frames| {
                    let mut yuv = Vec::new();
                    for f in &frames {
                        yuv.extend_from_slice(&f.y);
                        yuv.extend_from_slice(&f.u);
                        yuv.extend_from_slice(&f.v);
                    }
                    (yuv, frames.len())
                })
                .map_err(|e| format!("{e:?}"))
        };
        match decoded {
            Ok((tail_yuv, frames)) => {
                let want = n - k;
                let same = yuv.len() >= want * decoded_bytes
                    && tail_yuv[..] == yuv[yuv.len() - want * decoded_bytes..];
                gates.check(frames == want && same, || {
                    format!(
                        "forced keyframe {k}: the stream cut there decoded {frames} pictures (expected {want}), identical to the whole stream's: {same}"
                    )
                });
            }
            Err(e) => gates.check(false, || {
                format!("forced keyframe {k}: the stream cut there does not decode: {e}")
            }),
        }
    }
    if !args.force_idr.is_empty() {
        println!(
            "forced keyframes: {} asked for, {extra_keyframes} other keyframes after frame 0",
            args.force_idr.len()
        );
    }

    // ---- Rate control: the bitrate, and every picture inside the VBV ----
    let (fps_num, fps_den) = args.config.frame_rate;
    let frame_bits: Vec<u64> = packets.iter().map(|p| p.data.len() as u64 * 8).collect();
    let seconds = n as f64 * f64::from(fps_den) / f64::from(fps_num);
    let actual_bps = stream.len() as f64 * 8.0 / seconds;
    if let Some(b) = args.config.rate_control.bitrate() {
        let max_bits = frame_bits.iter().copied().max().unwrap_or(0);
        println!(
            "rate: {:.0} bit/s against a target of {} ({:+.2}%), largest picture {max_bits} bits",
            actual_bps,
            b.average,
            100.0 * (actual_bps / f64::from(b.average) - 1.0)
        );
        if let Some(size) = b.vbv_buffer_size {
            let size = u64::from(size);
            // A leaky bucket in decode order: it starts as full as the
            // initial delay says (full when unset), fills at the bitrate the
            // HRD signals (the maximum for VBR, the average for CBR) one
            // frame interval at a time up to its size, and each picture is
            // taken out whole when it is decoded. An underflow is a picture
            // that was not all there yet.
            let fill_rate = match args.config.rate_control {
                RateControl::Vbr(b) => b.max.unwrap_or(b.average),
                _ => b.average,
            };
            let per_frame = f64::from(fill_rate) * f64::from(fps_den) / f64::from(fps_num);
            let mut level = b.vbv_initial_delay.map_or(size as f64, f64::from);
            let (mut underflows, mut lowest) = (0usize, f64::INFINITY);
            for &bits in &frame_bits {
                level -= bits as f64;
                if level < -0.5 {
                    underflows += 1;
                }
                lowest = lowest.min(level);
                level = (level + per_frame).min(size as f64);
            }
            // NVENC does not hold pictures strictly inside a one-frame
            // buffer. Keyframes overshoot it on purpose
            // (`lowDelayKeyFrameScale`, the ratio of I to P bits under CBR
            // with a single-frame VBV), and once the rate controller has
            // caught up with the target, P pictures run a few per cent over
            // it as well; FFmpeg's stream is the same bytes. So this is
            // measured and reported, and enforced only with --vbv-strict.
            let over = packets
                .iter()
                .zip(&frame_bits)
                .filter(|(p, &b)| !p.keyframe && b > size)
                .count();
            let key_over = packets
                .iter()
                .zip(&frame_bits)
                .filter(|(p, &b)| p.keyframe && b > size)
                .count();
            let max_inter = packets
                .iter()
                .zip(&frame_bits)
                .filter(|(p, _)| !p.keyframe)
                .map(|(_, &b)| b)
                .max()
                .unwrap_or(0);
            println!(
                "vbv: buffer {size} bits; largest non-key picture {:.3} of it, largest picture {:.3}; {over} non-key and {key_over} key pictures larger than it; bucket low point {lowest:.0} bits, {underflows} underflows (informational)",
                max_inter as f64 / size as f64,
                max_bits as f64 / size as f64
            );
            println!("vbv_over={over}");
            println!("vbv_key_over={key_over}");
            println!("vbv_underflows={underflows}");
            println!("max_frame_bits={max_bits}");
            println!("max_inter_frame_bits={max_inter}");
            if args.vbv_strict {
                gates.check(over == 0, || {
                    format!("{over} non-key pictures are larger than the VBV buffer of {size} bits")
                });
            }
        }
        println!("bitrate={actual_bps:.0}");
    }

    println!("codec={}", args.config.codec);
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
