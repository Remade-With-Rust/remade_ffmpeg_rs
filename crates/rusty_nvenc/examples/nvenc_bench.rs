//! Whole-process throughput arm for clocks against `ffmpeg -c:v *_nvenc`:
//! reads a raw clip frame by frame from disk (looping it, as FFmpeg's
//! `-stream_loop` does), encodes every frame, and discards the packets after
//! counting them. Nothing is written.
//!
//! ```text
//! nvenc_bench <clip> <width> <height> <frames> [--codec h264|hevc|av1] [--p010]
//!     [--preset p1..p7] [--tune hq|ll|ull|uhq] [--profile main|high|main10] [--qp N]
//!     [--gop N] [--bf N] [--cbr BPS [--vbv BITS]] [--delay N] [--preload] [--nohash]
//!     [--cq N] [--lookahead N] [--multipass qres|fullres] [--tf on|off]
//! ```
//!
//! `--delay` is `Config::output_delay`. The low-latency tunings default to 0
//! (each packet back before the next frame is sent, the lowest latency);
//! FFmpeg keeps several frames in flight whatever the tuning, so a throughput
//! comparison under ULL/LL sets `--delay 2` to match its pipelining.
//!
//! `--preload` reads the whole clip before the clock starts, and `--nohash`
//! leaves the stream hash out: with both, the loop is the encoder's own work.
//! Without them, reading the clip and hashing took up to a third of it at 1080p.
//! Leave both out against FFmpeg, which reads the clip on its clock too.
//!
//! It prints the frame, packet and byte counts and an FNV-1a hash of the
//! stream (work anchors: they must be the same in every run of a cell, and
//! the bytes FFmpeg's), then the wall time of the encode loop.
//!
//! The settings follow the FFmpeg byte-identity recipes (picture timing SEI,
//! one slice; for H.264 also the VUI bitstream restriction), so the stream is
//! the one `ffmpeg -c:v *_nvenc` writes at the same settings. Runs under
//! rusty_alloc, as everything we ship does.

use std::io::{Read, Seek, SeekFrom};
use std::process::ExitCode;
use std::time::Instant;

use rusty_nvenc::{
    Bitrate, Codec, Config, Encoder, Error, Frame, Lookahead, MultiPass, PixelFormat, Preset,
    Profile, RateControl, Tuning,
};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

/// A frame buffer: a `Vec` or a page-locked `PinnedBuffer`.
type Buffer<T> = Box<dyn core::ops::DerefMut<Target = [T]>>;

/// A page-locked buffer for one frame (`--pinned`). `PinnedBuffer` exists
/// only where NVENC does (Linux and Windows x86-64).
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn pinned<S: rusty_nvenc::Sample>(encoder: &Encoder) -> Result<Buffer<S>, Error> {
    Ok(Box::new(encoder.alloc_pinned_frame::<S>()?))
}

/// Everywhere else the stub encoder never gets this far; refuse like it does.
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn pinned<S: rusty_nvenc::Sample>(_encoder: &Encoder) -> Result<Buffer<S>, Error> {
    Err(Error::Unsupported {
        reason: "pinned frame buffers need NVENC (Linux or Windows x86-64)",
    })
}

fn usage() -> ! {
    eprintln!(
        "usage: nvenc_bench <clip> <width> <height> <frames> [--codec h264|hevc|av1] [--p010] \
         [--preset p1..p7] [--tune hq|ll|ull|uhq] [--profile main|high|main10] [--qp N] [--gop N] \
         [--bf N] [--cbr BPS [--vbv BITS]] [--delay N] [--pinned] [--cq N] [--lookahead N] \
         [--multipass qres|fullres] [--tf on|off]"
    );
    std::process::exit(2)
}

fn run() -> Result<(), Error> {
    let mut it = std::env::args().skip(1);
    let (Some(path), Some(w), Some(h), Some(n)) = (it.next(), it.next(), it.next(), it.next())
    else {
        usage()
    };
    let (Ok(width), Ok(height), Ok(frames)) =
        (w.parse::<u32>(), h.parse::<u32>(), n.parse::<u64>())
    else {
        usage()
    };
    let rest: Vec<String> = it.collect();
    let codec = match rest
        .windows(2)
        .find(|w| w[0] == "--codec")
        .map(|w| w[1].as_str())
    {
        Some("hevc") => Codec::Hevc,
        Some("av1") => Codec::Av1,
        Some("h264") | None => Codec::H264,
        _ => usage(),
    };
    let mut c = match codec {
        Codec::Hevc => Config::hevc(width, height),
        Codec::Av1 => Config::av1(width, height),
        _ => Config::h264(width, height),
    };
    let p010 = rest.iter().any(|a| a == "--p010");
    if p010 {
        c.pixel_format = PixelFormat::P010;
    }
    match codec {
        Codec::H264 => {
            c.h264.picture_timing_sei = Some(true);
            c.h264.slices = Some(1);
            c.h264.bitstream_restriction = Some(true);
        }
        Codec::Hevc => {
            c.hevc.picture_timing_sei = Some(true);
            c.hevc.slices = Some(1);
        }
        _ => {}
    }
    let mut cbr: Option<Bitrate> = None;
    let mut args = rest.into_iter();
    while let Some(flag) = args.next() {
        if ["--p010", "--pinned", "--preload", "--nohash"].contains(&flag.as_str()) {
            continue;
        }
        let Some(v) = args.next() else { usage() };
        let num = || v.parse::<u32>().unwrap_or_else(|_| usage());
        match flag.as_str() {
            "--codec" => {}
            "--preset" => {
                c.preset = *Preset::ALL
                    .iter()
                    .find(|p| p.name() == v)
                    .unwrap_or_else(|| usage());
            }
            "--tune" => {
                c.tuning = match v.as_str() {
                    "hq" => Tuning::HighQuality,
                    "ll" => Tuning::LowLatency,
                    "ull" => Tuning::UltraLowLatency,
                    "uhq" => Tuning::UltraHighQuality,
                    _ => usage(),
                }
            }
            "--profile" => {
                c.profile = match (v.as_str(), codec) {
                    ("main", Codec::H264) => Profile::H264Main,
                    ("high", Codec::H264) => Profile::H264High,
                    ("main", Codec::Hevc) => Profile::HevcMain,
                    ("main10", Codec::Hevc) => Profile::HevcMain10,
                    ("main", Codec::Av1) => Profile::Av1Main,
                    _ => usage(),
                }
            }
            "--qp" => c.rate_control = RateControl::const_qp(num() as u8),
            "--cq" => c.rate_control = RateControl::constant_quality(num() as u8),
            "--lookahead" => c.lookahead = Some(Lookahead::new(num() as u16)),
            "--multipass" => {
                c.multi_pass = Some(match v.as_str() {
                    "qres" => MultiPass::QuarterResolution,
                    "fullres" => MultiPass::FullResolution,
                    _ => usage(),
                });
            }
            "--gop" => c.gop_length = Some(num()),
            "--delay" => c.output_delay = Some(num()),
            "--bf" => c.b_frames = Some(num()),
            "--tf" => c.temporal_filter = Some(v == "on"),
            "--cbr" => cbr = Some(Bitrate::new(num())),
            "--vbv" => {
                if let Some(b) = cbr.as_mut() {
                    b.vbv_buffer_size = Some(num());
                } else {
                    usage()
                }
            }
            _ => usage(),
        }
    }
    if let Some(b) = cbr {
        c.rate_control = RateControl::Cbr(b);
    }

    let samples = width as usize * height as usize * 3 / 2;
    let frame_bytes = samples * if p010 { 2 } else { 1 };
    let mut file = std::fs::File::open(&path).map_err(|_| Error::InvalidFrame {
        reason: "cannot open the clip",
    })?;
    let has = |flag: &str| std::env::args().any(|a| a == flag);
    let (use_pinned, nohash) = (has("--pinned"), has("--nohash"));
    // `--preload`: the clip's frames, read before the clock starts.
    let mut loaded: Vec<Vec<u8>> = Vec::new();
    if has("--preload") {
        let mut clip = Vec::new();
        file.read_to_end(&mut clip)
            .map_err(|_| Error::InvalidFrame {
                reason: "cannot read the clip",
            })?;
        loaded = clip.chunks_exact(frame_bytes).map(<[u8]>::to_vec).collect();
        if loaded.is_empty() {
            return Err(Error::InvalidFrame {
                reason: "the clip holds no whole frame of this size",
            });
        }
    }
    let loaded10: Vec<Vec<u16>> = if p010 {
        let samples = |f: &Vec<u8>| {
            let pairs = f.chunks_exact(2);
            pairs.map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
        };
        loaded.iter().map(samples).collect()
    } else {
        Vec::new()
    };
    let started = Instant::now();
    let mut encoder = Encoder::new(&c)?;
    // `--pinned`: the clip is read straight into page-locked buffers
    // (`Encoder::alloc_pinned_frame`), which the GPU reads by DMA.
    let (mut raw, mut wide): (Buffer<u8>, Buffer<u16>) = match (use_pinned, p010) {
        (true, false) => (pinned::<u8>(&encoder)?, Box::new(Vec::new())),
        (true, true) => (Box::new(Vec::new()), pinned::<u16>(&encoder)?),
        (false, false) => (Box::new(vec![0u8; frame_bytes]), Box::new(Vec::new())),
        (false, true) => (Box::new(Vec::new()), Box::new(vec![0u16; samples])),
    };
    let (mut packets, mut bytes, mut hash) = (0u64, 0u64, 0xcbf2_9ce4_8422_2325u64);
    let mut take = |data: &[u8]| {
        packets += 1;
        bytes += data.len() as u64;
        if nohash {
            return;
        }
        for &b in data {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    for i in 0..frames {
        if !loaded.is_empty() {
            let at = (i % loaded.len() as u64) as usize;
            if p010 {
                encoder.send_frame(&Frame::from_p010(&loaded10[at], width, height, i)?)?;
            } else {
                encoder.send_frame(&Frame::from_nv12(&loaded[at], width, height, i)?)?;
            }
            while encoder.receive_packet_with(|p| take(p.data))?.is_some() {}
            continue;
        }
        // P010 is read straight into the 16-bit buffer, as FFmpeg reads it:
        // the file is little-endian and so is every target NVENC runs on.
        let buffer: &mut [u8] = if p010 {
            // SAFETY: `u16` has no padding and every bit pattern is valid, so
            // its memory viewed as `2 * len` bytes may be written freely;
            // the view lives only for this read.
            unsafe {
                core::slice::from_raw_parts_mut(wide.as_mut_ptr().cast::<u8>(), wide.len() * 2)
            }
        } else {
            &mut raw[..]
        };
        if file.read_exact(buffer).is_err() {
            file.seek(SeekFrom::Start(0))
                .map_err(|_| Error::InvalidFrame {
                    reason: "cannot rewind the clip",
                })?;
            file.read_exact(buffer).map_err(|_| Error::InvalidFrame {
                reason: "the clip holds no whole frame of this size",
            })?;
        }
        if p010 {
            let f = Frame::from_p010(&wide[..], width, height, i)?;
            encoder.send_frame(&f)?;
        } else {
            let f = Frame::from_nv12(&raw[..], width, height, i)?;
            encoder.send_frame(&f)?;
        }
        while encoder.receive_packet_with(|p| take(p.data))?.is_some() {}
    }
    encoder.finish()?;
    while encoder.receive_packet_with(|p| take(p.data))?.is_some() {}
    let wall = started.elapsed().as_secs_f64();
    println!("frames={frames}");
    println!("packets={packets}");
    println!("bytes={bytes}");
    println!("fnv={hash:016x}");
    println!("wall_s={wall:.4}");
    println!("fps={:.1}", frames as f64 / wall);
    // With `--features stage-timing`: time and calls per frame in each
    // driver stage, over the whole run.
    #[cfg(feature = "stage-timing")]
    for (name, calls, nanos) in rusty_nvenc::probe::snapshot() {
        if calls > 0 {
            println!(
                "stage {name}: {:.2} calls/frame, {:.4} ms/frame",
                calls as f64 / frames as f64,
                nanos as f64 * 1e-6 / frames as f64
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}
