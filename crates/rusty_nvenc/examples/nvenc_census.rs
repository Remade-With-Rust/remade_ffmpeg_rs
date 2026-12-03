//! Host-side census of the encode loop: heap allocations, bytes and
//! reallocations per frame (a counting allocator around rusty_alloc), driver
//! calls per frame (with the `stage-timing` feature), and the wall time of
//! the loop, with work anchors (frames, packets, bytes, FNV-1a of the stream)
//! that must not move when the code under test changes.
//!
//! ```text
//! nvenc_census <clip> <width> <height> <frames> [--codec h264|hevc] [--p010]
//!     [--preset p1..p7] [--qp N] [--gop N] [--bf N] [--warm N] [--loops N]
//!     [--out file] [--sites]
//! ```
//!
//! The clip is read into memory before anything is counted. The first
//! `--warm` frames (default 30) are not counted; the next `frames` are, and
//! the clip loops if it is shorter. `--loops N` repeats the counted part N
//! times (for timing). `--sites` prints a backtrace key for every counted
//! allocation (needs line tables: `CARGO_PROFILE_RELEASE_DEBUG=1`).
//!
//! The measured loop is `encode_loop`, kept out of line so that callgrind
//! can toggle collection on it (`--collect-atstart=no
//! --toggle-collect=*encode_loop*`).
//!
//! Developer instrument; the library never sets an allocator.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use rusty_nvenc::{Codec, Config, Encoder, Frame, Packet, Preset, Profile, RateControl};

struct Counting;

static ON: AtomicBool = AtomicBool::new(false);
static SITES: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static REALLOCS: AtomicU64 = AtomicU64::new(0);
static REALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

fn site() {
    if !SITES.load(Relaxed) {
        return;
    }
    IN_HOOK.with(|h| {
        if h.get() {
            return;
        }
        h.set(true);
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        // The first frames inside the crate under test name the site.
        let key: Vec<&str> = bt
            .lines()
            .filter(|l| l.contains("rusty_nvenc") && !l.contains("at "))
            .take(3)
            .map(str::trim)
            .collect();
        eprintln!("site: {}", key.join(" <- "));
        h.set(false);
    });
}

// SAFETY: forwards every call unchanged to rusty_alloc's `GlobalAlloc`; the
// counters are relaxed atomics and the backtrace hook is guarded against
// re-entry.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ON.load(Relaxed) {
            ALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size() as u64, Relaxed);
            site();
        }
        // SAFETY: the caller's contract is passed on unchanged.
        unsafe { rusty_alloc_api::RustyAlloc.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ON.load(Relaxed) {
            ALLOCS.fetch_add(1, Relaxed);
            BYTES.fetch_add(layout.size() as u64, Relaxed);
            site();
        }
        // SAFETY: as above.
        unsafe { rusty_alloc_api::RustyAlloc.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { rusty_alloc_api::RustyAlloc.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ON.load(Relaxed) {
            REALLOCS.fetch_add(1, Relaxed);
            REALLOC_BYTES.fetch_add(new_size as u64, Relaxed);
            site();
        }
        // SAFETY: as above.
        unsafe { rusty_alloc_api::RustyAlloc.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: Counting = Counting;

struct Args {
    clip: String,
    width: u32,
    height: u32,
    frames: usize,
    warm: usize,
    loops: usize,
    p010: bool,
    recycle: bool,
    out: Option<String>,
    config: Config,
}

fn parse() -> Args {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!("usage: nvenc_census <clip> <w> <h> <frames> [options]");
        std::process::exit(2);
    }
    let (width, height): (u32, u32) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let rest = &a[5..];
    let hevc = rest.windows(2).any(|w| w[0] == "--codec" && w[1] == "hevc");
    let mut args = Args {
        clip: a[1].clone(),
        width,
        height,
        frames: a[4].parse().unwrap(),
        warm: 30,
        loops: 1,
        p010: rest.iter().any(|x| x == "--p010"),
        recycle: false,
        out: None,
        config: if hevc {
            Config::hevc(width, height)
        } else {
            Config::h264(width, height)
        },
    };
    // The gate.sh recipe (byte-identical to FFmpeg's NVENC encoders).
    let c = &mut args.config;
    c.rate_control = RateControl::const_qp(27);
    c.gop_length = Some(60);
    c.b_frames = Some(0);
    c.preset = Preset::ALL
        .iter()
        .copied()
        .find(|p| p.name() == "p1")
        .unwrap();
    if hevc {
        c.profile = if args.p010 {
            Profile::HevcMain10
        } else {
            Profile::HevcMain
        };
        c.hevc.slices = Some(1);
        c.hevc.picture_timing_sei = Some(true);
    } else {
        c.profile = Profile::H264Main;
        c.h264.slices = Some(1);
        c.h264.picture_timing_sei = Some(true);
        c.h264.bitstream_restriction = Some(true);
    }
    if args.p010 {
        c.pixel_format = rusty_nvenc::PixelFormat::P010;
    }
    let mut i = 0;
    while i < rest.len() {
        let value = rest.get(i + 1).cloned().unwrap_or_default();
        let n = || value.parse::<u32>().unwrap();
        match rest[i].as_str() {
            "--codec" => {}
            "--p010" => {
                i += 1;
                continue;
            }
            "--recycle" => {
                args.recycle = true;
                i += 1;
                continue;
            }
            "--sites" => {
                SITES.store(true, Relaxed);
                i += 1;
                continue;
            }
            "--preset" => {
                args.config.preset = Preset::ALL
                    .iter()
                    .copied()
                    .find(|p| p.name() == value)
                    .unwrap();
            }
            "--qp" => args.config.rate_control = RateControl::const_qp(n() as u8),
            "--gop" => args.config.gop_length = Some(n()),
            "--bf" => args.config.b_frames = Some(n()),
            "--high" => {
                args.config.profile = Profile::H264High;
                i += 1;
                continue;
            }
            "--warm" => args.warm = n() as usize,
            "--loops" => args.loops = n() as usize,
            "--out" => args.out = Some(value.clone()),
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    let _ = Codec::H264;
    args
}

/// FNV-1a over the stream.
fn fnv(stream: &[Packet]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in stream {
        for &b in &p.data {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The measured loop: `count` frames from `frames`, starting at frame
/// number `start`. Packets are moved out, never inspected here. With
/// `donors`, one donor packet is handed back (`recycle_packet`) before each
/// frame, as a caller that recycles every packet it has written would.
#[inline(never)]
fn encode_loop<S: rusty_nvenc::Sample>(
    encoder: &mut Encoder,
    frames: &[Frame<'_, S>],
    start: usize,
    count: usize,
    out: &mut Vec<Packet>,
    donors: &mut Vec<Packet>,
) {
    for k in start..start + count {
        if let Some(donor) = donors.pop() {
            encoder.recycle_packet(donor);
        }
        let mut frame = frames[k % frames.len()];
        frame.pts = k as u64;
        if let Some(packet) = encoder.encode(&frame).unwrap() {
            out.push(packet);
        }
    }
}

fn run<S: rusty_nvenc::Sample>(args: &Args, frames: &[Frame<'_, S>]) {
    let t0 = Instant::now();
    let mut encoder = Encoder::new(&args.config).unwrap();
    let init_ms = t0.elapsed().as_secs_f64() * 1e3;
    let counted = args.frames * args.loops;
    let mut stream: Vec<Packet> = Vec::with_capacity(args.warm + counted + 64);

    encode_loop(
        &mut encoder,
        frames,
        0,
        args.warm,
        &mut stream,
        &mut Vec::new(),
    );
    // Donors for --recycle: copies of a warm-up packet, made before counting.
    let mut donors: Vec<Packet> = Vec::new();
    if args.recycle {
        for _ in 0..counted {
            let mut p = stream[0].clone();
            p.data.reserve(1 << 16);
            donors.push(p);
        }
    }

    #[cfg(feature = "stage-timing")]
    rusty_nvenc::probe::reset();
    let before = stream.len();
    ON.store(true, Relaxed);
    let t1 = Instant::now();
    encode_loop(
        &mut encoder,
        frames,
        args.warm,
        counted,
        &mut stream,
        &mut donors,
    );
    let loop_ms = t1.elapsed().as_secs_f64() * 1e3;
    ON.store(false, Relaxed);
    let packets_counted = stream.len() - before;
    let copied: usize = stream[before..].iter().map(|p| p.data.len()).sum();
    #[cfg(feature = "stage-timing")]
    let stages = rusty_nvenc::probe::snapshot();

    encoder.finish().unwrap();
    while let Some(p) = encoder.receive_packet().unwrap() {
        stream.push(p);
    }
    #[allow(clippy::drop_non_drop)] // the stub of other targets has no `Drop`
    drop(encoder);

    let total: usize = stream.iter().map(|p| p.data.len()).sum();
    let per = |n: u64| n as f64 / counted as f64;
    println!(
        "anchors: frames={} packets={} bytes={} fnv={:016x}",
        args.warm + counted,
        stream.len(),
        total,
        fnv(&stream)
    );
    println!(
        "counted: frames={counted} packets={packets_counted} packet_bytes={copied} \
         allocs={} bytes={} reallocs={} realloc_bytes={}",
        ALLOCS.load(Relaxed),
        BYTES.load(Relaxed),
        REALLOCS.load(Relaxed),
        REALLOC_BYTES.load(Relaxed)
    );
    println!(
        "per_frame: allocs={:.3} alloc_bytes={:.1} reallocs={:.3} packet_copy_bytes={:.1}",
        per(ALLOCS.load(Relaxed)),
        per(BYTES.load(Relaxed)),
        per(REALLOCS.load(Relaxed)),
        copied as f64 / counted as f64
    );
    #[cfg(feature = "stage-timing")]
    {
        let mut calls = 0;
        for (name, n, _) in &stages {
            if *name != "packet copy" {
                calls += n;
            }
            println!("driver: {name:<13} calls/frame={:.3}", per(*n));
        }
        println!("driver: total calls/frame={:.3}", per(calls));
    }
    println!(
        "time: init_ms={init_ms:.2} loop_ms={loop_ms:.2} fps={:.1}",
        counted as f64 / loop_ms * 1e3
    );
    if let Some(path) = &args.out {
        let mut bytes = Vec::with_capacity(total);
        for p in &stream {
            bytes.extend_from_slice(&p.data);
        }
        std::fs::write(path, bytes).unwrap();
    }
}

fn main() {
    let args = parse();
    let raw = std::fs::read(&args.clip).unwrap();
    let (w, h) = (args.width as usize, args.height as usize);
    if args.p010 {
        let samples: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let n = w * h * 3 / 2;
        let frames: Vec<Frame<'_, u16>> = samples
            .chunks_exact(n)
            .map(|f| Frame::from_p010(f, args.width, args.height, 0).unwrap())
            .collect();
        run(&args, &frames);
    } else {
        let n = w * h * 3 / 2;
        let frames: Vec<Frame<'_, u8>> = raw
            .chunks_exact(n)
            .map(|f| Frame::from_nv12(f, args.width, args.height, 0).unwrap())
            .collect();
        run(&args, &frames);
    }
}
