//! Side-by-side of three ways to take packets: owned
//! (`receive_packet`), owned and recycled (`recycle_packet`), and borrowed
//! (`receive_packet_with`), each feeding the same caller sink: discard,
//! an in-memory mux buffer, or a file in the temporary directory (set
//! `TMPDIR=/dev/shm` on Linux for a RAM disk, `TMP` on Windows). Counting allocator and
//! `encode_loop` as in `nvenc_census`.
//!
//! ```text
//! nvenc_borrow <clip> <w> <h> <frames> --mode owned|recycle|borrowed
//!     --sink discard|mux|file [--verify] [census options]
//! ```
//!
//! Developer instrument; the library never sets an allocator.

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use rusty_nvenc::{Codec, Config, Encoder, Frame, Preset, Profile, RateControl};
use std::io::Write;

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

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Owned,
    Recycle,
    Borrowed,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum SinkKind {
    Discard,
    Mux,
    File,
}

struct Args {
    clip: String,
    width: u32,
    height: u32,
    frames: usize,
    warm: usize,
    loops: usize,
    p010: bool,
    mode: Mode,
    sink: SinkKind,
    verify: bool,
    config: Config,
}

/// What a caller does with each packet's bytes.
struct Sink {
    kind: SinkKind,
    /// Mux: an in-memory stream, flushed (cleared) past 32 MB, as a muxer
    /// that writes out in large blocks would.
    stream: Vec<u8>,
    file: Option<std::fs::File>,
    packets: u64,
    bytes: u64,
    /// FNV-1a over every byte, only with --verify (kept out of timed runs).
    fnv: Option<u64>,
}

impl Sink {
    #[inline(always)]
    fn take(&mut self, data: &[u8]) {
        self.packets += 1;
        self.bytes += data.len() as u64;
        if let Some(h) = &mut self.fnv {
            for &b in data {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        match self.kind {
            SinkKind::Discard => {
                std::hint::black_box(data.as_ptr());
            }
            SinkKind::Mux => {
                if self.stream.len() + data.len() > self.stream.capacity() {
                    self.stream.clear();
                }
                self.stream.extend_from_slice(data);
            }
            SinkKind::File => self.file.as_mut().unwrap().write_all(data).unwrap(),
        }
    }
}

#[inline(always)]
fn receive_one(encoder: &mut Encoder, mode: Mode, sink: &mut Sink) -> bool {
    match mode {
        Mode::Owned => match encoder.receive_packet().unwrap() {
            Some(p) => {
                sink.take(&p.data);
                true
            }
            None => false,
        },
        Mode::Recycle => match encoder.receive_packet().unwrap() {
            Some(p) => {
                sink.take(&p.data);
                encoder.recycle_packet(p);
                true
            }
            None => false,
        },
        Mode::Borrowed => encoder
            .receive_packet_with(|p| sink.take(p.data))
            .unwrap()
            .is_some(),
    }
}

/// The measured loop: send one frame, take at most one packet.
#[inline(never)]
fn encode_loop<S: rusty_nvenc::Sample>(
    encoder: &mut Encoder,
    frames: &[Frame<'_, S>],
    start: usize,
    count: usize,
    mode: Mode,
    sink: &mut Sink,
) {
    for k in start..start + count {
        let mut frame = frames[k % frames.len()];
        frame.pts = k as u64;
        encoder.send_frame(&frame).unwrap();
        receive_one(encoder, mode, sink);
    }
}

fn run<S: rusty_nvenc::Sample>(args: &Args, frames: &[Frame<'_, S>]) {
    let mut encoder = Encoder::new(&args.config).unwrap();
    let counted = args.frames * args.loops;
    let mut sink = Sink {
        kind: args.sink,
        stream: Vec::with_capacity(32 << 20),
        file: (args.sink == SinkKind::File).then(|| {
            std::fs::File::create(
                std::env::temp_dir().join(format!("nvborrow-{}.out", std::process::id())),
            )
            .unwrap()
        }),
        packets: 0,
        bytes: 0,
        fnv: args.verify.then_some(0xcbf2_9ce4_8422_2325),
    };
    encode_loop(&mut encoder, frames, 0, args.warm, args.mode, &mut sink);
    let (p0, b0) = (sink.packets, sink.bytes);
    ON.store(true, Relaxed);
    let t1 = Instant::now();
    encode_loop(
        &mut encoder,
        frames,
        args.warm,
        counted,
        args.mode,
        &mut sink,
    );
    let loop_ms = t1.elapsed().as_secs_f64() * 1e3;
    ON.store(false, Relaxed);
    let (pc, bc) = (sink.packets - p0, sink.bytes - b0);
    encoder.finish().unwrap();
    while receive_one(&mut encoder, args.mode, &mut sink) {}
    #[allow(clippy::drop_non_drop)]
    drop(encoder);
    if args.sink == SinkKind::File {
        let _ = std::fs::remove_file(
            std::env::temp_dir().join(format!("nvborrow-{}.out", std::process::id())),
        );
    }
    let per = |n: u64| n as f64 / counted as f64;
    println!(
        "anchors: frames={} packets={} bytes={} fnv={}",
        args.warm + counted,
        sink.packets,
        sink.bytes,
        sink.fnv.map_or(String::from("-"), |h| format!("{h:016x}"))
    );
    println!(
        "counted: mode={:?} sink={:?} frames={counted} packets={pc} packet_bytes={bc} allocs={} alloc_bytes={} reallocs={}",
        args.mode,
        args.sink,
        ALLOCS.load(Relaxed),
        BYTES.load(Relaxed),
        REALLOCS.load(Relaxed)
    );
    println!(
        "per_frame: allocs={:.3} alloc_bytes={:.1} packet_bytes={:.1}",
        per(ALLOCS.load(Relaxed)),
        per(BYTES.load(Relaxed)),
        bc as f64 / counted as f64
    );
    println!(
        "time: loop_ms={loop_ms:.2} fps={:.1}",
        counted as f64 / loop_ms * 1e3
    );
}

fn parse() -> Args {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 5 {
        eprintln!(
            "usage: nvenc_borrow <clip> <w> <h> <frames> --mode owned|recycle|borrowed \
             --sink discard|mux|file [--verify] [census options]"
        );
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
        mode: Mode::Owned,
        sink: SinkKind::Mux,
        verify: false,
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
            "--verify" => {
                args.verify = true;
                i += 1;
                continue;
            }
            "--mode" => {
                args.mode = match value.as_str() {
                    "owned" => Mode::Owned,
                    "recycle" => Mode::Recycle,
                    "borrowed" => Mode::Borrowed,
                    m => panic!("unknown mode {m}"),
                }
            }
            "--sink" => {
                args.sink = match value.as_str() {
                    "discard" => SinkKind::Discard,
                    "mux" => SinkKind::Mux,
                    "file" => SinkKind::File,
                    s => panic!("unknown sink {s}"),
                }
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
            other => panic!("unknown option {other}"),
        }
        i += 2;
    }
    let _ = Codec::H264;
    args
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
