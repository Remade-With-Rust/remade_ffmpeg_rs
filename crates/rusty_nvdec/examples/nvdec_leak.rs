//! The leak gate: open a decoder, decode, close it, many times, and watch
//! process memory, handles and GPU memory.
//!
//! ```sh
//! F="--release -p rusty_nvdec --features fault-injection --example nvdec_leak"
//! cargo run $F -- clip.264 1000          # one driver, one context
//! cargo run $F -- clip.264 1000 full     # reload everything each time
//! cargo run $F -- clip.264 1000 drop     # drop it mid-stream each time
//! cargo run $F -- clip.264 1000 moved    # frames are moved out of their surfaces
//! cargo run $F -- clip.264 1000 leak-one # a control: one moved frame is lost each time
//! cargo run $F -- clip.264 20 poison     # a control: every decoder is lost
//! ```
//!
//! It prints, at checkpoints: the bytes this program and the crate hold on the
//! Rust heap (an exact count, which may not grow by one byte), resident set
//! size and private memory, open file
//! descriptors and memory mappings of this process (from `/proc/self`; on
//! Windows the working set, the private commit and the open handle count),
//! and used GPU memory twice: total minus free from `cuMemGetInfo`, and
//! `memory.used` from `nvidia-smi`. Both GPU numbers cover the whole device
//! and so include other processes.
//!
//! Exit status: 0 flat, 1 a leak, 2 an error. A leak is growth from the first
//! half of the run to the second beyond [`LIMITS`]. Resident memory is
//! compared by its highest readings, since the system trims it now and then;
//! the others by their lowest, since what they hold comes and goes. The last
//! lines say how small a leak per iteration this run could tell. Private
//! memory is a coarse reading: it drifts by several megabytes with the driver's
//! own calls alone, without this crate.
//!
//! `poison` and `leak-one` must exit with 1. `leak-one` leaks as little as one
//! mistake would: the memory of one small frame per decoder. `drop` mode drops
//! each decoder in the middle of the stream, after frames have been received
//! and with others still queued.

mod support;

use std::alloc::{GlobalAlloc, Layout};
use std::process::ExitCode;
use std::sync::atomic::{AtomicI64, Ordering};

// Project convention: every binary that runs a codec runs under rusty_alloc.
// The library never sets an allocator. This one also counts the bytes in use.
#[global_allocator]
static GLOBAL_ALLOC: Counted = Counted(rusty_alloc_api::RustyAlloc);

struct Counted(rusty_alloc_api::RustyAlloc);

/// Bytes on the Rust heap that are not freed yet.
static HEAP: AtomicI64 = AtomicI64::new(0);

// SAFETY: every call goes on to rusty_alloc unchanged; `realloc` and
// `alloc_zeroed` are the default ones, which call these two.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP.fetch_add(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: the caller's promise, passed on.
        unsafe { self.0.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HEAP.fetch_sub(layout.size() as i64, Ordering::Relaxed);
        // SAFETY: the caller's promise, passed on.
        unsafe { self.0.dealloc(ptr, layout) }
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn main() -> ExitCode {
    println!("the leak gate runs on Linux x86-64 and Windows x86-64 only");
    ExitCode::from(2)
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn main() -> ExitCode {
    match imp::run() {
        Ok(code) => code,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod imp {
    use std::process::ExitCode;
    use std::sync::atomic::Ordering;
    use std::sync::Arc;

    use rusty_nvdec::{Config, CudaContext, Decoder, Driver, Error};

    /// Set on `leak-one`, which needs the feature `fault-injection`.
    #[cfg(feature = "fault-injection")]
    fn lose_one_frame(config: &mut Config) -> Result<(), Error> {
        config.fault = Some(rusty_nvdec::Fault::LeakMoved);
        Ok(())
    }

    #[cfg(not(feature = "fault-injection"))]
    fn lose_one_frame(_: &mut Config) -> Result<(), Error> {
        Err(Error::InvalidCall {
            reason: "`leak-one` needs the feature fault-injection",
        })
    }

    use crate::support::Stream;

    /// Lines of `/proc/self/status` in kibibytes, added up.
    #[cfg(target_os = "linux")]
    fn status_kib(names: &[&str]) -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        status
            .lines()
            .filter(|l| names.iter().any(|n| l.starts_with(n)))
            .filter_map(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
            .sum()
    }

    /// Resident set size of this process.
    #[cfg(target_os = "linux")]
    fn rss_kib() -> u64 {
        status_kib(&["VmRSS:"])
    }

    /// Memory of this process alone, resident or swapped out.
    #[cfg(target_os = "linux")]
    fn private_kib() -> u64 {
        status_kib(&["RssAnon:", "VmSwap:"])
    }

    /// Open file descriptors of this process.
    #[cfg(target_os = "linux")]
    fn fds() -> usize {
        std::fs::read_dir("/proc/self/fd").map_or(0, Iterator::count)
    }

    /// Memory mappings of this process.
    #[cfg(target_os = "linux")]
    fn maps() -> usize {
        std::fs::read_to_string("/proc/self/maps").map_or(0, |s| s.lines().count())
    }

    /// Not counted on Windows.
    #[cfg(target_os = "windows")]
    fn maps() -> usize {
        0
    }

    /// The Windows instruments: working set for resident memory, private
    /// commit, and the process's open handle count for file descriptors.
    /// Declared by hand, like the crate's loader; all live in `kernel32.dll`.
    #[cfg(target_os = "windows")]
    mod win {
        use core::ffi::c_void;

        #[repr(C)]
        #[derive(Default)]
        #[allow(non_snake_case)]
        struct ProcessMemoryCounters {
            cb: u32,
            PageFaultCount: u32,
            PeakWorkingSetSize: usize,
            WorkingSetSize: usize,
            QuotaPeakPagedPoolUsage: usize,
            QuotaPagedPoolUsage: usize,
            QuotaPeakNonPagedPoolUsage: usize,
            QuotaNonPagedPoolUsage: usize,
            PagefileUsage: usize,
            PeakPagefileUsage: usize,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut c_void,
                counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
            fn GetProcessHandleCount(process: *mut c_void, count: *mut u32) -> i32;
        }

        fn counters() -> ProcessMemoryCounters {
            let mut c = ProcessMemoryCounters {
                cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
                ..Default::default()
            };
            // SAFETY: the pseudo-handle of the current process is always
            // valid; `c` is a live, writable PROCESS_MEMORY_COUNTERS whose
            // size is passed in `cb`. On failure `c` stays zeroed.
            unsafe {
                K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
            }
            c
        }

        pub fn rss_kib() -> u64 {
            (counters().WorkingSetSize / 1024) as u64
        }

        pub fn handles() -> usize {
            let mut n = 0u32;
            // SAFETY: as above; writes one DWORD into a live local.
            unsafe {
                GetProcessHandleCount(GetCurrentProcess(), &mut n);
            }
            n as usize
        }

        pub fn private_kib() -> u64 {
            (counters().PagefileUsage / 1024) as u64
        }
    }
    #[cfg(target_os = "windows")]
    use win::{handles as fds, private_kib, rss_kib};

    /// How far each reading may rise from one half of the run to the other.
    struct Limits {
        heap: i64,
        rss_kib: i64,
        private_kib: i64,
        gpu_kib: i64,
        handles: i64,
    }
    /// The heap count is exact. The others are about twice what clean runs
    /// showed on Windows; private memory moved by 14 MiB in one of them, and it
    /// drifts too in a program that makes the driver's calls without this crate.
    const LIMITS: Limits = Limits {
        heap: 0,
        rss_kib: 4096,
        private_kib: 32 * 1024,
        gpu_kib: 4096,
        handles: 2,
    };
    /// Fewer iterations prove nothing.
    const LEAST_ITERATIONS: u32 = 100;

    #[derive(Clone, Copy)]
    struct Sample {
        iteration: u32,
        heap: u64,
        rss_kib: u64,
        private_kib: u64,
        gpu_used_kib: u64,
        smi_used_mib: Option<u64>,
        fds: usize,
        maps: usize,
    }

    /// `memory.used` of GPU 0 as `nvidia-smi` reports it, in mebibytes.
    fn smi_used_mib() -> Option<u64> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ])
            .output()
            .ok()?;
        String::from_utf8(out.stdout).ok()?.trim().parse().ok()
    }

    fn sample(iteration: u32, probe: &CudaContext) -> Result<Sample, Error> {
        let (free, total) = probe.memory_info()?;
        Ok(Sample {
            iteration,
            heap: crate::HEAP.load(Ordering::Relaxed).max(0) as u64,
            rss_kib: rss_kib(),
            private_kib: private_kib(),
            gpu_used_kib: (total.saturating_sub(free) / 1024) as u64,
            smi_used_mib: smi_used_mib(),
            fds: fds(),
            maps: maps(),
        })
    }

    fn one(
        mode: &str,
        shared: &(Arc<Driver>, Arc<CudaContext>),
        stream: &Stream,
    ) -> Result<usize, Error> {
        let mut config = Config::new(stream.codec);
        let moving = matches!(mode, "moved" | "leak-one");
        if moving {
            config.extra_surfaces = 0;
        }
        if mode == "leak-one" {
            lose_one_frame(&mut config)?;
        }
        let mut decoder = if mode == "full" {
            Decoder::new(&config)?
        } else {
            Decoder::with_device(Arc::clone(&shared.0), Arc::clone(&shared.1), &config)?
        };
        let mut frames = 0;
        if moving {
            // All at once, so that frames wait while their surface is needed.
            decoder.send_packet(&stream.data, None)?;
            if decoder.moved_frames() == 0 {
                return Err(Error::InvalidCall {
                    reason: "no frame was moved: the stream is too short",
                });
            }
        }
        let packets = if moving { &[][..] } else { &stream.packets };
        for (range, timestamp) in packets {
            decoder.send_packet(&stream.data[range.clone()], *timestamp)?;
            if mode == "drop" && frames >= 2 {
                if decoder.queued_frames() >= 2 {
                    // Dropped here, with these frames waiting.
                    return Ok(frames);
                }
                continue;
            }
            while decoder.receive_frame_with(|_| ())?.is_some() {
                frames += 1;
            }
        }
        if mode == "drop" {
            return Err(Error::InvalidCall {
                reason: "the stream is too short for `drop`: two frames received, two waiting",
            });
        }
        decoder.finish()?;
        while decoder.receive_frame_with(|_| ())?.is_some() {
            frames += 1;
        }
        if mode == "poison" {
            // The deliberate leak: nothing is released.
            std::mem::forget(decoder);
        }
        Ok(frames)
    }

    pub fn run() -> Result<ExitCode, String> {
        let mut args = std::env::args().skip(1);
        let usage = "usage: nvdec_leak FILE [iterations] [shared|full|drop|moved|leak-one|poison]";
        let stream = Stream::open(&args.next().ok_or(usage)?)?;
        let iterations: u32 = match args.next() {
            Some(n) => n.parse().map_err(|e| format!("{n}: {e}"))?,
            None => 1000,
        };
        let mode = args.next().unwrap_or_else(|| "shared".to_owned());
        let modes = ["shared", "full", "drop", "moved", "leak-one", "poison"];
        if !modes.contains(&mode.as_str()) {
            return Err(usage.into());
        }
        // Whole decoders are easier to see, and use the GPU's memory up.
        let least = if mode == "poison" {
            10
        } else {
            LEAST_ITERATIONS
        };
        if iterations < least {
            return Err(format!("{mode} needs at least {least} iterations"));
        }
        watch(&stream, iterations, &mode).map_err(|e| e.to_string())
    }

    fn watch(stream: &Stream, iterations: u32, mode: &str) -> Result<ExitCode, Error> {
        // One driver and one context live for the whole run; in every mode
        // the context is the probe GPU memory is read through.
        let shared = (Arc::new(Driver::load()?), Arc::new(CudaContext::create(0)?));
        println!(
            "leak gate: {iterations} iterations, mode {mode}, {:?}, {} packets, on {}",
            stream.codec,
            stream.packets.len(),
            shared.1.device_name()?
        );

        // Warm up: the first iterations pay for one-time driver and
        // allocator set-up, which is not a leak.
        let poison = mode == "poison";
        let warmup = if poison {
            0
        } else {
            20.min(iterations / 10).max(1)
        };
        for _ in 0..warmup {
            one(mode, &shared, stream)?;
        }
        let mut frames = 0;

        let step = if poison { 1 } else { (iterations / 10).max(1) };
        // Room for every reading, so that the list itself never grows.
        let mut samples = Vec::with_capacity((iterations / step) as usize + 2);
        samples.push(sample(0, &shared.1)?);
        println!(
            "{:>6} {:>10} {:>10} {:>11} {:>12} {:>8} {:>5} {:>6}",
            "iter", "heap B", "rss KiB", "private KiB", "gpu KiB", "smi MiB", "fds", "maps"
        );
        let print = |s: &Sample| {
            let smi = s
                .smi_used_mib
                .map_or_else(|| String::from("-"), |m| m.to_string());
            println!(
                "{:>6} {:>10} {:>10} {:>11} {:>12} {:>8} {:>5} {:>6}",
                s.iteration, s.heap, s.rss_kib, s.private_kib, s.gpu_used_kib, smi, s.fds, s.maps
            );
        };
        print(&samples[0]);
        let started = std::time::Instant::now();
        for i in 1..=iterations {
            match one(mode, &shared, stream) {
                Ok(n) => frames += n,
                Err(e) if poison => {
                    println!("iteration {i} ended the poisoned run: {e}");
                    break;
                }
                Err(e) => return Err(e),
            }
            if i % step == 0 || i == iterations {
                let s = sample(i, &shared.1)?;
                print(&s);
                samples.push(s);
            }
        }
        let elapsed = started.elapsed();

        println!(
            "wall: {:.1} s for {iterations} iterations (not a benchmark: no pinning, no repeats)",
            elapsed.as_secs_f64()
        );
        println!("frames decoded: {frames}");

        let (before, after) = samples.split_at(samples.len() / 2 + 1);
        if after.is_empty() {
            return Err(Error::InvalidCall {
                reason: "the run ended before its second half",
            });
        }
        let rise = |most: bool, of: fn(&Sample) -> u64| {
            let edge = |half: &[Sample]| {
                let values = half.iter().map(of);
                if most { values.max() } else { values.min() }.unwrap_or(0) as i64
            };
            edge(after) - edge(before)
        };
        let half = samples[samples.len() - 1].iteration - samples[before.len() - 1].iteration;
        let mut leaks = Vec::new();
        for (what, unit, rise, limit) in [
            ("heap", "bytes", rise(false, |s| s.heap), LIMITS.heap),
            ("rss", "KiB", rise(true, |s| s.rss_kib), LIMITS.rss_kib),
            (
                "private",
                "KiB",
                rise(false, |s| s.private_kib),
                LIMITS.private_kib,
            ),
            (
                "gpu",
                "KiB",
                rise(false, |s| s.gpu_used_kib),
                LIMITS.gpu_kib,
            ),
            ("handles", "", rise(false, |s| s.fds as u64), LIMITS.handles),
        ] {
            println!(
                "rise {what}={rise} limit={limit} {unit}, so a leak above {:.3} {unit} per \
                 iteration shows",
                limit as f64 / f64::from(half.max(1))
            );
            if rise > limit {
                leaks.push(what);
            }
        }
        if leaks.is_empty() {
            println!("RESULT flat");
            return Ok(ExitCode::SUCCESS);
        }
        println!("RESULT LEAK: {}", leaks.join(", "));
        Ok(ExitCode::FAILURE)
    }
}
