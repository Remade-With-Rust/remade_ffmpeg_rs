//! The leak gate of brick B3: open, configure and close an encoder many
//! times, and watch process memory and GPU memory.
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_leak -- 1000           # one driver, one context
//! cargo run --release -p rusty_nvenc --example nvenc_leak -- 1000 full      # reload everything each time
//! cargo run --release -p rusty_nvenc --example nvenc_leak -- 1000 encode    # also encode 3 frames each time
//! cargo run --release -p rusty_nvenc --example nvenc_leak -- 6 poison       # leak on purpose
//! ```
//!
//! Each iteration opens a session, initialises an H.264 encoder at 1280x720,
//! allocates and registers its input surfaces and output buffers, and drops
//! it all. In `full` mode the driver library and the CUDA context are loaded
//! and dropped inside the loop as well.
//!
//! It prints, at checkpoints: resident set size, open file descriptors and
//! memory mappings of this process (from `/proc/self`; on Windows the
//! working set, the open handle count and the private commit in MiB), and
//! used GPU memory
//! twice: total minus free from `cuMemGetInfo`, and `memory.used` from
//! `nvidia-smi` if it is installed. Both GPU numbers cover the whole device
//! and so include other processes. The last lines compare the second half
//! of the run with the first half: a leak shows as growth that does not
//! level off.
//!
//! `poison` mode is the control for the instruments: it forgets every
//! encoder instead of dropping it, so each iteration leaks a session, its
//! surfaces and its buffers. The numbers must move, and the driver's session
//! limit must end the run with a typed error. A gate that reads flat under
//! `poison` could not have seen a leak.

use std::process::ExitCode;

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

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
    use std::sync::Arc;

    use rusty_nvenc::{Config, CudaContext, Driver, Encoder, Error, Frame, Session};

    const WIDTH: u32 = 1280;
    const HEIGHT: u32 = 720;

    /// Resident set size of this process in kibibytes.
    #[cfg(target_os = "linux")]
    fn rss_kib() -> u64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmRSS:"))
                    .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
            })
            .unwrap_or(0)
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

    /// The Windows instruments: working set for resident memory, the
    /// process's open handle count for file descriptors, and private commit
    /// (in MiB) in the `maps` column. Declared by hand, like the crate's
    /// loader; all three live in `kernel32.dll`.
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

        pub fn commit_mib() -> usize {
            counters().PagefileUsage / (1024 * 1024)
        }
    }
    #[cfg(target_os = "windows")]
    use win::{commit_mib as maps, handles as fds, rss_kib};

    #[derive(Clone, Copy)]
    struct Sample {
        iteration: u32,
        rss_kib: u64,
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
            rss_kib: rss_kib(),
            gpu_used_kib: (total.saturating_sub(free) / 1024) as u64,
            smi_used_mib: smi_used_mib(),
            fds: fds(),
            maps: maps(),
        })
    }

    fn one(mode: &str, shared: &(Arc<Driver>, Arc<CudaContext>), nv12: &[u8]) -> Result<(), Error> {
        let config = Config::h264(WIDTH, HEIGHT);
        let mut encoder = if mode == "full" {
            Encoder::new(&config)?
        } else {
            let session = Session::open(Arc::clone(&shared.0), Arc::clone(&shared.1))?;
            Encoder::with_session(session, &config)?
        };
        if mode == "encode" {
            for i in 0..3 {
                let frame = Frame::from_nv12(nv12, WIDTH, HEIGHT, i)?;
                encoder.send_frame(&frame)?;
            }
            encoder.finish()?;
            let mut packets = 0;
            while encoder.receive_packet()?.is_some() {
                packets += 1;
            }
            if packets != 3 {
                return Err(Error::InvalidCall {
                    reason: "3 frames went in and another number of packets came out",
                });
            }
        }
        if mode == "poison" {
            // The deliberate leak: nothing is released.
            std::mem::forget(encoder);
        }
        Ok(())
    }

    pub fn run() -> Result<ExitCode, Error> {
        let mut args = std::env::args().skip(1);
        let iterations: u32 = args.next().and_then(|a| a.parse().ok()).unwrap_or(1000);
        let mode = args.next().unwrap_or_else(|| "session".to_owned());
        if !matches!(mode.as_str(), "session" | "full" | "encode" | "poison") {
            println!("usage: nvenc_leak [iterations] [session|full|encode|poison]");
            return Ok(ExitCode::from(2));
        }

        // One driver and one context live for the whole run: they are what
        // `session` and `encode` mode reuse, and in every mode the context
        // is the probe GPU memory is read through.
        let shared = (Arc::new(Driver::load()?), Arc::new(CudaContext::create(0)?));
        let nv12 = vec![96u8; (WIDTH * HEIGHT * 3 / 2) as usize];
        println!(
            "leak gate: {iterations} iterations, mode {mode}, {WIDTH}x{HEIGHT} H.264, on {}",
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
            one(&mode, &shared, &nv12)?;
        }

        let step = if poison { 1 } else { (iterations / 10).max(1) };
        let mut samples = vec![sample(0, &shared.1)?];
        println!(
            "{:>6} {:>10} {:>12} {:>8} {:>5} {:>6}",
            "iter", "rss KiB", "gpu KiB", "smi MiB", "fds", "maps"
        );
        let print = |s: &Sample| {
            let smi = s
                .smi_used_mib
                .map_or_else(|| String::from("-"), |m| m.to_string());
            println!(
                "{:>6} {:>10} {:>12} {:>8} {:>5} {:>6}",
                s.iteration, s.rss_kib, s.gpu_used_kib, smi, s.fds, s.maps
            );
        };
        print(&samples[0]);
        let started = std::time::Instant::now();
        for i in 1..=iterations {
            if let Err(e) = one(&mode, &shared, &nv12) {
                if poison {
                    println!("iteration {i} ended the poisoned run: {e}");
                    break;
                }
                return Err(e);
            }
            if i % step == 0 || i == iterations {
                let s = sample(i, &shared.1)?;
                print(&s);
                samples.push(s);
            }
        }
        let elapsed = started.elapsed();

        let first = samples[0];
        let mid = samples[samples.len() / 2];
        let last = samples[samples.len() - 1];
        let delta = |a: u64, b: u64| b as i64 - a as i64;
        println!(
            "wall: {:.1} s for {iterations} iterations (not a benchmark: no pinning, no repeats)",
            elapsed.as_secs_f64()
        );
        println!(
            "rss:  first half {:+} KiB, second half {:+} KiB, whole run {:+} KiB",
            delta(first.rss_kib, mid.rss_kib),
            delta(mid.rss_kib, last.rss_kib),
            delta(first.rss_kib, last.rss_kib)
        );
        println!(
            "gpu:  first half {:+} KiB, second half {:+} KiB, whole run {:+} KiB",
            delta(first.gpu_used_kib, mid.gpu_used_kib),
            delta(mid.gpu_used_kib, last.gpu_used_kib),
            delta(first.gpu_used_kib, last.gpu_used_kib)
        );
        println!(
            "fds:  {} -> {};  maps: {} -> {}",
            first.fds, last.fds, first.maps, last.maps
        );
        let per_iteration = delta(mid.rss_kib, last.rss_kib) as f64 * 1024.0
            / f64::from((last.iteration - mid.iteration).max(1));
        println!("rss growth over the second half: {per_iteration:.0} bytes per iteration");
        println!("rss_second_half_kib={}", delta(mid.rss_kib, last.rss_kib));
        println!(
            "gpu_second_half_kib={}",
            delta(mid.gpu_used_kib, last.gpu_used_kib)
        );
        println!("fd_delta={}", last.fds as i64 - first.fds as i64);
        Ok(ExitCode::SUCCESS)
    }
}
