//! Many streams at once: throughput, fair shares, delays, processor time, GPU
//! memory, and whether every picture is the one a decoder alone gives.
//!
//! ```sh
//! F="--release -p rusty_nvdec --example nvdec_many --"
//! cargo run $F --clips a.264 --passes 8 --rounds 2 n=1 n=2 n=4 n=8 n=1
//! cargo run $F --clips live.264 --secs 20 n=8,pace=60,low=1
//! cargo run $F --clips a.264,b.265 --check n=8 n=8,wait=block
//! cargo run $F --clips a.264 --fake --passes 8 n=1 n=8     # no GPU, no driver
//! ```
//!
//! Each argument without dashes is an arm: `key=value` pairs with commas.
//!
//! - `n`: streams, one thread each. `clip`: which clip, from 0; default all,
//!   given out in turn, and then `n` must be a multiple of their number.
//! - `recv`: `gpu` (lent in GPU memory, not copied), `host`
//!   (`receive_frame_with`) or `owned` (`receive_frame`).
//! - `hold`: frames left waiting before one is received, so that it is not the
//!   one just started. `extra`: `Config::extra_surfaces`. `low`: 1 for
//!   `Config::low_delay`.
//! - `ctx`: `shared` or `own` (one CUDA context per decoder).
//! - `wait`: `auto`, `spin`, `yield`, `block` (`Config::wait`).
//! - `pace`: frames per second of a live stream; default flat out. The streams
//!   are spread over one frame's time, or with `phase=same` in step.
//! - `fault=1`: a control for `--check`, which must then fail: one bit of the
//!   eighth picture's hash is taken wrong.
//!
//! Flat out, every arm decodes the same pictures: each clip `--passes` times in
//! all, shared out among the streams (with `clip`, that clip alone). A paced
//! stream lasts `--secs`. The clips are read into memory once; `--packets` cuts
//! them short. Every decoder first decodes `--warm` packets that are not
//! counted. The arms run in the order given, then mirrored, and so on for
//! `--rounds`. The same arm twice is the null arm: its difference is noise.
//!
//! `--check` measures nothing: it compares every picture, and their order, with
//! a decoder alone. `--fake` replaces the driver by a stand-in that takes one
//! millisecond per picture, one at a time, to test this program.
//!
//! Exit status: 0; 1 if pictures differ; 2 on an error or when `--limit`
//! seconds have passed. It stops at the first error.

mod support;

use std::process::ExitCode;

// Project convention: every binary that runs a codec runs under rusty_alloc.
// The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn main() -> ExitCode {
    println!("nvdec_many runs on Linux x86-64 and Windows x86-64 only");
    ExitCode::from(2)
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn main() -> ExitCode {
    if cfg!(debug_assertions) {
        println!("FAILED: a debug build measures nothing: use --release");
        return ExitCode::from(2);
    }
    match imp::run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            println!("FAILED: {e}");
            ExitCode::from(2)
        }
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod imp {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use rusty_nvdec::{Config, CudaContext, DecodeStatus, Decoder, Driver, FrameInfo, Wait};

    use crate::support::{hash, Stream};

    /// Processor time and free memory, from the system.
    #[cfg(target_os = "windows")]
    mod system {
        use core::ffi::c_void;

        #[repr(C)]
        #[derive(Default)]
        struct MemoryStatus {
            length: u32,
            load: u32,
            total: u64,
            available: u64,
            rest: [u64; 5],
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetCurrentThread() -> *mut c_void;
            fn GetProcessTimes(
                process: *mut c_void,
                created: *mut u64,
                ended: *mut u64,
                kernel: *mut u64,
                user: *mut u64,
            ) -> i32;
            fn QueryProcessCycleTime(process: *mut c_void, cycles: *mut u64) -> i32;
            fn QueryThreadCycleTime(thread: *mut c_void, cycles: *mut u64) -> i32;
            fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
        }

        /// Processor time of this process as the system's tick counts it.
        pub fn process_ns() -> u64 {
            let mut t = [0u64; 4];
            let [created, ended, kernel, user] = &mut t;
            // SAFETY: the pseudo-handle is always valid; each `FILETIME` is
            // 64 bits (8-byte aligned here, more than it needs), written into
            // a live local.
            unsafe { GetProcessTimes(GetCurrentProcess(), created, ended, kernel, user) };
            (t[2] + t[3]) * 100
        }

        /// Cycles all threads of this process have run.
        pub fn process_cycles() -> u64 {
            let mut n = 0;
            // SAFETY: as above; writes one 64-bit number into a live local.
            unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut n) };
            n
        }

        /// Cycles this thread has run.
        pub fn thread_cycles() -> u64 {
            let mut n = 0;
            // SAFETY: as above.
            unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut n) };
            n
        }

        /// Free memory of the PC in MiB.
        pub fn free_mib() -> u64 {
            let mut s = MemoryStatus {
                length: core::mem::size_of::<MemoryStatus>() as u32,
                ..Default::default()
            };
            // SAFETY: `s` has the layout of `MEMORYSTATUSEX` (two 32-bit and
            // seven 64-bit numbers) and says its own size.
            unsafe { GlobalMemoryStatusEx(&mut s) };
            s.available >> 20
        }
    }

    #[cfg(target_os = "linux")]
    mod system {
        #[repr(C)]
        #[derive(Default)]
        struct Timespec {
            seconds: i64,
            nanoseconds: i64,
        }

        extern "C" {
            fn clock_gettime(clock: i32, time: *mut Timespec) -> i32;
        }

        fn clock(id: i32) -> u64 {
            let mut t = Timespec::default();
            // SAFETY: writes one `struct timespec`, which on x86-64 is these
            // two 64-bit numbers, into a live local.
            unsafe { clock_gettime(id, &mut t) };
            t.seconds as u64 * 1_000_000_000 + t.nanoseconds as u64
        }

        /// `CLOCK_PROCESS_CPUTIME_ID`.
        pub fn process_ns() -> u64 {
            clock(2)
        }

        pub fn process_cycles() -> u64 {
            clock(2)
        }

        /// `CLOCK_THREAD_CPUTIME_ID`.
        pub fn thread_cycles() -> u64 {
            clock(3)
        }

        pub fn free_mib() -> u64 {
            let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
            let line = text.lines().find(|l| l.starts_with("MemAvailable:"));
            let kib = line.and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok());
            kib.unwrap_or(0) >> 10
        }
    }

    /// Cycles per second as [`system::thread_cycles`] counts them: the most a
    /// busy thread gets in several short runs, since it may be interrupted.
    fn cycle_rate() -> f64 {
        (0..10)
            .map(|_| {
                let (start, cycles) = (Instant::now(), system::thread_cycles());
                while start.elapsed() < Duration::from_millis(8) {}
                (system::thread_cycles() - cycles) as f64 / start.elapsed().as_secs_f64()
            })
            .fold(1.0, f64::max)
    }

    /// The step of [`system::process_ns`] in ms, watched on a busy thread.
    fn tick_ms() -> f64 {
        let change = |from: u64| loop {
            let now = system::process_ns();
            if now != from {
                return now;
            }
        };
        let first = change(system::process_ns());
        (0..3)
            .scan(first, |last, _| {
                let now = change(*last);
                Some(now - std::mem::replace(last, now))
            })
            .min()
            .unwrap_or(0) as f64
            / 1e6
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Recv {
        Gpu,
        Host,
        Owned,
    }

    /// One arm of the comparison.
    #[derive(Clone, Debug)]
    struct Arm {
        text: String,
        n: usize,
        clip: Option<usize>,
        recv: Recv,
        hold: usize,
        extra: u32,
        low: bool,
        own_context: bool,
        wait: Wait,
        pace: Option<f64>,
        same_phase: bool,
        fault: bool,
    }

    impl Arm {
        fn parse(text: &str) -> Result<Self, String> {
            let mut arm = Self {
                text: text.to_owned(),
                n: 1,
                clip: None,
                recv: Recv::Gpu,
                hold: 0,
                extra: 4,
                low: false,
                own_context: false,
                wait: Wait::Auto,
                pace: None,
                same_phase: false,
                fault: false,
            };
            for pair in text.split(',') {
                let bad = || format!("{text}: {pair} is not understood");
                let (key, value) = pair.split_once('=').ok_or_else(bad)?;
                let number = || value.parse::<usize>().map_err(|_| bad());
                match (key, value) {
                    ("n", _) => arm.n = number()?,
                    ("clip", _) => arm.clip = Some(number()?),
                    ("hold", _) => arm.hold = number()?,
                    ("extra", _) => arm.extra = number()? as u32,
                    ("low", "0" | "1") => arm.low = value == "1",
                    ("recv", "gpu") => arm.recv = Recv::Gpu,
                    ("recv", "host") => arm.recv = Recv::Host,
                    ("recv", "owned") => arm.recv = Recv::Owned,
                    ("fault", "0" | "1") => arm.fault = value == "1",
                    ("ctx", "shared" | "own") => arm.own_context = value == "own",
                    ("wait", "auto") => arm.wait = Wait::Auto,
                    ("wait", "spin") => arm.wait = Wait::Spin,
                    ("wait", "yield") => arm.wait = Wait::Yield,
                    ("wait", "block") => arm.wait = Wait::Block,
                    ("pace", _) => {
                        let fps: f64 = value.parse().map_err(|_| bad())?;
                        if !(1.0..=1000.0).contains(&fps) {
                            return Err(bad());
                        }
                        arm.pace = Some(fps);
                    }
                    ("phase", "spread" | "same") => arm.same_phase = value == "same",
                    _ => return Err(bad()),
                }
            }
            if arm.n == 0 || arm.n > 64 {
                return Err(format!("{text}: n must be 1 to 64"));
            }
            Ok(arm)
        }

        fn config(&self, stream: &Stream) -> Config {
            let mut config = Config::new(stream.codec);
            config.extra_surfaces = self.extra;
            config.low_delay = self.low;
            config.queue_limit = config.queue_limit.max(self.hold + 4);
            config.wait = self.wait;
            config
        }

        fn clip_of(&self, stream: usize, clips: usize) -> usize {
            self.clip.unwrap_or(stream % clips)
        }
    }

    struct Options {
        clips: Vec<Stream>,
        names: Vec<String>,
        arms: Vec<Arm>,
        passes: usize,
        rounds: usize,
        warm: usize,
        secs: f64,
        limit: Duration,
        check: bool,
        fake: bool,
    }

    fn options() -> Result<Options, String> {
        let mut o = Options {
            clips: Vec::new(),
            names: Vec::new(),
            arms: Vec::new(),
            passes: 8,
            rounds: 1,
            warm: 60,
            secs: 10.0,
            limit: Duration::from_secs(170),
            check: false,
            fake: false,
        };
        let mut most = usize::MAX;
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = || args.next().ok_or(format!("{arg} needs a value"));
            let number = |v: String| v.parse::<usize>().map_err(|_| format!("{arg} {v}?"));
            match arg.as_str() {
                "--clips" => o.names = value()?.split(',').map(str::to_owned).collect(),
                "--passes" => o.passes = number(value()?)?.max(1),
                "--rounds" => o.rounds = number(value()?)?.max(1),
                "--warm" => o.warm = number(value()?)?,
                "--packets" => most = number(value()?)?.max(1),
                "--secs" => o.secs = number(value()?)?.max(1) as f64,
                "--limit" => o.limit = Duration::from_secs(number(value()?)? as u64),
                "--check" => o.check = true,
                "--fake" => o.fake = true,
                _ if arg.starts_with('-') => return Err(format!("{arg} is not an option")),
                _ => o.arms.push(Arm::parse(&arg)?),
            }
        }
        for name in &o.names {
            let mut stream = Stream::open(name)?;
            stream.packets.truncate(most);
            if stream.packets.is_empty() {
                return Err(format!("{name}: no packets"));
            }
            o.clips.push(stream);
        }
        if o.clips.is_empty() || o.arms.is_empty() {
            return Err("needs --clips FILE,FILE... and at least one arm, e.g. n=8".into());
        }
        for arm in &o.arms {
            if arm.clip.is_some_and(|c| c >= o.clips.len()) {
                return Err(format!("{}: there is no such clip", arm.text));
            }
            let clips = if arm.clip.is_some() { 1 } else { o.clips.len() };
            if arm.n % clips != 0 {
                return Err(format!("{}: n must be a multiple of the clips", arm.text));
            }
            if arm.pace.is_none() && o.passes * clips % arm.n != 0 {
                return Err(format!(
                    "{}: {} passes of {clips} clips cannot be shared out evenly",
                    arm.text, o.passes
                ));
            }
        }
        Ok(o)
    }

    /// The decoder, or its stand-in.
    enum Source {
        Real(Box<Decoder>),
        Fake {
            queue: VecDeque<i64>,
            /// Held back until the next packet, as the parser does.
            last: Option<i64>,
        },
    }

    /// What a received picture says.
    struct Got {
        timestamp: i64,
        /// Of size and samples, if it was asked for.
        hash: u64,
    }

    fn got(info: &FrameInfo, data: Option<&[u8]>) -> Result<Got, String> {
        if matches!(info.status, DecodeStatus::Damaged | DecodeStatus::Concealed) {
            return Err(format!("the hardware met damage: {:?}", info.status));
        }
        let size = u64::from(info.width) << 32 | u64::from(info.height);
        Ok(Got {
            timestamp: info.timestamp,
            hash: data.map_or(0, |d| hash(size, d)),
        })
    }

    impl Source {
        fn send(&mut self, data: &[u8], timestamp: i64) -> Result<(), String> {
            match self {
                Self::Real(d) => d
                    .send_packet(data, Some(timestamp))
                    .map_err(|e| format!("send_packet: {e}")),
                Self::Fake { queue, last } => {
                    queue.extend(last.replace(timestamp));
                    Ok(())
                }
            }
        }

        fn finish(&mut self) -> Result<(), String> {
            match self {
                Self::Real(d) => d.finish().map_err(|e| format!("finish: {e}")),
                Self::Fake { queue, last } => {
                    queue.extend(last.take());
                    Ok(())
                }
            }
        }

        fn queued(&self) -> usize {
            match self {
                Self::Real(d) => d.queued_frames(),
                Self::Fake { queue, .. } => queue.len(),
            }
        }

        fn moved(&self) -> u64 {
            match self {
                Self::Real(d) => d.moved_frames(),
                Self::Fake { .. } => 0,
            }
        }

        fn receive(
            &mut self,
            how: Recv,
            check: bool,
            buffer: &mut Vec<u8>,
        ) -> Result<Option<Got>, String> {
            let decoder = match self {
                Self::Real(d) => d,
                Self::Fake { queue, .. } => {
                    static ENGINE: Mutex<()> = Mutex::new(());
                    let Some(timestamp) = queue.pop_front() else {
                        return Ok(None);
                    };
                    let _one = ENGINE.lock().map_err(|e| e.to_string())?;
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_millis(1) {
                        std::hint::spin_loop();
                    }
                    return Ok(Some(Got { timestamp, hash: 0 }));
                }
            };
            let taken = match how {
                Recv::Gpu => decoder.receive_gpu_frame_with(|frame| {
                    if !check {
                        return got(frame.info(), None);
                    }
                    // The padding of an odd width is not written: zeros, as in
                    // the frame it is compared with.
                    buffer.clear();
                    buffer.resize(frame.info().byte_len(), 0);
                    frame.copy_to_host(buffer).map_err(|e| e.to_string())?;
                    got(frame.info(), Some(buffer))
                }),
                Recv::Host => decoder
                    .receive_frame_with(|frame| got(frame.info(), check.then_some(frame.data()))),
                Recv::Owned => decoder
                    .receive_frame()
                    .map(|frame| frame.map(|f| got(f.info(), check.then_some(f.data())))),
            };
            taken.map_err(|e| format!("receive: {e}"))?.transpose()
        }
    }

    /// How the threads of one arm and the main thread meet. Waits are polls, so
    /// that a thread that failed holds nobody up.
    #[derive(Default)]
    struct Gate {
        ready: AtomicUsize,
        done: AtomicUsize,
        go: OnceLock<Instant>,
        release: AtomicBool,
        stop: AtomicBool,
        frames: AtomicU64,
    }

    impl Gate {
        fn until(&self, what: impl Fn() -> bool) -> Result<(), String> {
            while !what() {
                if self.stop.load(Ordering::Relaxed) {
                    return Err(STOPPED.into());
                }
                std::thread::sleep(Duration::from_micros(500));
            }
            Ok(())
        }
    }

    const STOPPED: &str = "stopped, because another stream failed or time was up";

    /// One picture a decoder alone gives: the packet its timestamp is from, and
    /// its hash.
    type Reference = Vec<(usize, u64)>;

    /// What one stream is to do.
    struct Job<'a> {
        arm: &'a Arm,
        index: usize,
        clip: &'a Stream,
        packets: usize,
        warm: usize,
        shared: Option<&'a (Arc<Driver>, Arc<CudaContext>)>,
        check: bool,
        reference: Option<&'a Reference>,
        gate: &'a Gate,
    }

    /// What it did. Times are in microseconds since the start.
    #[derive(Default)]
    struct Done {
        /// When each picture was received.
        received: Vec<u64>,
        /// From the start of `send_packet` to having the picture.
        delays: Vec<u32>,
        /// Paced: from when the packet was due to having the picture.
        since_due: Vec<u32>,
        end: u64,
        cycles: u64,
        moved: u64,
        pictures: Reference,
        clip_differs: Option<String>,
    }

    fn decode(job: &Job<'_>) -> Result<Done, String> {
        let (arm, gate, clip) = (job.arm, job.gate, job.clip);
        let mut source = match job.shared {
            None => Source::Fake {
                queue: VecDeque::new(),
                last: None,
            },
            Some((driver, cuda)) => {
                let config = arm.config(clip);
                let decoder = if arm.own_context {
                    Decoder::new(&config)
                } else {
                    Decoder::with_device(Arc::clone(driver), Arc::clone(cuda), &config)
                };
                Source::Real(Box::new(decoder.map_err(|e| format!("open: {e}"))?))
            }
        };
        let packet = |i: usize| &clip.data[clip.packets[i % clip.packets.len()].0.clone()];
        let mut buffer = Vec::new();
        let warm = job.warm.min(clip.packets.len());
        for i in 0..warm {
            source.send(packet(i), i as i64)?;
            while source.queued() > arm.hold {
                source.receive(arm.recv, job.check, &mut buffer)?;
            }
            if gate.stop.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
        }

        let mut done = Done {
            received: Vec::with_capacity(job.packets),
            delays: Vec::with_capacity(job.packets),
            since_due: Vec::with_capacity(if arm.pace.is_some() { job.packets } else { 0 }),
            ..Done::default()
        };
        let mut sent: Vec<u64> = Vec::with_capacity(job.packets);
        let mut due: Vec<u64> = Vec::with_capacity(done.since_due.capacity());
        gate.ready.fetch_add(1, Ordering::AcqRel);
        gate.until(|| gate.go.get().is_some())?;
        let go = *gate.go.get().ok_or("no start")?;
        let now = || go.elapsed().as_micros() as u64;
        let (cycles, moved) = (system::thread_cycles(), source.moved());

        let mut take = |source: &mut Source, sent: &[u64], due: &[u64]| -> Result<bool, String> {
            let Some(mut got) = source.receive(arm.recv, job.check, &mut buffer)? else {
                return Ok(false);
            };
            let at = now();
            // Pictures of the warm-up do not count.
            let Ok(i) = usize::try_from(got.timestamp - warm as i64) else {
                return Ok(true);
            };
            let sent = sent
                .get(i)
                .ok_or(format!("a picture has the timestamp {}", got.timestamp))?;
            done.received.push(at);
            done.delays.push((at - sent) as u32);
            if let Some(due) = due.get(i) {
                done.since_due.push(at.saturating_sub(*due) as u32);
            }
            gate.frames.fetch_add(1, Ordering::Relaxed);
            if job.check {
                got.hash ^= u64::from(arm.fault && done.pictures.len() == 7);
                if let Some(reference) = job.reference {
                    let k = done.pictures.len();
                    let (from, hash) = reference[k % reference.len()];
                    let expected = (k / reference.len() * clip.packets.len() + from, hash);
                    if expected != (i, got.hash) && done.clip_differs.is_none() {
                        let what = if expected.0 == i { "samples" } else { "order" };
                        done.clip_differs = Some(format!("picture {k} differs in {what}"));
                    }
                }
                done.pictures.push((i, got.hash));
            }
            Ok(true)
        };
        for i in 0..job.packets {
            if gate.stop.load(Ordering::Relaxed) {
                return Err(STOPPED.into());
            }
            if let Some(fps) = arm.pace {
                let phase = match arm.same_phase {
                    true => 0.0,
                    false => job.index as f64 / arm.n as f64,
                };
                let at = ((i as f64 + phase) / fps * 1e6) as u64;
                due.push(at);
                let early = at.saturating_sub(now());
                if early > 0 {
                    std::thread::sleep(Duration::from_micros(early));
                }
            }
            sent.push(now());
            source.send(packet(i), (warm + i) as i64)?;
            while source.queued() > arm.hold {
                take(&mut source, &sent, &due)?;
            }
        }
        source.finish()?;
        while take(&mut source, &sent, &due)? {}
        done.end = now();
        done.cycles = system::thread_cycles() - cycles;
        done.moved = source.moved() - moved;
        if done.received.len() != job.packets {
            return Err(format!(
                "{} packets gave {} pictures: the arms would not do the same work",
                job.packets,
                done.received.len()
            ));
        }
        gate.done.fetch_add(1, Ordering::AcqRel);
        gate.until(|| gate.release.load(Ordering::Acquire))?;
        Ok(done)
    }

    /// Clocks (decoder, core, memory in MHz), temperature, power, load of the
    /// decoder and of the core in percent.
    fn card(fake: bool) -> String {
        if fake {
            return "none".into();
        }
        let query = "clocks.video,clocks.sm,clocks.mem,temperature.gpu,power.draw,\
                     utilization.decoder,utilization.gpu";
        std::process::Command::new("nvidia-smi")
            .args([
                &format!("--query-gpu={query}"),
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ])
            .output()
            .ok()
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .map_or_else(|| "unknown".into(), |s| s.trim().replace(", ", "/"))
    }

    /// Of sorted values; the nearest rank.
    fn percentile(sorted: &[u32], percent: f64) -> f64 {
        let rank = (percent / 100.0 * sorted.len() as f64).ceil() as usize;
        let value = sorted.get(rank.clamp(1, sorted.len().max(1)) - 1);
        value.map_or(0.0, |&v| f64::from(v) / 1000.0)
    }

    fn percentiles(mut values: Vec<u32>) -> String {
        values.sort_unstable();
        let p = |percent| percentile(&values, percent);
        let (p50, p95, p99, max) = (p(50.0), p(95.0), p(99.0), p(100.0));
        format!("p50 {p50:.2} p95 {p95:.2} p99 {p99:.2} max {max:.2}")
    }

    /// The figures of one run that are compared at the end.
    struct Figures {
        fps: f64,
        share: f64,
        cpu_us: f64,
        p99_ms: f64,
    }

    struct Bench {
        options: Options,
        real: Option<(Arc<Driver>, Arc<CudaContext>)>,
        cycles_per_second: f64,
        started: Instant,
        references: Vec<Reference>,
    }

    impl Bench {
        fn used_mib(&self) -> Result<f64, String> {
            let Some((_, probe)) = &self.real else {
                return Ok(0.0);
            };
            let (free, total) = probe.memory_info().map_err(|e| e.to_string())?;
            Ok((total - free) as f64 / 1048576.0)
        }

        /// Runs one arm once. `packets` per stream, if not as the options say.
        fn arm(
            &self,
            arm: &Arm,
            check: bool,
            packets: Option<usize>,
        ) -> Result<(Vec<Done>, Figures), String> {
            let o = &self.options;
            let clips = if arm.clip.is_some() { 1 } else { o.clips.len() };
            let before = card(o.fake);
            let used = self.used_mib()?;
            let shared = match &self.real {
                Some((driver, probe)) => {
                    let cuda = if arm.own_context {
                        Arc::clone(probe)
                    } else {
                        let made = CudaContext::create_waiting(0, arm.wait);
                        Arc::new(made.map_err(|e| e.to_string())?)
                    };
                    Some((Arc::clone(driver), cuda))
                }
                None => None,
            };
            let gate = Gate::default();
            let jobs: Vec<Job> = (0..arm.n)
                .map(|index| {
                    let c = arm.clip_of(index, o.clips.len());
                    let clip = &o.clips[c];
                    let planned = match arm.pace {
                        Some(fps) if !check => (fps * o.secs) as usize,
                        _ => clip.packets.len() * (o.passes * clips / arm.n).max(1),
                    };
                    Job {
                        arm,
                        index,
                        clip,
                        packets: packets.unwrap_or(planned),
                        warm: o.warm,
                        shared: shared.as_ref(),
                        check,
                        reference: self.references.get(c),
                        gate: &gate,
                    }
                })
                .collect();
            let total: u64 = jobs.iter().map(|j| j.packets as u64).sum();
            let deadline = self.started + o.limit;

            let mut usage = (0u64, 0u64);
            let (mut during, mut memory) = (String::from("-"), 0.0);
            let outcomes: Vec<Result<Done, String>> = std::thread::scope(|scope| {
                let gate = &gate;
                let threads: Vec<_> = jobs
                    .iter()
                    .map(|job| {
                        scope.spawn(move || {
                            let outcome = decode(job);
                            if outcome.is_err() {
                                gate.stop.store(true, Ordering::Relaxed);
                            }
                            outcome
                        })
                    })
                    .collect();
                let poll = |what: &dyn Fn() -> bool| {
                    while !what() && !gate.stop.load(Ordering::Relaxed) {
                        if Instant::now() > deadline {
                            println!("the limit of {} s has passed", o.limit.as_secs());
                            gate.stop.store(true, Ordering::Relaxed);
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                };
                poll(&|| gate.ready.load(Ordering::Acquire) == arm.n);
                memory = self.used_mib().unwrap_or(f64::NAN) - used;
                let start = (system::process_cycles(), system::process_ns());
                let _ = gate.go.set(Instant::now());
                poll(&|| gate.frames.load(Ordering::Relaxed) >= total / 2);
                if !check {
                    during = card(o.fake);
                }
                poll(&|| gate.done.load(Ordering::Acquire) == arm.n);
                usage = (
                    system::process_cycles() - start.0,
                    system::process_ns() - start.1,
                );
                gate.release.store(true, Ordering::Release);
                // A thread cannot be stopped from outside: give up after a while.
                let patience = Instant::now() + Duration::from_secs(10);
                while threads.iter().any(|t| !t.is_finished()) {
                    if Instant::now() > patience {
                        println!("FAILED: a stream did not stop within 10 s; giving up");
                        std::process::exit(2);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                threads
                    .into_iter()
                    .map(|t| t.join().unwrap_or_else(|_| Err("it panicked".into())))
                    .collect()
            });
            // The first cause, not those that were stopped because of it.
            let failed = |only: bool| {
                outcomes.iter().enumerate().find_map(|(i, r)| match r {
                    Err(e) if !only || e != STOPPED => {
                        Some(format!("{}: stream {i}: {e}", arm.text))
                    }
                    _ => None,
                })
            };
            if let Some(e) = failed(true).or_else(|| failed(false)) {
                return Err(e);
            }
            let done: Vec<Done> = outcomes.into_iter().flatten().collect();
            let figures = self.report(arm, check, &done, usage, memory, total);
            if !check {
                println!(
                    "  card before {before}  during {during}  after {}",
                    card(o.fake)
                );
            }
            Ok((done, figures))
        }

        fn report(
            &self,
            arm: &Arm,
            check: bool,
            done: &[Done],
            (cycles, ticks): (u64, u64),
            memory: f64,
            total: u64,
        ) -> Figures {
            let frames = total as f64;
            let end = done.iter().map(|d| d.end).max().unwrap_or(1).max(1);
            let first = done.iter().map(|d| d.end).min().unwrap_or(1).max(1);
            // While all of them run. Streams of unequal work are compared by the
            // part of it they have done.
            let shares: Vec<f64> = done
                .iter()
                .map(|d| {
                    let by = d.received.iter().filter(|&&at| at <= first).count();
                    by as f64 / d.received.len() as f64
                })
                .collect();
            let least = shares.iter().copied().fold(f64::MAX, f64::min);
            let most = shares.iter().copied().fold(0.0, f64::max);
            let us = |cycles: u64| cycles as f64 / self.cycles_per_second * 1e6 / frames;
            let threads: u64 = done.iter().map(|d| d.cycles).sum();
            let mut delays: Vec<u32> = done.iter().flat_map(|d| d.delays.clone()).collect();
            let figures = Figures {
                fps: frames / (end as f64 / 1e6),
                share: least / most,
                cpu_us: us(cycles),
                p99_ms: {
                    delays.sort_unstable();
                    percentile(&delays, 99.0)
                },
            };
            if check {
                return figures;
            }
            println!(
                "  {total} frames in {:.3} s: {:.1} fps in all; slowest against fastest stream {:.3}",
                end as f64 / 1e6,
                figures.fps,
                figures.share
            );
            let each: Vec<String> = done
                .iter()
                .map(|d| format!("{:.1}", d.received.len() as f64 / (d.end as f64 / 1e6)))
                .collect();
            println!("  fps of each stream: {}", each.join(" "));
            println!("  delay from send_packet, ms: {}", percentiles(delays));
            println!(
                "  processor time per frame: {:.1} us, of it our threads {:.1} us ({:.2} cores); \
                 by the system's tick {:.1} us",
                figures.cpu_us,
                us(threads),
                figures.cpu_us * figures.fps / 1e6,
                ticks as f64 / 1000.0 / frames
            );
            println!(
                "  moved frames {}; GPU memory {memory:.0} MiB, {:.0} per decoder{}",
                done.iter().map(|d| d.moved).sum::<u64>(),
                memory / arm.n as f64,
                if arm.own_context {
                    " and its context"
                } else {
                    " (with a share of the one context)"
                }
            );
            if let Some(fps) = arm.pace {
                // Late: the picture came after the next packet was due.
                let period = (1e6 / fps) as u32;
                let late = |d: &Done| d.since_due.iter().filter(|&&t| t > period).count();
                let lates: Vec<usize> = done.iter().map(late).collect();
                let on_time = lates.iter().filter(|&&n| n == 0).count();
                let nearly = done
                    .iter()
                    .zip(&lates)
                    .filter(|(d, &n)| n * 1000 <= d.received.len())
                    .count();
                let since: Vec<u32> = done.iter().flat_map(|d| d.since_due.clone()).collect();
                println!("  delay from when it was due, ms: {}", percentiles(since));
                println!(
                    "  deadline {:.2} ms: {on_time} of {} streams never late, {nearly} late at \
                     most once in 1000; late frames {lates:?}",
                    f64::from(period) / 1000.0,
                    arm.n
                );
            }
            figures
        }

        /// Compares every picture with those of a decoder alone.
        fn check(&mut self) -> Result<bool, String> {
            for c in 0..self.options.clips.len() {
                let mut alone = Arm::parse("n=1,recv=host")?;
                alone.clip = Some(c);
                let packets = self.options.clips[c].packets.len();
                let (mut done, _) = self.arm(&alone, true, Some(packets))?;
                let pictures = std::mem::take(&mut done[0].pictures);
                let all = pictures.iter().fold(0u64, |h, p| h.rotate_left(1) ^ p.1);
                println!(
                    "alone: {} {} pictures, {all:016x}",
                    self.options.names[c],
                    pictures.len()
                );
                self.references.push(pictures);
            }
            let mut same = true;
            for arm in &self.options.arms {
                let (done, _) = self.arm(arm, true, None)?;
                let moved: u64 = done.iter().map(|d| d.moved).sum();
                let frames: usize = done.iter().map(|d| d.pictures.len()).sum();
                let mut verdict = "identical";
                for (i, d) in done.iter().enumerate() {
                    if let Some(what) = &d.clip_differs {
                        println!("  stream {i}: {what}");
                        verdict = "DIFFERENT";
                        same = false;
                    }
                }
                println!("{}: {frames} pictures, {moved} moved: {verdict}", arm.text);
            }
            Ok(same)
        }

        fn measure(&self) -> Result<(), String> {
            let arms = &self.options.arms;
            let mut all: Vec<Vec<Figures>> = arms.iter().map(|_| Vec::new()).collect();
            for round in 0..self.options.rounds {
                let mut order: Vec<usize> = (0..arms.len()).collect();
                if round % 2 == 1 {
                    order.reverse();
                }
                for i in order {
                    println!(
                        "round {round} arm {i} [{}], {} MiB of memory free",
                        arms[i].text,
                        system::free_mib()
                    );
                    all[i].push(self.arm(&arms[i], false, None)?.1);
                }
            }
            println!("\nSUMMARY: medians of {} rounds", self.options.rounds);
            println!(
                "{:>3} {:>9} {:>7} {:>13} {:>7} {:>10} {:>9}  arm",
                "arm", "fps", "/arm 0", "range", "share", "cpu us/fr", "p99 ms"
            );
            let median = |runs: &[Figures], of: fn(&Figures) -> f64| {
                let mut values: Vec<f64> = runs.iter().map(of).collect();
                values.sort_by(f64::total_cmp);
                let n = values.len();
                (
                    (values[(n - 1) / 2] + values[n / 2]) / 2.0,
                    values[0],
                    values[n - 1],
                )
            };
            let base = median(&all[0], |f| f.fps).0;
            for (i, runs) in all.iter().enumerate() {
                let (fps, low, high) = median(runs, |f| f.fps);
                println!(
                    "{i:>3} {fps:>9.1} {:>7.3} {:>13} {:>7.3} {:>10.1} {:>9.2}  {}",
                    fps / base,
                    format!("{low:.0}-{high:.0}"),
                    median(runs, |f| f.share).0,
                    median(runs, |f| f.cpu_us).0,
                    median(runs, |f| f.p99_ms).0,
                    arms[i].text
                );
            }
            for i in 0..arms.len() {
                for j in i + 1..arms.len() {
                    if arms[i].text == arms[j].text {
                        let ratio = |of| median(&all[j], of).0 / median(&all[i], of).0;
                        println!(
                            "null: arms {i} and {j} are the same: fps x{:.3}, processor time x{:.3}",
                            ratio(|f| f.fps),
                            ratio(|f| f.cpu_us)
                        );
                    }
                }
            }
            Ok(())
        }
    }

    pub fn run() -> Result<bool, String> {
        let started = Instant::now();
        let options = options()?;
        let real = if options.fake {
            None
        } else {
            let driver = Driver::load().map_err(|e| e.to_string())?;
            let probe = CudaContext::create(0).map_err(|e| e.to_string())?;
            Some((Arc::new(driver), Arc::new(probe)))
        };
        let (cycles_per_second, tick) = (cycle_rate(), tick_ms());
        println!(
            "method: one process, one thread per stream, not pinned; arms in mirrored order; wall \
             clock for frames per second and delays; processor time of the whole process in \
             cycles ({:.0} MHz), beside the system's tick of {tick:.1} ms; {} warm-up packets per \
             decoder not counted; an idle context is kept to read GPU memory; one nvidia-smi run \
             in the middle of each run; allocator rusty_alloc; {} MiB of memory free",
            cycles_per_second / 1e6,
            options.warm,
            system::free_mib()
        );
        for (name, clip) in options.names.iter().zip(&options.clips) {
            let bytes: usize = clip.packets.iter().map(|p| p.0.len()).sum();
            let count = clip.packets.len();
            println!(
                "clip {name}: {:?}, {count} packets, {bytes} bytes",
                clip.codec
            );
        }
        let mut bench = Bench {
            options,
            real,
            cycles_per_second,
            started,
            references: Vec::new(),
        };
        let same = if bench.options.check {
            bench.check()?
        } else {
            bench.measure()?;
            true
        };
        println!(
            "{} in {:.1} s",
            if same { "FINISHED" } else { "PICTURES DIFFER" },
            started.elapsed().as_secs_f64()
        );
        Ok(same)
    }
}
