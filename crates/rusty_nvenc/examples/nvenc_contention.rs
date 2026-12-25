//! Encode latency while something else keeps the GPU busy, with and without
//! the two Windows GPU priority settings.
//!
//! ```sh
//! # About a minute: two rounds of five arms, 4 seconds each, full load.
//! cargo run --release -p rusty_nvenc --example nvenc_contention
//! # A lighter game, NV12 textures, one arm order of your own:
//! cargo run --release -p rusty_nvenc --example nvenc_contention -- \
//!     --level 60 --game-ms 12 --texture nv12 --arms idle,off,both,off2
//! ```
//!
//! The load stands in for a game: a second process (this program again) that
//! runs a compute shader in Direct3D 11, in frames of `--game-ms`
//! milliseconds of GPU time made of dispatches of about 1 ms, with two frames
//! always queued, as a game without a frame limit does. `--level` 1 to 100
//! is the share of the time it asks for. It is bounded three times over: it
//! ends when the measuring process closes its input or dies, after its
//! seconds are up (20 at most), and by a watchdog a second later.
//!
//! The measuring process is the streaming host: 60 times a second it copies a
//! texture into one of its own on the GPU, as a capture does, and encodes
//! that. Latency runs from before the copy to the packet, and is also
//! printed for its two halves: `send` (copy, map, submit) and `receive`
//! (waiting for the picture). A frame whose time passes while the host still
//! waits for the one before it is lost: it is counted, not sent.
//!
//! Arms: `off` (Windows' defaults), `thread` (`set_gpu_thread_priority(7)`),
//! `class` (`GpuProcessPriority` at `High`), `both`, `off2` (`off` again:
//! the distance between the two is the noise) and `idle` (no load). Every
//! second round runs them backwards. Each line shows the priorities as read
//! back from Windows, the packets and the game's own frame rate, which is
//! what a higher priority costs.

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

#[cfg(not(all(target_arch = "x86_64", target_os = "windows")))]
fn main() {
    println!("the GPU priority settings and this measurement are Windows only");
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("load") => load::run(&args[1..]),
        _ => host::run(&args),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::ExitCode::from(2)
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

/// The streaming host: runs the arms and prints what it measured.
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
mod host {
    use std::io::{BufRead, BufReader, Read};
    use std::process::{Child, ChildStdout, Command, Stdio};
    use std::time::{Duration, Instant};

    use rusty_nvenc::{
        Bitrate, Codec, Config, D3d11Device, Encoder, GpuPriorityClass, GpuProcessPriority,
        PixelFormat, Preset, RateControl, TextureFrame, Tuning,
    };

    use super::Outcome;

    struct Args {
        width: u32,
        height: u32,
        codec: Codec,
        bgra: bool,
        fps: u32,
        seconds: f64,
        rounds: usize,
        level: u32,
        game_ms: f64,
        arms: Vec<String>,
    }

    const USAGE: &str = "usage: nvenc_contention [--size WxH] [--codec h264|hevc|av1] \
        [--texture bgra|nv12] [--fps N] [--seconds PER_ARM (at most 17)] [--rounds N] \
        [--level 1..100] [--game-ms 1..50] [--arms idle,off,thread,class,both,off2]";

    fn parse(args: &[String]) -> Outcome<Args> {
        let mut a = Args {
            width: 1920,
            height: 1080,
            codec: Codec::Hevc,
            bgra: true,
            fps: 60,
            seconds: 4.0,
            rounds: 2,
            level: 100,
            game_ms: 8.0,
            arms: Vec::new(),
        };
        let mut arms = "off,thread,class,both,off2";
        for pair in args.chunks(2) {
            let [flag, value] = pair else {
                return Err(USAGE.into());
            };
            match flag.as_str() {
                "--size" => {
                    let (w, h) = value.split_once('x').ok_or(USAGE)?;
                    (a.width, a.height) = (w.parse()?, h.parse()?);
                }
                "--codec" => {
                    a.codec = match value.as_str() {
                        "h264" => Codec::H264,
                        "hevc" => Codec::Hevc,
                        "av1" => Codec::Av1,
                        _ => return Err(USAGE.into()),
                    }
                }
                "--texture" => a.bgra = value == "bgra",
                "--fps" => a.fps = value.parse()?,
                "--seconds" => a.seconds = value.parse()?,
                "--rounds" => a.rounds = value.parse()?,
                "--level" => a.level = value.parse()?,
                "--game-ms" => a.game_ms = value.parse()?,
                "--arms" => arms = value,
                _ => return Err(USAGE.into()),
            }
        }
        a.arms = arms.split(',').map(str::to_owned).collect();
        let known = ["idle", "off", "thread", "class", "both", "off2"];
        if a.fps == 0
            || !(0.1..=17.0).contains(&a.seconds)
            || !(1..=100).contains(&a.level)
            || !(1.0..=50.0).contains(&a.game_ms)
            || a.arms.iter().any(|arm| !known.contains(&arm.as_str()))
        {
            return Err(USAGE.into());
        }
        Ok(a)
    }

    /// The other process, while it runs.
    struct Load {
        child: Child,
        out: BufReader<ChildStdout>,
    }

    impl Load {
        /// Starts it and waits until its frames are running.
        ///
        /// The first load finds out how much work makes a frame; the later
        /// ones are given its answer, so that every arm has the same game.
        fn start(a: &Args, work: &mut Option<[String; 2]>) -> Outcome<Self> {
            let mut child = Command::new(std::env::current_exe()?)
                .arg("load")
                // Three seconds for the load to find its size and the host to
                // open its encoder.
                .arg((a.seconds + 3.0).to_string())
                .arg(a.game_ms.to_string())
                .arg(a.level.to_string())
                .args(work.iter().flatten())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?;
            let mut out = BufReader::new(child.stdout.take().ok_or("no pipe")?);
            let mut line = String::new();
            out.read_line(&mut line)?;
            if !line.starts_with("ready") {
                return Err(format!("the load did not start: {line}").into());
            }
            print!("  load {line}");
            if work.is_none() {
                let mut numbers = line.split(' ').filter(|w| w.parse::<u32>().is_ok());
                let mut next = || numbers.next().map(str::to_owned).ok_or("no numbers");
                *work = Some([next()?, next()?]);
            }
            Ok(Self { child, out })
        }

        /// Whether it still ran at the end; its report.
        fn stop(mut self) -> Outcome<(bool, String)> {
            let ran = self.child.try_wait()?.is_none();
            drop(self.child.stdin.take());
            let mut report = String::new();
            self.out.read_to_string(&mut report)?;
            self.child.wait()?;
            Ok((ran, report.trim().to_owned()))
        }
    }

    /// Milliseconds per frame, one list per measured span.
    #[derive(Default, Clone)]
    struct Samples {
        total: Vec<f64>,
        send: Vec<f64>,
        receive: Vec<f64>,
        lost: usize,
        packets: usize,
        bytes: usize,
        game: Vec<String>,
    }

    impl Samples {
        fn print(&self, name: &str) {
            print!("{name:<7}");
            for (what, list) in [
                ("total", &self.total),
                ("send", &self.send),
                ("receive", &self.receive),
            ] {
                let mut s = list.clone();
                s.sort_by(f64::total_cmp);
                let at = |p: f64| match s.len() {
                    0 => 0.0,
                    n => s[((n - 1) as f64 * p).round() as usize],
                };
                print!(
                    " | {what} p50 {:.2} p99 {:.2} max {:.2}",
                    at(0.5),
                    at(0.99),
                    at(1.0)
                );
            }
            println!(
                " | lost {} of {} | {} bytes | {}",
                self.lost,
                self.lost + self.packets,
                self.bytes,
                self.game.join(", ")
            );
        }
    }

    fn picture(a: &Args, t: usize) -> Vec<u8> {
        let (w, h) = (a.width as usize, a.height as usize);
        let mut seed = 0x9e37_79b9u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 28) as u8
        };
        if !a.bgra {
            return (0..w * h * 3 / 2)
                .map(|i| ((i % w + 9 * t) / 4 + i / w / 3) as u8 / 2 + 40 + noise())
                .collect();
        }
        let mut data = Vec::with_capacity(w * h * 4);
        for i in 0..w * h {
            let (x, y) = (i % w + 9 * t, i / w + 5 * t);
            let v = noise();
            data.extend([
                (x / 4) as u8 / 2 + v,
                (y / 3) as u8 / 2 + v,
                (x ^ y) as u8 / 2,
                255,
            ]);
        }
        data
    }

    fn config(a: &Args) -> Config {
        let mut c = match a.codec {
            Codec::H264 => Config::h264(a.width, a.height),
            Codec::Av1 => Config::av1(a.width, a.height),
            _ => Config::hevc(a.width, a.height),
        };
        c.pixel_format = if a.bgra {
            PixelFormat::Bgra8
        } else {
            PixelFormat::Nv12
        };
        c.frame_rate = (a.fps, 1);
        c.preset = Preset::P1;
        c.tuning = Tuning::UltraLowLatency;
        let mut b = Bitrate::new(20_000_000);
        b.vbv_buffer_size = b.one_frame_vbv(c.frame_rate);
        c.rate_control = RateControl::Cbr(b);
        c.gop_length = Some(Config::INFINITE_GOP);
        c.b_frames = Some(0);
        c.output_delay = Some(0);
        c
    }

    fn arm(
        a: &Args,
        name: &str,
        pictures: &[Vec<u8>],
        work: &mut Option<[String; 2]>,
    ) -> Outcome<Samples> {
        // First, so that it starts at Windows' defaults in every arm.
        let load = match name {
            "idle" => None,
            _ => Some(Load::start(a, work)?),
        };
        let class = match name {
            "class" | "both" => Some(GpuProcessPriority::raise(GpuPriorityClass::High)?),
            _ => None,
        };
        let device = D3d11Device::create()?;
        if matches!(name, "thread" | "both") {
            device.set_gpu_thread_priority(7)?;
        }
        println!(
            "  {name}: GPU thread priority {}, process class {:?}, hardware scheduling {}",
            device.gpu_thread_priority()?,
            GpuProcessPriority::current()?,
            if device.hardware_scheduling()? {
                "on"
            } else {
                "off"
            },
        );
        let config = config(a);
        let mut encoder = Encoder::with_d3d11(&config, &device)?;
        let new = || device.create_texture(config.pixel_format, a.width, a.height);
        let pitch = a.width as usize * config.pixel_format.bytes_per_sample();
        let captured = pictures
            .iter()
            .map(|p| {
                let t = new()?;
                t.write(p, pitch)?;
                Ok(t)
            })
            .collect::<Result<Vec<_>, rusty_nvenc::Error>>()?;
        let own = new()?;
        device.flush();

        let mut s = Samples::default();
        let period = Duration::from_secs_f64(1.0 / f64::from(a.fps));
        let warm_up = 10;
        let slots = (a.seconds * f64::from(a.fps)) as usize;
        let start = Instant::now() + period;
        let mut slot = 0;
        while slot < slots {
            wait_until(start + period * slot as u32);
            let begin = Instant::now();
            own.copy_from(&captured[s.packets % captured.len()])?;
            encoder.send_texture(&TextureFrame::new(&own, slot as u64))?;
            let sent = Instant::now();
            let packet = encoder.receive_packet()?.ok_or("no packet for a frame")?;
            let end = Instant::now();
            s.packets += 1;
            s.bytes += packet.data.len();
            encoder.recycle_packet(packet);
            if slot >= warm_up {
                let ms = |d: Duration| d.as_secs_f64() * 1e3;
                s.total.push(ms(end - begin));
                s.send.push(ms(sent - begin));
                s.receive.push(ms(end - sent));
            }
            // The frames that came due meanwhile found the host busy.
            let next = ((end - start.min(end)).as_secs_f64() / period.as_secs_f64()) as usize + 1;
            let next = next.clamp(slot + 1, slots);
            s.lost += next - slot - 1;
            slot = next;
        }
        encoder.finish()?;
        drop(encoder);
        drop(class);
        if let Some(load) = load {
            let (ran, report) = load.stop()?;
            if !ran {
                return Err("the load ended before the arm did: its numbers mean nothing".into());
            }
            s.game.push(report);
        }
        Ok(s)
    }

    /// Sleeps to within 2 ms, then spins.
    fn wait_until(due: Instant) {
        while let Some(left) = due.checked_duration_since(Instant::now()) {
            match left.checked_sub(Duration::from_millis(2)) {
                Some(long) if !long.is_zero() => std::thread::sleep(long),
                _ => std::hint::spin_loop(),
            }
        }
    }

    pub fn run(args: &[String]) -> Outcome<()> {
        let a = parse(args)?;
        println!(
            "{:?} {}x{} at {} fps from {} textures; load: {}% in frames of {} ms",
            a.codec,
            a.width,
            a.height,
            a.fps,
            if a.bgra { "BGRA" } else { "NV12" },
            a.level,
            a.game_ms
        );
        let pictures: Vec<_> = (0..4).map(|t| picture(&a, t)).collect();
        let mut all = vec![Samples::default(); a.arms.len()];
        let mut work = None;
        for round in 0..a.rounds {
            println!("round {}", round + 1);
            for step in 0..a.arms.len() {
                let i = if round % 2 == 0 {
                    step
                } else {
                    a.arms.len() - 1 - step
                };
                let s = arm(&a, &a.arms[i], &pictures, &mut work)?;
                s.print(&a.arms[i]);
                let sum = &mut all[i];
                sum.total.extend(&s.total);
                sum.send.extend(&s.send);
                sum.receive.extend(&s.receive);
                sum.lost += s.lost;
                sum.packets += s.packets;
                sum.bytes += s.bytes;
                sum.game.extend(s.game);
            }
        }
        println!("all rounds, ms");
        for (name, s) in a.arms.iter().zip(&all) {
            s.print(name);
        }
        Ok(())
    }
}

/// The load: a compute shader in a process of its own.
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
mod load {
    use core::ffi::{c_void, CStr};
    use std::io::Read;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    use rusty_nvenc::{D3d11Device, GpuProcessPriority};

    use super::Outcome;

    static STOP: AtomicBool = AtomicBool::new(false);

    /// Integer work that no compiler can shorten, and one write per thread so
    /// that it is not thrown away.
    const SHADER: &CStr = c"
        RWBuffer<uint> result : register(u0);
        [numthreads(64, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            uint x = id.x * 2654435761u + 1u;
            [loop] for (uint i = 0; i < 2048u; i++)
                x = (x * 1664525u + 1013904223u) ^ (x >> 7);
            result[id.x & 1023u] = x;
        }";

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    /// Calls the method at a position of a COM object's vtable.
    macro_rules! com {
        ($this:expr, $slot:expr, fn($($ty:ty),*) -> $ret:ty, $($arg:expr),*) => {{
            let this: *mut c_void = $this;
            let vtable = *this.cast::<*const *const c_void>();
            let f: unsafe extern "system" fn(*mut c_void $(, $ty)*) -> $ret =
                core::mem::transmute(*vtable.add($slot));
            f(this $(, $arg)*)
        }};
    }

    fn check(what: &str, code: i32) -> Outcome<()> {
        if code < 0 {
            return Err(format!("{what} failed: {code:#010x}").into());
        }
        Ok(())
    }

    /// The compiled shader, as an `ID3DBlob`.
    fn compile() -> Outcome<*mut c_void> {
        type Compile = unsafe extern "system" fn(
            *const c_void,
            usize,
            *const c_void,
            *const c_void,
            *const c_void,
            *const u8,
            *const u8,
            u32,
            u32,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> i32;
        let name: Vec<u16> = "d3dcompiler_47.dll\0".encode_utf16().collect();
        // SAFETY: a NUL-terminated name, looked for in System32 only (0x800);
        // a DLL of Windows.
        let dll = unsafe { LoadLibraryExW(name.as_ptr(), core::ptr::null_mut(), 0x800) };
        if dll.is_null() {
            return Err("d3dcompiler_47.dll was not found".into());
        }
        // SAFETY: a live module and a NUL-terminated name.
        let f = unsafe { GetProcAddress(dll, c"D3DCompile".as_ptr().cast()) };
        if f.is_null() {
            return Err("d3dcompiler_47.dll has no D3DCompile".into());
        }
        // SAFETY: the export has this signature (`d3dcompiler.h`).
        let f = unsafe { core::mem::transmute::<*mut c_void, Compile>(f) };
        let mut blob = core::ptr::null_mut();
        let null = core::ptr::null();
        // SAFETY: the source with its length, two NUL-terminated names, no
        // options; writes one pointer to a live local.
        let code = unsafe {
            f(
                SHADER.as_ptr().cast(),
                SHADER.count_bytes(),
                null,
                null,
                null,
                c"main".as_ptr().cast(),
                c"cs_5_0".as_ptr().cast(),
                0,
                0,
                &mut blob,
                core::ptr::null_mut(),
            )
        };
        check("D3DCompile", code)?;
        Ok(blob)
    }

    /// The GPU side. Its COM objects live until the process ends.
    struct Gpu {
        context: *mut c_void,
        /// One event per queued frame.
        events: [*mut c_void; 2],
        _device: D3d11Device,
    }

    impl Gpu {
        fn open() -> Outcome<Self> {
            let wrapped = D3d11Device::create()?;
            let device = wrapped.as_raw();
            let blob = compile()?;
            let mut context = core::ptr::null_mut();
            let mut shader = core::ptr::null_mut();
            let mut buffer = core::ptr::null_mut();
            let mut view = core::ptr::null_mut();
            let mut events = [core::ptr::null_mut(); 2];
            // `D3D11_BUFFER_DESC`: 4096 bytes, default usage, unordered access.
            let buffer_desc = [4096u32, 0, 0x80, 0, 0, 0];
            // `D3D11_UNORDERED_ACCESS_VIEW_DESC`: R32_UINT, a buffer, 1024
            // elements from 0, no flags.
            let view_desc = [42u32, 1, 0, 1024, 0];
            // `D3D11_QUERY_DESC`: an event.
            let query_desc = [0u32; 2];
            // SAFETY: a live `ID3D11Device`, a live blob and the positions of
            // `d3d11.h` and `d3dcommon.h`; the descriptions are live and of
            // the declared layouts; every output goes to a live local, and
            // each object is used only after its creation succeeded.
            unsafe {
                let code = com!(blob, 3, fn() -> *const c_void,);
                let size = com!(blob, 4, fn() -> usize,);
                let r = com!(
                    device,
                    18,
                    fn(*const c_void, usize, *const c_void, *mut *mut c_void) -> i32,
                    code,
                    size,
                    core::ptr::null(),
                    &mut shader
                );
                check("CreateComputeShader", r)?;
                let r = com!(
                    device,
                    3,
                    fn(*const [u32; 6], *const c_void, *mut *mut c_void) -> i32,
                    &buffer_desc,
                    core::ptr::null(),
                    &mut buffer
                );
                check("CreateBuffer", r)?;
                let r = com!(
                    device,
                    8,
                    fn(*mut c_void, *const [u32; 5], *mut *mut c_void) -> i32,
                    buffer,
                    &view_desc,
                    &mut view
                );
                check("CreateUnorderedAccessView", r)?;
                for event in &mut events {
                    let r = com!(
                        device,
                        24,
                        fn(*const [u32; 2], *mut *mut c_void) -> i32,
                        &query_desc,
                        event
                    );
                    check("CreateQuery", r)?;
                }
                com!(device, 40, fn(*mut *mut c_void) -> (), &mut context);
                com!(
                    context,
                    69,
                    fn(*mut c_void, *const c_void, u32) -> (),
                    shader,
                    core::ptr::null(),
                    0
                );
                com!(
                    context,
                    68,
                    fn(u32, u32, *const *mut c_void, *const u32) -> (),
                    0,
                    1,
                    &view,
                    core::ptr::null()
                );
            }
            Ok(Self {
                context,
                events,
                _device: wrapped,
            })
        }

        /// Queues `dispatches` of `groups` thread groups, then event `event`.
        fn draw(&self, dispatches: u32, groups: u32, event: usize) {
            // SAFETY: the live immediate context, used by this thread only,
            // with its shader and buffer bound; a live query.
            unsafe {
                for _ in 0..dispatches {
                    com!(self.context, 41, fn(u32, u32, u32) -> (), groups, 1, 1);
                }
                com!(self.context, 28, fn(*mut c_void) -> (), self.events[event]);
                com!(self.context, 111, fn() -> (),);
            }
        }

        /// Waits until the GPU has reached the event.
        fn wait(&self, event: usize) -> Outcome<()> {
            loop {
                let mut done = 0i32;
                // SAFETY: a live context and a query that was ended; writes a
                // `BOOL` to a live local.
                let r = unsafe {
                    com!(
                        self.context,
                        29,
                        fn(*mut c_void, *mut i32, u32, u32) -> i32,
                        self.events[event],
                        &mut done,
                        4,
                        0
                    )
                };
                check("GetData", r)?;
                if r == 0 {
                    return Ok(());
                }
                std::thread::yield_now();
            }
        }
    }

    /// Dispatches of about 1 ms, and as many as make a frame of `frame_ms`.
    fn calibrate(gpu: &Gpu, frame_ms: f64) -> Outcome<(u32, u32)> {
        // An idle GPU runs slowly at first: let its clocks come up.
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(500) {
            gpu.draw(4, 2048, 0);
            gpu.wait(0)?;
        }
        let mut groups = 64u32;
        loop {
            // The best of a few tries, so that somebody else's work does not
            // count as the shader's.
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                gpu.draw(4, groups, 0);
                gpu.wait(0)?;
                best = best.min(t.elapsed().as_secs_f64() * 1e3 / 4.0);
            }
            if best >= 0.7 || groups >= 32768 {
                let dispatches = (frame_ms / best).round().clamp(1.0, 100.0);
                return Ok((dispatches as u32, groups));
            }
            groups *= 2;
        }
    }

    /// `load SECONDS FRAME_MS LEVEL [DISPATCHES GROUPS]`.
    pub fn run(args: &[String]) -> Outcome<()> {
        let [seconds, frame_ms, level, work @ ..] = args else {
            return Err("load SECONDS FRAME_MS LEVEL [DISPATCHES GROUPS]".into());
        };
        let seconds = seconds.parse::<f64>()?.clamp(0.1, 20.0);
        let frame_ms = frame_ms.parse::<f64>()?.clamp(1.0, 50.0);
        let level = level.parse::<f64>()?.clamp(1.0, 100.0);
        let start = Instant::now();
        // Whatever happens to the main thread, the process ends.
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs_f64(seconds + 1.0));
            std::process::exit(3);
        });
        std::thread::spawn(|| {
            let _ = std::io::stdin().read(&mut [0]);
            STOP.store(true, Ordering::Relaxed);
        });

        let gpu = Gpu::open()?;
        let (dispatches, groups) = match work {
            [dispatches, groups] => (
                dispatches.parse::<u32>()?.clamp(1, 100),
                groups.parse::<u32>()?.clamp(1, 32768),
            ),
            _ => calibrate(&gpu, frame_ms)?,
        };
        println!(
            "ready: {dispatches} dispatches of {groups} groups a frame, process class {:?}",
            GpuProcessPriority::current()?
        );

        let begin = Instant::now();
        let mut frames = 0u32;
        while !STOP.load(Ordering::Relaxed) && start.elapsed().as_secs_f64() < seconds {
            let event = frames as usize % 2;
            if frames >= 2 {
                gpu.wait(event)?;
            }
            gpu.draw(dispatches, groups, event);
            frames += 1;
            if level < 100.0 {
                let due = f64::from(frames) * frame_ms * 100.0 / level * 1e-3;
                let ahead = due - begin.elapsed().as_secs_f64();
                if ahead > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(ahead));
                }
            }
        }
        let fps = f64::from(frames) / begin.elapsed().as_secs_f64();
        for event in 0..2.min(frames as usize) {
            gpu.wait(event)?;
        }
        println!("game {fps:.1} fps");
        Ok(())
    }
}
