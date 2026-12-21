//! Low-latency streaming configuration (issue #304's acceptance case) with
//! per-frame encode latency.
//!
//! ```sh
//! # 1080p60 HEVC, CBR 20 Mbit/s, one-frame VBV, P1, ultra low latency,
//! # infinite GOP, no B-frames, an IDR on demand every 120 frames:
//! cargo run --release -p rusty_nvenc --example nvenc_lowlat
//! cargo run --release -p rusty_nvenc --example nvenc_lowlat -- \
//!     --codec hevc --size 1920x1080 --fps 60 --bitrate 20000000 --frames 1200 \
//!     --preset p1 --idr-every 120 --out stream.hevc
//! # Your own frames (raw NV12, tightly packed), looped if shorter:
//! cargo run --release -p rusty_nvenc --example nvenc_lowlat -- --input clip.nv12 --size 1920x1080
//! ```
//!
//! The configuration is the one a game-streaming host runs: an HEVC (or
//! H.264, AV1) session with a target bitrate under CBR, a VBV buffer of one
//! frame's worth of bits, the chosen preset (P1 by default), ultra-low-latency
//! tuning, an infinite GOP, no B-frames, zero reorder delay and no output
//! delay, so every `encode` call returns its own packet. Keyframes come only
//! when asked for, through `Frame::force_keyframe`.
//!
//! Latency is measured per frame, from the moment `Encoder::encode` is called
//! with the frame (the host-memory NV12 frame, uploaded inside the call) to
//! the moment it returns the frame's packet: upload, submit, GPU encode and
//! bitstream read-back. Frame generation is outside the timed window. The
//! first `--warmup` frames are encoded and left out of the statistics.
//!
//! Printed: p50, p90, p99, p99.9 and max latency in milliseconds, the mean,
//! the frame rate the loop sustained, process CPU time per frame, the output
//! size and bitrate, the largest picture against the VBV buffer, and whether
//! every requested IDR landed on its frame. The last lines are `key=value`
//! pairs for scripts. Exit status 0 when every IDR landed where asked, 1
//! otherwise, 2 on an error. The VBV figures are reported, not enforced:
//! NVENC lets keyframes overshoot a one-frame buffer, and P pictures a few
//! per cent once the rate controller has reached the target.
//!
//! `--pace FPS` sends frames at a real frame rate (sleeping until each
//! frame's due time, as a capture loop does) instead of back to back; the GPU
//! clocks down between paced frames, so a paced run and a flat-out run
//! measure different things, and both are worth reporting. `--priority
//! high|mmcss` raises this example's own thread (Windows: `SetThreadPriority`
//! or the MMCSS "Games" task); the library never changes thread priority.
//!
//! `--texture nv12|bgra` (Windows) encodes Direct3D 11 textures in place
//! instead of frames in CPU memory. The pictures are on the GPU before the
//! clock starts, as a capture or a game leaves them. `--texture-copy 1` also
//! copies each one, on the GPU and on the clock, into a texture of the
//! encoder's own first: what a host does whose capture API lends its texture
//! only briefly. With `bgra` the pictures are the same frames converted.
//!
//! Built with `--features stage-timing`, it also prints p50/p99/max of each
//! driver stage per frame (upload, map, encode, lock, unlock, ...), from the
//! library's stage counters read before and after every frame, and the
//! remainder of the frame outside those calls.
//!
//! Not a pinned benchmark: run it on a quiet machine, several times.

use std::process::ExitCode;
use std::time::Instant;

use rusty_nvenc::{Bitrate, Codec, Config, Encoder, Error, Frame, Preset, RateControl, Tuning};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

/// A page-locked frame buffer (`--pinned 1`). `PinnedBuffer` exists only
/// where NVENC does (Linux and Windows x86-64).
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn pinned(encoder: &Encoder) -> Result<Box<dyn std::ops::DerefMut<Target = [u8]>>, Error> {
    Ok(Box::new(encoder.alloc_pinned_frame::<u8>()?))
}

/// Everywhere else the stub encoder never gets this far; refuse like it does.
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn pinned(_encoder: &Encoder) -> Result<Box<dyn std::ops::DerefMut<Target = [u8]>>, Error> {
    Err(Error::Unsupported {
        reason: "pinned frame buffers need NVENC (Linux or Windows x86-64)",
    })
}

struct Args {
    codec: Codec,
    width: u32,
    height: u32,
    fps: u32,
    bitrate: u32,
    vbv: Option<u32>,
    preset: Preset,
    tuning: Tuning,
    frames: usize,
    warmup: usize,
    idr_every: usize,
    input: Option<String>,
    out: Option<String>,
    pace: u32,
    priority: String,
    pinned: bool,
    texture: Option<String>,
    texture_copy: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: nvenc_lowlat [--codec hevc|h264|av1] [--size WxH] [--fps N] [--bitrate BPS] \
         [--vbv BITS] [--preset p1..p7] [--tune ull|ll|hq] [--frames N] [--warmup N] \
         [--idr-every N (0: never)] [--input clip.nv12] [--out stream] [--pace FPS] \
         [--priority none|high|mmcss] [--pinned 0|1] \
         [--texture nv12|bgra [--texture-copy 0|1]]"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        codec: Codec::Hevc,
        width: 1920,
        height: 1080,
        fps: 60,
        bitrate: 20_000_000,
        vbv: None,
        preset: Preset::P1,
        tuning: Tuning::UltraLowLatency,
        frames: 1200,
        warmup: 30,
        idr_every: 120,
        input: None,
        out: None,
        pace: 0,
        priority: String::from("none"),
        pinned: false,
        texture: None,
        texture_copy: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let Some(value) = it.next() else { usage() };
        let number = || value.parse::<u64>().unwrap_or_else(|_| usage());
        match flag.as_str() {
            "--codec" => {
                a.codec = match value.as_str() {
                    "hevc" => Codec::Hevc,
                    "h264" => Codec::H264,
                    "av1" => Codec::Av1,
                    _ => usage(),
                }
            }
            "--size" => {
                let (w, h) = value.split_once('x').unwrap_or_else(|| usage());
                a.width = w.parse().unwrap_or_else(|_| usage());
                a.height = h.parse().unwrap_or_else(|_| usage());
            }
            "--fps" => a.fps = number() as u32,
            "--bitrate" => a.bitrate = number() as u32,
            "--vbv" => a.vbv = Some(number() as u32),
            "--preset" => {
                a.preset = *Preset::ALL
                    .iter()
                    .find(|p| p.name() == value)
                    .unwrap_or_else(|| usage());
            }
            "--tune" => {
                a.tuning = match value.as_str() {
                    "ull" => Tuning::UltraLowLatency,
                    "ll" => Tuning::LowLatency,
                    "hq" => Tuning::HighQuality,
                    _ => usage(),
                }
            }
            "--frames" => a.frames = number() as usize,
            "--warmup" => a.warmup = number() as usize,
            "--idr-every" => a.idr_every = number() as usize,
            "--input" => a.input = Some(value),
            "--out" => a.out = Some(value),
            "--pace" => a.pace = number() as u32,
            "--priority" => a.priority = value,
            "--pinned" => a.pinned = value == "1",
            "--texture" if ["nv12", "bgra"].contains(&value.as_str()) => a.texture = Some(value),
            "--texture-copy" => a.texture_copy = value == "1",
            _ => usage(),
        }
    }
    a
}

/// The acceptance configuration of issue #304.
fn config(a: &Args) -> Config {
    let mut c = match a.codec {
        Codec::H264 => Config::h264(a.width, a.height),
        Codec::Av1 => Config::av1(a.width, a.height),
        _ => Config::hevc(a.width, a.height),
    };
    c.frame_rate = (a.fps, 1);
    c.preset = a.preset;
    c.tuning = a.tuning;
    let mut b = Bitrate::new(a.bitrate);
    b.vbv_buffer_size = a.vbv.or_else(|| b.one_frame_vbv(c.frame_rate));
    c.rate_control = RateControl::Cbr(b);
    c.gop_length = Some(Config::INFINITE_GOP);
    c.b_frames = Some(0);
    c.zero_reorder_delay = Some(true);
    c.output_delay = Some(0);
    c
}

/// A few synthetic NV12 frames with motion and texture, cycled: a moving
/// gradient, a moving block and noise, so the encoder has real work.
fn synthetic(w: usize, h: usize, count: usize) -> Vec<Vec<u8>> {
    let mut seed = 0x9e37_79b9u32;
    (0..count)
        .map(|t| {
            let mut f = vec![0u8; w * h * 3 / 2];
            for y in 0..h {
                for x in 0..w {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let mut v = ((x + 7 * t) / 3 + (y + 3 * t) / 5) as u8;
                    let bx = (w / 4 + 11 * t) % (w - 128).max(1);
                    let by = (h / 3 + 5 * t) % (h - 128).max(1);
                    if (bx..bx + 128).contains(&x) && (by..by + 128).contains(&y) {
                        v = 230 - ((x - bx) ^ (y - by)) as u8;
                    }
                    f[y * w + x] = v.wrapping_add((seed >> 28) as u8).clamp(16, 235);
                }
            }
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    f[w * h + y * w + 2 * x] = (100 + (x + 2 * t) / 6) as u8;
                    f[w * h + y * w + 2 * x + 1] = (150 - (y + t) / 6) as u8;
                }
            }
            f
        })
        .collect()
}

/// Process CPU time (user + kernel) in seconds.
#[cfg(target_os = "windows")]
fn cpu_seconds() -> f64 {
    use core::ffi::c_void;
    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = Default::default();
    // SAFETY: the current-process pseudo-handle is always valid; the four
    // pointers are to live, writable FILETIME-shaped locals.
    unsafe {
        GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u);
    }
    let t = |f: FileTime| (u64::from(f.high) << 32 | u64::from(f.low)) as f64 * 1e-7;
    t(k) + t(u)
}

/// Process CPU time (user + system) in seconds.
#[cfg(target_os = "linux")]
fn cpu_seconds() -> f64 {
    // Fields 14 and 15 of /proc/self/stat, in clock ticks (100 per second
    // on every Linux x86-64 kernel built with the default USER_HZ).
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| {
            let rest = &s[s.rfind(')')? + 2..];
            let f: Vec<&str> = rest.split_whitespace().collect();
            let ticks: f64 = f.get(11)?.parse::<f64>().ok()? + f.get(12)?.parse::<f64>().ok()?;
            Some(ticks / 100.0)
        })
        .unwrap_or(0.0)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn cpu_seconds() -> f64 {
    0.0
}

/// Raises the calling thread's scheduling priority, for this example only.
/// Returns what was done.
#[cfg(target_os = "windows")]
fn raise_priority(how: &str) -> &'static str {
    use core::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        fn LoadLibraryW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
    match how {
        "high" => {
            // THREAD_PRIORITY_HIGHEST.
            // SAFETY: the pseudo-handle of the current thread is always valid.
            let ok = unsafe { SetThreadPriority(GetCurrentThread(), 2) };
            if ok != 0 {
                "thread priority highest"
            } else {
                "SetThreadPriority failed"
            }
        }
        "mmcss" => {
            let dll: Vec<u16> = "avrt.dll\0".encode_utf16().collect();
            // SAFETY: a NUL-terminated UTF-16 name; avrt.dll is a system DLL.
            let module = unsafe { LoadLibraryW(dll.as_ptr()) };
            if module.is_null() {
                return "avrt.dll not found";
            }
            // SAFETY: a NUL-terminated name, a live module handle.
            let f =
                unsafe { GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr().cast()) };
            if f.is_null() {
                return "AvSetMmThreadCharacteristicsW not found";
            }
            // SAFETY: the export has this signature (avrt.h): HANDLE
            // AvSetMmThreadCharacteristicsW(LPCWSTR TaskName, LPDWORD TaskIndex).
            let set: unsafe extern "system" fn(*const u16, *mut u32) -> *mut c_void =
                unsafe { core::mem::transmute(f) };
            let task: Vec<u16> = "Games\0".encode_utf16().collect();
            let mut index = 0u32;
            // SAFETY: a NUL-terminated task name and a live out-parameter.
            let handle = unsafe { set(task.as_ptr(), &mut index) };
            if handle.is_null() {
                "MMCSS registration failed"
            } else {
                "MMCSS task Games"
            }
        }
        _ => "default priority",
    }
}

#[cfg(not(target_os = "windows"))]
fn raise_priority(how: &str) -> &'static str {
    match how {
        "none" => "default priority",
        _ => "priority hints are Windows-only here; default priority",
    }
}

/// Waits until `due`: sleeps to within 2 ms of it (the OS sleep is coarse),
/// then spins.
fn wait_until(due: Instant) {
    loop {
        let now = Instant::now();
        if now >= due {
            return;
        }
        let left = due - now;
        if left > std::time::Duration::from_millis(2) {
            std::thread::sleep(left - std::time::Duration::from_millis(2));
        } else {
            std::hint::spin_loop();
        }
    }
}

/// Per-frame driver-stage times, from the library's stage counters.
#[cfg(feature = "stage-timing")]
struct Stages {
    names: Vec<&'static str>,
    before: Vec<(u64, u64)>,
    /// One row per stage: milliseconds per measured frame.
    ms: Vec<Vec<f64>>,
    calls: Vec<u64>,
    other: Vec<f64>,
}

#[cfg(feature = "stage-timing")]
impl Stages {
    fn new() -> Self {
        let snap = rusty_nvenc::probe::snapshot();
        Self {
            names: snap.iter().map(|s| s.0).collect(),
            before: vec![(0, 0); snap.len()],
            ms: vec![Vec::new(); snap.len()],
            calls: vec![0; snap.len()],
            other: Vec::new(),
        }
    }
    fn start(&mut self) {
        for (b, s) in self.before.iter_mut().zip(rusty_nvenc::probe::snapshot()) {
            *b = (s.1, s.2);
        }
    }
    fn stop(&mut self, keep: bool, frame_ms: f64) {
        let snap = rusty_nvenc::probe::snapshot();
        if !keep {
            return;
        }
        let mut sum = 0.0;
        for (i, s) in snap.iter().enumerate() {
            let ms = (s.2 - self.before[i].1) as f64 * 1e-6;
            sum += ms;
            self.ms[i].push(ms);
            self.calls[i] += s.1 - self.before[i].0;
        }
        self.other.push(frame_ms - sum);
    }
    fn print(&self) {
        let n = self.other.len().max(1) as f64;
        println!("per-frame stages, ms (calls per frame): p50 / p99 / max");
        let row = |name: &str, calls: f64, v: &[f64]| {
            let mut s = v.to_vec();
            s.sort_by(f64::total_cmp);
            println!(
                "  {name:<13} ({calls:.2})  {:.3} / {:.3} / {:.3}",
                percentile(&s, 50.0),
                percentile(&s, 99.0),
                s.last().copied().unwrap_or(0.0)
            );
            let key = name.replace(' ', "_");
            println!("stage_{key}_p50_ms={:.4}", percentile(&s, 50.0));
            println!("stage_{key}_p99_ms={:.4}", percentile(&s, 99.0));
            println!("stage_{key}_max_ms={:.4}", s.last().copied().unwrap_or(0.0));
        };
        for (i, name) in self.names.iter().enumerate() {
            if self.calls[i] > 0 {
                row(name, self.calls[i] as f64 / n, &self.ms[i]);
            }
        }
        row("other", 0.0, &self.other);
        let calls: u64 = self.calls.iter().sum();
        println!("driver_calls_per_frame={:.2}", calls as f64 / n);
    }
}

#[cfg(not(feature = "stage-timing"))]
struct Stages;

#[cfg(not(feature = "stage-timing"))]
impl Stages {
    fn new() -> Self {
        Self
    }
    fn start(&mut self) {}
    fn stop(&mut self, _keep: bool, _frame_ms: f64) {}
    fn print(&self) {}
}

/// The frames as textures on the GPU (`--texture`).
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
struct Textures {
    frames: Vec<rusty_nvenc::D3d11Texture>,
    /// The encoder's own texture, for `--texture-copy 1`.
    own: Option<rusty_nvenc::D3d11Texture>,
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
impl Textures {
    fn open(a: &Args, cfg: &mut Config, source: &[Vec<u8>]) -> Result<(Self, Encoder), Error> {
        use rusty_nvenc::{D3d11Device, PixelFormat};
        let (w, h) = (a.width as usize, a.height as usize);
        let bgra = a.texture.as_deref() == Some("bgra");
        if bgra {
            cfg.pixel_format = PixelFormat::Bgra8;
        }
        let device = D3d11Device::create()?;
        let encoder = Encoder::with_d3d11(cfg, &device)?;
        let new = || device.create_texture(cfg.pixel_format, a.width, a.height);
        // As many as the encoder remembers, less its own.
        let frames = source.iter().take(Encoder::MAX_TEXTURES - 1);
        let frames = frames
            .map(|f| {
                let t = new()?;
                if bgra {
                    t.write(&to_bgra(f, w, h), w * 4)?;
                } else {
                    t.write(f, w)?;
                }
                Ok(t)
            })
            .collect::<Result<_, Error>>()?;
        let own = if a.texture_copy { Some(new()?) } else { None };
        Ok((Self { frames, own }, encoder))
    }

    fn encode(
        &self,
        encoder: &mut Encoder,
        i: usize,
        force: bool,
    ) -> Result<Option<rusty_nvenc::Packet>, Error> {
        let mut texture = &self.frames[i % self.frames.len()];
        if let Some(own) = &self.own {
            own.copy_from(texture)?;
            texture = own;
        }
        let mut frame = rusty_nvenc::TextureFrame::new(texture, i as u64);
        frame.duration = 1;
        frame.force_keyframe = force;
        encoder.encode_texture(&frame)
    }
}

/// NV12 (BT.601, limited range) to BGRA.
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
fn to_bgra(f: &[u8], w: usize, h: usize) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let at = w * h + y / 2 * w + x / 2 * 2;
            let l = 1.164 * (f32::from(f[i]) - 16.0);
            let (cb, cr) = (f32::from(f[at]) - 128.0, f32::from(f[at + 1]) - 128.0);
            let (r, g, b) = (l + 1.596 * cr, l - 0.392 * cb - 0.813 * cr, l + 2.017 * cb);
            [b as u8, g as u8, r as u8, 255]
        })
        .collect()
}

#[cfg(not(all(target_arch = "x86_64", target_os = "windows")))]
struct Textures;

#[cfg(not(all(target_arch = "x86_64", target_os = "windows")))]
impl Textures {
    fn open(_: &Args, _: &mut Config, _: &[Vec<u8>]) -> Result<(Self, Encoder), Error> {
        Err(Error::Unsupported {
            reason: "textures need Windows x86-64",
        })
    }
    fn encode(
        &self,
        _: &mut Encoder,
        _: usize,
        _: bool,
    ) -> Result<Option<rusty_nvenc::Packet>, Error> {
        Ok(None)
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = (p / 100.0 * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

fn run(a: &Args) -> Result<bool, Error> {
    let mut cfg = config(a);
    let (w, h) = (a.width as usize, a.height as usize);
    let frame_bytes = w * h * 3 / 2;
    let source: Vec<Vec<u8>> = match &a.input {
        Some(path) => {
            let data = std::fs::read(path).map_err(|_| Error::InvalidFrame {
                reason: "cannot read the input file",
            })?;
            let frames: Vec<Vec<u8>> = data.chunks_exact(frame_bytes).map(<[u8]>::to_vec).collect();
            if frames.is_empty() {
                return Err(Error::InvalidFrame {
                    reason: "the input file holds no whole NV12 frame of this size",
                });
            }
            frames
        }
        None => synthetic(w, h, 16),
    };
    let vbv = cfg.rate_control.bitrate().and_then(|b| b.vbv_buffer_size);
    println!(
        "config: {} {}x{} @ {} fps, CBR {} bit/s, VBV {} bits, preset {}, tuning {:?}, infinite GOP, \
         no B-frames, zero reorder delay, output delay 0; IDR every {} frames; {} frames + {} warm-up; {}",
        cfg.codec,
        a.width,
        a.height,
        a.fps,
        a.bitrate,
        vbv.map_or_else(|| "default".to_owned(), |v| v.to_string()),
        a.preset.name(),
        a.tuning,
        a.idr_every,
        a.frames,
        a.warmup,
        a.input.as_deref().unwrap_or("synthetic frames")
    );

    println!(
        "pacing: {}; {}",
        if a.pace > 0 {
            format!("{} fps", a.pace)
        } else {
            String::from("flat out")
        },
        raise_priority(&a.priority)
    );
    let (textures, mut encoder) = match &a.texture {
        Some(kind) => {
            println!("input: {kind} textures, GPU copy first: {}", a.texture_copy);
            let (t, e) = Textures::open(a, &mut cfg, &source)?;
            (Some(t), e)
        }
        None => (None, Encoder::new(&cfg)?),
    };
    let mut stages = Stages::new();
    // `--pinned 1`: each frame is copied (outside the timed window, as a
    // capture would write it) into one page-locked buffer and sent from there.
    let mut pinned_buf = if a.pinned {
        Some(pinned(&encoder)?)
    } else {
        None
    };
    let period = (a.pace > 0).then(|| std::time::Duration::from_secs_f64(1.0 / f64::from(a.pace)));
    let mut due = Instant::now();
    let mut out = a.out.as_ref().map(|_| Vec::<u8>::new());
    let total = a.warmup + a.frames;
    let mut latency_ms = Vec::with_capacity(a.frames);
    // The same, for the pictures that are not keyframes: an IDR is several
    // times larger and slower, so it alone can set the p99.
    let mut inter_ms = Vec::with_capacity(a.frames);
    let (mut bytes, mut max_bits, mut max_inter_bits, mut over) = (0u64, 0u64, 0u64, 0usize);
    let (mut asked, mut landed, mut extra_keys) = (0usize, 0usize, 0usize);
    let mut cpu_start = 0.0;
    let mut wall_start = Instant::now();
    for i in 0..total {
        if i == a.warmup {
            cpu_start = cpu_seconds();
            wall_start = Instant::now();
        }
        let mut raw: &[u8] = &source[i % source.len()];
        if let Some(buffer) = pinned_buf.as_deref_mut() {
            buffer.copy_from_slice(raw);
            raw = &**buffer;
        }
        let mut frame = Frame::from_nv12(raw, a.width, a.height, i as u64)?;
        frame.duration = 1;
        let force = a.idr_every > 0 && i > 0 && i % a.idr_every == 0;
        frame.force_keyframe = force;
        if let Some(period) = period {
            wait_until(due);
            // A late frame does not make the next ones run back to back.
            due = (due + period).max(Instant::now());
        }
        stages.start();
        let t0 = Instant::now();
        let packet = match &textures {
            Some(t) => t.encode(&mut encoder, i, force)?,
            None => encoder.encode(&frame)?,
        };
        let elapsed = t0.elapsed();
        stages.stop(i >= a.warmup, elapsed.as_secs_f64() * 1e3);
        let Some(packet) = packet else {
            return Err(Error::InvalidCall {
                reason: "no packet came back for a frame with output delay 0",
            });
        };
        if packet.frame_index as usize != i {
            return Err(Error::InvalidCall {
                reason: "a packet came back for another frame than the one sent",
            });
        }
        if i >= a.warmup {
            latency_ms.push(elapsed.as_secs_f64() * 1e3);
            if !packet.keyframe {
                inter_ms.push(elapsed.as_secs_f64() * 1e3);
            }
            let bits = packet.data.len() as u64 * 8;
            bytes += packet.data.len() as u64;
            max_bits = max_bits.max(bits);
            if !packet.keyframe {
                max_inter_bits = max_inter_bits.max(bits);
                if vbv.is_some_and(|v| bits > u64::from(v)) {
                    over += 1;
                }
            }
        }
        if force {
            asked += 1;
            landed += usize::from(packet.keyframe);
        } else if packet.keyframe && i > 0 {
            extra_keys += 1;
        }
        if let Some(out) = out.as_mut() {
            out.extend_from_slice(&packet.data);
        }
        encoder.recycle_packet(packet);
    }
    let wall = wall_start.elapsed().as_secs_f64();
    let cpu = cpu_seconds() - cpu_start;
    encoder.finish()?;
    while encoder.receive_packet()?.is_some() {}
    if let (Some(path), Some(data)) = (&a.out, &out) {
        std::fs::write(path, data).map_err(|_| Error::InvalidCall {
            reason: "cannot write the output file",
        })?;
        println!("wrote {} bytes to {path}", data.len());
    }

    let mut sorted = latency_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len().max(1) as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    let (p50, p90, p99, p999) = (
        percentile(&sorted, 50.0),
        percentile(&sorted, 90.0),
        percentile(&sorted, 99.0),
        percentile(&sorted, 99.9),
    );
    let max = sorted.last().copied().unwrap_or(0.0);
    let seconds = a.frames as f64 / f64::from(a.fps);
    let bitrate = bytes as f64 * 8.0 / seconds;
    println!(
        "latency per frame, ms: p50 {p50:.3}  p90 {p90:.3}  p99 {p99:.3}  p99.9 {p999:.3}  max {max:.3}  mean {mean:.3}"
    );
    println!(
        "loop: {:.1} fps sustained ({:.3} ms per frame wall), CPU {:.3} ms per frame",
        a.frames as f64 / wall,
        wall * 1e3 / n,
        cpu * 1e3 / n
    );
    println!(
        "output: {bytes} bytes, {bitrate:.0} bit/s ({:+.1}% of target); largest picture {max_bits} bits, largest non-key {max_inter_bits} bits{}",
        100.0 * (bitrate / f64::from(a.bitrate) - 1.0),
        vbv.map_or_else(String::new, |v| format!(
            " (VBV {v}: {:.3} and {:.3} of it, {over} non-key pictures over)",
            max_bits as f64 / f64::from(v),
            max_inter_bits as f64 / f64::from(v)
        ))
    );
    println!("keyframes: {landed} of {asked} requested IDRs landed on their frame, {extra_keys} unrequested");
    inter_ms.sort_by(f64::total_cmp);
    println!(
        "non-key pictures only, ms: p50 {:.3}  p99 {:.3}  max {:.3}",
        percentile(&inter_ms, 50.0),
        percentile(&inter_ms, 99.0),
        inter_ms.last().copied().unwrap_or(0.0)
    );
    println!("inter_p50_ms={:.4}", percentile(&inter_ms, 50.0));
    println!("inter_p99_ms={:.4}", percentile(&inter_ms, 99.0));
    println!(
        "inter_max_ms={:.4}",
        inter_ms.last().copied().unwrap_or(0.0)
    );
    stages.print();
    println!("latency_p50_ms={p50:.4}");
    println!("latency_p99_ms={p99:.4}");
    println!("latency_max_ms={max:.4}");
    println!("latency_mean_ms={mean:.4}");
    println!("cpu_ms_per_frame={:.4}", cpu * 1e3 / n);
    println!("bitrate={bitrate:.0}");
    println!("max_frame_bits={max_bits}");
    println!("max_inter_frame_bits={max_inter_bits}");
    println!("vbv_over={over}");
    println!("idr_requested={asked}");
    println!("idr_landed={landed}");
    Ok(landed == asked)
}

fn main() -> ExitCode {
    let args = parse_args();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}
