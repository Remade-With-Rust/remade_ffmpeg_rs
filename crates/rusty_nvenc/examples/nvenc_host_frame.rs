//! Encodes raw planar 4:2:0 or BGRA pictures from CPU memory as they are,
//! with no conversion in front of the encoder.
//!
//! ```sh
//! ffmpeg -i clip.mp4 -frames:v 120 -pix_fmt yuv420p -f rawvideo clip.yuv
//! cargo run -p rusty_nvenc --example nvenc_host_frame -- yuv420p hevc clip.yuv 1920x1080 out.hevc
//! ffmpeg -i clip.mp4 -frames:v 120 -pix_fmt bgra -f rawvideo clip.bgra
//! cargo run -p rusty_nvenc --example nvenc_host_frame -- bgra h264 clip.bgra 1920x1080 out.h264
//! ```
//!
//! Constant QP 27 (AV1: 100), preset P4, a keyframe every 30 frames.
//! `tools/nvenc/host_frame_vs_ffmpeg.sh` compares the streams with FFmpeg's.
//!
//! `--time` measures instead, for `yuv420p`:
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_host_frame -- yuv420p hevc clip.yuv 1920x1080 - --time
//! ```
//!
//! It compares two callers without this input, who must interleave the chroma
//! and send NV12, with sending the planes:
//!
//! - `plain`: copies the luma into one NV12 buffer and interleaves the chroma
//!   behind it, a byte pair at a time;
//! - `chunked`: lends the encoder the luma where it is, and interleaves in
//!   blocks of fixed size, which compilers turn into SIMD.
//!
//! It prints the wall time and the CPU time of the process per frame, over
//! about a minute, in rounds that run forwards and backwards. `chunked` runs
//! twice in every round; the distance between the two is the noise. All arms
//! must give the same packets and bytes. It runs only from where
//! `cargo build --release` puts it: other profiles slow the callers' loops
//! down and flatter the planes.

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use rusty_nvenc::{Config, Encoder, Frame, HostFrame, PixelFormat, Preset, Profile, RateControl};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Outcome<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [format, codec, input, size, output, rest @ ..] = &args[..] else {
        return Err(
            "usage: nvenc_host_frame yuv420p|bgra h264|hevc|av1 IN WxH OUT [--time]".into(),
        );
    };
    let (w, h) = size.split_once('x').ok_or("the size is WxH")?;
    let (width, height): (u32, u32) = (w.parse()?, h.parse()?);
    let mut config = match codec.as_str() {
        "h264" => Config::h264(width, height),
        "hevc" => Config::hevc(width, height),
        "av1" => Config::av1(width, height),
        _ => return Err("the codec is h264, hevc or av1".into()),
    };
    config.pixel_format = match format.as_str() {
        "yuv420p" => PixelFormat::Yuv420p,
        "bgra" => PixelFormat::Bgra8,
        _ => return Err("the format is yuv420p or bgra".into()),
    };
    config.preset = Preset::P4;
    config.rate_control = RateControl::const_qp(if codec == "av1" { 100 } else { 27 });
    config.gop_length = Some(30);
    config.b_frames = Some(0);
    // What FFmpeg always asks for (see tools/nvenc/gate.sh).
    match codec.as_str() {
        "h264" => {
            config.profile = Profile::H264Main;
            config.h264.picture_timing_sei = Some(true);
            config.h264.slices = Some(1);
            config.h264.bitstream_restriction = Some(true);
        }
        "hevc" => {
            config.profile = Profile::HevcMain;
            config.hevc.picture_timing_sei = Some(true);
            config.hevc.slices = Some(1);
        }
        _ => {}
    }

    let pixels = width as usize * height as usize;
    let picture = match config.pixel_format {
        PixelFormat::Bgra8 => pixels * 4,
        _ => pixels * 3 / 2,
    };
    let data = std::fs::read(input)?;
    if rest.iter().any(|a| a == "--time") {
        return time(&config, &data, picture);
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(output)?);
    let mut encoder = Encoder::new(&config)?;
    for (i, raw) in data.chunks_exact(picture).enumerate() {
        let frame = HostFrame::from_packed(config.pixel_format, raw, width, height, i as u64)?;
        if let Some(packet) = encoder.encode_host_frame(&frame)? {
            out.write_all(&packet.data)?;
            encoder.recycle_packet(packet);
        }
    }
    encoder.finish()?;
    while let Some(packet) = encoder.receive_packet()? {
        out.write_all(&packet.data)?;
    }
    println!("{} frames", encoder.packets_received());
    Ok(())
}

/// Process CPU time (user + kernel) in seconds.
#[cfg(target_os = "windows")]
fn cpu_seconds() -> f64 {
    use core::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut [u32; 2],
            exit: *mut [u32; 2],
            kernel: *mut [u32; 2],
            user: *mut [u32; 2],
        ) -> i32;
    }
    let mut times = [[0u32; 2]; 4];
    let [creation, exit, kernel, user] = &mut times;
    // SAFETY: the current-process pseudo-handle is always valid; the four
    // pointers are to live, writable locals with a `FILETIME`'s layout.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), creation, exit, kernel, user) };
    assert!(ok != 0, "GetProcessTimes failed");
    let t = |f: [u32; 2]| (u64::from(f[1]) << 32 | u64::from(f[0])) as f64 * 1e-7;
    t(times[2]) + t(times[3])
}

/// Process CPU time (user + system) in seconds: fields 14 and 15 of
/// /proc/self/stat, in ticks of 10 ms.
#[cfg(not(target_os = "windows"))]
fn cpu_seconds() -> f64 {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("/proc/self/stat");
    let rest = &stat[stat.rfind(')').expect("a name") + 2..];
    let ticks = rest.split_whitespace().skip(11).take(2);
    ticks.map(|t| t.parse::<f64>().expect("ticks")).sum::<f64>() / 100.0
}

/// The step of [`cpu_seconds`], seen by keeping the CPU busy.
fn cpu_step() -> f64 {
    let next = |from: f64| loop {
        let now = cpu_seconds();
        if now > from {
            break now;
        }
    };
    let first = next(cpu_seconds());
    (0..4)
        .scan(first, |last, _| {
            let now = next(*last);
            Some(now - std::mem::replace(last, now))
        })
        .fold(f64::MAX, f64::min)
}

#[derive(Clone, Copy, Default)]
struct Sample {
    wall: f64,
    cpu: f64,
    packets: usize,
    bytes: usize,
}

/// What the application does with its three planes.
#[derive(Clone, Copy, PartialEq)]
enum Caller {
    Plain,
    Chunked,
    Planes,
}

/// Interleaves 32 pairs at a time.
fn interleave(u: &[u8], v: &[u8], uv: &mut [u8]) {
    const N: usize = 32;
    let whole = u.len() / N * N;
    let (blocks, rest) = uv.split_at_mut(2 * whole);
    let planes = u.chunks_exact(N).zip(v.chunks_exact(N));
    for (out, (u, v)) in blocks.chunks_exact_mut(2 * N).zip(planes) {
        let out: &mut [u8; 2 * N] = out.try_into().expect("a block");
        let u: &[u8; N] = u.try_into().expect("a block");
        let v: &[u8; N] = v.try_into().expect("a block");
        for i in 0..N {
            out[2 * i] = u[i];
            out[2 * i + 1] = v[i];
        }
    }
    for (pair, (u, v)) in rest
        .chunks_exact_mut(2)
        .zip(u[whole..].iter().zip(&v[whole..]))
    {
        pair.copy_from_slice(&[*u, *v]);
    }
}

/// Encodes `frames` frames of the looped clip as `caller` does.
fn sample(
    caller: Caller,
    planar: &Config,
    data: &[u8],
    picture: usize,
    frames: usize,
) -> Outcome<Sample> {
    let mut config = planar.clone();
    if caller != Caller::Planes {
        config.pixel_format = PixelFormat::Nv12;
    }
    let config = &config;
    let (width, height) = (config.width, config.height);
    let mut encoder = Encoder::new(config)?;
    let mut scratch = vec![0u8; picture];
    let luma = picture / 3 * 2;
    let mut s = Sample::default();
    let (cpu, start) = (cpu_seconds(), Instant::now());
    for (i, raw) in data.chunks_exact(picture).cycle().take(frames).enumerate() {
        let (y, c) = raw.split_at(luma);
        let (u, v) = c.split_at(luma / 4);
        let packet = match caller {
            Caller::Planes => {
                let f = HostFrame::from_packed(PixelFormat::Yuv420p, raw, width, height, i as u64)?;
                encoder.encode_host_frame(&f)?
            }
            Caller::Plain => {
                scratch[..luma].copy_from_slice(y);
                let pairs = scratch[luma..].chunks_exact_mut(2);
                for (pair, (u, v)) in pairs.zip(u.iter().zip(v)) {
                    pair.copy_from_slice(&[*u, *v]);
                }
                encoder.encode(&Frame::from_nv12(&scratch, width, height, i as u64)?)?
            }
            Caller::Chunked => {
                interleave(u, v, &mut scratch[luma..]);
                let mut f = Frame::from_nv12(raw, width, height, i as u64)?;
                f.uv = &scratch[luma..];
                encoder.encode(&f)?
            }
        };
        if let Some(p) = packet {
            s.packets += 1;
            s.bytes += p.data.len();
            encoder.recycle_packet(p);
        }
    }
    encoder.finish()?;
    while let Some(p) = encoder.receive_packet()? {
        s.packets += 1;
        s.bytes += p.data.len();
    }
    s.wall = start.elapsed().as_secs_f64();
    s.cpu = cpu_seconds() - cpu;
    Ok(s)
}

/// The three callers, and one of them again, round after round.
fn time(planar: &Config, data: &[u8], picture: usize) -> Outcome<()> {
    const ROUNDS: usize = 6;
    const SECONDS: f64 = 55.0;
    // A program cannot ask for its optimization level, but cargo puts each
    // profile's programs in a directory of its own.
    let exe = std::env::current_exe()?;
    let released = exe
        .parent()
        .is_some_and(|d| d.ends_with("release/examples"));
    if cfg!(debug_assertions) || !released {
        return Err(format!(
            "--time runs only from cargo's release/examples directory (cargo run --release), not as {}",
            exe.display()
        )
        .into());
    }
    println!("release build: {}", exe.display());
    if planar.pixel_format != PixelFormat::Yuv420p {
        return Err("--time compares yuv420p with nv12".into());
    }
    if data.len() < picture {
        return Err("the clip has no whole picture".into());
    }
    let mut planar = planar.clone();
    planar.preset = Preset::P1;
    let arms = [
        ("plain", Caller::Plain),
        ("chunked", Caller::Chunked),
        ("yuv420p", Caller::Planes),
        ("chunked again", Caller::Chunked),
    ];
    let step = cpu_step();
    println!("the CPU clock moves in steps of {:.1} ms", step * 1e3);
    // How many frames fill the time; the first run also warms everything up.
    sample(Caller::Plain, &planar, data, picture, 60)?;
    let pace = sample(Caller::Plain, &planar, data, picture, 120)?.wall / 120.0;
    let frames = (SECONDS / (ROUNDS * arms.len()) as f64 / pace).clamp(60.0, 20_000.0) as usize;
    println!("{ROUNDS} rounds of {} arms of {frames} frames", arms.len());

    let mut total = [Sample::default(); 4];
    let mut expected = None;
    for round in 0..ROUNDS {
        for turn in 0..arms.len() {
            let arm = if round % 2 == 0 {
                turn
            } else {
                arms.len() - 1 - turn
            };
            let s = sample(arms[arm].1, &planar, data, picture, frames)?;
            println!(
                "round {round} {:<13} {:.4} ms wall, {:.4} ms CPU per frame, {} packets, {} bytes",
                arms[arm].0,
                s.wall * 1e3 / frames as f64,
                s.cpu * 1e3 / frames as f64,
                s.packets,
                s.bytes
            );
            if s.packets != frames || *expected.get_or_insert(s.bytes) != s.bytes {
                return Err("the arms did different work: the times mean nothing".into());
            }
            total[arm].wall += s.wall;
            total[arm].cpu += s.cpu;
        }
    }
    let all = (frames * ROUNDS) as f64;
    println!("all rounds, {} frames per arm", frames * ROUNDS);
    for ((name, _), s) in arms.iter().zip(&total) {
        println!(
            "{name:<13} {:.4} ms wall, {:.4} ms CPU per frame ({:.2} s CPU, {:.0} clock steps)",
            s.wall * 1e3 / all,
            s.cpu * 1e3 / all,
            s.cpu,
            s.cpu / step
        );
    }
    // Each run can be off by one step at most.
    let least = total.iter().map(|s| s.cpu).fold(f64::MAX, f64::min);
    let off = ROUNDS as f64 * step / least;
    println!(
        "the clock's steps are at most {:.1}% of an arm's CPU time",
        off * 100.0
    );
    if off > 0.05 {
        return Err("too little CPU time for this clock: use a larger picture".into());
    }
    Ok(())
}
