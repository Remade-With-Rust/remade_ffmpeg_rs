//! A paced caller, frame by frame: how long after it was sent does each packet
//! come out, how long is the caller held up, and what does it cost the
//! processor?
//!
//! ```sh
//! # When packets come out: today's receive_packet, output delay 0, and the
//! # calls that do not hold packets back.
//! cargo run --release -p rusty_nvenc --example nvenc_delay -- --compare receive --codec h264 --bf 2
//! # What threads do while CUDA makes them wait, at an output delay.
//! cargo run --release -p rusty_nvenc --example nvenc_delay -- --compare wait --codec hevc --bf 0 --delay 0
//! ```
//!
//! | Flag | Meaning | Default |
//! |---|---|---|
//! | `--compare` | `receive`: held, held-again, delay0, delay0-again, now, within. `wait`: auto, auto-again, spin, yield, blocking | `receive` |
//! | `--codec` | `h264`, `hevc`, `av1` | `h264` |
//! | `--bf` | B-frames | 2 |
//! | `--delay` | output delay (`wait` only) | the library's |
//! | `--fps` | frames per second; 0 sends without a pause (`wait` only) | 60 |
//! | `--frames` | frames per arm and round | 120 |
//! | `--rounds` | rounds; every other one runs the arms backwards | 4 |
//! | `--input` | raw NV12 frames, 1920x1080 | made up |
//!
//! `now` calls `receive_packet_now` 6 ms before the next frame is due.
//! `within` (Windows) lets the driver's completion event wake it.
//!
//! Every arm must give the same packets (the hash of the bytes, timestamps and
//! order): the program ends with an error if one does not. The first arm runs
//! twice under two names: what separates those two is the noise.

use std::time::{Duration, Instant};

use rusty_nvenc::{Config, CudaWait, Encoder, Error, Frame, PacketRef};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

const W: usize = 1920;
const H: usize = 1080;

/// Processor cycles of the whole process so far, in millions.
#[cfg(target_os = "windows")]
fn megacycles() -> f64 {
    use core::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn QueryProcessCycleTime(process: *mut c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0u64;
    // SAFETY: the current-process pseudo-handle is always valid; the pointer
    // is to a live, writable `u64`.
    unsafe {
        QueryProcessCycleTime(GetCurrentProcess(), &mut cycles);
    }
    cycles as f64 * 1e-6
}

/// Not counted on other systems.
#[cfg(not(target_os = "windows"))]
fn megacycles() -> f64 {
    0.0
}

#[derive(Clone, Copy, PartialEq)]
enum Receive {
    Held,
    Now,
    Within,
}

#[derive(Clone)]
struct Arm {
    name: &'static str,
    receive: Receive,
    config: Config,
    /// Milliseconds from sending a frame to having its packet.
    age: Vec<f64>,
    /// Milliseconds the caller spent inside the library, per frame; for
    /// `within` without the waits.
    inside: Vec<f64>,
    megacycles: f64,
    calls: u64,
    packets: usize,
    hash: Option<u64>,
}

fn sleep_until(due: Instant) {
    let now = Instant::now();
    if due > now {
        std::thread::sleep(due - now);
    }
}

fn run(arm: &mut Arm, frames: &[Vec<u8>], count: usize, fps: f64) -> Result<(), Error> {
    let mut encoder = Encoder::new(&arm.config)?;
    let period = Duration::from_secs_f64(if fps > 0.0 { 1.0 / fps } else { 0.0 });
    let mut sent: Vec<Instant> = Vec::with_capacity(count);
    let (mut hash, mut packets) = (0xcbf2_9ce4_8422_2325u64, 0);
    let mut age = Vec::with_capacity(count);
    // Hashing waits until the clocks have been read.
    let mut streams: Vec<(Vec<u8>, u64, i64)> = Vec::with_capacity(count);
    let before = megacycles();
    let begin = Instant::now();
    for i in 0..count {
        let due = begin + period * i as u32;
        sleep_until(due);
        let frame = Frame::from_nv12(&frames[i % frames.len()], W as u32, H as u32, i as u64)?;
        let start = Instant::now();
        sent.push(start);
        encoder.send_frame(&frame)?;
        let mut inside = start.elapsed();
        let mut take = |p: PacketRef<'_>, sent: &[Instant]| {
            age.push(sent[p.frame_index as usize].elapsed().as_secs_f64() * 1e3);
            streams.push((p.data.to_vec(), p.pts, p.dts));
        };
        let next = due + period;
        if arm.receive == Receive::Now {
            sleep_until(next.checked_sub(Duration::from_millis(6)).unwrap_or(next));
        }
        loop {
            let start = Instant::now();
            let got = match arm.receive {
                Receive::Held => encoder.receive_packet_with(|p| take(p, &sent))?,
                Receive::Now => encoder.receive_packet_now_with(|p| take(p, &sent))?,
                Receive::Within => {
                    let left = next.saturating_duration_since(start);
                    let left = left.saturating_sub(Duration::from_millis(1));
                    encoder.receive_packet_within_with(left, |p| take(p, &sent))?
                }
            };
            // Waiting for the event is what this arm wants: the thread sleeps.
            if arm.receive != Receive::Within {
                inside += start.elapsed();
            }
            arm.calls += 1;
            if got.is_none() {
                break;
            }
        }
        arm.inside.push(inside.as_secs_f64() * 1e3);
    }
    arm.megacycles += megacycles() - before;
    encoder.finish()?;
    // The end of the stream says nothing about a paced caller: not timed.
    while let Some(p) = encoder.receive_packet()? {
        streams.push((p.data, p.pts, p.dts));
    }
    arm.age.append(&mut age);
    for (data, pts, dts) in &streams {
        packets += 1;
        let stamps = pts.to_le_bytes().into_iter().chain(dts.to_le_bytes());
        for b in data.iter().copied().chain(stamps) {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    arm.packets += packets;
    assert_eq!(packets, count, "{}: packets missing", arm.name);
    assert_eq!(*arm.hash.get_or_insert(hash), hash, "{}", arm.name);
    Ok(())
}

/// Moving texture and noise, NV12.
fn made_up(count: usize) -> Vec<Vec<u8>> {
    let mut seed = 0x1234_5678u32;
    (0..count)
        .map(|t| {
            (0..W * H * 3 / 2)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (((i % W + 5 * t) / 2 + i / W / 3) % 180 + 20) as u8 + (seed >> 30) as u8
                })
                .collect()
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut a: std::collections::HashMap<String, String> = Default::default();
    let mut it = std::env::args().skip(1);
    while let (Some(flag), Some(value)) = (it.next(), it.next()) {
        a.insert(flag.trim_start_matches('-').to_owned(), value);
    }
    let get = |flag: &str, or: &str| a.get(flag).cloned().unwrap_or_else(|| or.to_owned());
    let (w, h) = (W as u32, H as u32);
    let mut config = match get("codec", "h264").as_str() {
        "hevc" => Config::hevc(w, h),
        "av1" => Config::av1(w, h),
        _ => Config::h264(w, h),
    };
    config.b_frames = Some(get("bf", "2").parse()?);
    let frames: usize = get("frames", "120").parse()?;
    let rounds: usize = get("rounds", "4").parse()?;
    let fps: f64 = get("fps", "60").parse()?;
    let source = match a.get("input") {
        Some(path) => {
            let mut file = std::fs::File::open(path)?;
            let mut all = Vec::new();
            std::io::Read::read_to_end(
                &mut std::io::Read::take(&mut file, (W * H * 3 / 2 * 24) as u64),
                &mut all,
            )?;
            all.chunks_exact(W * H * 3 / 2)
                .map(<[u8]>::to_vec)
                .collect()
        }
        None => made_up(12),
    };

    let arm = |name, receive, config: &Config| Arm {
        name,
        receive,
        config: config.clone(),
        age: Vec::new(),
        inside: Vec::new(),
        megacycles: 0.0,
        calls: 0,
        packets: 0,
        hash: None,
    };
    let mut arms = if get("compare", "receive") == "wait" {
        if let Some(delay) = a.get("delay") {
            config.output_delay = Some(delay.parse()?);
        }
        let with = |name, wait| {
            let mut c = config.clone();
            c.cuda_wait = wait;
            arm(name, Receive::Held, &c)
        };
        vec![
            with("auto", CudaWait::Auto),
            with("auto-again", CudaWait::Auto),
            with("spin", CudaWait::Spin),
            with("yield", CudaWait::Yield),
            with("blocking", CudaWait::Blocking),
        ]
    } else {
        let mut none = config.clone();
        none.output_delay = Some(0);
        let mut events = config.clone();
        events.completion_events = true;
        let mut arms = vec![
            arm("held", Receive::Held, &config),
            arm("held-again", Receive::Held, &config),
            arm("delay0", Receive::Held, &none),
            arm("delay0-again", Receive::Held, &none),
            arm("now", Receive::Now, &config),
        ];
        if cfg!(target_os = "windows") {
            arms.push(arm("within", Receive::Within, &events));
        }
        arms
    };
    for round in 0..rounds {
        let mut order: Vec<usize> = (0..arms.len()).collect();
        if round % 2 == 1 {
            order.reverse();
        }
        for i in order {
            run(&mut arms[i], &source, frames, fps)?;
        }
    }
    println!(
        "{} bf {} delay {} fps {fps}: {rounds} rounds of {frames} frames",
        config.codec,
        get("bf", "2"),
        config.effective_output_delay()
    );
    println!("arm          packet after ms p50 / p99   in library ms p50 / p99   Mcycles/frame  receive calls/frame  packets  hash");
    let n = (rounds * frames) as f64;
    let first = arms[0].hash;
    let mut same = true;
    for arm in &mut arms {
        arm.age.sort_by(f64::total_cmp);
        arm.inside.sort_by(f64::total_cmp);
        let at = |v: &[f64], p: usize| v.get(v.len() * p / 100).copied().unwrap_or(f64::NAN);
        println!(
            "{:<12} {:>8.2} / {:<8.2}         {:>7.3} / {:<7.3}{}        {:>7.3}        {:>5.2}               {:>6}  {:016x}",
            arm.name,
            at(&arm.age, 50),
            at(&arm.age, 99),
            at(&arm.inside, 50),
            at(&arm.inside, 99),
            if arm.receive == Receive::Within {
                "*"
            } else {
                " "
            },
            arm.megacycles / n,
            arm.calls as f64 / n,
            arm.packets,
            arm.hash.unwrap_or(0)
        );
        same &= arm.hash == first;
    }
    if arms.iter().any(|a| a.receive == Receive::Within) {
        println!("* sending only: the receive calls, which wait for the driver, are left out");
    }
    if same {
        Ok(())
    } else {
        Err("the arms gave different packets".into())
    }
}
