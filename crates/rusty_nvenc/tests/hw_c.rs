//! Hardware tests of host cost and packet delay: the CUDA wait policy, the
//! driver calls of a start, and packets collected without the output delay.
//!
//! `#[ignore]`d like the other hardware tests. Run with
//!
//! ```sh
//! cargo test -p rusty_nvenc --features stage-timing,fault-injection --test hw_c -- --ignored --test-threads 1 --nocapture
//! ```

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::sync::Arc;
use std::time::Duration;

use rusty_nvenc::{
    Bitrate, Codec, Config, CudaContext, CudaWait, Driver, Encoder, Error, Frame, Packet,
    PixelFormat, Preset, RateControl, Session, Tuning, WatchedEncoder,
};

const W: u32 = 1280;
const H: u32 = 720;

fn config(codec: Codec) -> Config {
    match codec {
        Codec::H264 => Config::h264(W, H),
        Codec::Hevc => Config::hevc(W, H),
        _ => Config::av1(W, H),
    }
}

/// Moving texture with noise: every picture is work, and none is small.
fn clip(frames: usize) -> Vec<Vec<u8>> {
    let (w, h) = (W as usize, H as usize);
    let mut seed = 0x1234_5678u32;
    (0..frames)
        .map(|t| {
            (0..w * h * 3 / 2)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let (x, y) = (i % w, i / w);
                    (((x + 5 * t) / 2 + y / 3) % 180 + 20) as u8 + (seed >> 29) as u8
                })
                .collect()
        })
        .collect()
}

/// Everything a caller sees of a packet. The timestamps count in tens, so
/// that a wrong one cannot look right.
type Seen = (Vec<u8>, u64, i64, u32);

fn seen(p: Packet) -> Seen {
    (p.data, p.pts, p.dts, p.frame_index)
}

fn frame(data: &[u8], i: usize) -> Frame<'_> {
    let mut f = Frame::from_nv12(data, W, H, 10 * i as u64).expect("frame");
    f.duration = 10;
    f
}

/// The packets as [`Encoder::receive_packet`] gives them, and for each the
/// number of frames that had been sent when it came out.
fn as_today(c: &Config, clip: &[Vec<u8>]) -> (Vec<Seen>, Vec<usize>) {
    let mut e = Encoder::new(c).expect("encoder");
    let (mut out, mut at) = (Vec::new(), Vec::new());
    for (i, data) in clip.iter().enumerate() {
        e.send_frame(&frame(data, i)).expect("send");
        while let Some(p) = e.receive_packet().expect("receive") {
            out.push(seen(p));
            at.push(i + 1);
        }
    }
    e.finish().expect("finish");
    while let Some(p) = e.receive_packet().expect("receive") {
        out.push(seen(p));
        at.push(clip.len());
    }
    (out, at)
}

/// The configuration with nothing held back.
fn undelayed(c: &Config) -> Config {
    let mut c = c.clone();
    c.output_delay = Some(0);
    c
}

fn same(what: &str, out: &[Seen], today: &[Seen]) {
    let mut bad = 0;
    for (i, (a, b)) in out.iter().zip(today).enumerate() {
        if a != b {
            bad += 1;
            let at = a.0.iter().zip(&b.0).position(|(x, y)| x != y);
            let n = a.0.iter().zip(&b.0).filter(|(x, y)| x != y).count();
            let zeros = a.0.iter().rev().take_while(|&&x| x == 0).count();
            println!(
                "{what}: packet {i}: {} bytes for {}, first at {at:?}, {n} differ, {zeros} zeros at the end, {:?} for {:?}",
                a.0.len(), b.0.len(), (a.1, a.2, a.3), (b.1, b.2, b.3)
            );
        }
    }
    assert!(
        bad == 0 && out.len() == today.len(),
        "{what}: {bad} packets differ"
    );
}

/// The configurations whose packets wait today, and one whose do not.
fn shapes(codec: Codec) -> Vec<(&'static str, Config)> {
    let mut flat = config(codec);
    flat.b_frames = Some(0);
    let mut deep = config(codec);
    deep.b_frames = Some(0);
    deep.output_delay = Some(8);
    let mut reordered = config(codec);
    reordered.b_frames = Some(2);
    let mut lookahead = config(codec);
    lookahead.preset = Preset::P7;
    let mut live = config(codec);
    live.tuning = Tuning::UltraLowLatency;
    live.rate_control = RateControl::Cbr(Bitrate::new(8_000_000));
    vec![
        ("no B-frames", flat),
        ("delay 8", deep),
        ("2 B-frames", reordered),
        ("P7", lookahead),
        ("ultra low latency", live),
    ]
}

/// With completion events the driver works in another mode (asynchronous). The
/// packets are today's through every call: the ones that hold back, the ones
/// that do not, looking as fast as the processor can from the moment a frame
/// is sent, and waiting for the signal.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn completion_events_change_no_packet() {
    let clip = clip(60);
    for &codec in Codec::ALL {
        for (name, mut c) in shapes(codec) {
            let (today, _) = as_today(&c, &clip);
            c.completion_events = true;
            same(
                &format!("{codec} {name} held"),
                &as_today(&c, &clip).0,
                &today,
            );
            for look in [true, false] {
                let limit = Duration::from_millis(if look { 0 } else { 6 });
                let mut e = Encoder::new(&c).expect("encoder");
                let (mut out, mut not_yet, mut then) = (Vec::new(), 0u64, 0);
                for (i, data) in clip.iter().enumerate() {
                    e.send_frame(&frame(data, i)).expect("send");
                    let (start, before) = (std::time::Instant::now(), not_yet);
                    while start.elapsed() < Duration::from_millis(6) {
                        match e.receive_packet_within(limit).expect("within") {
                            Some(p) => {
                                then += u32::from(not_yet > before);
                                out.push(seen(p));
                            }
                            None if look => not_yet += 1,
                            None => break,
                        }
                    }
                }
                e.finish().expect("finish");
                while let Some(p) = e.receive_packet().expect("receive") {
                    out.push(seen(p));
                }
                println!("{codec} {name} look={look}: {not_yet} times nothing yet, {then} packets after that");
                same(&format!("{codec} {name} look={look}"), &out, &today);
                assert!(
                    !look || then > 0,
                    "it never said that a picture was not done"
                );
            }
        }
    }
}

/// Resizing and a new rate in the middle, with completion events: the packets
/// of an encoder without them.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn events_survive_resize_and_reconfigure() {
    let clip = clip(30);
    for &codec in Codec::ALL {
        for (name, mut c) in shapes(codec) {
            c.rate_control = RateControl::Cbr(Bitrate::new(8_000_000));
            c.max_size = Some((W, H));
            let prompt = matches!(name, "no B-frames" | "delay 8" | "ultra low latency");
            let run = |c: &Config| {
                let mut e = Encoder::new(c).expect("encoder");
                let mut out = Vec::new();
                let (mut w, mut h) = (W, H);
                for (i, data) in clip.iter().enumerate() {
                    if i == 10 {
                        e.reconfigure(RateControl::Cbr(Bitrate::new(3_000_000)))
                            .expect("reconfigure");
                    }
                    if i == 20 {
                        (w, h) = (W / 2, H / 2);
                        out.extend(e.resize(w, h).expect("resize").into_iter().map(seen));
                    }
                    let size = (w * h * 3 / 2) as usize;
                    let mut f =
                        Frame::from_nv12(&data[..size], w, h, 10 * i as u64).expect("frame");
                    f.duration = 10;
                    e.send_frame(&f).expect("send");
                    let mut next = || match c.completion_events {
                        true => e.receive_packet_within(Duration::from_millis(100)),
                        false => e.receive_packet(),
                    };
                    while let Some(p) = next().expect("receive") {
                        out.push(seen(p));
                    }
                    // Nothing to reorder, nothing to look ahead at: each
                    // packet is out before the next frame goes in.
                    if c.completion_events && prompt {
                        assert_eq!(out.len(), i + 1, "{codec} {name}");
                    }
                }
                e.finish().expect("finish");
                while let Some(p) = e.receive_packet().expect("receive") {
                    out.push(seen(p));
                }
                out
            };
            let today = run(&c);
            assert_eq!(today.len(), clip.len());
            c.completion_events = true;
            same(&format!("{codec} {name}"), &run(&c), &today);
        }
    }
}

/// The driver's last signal does not come: it is an error, nothing more is
/// sent to the driver until it has come, and a drop without it closes nothing
/// the driver may still use.
#[cfg(all(target_os = "windows", feature = "fault-injection"))]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_lost_flush_signal_is_waited_for_or_leaked() {
    use rusty_nvenc::Fault;
    let clip = clip(8);
    for &codec in Codec::ALL {
        let mut c = config(codec);
        c.b_frames = Some(2);
        let (today, _) = as_today(&c, &clip);
        c.completion_events = true;
        c.max_size = Some((W, H));
        let start = |lost: u32| {
            let mut c = c.clone();
            c.fault = Some(Fault::FlushSignalLost(lost));
            let mut e = Encoder::new(&c).expect("encoder");
            for (i, data) in clip.iter().enumerate() {
                e.send_frame(&frame(data, i)).expect("send");
            }
            e
        };
        let refused = |e: &mut Encoder| {
            let late = e.send_frame(&frame(&clip[0], 8));
            assert!(matches!(late, Err(Error::InvalidCall { .. })), "{late:?}");
            // Nor is it told of another rate control.
            let rate = e.reconfigure(RateControl::const_qp(30));
            assert!(matches!(rate, Err(Error::InvalidCall { .. })), "{rate:?}");
        };
        // Nor is it told of a loss.
        if codec != Codec::Av1 {
            let mut c = c.clone();
            c.b_frames = Some(0);
            c.output_delay = Some(8);
            c.fault = Some(Fault::FlushSignalLost(1));
            let mut e = Encoder::new(&c).expect("encoder");
            for (i, data) in clip.iter().enumerate() {
                e.send_frame(&frame(data, i)).expect("send");
            }
            assert!(e.resize(W / 2, H / 2).is_err());
            let loss = e.invalidate_from(7);
            assert!(matches!(loss, Err(Error::InvalidCall { .. })), "{loss:?}");
            e.resize(W / 2, H / 2).expect("resize");
        }
        let leaked = Fault::leaked_events();

        // Late, not lost: a second call goes on waiting for the same signal.
        let mut e = start(2);
        for _ in 0..2 {
            let error = e.finish().expect_err("no signal");
            assert!(error.is_session_lost(), "{error:?}");
            refused(&mut e);
        }
        e.finish().expect("the signal came");
        let mut out = Vec::new();
        while let Some(p) = e.receive_packet().expect("receive") {
            out.push(seen(p));
        }
        same(&format!("{codec} finish"), &out, &today);
        drop(e);

        // The same through a resize, also when all packets are out by then.
        let mut e = start(1);
        let error = e.resize(W / 2, H / 2).expect_err("no signal");
        assert!(error.is_session_lost(), "{error:?}");
        refused(&mut e);
        let mut out = Vec::new();
        while let Some(p) = e.receive_packet_now().expect("receive") {
            out.push(seen(p));
        }
        out.extend(
            e.resize(W / 2, H / 2)
                .expect("resize")
                .into_iter()
                .map(seen),
        );
        assert_eq!(out.len(), clip.len());
        let small = &clip[0][..(W * H * 3 / 8) as usize];
        let small = Frame::from_nv12(small, W / 2, H / 2, 100).expect("frame");
        e.send_frame(&small).expect("frames are taken again");
        drop(e);
        assert_eq!(Fault::leaked_events(), leaked, "{codec}: nothing was owed");

        // Never: finishing fails, and dropping leaves the events open, the
        // session's and those of the pictures not read.
        let mut e = start(u32::MAX);
        assert!(e.finish().is_err());
        drop(e);
        let given_up = Fault::leaked_events() - leaked;
        println!("{codec}: {given_up} events given up");
        assert!(given_up > 1);

        // And the next encoder is none the worse.
        c.max_size = None;
        same(&format!("{codec} after"), &as_today(&c, &clip).0, &today);
    }
}

/// Without the events there is no way to wait with a limit, and the call says
/// so instead of waiting without one.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_limit_needs_completion_events() {
    let clip = clip(1);
    let mut c = config(Codec::Hevc);
    let mut e = Encoder::new(&c).expect("encoder");
    e.send_frame(&frame(&clip[0], 0)).expect("send");
    let refused = e.receive_packet_within(Duration::ZERO);
    assert!(
        matches!(refused, Err(Error::InvalidCall { .. })),
        "{refused:?}"
    );
    c.completion_events = true;
    let made = Encoder::new(&c).map(drop);
    if cfg!(target_os = "windows") {
        made.expect("Windows has them");
    } else {
        assert!(
            matches!(made, Err(Error::UnsupportedConfig { .. })),
            "{made:?}"
        );
    }
}

/// An encoder dropped with pictures in it, finished or not, over and over: the
/// events outlive what the driver signals them for.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn encoders_with_events_can_be_dropped_at_any_moment() {
    let clip = clip(12);
    for &codec in Codec::ALL {
        for (_, mut c) in shapes(codec) {
            c.completion_events = true;
            for sent in [0, 1, 3, 12] {
                let mut e = Encoder::new(&c).expect("encoder");
                for (i, data) in clip.iter().take(sent).enumerate() {
                    e.encode(&frame(data, i)).expect("encode");
                }
                if sent == 3 {
                    e.finish().expect("finish");
                }
            }
        }
    }
}

/// How many frames later than it could a packet comes out, counted in frames
/// sent: today by the output delay, with either new call not at all. Each
/// packet then comes after the same frame as with an output delay of 0.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_paced_caller_gets_each_packet_before_the_next_frame() {
    // Enough for eight packets before the end with the longest lookahead.
    let clip = clip(48);
    for &codec in Codec::ALL {
        for (name, mut c) in shapes(codec) {
            let (today, late) = as_today(&c, &clip);
            let (_, soonest) = as_today(&undelayed(&c), &clip);
            for now in [true, false] {
                if !now && !cfg!(target_os = "windows") {
                    continue;
                }
                c.completion_events = !now;
                let mut e = Encoder::new(&c).expect("encoder");
                let (mut out, mut at) = (Vec::new(), Vec::new());
                for (i, data) in clip.iter().enumerate() {
                    e.send_frame(&frame(data, i)).expect("send");
                    let mut next = || {
                        if now {
                            e.receive_packet_now()
                        } else {
                            e.receive_packet_within(Duration::from_secs(2))
                        }
                    };
                    while let Some(p) = next().expect("receive") {
                        out.push(seen(p));
                        at.push(i + 1);
                    }
                }
                e.finish().expect("finish");
                while let Some(p) = e.receive_packet().expect("receive") {
                    out.push(seen(p));
                    at.push(clip.len());
                }
                same(&format!("{codec} {name}"), &out, &today);
                let mean = |at: &[usize]| {
                    let held = |(p, &at): (&Seen, &usize)| at - 1 - p.3 as usize;
                    // The first ones: lookahead holds the later ones to the end.
                    let n = 8;
                    today.iter().zip(at).take(n).map(held).sum::<usize>() as f64 / n as f64
                };
                let (before, after) = (mean(&late), mean(&at));
                println!(
                    "{codec} {name} now={now}: frames sent after its own: {before} -> {after}"
                );
                assert_eq!(at, soonest);
                assert!(before > after || c.effective_output_delay() == 0);
            }
        }
    }
}

/// The same two calls on a [`WatchedEncoder`]: nothing is held back, and
/// running out of a wait is not a timeout.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_watched_encoder_holds_nothing_back_either() {
    let clip = clip(40);
    for &codec in Codec::ALL {
        for (name, mut c) in shapes(codec) {
            let (today, late) = as_today(&c, &clip);
            let (_, soonest) = as_today(&undelayed(&c), &clip);
            for now in [true, false] {
                if !now && !cfg!(target_os = "windows") {
                    continue;
                }
                c.completion_events = !now;
                let mut e = WatchedEncoder::new(&c, Duration::from_secs(5)).expect("encoder");
                let (mut out, mut at, mut not_yet) = (Vec::new(), Vec::new(), 0);
                for (i, data) in clip.iter().enumerate() {
                    if let Some(p) = e.encode(&frame(data, i)).expect("encode") {
                        out.push(seen(p));
                        at.push(i + 1);
                    }
                    if !now {
                        e.set_limit(Duration::from_millis(200));
                        let got = e.receive_packet_within(Duration::ZERO).expect("look");
                        not_yet += u32::from(got.is_none());
                        out.extend(got.map(seen));
                        at.resize(out.len(), i + 1);
                    }
                    let mut next = || {
                        if now {
                            e.receive_packet_now()
                        } else {
                            // Longer than the time limit, which comes on top.
                            e.receive_packet_within(Duration::from_millis(400))
                        }
                    };
                    while let Some(p) = next().expect("receive") {
                        out.push(seen(p));
                        at.push(i + 1);
                    }
                }
                e.set_limit(Duration::from_secs(5));
                e.finish().expect("finish");
                while let Some(p) = e.receive_packet().expect("receive") {
                    out.push(seen(p));
                }
                println!("{codec} {name} now={now}: first packet after {} -> {} frames, {not_yet} looks too early", late[0], at[0]);
                same(&format!("{codec} {name}"), &out, &today);
                assert_eq!(at[0], soonest[0]);
                assert!(now || not_yet > 0);
            }
        }
    }
}

/// Packets a refused resize left behind come out first, through each call.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn kept_packets_come_first() {
    let clip = clip(12);
    let mut c = config(Codec::H264);
    c.b_frames = Some(0);
    c.output_delay = Some(8);
    let (today, _) = as_today(&c, &clip[..6]);
    c.fault = Some(rusty_nvenc::Fault::ResizeRefused);
    c.completion_events = cfg!(target_os = "windows");
    let mut e = Encoder::new(&c).expect("encoder");
    let mut out = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        e.send_frame(&frame(data, i)).expect("send");
        if i == 5 {
            assert!(e.resize(W / 2, H / 2).is_err());
            out.push(seen(e.receive_packet().expect("due").expect("kept")));
            out.push(seen(e.receive_packet_now().expect("now").expect("kept")));
            let lent = e.receive_packet_now_with(|p| p.frame_index);
            assert_eq!(lent, Ok(Some(2)));
            out.push(today[2].clone());
        }
    }
    let lent = e.receive_packet_now_with(|p| (p.data.to_vec(), p.pts, p.dts, p.frame_index));
    out.push(lent.expect("now").expect("kept"));
    e.finish().expect("finish");
    while let Some(p) = e.receive_packet().expect("receive") {
        out.push(seen(p));
    }
    assert_eq!(out.len(), 12);
    assert!(out[..6] == today[..], "the kept packets differ");
    assert!(out.iter().enumerate().all(|(i, p)| p.3 as usize == i));
}

/// The policy reaches the driver, belongs to the context, is shared by every
/// session on it, and changes no packet.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn the_wait_policy_is_the_contexts() {
    let clip = clip(30);
    let driver = Arc::new(Driver::load().expect("driver"));
    let all = [
        CudaWait::Auto,
        CudaWait::Spin,
        CudaWait::Yield,
        CudaWait::Blocking,
    ];
    assert_eq!(
        CudaContext::create(0).expect("context").wait_policy(),
        Ok(CudaWait::Auto)
    );
    for has in all {
        let cuda = Arc::new(CudaContext::create_with(0, has).expect("context"));
        assert_eq!(cuda.wait_policy(), Ok(has), "the driver's own answer");
        for wants in all {
            let mut c = config(Codec::Hevc);
            c.cuda_wait = wants;
            let session = Session::open(driver.clone(), cuda.clone()).expect("session");
            let made = Encoder::with_session(session, &c);
            if wants == CudaWait::Auto || wants == has {
                made.expect("the context's own policy");
            } else {
                let refused = made.err();
                assert!(
                    matches!(refused, Some(Error::InvalidConfig { .. })),
                    "{refused:?}"
                );
            }
        }
    }
    for &codec in Codec::ALL {
        for (name, mut c) in shapes(codec) {
            let (today, _) = as_today(&c, &clip);
            for wait in all {
                c.cuda_wait = wait;
                assert!(as_today(&c, &clip).0 == today, "{codec} {name} {wait:?}");
            }
        }
    }
}

/// A Direct3D 11 session has no CUDA to wait for: the policy is refused
/// there. Completion events work on it as on CUDA.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn direct3d_sessions_have_events_and_no_policy() {
    let device = rusty_nvenc::D3d11Device::create().expect("device");
    let clip = clip(40);
    for &codec in Codec::ALL {
        for (name, mut c) in shapes(codec) {
            let run = |c: &Config| {
                let mut e = Encoder::with_d3d11(c, &device).expect("encoder");
                let mut out = Vec::new();
                for (i, data) in clip.iter().enumerate() {
                    e.send_frame(&frame(data, i)).expect("send");
                    let mut next = || {
                        if c.completion_events {
                            e.receive_packet_within(Duration::from_secs(2))
                        } else {
                            e.receive_packet()
                        }
                    };
                    while let Some(p) = next().expect("receive") {
                        out.push(seen(p));
                    }
                }
                e.finish().expect("finish");
                while let Some(p) = e.receive_packet().expect("receive") {
                    out.push(seen(p));
                }
                out
            };
            let today = run(&c);
            c.completion_events = true;
            same(&format!("{codec} {name}"), &run(&c), &today);
            c.cuda_wait = CudaWait::Blocking;
            let refused = Encoder::with_d3d11(&c, &device).err();
            assert!(matches!(refused, Some(Error::InvalidConfig { .. })));
        }
    }
}

/// How many driver calls a start makes before the first surface.
#[cfg(feature = "stage-timing")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_start_asks_the_driver_only_what_it_needs() {
    let count = |f: &dyn Fn()| {
        rusty_nvenc::probe::reset();
        f();
        let all = rusty_nvenc::probe::snapshot();
        all.iter().find(|s| s.0 == "start").expect("stage").1
    };
    let calls = |c: &Config| count(&|| drop(Encoder::new(c).expect("encoder")));
    let driver = Arc::new(Driver::load().expect("driver"));
    let cuda = Arc::new(CudaContext::create(0).expect("context"));
    let session = Session::open(driver, cuda).expect("session");
    for &codec in Codec::ALL {
        let mut c = config(codec);
        let plain = calls(&c);
        c.b_frames = Some(2);
        let b = calls(&c);
        c.b_frames = None;
        c.pixel_format = PixelFormat::P010;
        let ten = if codec == Codec::H264 { 0 } else { calls(&c) };
        c.pixel_format = PixelFormat::Bgra8;
        let bgra = calls(&c);
        println!(
            "{codec}: {plain} calls, {b} with B-frames asked for, {ten} for 10-bit, {bgra} for BGRA"
        );
        // 0.7.1, counted the same way, made 65 calls for HEVC and AV1 and 126
        // for H.264.
        let everything = count(&|| drop(session.capabilities(codec).expect("capabilities")));
        assert_eq!(everything, 61);
        assert!(
            plain.max(b).max(ten).max(bgra) <= 16,
            "{plain} {b} {ten} {bgra}"
        );
    }
}

/// Asking for less changed no limit: H.264 still starts with room for twice
/// the frame size, up to the GPU's own largest, and the refusals are the same.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_lean_start_keeps_the_limits_and_the_refusals() {
    let driver = Arc::new(Driver::load().expect("driver"));
    let cuda = Arc::new(CudaContext::create(0).expect("context"));
    let session = || Session::open(driver.clone(), cuda.clone()).expect("session");
    for &codec in Codec::ALL {
        let caps = session().capabilities(codec).expect("capabilities");
        let (max_w, max_h) = (caps.max_width() & !1, caps.max_height() & !1);
        let start = |w: u32, h: u32, change: &dyn Fn(&mut Config)| {
            let mut c = config(codec);
            (c.width, c.height) = (w, h);
            change(&mut c);
            Encoder::with_session(session(), &c)
        };
        for (w, h) in [(W, H), (max_w - 256, 256), (256, max_h - 256)] {
            let mut e = start(w, h, &|_| {}).expect("encoder");
            let (top_w, top_h) = match codec {
                Codec::H264 => ((2 * w).min(max_w), (2 * h).min(max_h)),
                _ => (w, h),
            };
            for (w, h) in [(top_w + 2, h), (w, top_h + 2)] {
                let refused = e.resize(w, h).err();
                assert!(matches!(refused, Some(Error::InvalidConfig { .. })));
            }
            e.resize(top_w, top_h).expect("the largest size");
        }
        let refused = |w, h, change: &dyn Fn(&mut Config)| match start(w, h, change).err() {
            Some(Error::UnsupportedConfig { reason }) => reason,
            other => panic!("{codec}: {other:?}"),
        };
        assert!(refused(max_w + 2, 720, &|_| {}).contains("frame size"));
        assert!(refused(1280, max_h + 2, &|_| {}).contains("frame size"));
        assert!(refused(64, 64, &|_| {}).contains("frame size"));
        let b = caps.max_b_frames_flat_gop();
        assert!(refused(W, H, &|c| c.b_frames = Some(b + 1)).contains("B-frames"));
        // Taken since host frames came.
        for format in [PixelFormat::Bgra8, PixelFormat::Yuv420p] {
            let e = start(W, H, &|c| c.pixel_format = format);
            assert_eq!(e.expect("encoder").pixel_format(), format);
        }
    }
}
