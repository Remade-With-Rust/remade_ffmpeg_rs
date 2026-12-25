//! Frames in CPU memory in planar 4:2:0 and BGRA, and the Windows GPU
//! priority settings, on a real GPU.
//!
//! `#[ignore]`d like the other hardware tests. Run with
//!
//! ```sh
//! cargo test -p rusty_nvenc --release --test hw_f -- --ignored --test-threads 1 --nocapture
//! ```

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::time::Duration;

use rusty_nvenc::{
    Bitrate, Config, Encoder, Error, Frame, HostFrame, PixelFormat, Preset, RateControl, Tuning,
    WatchedEncoder,
};

const W: u32 = 640;
const H: u32 = 360;

/// A moving gradient with noise in all three planes, packed `yuv420p`.
fn planar(w: u32, h: u32, frames: usize) -> Vec<Vec<u8>> {
    let (w, h) = (w as usize, h as usize);
    let mut seed = 0x1234_5678u32;
    (0..frames)
        .map(|t| {
            let mut value = |x: usize, y: usize, base: usize| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((x + 5 * t) / 2 + y) % 150 + base) as u8 + (seed >> 29) as u8
            };
            let mut f: Vec<u8> = (0..w * h).map(|i| value(i % w, i / w, 30)).collect();
            for base in [60, 90] {
                f.extend((0..w * h / 4).map(|i| value(i % (w / 2), i / (w / 2), base)));
            }
            f
        })
        .collect()
}

/// The same pictures with the chroma interleaved.
fn to_nv12(f: &[u8]) -> Vec<u8> {
    let luma = f.len() / 3 * 2;
    let (u, v) = f[luma..].split_at(luma / 4);
    let mut out = f[..luma].to_vec();
    out.extend(u.iter().zip(v).flat_map(|(u, v)| [*u, *v]));
    out
}

#[cfg(target_os = "windows")]
fn bgra(frames: usize) -> Vec<Vec<u8>> {
    let (w, h) = (W as usize, H as usize);
    (0..frames)
        .map(|t| {
            (0..w * h)
                .flat_map(|i| {
                    let (x, y) = (i % w + 7 * t, i / w + 3 * t);
                    [(x / 3) as u8, (y / 2) as u8, (x ^ y) as u8, 255]
                })
                .collect()
        })
        .collect()
}

fn drain(e: &mut Encoder, out: &mut Vec<u8>) {
    while let Some(p) = e.receive_packet().expect("packet") {
        assert_eq!(p.duration, 1);
        out.extend(p.data);
    }
}

/// The stream of a clip of NV12 frames, the reference.
fn from_nv12(c: &Config, clip: &[Vec<u8>]) -> Vec<u8> {
    let mut e = Encoder::new(c).expect("encoder");
    let mut out = Vec::new();
    for (i, f) in clip.iter().enumerate() {
        let mut frame = Frame::from_nv12(f, W, H, i as u64).expect("frame");
        (frame.duration, frame.force_keyframe) = (1, i == 7);
        e.send_frame(&frame).expect("send");
        drain(&mut e, &mut out);
    }
    e.finish().expect("finish");
    drain(&mut e, &mut out);
    out
}

/// The stream of a clip of host frames, each made by `frame`.
fn from_host<'a>(
    e: &mut Encoder,
    clip: &'a [Vec<u8>],
    frame: impl Fn(&'a [u8]) -> HostFrame<'a>,
) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, f) in clip.iter().enumerate() {
        let mut frame = frame(f);
        (frame.pts, frame.duration, frame.force_keyframe) = (i as u64, 1, i == 7);
        e.send_host_frame(&frame).expect("send");
        drain(e, &mut out);
    }
    e.finish().expect("finish");
    drain(e, &mut out);
    assert_eq!(e.packets_received() as usize, clip.len());
    out
}

fn ull(mut c: Config) -> Config {
    c.preset = Preset::P1;
    c.tuning = Tuning::UltraLowLatency;
    let mut b = Bitrate::new(4_000_000);
    b.vbv_buffer_size = b.one_frame_vbv(c.frame_rate);
    c.rate_control = RateControl::Cbr(b);
    c.gop_length = Some(Config::INFINITE_GOP);
    c.b_frames = Some(0);
    c
}

fn cqp(mut c: Config, preset: Preset, b: u32, qp: u8) -> Config {
    c.preset = preset;
    c.rate_control = RateControl::const_qp(qp);
    c.gop_length = Some(20);
    c.b_frames = Some(b);
    c
}

/// Every upload path (with the encoder's stream, the private stream and
/// neither) and every codec.
fn configs() -> Vec<(&'static str, Config)> {
    let (h264, hevc, av1) = (Config::h264(W, H), Config::hevc(W, H), Config::av1(W, H));
    vec![
        ("h264 ull cbr", ull(h264.clone())),
        ("h264 p1", cqp(h264.clone(), Preset::P1, 0, 27)),
        ("h264 p4 bf2", cqp(h264, Preset::P4, 2, 27)),
        ("hevc ull cbr", ull(hevc.clone())),
        ("hevc p7 bf2 lookahead", cqp(hevc, Preset::P7, 2, 27)),
        ("av1 p4 bf2", cqp(av1, Preset::P4, 2, 100)),
    ]
}

/// Planar chroma codes to the bytes the same picture gives as NV12.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn planar_frames_give_the_nv12_bytes() {
    let clip = planar(W, H, 40);
    let nv12: Vec<_> = clip.iter().map(|f| to_nv12(f)).collect();
    for (name, c) in configs() {
        let want = from_nv12(&c, &nv12);
        let mut c = c;
        c.pixel_format = PixelFormat::Yuv420p;
        let mut e = Encoder::new(&c).expect("encoder");
        assert_eq!(e.pixel_format(), PixelFormat::Yuv420p);
        let packed =
            |f| HostFrame::from_packed(PixelFormat::Yuv420p, f, W, H, 0).expect("one frame");
        let got = from_host(&mut e, &clip, packed);
        assert!(want.len() > 10_000, "{name}: {} bytes", want.len());
        assert!(
            got == want,
            "{name}: {} bytes from NV12, {} from planes",
            want.len(),
            got.len()
        );
        println!("{name}: {} bytes, identical", got.len());
    }
}

/// Planes with padding of their own, as a decoder's are, and in YV12 order.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn padded_planes_in_any_order_change_nothing() {
    let clip = planar(W, H, 12);
    let nv12: Vec<_> = clip.iter().map(|f| to_nv12(f)).collect();
    let (w, h) = (W as usize, H as usize);
    // Luma rows 704 apart; then Cr, 352 apart; then Cb, 384 apart. Garbage
    // in the padding.
    let padded: Vec<Vec<u8>> = clip
        .iter()
        .map(|f| {
            let (y, c) = f.split_at(w * h);
            let (u, v) = c.split_at(w * h / 4);
            let mut out = Vec::new();
            for (plane, row, stride) in [(y, w, 704), (v, w / 2, 352), (u, w / 2, 384)] {
                for r in plane.chunks(row) {
                    out.extend(r);
                    out.resize(out.len() + stride - row, 0xEE);
                }
            }
            out
        })
        .collect();
    let mut c = cqp(Config::hevc(W, H), Preset::P1, 0, 27);
    let want = from_nv12(&c, &nv12);
    c.pixel_format = PixelFormat::Yuv420p;
    let split = |f| {
        let (y, c): (&[u8], &[u8]) = <[u8]>::split_at(f, 704 * h);
        let (v, u) = c.split_at(352 * h / 2);
        (y, u, v)
    };
    let mut e = Encoder::new(&c).expect("encoder");
    let got = from_host(&mut e, &padded, |f| {
        let (y, u, v) = split(f);
        HostFrame::yuv420p((y, 704), (u, 384), (v, 352), 0)
    });
    assert!(got == want);
    // The control: Cb and Cr the wrong way round are other pictures.
    let mut e = Encoder::new(&c).expect("encoder");
    let swapped = from_host(&mut e, &padded, |f| {
        let (y, u, v) = split(f);
        HostFrame::yuv420p((y, 704), (v, 352), (u, 384), 0)
    });
    assert!(swapped != want);
}

/// Wrong frames are typed errors, take no surface, and the encoder goes on.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn wrong_host_frames_are_refused_and_do_no_harm() {
    let clip = planar(W, H, 6);
    let mut c = cqp(Config::h264(W, H), Preset::P1, 0, 27);
    c.pixel_format = PixelFormat::Yuv420p;
    let packed = |f| HostFrame::from_packed(PixelFormat::Yuv420p, f, W, H, 0).expect("one frame");
    let want = from_host(&mut Encoder::new(&c).expect("encoder"), &clip, packed);
    let mut e = Encoder::new(&c).expect("encoder");
    let free = e.free_slots();
    let (y, u) = clip[0].split_at((W * H) as usize);
    let (w, half) = (W as usize, W as usize / 2);
    for wrong in [
        HostFrame::yuv420p((&y[1..], w), (u, half), (u, half), 0),
        HostFrame::yuv420p((y, w), (u, half), (&u[..100], half), 0),
        HostFrame::yuv420p((y, w), (u, half - 1), (u, half), 0),
        HostFrame::bgra(&clip[0], w, 0),
    ] {
        let r = e.send_host_frame(&wrong);
        assert!(matches!(r, Err(Error::InvalidFrame { .. })), "{r:?}");
    }
    let nv12 = Frame::from_nv12(&clip[0], W, H, 0).expect("frame");
    let r = e.send_frame(&nv12);
    assert!(matches!(r, Err(Error::InvalidFrame { .. })), "{r:?}");
    assert_eq!(e.free_slots(), free);
    assert!(from_host(&mut e, &clip, packed) == want);
    let r = e.send_host_frame(&packed(&clip[0]));
    assert!(matches!(r, Err(Error::InvalidCall { .. })), "after finish");

    // A plane frame to an encoder of NV12.
    c.pixel_format = PixelFormat::Nv12;
    let mut e = Encoder::new(&c).expect("encoder");
    let r = e.send_host_frame(&packed(&clip[0]));
    assert!(matches!(r, Err(Error::InvalidFrame { .. })), "{r:?}");
}

/// Page-locked buffers hold these formats too, and a resize changes the
/// planes' places.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn pinned_buffers_resizes_and_the_watched_encoder() {
    for format in [PixelFormat::Yuv420p, PixelFormat::Bgra8] {
        let mut c = ull(Config::hevc(W, H));
        c.pixel_format = format;
        let picture = |w: u32, h: u32, t: usize| match format {
            PixelFormat::Yuv420p => planar(w, h, t + 1).remove(t),
            _ => (0..w * h * 4).map(|i| (i / 7) as u8 ^ t as u8).collect(),
        };
        let sizes = [(W, H), (W / 2, H / 2 + 2), (W, H)];
        let mut e = Encoder::new(&c).expect("encoder");
        let mut watched = WatchedEncoder::new(&c, Duration::from_secs(20)).expect("watched");
        let mut plain = Encoder::new(&c).expect("encoder");
        for (step, (w, h)) in sizes.into_iter().enumerate() {
            if step > 0 {
                assert!(e.resize(w, h).expect("resize").is_empty());
                assert!(watched.resize(w, h).expect("resize").is_empty());
                assert!(plain.resize(w, h).expect("resize").is_empty());
            }
            let mut pinned = e.alloc_pinned_frame::<u8>().expect("pinned");
            assert!(e.alloc_pinned_frame::<u16>().is_err());
            for t in 0..5 {
                let data = picture(w, h, t);
                assert_eq!(pinned.len(), data.len(), "{format:?}");
                pinned.copy_from_slice(&data);
                let frame = |d| HostFrame::from_packed(format, d, w, h, 0).expect("frame");
                let packet = |r: Result<_, Error>| -> rusty_nvenc::Packet {
                    Option::expect(r.expect("encode"), "a packet per call")
                };
                let a = packet(plain.encode_host_frame(&frame(&data)));
                assert_eq!(a.keyframe, t == 0);
                assert_eq!(packet(e.encode_host_frame(&frame(&pinned))), a);
                assert_eq!(packet(watched.encode_host_frame(&frame(&data))), a);
            }
        }
    }
}

/// Encodes six frames at each size, `send`ing frame `t` of a size, and resizes
/// between them. The stream, and how many packets each resize returned.
fn over_sizes(
    e: &mut Encoder,
    sizes: &[(u32, u32)],
    mut send: impl FnMut(&mut Encoder, (u32, u32), usize, u64),
) -> (Vec<u8>, Vec<usize>) {
    let (mut out, mut returned, mut index) = (Vec::new(), Vec::new(), 0);
    for (step, &size) in sizes.iter().enumerate() {
        if step > 0 {
            let packets = e.resize(size.0, size.1).expect("resize");
            returned.push(packets.len());
            out.extend(packets.into_iter().flat_map(|p| p.data));
        }
        for t in 0..6 {
            send(e, size, t, index);
            index += 1;
            drain(e, &mut out);
        }
    }
    e.finish().expect("finish");
    drain(e, &mut out);
    assert_eq!(u64::from(e.packets_received()), index);
    (out, returned)
}

/// A resize with host frames gives the bytes NV12 frames give: up to a
/// `max_size` above the first size, and with B-frames still in the encoder.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn host_frames_resize_up_and_with_b_frames_in_flight() {
    let sizes = [(W, H), (960, 540), (320, 180), (W, H)];
    for (codec, base) in [
        ("h264", Config::h264(W, H)),
        ("hevc", Config::hevc(W, H)),
        ("av1", Config::av1(W, H)),
    ] {
        for b in [0, 2] {
            let mut c = cqp(base.clone(), Preset::P4, b, 27);
            c.max_size = Some((960, 540));
            let (want, returned) = over_sizes(
                &mut Encoder::new(&c).expect("encoder"),
                &sizes,
                |e, (w, h), t, index| {
                    let f = to_nv12(&planar(w, h, t + 1)[t]);
                    let mut frame = Frame::from_nv12(&f, w, h, index).expect("frame");
                    frame.duration = 1;
                    e.send_frame(&frame).expect("send");
                },
            );
            c.pixel_format = PixelFormat::Yuv420p;
            let got = over_sizes(
                &mut Encoder::new(&c).expect("encoder"),
                &sizes,
                |e, (w, h), t, index| {
                    let f = &planar(w, h, t + 1)[t];
                    let mut frame =
                        HostFrame::from_packed(PixelFormat::Yuv420p, f, w, h, index).expect("one");
                    frame.duration = 1;
                    e.send_host_frame(&frame).expect("send");
                },
            );
            println!(
                "{codec} {b} B-frames: {} bytes, resizes gave {returned:?}",
                want.len()
            );
            assert_eq!(got.1, returned);
            assert!(got.0 == want, "{codec} with {b} B-frames");
            if b > 0 {
                assert!(returned.iter().all(|n| *n > 0), "nothing was in flight");
            }
        }
    }
}

/// The middle pixel of an H.264 picture of one colour, sent as BGRA.
fn converted(e: &mut Encoder, (w, h): (u32, u32), [r, g, b]: [u8; 3]) -> [u8; 3] {
    let data = [b, g, r, 255].repeat((w * h) as usize);
    let p = e
        .encode_host_frame(&HostFrame::bgra(&data, w as usize * 4, 0))
        .expect("encode")
        .expect("packet");
    let f = rusty_h264::Decoder::new()
        .decode_stream(&p.data)
        .expect("decode")
        .remove(0);
    let (w, h) = (w as usize, h as usize);
    let c = h / 4 * (w / 2) + w / 4;
    [f.y[h / 2 * w + w / 2], f.u[c], f.v[c]]
}

/// BGRA from CPU memory: the colours arrive, by the same conversion on a CUDA
/// session as on a Direct3D 11 one. Which matrix the driver uses is printed
/// for each size, and must be BT.601 or BT.709, limited range, and the same
/// on both.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn bgra_from_cpu_memory_keeps_its_colours() {
    let expect = |[r, g, b]: [u8; 3], kr: f64, kb: f64| {
        let [r, g, b] = [r, g, b].map(|v| f64::from(v) / 255.0);
        let y = kr * r + (1.0 - kr - kb) * g + kb * b;
        let (cb, cr) = ((b - y) / (2.0 - 2.0 * kb), (r - y) / (2.0 - 2.0 * kr));
        [16.0 + 219.0 * y, 128.0 + 224.0 * cb, 128.0 + 224.0 * cr]
    };
    for size in [(640, 360), (1024, 576), (1280, 720), (1920, 1080)] {
        let mut c = cqp(Config::h264(size.0, size.1), Preset::P1, 0, 5);
        c.pixel_format = PixelFormat::Bgra8;
        c.output_delay = Some(0);
        let mut matrices = Vec::new();
        let kinds: &[&str] = if cfg!(target_os = "windows") {
            &["CUDA", "Direct3D"]
        } else {
            &["CUDA"]
        };
        for &name in kinds {
            let open = || match name {
                #[cfg(target_os = "windows")]
                "Direct3D" => {
                    let device = rusty_nvenc::D3d11Device::create().expect("device");
                    Encoder::with_d3d11(&c, &device).expect("encoder")
                }
                _ => Encoder::new(&c).expect("encoder"),
            };
            let (mut off601, mut off709) = (0.0f64, 0.0f64);
            for rgb in [[255, 0, 0], [0, 255, 0], [0, 0, 255], [200, 100, 50]] {
                let got = converted(&mut open(), size, rgb);
                let off = |want: [f64; 3]| {
                    let d = got.iter().zip(want).map(|(g, w)| (f64::from(*g) - w).abs());
                    d.fold(0.0, f64::max)
                };
                off601 = off601.max(off(expect(rgb, 0.299, 0.114)));
                off709 = off709.max(off(expect(rgb, 0.2126, 0.0722)));
            }
            println!("{size:?} {name}: off by {off601:.1} (BT.601) {off709:.1} (BT.709)");
            assert!(off601.min(off709) < 3.0, "neither BT.601 nor BT.709");
            matrices.push(off601 < off709);
        }
        assert!(matrices.iter().all(|m| *m == matrices[0]), "{size:?}");
    }
}

#[cfg(target_os = "windows")]
mod windows {
    use super::*;
    use rusty_nvenc::{D3d11Device, GpuPriorityClass, GpuProcessPriority, TextureFrame};

    fn from_textures(c: &Config, device: &D3d11Device, clip: &[Vec<u8>]) -> Vec<u8> {
        let mut e = Encoder::with_d3d11(c, device).expect("encoder");
        let textures: Vec<_> = (0..Encoder::MAX_TEXTURES)
            .map(|_| {
                device
                    .create_texture(c.pixel_format, W, H)
                    .expect("texture")
            })
            .collect();
        let pitch = W as usize * c.pixel_format.bytes_per_sample();
        let mut out = Vec::new();
        for (i, f) in clip.iter().enumerate() {
            let t = &textures[i % textures.len()];
            t.write(f, pitch).expect("write");
            let mut tf = TextureFrame::new(t, i as u64);
            (tf.duration, tf.force_keyframe) = (1, i == 7);
            e.send_texture(&tf).expect("send");
            drain(&mut e, &mut out);
        }
        e.finish().expect("finish");
        drain(&mut e, &mut out);
        out
    }

    /// A BGRA picture codes to the same bytes from CPU memory, on either
    /// kind of session, as from a texture.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn bgra_frames_give_the_texture_bytes() {
        let device = D3d11Device::create().expect("device");
        let clip = bgra(20);
        for (name, mut c) in configs() {
            // The 16 textures above are too few for a deep lookahead.
            if name.contains("lookahead") {
                continue;
            }
            c.pixel_format = PixelFormat::Bgra8;
            let want = from_textures(&c, &device, &clip);
            let frame = |f| HostFrame::bgra(f, W as usize * 4, 0);
            let cuda = from_host(&mut Encoder::new(&c).expect("encoder"), &clip, frame);
            let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
            let d3d = from_host(&mut e, &clip, frame);
            assert!(d3d == want, "{name}: Direct3D, from CPU memory");
            assert!(
                cuda == want,
                "{name}: {} bytes from textures, {} through CUDA",
                want.len(),
                cuda.len()
            );
            println!("{name}: {} bytes, identical", want.len());
        }
    }

    /// BGRA from CPU memory on a Direct3D 11 device across resizes, also above
    /// the first size and with B-frames in the encoder: the bytes textures
    /// give, and those of a CUDA session.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn bgra_host_frames_resize_on_direct3d() {
        let device = D3d11Device::create().expect("device");
        let sizes = [(W, H), (960, 540), (320, 180), (W, H)];
        let picture = |(w, h): (u32, u32), t: usize| -> Vec<u8> {
            (0..w * h)
                .flat_map(|i| {
                    let (x, y) = (i % w + 7 * t as u32, i / w + 3 * t as u32);
                    [(x / 3) as u8, (y / 2) as u8, (x ^ y) as u8, 255]
                })
                .collect()
        };
        for (codec, base) in [("h264", Config::h264(W, H)), ("hevc", Config::hevc(W, H))] {
            for b in [0, 2] {
                let mut c = cqp(base.clone(), Preset::P4, b, 27);
                c.max_size = Some((960, 540));
                c.pixel_format = PixelFormat::Bgra8;
                let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
                let want = over_sizes(&mut e, &sizes, |e, size, t, index| {
                    let texture = device
                        .create_texture(PixelFormat::Bgra8, size.0, size.1)
                        .expect("texture");
                    let data = picture(size, t);
                    texture.write(&data, size.0 as usize * 4).expect("write");
                    let mut frame = TextureFrame::new(&texture, index);
                    frame.duration = 1;
                    e.send_texture(&frame).expect("send");
                });
                let host = |e: &mut Encoder, size: (u32, u32), t: usize, index: u64| {
                    let data = picture(size, t);
                    let mut frame = HostFrame::bgra(&data, size.0 as usize * 4, index);
                    frame.duration = 1;
                    e.send_host_frame(&frame).expect("send");
                };
                let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
                let d3d = over_sizes(&mut e, &sizes, host);
                let cuda = over_sizes(&mut Encoder::new(&c).expect("encoder"), &sizes, host);
                println!("{codec} {b} B-frames: {} bytes, {:?}", want.0.len(), want.1);
                assert!(d3d == want, "{codec} with {b} B-frames, Direct3D");
                assert!(cuda == want, "{codec} with {b} B-frames, CUDA");
                if b > 0 {
                    assert!(want.1.iter().all(|n| *n > 0), "nothing was in flight");
                }
            }
        }
    }

    /// Both priority settings reach Windows, change no byte, and go back.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn priorities_change_no_byte_and_are_put_back() {
        let clip = bgra(20);
        let mut c = ull(Config::hevc(W, H));
        c.pixel_format = PixelFormat::Bgra8;
        let before = GpuProcessPriority::current().expect("class");
        let device = D3d11Device::create().expect("device");
        assert_eq!(device.gpu_thread_priority(), Ok(0));
        let want = from_textures(&c, &device, &clip);
        // An encoder leaves the device's priority to its owner.
        assert_eq!(device.gpu_thread_priority(), Ok(0));

        let raised = GpuProcessPriority::raise(GpuPriorityClass::High);
        if let Err(Error::GpuPriority { status, .. }) = raised {
            println!("the class was refused: {status:#010x}");
        } else {
            let now = GpuProcessPriority::current().expect("class");
            assert_eq!(now, before.max(GpuPriorityClass::High));
        }
        assert_eq!(device.set_gpu_thread_priority(7), Ok(0));
        assert!(from_textures(&c, &device, &clip) == want);
        // The caller's own wrapper of the same device sees it.
        // SAFETY: a live device.
        let again = unsafe { D3d11Device::from_raw(device.as_raw()) }.expect("wrap");
        assert_eq!(again.gpu_thread_priority(), Ok(7));
        assert_eq!(device.set_gpu_thread_priority(0), Ok(7));
        drop(raised);
        assert_eq!(GpuProcessPriority::current(), Ok(before));
        println!(
            "hardware scheduling: {}",
            device.hardware_scheduling().expect("an answer")
        );
    }
}
