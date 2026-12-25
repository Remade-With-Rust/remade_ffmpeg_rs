//! Frames that are already in GPU memory, on a real GPU: slices of Direct3D 11
//! texture arrays, textures larger than the picture, and CUDA device memory.
//!
//! `#[ignore]`d like the other hardware tests. Run with
//!
//! ```sh
//! cargo test -p rusty_nvenc --release --test hw_d -- --ignored --test-threads 1 --nocapture
//! ```

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use rusty_nvenc::{Bitrate, Config, Encoder, Error, PixelFormat, Preset, RateControl, Tuning};

const W: u32 = 640;
const H: u32 = 360;

/// Bytes of one row, and the rows of a whole picture of `h` lines.
fn shape(format: PixelFormat, w: u32, h: u32) -> (usize, usize) {
    match format {
        PixelFormat::Bgra8 => (w as usize * 4, h as usize),
        f => (w as usize * f.bytes_per_sample(), (h + h / 2) as usize),
    }
}

/// A moving gradient with noise: rows without padding, in the bytes of the
/// format.
fn clip(format: PixelFormat, w: u32, h: u32, frames: usize) -> Vec<Vec<u8>> {
    let mut seed = 0x1234_5678u32;
    let (row, rows) = shape(format, w, h);
    (0..frames)
        .map(|t| {
            (0..row * rows / format.bytes_per_sample())
                .flat_map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let (x, y) = (i % w as usize, i / w as usize);
                    let v = (((x + 5 * t) * 2 + y * 3) % 800 + 80) as u16 + (seed >> 28) as u16;
                    let (v8, v10) = ((v >> 2) as u8, (v << 6).to_le_bytes());
                    let all = match format {
                        PixelFormat::P010 => [v10[0], v10[1], 0, 0],
                        _ => [v8, v8.wrapping_add(40), 255 - v8, 255],
                    };
                    all.into_iter().take(format.bytes_per_sample())
                })
                .collect()
        })
        .collect()
}

/// The picture in the top left corner of a `fw` x `fh` one whose other bytes
/// are garbage, a different garbage for every `salt`.
#[cfg(target_os = "windows")]
fn padded(
    format: PixelFormat,
    (w, h): (u32, u32),
    (fw, fh): (u32, u32),
    f: &[u8],
    salt: usize,
) -> Vec<u8> {
    let (row, _) = shape(format, w, h);
    let (full_row, full_rows) = shape(format, fw, fh);
    let mut out: Vec<u8> = (0..full_row * full_rows)
        .map(|i| ((i + salt) * 151 % 251) as u8)
        .collect();
    let mut copy = |from: usize, to: usize, rows: usize| {
        for y in 0..rows {
            out[(to + y) * full_row..][..row].copy_from_slice(&f[(from + y) * row..][..row]);
        }
    };
    copy(0, 0, h as usize);
    if format != PixelFormat::Bgra8 {
        copy(h as usize, fh as usize, h as usize / 2);
    }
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

fn cqp(mut c: Config, b: u32, qp: u8) -> Config {
    c.preset = Preset::P4;
    c.rate_control = RateControl::const_qp(qp);
    c.gop_length = Some(20);
    c.b_frames = Some(b);
    c
}

/// The configurations every input path is compared over.
fn configs(w: u32, h: u32) -> Vec<(&'static str, Config)> {
    let ten = |mut c: Config| {
        c.pixel_format = PixelFormat::P010;
        c
    };
    vec![
        ("h264 ull cbr", ull(Config::h264(w, h))),
        ("hevc ull cbr", ull(Config::hevc(w, h))),
        ("av1 ull cbr", ull(Config::av1(w, h))),
        ("h264 p4 bf2", cqp(Config::h264(w, h), 2, 27)),
        ("hevc p4 bf2", cqp(Config::hevc(w, h), 2, 27)),
        ("av1 p4 bf2", cqp(Config::av1(w, h), 2, 100)),
        ("hevc main10 p4 bf2", ten(cqp(Config::hevc(w, h), 2, 27))),
        ("av1 10-bit ull", ten(ull(Config::av1(w, h)))),
    ]
}

/// Sends `count` frames with `send`, collecting packets, and returns the
/// stream.
fn stream(e: &mut Encoder, count: usize, mut send: impl FnMut(&mut Encoder, usize)) -> Vec<u8> {
    let (mut out, mut packets) = (Vec::new(), 0);
    let mut take = |e: &mut Encoder| {
        while let Some(p) = e.receive_packet().expect("packet") {
            out.extend(p.data);
            packets += 1;
        }
    };
    for i in 0..count {
        send(e, i);
        take(e);
    }
    e.finish().expect("finish");
    take(e);
    assert_eq!(packets, count);
    out
}

#[track_caller]
fn same(name: &str, want: &[u8], got: &[u8]) {
    assert!(want.len() > 5_000, "{name}: only {} bytes", want.len());
    let at = want.iter().zip(got).position(|(a, b)| a != b);
    assert!(
        want == got,
        "{name}: {} bytes wanted, {} got, first difference at {at:?}",
        want.len(),
        got.len()
    );
    println!("{name}: {} bytes, identical", want.len());
}

#[cfg(target_os = "windows")]
mod textures {
    use super::*;
    use core::ffi::c_void;
    use rusty_nvenc::{D3d11Device, D3d11Texture, TextureFrame};

    /// A texture array with the bind flag a hardware video decoder's output
    /// has (`D3D11_BIND_DECODER`), made through the raw interface as a
    /// decoder would.
    fn decoder_array(
        d: &D3d11Device,
        format: PixelFormat,
        w: u32,
        h: u32,
        n: u32,
    ) -> Vec<D3d11Texture> {
        let dxgi = match format {
            PixelFormat::Nv12 => 103u32,
            _ => 104,
        };
        // D3D11_TEXTURE2D_DESC.
        let desc = [w, h, 1, n, dxgi, 1, 0, 0, 0x200, 0, 0];
        let mut raw: *mut c_void = core::ptr::null_mut();
        // SAFETY: a live `ID3D11Device`; `CreateTexture2D` is its sixth
        // method; `desc` has the layout of its first parameter; the new
        // reference goes to a live local. Each `from_raw_slice` takes a
        // reference of its own, and the first one is released at the end.
        unsafe {
            type Create = unsafe extern "system" fn(
                *mut c_void,
                *const [u32; 11],
                *const c_void,
                *mut *mut c_void,
            ) -> i32;
            let vtable = *d.as_raw().cast::<*const *const c_void>();
            let create: Create = core::mem::transmute(*vtable.add(5));
            let code = create(d.as_raw(), &desc, core::ptr::null(), &mut raw);
            assert!(code >= 0, "CreateTexture2D: {code:#x}");
            let slices = (0..n)
                .map(|i| D3d11Texture::from_raw_slice(raw, i).expect("slice"))
                .collect();
            let vtable = *raw.cast::<*const *const c_void>();
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                core::mem::transmute(*vtable.add(2));
            release(raw);
            slices
        }
    }

    /// Writes each frame into the next texture of `pool` and encodes it.
    /// The frames are the size of the textures; the picture is the encoder's.
    fn encode(
        c: &Config,
        d: &D3d11Device,
        pool: &[D3d11Texture],
        frames: &[Vec<u8>],
    ) -> (Vec<u8>, u64) {
        let mut e = Encoder::with_d3d11(c, d).expect("encoder");
        let out = stream(&mut e, frames.len(), |e, i| {
            let t = &pool[i % pool.len()];
            let (w, h) = t.texture_size();
            let whole = t.cropped(w, h).expect("whole");
            whole
                .write(&frames[i], shape(c.pixel_format, w, h).0)
                .expect("write");
            let t = t.cropped(c.width, c.height).expect("crop");
            e.send_texture(&TextureFrame::new(&t, i as u64))
                .expect("send");
        });
        assert_eq!(e.input_stats().host_bytes, 0);
        (out, e.input_stats().registrations)
    }

    fn plain(d: &D3d11Device, f: PixelFormat, w: u32, h: u32, n: usize) -> Vec<D3d11Texture> {
        (0..n)
            .map(|_| d.create_texture(f, w, h).expect("texture"))
            .collect()
    }

    fn with_bgra(w: u32, h: u32) -> Vec<(&'static str, Config)> {
        let mut all = configs(w, h);
        for (name, mut c) in [
            ("h264 bgra ull", ull(Config::h264(w, h))),
            ("hevc bgra p4 bf2", cqp(Config::hevc(w, h), 2, 27)),
        ] {
            c.pixel_format = PixelFormat::Bgra8;
            all.push((name, c));
        }
        all
    }

    /// Every slice of an array codes to the bytes of a texture of its own.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn slices_give_the_bytes_of_plain_textures() {
        let d = D3d11Device::create().expect("device");
        for (name, c) in with_bgra(W, H) {
            let f = c.pixel_format;
            let frames = clip(f, W, H, 40);
            let (want, n) = encode(&c, &d, &plain(&d, f, W, H, 12), &frames);
            assert_eq!(n, 12);
            let array = d.create_texture_array(f, W, H, 12).expect("array");
            let (got, n) = encode(&c, &d, &array, &frames);
            assert_eq!(n, 12, "{name}: one registration per slice");
            same(name, &want, &got);
            if f != PixelFormat::Bgra8 {
                let array = decoder_array(&d, f, W, H, 12);
                let (got, _) = encode(&c, &d, &array, &frames);
                same(&format!("{name}, decoder array"), &want, &got);
            }
        }
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn larger_textures_give_the_bytes_of_exact_ones() {
        larger((W, H), (W, H + 8), 30, 0..10);
        larger((W, H), (W + 32, H + 24), 30, 0..10);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn textures_of_1088_rows_hold_1080() {
        larger((1920, 1080), (1920, 1088), 6, 0..6);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn textures_of_1088_rows_hold_1080_in_10_bits_and_bgra() {
        larger((1920, 1080), (1920, 1088), 6, 6..10);
    }

    /// A picture in the corner of a larger texture codes to the bytes of the
    /// picture alone, whatever is in the rest. `which` of the configurations.
    fn larger(size: (u32, u32), full: (u32, u32), count: usize, which: core::ops::Range<usize>) {
        let d = D3d11Device::create().expect("device");
        let mut wrong = Vec::new();
        let all = with_bgra(size.0, size.1);
        assert_eq!(all.len(), 10);
        for (name, c) in all[which.clone()].iter().cloned() {
            let f = c.pixel_format;
            let frames = clip(f, size.0, size.1, count);
            let (want, _) = encode(&c, &d, &plain(&d, f, size.0, size.1, 12), &frames);
            let larger: Vec<_> = frames
                .iter()
                .enumerate()
                .map(|(i, p)| padded(f, size, full, p, i))
                .collect();
            let (got, _) = encode(&c, &d, &plain(&d, f, full.0, full.1, 12), &larger);
            let name = format!("{name} {size:?} in {full:?}");
            println!("{name}: {} {} {}", want.len(), got.len(), want == got);
            if want != got {
                wrong.push(name.clone());
            }
            if f != PixelFormat::Bgra8 {
                let array = decoder_array(&d, f, full.0, full.1, 12);
                let (again, _) = encode(&c, &d, &array, &larger);
                if want != again {
                    wrong.push(format!("{name}, decoder array"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// Registrations per rotation: pools of 16, 17 and 24.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_rotation_registers_each_texture_once() {
        let d = D3d11Device::create().expect("device");
        let c = ull(Config::hevc(W, H));
        let f = PixelFormat::Nv12;
        let frames = clip(f, W, H, 96);
        let mut want = None;
        for pool in [16usize, 17, 24] {
            let textures = plain(&d, f, W, H, pool);
            let (a, separate) = encode(&c, &d, &textures, &frames);
            let array = d.create_texture_array(f, W, H, pool as u32).expect("array");
            let (b, slices) = encode(&c, &d, &array, &frames);
            let mut e = Encoder::with_d3d11(&c, &d).expect("encoder");
            e.set_registration_limit(pool).expect("limit");
            let raised = stream(&mut e, frames.len(), |e, i| {
                let t = &textures[i % pool];
                t.write(&frames[i], W as usize).expect("write");
                e.send_texture(&TextureFrame::new(t, i as u64))
                    .expect("send");
            });
            let limit = e.input_stats().registrations;
            println!(
                "pool {pool}, {} frames: {separate} registrations of separate textures, \
                 {limit} with the limit raised, {slices} of slices",
                frames.len()
            );
            let default = if pool > 16 { frames.len() } else { pool };
            assert_eq!(separate, default as u64);
            assert_eq!((slices, limit), (pool as u64, pool as u64));
            let want = want.get_or_insert(a.clone());
            assert!(*want == a && *want == b && *want == raised, "pool {pool}");
        }
        let mut e = Encoder::with_d3d11(&c, &d).expect("encoder");
        assert!(matches!(
            e.set_registration_limit(0),
            Err(Error::InvalidCall { .. })
        ));
    }

    /// Slices of one array can be in flight together; one slice cannot be
    /// twice, under whatever crop.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn busy_is_per_slice_and_sizes_are_checked_per_frame() {
        let d = D3d11Device::create().expect("device");
        let mut c = cqp(Config::hevc(W, H), 0, 27);
        c.output_delay = Some(3);
        let mut e = Encoder::with_d3d11(&c, &d).expect("encoder");
        let array = d
            .create_texture_array(PixelFormat::Nv12, W, H + 8, 4)
            .expect("array");
        let send = |e: &mut Encoder, t: &D3d11Texture| e.send_texture(&TextureFrame::new(t, 0));
        assert!(
            matches!(send(&mut e, &array[0]), Err(Error::InvalidFrame { .. })),
            "a larger texture is never cropped silently"
        );
        let cropped: Vec<_> = array
            .iter()
            .map(|t| t.cropped(W, H).expect("crop"))
            .collect();
        send(&mut e, &cropped[0]).expect("slice 0");
        send(&mut e, &cropped[1]).expect("slice 1 while slice 0 is in flight");
        assert!(matches!(
            send(&mut e, &cropped[0]),
            Err(Error::InvalidCall { .. })
        ));
        send(&mut e, &cropped[2]).expect("slice 2");
        send(&mut e, &cropped[3]).expect("slice 3");
        assert!(e.receive_packet().expect("receive").is_some());
        // Slice 0 is registered now; another crop of it is still refused.
        assert!(matches!(
            send(&mut e, &array[0]),
            Err(Error::InvalidFrame { .. })
        ));
        send(&mut e, &cropped[0]).expect("slice 0 again");
        assert_eq!(e.input_stats().registrations, 4);
        // The encoder keeps the array alive by itself.
        drop((array, cropped));
        e.finish().expect("finish");
        let mut n = 1;
        while e.receive_packet().expect("packet").is_some() {
            n += 1;
        }
        assert_eq!(n, 5);
    }

    /// A slice of a padded array copied out on the GPU, and written through
    /// its crop, holds the picture.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn cropped_slices_can_be_copied_out_and_written() {
        let d = D3d11Device::create().expect("device");
        for f in [PixelFormat::Nv12, PixelFormat::P010, PixelFormat::Bgra8] {
            let mut c = ull(Config::hevc(W, H));
            c.pixel_format = f;
            let frames = clip(f, W, H, 20);
            let (want, _) = encode(&c, &d, &plain(&d, f, W, H, 4), &frames);
            let array = d.create_texture_array(f, W + 32, H + 8, 4).expect("array");
            let own = d.create_texture(f, W, H).expect("texture");
            let back = d.create_texture_array(f, W, H, 3).expect("array");
            let run = |use_copy: usize| {
                let mut e = Encoder::with_d3d11(&c, &d).expect("encoder");
                stream(&mut e, frames.len(), |e, i| {
                    let t = array[i % 4].cropped(W, H).expect("crop");
                    t.write(&frames[i], shape(f, W, H).0).expect("write");
                    let from = match use_copy {
                        0 => &t,
                        1 => {
                            own.copy_from(&t).expect("copy out");
                            &own
                        }
                        _ => {
                            back[i % 3].copy_from(&t).expect("copy to a slice");
                            &back[i % 3]
                        }
                    };
                    e.send_texture(&TextureFrame::new(from, i as u64))
                        .expect("send");
                })
            };
            for (i, name) in ["written", "copied to a texture", "copied to a slice"]
                .iter()
                .enumerate()
            {
                same(&format!("{f:?} {name}"), &want, &run(i));
            }
        }
    }
}

#[macro_use]
#[path = "common/cuda.rs"]
mod producer;

/// Pictures in CUDA memory.
mod cuda {
    use super::producer::{Layout, Lease, Producer, Surface};
    use super::*;
    use rusty_nvenc::{CudaContext, CudaFrame, CudaPicture, Frame, WatchedEncoder};
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc::channel;
    use std::sync::Arc;
    use std::time::Duration;

    /// The stream of the frames uploaded from CPU memory: today's path.
    fn uploaded(c: &Config, frames: &[Vec<u8>]) -> Vec<u8> {
        let mut e = Encoder::new(c).expect("encoder");
        let bytes = frames.iter().map(|f| f.len() as u64).sum::<u64>();
        let out = stream(&mut e, frames.len(), |e, i| {
            let f = &frames[i];
            if c.pixel_format == PixelFormat::P010 {
                let f: Vec<u16> = f
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                let f = Frame::from_p010(&f, c.width, c.height, i as u64).expect("frame");
                e.send_frame(&f).expect("send");
            } else {
                let f = Frame::from_nv12(f, c.width, c.height, i as u64).expect("frame");
                e.send_frame(&f).expect("send");
            }
        });
        assert_eq!(e.input_stats().host_bytes, bytes, "today's path");
        out
    }

    /// The copying path: the bytes of an upload, from any layout, no byte
    /// through the CPU, and the picture free as soon as the call returns.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn device_copies_give_the_bytes_of_an_upload() {
        let p = Producer::new();
        let cuda = p.borrowed();
        for (size, count) in [((W, H), 30), ((1920, 1080), 5)] {
            for (name, c) in configs(size.0, size.1) {
                let f = c.pixel_format;
                let frames = clip(f, size.0, size.1, count);
                let want = uploaded(&c, &frames);
                for layout in [Layout::Tight, Layout::Padded(8), Layout::Apart] {
                    let s = Surface::new(&p, f, size.0, size.1, layout);
                    let picture = s.picture();
                    let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
                    let got = stream(&mut e, count, |e, i| {
                        s.write(&p, &frames[i]);
                        e.send_cuda(&CudaFrame::new(&picture, i as u64))
                            .expect("send");
                        s.garbage(&p, i as u8);
                    });
                    same(&format!("{name} {size:?} {layout:?}"), &want, &got);
                    let stats = e.input_stats();
                    let bytes = (count * frames[0].len()) as u64;
                    assert_eq!((stats.host_bytes, stats.device_bytes), (0, bytes));
                    assert_eq!(stats.registrations, 0);
                }
            }
        }
    }

    /// The zero-copy path: the bytes of an upload, nothing copied anywhere,
    /// each surface registered once, and each lease given back only when the
    /// driver is done: the producer writes garbage over it at once.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn pictures_read_in_place_give_the_bytes_of_an_upload() {
        let p = Producer::new();
        let cuda = p.borrowed();
        for (size, count) in [((W, H), 40), ((1920, 1080), 6)] {
            for (name, c) in configs(size.0, size.1) {
                let f = c.pixel_format;
                let frames = clip(f, size.0, size.1, count);
                let want = uploaded(&c, &frames);
                for layout in [Layout::Tight, Layout::Padded(8)] {
                    let pool: Vec<_> = (0..12)
                        .map(|_| Surface::new(&p, f, size.0, size.1, layout))
                        .collect();
                    let pictures: Vec<_> = pool.iter().map(Surface::picture).collect();
                    let (give, take) = channel();
                    (0..pool.len()).for_each(|i| give.send(i).unwrap());
                    let mut used = std::collections::HashSet::new();
                    let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
                    let got = stream(&mut e, count, |e, i| {
                        let at = take.try_recv().expect("a surface came back");
                        used.insert(at);
                        pool[at].garbage(&p, i as u8);
                        pool[at].write(&p, &frames[i]);
                        let lease = Lease(at, give.clone());
                        e.send_cuda_in_place(&CudaFrame::new(&pictures[at], i as u64), lease)
                            .expect("send");
                        // Every surface that is back is overwritten now.
                        let back: Vec<_> = take.try_iter().collect();
                        for at in back {
                            pool[at].garbage(&p, 0xee);
                            give.send(at).unwrap();
                        }
                    });
                    same(&format!("{name} {size:?} {layout:?} in place"), &want, &got);
                    let stats = e.input_stats();
                    assert_eq!((stats.host_bytes, stats.device_bytes), (0, 0));
                    assert_eq!(stats.registrations, used.len() as u64);
                    assert_eq!(take.try_iter().count(), pool.len(), "every lease came back");
                }
            }
        }
    }

    /// Pictures still being made when they are sent.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn the_encoder_waits_for_the_producers_stream() {
        let p = Producer::new();
        let cuda = p.borrowed();
        let count = 8;
        for (name, c) in [
            ("hevc ull", ull(Config::hevc(W, H))),
            ("h264 p4 bf2", cqp(Config::h264(W, H), 2, 27)),
        ] {
            let f = c.pixel_format;
            let frames = clip(f, W, H, count);
            let want = uploaded(&c, &frames);
            let stash: Vec<_> = frames
                .iter()
                .map(|f| {
                    let s = Surface::new(&p, c.pixel_format, W, H, Layout::Tight);
                    s.write(&p, f);
                    s
                })
                .collect();
            for in_place in [false, true] {
                for ordered in [true, false] {
                    let pool: Vec<_> = (0..count)
                        .map(|_| Surface::new(&p, f, W, H, Layout::Tight))
                        .collect();
                    let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
                    let got = stream(&mut e, count, |e, i| {
                        let picture = pool[i].picture();
                        p.pause();
                        pool[i].write_from(&p, &stash[i]);
                        let mut frame = CudaFrame::new(&picture, i as u64);
                        if ordered {
                            // SAFETY: a live stream of the same context.
                            frame = unsafe { frame.after_stream(p.stream) };
                        }
                        if in_place {
                            e.send_cuda_in_place(&frame, ()).expect("send");
                        } else {
                            e.send_cuda(&frame).expect("send");
                        }
                    });
                    p.wait();
                    println!(
                        "{name}, in place {in_place}, ordered {ordered}: {}",
                        got == want
                    );
                    // Not told of the stream, it must have read too early:
                    // else this test proves nothing.
                    assert_eq!(got == want, ordered);
                }
            }
        }
    }

    /// The caller's context outlives everything made on it, and is never left
    /// current or taken away.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_borrowed_context_is_left_as_it_was() {
        let p = Producer::new();
        assert_eq!(Producer::current(), p.context);
        let owner = Arc::new(());
        for round in 0..5 {
            // SAFETY: a live context, destroyed after everything here.
            let cuda = unsafe { CudaContext::from_raw(p.context, Arc::clone(&owner)) };
            let cuda = Arc::new(cuda.expect("borrow"));
            assert_eq!(cuda.as_raw(), p.context);
            if round == 0 {
                println!("{}", cuda.device_name().expect("name"));
            }
            let s = Surface::new(&p, PixelFormat::Nv12, W, H, Layout::Tight);
            let mut e = Encoder::with_cuda(&ull(Config::hevc(W, H)), &cuda).expect("encoder");
            drop(cuda);
            assert_eq!(
                Arc::strong_count(&owner),
                2,
                "the encoder keeps the context"
            );
            e.encode_cuda(&CudaFrame::new(&s.picture(), 0))
                .expect("encode")
                .expect("packet");
            e.encode_cuda_in_place(&CudaFrame::new(&s.picture(), 1), ())
                .expect("encode")
                .expect("packet");
            // One in flight when it is dropped.
            e.send_cuda_in_place(&CudaFrame::new(&s.picture(), 2), ())
                .expect("send");
            drop(e);
            assert_eq!(Arc::strong_count(&owner), 1);
            assert_eq!(Producer::current(), p.context);
            // The context still works.
            s.garbage(&p, 1);
            cu!(cuMemFree_v2(s.planes.luma => u64));
        }
        // SAFETY: null is allowed and refused.
        let null = unsafe { CudaContext::from_raw(core::ptr::null_mut(), ()) };
        assert!(matches!(null, Err(Error::InvalidCall { .. })));
    }

    /// Owners and leases: held exactly as long as the documentation says.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn memory_is_held_while_registered_and_leases_until_the_packet() {
        let p = Producer::new();
        let cuda = p.borrowed();
        let mut c = cqp(Config::hevc(W, H), 0, 27);
        c.output_delay = Some(2);
        let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
        let owner = Arc::new(());
        let back = Arc::new(AtomicUsize::new(0));
        struct Count(Arc<AtomicUsize>);
        impl Drop for Count {
            fn drop(&mut self) {
                self.0.fetch_add(1, SeqCst);
            }
        }
        let surfaces: Vec<_> = (0..4)
            .map(|_| Surface::new(&p, PixelFormat::Nv12, W, H, Layout::Tight))
            .collect();
        for (i, s) in surfaces.iter().enumerate() {
            // SAFETY: as in `Surface::picture`.
            let picture = unsafe { CudaPicture::from_raw(s.planes, Arc::clone(&owner)) };
            let picture = picture.expect("picture");
            let frame = CudaFrame::new(&picture, i as u64);
            e.send_cuda_in_place(&frame, Count(Arc::clone(&back)))
                .expect("send");
            if i == 0 {
                let again = e.send_cuda_in_place(&frame, Count(Arc::clone(&back)));
                assert!(
                    matches!(again, Err(Error::InvalidCall { .. })),
                    "still encoding"
                );
                assert_eq!(
                    back.swap(0, SeqCst),
                    1,
                    "a refused lease comes back at once"
                );
            }
        }
        // Four announced, two kept back: two packets come out.
        for n in 1..=2 {
            assert_eq!(back.load(SeqCst), n - 1);
            assert!(e.receive_packet().expect("receive").is_some());
            assert_eq!(back.load(SeqCst), n);
        }
        assert!(e.receive_packet().expect("receive").is_none());
        assert_eq!(Arc::strong_count(&owner), 5, "all four are registered");
        e.release_inputs();
        assert_eq!(Arc::strong_count(&owner), 3, "two are still being encoded");
        e.set_registration_limit(1).expect("limit");
        e.finish().expect("finish");
        while e.receive_packet().expect("receive").is_some() {}
        assert_eq!(back.load(SeqCst), 4);
        assert_eq!(Arc::strong_count(&owner), 2, "the limit is one");
        drop(e);
        assert_eq!(Arc::strong_count(&owner), 1);

        // Dropped with a picture in flight, the encoder gives both back.
        let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
        // SAFETY: as in `Surface::picture`.
        let picture = unsafe { CudaPicture::from_raw(surfaces[0].planes, Arc::clone(&owner)) };
        let frame = CudaFrame::new(picture.as_ref().expect("picture"), 0);
        e.send_cuda_in_place(&frame, Count(Arc::clone(&back)))
            .expect("send");
        drop(picture);
        assert_eq!((back.load(SeqCst), Arc::strong_count(&owner)), (4, 2));
        drop(e);
        assert_eq!((back.load(SeqCst), Arc::strong_count(&owner)), (5, 1));
    }

    /// A driver call that never returns keeps the picture's owner and lease,
    /// whatever becomes of the encoder.
    #[cfg(feature = "fault-injection")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_stuck_call_keeps_the_picture() {
        // The worker never comes back, so neither may the context.
        let p = core::mem::ManuallyDrop::new(Producer::new());
        let mut c = ull(Config::hevc(W, H));
        c.fault = Some(rusty_nvenc::Fault::StuckEncode(0));
        let s = Surface::new(&p, PixelFormat::Nv12, W, H, Layout::Tight);
        let owner = Arc::new(());
        // SAFETY: as in `Surface::picture`.
        let picture = unsafe { CudaPicture::from_raw(s.planes, Arc::clone(&owner)) };
        let picture = picture.expect("picture");
        let (give, take) = channel();
        let mut e =
            WatchedEncoder::with_cuda(&c, &p.borrowed(), Duration::from_secs(5)).expect("encoder");
        let sent = e.encode_cuda_in_place(&CudaFrame::new(&picture, 0), Lease(7, give));
        assert!(matches!(sent, Err(Error::Timeout)), "{sent:?}");
        drop((e, picture));
        assert_eq!(take.try_recv(), Err(std::sync::mpsc::TryRecvError::Empty));
        assert_eq!(Arc::strong_count(&owner), 2);
    }

    /// Which pitches the driver reads in place. A pitch it takes must give the
    /// right picture, and one it refuses a typed error.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn an_odd_pitch_is_read_right_or_refused() {
        let p = Producer::new();
        let cuda = p.borrowed();
        let c = ull(Config::hevc(W, H));
        let frames = clip(PixelFormat::Nv12, W, H, 12);
        let want = uploaded(&c, &frames);
        for pitch in [640usize, 641, 642, 644, 648, 656, 672, 704, 768, 1024] {
            let s = Surface::new(&p, PixelFormat::Nv12, W, H, Layout::Pitch(pitch));
            let picture = s.picture();
            for in_place in [false, true] {
                let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
                let mut out = Vec::new();
                let mut refused = None;
                for (i, f) in frames.iter().enumerate() {
                    s.write(&p, f);
                    let frame = CudaFrame::new(&picture, i as u64);
                    let packet = if in_place {
                        e.encode_cuda_in_place(&frame, ())
                    } else {
                        e.encode_cuda(&frame)
                    };
                    match packet {
                        Ok(packet) => out.extend(packet.expect("packet").data),
                        Err(error) => {
                            refused = Some(error);
                            break;
                        }
                    }
                }
                println!(
                    "pitch {pitch}, in place {in_place}: {}",
                    match &refused {
                        Some(e) => e.to_string(),
                        None => format!("same bytes: {}", out == want),
                    }
                );
                if in_place && pitch % 4 != 0 {
                    assert!(
                        matches!(refused, Some(Error::Driver { .. })),
                        "pitch {pitch}: {refused:?}"
                    );
                } else {
                    assert!(refused.is_none(), "pitch {pitch}: {refused:?}");
                    assert!(out == want, "pitch {pitch}");
                }
            }
        }
    }

    /// Everything that does not fit is refused, and the encoder goes on.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn wrong_pictures_are_refused_and_do_no_harm() {
        let p = Producer::new();
        let cuda = p.borrowed();
        let c = ull(Config::hevc(W, H));
        let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
        let new = |f, w, h, layout| Surface::new(&p, f, w, h, layout).picture();
        let free = e.free_slots();
        let good = new(PixelFormat::Nv12, W, H, Layout::Tight);
        let mut foreign = Surface::new(&p, PixelFormat::Nv12, W, H, Layout::Tight);
        let own = CudaContext::create(0).expect("another context");
        foreign.planes.context = own.as_raw();
        for (what, bad) in [
            ("size", new(PixelFormat::Nv12, W * 2, H, Layout::Tight)),
            ("format", new(PixelFormat::P010, W, H, Layout::Tight)),
            ("context", foreign.picture()),
        ] {
            let frame = CudaFrame::new(&bad, 0);
            let copied = e.send_cuda(&frame);
            assert!(matches!(copied, Err(Error::InvalidFrame { .. })), "{what}");
            let placed = e.send_cuda_in_place(&frame, ());
            assert!(matches!(placed, Err(Error::InvalidFrame { .. })), "{what}");
        }
        let apart = new(PixelFormat::Nv12, W, H, Layout::Apart);
        let placed = e.send_cuda_in_place(&CudaFrame::new(&apart, 0), ());
        assert!(
            matches!(placed, Err(Error::InvalidFrame { .. })),
            "{placed:?}"
        );
        // A stream named for a picture of one context, sent with another's.
        let theirs = foreign.picture();
        // SAFETY: the default stream; the frame is refused before it is used.
        let mut swapped = unsafe { CudaFrame::new(&theirs, 0).after_stream(core::ptr::null_mut()) };
        swapped.picture = &good;
        for sent in [e.send_cuda(&swapped), e.send_cuda_in_place(&swapped, ())] {
            assert!(matches!(sent, Err(Error::InvalidFrame { .. })), "{sent:?}");
        }
        assert_eq!(e.free_slots(), free);
        let frame = CudaFrame::new(&good, 9);
        assert_eq!(
            e.encode_cuda(&frame).expect("encode").expect("packet").pts,
            9
        );
        assert!(e
            .encode_cuda_in_place(&frame, ())
            .expect("encode")
            .is_some());

        // An encoder that stops at another size lets go of the old pictures.
        let mut c = c.clone();
        c.max_size = Some((W, H));
        let mut e = Encoder::with_cuda(&c, &cuda).expect("encoder");
        assert!(e
            .encode_cuda_in_place(&frame, ())
            .expect("encode")
            .is_some());
        e.resize(W / 2, H / 2).expect("resize");
        let old = e.send_cuda_in_place(&frame, ());
        assert!(matches!(old, Err(Error::InvalidFrame { .. })));
        let small = new(PixelFormat::Nv12, W / 2, H / 2, Layout::Tight);
        let frame = CudaFrame::new(&small, 10);
        let packet = e.encode_cuda_in_place(&frame, ()).expect("encode");
        assert!(packet.expect("packet").keyframe);
        e.finish().expect("finish");
        assert!(matches!(
            e.send_cuda(&frame),
            Err(Error::InvalidCall { .. })
        ));
        #[cfg(target_os = "windows")]
        {
            let d = rusty_nvenc::D3d11Device::create().expect("device");
            let mut e = Encoder::with_d3d11(&c, &d).expect("encoder");
            let sent = e.send_cuda(&CudaFrame::new(&good, 0));
            assert!(matches!(sent, Err(Error::InvalidCall { .. })));
        }
    }

    /// The same through the encoder with a time limit.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_watched_encoder_takes_cuda_pictures() {
        let p = Producer::new();
        let cuda = p.borrowed();
        let c = ull(Config::hevc(W, H));
        let frames = clip(PixelFormat::Nv12, W, H, 20);
        let want = uploaded(&c, &frames);
        let s = Surface::new(&p, PixelFormat::Nv12, W, H, Layout::Padded(8));
        let picture = s.picture();
        for in_place in [false, true] {
            let mut e =
                WatchedEncoder::with_cuda(&c, &cuda, Duration::from_secs(20)).expect("encoder");
            e.set_registration_limit(2).expect("limit");
            let (give, take) = channel();
            let mut out = Vec::new();
            for (i, f) in frames.iter().enumerate() {
                s.write(&p, f);
                let frame = CudaFrame::new(&picture, i as u64);
                let packet = if in_place {
                    let packet = e.encode_cuda_in_place(&frame, Lease(i, give.clone()));
                    assert_eq!(take.try_recv(), Ok(i), "free again");
                    packet
                } else {
                    e.encode_cuda(&frame)
                };
                out.extend(packet.expect("encode").expect("packet").data);
                s.garbage(&p, i as u8);
            }
            // SAFETY: a live stream; the frame is refused before it is used.
            let frame = unsafe { CudaFrame::new(&picture, 0).after_stream(p.stream) };
            assert!(matches!(
                e.encode_cuda(&frame),
                Err(Error::InvalidCall { .. })
            ));
            e.release_inputs().expect("release");
            same(&format!("watched, in place {in_place}"), &want, &out);
        }
    }
}
