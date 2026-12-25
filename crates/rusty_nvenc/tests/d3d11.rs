//! Direct3D 11 texture input on a real GPU (native Windows).
//!
//! `#[ignore]`d like the other hardware tests. Run with
//!
//! ```sh
//! cargo test -p rusty_nvenc --release --test d3d11 -- --ignored --test-threads 1 --nocapture
//! ```

#![cfg(all(target_arch = "x86_64", target_os = "windows"))]

use rusty_nvenc::{
    Bitrate, Codec, Config, D3d11Device, D3d11Texture, Encoder, EntropyCoding, Error, Frame,
    PixelFormat, Preset, Profile, RateControl, Sample, TextureFrame, Tuning,
};

const W: u32 = 640;
const H: u32 = 360;

/// A moving gradient with noise, in 10-bit values, NV12 layout.
fn clip(frames: usize) -> Vec<Vec<u16>> {
    let (w, h) = (W as usize, H as usize);
    let mut seed = 0x1234_5678u32;
    (0..frames)
        .map(|t| {
            (0..w * h * 3 / 2)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let (x, y) = (i % w, i / w);
                    (((x + 5 * t) * 2 + y * 3) % 800 + 80) as u16 + (seed >> 28) as u16
                })
                .collect()
        })
        .collect()
}

fn nv12(clip: &[Vec<u16>]) -> Vec<Vec<u8>> {
    let to8 = |f: &Vec<u16>| f.iter().map(|v| (v >> 2) as u8).collect();
    clip.iter().map(to8).collect()
}

fn p010(clip: &[Vec<u16>]) -> Vec<Vec<u16>> {
    let shift = |f: &Vec<u16>| f.iter().map(|v| v << 6).collect();
    clip.iter().map(shift).collect()
}

fn frame<S: Sample>(data: &[S], pts: u64) -> Frame<'_, S> {
    let (w, luma) = (W as usize, (W * H) as usize);
    Frame {
        y: &data[..luma],
        y_stride: w,
        uv: &data[luma..],
        uv_stride: w,
        pts,
        duration: 1,
        force_keyframe: pts == 7,
    }
}

/// The stream of a clip uploaded from CPU memory.
fn from_memory<S: Sample>(c: &Config, clip: &[Vec<S>]) -> Vec<u8> {
    let mut e = Encoder::new(c).expect("CUDA encoder");
    let mut out = Vec::new();
    for (i, f) in clip.iter().enumerate() {
        if let Some(p) = e.encode(&frame(f, i as u64)).expect("encode") {
            out.extend(p.data);
        }
    }
    e.finish().expect("finish");
    while let Some(p) = e.receive_packet().expect("packet") {
        out.extend(p.data);
    }
    out
}

/// The stream of the same clip from `pool` textures, used in turn.
fn from_textures(c: &Config, device: &D3d11Device, clip: &[Vec<u8>], pool: usize) -> Vec<u8> {
    let mut e = Encoder::with_d3d11(c, device).expect("D3D11 encoder");
    let textures: Vec<D3d11Texture> = (0..pool)
        .map(|_| {
            device
                .create_texture(c.pixel_format, W, H)
                .expect("texture")
        })
        .collect();
    let pitch = W as usize * c.pixel_format.bytes_per_sample();
    let (mut out, mut count) = (Vec::new(), 0u64);
    let mut take = |e: &mut Encoder| {
        while let Some(p) = e.receive_packet().expect("packet") {
            assert_eq!(p.duration, 1);
            out.extend(p.data);
            count += 1;
        }
    };
    for (i, f) in clip.iter().enumerate() {
        let t = &textures[i % pool];
        t.write(f, pitch).expect("write");
        let mut tf = TextureFrame::new(t, i as u64);
        tf.duration = 1;
        tf.force_keyframe = i == 7;
        e.send_texture(&tf).expect("send_texture");
        take(&mut e);
    }
    e.finish().expect("finish");
    take(&mut e);
    assert_eq!(count, clip.len() as u64);
    out
}

fn bytes(clip: &[Vec<u16>]) -> Vec<Vec<u8>> {
    let le = |f: &Vec<u16>| f.iter().flat_map(|v| v.to_le_bytes()).collect();
    clip.iter().map(le).collect()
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

/// A picture read from a texture codes to the same bytes as the same picture
/// uploaded: nothing on the way changes it.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn textures_give_the_bytes_an_upload_gives() {
    let device = D3d11Device::create().expect("device");
    let clip = clip(45);
    let (eight, ten) = (nv12(&clip), p010(&clip));
    let ten_bytes = bytes(&ten);
    let (h264, hevc, av1) = (Config::h264(W, H), Config::hevc(W, H), Config::av1(W, H));
    for (name, c) in [
        ("h264 ull cbr", ull(h264.clone())),
        ("hevc ull cbr", ull(hevc.clone())),
        ("av1 ull cbr", ull(av1.clone())),
        ("h264 p1", cqp(h264.clone(), Preset::P1, 0, 27)),
        ("h264 p4 bf2", cqp(h264.clone(), Preset::P4, 2, 27)),
        ("hevc p4 bf2", cqp(hevc.clone(), Preset::P4, 2, 27)),
        (
            "hevc p7 bf2 lookahead",
            cqp(hevc.clone(), Preset::P7, 2, 27),
        ),
        ("av1 p4 bf2", cqp(av1.clone(), Preset::P4, 2, 100)),
    ] {
        let a = from_memory(&c, &eight);
        let b = from_textures(&c, &device, &eight, 40);
        assert!(a.len() > 10_000, "{name}: {} bytes", a.len());
        assert!(
            a == b,
            "{name}: {} bytes uploaded, {} from textures",
            a.len(),
            b.len()
        );
        println!("{name}: {} bytes, identical", a.len());
    }
    for (name, mut c) in [
        ("hevc main10 p4 bf2", cqp(hevc, Preset::P4, 2, 27)),
        ("av1 10-bit p1", cqp(av1, Preset::P1, 0, 100)),
    ] {
        c.pixel_format = PixelFormat::P010;
        let a = from_memory(&c, &ten);
        let b = from_textures(&c, &device, &ten_bytes, 40);
        assert!(
            a == b,
            "{name}: {} bytes uploaded, {} from textures",
            a.len(),
            b.len()
        );
        println!("{name}: {} bytes, identical", a.len());
    }
}

/// More textures than the encoder remembers, one texture for every frame, and
/// letting go of them between frames: all the same stream.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn any_rotation_of_textures_gives_the_same_stream() {
    let device = D3d11Device::create().expect("device");
    let clip = nv12(&clip(60));
    let c = ull(Config::hevc(W, H));
    let want = from_memory(&c, &clip);
    for pool in [1, 2, Encoder::MAX_TEXTURES + 5] {
        assert!(
            from_textures(&c, &device, &clip, pool) == want,
            "{pool} textures"
        );
    }
    let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
    let t = device
        .create_texture(PixelFormat::Nv12, W, H)
        .expect("texture");
    let source = device
        .create_texture(PixelFormat::Nv12, W, H)
        .expect("texture");
    let mut out = Vec::new();
    for (i, f) in clip.iter().enumerate() {
        source.write(f, W as usize).expect("write");
        t.copy_from(&source).expect("copy");
        let mut tf = TextureFrame::new(&t, i as u64);
        tf.force_keyframe = i == 7;
        out.extend(e.encode_texture(&tf).expect("encode").expect("packet").data);
        e.release_textures();
    }
    assert!(out == want, "released between frames");
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn wrong_textures_and_frames_are_refused_and_do_no_harm() {
    let device = D3d11Device::create().expect("device");
    let clip = nv12(&clip(12));
    let mut c = cqp(Config::hevc(W, H), Preset::P1, 0, 27);
    c.output_delay = Some(2);
    let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
    let free = e.free_slots();
    let texture = |d: &D3d11Device, f, w, h| d.create_texture(f, w, h).expect("texture");
    let send = |e: &mut Encoder, t: &D3d11Texture| e.send_texture(&TextureFrame::new(t, 0));
    let is_frame = |r| matches!(r, Err(Error::InvalidFrame { .. }));
    let is_call = |r| matches!(r, Err(Error::InvalidCall { .. }));

    assert!(is_frame(send(
        &mut e,
        &texture(&device, PixelFormat::Nv12, W * 2, H)
    )));
    assert!(is_frame(send(
        &mut e,
        &texture(&device, PixelFormat::Bgra8, W, H)
    )));
    let other = D3d11Device::create().expect("second device");
    assert!(is_frame(send(
        &mut e,
        &texture(&other, PixelFormat::Nv12, W, H)
    )));
    assert!(is_call(e.alloc_pinned_frame::<u8>().map(|_| ())));
    assert_eq!(e.free_slots(), free);

    let t = texture(&device, PixelFormat::Nv12, W, H);
    assert!(is_frame(t.write(&clip[0], W as usize - 1)));
    assert!(is_frame(t.write(&clip[0][1..], W as usize)));
    t.write(&clip[0], W as usize).expect("write");
    send(&mut e, &t).expect("first frame");
    assert!(is_call(send(&mut e, &t)), "a texture still being encoded");

    // The queue is as deep as before, and a full one keeps the texture usable.
    let more: Vec<_> = (0..free)
        .map(|_| texture(&device, PixelFormat::Nv12, W, H))
        .collect();
    for t in &more[..free - 1] {
        t.write(&clip[1], W as usize).expect("write");
        send(&mut e, t).expect("room");
    }
    assert_eq!(e.free_slots(), 0);
    assert_eq!(send(&mut e, &more[free - 1]), Err(Error::QueueFull));
    let mut packets = 0;
    while e.receive_packet().expect("packet").is_some() {
        packets += 1;
    }
    send(&mut e, &more[free - 1]).expect("after the queue drained");
    e.finish().expect("finish");
    while e.receive_packet().expect("packet").is_some() {
        packets += 1;
    }
    assert_eq!(packets, free + 1);
    assert!(is_call(send(&mut e, &t)), "after finish");

    let mut cuda = Encoder::new(&c).expect("CUDA encoder");
    assert!(is_call(send(&mut cuda, &t)), "texture to a CUDA encoder");
    // Direct3D has no planar 4:2:0 texture.
    c.pixel_format = PixelFormat::Yuv420p;
    assert!(matches!(
        Encoder::with_d3d11(&c, &device),
        Err(Error::UnsupportedConfig { .. })
    ));
}

/// Dropping an encoder in the middle of everything, with pictures in flight,
/// and using its textures afterwards.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn an_encoder_dropped_mid_stream_leaves_the_textures_usable() {
    let device = D3d11Device::create().expect("device");
    let clip = nv12(&clip(8));
    for b in [0, 2] {
        let c = cqp(Config::h264(W, H), Preset::P4, b, 27);
        let textures: Vec<_> = (0..4)
            .map(|_| {
                device
                    .create_texture(PixelFormat::Nv12, W, H)
                    .expect("texture")
            })
            .collect();
        for _ in 0..10 {
            let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
            for (t, f) in textures.iter().zip(&clip) {
                t.write(f, W as usize).expect("write");
                e.send_texture(&TextureFrame::new(t, 0)).expect("send");
            }
        }
        // The encoder outlives the caller's handles too.
        let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
        for t in textures {
            e.send_texture(&TextureFrame::new(&t, 0)).expect("send");
        }
        e.finish().expect("finish");
        let mut n = 0;
        while e.receive_packet().expect("packet").is_some() {
            n += 1;
        }
        assert_eq!(n, 4);
    }
}

/// An encoder and its textures used from another thread than they were made on.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn the_encoder_moves_between_threads() {
    let device = D3d11Device::create().expect("device");
    let clip = nv12(&clip(20));
    let c = ull(Config::hevc(W, H));
    let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
    let t = device
        .create_texture(PixelFormat::Nv12, W, H)
        .expect("texture");
    for part in clip.chunks(5) {
        (e, ()) = std::thread::scope(|s| {
            let t = &t;
            s.spawn(move || {
                for f in part {
                    t.write(f, W as usize).expect("write");
                    e.encode_texture(&TextureFrame::new(t, 0))
                        .expect("encode")
                        .expect("packet");
                }
                (e, ())
            })
            .join()
            .expect("thread")
        });
    }
}

/// What a remote desktop host runs: BGRA in, H.264 Baseline with CAVLC out,
/// a packet from every call, and an IDR exactly where one is asked for.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn bgra_to_baseline_with_a_packet_per_call_and_idrs_on_request() {
    let device = D3d11Device::create().expect("device");
    let mut c = Config::h264(W, H);
    c.preset = Preset::P1;
    c.tuning = Tuning::UltraLowLatency;
    c.profile = Profile::H264Baseline;
    c.h264.entropy_coding = Some(EntropyCoding::Cavlc);
    c.rate_control = RateControl::const_qp(26);
    c.gop_length = Some(Config::INFINITE_GOP);
    c.b_frames = Some(0);
    c.output_delay = Some(0);
    c.pixel_format = PixelFormat::Bgra8;
    let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
    let textures: Vec<_> = (0..3)
        .map(|_| {
            device
                .create_texture(PixelFormat::Bgra8, W, H)
                .expect("texture")
        })
        .collect();
    let mut stream = Vec::new();
    for i in 0..60usize {
        let t = &textures[i % 3];
        let data: Vec<u8> = (0..(W * H) as usize)
            .flat_map(|k| [(k + 9 * i) as u8, (k / 640 + i) as u8, (k / 7) as u8, 255])
            .collect();
        t.write(&data, W as usize * 4).expect("write");
        let mut f = TextureFrame::new(t, i as u64);
        f.force_keyframe = [17, 18, 40].contains(&i);
        let p = e
            .encode_texture(&f)
            .expect("encode")
            .expect("a packet per call");
        assert_eq!((p.pts, p.frame_index as usize), (i as u64, i));
        assert_eq!(p.keyframe, i == 0 || f.force_keyframe, "frame {i}");
        let nals: Vec<u8> = p
            .data
            .windows(4)
            .filter(|w| w[..3] == [0, 0, 1])
            .map(|w| w[3] & 31)
            .collect();
        assert_eq!(
            nals.contains(&7) && nals.contains(&8),
            p.keyframe,
            "SPS and PPS, frame {i}"
        );
        if i == 0 {
            let sps = p
                .data
                .windows(5)
                .find(|w| w[..4] == [0, 0, 1, 0x67])
                .expect("SPS");
            assert_eq!(sps[4], 66, "Baseline");
        }
        stream.extend(p.data);
    }
    let frames = rusty_h264::Decoder::new()
        .decode_stream(&stream)
        .expect("decode");
    assert_eq!(frames.len(), 60);
}

/// BGRA: the right colours, converted by the GPU.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn bgra_textures_keep_their_colours() {
    let device = D3d11Device::create().expect("device");
    for codec in [Codec::H264, Codec::Hevc] {
        let mut c = match codec {
            Codec::H264 => Config::h264(W, H),
            _ => Config::hevc(W, H),
        };
        c = cqp(c, Preset::P4, 0, 10);
        c.pixel_format = PixelFormat::Bgra8;
        for [r, g, b] in [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 255],
            [200, 120, 40],
        ] {
            let t = device
                .create_texture(PixelFormat::Bgra8, W, H)
                .expect("texture");
            let data: Vec<u8> = (0..W * H).flat_map(|_| [b, g, r, 255]).collect();
            t.write(&data, W as usize * 4).expect("write");
            let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
            e.send_texture(&TextureFrame::new(&t, 0)).expect("send");
            e.finish().expect("finish");
            let packet = e.receive_packet().expect("packet").expect("one");
            let got = middle_pixel(codec, &packet.data);
            let want = |kr: f64, kb: f64| {
                let [r, g, b] = [r, g, b].map(|v| f64::from(v) / 255.0);
                let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                let cb = (b - y) / (2.0 * (1.0 - kb));
                let cr = (r - y) / (2.0 * (1.0 - kr));
                [16.0 + 219.0 * y, 128.0 + 224.0 * cb, 128.0 + 224.0 * cr]
            };
            let off = |w: [f64; 3]| {
                (0..3)
                    .map(|k| (w[k] - f64::from(got[k])).abs())
                    .fold(0.0, f64::max)
            };
            let (bt601, bt709) = (off(want(0.299, 0.114)), off(want(0.2126, 0.0722)));
            println!(
                "{codec:?} rgb {:?}: yuv {got:?}, off by {bt601:.1} (BT.601) {bt709:.1} (BT.709)",
                [r, g, b]
            );
            assert!(bt601 < 3.0, "not BT.601 limited range");
        }
    }
}

fn middle_pixel(codec: Codec, stream: &[u8]) -> [u16; 3] {
    let (w, h) = (W as usize, H as usize);
    if codec == Codec::H264 {
        let f = rusty_h264::Decoder::new()
            .decode_stream(stream)
            .expect("decode");
        let c = h / 4 * (w / 2) + w / 4;
        return [f[0].y[h / 2 * w + w / 2], f[0].u[c], f[0].v[c]].map(u16::from);
    }
    let mut d = rusty_h265::Decoder::new();
    d.push_annexb(stream, None).expect("decode");
    d.flush();
    let f = d.next_frame().expect("frame");
    [(0, w / 2, h / 2), (1, w / 4, h / 4), (2, w / 4, h / 4)].map(|(k, x, y)| {
        let p = &f.picture.planes[k];
        p.data[y * p.stride + x]
    })
}

/// Frames in CPU memory through the Direct3D 11 encoder: the same bytes as
/// through CUDA, 8-bit and 10-bit, with B-frames, and across a resize.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn cpu_frames_through_direct3d_give_the_cuda_bytes() {
    fn all<S: Sample>(e: &mut Encoder, clip: &[Vec<S>]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, f) in clip.iter().enumerate() {
            if let Some(p) = e.encode(&frame(f, i as u64)).expect("encode") {
                out.extend(p.data);
            }
        }
        e.finish().expect("finish");
        while let Some(p) = e.receive_packet().expect("packet") {
            out.extend(p.data);
        }
        out
    }
    fn resized(e: &mut Encoder, clip: &[Vec<u8>]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, f) in clip.iter().enumerate() {
            out.extend(
                e.encode(&frame(f, i as u64))
                    .expect("encode")
                    .into_iter()
                    .flat_map(|p| p.data),
            );
        }
        out.extend(
            e.resize(W / 2, H / 2)
                .expect("resize")
                .into_iter()
                .flat_map(|p| p.data),
        );
        for t in 0..10u8 {
            let small = vec![60 + t; (W * H / 4 * 3 / 2) as usize];
            let f = Frame::from_nv12(&small, W / 2, H / 2, 100 + u64::from(t)).expect("frame");
            out.extend(
                e.encode(&f)
                    .expect("encode")
                    .into_iter()
                    .flat_map(|p| p.data),
            );
        }
        out
    }
    let device = D3d11Device::create().expect("device");
    let clip = clip(40);
    let (eight, ten) = (nv12(&clip), p010(&clip));
    let both = |c: &Config, run: &dyn Fn(&mut Encoder) -> Vec<u8>| {
        let a = run(&mut Encoder::new(c).expect("CUDA encoder"));
        let b = run(&mut Encoder::with_d3d11(c, &device).expect("D3D11 encoder"));
        assert!(a.len() > 10_000);
        assert!(
            a == b,
            "{}: {} bytes through CUDA, {} through Direct3D",
            c.codec,
            a.len(),
            b.len()
        );
        println!("{}: {} bytes, identical", c.codec, a.len());
    };
    both(&ull(Config::hevc(W, H)), &|e| all(e, &eight));
    both(&cqp(Config::h264(W, H), Preset::P4, 2, 27), &|e| {
        all(e, &eight)
    });
    let mut c = cqp(Config::hevc(W, H), Preset::P4, 2, 27);
    c.pixel_format = PixelFormat::P010;
    both(&c, &|e| all(e, &ten));
    let mut c = ull(Config::h264(W, H));
    c.max_size = Some((W, H));
    both(&c, &|e| resized(e, &eight[..10]));
}

/// Resizing a texture encoder: textures of the new size are taken, those of
/// the old size refused.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_texture_encoder_resizes() {
    let device = D3d11Device::create().expect("device");
    let mut c = ull(Config::hevc(W, H));
    c.max_size = Some((W, H));
    let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
    let big = device
        .create_texture(PixelFormat::Nv12, W, H)
        .expect("texture");
    let small = device
        .create_texture(PixelFormat::Nv12, W / 2, H / 2)
        .expect("texture");
    for i in 0..5 {
        e.encode_texture(&TextureFrame::new(&big, i))
            .expect("encode")
            .expect("packet");
    }
    assert!(
        e.resize(W / 2, H / 2).expect("resize").is_empty(),
        "delay 0 holds nothing"
    );
    assert!(matches!(
        e.send_texture(&TextureFrame::new(&big, 5)),
        Err(Error::InvalidFrame { .. })
    ));
    let p = e
        .encode_texture(&TextureFrame::new(&small, 5))
        .expect("encode")
        .expect("packet");
    assert!(p.keyframe);
    assert!(matches!(
        e.resize(W * 2, H),
        Err(Error::InvalidConfig { .. })
    ));
}
