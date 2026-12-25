//! Tests that need an NVIDIA GPU and driver. Each is `#[ignore]`d:
//!
//! ```sh
//! cargo test --release -p rusty_nvdec --features fault-injection --test hardware -- \
//!     --ignored --test-threads 1
//! ```
//!
//! They decode the small streams in `tests/data`; `examples/nvdec_gate.rs`
//! compares whole corpora with FFmpeg.
#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::sync::{Arc, Barrier};

use rusty_nvdec::{
    ChromaFormat, Codec, Config, CudaContext, Decoder, Driver, Error, Frame, Metadata, PictureType,
    PixelFormat, Wait,
};

/// 12 frames, 98x66, two B-frames between references, made with x264.
const CLIP: &[u8] = include_bytes!("data/clip.264");
const FRAMES: usize = 12;

/// The packets of an IVF file.
fn ivf(data: &[u8]) -> Vec<&[u8]> {
    let mut rest = &data[32..];
    let mut out = Vec::new();
    while let Some((header, after)) = rest.split_first_chunk::<12>() {
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let (packet, after) = after.split_at(size as usize);
        out.push(packet);
        rest = after;
    }
    out
}

/// Sends packets and takes every frame; the packets' errors by number.
fn decode_packets(config: &Config, packets: &[&[u8]]) -> (Vec<Frame>, Vec<(usize, Error)>) {
    let mut decoder = Decoder::new(config).unwrap();
    let (mut out, mut errors) = (Vec::new(), Vec::new());
    for (i, packet) in packets.iter().enumerate() {
        if let Err(e) = decoder.send_packet(packet, Some(i as i64)) {
            errors.push((i, e));
        }
        drain(&mut decoder, &mut out);
    }
    decoder.finish().unwrap();
    drain(&mut decoder, &mut out);
    (out, errors)
}

fn drain(decoder: &mut Decoder, out: &mut Vec<Frame>) {
    while let Some(frame) = decoder.receive_frame().unwrap() {
        out.push(frame);
    }
}

fn decode_all(config: &Config, chunk: usize) -> (Vec<Frame>, u64) {
    let mut decoder = Decoder::new(config).unwrap();
    let mut out = Vec::new();
    for piece in CLIP.chunks(chunk) {
        decoder.send_packet(piece, None).unwrap();
        drain(&mut decoder, &mut out);
    }
    decoder.finish().unwrap();
    drain(&mut decoder, &mut out);
    (out, decoder.moved_frames())
}

fn pixels(frames: &[Frame]) -> Vec<&[u8]> {
    frames.iter().map(Frame::data).collect()
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn capabilities_are_sane() {
    let driver = Driver::load().unwrap();
    let cuda = CudaContext::create(0).unwrap();
    let caps = driver
        .capabilities(&cuda, Codec::H264, ChromaFormat::Yuv420, 8)
        .unwrap();
    assert!(caps.supported && caps.outputs(PixelFormat::Nv12) && caps.engines >= 1);
    assert!(caps.max_size.0 >= 4096 && caps.max_size.1 >= 4096);
    assert!(caps.min_size.0 > 0 && caps.min_size.0 <= 64);
    // No NVDEC decodes 12-bit H.264.
    let none = driver
        .capabilities(&cuda, Codec::H264, ChromaFormat::Yuv444, 12)
        .unwrap();
    assert!(!none.supported);
    assert!(driver
        .capabilities(&cuda, Codec::H264, ChromaFormat::Yuv420, 7)
        .is_err());
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_gpu_that_is_not_there_is_an_error() {
    let mut config = Config::new(Codec::H264);
    config.device = 99;
    let e = Decoder::new(&config).unwrap_err();
    assert!(matches!(e, Error::Cuda { code: 101, .. }), "{e}");
}

/// However the bytes are cut, the frames are the same.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn packet_boundaries_do_not_matter() {
    let config = Config::new(Codec::H264);
    let (whole, _) = decode_all(&config, CLIP.len());
    assert_eq!(whole.len(), FRAMES);
    for frame in &whole {
        let info = frame.info();
        assert_eq!((info.width, info.height), (98, 66), "cropped from 112x80");
        assert_eq!(info.format, PixelFormat::Nv12);
        assert!(!info.interlaced);
    }
    for chunk in [1, 7, 100, 4096] {
        let (cut, _) = decode_all(&config, chunk);
        assert_eq!(pixels(&cut), pixels(&whole), "chunks of {chunk}");
    }
}

/// With no surface to spare and the whole stream in one packet, frames must
/// be moved aside, and come out unharmed.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn frames_survive_the_reuse_of_their_surface() {
    let (plenty, _) = decode_all(&Config::new(Codec::H264), 1000);
    let mut config = Config::new(Codec::H264);
    config.extra_surfaces = 0;
    let (tight, moved) = decode_all(&config, CLIP.len());
    assert!(moved > 0, "the case was not reached");
    assert_eq!(pixels(&tight), pixels(&plenty));
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_full_queue_refuses_the_packet_and_loses_nothing() {
    let (expected, _) = decode_all(&Config::new(Codec::H264), 1000);
    let mut config = Config::new(Codec::H264);
    config.queue_limit = 2;
    let mut decoder = Decoder::new(&config).unwrap();
    let (mut out, mut refused) = (Vec::new(), 0);
    for piece in CLIP.chunks(300) {
        while let Err(e) = decoder.send_packet(piece, None) {
            assert_eq!(e, Error::QueueFull);
            assert!(decoder.queued_frames() >= 2);
            refused += 1;
            out.push(decoder.receive_frame().unwrap().unwrap());
        }
    }
    decoder.finish().unwrap();
    drain(&mut decoder, &mut out);
    assert!(refused > 0, "the case was not reached");
    assert_eq!(pixels(&out), pixels(&expected));
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn the_state_machine_holds_at_its_edges() {
    let mut decoder = Decoder::new(&Config::new(Codec::H264)).unwrap();
    assert!(decoder.format().is_none());
    assert!(decoder.receive_frame().unwrap().is_none());
    decoder.send_packet(&[], Some(1)).unwrap();
    decoder.finish().unwrap();
    decoder.finish().unwrap();
    assert!(decoder.receive_frame().unwrap().is_none());
    let e = decoder.send_packet(CLIP, None).unwrap_err();
    assert!(matches!(e, Error::InvalidCall { .. }), "{e}");
}

/// A mapped frame: its addresses, its context, unmapping after every frame
/// (more frames than there are output surfaces), and after a panic.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn gpu_frames_are_mapped_and_unmapped() {
    let (expected, _) = decode_all(&Config::new(Codec::H264), 1000);
    let mut config = Config::new(Codec::H264);
    config.extra_surfaces = 24;
    let mut decoder = Decoder::new(&config).unwrap();
    decoder.send_packet(CLIP, None).unwrap();
    decoder.finish().unwrap();
    // Every frame is still in its surface, so each one lent is a mapped one.
    assert_eq!(
        (decoder.queued_frames(), decoder.moved_frames()),
        (FRAMES, 0)
    );
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decoder.receive_gpu_frame_with(|_| panic!("the caller's own"))
    }));
    assert!(panicked.is_err());
    let mut n = 1;
    while let Some(host) = decoder
        .receive_gpu_frame_with(|frame| {
            assert!(frame.pitch() >= 98);
            assert_eq!(
                frame.chroma_ptr() - frame.luma_ptr(),
                66 * frame.pitch() as u64
            );
            assert!(!frame.cuda().as_raw().is_null());
            let mut short = vec![0; frame.info().byte_len() - 1];
            assert!(frame.copy_to_host(&mut short).is_err());
            frame.to_host().unwrap()
        })
        .unwrap()
    {
        assert_eq!(host.data(), expected[n].data(), "frame {n}");
        n += 1;
    }
    assert_eq!(n, FRAMES);
}

/// A lent frame can be copied on a thread where its context is not current.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_lent_frame_can_be_copied_on_another_thread() {
    let (expected, _) = decode_all(&Config::new(Codec::H264), 1000);
    let mut decoder = Decoder::new(&Config::new(Codec::H264)).unwrap();
    decoder.send_packet(CLIP, None).unwrap();
    decoder.finish().unwrap();
    let mut out = Vec::new();
    while let Some(copy) = decoder
        .receive_gpu_frame_with(|frame| {
            std::thread::scope(|scope| scope.spawn(|| frame.to_host()).join().unwrap())
        })
        .unwrap()
    {
        out.push(copy.unwrap());
    }
    assert_eq!(pixels(&out), pixels(&expected));
}

/// Decoders share a context, and one may move between threads mid-stream.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn decoders_share_a_context_across_threads() {
    let (expected, _) = decode_all(&Config::new(Codec::H264), 1000);
    let driver = Arc::new(Driver::load().unwrap());
    let cuda = Arc::new(CudaContext::create(0).unwrap());
    let config = Config::new(Codec::H264);
    let threads: Vec<_> = (0..3)
        .map(|_| {
            let mut decoder =
                Decoder::with_device(Arc::clone(&driver), Arc::clone(&cuda), &config).unwrap();
            decoder.send_packet(&CLIP[..1000], None).unwrap();
            std::thread::spawn(move || {
                decoder.send_packet(&CLIP[1000..], None).unwrap();
                decoder.finish().unwrap();
                let mut out = Vec::new();
                drain(&mut decoder, &mut out);
                out
            })
        })
        .collect();
    for thread in threads {
        assert_eq!(pixels(&thread.join().unwrap()), pixels(&expected));
    }
}

/// Decodes the packets six times over with one decoder. `burst`: receives
/// nothing until so many frames wait, and then all of them.
fn decode_in(
    device: &(Arc<Driver>, Arc<CudaContext>),
    config: &Config,
    packets: &[&[u8]],
    burst: usize,
) -> (Vec<Frame>, u64) {
    let (driver, cuda) = (Arc::clone(&device.0), Arc::clone(&device.1));
    let mut decoder = Decoder::with_device(driver, cuda, config).unwrap();
    let mut out = Vec::new();
    for i in 0..6 * packets.len() {
        let packet = packets[i % packets.len()];
        decoder.send_packet(packet, Some(i as i64)).unwrap();
        if decoder.queued_frames() >= burst {
            drain(&mut decoder, &mut out);
        }
    }
    decoder.finish().unwrap();
    drain(&mut decoder, &mut out);
    (out, decoder.moved_frames())
}

/// Eight decoders at once in one context, of H.264, HEVC, VP9 and AV1, one of
/// which changes size, each give what they give alone; also if every second one
/// lets its frames wait until they must be moved, and in three ways of waiting.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn many_decoders_at_once_do_not_disturb_each_other() {
    let vp9_resize = vp9_resize();
    let streams: [(&str, Codec, Vec<&[u8]>); 8] = [
        ("h264", Codec::H264, vec![CLIP]),
        ("hevc", Codec::Hevc, vec![include_bytes!("data/main.265")]),
        (
            "hevc 10 bit",
            Codec::Hevc,
            vec![include_bytes!("data/main10.265")],
        ),
        ("vp9", Codec::Vp9, ivf(include_bytes!("data/vp9.ivf"))),
        ("av1", Codec::Av1, ivf(include_bytes!("data/av1.ivf"))),
        (
            "vp9 that changes size",
            Codec::Vp9,
            vp9_resize.iter().map(Vec::as_slice).collect(),
        ),
        ("h264 in pieces", Codec::H264, CLIP.chunks(700).collect()),
        (
            "hevc of two depths",
            Codec::Hevc,
            vec![
                include_bytes!("data/main10.265"),
                include_bytes!("data/main.265"),
            ],
        ),
    ];
    let open = |wait| {
        (
            Arc::new(Driver::load().unwrap()),
            Arc::new(CudaContext::create_waiting(0, wait).unwrap()),
        )
    };
    let device = open(Wait::Auto);
    let alone: Vec<Vec<Frame>> = streams
        .iter()
        .map(|(name, codec, packets)| {
            let (frames, _) = decode_in(&device, &Config::new(*codec), packets, 1);
            assert!(frames.len() >= 6 * 8, "{name}: {} frames", frames.len());
            frames
        })
        .collect();
    drop(device);

    for wait in [Wait::Auto, Wait::Yield, Wait::Block] {
        // More than the most surfaces a decoder has: some must be moved.
        for slow in [1, 40] {
            let device = open(wait);
            let start = Barrier::new(streams.len());
            std::thread::scope(|scope| {
                for (i, ((name, codec, packets), alone)) in streams.iter().zip(&alone).enumerate() {
                    let (device, start) = (&device, &start);
                    scope.spawn(move || {
                        let mut config = Config::new(*codec);
                        let burst = if i % 2 == 0 { slow } else { 1 };
                        if burst > 1 {
                            config.extra_surfaces = 0;
                            config.queue_limit = burst + 1;
                        }
                        start.wait();
                        let (frames, moved) = decode_in(device, &config, packets, burst);
                        let case = format!("{name}, {wait:?}, burst {burst}");
                        assert!(burst == 1 || moved > 0, "{case}: no frame was moved");
                        assert_eq!(frames.len(), alone.len(), "{case}");
                        for (n, (frame, twin)) in frames.iter().zip(alone).enumerate() {
                            // Not `assert_eq`: it would print the samples.
                            assert!(picture(frame) == picture(twin), "{case}: frame {n}");
                            let times = (frame.info().timestamp, twin.info().timestamp);
                            assert_eq!(times.0, times.1, "{case}: frame {n}");
                        }
                    });
                }
            });
        }
    }
}

/// The last pictures of a sequence are shown from the decoder they were
/// decoded with, though the next sequence has another bit depth.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_change_of_bit_depth_loses_nothing() {
    let main = include_bytes!("data/main.265");
    let main10 = include_bytes!("data/main10.265");
    let config = Config::new(Codec::Hevc);
    let (eight, _) = decode_packets(&config, &[main]);
    let (ten, _) = decode_packets(&config, &[main10]);
    assert_eq!((eight.len(), ten.len()), (8, 8));
    assert_eq!(ten[0].info().format, PixelFormat::P010);
    let both = [&main[..], &main10[..], &main[..]].concat();
    for chunk in [500, both.len()] {
        let packets: Vec<&[u8]> = both.chunks(chunk).collect();
        let (all, errors) = decode_packets(&config, &packets);
        assert_eq!(errors, []);
        let expected = [pixels(&eight), pixels(&ten), pixels(&eight)].concat();
        assert_eq!(pixels(&all), expected, "chunks of {chunk}");
    }
}

/// A VP9 frame may be one byte: show a reference again.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vp9_shows_an_existing_frame() {
    let config = Config::new(Codec::Vp9);
    let mut packets = ivf(include_bytes!("data/vp9.ivf"));
    let (plain, _) = decode_packets(&config, &packets);
    assert_eq!(plain.len(), 8);
    // After the key frame every slot holds it.
    packets.insert(1, &[0x8b]);
    packets.insert(1, &[0x88]);
    let (shown, errors) = decode_packets(&config, &packets);
    assert_eq!(errors, []);
    assert_eq!(shown.len(), 10);
    assert_eq!(pixels(&shown[..3]), [plain[0].data(); 3]);
    assert_eq!(pixels(&shown[3..]), pixels(&plain[1..]));
    let times: Vec<i64> = shown.iter().map(|f| f.info().timestamp).collect();
    assert_eq!(times, (0..10).collect::<Vec<_>>());
    // Nothing to show yet.
    let (none, errors) = decode_packets(&config, &[&[0x88], packets[0]]);
    assert_eq!(none.len(), 1);
    assert!(matches!(errors[..], [(0, Error::InvalidStream { .. })]));
}

/// The size a frame came out in, and its samples.
fn picture(frame: &Frame) -> ((u32, u32), &[u8]) {
    let info = frame.info();
    ((info.width, info.height), frame.data())
}

fn pictures(frames: &[Frame]) -> Vec<((u32, u32), &[u8])> {
    frames.iter().map(picture).collect()
}

/// libvpx's test vector: 352x288, from the fourth picture on 282x173, from
/// the seventh on 352x288 again, without a key frame.
fn vp9_resize() -> Vec<Vec<u8>> {
    ivf(include_bytes!("data/vp9_resize.ivf"))
        .into_iter()
        .map(<[u8]>::to_vec)
        .collect()
}

/// Pictures from before a change of size may be shown after it, smaller and
/// larger, whichever way the frames are read.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vp9_shows_pictures_of_another_size() {
    let mut packets = vp9_resize();
    // Slot 7 also gets the small picture of packet 5. Nothing refers to it.
    packets[5][1] |= 0x20;
    let refs: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
    let (plain, errors) = decode_packets(&Config::new(Codec::Vp9), &refs);
    assert_eq!(errors, []);
    let size = |i: usize| picture(&plain[i]).0;
    assert_eq!(
        (size(0), size(5), size(7)),
        ((352, 288), (282, 173), (352, 288))
    );

    // After a packet: show these slots, which hold the pictures of these packets.
    let shows = [
        (4, [(0x8f, 0), (0x88, 4)]),
        (5, [(0x8f, 5), (0x8e, 0)]),
        (7, [(0x8f, 5), (0x8e, 0)]),
        (9, [(0x8f, 5), (0x8e, 0)]),
    ];
    let (mut stream, mut expected) = (Vec::new(), Vec::new());
    for (i, packet) in packets.iter().enumerate() {
        stream.push(packet.clone());
        expected.push(picture(&plain[i]));
        for &(_, shown) in shows.iter().filter(|(after, _)| *after == i) {
            for (header, from) in shown {
                stream.push(vec![header]);
                expected.push(picture(&plain[from]));
            }
        }
    }
    for (hold, gpu, extra) in [
        (false, false, 4),
        (false, true, 4),
        (true, false, 4),
        (true, true, 0),
    ] {
        let mut config = Config::new(Codec::Vp9);
        config.queue_limit = 64;
        config.extra_surfaces = extra;
        let mut decoder = Decoder::new(&config).unwrap();
        let mut out = Vec::new();
        let read = |decoder: &mut Decoder, out: &mut Vec<Frame>| loop {
            let frame = if gpu {
                decoder
                    .receive_gpu_frame_with(|f| f.to_host())
                    .unwrap()
                    .transpose()
            } else {
                decoder.receive_frame()
            };
            match frame.unwrap() {
                Some(frame) => out.push(frame),
                None => break,
            }
        };
        for (i, packet) in stream.iter().enumerate() {
            decoder.send_packet(packet, Some(i as i64)).unwrap();
            if !hold {
                read(&mut decoder, &mut out);
            }
        }
        decoder.finish().unwrap();
        read(&mut decoder, &mut out);
        let same: Vec<bool> = pictures(&out)
            .iter()
            .zip(&expected)
            .map(|(a, b)| a == b)
            .collect();
        assert!(
            out.len() == expected.len() && same.iter().all(|&s| s),
            "hold {hold}, gpu {gpu}: {same:?}"
        );
    }
}

/// Without room to grow the references are lost, but not the pictures: they
/// can still be shown.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vp9_shows_a_picture_after_growing_too_far() {
    let small = ivf(include_bytes!("data/vp9.ivf"));
    let large = vp9_resize();
    // 178x146, then a picture of 282x173 predicted from it.
    let packets = [small[0], &large[3], &[0x89], small[0]];
    let (frames, errors) = decode_packets(&Config::new(Codec::Vp9), &packets);
    assert!(
        matches!(errors[..], [(1, Error::UnsupportedStream { .. })]),
        "{errors:?}"
    );
    assert_eq!(frames.len(), 3);
    assert_eq!(picture(&frames[1]), picture(&frames[0]));
    assert_eq!(picture(&frames[2]), picture(&frames[0]));
}

/// `format` follows a change of size.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn format_follows_a_vp9_change_of_size() {
    let mut decoder = Decoder::new(&Config::new(Codec::Vp9)).unwrap();
    let mut out = Vec::new();
    for packet in &vp9_resize() {
        decoder.send_packet(packet, None).unwrap();
        let format = *decoder.format().unwrap();
        drain(&mut decoder, &mut out);
        let size = picture(out.last().unwrap()).0;
        assert_eq!(format.coded_size, size);
        assert_eq!(format.display_area, (0, 0, size.0, size.1));
    }
}

/// Frames sent without a timestamp are counted on, those that only show an
/// earlier picture too.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vp9_counts_time_without_timestamps() {
    let packets = ivf(include_bytes!("data/vp9.ivf"));
    let times = |packets: &[(&[u8], Option<i64>)]| {
        let mut decoder = Decoder::new(&Config::new(Codec::Vp9)).unwrap();
        let mut out = Vec::new();
        for (packet, time) in packets {
            decoder.send_packet(packet, *time).unwrap();
            drain(&mut decoder, &mut out);
        }
        out.iter().map(|f| f.info().timestamp).collect::<Vec<_>>()
    };
    let show: &[u8] = &[0x88];
    let plain = times(&packets.iter().map(|&p| (p, None)).collect::<Vec<_>>());
    let step = plain[1] - plain[0];
    println!("{plain:?}");
    assert!(step > 0);
    assert!(plain.windows(2).all(|w| (w[1] - w[0] - step).abs() <= 1));
    let shown = times(&[
        (packets[0], None),
        (show, None),
        (packets[1], None),
        (show, Some(9_000_000)),
        (show, None),
        (packets[2], None),
    ]);
    println!("{shown:?}");
    let t = plain[0];
    let n = 9_000_000;
    let expected = [t, t + step, t + 2 * step, n, n + step, n + 2 * step];
    assert_eq!(shown.len(), expected.len());
    for (a, b) in shown.iter().zip(expected) {
        assert!((a - b).abs() <= 2, "{shown:?}, expected {expected:?}");
    }
    // Two shown frames in one packet: the timestamp is the first one's.
    let both = superframe(&[packets[0], show]);
    let shown = times(&[(&both, Some(n)), (packets[1], None)]);
    println!("{shown:?}");
    assert_eq!(shown.len(), 3);
    for (a, b) in shown.iter().zip([n, n + step, n + 2 * step]) {
        assert!((a - b).abs() <= 2, "{shown:?}");
    }
}

/// Packs frames into one packet.
fn superframe(frames: &[&[u8]]) -> Vec<u8> {
    let marker = 0xc0 | 1 << 3 | (frames.len() - 1) as u8;
    let mut out = frames.concat();
    out.push(marker);
    for frame in frames {
        out.extend((frame.len() as u16).to_le_bytes());
    }
    out.push(marker);
    out
}

/// A frame that is not decoded because the one before it in its packet was
/// damaged leaves no old picture behind in its reference slots.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vp9_frames_after_a_damaged_one_are_missed() {
    let packets = ivf(include_bytes!("data/vp9.ivf"));
    let config = Config::new(Codec::Vp9);
    let (plain, _) = decode_packets(&config, &packets);
    let broken = superframe(&[&[0x00, 0x00], packets[1]]);
    let mut stream = vec![packets[0], &broken];
    stream.extend(&packets[2..]);
    stream.push(packets[0]);
    let (frames, errors) = decode_packets(&config, &stream);
    assert_eq!(errors[0].0, 1);
    for frame in &frames {
        let at = frame.info().timestamp as usize % packets.len();
        assert_eq!(picture(frame), picture(&plain[at]), "frame of packet {at}");
    }
    assert_eq!(frames.last().unwrap().info().timestamp, 8);
}

/// A VP9 header from its bits, followed by nothing of use.
fn bits(text: &str) -> Vec<u8> {
    let bits: Vec<u8> = text
        .bytes()
        .filter(|b| *b != b' ')
        .map(|b| b - b'0')
        .collect();
    let mut out: Vec<u8> = bits
        .chunks(8)
        .map(|c| c.iter().enumerate().fold(0, |v, (i, b)| v | b << (7 - i)))
        .collect();
    out.resize(out.len() + 32, 0);
    out
}

/// After a refused key frame everything is refused until the next one that
/// can be decoded, also pictures that do not refer to any other.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_vp9_refusal_lasts_until_a_key_frame() {
    let good = ivf(include_bytes!("data/vp9.ivf"));
    let sync = "01001001 10000011 01000010";
    let size = "0000000010110001 0000000010010001";
    // Profile 1, 4:4:4: a key frame; a hidden, intra-only one for slot 0.
    let key = bits(&format!("10 10 0 0 1 0 {sync} 001 0 0 0 0 {size}"));
    let intra = bits(&format!(
        "10 10 0 1 0 1 1 {sync} 001 0 0 0 0 00000001 {size}"
    ));
    let packets: Vec<&[u8]> = vec![good[0], &key, &intra, &[0x89], good[1], good[0]];
    let (frames, errors) = decode_packets(&Config::new(Codec::Vp9), &packets);
    let refused: Vec<usize> = errors.iter().map(|(i, _)| *i).collect();
    assert_eq!(refused, [1, 2, 3, 4], "{errors:?}");
    assert!(errors
        .iter()
        .all(|(_, e)| matches!(e, Error::UnsupportedStream { .. })));
    let times: Vec<i64> = frames.iter().map(|f| f.info().timestamp).collect();
    assert_eq!(times, [0, 5]);
}

/// If the GPU has no room to move a waiting frame out of its surface, that
/// frame is lost. It never becomes a picture of the next decoder.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_frame_that_cannot_be_moved_is_lost_not_replaced() {
    let eight = include_bytes!("data/main.265");
    let ten = include_bytes!("data/main10.265");
    let other = include_bytes!("data/other.265");
    let clip = |data: &[u8]| decode_packets(&Config::new(Codec::Hevc), &[data]).0;
    let mut wrong = Vec::new();
    // Then the first format again, another size, and the second format again.
    for third in [&eight[..], &other[..], &ten[..]] {
        let mut config = Config::new(Codec::Hevc);
        config.queue_limit = 64;
        config.extra_surfaces = 24;
        config.fault = Some(rusty_nvdec::Fault::CopyFails);
        let mut decoder = Decoder::new(&config).unwrap();
        let sent: Vec<_> = [&eight[..], &ten[..], third]
            .iter()
            .map(|data| decoder.send_packet(data, None))
            .collect();
        println!("sent: {sent:?}, finished: {:?}", decoder.finish());
        let (first, last) = (clip(eight), clip(third));
        let expected: Vec<Frame> = [first, clip(ten), last].concat();
        let mut what = Vec::new();
        while decoder.queued_frames() > 0 {
            let got = decoder.receive_frame();
            what.push(match got {
                Ok(Some(f)) if expected.get(what.len()).map(Frame::data) == Some(f.data()) => {
                    "right"
                }
                Ok(_) => "WRONG",
                Err(_) => "lost",
            });
        }
        println!("{what:?}");
        assert!(
            what.contains(&"lost") || what.contains(&"WRONG"),
            "case not reached"
        );
        if what.contains(&"WRONG")
            || what.len() != expected.len()
            || what[16..].iter().any(|w| *w != "right")
        {
            wrong.push(what);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A lost AV1 packet: the packets that would show its hidden pictures are
/// refused, everything else is decoded.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn av1_goes_on_after_a_lost_packet() {
    let config = Config::new(Codec::Av1);
    let mut packets = ivf(include_bytes!("data/av1.ivf"));
    let (whole, errors) = decode_packets(&config, &packets);
    assert_eq!((whole.len(), errors.len()), (18, 0));
    packets.remove(1);
    let (rest, errors) = decode_packets(&config, &packets);
    let refused: Vec<usize> = errors.iter().map(|(i, _)| i + 1).collect();
    assert_eq!(refused, [2, 4, 8, 16]);
    assert_eq!(rest.len(), 13);
}

/// Data of another codec does not pass silently.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn nothing_recognised_is_an_error() {
    let mut decoder = Decoder::new(&Config::new(Codec::Hevc)).unwrap();
    decoder.send_packet(&[0x55; 4000], None).unwrap();
    let e = decoder.finish().unwrap_err();
    assert!(matches!(e, Error::InvalidStream { .. }), "{e}");
}

/// The driver's parser passes over HEVC of more than 12 bits; the error names
/// the reason.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn hevc_of_16_bits_is_unsupported() {
    // Only the sequence header: 400x384 pixels, monochrome.
    let mut stream = vec![
        0, 0, 1, 0x42, 1, 1, 4, 8, 0, 0, 3, 0, 1, 0xc8, 0, 0, 3, 0, 0, 0x5a,
    ];
    stream.extend(bits(
        "1 1 00000000110010001 00000000110000001 0 0001001 0001001 1",
    ));
    let mut decoder = Decoder::new(&Config::new(Codec::Hevc)).unwrap();
    for _ in 0..2 {
        let e = decoder.send_packet(&stream, None).unwrap_err();
        assert!(
            matches!(
                e,
                Error::UnsupportedStream {
                    bit_depth: 16,
                    width: 400,
                    ..
                }
            ),
            "{e}"
        );
    }
    // What can be decoded after it is.
    decoder
        .send_packet(include_bytes!("data/main.265"), None)
        .unwrap();
    decoder.finish().unwrap();
    assert!(decoder.receive_frame().unwrap().is_some());
}

/// A panic in a callback is caught before the driver, and reported.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_panic_in_a_callback_is_an_error() {
    let mut config = Config::new(Codec::H264);
    config.fault = Some(rusty_nvdec::Fault::Panic);
    let mut decoder = Decoder::new(&config).unwrap();
    let sent = decoder.send_packet(CLIP, None);
    let finished = decoder.finish();
    assert!(
        sent == Err(Error::CallbackPanic) || finished == Err(Error::CallbackPanic),
        "{sent:?} {finished:?}"
    );
    // The two frames before it are still there.
    assert!(decoder.receive_frame().unwrap().is_some());
}

/// Runs packets through a decoder that makes one mistake: the frames, those
/// lost, and the packets' errors.
#[cfg(feature = "fault-injection")]
fn decode_wrong(
    mut config: Config,
    fault: rusty_nvdec::Fault,
    packets: &[&[u8]],
) -> (Vec<Frame>, usize, Vec<(usize, Error)>) {
    config.fault = Some(fault);
    let mut decoder = Decoder::new(&config).unwrap();
    let (mut out, mut lost, mut errors) = (Vec::new(), 0, Vec::new());
    let mut read = |decoder: &mut Decoder| {
        while decoder.queued_frames() > 0 {
            match decoder.receive_frame() {
                Ok(frame) => out.extend(frame),
                Err(_) => lost += 1,
            }
        }
    };
    for (i, packet) in packets.iter().enumerate() {
        if let Err(e) = decoder.send_packet(packet, Some(i as i64)) {
            errors.push((i, e));
        }
        read(&mut decoder);
    }
    if let Err(e) = decoder.finish() {
        errors.push((packets.len(), e));
    }
    read(&mut decoder);
    (out, lost, errors)
}

/// A VP9 picture that could not be copied before the stream changed its size
/// is not shown again, also when the size is the old one once more.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_vp9_picture_that_was_not_copied_is_not_shown() {
    let packets = vp9_resize();
    let plain: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
    let (expected, _) = decode_packets(&Config::new(Codec::Vp9), &plain);
    // Slot 7 has the first picture, of the size the stream returns to.
    let mut stream = plain.clone();
    stream.insert(8, &[0x8f]);
    stream.insert(5, &[0x8f]);
    let config = Config::new(Codec::Vp9);
    let (right, errors) = decode_packets(&config, &stream);
    assert_eq!((right.len(), errors.len()), (plain.len() + 2, 0));
    assert_eq!(picture(&right[5]), picture(&expected[0]));
    assert_eq!(picture(&right[9]), picture(&expected[0]));
    let (frames, lost, errors) = decode_wrong(config, rusty_nvdec::Fault::CopyFails, &stream);
    let refused: Vec<usize> = errors.iter().map(|(i, _)| *i).collect();
    println!("{errors:?}");
    assert_eq!((refused, lost), (vec![5, 9], 0));
    assert_eq!(pictures(&frames), pictures(&expected));
}

/// A picture that was not decoded is never shown, also when it is due only
/// after the next sequence has begun in another decoder.
#[cfg(feature = "fault-injection")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_picture_that_was_not_decoded_is_not_shown_late() {
    let main = include_bytes!("data/main.265");
    let main10 = include_bytes!("data/main10.265");
    let mut shown = Vec::new();
    for n in 1..=16 {
        let fault = rusty_nvdec::Fault::DecodeFails(n);
        let (frames, lost, errors) = decode_wrong(Config::new(Codec::Hevc), fault, &[main, main10]);
        assert!(!errors.is_empty(), "picture {n} did not fail");
        shown.push(frames.len() + lost);
    }
    assert_eq!(
        shown, [15; 16],
        "one of 16 pictures must be missing each time"
    );
}

/// A VP9 frame the driver's parser passes over in silence is an error, and
/// what it should have replaced is not used in its place.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_vp9_frame_the_parser_skips_is_an_error() {
    let packets = ivf(include_bytes!("data/vp9.ivf"));
    // Before the first key frame there is nothing it could decode.
    let (frames, errors) = decode_packets(&Config::new(Codec::Vp9), &[packets[1], packets[0]]);
    assert_eq!((frames.len(), errors.len()), (1, 1), "{errors:?}");
    // A header that ends too early: a profile bit the driver does not know.
    for cut in 1..12 {
        let short = &packets[1][..cut];
        let mut decoder = Decoder::new(&Config::new(Codec::Vp9)).unwrap();
        decoder.send_packet(packets[0], None).unwrap();
        let failed = decoder.failed_pictures();
        let sent = decoder.send_packet(short, None);
        println!(
            "{cut} bytes: {sent:?}, {} failed",
            decoder.failed_pictures() - failed
        );
        let mut out = Vec::new();
        drain(&mut decoder, &mut out);
        assert!(
            sent.is_err() || out.len() == 2,
            "{cut} bytes: no error and no frame"
        );
    }
}

/// The mean square error between two frames of the same size, in 8-bit steps:
/// of the luma, and of the chroma at a quarter of the resolution.
fn distance(a: &Frame, b: &Frame) -> (f64, f64) {
    // One sample, as 8 bits; `half`: the mean of 2x2 chroma samples if the
    // frame has all of them.
    fn sample(frame: &Frame, plane: usize, x: usize, y: usize) -> f64 {
        let (info, frame) = (frame.info(), frame.as_ref());
        let bytes = info.format.bytes_per_sample();
        let full = info.format.planes() == 3;
        let (index, x, step, n) = match (plane, full) {
            (0, _) => (0, x, 1, 1),
            (_, true) => (plane, 2 * x, 1, 2),
            (_, false) => (1, 2 * x + plane - 1, 1, 1),
        };
        let y = if plane > 0 && full { 2 * y } else { y };
        let data = frame.plane(index).unwrap();
        let mut sum = 0.0;
        for j in 0..n {
            for i in 0..n {
                let at = (y + j) * info.stride() + (x + i * step) * bytes;
                // The high byte of a 16-bit sample.
                sum += f64::from(data[at + bytes - 1]);
            }
        }
        sum / (n * n) as f64
    }
    let (w, h) = (a.info().width as usize, a.info().height as usize);
    assert_eq!((w, h), (b.info().width as usize, b.info().height as usize));
    let mean = |plane, w: usize, h: usize| {
        let mut sum = 0.0;
        for y in 0..h {
            for x in 0..w {
                sum += (sample(a, plane, x, y) - sample(b, plane, x, y)).powi(2);
            }
        }
        sum / (w * h) as f64
    };
    let chroma = mean(1, w / 2, h / 2).max(mean(2, w / 2, h / 2));
    (mean(0, w, h), chroma)
}

/// Both clips were made from the same moving picture: every frame must look
/// like its own twin, and more so than like any other.
fn assert_same_picture(frames: &[Frame], twins: &[Frame], limit: f64) {
    for (i, frame) in frames.iter().enumerate() {
        let (luma, chroma) = distance(frame, &twins[i]);
        println!("frame {i}: luma {luma:.1}, chroma {chroma:.1}");
        assert!(
            luma < limit && chroma < limit,
            "frame {i} is another picture"
        );
        for (j, other) in twins.iter().enumerate() {
            assert!(i == j || distance(frame, other).0 > luma, "{i} is like {j}");
        }
    }
}

/// 4:4:4 comes out as three planes of the full size, by every way to receive
/// a frame.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn hevc_444_has_three_planes() {
    let config = Config::new(Codec::Hevc);
    let (twins, _) = decode_packets(&config, &[include_bytes!("data/main.265")]);
    let clips: [(&[u8], PixelFormat); 2] = [
        (include_bytes!("data/yuv444.265"), PixelFormat::Yuv444),
        (include_bytes!("data/yuv444p12.265"), PixelFormat::Yuv444P12),
    ];
    for (clip, format) in clips {
        let (frames, errors) = decode_packets(&config, &[clip]);
        assert_eq!((frames.len(), errors), (6, vec![]));
        for frame in &frames {
            let info = frame.info();
            assert_eq!((info.width, info.height, info.format), (178, 146, format));
            assert_eq!(info.stride(), 178 * format.bytes_per_sample());
            assert_eq!(frame.data().len(), 3 * 146 * info.stride());
        }
        assert_same_picture(&frames, &twins[..6], 200.0);

        // Lent, on the GPU, and moved out of the surface.
        let mut tight = config.clone();
        tight.extra_surfaces = 0;
        let mut decoder = Decoder::new(&tight).unwrap();
        decoder.send_packet(&clip.repeat(3), None).unwrap();
        decoder.finish().unwrap();
        assert!(decoder.moved_frames() > 0, "the case was not reached");
        let mut i = 0;
        while decoder.queued_frames() > 1 {
            let same = decoder.receive_frame_with(|f| f.data() == frames[i % 6].data());
            assert_eq!(same.unwrap(), Some(true));
            let same = decoder.receive_gpu_frame_with(|f| {
                let rows = f.plane_ptr(2).unwrap() - f.plane_ptr(1).unwrap();
                assert_eq!(rows, f.plane_ptr(1).unwrap() - f.luma_ptr());
                assert_eq!(f.plane_ptr(3), None);
                f.to_host().unwrap().data() == frames[(i + 1) % 6].data()
            });
            assert_eq!(same.unwrap(), Some(true));
            i += 2;
        }
    }
}

/// `clip` with one of the nine flags of the range extension set in its SPS,
/// which had no extension.
fn with_range_flag(clip: &[u8], flag: usize) -> Vec<u8> {
    let start = clip
        .windows(5)
        .position(|w| w == [0, 0, 1, 0x42, 1])
        .unwrap();
    let next = clip[start + 3..].windows(3).position(|w| w == [0, 0, 1]);
    let mut end = start + 3 + next.unwrap();
    while clip[end - 1] == 0 {
        end -= 1;
    }
    let mut sps: String = clip[start..end]
        .iter()
        .map(|b| format!("{b:08b}"))
        .collect();
    // The stop bit, and before it `sps_extension_present_flag`.
    sps.truncate(sps.rfind('1').unwrap());
    assert_eq!(sps.pop(), Some('0'));
    sps.push_str("110000000");
    sps.extend((0..9).map(|i| if i == flag { '1' } else { '0' }));
    sps.push('1');
    [&clip[..start], &bits(&sps), &[0], &clip[end..]].concat()
}

/// `clip`, which has wavefronts, with two rows of tiles announced in its PPS
/// too. The slices are not rewritten, so nothing can be decoded.
fn with_tiles_and_wavefronts(clip: &[u8]) -> Vec<u8> {
    let start = clip
        .windows(5)
        .position(|w| w == [0, 0, 1, 0x44, 1])
        .unwrap();
    let next = clip[start + 3..].windows(3).position(|w| w == [0, 0, 1]);
    let end = start + 3 + next.unwrap();
    let mut pps: String = clip[start..end]
        .iter()
        .map(|b| format!("{b:08b}"))
        .collect();
    // From the end of the NAL header to `transquant_bypass_enabled_flag`:
    // `n` for as many bits, 0 for a variable length number.
    let mut at = 40;
    let number = |at: usize| 2 * pps[at..].find('1').unwrap() + 1;
    for n in [0, 0, 1, 1, 3, 1, 1, 0, 0, 0, 1, 1] {
        at += if n == 0 { number(at) } else { n };
    }
    let with_depth = &pps[at..=at] == "1"; // `cu_qp_delta_enabled_flag`
    at += 1;
    if with_depth {
        at += number(at);
    }
    at += number(at);
    at += number(at) + 4;
    assert_eq!(&pps[at..at + 2], "01");
    // Both on; one column, two rows, evenly spaced, filtered across.
    pps.replace_range(at..at + 2, "11 1 010 1 1");
    let pps = pps.trim_end_matches('0').to_owned();
    [&clip[..start], &bits(&pps), &clip[end..]].concat()
}

/// The crate refuses the tools that it does not support, picture by picture.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn hevc_tools_the_hardware_ignores_are_refused() {
    const EXTENDED_PRECISION: usize = 4;
    const BYPASS_ALIGNMENT: usize = 8;
    let config = Config::new(Codec::Hevc);
    let bits8: &[u8] = include_bytes!("data/yuv444.265");
    let bits12: &[u8] = include_bytes!("data/yuv444p12.265");
    let cases = [
        (bits8, EXTENDED_PRECISION, false), // changes nothing up to 9 bits
        (bits12, EXTENDED_PRECISION, true),
        (bits8, BYPASS_ALIGNMENT, true),
        (bits12, BYPASS_ALIGNMENT, true),
    ];
    let clip = with_tiles_and_wavefronts(include_bytes!("data/main.265"));
    let mut decoder = Decoder::new(&config).unwrap();
    let e = decoder.send_packet(&clip, None).unwrap_err();
    assert!(matches!(e, Error::UnsupportedStream { .. }), "{e}");
    for (clip, flag, refused) in cases {
        let mut decoder = Decoder::new(&config).unwrap();
        let sent = decoder.send_packet(&with_range_flag(clip, flag), None);
        let finished = decoder.finish(); // the last picture is refused here
        if refused {
            for answer in [sent, finished] {
                let typed = matches!(answer, Err(Error::UnsupportedStream { .. }));
                assert!(typed, "flag {flag}: {answer:?}");
            }
            assert!(decoder.receive_frame().unwrap().is_none());
        } else {
            assert_eq!((sent, finished), (Ok(()), Ok(())));
            let mut frames = Vec::new();
            drain(&mut decoder, &mut frames);
            let (plain, _) = decode_packets(&config, &[clip]);
            assert_eq!(pixels(&frames), pixels(&plain));
        }
    }
}

/// VP8, MPEG-1, MPEG-2 and MPEG-4: every frame, in order, of the picture that
/// the H.264 clip has too.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn the_older_codecs_decode() {
    let (twins, _) = decode_all(&Config::new(Codec::H264), CLIP.len());
    let vp8 = ivf(include_bytes!("data/vp8.ivf"));
    let clips: [(Codec, Vec<&[u8]>); 4] = [
        (Codec::Vp8, vp8),
        (Codec::Mpeg1, vec![include_bytes!("data/mpeg1.m1v")]),
        (Codec::Mpeg2, vec![include_bytes!("data/mpeg2.m2v")]),
        (Codec::Mpeg4, vec![include_bytes!("data/mpeg4.m4v")]),
    ];
    for (codec, packets) in clips {
        println!("{codec:?}");
        let (frames, errors) = decode_packets(&Config::new(codec), &packets);
        assert_eq!((frames.len(), errors), (FRAMES, vec![]));
        for frame in &frames {
            let info = frame.info();
            assert_eq!((info.width, info.height), (98, 66));
            assert_eq!((info.format, info.interlaced), (PixelFormat::Nv12, false));
        }
        assert_same_picture(&frames, &twins, 150.0);
        // Byte by byte, where the parser finds the pictures itself.
        if codec != Codec::Vp8 {
            let bytes: Vec<&[u8]> = packets[0].chunks(1).collect();
            let (cut, errors) = decode_packets(&Config::new(codec), &bytes);
            assert_eq!(errors, []);
            assert_eq!(pixels(&cut), pixels(&frames));
        }
    }
}

/// Two fields woven into one frame, and what is said about them.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn interlaced_mpeg2_keeps_its_fields() {
    let clip: &[u8] = include_bytes!("data/interlaced.m2v");
    let (frames, errors) = decode_packets(&Config::new(Codec::Mpeg2), &[clip]);
    assert_eq!(errors, []);
    assert!(!frames.is_empty());
    for frame in &frames {
        let info = frame.info();
        assert!(info.interlaced && info.top_field_first && !info.unpaired_field);
    }
}

/// An SEI NAL unit with these messages.
fn sei(codec: Codec, messages: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut body = Vec::new();
    for (kind, payload) in messages {
        body.extend([*kind, payload.len() as u8]);
        body.extend(payload);
    }
    body.push(0x80);
    let mut out = vec![0, 0, 0, 1];
    out.extend(if codec == Codec::Hevc {
        &[0x4e, 1][..]
    } else {
        &[6]
    });
    let mut zeros = 0;
    for byte in body {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// A caption-like message that names its packet.
fn t35(packet: usize) -> Vec<u8> {
    let mut out = b"\xb5\x00\x31GA94\x03\x00\x00\x01".to_vec();
    out.push(packet as u8);
    out
}

/// Cuts a clip into one packet per picture, with messages in each: `t35` in
/// all, and those in `first` in the first.
fn with_messages(clip: &[u8], codec: Codec, first: &[(u8, Vec<u8>)]) -> Vec<Vec<u8>> {
    let mut starts: Vec<usize> = (0..clip.len() - 3)
        .filter(|&i| clip[i..i + 3] == [0, 0, 1])
        .collect();
    starts.push(clip.len());
    let (mut packets, mut headers) = (Vec::<Vec<u8>>::new(), Vec::new());
    for nal in starts.windows(2).map(|w| &clip[w[0]..w[1]]) {
        let (slice, new) = match codec {
            Codec::Hevc => (nal[3] >> 1 & 63 < 32, nal[5] & 0x80 != 0),
            _ => (matches!(nal[3] & 31, 1 | 5), nal[4] & 0x80 != 0),
        };
        if !slice {
            headers.extend_from_slice(nal);
        } else if new {
            let mut packet = std::mem::take(&mut headers);
            let mut messages = vec![(4, t35(packets.len()))];
            if packets.is_empty() {
                messages.extend_from_slice(first);
            }
            packet.extend(sei(codec, &messages));
            packet.extend_from_slice(nal);
            packets.push(packet);
        } else {
            packets.last_mut().unwrap().extend_from_slice(nal);
        }
    }
    packets
}

/// Mastering display and light level as HEVC and H.264 write them.
fn hdr10() -> [(u8, Vec<u8>); 2] {
    let mut display = Vec::new();
    for v in [13250u16, 34500, 7500, 3000, 34000, 16000, 15635, 16450] {
        display.extend(v.to_be_bytes());
    }
    display.extend(10_000_000u32.to_be_bytes());
    display.extend(50u32.to_be_bytes());
    [(137, display), (144, vec![3, 232, 1, 144])]
}

/// Messages stay with their picture through reordering, the reuse of
/// surfaces, and every way to receive a frame.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn messages_come_with_their_picture() {
    let hevc: &[u8] = include_bytes!("data/main.265");
    // In which order the packets' pictures are shown. (Their timestamps do not
    // tell: the driver puts those in order.)
    let clips: [(Codec, &[u8], &[usize]); 2] = [
        (Codec::H264, CLIP, &[0, 2, 3, 1, 5, 4, 6, 8, 9, 7, 11, 10]),
        (Codec::Hevc, hevc, &[0, 3, 2, 1, 6, 5, 4, 7]),
    ];
    for (codec, clip, order) in clips {
        let count = order.len();
        let packets = with_messages(clip, codec, &hdr10());
        assert_eq!(packets.len(), count);
        let plain: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
        let (expected, errors) = decode_packets(&Config::new(codec), &plain);
        assert_eq!((expected.len(), errors), (count, vec![]));
        for (frame, &packet) in expected.iter().zip(order) {
            let messages = frame.metadata();
            assert_eq!(messages[0], Metadata::ItuT35(t35(packet)));
            assert_eq!(messages.len(), if packet == 0 { 3 } else { 1 });
        }
        let Metadata::MasteringDisplay(display) = &expected[0].metadata()[1] else {
            panic!("{:?}", expected[0].metadata());
        };
        assert_eq!(display.red, (34000, 16000));
        assert_eq!(
            (display.max_luminance, display.min_luminance),
            (10_000_000, 50)
        );
        let light = Metadata::ContentLight {
            max: 1000,
            max_average: 400,
        };
        assert_eq!(expected[0].metadata()[2], light);

        // Everything in one packet, few surfaces, lent frames.
        let mut config = Config::new(codec);
        config.extra_surfaces = 0;
        let mut decoder = Decoder::new(&config).unwrap();
        let twice = packets.concat().repeat(2);
        decoder.send_packet(&twice, None).unwrap();
        decoder.finish().unwrap();
        assert!(decoder.moved_frames() > 0, "the case was not reached");
        for frame in expected.iter().chain(&expected) {
            let same = if decoder.queued_frames() % 2 == 0 {
                decoder.receive_frame_with(|f| f.metadata() == frame.metadata())
            } else {
                decoder.receive_gpu_frame_with(|f| f.metadata() == frame.metadata())
            };
            assert_eq!(same.unwrap(), Some(true));
        }
    }
}

/// The driver's parser rounds odd sizes down, and does not report a change
/// between two sizes it rounds to the same.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vp8_keeps_odd_sizes() {
    let clip = ivf(include_bytes!("data/vp8.ivf"));
    // The same macroblocks, of which another part is shown.
    let sized = |width: u8, height: u8| -> Vec<Vec<u8>> {
        let mut packets: Vec<_> = clip.iter().map(|p| p.to_vec()).collect();
        assert_eq!(packets[0][3..10], [0x9d, 0x01, 0x2a, 98, 0, 66, 0]);
        (packets[0][6], packets[0][8]) = (width, height);
        packets
    };
    let decode = |packets: &[Vec<u8>]| {
        let packets: Vec<&[u8]> = packets.iter().map(Vec::as_slice).collect();
        let (frames, errors) = decode_packets(&Config::new(Codec::Vp8), &packets);
        assert_eq!(errors, []);
        frames
    };
    let whole = decode(&sized(112, 80));
    assert_eq!(whole.len(), FRAMES);
    let check = |frames: &[Frame], (width, height): (u32, u32)| {
        assert_eq!(frames.len(), FRAMES);
        for (frame, whole) in frames.iter().zip(&whole) {
            let info = frame.info();
            assert_eq!((info.width, info.height), (width, height));
            let (w, h) = (width as usize, height as usize);
            for (plane, bytes, rows) in [(0, w, h), (1, w.next_multiple_of(2), h.div_ceil(2))] {
                for y in 0..rows {
                    let row = |f: &Frame| {
                        let data = f.as_ref().plane(plane).unwrap();
                        data[y * f.info().stride()..][..bytes].to_vec()
                    };
                    assert_eq!(
                        row(frame),
                        row(whole),
                        "{width}x{height}, plane {plane}, row {y}"
                    );
                }
            }
        }
    };
    let sizes = [(97, 65), (99, 67), (98, 66), (99, 66), (111, 79)];
    let mut all = Vec::new();
    for (width, height) in sizes {
        let packets = sized(width, height);
        check(&decode(&packets), (width.into(), height.into()));
        all.extend(packets);
    }
    let frames = decode(&all);
    assert_eq!(frames.len(), sizes.len() * FRAMES);
    for (part, (width, height)) in frames.chunks(FRAMES).zip(sizes) {
        check(part, (width.into(), height.into()));
    }
}

/// The parser reports the last picture only after the new sequence has begun.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_change_of_size_loses_nothing_in_mpeg() {
    let clips: [(Codec, &[u8]); 2] = [
        (Codec::Mpeg1, include_bytes!("data/mpeg1.m1v")),
        (Codec::Mpeg2, include_bytes!("data/mpeg2.m2v")),
    ];
    for (codec, clip) in clips {
        // The same macroblocks, all of them shown.
        let mut whole = clip.to_vec();
        let mut at = 0;
        while let Some(i) = whole[at..].windows(4).position(|w| w == [0, 0, 1, 0xb3]) {
            at += i + 4;
            assert_eq!(whole[at..at + 3], [0x06, 0x20, 0x42]);
            whole[at..at + 3].copy_from_slice(&[0x07, 0x00, 0x50]);
        }
        let config = Config::new(codec);
        let (small, _) = decode_packets(&config, &[clip]);
        let (large, _) = decode_packets(&config, &[&whole]);
        assert_eq!((small.len(), large.len()), (FRAMES, FRAMES));
        assert_eq!((large[0].info().width, large[0].info().height), (112, 80));
        let (all, errors) = decode_packets(&config, &[&whole, clip, &whole, clip]);
        assert_eq!(errors, []);
        let expected = [&large, &small, &large, &small].map(|frames| pixels(frames));
        assert_eq!(pixels(&all), expected.concat(), "{codec:?}");
    }
}

/// Which pictures decoding can start at.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn picture_types() {
    let types = |config: &Config, packets: &[&[u8]]| -> String {
        let (frames, errors) = decode_packets(config, packets);
        assert_eq!(errors, []);
        let letter = |f: &Frame| match f.info().picture_type {
            PictureType::Key => 'K',
            PictureType::Intra => 'I',
            PictureType::Inter => '-',
            _ => '?',
        };
        frames.iter().map(letter).collect()
    };
    let new = Config::new;
    assert_eq!(types(&new(Codec::H264), &[CLIP]), "K-----K-----");
    let clip: &[u8] = include_bytes!("data/main.265");
    assert_eq!(types(&new(Codec::Hevc), &[clip]), "K-------");
    let clip = ivf(include_bytes!("data/vp9.ivf"));
    assert_eq!(types(&new(Codec::Vp9), &clip), "K-------");
    let clip = ivf(include_bytes!("data/vp8.ivf"));
    assert_eq!(types(&new(Codec::Vp8), &clip), "K-----------");
    let clip = ivf(include_bytes!("data/av1.ivf"));
    assert_eq!(types(&new(Codec::Av1), &clip), "K-----------------");
    let clip: &[u8] = include_bytes!("data/mpeg2.m2v");
    let mpeg2 = types(&new(Codec::Mpeg2), &[clip]);
    assert_eq!(mpeg2.matches('I').count(), 2, "{mpeg2}");
    assert_eq!(mpeg2.matches('-').count(), FRAMES - 2, "{mpeg2}");
}

/// The OBUs of a temporal unit: type, whole OBU, payload. None is longer than
/// two bytes of size can say.
fn obus(mut unit: &[u8]) -> Vec<(u8, &[u8], &[u8])> {
    let mut out = Vec::new();
    while !unit.is_empty() {
        assert_eq!(unit[0] & 6, 2, "a size and no extension");
        let long = unit[1] & 0x80 != 0;
        let size = usize::from(unit[1] & 0x7f) | if long { usize::from(unit[2]) << 7 } else { 0 };
        let start = 2 + usize::from(long);
        let (obu, rest) = unit.split_at(start + size);
        out.push((obu[0] >> 3, obu, &obu[start..]));
        unit = rest;
    }
    out
}

/// An OBU of a type, in a temporal layer if one is given.
fn obu(kind: u8, layer: Option<u8>, payload: &[u8]) -> Vec<u8> {
    let extension = u8::from(layer.is_some()) << 2;
    let mut out = vec![kind << 3 | extension | 2];
    out.extend(layer.map(|layer| layer << 5));
    out.extend([payload.len() as u8 | 0x80, (payload.len() >> 7) as u8]);
    out.extend_from_slice(payload);
    out
}

/// The clip as two temporal layers: the key frame, and the rest. Its second
/// operating point has the first layer alone.
fn two_layers(packets: &[&[u8]]) -> Vec<Vec<u8>> {
    let sequence = |payload: &[u8]| {
        let text: String = payload.iter().map(|b| format!("{b:08b}")).collect();
        // Not a reduced header, no timing, display delays, one point of all
        // layers, of a level without a tier, with a display delay.
        assert_eq!(&text[4..24], "00100000000000000000");
        assert!(text[24..].starts_with("00") && &text[29..30] == "1");
        let about = &text[24..34];
        let points = ["000100000011", about, "000100000001", about].concat();
        bits(&[&text[..7], "00001", &points, &text[34..]].concat())
    };
    let layer = |i: usize, unit: &[u8]| -> Vec<u8> {
        let part = |(kind, _, payload): (u8, &[u8], &[u8])| match kind {
            1 => obu(kind, None, &sequence(payload)),
            2 => obu(kind, None, payload),
            _ => obu(kind, Some(u8::from(i > 0)), payload),
        };
        obus(unit).into_iter().flat_map(part).collect()
    };
    packets
        .iter()
        .enumerate()
        .map(|(i, p)| layer(i, p))
        .collect()
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn av1_decodes_the_operating_point_asked_for() {
    let packets = ivf(include_bytes!("data/av1.ivf"));
    let (whole, _) = decode_packets(&Config::new(Codec::Av1), &packets);
    let layered = two_layers(&packets);
    let layered: Vec<&[u8]> = layered.iter().map(Vec::as_slice).collect();
    let mut config = Config::new(Codec::Av1);
    let (frames, errors) = decode_packets(&config, &layered);
    assert_eq!(errors, []);
    assert_eq!(pixels(&frames), pixels(&whole));
    config.av1_operating_point = 1;
    let (frames, errors) = decode_packets(&config, &layered);
    assert_eq!(errors, []);
    assert_eq!(pixels(&frames), pixels(&whole[..1]));
    config.av1_operating_point = 2;
    let mut decoder = Decoder::new(&config).unwrap();
    let sent = decoder.send_packet(layered[0], None);
    assert!(matches!(sent, Err(Error::InvalidConfig { .. })), "{sent:?}");
}

/// The length-delimited format gives the same frames; the other format is
/// refused in its place.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn av1_annex_b_is_the_same_stream() {
    let packets = ivf(include_bytes!("data/av1.ivf"));
    let (expected, _) = decode_packets(&Config::new(Codec::Av1), &packets);
    let sized = |data: &[u8]| {
        let size = [data.len() as u8 | 0x80, (data.len() >> 7) as u8];
        [&size[..], data].concat()
    };
    let annex_b: Vec<Vec<u8>> = packets
        .iter()
        .map(|unit| {
            let own = |(kind, _, payload): (u8, &[u8], &[u8])| {
                sized(&[&[kind << 3][..], payload].concat())
            };
            let frame: Vec<u8> = obus(unit).into_iter().flat_map(own).collect();
            sized(&sized(&frame))
        })
        .collect();
    let annex_b: Vec<&[u8]> = annex_b.iter().map(Vec::as_slice).collect();
    let mut config = Config::new(Codec::Av1);
    config.av1_annex_b = true;
    let (frames, errors) = decode_packets(&config, &annex_b);
    assert_eq!(errors, []);
    assert_eq!(pixels(&frames), pixels(&expected));
    let mut decoder = Decoder::new(&config).unwrap();
    let sent = decoder.send_packet(packets[0], None);
    assert!(matches!(sent, Err(Error::InvalidStream { .. })), "{sent:?}");
}

/// Five intra pictures of steps from left to right, 98x66. VC-1 decoding is
/// exact, so the samples are known; FFmpeg's software decoder gives the same.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn vc1_decodes() {
    let clip: &[u8] = include_bytes!("data/intra.vc1");
    // How many columns each step is wide.
    let steps: [&[usize]; 5] = [
        &[48, 48, 2],
        &[40, 40, 18],
        &[32, 32, 32, 2],
        &[24, 24, 24, 24, 2],
        &[16, 16, 16, 16, 16, 16, 2],
    ];
    let samples = [130, 132, 134, 136, 138, 140, 142];
    for chunk in [clip.len(), 1] {
        let packets: Vec<&[u8]> = clip.chunks(chunk).collect();
        let (frames, errors) = decode_packets(&Config::new(Codec::Vc1), &packets);
        assert_eq!((frames.len(), errors), (5, vec![]));
        for (i, frame) in frames.iter().enumerate() {
            let (info, view) = (frame.info(), frame.as_ref());
            assert_eq!((info.width, info.height), (98, 66));
            assert_eq!(info.picture_type, PictureType::Intra);
            let widths = steps[i].iter().zip(samples);
            let row: Vec<u8> = widths.flat_map(|(&n, v)| vec![v; n]).collect();
            assert!(view.luma().chunks(98).all(|r| r == row), "luma of {i}");
            let u = if i % 2 == 0 { 126 } else { 130 };
            assert!(view.chroma().chunks(2).all(|c| c == [u, 128]), "chroma {i}");
        }
    }
}

/// Three sequences, of which the second is one picture and the third takes
/// over its decoder at another size. A picture reported late is shown as
/// itself or not at all, never as one of an older decoder.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_late_picture_is_not_taken_for_an_older_one() {
    let ten: &[u8] = include_bytes!("data/main10.265");
    let one = with_messages(include_bytes!("data/main.265"), Codec::Hevc, &[]).swap_remove(0);
    let other: &[u8] = include_bytes!("data/other.265");
    let mut config = Config::new(Codec::Hevc);
    config.max_size = Some((512, 512));
    let mut expected = Vec::new();
    for part in [ten, &one[..], other] {
        let (frames, errors) = decode_packets(&config, &[part]);
        assert_eq!(errors, []);
        expected.extend(frames);
    }
    let count = expected.len();
    let parts = [ten, &one[..], other];
    let whole = parts.concat();
    let small: Vec<&[u8]> = whole.chunks(64).collect();
    for packets in [&parts[..], &[&whole[..]], &small] {
        let (frames, errors) = decode_packets(&config, packets);
        println!("{} of {count} shown, {errors:?}", frames.len());
        assert!(
            frames.len() == count || !errors.is_empty(),
            "lost in silence"
        );
        let mut rest = pictures(&expected).into_iter();
        for frame in &frames {
            assert!(rest.any(|p| p == picture(frame)), "not the picture due");
        }
    }
}

/// AV1 messages stay with the frame their temporal unit shows, also when that
/// was decoded in an earlier one, and so does the timestamp.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn av1_messages_come_with_the_frame_that_is_shown() {
    let packets = ivf(include_bytes!("data/av1.ivf"));
    let mut shown_again = 0;
    let marked: Vec<Vec<u8>> = packets
        .iter()
        .enumerate()
        .map(|(i, unit)| {
            let frames = obus(unit).into_iter().filter(|o| matches!(o.0, 3 | 6));
            shown_again += usize::from(frames.clone().all(|o| o.2[0] & 0x80 != 0));
            let message = [&[4][..], &t35(i), &[0x80]].concat();
            // After the temporal delimiter.
            [&unit[..2], &obu(5, None, &message), &unit[2..]].concat()
        })
        .collect();
    assert!(shown_again > 0, "the case was not reached");
    let (plain, _) = decode_packets(&Config::new(Codec::Av1), &packets);
    let mut decoder = Decoder::new(&Config::new(Codec::Av1)).unwrap();
    let mut frames = Vec::new();
    for (i, packet) in marked.iter().enumerate() {
        // The second half has none, and counts on.
        let time = (i < 9).then_some(1000 * i as i64);
        decoder.send_packet(packet, time).unwrap();
        drain(&mut decoder, &mut frames);
    }
    decoder.finish().unwrap();
    drain(&mut decoder, &mut frames);
    assert_eq!(pixels(&frames), pixels(&plain));
    let times: Vec<i64> = frames.iter().map(|f| f.info().timestamp).collect();
    println!("{times:?}");
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(frame.metadata(), [Metadata::ItuT35(t35(i))]);
        // The stream does not say its frame rate: 30 are taken for granted.
        let last = 8000 + 333_333 * (i as i64 - 8);
        assert_eq!(times[i], if i < 9 { 1000 * i as i64 } else { last });
    }
}

/// Captions of an MPEG-2 picture.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn mpeg2_user_data_comes_with_its_picture() {
    let clip: &[u8] = include_bytes!("data/mpeg2.m2v");
    let mut marked = Vec::new();
    let mut count = 0;
    let mut at = 0;
    // In front of the first slice of every picture.
    for i in 0..clip.len() - 3 {
        if clip[i..i + 4] == [0, 0, 1, 1] {
            marked.extend_from_slice(&clip[at..i]);
            marked.extend(b"\0\0\x01\xb2GA94\x03");
            marked.push(0x40 + count);
            (count, at) = (count + 1, i);
        }
    }
    marked.extend_from_slice(&clip[at..]);
    assert_eq!(usize::from(count), FRAMES);
    let (frames, errors) = decode_packets(&Config::new(Codec::Mpeg2), &[&marked]);
    assert_eq!((frames.len(), errors), (FRAMES, vec![]));
    let mut seen: Vec<u8> = Vec::new();
    for frame in &frames {
        let data = frame.metadata().iter().filter_map(|m| match m {
            Metadata::UserData(data) => Some(data),
            _ => None,
        });
        let data: Vec<_> = data.collect();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0][..5], *b"GA94\x03");
        seen.push(data[0][5] - 0x40);
    }
    println!("{seen:?}");
    assert_eq!(seen[0], 0);
    assert!(seen.windows(2).any(|w| w[0] > w[1]), "no reordering");
    seen.sort_unstable();
    assert_eq!(seen, (0..count).collect::<Vec<u8>>());
}
