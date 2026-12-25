//! Colour labels, HDR metadata, reference invalidation and intra refresh on a
//! real GPU.
//!
//! `#[ignore]`d like the other hardware tests. Run with
//!
//! ```sh
//! cargo test -p rusty_nvenc --release --test hw_b -- --ignored --test-threads 1 --nocapture
//! ```

#![cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]

use std::time::Duration;

use rusty_nvenc::{
    Codec, ColorDescription, Config, ContentLight, Encoder, Error, Frame, HdrMetadata,
    IntraRefresh, MasteringDisplay, Packet, PictureType, Preset, Tuning, WatchedEncoder,
};
#[cfg(target_os = "windows")]
use rusty_nvenc::{PixelFormat, RateControl};

const W: u32 = 640;
const H: u32 = 360;
const CODECS: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];

/// A moving gradient, a block that moves the other way, and noise, in all
/// three planes. NV12.
fn clip(frames: usize) -> Vec<Vec<u8>> {
    let (w, h) = (W as usize, H as usize);
    let mut seed = 0x1234_5678u32;
    (0..frames)
        .map(|t| {
            let mut f = vec![128u8; w * h * 3 / 2];
            for y in 0..h {
                for x in 0..w {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let in_block = (400..464).contains(&(x + 3 * t)) && (100..164).contains(&y);
                    let v = if in_block {
                        220
                    } else {
                        20 + (x + 2 * t) / 5 + y / 6
                    };
                    f[y * w + x] = v as u8 + (seed >> 30) as u8;
                    if x % 2 == 0 && y % 2 == 0 {
                        let (u, v) = match in_block {
                            true => (60, 190),
                            false => (80 + (x + 2 * t) / 8, 170 - (y + 3 * t) / 5),
                        };
                        let at = w * h + y / 2 * w + x;
                        f[at] = u as u8 + (seed >> 29 & 1) as u8;
                        f[at + 1] = v as u8 + (seed >> 28 & 1) as u8;
                    }
                }
            }
            f
        })
        .collect()
}

fn config(codec: Codec) -> Config {
    let mut c = match codec {
        Codec::Hevc => Config::hevc(W, H),
        Codec::Av1 => Config::av1(W, H),
        _ => Config::h264(W, H),
    };
    c.gop_length = Some(10);
    c.b_frames = Some(0);
    c
}

/// A streaming host's settings at a constant QP: one packet per call.
fn low_latency(codec: Codec) -> Config {
    let mut c = config(codec);
    c.tuning = Tuning::UltraLowLatency;
    c.gop_length = Some(Config::INFINITE_GOP);
    c
}

fn frame(data: &[u8], pts: u64) -> Frame<'_> {
    Frame::from_nv12(data, W, H, pts).expect("frame")
}

/// Encodes the clip, with a keyframe forced at each of `forced`.
fn encode(c: &Config, clip: &[Vec<u8>], forced: &[usize]) -> Vec<Packet> {
    let mut e = Encoder::new(c).expect("encoder");
    let mut out = Vec::new();
    for (i, f) in clip.iter().enumerate() {
        let mut f = frame(f, i as u64);
        f.force_keyframe = forced.contains(&i);
        out.extend(e.encode(&f).expect("encode"));
    }
    e.finish().expect("finish");
    while let Some(p) = e.receive_packet().expect("packet") {
        out.push(p);
    }
    out
}

fn stream<'a>(packets: impl IntoIterator<Item = &'a Packet>) -> Vec<u8> {
    packets.into_iter().flat_map(|p| p.data.clone()).collect()
}

/// Every decoded picture's three planes, by our own decoder for the codec. An
/// error ends it: what came before is returned.
fn decode(codec: Codec, packets: &[&Packet]) -> Vec<Vec<u8>> {
    decode_size(codec, packets, W as usize, H as usize)
}

fn decode_size(codec: Codec, packets: &[&Packet], w: usize, h: usize) -> Vec<Vec<u8>> {
    let data = stream(packets.iter().copied());
    // Width, height and horizontal and vertical divisor of each plane.
    let sizes = [(w, h, 1), (w / 2, h / 2, 2), (w / 2, h / 2, 2)];
    match codec {
        Codec::Hevc => {
            let mut d = rusty_h265::Decoder::new();
            let _ = d.push_annexb(&data, None);
            d.flush();
            let mut out = Vec::new();
            while let Ok(f) = d.next_frame() {
                let p = &f.picture;
                let mut picture = Vec::with_capacity(w * h * 3 / 2);
                for (plane, (w, h, div)) in p.planes.iter().zip(sizes) {
                    let (left, top) = (p.crop.0 / div, p.crop.1 / div);
                    for r in top..top + h {
                        let row = &plane.data[r * plane.stride + left..][..w];
                        picture.extend(row.iter().map(|&v| v as u8));
                    }
                }
                out.push(picture);
            }
            out
        }
        Codec::Av1 => {
            use rusty_av1d::{PlanarImageComponent as C, Rav1dError};
            // Its frames need more stack than a test thread has.
            let units: Vec<Vec<u8>> = packets.iter().map(|p| p.data.clone()).collect();
            // Sent out one by one: whatever ends the thread, the pictures
            // before it are returned.
            let (sender, pictures) = std::sync::mpsc::channel();
            let run = move || {
                let mut settings = rusty_av1d::Settings::new();
                settings.set_n_threads(1);
                settings.set_max_frame_delay(1);
                let mut d = rusty_av1d::Decoder::with_settings(&settings).expect("rusty_av1d");
                for u in units {
                    let mut sent = d.send_data(u.into_boxed_slice(), None, None, None);
                    loop {
                        while let Ok(p) = d.get_picture() {
                            let mut picture = Vec::with_capacity(w * h * 3 / 2);
                            for (c, (w, h, _)) in [C::Y, C::U, C::V].into_iter().zip(sizes) {
                                let (plane, stride) = (p.plane(c), p.stride(c) as usize);
                                for r in 0..h {
                                    picture.extend_from_slice(&plane[r * stride..][..w]);
                                }
                            }
                            sender.send(picture).expect("send");
                        }
                        match sent {
                            Err(Rav1dError::TryAgain) => sent = d.send_pending_data(),
                            _ => break,
                        }
                    }
                }
            };
            let thread = std::thread::Builder::new().stack_size(16 << 20);
            if thread.spawn(run).expect("thread").join().is_err() {
                println!("the decoder stopped early");
            }
            pictures.iter().collect()
        }
        _ => {
            let decoded = rusty_h264::Decoder::new().decode_stream(&data);
            let decoded = decoded.expect("rusty_h264");
            decoded
                .into_iter()
                .map(|f| [f.y, f.u, f.v].concat())
                .collect()
        }
    }
}

/// How many pictures at the end of two decodes are the same.
fn same_tail(a: &[Vec<u8>], b: &[Vec<u8>]) -> usize {
    let pairs = a.iter().rev().zip(b.iter().rev());
    pairs.take_while(|(a, b)| a == b).count()
}

/// The lowest PSNR of any plane of any picture against the source. It holds
/// a decode to the source itself, not only to another decode.
fn psnr(source: &[Vec<u8>], decoded: &[Vec<u8>]) -> f64 {
    assert_eq!(source.len(), decoded.len());
    let luma = (W * H) as usize;
    let mut worst = f64::INFINITY;
    for (s, d) in source.iter().zip(decoded) {
        let chroma = |k| s[luma..].iter().skip(k).step_by(2);
        let (u, v) = d[luma..].split_at(luma / 4);
        let error = |s: &mut dyn Iterator<Item = &u8>, d: &[u8]| {
            let sum: u32 = s
                .zip(d)
                .map(|(a, b)| u32::from(a.abs_diff(*b)).pow(2))
                .sum();
            f64::from(sum) / d.len() as f64
        };
        for e in [
            error(&mut s[..luma].iter(), &d[..luma]),
            error(&mut chroma(0), u),
            error(&mut chroma(1), v),
        ] {
            worst = worst.min(10.0 * (255.0f64.powi(2) / e).log10());
        }
    }
    worst
}

/// Whether the bits of `pattern` ("0" and "1") are in the data, emulation
/// prevention bytes left out.
fn has_bits(data: &[u8], pattern: &str) -> bool {
    let mut bits = String::new();
    for (i, b) in data.iter().enumerate() {
        if i < 2 || data[i - 2..=i] != [0, 0, 3] {
            bits += &format!("{b:08b}");
        }
    }
    bits.contains(pattern)
}

/// The colour fields as the sequence headers hold them: in H.264 and HEVC
/// `video_signal_type_present_flag`, `video_format` 5, the range and
/// `colour_description_present_flag`, then the three numbers; in AV1 the flag
/// and the numbers, then the range.
fn label(codec: Codec, c: &ColorDescription) -> String {
    let numbers = format!("{:08b}{:08b}{:08b}", c.primaries, c.transfer, c.matrix);
    let range = u8::from(c.full_range);
    match codec {
        Codec::Av1 => format!("1{numbers}{range}"),
        _ => format!("1101{range}1{numbers}"),
    }
}

/// The NAL units of an Annex B stream without their start codes, or the OBUs.
fn units(codec: Codec, data: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out = Vec::new();
    if codec == Codec::Av1 {
        let mut i = 0;
        while i < data.len() {
            let start = i;
            let (mut size, mut shift) = (0usize, 0);
            loop {
                i += 1;
                size |= usize::from(data[i] & 0x7f) << shift;
                shift += 7;
                if data[i] & 0x80 == 0 {
                    break;
                }
            }
            i += 1 + size;
            out.push(((data[start] >> 3) & 15, data[start..i].to_vec()));
        }
        return out;
    }
    let mut starts: Vec<usize> = (3..data.len())
        .filter(|&i| data[i - 3..i] == [0, 0, 1])
        .collect();
    starts.push(data.len() + 3);
    for s in starts.windows(2) {
        let mut unit = &data[s[0]..s[1] - 3];
        while let [rest @ .., 0] = unit {
            unit = rest;
        }
        let kind = match codec {
            Codec::Hevc => (unit[0] >> 1) & 0x3f,
            _ => unit[0] & 0x1f,
        };
        out.push((kind, unit.to_vec()));
    }
    out
}

const fn is_sequence_header(codec: Codec, kind: u8) -> bool {
    match codec {
        Codec::Hevc => kind == 33,
        Codec::Av1 => kind == 1,
        _ => kind == 7,
    }
}

/// The colour description is in every sequence header, and only there: the
/// pictures are the same bytes.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_colour_description_changes_the_sequence_header_only() {
    let clip = clip(12);
    for codec in CODECS {
        let plain = encode(&config(codec), &clip, &[]);
        for color in [
            ColorDescription::BT709,
            ColorDescription::BT2020_PQ,
            ColorDescription::new(1, 13, 6, true),
        ] {
            let mut c = config(codec);
            c.color = Some(color);
            let labelled = encode(&c, &clip, &[]);
            assert_eq!(labelled.len(), 12);
            let mut headers = 0;
            for (a, b) in plain.iter().zip(&labelled) {
                let (a, b) = (units(codec, &a.data), units(codec, &b.data));
                assert_eq!(a.len(), b.len(), "{codec:?}");
                for ((kind, a), (_, b)) in a.iter().zip(&b) {
                    if is_sequence_header(codec, *kind) {
                        headers += 1;
                        assert!(has_bits(b, &label(codec, &color)), "{codec:?} {color:?}");
                        assert!(!has_bits(a, &label(codec, &color)), "{codec:?} {color:?}");
                    } else {
                        assert_eq!(a, b, "{codec:?} {color:?}: unit {kind}");
                    }
                }
            }
            assert_eq!(headers, 2, "{codec:?}: keyframes 0 and 10");
            let set = Encoder::new(&c).expect("encoder").parameter_sets();
            assert!(has_bits(&set.expect("sets"), &label(codec, &color)));
        }
    }
}

/// Which conversion the GPU used, from the 4:2:0 values of four flat colours:
/// the matrix (as H.273 numbers it), whether full range, and how far the
/// values are from it.
#[cfg(target_os = "windows")]
fn conversion(codec: Codec, packet: &Packet, (w, h): (usize, usize)) -> (u32, bool, f64) {
    let picture = decode_size(codec, &[packet], w, h).remove(0);
    let (u, v) = (w * h, w * h * 5 / 4);
    let mut best = (0, false, f64::INFINITY);
    for (matrix, kr, kb) in [(1, 0.2126, 0.0722), (5, 0.299, 0.114), (9, 0.2627, 0.0593)] {
        for full in [false, true] {
            let (low, y_size, c_size) = if full {
                (0.0, 255.0, 255.0)
            } else {
                (16.0, 219.0, 224.0)
            };
            let mut off = 0.0f64;
            for (k, rgb) in COLOURS.iter().enumerate() {
                let [r, g, b] = rgb.map(|v| f64::from(v) / 255.0);
                let y = kr * r + (1.0 - kr - kb) * g + kb * b;
                let (cb, cr) = ((b - y) / (2.0 - 2.0 * kb), (r - y) / (2.0 - 2.0 * kr));
                // The middle of each quarter.
                let (cx, cy) = (w / 8 + k % 2 * (w / 4), h / 8 + k / 2 * (h / 4));
                let c = cy * (w / 2) + cx;
                for (got, want) in [
                    (picture[cy * 2 * w + cx * 2], low + y_size * y),
                    (picture[u + c], 128.0 + c_size * cb),
                    (picture[v + c], 128.0 + c_size * cr),
                ] {
                    off = off.max((f64::from(got) - want.clamp(0.0, 255.0)).abs());
                }
            }
            if off < best.2 {
                best = (matrix, full, off);
            }
        }
    }
    best
}

#[cfg(target_os = "windows")]
const COLOURS: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [200, 100, 50]];

/// A BGRA picture with one of [`COLOURS`] in each quarter.
#[cfg(target_os = "windows")]
fn quarters(w: usize, h: usize) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let [r, g, b] = COLOURS[i % w / (w / 2) + i / w / (h / 2) * 2];
            [b, g, r, 255]
        })
        .collect()
}

/// BGRA textures: unlabelled by default, labelled when asked, and only the
/// label's bits and the conversion differ.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn bgra_textures_can_be_labelled() {
    use rusty_nvenc::{D3d11Device, TextureFrame};
    let device = D3d11Device::create().expect("device");
    let texture = device
        .create_texture(PixelFormat::Bgra8, W, H)
        .expect("texture");
    let pixels: Vec<u8> = (0..W * H).flat_map(|i| [i as u8, 40, 200, 255]).collect();
    texture.write(&pixels, W as usize * 4).expect("write");
    let label = |codec| label(codec, &ColorDescription::BGRA_DESKTOP);
    for codec in CODECS {
        let one = |color| {
            let mut c = config(codec);
            c.pixel_format = PixelFormat::Bgra8;
            c.color = color;
            let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
            e.send_texture(&TextureFrame::new(&texture, 0))
                .expect("send");
            e.finish().expect("finish");
            let p = e.receive_packet().expect("packet").expect("one");
            units(codec, &p.data)
        };
        let (plain, labelled) = (one(None), one(Some(ColorDescription::BGRA_DESKTOP)));
        for ((kind, a), (_, b)) in plain.iter().zip(&labelled) {
            let header = is_sequence_header(codec, *kind);
            assert_eq!(a == b, !header, "{codec:?}: unit {kind}");
            assert_eq!(has_bits(b, &label(codec)), header, "{codec:?}: unit {kind}");
        }
    }
}

/// The GPU converts BGRA with the matrix and to the range the label names.
/// Without a label it goes by the size: BT.601 for small pictures, BT.709 for
/// HD, limited range.
#[cfg(target_os = "windows")]
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn bgra_is_converted_as_the_label_says() {
    use rusty_nvenc::{D3d11Device, TextureFrame};
    let device = D3d11Device::create().expect("device");
    let labels = [
        None,
        Some(ColorDescription::BGRA_DESKTOP),
        Some(ColorDescription::BT709),
        Some(ColorDescription::new(2, 2, 6, false)),
        Some(ColorDescription::BT2020_PQ),
        Some(ColorDescription::new(1, 13, 5, true)),
        Some(ColorDescription::new(1, 13, 1, true)),
    ];
    for (w, h) in [(640, 360), (1920, 1080)] {
        let texture = device
            .create_texture(PixelFormat::Bgra8, w, h)
            .expect("texture");
        let (width, height) = (w as usize, h as usize);
        texture
            .write(&quarters(width, height), width * 4)
            .expect("write");
        for codec in CODECS {
            for color in labels {
                let mut c = config(codec);
                (c.width, c.height, c.color) = (w, h, color);
                c.pixel_format = PixelFormat::Bgra8;
                c.rate_control = RateControl::const_qp(5);
                let mut e = Encoder::with_d3d11(&c, &device).expect("encoder");
                e.send_texture(&TextureFrame::new(&texture, 0))
                    .expect("send");
                e.finish().expect("finish");
                let p = e.receive_packet().expect("packet").expect("one");
                let (matrix, full, off) = conversion(codec, &p, (width, height));
                let label = color.map(|c| (c.matrix, c.full_range));
                println!(
                    "{codec:?} {w}x{h} label {label:?}: matrix {matrix}, full {full}, off by {off:.1}"
                );
                let want = match label {
                    Some((6, range)) => (5, range),
                    Some(l) => l,
                    None if h < 720 => (5, false),
                    None => (1, false),
                };
                assert!(off < 3.0, "no conversion we know");
                assert_eq!((matrix, full), want, "{codec:?} {w}x{h} {label:?}");
            }
        }
    }
}

/// HDR metadata is on every keyframe and nowhere else, however the pictures
/// are held back and reordered; taken out again, the stream is as before.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn hdr_metadata_is_on_every_keyframe() {
    let clip = clip(45);
    let hdr = HdrMetadata::new(
        Some(MasteringDisplay::display_p3(10_000_000, 50)),
        Some(ContentLight::new(1000, 400)),
    );
    for codec in [Codec::Hevc, Codec::Av1] {
        // SEI payload types 137 and 144; metadata types 2 and 1.
        let is_hdr = |(kind, unit): &(u8, Vec<u8>)| match codec {
            Codec::Hevc => *kind == 39 && matches!(unit[2], 137 | 144),
            _ => *kind == 5 && matches!(unit[2], 1 | 2),
        };
        for (preset, b_frames, gop, delay) in [
            (Preset::P4, Some(0), 10, Some(0)),
            (Preset::P4, Some(2), 15, None),
            (Preset::P7, None, 20, Some(8)),
        ] {
            let mut c = config(codec);
            (c.preset, c.b_frames, c.output_delay) = (preset, b_frames, delay);
            c.gop_length = Some(gop);
            let forced = [7, 26];
            let plain = encode(&c, &clip, &forced);
            c.hdr = Some(hdr);
            let with_hdr = encode(&c, &clip, &forced);
            assert_eq!(with_hdr.len(), 45);
            let mut keyframes = 0;
            for (a, b) in plain.iter().zip(&with_hdr) {
                assert_eq!((a.keyframe, a.pts, a.dts), (b.keyframe, b.pts, b.dts));
                let (a, mut b_units) = (units(codec, &a.data), units(codec, &b.data));
                assert!(!a.iter().any(is_hdr));
                let first = b_units.iter().position(is_hdr);
                if let Some(at) = first {
                    // Both, right in front of the first picture data.
                    assert!(is_hdr(&b_units[at + 1]));
                    let next = b_units[at + 2].0;
                    assert!(matches!((codec, next), (Codec::Hevc, 0..=31) | (_, 3 | 6)));
                }
                b_units.retain(|u| !is_hdr(u));
                assert_eq!(a, b_units, "{codec:?} {preset:?}");
                assert_eq!(first.is_some(), b.keyframe, "{codec:?} {preset:?}");
                keyframes += u32::from(b.keyframe);
            }
            assert!(keyframes >= 3, "{codec:?} {preset:?}: {keyframes}");
            println!("{codec:?} {preset:?}: {keyframes} keyframes, each with its metadata");
            // Lent packets have it too.
            let mut e = Encoder::new(&c).expect("encoder");
            e.send_frame(&frame(&clip[0], 0)).expect("send");
            e.finish().expect("finish");
            let lent = e.receive_packet_with(|p| units(codec, p.data).iter().any(is_hdr));
            assert_eq!(lent.expect("packet"), Some(true));
        }
    }
}

/// What a sender does when it hears of a loss.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Recover {
    Nothing,
    Invalidate,
    Keyframe,
}

/// Frame `LOST` never arrives; the news reaches the encoder before frame
/// `NEWS`, the first one the receiver decodes again.
const LOST: usize = 12;
const NEWS: usize = 15;

fn lossy(c: &Config, clip: &[Vec<u8>], recover: Recover) -> Vec<Packet> {
    let mut e = Encoder::new(c).expect("encoder");
    let mut out = Vec::new();
    for (i, data) in clip.iter().enumerate() {
        let mut f = frame(data, i as u64);
        if i == NEWS {
            match recover {
                Recover::Nothing => {}
                Recover::Invalidate => e.invalidate_from(LOST as u32).expect("invalidate"),
                Recover::Keyframe => f.force_keyframe = true,
            }
        }
        out.push(e.encode(&f).expect("encode").expect("a packet per frame"));
    }
    out
}

fn without(packets: &[Packet], gone: std::ops::Range<usize>) -> Vec<&Packet> {
    let kept = packets.iter().enumerate();
    kept.filter(|(i, _)| !gone.contains(i))
        .map(|(_, p)| p)
        .collect()
}

/// After `invalidate_from`, every later picture decodes exactly without the
/// lost ones, from a P picture smaller than a keyframe. Without the call it
/// does not.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn invalidation_recovers_without_a_keyframe() {
    let clip = clip(24);
    for codec in CODECS {
        let mut c = low_latency(codec);
        c.reference_frames = Some(5);
        let tail = |recover| {
            let packets = lossy(&c, &clip, recover);
            let all: Vec<&Packet> = packets.iter().collect();
            let full = decode(codec, &all);
            assert_eq!(full.len(), clip.len());
            println!("{codec:?}, {recover:?}: decoding without the lost packets");
            let kept = decode(codec, &without(&packets, LOST..NEWS));
            (packets, same_tail(&full, &kept))
        };
        let (packets, same) = tail(Recover::Invalidate);
        assert_eq!(same, clip.len() - NEWS, "{codec:?}");
        let kept = decode(codec, &without(&packets, LOST..NEWS));
        let quality = psnr(&clip[NEWS..], &kept[LOST..]);
        println!("{codec:?}: at least {quality:.1} dB after the recovery");
        assert!(quality > 35.0, "{codec:?}: {quality}");
        assert_eq!(packets.iter().filter(|p| p.keyframe).count(), 1);
        let (forced, same) = tail(Recover::Keyframe);
        assert_eq!(same, clip.len() - NEWS, "{codec:?}");
        let (nothing, same) = tail(Recover::Nothing);
        assert!(
            same < clip.len() - NEWS,
            "{codec:?}: the loss does not show"
        );
        // Up to the news nothing is different.
        assert_eq!(stream(&nothing[..NEWS]), stream(&packets[..NEWS]));
        let sizes = [&nothing, &packets, &forced].map(|p| p[NEWS].data.len());
        println!("{codec:?}: usual, recovery and keyframe sizes {sizes:?}");
        assert!(sizes[1] < sizes[2], "{codec:?}: {sizes:?}");
    }
}

/// A receiver goes on reporting a loss until it sees the recovery, and a
/// report can arrive late. Neither costs anything: the frames after the first
/// report are the same bytes, and there is no second keyframe. If the recovery
/// is lost as well, the pictures are exact after a second one. The last good
/// picture is then 6 frames back, which AV1 does not keep: it gets a keyframe.
/// A report from before a keyframe that the GOP length brought changes nothing
/// either.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_loss_reported_again_changes_nothing() {
    let clip = clip(24);
    for codec in CODECS {
        let mut c = low_latency(codec);
        // Enough to go back twice in H.264 and HEVC.
        c.reference_frames = Some(8);
        let run_with = |c: &Config, reports: &[(usize, u32)], forced: Option<usize>| {
            let mut e = Encoder::new(c).expect("encoder");
            let mut out = Vec::new();
            for (i, data) in clip.iter().enumerate() {
                for (_, lost) in reports.iter().filter(|r| r.0 == i) {
                    e.invalidate_from(*lost).expect("invalidate");
                }
                let mut f = frame(data, i as u64);
                f.force_keyframe = forced == Some(i);
                out.push(e.encode(&f).expect("encode").expect("a packet per frame"));
            }
            out
        };
        let run = |reports: &[(usize, u32)], forced| run_with(&c, reports, forced);
        let (lost, news) = (LOST as u32, NEWS);
        let once = run(&[(news, lost)], None);
        let again = [
            (news, lost),
            (news + 1, lost),
            (news + 2, lost + 1),
            (news + 6, lost),
        ];
        let again = run(&again, None);
        assert_eq!(stream(&again), stream(&once), "{codec:?}");
        assert_eq!(again.iter().filter(|p| p.keyframe).count(), 1, "{codec:?}");
        let all: Vec<&Packet> = again.iter().collect();
        let kept = decode(codec, &without(&again, LOST..NEWS));
        let same = same_tail(&decode(codec, &all), &kept);
        assert_eq!(same, clip.len() - NEWS, "{codec:?}");

        // News of a loss from before a keyframe.
        let keyframe = run(&[], Some(news));
        let late = run(&[(news + 1, lost), (news + 3, lost)], Some(news));
        assert_eq!(stream(&late), stream(&keyframe), "{codec:?}");
        // The same where nobody asked for the keyframe: it is known of only
        // when its packet comes out.
        let mut gop = c.clone();
        gop.gop_length = Some(10);
        let without_news = run_with(&gop, &[], None);
        assert!(without_news[10].keyframe, "{codec:?}");
        let late = run_with(&gop, &[(11, 8), (13, 9)], None);
        assert_eq!(stream(&late), stream(&without_news), "{codec:?}");
        // The recovery frame is lost too: that is another loss.
        let second = run(&[(news, lost), (news + 2, news as u32)], None);
        assert_ne!(stream(&second), stream(&once), "{codec:?}");
        let keyframes = second.iter().filter(|p| p.keyframe).count();
        assert_eq!(keyframes, 1 + usize::from(codec == Codec::Av1), "{codec:?}");
        let all: Vec<&Packet> = second.iter().collect();
        let kept = decode(codec, &without(&second, LOST..NEWS + 2));
        let same = same_tail(&decode(codec, &all), &kept);
        assert_eq!(same, clip.len() - NEWS - 2, "{codec:?}");
    }
}

/// How far back a recovery can go: with N reference pictures, to one N frames
/// ago, and with AV1 to 4 at most. The same after a second loss, counted from
/// the last picture before the first.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_recovery_goes_back_as_far_as_documented() {
    let clip = clip(24);
    let good = LOST - 1;
    for codec in CODECS {
        for refs in [4, 8] {
            let mut c = low_latency(codec);
            c.reference_frames = Some(refs);
            // Whether frame `at` is a keyframe after these (call, lost frame).
            let keyframe = |calls: &[(usize, usize)], at: usize| {
                let mut e = Encoder::new(&c).expect("encoder");
                let mut last = None;
                for (i, data) in clip.iter().enumerate().take(at + 1) {
                    for (_, lost) in calls.iter().filter(|r| r.0 == i) {
                        e.invalidate_from(*lost as u32).expect("invalidate");
                    }
                    last = e.encode(&frame(data, i as u64)).expect("encode");
                }
                last.expect("a packet per frame").keyframe
            };
            let reach = match codec {
                Codec::Av1 => 4,
                _ => refs as usize,
            };
            let at = good + reach;
            assert!(!keyframe(&[(at, LOST)], at), "{codec:?} {refs}");
            let second = [(LOST + 1, LOST), (at, LOST + 1)];
            assert!(!keyframe(&second, at), "{codec:?} {refs}, second loss");
            // HEVC goes one further.
            let at = at + 1 + usize::from(codec == Codec::Hevc);
            assert!(
                keyframe(&[(at, LOST)], at),
                "{codec:?} {refs}: not the limit"
            );
            let second = [(LOST + 1, LOST), (at, LOST + 1)];
            println!(
                "{codec:?}, {refs} pictures: {reach} frames back; past the limit, a second loss gives a keyframe: {}",
                keyframe(&second, at)
            );
        }
    }
}

/// When the loss is older than everything the encoder keeps, there is nothing
/// left to predict from, and the stream still recovers.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn invalidating_everything_still_recovers() {
    let clip = clip(24);
    for codec in CODECS {
        let mut c = low_latency(codec);
        c.reference_frames = Some(1);
        let packets = lossy(&c, &clip, Recover::Invalidate);
        let all: Vec<&Packet> = packets.iter().collect();
        let kept = decode(codec, &without(&packets, LOST..NEWS));
        let same = same_tail(&decode(codec, &all), &kept);
        assert_eq!(packets[NEWS].picture_type, PictureType::Idr, "{codec:?}");
        assert_eq!(same, clip.len() - NEWS, "{codec:?}");
    }
}

#[test]
#[ignore = "needs an NVIDIA GPU"]
fn wrong_invalidations_are_typed_errors() {
    let clip = clip(40);
    let is_call = |r| matches!(r, Err(Error::InvalidCall { .. }));
    for codec in CODECS {
        let mut e = Encoder::new(&low_latency(codec)).expect("encoder");
        assert!(is_call(e.invalidate_from(0)), "nothing sent");
        for (i, f) in clip.iter().enumerate() {
            e.encode(&frame(f, i as u64)).expect("encode");
        }
        assert!(is_call(e.invalidate_from(40)));
        assert!(is_call(e.invalidate_from(u32::MAX)));
        // Long gone, and twice: nothing is left either way.
        e.invalidate_from(0).expect("an old frame");
        e.invalidate_from(39).expect("again");
        let p = e.encode(&frame(&clip[0], 40)).expect("encode");
        assert_eq!(p.expect("packet").frame_index, 40);
        e.finish().expect("finish");
        assert!(is_call(e.invalidate_from(39)), "finished");

        let mut c = config(codec);
        c.b_frames = Some(2);
        let mut e = Encoder::new(&c).expect("encoder");
        e.send_frame(&frame(&clip[0], 0)).expect("send");
        assert!(is_call(e.invalidate_from(0)), "B-frames");
    }
}

/// The watched encoder passes the call on: the same bytes.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn a_watched_encoder_invalidates() {
    let clip = clip(24);
    let mut c = low_latency(Codec::Hevc);
    c.reference_frames = Some(5);
    let mut e = WatchedEncoder::new(&c, Duration::from_secs(20)).expect("encoder");
    let mut out = Vec::new();
    for (i, f) in clip.iter().enumerate() {
        if i == NEWS {
            e.invalidate_from(LOST as u32).expect("invalidate");
        }
        out.extend(e.encode(&frame(f, i as u64)).expect("encode"));
    }
    assert_eq!(stream(&out), stream(&lossy(&c, &clip, Recover::Invalidate)));
    assert_ne!(stream(&out), stream(&lossy(&c, &clip, Recover::Nothing)));
}

/// Intra refresh: one keyframe, and after a whole wave a receiver that lost a
/// packet, or that began with another picture altogether, has the encoder's
/// pictures exactly. Without the waves the damage stays.
///
/// Two decodes by the same decoder are compared, and for HEVC the pictures
/// with the source. Not for H.264: rusty_h264 1.0.0 does not decode these
/// streams exactly yet (it falls from 51 to 14 dB in the waves), so here H.264
/// only shows that the two decodes agree. Whether the pictures are right,
/// FFmpeg tells: `examples/nvenc_lossy.rs` writes both streams for it.
#[test]
#[ignore = "needs an NVIDIA GPU"]
fn intra_refresh_recovers_after_one_wave() {
    const PERIOD: usize = 15;
    const COUNT: usize = 5;
    let clip = clip(45);
    let grey = vec![vec![128u8; clip[0].len()]];
    for codec in [Codec::H264, Codec::Hevc] {
        for refresh in [true, false] {
            let mut c = low_latency(codec);
            c.gop_length = None;
            c.b_frames = None;
            c.reference_frames = Some(1);
            if refresh {
                c.intra_refresh = Some(IntraRefresh::new(PERIOD as u32, COUNT as u32));
                c.reference_frames = None;
            }
            let packets = encode(&c, &clip, &[]);
            assert_eq!(packets.iter().filter(|p| p.keyframe).count(), 1);
            let full = decode(codec, &packets.iter().collect::<Vec<_>>());
            assert_eq!(full.len(), clip.len());
            if codec == Codec::Hevc {
                let quality = psnr(&clip, &full);
                println!("{codec:?}, waves {refresh}: at least {quality:.1} dB");
                assert!(quality > 35.0, "{quality}");
            }

            // Lost in the middle of the first wave (frames 15 to 19): right
            // again from the end of the second.
            let lost = decode(codec, &without(&packets, 17..18));
            // Began at frame 17, holding a grey picture.
            let mut joined = encode(&c, &grey, &[]);
            joined.extend_from_slice(&packets[17..]);
            let joined = decode(codec, &joined.iter().collect::<Vec<_>>());
            let right = clip.len() - (2 * PERIOD + COUNT);
            for (what, got) in [("loss", &lost), ("join", &joined)] {
                let same = same_tail(&full, got);
                println!("{codec:?}, waves {refresh}, {what}: last {same} pictures exact");
                if refresh {
                    assert!(same >= right, "{codec:?} {what}: {same}");
                    assert!(same < clip.len() - 18, "{codec:?} {what}: no damage at all");
                } else {
                    assert_eq!(same, 0, "{codec:?} {what}");
                }
            }
        }
    }
}
