//! [`Mp3Decoder::with_keep_timing`]: a damaged stream keeps its timeline.
//! Every frame the stream takes gives exactly its own length of audio, real
//! or silence, so the audio after a damaged frame stays where it was.
//!
//! Every stream here is built in the test.

use rusty_mp3::header::FrameHeader;
use rusty_mp3::layer12::Layer12Header;
use rusty_mp3::{DecodeHealth, DecodedAudio, Mp3Decoder, Mp3Encoder, Mp3EncoderConfig};

const SPF: usize = 1152;

fn frames_of(mut dec: Mp3Decoder, chunks: &[&[u8]]) -> (Vec<DecodedAudio>, DecodeHealth) {
    let mut out = Vec::new();
    for chunk in chunks {
        dec.push(chunk);
        while let Ok(f) = dec.next_frame() {
            out.push(f);
        }
    }
    dec.flush();
    while let Ok(f) = dec.next_frame() {
        out.push(f);
    }
    (out, dec.health())
}

fn decode(bytes: &[u8]) -> (Vec<DecodedAudio>, DecodeHealth) {
    frames_of(Mp3Decoder::new(), &[bytes])
}

fn keep(bytes: &[u8]) -> (Vec<DecodedAudio>, DecodeHealth) {
    frames_of(Mp3Decoder::new().with_keep_timing(true), &[bytes])
}

fn counts(h: DecodeHealth) -> (u64, u64) {
    (h.real_frames, h.concealed_frames)
}

fn samples(frames: &[DecodedAudio]) -> usize {
    frames
        .iter()
        .map(|f| f.samples.len() / usize::from(f.channels))
        .sum()
}

fn silent(f: &DecodedAudio) -> bool {
    f.samples.iter().all(|&s| s == 0.0)
}

fn fnv1a(frames: &[DecodedAudio]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in frames.iter().flat_map(|f| &f.samples) {
        for b in s.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// A triangle wave of `period` samples peaking at `peak`: exact arithmetic,
/// so the same samples on every target (`f32::sin` is the platform's libm).
fn triangle(i: usize, period: usize, peak: f32) -> f32 {
    let phase = (i % period) as f32 / period as f32;
    peak * (4.0 * (phase - 0.5).abs() - 1.0)
}

/// Two seconds of 128 kbps stereo Layer III, and where each frame starts.
fn layer3_stream() -> (Vec<u8>, Vec<usize>) {
    let pcm: Vec<f32> = (0..2 * 44100)
        .flat_map(|i| {
            let click = if i % 4000 < 40 {
                triangle(i, 5, 0.4)
            } else {
                0.0
            };
            [triangle(i, 126, 0.3) + click, triangle(i, 203, 0.25)]
        })
        .collect();
    let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 128,
        vbr_quality: None,
    });
    enc.push_pcm_f32(&pcm, 2, 44100).unwrap();
    enc.finish();
    let mut mp3 = Vec::new();
    while let Ok(p) = enc.next_packet() {
        mp3.extend_from_slice(&p);
    }
    let (mut at, mut starts) = (0, Vec::new());
    while at + 4 <= mp3.len() {
        let h = FrameHeader::parse([mp3[at], mp3[at + 1], mp3[at + 2], mp3[at + 3]]).unwrap();
        starts.push(at);
        at += h.frame_size();
    }
    assert_eq!(at, mp3.len());
    (mp3, starts)
}

/// `kept` is `dropped` with frames of silence put in: every frame of the
/// default decode comes out of the timing-keeping one, in order, bit for bit.
fn only_silence_added(dropped: &[DecodedAudio], kept: &[DecodedAudio]) -> bool {
    let mut it = dropped.iter().peekable();
    for f in kept {
        match it.peek() {
            Some(d) if d.samples == f.samples => {
                it.next();
            }
            _ if silent(f) => {}
            _ => return false,
        }
    }
    it.next().is_none()
}

/// The xorshift stream the flips are drawn from: the same on every target.
fn xorshift(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

/// Bits flipped in the side information and main data of every fourth frame,
/// never in a header.
fn bit_flipped(mp3: &[u8], starts: &[usize]) -> Vec<u8> {
    let mut hurt = mp3.to_vec();
    let mut seed = 0x9E37_79B9;
    for (k, &at) in starts.iter().enumerate().skip(3).step_by(4) {
        let end = starts.get(k + 1).copied().unwrap_or(mp3.len());
        for _ in 0..12 {
            let i = at + 4 + xorshift(&mut seed) as usize % (end - at - 4);
            hurt[i] ^= 1 << (xorshift(&mut seed) % 8);
        }
    }
    hurt
}

#[test]
fn an_intact_stream_decodes_the_same_either_way() {
    let (mp3, starts) = layer3_stream();
    let (dropped, dh) = decode(&mp3);
    let (kept, kh) = keep(&mp3);
    assert_eq!(dropped.len(), starts.len());
    assert_eq!(fnv1a(&dropped), fnv1a(&kept));
    assert_eq!(dh, kh);
    assert_eq!(counts(kh), (starts.len() as u64, 0));
}

/// The crate's wasm fixture, and where each frame starts: after its `ID3v2`
/// tag, up to whatever follows the last frame.
fn fixture() -> (Vec<u8>, Vec<usize>) {
    let mp3 = include_bytes!("../examples/wasmcheck_fixture.mp3").to_vec();
    let tag = mp3[6..10]
        .iter()
        .fold(0usize, |a, &x| (a << 7) | usize::from(x));
    let (mut at, mut starts) = (10 + tag, Vec::new());
    while let Some(h) = mp3
        .get(at..at + 4)
        .and_then(|b| FrameHeader::parse([b[0], b[1], b[2], b[3]]).ok())
        .filter(|h| at + h.frame_size() <= mp3.len())
    {
        starts.push(at);
        at += h.frame_size();
    }
    (mp3, starts)
}

#[test]
fn bit_flipped_bodies_keep_every_frame() {
    for (mp3, starts) in [layer3_stream(), fixture()] {
        let end = starts.last().map(|&at| {
            at + FrameHeader::parse([mp3[at], mp3[at + 1], mp3[at + 2], mp3[at + 3]])
                .unwrap()
                .frame_size()
        });
        let hurt = bit_flipped(&mp3[..end.unwrap()], &starts);
        let (dropped, dh) = decode(&hurt);
        let (kept, kh) = keep(&hurt);
        let spf = kept[0].samples.len() / usize::from(kept[0].channels);
        assert!(dropped.len() < starts.len(), "no frame was refused");
        assert_eq!(kept.len(), starts.len());
        assert_eq!(samples(&kept), starts.len() * spf);
        assert!(kept
            .iter()
            .all(|f| (f.channels, f.sample_rate) == (kept[0].channels, kept[0].sample_rate)));
        assert!(only_silence_added(&dropped, &kept));
        assert_eq!(kh.real_frames, dh.real_frames);
        assert_eq!(
            kh.concealed_frames,
            dh.concealed_frames + (starts.len() - dropped.len()) as u64
        );
        assert_eq!(kh.real_frames + kh.concealed_frames, starts.len() as u64);
    }
}

/// The same samples on every target: the bit-flipped fixture, pinned.
#[test]
fn bit_flipped_fixture_is_pinned() {
    let (mp3, starts) = fixture();
    let hurt = bit_flipped(&mp3, &starts);
    let (kept, kh) = keep(&hurt);
    assert_eq!(kept.len(), starts.len());
    assert_eq!(counts(kh), (starts.len() as u64 - 1, 1));
    assert_eq!(fnv1a(&kept), 0x8f16_2bf0_4d65_1384, "{:#x}", fnv1a(&kept));
}

#[test]
fn bodies_of_nothing_but_0xff_are_silence_and_no_real_frame() {
    let (mp3, starts) = layer3_stream();
    let mut hurt = mp3.clone();
    for (k, &at) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(mp3.len());
        hurt[at + 4..end].fill(0xFF);
    }
    let (dropped, dh) = decode(&hurt);
    assert!(dropped.is_empty());
    assert_eq!(dh.real_frames, 0);
    let (kept, kh) = keep(&hurt);
    assert_eq!(kept.len(), starts.len());
    assert_eq!(samples(&kept), starts.len() * SPF);
    assert!(kept.iter().all(silent));
    assert_eq!(counts(kh), (0, starts.len() as u64));
}

#[test]
fn a_truncated_last_frame_keeps_its_place() {
    let (mp3, starts) = layer3_stream();
    let last = *starts.last().unwrap();
    let cut = &mp3[..last + (mp3.len() - last) / 2];
    let (dropped, _) = decode(cut);
    assert_eq!(dropped.len(), starts.len() - 1);
    let (kept, kh) = keep(cut);
    assert_eq!(kept.len(), starts.len());
    assert_eq!(samples(&kept), starts.len() * SPF);
    assert_eq!(kh.real_frames + kh.concealed_frames, starts.len() as u64);
    assert_eq!(fnv1a(&kept[..dropped.len()]), fnv1a(&dropped));
    // Fed a few bytes at a time, and flushed twice, it decides the same.
    let chunks: Vec<&[u8]> = cut.chunks(97).collect();
    let mut dec = Mp3Decoder::new().with_keep_timing(true);
    let mut streamed = Vec::new();
    for chunk in &chunks {
        dec.push(chunk);
        while let Ok(f) = dec.next_frame() {
            streamed.push(f);
        }
    }
    dec.flush();
    dec.flush();
    while let Ok(f) = dec.next_frame() {
        streamed.push(f);
    }
    assert_eq!(fnv1a(&streamed), fnv1a(&kept));
    assert_eq!(dec.health(), kh);
}

/// Cut before its side information ends, the last frame holds no audio of its
/// own: it keeps its place, and is not counted as real.
#[test]
fn a_last_frame_without_its_side_information_is_not_real() {
    let (mp3, starts) = layer3_stream();
    let last = *starts.last().unwrap();
    let n = starts.len() as u64;
    let side_info = 4 + 32; // MPEG-1 stereo, no CRC
    for (left, want) in [
        (4, (n - 1, 1)),
        (20, (n - 1, 1)),
        (side_info - 1, (n - 1, 1)),
        (side_info, (n, 0)),
    ] {
        let (kept, kh) = keep(&mp3[..last + left]);
        assert_eq!(kept.len(), starts.len(), "{left} bytes left");
        assert_eq!(counts(kh), want, "{left} bytes left");
    }
}

/// A damaged bitrate field makes a frame claim another length. Too long a one
/// must not swallow the good frames after it, wherever in the stream it is.
#[test]
fn a_damaged_bitrate_field_moves_nothing() {
    let (mp3, starts) = layer3_stream();
    let clean = fnv1a(&decode(&mp3).0);
    let size = |b: &[u8], at: usize| {
        FrameHeader::parse([b[at], b[at + 1], b[at + 2], b[at + 3]])
            .unwrap()
            .frame_size()
    };
    for k in [10, 40, starts.len() - 4, starts.len() - 2] {
        let at = starts[k];
        for index in 1..=14u8 {
            let mut hurt = mp3.clone();
            hurt[at + 2] = hurt[at + 2] & 0x0F | index << 4;
            if k == starts.len() - 2 && size(&hurt, at) < size(&mp3, at) {
                // Bytes are left over before the last frame, so it is found by
                // searching, and nothing after it can vouch for it.
                continue;
            }
            let (kept, kh) = keep(&hurt);
            let what = format!("frame {k}, bitrate index {index}");
            assert_eq!(kept.len(), starts.len(), "{what}");
            assert_eq!(samples(&kept), starts.len() * SPF, "{what}");
            assert_eq!(kh.real_frames + kh.concealed_frames, starts.len() as u64);
            if size(&hurt, at) >= size(&mp3, at) {
                // Its own data is all there, so nothing at all is lost.
                assert_eq!(fnv1a(&kept), clean, "{what}");
            }
            let chunks: Vec<&[u8]> = hurt.chunks(97).collect();
            let (streamed, sh) = frames_of(Mp3Decoder::new().with_keep_timing(true), &chunks);
            assert_eq!(fnv1a(&streamed), fnv1a(&kept), "{what}, in chunks");
            assert_eq!(sh, kh, "{what}, in chunks");
        }
    }
}

/// Bytes lost from inside a frame bring the next one closer: the hurt frame
/// ends where that one starts.
#[test]
fn bytes_lost_inside_a_frame_move_nothing() {
    let (mp3, starts) = layer3_stream();
    let at = starts[30] + 100;
    let hurt = [&mp3[..at], &mp3[at + 200..]].concat();
    let (kept, _) = keep(&hurt);
    assert_eq!(kept.len(), starts.len());
    assert_eq!(samples(&kept), starts.len() * SPF);
}

#[test]
fn garbage_between_frames_moves_nothing() {
    let (mp3, starts) = layer3_stream();
    let junk: Vec<u8> = (0..1000).map(|i| (i * 7 % 251) as u8 & 0x7F).collect();
    let k = starts[30];
    let hurt = [&mp3[..k], &junk, &mp3[k..]].concat();
    let (dropped, _) = decode(&hurt);
    assert_eq!(dropped.len(), starts.len() - 1);
    let (kept, kh) = keep(&hurt);
    assert_eq!(kept.len(), starts.len());
    assert_eq!(samples(&kept), starts.len() * SPF);
    assert_eq!(fnv1a(&kept), fnv1a(&decode(&mp3).0));
    assert_eq!(counts(kh), (starts.len() as u64, 0));
}

#[test]
fn refused_layer1_frames_give_silence_of_their_length() {
    let header = [0xFF, 0xFF, 0x18, 0xC0];
    let size = Layer12Header::parse(header).unwrap().frame_size().unwrap();
    let mut file = Vec::new();
    for _ in 0..4 {
        file.extend_from_slice(&header);
        file.resize(file.len() + size - 4, 0);
    }
    let at = file.len() * 30 / 100;
    for j in 0..16 {
        file[at + j * 7] ^= 0x5A;
    }
    let (dropped, _) = decode(&file);
    assert_eq!(dropped.len(), 1);
    let (kept, kh) = keep(&file);
    assert_eq!(samples(&kept), 4 * 384);
    assert!(kept.iter().all(silent));
    assert_eq!(counts(kh), (1, 3));
}
