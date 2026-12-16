//! The stereo mode is chosen per encoder (issue #311): joint stereo (the
//! default), stereo, or dual channel.
//!
//! A stream keeps one channel mode from its tag frame to its last frame, so
//! every check here reads the header of every frame. The fixtures are generated
//! in-test and decoded with this crate's decoder.

use rusty_mp3::frame::ChannelMode;
use rusty_mp3::header::FrameHeader;
use rusty_mp3::{Mp3Decoder, Mp3Encoder, Mp3EncoderConfig, StereoMode};

const SR: u32 = 44100;
/// Per-channel samples: 24 MPEG-1 frames.
const N: usize = 24 * 1152;

fn drain(mut e: Mp3Encoder) -> Vec<u8> {
    e.finish();
    let mut out = Vec::new();
    while let Ok(p) = e.next_packet() {
        out.extend_from_slice(&p);
    }
    out
}

fn encode(cfg: Mp3EncoderConfig, mode: Option<StereoMode>, pcm: &[f32], ch: u16) -> Vec<u8> {
    let mut e = Mp3Encoder::new(cfg);
    if let Some(mode) = mode {
        e = e.with_stereo_mode(mode);
    }
    e.push_pcm_f32(pcm, ch, SR).unwrap();
    drain(e)
}

/// The header of every frame of the stream, the tag frame first.
fn headers(mp3: &[u8]) -> Vec<FrameHeader> {
    let mut out = Vec::new();
    let mut p = 0;
    while p + 4 <= mp3.len() {
        let h = FrameHeader::parse([mp3[p], mp3[p + 1], mp3[p + 2], mp3[p + 3]])
            .unwrap_or_else(|_| panic!("no frame header at byte {p}"));
        p += h.frame_size();
        out.push(h);
    }
    assert_eq!(p, mp3.len(), "trailing bytes after the last frame");
    assert!(out.len() > 2, "a tag frame and audio frames");
    out
}

/// The stereo mode the LAME tag records (misc byte, bits 2-4): 0 mono,
/// 1 stereo, 2 dual channel, 3 joint.
fn tag_stereo_field(mp3: &[u8]) -> u8 {
    let h = FrameHeader::parse([mp3[0], mp3[1], mp3[2], mp3[3]]).unwrap();
    let lame = 4 + h.side_info_len() + 120;
    assert_eq!(&mp3[lame..lame + 4], b"LAME");
    (mp3[lame + 24] >> 2) & 0x07
}

/// Two channels that are nearly the same: the content mid/side suits.
fn alike() -> Vec<f32> {
    let pi2 = 2.0 * std::f32::consts::PI;
    let mut out = Vec::with_capacity(N * 2);
    for i in 0..N {
        let t = i as f32 / SR as f32;
        let base = 0.4 * (pi2 * 900.0 * t).sin();
        out.push(base);
        out.push(base * 0.95 + 0.02 * (pi2 * 1500.0 * t).sin());
    }
    out
}

fn tone(hz: f32, i: usize) -> f32 {
    0.4 * (2.0 * std::f32::consts::PI * hz * i as f32 / SR as f32).sin()
}

/// Two unrelated programmes: 440 Hz on the left, 1000 Hz on the right.
fn two_programmes() -> Vec<f32> {
    let mut out = Vec::with_capacity(N * 2);
    for i in 0..N {
        out.push(tone(440.0, i));
        out.push(tone(1000.0, i));
    }
    out
}

fn decode(mp3: &[u8]) -> (Vec<f32>, Vec<f32>) {
    let mut d = Mp3Decoder::new();
    d.push(mp3);
    d.flush();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    while let Ok(f) = d.next_frame() {
        assert_eq!(f.channels, 2);
        for fr in f.samples.chunks_exact(2) {
            left.push(fr[0]);
            right.push(fr[1]);
        }
    }
    (left, right)
}

/// The best SNR of `got` against `want` over the decoder's possible delays.
fn best_snr(want: &[f32], got: &[f32]) -> f64 {
    let (mut best, skip) = (f64::NEG_INFINITY, 2304usize);
    for delay in 0..3000 {
        let (mut sig, mut err, mut n) = (0f64, 0f64, 0usize);
        let mut i = skip;
        while i + delay < got.len() && i < want.len() {
            let r = f64::from(want[i]);
            sig += r * r;
            err += (r - f64::from(got[i + delay])).powi(2);
            n += 1;
            i += 1;
        }
        if n > 5000 && err > 0.0 {
            best = best.max(10.0 * (sig / err).log10());
        }
    }
    best
}

fn is_joint(m: ChannelMode) -> bool {
    matches!(m, ChannelMode::JointStereo { .. })
}

/// The default is unchanged: joint stereo, and the bytes an encoder wrote
/// before the mode could be chosen.
#[test]
fn default_is_joint_stereo_and_byte_identical() {
    let pcm = alike();
    let plain = encode(Mp3EncoderConfig::default(), None, &pcm, 2);
    let joint = encode(
        Mp3EncoderConfig::default(),
        Some(StereoMode::Joint),
        &pcm,
        2,
    );
    assert_eq!(plain, joint, "Joint is the default, byte for byte");

    let hs = headers(&plain);
    assert!(hs.iter().all(|h| is_joint(h.channel_mode)));
    assert!(
        hs.iter().any(|h| matches!(
            h.channel_mode,
            ChannelMode::JointStereo {
                ms_stereo: true,
                ..
            }
        )),
        "channels this alike are coded mid/side in joint mode"
    );
    assert_eq!(tag_stereo_field(&plain), 3);
    assert_eq!(Mp3Encoder::default().stereo_mode(), StereoMode::Joint);
}

/// Stereo: every frame, the tag frame included, says stereo, on the very input
/// joint mode codes mid/side; both channels survive.
#[test]
fn stereo_marks_every_frame_stereo() {
    let pcm = alike();
    let mp3 = encode(
        Mp3EncoderConfig::default(),
        Some(StereoMode::Stereo),
        &pcm,
        2,
    );
    let hs = headers(&mp3);
    assert!(
        hs.iter().all(|h| h.channel_mode == ChannelMode::Stereo),
        "{:?}",
        hs.iter().map(|h| h.channel_mode).collect::<Vec<_>>()
    );
    assert_eq!(tag_stereo_field(&mp3), 1);

    let (left, right) = decode(&mp3);
    let want_l: Vec<f32> = pcm.iter().step_by(2).copied().collect();
    let want_r: Vec<f32> = pcm.iter().skip(1).step_by(2).copied().collect();
    let (snr_l, snr_r) = (best_snr(&want_l, &left), best_snr(&want_r, &right));
    assert!(
        snr_l > 20.0 && snr_r > 20.0,
        "stereo too noisy: L {snr_l} R {snr_r}"
    );
}

/// Dual channel: every frame says dual channel, and each programme comes back
/// on its own channel.
#[test]
fn dual_channel_keeps_two_programmes_apart() {
    let pcm = two_programmes();
    let mp3 = encode(
        Mp3EncoderConfig::default(),
        Some(StereoMode::DualChannel),
        &pcm,
        2,
    );
    let hs = headers(&mp3);
    assert!(
        hs.iter().all(|h| h.channel_mode == ChannelMode::DualMono),
        "{:?}",
        hs.iter().map(|h| h.channel_mode).collect::<Vec<_>>()
    );
    assert_eq!(tag_stereo_field(&mp3), 2);

    let (left, right) = decode(&mp3);
    let want_l: Vec<f32> = (0..N).map(|i| tone(440.0, i)).collect();
    let want_r: Vec<f32> = (0..N).map(|i| tone(1000.0, i)).collect();
    let (own_l, own_r) = (best_snr(&want_l, &left), best_snr(&want_r, &right));
    assert!(
        own_l > 20.0 && own_r > 20.0,
        "dual channel too noisy: L {own_l} R {own_r}"
    );
    // Neither channel carries the other's programme.
    let (cross_l, cross_r) = (best_snr(&want_r, &left), best_snr(&want_l, &right));
    assert!(
        cross_l < 3.0 && cross_r < 3.0,
        "programmes leaked: L {cross_l} R {cross_r}"
    );
}

/// The mode holds under VBR too, where the frames differ in bitrate.
#[test]
fn the_mode_holds_under_vbr() {
    let pcm = alike();
    let vbr = Mp3EncoderConfig {
        bitrate_kbps: 0,
        vbr_quality: Some(rusty_mp3::vbr_quality_index(3.0)),
    };
    for (mode, want, field) in [
        (StereoMode::Stereo, ChannelMode::Stereo, 1),
        (StereoMode::DualChannel, ChannelMode::DualMono, 2),
    ] {
        let mp3 = encode(vbr, Some(mode), &pcm, 2);
        assert!(
            headers(&mp3).iter().all(|h| h.channel_mode == want),
            "{mode:?}"
        );
        assert_eq!(tag_stereo_field(&mp3), field, "{mode:?}");
    }
}

/// The choice belongs to one encoder: three encoders fed in turn in one
/// process each keep their own mode.
#[test]
fn encoders_in_one_process_keep_their_own_mode() {
    let pcm = alike();
    let mut joint = Mp3Encoder::default();
    let mut stereo = Mp3Encoder::default().with_stereo_mode(StereoMode::Stereo);
    let mut dual = Mp3Encoder::default().with_stereo_mode(StereoMode::DualChannel);
    for chunk in pcm.chunks(2 * 1152 * 3) {
        joint.push_pcm_f32(chunk, 2, SR).unwrap();
        stereo.push_pcm_f32(chunk, 2, SR).unwrap();
        dual.push_pcm_f32(chunk, 2, SR).unwrap();
    }
    let (joint, stereo, dual) = (drain(joint), drain(stereo), drain(dual));
    assert!(headers(&joint).iter().all(|h| is_joint(h.channel_mode)));
    assert!(headers(&stereo)
        .iter()
        .all(|h| h.channel_mode == ChannelMode::Stereo));
    assert!(headers(&dual)
        .iter()
        .all(|h| h.channel_mode == ChannelMode::DualMono));
    // The joint encoder is untouched by its neighbours.
    assert_eq!(joint, encode(Mp3EncoderConfig::default(), None, &pcm, 2));
}

/// Mono input stays mono whatever the mode.
#[test]
fn mono_input_ignores_the_mode() {
    let pcm: Vec<f32> = (0..N).map(|i| tone(440.0, i)).collect();
    let plain = encode(Mp3EncoderConfig::default(), None, &pcm, 1);
    for mode in [StereoMode::Stereo, StereoMode::DualChannel] {
        let mp3 = encode(Mp3EncoderConfig::default(), Some(mode), &pcm, 1);
        assert!(headers(&mp3)
            .iter()
            .all(|h| h.channel_mode == ChannelMode::Mono));
        assert_eq!(mp3, plain, "{mode:?}");
    }
    assert_eq!(tag_stereo_field(&plain), 0);
}
