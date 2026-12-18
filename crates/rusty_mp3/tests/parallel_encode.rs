use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig, StereoMode};

fn sequential(pcm: &[f32], channels: u16, mode: StereoMode) -> Vec<u8> {
    let mut enc = Mp3Encoder::new(Mp3EncoderConfig::default()).with_stereo_mode(mode);
    enc.push_pcm_f32(pcm, channels, 44_100).unwrap();
    enc.finish();
    let mut out = Vec::new();
    while let Ok(p) = enc.next_packet() {
        out.extend_from_slice(&p);
    }
    out
}

fn parallel(pcm: &[f32], channels: u16, mode: StereoMode, threads: usize) -> Vec<u8> {
    Mp3Encoder::new(Mp3EncoderConfig::default())
        .with_stereo_mode(mode)
        .encode_f32_parallel(pcm, channels, 44_100, threads)
        .unwrap()
}

/// Tones, noise, sharp transients (short blocks) and stretches of silence.
fn material(seconds: f32, channels: usize, seed: u64) -> Vec<f32> {
    let frames = (seconds * 44_100.0) as usize;
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f32 / 44_100.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let noise = (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let silent = (t % 7.0) > 6.0;
        let hit = if (t % 0.5) < 0.004 { 0.9 } else { 0.0 };
        for c in 0..channels {
            let tone = 0.3 * (std::f32::consts::TAU * (220.0 + 110.0 * c as f32) * t).sin();
            let x = if silent {
                0.0
            } else {
                tone + 0.05 * noise + hit * noise
            };
            out.push(x);
        }
    }
    out
}

#[test]
fn parallel_encoding_gives_the_same_bytes_as_one_encoder() {
    for (seconds, channels, mode) in [
        (31.0, 2, StereoMode::Joint),
        (20.3, 1, StereoMode::Joint),
        (12.0, 2, StereoMode::Stereo),
        (0.9, 2, StereoMode::Joint),
    ] {
        let pcm = material(seconds, channels, seconds as u64 + channels as u64);
        let one = sequential(&pcm, channels as u16, mode);
        for threads in [2, 3, 4, 8, 16] {
            let many = parallel(&pcm, channels as u16, mode, threads);
            assert!(
                many == one,
                "{seconds} s, {channels} channel(s), {mode:?}, {threads} threads: {} bytes against {}",
                many.len(),
                one.len()
            );
        }
    }
}
