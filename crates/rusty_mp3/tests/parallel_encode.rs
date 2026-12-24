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

/// One encoder's bytes and the parallel ones, from two encoders set up alike.
fn both(
    config: Mp3EncoderConfig,
    pcm: &[f32],
    channels: u16,
    rate: u32,
    threads: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut one = Mp3Encoder::new(config);
    one.push_pcm_f32(pcm, channels, rate).unwrap();
    one.finish();
    let many = Mp3Encoder::new(config)
        .encode_f32_parallel(pcm, channels, rate, threads)
        .unwrap();
    (drain(&mut one), many)
}

fn drain(encoder: &mut Mp3Encoder) -> Vec<u8> {
    let mut out = Vec::new();
    while let Ok(packet) = encoder.next_packet() {
        out.extend_from_slice(&packet);
    }
    out
}

#[test]
fn every_rate_mode_and_channel_count_gives_the_same_bytes() {
    for (bitrate_kbps, vbr_quality) in [
        (0, None),
        (32, None),
        (96, None),
        (256, None),
        (320, None),
        (0, Some(160.0)),
    ] {
        for rate in [48_000, 32_000, 22_050, 8_000] {
            for channels in [1, 3] {
                let pcm = material(2.0, channels, 7);
                let config = Mp3EncoderConfig {
                    bitrate_kbps,
                    vbr_quality,
                };
                let (one, many) = both(config, &pcm, channels as u16, rate, 3);
                assert!(
                    one == many,
                    "{bitrate_kbps} kbps, {vbr_quality:?}, {rate} Hz, {channels} channels"
                );
            }
        }
    }
}

/// Frames coded on their own, VBR and CBR above 256 kbps, are split into
/// pieces as well, with seams wherever the thread count puts them.
#[test]
fn frames_coded_alone_give_the_same_bytes_in_pieces() {
    for (bitrate_kbps, vbr_quality) in [
        (0, Some(245.0)),
        (0, Some(130.0)),
        (0, Some(65.0)),
        (320, None),
    ] {
        for rate in [44_100, 48_000, 32_000, 22_050] {
            for channels in [1, 2] {
                let pcm = material(12.0, channels, 9);
                let config = Mp3EncoderConfig {
                    bitrate_kbps,
                    vbr_quality,
                };
                for threads in [2, 5, 8] {
                    let (one, many) = both(config, &pcm, channels as u16, rate, threads);
                    assert!(
                        one == many,
                        "{bitrate_kbps} kbps, {vbr_quality:?}, {rate} Hz, {channels} channels, {threads} threads"
                    );
                }
            }
        }
    }
}

/// Lengths around the frame size and the smallest piece, samples that are not
/// numbers or far too loud, and a last sample instant that is incomplete.
#[test]
fn awkward_input_gives_the_same_bytes() {
    let mut pcm = material(6.0, 2, 3);
    for (i, x) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30, -0.0]
        .into_iter()
        .cycle()
        .take(400)
        .enumerate()
    {
        pcm[i * 997] = x;
    }
    let frame = 2 * 1152;
    for len in [
        0,
        1,
        2,
        frame - 2,
        frame,
        frame + 2,
        31 * frame,
        62 * frame - 2,
        63 * frame,
        64 * frame + 1,
        pcm.len() - 1,
        pcm.len(),
    ] {
        for threads in [0, 1, 2, 7, usize::MAX] {
            let (one, many) = both(Mp3EncoderConfig::default(), &pcm[..len], 2, 44_100, threads);
            assert!(one == many, "{len} values, {threads} threads");
        }
    }
}

/// Audio pushed before the call is part of the stream.
#[test]
fn audio_pushed_earlier_is_kept() {
    let pcm = material(8.0, 2, 5);
    for split in [2, 1000, 2 * 1152, 2 * 100_000] {
        let (head, tail) = pcm.split_at(split);
        let mut one = Mp3Encoder::new(Mp3EncoderConfig::default());
        one.push_pcm_f32(&pcm, 2, 44_100).unwrap();
        one.finish();
        let mut begun = Mp3Encoder::new(Mp3EncoderConfig::default());
        begun.push_pcm_f32(head, 2, 44_100).unwrap();
        let many = begun.encode_f32_parallel(tail, 2, 44_100, 4).unwrap();
        assert!(drain(&mut one) == many, "split at {split}");
    }
}

#[test]
fn a_rate_mp3_does_not_have_is_an_error() {
    let result =
        Mp3Encoder::new(Mp3EncoderConfig::default()).encode_f32_parallel(&[0.0; 64], 2, 96_000, 4);
    assert!(result.is_err());
}

/// An opening that spends its bits and then asks for more than the stream has
/// saved: the first piece has to start as a stream does, with no spare bits,
/// not as the pieces inside it do.
#[test]
fn a_demanding_opening_gives_the_same_bytes() {
    let mut seed = 11u32;
    for opening in [0.01, 0.1] {
        for opening_frames in [1, 4] {
            let pcm: Vec<f32> = (0..2 * 1152 * 90)
                .map(|i| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let noise = (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
                    let loud = i / (2 * 1152) >= opening_frames;
                    noise * if loud { 0.8 } else { opening }
                })
                .collect();
            for bitrate_kbps in [64, 256] {
                let config = Mp3EncoderConfig {
                    bitrate_kbps,
                    vbr_quality: None,
                };
                let (one, many) = both(config, &pcm, 2, 44_100, 2);
                assert!(
                    one == many,
                    "{opening} for {opening_frames} frames, {bitrate_kbps} kbps"
                );
            }
        }
    }
}
