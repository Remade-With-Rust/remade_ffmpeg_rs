use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};

fn material(frames: usize) -> Vec<f32> {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let noise = (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        let square = if (i / 50) % 2 == 0 { 0.25 } else { -0.25 };
        let hit = if i % 22_050 < 200 { 0.6 } else { 0.0 };
        out.push(square + 0.1 * noise + hit * noise);
        out.push(-0.5 * square + 0.1 * noise);
    }
    out
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn encode(pcm: &[f32], kbps: u32, threads: usize) -> Vec<u8> {
    let config = Mp3EncoderConfig {
        bitrate_kbps: kbps,
        ..Default::default()
    };
    if threads > 1 {
        return Mp3Encoder::new(config)
            .encode_f32_parallel(pcm, 2, 44_100, threads)
            .unwrap();
    }
    let mut enc = Mp3Encoder::new(config);
    enc.push_pcm_f32(pcm, 2, 44_100).unwrap();
    enc.finish();
    let mut out = Vec::new();
    while let Ok(p) = enc.next_packet() {
        out.extend_from_slice(&p);
    }
    out
}

#[test]
fn output_is_identical_on_every_platform() {
    let pcm = material(44_100 * 3);
    for (kbps, expect) in [
        (96, 0x8114_a9c2_8027_1a83_u64),
        (128, 0xd1d3_2fdc_c135_4376),
        (320, 0xc1f3_bd5b_9668_29ba),
    ] {
        for threads in [1, 4] {
            assert_eq!(
                fnv(&encode(&pcm, kbps, threads)),
                expect,
                "{kbps} kbps, {threads} thread(s)"
            );
        }
    }
}

fn encode_with(config: Mp3EncoderConfig, pcm: &[f32], channels: u16, sample_rate: u32) -> Vec<u8> {
    let mut enc = Mp3Encoder::new(config);
    enc.push_pcm_f32(pcm, channels, sample_rate).unwrap();
    enc.finish();
    let mut out = Vec::new();
    while let Ok(p) = enc.next_packet() {
        out.extend_from_slice(&p);
    }
    out
}

#[test]
fn vbr_mono_and_low_rate_output_is_identical_on_every_platform() {
    let stereo = material(44_100 * 3);
    let mono: Vec<f32> = stereo.iter().step_by(2).copied().collect();
    let low = material(22_050 * 3);
    let cases = [
        (
            "VBR -q 2",
            encode_with(
                Mp3EncoderConfig {
                    bitrate_kbps: 0,
                    vbr_quality: Some(rusty_mp3::vbr_quality_index(2.0)),
                },
                &stereo,
                2,
                44_100,
            ),
            0x71d5_4110_3ad6_d927_u64,
        ),
        (
            "mono 128 kbps",
            encode_with(
                Mp3EncoderConfig {
                    bitrate_kbps: 128,
                    ..Default::default()
                },
                &mono,
                1,
                44_100,
            ),
            0xdb98_6ded_54c4_56e8,
        ),
        (
            "22.05 kHz 64 kbps",
            encode_with(
                Mp3EncoderConfig {
                    bitrate_kbps: 64,
                    ..Default::default()
                },
                &low,
                2,
                22_050,
            ),
            0xcd9f_b826_18a0_9958,
        ),
    ];
    let thirty_two = material(32_000 * 3);
    let cases = cases.into_iter().chain([(
        "32 kHz VBR -q 4",
        encode_with(
            Mp3EncoderConfig {
                bitrate_kbps: 0,
                vbr_quality: Some(rusty_mp3::vbr_quality_index(4.0)),
            },
            &thirty_two,
            2,
            32_000,
        ),
        0x28e6_2cf6_8f84_5608_u64,
    )]);
    for (name, mp3, expect) in cases {
        assert_eq!(fnv(&mp3), expect, "{name}: {:#018x}", fnv(&mp3));
    }
}
