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
        (96, 0x7b1c_9b4e_26da_1c34_u64),
        (128, 0xd27f_d01f_3eb4_f536),
        (320, 0xef75_fb1e_487e_c45f),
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
