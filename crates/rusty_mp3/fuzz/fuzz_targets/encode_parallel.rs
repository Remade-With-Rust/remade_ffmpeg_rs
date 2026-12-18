//! `encode_f32_parallel` must give the bytes one encoder gives on ANY input --
//! the equivalence its documentation promises -- and neither may panic. The
//! input is repeated at fuzzer-chosen levels, since a stream is only split when
//! it is at least 64 frames long.
#![no_main]
use libfuzzer_sys::fuzz_target;
use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};

fuzz_target!(|data: &[u8]| {
    if data.len() < 12 {
        return;
    }
    let (cfg, pcm) = data.split_at(8);
    let rate = [44_100, 48_000, 32_000, 22_050][cfg[0] as usize % 4];
    let channels = 1 + (cfg[1] % 3) as u16;
    let config = Mp3EncoderConfig {
        bitrate_kbps: [0, 32, 64, 96, 192, 256, 320][cfg[2] as usize % 7],
        vbr_quality: None,
    };
    let threads = 2 + cfg[3] as usize % 7;
    let pcm: Vec<f32> = pcm
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    let len = channels as usize * 1152 * 100 + cfg[4] as usize;
    let pcm: Vec<f32> = (0..len)
        .map(|i| {
            let level = cfg[5 + (i / 9001) % 3];
            pcm[i % pcm.len()] * f32::from(level) / 64.0
        })
        .collect();

    let mut one = Mp3Encoder::new(config);
    one.push_pcm_f32(&pcm, channels, rate).unwrap();
    one.finish();
    let mut want = Vec::new();
    while let Ok(p) = one.next_packet() {
        want.extend_from_slice(&p);
    }
    let got = Mp3Encoder::new(config)
        .encode_f32_parallel(&pcm, channels, rate, threads)
        .unwrap();
    assert!(got == want, "parallel bytes differ from one encoder's");
});
