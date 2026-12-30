//! The stream decoder on hostile bytes: `Mp3Decoder::push` in caller-chosen
//! chunks, draining between pushes, then `flush`. Must never panic, hang, or
//! read out of bounds. The first byte picks the chunk size, so frame sync,
//! split frames and the reservoir across pushes are all exercised. The same
//! bytes go through a decoder that keeps timing too, whose every frame is a
//! whole frame's length and whose health counts every frame it gave.
#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&k, bytes)) = data.split_first() else {
        return;
    };
    let chunk = 1 + (k as usize) * 13;
    let mut dec = rusty_mp3::Mp3Decoder::new();
    for c in bytes.chunks(chunk) {
        dec.push(c);
        while let Ok(f) = dec.next_frame() {
            assert_eq!(f.samples.len() % f.channels.max(1) as usize, 0);
        }
    }
    dec.flush();
    while dec.next_frame().is_ok() {}

    let mut dec = rusty_mp3::Mp3Decoder::new().with_keep_timing(true);
    let mut frames = 0u64;
    let mut check = |f: rusty_mp3::DecodedAudio| {
        assert!(matches!(f.channels, 1 | 2));
        let per_channel = f.samples.len() / usize::from(f.channels);
        assert_eq!(per_channel * usize::from(f.channels), f.samples.len());
        assert!(matches!(per_channel, 384 | 576 | 1152), "{per_channel}");
        frames += 1;
    };
    for c in bytes.chunks(chunk) {
        dec.push(c);
        while let Ok(f) = dec.next_frame() {
            check(f);
        }
    }
    dec.flush();
    while let Ok(f) = dec.next_frame() {
        check(f);
    }
    let health = dec.health();
    assert_eq!(health.real_frames + health.concealed_frames, frames);
});
