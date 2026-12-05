//! The whole decoder on hostile bytes, as a host calls it: `WebPDecoder::new`
//! on any container (simple VP8 / VP8L, extended with ALPH, animated), then
//! `read_image` into a buffer of `output_buffer_size()`. Must never panic,
//! hang, or allocate without bound. Images over the canvas cap are skipped
//! (a host would refuse them too; the cap only bounds the fuzzer's RSS).
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

/// 512 x 512 RGBA: bounds per-input time and RSS, not what the decoder accepts.
const MAX_OUTPUT: usize = 1 << 20;

fuzz_target!(|data: &[u8]| {
    let Ok(mut dec) = rusty_webp::WebPDecoder::new(Cursor::new(data)) else {
        return;
    };
    dec.set_memory_limit(MAX_OUTPUT * 2);
    let Some(size) = dec.output_buffer_size() else {
        return;
    };
    if size > MAX_OUTPUT {
        return;
    }
    // Both upsampling paths of the lossy RGB conversion.
    if data.len() & 1 == 1 {
        dec.set_lossy_upsampling(rusty_webp::UpsamplingMethod::Simple);
    }
    let mut buf = vec![0u8; size];
    let _ = dec.read_image(&mut buf);
    // A wrong-sized buffer is an error, never a panic.
    let mut short = vec![0u8; size.saturating_sub(1)];
    assert!(dec.read_image(&mut short).is_err() || size == 0);
});
