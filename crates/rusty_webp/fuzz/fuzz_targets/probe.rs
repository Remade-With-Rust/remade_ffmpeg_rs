//! Probing only, as a demuxer or thumbnailer does before deciding to decode:
//! `WebPDecoder::new` (RIFF walk, VP8X flags, chunk table), the header
//! accessors, and the three metadata readers (ICCP, EXIF, XMP), each read
//! twice. Never decodes pixels. Must never panic or allocate without bound.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    let Ok(mut dec) = rusty_webp::WebPDecoder::new(Cursor::new(data)) else {
        return;
    };
    dec.set_memory_limit(1 << 20);
    let (w, h) = dec.dimensions();
    assert!(w <= 1 << 24 && h <= 1 << 24);
    let _ = dec.has_alpha();
    let _ = dec.is_lossy();
    let _ = dec.output_buffer_size();
    if dec.is_animated() {
        let _ = dec.num_frames();
        let _ = dec.loop_count();
        let _ = dec.loop_duration();
        let _ = dec.background_color_hint();
    }
    for _ in 0..2 {
        let _ = dec.icc_profile();
        let _ = dec.exif_metadata();
        let _ = dec.xmp_metadata();
    }
});
