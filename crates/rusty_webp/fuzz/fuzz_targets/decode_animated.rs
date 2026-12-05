//! Animated WebP on hostile bytes: every frame through `read_frame`
//! (ANMF parsing, per-frame VP8 / VP8L / ALPH+VP8 decode, dispose and alpha
//! blending onto the canvas), then `reset_animation` and the first frame again,
//! then `read_image` (which must not disturb the animation cursor). Must never
//! panic, hang, or allocate without bound. Frame count is capped so a file
//! claiming 2^24 frames cannot stall the run.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

const MAX_OUTPUT: usize = 1 << 20;
const MAX_FRAMES: u32 = 64;

fuzz_target!(|data: &[u8]| {
    let Ok(mut dec) = rusty_webp::WebPDecoder::new(Cursor::new(data)) else {
        return;
    };
    if !dec.is_animated() {
        return;
    }
    let Some(size) = dec.output_buffer_size() else {
        return;
    };
    if size > MAX_OUTPUT {
        return;
    }
    let _ = dec.loop_count();
    let _ = dec.loop_duration();
    let _ = dec.background_color_hint();
    let mut buf = vec![0u8; size];
    let mut n = 0;
    while n < MAX_FRAMES.min(dec.num_frames()) {
        if dec.read_frame(&mut buf).is_err() {
            break;
        }
        n += 1;
    }
    dec.reset_animation();
    let _ = dec.read_frame(&mut buf);
    let _ = dec.read_image(&mut buf);
    let _ = dec.set_background_color([0x11, 0x22, 0x33, 0x44]);
    let _ = dec.read_frame(&mut buf);
});
