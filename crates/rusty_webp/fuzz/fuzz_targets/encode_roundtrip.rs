//! The lossless encoder on hostile pixels, checked by the decoder: any image
//! the encoder accepts must decode back to exactly the input (VP8L is
//! lossless; the encoder keeps invisible RGB under alpha 0). The first bytes
//! choose width, height, colour type and the encoder parameters, the rest are
//! the pixels. Must never panic, and never produce a stream that fails to
//! decode or decodes differently.
#![no_main]
use libfuzzer_sys::fuzz_target;
use rusty_webp::{ColorType, EncoderParams, WebPDecoder, WebPEncoder};
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let width = 1 + u32::from(data[0] & 0x3f);
    let height = 1 + u32::from(data[1] & 0x3f);
    let color = match data[2] & 3 {
        0 => ColorType::L8,
        1 => ColorType::La8,
        2 => ColorType::Rgb8,
        _ => ColorType::Rgba8,
    };
    let mut params = EncoderParams::default();
    params.use_predictor_transform = data[3] & 1 == 0;
    params.use_backrefs = data[3] & 2 == 0;
    let bpp = match color {
        ColorType::L8 => 1,
        ColorType::La8 => 2,
        ColorType::Rgb8 => 3,
        ColorType::Rgba8 => 4,
    };
    let need = (width * height) as usize * bpp;
    // Pixels: the remaining bytes, cycled (so short inputs still make images).
    let body = &data[4..];
    if body.is_empty() {
        return;
    }
    let pixels: Vec<u8> = body.iter().copied().cycle().take(need).collect();

    let mut out = Vec::new();
    let mut enc = WebPEncoder::new(&mut out);
    enc.set_params(params);
    enc.encode(&pixels, width, height, color)
        .expect("valid dimensions and a matching buffer must encode");

    let mut dec = WebPDecoder::new(Cursor::new(&out[..])).expect("our own stream must parse");
    assert_eq!(dec.dimensions(), (width, height));
    let mut buf = vec![0u8; dec.output_buffer_size().unwrap()];
    dec.read_image(&mut buf)
        .expect("our own stream must decode");

    // Expand the input to what the decoder reports (RGB or RGBA).
    let has_alpha = dec.has_alpha();
    let mut want = Vec::with_capacity(buf.len());
    for px in pixels.chunks_exact(bpp) {
        let (r, g, b, a) = match bpp {
            1 => (px[0], px[0], px[0], 255),
            2 => (px[0], px[0], px[0], px[1]),
            3 => (px[0], px[1], px[2], 255),
            _ => (px[0], px[1], px[2], px[3]),
        };
        want.extend_from_slice(&[r, g, b]);
        if has_alpha {
            want.push(a);
        }
    }
    assert!(buf == want, "lossless round trip changed the pixels");
});
