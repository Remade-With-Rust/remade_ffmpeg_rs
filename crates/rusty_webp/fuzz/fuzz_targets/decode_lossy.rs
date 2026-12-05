//! The VP8 (lossy) decoder on a hostile bitstream. The fuzz input is the VP8
//! chunk payload; the target wraps it in a minimal RIFF/WEBP container so the
//! mutator spends its budget on the frame header, partitions, token tree and
//! reconstruction instead of on the RIFF framing. Exercises all three ways in:
//! `read_yuv420` (raw planes), `read_image` (RGB with upsampling), and the
//! public `vp8::Vp8Decoder::decode_frame` directly.
#![no_main]
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

const MAX_OUTPUT: usize = 1 << 20;

fn wrap(fourcc: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let padded = payload.len() + (payload.len() & 1);
    let mut out = Vec::with_capacity(20 + padded);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + padded) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBP");
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() & 1 == 1 {
        out.push(0);
    }
    out
}

fuzz_target!(|data: &[u8]| {
    // The raw frame decoder first: it has no container to reject the input.
    // Keyframe header: 3-byte tag, 3-byte start code, then 14-bit width and
    // height; skip frames over the cap, as the container path does.
    if data.len() >= 10 {
        let w = usize::from(u16::from_le_bytes([data[6], data[7]]) & 0x3fff);
        let h = usize::from(u16::from_le_bytes([data[8], data[9]]) & 0x3fff);
        if w * h * 4 <= MAX_OUTPUT {
            let _ = rusty_webp::vp8::Vp8Decoder::decode_frame(Cursor::new(data));
        }
    }

    let file = wrap(b"VP8 ", data);
    let Ok(mut dec) = rusty_webp::WebPDecoder::new(Cursor::new(&file[..])) else {
        return;
    };
    let Some(size) = dec.output_buffer_size() else {
        return;
    };
    if size > MAX_OUTPUT {
        return;
    }
    if let Ok(Some(f)) = dec.read_yuv420() {
        assert!(f.y.len() >= f.y_stride * (f.height as usize));
        assert_eq!(f.uv_stride, f.y_stride / 2);
    }
    let mut buf = vec![0u8; size];
    let _ = dec.read_image(&mut buf);
});
