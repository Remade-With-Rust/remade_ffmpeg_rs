//! The VP8L (lossless) decoder on a hostile bitstream. The fuzz input is the
//! VP8L chunk payload (signature byte, 14-bit dimensions, transforms, colour
//! cache, meta-Huffman codes, LZ77 stream); the target wraps it in a minimal
//! RIFF/WEBP container so the mutator works on the bitstream, not the framing.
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
    let file = wrap(b"VP8L", data);
    let Ok(mut dec) = rusty_webp::WebPDecoder::new(Cursor::new(&file[..])) else {
        return;
    };
    let Some(size) = dec.output_buffer_size() else {
        return;
    };
    if size > MAX_OUTPUT {
        return;
    }
    assert!(!dec.is_lossy());
    let mut buf = vec![0u8; size];
    let _ = dec.read_image(&mut buf);
});
