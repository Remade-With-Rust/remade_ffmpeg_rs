//! Regression tests for crashes found by the fuzz campaign (fuzz/, H-26/H-27).
//! Each test reproduces the crasher's shape from a committed libwebp fixture
//! and requires an `Err`, never a panic.

use std::io::Cursor;
use std::path::PathBuf;

use rusty_webp::WebPDecoder;

fn fixture(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/libwebp")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// Offset of the payload of the first `fourcc` chunk at or after `from`
/// (a byte search is enough for these small libwebp files).
fn find_chunk(data: &[u8], fourcc: &[u8; 4], from: usize) -> usize {
    data[from..]
        .windows(4)
        .position(|w| w == fourcc)
        .map(|p| from + p + 8)
        .unwrap_or_else(|| panic!("no {} chunk", String::from_utf8_lossy(fourcc)))
}

/// Decodes every frame; returns whether any frame failed.
fn decode_all_frames(data: &[u8]) -> bool {
    let mut dec = WebPDecoder::new(Cursor::new(data)).expect("header still valid");
    assert!(dec.is_animated());
    let mut buf = vec![0u8; dec.output_buffer_size().unwrap()];
    let mut failed = false;
    for _ in 0..dec.num_frames() {
        failed |= dec.read_frame(&mut buf).is_err();
    }
    failed
}

/// fuzz decode_animated, 2026-12-04: an ANMF frame carrying ALPH + VP8 whose
/// VP8 frame header disagrees with the ANMF frame size panicked in the
/// chroma upsampler (`range end index 32 out of range for slice of length
/// 0` in `yuv::fill_rgb_buffer_fancy`). The VP8-only and VP8L frame paths
/// checked the decoded size against the ANMF size; the ALPH path did not.
#[test]
fn anmf_alpha_frame_with_mismatched_vp8_size_is_an_error() {
    let original = fixture("anim_gradient_lossy.webp");
    let anmf = find_chunk(&original, b"ANMF", 12);
    let alph = find_chunk(&original, b"ALPH", anmf);
    assert!(
        alph < find_chunk(&original, b"ANMF", anmf),
        "first frame has ALPH"
    );
    let vp8 = find_chunk(&original, b"VP8 ", alph);
    // VP8 keyframe header: tag(3) start code(3) width(2) height(2).
    for (w, h) in [
        (None, Some(0u16)),
        (Some(0u16), None),
        (Some(7), None),
        (None, Some(5)),
    ] {
        let mut data = original.clone();
        if let Some(w) = w {
            data[vp8 + 6..vp8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        if let Some(h) = h {
            data[vp8 + 8..vp8 + 10].copy_from_slice(&h.to_le_bytes());
        }
        assert!(
            decode_all_frames(&data),
            "w={w:?} h={h:?} must fail to decode"
        );
    }
    // The untouched file still decodes.
    assert!(!decode_all_frames(&original));
}
