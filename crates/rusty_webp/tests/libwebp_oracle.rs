//! Differential test against libwebp (use-protection-please H-29).
//!
//! Every `tests/fixtures/libwebp/<name>.webp` was encoded by libwebp, and
//! `<name>.rgba` is libwebp's own decode of it (fancy upsampling, RGBA, every
//! animation frame composited and concatenated); `gen.py` there regenerates
//! both. rusty_webp must reproduce libwebp byte for byte: lossy, lossless,
//! alpha, metadata containers and animations.
//!
//! `WEBP_ORACLE_DIR` points the test at a freshly generated set instead (the
//! CI conformance job regenerates the fixtures with a pinned libwebp and runs
//! against those).

use std::io::Cursor;
use std::path::PathBuf;

use rusty_webp::WebPDecoder;

fn fixture_dir() -> PathBuf {
    std::env::var_os("WEBP_ORACLE_DIR").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/libwebp"),
        PathBuf::from,
    )
}

/// rusty_webp's decode of `data` as libwebp's oracle lays it out: RGBA, every
/// frame for an animation.
fn decode_rgba(data: &[u8]) -> Vec<u8> {
    let mut dec = WebPDecoder::new(Cursor::new(data)).expect("header");
    let size = dec.output_buffer_size().expect("size");
    let mut buf = vec![0u8; size];
    let frames = if dec.is_animated() {
        dec.num_frames()
    } else {
        1
    };
    let mut out = Vec::new();
    for _ in 0..frames {
        if dec.is_animated() {
            dec.read_frame(&mut buf).expect("frame");
        } else {
            dec.read_image(&mut buf).expect("image");
        }
        if dec.has_alpha() {
            out.extend_from_slice(&buf);
        } else {
            for px in buf.chunks_exact(3) {
                out.extend_from_slice(&[px[0], px[1], px[2], 255]);
            }
        }
    }
    out
}

#[test]
fn bit_exact_against_libwebp() {
    let dir = fixture_dir();
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| {
            let p = e.ok()?.path();
            (p.extension()? == "webp").then_some(p)
        })
        .collect();
    names.sort();
    assert!(
        names.len() >= 30,
        "only {} fixtures in {}",
        names.len(),
        dir.display()
    );

    let mut failed = Vec::new();
    for webp in &names {
        let data = std::fs::read(webp).unwrap();
        let want = std::fs::read(webp.with_extension("rgba")).unwrap();
        let got = decode_rgba(&data);
        if got != want {
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            failed.push(format!(
                "{}: len {} vs {}, first diff at {:?}",
                webp.file_name().unwrap().to_string_lossy(),
                got.len(),
                want.len(),
                first
            ));
        }
    }
    assert!(
        failed.is_empty(),
        "{} of {} differ from libwebp:\n{}",
        failed.len(),
        names.len(),
        failed.join("\n")
    );
    println!(
        "{} / {} bit-exact against libwebp",
        names.len(),
        names.len()
    );
}
