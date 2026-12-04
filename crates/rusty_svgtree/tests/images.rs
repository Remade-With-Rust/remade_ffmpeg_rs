//! Embedded images under one budget (Freehold Photo's ask 3): images are
//! charged their largest frame before anything is decoded, against a
//! per-image and a whole-document limit shared with nested documents; the
//! decoder is held to the probed frame; `ImageRequest::probed`; strict mode;
//! and the per-image report.
#![cfg(feature = "raster-images")]

use std::sync::{Arc, Mutex};

use rusty_svgtree::{
    probe_image, Error, ImageFormat, ImageKind, ImageLoad, ImageLoader, ImageRequest, Node,
    Options, SkipReason, Tree,
};

// ------------------------------------------------------------ builders --

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let mut c = kind.to_vec();
    c.extend_from_slice(body);
    out.extend_from_slice(&c);
    out.extend_from_slice(&crc32(&c).to_be_bytes());
}

/// An RGBA PNG; with `rows` the pixel rows (stored, uncompressed), else a
/// header and a token `IDAT` only (enough to probe, not to decode).
fn png(w: u32, h: u32, rows: Option<&[u8]>) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    let idat = match rows {
        Some(raw) => {
            // zlib, one stored block, Adler-32.
            let mut z = vec![0x78, 0x01, 1];
            z.extend_from_slice(&(raw.len() as u16).to_le_bytes());
            z.extend_from_slice(&(!(raw.len() as u16)).to_le_bytes());
            z.extend_from_slice(raw);
            let (mut a, mut b) = (1u32, 0u32);
            for &x in raw {
                a = (a + u32::from(x)) % 65521;
                b = (b + a) % 65521;
            }
            z.extend_from_slice(&((b << 16) | a).to_be_bytes());
            z
        }
        None => vec![0x78, 0x01],
    };
    chunk(&mut out, b"IDAT", &idat);
    chunk(&mut out, b"IEND", &[]);
    out
}

/// A 2x2 opaque red PNG that decodes.
fn good_png() -> Vec<u8> {
    let mut raw = Vec::new();
    for _ in 0..2 {
        raw.push(0);
        raw.extend_from_slice(&[255, 0, 0, 255, 255, 0, 0, 255]);
    }
    png(2, 2, Some(&raw))
}

/// The same with its pixel data damaged (the headers still read).
fn broken_png() -> Vec<u8> {
    let mut p = good_png();
    let at = p.windows(4).position(|w| w == b"IDAT").unwrap() + 6;
    for b in &mut p[at..at + 8] {
        *b ^= 0x5a;
    }
    p
}

/// A GIF whose logical screen is `screen` and whose first frame is `frame`.
fn gif(screen: (u16, u16), frame: (u16, u16)) -> Vec<u8> {
    let mut g = b"GIF89a".to_vec();
    g.extend_from_slice(&screen.0.to_le_bytes());
    g.extend_from_slice(&screen.1.to_le_bytes());
    g.extend_from_slice(&[0x80, 0, 0]); // a 2-colour global table
    g.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
    // A comment extension before the frame.
    g.extend_from_slice(&[0x21, 0xfe, 3, b'h', b'i', b'!', 0]);
    g.push(0x2c);
    g.extend_from_slice(&[0, 0, 0, 0]);
    g.extend_from_slice(&frame.0.to_le_bytes());
    g.extend_from_slice(&frame.1.to_le_bytes());
    g.push(0);
    // LZW: minimum code size 2, clear, one pixel, end.
    g.extend_from_slice(&[2, 2, 0x4c, 0x01, 0, 0x3b]);
    g
}

fn riff_chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(kind);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
}

fn le24(v: u32) -> [u8; 3] {
    [v as u8, (v >> 8) as u8, (v >> 16) as u8]
}

fn riff(chunks: Vec<u8>) -> Vec<u8> {
    let mut w = b"RIFF".to_vec();
    w.extend_from_slice(&((chunks.len() + 4) as u32).to_le_bytes());
    w.extend_from_slice(b"WEBP");
    w.extend_from_slice(&chunks);
    w
}

/// An animated WebP: a `canvas` VP8X and one `ANMF` frame of `frame`.
fn webp_anmf(canvas: (u32, u32), frame: (u32, u32)) -> Vec<u8> {
    let mut c = Vec::new();
    let mut vp8x = vec![0x02, 0, 0, 0]; // animation
    vp8x.extend_from_slice(&le24(canvas.0 - 1));
    vp8x.extend_from_slice(&le24(canvas.1 - 1));
    riff_chunk(&mut c, b"VP8X", &vp8x);
    riff_chunk(&mut c, b"ANIM", &[0, 0, 0, 0, 0, 0]);
    let mut anmf = Vec::new();
    anmf.extend_from_slice(&le24(0));
    anmf.extend_from_slice(&le24(0));
    anmf.extend_from_slice(&le24(frame.0 - 1));
    anmf.extend_from_slice(&le24(frame.1 - 1));
    anmf.extend_from_slice(&le24(100));
    anmf.push(0);
    riff_chunk(&mut anmf, b"VP8L", &vp8l_header(frame));
    riff_chunk(&mut c, b"ANMF", &anmf);
    riff(c)
}

fn vp8l_header(size: (u32, u32)) -> Vec<u8> {
    let bits = (size.0 - 1) | (size.1 - 1) << 14;
    let mut h = vec![0x2f];
    h.extend_from_slice(&bits.to_le_bytes());
    h
}

/// A still WebP: a `canvas` VP8X, and a VP8 key frame whose header says
/// `frame` (its data cut short).
fn webp_vp8_in_vp8x(canvas: (u32, u32), frame: (u16, u16)) -> Vec<u8> {
    let mut c = Vec::new();
    let mut vp8x = vec![0, 0, 0, 0];
    vp8x.extend_from_slice(&le24(canvas.0 - 1));
    vp8x.extend_from_slice(&le24(canvas.1 - 1));
    riff_chunk(&mut c, b"VP8X", &vp8x);
    let mut vp8 = vec![0x50, 0x02, 0x00, 0x9d, 0x01, 0x2a];
    vp8.extend_from_slice(&frame.0.to_le_bytes());
    vp8.extend_from_slice(&frame.1.to_le_bytes());
    vp8.extend_from_slice(&[0u8; 64]);
    riff_chunk(&mut c, b"VP8 ", &vp8);
    riff(c)
}

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for ch in data.chunks(3) {
        let b = [ch[0], *ch.get(1).unwrap_or(&0), *ch.get(2).unwrap_or(&0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if ch.len() > 1 {
            T[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if ch.len() > 2 {
            T[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn data_uri(mime: &str, data: &[u8]) -> String {
    format!("data:{mime};base64,{}", b64(data))
}

fn data_svg(svg: &str) -> String {
    let mut out = String::from("data:image/svg+xml,");
    for c in svg.bytes() {
        match c {
            b'%' | b'"' | b'<' | b'&' | b'#' => out.push_str(&format!("%{c:02x}")),
            _ => out.push(c as char),
        }
    }
    out
}

const H: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">"#;

fn doc(body: &str) -> String {
    format!("{H}{body}</svg>")
}

fn image(href: &str) -> String {
    format!(r#"<image width="10" height="10" href="{href}"/>"#)
}

fn images_in(tree: &Tree) -> usize {
    let mut n = 0;
    let mut stack = vec![tree.root()];
    while let Some(g) = stack.pop() {
        for c in g.children() {
            match c {
                Node::Group(g) => stack.push(g),
                Node::Image(_) => n += 1,
                _ => {}
            }
        }
    }
    n
}

// --------------------------------------------------------------- probe --

#[test]
fn probe_reads_sizes_and_largest_frames() {
    let i = probe_image(&png(4000, 3000, None)).unwrap();
    assert_eq!(
        (i.format, i.width, i.height, i.largest_frame),
        (ImageFormat::Png, 4000, 3000, (4000, 3000))
    );
    let i = probe_image(&gif((10, 10), (3000, 2000))).unwrap();
    assert_eq!(
        (i.format, i.width, i.height, i.largest_frame),
        (ImageFormat::Gif, 10, 10, (3000, 2000))
    );
    let i = probe_image(&webp_anmf((16, 16), (5000, 4000))).unwrap();
    assert_eq!(
        (i.format, i.width, i.height, i.largest_frame),
        (ImageFormat::WebP, 16, 16, (5000, 4000))
    );
    let i = probe_image(&webp_vp8_in_vp8x((16, 16), (9000, 100))).unwrap();
    assert_eq!(i.largest_frame, (9000, 100));
    assert_eq!(i.largest_frame_pixels(), 900_000);
    // Lossless, no VP8X: the bitstream is the canvas.
    let mut c = Vec::new();
    riff_chunk(&mut c, b"VP8L", &vp8l_header((300, 200)));
    let i = probe_image(&riff(c)).unwrap();
    assert_eq!((i.width, i.height, i.largest_frame), (300, 200, (300, 200)));
    // A JPEG's start of frame, after other segments.
    let jpeg = [
        0xff, 0xd8, 0xff, 0xe0, 0, 4, 1, 2, 0xff, 0xc2, 0, 11, 8, 0x01, 0x2c, 0x02, 0x58, 1, 1,
        0x11, 0,
    ];
    let i = probe_image(&jpeg).unwrap();
    assert_eq!((i.format, i.width, i.height), (ImageFormat::Jpeg, 600, 300));
    for bad in [
        &b"GIF89a"[..],
        b"\x89PNG\r\n\x1a\n",
        b"RIFF\x04\0\0\0WEBP",
        b"\xff\xd8\xff",
        b"<svg/>",
        b"",
    ] {
        assert_eq!(probe_image(bad), None, "{bad:?}");
    }
}

// ------------------------------------------------- charged before decode --

/// Photo's "a GIF whose first frame exceeds its screen is charged the
/// frame".
#[test]
fn gif_first_frame_larger_than_its_screen_is_charged_the_frame() {
    let opt = Options {
        max_image_pixels: 1_000_000,
        ..Options::default()
    };
    let svg = doc(&image(&data_uri("image/gif", &gif((10, 10), (3000, 2000)))));
    let tree = Tree::from_str(&svg, &opt).unwrap();
    assert_eq!(images_in(&tree), 0);
    let r = tree.image_report();
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].reason, SkipReason::OverBudget);
    assert_eq!(r[0].depth, 0);
    assert!(r[0].href.starts_with("data:image/gif;base64,"));
    // A long reference is cut short in the report.
    let long = data_uri("image/png", &png(2000, 2000, Some(&[0; 300])));
    let tree = Tree::from_str(&doc(&image(&long)), &opt).unwrap();
    let href = &tree.image_report()[0].href;
    assert!(
        href.ends_with("...") && href.chars().count() == 96,
        "{href}"
    );
    // A frame within its screen is loaded.
    let svg = doc(&image(&data_uri("image/gif", &gif((10, 10), (1, 1)))));
    assert_eq!(images_in(&Tree::from_str(&svg, &opt).unwrap()), 1);
}

/// Photo's "a WebP ANMF frame larger than VP8X".
#[test]
fn webp_frame_larger_than_its_canvas_is_charged_the_frame() {
    let opt = Options {
        max_image_pixels: 1_000_000,
        ..Options::default()
    };
    for webp in [
        webp_anmf((16, 16), (5000, 4000)),
        webp_vp8_in_vp8x((16, 16), (9000, 9000)),
    ] {
        let tree = Tree::from_str(&doc(&image(&data_uri("image/webp", &webp))), &opt).unwrap();
        assert_eq!(images_in(&tree), 0);
        assert_eq!(tree.image_report()[0].reason, SkipReason::OverBudget);
    }
}

/// `Image::decode` probes first and holds the decoder to the probed frame:
/// a GIF whose first frame (300 x 200) is past the limit is refused though
/// its screen (10 x 10) is within it; a 1 x 1 frame decodes at its own size.
#[test]
fn decode_is_held_to_the_probed_frame() {
    let find = |svg: &str| {
        let tree = Tree::from_str(svg, &Options::default()).unwrap();
        let mut stack = vec![tree.root().clone()];
        while let Some(g) = stack.pop() {
            for c in g.children() {
                match c {
                    Node::Group(g) => stack.push((**g).clone()),
                    Node::Image(i) => return (**i).clone(),
                    _ => {}
                }
            }
        }
        unreachable!("no image")
    };
    let img = find(&doc(&image(&data_uri(
        "image/gif",
        &gif((10, 10), (300, 200)),
    ))));
    assert!(matches!(img.kind(), ImageKind::Gif(_)));
    assert!(img.decode(1000).is_none());
    let img = find(&doc(&image(&data_uri("image/gif", &gif((10, 10), (1, 1))))));
    let p = img.decode(1).expect("decodes");
    assert_eq!((p.width(), p.height()), (1, 1));
    let img = find(&doc(&image(&data_uri("image/png", &good_png()))));
    assert!(img.decode(3).is_none());
    assert!(img.decode(4).is_some());
}

/// Photo's "24 MP across nested SVG images": one budget for the document
/// and every document in it, charged in document order.
#[test]
fn one_pixel_budget_across_nested_documents() {
    let opt = Options {
        max_total_image_pixels: 24_000_000,
        ..Options::default()
    };
    let big = data_uri("image/png", &png(4000, 4000, None)); // 16 MP
    let inner = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">{}</svg>"#,
        image(&big.replace("base64,", "base64, "))
    );
    let svg = doc(&format!("{}{}", image(&big), image(&data_svg(&inner))));
    let tree = Tree::from_str(&svg, &opt).unwrap();
    let r = tree.image_report();
    assert_eq!(r.len(), 1, "{r:?}");
    assert_eq!((r[0].reason, r[0].depth), (SkipReason::OverBudget, 1));
    // The other way round: what the nested document used is gone for the
    // document around it.
    let svg2 = doc(&format!("{}{}", image(&data_svg(&inner)), image(&big)));
    let r2 = Tree::from_str(&svg2, &opt).unwrap().image_report().to_vec();
    assert_eq!(r2.len(), 1, "{r2:?}");
    assert_eq!((r2[0].reason, r2[0].depth), (SkipReason::OverBudget, 0));
    // With room for both, both load.
    let opt = Options {
        max_total_image_pixels: 32_000_000,
        ..Options::default()
    };
    assert!(Tree::from_str(&svg, &opt)
        .unwrap()
        .image_report()
        .is_empty());
}

/// Photo's "svgz in a data URL is capped": an embedded compressed document
/// is inflated by the crate's own capped inflater.
#[cfg(feature = "svgz")]
#[test]
fn svgz_in_a_data_uri_is_capped() {
    // A gzip member of 2 MiB of spaces in one stored-free deflate: build it
    // as a stream of stored blocks (no compressor needed).
    let body = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9">{}</svg>"#,
        " ".repeat(2 << 20)
    );
    let raw = body.as_bytes();
    let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255];
    let mut chunks = raw.chunks(65535).peekable();
    while let Some(c) = chunks.next() {
        gz.push(u8::from(chunks.peek().is_none()));
        gz.extend_from_slice(&(c.len() as u16).to_le_bytes());
        gz.extend_from_slice(&(!(c.len() as u16)).to_le_bytes());
        gz.extend_from_slice(c);
    }
    gz.extend_from_slice(&crc32(raw).to_le_bytes());
    gz.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    let svg = doc(&image(&data_uri("image/svg+xml", &gz)));
    let opt = Options {
        max_svgz_bytes: 1 << 20,
        ..Options::default()
    };
    let tree = Tree::from_str(&svg, &opt).unwrap();
    assert_eq!(tree.image_report()[0].reason, SkipReason::DecodeFailed);
    let opt = Options {
        max_svgz_bytes: 4 << 20,
        ..Options::default()
    };
    assert!(Tree::from_str(&svg, &opt)
        .unwrap()
        .image_report()
        .is_empty());
}

// -------------------------------------------------------------- strict --

/// Photo's "strict preview fails on a broken PNG": its headers read, its
/// pixels do not.
#[test]
fn strict_fails_on_a_broken_png() {
    let svg = doc(&image(&data_uri("image/png", &broken_png())));
    let strict = Options {
        strict_images: true,
        ..Options::default()
    };
    assert_eq!(
        Tree::from_str(&svg, &strict).err(),
        Some(Error::ImageFailed(SkipReason::DecodeFailed))
    );
    // Not strict: it is in the tree (decoded, and dropped, at render time).
    let tree = Tree::from_str(&svg, &Options::default()).unwrap();
    assert_eq!(images_in(&tree), 1);
    // A good one passes strict mode.
    let svg = doc(&image(&data_uri("image/png", &good_png())));
    assert_eq!(images_in(&Tree::from_str(&svg, &strict).unwrap()), 1);
}

#[test]
fn strict_fails_on_any_reason_but_a_refusal() {
    let strict = Options {
        strict_images: true,
        max_image_pixels: 1_000_000,
        ..Options::default()
    };
    let cases = [
        (
            data_uri("image/png", &png(2000, 2000, None)),
            SkipReason::OverBudget,
        ),
        (
            data_uri("image/bmp", b"BM...."),
            SkipReason::UnsupportedFormat,
        ),
        (data_uri("image/gif", b"GIF89a"), SkipReason::DecodeFailed),
        (data_svg("<svg"), SkipReason::DecodeFailed),
    ];
    for (href, reason) in &cases {
        let svg = doc(&image(href));
        assert_eq!(
            Tree::from_str(&svg, &strict).err(),
            Some(Error::ImageFailed(*reason)),
            "{href}"
        );
        // Not strict: reported.
        let tree = Tree::from_str(
            &svg,
            &Options {
                strict_images: false,
                ..strict.clone()
            },
        )
        .unwrap();
        assert_eq!(tree.image_report()[0].reason, *reason, "{href}");
    }
    // In a nested document too.
    let inner = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">{}</svg>"#,
        image(&data_uri("image/png", &broken_png()))
    );
    let svg = doc(&image(&data_svg(&inner)));
    assert_eq!(
        Tree::from_str(&svg, &strict).err(),
        Some(Error::ImageFailed(SkipReason::DecodeFailed))
    );
    // A link without a loader is not loaded by design: reported, not fatal.
    let tree = Tree::from_str(&doc(&image("photo.png")), &strict).unwrap();
    assert_eq!(tree.image_report()[0].reason, SkipReason::Refused);
    assert_eq!(tree.image_report()[0].href, "photo.png");
}

/// Photo's "a file path href never reads the disk": without a loader, a
/// path or URL is never opened, even when the file exists.
#[test]
fn a_file_path_never_reads_the_disk() {
    let dir = std::env::temp_dir().join(format!("rusty_svgtree-img-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("p.png");
    std::fs::write(&file, good_png()).unwrap();
    let path = file.to_string_lossy().replace('\\', "/");
    for href in [path.clone(), format!("file:///{path}")] {
        let tree = Tree::from_str(&doc(&image(&href)), &Options::default()).unwrap();
        assert_eq!(images_in(&tree), 0);
        assert_eq!(tree.image_report()[0].reason, SkipReason::Refused);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------- loader --

/// `ImageRequest::probed` is the crate's own probe of a `data:` payload: a
/// loader charges exactly what the decoder will take.
#[test]
fn loader_sees_the_probe() {
    #[derive(Debug, Default)]
    struct Seen(Mutex<Vec<Option<rusty_svgtree::ImageInfo>>>);
    impl ImageLoader for Seen {
        fn load(&self, r: &ImageRequest) -> ImageLoad {
            self.0.lock().unwrap().push(r.probed);
            ImageLoad::Default
        }
    }
    let seen = Arc::new(Seen::default());
    let opt = Options {
        image_loader: Some(seen.clone()),
        ..Options::default()
    };
    let g = gif((10, 10), (300, 200));
    let svg = doc(&format!(
        "{}{}{}",
        image(&data_uri("image/gif", &g)),
        image("x.png"),
        image(&data_svg(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>"#
        ))
    ));
    let _ = Tree::from_str(&svg, &opt).unwrap();
    let seen = seen.0.lock().unwrap();
    assert_eq!(seen.len(), 3);
    assert_eq!(seen[0], probe_image(&g));
    assert_eq!(seen[0].unwrap().largest_frame, (300, 200));
    assert_eq!(seen[1], None);
    assert_eq!(seen[2], None);
}

/// The report's depth and the nesting limit.
#[test]
fn too_deep_documents_are_reported() {
    let mut svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"><rect width="9" height="9"/></svg>"#.to_string();
    for _ in 0..10 {
        svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9">{}</svg>"#,
            image(&data_svg(&svg))
        );
    }
    let tree = Tree::from_str(&svg, &Options::default()).unwrap();
    let r = tree.image_report();
    assert_eq!(r.len(), 1, "{r:?}");
    assert_eq!((r[0].reason, r[0].depth), (SkipReason::TooDeep, 8));
}
