//! Embedded images: `data:` URI parsing, the application's image loader,
//! format sniffing, header-only size probing at parse time, and bounded
//! decoding at render time.

use std::sync::Arc;

use rusty_raster::{IntSize, Pixmap, Size};

use crate::tree::ImageKind;
use crate::Options;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Format {
    Png,
    Jpeg,
    Gif,
    WebP,
}

fn sniff(data: &[u8]) -> Option<Format> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Format::Png)
    } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
        Some(Format::Jpeg)
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        Some(Format::Gif)
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        Some(Format::WebP)
    } else {
        None
    }
}

/// Standard and URL-safe base64, whitespace ignored, padding optional.
/// Stops at the first invalid byte.
// Out of line: the loops keep one layout whatever the caller looks like.
#[inline(never)]
pub(crate) fn base64_decode(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut rest = text;
    loop {
        if bits == 0 {
            // On a group boundary: whole groups of four digits, three
            // bytes each, for as long as they come.
            while let [a, b, c, d, tail @ ..] = rest {
                let (a, b, c, d) = (
                    B64[usize::from(*a)],
                    B64[usize::from(*b)],
                    B64[usize::from(*c)],
                    B64[usize::from(*d)],
                );
                if (a | b | c | d) >= B64_SKIP {
                    break;
                }
                let n = u32::from(a) << 18 | u32::from(b) << 12 | u32::from(c) << 6 | u32::from(d);
                out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]);
                rest = tail;
            }
        }
        // One character: a digit off a group boundary, white space, or the
        // end of the data.
        let [c, tail @ ..] = rest else {
            break;
        };
        rest = tail;
        let v = B64[usize::from(*c)];
        if v >= B64_SKIP {
            if v == B64_SKIP {
                continue;
            }
            break;
        }
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out
}

/// `B64` entry for white space (skipped).
const B64_SKIP: u8 = 0x40;
/// `B64` entry for `=` and anything else that ends the data.
const B64_END: u8 = 0x80;

/// Base64 digit values by byte (standard and URL-safe alphabets).
const B64: [u8; 256] = {
    let mut t = [B64_END; 256];
    let mut i = 0;
    while i < 26 {
        t[b'A' as usize + i] = i as u8;
        t[b'a' as usize + i] = i as u8 + 26;
        i += 1;
    }
    let mut i = 0;
    while i < 10 {
        t[b'0' as usize + i] = i as u8 + 52;
        i += 1;
    }
    t[b'+' as usize] = 62;
    t[b'-' as usize] = 62;
    t[b'/' as usize] = 63;
    t[b'_' as usize] = 63;
    t[b' ' as usize] = B64_SKIP;
    t[b'\t' as usize] = B64_SKIP;
    t[b'\r' as usize] = B64_SKIP;
    t[b'\n' as usize] = B64_SKIP;
    t[0x0c] = B64_SKIP;
    t
};

/// Percent-decoding for non-base64 data URIs.
fn percent_decode(text: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    let mut i = 0;
    while i < text.len() {
        if text[i] == b'%' {
            let h = |c: u8| (c as char).to_digit(16);
            if let (Some(a), Some(b)) = (
                text.get(i + 1).and_then(|&c| h(c)),
                text.get(i + 2).and_then(|&c| h(c)),
            ) {
                out.push((a * 16 + b) as u8);
                i += 3;
                continue;
            }
        }
        out.push(text[i]);
        i += 1;
    }
    out
}

/// Documents nested in documents (`data:` SVG images) this deep are not
/// loaded.
const MAX_NESTING: u32 = 8;

/// The limits a document shares with the ones it embeds.
#[derive(Clone, Copy)]
pub(crate) struct Nested {
    pub depth: u32,
    /// The element depth the documents around this one have used where it
    /// is drawn: its own depth counts on top of it against
    /// [`Options::max_depth`], since the renderer recurses through both.
    pub outer_depth: u32,
    /// Elements all of them together may still have.
    pub nodes_left: usize,
    /// An image loader answered [`ImageLoad::Fail`]: the parse fails.
    pub failed: bool,
    /// Decoded pixels all of them together may still load
    /// ([`Options::max_total_image_pixels`]).
    pub pixels_left: u64,
    /// Under [`Options::strict_images`], why an image was not loaded: the
    /// parse fails.
    pub strict_failure: Option<SkipReason>,
}

/// Why an image was left out (see [`Tree::image_report`](crate::Tree::image_report)).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum SkipReason {
    /// Not loaded by choice: the [`ImageLoader`] answered [`ImageLoad::Skip`],
    /// or the reference is not a `data:` URI and there is no loader.
    Refused,
    /// Not a PNG, JPEG, GIF, WebP or SVG (or a MIME type the crate does not
    /// load).
    UnsupportedFormat,
    /// Broken: headers that do not read, a document that does not parse,
    /// or (under [`Options::strict_images`], where every image is decoded
    /// while parsing) data that does not decode.
    DecodeFailed,
    /// Past [`Options::max_image_pixels`] or
    /// [`Options::max_total_image_pixels`] (charged its largest frame before
    /// anything is decoded), or the element limit shared with the documents
    /// around it.
    OverBudget,
    /// A document nested too deep: more than 8 documents in documents, or
    /// past [`Options::max_depth`] counted with the documents around it.
    TooDeep,
}

/// An image reference that was left out of a tree.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct SkippedImage {
    /// The reference, trimmed: at most 96 characters (a `data:` URI is cut
    /// short, with `...` at the end).
    pub href: String,
    /// Why.
    pub reason: SkipReason,
    /// How deep the document it is in is in documents embedded as images:
    /// 0 for the one parsed, 1 for an SVG image in it, and so on.
    pub depth: u32,
}

impl SkippedImage {
    pub(crate) fn new(href: &str, reason: SkipReason, depth: u32) -> Self {
        let href = href.trim();
        let href = if href.chars().count() > 96 {
            let mut h: String = href.chars().take(93).collect();
            h.push_str("...");
            h
        } else {
            href.to_string()
        };
        SkippedImage {
            href,
            reason,
            depth,
        }
    }
}

/// Where an image reference points.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum ImageSource<'a> {
    /// A `data:` URI, decoded (base64 or percent-encoding undone).
    Data {
        /// The MIME type, lowercase, without parameters; empty if none.
        mime: &'a str,
        /// The payload.
        data: &'a [u8],
    },
    /// Anything else: a relative or absolute path or URL, as written
    /// (trimmed). Resolving it is the loader's business.
    Url(&'a str),
}

/// An `<image>` or `feImage` reference, asked of an [`ImageLoader`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ImageRequest<'a> {
    /// What the reference points at.
    pub source: ImageSource<'a>,
    /// How deep the document is in documents embedded as images: 0 for the
    /// one being parsed, 1 for an SVG image in it, and so on (at most 8).
    pub depth: u32,
    /// For a `data:` URI of a raster image, what decoding it will allocate:
    /// the crate's own [`probe_image`] of the payload, so a loader can charge
    /// its own budget exactly what the decoder takes (the largest frame).
    /// `None` for other references and for SVG documents.
    pub probed: Option<ImageInfo>,
}

/// What to do with an image reference (see [`ImageLoader`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ImageLoad {
    /// As without a loader: a `data:` URI is loaded, anything else skipped.
    Default,
    /// Leave the image out (it counts in [`Skipped::images`](crate::Skipped)).
    Skip,
    /// Fail the whole parse with [`Error::ImageRefused`](crate::Error), as a
    /// strict caller does when an image cannot be read.
    Fail,
    /// These bytes: PNG, JPEG, GIF or WebP (recognised by content), or else an
    /// SVG document (svgz too), parsed as a nested document with the same
    /// options, sharing the element limit of the documents around it and
    /// asking the loader for its own images one level deeper.
    Data(Arc<Vec<u8>>),
}

/// Loads the images a document refers to: files, URLs, and `data:` URIs
/// under the application's own rules and budgets (see
/// [`Options::image_loader`]).
///
/// Called once per distinct `href` text of a document (copies made by `use`
/// share their original's), before anything is decoded. What it returns is
/// held to [`Options::max_image_pixels`] and the nesting limits as a `data:`
/// URI is.
pub trait ImageLoader: std::fmt::Debug + Send + Sync {
    /// What to do with a reference.
    fn load(&self, request: &ImageRequest) -> ImageLoad;
}

/// A `data:` URI's MIME type and payload; `None` if `href` is not one.
fn parse_data_uri(href: &str) -> Option<(String, Vec<u8>)> {
    if !crate::values::starts_with_ci(href, "data:") {
        return None;
    }
    let rest = &href[5..];
    let comma = rest.find(',')?;
    let (meta, payload) = (&rest[..comma], &rest[comma + 1..]);
    let is_b64 = meta
        .split(';')
        .any(|p| p.trim().eq_ignore_ascii_case("base64"));
    let mime = meta
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let data = if is_b64 {
        base64_decode(payload.as_bytes())
    } else {
        percent_decode(payload.as_bytes())
    };
    Some((mime, data))
}

/// A loaded image, or why it was left out.
pub(crate) type Loaded = Result<(ImageKind, Size), SkipReason>;

/// Resolves an `<image>` `href`, through the application's loader if there
/// is one; without one only `data:` URIs are loaded (no file or network
/// access). The format is recognised by MIME type or by content. Returns the
/// data and its intrinsic size, read from the header only.
pub(crate) fn load_href(href: &str, opt: &Options, nested: &mut Nested) -> Loaded {
    let href = href.trim();
    let data_uri = parse_data_uri(href);
    if let Some(loader) = &opt.image_loader {
        let (source, probed) = match &data_uri {
            Some((mime, data)) => (ImageSource::Data { mime, data }, probe_image(data)),
            None => (ImageSource::Url(href), None),
        };
        let request = ImageRequest {
            source,
            depth: nested.depth,
            probed,
        };
        match loader.load(&request) {
            ImageLoad::Default => {}
            ImageLoad::Skip => return Err(SkipReason::Refused),
            ImageLoad::Fail => {
                nested.failed = true;
                return Err(SkipReason::Refused);
            }
            ImageLoad::Data(data) => return load_bytes(data, opt, nested),
        }
    }
    let (mime, data) = data_uri.ok_or(SkipReason::Refused)?;
    let format = match mime.as_str() {
        "image/png" => Format::Png,
        "image/jpeg" | "image/jpg" => Format::Jpeg,
        "image/gif" => Format::Gif,
        "image/webp" => Format::WebP,
        "image/svg+xml" => return load_svg(&data, opt, nested),
        "application/octet-stream" => sniff(&data).ok_or(SkipReason::UnsupportedFormat)?,
        "" | "text/plain" => match sniff(&data) {
            Some(f) => f,
            None => return load_svg(&data, opt, nested),
        },
        _ => return Err(SkipReason::UnsupportedFormat),
    };
    raster(format, Arc::new(data), opt, nested)
}

/// Bytes from a loader: a raster image by content, else an SVG document.
fn load_bytes(data: Arc<Vec<u8>>, opt: &Options, nested: &mut Nested) -> Loaded {
    match sniff(&data) {
        Some(format) => raster(format, data, opt, nested),
        None => load_svg(&data, opt, nested),
    }
}

/// A raster image, its size read from its header, charged its largest frame
/// against the pixel limits before anything is decoded.
fn raster(format: Format, data: Arc<Vec<u8>>, opt: &Options, nested: &mut Nested) -> Loaded {
    if !cfg!(feature = "raster-images") {
        return Err(SkipReason::UnsupportedFormat);
    }
    let info = probe_image(&data).ok_or(SkipReason::DecodeFailed)?;
    let pixels = info.largest_frame_pixels();
    if pixels > opt.max_image_pixels || pixels > nested.pixels_left {
        return Err(SkipReason::OverBudget);
    }
    // The decoder's own reading of the headers (the intrinsic size).
    let (w, h) = probe_size(format, &data).ok_or(SkipReason::DecodeFailed)?;
    if u64::from(w) * u64::from(h) > opt.max_image_pixels {
        return Err(SkipReason::OverBudget);
    }
    let size = Size::from_wh(w as f32, h as f32).ok_or(SkipReason::DecodeFailed)?;
    let kind = match format {
        Format::Png => ImageKind::Png(data),
        Format::Jpeg => ImageKind::Jpeg(data),
        Format::Gif => ImageKind::Gif(data),
        Format::WebP => ImageKind::WebP(data),
    };
    // A strict caller learns now, not at render time, that it is broken.
    if opt.strict_images && decode(&kind, opt.max_image_pixels).is_none() {
        return Err(SkipReason::DecodeFailed);
    }
    nested.pixels_left -= pixels;
    Ok((kind, size))
}

/// A document embedded in another: it shares the outer one's element and
/// pixel limits and depth.
fn load_svg(data: &[u8], opt: &Options, nested: &mut Nested) -> Loaded {
    if nested.depth >= MAX_NESTING {
        return Err(SkipReason::TooDeep);
    }
    if nested.nodes_left == 0 {
        return Err(SkipReason::OverBudget);
    }
    let mut inner = Nested {
        depth: nested.depth + 1,
        ..*nested
    };
    let tree = crate::Tree::parse(data, opt, &mut inner);
    nested.nodes_left = inner.nodes_left;
    nested.pixels_left = inner.pixels_left;
    nested.failed |= inner.failed;
    if nested.strict_failure.is_none() {
        nested.strict_failure = inner.strict_failure;
    }
    let tree = tree.map_err(|e| match e {
        // Out of elements, or too deep for what the documents around it
        // left of the depth limit.
        crate::Error::ElementsLimitReached if inner.nodes_left == 0 => SkipReason::OverBudget,
        crate::Error::ElementsLimitReached => SkipReason::TooDeep,
        crate::Error::ImageFailed(r) => r,
        _ => SkipReason::DecodeFailed,
    })?;
    let size = tree.size();
    Ok((ImageKind::Svg(Arc::new(tree)), size))
}

/// A raster image format the crate decodes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub enum ImageFormat {
    /// PNG (the default image of an APNG).
    Png,
    /// JPEG.
    Jpeg,
    /// GIF (the first frame is drawn).
    Gif,
    /// WebP, lossy, lossless or animated (the first frame is drawn).
    WebP,
}

/// What decoding an image will allocate, read from its headers only (see
/// [`probe_image`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[non_exhaustive]
pub struct ImageInfo {
    /// The format, recognised by content.
    pub format: ImageFormat,
    /// The image's width: a GIF's logical screen, a WebP's canvas.
    pub width: u32,
    /// The image's height.
    pub height: u32,
    /// The largest frame the decoder may allocate, which can exceed
    /// `width x height`: a GIF's first image descriptor (the frame that is
    /// decoded, at its own size) can be larger than its logical screen, and
    /// a WebP's VP8/VP8L bitstream or `ANMF` frame larger than its `VP8X`
    /// canvas. For WebP it is the largest of the canvas and every frame and
    /// bitstream in the file; for PNG and JPEG, `(width, height)`.
    pub largest_frame: (u32, u32),
}

impl ImageInfo {
    /// `largest_frame` in pixels: what an image is charged against
    /// [`Options::max_image_pixels`] and
    /// [`Options::max_total_image_pixels`].
    pub fn largest_frame_pixels(&self) -> u64 {
        u64::from(self.largest_frame.0) * u64::from(self.largest_frame.1)
    }
}

/// Reads an image's format, size and largest frame from its headers, without
/// decoding it. The crate's decoder calls this same function and refuses an
/// image whose largest frame is past its pixel limit before it allocates;
/// and it never decodes a frame larger than the one reported here. `None`
/// for anything that is not a PNG, JPEG, GIF or WebP with readable headers.
/// Works without the `raster-images` feature.
pub fn probe_image(data: &[u8]) -> Option<ImageInfo> {
    let (format, (width, height), largest_frame) = match sniff(data)? {
        Format::Png => {
            let d = probe_png(data)?;
            (ImageFormat::Png, d, d)
        }
        Format::Jpeg => {
            let d = probe_jpeg(data)?;
            (ImageFormat::Jpeg, d, d)
        }
        Format::Gif => {
            let (screen, frame) = probe_gif(data)?;
            (ImageFormat::Gif, screen, frame)
        }
        Format::WebP => {
            let (canvas, largest) = probe_webp(data)?;
            (ImageFormat::WebP, canvas, largest)
        }
    };
    if width == 0 || height == 0 || largest_frame.0 == 0 || largest_frame.1 == 0 {
        return None;
    }
    Some(ImageInfo {
        format,
        width,
        height,
        largest_frame,
    })
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(d.get(at..at + 4)?.try_into().ok()?))
}

fn le16(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from(u16::from_le_bytes(
        d.get(at..at + 2)?.try_into().ok()?,
    )))
}

fn le24(d: &[u8], at: usize) -> Option<u32> {
    let b = d.get(at..at + 3)?;
    Some(u32::from(b[0]) | u32::from(b[1]) << 8 | u32::from(b[2]) << 16)
}

/// The `IHDR` chunk, which must come first.
fn probe_png(d: &[u8]) -> Option<(u32, u32)> {
    if d.get(12..16)? != b"IHDR" {
        return None;
    }
    Some((be32(d, 16)?, be32(d, 20)?))
}

/// The first start-of-frame marker.
fn probe_jpeg(d: &[u8]) -> Option<(u32, u32)> {
    let mut at = 2;
    loop {
        // Fill bytes before a marker.
        while *d.get(at)? == 0xff && *d.get(at + 1)? == 0xff {
            at += 1;
        }
        if *d.get(at)? != 0xff {
            return None;
        }
        let m = *d.get(at + 1)?;
        at += 2;
        match m {
            // Markers without a length.
            0x01 | 0xd0..=0xd7 => continue,
            0xd8..=0xda => return None,
            _ => {}
        }
        let len = usize::from(u16::from_be_bytes(d.get(at..at + 2)?.try_into().ok()?));
        if len < 2 {
            return None;
        }
        if matches!(m, 0xc0..=0xcf) && !matches!(m, 0xc4 | 0xc8 | 0xcc) {
            let h = u32::from(u16::from_be_bytes(d.get(at + 3..at + 5)?.try_into().ok()?));
            let w = u32::from(u16::from_be_bytes(d.get(at + 5..at + 7)?.try_into().ok()?));
            return Some((w, h));
        }
        at += len;
    }
}

/// The logical screen, and the first image descriptor's size.
fn probe_gif(d: &[u8]) -> Option<((u32, u32), (u32, u32))> {
    let screen = (le16(d, 6)?, le16(d, 8)?);
    let flags = *d.get(10)?;
    let mut at = 13usize;
    if flags & 0x80 != 0 {
        at += 3 << ((flags & 7) + 1);
    }
    loop {
        match *d.get(at)? {
            // An extension: a label, then sub-blocks up to an empty one.
            0x21 => {
                at += 2;
                loop {
                    let n = usize::from(*d.get(at)?);
                    at += 1 + n;
                    if n == 0 {
                        break;
                    }
                }
            }
            0x2c => return Some((screen, (le16(d, at + 5)?, le16(d, at + 7)?))),
            _ => return None,
        }
    }
}

/// A VP8 key frame's or a VP8L bitstream's size.
fn webp_bitstream(fourcc: &[u8], body: &[u8]) -> Option<(u32, u32)> {
    match fourcc {
        b"VP8 " => {
            if body.get(3..6)? != [0x9d, 0x01, 0x2a] {
                return None;
            }
            Some((le16(body, 6)? & 0x3fff, le16(body, 8)? & 0x3fff))
        }
        b"VP8L" => {
            if *body.first()? != 0x2f {
                return None;
            }
            let bits = u32::from_le_bytes(body.get(1..5)?.try_into().ok()?);
            Some(((bits & 0x3fff) + 1, ((bits >> 14) & 0x3fff) + 1))
        }
        _ => None,
    }
}

/// The canvas, and the largest of it and of every frame and bitstream.
fn probe_webp(d: &[u8]) -> Option<((u32, u32), (u32, u32))> {
    let riff_end = usize::try_from(u32::from_le_bytes(d.get(4..8)?.try_into().ok()?))
        .ok()?
        .saturating_add(8)
        .min(d.len());
    let mut canvas = None;
    let mut largest = (0u32, 0u32);
    let bigger = |s: (u32, u32), largest: &mut (u32, u32)| {
        if u64::from(s.0) * u64::from(s.1) > u64::from(largest.0) * u64::from(largest.1) {
            *largest = s;
        }
    };
    // Chunks to visit: (start, end) ranges; ANMF payloads hold more chunks.
    let mut ranges = vec![(12usize, riff_end)];
    while let Some((mut at, end)) = ranges.pop() {
        while at + 8 <= end {
            let fourcc = &d[at..at + 4];
            let size =
                usize::try_from(u32::from_le_bytes(d[at + 4..at + 8].try_into().ok()?)).ok()?;
            let body_end = (at + 8).checked_add(size)?;
            let body = d.get(at + 8..body_end.min(end))?;
            match fourcc {
                b"VP8X" => {
                    let c = (le24(body, 4)? + 1, le24(body, 7)? + 1);
                    canvas.get_or_insert(c);
                    bigger(c, &mut largest);
                }
                b"ANMF" => {
                    bigger((le24(body, 6)? + 1, le24(body, 9)? + 1), &mut largest);
                    ranges.push((at + 8 + 16, body_end.min(end)));
                }
                b"VP8 " | b"VP8L" => {
                    let s = webp_bitstream(fourcc, body)?;
                    canvas.get_or_insert(s);
                    bigger(s, &mut largest);
                }
                _ => {}
            }
            // Chunks are padded to an even size.
            at = body_end.checked_add(size & 1)?;
        }
    }
    Some((canvas?, largest))
}

/// Decompresses gzip data, at most `max` bytes of it (more is an error).
#[cfg(feature = "svgz")]
pub(crate) fn gunzip(data: &[u8], max: u64) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut rest = data;
    // A gzip file is any number of members, one after the other.
    while rest.starts_with(&[0x1f, 0x8b]) {
        let flags = *rest.get(3)?;
        if *rest.get(2)? != 8 || flags & 0xe0 != 0 {
            return None;
        }
        let mut at = 10usize;
        if flags & 4 != 0 {
            let len = rest.get(at..at + 2)?;
            at += 2 + usize::from(u16::from_le_bytes([len[0], len[1]]));
        }
        for text in [8, 16] {
            if flags & text != 0 {
                at += rest.get(at..)?.iter().position(|&b| b == 0)? + 1;
            }
        }
        if flags & 2 != 0 {
            at += 2;
        }
        let body = rest.get(at..)?;
        let room = usize::try_from(max).unwrap_or(usize::MAX) - out.len();
        let (part, used) = inflate(body, room)?;
        let trailer = body.get(used..used + 8)?;
        let word = |i: usize| {
            trailer
                .get(i..i + 4)?
                .try_into()
                .ok()
                .map(u32::from_le_bytes)
        };
        if word(0)? != crc32(&part) || word(4)? != part.len() as u32 {
            return None;
        }
        out.extend_from_slice(&part);
        rest = &body[used + 8..];
    }
    Some(out)
}

/// Raw deflate data, at most `max` bytes of output, and how much of `data`
/// it took.
#[cfg(feature = "svgz")]
fn inflate(data: &[u8], max: usize) -> Option<(Vec<u8>, usize)> {
    let mut d = rusty_zlib::Inflate::new(false, 15);
    // One byte past `max` tells "exactly `max`" from "more than `max`".
    let cap = max.saturating_add(1);
    let mut out = vec![0u8; data.len().saturating_mul(2).clamp(1024, 1 << 26).min(cap)];
    let mut written = 0usize;
    loop {
        let (i, o) = (d.total_in(), d.total_out());
        let status = d
            .decompress(
                data.get(i as usize..)?,
                &mut out[written..],
                rusty_zlib::InflateFlush::NoFlush,
            )
            .ok()?;
        written += (d.total_out() - o) as usize;
        if written > max {
            return None;
        }
        if status == rusty_zlib::Status::StreamEnd {
            out.truncate(written);
            return Some((out, d.total_in() as usize));
        }
        if written == out.len() {
            let len = out.len().saturating_mul(2).min(cap);
            out.try_reserve_exact(len - out.len()).ok()?;
            out.resize(len, 0);
        } else if d.total_in() == i && d.total_out() == o {
            // Out of input before the end of the stream.
            return None;
        }
    }
}

#[cfg(feature = "svgz")]
fn crc32(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    !data
        .iter()
        .fold(!0u32, |c, b| TABLE[usize::from(c as u8 ^ b)] ^ (c >> 8))
}

#[cfg(feature = "raster-images")]
fn probe_size(format: Format, data: &[u8]) -> Option<(u32, u32)> {
    match format {
        Format::Png => {
            let reader = rusty_png::Decoder::new(data).read_info().ok()?;
            let info = reader.info();
            Some((info.width, info.height))
        }
        Format::Jpeg => {
            let mut d = rusty_jpeg::Decoder::new(data);
            d.read_info().ok()?;
            let info = d.info()?;
            Some((u32::from(info.width), u32::from(info.height)))
        }
        // The logical screen.
        Format::Gif => {
            let b = data.get(6..10)?;
            Some((
                u32::from(u16::from_le_bytes([b[0], b[1]])),
                u32::from(u16::from_le_bytes([b[2], b[3]])),
            ))
        }
        Format::WebP => {
            let d = rusty_webp::WebPDecoder::new(std::io::Cursor::new(data)).ok()?;
            Some(d.dimensions())
        }
    }
}

#[cfg(not(feature = "raster-images"))]
fn probe_size(_format: Format, _data: &[u8]) -> Option<(u32, u32)> {
    None
}

fn premultiply_u8(c: u8, a: u8) -> u8 {
    // tiny-skia's `premultiply_u8`, so PNG alpha matches resvg exactly.
    let prod = u32::from(c) * u32::from(a) + 128;
    ((prod + (prod >> 8)) >> 8) as u8
}

/// Decodes an image into a premultiplied pixmap, refusing anything larger
/// than `max_pixels`.
///
/// The image is probed first ([`probe_image`]): one whose largest frame is
/// past `max_pixels` is refused before the decoder allocates, and the
/// decoder is held to that frame (its memory limit, and the size of what it
/// returns), so it never allocates a frame larger than the probe reported.
#[cfg(feature = "raster-images")]
pub(crate) fn decode(kind: &ImageKind, max_pixels: u64) -> Option<Pixmap> {
    let data = match kind {
        ImageKind::Png(d) | ImageKind::Jpeg(d) | ImageKind::Gif(d) | ImageKind::WebP(d) => d,
        ImageKind::Svg(_) => return None,
    };
    let info = probe_image(data)?;
    let frame = info.largest_frame_pixels();
    if frame > max_pixels {
        return None;
    }
    match kind {
        ImageKind::Png(data) => decode_png(data, frame),
        ImageKind::Jpeg(data) => decode_jpeg(data, frame),
        ImageKind::Gif(data) => decode_gif(data, frame),
        ImageKind::WebP(data) => decode_webp(data, frame),
        ImageKind::Svg(_) => None,
    }
}

#[cfg(not(feature = "raster-images"))]
pub(crate) fn decode(_kind: &ImageKind, _max_pixels: u64) -> Option<Pixmap> {
    None
}

#[cfg(feature = "raster-images")]
fn decode_png(data: &[u8], max_pixels: u64) -> Option<Pixmap> {
    let mut decoder = rusty_png::Decoder::new(data);
    decoder.set_transformations(rusty_png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().ok()?;
    {
        let info = reader.info();
        if u64::from(info.width) * u64::from(info.height) > max_pixels {
            return None;
        }
    }
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let out = reader.next_frame(&mut buf).ok()?;
    if out.bit_depth != rusty_png::BitDepth::Eight {
        return None;
    }
    let size = IntSize::from_wh(out.width, out.height)?;
    let n = (out.width as usize).checked_mul(out.height as usize)?;
    let rgba = match out.color_type {
        // Opaque: nothing to premultiply (`premultiply_u8(c, 255) == c`).
        rusty_png::ColorType::Rgb => rgb_to_rgba(&buf, n)?,
        rusty_png::ColorType::Grayscale => gray_to_rgba(&buf, 1, n)?,
        rusty_png::ColorType::Rgba => {
            // Premultiplied where it was decoded: no second buffer.
            buf.truncate(n.checked_mul(4)?);
            if buf.len() != n * 4 {
                return None;
            }
            for p in buf.chunks_exact_mut(4) {
                let a = p[3];
                if a != 255 {
                    p[0] = premultiply_u8(p[0], a);
                    p[1] = premultiply_u8(p[1], a);
                    p[2] = premultiply_u8(p[2], a);
                }
            }
            buf
        }
        rusty_png::ColorType::GrayscaleAlpha => {
            let src = buf.get(..n.checked_mul(2)?)?;
            let mut rgba = vec![0u8; n.checked_mul(4)?];
            for (d, s) in rgba.chunks_exact_mut(4).zip(src.chunks_exact(2)) {
                let v = premultiply_u8(s[0], s[1]);
                d[0] = v;
                d[1] = v;
                d[2] = v;
                d[3] = s[1];
            }
            rgba
        }
        rusty_png::ColorType::Indexed => return None,
    };
    Pixmap::from_vec(rgba, size)
}

/// `n` opaque RGBA pixels from `n` RGB ones.
#[cfg(feature = "raster-images")]
fn rgb_to_rgba(src: &[u8], n: usize) -> Option<Vec<u8>> {
    let src = src.get(..n.checked_mul(3)?)?;
    let mut rgba = vec![255u8; n.checked_mul(4)?];
    for (d, s) in rgba.chunks_exact_mut(4).zip(src.chunks_exact(3)) {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
    Some(rgba)
}

/// `n` opaque RGBA pixels from `n` grey ones of `step` bytes each (the first
/// byte is the level).
#[cfg(feature = "raster-images")]
fn gray_to_rgba(src: &[u8], step: usize, n: usize) -> Option<Vec<u8>> {
    let src = src.get(..n.checked_mul(step)?)?;
    let mut rgba = vec![255u8; n.checked_mul(4)?];
    for (d, s) in rgba.chunks_exact_mut(4).zip(src.chunks_exact(step)) {
        d[0] = s[0];
        d[1] = s[0];
        d[2] = s[0];
    }
    Some(rgba)
}

#[cfg(feature = "raster-images")]
fn decode_jpeg(data: &[u8], max_pixels: u64) -> Option<Pixmap> {
    let mut d = rusty_jpeg::Decoder::new(data);
    d.read_info().ok()?;
    let info = d.info()?;
    let (w, h) = (u32::from(info.width), u32::from(info.height));
    if u64::from(w) * u64::from(h) > max_pixels {
        return None;
    }
    d.set_max_decoding_buffer_size(
        usize::try_from(max_pixels.saturating_mul(4)).unwrap_or(usize::MAX),
    );
    let pixels = d.decode().ok()?;
    let n = (w as usize).checked_mul(h as usize)?;
    let rgba = match info.pixel_format {
        rusty_jpeg::PixelFormat::L8 => gray_to_rgba(&pixels, 1, n)?,
        rusty_jpeg::PixelFormat::L16 => gray_to_rgba(&pixels, 2, n)?,
        rusty_jpeg::PixelFormat::RGB24 => rgb_to_rgba(&pixels, n)?,
        rusty_jpeg::PixelFormat::CMYK32 => {
            let src = pixels.get(..n.checked_mul(4)?)?;
            let mut rgba = vec![255u8; n.checked_mul(4)?];
            for (d, p) in rgba.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                let k = u32::from(p[3]);
                let f = |c: u8| ((u32::from(c) * k + 127) / 255) as u8;
                d[0] = f(p[0]);
                d[1] = f(p[1]);
                d[2] = f(p[2]);
            }
            rgba
        }
    };
    Pixmap::from_vec(rgba, IntSize::from_wh(w, h)?)
}

/// The first frame, at its own size (as resvg draws it).
#[cfg(feature = "raster-images")]
fn decode_gif(data: &[u8], max_pixels: u64) -> Option<Pixmap> {
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    // The frame buffer is held to `max_pixels` below; the limit also covers
    // the decoder's smaller buffers (extension blocks), hence the floor.
    opts.set_memory_limit(gif::MemoryLimit::Bytes(std::num::NonZeroU64::new(
        max_pixels.saturating_mul(4).max(1 << 20),
    )?));
    let mut d = opts.read_info(data).ok()?;
    let frame = d.read_next_frame().ok()??;
    let size = IntSize::from_wh(u32::from(frame.width), u32::from(frame.height))?;
    if u64::from(size.width()) * u64::from(size.height()) > max_pixels {
        return None;
    }
    let mut rgba = frame.buffer.to_vec();
    premultiply(&mut rgba);
    Pixmap::from_vec(rgba, size)
}

#[cfg(feature = "raster-images")]
fn decode_webp(data: &[u8], max_pixels: u64) -> Option<Pixmap> {
    let mut d = rusty_webp::WebPDecoder::new(std::io::Cursor::new(data)).ok()?;
    let (w, h) = d.dimensions();
    if u64::from(w) * u64::from(h) > max_pixels {
        return None;
    }
    d.set_memory_limit(usize::try_from(max_pixels.saturating_mul(4)).unwrap_or(usize::MAX));
    let mut buf = vec![0; d.output_buffer_size()?];
    d.read_image(&mut buf).ok()?;
    let rgba = if d.has_alpha() {
        premultiply(&mut buf);
        buf
    } else {
        rgb_to_rgba(&buf, (w as usize).checked_mul(h as usize)?)?
    };
    Pixmap::from_vec(rgba, IntSize::from_wh(w, h)?)
}

/// Multiplies alpha in, rounded as resvg does for these formats.
#[cfg(feature = "raster-images")]
fn premultiply(rgba: &mut [u8]) {
    for p in rgba.chunks_exact_mut(4) {
        if p[3] != 255 {
            let a = f64::from(p[3]) / 255.0;
            for c in &mut p[..3] {
                *c = (f64::from(*c) * a + 0.5) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b64() {
        assert_eq!(base64_decode(b"aGVsbG8="), b"hello");
        assert_eq!(base64_decode(b"aGVs\nbG8"), b"hello");
        assert_eq!(base64_decode(b"!!!"), b"");
    }

    #[cfg(feature = "svgz")]
    fn gzip(data: &[u8], flags: u8, extra: &[u8]) -> Vec<u8> {
        let mut out = vec![0x1f, 0x8b, 8, flags, 0, 0, 0, 0, 0, 255];
        out.extend_from_slice(extra);
        out.extend_from_slice(&raw_deflate(data));
        out.extend_from_slice(&crc32(data).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out
    }

    /// Raw deflate at level 6 (rusty_zlib).
    #[cfg(feature = "svgz")]
    fn raw_deflate(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; rusty_zlib::compress_bound(data.len())];
        let config = rusty_zlib::DeflateConfig {
            level: 6,
            window_bits: -15,
            ..Default::default()
        };
        let (z, rc) = rusty_zlib::compress_slice(&mut out, data, config);
        assert_eq!(rc, rusty_zlib::ReturnCode::Ok);
        z.to_vec()
    }

    #[cfg(feature = "svgz")]
    #[test]
    fn gunzip_members_headers_and_damage() {
        let text: Vec<u8> = (0..200_000u32)
            .map(|i| (i % 251 * (i >> 12)) as u8)
            .collect();
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(gunzip(&gzip(&text, 0, b""), 1 << 20).unwrap(), text);
        // Every optional header field.
        let all = gzip(&text, 4 | 8 | 16 | 2, b"\x03\x00abcname\0comment\0hh");
        assert_eq!(gunzip(&all, 1 << 20).unwrap(), text);
        // Two members; trailing padding.
        let mut two = gzip(b"ab", 0, b"");
        two.extend_from_slice(&gzip(b"cd", 0, b""));
        two.extend_from_slice(&[0; 7]);
        assert_eq!(gunzip(&two, 16).unwrap(), b"abcd");
        // Exactly at the limit, and one past it.
        let g = gzip(&text, 0, b"");
        assert!(gunzip(&g, 200_000).is_some());
        assert!(gunzip(&g, 199_999).is_none());
        // Cut anywhere, or with any byte of the trailer changed.
        for n in 2..g.len() {
            assert!(gunzip(&g[..n], 1 << 20).is_none());
        }
        for i in g.len() - 8..g.len() {
            let mut bad = g.clone();
            bad[i] ^= 1;
            assert!(gunzip(&bad, 1 << 20).is_none());
        }
    }

    /// Opaque pixels skip the premultiply: it would not change them.
    #[test]
    fn premultiply_by_255_is_identity() {
        for c in 0..=255u8 {
            assert_eq!(premultiply_u8(c, 255), c);
        }
    }

    /// The decoder one character at a time: the oracle for the grouped one.
    fn base64_decode_plain(text: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut acc: u32 = 0;
        let mut bits = 0u32;
        for &c in text {
            let v = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                b'=' => break,
                b' ' | b'\t' | b'\r' | b'\n' | b'\x0c' => continue,
                _ => break,
            };
            acc = (acc << 6) | u32::from(v);
            bits += 6;
            if bits >= 8 {
                bits -= 8;
                out.push((acc >> bits) as u8);
                acc &= (1 << bits) - 1;
            }
        }
        out
    }

    #[test]
    fn b64_groups_match_plain() {
        for c in 0..=255u8 {
            for prefix in [&b""[..], b"A", b"AB", b"ABC", b"ABCD", b"ABCDE"] {
                let mut t = prefix.to_vec();
                t.push(c);
                t.extend_from_slice(b"QUJDREVGRw==");
                assert_eq!(base64_decode(&t), base64_decode_plain(&t), "{t:?}");
            }
        }
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/-_";
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..20_000 {
            let len = (next() % 70) as usize;
            let mut t = Vec::with_capacity(len);
            for _ in 0..len {
                let r = next();
                t.push(match r % 40 {
                    0 => b"\n \t\r\x0c"[(r >> 8) as usize % 5],
                    1 if r & 0x700 == 0 => b'=',
                    2 if r & 0xf00 == 0 => (r >> 16) as u8,
                    _ => alphabet[(r >> 8) as usize % alphabet.len()],
                });
            }
            assert_eq!(base64_decode(&t), base64_decode_plain(&t), "{t:?}");
        }
    }
}
