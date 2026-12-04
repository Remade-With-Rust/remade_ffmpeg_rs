# rusty_svgtree

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_svgtree/LICENSE)
[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)

**A pure-Rust SVG parser and renderer.** `Tree::from_data` parses SVG into a
simplified render tree (the shape of usvg's: styles resolved, lengths in user
units, `use` expanded, paint servers in user space); `render` draws it with
the house [`rusty_raster`](https://crates.io/crates/rusty_raster) rasteriser. XML comes from the
house [`rusty_xml`](https://crates.io/crates/rusty_xml) parser, embedded PNG,
JPEG, GIF and WebP from the house codecs, embedded SVG and svgz from this crate. `#![forbid(unsafe_code)]`, no C.

Part of **[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)**
by **[Mata Network](https://www.mata.network/)**.


## Against resvg and nanosvg (C), side by side

`../rusty_raster/bench-c/` renders an SVG corpus with this crate, resvg 0.48 and nanosvg. The corpus is 105 files: 34 feature tests and 71 real SVGs from a Windows Program Files tree, each fitted to a 1024 px box.

- **Pixels:**
  - 98 of the 105 files are identical to resvg; the other 7 are 36-55 dB.
  - 7 files use `<filter>` or `<text>`, which were not implemented when this was measured.
  - 1 file differs only by JPEG decoder rounding.
- **nanosvg:** its median PSNR against both this crate and resvg is 27 dB. It has no CSS, clip paths, masks or `preserveAspectRatio`, so it serves only as a speed reference.
- **Speed:** measured over the 98 files where this crate and resvg produce identical pixels, so both do the same work. Parse and render the whole set, minimum of 11 pinned, ABBA-interleaved rounds.

| | rusty_svgtree | resvg 0.48 (Rust) | nanosvg (C) |
|---|---:|---:|---:|
| time | 992 ms | **518 ms** | **481 ms** |
| relative to rusty_svgtree | 1.00x | 1.91x faster | 2.06x faster |

On 0.1.0 this crate was about half the speed of both. Part of the gap was `rusty_raster`'s scalar lanes, which ran 0.70-0.95x of tiny-skia. Over the full 105 files the totals look reversed (resvg spends seconds on filters this crate skips), so that comparison is not reported as a speed result. This table was measured before the speed pass below and has not been re-run.

### Speed against resvg (after 0.1.0)

A 15-commit instruction-count pass on this crate ([PR #170](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/170)), measured on top of the `rusty_raster` speed pass ([PR #166](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/166)). Output is byte-identical to 0.1.0 on 1,255 real SVGs and on all 1,695 files of the resvg v0.45.1 test suite. Ratios are resvg's time divided by this crate's; above 1 means this crate is faster.

| workload | 0.1.0 | now | resvg 0.48.1 | now vs resvg | now vs 0.1.0 |
|---|---:|---:|---:|---:|---:|
| **400 UI icons at 48 px** | 23.4 ms | 20.4 ms | 20.6 ms | **0.996 (level)** | 1.150 |
| 71 illustrations at 512 px | 187 ms | 132 ms | 139 ms | 1.038 | 1.450 |
| 13 large documents (0.4-1.2 MB) at 512 px | 344 ms | 244 ms | 271 ms | 1.126 | 1.398 |

On 0.1.0 these rows ran at 0.72-0.87x of resvg. Parsing alone (`Tree::from_data`) is now 1.057x / 1.002x / 1.294x of usvg 0.48.1 on the same three sets (0.1.0: 0.855 / 0.741 / 0.750). **Memory is still higher than resvg's on extreme paths:** a path with a million segments peaks at 34 MB, down from 131 MB in 0.1.0, against resvg's 24 MB. Method: an independent run by a downstream team ([PR #170 comment](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/170#issuecomment-7059394686)), PR head `dbe48b7` with `rusty_raster` at `3e747a1`, one process per arm per round pinned to one P-core at High priority, 20 rounds in alternating order, the same allocator in every arm, null arm 1.005.

## What is verified

**Oracle: resvg 0.48.1** (dev-dependency; numbers measured with this crate on
`rusty_raster` and resvg on tiny-skia 0.12). Every SVG is rendered by both stacks at the same
size and the premultiplied RGBA8 buffers are compared byte for byte
(`cargo test -p rusty_svgtree --release --test oracle -- --nocapture`).

| corpus | renders | pixel-identical | the rest |
|---|---:|---:|---|
| feature corpus, 34 files (`tests/corpus/`) at scales 0.66, 1, 2.5 | 102 | **99** | 3 = the JPEG file: max channel diff 23, 13% of pixels, PSNR 55.37 dB min. rusty_jpeg and resvg's zune-jpeg round the IDCT/upsampling differently. |
| 220 real-world SVGs shipped in crates.io packages in the local cargo registry (Inkscape, Illustrator, diagrams.net, plotters, docs diagrams), fit to 800 px (`RSVG_EXTRA_DIR=<dir>`) | 220 | **216** | 4 = one logo (four copies). It uses a gradient whose `gradientTransform` is inherited through `href`. The spec says to inherit it, and we do. usvg 0.48.1 drops it: `convert_linear` reads the attribute with `resolve_transform`, which looks only at the node itself (PSNR 25.29 dB). |

The feature corpus covers every basic shape, all path commands (arcs
converted exactly as resvg's kurbo does), fill rules, every join and cap,
miter limits, dashes, nested transforms, `viewBox` meet/slice, absolute and
relative units, `<style>` sheets (type, class, id, attribute, child,
descendant, `:first-child`, `!important`, `@media` skipped), `style`
attributes, `inherit`, `currentColor`, opacity at every level, linear and
radial gradients (units, spread, `href` inheritance, degenerate stops),
`use`/`symbol`/nested `svg`, clip paths (nested, `objectBoundingBox`,
`clip-rule`), luminance and alpha masks, `mix-blend-mode`, embedded PNG and
JPEG, user-space and `objectBoundingBox` patterns, markers (orient, units,
`viewBox`, `context-stroke`), `switch`/`systemLanguage`, `display`,
`visibility`, `shape-rendering`, `paint-order`, CSS colour syntaxes and an
Illustrator export with internal entities.

**Hostile input: 25 tests** (`tests/hostile.rs`), each must error or clamp,
never panic or allocate without bound: self, mutual and 3-cycle `use`, a
2000-deep `use` chain, exponential `use` amplification (10^9 nodes requested;
`ElementsLimitReached` after the node cap), gradient `href` cycles, 1/2/3-step
clip-path cycles, mask cycles, pattern self-reference, giant `width`/`height`,
giant and tiny `viewBox`, 100k nested elements, 200 nested opacity layers
under a 4 MiB layer budget, malformed XML, malformed numbers/paths/transforms,
an XML entity bomb, an external entity, a PNG header claiming 100000 x 100000
pixels, a 10^8-unit pattern tile, a 141,421-unit line dashed every 0.001
units, a pathological style
sheet, CSS descendant-combinator backtracking (over 60 s with the matching
budget removed, 0.21 s with it), one `objectBoundingBox` clip path shared by
20,000 elements (over 60 s with the conversion budget removed, 2.93 s with
it), coordinates that overflow inside the unwrapping rect and size helpers
inherited from tiny-skia-path, and 2,040 deterministic byte-mutations of the
feature corpus. During development, 8,480 more mutations of the real-world
files were run once against tiny-skia; none panicked. The tiny-`viewBox`
stroke case panics resvg 0.48.1 itself (tiny-skia `blit_anti_h` index out of
range); on `rusty_raster`, which clips every span, it renders, and all 25
tests pass.

No speed numbers are claimed yet.

## Filters

Every SVG 1.1 filter primitive plus `feDropShadow` and the CSS filter
functions (`blur()`, `drop-shadow()`, `grayscale()`, ...), with filter and
primitive regions, `filterUnits` / `primitiveUnits`,
`color-interpolation-filters`, `href` inheritance and filter lists. The
filters are in the tree (`Group::filters`, types in the `filter` module) and
`render` applies them. Pixel-identical to resvg 0.48.1 on the resvg test
suite's `filters` files (the 7 that differ there draw text labels).

Two things are deliberately not as in resvg: `feDisplacementMap` applies
`scale` once and reads the map unpremultiplied (resvg applies it twice), and a
huge `feMorphology` radius costs no more than a small one.
`BackgroundImage`, `BackgroundAlpha`, `FillPaint` and `StrokePaint` inputs
read as `SourceGraphic`, as in resvg.

## Text

Text is always in the tree: `Node::Text` keeps the chunks, spans, fonts,
paints and positions. To draw it, turn on the `text` feature and give
`Options::fonts` a `text::FontProvider`, a trait with five methods (select a
font, a fallback, metrics, shape a run, draw a glyph). The layout on top of it
(bidi, fallback, `textPath`, `textLength`, spacing, baselines, decorations,
vertical writing, SVG, bitmap and `COLR` glyphs) is this crate's, and the
result is `Text::flattened`, ordinary paths. Documents cannot load fonts.

| feature | default | adds |
|---|---|---|
| (none) | yes | text nodes in the tree, not drawn (`Tree::skipped().text` counts them) |
| `text` | no | layout through a font callback: `kurbo`, `unicode-bidi`, `unicode-script`, `unicode-vo` |
| `fonts` | no | `Fonts`, a provider over font files: `fontdb`, `harfrust`, `skrifa` |

There is no house font stack yet
([thoth#6](https://github.com/Remade-With-Rust/thoth/issues/6)), which is why
the third-party one is behind a feature that is never on by default.

With `fonts` and the same font files as resvg 0.48.1, all 379 files of the
resvg suite's `text` category are pixel-identical, and so is every other file
of the suite except four (JPEG rounding, at most 3 levels).

```rust,ignore
let mut fonts = rusty_svgtree::Fonts::new();
fonts.load_system_fonts();
let opt = rusty_svgtree::Options {
    fonts: Some(std::sync::Arc::new(fonts)),
    ..Default::default()
};
```

### Reading each font file once

`fontdb` reads a file face's whole file again for every glyph, metric and
shaping call (about 1 ms a character for a large system font). Give
`Fonts::set_file_cache` a `FileCache` to avoid that: each file is read once,
and its faces load from memory. The store is shared by every clone of the
`Fonts`, by every tree parsed with it, and by any other `Fonts` given the
same store. `FileCache::global()` is one 256 MiB store for the process, and
`FileCache::new(cap)` makes one of your own. A file that would take the
store past its cap stays on disk and is read as before. Before cached bytes
are served, they are checked against the face that was indexed (it must
parse at its index and carry the same PostScript name). So a file that
changed on disk since indexing is never mixed up with the old face.

`FontsDb::has_char` and the built-in fallback answer from each face's
character map. The map is read once and kept by file and face index, under
its own cap (`Fonts::set_cmap_cache_cap`, default 64 MiB). A character no
font has therefore costs one lookup per face, not a file read per face.
The built-in fallback is usvg's rule: the first face in load order that is
not used yet, shares the style, weight or stretch of the text's face, and
has the character.

`Fonts::system()` scans the system's fonts once per process. Later calls are
cheap clones of the scanned list, served through `FileCache::global()`.

### An application's own font matching

`Fonts::set_select` and `Fonts::set_fallback` replace the built-in matching
with the application's, as usvg's `FontResolver` does. The callbacks get a
`FontsDb`: the built-in matching (`query`, `default_fallback`), the faces
and their names (`faces`, `face`, `has_char`, `with_face_data`), and adding
faces while text is laid out, from a file (`add_file`, read when first used)
or from shared memory without a copy (`add_shared`).

```rust,ignore
let mut fonts = rusty_svgtree::Fonts::new();
fonts.set_select(|font, db| {
    for f in &font.families {
        if let rusty_svgtree::text::FontFamily::Named(name) = f {
            if let Some(face) = db.faces().find(|face| {
                face.post_script_name.eq_ignore_ascii_case(name)
                    || face.families.iter().any(|n| n.eq_ignore_ascii_case(name))
            }) {
                return Some(face.id);
            }
            if let Some(path) = app_font_path(name) {
                return db.add_file(path).first().copied();
            }
        }
    }
    db.query(font)
});
```

## Drawing the tree elsewhere (a PDF, a vector surface)

The tree is a public, read-only view of the resolved document (after CSS,
`use` expansion and unit resolution), the stage a usvg tree gives krilla-svg.
A writer walks `Tree::root()`: groups (transform, opacity, blend mode,
isolation, clip path, mask, filters), paths (`Path::data().segments()` in
user space, fill, stroke), paints (colour, linear and radial gradients and
patterns, all already in user space: `objectBoundingBox` is folded into their
transforms), images (encoded bytes, so JPEG passes through; `ImageKind::Svg`
is a nested `Tree`) and text. Structs have accessor methods; `Node`,
`ImageKind`, `filter::Kind` and the new types are `#[non_exhaustive]`.

| what | needs | for |
|---|---|---|
| `Text::glyph_runs()`: shaped glyphs (font id, glyph id, placement, the source text of the cluster) and the decoration paths | `text` | text kept as text, with `ToUnicode` |
| `FontProvider::font_data()`, `FontData`, `Tree::fonts()` | `text` | embedding the fonts: a provided method, `None` unless the provider gives the file |
| `Fonts`' `font_data` (the file's bytes, read once, shared) | `fonts` | |
| `render_node(&Tree, &Node, Transform, &mut PixmapMut)` | none | rasterising what a writer cannot express (a filtered group), as `resvg::render_node` |
| `Image::decode(max_pixels)` | `raster-images` (default) | premultiplied RGBA8 pixels; `None` without the feature |

With `default-features = false, features = ["text"]` and an application's
own `FontProvider` in `Options::fonts`, glyph runs and `font_data` work
without `fontdb` or a system-font scan. A provider's `FontId` is the key to
de-duplicate fonts on: the same provider and id are the same face in every
tree parsed with it (nested `ImageKind::Svg` trees included). A run's
`variations` (plus `opsz` from `optical_size`) are the axis values its glyphs
were shaped and drawn with.

A node's `abs_transform` is the product of the transforms down from the root
of the tree, or of the clip path, mask or pattern it is in, including the
`objectBoundingBox` and `viewBox` wrappers of mask and pattern content (usvg
0.48 leaves the box out in bounding-box pattern content). A pattern that
needs nothing from the painted element is one `Arc` for all of its uses, so
a renderer can cache its tile by address.

### Walking every node, and every definition once

`Node::abs_transform()` works on every kind of node, images included (an
image is drawn at `0,0` at its intrinsic size, so its transform maps its
pixels to the root). `Node::subroots(|root| ...)` calls back with every root
a node draws through without owning it, in drawing order: the `feImage`
contents of a group's filters, every link of its clip-path and mask chains,
the patterns of a path's fill and stroke (in paint order), an embedded SVG
image's tree, and a text's outlines. `SubRoot::root()` gives the group to
walk next. The tree-level lists `Tree::clip_paths()`, `masks()`,
`patterns()`, `filters()`, `linear_gradients()` and `radial_gradients()` hold
each definition once, as an `Arc` that is the same one at every use, so
`Arc::ptr_eq` tells "one mask used twice" from two masks. A definition in
`objectBoundingBox` units is resolved per element and listed per resolution,
as in usvg. The lists are collected without recursion.

## Writing SVG

`Tree::to_svg_string` writes the tree back with every style resolved. All 1718
files of the resvg suite that parse draw the same pixels after a round trip,
with text as paths; with `WriteOptions { preserve_text: true }` so do the 379
text files.

## Usage

```rust
use rusty_raster::{Pixmap, Transform};

let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
    <circle cx="10" cy="10" r="8" fill="tomato"/></svg>"#;
let tree = rusty_svgtree::Tree::from_data(svg, &rusty_svgtree::Options::default())?;
let size = tree.size().to_int_size();
let mut pixmap = Pixmap::new(size.width(), size.height()).unwrap();
rusty_svgtree::render(&tree, Transform::identity(), &mut pixmap.as_mut());
```

`examples/svg2png.rs` is a command-line renderer:
`cargo run -p rusty_svgtree --release --example svg2png -- in.svg out.png 2`.

## Limits

All in `Options`, all with safe defaults: `max_nodes` (500,000 elements after
`use` expansion), `max_depth` (1024, see Stack below), `max_image_pixels` (64 Mi),
`max_total_image_pixels` (256 Mi for all the images of a document and the documents in it,
see below), `max_canvas_pixels` (none: a document's size allocates nothing, and `render`
draws at the size of the caller's pixmap), `max_svgz_bytes` (256 MiB
decompressed), `max_layer_bytes` (1 GiB held at once by group layers and
clip/mask/filter scratch; a group past it is skipped) and `max_filter_work`
(2^33 pixel operations per `render`; an element whose filter would exceed it
is not drawn). Fixed internal work budgets
bound style-sheet matching, `use` cycle checks and the re-conversion of shared
clip paths, patterns and markers. `use` reference cycles are
skipped (resvg instead fails the whole document); clip-path, mask and pattern
cycles are broken. Embedded documents share the limits of the one around them
and nest 8 deep. By default only `data:` image URIs are loaded: no file or
network access. `Tree::skipped` says what was left out.

### The render's memory, priced before rendering

`max_layer_bytes` counts every buffer a render holds while it is alive:
- layers, clamped to resvg's `(-2w, -2h, 5w, 5h)` area;
- clip scratch, one layer and a 1-byte mask per link of a chain;
- mask scratch;
- filter results (all results alive at once plus four scratch, at the layer's size: filter regions are clamped to the layer);
- pattern tiles;
- the scratch pixmaps of nested SVG images;
- decoded images.

The rustdoc of `Options::max_layer_bytes` has the full list. These buffers
are allocated fallibly or reserved first: what does not fit is skipped and
counted, and the process never aborts on one of them. Three more caps, each
a field of `Options`:
- `max_clip_chain` (16): clip paths and masks applied at once;
- `max_pattern_depth` (8): patterns inside patterns;
- `max_filter_primitives` (64).

`Tree::render_cost(transform, width, height)` walks the tree with the
renderer's accounting, without allocating, and returns
`RenderCost { filter_work, peak_layer_bytes, too_complex }`. A caller can
refuse "needs about N MiB, over the M MiB limit" before it allocates its
pixmap. The peak is an upper bound (a layer that comes out blank skips its
clip and mask), and the filter work is exactly the renderer's.

`render_report(&tree, node, transform, &mut pixmap)` renders like
`render` / `render_node` and returns a `RenderReport`:
- what the limits left undrawn: `skipped_layers`, `skipped_filters`, `skipped_paints`, `skipped_images`;
- whether the interrupt stopped it;
- the peak bytes and filter work it used.

A huge `feMorphology` radius costs no more than a small one, and
`feTurbulence` octaves are clamped, so neither is a bomb here.

### Stack

`max_depth` bounds the stack. `rusty_xml` refuses deeper nesting while it
parses (its parse is iterative, so a 70 KB `<g>` bomb costs no stack and is
refused at once); building, converting, rendering, cloning and writing the
tree recurse at most `max_depth` levels; dropping a tree takes no stack per
level. A document embedded as an image counts on top of the depth where it is
drawn (an image at depth 500 leaves its document 12 levels of 512), also when
`use` draws it deeper than where it was loaded.

`Options::stack_size()` is the stack one thread needs for all of that:
`128 KiB + max_depth x 1 KiB` in a release build, `x 2 KiB` with debug
assertions. Measured on x86-64 Windows with rustc 1.95
(`examples/stackprobe.rs`, smallest stack that fits, bisected to 8 KiB):

| documents | release, depth 256 / 1024 | debug, depth 256 / 1024 |
|---|---:|---:|
| nested groups, isolated groups, clip paths, a mask's or an `feImage`'s content, text | 263 / 903 KiB | 455 / 1735 KiB |
| a document embedded as an image (half outside, half inside) | 263 / 903 KiB | 455 / 1799 KiB |
| nested `<svg>`, `<switch>`, `use` chains, clip-path content | at most 135 / 391 KiB | at most 327 / 1095 KiB |

That is about 0.85 KiB per level in release (0.88 MiB at the default 1024,
inside a 1 MiB stack) and 1.7 KiB in debug. `tests/stack.rs` runs a
`max_depth` document of every shape (at 512 and 1024) on a thread with
exactly `stack_size()`. Without threads (wasm), keep `max_depth` low enough
that `stack_size()` fits the stack there is.

## Cancelling

`Options::interrupt` takes an `Interrupt` (a flag, `Interrupt::from_flag`, or
any cheap closure, `Interrupt::new`). It is passed to `rusty_xml`'s
`ParseSettings::with_interrupt`, polled every 64 elements while the tree is
built, and polled between nodes and between filter primitives while
rendering. A parse that sees it fire fails with `Error::Interrupted`; a
render stops drawing and keeps what it drew. The tree keeps the interrupt for
its renders, and `Tree::set_interrupt` replaces it.

## No panics

Parsing (`Tree::from_data`, `Tree::from_str`), rendering (`render`,
`render_node`), writing (`Tree::to_svg_string`) and the tree accessors do not
panic on any input: hostile input gives an error, or a tree that leaves out
what is over a limit. This is the contract; a panic is a bug (please report
it with the file). It is backed by the hostile-input tests, a deterministic
byte-mutation run over the corpus on every `cargo test`
(`RSVG_FUZZ_DIR` / `RSVG_FUZZ_ITERS` widen it), and three cargo-fuzz targets
in `fuzz/` (`parse`, `render`, `walk`), run on Linux or WSL:
`cargo +nightly fuzz run render -- -max_total_time=600`. A caller may keep a
`catch_unwind` as a backstop. Allocation failure still aborts, as everywhere
in Rust's standard library; the limits above bound what is allocated.

## Linked images and nested documents

`Options::image_loader` takes an `ImageLoader`, asked once per distinct
`<image>` / `feImage` reference before anything is decoded, with the source
(a `data:` URI's MIME type and decoded bytes, or the URL text as written) and
the nesting depth. It answers `Default` (as without a loader), `Skip`,
`Fail` (the parse fails with `Error::ImageRefused`, for a strict caller) or
`Data(bytes)`: PNG, JPEG, GIF or WebP by content, or else an SVG document,
which is parsed with the same options, shares the element limit of the
documents around it and asks the loader for its own images one level deeper.

```rust,ignore
#[derive(Debug)]
struct Files(std::path::PathBuf);

impl rusty_svgtree::ImageLoader for Files {
    fn load(&self, r: &rusty_svgtree::ImageRequest) -> rusty_svgtree::ImageLoad {
        use rusty_svgtree::{ImageLoad, ImageSource};
        match r.source {
            ImageSource::Url(href) => match std::fs::read(self.0.join(href)) {
                Ok(data) => ImageLoad::Data(std::sync::Arc::new(data)),
                Err(_) => ImageLoad::Skip,
            },
            _ => ImageLoad::Default,
        }
    }
}
```

### One image budget, decided before anything is decoded

Every raster image is charged its **largest frame** while the document is
parsed, before anything is decoded: `probe_image(bytes)` (public, and the
same function the decoder calls) reads it from the headers. That covers a
GIF whose first frame is larger than its logical screen, and a WebP whose
VP8/VP8L bitstream or `ANMF` frame is larger than its `VP8X` canvas.
The charge is held to two limits:

- `max_image_pixels` for each image;
- `max_total_image_pixels` (default 256 Mi) for the document and every document embedded in it together.

The decoder is held to the probed frame: it refuses an image whose largest
frame is past its limit before allocating, and its memory limit and output
size are that frame's. A loader sees the same probe of a `data:` payload in
`ImageRequest::probed`, so it can charge its own budget exactly.

`Tree::image_report()` lists each image left out, with its reference (cut to
96 characters), the depth of the document it is in, and a `SkipReason`:

| reason | meaning |
|---|---|
| `Refused` | the loader skipped it, or it is a link and there is no loader |
| `UnsupportedFormat` | the format is not one this crate reads |
| `DecodeFailed` | broken headers or document, or broken pixels under `strict_images` |
| `OverBudget` | past a pixel limit or the shared element limit |
| `TooDeep` | nested too deep in documents or in depth |

With `strict_images: true`, every raster image is also decoded once while
parsing, and any reason but `Refused` fails the parse with
`Error::ImageFailed(reason)`. A loader that wants links to fail too answers
`ImageLoad::Fail`. Without a loader no path or URL is ever opened.

An embedded `.svgz` is inflated by this crate's own capped inflater
(`max_svgz_bytes`). An embedded document draws through a scratch pixmap the
size of the layer it is drawn into. That pixmap counts against
`max_layer_bytes` while it is alive, one per nesting level. An `feImage`
draws into one of its filter's results, which are counted when the filter
starts.

Against resvg 0.48.1 loading the same files from its `resources_dir`: the
1,281 SVGs of the identity corpus (Vector's and Fig's corpora and real SVGs
from the house repos) drawn as nested documents are 1,280 pixel-identical,
the other 58.73 dB; linked copies of every `data:` image in them draw
exactly as the embedded ones.

## Not done yet

- No animation; external `href`s only through `Options::image_loader`.
- A house font stack: see Text.

## License

Apache-2.0.
