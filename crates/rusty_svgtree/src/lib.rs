//! `rusty_svgtree`: a pure-Rust SVG parser and renderer.
//!
//! [`Tree::from_data`] parses SVG (via the house `rusty_xml` parser) into a
//! simplified render tree in the shape of usvg's: every style resolved, every
//! length in user units, `use` expanded, paint servers in user space.
//! [`render`] draws the tree with the house `rusty_raster` rasteriser, the way
//! resvg draws usvg trees with tiny-skia.
//!
//! ```
//! use rusty_raster::{Pixmap, Transform};
//!
//! let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
//!     <circle cx="10" cy="10" r="8" fill="tomato"/></svg>"#;
//! let tree = rusty_svgtree::Tree::from_data(svg, &rusty_svgtree::Options::default()).unwrap();
//! let size = tree.size().to_int_size();
//! let mut pixmap = Pixmap::new(size.width(), size.height()).unwrap();
//! rusty_svgtree::render(&tree, Transform::identity(), &mut pixmap.as_mut());
//! assert_ne!(pixmap.data()[(10 * 20 + 10) * 4 + 3], 0);
//! ```
//!
//! Hostile input never allocates without bound: element nesting depth,
//! total node count (which bounds `use` amplification), reference cycles,
//! image pixel counts and the bytes held by render layers are all limited
//! (see [`Options`]).
//!
//! # No panics
//!
//! [`Tree::from_data`], [`Tree::from_str`], [`render`], [`render_node`],
//! [`Tree::to_svg_string`] and the tree's accessors and walks
//! ([`Node::subroots`], the resource lists) do not panic on any input: a
//! document gives an error or a tree that leaves out what is over a limit.
//! That is the contract, and a panic is a bug. It is backed by the
//! hostile-input tests, a deterministic byte-mutation run on every
//! `cargo test`, and the cargo-fuzz targets in the crate's `fuzz/`
//! directory (`parse`, `render`, `walk`). A caller may keep `catch_unwind`
//! as a backstop.
//!
//! # Cancelling
//!
//! [`Options::interrupt`] is polled by the XML parser, between elements while
//! the tree is built and between nodes while it renders; see [`Interrupt`].

#![forbid(unsafe_code)]

mod colors;
#[cfg(feature = "fonts")]
mod colr;
mod convert;
mod cost;
mod css;
pub mod filter;
mod filter_convert;
mod filter_kernels;
mod filter_render;
#[cfg(feature = "fonts")]
mod fonts;
mod image;
mod marker;
mod render;
mod svgtree;
pub mod text;
mod text_convert;
#[cfg(feature = "text")]
mod text_layout;
mod tree;
mod values;
mod writer;

#[cfg(feature = "fonts")]
pub use fonts::{FaceInfo, FallbackFn, FileCache, Fonts, FontsDb, SelectFn};
pub use rusty_raster;
pub use tree::{
    BaseGradient, ClipPath, Color, Fill, Group, Image, ImageKind, LinearGradient, Mask, Node,
    Paint, PaintOrder, Path, Pattern, RadialGradient, Stop, Stroke, SubRoot,
};

pub use image::{
    probe_image, ImageFormat, ImageInfo, ImageLoad, ImageLoader, ImageRequest, ImageSource,
    SkipReason, SkippedImage,
};
pub use writer::WriteOptions;

use std::sync::Arc;

use rusty_raster::{PixmapMut, Size, Transform};

/// Parse errors.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The XML is malformed (the message comes from `rusty_xml`).
    ParsingFailed(String),
    /// The root element is not an SVG `<svg>`.
    NotAnSvg,
    /// `width`/`height`/`viewBox` do not give a finite, positive size.
    InvalidSize,
    /// The data is compressed, and broken, larger than
    /// [`Options::max_svgz_bytes`], or the `svgz` feature is off.
    MalformedGzip,
    /// The document exceeds [`Options::max_nodes`] or
    /// [`Options::max_depth`] (after `use` expansion).
    ElementsLimitReached,
    /// The [`Options::image_loader`] answered [`ImageLoad::Fail`] for an
    /// image of the document (or of a document embedded in it).
    ImageRefused,
    /// [`Options::interrupt`] fired.
    Interrupted,
    /// Under [`Options::strict_images`], an image of the document (or of a
    /// document embedded in it) could not be loaded or decoded, for this
    /// reason ([`Tree::image_report`] lists them without `strict_images`).
    ImageFailed(SkipReason),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ParsingFailed(m) => write!(f, "XML parsing failed: {m}"),
            Error::NotAnSvg => f.write_str("the root element is not <svg>"),
            Error::InvalidSize => f.write_str("the SVG has an invalid size"),
            Error::MalformedGzip => f.write_str("the compressed data is not valid gzip"),
            Error::ElementsLimitReached => f.write_str("the SVG exceeds the element limits"),
            Error::ImageRefused => f.write_str("an image of the SVG was refused"),
            Error::Interrupted => f.write_str("parsing was interrupted"),
            Error::ImageFailed(r) => write!(f, "an image of the SVG could not be read: {r:?}"),
        }
    }
}

impl std::error::Error for Error {}

/// Cooperative cancellation (see [`Options::interrupt`]): a flag the parser
/// and the renderer poll, so that another thread (a UI's cancel button, a
/// deadline) can stop a long parse or render.
///
/// ```
/// use std::sync::atomic::{AtomicBool, Ordering};
/// use std::sync::Arc;
///
/// let cancel = Arc::new(AtomicBool::new(false));
/// let interrupt = rusty_svgtree::Interrupt::from_flag(cancel.clone());
/// assert!(!interrupt.is_interrupted());
/// cancel.store(true, Ordering::Relaxed);
/// assert!(interrupt.is_interrupted());
///
/// // Or a deadline, checked by a closure:
/// let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
/// let _ = rusty_svgtree::Interrupt::new(move || std::time::Instant::now() >= deadline);
/// ```
#[derive(Clone)]
pub struct Interrupt(Arc<dyn Fn() -> bool + Send + Sync>);

impl Interrupt {
    /// An interrupt that fires once `f` returns `true`. `f` is called often
    /// (between elements and between rendered nodes), so it must be cheap.
    pub fn new(f: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        Interrupt(Arc::new(f))
    }

    /// An interrupt that fires once `flag` is set.
    pub fn from_flag(flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Interrupt::new(move || flag.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Whether it has fired.
    pub fn is_interrupted(&self) -> bool {
        (self.0)()
    }
}

impl std::fmt::Debug for Interrupt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Interrupt")
    }
}

/// Parse and render options.
#[derive(Clone, Debug)]
pub struct Options {
    /// Dots per inch for absolute units (`in`, `cm`, `mm`, `pt`, `pc`).
    pub dpi: f32,
    /// The default `font-size`, for `em`/`ex` units.
    pub font_size: f32,
    /// The default `font-family`.
    pub font_family: String,
    /// Where the fonts of text come from; with `None`, text is in the tree
    /// but draws nothing. Documents cannot load fonts.
    #[cfg(feature = "text")]
    pub fonts: Option<std::sync::Arc<dyn text::FontProvider>>,
    /// The size used when `width`/`height` are percentages without a
    /// `viewBox`.
    pub default_size: Size,
    /// Loads `<image>` and `feImage` references: linked files, URLs, and
    /// `data:` URIs under the application's rules (see [`ImageLoader`]).
    /// With `None`, only `data:` URIs are loaded.
    pub image_loader: Option<std::sync::Arc<dyn ImageLoader>>,
    /// Languages for `systemLanguage` matching.
    pub languages: Vec<String>,
    /// Maximum elements after `use` expansion. Bounds `use` amplification
    /// ("billion laughs" through references).
    pub max_nodes: usize,
    /// Maximum element nesting depth, counting `use` indirections (deeper is
    /// an error). Nesting through references (a mask in a mask) is held to
    /// the same depth: what is deeper is dropped. A document embedded as an
    /// image counts on top of the depth at which it is drawn: an image at
    /// depth 500 leaves its document 12 levels of a `max_depth` of 512.
    ///
    /// This bounds the stack. `rusty_xml` refuses deeper nesting while it
    /// parses (iteratively, so the parse itself takes no stack per level);
    /// building, converting, rendering, cloning and writing the tree then
    /// recurse at most `max_depth` levels, and dropping it takes no stack per
    /// level. [`Options::stack_size`] is the stack all of that needs on one
    /// thread. Measured on x86-64 Windows with rustc 1.95, the deepest
    /// documents took about 0.85 KiB per level in a release build (0.88 MiB
    /// at the default 1024, which fits a 1 MiB stack) and 1.7 KiB per level
    /// in a debug build (1.76 MiB at 1024).
    pub max_depth: u32,
    /// Largest embedded image decoded, in pixels: an image is charged its
    /// largest frame ([`ImageInfo::largest_frame`]), read from its headers
    /// before anything is decoded, and the decoder never allocates a larger
    /// one.
    pub max_image_pixels: u64,
    /// Decoded pixels of all the raster images of the document and of every
    /// document embedded in it together, each charged its largest frame
    /// once (per distinct reference) while parsing, before anything is
    /// decoded. An image past what is left is left out
    /// ([`SkipReason::OverBudget`]). Default 256 Mi.
    pub max_total_image_pixels: u64,
    /// Fail the parse with [`Error::ImageFailed`] when any image of the
    /// document (or of a document in it) cannot be loaded or decoded, for
    /// any reason but [`SkipReason::Refused`] (the loader's choice, or a
    /// reference that is not a `data:` URI without a loader; a loader that
    /// wants those to fail answers [`ImageLoad::Fail`]). Raster images are
    /// then decoded once while parsing to find out, and the pixels dropped.
    /// Default `false`: what is left out is in [`Tree::image_report`].
    pub strict_images: bool,
    /// Largest document `width x height` accepted, in pixels; by default any
    /// (a parsed document allocates nothing for its size, and `render` draws
    /// at the size of the caller's pixmap). Set it to reject documents too
    /// large for a caller that renders them at their own size.
    pub max_canvas_pixels: u64,
    /// Largest decompressed size of an svgz document, in bytes.
    pub max_svgz_bytes: u64,
    /// Cap on bytes held at once by the render's buffers. Every one of
    /// them is counted while it is alive:
    ///
    /// - a layer per isolated group (opacity, blend mode, clip path, mask,
    ///   filter, isolation), clamped to `(-2w, -2h, 5w, 5h)` of the target
    ///   (`w x h` pixels), and the copy a layer's content may be composited
    ///   from;
    /// - for a clip path, a layer-sized RGBA scratch and a 1-byte mask, per
    ///   link of a clip-path chain and per clip child with a clip path of
    ///   its own;
    /// - for a mask, a layer-sized RGBA scratch and two 1-byte masks, per
    ///   link of a mask chain;
    /// - for a filter, every result alive at once plus four scratch pixmaps,
    ///   all at the layer's size (filter regions are clamped to the layer,
    ///   as browsers do), reserved when the filter starts; an `feImage`
    ///   draws into one of them;
    /// - a pattern tile of `width x height x scale` (at most four times the
    ///   target);
    /// - a pixmap the size of the current layer for each SVG document
    ///   embedded as an image (one per level of documents in documents, all
    ///   alive at once);
    /// - a decoded raster image, its largest frame, while it is drawn.
    ///
    /// What would exceed it is skipped and reported ([`render_report`]);
    /// [`Tree::render_cost`] gives the number before rendering. These buffers
    /// are allocated fallibly (a failed allocation is skipped and reported
    /// like the cap) or, for the copies made inside filters and from masks,
    /// only after their bytes are reserved here; the rasteriser's own
    /// scratch grows with a path's size, which the document limits bound.
    pub max_layer_bytes: u64,
    /// Cap on filter work per `render` call, in pixel operations (a blur
    /// costs about 10 per pixel, a convolution its kernel's size, a
    /// turbulence 16 per octave; every primitive costs at least a few
    /// thousand). A filter past it leaves its element undrawn.
    pub max_filter_work: u64,
    /// Most clip paths and masks applied at once while rendering: the links
    /// of a clip-path chain (a clip path on a clip path) and of a mask chain,
    /// and clip-path children with clip paths of their own, each of which
    /// holds a layer-sized scratch buffer. A group whose chain is longer is
    /// not drawn; a link past it clips everything. Default 16.
    pub max_clip_chain: u32,
    /// Most pattern tiles rendered at once (a pattern whose content is
    /// painted with a pattern, and so on). A paint past it is not drawn.
    /// Default 8.
    pub max_pattern_depth: u32,
    /// Most primitives in one filter; a filter with more leaves its element
    /// undrawn (all of a filter's results may be alive until it ends).
    /// Default 64.
    pub max_filter_primitives: u32,
    /// Polled while parsing (by `rusty_xml` during the XML parse, then
    /// between elements while the tree is built) and while rendering
    /// (between nodes and between filter primitives). Once it fires, a parse
    /// fails with [`Error::Interrupted`] and a render stops drawing (what it
    /// drew so far stays in the pixmap). The tree keeps it for its renders;
    /// [`Tree::set_interrupt`] replaces it. `None` (the default): never.
    pub interrupt: Option<Interrupt>,
}

impl Options {
    /// The stack a thread needs to parse, render, clone, write and drop any
    /// document under these options: `128 KiB + max_depth x 1 KiB` in a
    /// release build (1.125 MiB at the default depth), `128 KiB + max_depth x
    /// 2 KiB` in a build with debug assertions (2.125 MiB). About 20% above
    /// what the deepest documents measured (see [`Options::max_depth`]); the
    /// crate's tests run a `max_depth` document of every shape on a thread
    /// with exactly this stack. Spawn the worker with it:
    ///
    /// ```
    /// let opt = rusty_svgtree::Options::default();
    /// let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="9" height="9"/>"#;
    /// let worker = std::thread::Builder::new().stack_size(opt.stack_size());
    /// let tree = worker
    ///     .spawn(move || rusty_svgtree::Tree::from_str(svg, &opt).map(|t| t.size()))
    ///     .unwrap()
    ///     .join()
    ///     .unwrap();
    /// assert!(tree.is_ok());
    /// ```
    ///
    /// Where there are no threads (wasm), keep `max_depth` low enough that
    /// this fits the stack there is (a wasm32 module's stack is 1 MiB by
    /// default: `max_depth` 896 in a release build).
    pub fn stack_size(&self) -> usize {
        let per_level: usize = if cfg!(debug_assertions) { 2048 } else { 1024 };
        let depth = usize::try_from(self.max_depth).unwrap_or(usize::MAX);
        (128usize << 10).saturating_add(depth.saturating_mul(per_level))
    }
}

impl Default for Options {
    fn default() -> Self {
        Options {
            dpi: 96.0,
            font_size: 12.0,
            font_family: "Times New Roman".to_string(),
            #[cfg(feature = "text")]
            fonts: None,
            default_size: Size::from_wh(100.0, 100.0).unwrap_or_else(|| unreachable!()),
            image_loader: None,
            languages: vec!["en".to_string()],
            max_nodes: 500_000,
            max_depth: 1024,
            max_image_pixels: 64 * 1024 * 1024,
            max_total_image_pixels: 256 * 1024 * 1024,
            strict_images: false,
            max_canvas_pixels: u64::MAX,
            max_svgz_bytes: 1 << 28,
            max_layer_bytes: 1 << 30,
            max_filter_work: 1 << 33,
            max_clip_chain: 16,
            max_pattern_depth: 8,
            max_filter_primitives: 64,
            interrupt: None,
        }
    }
}

/// What was left out of a tree, so that a caller can say so or fall back.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub struct Skipped {
    /// `<text>` elements that draw nothing: there are no fonts, or a limit
    /// was reached. (They are in the tree.)
    pub text: usize,
    /// `<image>` and `feImage` references that were not loaded: not a
    /// `data:` URI, not a supported format, broken, or past a limit (one per
    /// use; [`Tree::image_report`] says which and why).
    pub images: usize,
    /// Elements dropped because a conversion limit was reached.
    pub over_limit: usize,
}

impl Skipped {
    /// Whether nothing was left out.
    pub fn is_empty(&self) -> bool {
        *self == Skipped::default()
    }
}

/// A parsed SVG document.
#[derive(Clone, Debug)]
pub struct Tree {
    size: Size,
    root: Group,
    skipped: Skipped,
    /// The elements of the document, `use` expanded.
    node_count: usize,
    /// The deepest conversion depth reached (what the renderer recurses
    /// through, `use` and references included).
    pub(crate) depth: u32,
    /// The images left out, nested documents' included.
    image_report: Vec<SkippedImage>,
    limits: render::Limits,
    interrupt: Option<Interrupt>,
    /// The shared definitions, each once.
    resources: tree::Resources,
    /// The provider the text was laid out with.
    #[cfg(feature = "text")]
    fonts: Option<std::sync::Arc<dyn text::FontProvider>>,
}

impl Tree {
    /// Parses SVG bytes (UTF-8 or any encoding `rusty_xml` detects), or
    /// gzip-compressed ones (svgz).
    pub fn from_data(data: &[u8], opt: &Options) -> Result<Tree, Error> {
        let mut limits = image::Nested {
            depth: 0,
            outer_depth: 0,
            nodes_left: opt.max_nodes,
            failed: false,
            pixels_left: opt.max_total_image_pixels,
            strict_failure: None,
        };
        Tree::parse(data, opt, &mut limits)
    }

    /// `limits` is what is left of the limits shared with the documents
    /// around this one; what it uses is taken from them.
    pub(crate) fn parse(
        data: &[u8],
        opt: &Options,
        limits: &mut image::Nested,
    ) -> Result<Tree, Error> {
        if data.starts_with(&[0x1f, 0x8b]) {
            #[cfg(feature = "svgz")]
            {
                let data = image::gunzip(data, opt.max_svgz_bytes).ok_or(Error::MalformedGzip)?;
                return Tree::parse_xml(&data, opt, limits);
            }
            #[cfg(not(feature = "svgz"))]
            return Err(Error::MalformedGzip);
        }
        Tree::parse_xml(data, opt, limits)
    }

    fn parse_xml(data: &[u8], opt: &Options, limits: &mut image::Nested) -> Result<Tree, Error> {
        // What the documents around this one left of the depth limit.
        let max_depth = opt.max_depth.saturating_sub(limits.outer_depth);
        if max_depth == 0 {
            return Err(Error::ElementsLimitReached);
        }
        let xml = svgtree::parse_xml(data, opt, max_depth)?;
        // The document borrows its attribute values from the XML DOM, which
        // therefore lives until the conversion is done.
        let doc = svgtree::build(
            &xml,
            svgtree::Limits {
                max_nodes: limits.nodes_left,
                max_depth,
            },
        )?;
        let node_count = doc.len();
        limits.nodes_left = limits.nodes_left.saturating_sub(node_count);
        let converted = convert::convert_doc(&doc, opt, limits)?;
        if limits.failed {
            return Err(Error::ImageRefused);
        }
        if let Some(r) = limits.strict_failure {
            return Err(Error::ImageFailed(r));
        }
        if interrupted(opt) {
            return Err(Error::Interrupted);
        }
        drop(doc);
        drop(xml);
        let s = converted.size;
        if f64::from(s.width()) * f64::from(s.height()) > opt.max_canvas_pixels as f64 {
            return Err(Error::InvalidSize);
        }
        let resources = tree::Resources::collect(&converted.root);
        Ok(Tree {
            size: s,
            image_report: converted.image_report,
            depth: converted.depth,
            resources,
            interrupt: opt.interrupt.clone(),
            root: converted.root,
            skipped: converted.skipped,
            node_count,
            limits: render::Limits::new(opt),
            #[cfg(feature = "text")]
            fonts: opt.fonts.clone(),
        })
    }

    /// Parses an SVG string.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str, opt: &Options) -> Result<Tree, Error> {
        Tree::from_data(text.as_bytes(), opt)
    }

    /// The canvas size in user units (after `viewBox` resolution).
    pub fn size(&self) -> Size {
        self.size
    }

    /// What the document has that the tree does not.
    pub fn skipped(&self) -> Skipped {
        self.skipped
    }

    /// Each image reference that was left out while parsing, and why, in the
    /// order met; those of documents embedded as images too (with their
    /// depth). One entry per distinct reference (a `use` copy shares its
    /// original's), plus one for each use of an embedded document that was
    /// too deep where it was drawn; at most 4096 entries. An image that loads
    /// but turns out broken when it is decoded at render time is not here,
    /// unless [`Options::strict_images`] decoded it while parsing.
    pub fn image_report(&self) -> &[SkippedImage] {
        &self.image_report
    }

    /// The tree as SVG, with every style resolved. It parses to a tree that
    /// draws the same (a filter function becomes a `<filter>`, which has a
    /// region).
    pub fn to_svg_string(&self, opt: &WriteOptions) -> String {
        writer::write(self, opt)
    }

    /// The first node with an id, in paint order (also inside groups, not in
    /// clip paths, masks or patterns).
    pub fn node_by_id(&self, id: &str) -> Option<&Node> {
        if id.is_empty() {
            return None;
        }
        let mut stack: Vec<&Node> = self.root.children.iter().rev().collect();
        while let Some(n) = stack.pop() {
            if n.id() == id {
                return Some(n);
            }
            if let Node::Group(g) = n {
                stack.extend(g.children.iter().rev());
            }
        }
        None
    }

    /// The root group.
    pub fn root(&self) -> &Group {
        &self.root
    }

    /// Every clip path the tree uses, each once (also those used inside clip
    /// paths, masks, patterns, `feImage` contents and text; not those of
    /// embedded SVG images, which have their own lists). A definition used
    /// by many elements is one `Arc` here and at every use, so
    /// [`Arc::ptr_eq`] identifies it. A definition resolved per use (in
    /// `objectBoundingBox` units) is one entry per resolution.
    pub fn clip_paths(&self) -> &[Arc<ClipPath>] {
        &self.resources.clip_paths
    }

    /// Every mask, each once (see [`Tree::clip_paths`]).
    pub fn masks(&self) -> &[Arc<Mask>] {
        &self.resources.masks
    }

    /// Every pattern, each once (see [`Tree::clip_paths`]).
    pub fn patterns(&self) -> &[Arc<Pattern>] {
        &self.resources.patterns
    }

    /// Every filter, each once (see [`Tree::clip_paths`]).
    pub fn filters(&self) -> &[Arc<filter::Filter>] {
        &self.resources.filters
    }

    /// Every linear gradient, each once (see [`Tree::clip_paths`]).
    pub fn linear_gradients(&self) -> &[Arc<LinearGradient>] {
        &self.resources.linear_gradients
    }

    /// Every radial gradient, each once (see [`Tree::clip_paths`]).
    pub fn radial_gradients(&self) -> &[Arc<RadialGradient>] {
        &self.resources.radial_gradients
    }

    /// Replaces the interrupt the tree's renders poll (see
    /// [`Options::interrupt`]).
    pub fn set_interrupt(&mut self, interrupt: Option<Interrupt>) {
        self.interrupt = interrupt;
    }

    /// The font provider the tree's text was laid out with
    /// ([`Options::fonts`]): the one the [`FontId`](text::FontId)s of
    /// [`Text::glyph_runs`](text::Text::glyph_runs) belong to.
    #[cfg(feature = "text")]
    pub fn fonts(&self) -> Option<&std::sync::Arc<dyn text::FontProvider>> {
        self.fonts.as_ref()
    }
}

/// Whether the caller's interrupt has fired.
pub(crate) fn interrupted(opt: &Options) -> bool {
    opt.interrupt
        .as_ref()
        .is_some_and(Interrupt::is_interrupted)
}

/// What a render left undrawn because of a limit, and what it used (see
/// [`render_report`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub struct RenderReport {
    /// Group layers, clip and mask scratch that were not drawn: past
    /// [`Options::max_layer_bytes`] or [`Options::max_clip_chain`], or the
    /// allocation failed. (A clip or mask that cannot be applied hides what
    /// it clips.)
    pub skipped_layers: usize,
    /// Filters that left their element undrawn: past
    /// [`Options::max_filter_work`], [`Options::max_filter_primitives`] or
    /// the layer budget.
    pub skipped_filters: usize,
    /// Pattern paints not drawn: a tile larger than four times the canvas,
    /// past [`Options::max_pattern_depth`] or the layer budget.
    pub skipped_paints: usize,
    /// Images not drawn: broken, past [`Options::max_image_pixels`], or no
    /// room in the layer budget for their pixels (or, for an embedded
    /// document, for its scratch pixmap).
    pub skipped_images: usize,
    /// [`Options::interrupt`] stopped the render.
    pub interrupted: bool,
    /// The most bytes held at once by the buffers [`Options::max_layer_bytes`]
    /// counts.
    pub peak_layer_bytes: u64,
    /// Filter work done, in pixel operations.
    pub filter_work: u64,
}

impl RenderReport {
    /// Whether everything was drawn.
    pub fn is_complete(&self) -> bool {
        self.skipped_layers == 0
            && self.skipped_filters == 0
            && self.skipped_paints == 0
            && self.skipped_images == 0
            && !self.interrupted
    }
}

/// What a render would cost (see [`Tree::render_cost`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub struct RenderCost {
    /// Filter work, in pixel operations (compare with
    /// [`Options::max_filter_work`]).
    pub filter_work: u64,
    /// The most bytes the render would hold at once in the buffers
    /// [`Options::max_layer_bytes`] counts, with no cap (compare with
    /// `max_layer_bytes`). An upper bound: a layer that comes out blank
    /// skips its clip and mask.
    pub peak_layer_bytes: u64,
    /// The walk hit its own bound on nodes visited or depth: the numbers are
    /// a lower bound, and the document is better refused.
    pub too_complex: bool,
}

impl Tree {
    /// The cost of `render(self, transform, pixmap)` on a `width x height`
    /// pixmap, without allocating or drawing: a linear walk with the
    /// accounting the renderer uses (the same layer rectangles, scratch,
    /// caps and filter work; shared definitions priced per use, as drawn).
    /// A caller can refuse before allocating its pixmap, or say why.
    pub fn render_cost(&self, transform: Transform, width: u32, height: u32) -> RenderCost {
        let Some(mut walk) =
            cost::Walk::new(width, height, self.limits, self.depth.saturating_add(64))
        else {
            return RenderCost::default();
        };
        walk.nodes(&self.root.children, transform, (width, height));
        RenderCost {
            filter_work: walk.work,
            peak_layer_bytes: walk.peak,
            too_complex: walk.too_complex,
        }
    }
}

/// [`render`] (with `node` `None`) or [`render_node`], reporting what the
/// limits left undrawn and what the render used.
pub fn render_report(
    tree: &Tree,
    node: Option<&Node>,
    transform: Transform,
    pixmap: &mut PixmapMut,
) -> RenderReport {
    let Some(mut ctx) = render::Context::new(
        pixmap.width(),
        pixmap.height(),
        tree.limits,
        tree.interrupt.clone(),
    ) else {
        return RenderReport::default();
    };
    match node {
        Some(n) => render::render_nodes(std::slice::from_ref(n), &mut ctx, transform, pixmap),
        None => render::render_nodes(&tree.root.children, &mut ctx, transform, pixmap),
    }
    let mut report = ctx.report;
    report.interrupted = ctx.interrupted;
    report
}

/// Renders `tree` onto `pixmap` with `transform` applied to the canvas.
pub fn render(tree: &Tree, transform: Transform, pixmap: &mut PixmapMut) {
    render_report(tree, None, transform, pixmap);
}

/// Renders one node of `tree` (or of a tree inside it: a clip path's, a
/// mask's, a pattern's or an embedded document's) onto `pixmap`, with the
/// limits `tree` was parsed with. As `resvg::render_node`: the node's own
/// transform, opacity, blend mode, clip path, mask and filters apply, its
/// parents' do not, and `transform` maps the parent's coordinates to the
/// pixmap.
///
/// To rasterise a filtered group at scale `s` (a PDF writer drawing what it
/// cannot express): take its [`Group::layer_bounding_box`] through its
/// [`Group::transform`], size a pixmap to that box times `s`, and render
/// with `Transform::from_scale(s, s).pre_translate(-box.x(), -box.y())`.
pub fn render_node(tree: &Tree, node: &Node, transform: Transform, pixmap: &mut PixmapMut) {
    render_report(tree, Some(node), transform, pixmap);
}
