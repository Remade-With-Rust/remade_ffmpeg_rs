//! The simplified render tree (usvg-shaped): groups, paths and images, with
//! every style resolved, every length in user units and every paint server in
//! user space.

use std::sync::Arc;

use rusty_raster::{
    BlendMode, FillRule, FilterQuality, LineCap, LineJoin, MaskType, NonZeroRect, Rect, Size,
    SpreadMode, Transform,
};

use crate::filter::Filter;
use crate::text::Text;

/// A node of the render tree.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Node {
    /// A group (possibly isolated: opacity, clip, mask, blend).
    Group(Box<Group>),
    /// A filled and/or stroked path.
    Path(Box<Path>),
    /// An embedded image.
    Image(Box<Image>),
    /// Text.
    Text(Box<Text>),
}

impl Node {
    /// The fill bounding box in the parent's coordinates (group transforms
    /// are not applied).
    pub fn bounding_box(&self) -> Option<Rect> {
        match self {
            Node::Group(g) => g.bounding_box,
            Node::Path(p) => Some(p.bounding_box),
            Node::Image(i) => i.size.to_rect(0.0, 0.0),
            Node::Text(t) => t.bounding_box,
        }
    }

    /// The same with strokes.
    pub fn stroke_bounding_box(&self) -> Option<Rect> {
        match self {
            Node::Group(g) => g.stroke_bounding_box,
            Node::Path(p) => Some(p.stroke_bounding_box),
            Node::Image(i) => i.size.to_rect(0.0, 0.0),
            Node::Text(t) => t.stroke_bounding_box,
        }
    }

    /// The element id, empty if it has none (and for content made by a
    /// marker).
    pub fn id(&self) -> &str {
        match self {
            Node::Group(g) => &g.id,
            Node::Path(p) => &p.id,
            Node::Image(i) => &i.id,
            Node::Text(t) => &t.id,
        }
    }

    /// The node's transform relative to the root (of the tree, or of the
    /// clip path, mask, pattern or `feImage` it is in), for every kind of
    /// node. A group's includes its own [`Group::transform`]; a path, image
    /// or text is drawn in its parent group's coordinates, so theirs is the
    /// parent's. An image is drawn at `0,0` at its intrinsic
    /// [`Image::size`], so this maps its pixels (or an SVG image's user
    /// units) to the root.
    pub fn abs_transform(&self) -> Transform {
        match self {
            Node::Group(g) => g.abs_transform,
            Node::Path(p) => p.abs_transform,
            Node::Image(i) => i.abs_transform,
            Node::Text(t) => t.abs_transform,
        }
    }

    /// Calls `f` with every root the node draws through without owning it,
    /// in drawing order: for a group, the `feImage` contents of its filters
    /// (filters are applied first), then every link of its clip-path chain
    /// (the clip path, the clip path on that clip path, and so on), then
    /// every link of its mask chain; for a path, the patterns of its fill
    /// and stroke, in its paint order; for an image, an embedded SVG
    /// document; for text, its laid-out outlines.
    ///
    /// The roots are not walked: a walker that wants every node calls this
    /// again on the nodes of each root (see [`SubRoot::root`]). A shared
    /// definition is passed once per use; [`Arc::ptr_eq`] on the
    /// [`Tree`](crate::Tree) resource lists tells uses of one definition
    /// apart from copies.
    pub fn subroots<'a>(&'a self, mut f: impl FnMut(SubRoot<'a>)) {
        match self {
            Node::Group(g) => {
                for filter in &g.filters {
                    for p in &filter.primitives {
                        if let crate::filter::Kind::Image(i) = &p.kind {
                            f(SubRoot::FilterImage(i));
                        }
                    }
                }
                let mut clip = g.clip_path.as_deref();
                while let Some(c) = clip {
                    f(SubRoot::ClipPath(c));
                    clip = c.clip_path.as_deref();
                }
                let mut mask = g.mask.as_deref();
                while let Some(m) = mask {
                    f(SubRoot::Mask(m));
                    mask = m.mask.as_deref();
                }
            }
            Node::Path(p) => {
                let fill = p.fill.as_ref().map(|f| &f.paint);
                let stroke = p.stroke.as_ref().map(|s| &s.paint);
                let order = match p.paint_order {
                    PaintOrder::FillAndStroke => [fill, stroke],
                    PaintOrder::StrokeAndFill => [stroke, fill],
                };
                for paint in order.into_iter().flatten() {
                    if let Paint::Pattern(pat) = paint {
                        f(SubRoot::Pattern(pat));
                    }
                }
            }
            Node::Image(i) => {
                if let ImageKind::Svg(tree) = &i.kind {
                    f(SubRoot::SvgImage(tree));
                }
            }
            Node::Text(t) => {
                if let Some(g) = t.flattened.as_deref() {
                    f(SubRoot::TextOutline(g));
                }
            }
        }
    }

    /// Whether dropping the node may drop groups (and so recurse).
    fn holds_groups(&self) -> bool {
        match self {
            Node::Group(_) => true,
            Node::Path(p) => [
                p.fill.as_ref().map(|f| &f.paint),
                p.stroke.as_ref().map(|s| &s.paint),
            ]
            .into_iter()
            .flatten()
            .any(|p| matches!(p, Paint::Pattern(_))),
            Node::Text(t) => t.flattened.is_some(),
            Node::Image(_) => false,
        }
    }

    /// Whether the node is in the tree but has nothing to draw (text that
    /// was not laid out).
    pub(crate) fn is_inert(&self) -> bool {
        matches!(self, Node::Text(t) if t.flattened.is_none())
    }
}

/// A root a node draws through without owning it (see [`Node::subroots`]).
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SubRoot<'a> {
    /// A clip path (one link of a clip-path chain).
    ClipPath(&'a ClipPath),
    /// A mask (one link of a mask chain).
    Mask(&'a Mask),
    /// The pattern a fill or stroke paints with.
    Pattern(&'a Pattern),
    /// The content of an `feImage` primitive.
    FilterImage(&'a crate::filter::Image),
    /// An SVG document embedded as an image. Its nodes' transforms are
    /// relative to its own root; its resources are in its own lists.
    SvgImage(&'a crate::Tree),
    /// The paths (and colour-glyph images) a laid-out text draws:
    /// [`Text::flattened`](crate::text::Text::flattened).
    TextOutline(&'a Group),
}

impl<'a> SubRoot<'a> {
    /// The group of nodes this root draws.
    pub fn root(&self) -> &'a Group {
        match *self {
            SubRoot::ClipPath(c) => &c.root,
            SubRoot::Mask(m) => &m.root,
            SubRoot::Pattern(p) => &p.root,
            SubRoot::FilterImage(i) => &i.root,
            SubRoot::SvgImage(t) => t.root(),
            SubRoot::TextOutline(g) => g,
        }
    }
}

/// The shared definitions of a tree, each once (see
/// [`Tree::clip_paths`](crate::Tree::clip_paths)).
#[derive(Clone, Debug, Default)]
pub(crate) struct Resources {
    pub clip_paths: Vec<Arc<ClipPath>>,
    pub masks: Vec<Arc<Mask>>,
    pub patterns: Vec<Arc<Pattern>>,
    pub filters: Vec<Arc<Filter>>,
    pub linear_gradients: Vec<Arc<LinearGradient>>,
    pub radial_gradients: Vec<Arc<RadialGradient>>,
}

impl Resources {
    /// Collects every definition reachable from `root` (inside clip paths,
    /// masks, patterns, `feImage` contents and text outlines too, not inside
    /// embedded documents), once each, in the order a pre-order walk meets
    /// them. Iterative: the stack does not grow with the tree's depth.
    pub(crate) fn collect(root: &Group) -> Resources {
        use std::collections::HashSet;
        fn first<T>(seen: &mut HashSet<usize>, a: &Arc<T>) -> bool {
            seen.insert(Arc::as_ptr(a) as *const () as usize)
        }
        fn paint<'a>(
            p: &'a Paint,
            r: &mut Resources,
            seen: &mut HashSet<usize>,
            later: &mut Vec<&'a Group>,
        ) {
            match p {
                Paint::Color(_) => {}
                Paint::LinearGradient(g) => {
                    if first(seen, g) {
                        r.linear_gradients.push(g.clone());
                    }
                }
                Paint::RadialGradient(g) => {
                    if first(seen, g) {
                        r.radial_gradients.push(g.clone());
                    }
                }
                Paint::Pattern(pat) => {
                    if first(seen, pat) {
                        r.patterns.push(pat.clone());
                        later.push(&pat.root);
                    }
                }
            }
        }
        let mut r = Resources::default();
        let mut seen = HashSet::new();
        let mut stack: Vec<&Group> = vec![root];
        while let Some(g) = stack.pop() {
            let mut later: Vec<&Group> = Vec::new();
            for filter in &g.filters {
                if first(&mut seen, filter) {
                    r.filters.push(filter.clone());
                    for p in &filter.primitives {
                        if let crate::filter::Kind::Image(i) = &p.kind {
                            later.push(&i.root);
                        }
                    }
                }
            }
            let mut clip = g.clip_path.as_ref();
            while let Some(c) = clip {
                if first(&mut seen, c) {
                    r.clip_paths.push(c.clone());
                    later.push(&c.root);
                }
                clip = c.clip_path.as_ref();
            }
            let mut mask = g.mask.as_ref();
            while let Some(m) = mask {
                if first(&mut seen, m) {
                    r.masks.push(m.clone());
                    later.push(&m.root);
                }
                mask = m.mask.as_ref();
            }
            for child in &g.children {
                match child {
                    Node::Group(c) => later.push(c),
                    Node::Path(p) => {
                        for pt in [
                            p.fill.as_ref().map(|f| &f.paint),
                            p.stroke.as_ref().map(|s| &s.paint),
                        ]
                        .into_iter()
                        .flatten()
                        {
                            paint(pt, &mut r, &mut seen, &mut later);
                        }
                    }
                    Node::Image(_) => {}
                    Node::Text(t) => {
                        for span in t.chunks.iter().flat_map(|c| &c.spans) {
                            for pt in [
                                span.fill.as_ref().map(|f| &f.paint),
                                span.stroke.as_ref().map(|s| &s.paint),
                            ]
                            .into_iter()
                            .flatten()
                            {
                                paint(pt, &mut r, &mut seen, &mut later);
                            }
                        }
                        if let Some(f) = t.flattened.as_deref() {
                            later.push(f);
                        }
                    }
                }
            }
            // Pre-order: the first found is walked first.
            stack.extend(later.into_iter().rev());
        }
        r
    }
}

/// A group of nodes.
#[derive(Clone, Debug)]
pub struct Group {
    pub(crate) id: String,
    pub(crate) transform: Transform,
    pub(crate) abs_transform: Transform,
    /// Content painted with `context-fill` / `context-stroke` takes this
    /// group's box and coordinates (a `use`).
    pub(crate) is_context: bool,
    pub(crate) opacity: f32,
    pub(crate) blend_mode: BlendMode,
    pub(crate) isolate: bool,
    pub(crate) clip_path: Option<Arc<ClipPath>>,
    pub(crate) mask: Option<Arc<Mask>>,
    pub(crate) filters: Vec<Arc<Filter>>,
    pub(crate) children: Children,
    pub(crate) bounding_box: Option<Rect>,
    pub(crate) stroke_bounding_box: Option<Rect>,
    pub(crate) layer_bounding_box: NonZeroRect,
}

/// A group's children. Dropping them takes no stack per level of nesting:
/// the nodes are taken apart on a heap stack, through the groups, text
/// outlines and the clip paths, masks, patterns and `feImage` contents only
/// they hold. (An embedded document is a `Tree`, whose root group's children
/// drop the same way.) Derefs to the `Vec`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Children(pub(crate) Vec<Node>);

impl std::ops::Deref for Children {
    type Target = Vec<Node>;
    fn deref(&self) -> &Vec<Node> {
        &self.0
    }
}

impl std::ops::DerefMut for Children {
    fn deref_mut(&mut self) -> &mut Vec<Node> {
        &mut self.0
    }
}

impl From<Vec<Node>> for Children {
    fn from(v: Vec<Node>) -> Self {
        Children(v)
    }
}

impl<'a> IntoIterator for &'a Children {
    type Item = &'a Node;
    type IntoIter = std::slice::Iter<'a, Node>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a mut Children {
    type Item = &'a mut Node;
    type IntoIter = std::slice::IterMut<'a, Node>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}

impl Drop for Children {
    fn drop(&mut self) {
        // Leaves only: nothing nested to take apart (the common case).
        if self.0.iter().all(|n| !n.holds_groups()) {
            return;
        }
        let mut stack = std::mem::take(&mut self.0);
        while let Some(node) = stack.pop() {
            match node {
                Node::Group(mut g) => {
                    stack.append(&mut g.children.0);
                    take_refs(&mut g, &mut stack);
                    // `g` drops here with nothing nested left in it.
                }
                Node::Path(mut p) => {
                    for paint in [
                        p.fill.take().map(|f| f.paint),
                        p.stroke.take().map(|s| s.paint),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        if let Paint::Pattern(pat) = paint {
                            if let Some(mut pat) = Arc::into_inner(pat) {
                                stack.append(&mut pat.root.children.0);
                                take_refs(&mut pat.root, &mut stack);
                            }
                        }
                    }
                }
                Node::Text(mut t) => {
                    if let Some(mut f) = t.flattened.take() {
                        stack.append(&mut f.children.0);
                        take_refs(&mut f, &mut stack);
                    }
                }
                Node::Image(_) => {}
            }
        }
    }
}

/// Moves what only `g`'s clip path, mask and filters hold onto `stack`.
fn take_refs(g: &mut Group, stack: &mut Vec<Node>) {
    let mut clip = g.clip_path.take();
    while let Some(c) = clip.and_then(Arc::into_inner) {
        let mut c = c;
        stack.append(&mut c.root.children.0);
        take_refs(&mut c.root, stack);
        clip = c.clip_path.take();
    }
    let mut mask = g.mask.take();
    while let Some(m) = mask.and_then(Arc::into_inner) {
        let mut m = m;
        stack.append(&mut m.root.children.0);
        take_refs(&mut m.root, stack);
        mask = m.mask.take();
    }
    for f in std::mem::take(&mut g.filters) {
        if let Some(mut f) = Arc::into_inner(f) {
            for p in &mut f.primitives {
                if let crate::filter::Kind::Image(i) = &mut p.kind {
                    stack.append(&mut i.root.children.0);
                }
            }
        }
    }
}

impl Default for Group {
    fn default() -> Self {
        Group {
            id: String::new(),
            transform: Transform::identity(),
            abs_transform: Transform::identity(),
            is_context: false,
            opacity: 1.0,
            blend_mode: BlendMode::SourceOver,
            isolate: false,
            clip_path: None,
            mask: None,
            filters: Vec::new(),
            children: Children::default(),
            bounding_box: None,
            stroke_bounding_box: None,
            layer_bounding_box: unit_rect(),
        }
    }
}

pub(crate) fn unit_rect() -> NonZeroRect {
    // 0,0,1,1 is a valid non-zero rect; `from_xywh` cannot fail here.
    NonZeroRect::from_xywh(0.0, 0.0, 1.0, 1.0).unwrap_or_else(|| unreachable!())
}

/// Expands an optional rect by another.
fn expand(a: Option<Rect>, b: Option<Rect>) -> Option<Rect> {
    match (a, b) {
        (Some(a), Some(b)) => Rect::from_ltrb(
            a.left().min(b.left()),
            a.top().min(b.top()),
            a.right().max(b.right()),
            a.bottom().max(b.bottom()),
        ),
        (Some(a), None) => Some(a),
        (None, b) => b,
    }
}

impl Group {
    /// The element id, of a `g`, `use`, `svg` or an image's group; else
    /// empty.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Whether there is anything to draw.
    pub(crate) fn has_content(&self) -> bool {
        self.children.iter().any(|c| !c.is_inert())
    }

    /// The fill box of the children, in the group's coordinates.
    pub fn bounding_box(&self) -> Option<Rect> {
        self.bounding_box
    }

    /// The stroke box of the children, in the group's coordinates.
    pub fn stroke_bounding_box(&self) -> Option<Rect> {
        self.stroke_bounding_box
    }

    /// The box of what the group draws, filters included, in the group's
    /// coordinates.
    pub fn layer_bounding_box(&self) -> NonZeroRect {
        self.layer_bounding_box
    }

    /// Whether the group is isolated of itself (`isolation: isolate`).
    pub fn isolate(&self) -> bool {
        self.isolate
    }

    /// The group's transform relative to its parent.
    pub fn transform(&self) -> Transform {
        self.transform
    }

    /// The group's transform relative to the root (of the tree, or of the
    /// clip path, mask, pattern or `feImage` the group is in).
    pub fn abs_transform(&self) -> Transform {
        self.abs_transform
    }

    /// Group opacity, `0..=1`.
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// The blend mode used to composite the group.
    pub fn blend_mode(&self) -> BlendMode {
        self.blend_mode
    }

    /// The clip path, if any.
    pub fn clip_path(&self) -> Option<&ClipPath> {
        self.clip_path.as_deref()
    }

    /// The mask, if any.
    pub fn mask(&self) -> Option<&Mask> {
        self.mask.as_deref()
    }

    /// The filters, applied in order before the clip path and mask.
    pub fn filters(&self) -> &[Arc<Filter>] {
        &self.filters
    }

    /// Child nodes, in paint order.
    pub fn children(&self) -> &[Node] {
        &self.children
    }

    /// Whether the group is rendered into its own layer.
    pub fn should_isolate(&self) -> bool {
        self.isolate
            || self.opacity != 1.0
            || self.clip_path.is_some()
            || self.mask.is_some()
            || !self.filters.is_empty()
            || self.blend_mode != BlendMode::SourceOver
    }

    /// The union of the children's fill boxes (the `objectBoundingBox`).
    pub(crate) fn calculate_object_bbox(&self) -> Option<NonZeroRect> {
        let mut bbox = None;
        for child in &self.children {
            let mut c = child.bounding_box();
            if let (Node::Group(g), Some(r)) = (child, c) {
                if let Some(t) = r.transform(g.transform) {
                    c = Some(t);
                }
            }
            bbox = expand(bbox, c);
        }
        bbox.and_then(|r| r.to_non_zero_rect())
    }

    /// Computes the fill, stroke and layer boxes, as usvg does.
    pub(crate) fn calculate_bounding_boxes(&mut self) {
        let mut bbox = None;
        let mut stroke_bbox = None;
        let mut layer_bbox = None;
        for child in &self.children {
            let tr = |r: Option<Rect>| -> Option<Rect> {
                if let (Node::Group(g), Some(r)) = (child, r) {
                    return r.transform(g.transform).or(Some(r));
                }
                r
            };
            bbox = expand(bbox, tr(child.bounding_box()));
            stroke_bbox = expand(stroke_bbox, tr(child.stroke_bounding_box()));
            if let Node::Group(g) = child {
                if let Some(r) = g.layer_bounding_box.transform(g.transform) {
                    layer_bbox = expand(layer_bbox, Some(r.to_rect()));
                }
            } else {
                layer_bbox = expand(layer_bbox, child.stroke_bounding_box());
            }
        }
        if bbox.is_some() {
            self.bounding_box = bbox;
            self.stroke_bounding_box = stroke_bbox;
        }
        // The filter regions take the place of the content's box.
        let filter_bbox = self
            .filters
            .iter()
            .fold(None, |b, f| expand(b, Some(f.rect.to_rect())));
        if let Some(r) = filter_bbox
            .or(layer_bbox)
            .and_then(|r| r.to_non_zero_rect())
        {
            self.layer_bounding_box = r;
        }
    }
}

/// How the fill and stroke of a path are ordered.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum PaintOrder {
    /// Fill first (the default).
    #[default]
    FillAndStroke,
    /// Stroke first.
    StrokeAndFill,
}

/// A path with resolved paint.
#[derive(Clone, Debug)]
pub struct Path {
    pub(crate) id: String,
    pub(crate) abs_transform: Transform,
    pub(crate) visible: bool,
    pub(crate) fill: Option<Fill>,
    pub(crate) stroke: Option<Stroke>,
    pub(crate) paint_order: PaintOrder,
    pub(crate) anti_alias: bool,
    pub(crate) data: Arc<rusty_raster::Path>,
    pub(crate) bounding_box: Rect,
    pub(crate) stroke_bounding_box: Rect,
}

impl Path {
    /// The element id, or empty.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The box of the path, in its group's coordinates.
    pub fn bounding_box(&self) -> Rect {
        self.bounding_box
    }

    /// The box of the path with its stroke.
    pub fn stroke_bounding_box(&self) -> Rect {
        self.stroke_bounding_box
    }

    /// The path's transform relative to the root (see
    /// [`Group::abs_transform`]).
    pub fn abs_transform(&self) -> Transform {
        self.abs_transform
    }

    /// Whether the path is drawn (`visibility`).
    pub fn is_visible(&self) -> bool {
        self.visible
    }

    /// The fill, if any.
    pub fn fill(&self) -> Option<&Fill> {
        self.fill.as_ref()
    }

    /// The stroke, if any.
    pub fn stroke(&self) -> Option<&Stroke> {
        self.stroke.as_ref()
    }

    /// The geometry, in the parent group's user space.
    pub fn data(&self) -> &rusty_raster::Path {
        &self.data
    }

    /// Fill then stroke, or stroke then fill.
    pub fn paint_order(&self) -> PaintOrder {
        self.paint_order
    }

    /// `shape-rendering` resolved to an anti-aliasing switch.
    pub fn anti_alias(&self) -> bool {
        self.anti_alias
    }
}

/// An sRGB colour, non-premultiplied, opaque (alpha lives in opacities).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Color {
    /// Red.
    pub red: u8,
    /// Green.
    pub green: u8,
    /// Blue.
    pub blue: u8,
}

/// A paint source.
#[derive(Clone, Debug)]
pub enum Paint {
    /// A solid colour.
    Color(Color),
    /// A linear gradient.
    LinearGradient(Arc<LinearGradient>),
    /// A radial (two-point conical) gradient.
    RadialGradient(Arc<RadialGradient>),
    /// A tiled pattern.
    Pattern(Arc<Pattern>),
}

impl Paint {
    /// Whether it is still in units of the painted shape's box.
    pub(crate) fn needs_box(&self) -> bool {
        match self {
            Paint::Color(_) => false,
            Paint::LinearGradient(g) => g.base.obb,
            Paint::RadialGradient(g) => g.base.obb,
            Paint::Pattern(p) => p.pending.is_some(),
        }
    }
}

/// A fill.
#[derive(Clone, Debug)]
pub struct Fill {
    pub(crate) paint: Paint,
    pub(crate) opacity: f32,
    pub(crate) rule: FillRule,
    pub(crate) context: Option<Box<ContextElement>>,
}

impl Fill {
    /// The paint.
    pub fn paint(&self) -> &Paint {
        &self.paint
    }

    /// `fill-opacity` (times any colour alpha), `0..=1`.
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// The fill rule.
    pub fn rule(&self) -> FillRule {
        self.rule
    }
}

/// A stroke.
#[derive(Clone, Debug)]
pub struct Stroke {
    pub(crate) paint: Paint,
    pub(crate) opacity: f32,
    pub(crate) width: f32,
    pub(crate) miterlimit: f32,
    pub(crate) linecap: LineCap,
    pub(crate) linejoin: LineJoin,
    pub(crate) dasharray: Option<Vec<f32>>,
    pub(crate) dashoffset: f32,
    pub(crate) context: Option<Box<ContextElement>>,
}

/// What a paint taken over from a context element is resolved against
/// (only during conversion).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ContextElement {
    /// The `use` element around it, once its box is known.
    Use,
    /// The path a marker is drawn on: its coordinates and box.
    Path(Transform, Option<NonZeroRect>),
}

impl Stroke {
    /// `stroke-miterlimit`.
    pub fn miterlimit(&self) -> f32 {
        self.miterlimit
    }

    /// `stroke-linecap`.
    pub fn linecap(&self) -> LineCap {
        self.linecap
    }

    /// `stroke-linejoin`.
    pub fn linejoin(&self) -> LineJoin {
        self.linejoin
    }

    /// `stroke-dasharray`, an even number of lengths.
    pub fn dasharray(&self) -> Option<&[f32]> {
        self.dasharray.as_deref()
    }

    /// `stroke-dashoffset`.
    pub fn dashoffset(&self) -> f32 {
        self.dashoffset
    }

    /// The paint.
    pub fn paint(&self) -> &Paint {
        &self.paint
    }

    /// `stroke-opacity` (times any colour alpha), `0..=1`.
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// The stroke width in user units (always `> 0`).
    pub fn width(&self) -> f32 {
        self.width
    }

    /// Converts to a rasteriser stroke, with the dash pattern.
    pub fn to_raster(&self) -> rusty_raster::Stroke {
        let mut s = rusty_raster::Stroke {
            width: self.width,
            miter_limit: self.miterlimit,
            line_cap: self.linecap,
            line_join: self.linejoin,
            dash: None,
        };
        if let Some(list) = &self.dasharray {
            s.dash = rusty_raster::StrokeDash::new(list.clone(), self.dashoffset);
        }
        s
    }
}

/// A gradient stop.
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub(crate) offset: f32,
    pub(crate) color: Color,
    pub(crate) opacity: f32,
}

impl Stop {
    /// Offset, `0..=1`.
    pub fn offset(&self) -> f32 {
        self.offset
    }

    /// Colour.
    pub fn color(&self) -> Color {
        self.color
    }

    /// `stop-opacity` times any colour alpha.
    pub fn opacity(&self) -> f32 {
        self.opacity
    }
}

/// The parts linear and radial gradients share.
#[derive(Clone, Debug)]
pub struct BaseGradient {
    pub(crate) transform: Transform,
    pub(crate) spread: SpreadMode,
    pub(crate) stops: Vec<Stop>,
    /// Still in `objectBoundingBox` units (only before conversion ends).
    pub(crate) obb: bool,
}

impl BaseGradient {
    /// Gradient-to-user-space transform (`objectBoundingBox` folded in).
    pub fn transform(&self) -> Transform {
        self.transform
    }

    /// Spread method.
    pub fn spread_method(&self) -> SpreadMode {
        self.spread
    }

    /// The stops, sorted, at least two.
    pub fn stops(&self) -> &[Stop] {
        &self.stops
    }
}

/// A linear gradient in user space.
#[derive(Clone, Debug)]
pub struct LinearGradient {
    pub(crate) x1: f32,
    pub(crate) y1: f32,
    pub(crate) x2: f32,
    pub(crate) y2: f32,
    pub(crate) base: BaseGradient,
}

impl LinearGradient {
    /// Start and end points.
    pub fn points(&self) -> (f32, f32, f32, f32) {
        (self.x1, self.y1, self.x2, self.y2)
    }

    /// Shared gradient parameters.
    pub fn base(&self) -> &BaseGradient {
        &self.base
    }
}

/// A radial gradient in user space.
#[derive(Clone, Debug)]
pub struct RadialGradient {
    pub(crate) cx: f32,
    pub(crate) cy: f32,
    pub(crate) r: f32,
    pub(crate) fx: f32,
    pub(crate) fy: f32,
    pub(crate) fr: f32,
    pub(crate) base: BaseGradient,
}

impl RadialGradient {
    /// Centre and radius.
    pub fn circle(&self) -> (f32, f32, f32) {
        (self.cx, self.cy, self.r)
    }

    /// Focal point and radius.
    pub fn focal(&self) -> (f32, f32, f32) {
        (self.fx, self.fy, self.fr)
    }

    /// Shared gradient parameters.
    pub fn base(&self) -> &BaseGradient {
        &self.base
    }
}

/// A pattern tile in user space.
#[derive(Clone, Debug)]
pub struct Pattern {
    pub(crate) transform: Transform,
    pub(crate) rect: NonZeroRect,
    pub(crate) root: Group,
    /// Pending `objectBoundingBox` resolution (only during conversion).
    pub(crate) pending: Option<PatternPending>,
}

/// What a pattern still needs from the painted shape's bounding box.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PatternPending {
    pub obb_units: bool,
    pub obb_content: bool,
    pub view_box: Option<(NonZeroRect, crate::values::AspectRatio)>,
}

impl Pattern {
    /// Pattern-to-user transform.
    pub fn transform(&self) -> Transform {
        self.transform
    }

    /// The tile rectangle.
    pub fn rect(&self) -> NonZeroRect {
        self.rect
    }

    /// The tile content.
    pub fn root(&self) -> &Group {
        &self.root
    }
}

/// A clip path.
#[derive(Clone, Debug)]
pub struct ClipPath {
    pub(crate) transform: Transform,
    pub(crate) clip_path: Option<Arc<ClipPath>>,
    pub(crate) root: Group,
}

impl ClipPath {
    /// Clip-content transform (`clipPathUnits` folded in).
    pub fn transform(&self) -> Transform {
        self.transform
    }

    /// A clip path applied to this clip path.
    pub fn clip_path(&self) -> Option<&ClipPath> {
        self.clip_path.as_deref()
    }

    /// The clip content.
    pub fn root(&self) -> &Group {
        &self.root
    }
}

/// A mask.
#[derive(Clone, Debug)]
pub struct Mask {
    pub(crate) rect: NonZeroRect,
    pub(crate) kind: MaskType,
    pub(crate) mask: Option<Arc<Mask>>,
    pub(crate) root: Group,
}

impl Mask {
    /// The mask region in user space.
    pub fn rect(&self) -> NonZeroRect {
        self.rect
    }

    /// Luminance or alpha.
    pub fn kind(&self) -> MaskType {
        self.kind
    }

    /// A mask applied to this mask.
    pub fn mask(&self) -> Option<&Mask> {
        self.mask.as_deref()
    }

    /// The mask content.
    pub fn root(&self) -> &Group {
        &self.root
    }
}

/// Image data. Raster images stay encoded, and are decoded at render time
/// with a pixel-count limit.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ImageKind {
    /// PNG bytes.
    Png(Arc<Vec<u8>>),
    /// JPEG bytes.
    Jpeg(Arc<Vec<u8>>),
    /// GIF bytes; the first frame is drawn.
    Gif(Arc<Vec<u8>>),
    /// WebP bytes.
    WebP(Arc<Vec<u8>>),
    /// An SVG document.
    Svg(Arc<crate::Tree>),
}

/// An embedded image, drawn at `0,0` with its intrinsic size (the
/// parent group carries the placement transform).
#[derive(Clone, Debug)]
pub struct Image {
    pub(crate) id: String,
    /// Its parent group's absolute transform (see [`Node::abs_transform`]).
    pub(crate) abs_transform: Transform,
    pub(crate) visible: bool,
    pub(crate) size: Size,
    pub(crate) quality: FilterQuality,
    pub(crate) kind: ImageKind,
}

impl Image {
    /// The element id, or empty.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The image's transform relative to the root (see
    /// [`Node::abs_transform`]): it maps the image's pixels, drawn at `0,0`
    /// at its [`Image::size`], to the root.
    pub fn abs_transform(&self) -> Transform {
        self.abs_transform
    }

    /// How the image is sampled (`image-rendering`).
    pub fn quality(&self) -> FilterQuality {
        self.quality
    }

    /// Intrinsic size (pixels, or user units of an SVG).
    pub fn size(&self) -> Size {
        self.size
    }

    /// The image data.
    pub fn kind(&self) -> &ImageKind {
        &self.kind
    }

    /// Whether the image is drawn (`visibility`).
    pub fn is_visible(&self) -> bool {
        self.visible
    }
    /// Decodes a raster image into premultiplied RGBA8 pixels, or `None`:
    /// larger than `max_pixels`, broken, an SVG document (draw it with
    /// [`render`](crate::render)), or the `raster-images` feature is off.
    /// The first frame of a GIF.
    pub fn decode(&self, max_pixels: u64) -> Option<rusty_raster::Pixmap> {
        crate::image::decode(&self.kind, max_pixels)
    }
}
