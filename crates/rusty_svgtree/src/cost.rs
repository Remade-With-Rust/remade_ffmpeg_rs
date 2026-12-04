//! The pre-flight cost of a render ([`crate::Tree::render_cost`]): a walk
//! that mirrors `render`'s allocations and filter work without allocating or
//! drawing anything.
//!
//! It follows the renderer step for step: the same layer rectangles (the
//! same clamp to the `(-2w, -2h, 5w, 5h)` area), the same clip, mask, filter
//! and pattern scratch, the same caps on clip chains, pattern depth and
//! filter primitives, and the same filter work per primitive. Two things make
//! it an upper bound rather than an exact count: it does not cap at
//! `max_layer_bytes` (it says what the render would want, so a caller can
//! refuse with "needs N MiB"), and it cannot know that a layer comes out
//! blank (the renderer then skips that layer's clip and mask). Shared
//! definitions are priced per use, as drawn.

use rusty_raster::{IntRect, Transform};

use crate::render::{self, Limits};
use crate::tree::{self, ClipPath, Group, Node};

/// Nodes visited before the walk gives up ([`crate::RenderCost::too_complex`]).
const MAX_VISITS: u64 = 20_000_000;

pub(crate) struct Walk {
    max_bbox: IntRect,
    canvas: (u32, u32),
    limits: Limits,
    live: u64,
    pub peak: u64,
    pub work: u64,
    visits: u64,
    pub too_complex: bool,
    clip_links: u32,
    pattern_depth: u32,
    depth: u32,
    max_depth: u32,
}

impl Walk {
    pub(crate) fn new(width: u32, height: u32, limits: Limits, max_depth: u32) -> Option<Self> {
        Some(Walk {
            max_bbox: render::max_bbox(width, height)?,
            canvas: (width, height),
            limits,
            live: 0,
            peak: 0,
            work: 0,
            visits: 0,
            too_complex: false,
            clip_links: 0,
            pattern_depth: 0,
            depth: 0,
            max_depth,
        })
    }

    fn hold(&mut self, bytes: u64) {
        self.live = self.live.saturating_add(bytes);
        self.peak = self.peak.max(self.live);
    }

    fn drop_bytes(&mut self, bytes: u64) {
        self.live = self.live.saturating_sub(bytes);
    }

    pub(crate) fn nodes(&mut self, nodes: &[Node], ts: Transform, layer: (u32, u32)) {
        if self.depth > self.max_depth {
            self.too_complex = true;
            return;
        }
        self.depth += 1;
        for n in nodes {
            self.visits += 1;
            if self.visits > MAX_VISITS {
                self.too_complex = true;
                break;
            }
            match n {
                Node::Group(g) => self.group(g, ts, layer),
                Node::Path(p) => self.path(p, ts, layer),
                Node::Image(i) => self.image(i, ts, layer),
                Node::Text(t) => {
                    if let Some(g) = &t.flattened {
                        self.nodes(&g.children, ts, layer);
                    }
                }
            }
        }
        self.depth -= 1;
    }

    fn group(&mut self, g: &Group, ts: Transform, layer: (u32, u32)) {
        let ts = ts.pre_concat(g.transform);
        if !g.should_isolate() {
            self.nodes(&g.children, ts, layer);
            return;
        }
        let Some(r) = render::layer_rect(g, ts, self.max_bbox) else {
            return;
        };
        let chain = |mut c: Option<&ClipPath>| {
            let mut n = 0u32;
            while let Some(x) = c {
                n += 1;
                c = x.clip_path.as_deref();
            }
            n
        };
        let mut masks = 0u32;
        let mut m = g.mask.as_deref();
        while let Some(x) = m {
            masks += 1;
            m = x.mask.as_deref();
        }
        if chain(g.clip_path.as_deref()) > self.limits.max_clip_chain
            || masks > self.limits.max_clip_chain
        {
            return;
        }
        let (w, h) = (r.width(), r.height());
        let ts = Transform::from_translate(-r.x() as f32, -r.y() as f32).pre_concat(ts);
        let bytes = u64::from(w) * u64::from(h) * 4;
        self.hold(bytes);
        self.nodes(&g.children, ts, (w, h));
        for f in &g.filters {
            self.filter(f, ts, (w, h));
        }
        if let Some(c) = &g.clip_path {
            self.clip(c, ts, (w, h));
        }
        if let Some(m) = &g.mask {
            self.mask(m, ts, (w, h));
        }
        // The trimmed composite may copy what the layer holds.
        self.hold(bytes);
        self.drop_bytes(bytes);
        self.drop_bytes(bytes);
    }

    fn filter(&mut self, f: &crate::filter::Filter, ts: Transform, (w, h): (u32, u32)) {
        if f.primitives.len() > self.limits.max_filter_primitives as usize {
            return;
        }
        let plan = crate::filter_render::plan(f);
        let pixels = u64::from(w) * u64::from(h);
        let bytes = pixels
            .saturating_mul(4)
            .saturating_mul(plan.peak as u64 + crate::filter_render::SCRATCH_PIXMAPS);
        self.hold(bytes);
        for (i, p) in f.primitives.iter().enumerate() {
            if !plan.needed[i] {
                continue;
            }
            self.work = self
                .work
                .saturating_add(crate::filter_render::work(&p.kind, pixels));
            if let crate::filter::Kind::Image(fe) = &p.kind {
                let bounds = IntRect::from_xywh(0, 0, w, h).unwrap_or(self.max_bbox);
                let old = std::mem::replace(&mut self.max_bbox, bounds);
                self.nodes(&fe.root.children, ts, (w, h));
                self.max_bbox = old;
            }
        }
        self.drop_bytes(bytes);
    }

    fn clip(&mut self, clip: &ClipPath, ts: Transform, (w, h): (u32, u32)) {
        if self.clip_links >= self.limits.max_clip_chain {
            return;
        }
        self.clip_links += 1;
        let rgba = u64::from(w) * u64::from(h) * 4;
        let one = u64::from(w) * u64::from(h);
        if render::single_clip_path(clip, ts).is_some() {
            // The bytes of the scratch it does without, and its 1-byte mask.
            self.hold(rgba + one);
            if let Some(inner) = &clip.clip_path {
                self.clip(inner, ts, (w, h));
            }
            self.drop_bytes(rgba + one);
        } else {
            self.hold(rgba);
            self.clip_children(&clip.root, ts.pre_concat(clip.transform), (w, h));
            if let Some(inner) = &clip.clip_path {
                self.clip(inner, ts, (w, h));
            }
            self.hold(one);
            self.drop_bytes(rgba + one);
        }
        self.clip_links -= 1;
    }

    fn clip_children(&mut self, parent: &Group, ts: Transform, layer: (u32, u32)) {
        for child in &parent.children {
            self.visits += 1;
            match child {
                Node::Group(g) => {
                    let ts = ts.pre_concat(g.transform);
                    if let Some(c) = &g.clip_path {
                        let bytes = u64::from(layer.0) * u64::from(layer.1) * 4;
                        self.hold(bytes);
                        self.clip_children(g, ts, layer);
                        self.clip(c, ts, layer);
                        self.drop_bytes(bytes);
                    } else {
                        self.clip_children(g, ts, layer);
                    }
                }
                Node::Text(t) => {
                    if let Some(g) = &t.flattened {
                        self.clip_children(g, ts, layer);
                    }
                }
                Node::Path(_) | Node::Image(_) => {}
            }
        }
    }

    fn mask(&mut self, mask: &tree::Mask, ts: Transform, (w, h): (u32, u32)) {
        if self.clip_links >= self.limits.max_clip_chain || mask.root.children.is_empty() {
            return;
        }
        self.clip_links += 1;
        let rgba = u64::from(w) * u64::from(h) * 4;
        let one = u64::from(w) * u64::from(h);
        self.hold(rgba + one);
        self.nodes(&mask.root.children, ts, (w, h));
        self.drop_bytes(one);
        if let Some(inner) = &mask.mask {
            self.mask(inner, ts, (w, h));
        }
        self.hold(one);
        self.drop_bytes(rgba + one);
        self.clip_links -= 1;
    }

    fn path(&mut self, p: &tree::Path, ts: Transform, layer: (u32, u32)) {
        if !p.visible {
            return;
        }
        let paints = [
            p.fill.as_ref().map(|f| &f.paint),
            p.stroke.as_ref().map(|s| &s.paint),
        ];
        for paint in paints.into_iter().flatten() {
            if let tree::Paint::Pattern(pat) = paint {
                self.pattern(pat, ts, layer);
            }
        }
    }

    fn pattern(&mut self, pat: &tree::Pattern, ts: Transform, layer: (u32, u32)) {
        let (sx, sy) = ts.pre_concat(pat.transform).get_scale();
        let w = (pat.rect.width() * sx).round();
        let h = (pat.rect.height() * sy).round();
        if !(w.is_finite() && h.is_finite() && w >= 1.0 && h >= 1.0) {
            return;
        }
        let (w, h) = (w as u32, h as u32);
        if u64::from(w) * u64::from(h) > render::max_tile_pixels(self.canvas)
            || self.pattern_depth >= self.limits.max_pattern_depth
        {
            return;
        }
        let bytes = u64::from(w) * u64::from(h) * 4;
        self.hold(bytes);
        self.pattern_depth += 1;
        self.nodes(&pat.root.children, Transform::from_scale(sx, sy), (w, h));
        self.pattern_depth -= 1;
        self.drop_bytes(bytes);
        let _ = layer;
    }

    fn image(&mut self, i: &tree::Image, ts: Transform, layer: (u32, u32)) {
        if !i.visible {
            return;
        }
        match &i.kind {
            tree::ImageKind::Svg(t) => {
                let bytes = u64::from(layer.0) * u64::from(layer.1) * 4;
                self.hold(bytes);
                let Some(b) = render::max_bbox(layer.0, layer.1) else {
                    self.drop_bytes(bytes);
                    return;
                };
                let old = std::mem::replace(&mut self.max_bbox, b);
                self.nodes(&t.root().children, ts, layer);
                self.max_bbox = old;
                self.drop_bytes(bytes);
            }
            tree::ImageKind::Png(d)
            | tree::ImageKind::Jpeg(d)
            | tree::ImageKind::Gif(d)
            | tree::ImageKind::WebP(d) => {
                let px = crate::image::probe_image(d).map_or(0, |p| p.largest_frame_pixels());
                if px <= self.limits.max_image_pixels {
                    self.hold(px.saturating_mul(4));
                    self.drop_bytes(px.saturating_mul(4));
                }
            }
        }
    }
}
