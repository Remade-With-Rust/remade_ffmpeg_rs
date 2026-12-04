//! The render's cost and memory model (Freehold Photo's asks 5 and 6):
//! `Tree::render_cost` prices a render before any pixmap exists, with the
//! accounting `render` uses; `render_report` says what the limits left
//! undrawn; the caps on clip chains, pattern depth and filter primitives.

use rusty_svgtree::rusty_raster::{Pixmap, Transform};
use rusty_svgtree::{Options, RenderReport, Tree};

const H: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="100">"#;

fn doc(body: &str) -> String {
    format!("{H}{body}</svg>")
}

fn report(tree: &Tree, w: u32, h: u32, ts: Transform) -> RenderReport {
    let mut p = Pixmap::new(w, h).unwrap();
    rusty_svgtree::render_report(tree, None, ts, &mut p.as_mut())
}

/// The walk mirrors the renderer: on every corpus file, at three scales, the
/// filter work is the same and the peak is never below what the render held.
#[test]
fn cost_matches_the_render() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/corpus");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let mut checked = 0;
    for f in files {
        let Ok(tree) = Tree::from_data(&std::fs::read(&f).unwrap(), &Options::default()) else {
            continue;
        };
        for scale in [0.5f32, 1.0, 2.5] {
            let w = (tree.size().width() * scale).ceil() as u32;
            let h = (tree.size().height() * scale).ceil() as u32;
            let ts = Transform::from_scale(scale, scale);
            let cost = tree.render_cost(ts, w, h);
            let r = report(&tree, w, h, ts);
            assert!(!cost.too_complex);
            assert!(r.is_complete(), "{f:?} {r:?}");
            assert_eq!(cost.filter_work, r.filter_work, "{f:?} at {scale}");
            assert!(
                cost.peak_layer_bytes >= r.peak_layer_bytes,
                "{f:?} at {scale}: {cost:?} < {r:?}"
            );
            checked += 1;
        }
    }
    assert!(checked > 60, "{checked}");
}

/// A render past `max_layer_bytes` is predicted by the cost and reported.
#[test]
fn layer_budget_is_predicted_and_reported() {
    let mut body = String::new();
    for _ in 0..20 {
        body.push_str(r#"<g opacity=".9">"#);
    }
    body.push_str(r#"<rect width="100" height="100"/>"#);
    for _ in 0..20 {
        body.push_str("</g>");
    }
    let opt = Options {
        max_layer_bytes: 400_000,
        ..Options::default()
    };
    let tree = Tree::from_str(&doc(&body), &opt).unwrap();
    let cost = tree.render_cost(Transform::identity(), 100, 100);
    assert!(cost.peak_layer_bytes > opt.max_layer_bytes, "{cost:?}");
    let r = report(&tree, 100, 100, Transform::identity());
    assert!(r.skipped_layers > 0, "{r:?}");
    assert!(r.peak_layer_bytes <= opt.max_layer_bytes);
    // With room, nothing is skipped and the peak is what the cost said.
    let tree = Tree::from_str(&doc(&body), &Options::default()).unwrap();
    let r = report(&tree, 100, 100, Transform::identity());
    assert!(r.is_complete(), "{r:?}");
    assert!(r.peak_layer_bytes <= cost.peak_layer_bytes);
}

/// Photo's "a 5x5-clamped isolated group": a layer is clamped to the
/// `(-2w, -2h, 5w, 5h)` area, whatever the group's box.
#[test]
fn isolated_group_layer_is_clamped() {
    let tree = Tree::from_str(
        &doc(r#"<g opacity=".5"><rect x="-1e6" y="-1e6" width="2e6" height="2e6"/></g>"#),
        &Options::default(),
    )
    .unwrap();
    let cost = tree.render_cost(Transform::identity(), 100, 100);
    // A layer of 500 x 500, and the composite's copy of it.
    assert!(cost.peak_layer_bytes <= 2 * 500 * 500 * 4, "{cost:?}");
    assert!(cost.peak_layer_bytes >= 500 * 500 * 4, "{cost:?}");
}

/// Photo's "a filter region of 10^6 x 10^6 user units on a small canvas":
/// the region is clamped to the layer, which is clamped to the canvas area.
#[test]
fn huge_filter_region_is_clamped() {
    let tree = Tree::from_str(
        &doc(
            r##"<filter id="f" filterUnits="userSpaceOnUse" x="-5e5" y="-5e5" width="1e6" height="1e6"><feGaussianBlur stdDeviation="2"/></filter><rect width="50" height="50" filter="url(#f)"/>"##,
        ),
        &Options::default(),
    )
    .unwrap();
    let cost = tree.render_cost(Transform::identity(), 100, 100);
    // At most 500 x 500 pixels per buffer: the layer, its results and
    // scratch.
    assert!(cost.peak_layer_bytes < 16 * 500 * 500 * 4, "{cost:?}");
    let r = report(&tree, 100, 100, Transform::identity());
    assert!(r.is_complete(), "{r:?}");
    assert_eq!(r.filter_work, cost.filter_work);
}

/// Photo's "an ordinary Inkscape drop shadow on a 16k canvas is allowed":
/// a shadowed element a few percent of the canvas wide, priced at 16384 x
/// 16384 without allocating it. (One 60% of the canvas wide wants some
/// 3.5 GB of filter buffers there, and the cost says so.)
#[test]
fn drop_shadow_on_a_16k_canvas_is_allowed() {
    let svg = doc(
        r##"<filter id="s" x="-.2" y="-.2" width="1.4" height="1.4" style="color-interpolation-filters:sRGB"><feFlood flood-opacity=".5" flood-color="black" result="flood"/><feComposite in="flood" in2="SourceGraphic" operator="in" result="composite1"/><feGaussianBlur in="composite1" stdDeviation="2" result="blur"/><feOffset dx="2" dy="2" result="offset"/><feComposite in="SourceGraphic" in2="offset" operator="over"/></filter><rect x="10" y="10" width="6" height="4" rx=".4" fill="tomato" filter="url(#s)"/>"##,
    );
    let tree = Tree::from_str(&svg, &Options::default()).unwrap();
    let s = 16384.0 / 100.0;
    let cost = tree.render_cost(Transform::from_scale(s, s), 16384, 16384);
    let opt = Options::default();
    assert!(!cost.too_complex);
    assert!(cost.filter_work <= opt.max_filter_work, "{cost:?}");
    assert!(cost.peak_layer_bytes <= opt.max_layer_bytes, "{cost:?}");
}

/// Photo's "morphology radius 10^6" and "turbulence numOctaves 10^9": here
/// neither is a bomb (a morphology window costs the same at any radius, and
/// octaves are clamped), so they are priced low and drawn.
#[test]
fn morphology_and_turbulence_are_bounded() {
    for prim in [
        r#"<feMorphology radius="1000000" operator="dilate"/>"#,
        r#"<feTurbulence baseFrequency=".05" numOctaves="1000000000"/>"#,
    ] {
        let svg = doc(&format!(
            r##"<filter id="f">{prim}</filter><rect width="50" height="50" filter="url(#f)"/>"##
        ));
        let tree = Tree::from_str(&svg, &Options::default()).unwrap();
        let cost = tree.render_cost(Transform::identity(), 100, 100);
        // Under a thousand operations a pixel.
        assert!(cost.filter_work < 1000 * 100 * 100, "{prim}: {cost:?}");
        let start = std::time::Instant::now();
        let r = report(&tree, 100, 100, Transform::identity());
        assert!(r.is_complete(), "{r:?}");
        assert_eq!(r.filter_work, cost.filter_work);
        assert!(start.elapsed().as_secs() < 20, "{prim}");
    }
}

/// Photo's "patterns nested 40 deep are refused fast": past
/// `max_pattern_depth` the paint is not drawn, and it is reported.
#[test]
fn deeply_nested_patterns_are_cut_off() {
    let mut body = String::new();
    for i in 0..40 {
        let fill = if i == 39 {
            "black".to_string()
        } else {
            format!("url(#p{})", i + 1)
        };
        body.push_str(&format!(
            r#"<pattern id="p{i}" patternUnits="userSpaceOnUse" width="10" height="10"><rect width="9" height="9" fill="{fill}"/></pattern>"#
        ));
    }
    body.push_str(r##"<rect width="100" height="100" fill="url(#p0)"/>"##);
    let tree = Tree::from_str(&doc(&body), &Options::default()).unwrap();
    let start = std::time::Instant::now();
    let cost = tree.render_cost(Transform::identity(), 100, 100);
    let r = report(&tree, 100, 100, Transform::identity());
    assert!(start.elapsed().as_secs() < 10);
    assert!(!cost.too_complex);
    // 8 tiles at most at once.
    assert!(cost.peak_layer_bytes <= 8 * 10 * 10 * 4, "{cost:?}");
    assert!(r.skipped_paints > 0 || r.is_complete(), "{r:?}");
    let opt = Options {
        max_pattern_depth: 2,
        ..Options::default()
    };
    let tree = Tree::from_str(&doc(&body), &opt).unwrap();
    let r = report(&tree, 100, 100, Transform::identity());
    assert!(r.skipped_paints > 0, "{r:?}");
}

/// Photo's "a 16-link clip chain": 16 links draw, a 17th is past
/// `max_clip_chain` and the group is skipped and reported.
#[test]
fn clip_chain_cap() {
    let chain = |n: usize| {
        let mut body = String::new();
        for i in 0..n {
            let inner = if i + 1 < n {
                format!(r##" clip-path="url(#c{})""##, i + 1)
            } else {
                String::new()
            };
            body.push_str(&format!(
                r#"<clipPath id="c{i}"{inner}><circle cx="50" cy="50" r="{}"/></clipPath>"#,
                40 + i
            ));
        }
        body.push_str(r##"<rect width="100" height="100" clip-path="url(#c0)"/>"##);
        Tree::from_str(&doc(&body), &Options::default()).unwrap()
    };
    let r = report(&chain(16), 100, 100, Transform::identity());
    assert!(r.is_complete(), "{r:?}");
    let r = report(&chain(17), 100, 100, Transform::identity());
    assert_eq!(r.skipped_layers, 1, "{r:?}");
}

/// Photo's "64+ primitives": a filter of 65 primitives is past
/// `max_filter_primitives` and leaves its element undrawn.
#[test]
fn filter_primitive_cap() {
    let filter = |n: usize| {
        let prims = r#"<feOffset dx="0"/>"#.repeat(n);
        let svg = doc(&format!(
            r##"<filter id="f">{prims}</filter><rect width="50" height="50" filter="url(#f)"/>"##
        ));
        Tree::from_str(&svg, &Options::default()).unwrap()
    };
    let r = report(&filter(64), 100, 100, Transform::identity());
    assert!(r.is_complete(), "{r:?}");
    let t = filter(65);
    let r = report(&t, 100, 100, Transform::identity());
    assert_eq!(r.skipped_filters, 1, "{r:?}");
    assert_eq!(
        t.render_cost(Transform::identity(), 100, 100).filter_work,
        0
    );
}

/// Filter work past the budget is reported, and the cost says so first.
#[test]
fn filter_work_budget_is_predicted() {
    let svg = doc(
        r##"<filter id="f"><feGaussianBlur stdDeviation="3"/></filter><rect width="100" height="100" filter="url(#f)"/>"##,
    );
    let opt = Options {
        max_filter_work: 10_000,
        ..Options::default()
    };
    let tree = Tree::from_str(&svg, &opt).unwrap();
    assert!(
        tree.render_cost(Transform::identity(), 100, 100)
            .filter_work
            > 10_000
    );
    let r = report(&tree, 100, 100, Transform::identity());
    assert_eq!(r.skipped_filters, 1, "{r:?}");
}

/// A decoded image is held against the layer budget while it is drawn.
#[cfg(feature = "raster-images")]
#[test]
fn decoded_images_count_against_the_layer_budget() {
    // A 1x1 PNG (the house test image).
    let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";
    let svg = doc(&format!(
        r#"<image width="10" height="10" href="data:image/png;base64,{png}"/>"#
    ));
    let tree = Tree::from_str(&svg, &Options::default()).unwrap();
    let r = report(&tree, 100, 100, Transform::identity());
    assert!(r.is_complete(), "{r:?}");
    assert_eq!(r.peak_layer_bytes, 4);
    assert_eq!(
        tree.render_cost(Transform::identity(), 100, 100)
            .peak_layer_bytes,
        4
    );
    let opt = Options {
        max_layer_bytes: 3,
        ..Options::default()
    };
    let tree = Tree::from_str(&svg, &opt).unwrap();
    assert_eq!(
        report(&tree, 100, 100, Transform::identity()).skipped_images,
        1
    );
}
