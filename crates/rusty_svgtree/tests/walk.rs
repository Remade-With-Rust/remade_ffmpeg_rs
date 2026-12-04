//! Walking the tree (Freehold Photo's asks): `Node::abs_transform` on every
//! kind of node, `Node::subroots`, the tree-level resource lists, and
//! `Options::interrupt`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use rusty_svgtree::rusty_raster::{Pixmap, Transform};
use rusty_svgtree::{Error, Group, Interrupt, Node, Options, SubRoot, Tree};

const H: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="100">"#;

fn doc(body: &str) -> String {
    format!("{H}{body}</svg>")
}

fn parse(body: &str) -> Tree {
    Tree::from_str(&doc(body), &Options::default()).unwrap()
}

/// An SVG document as a percent-encoded `data:` URI (loads without the
/// raster-image feature).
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

fn small_image() -> String {
    data_svg(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="2"><rect width="4" height="2" fill="red"/></svg>"#,
    )
}

/// Every node reachable from the tree's root, through groups and through
/// every root `subroots` reports, not into embedded documents; with the
/// subroots met on the way.
fn walk(tree: &Tree) -> (Vec<&Node>, Vec<SubRoot<'_>>) {
    let mut nodes = Vec::new();
    let mut roots = Vec::new();
    let mut stack: Vec<&Group> = vec![tree.root()];
    while let Some(g) = stack.pop() {
        for n in g.children() {
            nodes.push(n);
            n.subroots(|r| {
                roots.push(r);
                if !matches!(r, SubRoot::SvgImage(_)) {
                    stack.push(r.root());
                }
            });
            if let Node::Group(c) = n {
                stack.push(c);
            }
        }
    }
    (nodes, roots)
}

fn close(a: Transform, b: Transform) -> bool {
    let (a, b) = (
        [a.sx, a.ky, a.kx, a.sy, a.tx, a.ty],
        [b.sx, b.ky, b.kx, b.sy, b.tx, b.ty],
    );
    a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-4)
}

#[test]
fn abs_transform_on_every_kind_of_node() {
    let body = format!(
        r#"<g transform="translate(10 20)"><g transform="scale(2)">
            <rect width="5" height="5"/>
            <image x="3" y="4" width="8" height="4" href="{}"/>
            <text x="1" y="9">a</text>
        </g></g>"#,
        small_image()
    );
    let tree = parse(&body);
    let (nodes, _) = walk(&tree);
    let image = nodes
        .iter()
        .find_map(|n| match n {
            Node::Image(i) => Some(i),
            _ => None,
        })
        .expect("the image is in the tree");
    // translate(10 20) scale(2), then the image's own placement: x=3 y=4,
    // its 4x2 units fitted into 8x4 (scale 2).
    let want = Transform::from_translate(10.0, 20.0)
        .pre_scale(2.0, 2.0)
        .pre_translate(3.0, 4.0)
        .pre_scale(2.0, 2.0);
    assert!(
        close(image.abs_transform(), want),
        "{:?}",
        image.abs_transform()
    );
    let node = nodes.iter().find(|n| matches!(n, Node::Image(_))).unwrap();
    assert!(close(node.abs_transform(), want));
    for n in &nodes {
        match n {
            Node::Path(p) => assert!(close(n.abs_transform(), p.abs_transform())),
            Node::Group(g) => assert!(close(n.abs_transform(), g.abs_transform())),
            Node::Text(t) => {
                assert!(close(
                    n.abs_transform(),
                    Transform::from_translate(10.0, 20.0).pre_scale(2.0, 2.0)
                ));
                assert!(close(n.abs_transform(), t.abs_transform));
            }
            Node::Image(_) => {}
            _ => unreachable!(),
        }
    }
}

#[test]
fn image_in_a_pattern_has_the_pattern_roots_transform() {
    let body = format!(
        r#"<pattern id="p" width="1" height="1" patternContentUnits="objectBoundingBox">
              <image width=".5" height=".25" href="{}"/></pattern>
           <rect x="10" y="10" width="40" height="80" fill="url(#p)"/>"#,
        small_image()
    );
    let tree = parse(&body);
    let (nodes, roots) = walk(&tree);
    assert!(roots.iter().any(|r| matches!(r, SubRoot::Pattern(_))));
    let image = nodes
        .iter()
        .find(|n| matches!(n, Node::Image(_)))
        .expect("found through the pattern");
    // Inside the pattern's root, the content units are the 40x80 box: the
    // image's 4x2 units are scaled to .5x.25 of it.
    let at = image.abs_transform();
    let mapped = |x: f32, y: f32| (at.sx * x + at.kx * y + at.tx, at.ky * x + at.sy * y + at.ty);
    let (x1, y1) = mapped(4.0, 2.0);
    let (x0, y0) = mapped(0.0, 0.0);
    assert!(((x1 - x0) - 20.0).abs() < 1e-3, "{at:?}");
    assert!(((y1 - y0) - 20.0).abs() < 1e-3, "{at:?}");
}

/// Photo's "repeatable resources" walk: an image that sits only inside a
/// pattern, a mask, a clip path chain, a filter (`feImage`) or text is found.
#[test]
fn subroots_reach_every_root() {
    let img = small_image();
    let body = format!(
        r##"<defs>
          <pattern id="p" patternUnits="userSpaceOnUse" width="10" height="10"><image width="4" height="2" href="{img}"/></pattern>
          <mask id="inner"><rect width="100" height="100" fill="white"/></mask>
          <mask id="m" mask="url(#inner)"><image width="40" height="20" href="{img}"/></mask>
          <clipPath id="c2"><rect width="50" height="50"/></clipPath>
          <clipPath id="c1" clip-path="url(#c2)"><rect width="60" height="60"/></clipPath>
          <filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="100" height="100"><feImage href="{img}"/></filter>
        </defs>
        <rect width="20" height="20" fill="url(#p)"/>
        <rect width="20" height="20" stroke="url(#p)" fill="none"/>
        <g mask="url(#m)"><rect width="9" height="9"/></g>
        <g clip-path="url(#c1)"><rect width="9" height="9"/></g>
        <g filter="url(#f)"><rect width="9" height="9"/></g>
        <image width="4" height="2" href="{img}"/>"##
    );
    let tree = parse(&body);
    let (nodes, roots) = walk(&tree);
    let count = |f: fn(&SubRoot) -> bool| roots.iter().filter(|r| f(r)).count();
    // The pattern twice (a fill and a stroke use), both links of each chain.
    assert_eq!(count(|r| matches!(r, SubRoot::Pattern(_))), 2);
    assert_eq!(count(|r| matches!(r, SubRoot::Mask(_))), 2);
    assert_eq!(count(|r| matches!(r, SubRoot::ClipPath(_))), 2);
    assert_eq!(count(|r| matches!(r, SubRoot::FilterImage(_))), 1);
    // Every image: in the pattern (once per use), the mask, the filter, and
    // the one drawn directly; each an embedded document.
    let images = nodes.iter().filter(|n| matches!(n, Node::Image(_))).count();
    assert_eq!(images, 5);
    assert_eq!(count(|r| matches!(r, SubRoot::SvgImage(_))), 5);
    // The resource lists have each definition once.
    assert_eq!(tree.patterns().len(), 1);
    assert_eq!(tree.masks().len(), 2);
    assert_eq!(tree.clip_paths().len(), 2);
    assert_eq!(tree.filters().len(), 1);
}

#[test]
fn subroots_follow_paint_order() {
    let body = r##"<pattern id="a" width="5" height="5" patternUnits="userSpaceOnUse"><rect width="1" height="1"/></pattern>
        <pattern id="b" width="5" height="5" patternUnits="userSpaceOnUse"><rect width="2" height="2"/></pattern>
        <rect width="9" height="9" fill="url(#a)" stroke="url(#b)" paint-order="stroke"/>"##;
    let tree = parse(body);
    let mut seen = Vec::new();
    for n in walk(&tree).0 {
        n.subroots(|r| {
            if let SubRoot::Pattern(p) = r {
                seen.push(p.rect().width());
            }
        });
    }
    assert_eq!(seen.len(), 2);
    let ids: Vec<_> = tree.patterns().iter().map(|p| p.rect().width()).collect();
    assert_eq!(ids.len(), 2);
    // Stroke first: pattern b's content is the 2x2 rect.
    let first = walk(&tree)
        .0
        .into_iter()
        .find_map(|n| {
            let mut out = None;
            n.subroots(|r| {
                if out.is_none() {
                    if let SubRoot::Pattern(p) = r {
                        out = p.root().bounding_box();
                    }
                }
            });
            out
        })
        .unwrap();
    assert_eq!(first.width(), 2.0);
}

/// A mask used by 10,000 elements is one definition: one entry in
/// `Tree::masks`, the same `Arc` at every use. (In `objectBoundingBox`
/// units, the default, a mask is resolved per element, as in usvg.)
#[test]
fn shared_definition_is_listed_once() {
    let mut body = String::from(
        r##"<mask id="m" maskUnits="userSpaceOnUse"><rect width="100" height="100" fill="white"/></mask>
        <linearGradient id="g"><stop offset="0"/><stop offset="1" stop-color="red"/></linearGradient>
        <radialGradient id="r" gradientUnits="userSpaceOnUse"><stop offset="0"/><stop offset="1" stop-color="red"/></radialGradient>"##,
    );
    for i in 0..10_000 {
        body.push_str(&format!(
            r##"<rect x="{}" width="1" height="1" mask="url(#m)" stroke="url(#r)"/>"##,
            i % 100
        ));
    }
    body.push_str(r##"<rect width="9" height="9" fill="url(#g)"/>"##);
    let tree = parse(&body);
    assert_eq!(tree.masks().len(), 1);
    assert_eq!(tree.radial_gradients().len(), 1);
    // objectBoundingBox (the default units) is resolved per use.
    assert_eq!(tree.linear_gradients().len(), 1);
    let listed = &tree.masks()[0];
    let mut uses = 0;
    let (nodes, roots) = walk(&tree);
    for r in &roots {
        if let SubRoot::Mask(m) = r {
            assert!(std::ptr::eq(*m, Arc::as_ptr(listed)));
            uses += 1;
        }
    }
    assert_eq!(uses, 10_000);
    assert!(nodes.len() >= 10_000);
}

/// The lists are collected without recursion: a 1000-deep tree on a small
/// stack (the walk is not where the stack goes).
#[test]
fn resource_lists_of_a_deep_tree() {
    let mut body = String::from(r##"<clipPath id="c"><rect width="5" height="5"/></clipPath>"##);
    for _ in 0..1000 {
        body.push_str(r##"<g clip-path="url(#c)">"##);
    }
    body.push_str(r#"<rect width="9" height="9"/>"#);
    for _ in 0..1000 {
        body.push_str("</g>");
    }
    let tree = parse(&body);
    assert_eq!(tree.clip_paths().len(), 1);
}

// ------------------------------------------------------------ interrupt --

#[test]
fn interrupted_parse_fails() {
    let flag = Arc::new(AtomicBool::new(true));
    let opt = Options {
        interrupt: Some(Interrupt::from_flag(flag.clone())),
        ..Options::default()
    };
    let svg = doc(r#"<rect width="9" height="9"/>"#);
    assert_eq!(Tree::from_str(&svg, &opt).err(), Some(Error::Interrupted));
    flag.store(false, Ordering::Relaxed);
    assert!(Tree::from_str(&svg, &opt).is_ok());
}

/// An interrupt that fires part way through: during the XML parse, and
/// during the conversion (polled between elements).
#[test]
fn interrupt_fires_mid_parse() {
    let mut body = String::new();
    for i in 0..20_000 {
        body.push_str(&format!(r#"<rect x="{}" width="1" height="1"/>"#, i % 100));
    }
    let svg = doc(&body);
    // How often a whole parse polls.
    let total = Arc::new(AtomicUsize::new(0));
    let t = total.clone();
    let opt = Options {
        interrupt: Some(Interrupt::new(move || {
            t.fetch_add(1, Ordering::Relaxed);
            false
        })),
        ..Options::default()
    };
    assert!(Tree::from_str(&svg, &opt).is_ok());
    let total = total.load(Ordering::Relaxed);
    assert!(total > 100, "{total}");
    for after in [1, 50, total / 2, total - 2] {
        let polls = Arc::new(AtomicUsize::new(0));
        let p = polls.clone();
        let opt = Options {
            interrupt: Some(Interrupt::new(move || {
                p.fetch_add(1, Ordering::Relaxed) >= after
            })),
            ..Options::default()
        };
        assert_eq!(
            Tree::from_str(&svg, &opt).err(),
            Some(Error::Interrupted),
            "after {after}"
        );
        // It stopped soon after firing: not one poll per element after it.
        assert!(polls.load(Ordering::Relaxed) < after + 50, "{polls:?}");
    }
}

#[test]
fn interrupted_render_stops_drawing() {
    let mut body = String::new();
    for _ in 0..1000 {
        body.push_str(r#"<rect width="100" height="100" fill="red" opacity=".01"/>"#);
    }
    let svg = doc(&body);
    let flag = Arc::new(AtomicBool::new(false));
    let opt = Options {
        interrupt: Some(Interrupt::from_flag(flag.clone())),
        ..Options::default()
    };
    let mut tree = Tree::from_str(&svg, &opt).unwrap();
    flag.store(true, Ordering::Relaxed);
    let mut p = Pixmap::new(100, 100).unwrap();
    rusty_svgtree::render(&tree, Transform::identity(), &mut p.as_mut());
    assert!(p.data().iter().all(|&b| b == 0));
    let node = &tree.root().children()[0];
    rusty_svgtree::render_node(&tree, node, Transform::identity(), &mut p.as_mut());
    assert!(p.data().iter().all(|&b| b == 0));
    // Without it, the tree draws.
    tree.set_interrupt(None);
    rusty_svgtree::render(&tree, Transform::identity(), &mut p.as_mut());
    assert!(p.data().iter().any(|&b| b != 0));
}

/// A render interrupted part way keeps what it drew and draws nothing more.
#[test]
fn interrupt_fires_mid_render() {
    let mut body = String::new();
    for i in 0..100 {
        body.push_str(&format!(r#"<rect y="{i}" width="100" height="1"/>"#));
    }
    let polls = Arc::new(AtomicUsize::new(0));
    let p = polls.clone();
    let mut tree = Tree::from_str(&doc(&body), &Options::default()).unwrap();
    tree.set_interrupt(Some(Interrupt::new(move || {
        p.fetch_add(1, Ordering::Relaxed) >= 30
    })));
    let mut pix = Pixmap::new(100, 100).unwrap();
    rusty_svgtree::render(&tree, Transform::identity(), &mut pix.as_mut());
    let rows_drawn = (0..100).filter(|y| pix.data()[y * 400 + 3] != 0).count();
    assert_eq!(rows_drawn, 30);
}
