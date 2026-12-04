//! The stack bound (Freehold Photo's ask 4): documents `max_depth` deep, of
//! every shape that nests, parse, render, clone, write and drop on a thread
//! with exactly `Options::stack_size()`; deeper ones are refused while the
//! XML is parsed; a document embedded as an image counts on top of the depth
//! where it is drawn.

use rusty_svgtree::rusty_raster::{Pixmap, Transform};
use rusty_svgtree::{Error, Options, Tree, WriteOptions};

const H: &str = r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="64" height="64">"#;

fn nest(open: &str, close: &str, n: usize, inner: &str) -> String {
    format!("{}{inner}{}", open.repeat(n), close.repeat(n))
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

const LEAF: &str = r#"<rect width="60" height="60" fill="red"/>"#;

/// `levels` elements nested below the root `<svg>`: `levels - 1` groups
/// around a leaf.
fn groups(levels: usize) -> String {
    format!("{H}{}</svg>", nest("<g>", "</g>", levels - 1, LEAF))
}

/// The shapes measured by `examples/stackprobe.rs`, `depth` levels deep.
fn document(shape: &str, depth: usize) -> String {
    let body = match shape {
        "g" => nest("<g>", "</g>", depth - 1, LEAF),
        "opacity" => nest(r#"<g opacity=".9">"#, "</g>", depth - 1, LEAF),
        "clip" => format!(
            r##"<clipPath id="c"><rect width="50" height="50"/></clipPath>{}"##,
            nest(r##"<g clip-path="url(#c)">"##, "</g>", depth - 2, LEAF)
        ),
        "svg" => nest(r#"<svg width="60" height="60">"#, "</svg>", depth - 1, LEAF),
        "switch" => nest("<switch>", "</switch>", depth - 1, LEAF),
        "use" => {
            let n = depth / 4;
            let mut s = format!(r#"<defs><g id="u0">{LEAF}</g>"#);
            for i in 1..n {
                s.push_str(&format!(r##"<g id="u{i}"><use href="#u{}"/></g>"##, i - 1));
            }
            s.push_str(&format!(r##"</defs><use href="#u{}"/>"##, n - 1));
            s
        }
        "mask" => format!(
            r##"<mask id="m">{}</mask><rect width="60" height="60" mask="url(#m)"/>"##,
            nest(
                "<g>",
                "</g>",
                depth - 2,
                r#"<rect width="60" height="60" fill="white"/>"#
            )
        ),
        "clipdeep" => format!(
            r##"<clipPath id="c">{}</clipPath><rect width="60" height="60" clip-path="url(#c)"/>"##,
            nest(
                "<g>",
                "</g>",
                depth - 2,
                r#"<rect width="50" height="50"/>"#
            )
        ),
        "feimage" => format!(
            r##"<defs><g id="e">{}</g></defs><filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="64" height="64"><feImage href="#e"/></filter><rect width="60" height="60" filter="url(#f)"/>"##,
            nest("<g>", "</g>", depth - 3, LEAF)
        ),
        "image" => {
            let inner = format!("{H}{}</svg>", nest("<g>", "</g>", depth / 2 - 8, LEAF));
            nest(
                "<g>",
                "</g>",
                depth / 2,
                &format!(
                    r#"<image width="60" height="60" href="{}"/>"#,
                    data_svg(&inner)
                ),
            )
        }
        "text" => nest(
            "<g>",
            "</g>",
            depth - 2,
            r#"<text x="5" y="20">deep</text>"#,
        ),
        _ => unreachable!(),
    };
    format!("{H}{body}</svg>")
}

/// Runs `f` on a thread with exactly `opt.stack_size()` bytes of stack.
fn on_documented_stack<T: Send + 'static>(
    opt: &Options,
    f: impl FnOnce(Options) -> T + Send + 'static,
) -> T {
    let opt = opt.clone();
    std::thread::Builder::new()
        .stack_size(opt.stack_size())
        .spawn(move || f(opt))
        .unwrap()
        .join()
        .unwrap()
}

/// Everything a caller does with a tree, on the caller's thread.
fn exercise(svg: &str, opt: &Options) -> Result<bool, Error> {
    let tree = Tree::from_str(svg, opt)?;
    let mut p = Pixmap::new(64, 64).unwrap();
    rusty_svgtree::render(&tree, Transform::identity(), &mut p.as_mut());
    let copy = tree.clone();
    drop(tree);
    let _ = copy.to_svg_string(&WriteOptions::default());
    drop(copy);
    Ok(p.data().iter().any(|&b| b != 0))
}

#[test]
fn max_depth_documents_fit_the_documented_stack() {
    for max_depth in [512u32, 1024] {
        let opt = Options {
            max_depth,
            ..Options::default()
        };
        let shapes = [
            "g", "opacity", "clip", "svg", "switch", "use", "mask", "clipdeep", "feimage", "image",
            "text",
        ];
        for shape in shapes {
            let svg = document(shape, max_depth as usize);
            let r = on_documented_stack(&opt, move |opt| exercise(&svg, &opt));
            assert!(r.is_ok(), "{shape} at {max_depth}: {r:?}");
        }
        // The plain nesting draws all the way down.
        let svg = groups(max_depth as usize);
        assert_eq!(
            on_documented_stack(&opt, move |opt| exercise(&svg, &opt)),
            Ok(true)
        );
    }
}

/// Photo's "deeply nested groups are refused, not a crash": `max_depth`
/// levels are drawn, one more is an error.
#[test]
fn one_level_past_max_depth_is_refused() {
    for max_depth in [16u32, 512, 1024] {
        let opt = Options {
            max_depth,
            ..Options::default()
        };
        let at = groups(max_depth as usize);
        let past = groups(max_depth as usize + 1);
        let (at, past) = on_documented_stack(&opt, move |opt| {
            (exercise(&at, &opt), exercise(&past, &opt))
        });
        assert_eq!(at, Ok(true), "{max_depth}");
        assert_eq!(past, Err(Error::ElementsLimitReached), "{max_depth}");
    }
}

/// The depth limit is applied while the XML is parsed: a document that goes
/// too deep is refused there, before the parser reaches the broken markup
/// further on (which a full parse would report as malformed).
#[test]
fn depth_is_refused_during_the_xml_parse() {
    let opt = Options {
        max_depth: 64,
        ..Options::default()
    };
    let svg = format!("{H}{}<<<not xml", "<g>".repeat(100));
    assert_eq!(
        Tree::from_str(&svg, &opt).err(),
        Some(Error::ElementsLimitReached)
    );
    // Within the limit, the same breakage is a parse error.
    let svg = format!("{H}{}<<<not xml", "<g>".repeat(10));
    assert!(matches!(
        Tree::from_str(&svg, &opt).err(),
        Some(Error::ParsingFailed(_))
    ));
}

/// Photo's "a 70 KB `<g>` bomb": refused on the documented stack, quickly.
#[test]
fn g_bomb_is_refused() {
    let opt = Options::default();
    let svg = format!("{H}{}", "<g>".repeat(70_000 / 3));
    let start = std::time::Instant::now();
    let r = on_documented_stack(&opt, move |opt| exercise(&svg, &opt));
    assert_eq!(r, Err(Error::ElementsLimitReached));
    assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
    // Closed, a million levels: the same.
    let n = 1_000_000;
    let svg = format!("{H}{}{}</svg>", "<g>".repeat(n), "</g>".repeat(n));
    let r = on_documented_stack(&opt, move |opt| exercise(&svg, &opt));
    assert_eq!(r, Err(Error::ElementsLimitReached));
}

/// A document embedded as an image counts on top of the depth where it is
/// drawn: at outer depth 500, an inner document 20 deep is past 512 and is
/// left out; at 400 it is drawn.
#[test]
fn nested_image_depth_adds_to_the_outer_depth() {
    let opt = Options {
        max_depth: 512,
        ..Options::default()
    };
    let inner = format!("{H}{}</svg>", nest("<g>", "</g>", 19, LEAF));
    let at = |outer: usize| {
        format!(
            "{H}{}</svg>",
            nest(
                "<g>",
                "</g>",
                outer - 1,
                &format!(
                    r#"<image width="60" height="60" href="{}"/>"#,
                    data_svg(&inner)
                )
            )
        )
    };
    let (deep, shallow) = (at(500), at(400));
    let (deep, shallow, drew) = on_documented_stack(&opt, move |opt| {
        let d = Tree::from_str(&deep, &opt).map(|t| t.skipped().images);
        let s = Tree::from_str(&shallow, &opt).map(|t| t.skipped().images);
        (d, s, exercise(&shallow, &opt))
    });
    assert_eq!(deep, Ok(1), "left out at 500 + 20");
    assert_eq!(shallow, Ok(0), "drawn at 400 + 20");
    assert_eq!(drew, Ok(true));
}

/// The same document, reused through `use` deeper than where it was first
/// loaded, is left out where it would be too deep.
#[test]
fn nested_image_reused_deeper_is_left_out() {
    let opt = Options {
        max_depth: 128,
        ..Options::default()
    };
    let inner = format!("{H}{}</svg>", nest("<g>", "</g>", 60, LEAF));
    let body = format!(
        r##"<defs><image id="i" width="60" height="60" href="{}"/></defs><use href="#i"/>{}"##,
        data_svg(&inner),
        nest("<g>", "</g>", 115, r##"<use href="#i"/>"##)
    );
    let tree = Tree::from_str(&format!("{H}{body}</svg>"), &opt).unwrap();
    // Drawn at the top, left out 115 levels down.
    assert_eq!(tree.skipped().images, 1);
}

/// Dropping a tree takes no stack per level (the bound is the conversion's,
/// not the drop's): a tree built on a large stack drops on a small one.
#[test]
fn deep_tree_drops_on_a_small_stack() {
    let opt = Options {
        max_depth: 100_000,
        max_nodes: 1_000_000,
        ..Options::default()
    };
    let svg = groups(50_000);
    let tree = std::thread::Builder::new()
        .stack_size(opt.stack_size())
        .spawn(move || Tree::from_str(&svg, &opt).unwrap())
        .unwrap()
        .join()
        .unwrap();
    std::thread::Builder::new()
        .stack_size(64 << 10)
        .spawn(move || drop(tree))
        .unwrap()
        .join()
        .unwrap();
}
