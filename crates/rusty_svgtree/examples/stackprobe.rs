//! `stackprobe <shape> <depth> <stack-KiB>`: parses, renders, clones and
//! drops a document `depth` levels deep on a thread with a stack of exactly
//! `stack-KiB` KiB. Exit code 0 when it fits; a stack overflow aborts the
//! process. A driver bisects the smallest stack per shape and depth, which
//! is how the per-level figures in `Options::max_depth` were measured:
//!
//! ```text
//! cargo run -p rusty_svgtree --example stackprobe -- g 1024 1024
//! ```
//!
//! Shapes: `g` (plain groups), `opacity` (isolated groups, one layer each),
//! `clip` (groups each with a clip path), `svg` (nested `<svg>` viewports),
//! `use` (a chain of `use` references), `mask` (a mask whose content is the
//! next level), `image` (a document nested as an image `depth` deep inside
//! the outer one, both halves at half the depth), `text` (groups ending in a
//! text element), `clipdeep` (a clip path whose content is `depth` deep),
//! `feimage` (an `feImage` of a `depth`-deep group), `switch`.

#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

use rusty_svgtree::rusty_raster::{Pixmap, Transform};
use rusty_svgtree::{Options, Tree};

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

/// The document for a shape, with `depth` levels below the root `<svg>`.
pub fn document(shape: &str, depth: usize) -> String {
    let leaf = r#"<rect width="60" height="60" fill="red"/>"#;
    let body = match shape {
        "g" => nest("<g>", "</g>", depth, leaf),
        "opacity" => nest(r#"<g opacity=".9">"#, "</g>", depth, leaf),
        "clip" => format!(
            r##"<clipPath id="c"><rect width="50" height="50"/></clipPath>{}"##,
            nest(r##"<g clip-path="url(#c)">"##, "</g>", depth, leaf)
        ),
        "svg" => nest(r#"<svg width="60" height="60">"#, "</svg>", depth, leaf),
        "use" => {
            // A link is a `use`, its copy and a group: several levels.
            let n = (depth / 4).max(1);
            let mut s = format!(r#"<defs><g id="u0">{leaf}</g>"#);
            for i in 1..n {
                s.push_str(&format!(r##"<g id="u{i}"><use href="#u{}"/></g>"##, i - 1));
            }
            s.push_str(&format!(r##"</defs><use href="#u{}"/>"##, n - 1));
            s
        }
        "clipdeep" => format!(
            r##"<clipPath id="c">{}</clipPath><rect width="60" height="60" clip-path="url(#c)"/>"##,
            nest(
                "<g>",
                "</g>",
                depth.saturating_sub(1),
                r#"<rect width="50" height="50"/>"#
            )
        ),
        "feimage" => format!(
            r##"<defs><g id="e">{}</g></defs><filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="64" height="64"><feImage href="#e"/></filter><rect width="60" height="60" filter="url(#f)"/>"##,
            nest("<g>", "</g>", depth.saturating_sub(2), leaf)
        ),
        "switch" => nest("<switch>", "</switch>", depth, leaf),
        "mask" => format!(
            r##"<mask id="m">{}</mask><rect width="60" height="60" mask="url(#m)"/>"##,
            nest(
                "<g>",
                "</g>",
                depth.saturating_sub(1),
                r#"<rect width="60" height="60" fill="white"/>"#
            )
        ),
        "image" => {
            let inner = format!("{H}{}</svg>", nest("<g>", "</g>", depth / 2, leaf));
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
        "text" => nest("<g>", "</g>", depth, r#"<text x="5" y="20">deep</text>"#),
        _ => panic!("unknown shape {shape}"),
    };
    format!("{H}{body}</svg>")
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(shape), Some(depth), Some(kib)) = (args.next(), args.next(), args.next()) else {
        eprintln!("usage: stackprobe <shape> <depth> <stack-KiB>");
        std::process::exit(2);
    };
    let depth: usize = depth.parse().expect("depth");
    let kib: usize = kib.parse().expect("stack KiB");
    let svg = document(&shape, depth);
    let ok = std::thread::Builder::new()
        .stack_size(kib << 10)
        .spawn(move || {
            let opt = Options {
                max_depth: depth as u32 + 8,
                ..Options::default()
            };
            let tree = Tree::from_str(&svg, &opt).map_err(|e| e.to_string())?;
            let mut p = Pixmap::new(64, 64).ok_or("pixmap")?;
            rusty_svgtree::render(&tree, Transform::identity(), &mut p.as_mut());
            let copy = tree.clone();
            drop(tree);
            let _ = copy.to_svg_string(&rusty_svgtree::WriteOptions::default());
            drop(copy);
            Ok::<_, String>(p.data().iter().any(|&b| b != 0))
        })
        .expect("spawn")
        .join()
        .expect("join");
    match ok {
        Ok(drew) => println!("ok {shape} {depth} {kib} drew={drew}"),
        Err(e) => {
            println!("error {shape} {depth} {kib}: {e}");
            std::process::exit(3);
        }
    }
}
