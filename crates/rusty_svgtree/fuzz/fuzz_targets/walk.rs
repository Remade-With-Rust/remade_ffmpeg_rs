//! The walking API: every node's transform and boxes, every subroot, and the
//! resource lists, over whatever a document parses to.
#![no_main]

use libfuzzer_sys::fuzz_target;
use rusty_svgtree::{Group, Node, Options, SubRoot, Tree};

fuzz_target!(|data: &[u8]| {
    let opt = Options {
        max_nodes: 20_000,
        max_svgz_bytes: 1 << 22,
        ..Options::default()
    };
    let Ok(tree) = Tree::from_data(data, &opt) else {
        return;
    };
    let mut stack: Vec<&Group> = vec![tree.root()];
    let mut seen = 0usize;
    while let Some(g) = stack.pop() {
        for n in g.children() {
            seen += 1;
            assert!(seen < 10_000_000);
            let _ = (
                n.abs_transform(),
                n.bounding_box(),
                n.stroke_bounding_box(),
                n.id(),
            );
            n.subroots(|r| {
                if !matches!(r, SubRoot::SvgImage(_)) {
                    stack.push(r.root());
                }
            });
            if let Node::Group(c) = n {
                stack.push(c);
            }
        }
    }
    let _ = (
        tree.clip_paths().len(),
        tree.masks().len(),
        tree.patterns().len(),
        tree.filters().len(),
        tree.linear_gradients().len(),
        tree.radial_gradients().len(),
    );
});
