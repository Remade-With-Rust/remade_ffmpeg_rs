//! Parsing and rendering at the document's size (capped) and at a scale,
//! under tight layer and filter budgets.
#![no_main]

use libfuzzer_sys::fuzz_target;
use rusty_svgtree::rusty_raster::{Pixmap, Transform};
use rusty_svgtree::{Options, Tree};

fuzz_target!(|data: &[u8]| {
    let opt = Options {
        max_nodes: 20_000,
        max_svgz_bytes: 1 << 22,
        max_layer_bytes: 1 << 26,
        max_filter_work: 1 << 26,
        max_image_pixels: 1 << 22,
        ..Options::default()
    };
    let Ok(tree) = Tree::from_data(data, &opt) else {
        return;
    };
    let w = (tree.size().width().ceil() as u32).clamp(1, 256);
    let h = (tree.size().height().ceil() as u32).clamp(1, 256);
    let mut pixmap = Pixmap::new(w, h).unwrap();
    rusty_svgtree::render(&tree, Transform::identity(), &mut pixmap.as_mut());
    rusty_svgtree::render(
        &tree,
        Transform::from_row(3.0, 0.5, -0.5, 0.25, -7.0, 9.0),
        &mut pixmap.as_mut(),
    );
    if let Some(node) = tree.root().children().first() {
        rusty_svgtree::render_node(
            &tree,
            node,
            Transform::from_scale(0.5, 0.5),
            &mut pixmap.as_mut(),
        );
    }
});
