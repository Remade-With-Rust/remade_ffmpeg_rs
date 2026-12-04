//! Parsing: any bytes (XML, svgz, embedded images) give a tree or an error.
#![no_main]

use libfuzzer_sys::fuzz_target;
use rusty_svgtree::{Options, Tree};

fuzz_target!(|data: &[u8]| {
    let opt = Options {
        max_nodes: 20_000,
        max_svgz_bytes: 1 << 22,
        ..Options::default()
    };
    if let Ok(tree) = Tree::from_data(data, &opt) {
        let _ = tree.to_svg_string(&rusty_svgtree::WriteOptions::default());
    }
});
