//! Font files read once (Freehold Photo's ask 2): `Fonts::set_file_cache`
//! with a shared, capped `FileCache`; the cmap cache behind `has_char` and
//! the built-in fallback; `Fonts::system`. Needs the `fonts` feature and a
//! couple of font files on the system (the tests say so and pass when there
//! are none).
#![cfg(feature = "fonts")]

use std::path::PathBuf;
use std::sync::Arc;

use rusty_svgtree::{FileCache, Fonts, Node, Options, Tree};

/// Up to `n` TrueType files of the system's.
fn font_files(n: usize) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for dir in [
        "C:/Windows/Fonts",
        "/usr/share/fonts",
        "/System/Library/Fonts",
        "/Library/Fonts",
    ] {
        let mut stack = vec![(PathBuf::from(dir), 0)];
        while let Some((d, depth)) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else {
                continue;
            };
            let mut entries: Vec<_> = rd.filter_map(Result::ok).map(|e| e.path()).collect();
            entries.sort();
            for p in entries {
                let name = p
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_ascii_lowercase();
                if p.is_dir() && depth < 3 {
                    stack.push((p, depth + 1));
                } else if name.ends_with(".ttf")
                    && [
                        "arial",
                        "dejavusans",
                        "liberationsans",
                        "verdana",
                        "roboto",
                        "tahoma",
                        "georgia",
                    ]
                    .iter()
                    .any(|s| name.starts_with(s))
                    && std::fs::metadata(&p).is_ok_and(|m| m.len() < 4 << 20)
                {
                    out.push(p);
                    if out.len() == n {
                        return out;
                    }
                }
            }
        }
    }
    out
}

/// A directory holding copies of `files`, so a test may change them.
fn copies(name: &str, files: &[PathBuf]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rusty_svgtree-fc-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (i, f) in files.iter().enumerate() {
        std::fs::copy(f, dir.join(format!("f{i}.ttf"))).unwrap();
    }
    dir
}

fn laid_out(tree: &Tree) -> bool {
    fn any(g: &rusty_svgtree::Group) -> bool {
        g.children().iter().any(|n| match n {
            Node::Text(t) => t.flattened().is_some(),
            Node::Group(g) => any(g),
            _ => false,
        })
    }
    any(tree.root())
}

/// The family of the first face (what the documents ask for).
fn family(fonts: &Fonts) -> String {
    let mut f = fonts.clone();
    let db = f.db();
    let name = db
        .faces()
        .next()
        .and_then(|face| face.families.first().map(|n| n.to_string()))
        .unwrap_or_default();
    name
}

fn parse(text: &str, fonts: &Arc<Fonts>) -> Tree {
    let svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="400" height="50"><text x="5" y="30" font-size="12" font-family="{}">{text}</text></svg>"#,
        family(fonts)
    );
    Tree::from_str(
        &svg,
        &Options {
            fonts: Some(fonts.clone()),
            ..Options::default()
        },
    )
    .unwrap()
}

/// Photo's "an entity-expanded 10,000-character text imports in under a
/// second": the file is read once, however many glyphs come from it.
#[test]
fn a_long_text_reads_its_font_file_once() {
    let files = font_files(1);
    if files.is_empty() {
        eprintln!("no font file on this system: skipped");
        return;
    }
    let dir = copies("long", &files);
    let cache = FileCache::new(64 << 20);
    let mut fonts = Fonts::new();
    fonts.load_fonts_dir(&dir);
    fonts.set_file_cache(cache.clone());
    let fonts = Arc::new(fonts);
    let svg = format!(
        r#"<!DOCTYPE svg [<!ENTITY a "The quick brown fox jumps over the lazy dog. "><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]><svg xmlns="http://www.w3.org/2000/svg" width="400" height="50"><text x="5" y="30" font-size="12" font-family="{}">{}</text></svg>"#,
        family(&fonts),
        "&b;".repeat(23)
    );
    let start = std::time::Instant::now();
    let tree = Tree::from_str(
        &svg,
        &Options {
            fonts: Some(fonts.clone()),
            ..Options::default()
        },
    )
    .unwrap();
    let took = start.elapsed();
    assert!(laid_out(&tree));
    assert_eq!(cache.file_reads(), 1);
    assert!(cache.bytes() > 0 && cache.bytes() <= cache.cap());
    // Debug builds lay text out some 20 times slower than release.
    let limit = if cfg!(debug_assertions) { 30 } else { 1 };
    assert!(took.as_secs() < limit, "{took:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file past the store's cap stays on disk (read as without a store), and
/// is not tried again.
#[test]
fn a_file_past_the_cap_stays_on_disk() {
    let files = font_files(1);
    if files.is_empty() {
        return;
    }
    let dir = copies("cap", &files);
    let cache = FileCache::new(1024);
    let mut fonts = Fonts::new();
    fonts.load_fonts_dir(&dir);
    fonts.set_file_cache(cache.clone());
    let fonts = Arc::new(fonts);
    assert!(laid_out(&parse("Hello", &fonts)));
    assert!(laid_out(&parse("again", &fonts)));
    assert_eq!(cache.bytes(), 0);
    assert_eq!(cache.file_reads(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Photo's "a character no font has costs one cmap lookup per face, not one
/// file read": however many texts ask, each file is read once.
#[test]
fn a_missing_character_reads_each_file_once() {
    let files = font_files(3);
    if files.len() < 2 {
        eprintln!("fewer than two font files on this system: skipped");
        return;
    }
    let dir = copies("missing", &files);
    let cache = FileCache::new(64 << 20);
    let mut fonts = Fonts::new();
    fonts.load_fonts_dir(&dir);
    fonts.set_file_cache(cache.clone());
    let fonts = Arc::new(fonts);
    // A private-use character: no font has it.
    for _ in 0..20 {
        let _ = parse("a\u{F8FF}\u{10FFFD}b", &fonts);
    }
    assert!(
        cache.file_reads() <= files.len() as u64,
        "{}",
        cache.file_reads()
    );
    let reads = cache.file_reads();
    let mut copy = (*fonts).clone();
    // The cmap answers without the file.
    let id = copy.db().faces().next().unwrap().id;
    assert!(copy.db().has_char(id, 'a'));
    assert!(!copy.db().has_char(id, '\u{10FFFD}'));
    assert_eq!(cache.file_reads(), reads);
    let _ = std::fs::remove_dir_all(&dir);
}

/// One store shared by two `Fonts` (and every tree parsed with them): the
/// second reads nothing.
#[test]
fn a_store_is_shared_across_fonts() {
    let files = font_files(1);
    if files.is_empty() {
        return;
    }
    let dir = copies("shared", &files);
    let cache = FileCache::new(64 << 20);
    for _ in 0..3 {
        let mut fonts = Fonts::new();
        fonts.load_fonts_dir(&dir);
        fonts.set_file_cache(cache.clone());
        assert!(laid_out(&parse("Shared", &Arc::new(fonts))));
    }
    assert_eq!(cache.file_reads(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A file that changed on disk after it was indexed is not mixed up: the
/// store's bytes are checked against the indexed face (it must parse at its
/// index with the same PostScript name) before they are served, and a
/// file that turned into garbage lays nothing out instead of panicking.
#[test]
fn a_changed_file_is_not_trusted() {
    let files = font_files(2);
    if files.len() < 2 {
        return;
    }
    let dir = copies("changed", &files[..1]);
    let cache = FileCache::new(64 << 20);
    let mut fonts = Fonts::new();
    fonts.load_fonts_dir(&dir);
    fonts.set_file_cache(cache.clone());
    std::fs::write(dir.join("f0.ttf"), b"not a font, any more").unwrap();
    let fonts = Arc::new(fonts);
    let tree = parse("Changed", &fonts);
    assert!(!laid_out(&tree));
    // The store read it, and did not serve it.
    assert_eq!(cache.file_reads(), 1);
    let mut f = (*fonts).clone();
    let id = f.db().faces().next().unwrap().id;
    assert!(!f.db().has_char(id, 'C'));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `Fonts::system` scans once per process; later calls are cheap clones.
#[test]
fn system_fonts_are_scanned_once() {
    let first = std::time::Instant::now();
    let a = Fonts::system();
    let t1 = first.elapsed();
    let second = std::time::Instant::now();
    let b = Fonts::system();
    let t2 = second.elapsed();
    assert_eq!(a.len(), b.len());
    assert!(a.file_cache().is_some());
    if a.len() > 20 {
        assert!(
            t2 * 4 < t1 + std::time::Duration::from_millis(4),
            "{t1:?} {t2:?}"
        );
    }
}
