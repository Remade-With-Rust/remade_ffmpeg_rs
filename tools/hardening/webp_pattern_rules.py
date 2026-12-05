#!/usr/bin/env python3
"""Pattern rules for rusty_webp beyond what clippy checks (use-protection-please H-22).

    python tools/hardening/webp_pattern_rules.py [crate_dir]

Each rule encodes a hardening invariant of this crate that clippy cannot see.
Exits 1 and lists every violation if any rule fails.

  R1  `src/lib.rs` keeps `#![forbid(unsafe_code)]` (the crate's whole memory-
      safety argument, H-16).
  R2  no `unsafe` keyword anywhere under src/, tests/ or fuzz/fuzz_targets/
      (forbid would reject it in the library; this also covers the harnesses).
  R3  RATCHET on panicking constructs in library code outside tests:
      `.unwrap()`, `.expect(`, `panic!`, `unreachable!`, `assert!`/`assert_eq!`
      (not `debug_assert`). The per-file count may only go down. A line that
      carries a `Cannot fail` justification within the three lines above it
      does not count. The baseline is the 2026-12-04 audit (88 sites, H-18);
      lower BASELINE in the same change that removes sites.
  R4  no `static mut`, `Box::leak`, `mem::forget` or `transmute` in library
      code outside tests.
  R5  every fuzz target under fuzz/fuzz_targets/ is declared as a [[bin]] in
      fuzz/Cargo.toml and has a non-empty seed directory fuzz/corpus/<name>/
      (H-26: a target without seeds or without a build entry is not fuzzed).
"""
import pathlib
import re
import sys

crate = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "crates/rusty_webp")

BASELINE = {
    "src/decoder.rs": 15,
    "src/encoder.rs": 13,
    "src/extended.rs": 2,
    "src/huffman.rs": 2,
    "src/loop_filter.rs": 11,
    "src/lossless.rs": 8,
    "src/lossless_transform.rs": 17,
    "src/transform.rs": 4,
    "src/vp8.rs": 13,
    "src/yuv.rs": 3,
}
PANICKY = re.compile(r"\.unwrap\(\)|\.expect\(|\bpanic!|\bunreachable!|\bassert!|\bassert_eq!|\bassert_ne!")
violations = []


def lib_lines(path):
    """(lineno, text) for library lines before the first `#[cfg(test)]`
    (this crate keeps its unit tests at the end of each file)."""
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if line.strip().startswith("#[cfg(test)]"):
            return
        yield n, line


lib = (crate / "src/lib.rs").read_text(encoding="utf-8")
if "#![forbid(unsafe_code)]" not in lib:
    violations.append("R1 src/lib.rs: `#![forbid(unsafe_code)]` missing")

for sub in ("src", "tests", "fuzz/fuzz_targets"):
    for path in sorted((crate / sub).rglob("*.rs")) if (crate / sub).exists() else []:
        for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            code = line.split("//")[0]
            if re.search(r"\bunsafe\b", code) and "forbid(unsafe_code)" not in code:
                violations.append(f"R2 {path.relative_to(crate)}:{n}: `unsafe`")

for path in sorted((crate / "src").rglob("*.rs")):
    rel = path.relative_to(crate).as_posix()
    lines = list(lib_lines(path))
    count = 0
    for i, (n, line) in enumerate(lines):
        code = line.split("//")[0]
        if re.search(r"\bstatic\s+mut\b|Box::leak|mem::forget|\btransmute\b", code):
            violations.append(f"R4 {rel}:{n}: {line.strip()}")
        if PANICKY.search(code) and "debug_assert" not in code:
            above = " ".join(t for _, t in lines[max(0, i - 3):i + 1])
            if "Cannot fail" not in above:
                count += 1
    limit = BASELINE.get(rel, 0)
    if count > limit:
        violations.append(f"R3 {rel}: {count} unjustified panicking sites, ratchet allows {limit}")
    elif count < limit:
        print(f"note: {rel} has {count} < baseline {limit}; lower BASELINE")

fuzz = crate / "fuzz"
if fuzz.exists():
    manifest = (fuzz / "Cargo.toml").read_text(encoding="utf-8")
    for t in sorted((fuzz / "fuzz_targets").glob("*.rs")):
        name = t.stem
        if f'path = "fuzz_targets/{name}.rs"' not in manifest:
            violations.append(f"R5 fuzz target {name}: no [[bin]] in fuzz/Cargo.toml")
        seeds = fuzz / "corpus" / name
        if not seeds.is_dir() or not any(seeds.iterdir()):
            violations.append(f"R5 fuzz target {name}: empty or missing fuzz/corpus/{name}/")

if violations:
    print("\n".join(violations))
    sys.exit(1)
print(f"webp pattern rules: clean ({crate})")
