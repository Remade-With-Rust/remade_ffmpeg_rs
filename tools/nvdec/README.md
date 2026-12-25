# tools/nvdec: the layout proof for `rusty_nvdec`

Developer tools. Cargo never runs anything here, and building `rusty_nvdec` needs no C compiler
and no Python. They answer one question with the real headers in hand: do the hand-written Rust
definitions in `crates/rusty_nvdec/src/abi/` have exactly the layout and values the C compiler
gives `cuviddec.h` and `nvcuvid.h`?

| File | What it does |
|---|---|
| `gen_fields.py` | Reads the headers as text and writes `fields.inc.c`: every struct, field, bitfield and constant to print. |
| `fields.inc.c` | Generated; committed so the Windows half needs no Python. |
| `layout_dump.c` | Includes the real headers and prints size, alignment, offsets, bit positions and values. |
| `dump.sh` | Linux: fetch the pinned headers, run `gen_fields.py`, build with clang, write the Linux dump. |
| `dump.ps1` | Windows: build with MSVC `cl`, write the Windows dump. |

The output is `crates/rusty_nvdec/src/abi/layout/{linux,windows}_x86_64.in`. Each line is a Rust
macro call that `src/abi/layout.rs` turns into a `const` assertion; nothing is copied by hand.

The headers are FFmpeg's `nv-codec-headers` (MIT), tag `n12.1.14.1`. They are not vendored; the
scripts check their SHA-256 before use.

```sh
bash tools/nvdec/dump.sh            # clang
CC=gcc bash tools/nvdec/dump.sh -   # a second compiler, to stdout, for comparison
```

```powershell
powershell -ExecutionPolicy Bypass -File tools\nvdec\dump.ps1 -Header <checkout of nv-codec-headers>
```

To check that the proof can fail, change one field in `src/abi/` and run
`cargo check -p rusty_nvdec`: it must not build.
