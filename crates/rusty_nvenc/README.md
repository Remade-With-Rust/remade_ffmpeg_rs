# rusty_nvenc

A pure-Rust front end to NVIDIA's NVENC hardware video encoder.

**Status: early.** This crate loads the driver and proves its own view of the driver's
binary interface. It cannot encode a frame yet, and it is not published. The plan is
[`docs/plans/nvenc-enc.md`](../../docs/plans/nvenc-enc.md); this is bricks B0 to B2 of it.

## What "pure Rust" means for a hardware encoder

NVENC is silicon. It is reached through NVIDIA's own driver library
(`libnvidia-encode.so.1` on Linux, `nvEncodeAPI64.dll` on Windows), and this crate does not
replace that driver. It replaces the C layer above it:

| | The usual way | Here |
|---|---|---|
| Interface definitions | `nvEncodeAPI.h`, `bindgen`, a `-sys` crate | `#[repr(C)]` types written in Rust (`src/abi/`) |
| Loading the driver | C loader, link-time dependency | opened at run time (`src/loader.rs`) |
| Build requirements | C compiler, libclang | none: no build script, no dependencies |

A machine without an NVIDIA GPU builds and runs it; loading reports a typed error.

## What works

```rust
use rusty_nvenc::{Driver, Error};

match Driver::load() {
    Ok(driver) => println!("NVENC API up to {}", driver.max_supported_version()),
    Err(Error::NoDriver { .. }) => println!("no NVIDIA driver installed"),
    Err(Error::DriverTooOld { have, need }) => println!("driver has API {have}, need {need}"),
    Err(e) => println!("{e}"),
}
```

- **`abi`**: the NVENC API 12.1 structs (36), enums (35), GUIDs (22) and version constants,
  for H.264, HEVC and AV1.
- **`Driver::load`**: loads the driver, reads the newest API version it supports, refuses a
  driver older than API 12.1, and fetches the function table.
- **`CudaContext` and `probe_session`** (Linux): create a CUDA context and open and close one
  encode session on it, to tell whether this machine can encode at all.

```sh
cargo run -p rusty_nvenc --example nvenc_probe
```

On the development machine (RTX 4060 Laptop, driver 616.64, under WSL 2):

```
rusty_nvenc speaks NVENC API 12.1
driver library: libnvidia-encode.so.1
driver: loaded, maximum supported NVENC API version 13.1
cuda: context on device 0: NVIDIA GeForce RTX 4060 Laptop GPU
session: opened and closed
```

## Platforms

| Target | ABI layout proof | `Driver::load` |
|---|---|---|
| Linux x86-64 | yes | loads the driver |
| Windows x86-64 | yes | `Error::Unsupported` for now; the Windows loader is the next platform step |
| anything else, wasm32 included | constants only | `Error::Unsupported` |

Minimum NVIDIA driver for API 12.1: **530.41.03 on Linux, 531.61 on Windows.**

## How the ABI is kept correct

A wrong struct layout does not fail loudly: the driver reads garbage and may still return
success. So the definitions are not trusted, they are checked.

A small C program (`tools/nvenc/layout_dump.c`, a developer tool that cargo never runs)
includes the real header and prints what the C compiler sees: every struct's size and
alignment, every field's offset and size, every bitfield's position, every version constant,
enum value and GUID. Its output for Linux (clang) and Windows (MSVC) is committed in
`src/abi/layout/`, in the form of Rust macro calls, and `src/abi/layout.rs` turns each line
into a `const` assertion. A wrong field type, a missing field or a mistyped GUID byte is a
compile error.

The struct version constants the driver checks are not copied from the header either: each is
computed from the one API version constant by the header's formula.

Details and the full list: [`docs/plans/nvenc-abi-census.md`](../../docs/plans/nvenc-abi-census.md).

## `unsafe`

The crate root is `#![deny(unsafe_code)]`. Three private modules allow it, each behind a safe
public API and each block with a `// SAFETY:` comment:

| Module | Why |
|---|---|
| `loader` | `dlopen`/`dlsym`, and the two calls the driver exports |
| `device::cuda` | calls into the CUDA driver library |
| `session` | calls through the driver's function table |

`abi` is data only and has none. One public function is `unsafe`: `Driver::load_from`, which
loads a library the caller names and so asks the caller to vouch for it. `Driver::load` is the
safe form.

The library never sets a global allocator. The example runs under `rusty_alloc`, as every
binary in this workspace does.

## Tests

```sh
cargo test -p rusty_nvenc                                          # no GPU needed
cargo test -p rusty_nvenc --test driver -- --ignored --nocapture    # needs an NVIDIA GPU
```

## Licence

Apache-2.0. The interface definitions are derived from NVIDIA's MIT-licensed
`nvEncodeAPI.h`; see [`NOTICE.md`](NOTICE.md).
