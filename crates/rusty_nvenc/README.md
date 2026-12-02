# rusty_nvenc

A pure-Rust front end to NVIDIA's NVENC hardware video encoder.

**Status: early.** On Linux it encodes H.264 at constant QP from NV12 frames, and reports
what the GPU's encoder can do. HEVC, AV1, bitrate rate control and the `rff` wrapper are not
built yet, nothing is tuned for speed, and it is not published. The plan is
[`docs/plans/nvenc-enc.md`](../../docs/plans/nvenc-enc.md); this is bricks B0 to B5 of it.

## What "pure Rust" means for a hardware encoder

NVENC is silicon. It is reached through NVIDIA's own driver library
(`libnvidia-encode.so.1` on Linux, `nvEncodeAPI64.dll` on Windows), and this crate does not
replace that driver. It replaces the C layer above it:

| | The usual way | Here |
|---|---|---|
| Interface definitions | `nvEncodeAPI.h`, `bindgen`, a `-sys` crate | `#[repr(C)]` types written in Rust (`src/abi/`) |
| Loading the driver | C loader, link-time dependency | opened at run time (`src/loader.rs`) |
| GPU memory for frames | CUDA toolkit headers and libraries | `libcuda.so.1` opened at run time (`src/device/cuda.rs`) |
| Build requirements | C compiler, libclang | none: no build script, no dependencies |

A machine without an NVIDIA GPU builds and runs it; loading reports a typed error.

## Encoding

```rust
use rusty_nvenc::{Config, Encoder, Frame, RateControl};

fn encode(nv12_frames: &[Vec<u8>], width: u32, height: u32) -> Result<Vec<u8>, rusty_nvenc::Error> {
    let mut config = Config::h264(width, height);   // preset P4, high-quality tuning
    config.rate_control = RateControl::const_qp(23);
    config.gop_length = Some(60);
    config.b_frames = Some(0);
    let mut encoder = Encoder::new(&config)?;

    let mut stream = Vec::new();
    for (i, data) in nv12_frames.iter().enumerate() {
        let frame = Frame::from_nv12(data, width, height, i as u64)?;
        if let Some(packet) = encoder.encode(&frame)? {
            stream.extend_from_slice(&packet.data);  // Annex B; packet.keyframe marks IDRs
        }
    }
    encoder.finish()?;
    while let Some(packet) = encoder.receive_packet()? {
        stream.extend_from_slice(&packet.data);
    }
    Ok(stream)
}
```

- `Encoder::new(&Config)` loads the driver, creates a CUDA context and opens a session.
  `Encoder::with_session(session, &config)` starts one on a session the caller opened, so
  several encoders can share one driver and one context.
- `send_frame`, `receive_packet` and `finish` are the three calls underneath, in the shape of
  `rff-codec`'s encoder trait. `encode` is `send_frame` then `receive_packet`.
- A `Frame` borrows its two planes with their strides. It is uploaded during the call; nothing
  is kept.
- A `Packet` owns its bytes and carries the frame's own timestamp, duration and index, the
  picture type and a keyframe flag. Packets come out in decode order, which differs from input
  order only with B-frames.
- When every input surface is in use, `send_frame` returns `Error::QueueFull` and takes
  nothing: collect packets and send the frame again.
- A frame is copied once (host planes to GPU memory, no staging buffer) and a packet once (the
  driver's buffer to the `Vec`).

## Capabilities

```rust
use std::sync::Arc;
use rusty_nvenc::{Codec, CudaContext, Driver, Session};

fn main() -> Result<(), rusty_nvenc::Error> {
    let session = Session::open(Arc::new(Driver::load()?), Arc::new(CudaContext::create(0)?))?;
    for codec in session.codecs()? {
        let caps = session.capabilities(codec)?;
        println!("{codec}: up to {}x{}, {} B-frames, 10-bit: {}",
            caps.max_width(), caps.max_height(), caps.max_b_frames(), caps.supports_10bit());
    }
    Ok(())
}
```

`CodecCapabilities` lists the profiles, presets and input formats the driver offers and holds
every capability value API 12.1 defines (`get`, `iter`), with named accessors for the common
limits. `cargo run -p rusty_nvenc --example nvenc_probe -- --all` prints all of it.

On the development machine (RTX 4060 Laptop, driver 616.64, under WSL 2):

| | H.264 | HEVC | AV1 |
|---|---|---|---|
| Profiles | baseline, main, high, high 4:4:4, stereo | main, main10, rext | main |
| Presets | P1 to P7 | P1 to P7 | P1 to P7 |
| Frame size | 145x49 to 4096x4096 | 129x33 to 8192x8192 | 192x128 to 8192x8192 |
| B-frames, at most | 7 | 5 | 31 (7 without a hierarchical GOP) |
| 10-bit | no | yes | yes |
| 4:4:4 | yes | yes | no |
| Lossless | yes | yes | no |
| Lookahead, temporal AQ | yes | yes | yes |
| Weighted prediction | yes | yes | no |
| Interlaced | no | no | no |

`tools/nvenc/caps_vs_ffmpeg.sh` checks these against what FFmpeg's NVENC encoders accept on
the same GPU, limit by limit.

## Errors

Every failure is a variant of `Error`; nothing panics on a driver or platform problem, and
nothing falls back to software.

| Variant | Meaning |
|---|---|
| `Unsupported` | this build target cannot use NVENC |
| `NoDriver`, `NoCuda` | the NVIDIA driver library is not installed |
| `DriverTooOld { have, need }` | the driver's newest NVENC API is older than 12.1 |
| `MissingSymbol`, `IncompleteFunctionTable` | the library is not a usable NVENC driver |
| `Driver { call, status, detail }` | a driver call failed; `detail` is the driver's own description |
| `Cuda { call, code }` | a CUDA call failed |
| `InvalidConfig`, `UnsupportedConfig` | the configuration is wrong anywhere, or beyond this GPU |
| `InvalidFrame` | a plane is too small for the frame size; nothing was sent |
| `InvalidCall`, `QueueFull` | the call does not fit the encoder's state |

## Threads

| Type | `Send` | `Sync` | Why |
|---|---|---|---|
| `Driver` | yes | yes | a library handle and a function table that never changes after loading |
| `CudaContext` | yes | yes | a CUDA context is made current per thread, and the CUDA driver API is thread-safe |
| `Session` | yes | no | the driver allows one call at a time per session, from any thread |
| `Encoder` | yes | no | it owns a session and everything made from it |

No CUDA context is ever left current on a thread. Every driver call pushes the context and
pops it again through a guard (also on unwind), so it does not matter which thread creates,
uses or drops any of these. An `Encoder` can be built on one thread, fed on another and
dropped on a third; several encoders on several threads can share one `Driver` and one
`CudaContext`. Both are tested on hardware.

## Platforms

| Target | ABI layout proof | What runs |
|---|---|---|
| Linux x86-64 | yes | everything above |
| Windows x86-64 | yes | `Error::Unsupported` for now; the Windows loader is the next platform step |
| anything else, wasm32 included | constants only | `Error::Unsupported` |

The crate builds everywhere. `Encoder`, `Config`, `Frame`, `Packet` and the capability types
exist on every target, so code that uses them compiles everywhere; `Session` and `CudaContext`
exist only where they can work.

Minimum NVIDIA driver for API 12.1: **530.41.03 on Linux, 531.61 on Windows.**

## How the ABI is kept correct

A wrong struct layout does not fail loudly: the driver reads garbage and may still return
success. So the definitions are not trusted, they are checked.

A small C program (`tools/nvenc/layout_dump.c`, a developer tool that cargo never runs)
includes the real headers and prints what the C compiler sees: every struct's size and
alignment, every field's offset and size, every bitfield's position, every version constant,
enum value and GUID. Its output for Linux (clang) and Windows (MSVC) is committed in
`src/abi/layout/`, in the form of Rust macro calls, and `src/abi/layout.rs` turns each line
into a `const` assertion. A wrong field type, a missing field or a mistyped GUID byte is a
compile error. The one CUDA struct the crate passes to `libcuda` is covered the same way.

The struct version constants the driver checks are not copied from the header either: each is
computed from the one API version constant by the header's formula.

This proof is the only layout check there is. The driver's own version check is not one: on
the development machine it accepts a struct revision one higher or lower than the right one
and encodes normally (see the negative controls below).

Details and the full list: [`docs/plans/nvenc-abi-census.md`](../../docs/plans/nvenc-abi-census.md).

## How the streams are checked

There is no reference encoder to match, so each stream goes through gates
(`tools/nvenc/gate.sh`, on a machine with a GPU):

1. our own H.264 decoder (`rusty_h264`) decodes every picture;
2. FFmpeg decodes the same stream to byte-identical frames;
3. PSNR against the source, per plane, computed in our code, is above a floor;
4. one packet per frame, every frame exactly once, timestamps intact, keyframe flags equal
   to the slice types in the bitstream;
5. the same encode again gives the same bytes, and so does `ffmpeg -c:v h264_nvenc` with
   matching settings.

On the development machine the hardware is deterministic, and with the settings matched our
streams are **byte-identical to FFmpeg's** across profiles, entropy coders, B-frame counts,
QPs and presets. That makes gate 5 an exact check of the configuration we send.

Negative controls (`--features fault-injection`, hardware tests): a wrong struct version is a
typed error (`NV_ENC_ERR_INVALID_VERSION`); a wrong pitch or plane layout at registration is a
typed error or a picture at 5 to 10 dB, which gate 3 fails. Two mistakes the driver does not
catch are recorded as tests: a struct revision off by one is accepted, and the per-picture
pitch is ignored for registered surfaces.

## `unsafe`

The crate root is `#![deny(unsafe_code)]`. Four private modules allow it, each behind a safe
public API and each block with a `// SAFETY:` comment:

| Module | Why |
|---|---|
| `loader` | `dlopen`/`dlsym`, the two calls the driver exports, `Send`/`Sync` for `Driver` |
| `device::cuda` | calls into the CUDA driver library, `Send`/`Sync` for `CudaContext` |
| `session` | calls through the driver's function table, reading a locked bitstream, `Send` for `Session` |
| `encoder` | the encoder's borrow of its own session, and `Send` for `Encoder` |

Inside, lifetimes tie every driver object to what it depends on: surfaces and output buffers
borrow their session, a mapping owns its surface, a bitstream lock borrows its buffer, and
each releases itself on drop in the order the driver needs.

`abi` is data only and has none. One public function is `unsafe`: `Driver::load_from`, which
loads a library the caller names and so asks the caller to vouch for it. `Driver::load` is the
safe form.

The library never sets a global allocator. The examples run under `rusty_alloc`, as every
binary in this workspace does.

## Tests

```sh
cargo test -p rusty_nvenc                 # no GPU needed

# With an NVIDIA GPU (Linux):
cargo test -p rusty_nvenc --release --features fault-injection -- --ignored --test-threads 1
cargo run -p rusty_nvenc --release --example nvenc_probe -- --all
cargo run -p rusty_nvenc --release --example nvenc_leak -- 1000
bash tools/nvenc/gate.sh clip.nv12 1280 720 clip
```

## Licence

Apache-2.0. The interface definitions are derived from NVIDIA's MIT-licensed
`nvEncodeAPI.h`; see [`NOTICE.md`](NOTICE.md).
