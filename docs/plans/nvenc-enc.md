# NVENC encoder in pure Rust (`rusty_nvenc`)

Status: B0 to B5 built, 2026-12-02 (`crates/rusty_nvenc`: ABI, driver loader, CUDA device
memory, capability queries, H.264 at constant QP; Linux). B6 onward is not started. Section
10 lists what B0 to B2 found that differs from this plan as first written, section 11 what
B3 to B5 found; the census is `nvenc-abi-census.md`.

## 1. What "pure Rust NVENC" means

NVENC is not an algorithm we can re-implement. It is a hardware encoder inside NVIDIA GPUs,
driven through the driver's `nvEncodeAPI64.dll` (Windows) or `libnvidia-encode.so.1` (Linux).
The pixels are encoded by silicon, so this project is different from every codec we have
written so far.

What we can make pure Rust is everything on our side of the driver:

| Part | Today (FFmpeg and others) | Ours |
|---|---|---|
| Bindings to the NVENC API | C headers (`nv-codec-headers`), `bindgen`, a `-sys` crate | hand-written `#[repr(C)]` structs in Rust, no C header at build time |
| Loading the driver | C loader | `LoadLibrary`/`dlopen` at run time from Rust |
| GPU device and frame upload | C/C++ (D3D11 or CUDA) | D3D11 through the `windows` crate; CUDA by loading `nvcuda.dll`/`libcuda.so` at run time |
| Session, rate control, bitstream handling | C | safe Rust |

The result: **no C toolchain, no `-sys` crate and no `bindgen` in the build**, which is the
house rule. A machine without an NVIDIA GPU still builds and runs; the encoder reports
`Unsupported` cleanly.

Three limits to accept up front:

1. **It needs `unsafe`.** Every driver call is FFI. That fits the house rule (fenced unsafe
   behind a safe public API, with SAFETY comments), but there is no scalar oracle for a
   hardware call. Section 5 replaces the oracle with layout proofs and decode checks.
2. **It is not available everywhere.** No wasm, no ARM Macs, no machine without an NVIDIA
   driver. It ships as an opt-in feature and never as the default encoder.
3. **Output quality and speed belong to NVIDIA.** We can match or beat FFmpeg's *overhead*
   around the hardware, not the hardware itself.

## 2. Scope

**In scope, first release**
- H.264, HEVC and AV1 encode (AV1 only where the GPU supports it; RTX 40 series and later).
- 8-bit 4:2:0 input for all three; 10-bit for HEVC and AV1.
- Rate control: constant QP, VBR, CBR, and the constant-quality target.
- Presets P1 to P7 and the tuning modes (high quality, low latency, ultra low latency, lossless).
- Linux first, then Windows; x86-64.
- `rff` CLI names that match FFmpeg: `-c:v h264_nvenc`, `hevc_nvenc`, `av1_nvenc`.

**Later**
- B-frames as reference, lookahead, adaptive quantization knobs, 4:4:4, HDR metadata.
- Multiple sessions and multi-GPU.

**Out of scope**
- NVDEC decode: on hold (decided 2026-12-02). Zero-copy GPU transcode waits for it.
- AMD AMF and Intel Quick Sync: future sibling crates (`rusty_amf`, `rusty_qsv`), each with its
  own plan. The loader, device and session patterns carry over; the ABI does not.
- Replacing the NVIDIA driver. `rusty_nvenc` talks to NVIDIA's driver; it does not replace it
  (section 2.1).

### 2.1 The driver stays

The encoder hardware is only reachable through NVIDIA's own driver: a closed kernel module
plus the closed `libnvidia-encode` library, which speak a private protocol to the GPU's
firmware. A pure-Rust replacement for that driver is not practical. The open-source Linux
drivers do not expose NVENC, and the interface is undocumented and changes between releases.

So users keep their normal NVIDIA driver, and `rusty_nvenc` replaces the software *above* it
(what FFmpeg's `nvenc.c` and the C headers do today).

"Minimum driver version" means the oldest installed driver we agree to talk to. Each version
of the NVENC API needs a driver at least as new as it. Proposed floor: **API 12.1**, which
covers AV1 and means drivers from about spring 2023 onward. Confirm the exact driver numbers
from NVIDIA's SDK release notes in B0. Older drivers get a clear "driver too old" error.

## 3. Crate layout

Follows the pattern of the other codecs: a standalone crate plus a thin `rff` wrapper.

```
crates/rusty_nvenc/            standalone, publishable
  src/abi/                     #[repr(C)] structs, GUIDs, enums, version constants   (unsafe-free data)
  src/loader.rs                load the driver library, fetch the function table     (unsafe)
  src/device/d3d11.rs          Windows device + texture upload                       (unsafe)
  src/device/cuda.rs           CUDA context + device memory, loaded at run time      (unsafe)
  src/session.rs               open, query capabilities, configure; surfaces,        (unsafe inside, safe API)
                               mappings, output buffers and locks as guard types
  src/encoder.rs               Encoder: frames in, packets out                       (one self-borrow, Send)
  src/caps.rs, src/config.rs   Codec, Preset, CodecCapabilities, Config, Frame,      (unsafe-free data)
                               Packet
  src/lib.rs                   the public API
crates/rff-codec-nvenc/        implements rff-codec's `Encoder` trait (send_frame / receive_packet)
```

- `rusty_nvenc` is `deny(unsafe_code)` at the crate root, with `allow` only on `loader`,
  `device`, `session` and `encoder`.
- `rff-cli` gets a `nvenc` feature. Off by default until section 7's ship gates pass.
- Licence note: NVIDIA's `nvEncodeAPI.h` is MIT-licensed, so writing Rust definitions from it
  is allowed. Record this in `NOTICE.md`, and confirm the licence text of the SDK version we
  target before publishing.

## 4. Build order

Each brick ends with a check that can fail. Do not start a brick before the previous one passes.

| # | Brick | Done when |
|---|---|---|
| B0 | **Census.** List every struct, enum and GUID the first release needs, and the SDK version to target. | A table in this folder: name, size, alignment, version constant. |
| B1 | **ABI.** Write the `#[repr(C)]` definitions. | Size and field-offset assertions compile, checked against values dumped once from the real header (section 5.1). |
| B2 | **Loader.** Load the driver, read the maximum supported API version, fetch the function table. | On the dev machine it reports the driver's version; with no driver it returns `NoDriver` without panicking (`Unsupported` is kept for targets where NVENC cannot work at all). |
| B3 | **Device.** Create a CUDA context and device memory for frame upload (D3D11 comes with the Windows release). | A session opens and closes 1,000 times with no leak (handle and memory counts flat). |
| B4 | **Capabilities.** Query supported codecs, presets, profiles, input formats and per-codec limits. | Output matches what `ffmpeg -h encoder=h264_nvenc` and `nvidia-smi` report for this GPU. |
| B5 | **First frame.** Configure H.264 at constant QP, upload one NV12 frame, encode, read the bitstream. | The bitstream decodes in our own `rusty_h264` and in FFmpeg, and both decodes are identical. |
| B6 | **Streaming.** Many frames, correct timestamps, end-of-stream drain, forced keyframes, reconfigure. | Frame count in equals frame count out; timestamps are monotonic; section 5.2's gates pass on a 600-frame clip. |
| B7 | **HEVC and AV1.** Same path, different codec GUIDs and config structs. | Section 5.2's gates pass for each codec. |
| B8 | **Rate control and presets.** VBR, CBR, constant quality, P1 to P7, tuning modes, 10-bit. | Measured bitrate within the tolerance FFmpeg's NVENC hits on the same clip and settings. |
| B9 | **`rff` wrapper and CLI.** `rff-codec-nvenc`, option parsing, muxing into MP4/MKV. | `rff -i in.mp4 -c:v hevc_nvenc out.mp4` plays in FFmpeg and in a browser. |
| B10 | **Hardening.** Section 6. | All gates in section 7 pass. |

**Linux first** (decided 2026-12-02). Bricks B1 to B10 are built and gated on Linux with the
CUDA device path. The dev machine's WSL exposes `libnvidia-encode.so.1` and `libcuda.so.1`
(RTX 4060 Laptop, driver 616.64), so development runs there; B2 confirms a session actually
opens under WSL. If it does not, use a native Linux host.

**Windows second.** It reuses the ABI, session and CUDA code unchanged, so the Windows release
is B2 (loader) and B3 (device) again plus the full gate run. The D3D11 device path is added
then, because Windows capture and playback pipelines hand over D3D11 textures.

## 5. How we prove it is correct

There is no reference encoder to match bit for bit, so the proof has three layers.

### 5.1 The ABI is right (replaces `bindgen`)

A wrong struct layout does not fail loudly. The driver reads garbage and may still return
success. So:

- **One-time layout dump.** On the dev machine, compile a small C program against the real
  header with clang and print `sizeof`, `alignof` and `offsetof` for every struct in the
  census. This is a developer tool, kept in `tools/`; it is never part of the build.
- **Compile-time assertions.** Every Rust struct carries `const` assertions for those sizes
  and offsets. A wrong field breaks the build, on every platform.
- **Version constants.** Each struct's version field is built from the same formula as the
  header. Test them against the dumped values.
- **Both platforms are covered** by running the dump for Windows and Linux x86-64. (B1 found
  the two layouts identical: the header does not pack anything differently per platform, and
  both are 64-bit. See section 10.)

### 5.2 The stream is right

Run after every brick from B5 on, for each codec:

1. **Our decoder accepts it.** `rusty_h264` / `rusty_h265` / `rusty_av1d` decode every frame.
2. **A strict independent decoder agrees.** FFmpeg 9.1 decodes the same stream to
   byte-identical frames.
3. **Quality is sane.** PSNR against the source is above a floor for the QP used, so a
   wrong input format or stride shows up as a number, not as a visual check.
4. **Frame accounting.** Frames in equals frames out, in order, with the right timestamps
   and keyframe flags.
5. **Same settings as FFmpeg.** Encode the same clip with `ffmpeg -c:v h264_nvenc` using
   identical settings and compare. If the hardware is deterministic, the two bitstreams
   should be byte-identical, which would prove our configuration matches FFmpeg's field for
   field. Whether NVENC is deterministic across runs is the first thing to measure; if it
   is not, fall back to comparing size and PSNR within the run-to-run spread. (Measured in
   B5: it is deterministic, and the streams are byte-identical. See section 11.)

### 5.3 The safe API is safe

- Every `unsafe` block has a SAFETY comment naming the invariant.
- Buffers the driver writes into are owned by the session and cannot outlive it (lifetimes,
  not convention).
- Lock/unlock of bitstream and input buffers is paired by a guard type.
- Errors from the driver map to a typed `Error`; no status code is ignored.
- Miri cannot run driver calls, so the pure-data parts (`abi`, config building, bitstream
  parsing) are split so Miri and the fuzzers can cover them without a GPU.

## 6. Hardening and failure cases

- **No driver, old driver, no GPU, GPU without the codec:** each returns a distinct
  `Unsupported` reason. Never a panic, and never a silent fall-back to a software encoder.
- **Session limit:** consumer cards cap concurrent sessions. Opening one too many must
  return a clear error.
- **Device loss:** driver reset or GPU removed mid-encode ends the stream with an error and
  releases everything.
- **Resource leaks:** open/encode/close loops watched for handle, GPU memory and process
  memory growth.
- **Hostile configuration:** a fuzzer drives `Config` with random values; every result is
  either a valid stream or a typed error.
- **Driver matrix:** test the oldest driver whose API version we claim to support, and the
  newest. Refuse to run below the minimum, with the version in the message.

## 7. Measurement and ship gates

The interesting number is our overhead around the hardware, compared with FFmpeg's.

- **Speed:** frames per second and CPU time per frame against `ffmpeg -c:v *_nvenc` on the
  same clips and settings, in ABBA order with a null arm, under `rusty_alloc`. GPU work is
  not counted by callgrind, so instruction counts only judge our CPU side (upload, bitstream
  copy); wall clock judges the whole.
- **Latency:** time from `send_frame` to the matching `receive_packet`, p50/p99/max, in the
  low-latency tuning mode.
- **Copies:** count every copy of a frame and of a packet between the caller and the driver.
  The target is one upload per frame and zero extra copies of the bitstream.
- **Memory:** peak process and GPU memory at 1080p and 4K.

Ship gates for turning the feature on by default in `rff-cli`:

1. Section 5 passes for all three codecs on Linux (first release), then again on Windows.
2. No measured row slower than FFmpeg's NVENC path by more than the null arm's spread, or
   the row is listed with its cause.
3. Section 6's failure cases all return typed errors.
4. `newinternet check` passes with the feature on: no C toolchain in the graph, every
   unsafe block documented.

CI has no GPU, so CI runs the ABI assertions, the config/bitstream unit tests and the fuzz
targets. The hardware gates run on the dev machine and are recorded in the PR; a
self-hosted GPU runner is the follow-up if this becomes a maintained product.

## 8. Which skills drive which part

| Stage | Skills |
|---|---|
| House rules, crate shape, versions, unsafe doctrine | building-the-new-internet, rusty-dev |
| B0 census and where time goes | codec-analyzer, codec-six-whys-unknowns |
| B1 to B8 bring-up, round trip through our decoders and FFmpeg | codec-bringup-encoder, codec-bringup-decoder (for the oracle side) |
| Struct sizes and version constants as parameters | parameterizing-a-constant |
| Every speed, latency and memory number | codec-measurement, latency-decomposition, footprint-decomposition, instruction-counting (CPU side only) |
| Upload and bitstream path | codec-memory-copies, codec-allocations-knockout, codec-eliminate-redundancy |
| CPU-side colour conversion to NV12/P010, if we do it ourselves | codec-vectorize-kernel, codec-dense-over-scatter, codec-asm-kernel (last resort) |
| Rate control and preset defaults | codec-tune-quality, codec-rate-allocation-vs-efficiency |
| Choosing preset or tuning by content (later) | codec-content-adaptive-dispatch, codec-search-skip-gate |
| Anything that measures oddly | rusty-curiosity, rusty-compiler-leverage |
| Section 6 | openheimer (live probing), use-protection-please (static audit) |
| Replies and release notes | github-replies |

Not relevant here: codec-cache-tiles, codec-symbolic-discovery, codec-experimental and
rusty-fast-transcendentals (no hot math of ours runs on the CPU), rusty-esp-embedded,
local-first-state-safety, unslop.

## 9. Decisions (Tim, 2026-12-02)

1. **Name:** `rusty_nvenc`. AMD and Intel get their own sibling crates later.
2. **Driver:** we talk to NVIDIA's driver and do not replace it (section 2.1). The minimum
   version is API 12.1: driver 530.41.03 on Linux, 531.61 on Windows (confirmed in B0).
3. **Platforms:** Linux first, Windows second.
4. **NVDEC:** on hold.

## 10. What B0 to B2 found (2026-12-02)

Corrections to this plan as first written, from building the first three bricks.

1. **A session opens under WSL.** The open question of section 4 is answered: on the dev
   machine (RTX 4060 Laptop, driver 616.64, WSL 2) a CUDA context is created through
   `libcuda.so.1` and `nvEncOpenEncodeSessionEx` succeeds, then closes cleanly. Development
   can stay in WSL; no native Linux host is needed for B3 to B5.
2. **The Windows and Linux layouts are identical.** Section 5.1 expected the header to pack
   some structs differently per platform. It does not: the two dumps agree on every size,
   offset and bitfield position. Both targets are also 64-bit, so the dump pair never covered
   "both pointer widths". The differences that exist are not layout: the calling convention
   macro, and `GUID`/`NVENC_RECT` coming from `<windows.h>`.
3. **No layout is proven outside x86-64.** On a 32-bit target the structs are different
   sizes and a different union member is the largest. The crate compiles everywhere (wasm32
   included) and reports `Unsupported` off x86-64 Linux; ARM64 Linux would need its own dump
   before the loader is enabled there.
4. **`Unsupported` and `NoDriver` are different errors.** B2's "done when" said a machine
   with no driver returns `Unsupported`. The loader returns `NoDriver` for that, with the
   library name and the loader's message, and keeps `Unsupported` for a build target that
   cannot use NVENC. `DriverTooOld { have, need }` and `MissingSymbol` are separate too.
5. **Two version encodings.** The driver reports its maximum API version as
   `(major << 4) | minor`; the client states its own as `major | (minor << 24)`. They are easy
   to confuse and are kept as two functions.
6. **The Windows dump was made with MSVC `cl`, not clang.** The dev machine has no Windows
   clang (`C:\Program Files\LLVM\bin` is on `PATH` but does not exist; the Build Tools carry
   only `clang-format` and `clang-tidy`). MSVC is the compiler that defines the
   `x86_64-pc-windows-msvc` ABI, so it is the better witness anyway.
7. **Scope wording against API 12.1.** Rate control has three modes (constant QP, VBR, CBR);
   the "constant-quality target" of section 2 is VBR with `targetQuality`, not a fourth mode.
   The tuning modes are exactly the four listed. Presets are P1 to P7 only.
8. **Library names.** The CUDA driver library is `libcuda.so.1` on Linux (section 1 says
   `libcuda.so`, which is the development symlink and is not always installed).
9. **The crate has no dependencies.** The loader is hand-written `dlopen`/`dlsym`
   declarations; no loader crate was needed. The only dev-dependency is `rusty_alloc-api`,
   for the example binary.
10. **`Driver` is not `Send` or `Sync` yet.** The threading contract (which thread may call
    into a session, whether the CUDA context must be current) is B3's to settle; the session
    probe pushes the context around the call and pops it afterwards, as FFmpeg does.
