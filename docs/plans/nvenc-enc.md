# NVENC encoder in pure Rust (`rusty_nvenc`)

Status: B0 to B5 built, 2026-12-02 (`crates/rusty_nvenc`: ABI, driver loader, CUDA device
memory, capability queries, H.264 at constant QP; Linux), and B7 (HEVC Main and Main 10, and
AV1 8- and 10-bit, at constant QP; AV1 2026-12-03). The rest of B6, and B8 onward, are not
started. Section 10 lists what B0 to B2 found that differs from this plan as first written,
section 11 what B3 to B5 found, section 12 what the first speed hunt found, section 13 the part
of B6 that is built (decode timestamps), section 14 what HEVC found, section 15 what AV1 found;
the census is `nvenc-abi-census.md`. Section 16 plans the native Windows x86-64 port (W1 to W8, HEVC first), and section 17
records what it found (2026-12-05, draft PR #307): HEVC, H.264 and AV1 byte-identical to
FFmpeg natively, CBR/VBR with a VBV buffer, forced IDR and `Encoder::reconfigure`.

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
| B4 | **Capabilities.** Query supported codecs, presets, profiles, input formats and per-codec limits. | Output agrees with what FFmpeg's NVENC encoders accept on this GPU: each limit is tried at the limit and one step past it (`tools/nvenc/caps_vs_ffmpeg.sh`). `ffmpeg -h` lists what FFmpeg compiled in and is the same on every GPU. |
| B5 | **First frame.** Configure H.264 at constant QP, upload one NV12 frame, encode, read the bitstream. | The bitstream decodes in our own `rusty_h264` and in FFmpeg, and both decodes are identical. |
| B6 | **Streaming.** Many frames, correct timestamps, decode timestamps for B-frame streams (a packet has its frame's presentation timestamp and its place in decode order, not yet a decode timestamp), end-of-stream drain, forced keyframes, reconfigure. | Frame count in equals frame count out; presentation timestamps are the frames' own and decode timestamps are monotonic and never after presentation; section 5.2's gates pass on a 600-frame clip. |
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
5. **Byte-identical to FFmpeg at the same settings.** Encode the same clip with
   `ffmpeg -c:v h264_nvenc` (or `hevc_nvenc`, `av1_nvenc`) using identical settings. The two
   bitstreams must be byte-identical, which proves our configuration matches FFmpeg's field
   for field. This is a hard gate since B5 measured that the hardware is deterministic and
   that the bytes do match (section 11.1, which also lists the settings FFmpeg applies
   without saying so). When the streams differ, `tools/nvenc/nalcmp.py` tells whether the
   pictures or only the headers do. A setting FFmpeg cannot express is exempt and is listed
   as such. Rate-controlled modes are held to this too unless B8 measures that they cannot
   be.

### 5.3 The safe API is safe

- Every `unsafe` block has a SAFETY comment naming the invariant.
- Buffers the driver writes into are owned by the session and cannot outlive it (lifetimes,
  not convention).
- Lock/unlock of bitstream and input buffers is paired by a guard type.
- Nothing the driver still holds is released before the driver has been flushed. A frame
  the driver keeps back (B-frames, lookahead) keeps using its input and output buffer;
  releasing them first crashes inside the driver (section 11.4). The types enforce the
  order; no sequence of safe calls and drops may crash.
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

## 11. What B3 to B5 found (2026-12-02)

Device memory, capabilities and the first H.264 frames, on the dev machine (RTX 4060 Laptop,
driver 616.64, WSL 2, FFmpeg 8.0.1 from Ubuntu for every comparison). What turned out
different from the plan, and what the later bricks should take from it.

### 11.1 The hardware is deterministic, and FFmpeg's stream can be matched byte for byte

Section 5.2 item 5 asked whether NVENC is deterministic. It is: the same input and settings
gave the same bytes on every run, on every clip and setting tried.

With the settings matched, our stream is **byte-identical to `ffmpeg -c:v h264_nvenc`**. So
from B6 on, gate 5 is an exact comparison: a stream that differs from FFmpeg's at matched
settings means a configuration field differs, and `tools/nvenc/nalcmp.py` says whether the
pictures or only the headers differ.

Matching took four findings, none of them visible in `ffmpeg -h`:

1. **FFmpeg's `-qp N` is the P-frame QP only.** I and B QPs come from `i_qfactor` and
   `b_qfactor`, whose library defaults (0.8 and 1.25) give QP 18 for I frames at `-qp 23`.
   The gate passes `-i_qfactor 1 -b_qfactor 1` and zero offsets.
2. **FFmpeg's default profile is Main**, the driver preset's is High.
3. **The VUI bitstream restriction changes the pictures, not only the header.** FFmpeg sets
   `bitstreamRestrictionFlag`. With it off, the two streams had identical IDR pictures and
   identical first 15 P pictures, then diverged in the middle of a slice: the flag makes
   the driver signal, and obey, a motion vector range. This was the only setting that changed
   slice data. (Refuted on the way: FFmpeg's default 2 Mbit/s bitrate and VBV. They change
   the HRD fields of the SPS and nothing else at constant QP.)
4. **FFmpeg always asks for the picture timing SEI and one slice per picture**, and passes
   its default bitrate, which the driver writes into the SPS; `-b:v 0` leaves it out.

`H264Options` has the three switches this needs (`picture_timing_sei`,
`bitstream_restriction`, `slices`); `tools/nvenc/gate.sh` sets them on both sides.

Also: FFmpeg's `-g 1` does not give intra-only with NVENC (it leaves the preset's B-frames
in place and the driver refuses: "Gop Length should be greater than number of B frames +
1"). Its intra-only is `-g 0`. Ours is `gop_length = Some(1)`, which sets the P distance to
0 as the header requires, and matches `-g 0` byte for byte.

FFmpeg here is built against a newer header (API 13) than the 12.1 we speak. The streams
are identical all the same.

### 11.2 The stream gates (section 5.2), as run

`tools/nvenc/gate_matrix.sh`, QP 23, GOP 30, preset P4, Main profile unless the cell says
otherwise. Five clips: `testsrc2` and `mandelbrot` (FFmpeg generators, 60 frames, 1280x720),
a screen recording (real, 120 frames, 1280x720), and two camera clips (`foreman` CIF, 20
frames; `shields` 720p, 8 frames; both as long as the files on this machine are). Run on the
final code.

| Clip and setting | Our decoder, PSNR, accounting | FFmpeg decode identical | Same bytes on a rerun | Bytes vs `ffmpeg h264_nvenc` | Size | PSNR Y/U/V, dB |
|---|---|---|---|---|---:|---|
| `foreman` CIF | pass | yes | yes | identical | 87,574 | 40.46 / 43.63 / 46.51 |
| ... High profile | pass | yes | yes | identical | 84,846 | 40.44 / 43.63 / 46.49 |
| ... High, 8x8 transform off | pass | yes | yes | no FFmpeg equivalent | 87,576 | 40.46 / 43.63 / 46.51 |
| ... Baseline | pass | yes | yes | identical | 96,144 | 40.46 / 43.63 / 46.51 |
| ... CAVLC | pass | yes | yes | identical | 96,144 | 40.46 / 43.63 / 46.51 |
| ... 2 B-frames | pass | yes | yes | identical | 89,791 | 40.49 / 43.69 / 46.57 |
| ... 3 B-frames, High | pass | yes | yes | identical | 87,276 | 40.50 / 43.72 / 46.63 |
| ... 4 B-frames, High | pass | yes | yes | identical | 88,676 | 40.49 / 43.72 / 46.67 |
| ... QP 10 | pass | yes | yes | identical | 502,463 | 49.39 / 50.41 / 51.10 |
| ... QP 35 (floor 30 dB) | pass | yes | yes | identical | 18,333 | 33.77 / 39.33 / 41.30 |
| ... intra-only (FFmpeg `-g 0`) | pass | yes | yes | identical | 286,621 | 41.04 / 43.99 / 46.68 |
| ... preset P1 | pass | yes | yes | identical | 93,297 | 40.35 / 43.58 / 46.44 |
| ... preset P7 | pass | yes | yes | identical | 86,952 | 40.49 / 43.64 / 46.48 |
| ... 2 B-frames, packets collected late | pass | yes | yes | identical | 89,791 | 40.49 / 43.69 / 46.57 |
| ... stride 40 bytes wider than the frame | pass | yes | yes | identical | 87,574 | 40.46 / 43.63 / 46.51 |
| `mandelbrot` 720p | pass | yes | yes | identical | 1,815,438 | 47.15 / 45.58 / 45.11 |
| screen recording 720p | pass | yes | yes | identical | 606,316 | 53.47 / 80.12 / 70.25 |
| `shields` 720p | pass | yes | yes | identical | 551,456 | 39.47 / 41.16 / 43.69 |
| `testsrc2` 720p | pass | yes | yes | identical | 1,273,846 | 51.33 / 48.89 / 49.35 |

19 of 19 cells pass gates 1 to 4. 18 of the 18 cells FFmpeg can express are byte-identical
to its stream.

- **Gate 1, our decoder.** `rusty_h264` 0.17.4 decoded every stream and refused nothing
  NVENC emitted: CABAC and CAVLC, Baseline, Main and High, the 8x8 transform, B-frames (2,
  3 and 4, with reordering), multiple reference frames, picture timing and buffering period
  SEI, VUI with HRD. No configuration had to be constrained for it.
- **Gate 2, FFmpeg.** Byte-identical frames to `rusty_h264`'s in every cell. FFmpeg's own
  NVENC streams decode identically in both decoders too.
- **Gate 3, PSNR**, per plane, in our code. At QP 23: 39.5 to 40.5 dB luma on camera
  content, 47 to 51 dB on the generators. The floor is 35 dB (30 dB at QP 35). A wrong
  pitch measures 7 to 10 dB.
- **Gate 4, accounting.** One packet per frame, every frame once, keyframe flag equal to
  "the packet holds an IDR slice", an IDR exactly every GOP.
- **Gate 5.** Above.

The preset decides more than speed. P4 with high-quality tuning defaults to a GOP of 250
and 3 B-frames; the low-latency tunings default to an infinite GOP and no B-frames.

### 11.3 Negative controls: what the driver catches and what it does not

Each control puts one mistake into what is sent (`--features fault-injection`).

| Mistake | Result |
|---|---|
| Struct version 0, wrong API version, marker bits or bit 31 missing, far revision | typed error, `NV_ENC_ERR_INVALID_VERSION` |
| **Struct revision one too high or one too low** | **accepted; encodes normally** |
| Surface registered with the frame width as pitch (real pitch 1536 at 1280 wide) | stream at 9 dB; gate 3 fails |
| Surface registered with a pitch larger than the real one | typed error, `NV_ENC_ERR_RESOURCE_REGISTER_FAILED` |
| NV12 surface registered as planar IYUV | luma 51 dB, chroma 5 dB; gate 3 fails on chroma only |
| A caller's stride smaller than the real one (still at least the width) | stream at 10 dB; gate 3 fails |
| A caller's plane too short for its stride | typed error, `InvalidFrame`, before anything is sent |
| **Wrong `inputPitch` in the per-picture parameters** | **no effect at all** |

Three consequences:

1. **The driver's version check is not a layout check.** This driver (API 13.1) accepts
   revisions 5, 6 and 7 of `NV_ENC_INITIALIZE_PARAMS` and `NV_ENC_PIC_PARAMS` where 12.1
   says 6, and 7 to 9 of `NV_ENC_CONFIG` where 12.1 says 8. A struct laid out for a
   neighbouring revision would be read without complaint. The compile-time layout proof of
   section 5.1 is the only guard; "the driver would have refused it" is not an argument.
2. **The pitch that matters is the one given at registration.** `inputPitch` of
   `NV_ENC_PIC_PARAMS` is ignored for a registered CUDA surface, so it cannot be relied on
   as a cross-check. CUDA picks the pitch (1536 for 1280 wide, 1024 for 640, 512 for 352):
   it is never the width, and assuming so is the classic mistake.
3. **PSNR has to be per plane.** The plane-layout mistake leaves luma perfect.

### 11.4 A crash, and the rule it taught

The first full run of the hardware tests ended in SIGSEGV inside `nvEncDestroyEncoder`
(in `libnvcuvid`, called from the encode library), in the test that drops an encoder
mid-stream. It had passed twice before.

Cause, isolated with one scenario per process:

| Teardown, with a frame held back by the driver (B-frames, no end of stream) | Result |
|---|---|
| unmap and destroy the buffers, then destroy the encoder (what we did) | SIGSEGV, 6 of 6 |
| unmap and destroy the buffers, then end of stream, then destroy | SIGSEGV, 6 of 6 |
| destroy the encoder only, releasing no buffer | survives, 6 of 6 |
| end of stream first, then the buffers, then destroy (FFmpeg's order) | survives, 6 of 6 |

So it is a use-after-free inside the driver: a frame the driver holds keeps using its mapped
input and its output buffer, and the driver writes held frames out when it is flushed or
destroyed. Releasing those buffers first leaves it writing into freed objects. Without
B-frames nothing is held and nothing crashed, in any order. One held-frame scenario survived
the bad order by luck, which is why the test had passed.

The rule (FFmpeg's `nvenc.c` states it: "the encoder has to be flushed before it can be
closed") is now enforced by the types in `session.rs`, not by the encoder's good manners:

- a submitted input moves into its output buffer and can be taken back only after the
  output has been locked;
- dropping an output buffer whose picture has not been read first sends end of stream, then
  unmaps, unregisters and destroys;
- if that flush fails, the buffer and its surface are leaked instead of released;
- `Encoder::drop` flushes first as well, so the normal teardown is in the documented order.

Proof: the crashing scenario (5 encoders with 1 to 4 B-frames, each dropped while the
driver holds a frame) run 500 times in 500 fresh processes, 500 passes; the original test
30 of 30; a randomised test (random B-frames, GOP, frame count, forced keyframes, packets
collected or not, finished or not, drained or not, then drop) 400 rounds in one process, 250
of them dropped with frames outstanding, and an encoder made afterwards still gives the
reference bytes. With the flush removed, both new tests die with SIGSEGV.

Two additions came out of the stress test: `Config::validate` refuses a GOP that cannot
hold its B-frames (the driver's rule: GOP greater than B-frames plus 1; intra-only excepted),
and `Tuning::Lossless` is refused until it is built.

### 11.5 Threads

Decided in B3 (section 10 item 10 left it open):

| Type | `Send` | `Sync` | Reason |
|---|---|---|---|
| `Driver` | yes | yes | a library handle and a function table that never changes |
| `CudaContext` | yes | yes | contexts are made current per thread; the CUDA driver API is thread-safe |
| `Session` | yes | no | one call at a time per session, from any thread |
| `Encoder` | yes | no | owns its session and everything made from it |

No context is left current on any thread: every driver call pushes it and pops it through a
guard. Tested on hardware: an encoder built on one thread, fed on a second and dropped on a
third; and three threads encoding at once through one shared `Driver` and `CudaContext`,
each with its own session. All gave the reference bytes.

Inside the crate, every driver object borrows what it depends on (surface and output buffer
borrow the session, a mapping owns its surface, a bitstream lock borrows its buffer). The
`Encoder` owns the session and the objects that borrow it in one struct, which the borrow
checker cannot express; that is one `unsafe` block and one `unsafe impl Send`, both in
`encoder.rs`, and the reason `encoder` joins the modules that allow `unsafe`.

### 11.6 Leak gate (B3)

`nvenc_leak`, 1,000 iterations each, 1280x720 H.264, after a 20-iteration warm-up. Process
numbers from `/proc/self`; GPU memory from `cuMemGetInfo`.

| Each iteration | Resident memory, KiB | GPU memory in use, KiB | File descriptors | Mappings |
|---|---|---|---|---|
| opens a session on a shared driver and context, starts an encoder (7 surfaces and buffers), drops it | 111,712 → 111,712 | 1,117,696 → 1,117,696 | 22 → 22 | 166 → 166 |
| the same, and encodes 3 frames | 115,936 → 116,320 (+384 in the first half, 0 in the second) | 1,117,696 → 1,117,696 | 22 → 22 | 165 → 165 |
| also loads the driver and creates the CUDA context each time | 124,996 → 124,292 (no trend) | 1,117,696 → 1,117,696 | 22 → 22 | 168 → 168 |
| control: forgets the encoder instead of dropping it, per iteration | +2,300 | +38,496 (37.6 MiB) | 0 | +3 |

Flat. The control shows the instruments can see a leak: one forgotten encoder moves
resident memory, GPU memory and the mapping count. `nvidia-smi` was read as well; it swung
between 0.4 and 4.8 GiB during these runs because another process was using the GPU, while
`cuMemGetInfo` (which under WSL follows this process) did not move, so it is the usable
number. No session limit was met: 12 sessions were open at once in the control.

### 11.7 Capabilities (B4)

`ffmpeg -h encoder=h264_nvenc` cannot be the reference the plan named: it lists what FFmpeg
compiled in (options, 17 pixel formats), the same on every GPU. What a GPU supports only
shows when FFmpeg is asked to encode. So `tools/nvenc/caps_vs_ffmpeg.sh` predicts from each
capability value whether a two-frame FFmpeg encode will be accepted, at the limit and one
step past it, and runs it.

53 of 57 rows agree. All of H.264 (19 rows) and HEVC (19 rows) agree: 10-bit, 4:4:4,
lossless, interlaced, lookahead, temporal AQ, weighted prediction, B-frames at the limit and
one past it, B-frames as reference, and the largest and smallest frame sizes with one step
past each. The four that disagree are all AV1, and none is a wrong answer from our query:

| AV1 row | Capability says | FFmpeg / driver | Why |
|---|---|---|---|
| 31 B-frames | allowed (`NUM_MAX_BFRAMES` 31) | refused | the driver: "For non-Hierarchical-GOP, number of B-frames must be <= 7" |
| B-frames as reference, "each" | value 7, non-zero | refused by FFmpeg | FFmpeg accepts only the values 1 and 3; 7 is not in the 12.1 header |
| a block under the minimum width (176x128) | refused (`WIDTH_MIN` 192) | encoded | open, below |
| a block under the minimum height (192x112) | refused (`HEIGHT_MIN` 128) | encoded | open, below |

| | H.264 | HEVC | AV1 |
|---|---|---|---|
| Profiles | baseline, main, high, high 4:4:4, stereo | main, main10, rext | main |
| Presets | P1 to P7 | P1 to P7 | P1 to P7 |
| Input formats | NV12 YV12 IYUV YUV444 ARGB ABGR AYUV ARGB10 ABGR10 | those plus YUV420_10BIT YUV444_10BIT | NV12 YV12 IYUV YUV420_10BIT ARGB ABGR AYUV ARGB10 ABGR10 |
| Frame size, as reported | 145x49 to 4096x4096 | 129x33 to 8192x8192 | 192x128 to 8192x8192 |
| B-frames, at most | 7 | 5 | 31 |
| 10-bit | no | yes | yes |
| 4:4:4 | yes | yes | no |
| Lossless | yes | yes | no |
| Lookahead, temporal AQ | yes | yes | yes |
| Weighted prediction | yes | yes | no |
| Interlaced | no | no | no |
| Encoder engines | 1 | 1 | 1 |

Three things about what the capability values mean:

1. **AV1 `NUM_MAX_BFRAMES` is 31, but only with a hierarchical GOP.** A flat GOP stops at
   7; the driver says so in its error text. B7 has to cap B-frames by GOP structure, not by
   this value alone.
2. **`SUPPORT_BFRAME_REF_MODE` is 7 for AV1.** The 12.1 header documents 0 to 3. FFmpeg
   tests the value for equality with 1 or 3 and so refuses "each" for AV1 on this GPU;
   whether the driver would take it is for B7 to find out by encoding.
3. **OPEN: AV1's reported minimum size is not the driver's real one.** The capability says
   192x128. Through FFmpeg the driver encodes 144x128, 160x96 and 192x80,
   and refuses 128x128 and 192x64: its real minimum is somewhere in 129..144 by 65..80. It is not explained. For H.264 and
   HEVC the reported minimum and the driver's behaviour agree at every size tried (146x50
   and 130x34 accepted, one block less refused). This does not touch H.264; B7 has to
   settle it before AV1 sizes are validated from the capability.

### 11.8 Smaller things

1. **`frameIdx` of the locked bitstream is not the input frame's index** once B-frames
   reorder; it counts in encode order. The one value the driver carries from a frame to its
   picture is the timestamp. The encoder passes the frame index as `inputTimeStamp` and
   keeps the caller's timestamp and duration on its own side. (Gate 4 caught this on the
   first B-frame run.)
2. **None of the 19 deferred structs was needed.** One CUDA struct (`CUDA_MEMCPY2D`) was
   added to the layout proof, from `dynlink_cuda.h` of the same pinned checkout.
3. **Driver errors carry the driver's own text** (`nvEncGetLastErrorString`) in
   `Error::Driver { detail }`, when it has one. For a refused configuration it is the only
   useful part ("Gop Length should be greater than number of B frames + 1"). It is not
   always there: after a refused struct version the driver still says "Success.", and after
   a failed registration its buffer held bytes that are not text. Both read as empty.
4. **`rusty_h264` is a dev-dependency** of `rusty_nvenc` (hardware tests and the gate
   example). The crate still has no normal and no build dependencies.
5. **Output is collected lazily.** `send_frame` never blocks on the encode; the lock in
   `receive_packet` does. A caller that sends several frames before collecting lets the
   driver work ahead, up to the pool size. No timing has been taken; that is B6 and
   section 7.

### 11.9 Changes made to the plan from this

- **Section 5.2 item 5** is now a hard gate, for B6 to B8 and for HEVC and AV1: bytes equal
  to FFmpeg's at matched settings, with `nalcmp.py` as the first tool when they are not.
  Rate-controlled modes may not be reproducible this way if FFmpeg's bitrate bookkeeping
  differs from ours; that is to be measured in B8, not assumed.
- **B4's "done when"** now reads "agrees with what FFmpeg's NVENC encoders accept on this
  GPU", not `ffmpeg -h`.
- **B6** now names decode timestamps for B-frame streams (the packet has `pts` and its
  position in decode order, not a `dts`).
- **Section 5.3** gains the flush-before-release rule of 11.4.
- **B7** inherits the three capability notes of 11.7.
- **Section 6, driver matrix:** "a driver newer than the header" already holds (API 13.1
  driver, 12.1 client).
- **Windows:** unchanged. The session, encoder and gates carry over; the loader and the
  CUDA library name are what is missing.

## 12. What the speed hunt found (2026-12-02)

0.1.0 used less CPU than FFmpeg's `h264_nvenc` and still took more wall time at 1080p (1.21
times at preset P1). Same machine as section 11: WSL 2, where every driver call crosses into
the Windows host, with the desktop using the GPU's 3D engine throughout (20 to 40%) and
another session using the CPU. Native Linux has not been measured, and the split between
stages may differ there.

### 12.1 Where one frame's time went

The `stage-timing` feature of the crate times and counts every per-frame driver call
(`rusty_nvenc::probe`); the bench prints the table. 1080p `testsrc2`, P1, Main, no B-frames,
QP 27, 1800 frames, pinned to one core. Microseconds per frame; 0.1.0 over three runs, the
delay column over two runs for the four large stages and five for the total.

| Stage | Calls per frame | 0.1.0 | With an output delay of 2 |
|---|---|---|---|
| `nvEncLockBitstream` | 1 | 1514 to 1596 (57 to 60%) | 345 to 387 |
| `nvEncEncodePicture` | 1 | 447 to 524 | 385 to 426 |
| `cuMemcpy2D`, luma and chroma | 2 | 430 to 514 | 379 to 412 |
| `nvEncUnlockBitstream` | 1 | 74 to 85 | 57 to 65 |
| `nvEncMapInputResource` | 1 | 29 to 33 | 36 to 39 (delay 1, a slower window) |
| `cuCtxPushCurrent` + `cuCtxPopCurrent` | 7 pairs | 15 to 20 | 17 to 18 (the same window) |
| copy into `Packet::data` | 1 | 3 to 5 | not re-read |
| `nvEncUnmapInputResource` | 1 | under 1 | not re-read |
| Not in any stage | | 8 to 9 | not re-read |
| **Total** | | **2518 to 2786 (359 to 397 fps)** | **1209 to 1387 (721 to 827 fps)** |

The stages add up to the total. What waited on what: `encode` sent a frame and locked its
output straight away, so the thread sat in the lock until the GPU finished the picture, and
the GPU then sat idle while the next frame was uploaded and submitted. A lock on a picture
that finished long ago (6 ms of sleep before it) still costs 350 to 650 us: that part is the
call itself, reading the bitstream back, and the rest of the 1.5 ms was waiting.

FFmpeg does not wait there. `nvenc.c` hands a packet out only when the number of frames in
flight has reached its `async_depth`, which is one less than its surface count: 4 surfaces
and a depth of 3 without B-frames, 12 and 11 with two, more with lookahead. So when it
locks a picture, two newer frames are already with the encoder. It also uploads
differently (a driver-owned input buffer, locked, copied into and unlocked, where we copy
into CUDA memory and map it), and it pushes and pops the CUDA context around each group of
calls as we do.

### 12.2 The fix: an output delay

`Config::output_delay` is the number of announced pictures the encoder keeps back before
`receive_packet` hands one out; `finish` releases them all. It counts pictures the driver
has announced, not frames in flight, so B-frames and lookahead need no formula of their own.
Default 2 for the high-quality tuning (what FFmpeg's depth of 3 amounts to without
B-frames), 0 for the low-latency tunings, at most 32. The pool grows by the delay.

It changes when packets come out and nothing else: 42 of 42 cells byte-identical to FFmpeg
(presets P1, P4, P6 and P7, each with 0 to 3 B-frames, four clips from 322x242 to
1920x1080, delays 0, 1, 2, 7 and late collection), and a hardware test that compares every
packet's bytes and fields across delays 0, 1, 2, 3, 7 and 32.

Sweep, encode loop only, 12 interleaved rounds per cell, ratio to delay 0 (wins of 12):

| Cell | Same code twice | Delay 1 | 2 | 3 | 6 |
|---|---|---|---|---|---|
| 1080p P1, no B-frames (frames in flight) | 0.99 | 0.65 (12) | 0.65 (11) | 0.66 (12) | 0.63 (12) |
| 1080p P4, 2 B-frames | 0.99 | 0.84 (12) | 0.86 (10) | 0.86 (10) | 0.91 (11) |
| 1080p P7, 2 B-frames | 1.04 | 0.79 (12) | 0.78 (12) | 0.77 (12) | 0.77 (12) |
| 640x360 P4, 2 B-frames | 1.06 | 1.00 (5) | 1.03 (5) | 0.87 (8) | 0.93 (8) |

One picture kept back is the whole gain; more buys nothing measurable. 640x360 does not
move: a second look (18 rounds, 0.1.0 against the new default) read 0.98 for wall and 1.00
for CPU with a same-binary pair at 1.06, so it is neutral there, not slower.

Against FFmpeg, whole process, pinned to one core, 0.1.0, the new code and FFmpeg in
rotating order for 8 rounds, an FFmpeg pair per round as the noise floor, output discarded,
bytes identical in every cell:

| Cell | 0.1.0 / FFmpeg, wall | New / FFmpeg, wall | New / 0.1.0, wall | New / FFmpeg, CPU | FFmpeg / FFmpeg |
|---|---|---|---|---|---|
| 1080p P1, Main, no B-frames, 1800 frames | 1.40 (1 of 8) | 0.80 (8 of 8) | 0.58 (8 of 8) | 0.67 (8 of 8) | 0.95 |
| 1080p P4, High, 2 B-frames, 1800 frames | 1.08 (2 of 8) | 0.89 (7 of 8) | 0.83 (7 of 8) | 0.62 (7 of 8) | 0.97 |
| 1080p P7, High, 2 B-frames, 1200 frames | 1.16 (1 of 8) | 0.96 (8 of 8) | 0.83 (8 of 8) | 0.67 (8 of 8) | 1.00 |
| 640x360 P4, High, 2 B-frames, 5400 frames | 0.94 (5 of 8) | 0.97 (5 of 8) | 1.06 (3 of 8) | 0.88 (6 of 8) | 0.99 |

Whole-process frame rates at 1080p P1: 340 fps before, 564 after, FFmpeg 458. CPU time,
new / 0.1.0, read 0.90, 1.00, 0.97 and 1.05 in the four cells; the 1.05 (640x360, better
in 1 of 8) did not repeat in the 18-round look (1.00, 9 of 18).

### 12.3 What was tried and not built

| Lever | Measurement | Verdict |
|---|---|---|
| FFmpeg's upload path: a driver input buffer, lock, copy, unlock | lock + copy + unlock 500 to 580 us per frame against 555 for the two CUDA copies and the map; two run pairs, one faster and one slower; same bytes | inside the noise; not built |
| One `cuMemcpy2D` for both planes when they are one buffer | upload 500 down to 408 us per frame (two pairs), about 6% of a frame | a real stage saving, not built: `Frame` holds two slices, and joining two borrows into one is not sound; it needs a `Frame` that can carry the whole buffer |
| Upload on a second thread while the first locks the previous output | 1280 us per frame down to 1020 to 1100 with two cores (three pairs, a thread spawned per frame); no change pinned to one core (1300) | a real 15 to 20% for callers with a spare core, not built: it puts a worker thread inside the encoder, a decision for Tim |
| Fewer context pushes and pops | 7 pairs, 15 to 20 us per frame, 1.2% of a frame at most | below what this machine resolves; not built |
| No per-frame allocation of the two parameter structs | 2 allocations per frame against 1.2 ms of driver calls | not measurable; not built |
| A deeper delay than 1 | the sweep above | no gain past 1 |

### 12.4 Changes to the plan from this

- **Section 7, speed:** row 1 of the ship gates holds on this machine for the four cells
  above. The measurement must be repeated on native Linux before it is claimed in general.
- **B6:** latency (send to matching receive, p50/p99/max) now has a knob to be measured
  against: `output_delay` 0 for the low-latency tunings.
- **B9:** the `rff` wrapper should expose `output_delay` as FFmpeg's `-delay`.

## 13. B6, first part: decode timestamps (2026-12-02)

Built: `Packet::dts`. Not built yet from B6: reconfiguration, and the latency numbers of
section 7.

**The rule** (x264's and FFmpeg's): packets, in the order they come out, take the frames'
presentation timestamps in the order the frames went in, shifted back by the B-frame count.
A picture comes out at most that many places after its place in input order, so its decode
timestamp is never after its presentation timestamp, and the values rise because the input
timestamps do. The first packets have no earlier frame to borrow from: they count back from
the first frame's timestamp in steps of the distance between the first two frames (the
first frame's duration, then one tick, when there is no second frame or the timestamps do
not advance). `dts` is therefore signed, and negative at the start of a stream that begins
at 0.

Two consequences:

1. **With B-frames, nothing comes out until two frames are in** (or the stream ends): the
   first decode timestamp needs the second frame's timestamp. With the default output delay
   this changes nothing; with a delay of 0 it holds the first packet back by one frame.
2. **`Packet` gained a public field**, which breaks code that builds a `Packet` by hand.
   Nothing in this repository does.

The arithmetic is plain data in `src/timestamps.rs`, tested without a GPU: every B-frame
count from 0 to 5 against every stream length from 1 to 40, the fall-backs, and saturation at
the ends of the integer range.

**Gates.**

| Check | Result |
|---|---|
| FFmpeg's own decode timestamps for the same stream (`h264_nvenc`, 2 B-frames, 12 frames, Matroska, read with `ffprobe`) | the same rule: packet k has the timestamp of input frame k - 2 (0, 33, 67, 100 ms from the third packet on). The first two, which are negative, show as N/A: Matroska does not store them |
| Section 5.2 on a 600-frame clip (640x360 `testsrc2` with noise): our decoder, FFmpeg's decode identical, PSNR, accounting, decode timestamps exact, bytes equal to FFmpeg's | 8 of 8 cells: 0 to 4 B-frames, presets P1, P4, P6 and P7, GOP 30 to 250, output delay 0, 2 and 5, late collection |
| Hardware suite, serial | 21 + 3 + 1 pass; the B-frame and lookahead tests now assert every packet's decode timestamp (P6 and P7 with 0 to 3 B-frames, collected eagerly at delay 0 and normally) |
| Byte-identity matrix of section 12.2, rerun on this code | 42 of 42 |

## 14. B7 HEVC (2026-12-02)

HEVC Main from NV12 and HEVC Main 10 from P010, at constant QP, on the same machine as
sections 11 to 13 (RTX 4060 Laptop, driver 616.64, WSL 2, FFmpeg 8.0.1). AV1, the other half
of B7, is not started.

### 14.1 What had to be built

Less than the plan expected. B1 had already written and proven `NV_ENC_CONFIG_HEVC`,
`NV_ENC_PIC_PARAMS_HEVC`, the codec and profile GUIDs and their bitfields against the header
(`src/abi/layout/*.in`), so no ABI was added. What was added:

- `Config::hevc(w, h)` (the same defaults as `Config::h264`), `HevcOptions` (`#[non_exhaustive]`,
  every field an `Option` that leaves the preset's choice: picture timing SEI, slices, access
  unit delimiters), and `Config::apply_hevc`, the HEVC twin of the H.264 config writer: IDR
  period = GOP, `repeatSPSPPS`, `chromaFormatIDC = 1`, `pixelBitDepthMinus8` from the input.
- `PixelFormat { Nv12, P010 }` on `Config`, and frames generic over their sample type:
  `Frame<'a, S: Sample = u8>`, `P010Frame<'a> = Frame<'a, u16>`, `Frame::from_p010`. `Sample`
  is sealed (`u8`, `u16`). The default type parameter keeps every existing `Frame` use
  compiling unchanged; `send_frame` and `encode` became generic over `S`. A frame whose sample
  type is not the encoder's format is `InvalidFrame` before anything is sent. Strides count
  samples. The surfaces are registered as `NV_ENC_BUFFER_FORMAT_YUV420_10BIT` with rows of
  `2 * width` bytes; the upload is the same two `cuMemcpy2D` calls.
- With `Profile::Auto` and P010 input the encoder asks for Main 10 (FFmpeg forces it the same
  way; the driver's own pick would not follow the input).
- Capability checks before the driver is touched: the profile must be one the GPU lists, and
  10-bit needs `SUPPORT_10BIT_ENCODE` and `YUV420_10BIT` among the input formats.

H.264 code paths, defaults and bytes are unchanged: the 42-cell H.264 byte-identity matrix of
12.2 (presets P1, P4, P6, P7 with 0 to 3 B-frames, four clips, delays 0, 1, 2, 7 and late)
rerun on this code is 42 of 42 identical to `h264_nvenc`, and the H.264 hardware tests pass.

### 14.2 The byte-identity recipe for HEVC

FFmpeg's `nvenc_setup_hevc_config` (FFmpeg 8.0.1) differs from its H.264 one in what matters
here:

| | H.264 (11.1) | HEVC |
|---|---|---|
| `-qp` is the P QP only; pass `-i_qfactor 1 -i_qoffset 0 -b_qfactor 1 -b_qoffset 0` | yes | yes |
| `-b:v 0` (else the default 2 Mbit/s lands in the VPS/SPS: HRD fields and a higher `general_level_idc`, 63 to 90 at 640x360) | yes | yes |
| Picture timing SEI always on | yes | yes, and needed: without it the SPS differs (VUI), slice data does not |
| One slice per picture | yes | yes, but the preset already has one: `--slices 1` changes nothing |
| VUI bitstream restriction | set by FFmpeg, changes the pictures | **not set by FFmpeg**; the preset's value stays, so nothing to match |
| Default profile | Main (the preset's is High) | Main; P010 input forces Main 10 |

So the gate passes `-c:v hevc_nvenc -preset pN -tune hq -profile:v main|main10 -rc constqp
-qp Q -i_qfactor 1 -i_qoffset 0 -b_qfactor 1 -b_qoffset 0 -b:v 0 -g G -bf B` (and `-g 0` for
intra-only) against ours with `HevcOptions { picture_timing_sei: Some(true), slices: Some(1) }`.
`-aud 1` matches `access_unit_delimiters: Some(true)`.

Both missing-element probes changed only headers (`nalcmp.py`, now HEVC-aware: 90 of 90
slices identical, VPS/SPS different), which is the opposite of H.264's bitstream restriction,
where the pictures changed.

An 8-bit stream signalled Main 10 (`Profile::HevcMain10` with NV12 input) is legal HEVC
(Main 10 allows bit depth 8). The driver encodes it at 8 bits with `general_profile_idc` 2,
byte-identical to FFmpeg's `-profile:v main10` with NV12 input, so it is allowed. P010 with
`Profile::HevcMain` is refused (`InvalidConfig`): Main is 8-bit only. API 12.1 has one bit
depth for input and stream; FFmpeg 8 (API 13) writes the newer `inputBitDepth` and
`outputBitDepth` instead of `pixelBitDepthMinus8`, and the driver gives the same bytes for
both.

### 14.3 Gates

**Byte identity** (`/root/nvhevc/in/matrix.sh` on the dev machine, one `cell.sh` per cell:
our gate example, then FFmpeg with the recipe above, `cmp` of the two streams, and FFmpeg's
decode of our stream against `rusty_h265`'s). 46 of 46 cells byte-identical to `ffmpeg -c:v
hevc_nvenc`, with every gate of 5.2 passing in each:

- presets P1, P4, P6 and P7, each with 0, 1, 2 and 3 B-frames, each in Main and in Main 10
  (32 cells), the lookahead presets P6 and P7 always included with B-frames;
- clips 322x242, 640x360, 854x480 and 1920x1080 rotating; QP 18, 23, 27, 32 and 35; GOP 17,
  30, 45, 60 and 250; output delay default (2), 0, 5 and late collection, rotating;
- extra cells, each in Main and Main 10: intra-only (FFmpeg `-g 0`), 4 B-frames, 5 B-frames
  (this GPU's HEVC limit) at P7, a stride 40 samples wider than the frame, access unit
  delimiters on both sides, and the two speed cells (1080p P1 without B-frames, P4 with 2 and
  delay 5).

The Main 10 clips are the NV12 clips converted to 10 bits with a light blur in 10-bit
(`gblur=sigma=0.7`), so the two low bits carry content: 73% of the samples are not a multiple
of 4.

**Decoder oracle.** Every cell: `rusty_h265` 0.8.0 (published; the workspace copy is 0.7.1)
decoded every picture, at 10 bits for every Main 10 stream and 8 bits otherwise, and FFmpeg's
decode (`yuv420p` or `yuv420p10le`) is byte-identical to it. PSNR against the source,
computed at the stream's bit depth (peak 1023 for 10-bit): 25.2 to 50.7 dB luma (the low end
is `plasma`, a noise clip, at QP 35); floor 25 dB (22 at QP 32 and 35). One clip (`cell`) has
flat chroma and scores the capped 100 dB there.

**Frame accounting and decode timestamps** (in the gate example, every cell): one packet per
frame, each frame index once, pts carried through, keyframe flag set exactly on packets with
an `IDR_W_RADL`/`IDR_N_LP` slice, each IDR with its VPS, SPS and PPS, `parameter_sets()`
equal to the stream's, and `dts` equal to the input timestamps shifted back by the B-frame
count. The timestamp and output-delay code needed no change for HEVC.

### 14.4 Capabilities: the minimum size, resolved for H.264 and HEVC

11.7 recorded that for H.264 and HEVC "the reported minimum and the driver's behaviour agree
(146x50 and 130x34 accepted, one block less refused)". The reported values themselves were
never tried, and they are odd (145x49, 129x33). Through FFmpeg, which hands odd sizes to the
driver unchanged:

| Codec | Reported minimum | Refused ("Frame dimensions are less than the minimum supported value") | Encoded |
|---|---|---|---|
| H.264 | 145x49 | 145x49, 145x50, 146x49, 144x50, 146x48 | 146x50, 147x51 |
| HEVC, 8-bit and 10-bit | 129x33 | 129x33, 129x34, 130x33, 128x34, 130x32 | 130x34, 131x34, 130x35, 131x35 |

So for H.264 and HEVC the reported minimum is **exclusive**: one pixel more on each axis is
the real minimum, odd sizes are fine above it. `CodecCapabilities::supports_size` now applies
that for these two codecs (`min_width()`/`min_height()` still return the reported values,
documented as exclusive). It changes no encode: `Config::validate` already refused the odd
reported minima. AV1 is the other way round (the reported 192x128 is above what the driver
takes) and stays open for the AV1 half of B7; `supports_size` keeps AV1 inclusive.

The rest of the HEVC limits agree with the driver, through our encoder and through FFmpeg,
at the limit and one step past, 8-bit and 10-bit alike: B-frames 5 encoded, 6 refused
(`UnsupportedConfig`); 8192x34 and 192x8192 encoded, 8194x34 and 192x8194 refused; 130x34
encoded, 128x34 and 130x32 refused. HEVC B-frames need no GOP-structure cap here: 11.7's
"cap B-frames by GOP structure" is an AV1 matter (a flat GOP stops at 7 of its reported 31);
HEVC's 5 holds with the flat GOP. `SUPPORT_BFRAME_REF_MODE` is likewise left to AV1.

### 14.5 Negative controls

| Mistake | Result |
|---|---|
| P010 input with H.264; P010 with `Profile::HevcMain`; `Profile::HevcFrext` (4:4:4, not built) | `InvalidConfig`, before any driver call |
| Initialise-params version 0, config version without bit 31, picture-params revision bit flipped, HEVC 8- and 10-bit | `NV_ENC_ERR_INVALID_VERSION` from the named call |
| P010 surfaces with `pixelBitDepthMinus8` 0, NV12 surfaces with 2 | `nvEncRegisterResource`: `NV_ENC_ERR_INVALID_PARAM` (the driver checks the registered format against the depth) |
| `pixelBitDepthMinus8` 1, 4 or 7 | `nvEncInitializeEncoder`: `NV_ENC_ERR_INVALID_PARAM`, "Invalid input pixel bit depth." |
| An 8-bit frame sent to a 10-bit encoder, and the reverse | `InvalidFrame`, nothing sent, no frame counted |
| Sizes and B-frames past the GPU's HEVC limits | `UnsupportedConfig` (14.4) |

None encoded a stream. (`Fault::HevcBitDepthMinus8` is the new fault behind the third and
fourth rows.)

### 14.6 Hardware suite and teardown

New hardware tests: HEVC Main encode/decode/accounting, Main 10 from P010 (10-bit decode,
10-bit PSNR, wrong-sample-type refusals, padded stride), HEVC B-frames (8-bit with 2 and 4,
10-bit with 1 and 3), the lookahead presets P6/P7 with 0 to 3 B-frames collected eagerly at
delay 0 and late, the output delay (1, 5, 32) against delay 0 field by field, parameter sets,
the refused configurations, and the two HEVC negative controls. The drop tests now cover HEVC:
the held-frames test runs H.264, HEVC Main and HEVC Main 10, each with 1 to 4 B-frames dropped
while the driver holds frames; the random-drop test picks H.264, HEVC Main or Main 10 per
round and checks both an H.264 and a Main 10 reference stream after every 15 drops.

| Check | Result |
|---|---|
| Hardware suite, serial (`cargo test --release -p rusty_nvenc --features fault-injection -- --ignored --test-threads 1`) | 30 + 3 + 1 pass (was 21 + 3 + 1) |
| Unit tests and doctests, without features and with `fault-injection,stage-timing` | 41 unit, 6 doctests, both builds |
| Drop/teardown tests (held frames, mid-stream drops) in 100 fresh processes (`--skip random`) | 100 of 100 |
| The random-drop test, 150 rounds each (44 H.264, 48 HEVC Main, 58 HEVC Main 10; 106 dropped with frames outstanding), 3 fresh processes | 3 of 3 (the seed is fixed, so the three repeat one sequence) |
| `fmt --check`, `clippy -D warnings` with and without `fault-injection,stage-timing`, Linux and Windows; `cargo check` of the Windows stub; `rustdoc -D warnings` | clean |
| The H.264 matrix of 12.2 on this code | 42 of 42 byte-identical |
| `tools/nvenc/gate.sh`, now with `CODEC=hevc` (P010 clip for `PROFILE=main10`) | H.264, HEVC Main with 2 B-frames, Main 10 P7 with 3: every gate, byte-identical |

### 14.7 Speed sanity check (not a hunt)

`/root/nvhevc/in/hab.py` on the dev machine: whole process, `taskset -c 2`, ours and
`ffmpeg -c:v hevc_nvenc` in ABBA order for 8 rounds plus an FFmpeg-against-FFmpeg pair per
round as the null arm, wall by `perf_counter`, CPU by `wait4`, output discarded in the timed
runs, the bench binary (`nvhbench`, one packet collected per frame sent, default output
delay) under rusty_alloc. Work parity: our frame, packet and byte counts were the same in
every run, and the bytes equal FFmpeg's (checked in a warm-up run per cell). 1080p is the
`testsrc2` clip of section 12, QP 27, GOP 60.

| Cell | Wall, ours / FFmpeg (ours faster) | CPU, ours / FFmpeg | Null FFmpeg / FFmpeg, median (min..max) | Whole-process fps, ours / FFmpeg |
|---|---|---|---|---|
| P1, Main, no B-frames, 1800 frames | 0.93 (6 of 8) | 0.79 (6 of 8) | 0.98 (0.46..1.20) | 163 / 129 |
| P4, Main, 2 B-frames, 1800 frames | 0.88 (7 of 8) | 0.80 (6 of 8) | 0.98 (0.52..1.18) | 121 / 110 |
| P4, Main 10, 2 B-frames, 1200 frames | 0.95 (6 of 8) | 0.92 (6 of 8) | 0.99 (0.95..1.11) | 81 / 77 |

Read it as "not slower than FFmpeg", nothing finer. The machine was loaded throughout by
another session (a `miri` run, Postgres, Python; core 2 at 92% busy with our own run): single
runs of the same arm swung from 4.1 to 15 s at 1080p Main, the null arm spans 0.46 to 1.20,
and no win count is beyond z = 2.1. The ratios are of the same sign and size as H.264's in
12.2 (0.80 and 0.89), which is what the shared code path predicts; the frame rates are far
lower than H.264's there because the machine was busier, not because of HEVC (the fastest
P1 run, 4.1 s, is 440 fps). No hunt was made, by instruction.

### 14.8 Traps met

1. **`ffmpeg` in a `while read` loop eats the loop's input** (the next cell's arguments came
   out truncated: `all_322x242`). `-nostdin` in every FFmpeg call of the scripts.
2. **The extension decides FFmpeg's demuxer.** An HEVC stream written as `.h264` is probed as
   H.264; the gate example now writes `.hevc` for HEVC.
3. **`nalcmp.py` read HEVC as H.264** and reported no slices (empty-input hash `e3b0...` on
   both sides, which looks like "identical"). It now switches on `--hevc` or the `.hevc`
   extension.
4. **The GPU had 7.6 GB of its 8 GB in use by another process** at the start; nothing failed
   for memory, but the 8192-wide probes were kept to 34 rows.
5. **`pgrep -f NAME` in a `bash -lc 'while pgrep -f NAME ...'` waiter matches the waiter's own
   command line** and never ends. Wait on a PID, or match a pattern the waiter does not
   contain.

### 14.9 Changes to the plan from this

- **B7** is half done: HEVC passes section 5.2's gates; AV1 remains, with 11.7's AV1 notes
  (minimum size, flat-GOP B-frame cap, B-frame reference mode 7) still open.
- **11.7**: the H.264/HEVC sentence about the minimum size is superseded by 14.4 (exclusive
  minima).
- **B8**: 10-bit is already in for HEVC; it is AV1 and rate control that remain.
- **B9**: the `rff` wrapper maps `-pix_fmt p010le` to `PixelFormat::P010` and `-profile:v
  main10` to `Profile::HevcMain10` (an 8-bit Main 10 stream for NV12 input, as FFmpeg).

## 15. B7 AV1 (2026-12-03)

AV1 Main, 8-bit from NV12 and 10-bit from P010, at constant QP, on the same machine as
sections 11 to 14 (RTX 4060 Laptop, driver 616.64, WSL 2, FFmpeg 8.0.1). With it B7 is done.

### 15.1 What had to be built

B1 had written `NV_ENC_CONFIG_AV1`, `NV_ENC_PIC_PARAMS_AV1`, the film grain struct, the codec
and profile GUIDs and every bitfield, and `abi::layout` proves each field's offset and size and
each bitfield's position against both dumps of the header. Checked again before starting: every
field of the two Rust structs has its `f!`/`b!` line, sizes 1552 and 1552. No ABI was added.
What was added:

- `Config::av1(w, h)`: preset P4, high-quality tuning, AV1 Main, constant quantizer index
  `Config::DEFAULT_AV1_QP` (100) for every picture type, the preset's GOP and B-frames.
  AV1's QP is the quantizer index, 0 to 255 (FFmpeg's `-qp` range for `av1_nvenc` too);
  `Config::max_qp()` says which range applies. 100 was chosen by measuring: at H.264's QP 23
  PSNR, the matching index was about 102 (`small` 322x242), 113 (`life` 640x360) and 80
  (`cell` 854x480).
- `Av1Options` (`#[non_exhaustive]`, every field an `Option` that leaves the preset's choice):
  `timing_info` (`-timing-info`), `high_bit_depth` (`-highbitdepth`: a 10-bit stream from
  NV12), and `color: Option<Av1Color>` (primaries, transfer, matrix, full range, the H.273
  numbers). HEVC's picture timing SEI, slices and access unit delimiters have no AV1 meaning.
  Tiles (`-tile-columns`/`-tile-rows`, the nearest thing to slices) were built and then
  withdrawn: with more than one tile the stream is not FFmpeg's (15.2a).
  `Config::stream_bit_depth()` gives 8 or 10.
- `Config::apply_av1`: IDR period = GOP, `repeatSeqHdr = 1`, `disableSeqHdr = 0`,
  `outputAnnexBFormat = 0`, `chromaFormatIDC = 1`, `inputPixelBitDepthMinus8` from the input
  and `pixelBitDepthMinus8` from the stream depth (API 12.1 has both for AV1, unlike HEVC),
  then the options. `Profile::Auto` becomes `Profile::Av1Main` (FFmpeg sets it the same way).
- Each picture's `NV_ENC_PIC_PARAMS_AV1` repeats the configuration's tile columns and rows
  (read after `nvEncInitializeEncoder`, which may write into the configuration), as FFmpeg's
  `nvenc_codec_specific_pic_params` does; 0 and 0 with the preset, and the driver ignores them
  without `tileConfigUpdate` (15.2a).
- `Encoder::with_session` checks that the GPU lists the codec at all: AV1 is RTX 40 series and
  later, and an older GPU gets `UnsupportedConfig` ("this GPU does not encode AV1 (NVENC AV1
  needs an RTX 40 series GPU or later)") before any capability query. The check is a pure
  function; it could not be run against an older GPU, which this machine does not have.
- `CodecCapabilities::max_b_frames_flat_gop()` caps AV1 at 7 (11.7 item 1) and the encoder uses
  it; `supports_size` has the measured AV1 minimum (15.4).
- `Packet`: for AV1 the data is one temporal unit of low-overhead OBUs, and `keyframe` is set on
  shown key frames (the driver reports them as `NV_ENC_PIC_TYPE_IDR`). `parameter_sets()`
  returns the sequence header OBU.

`PixelFormat::P010`, the generic `Frame<S>`, the surfaces, the upload, the output delay, the
decode timestamps and the teardown order are the HEVC half's, unchanged. H.264 and HEVC paths and
defaults are unchanged.

### 15.2 The byte-identity recipe for AV1

The first AV1 stream was byte-identical to `ffmpeg -c:v av1_nvenc` with no setting beyond the
HEVC recipe minus its HEVC-only parts:

`-c:v av1_nvenc -preset pN -tune hq -rc constqp -qp Q -i_qfactor 1 -i_qoffset 0 -b_qfactor 1
-b_qoffset 0 -b:v 0 -g G -bf B -f obu` (and `-g 0` for intra-only), against `Config::av1` with
the same preset, QP, GOP and B-frames and no option set.

What FFmpeg's `nvenc_setup_av1_config` (FFmpeg 8.0.1) writes, and why each needs nothing on our
side:

| FFmpeg sets | Value for `nv12`/`p010le` input | The driver's P4 preset (dumped) | Effect |
|---|---|---|---|
| `colorPrimaries`, `transferCharacteristics`, `matrixCoefficients`, `colorRange` | 2, 2, 2, 0 (unspecified, limited) | 2, 2, 2, 0 | none |
| `level`, `tier` | 24 (auto), 0 | 24, 0 | none |
| `numTileColumns`, `numTileRows` | preset's (`-1` default) | 0, 0 | none |
| `maxNumRefFramesInDPB` | 0 (`dpb_size` default) | 0 | none |
| `numFwdRefs`, `numBwdRefs` | 0 (`refs` default) | 0, 0 | none |
| `useBFramesAsRef` | preset's (`-1` default) | 2 (middle) | none |
| `enableTimingInfo` | 0 | 0 | none |
| `repeatSeqHdr`, `disableSeqHdr` | 1, 0 | **0**, 0 | **set by us**: headers only |
| `outputAnnexBFormat`, `chromaFormatIDC` | 0, 1 | 0, 1 | none |
| `inputPixelBitDepthMinus8`, `pixelBitDepthMinus8` | 0/0 or 2/2 (`outputBitDepth` in API 13) | 0, 0 | set by us from the input |

The one field that differs from the preset is `repeatSeqHdr`. A missing-element probe with it
off (`tools/nvenc/obucmp.py`): every frame, frame header and tile group OBU identical, and the
second key frame's temporal unit lacking its sequence header. As for HEVC's picture timing SEI,
headers only. The gate example also fails that stream ("IDR without its parameter sets").

Framing: the driver's output, one packet per picture, is a temporal unit with a temporal
delimiter first and the sequence header before every key frame. FFmpeg's `-f obu` muxer runs
`av1_metadata=td=insert`, which inserts a delimiter only where one is missing; since every packet
has one, FFmpeg's `.obu` file is the packets concatenated, and ours concatenated is the same file
byte for byte. `-f data` cannot be used for the comparison (FFmpeg refuses a video stream there).

With B-frames the driver encodes the future P picture as a hidden frame (`show_frame = 0`) in the
temporal unit of the frame shown with it, and shows it later with a `show_existing_frame` frame
header: still one packet per input frame and exactly one shown frame per packet, which the gate
example now checks. So AV1 packets come out **in input order** even with B-frames (the first
hardware run of the B-frame test failed on exactly that: it asserted H.264's reordering). The
first build also shifted AV1's decode timestamps back by the B-frame count, as section 13 does
for H.264 and HEVC. FFmpeg does not: `nvenc_set_timestamp` gives `dts = pts` for a codec without
`AV_CODEC_PROP_REORDER`, and AV1's descriptor has none. Checked with `-f framecrc` (2 B-frames,
8 frames): dts 0 to 7, equal to pts, and the `show_existing_frame` packets 5 bytes each. So for
AV1 `Packet::dts` is `pts` (the encoder builds its `DecodeTimestamps` with a shift of 0), and the
gate example and the hardware tests check exactly that, and input order.

### 15.2a Open: more than one tile is not byte-identical

With `numTileColumns`/`numTileRows` set (FFmpeg `-tile-columns C -tile-rows R`), the two streams
differ whenever there is more than one tile, and match at 1x1 and at the preset's automatic 0x0.
854x480, QP 100, P4, 2 B-frames, 75 frames, `obucmp.py`:

| Tiles | Ours, bytes | FFmpeg, bytes |
|---|---:|---:|
| 1x1, 0x0 | identical | identical |
| 2x1 (and 4x1, which the driver makes the same stream) | 512,035 | 511,848 |
| 1x2 | 514,001 | 513,813 |
| 2x2 (8-bit) | 515,852 | 515,665 |
| 2x2 (10-bit) | 450,126 | 449,978 |
| 2x2, 832x448 (64-aligned crop) | 470,690 | 470,501 |

At the OBU level: the sequence headers are identical, every frame header is identical (so the
tile layout signalled is the same), the temporal delimiters are identical, and the first
difference is byte 3 of the first key frame's tile group OBU (248,427 bytes against 248,426);
ours is 187 to 189 bytes larger over the 75 frames in every case. Both sides are deterministic
(three runs each, identical).

Refuted, one probe each: (1) the per-picture tile fields: forcing ours to 0x0, 1x1, 2x1, 4x1,
2x2 or 8x8 changes no byte, so the driver ignores them without `tileConfigUpdate`; (2) the
driver writing its own tile counts back into the configuration on initialisation: it leaves 2x1
as 2x1 (we now read them after initialisation anyway, as FFmpeg does); (3) the input buffer:
FFmpeg fed CUDA frames (`-init_hw_device cuda -vf hwupload`, a registered CUDA surface like
ours) gives the same bytes as FFmpeg fed system memory; (4) frame padding: a 64-aligned 832x448
crop differs the same way; (5) the client API version: our structs sent as API 13.0 (FFmpeg
8.0.1's) give our 12.1 bytes. FFmpeg's `nvenc_setup_av1_config` and `nvenc_setup_encoder` set
nothing else tile-specific. Not yet tried: a field-by-field dump of FFmpeg's final
`NV_ENC_CONFIG` and `NV_ENC_INITIALIZE_PARAMS` (an `LD_PRELOAD` shim on
`nvEncInitializeEncoder`) against ours, which is the next step.

So `Av1Options` has no tile fields in this release; the streams it can make are all
byte-identical to FFmpeg's. The two tile cells were in the first matrix run (both differ, as
above) and were replaced.

### 15.3 Gates

**Byte identity** (a `cell.sh` per cell on the dev machine: our gate example, then FFmpeg with
the recipe of 15.2, `cmp` of the two `.obu` streams, and FFmpeg's libaom decode of our stream
against `rusty_av1d`'s). **53 of 53 cells byte-identical to `ffmpeg -c:v av1_nvenc -f obu`**,
with every gate of 5.2 passing in each, run on the final code (1aa80500):

- presets P1, P4, P6 and P7, each with 0, 1, 2 and 3 B-frames, each 8-bit (NV12) and 10-bit
  (P010) (32 cells), the lookahead presets P6 and P7 always included with B-frames;
- clips 322x242, 640x360, 854x480 and 1920x1080 rotating; QP (quantizer index) 60, 90, 120,
  160 and 200 (the noise clip `plasma` at 120 or more, see below); GOP 17, 30, 45, 60 and 250;
  output delay default (2), 0, 5 and late collection, rotating;
- extra cells, each 8- and 10-bit: intra-only (FFmpeg `-g 0`), 5 B-frames, 7 B-frames (the
  flat-GOP limit) at P7, a stride 40 samples wider than the frame, the smallest size the driver
  takes (130x66, P6), GOP 250 at 1080p with P7 and late collection, timing information on both
  sides (`-timing-info 1`), and the two speed cells (1080p P1 without B-frames, P4 with 2 and
  delay 5); a 10-bit stream from NV12 on both sides (`-highbitdepth 1`, 2 cells); QP 255.

The first run of this matrix (on 96c95cb4) had 49 of 52: the two 2x2-tile cells (15.2a, tiles
withdrawn and replaced) and the cell below.

**The output buffer at QP 60 on noise (`bufprobe`).** `plasma` 1920x1080 at QP 60, P7, 3
B-frames, 45 frames: the driver reports `NV_ENC_ERR_NOT_ENOUGH_BUFFER` from
`nvEncLockBitstream` to both encoders. Ours returns it as `Error::Driver` and the gate example,
which writes its stream only after a clean finish, writes nothing. FFmpeg logs "Failed locking
bitstream buffer: not enough buffer (14)" and "Error encoding a frame: Buffer too small", exits
with status 190, and leaves a 1,859,097-byte file. That file is one complete temporal unit (a
temporal delimiter, the sequence header and one frame OBU, the first key frame; no OBU cut
short); libaom decodes it to 1 frame of the 45 without an error. So neither encoder produces
the stream: FFmpeg's file is the packet it had written before the failure, not a truncated or
partial encode of the clip. With our `Encoder`, packets collected before the error stay with
the caller (which picture failed on our side was not recorded); the gate example drops them on
an error. This cell is kept
outside the count, and the matrix holds the noise clip at QP 120 or more.

**Decoder oracle.** Every cell: `rusty_av1d` 1.3.0 (pure-Rust build, strict, one thread)
decoded every picture, at 10 bits for every P010 and `-highbitdepth` stream and 8 bits
otherwise, and FFmpeg's libaom decode (`-c:v libaom-av1`, `yuv420p` or `yuv420p10le`) is
byte-identical to it. libaom rather than FFmpeg's default libdav1d, because `rusty_av1d` is a
dav1d port. PSNR against the source at the stream's bit depth: 20.7 to 49.8 dB luma (the low end
is `plasma`, a noise clip, at QP 200); floor 28 dB up to QP 90, 24 dB up to 120, 18 dB above.
`cell` has flat chroma and scores the capped 100 dB there.

**Frame accounting and timestamps** (gate example, every cell): one packet per frame, in input
order, each frame index once, pts carried through, exactly one shown frame per packet, the
keyframe flag set exactly on packets with a shown key frame, each key frame with its sequence
header, every packet starting with a temporal delimiter, `parameter_sets()` equal to the
stream's sequence header, `dts == pts`, and a key frame within every GOP.

| Preset | B | Bits | Clip | QP | GOP | Extra | Bytes vs `av1_nvenc` | Size | PSNR Y/U/V, dB |
|---|---|---|---|---|---|---|---|---:|---|
| P1 | 0 | 8 | small 322x242 | 60 | 30 | - | identical | 25,329 | 45.826 / 47.108 / 46.870 |
| P1 | 0 | 10 | cell 854x480 | 90 | 60 | --late | identical | 478,794 | 38.460 / 100.000 / 100.000 |
| P1 | 1 | 8 | life 640x360 | 90 | 250 | --output-delay0 | identical | 2,018,356 | 42.773 / 37.725 / 37.310 |
| P1 | 1 | 10 | plasma 1920x1080 | 120 | 45 | - | identical | 44,341,871 | 32.503 / 31.936 / 31.932 |
| P1 | 2 | 8 | cell 854x480 | 120 | 60 | --output-delay5 | identical | 458,636 | 36.522 / 100.000 / 100.000 |
| P1 | 2 | 10 | small 322x242 | 160 | 17 | --output-delay0 | identical | 9,616 | 39.284 / 37.785 / 36.449 |
| P1 | 3 | 8 | plasma 1920x1080 | 160 | 45 | --late | identical | 44,735,729 | 26.595 / 25.951 / 25.961 |
| P1 | 3 | 10 | life 640x360 | 200 | 30 | --output-delay5 | identical | 90,618 | 27.832 / 31.109 / 29.005 |
| P4 | 0 | 8 | small 322x242 | 200 | 17 | - | identical | 8,315 | 35.292 / 32.229 / 31.148 |
| P4 | 0 | 10 | cell 854x480 | 60 | 250 | --late | identical | 320,199 | 43.334 / 100.000 / 100.000 |
| P4 | 1 | 8 | life 640x360 | 60 | 30 | --output-delay0 | identical | 2,567,102 | 46.998 / 41.105 / 40.861 |
| P4 | 1 | 10 | plasma 1920x1080 | 120 | 60 | - | identical | 44,646,907 | 32.723 / 31.901 / 31.899 |
| P4 | 2 | 8 | cell 854x480 | 90 | 250 | --output-delay5 | identical | 278,160 | 41.314 / 100.000 / 100.000 |
| P4 | 2 | 10 | small 322x242 | 120 | 45 | --output-delay0 | identical | 8,552 | 45.242 / 43.323 / 42.159 |
| P4 | 3 | 8 | plasma 1920x1080 | 120 | 60 | --late | identical | 64,253,000 | 32.828 / 32.021 / 32.049 |
| P4 | 3 | 10 | life 640x360 | 160 | 17 | --output-delay5 | identical | 370,107 | 32.026 / 33.450 / 30.975 |
| P6 | 0 | 8 | small 322x242 | 160 | 45 | - | identical | 8,341 | 41.765 / 37.080 / 36.815 |
| P6 | 0 | 10 | cell 854x480 | 200 | 30 | --late | identical | 242,660 | 25.325 / 100.000 / 100.000 |
| P6 | 1 | 8 | life 640x360 | 200 | 17 | --output-delay0 | identical | 410,515 | 27.118 / 28.451 / 25.874 |
| P6 | 1 | 10 | plasma 1920x1080 | 120 | 250 | - | identical | 44,542,113 | 32.736 / 31.923 / 31.924 |
| P6 | 2 | 8 | cell 854x480 | 60 | 30 | --output-delay5 | identical | 923,509 | 44.319 / 100.000 / 100.000 |
| P6 | 2 | 10 | small 322x242 | 90 | 60 | --output-delay0 | identical | 10,705 | 47.578 / 46.338 / 45.601 |
| P6 | 3 | 8 | plasma 1920x1080 | 120 | 250 | --late | identical | 64,282,969 | 32.831 / 32.027 / 32.056 |
| P6 | 3 | 10 | life 640x360 | 120 | 45 | --output-delay5 | identical | 992,666 | 37.564 / 36.782 / 34.957 |
| P7 | 0 | 8 | small 322x242 | 120 | 60 | - | identical | 11,936 | 44.915 / 41.887 / 41.996 |
| P7 | 0 | 10 | cell 854x480 | 160 | 17 | --late | identical | 624,862 | 30.367 / 100.000 / 100.000 |
| P7 | 1 | 8 | life 640x360 | 160 | 45 | --output-delay0 | identical | 932,136 | 33.641 / 31.426 / 29.017 |
| P7 | 1 | 10 | plasma 1920x1080 | 200 | 30 | - | identical | 8,837,011 | 20.677 / 24.754 / 24.465 |
| P7 | 2 | 8 | cell 854x480 | 200 | 17 | --output-delay5 | identical | 590,161 | 25.350 / 100.000 / 100.000 |
| P7 | 2 | 10 | small 322x242 | 60 | 250 | --output-delay0 | identical | 13,341 | 49.379 / 49.313 / 48.626 |
| P7 | 3 | 8 | plasma 1920x1080 | 120 | 30 | --late | identical | 64,036,072 | 32.841 / 32.031 / 32.060 |
| P7 | 3 | 10 | life 640x360 | 90 | 60 | --output-delay5 | identical | 1,524,653 | 41.341 / 39.403 / 38.282 |
| P4 | 0 | 8 | small 322x242 | 90 | 1 | - | identical | 153,410 | 45.321 / 45.225 / 45.052 |
| P4 | 5 | 8 | life 640x360 | 120 | 60 | - | identical | 1,628,462 | 39.735 / 34.915 / 33.953 |
| P7 | 7 | 8 | cell 854x480 | 120 | 60 | - | identical | 452,044 | 37.028 / 100.000 / 100.000 |
| P4 | 2 | 8 | life 640x360 | 100 | 30 | --stride-pad40 | identical | 1,966,260 | 42.325 / 36.878 / 36.524 |
| P6 | 2 | 8 | tiny 130x66 | 100 | 30 | - | identical | 30,855 | 40.872 / 38.836 / 38.408 |
| P7 | 3 | 8 | plasma 1920x1080 | 160 | 250 | --late | identical | 44,904,658 | 26.761 / 25.972 / 25.979 |
| P4 | 0 | 8 | small 322x242 | 100 | 30 | --timing-infoon | identical | 18,397 | 45.611 / 43.788 / 43.757 |
| P1 | 0 | 8 | ts2 1920x1080 | 100 | 60 | - | identical | 2,072,043 | 49.380 / 45.255 / 45.987 |
| P4 | 2 | 8 | ts2 1920x1080 | 100 | 60 | --output-delay5 | identical | 2,012,521 | 49.809 / 45.935 / 47.112 |
| P4 | 0 | 10 | small 322x242 | 90 | 1 | - | identical | 127,518 | 46.907 / 45.822 / 45.105 |
| P4 | 5 | 10 | life 640x360 | 120 | 60 | - | identical | 980,495 | 37.476 / 36.785 / 34.981 |
| P7 | 7 | 10 | cell 854x480 | 120 | 60 | - | identical | 383,047 | 36.028 / 100.000 / 100.000 |
| P4 | 2 | 10 | life 640x360 | 100 | 30 | --stride-pad40 | identical | 1,348,033 | 40.170 / 38.459 / 37.244 |
| P6 | 2 | 10 | tiny 130x66 | 100 | 30 | - | identical | 18,026 | 41.482 / 39.704 / 39.344 |
| P7 | 3 | 10 | plasma 1920x1080 | 160 | 250 | --late | identical | 25,270,914 | 26.482 / 27.386 / 27.249 |
| P4 | 0 | 10 | small 322x242 | 100 | 30 | --timing-infoon | identical | 15,146 | 46.532 / 44.544 / 43.867 |
| P1 | 0 | 10 | ts2 1920x1080 | 100 | 60 | - | identical | 1,202,304 | 48.845 / 46.077 / 45.948 |
| P4 | 2 | 10 | ts2 1920x1080 | 100 | 60 | --output-delay5 | identical | 1,126,878 | 49.092 / 46.516 / 46.165 |
| P4 | 2 | 8 | life 640x360 | 100 | 60 | --highbitdepthon | identical | 1,940,047 | 42.533 / 36.948 / 36.591 |
| P7 | 3 | 8 | small 322x242 | 100 | 30 | --highbitdepthon | identical | 12,605 | 45.735 / 45.193 / 44.711 |
| P4 | 2 | 8 | small 322x242 | 255 | 30 | - | identical | 3,665 | 25.563 / 25.571 / 22.090 |

### 15.4 Capabilities: the AV1 minimum size, resolved

11.7 left it open: the driver reports 192x128 and FFmpeg encoded smaller. Through FFmpeg, 2
frames of `testsrc2` each, NV12 and P010 alike:

| Width at height 128 | 128, 129: refused | 130 to 144, 192: encoded |
|---|---|---|
| **Height at width 192** | **64, 65: refused** | **66 to 80, 128: encoded** |

The refusals are the HEVC/H.264 message, "Frame dimensions are less than the minimum supported
value". Corners: 130x66 and 131x67 encoded; 129x66, 130x65, 129x65 refused; 8192x66 and 130x8192
encoded, 8194 refused. At 130x66 every configuration tried encodes and decodes in libaom: P7 with
3 B-frames, P1 low latency, P4 ultra low latency, 2x2 tiles (FFmpeg only), `-highbitdepth` with 7 B-frames,
P010 at P6 with 2 B-frames.

So the driver's real AV1 minimum is 130x66: 129x65 exclusive, the same shape as HEVC's 129x33
and H.264's 145x49 (14.4), while the reported value (192x128) is neither. `supports_size` now
takes, for AV1, the smaller of the reported minimum and 130x66, inclusive; `min_width()` and
`min_height()` still return the reported values. Unit test
`av1_size_limits_use_the_measured_minimum_under_the_reported_one`, hardware test
`av1_configurations_refused_are_typed_errors` (130x66 encodes, 128x66 and 130x64 are
`UnsupportedConfig`, 8- and 10-bit), and two byte-identity cells at 130x66.

The other two AV1 capability notes of 11.7:

1. **B-frames: 7 with a flat GOP.** Through FFmpeg and through our encoder, 7 encodes and 8 is
   refused ("For non-Hierarchical-GOP, number of B-frames must be <= 7"); this crate does not
   configure hierarchical GOPs, so `max_b_frames_flat_gop()` is the limit it applies
   (`UnsupportedConfig` before the driver is asked).
2. **`SUPPORT_BFRAME_REF_MODE` = 7.** Through our encoder with `useBFramesAsRef` forced (a
   temporary probe, not in the API): modes 0 (disabled), 1 (each), 2 (middle, the preset's), 4
   encoded three different valid streams (every gate, `rusty_av1d` decode); modes 3 and 7 gave
   exactly mode 0's bytes. Mode 0 equals FFmpeg's `-b_ref_mode disabled`, mode 2 its `middle`;
   FFmpeg refuses `each` for AV1 on this GPU ("No capable devices found", its equality test of
   11.7), so mode 1 has no FFmpeg stream to compare with. Not exposed: the B-frame reference mode
   is not in the API for any codec yet.

### 15.5 Negative controls

| Mistake | Result |
|---|---|
| An HEVC profile on an AV1 config, HEVC or H.264 options on AV1, AV1 options on HEVC | `InvalidConfig`, before any driver call |
| Sizes under 130x66, 8 B-frames | `UnsupportedConfig` (15.4) |
| Initialise-params version 0, config version without bit 31, picture-params revision bit flipped, AV1 8- and 10-bit | `NV_ENC_ERR_INVALID_VERSION` from the named call |
| P010 surfaces with `inputPixelBitDepthMinus8` 0 | `nvEncRegisterResource`: `NV_ENC_ERR_INVALID_PARAM` |
| NV12 surfaces with `inputPixelBitDepthMinus8` 2 | `nvEncInitializeEncoder`: `NV_ENC_ERR_INVALID_PARAM`, "10 bit to 8 bit internal bit depth conversion is not supported." |
| `inputPixelBitDepthMinus8` 1 or 4 (P010), 7 (NV12) | `nvEncInitializeEncoder`: `NV_ENC_ERR_INVALID_PARAM`, "Invalid input pixel bit depth." |
| An 8-bit frame sent to a 10-bit AV1 encoder, and the reverse | `InvalidFrame`, nothing sent, no frame counted |

`Fault::Av1InputBitDepthMinus8` is the new fault behind the input-depth rows.

### 15.6 Hardware suite and teardown

New hardware tests (8, plus 2 negative controls, 30 to 40 in all): AV1 encode/decode/accounting (input order,
one shown frame and a temporal delimiter per packet, the sequence header on key frames only,
the reported average QP equal to the quantizer index), 10-bit from P010 and from NV12 with
`high_bit_depth` (10-bit decode and PSNR, wrong-sample-type refusals, a padded stride), B-frames
(8-bit with 2 and 7, 10-bit with 1 and 3: hidden frames and `show_existing_frame` present,
`dts == pts`), the lookahead presets P6/P7 with 0 to 3 B-frames collected eagerly at delay 0 and
late, the output delay (1, 5, 32) against delay 0 field by field, the sequence header and forced
key frames, the options reaching the stream (timing information and colour change the sequence
header; colour changes nothing else; the preset's colour equals `Av1Color::UNSPECIFIED`), the
refused configurations, and AV1 in the capabilities test. The drop tests cover AV1: the
held-frames test adds AV1 8-bit and 10-bit with 1 to 4 B-frames, the mid-stream drop test an AV1
round in three, and the random-drop test picks one of five kinds (H.264, HEVC Main, HEVC Main
10, AV1 8-bit, AV1 10-bit) per round and checks an AV1 10-bit reference stream with 3 B-frames
after every 15 drops, besides the H.264 and HEVC ones.

| Check | Result |
|---|---|
| Hardware suite, serial (`cargo test --release -p rusty_nvenc --features fault-injection -- --ignored --test-threads 1`), on 1aa80500 | 40 + 3 + 1 pass (was 30 + 3 + 1) |
| Unit tests and doctests, without features and with `fault-injection,stage-timing` | 46 unit, 8 doctests, both builds |
| Drop/teardown tests (held frames, mid-stream drops) in 100 fresh processes (`--skip random`) | 100 of 100 |
| The random-drop test, 150 rounds each (30 H.264, 24 HEVC Main, 29 HEVC Main 10, 31 AV1 8-bit, 36 AV1 10-bit; 105 dropped with frames outstanding), 3 fresh processes | 3 of 3 (the seed is fixed, so the three repeat one sequence) |
| `fmt --check`, `clippy -D warnings` with and without `fault-injection,stage-timing`, `rustdoc -D warnings` (Linux); Windows clippy of the stub | clean |
| `tools/nvenc/gate.sh` with `CODEC=av1` (8-bit, 2 B-frames; `BITS=10`, P7, 3 B-frames) | every gate, byte-identical |
| H.264 and HEVC regression (`gate.sh`, presets P1/P4/P6/P7 with 0, 2 and 3 B-frames, H.264, HEVC Main and Main 10, three clips) | 36 of 36 byte-identical to `h264_nvenc` / `hevc_nvenc`, every gate passing (PSNR floor 25 dB) |

The other GPU user: a second session was running its own `rusty_nvenc` hardware tests on the
same GPU during the suite and the drop loop (`/root/nvcopies`). Nothing failed from it (no
`NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY`); the suite took 905 s instead of about 130.

### 15.7 Speed sanity check (not a hunt)

`aab.py` on the dev machine (adapted from 14.7's `hab.py`): whole process, `taskset -c 2`,
ours and `ffmpeg -c:v av1_nvenc` in ABBA order for 8 rounds plus an FFmpeg-against-FFmpeg pair
per round as the null arm, wall by `perf_counter`, CPU by `wait4`, output discarded in the timed
runs, the bench binary (`nvabench`, a scratch example not in the repository: one packet collected
per frame sent, default output delay) under rusty_alloc. Work parity: our frame, packet and byte
counts were the same in every run, and the bytes equal FFmpeg's (checked in a warm-up run per
cell). 1080p is the `testsrc2` clip of section 12, quantizer index 100, GOP 60. No other process
was using the GPU when the run started or ended (the other session's tests had stopped; checked
with `nvidia-smi` and `ps`), but single runs still swung widely, as the null arm shows.

| Cell | Wall, ours / FFmpeg (ours faster) | CPU, ours / FFmpeg | Null FFmpeg / FFmpeg, median (min..max) | Whole-process fps, ours / FFmpeg |
|---|---|---|---|---|
| P1, 8-bit, no B-frames, 1800 frames | 0.70 (8 of 8) | 0.61 (8 of 8) | 0.98 (0.79..2.33) | 289 / 205 |
| P4, 8-bit, 2 B-frames, 1800 frames | 0.63 (8 of 8) | 0.56 (8 of 8) | 1.02 (0.52..1.13) | 303 / 191 |
| P4, 10-bit from P010, 2 B-frames, 1200 frames | 0.76 (8 of 8) | 0.71 (8 of 8) | 0.99 (0.92..1.38) | 185 / 139 |

Read it as "not slower than FFmpeg": 8 of 8 is z = 2.83, and the null arm's span (0.52 to 2.33)
is wider than the differences. The direction matches H.264 (12.2) and HEVC (14.7). No hunt was
made, by instruction.

### 15.8 Traps met

1. **Windows Python writes the files it patches in the code page unless told otherwise**, and
   three of the repository's documents are CRLF in the index while the rest are LF. Patching
   scripts read and write UTF-8 and keep each file's line endings.
2. **A detached run started from `wsl.exe` died with it** until the launcher waited a moment
   and checked the process was there before returning; the empty log looked like a run that had
   not started yet.
3. **A test that shadows the `clip` helper with a local named `clip`** cannot call the helper
   again in the same function; `self::clip` reaches it.

### 15.9 Changes to the plan from this

- **B7** is done: H.264, HEVC and AV1 each pass section 5.2's gates, byte-identical to FFmpeg.
- **11.7**'s three AV1 notes are closed by 15.4: the real minimum is 130x66, the flat-GOP
  B-frame limit is 7 and is applied, and the B-frame reference mode 7 is a mask the driver
  takes more of than FFmpeg does.
- **B8**: 10-bit is in for HEVC and AV1; rate control remains. AV1's QP range is 0 to 255.
- **B9**: the `rff` wrapper maps `-c:v av1_nvenc` to `Config::av1`, `-timing-info` and
  `-highbitdepth` to `Av1Options` (`-tile-columns`/`-tile-rows` wait for 15.2a), and writes AV1 packets to
  MP4/Matroska as they are (one temporal unit each, the sequence header in `av1C` from
  `parameter_sets()`).

## 16. Windows x86-64 (plan, 2026-12-05)

Native Windows encoding through the same CUDA upload path as Linux. The ABI needs nothing new:
`src/abi/layout/windows_x86_64.in` already proves every struct for this target (section 10
item 2), and the function pointers are `extern "system"`. What is missing is the loader, the
CUDA library name, the platform gates in `lib.rs`, and the gates run on Windows.

**Order: HEVC first** (Tim, 2026-12-05: HEVC is what the team uses internally). HEVC is brought
up and gated, and handed to the testers (Starfire, and Comet as a Windows streaming host,
issue #304), before H.264 and AV1 are gated on Windows. Issue #304's acceptance configuration
is part of the HEVC bricks: an HEVC session with a target bitrate, a one-frame VBV, preset P1,
an infinite GOP, no B-frames, ultra-low-latency tuning, and an IDR on demand.

Dev machine: RTX 4060 Laptop, Windows 11, driver 616.64. WSL is down; everything runs natively.

| # | Brick | Done when |
|---|---|---|
| W1 | **Loader.** `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_SYSTEM32` (a DLL planted in the working directory or next to the program is never picked up), `GetProcAddress`, `FreeLibrary`, `GetLastError`, declared by hand like the `dlopen` block. Loads `nvEncodeAPI64.dll` and `nvcuda.dll`. A path (one with a separator) is loaded as given with `LOAD_WITH_ALTERED_SEARCH_PATH`, for `Driver::load_from`. | `Driver::load` reports the driver's API version; a missing name is `NoDriver` with the system's message; a real DLL that is not NVENC (`kernel32.dll`) is `MissingSymbol`. |
| W2 | **HEVC encodes on Windows.** The `Encoder`/`Session`/`CudaContext` path built for `windows` + `x86_64` as well; `encoder_stub` stays for every other target. HEVC Main from NV12, then Main 10 from P010. | An HEVC stream from `nvenc_gate` decodes in `rusty_h265` with the PSNR floor met, for NV12 and P010. |
| W3 | **HEVC gates.** The hardware suite (`--test-threads 1`), the examples (`nvenc_gate`, `nvenc_probe`, `nvenc_leak`, `nvenc_borrow`), drop and teardown tests, fault injection; byte identity against a Windows FFmpeg with `hevc_nvenc` (section 14.2's recipe) on P1, P4, P6 and P7 with B-frames, NV12 and P010, odd sizes near the minimum. If no FFmpeg build with NVENC exists on the machine, the decoder round trip stands in and the report says so. The driver version is recorded. | Every cell byte-identical (or the substitution stated); suite green; leak flat. |
| W4 | **Low-latency streaming for #304 (B8 in part, B6's forced keyframe and reconfiguration).** `RateControl::Cbr` and `RateControl::Vbr` with a bitrate, a maximum bitrate and a VBV buffer size; the tuning (ultra low latency) and preset P1 to P7 as they are; `gop_length` infinite; zero reorder delay; an IDR forced on one `encode` call (`Frame::force_keyframe`, which exists and becomes gated); `Encoder::reconfigure` for bitrate and VBV changes through `nvEncReconfigureEncoder` if it comes out clean, otherwise next. | Byte identity against FFmpeg at matched settings (`-rc cbr -b:v X -maxrate X -bufsize X -tune ull -zerolatency 1 -bf 0 -g -1` or the recipe the brick proves); every frame's size within the VBV; the IDR lands on exactly the frame asked for and the stream decodes from it. |
| W5 | **Hand-off.** Pushed branch, draft PR, `crates/rusty_nvenc/TESTING-WINDOWS.md` (build and run commands, what to try, how to report, known limits, #304's acceptance recipe and its latency measurement), and an example that runs the acceptance configuration and prints per-frame latency p50/p99/max (under rusty_alloc). | Starfire can build and run it from the PR alone. |
| W6 | **H.264 and AV1 on Windows.** The same gates as W3 for both codecs (AV1 8- and 10-bit). | As W3. |
| W7 | **CI.** A Windows job: build, clippy, tests. No GPU, so the hardware tests skip as they do on Linux CI. | Green on the PR. |
| W8 | **Speed.** Native Windows clock against FFmpeg at 1080p for H.264, HEVC and AV1: pinned, ABBA, null arm, output discarded, our arm under rusty_alloc. These are new numbers: the WSL numbers of sections 12 to 15 paid a host crossing on every driver call and are not compared with them. | A table with the null arm beside each row. |

**Next release, not this one: D3D11 texture input.** Comet (#304) hands the encoder D3D11 NV12
textures from the capture path; registering and mapping them (`NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX`)
avoids the GPU-to-CPU-to-GPU round trip. It is the Windows counterpart of CUDA-memory input and
the first thing Comet needs after this release. Section 3's `src/device/d3d11.rs` is that brick;
it is out of scope here, by instruction.

Proposed version: 0.5.0 (new platform, new public rate-control variants).

## 17. What the Windows port found (2026-12-05)

Native Windows 11, RTX 4060 Laptop, driver 616.64 (NVENC API 13.1), FFmpeg 9.1 (gyan.dev
essentials build, which has `h264_nvenc`, `hevc_nvenc` and `av1_nvenc`) as the reference
encoder and second decoder. Branch `feat/nvenc-windows`, draft PR #307.

### 17.1 W1 and W2: what porting took

- **The ABI needed nothing.** Section 10 item 2 holds: `windows_x86_64.in` proved every struct,
  and the session, encoder and upload code ran unchanged.
- **The loader** has four hand-declared `kernel32` functions. A bare name is loaded with
  `LOAD_LIBRARY_SEARCH_SYSTEM32`, so the working directory, the program directory and `PATH`
  are never searched. A test plants a file named like a DLL in the working directory and
  checks that the load fails with "not found" (126) rather than "not a valid image" (193).
  A path (anything with a separator) is made absolute and loaded with
  `LOAD_WITH_ALTERED_SEARCH_PATH`, for `Driver::load_from`. Error text comes from
  `std::io::Error::from_raw_os_error`, so `FormatMessageW` is not declared.
- **CUDA** is `nvcuda.dll`. Its function pointers are now `extern "system"`. That is the same
  ABI as `"C"` on both x86-64 targets, but it is what `CUDAAPI` means on Windows.
- **Platform gates** moved from `linux + x86_64` to `x86_64 + (linux | windows)`. Two examples
  needed porting:
  - `nvenc_leak` read `/proc`. On Windows it reads the working set, the handle count and the
    private commit.
  - `nvenc_borrow` wrote to `/dev/shm`. It now uses the temporary directory.
- **Trap: the workspace refuses to load in a sparse checkout**, because `default-members`
  names crates that are not checked out. The worktree overrides `default-members` locally and
  never commits it; files are staged by name.

### 17.2 W3: HEVC gates

All gates are `nvenc_gate` against FFmpeg 9.1, run with `cmp` on the streams and on FFmpeg's
decode against `rusty_h265`'s.

| Matrix | Cells | Byte-identical | Our decoder = FFmpeg's decode, PSNR floor, accounting |
|---|---:|---:|---:|
| Constant QP: P1/P4/P6/P7 x 0 to 3 B-frames x Main (NV12) / Main 10 (P010); 4 clips 322x242 to 1080p; QP 18 to 35; GOP 17 to 250; delay 0/2/5/late | 32 | 32 | 32 |
| Extra: intra-only, 4 and 5 B-frames at P7, stride +40, AUD, 130x34 at P6 with 2 B, 132x36 at P7 with 3 B; NV12 and P010 | 14 | 14 | 14 |
| Rate control: CBR ULL/LL at P1/P3/P4/P7 with infinite GOP, zero reorder delay and forced IDRs (640x360 at 2 Mbit/s, one-frame VBV; 1080p at 12 Mbit/s); VBR LL and HQ; CBR HQ with 3 B; CBR at 132x36; NV12 and P010 | 24 | 24 | 24 |

The suite (`--include-ignored --test-threads 1 --features fault-injection`) gives 48 unit, 5
driver, 45 hardware and 12 doctests, all passing natively. The three new hardware tests are
the #304 acceptance case, `reconfigure` and VBR.

### 17.3 W4: what matching FFmpeg's rate control took

1. **CBR needed nothing hidden.** FFmpeg 9.1 does not turn on the buffering-period SEI for
   HEVC CBR. It was guessed at first; the extra SEI was the only difference. The switch is
   offered (`HevcOptions::buffering_period_sei`), but it is not part of the recipe.
2. **VBR starts the rate controller at QPs 21/26/34.** FFmpeg's `set_vbr` sets
   `enableInitialRCQP` with P = 26 and I and B derived from `i_qfactor`/`b_qfactor`. Under the
   low-latency tunings this changes the slice data (`-init_qpP 30` changes FFmpeg's own
   stream), while under HQ it does not. `Bitrate::initial_qp` was added; the recipe sets
   (21, 26, 34).
3. **Bitrate modes write `multiPass = disabled`**, as FFmpeg's `-multipass` default does.
4. **The forced IDR needed no change.** The existing `FORCEIDR | OUTPUT_SPSPPS` flags match
   `-forced-idr 1 -force_key_frames` byte for byte.
5. **A one-frame VBV is the driver's target, not a hard ceiling.**
   - IDRs come out at 1.16 to 1.31 times the buffer. This is NVENC's `lowDelayKeyFrameScale`.
   - At 640x360 and 2 Mbit/s, P pictures run up to 1.08 times the buffer once the rate
     controller has caught up with a target the content did not need: 11 to 17 of 57
     pictures at P1/P3/P7. At 1080p and 12 Mbit/s no P picture exceeded it.
   - FFmpeg's stream is the same bytes, so this is the driver.
   - The gates report it, and `--vbv-strict` enforces it.

### 17.4 W6: H.264 and AV1

- **AV1: 14 of 14 byte-identical.** P1/P4/P7 with 0 and 2 B-frames, in 8-bit and 10-bit,
  plus CBR/ULL with forced IDRs. No recipe change.
- **H.264: 14 of 14, with `-s12m_tc 0` on FFmpeg's side.** P1/P4/P6/P7 with 0, 2 and 3
  B-frames, Main and High, plus CBR/ULL with forced IDRs and VBR/HQ.
  - The Windows builds (8.1.2, 9.0.2 and 9.1 all tried) default to `-s12m_tc 1`, which sets
    `enableTimeCode`. That changes the SPS HRD's `time_offset_length`. FFmpeg also sets
    `skipClockTimestampInsertion` per picture, an API 13 field that our 12.1 ABI does not
    have.
  - With `enableTimeCode` on our side, the SPS matched, but every picture timing SEI then
    carried a zero clock timestamp (14 bytes against 8). So the knob was not shipped, and the
    recipe turns FFmpeg's default off instead.
  - The slices were identical in every case. FFmpeg 8.0.1 on WSL never showed this.

### 17.5 Leak and latency

**Leak** (`nvenc_leak`, 1280x720 H.264, 2,000 iterations after warm-up):
- **encode** (three frames per session): working set -280 KiB over the second half;
  commit 365 → 370 MiB, flat after 400 iterations; handles 379 → 374; GPU memory unchanged.
- **full** (the driver and CUDA reloaded every iteration): working set +276 KiB over the
  second half; commit 504 → 497 MiB; handles 379 → 374; GPU memory unchanged.
- **poison control**: about 53 MB of working set, 90 MiB of GPU memory, 8 handles and
  140 MiB of commit per forgotten encoder. The instruments can see a leak.

**Latency** (`nvenc_lowlat`, #304's configuration: HEVC 1080p60, CBR 20 Mbit/s, VBV
333,333 bits, ULL, infinite GOP, no B-frames, zero reorder delay, output delay 0, an IDR
every 120 frames). Synthetic moving content, 1,800 frames after 30 of warm-up, unpinned,
one run each. Each frame is timed from `encode` with a host NV12 frame to the return of its
packet, so the upload is included.

| Preset | p50 ms | p90 | p99 | p99.9 | max | CPU ms/frame | Sustained fps | Largest non-key / VBV | IDRs on their frame |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P1 | 1.505 | 1.679 | 2.084 | 2.275 | 2.750 | 0.538 | 648 | 1.010 | 15 of 15 |
| P3 | 2.560 | 2.853 | 3.194 | 3.542 | 3.845 | 0.616 | 382 | 1.006 | 15 of 15 |
| P4 | 3.115 | 3.445 | 3.754 | 4.143 | 4.213 | 0.703 | 316 | 1.012 | 15 of 15 |
| P7 | 3.467 | 3.789 | 4.108 | 4.597 | 4.886 | 0.625 | 284 | 1.007 | 15 of 15 |

The bitrate came within 2.0 to 2.4% under the target. Comet reported about 1.35 ms per
1080p P1 frame from its D3D11 path, which needs no upload. The upload measured about 0.4 ms
in 12.1, so the two are about level. Comet's side-by-side on its own content is the
comparison that counts.

### 17.6 W8: native speed

Whole process pinned to one logical CPU (affinity mask 0x4), 10 rounds, with each round running ours, FFmpeg and FFmpeg again in rotating order; the FFmpeg pair is the null arm. FFmpeg 9.1 reads the raw 30-frame `testsrc2` clip with `-stream_loop` and `-f null`. Ours is `nvenc_bench`, under rusty_alloc, which reads the same file frame by frame and discards the packets. The bytes were checked equal to FFmpeg's in every cell (an FNV-1a hash of our stream against FFmpeg's file). Driver 616.64, RTX 4060 Laptop.

| Cell (1920x1080, 1,800 frames) | Wall, ours / FFmpeg (ours faster in) | CPU, ours / FFmpeg | Null FFmpeg / FFmpeg, median (min..max) | Whole-process fps, ours / FFmpeg |
|---|---|---|---|---|
| HEVC P1 Main, no B-frames, QP 27 | **0.58** (10 of 10) | 0.55 | 1.02 (0.92..1.49) | 731 / 468 |
| HEVC P4 Main 10 (P010), 2 B-frames, default output delay 2 | 0.92 (6 of 10) | 0.55 | 1.05 (0.85..1.17) | 308 / 279 |
| ... with `output_delay = Some(8)` | **0.63** (9 of 10) | 0.60 | 0.99 (0.86..1.34) | 445 / 275 |
| HEVC P1 ULL CBR 20 Mbit/s, one-frame VBV, output delay 0 (the latency default) | 1.59 (0 of 10) | 0.62 | 1.00 (0.92..1.06) | 322 / 516 |
| ... with `output_delay = Some(2)` | **0.76** (10 of 10) | 0.63 | 1.02 (0.89..1.11) | 659 / 527 |
| H.264 P1 Main, no B-frames | **0.75** (10 of 10) | 0.59 | 1.00 (0.94..1.13) | 747 / 549 |
| H.264 P4 High, 2 B-frames, default output delay 2 | 1.20 (2 of 10) | 0.57 | 1.02 (0.66..1.11) | 371 / 481 |
| ... with `output_delay = Some(8)` | 1.03 (2 of 10) | 1.09 | 1.01 (0.93..1.10) | 455 / 461 |
| AV1 P1 8-bit, no B-frames, QP 100 | **0.59** (10 of 10) | 0.56 | 1.02 (0.91..1.09) | 786 / 461 |
| AV1 P4 10-bit (P010), 2 B-frames, default output delay 2 | 1.28 (1 of 10) | 0.55 | 1.05 (0.94..1.23) | 221 / 293 |
| ... with `output_delay = Some(8)` | **0.72** (10 of 10) | 0.67 | 1.01 (0.96..1.06) | 417 / 295 |

Two findings:

1. **The default output delay of 2 is too shallow on native Windows with B-frames.** In a
   pinned sweep of single runs on H.264 P4 with 2 B-frames, delay 2 took 8.9 s, delay 4
   5.6 s, delay 8 3.7 s and delay 16 3.7 s; FFmpeg took 3.7 s. AV1 10-bit showed the same
   shape (7.9 s, 4.1 s, 4.1 s). Under WSL, delay 1 was the whole gain (12.2). The stream
   does not change. Changing the default (for B-frames and lookahead, or on Windows only)
   is a decision for Tim. Until then, set `output_delay = Some(8)` for throughput with
   B-frames on Windows.
2. **The first P010 arm converted bytes to `u16` on the CPU, frame by frame.** That cost
   the HEVC Main 10 cell 1.11 against 0.92. `nvenc_bench` now reads P010 straight into the
   16-bit buffer, as FFmpeg does.

### 17.7 Next

- **D3D11 texture input** for Comet (#304).
- **The default `output_delay` with B-frames on Windows** (17.6): Tim's call.
- `lowDelayKeyFrameScale` as a knob, if Comet's keyframe bursts matter.
- API 13 fields (time code skip, separate input/output bit depth) if FFmpeg's defaults are to
  be matched without flags.
