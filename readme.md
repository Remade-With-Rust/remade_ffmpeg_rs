### In The Wild with 702,819 Active Installs (6 hour Issue response, 72 hour Issue closure)

<a href="https://mata.network">MATA Disco</a> is a sovereign distributed cloud and digital freedom toolkit enabling ownership and accessibility of data. remade_ffmpeg_rs powers all media across the Disco Party.

Build the new internet with our <a href="https://drive.google.com/drive/u/0/folders/1VjvP1zSJWH1DmkTqL1qEPt3OM8Ub8jPX">AI skills for Rust</a>.

FREE RAG Converter Online -- <a href="https://RAGconverter.com">RAGconverter.com</a>

# remade_ffmpeg_rs

[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platforms: Windows · macOS · Linux · Web](https://img.shields.io/badge/platforms-Windows%20%C2%B7%20macOS%20%C2%B7%20Linux%20%C2%B7%20Web-informational)

**FFmpeg's command line and formats, rebuilt from the ground up in memory-safe Rust.**

Decode, encode, transcode, mux and probe audio, video and images, from the `ffmpeg` and `ffprobe` commands you already know or from a Rust library in your own product.

- **Drop-in:** the same commands, flags and file formats.
- **Commercial-friendly:** Apache-2.0, with no copyleft in the library, command line, server or any codec.
- **Built for untrusted files:** checked against reference decoders and fuzzed with damaged input.
- **Independent code:** a reimplementation, not a fork. It contains none of FFmpeg's code.

> **Status:** pre-1.0 and not yet independently audited. APIs and codec coverage are still moving. See [SECURITY.md](SECURITY.md), the [compatibility and patent matrix](docs/compatibility.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

Sister project: [FFAI](https://github.com/remade-with-rust/ffai), media for an AI-first world.

## Install

```sh
cargo install rff-cli                           # rff + rffprobe
cargo install rff-cli --features drop-in-names  # also ffmpeg + ffprobe
cargo add remade-ffmpeg                         # the engine as a library
```

No NASM? `cargo install rff-cli --no-default-features` builds without it; AV1/AVIF encode is then about 3× slower and decode 1.5–3× slower (same output).

The drop-in names are opt-in because they shadow a real FFmpeg on your `PATH`. Prebuilt archives with both name pairs are on [Releases](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/releases).

## Quick start

```sh
rff -codecs                                          # what this build supports
rffprobe input.mp4                                   # inspect a file
rff -i input.wav -c:a aac -b:a 128k -y output.m4a    # WAV -> AAC in MP4
rff -i input.wav -c:a flac -y output.flac            # lossless
rff -i input.avif -c:v avif -y output.avif           # AV1 decode + re-encode
```

The engine also runs as an API-first HTTP server:

```sh
cargo run -p rff-server   # listens on 127.0.0.1:8080
curl localhost:8080/v1/codecs
```

## Built for files that fight back

Media decoders parse untrusted bytes at high speed, which is where memory-safety bugs live. Every codec here is compared with an outside reference, and every speed-up is checked against the code it replaces.

| Codec | Conformance |
|---|---|
| **VP9** | all 314 vectors of libvpx's test list bit-exact; a sample runs in CI |
| **HEVC** | 147 of 147 JCT-VC streams bit-exact |
| **H.264** | 35 of 35 openh264 conformance streams bit-exact; our encoder's output decodes bit-exactly in FFmpeg at QP 0–51 |
| **AV2** | 47 clips byte-identical to AOM's `avmdec` |
| **AAC** | all 83 non-USAC ISO/IEC 14496-26 streams within 1 LSB of FFmpeg, checked in CI |
| **MP3** | bit-exact against FFmpeg; Layers I and II within 1 LSB of the ISO vectors |

| Protection | Evidence |
|---|---|
| **Hostile input** | No panics in 50,000 malformed VP9 streams per CI run, 117,120 mutated JPEG decodes or 2,100 mutated PNGs. AAC and MP3 are fuzzed nightly. |
| **Damaged files** | Over 824 damaged audio files we recover at least as much audio as symphonia on every one, and more on 184. ArtCraft ran an independent check on 434 files ([#125](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/issues/125)); its one shortfall is fixed. |
| **Memory safety** | Safe Rust on the core path. The H.264 and HEVC cores are `#![forbid(unsafe_code)]`. SIMD kernels are isolated and tested against scalar code, and Miri runs on the AAC and MP3 libraries. |
| **Supply chain** | `cargo-deny`, `cargo-audit` and `cargo-vet` in CI, with a CycloneDX SBOM per crate. |

Faults reported by users are fixed with a regression test and before-and-after numbers; [#125](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/issues/125) and [#129](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/issues/129) are examples.

## Speed against FFmpeg

Measured on one pinned core with interleaved runs, unless a row says otherwise. [docs/benchmarks.md](docs/benchmarks.md) has the methods.

| | vs FFmpeg (C) |
|---|---|
| **AAC encode** | **3.2–7.9× faster**, frame-parallel (FFmpeg's encoder is single-threaded) |
| **Vorbis decode** | **2.8–6.2× faster** on one core, about 2,600× real time |
| **Vorbis encode** (vs `libvorbis`) | **about 2× faster** per core at matched quality on music; libvorbis needs fewer bits for that quality |
| **FLAC encode** | **1.7–3.6× faster** on CD stereo, files within 2% of `flac`'s size |
| **FLAC decode** | **2.6–3.5× faster** on CD stereo, about 2,800–5,500× real time |
| **PNG decode** | **2.55–2.89× faster** |
| **Opus encode** (vs `libopus`) | **1.50×** on CELT speech and **1.60×** on stereo music, per core, at quality parity (−0.015 BD-ODG over 18 classes) |
| **HEVC decode** | **1.37×** on weighted prediction; parity on deblocking-heavy and 10-bit streams; **0.80–0.86×** on mainstream 8-bit inter |
| **MP3 decode** | **1.7–2.0× faster** than FFmpeg's native decoder on one core, about 1,100× real time |
| **MP3 encode** (vs LAME) | **about 2× faster** than `libmp3lame`, about 150× real time; LAME still leads on PEAQ quality |
| **VP9** | decode at **0.8–1.1×** the speed of FFmpeg's assembly on most streams, about 0.55× at very low bitrates; encode at 0.73× libvpx's speed and +41% bitrate |
| **GPU encode** (NVENC: H.264, HEVC, AV1 vs FFmpeg's `*_nvenc`) | **1.27–1.41× faster** at 1080p with **34–45% less CPU**, byte-identical output. See [GPU encoding](#gpu-encoding-with-nvenc). |

## GPU encoding with NVENC

[`rusty_nvenc`](https://crates.io/crates/rusty_nvenc) drives NVIDIA's hardware encoder from pure Rust, with no C headers, `bindgen` or C toolchain in the build.

- **Codecs:** H.264, HEVC (8-bit and 10-bit) and AV1 (8-bit and 10-bit, RTX 40 series or later).
- **Output:** byte-identical to FFmpeg's `h264_nvenc`, `hevc_nvenc` and `av1_nvenc` in all 141 tested configurations.
- **Speed:** 1.27–1.41× FFmpeg's at 1080p with 34–45% less CPU, measured on an RTX 4060 Laptop GPU; the next frame uploads while the GPU encodes the current one.
- **Safety:** every driver failure is a typed error, and an encoder can be dropped at any point.

The [crate README](crates/rusty_nvenc/README.md) has the full results, test system and supported platforms.

## Codecs and formats

Every backend is pure Rust with no C/C++ FFI, and every container (de)muxer is our own code. [docs/codecs.md](docs/codecs.md) has the full per-codec detail and measurements.

| Codec | Decode | Encode | Backend |
|---|:---:|:---:|---|
| H.264 | ✅ | ✅ | [`rusty_h264`](https://crates.io/crates/rusty_h264) |
| HEVC / HEIC | ✅ | | [`rusty_h265`](https://crates.io/crates/rusty_h265) |
| VP9 | ✅ | ✅ | [`rusty_vp9`](https://crates.io/crates/rusty_vp9) |
| AV1 / AVIF | ✅ | ✅ | [`rusty_av1d` / `rusty_av1e`](https://github.com/Remade-With-Rust/rusty-av1-toolkit) |
| AV2 (research preview) | ✅ | | [`rusty_av2d`](https://crates.io/crates/rusty_av2d) |
| AAC (LC, Main, LTP, HE v1/v2, LD/ELD) | ✅ | ✅ LC | [`rusty_aac`](https://crates.io/crates/rusty_aac) |
| MP3 / MP2 / MP1 | ✅ | ✅ MP3 | [`rusty_mp3`](https://crates.io/crates/rusty_mp3) |
| Opus | ✅ | ✅ | [`rusty-opus`](https://crates.io/crates/rusty-opus) |
| Vorbis | ✅ | ✅ | [`rusty_vorbis`](https://crates.io/crates/rusty_vorbis) |
| FLAC | ✅ | ✅ | [`rusty_flac`](https://crates.io/crates/rusty_flac) |
| ALAC | ✅ | | in-house |
| PCM, G.711, MS/IMA ADPCM | ✅ | ✅ PCM | in-house |
| PNG, JPEG, WebP | ✅ | ✅ | [`rusty_png`](https://crates.io/crates/rusty_png), [`rusty_jpeg`](https://crates.io/crates/rusty_jpeg), [`rusty_webp`](https://crates.io/crates/rusty_webp) |
| GIF · JPEG XL | ✅ | ✅ GIF | `gif` · `jxl-oxide` |
| H.264, HEVC, AV1 on NVIDIA GPUs (NVENC) | | ✅ | [`rusty_nvenc`](https://crates.io/crates/rusty_nvenc): Rust down to NVIDIA's driver; library only, not yet in the CLI |

**Containers:**
- **Demux and mux:** MP4/MOV (including fragmented read), Matroska/WebM, Ogg, WAV (RF64/BW64), FLAC, AVI, IVF, AVIF and the image formats.
- **Demux only:** AIFF/AIFF-C, CAF, and HEIF/HEIC still images (iPhone photos: grids, alpha, `clap`/`irot`/`imir`, Exif; [`rff-format-heif`](https://crates.io/crates/rff-format-heif)).

## Architecture

The Cargo workspace mirrors FFmpeg's library split:
- a dependency-free core (`rff-core`);
- codec and format layers (`rff-codec`, `rff-format`);
- one crate per codec and per container;
- the engine facade (`rff`, published as `remade-ffmpeg`);
- thin front-ends: `rff-cli`, `rff-server`, and a Dioxus `rff-ui`.

Adding a backend means implementing `Decoder`/`Encoder` or `Demuxer`/`Muxer` and calling `register(...)`. [docs/architecture.md](docs/architecture.md) has the details, and [docs/roadmap.md](docs/roadmap.md) has what's next: AV2 encode, fMP4/CMAF, low-latency live, IAMF.

**Server authentication:**
- **MATA mID:** a locally verified cryptographic identity, with no central auth server (`rff-auth`, feature `mata-mid`).
- **Bearer tokens:** a standard bearer-token option for stock clients.

**Building from source:**
- **Toolchain:** Rust 1.85+.
- **Commands:** `cargo build`. The default `h264-asm` feature is portable Rust SIMD with no assembler or C; `--no-default-features` gives scalar H.264, and `--features https` adds TLS input.

## License, patents, trademark

- **License:** Apache-2.0. The library, CLI, server and every codec/format crate have **no copyleft** in their dependency tree, enforced in CI by `cargo-deny`. The optional Dioxus UI is scoped out of that gate, since its webview stack pulls in MPL-2.0 crates.
- **Patents:** this is a clean-room reimplementation, which clears copyright but not patents.
  - **No obligations:** most of the stack is royalty-free or patent-expired (AV1, VP9, Opus, FLAC, Vorbis, PNG, JPEG, WebP, MP3).
  - **Patent-relevant:** **H.264 and AAC**. As with FFmpeg, no patent license is granted, and any royalties fall to whoever distributes or commercially deploys a product that includes them.
  - Details are in [docs/compatibility.md#patents](docs/compatibility.md#patents). This is not legal advice.
- **Trademark:** not affiliated with or endorsed by the FFmpeg project. "FFmpeg" is a trademark of Fabrice Bellard. The `ffmpeg`/`ffprobe` names exist only for command-line compatibility.

## Remade With Rust

<!-- ORG BOILERPLATE — keep identical across repos -->

**Remade With Rust** is an initiative by [Mata Network](https://www.mata.network)
to rebuild essential C and C++ tools in Rust — for the memory safety, the
predictable performance, and the freedom of a permissive license. Each project is a reimplementation, not a fork: same wire protocols and file formats,
new code you can actually depend on.

We build the core to production grade and open-source it so the community can
extend it. No copyleft. No surprises. Just the tools we rely on, made faster and
safer.

→ More projects: **[remadewithrust.com](https://remadewithrust.com)** and **[github.com/remade-with-rust](https://github.com/remade-with-rust)** 

<!-- /ORG BOILERPLATE -->

## About Mata Network

<!-- ORG BOILERPLATE — keep identical across repos -->

[Mata Network](https://www.mata.network) builds sovereign, self-hostable
infrastructure. **Remade With Rust** is our open-source home for the
permissively-licensed building blocks that work depends on.

<!-- /ORG BOILERPLATE -->
