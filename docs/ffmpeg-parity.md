# FFmpeg parity & scope

A living map of how `remade_ffmpeg_rs` lines up against FFmpeg, what we
deliberately leave out, and what's in flight. FFmpeg is a *composite* of three
command-line tools and eight libraries; this tracks our 1:1 coverage of that
surface plus the codecs that actually move global traffic.

## Tools & libraries (8 of 11 in place)

| FFmpeg component | Kind | Our equivalent | Status |
|---|---|---|---|
| `ffmpeg` | tool | `rff-cli` → `ffmpeg` binary | ✅ |
| `ffprobe` | tool | `rff-cli` → `ffprobe` binary | ✅ |
| `ffplay` | tool | — | ⛔ **out of scope** — minimal SDL demo player; real playback is `rff-ui` (Dioxus) / `rff-server`, or VLC/mpv/browsers |
| `libavcodec` | lib | `rff-codec` + the codec crates | ✅ core; codec set partial (below) |
| `libavformat` | lib | `rff-format` + 12 container crates | ✅ |
| `libavfilter` | lib | `rff-filter` (scale, crop, pad, hflip, vflip, transpose, format) | ◑ 7 filters |
| `libavutil` | lib | `rff-core` | ✅ |
| `libswscale` | lib | `rff-filter` `scale` + `format` (RGB↔YUV) | ◑ scaling + pixfmt convert |
| `libswresample` | lib | `rff-resample` (windowed-sinc FIR) | ✅ |
| `libavdevice` | lib | — | ⏸ **deferred** — capture/render device I/O (webcam/screen/mic) is platform-heavy and orthogonal to an API-first transcode engine; revisit only if local live-capture becomes a product need |
| `libpostproc` | lib | — | ⛔ **out of scope** — legacy MPEG-1/2/4 deblock/dering (`-vf pp`/`spp`), effectively deprecated; modern deblock/denoise lives in `libavfilter` |

Beyond FFmpeg we also ship `rff-server` (HTTP API), `rff-auth` (sovereign MATA
mID), `rff-ui` (Dioxus cross-platform app), and the `rff` engine facade.

### Scope decisions (recorded)

- **ffplay — won't build.** The UI/server layer is our playback story.
- **libavdevice — deferred** (not at launch). Decision gate: a concrete
  screen/webcam-capture product requirement.
- **libpostproc — won't build.** Legacy/deprecated.

## Top-10 globally-used codecs (7 ✅ · 1 🟡 · 2 ❌)

Ranking is approximate (it shifts by metric — streaming volume vs file count vs
device support) but defensible.

| # | Codec | Type | Status |
|---|---|---|---|
| 1 | **H.264 / AVC** | video | ✅ **decode + encode** — `rusty_h264`, default with SIMD asm (vendored openh264 BSD-2, needs `nasm`); `--no-default-features` for scalar pure Rust |
| 2 | **AAC** | audio | ✅ in-house decoder, bit-exact vs FFmpeg (decode-only) |
| 3 | **H.265 / HEVC** | video | ✅ **decode** — in-house [`rusty_h265`](https://crates.io/crates/rusty_h265), **147/147 JCT-VC HEVC_v1 streams bit-exact** (every picture also matches its decoded-picture-hash SEI), Main / Main 10 / Main Still Picture; `#![forbid(unsafe_code)]`, zero dependencies. Software encode not yet; hardware encode via [`rusty_nvenc`](https://crates.io/crates/rusty_nvenc) (below) |
| 4 | **MP3** | audio | ✅ in-house **decoder + encoder** — decode **bit-exact vs FFmpeg**; encode MPEG-1/2/2.5, CBR/VBR, joint stereo, block switching (`rusty_mp3`, standalone crate) |
| 5 | **VP9** | video | ✅ in-house **decoder + encoder** — decode 314/314 libvpx test-list vectors; encode **pixel-exact vs libvpx & ffmpeg** (RDO, golden/ALT-REF, two-pass) |
| 6 | **JPEG** | image | ✅ decode + encode |
| 7 | **AV1** | video | ✅ decode + encode (rav1d/rav1e) |
| 8 | **Opus** | audio | ✅ decode + encode |
| 9 | **PNG** | image | ✅ decode + encode |
| 10 | **WebP** | image | ✅ decode + lossless encode |

Beyond the top 10 we also cover GIF (enc+dec), Vorbis (dec), FLAC (dec), PCM
(enc+dec), JPEG XL (dec).

With HEVC decode landed 2026-09-05, **all 10 of the top 10** have a pure-Rust
decoder.

## Hardware codecs (NVIDIA)

[`rusty_nvenc`](https://crates.io/crates/rusty_nvenc) is the counterpart of
FFmpeg's `*_nvenc` encoders: a pure-Rust front end to NVIDIA's NVENC (the
driver stays NVIDIA's; the header, `bindgen` and C loader are replaced). Linux
and Windows x86-64, with an NVIDIA GPU and driver. In the CLI by name
(`-c:v hevc_nvenc`), with [`rusty_nvdec`](https://crates.io/crates/rusty_nvdec)
for decoding (`-hwaccel cuda`): see [compatibility](compatibility.md).

| FFmpeg encoder | `rusty_nvenc` | Inputs | Byte-identical to FFmpeg at matched settings |
|---|---|---|---|
| `h264_nvenc` | `Config::h264` | 8-bit NV12 | 42 of 42 streams (presets P1, P4, P6, P7 with 0 to 3 B-frames, four clips) |
| `hevc_nvenc` | `Config::hevc` | Main from NV12, Main 10 from P010 | 46 of 46 streams |
| `av1_nvenc` | `Config::av1` | 8-bit NV12, 10-bit P010 (RTX 40 series and later) | 53 of 53 streams |

Measured on an RTX 4060 Laptop (driver 616.64, WSL 2) against FFmpeg 8.0.1;
the streams also decode in `rusty_h264` / `rusty_h265` / `rusty_av1d` to the
same frames as FFmpeg's decoder.

## In flight

- **AV2** — in-house pure-Rust decoder, forward-looking (successor to AV1; not
  yet deployed globally).
- **MP3 encoder** — psychoacoustic model + two-loop quantizer (the decoder is
  done and bit-exact).

### MP3: why in-house

The Rust MP3 landscape forces a license fork against our "no copyleft in core"
rule (enforced by `cargo-deny`):

| Option | Pure Rust? | License | Verdict |
|---|---|---|---|
| [Symphonia](https://github.com/pdeljanov/Symphonia) (`symphonia-bundle-mp3`) | ✅ robust | **MPL-2.0** (weak copyleft) | ❌ trips the core license gate; core/published binaries can't use it |
| [puremp3](https://github.com/Herschel/puremp3) | ✅ | MIT / CC0 (permissive) | ✅ passes the gate, but WASM-focused, less complete, lightly maintained |
| rmp3 / minimp3-rs | ❌ FFI to C minimp3 | permissive | ❌ breaks the pure-Rust guarantee |

So the robust option is the one license we can't use in core, and the permissive
option is the incomplete one. MP3 patents **expired in 2017** (no patent risk)
and Layer III is exhaustively documented, so we write our own — consistent with
AAC and VP9. `puremp3` stays a possible fast-start reference.

## Highest-impact next additions

With H.264, MP3 and now **HEVC decode** done, the top 10 has no decode gap
left. Just outside it, **AC-3 / E-AC-3** (Dolby) and **MPEG-2** (DVD/broadcast
legacy) are the next tier. HEVC *encode* is the remaining HEVC half, and a
separate mission with a separate patent conversation.
