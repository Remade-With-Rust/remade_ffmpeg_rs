# rusty_mp3

[![crates.io](https://img.shields.io/crates/v/rusty_mp3.svg)](https://crates.io/crates/rusty_mp3)
[![docs.rs](https://img.shields.io/docsrs/rusty_mp3)](https://docs.rs/rusty_mp3)
[![Hardening](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/actions/workflows/mp3-hardening.yml/badge.svg)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/actions/workflows/mp3-hardening.yml)
[![MSRV 1.85](https://img.shields.io/badge/MSRV-1.85-informational)](#compatibility)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

A complete MP3 (MPEG-1, MPEG-2 and MPEG-2.5 Audio Layer III) **decoder and
encoder** in pure Rust, which also decodes MP1 and MP2 (MPEG-1/2 Audio Layers I
and II). No C, no FFI, and no runtime dependencies.

- **Conformant.** The decoder passes all 16 ISO 11172-4 / 13818-4 Layer III
  conformance vectors and matches FFmpeg bit for bit on a 678-stream corpus.
  The Layer I and II decoder matches the ISO 11172-4 Layer I/II vectors to
  within 1 LSB.
- **Complete.** Encoding covers CBR (8–320 kbps) and VBR, mono, joint stereo,
  stereo and dual channel (chosen per encoder with
  `Mp3Encoder::with_stereo_mode`), a psychoacoustic model, transient block
  switching, per-band noise shaping, the bit reservoir, and gapless LAME-style
  Info/Xing tags.
- **Good.** From 96 to 192 kbps stereo, the encoder is on average within 0.05 ODG of
  LAME by PEAQ, and its VBR scores higher ([results](#conformance-and-quality)).
- **Fast.** On one x86-64 core, decoding runs at about 1,100× real time and
  encoding at about 150× real time. Decoding is 1.7–2.0× faster than FFmpeg's
  native decoder, and encoding about 2× faster than LAME.
- **Safe.** The only `unsafe` code is explicit SIMD, each kernel paired with a
  safe scalar reference that produces identical output, and the output buffers
  those kernels fill. The crate is fuzzed,
  and its tests pass under Miri and the Address, Thread and Memory sanitizers.
- **Portable.** It builds for every Rust target, using AVX on x86-64 and NEON on
  AArch64, and gives the same output on all of them: it brings its own maths
  functions instead of calling the platform's.

MP3's patents expired in 2017, so the format is royalty-free worldwide.

## Installation

```toml
[dependencies]
rusty_mp3 = "1"
```

## Decoding

```rust
use rusty_mp3::{Error, Mp3Decoder};

fn main() -> Result<(), Error> {
    let bytes = std::fs::read("input.mp3").expect("read input");

    let mut decoder = Mp3Decoder::new();
    decoder.push(&bytes); // any chunking: the decoder finds frame boundaries itself
    decoder.flush();      // end of input

    let mut pcm = Vec::new(); // interleaved f32 samples in [-1, 1]
    loop {
        match decoder.next_frame() {
            Ok(frame) => pcm.extend_from_slice(&frame.samples),
            Err(Error::Again | Error::Eof) => break, // need more input / fully drained
            Err(e) => return Err(e),
        }
    }
    println!("decoded {} samples", pcm.len());
    Ok(())
}
```

`Mp3Decoder` is a streaming decoder. Push bytes as they arrive and pull frames
as they become available. Each frame reports its sample rate and channel count.
For a complete in-memory file, `decode_pipelined` runs the entropy and transform
stages on two threads. Its output is identical to the streaming decoder's.

## Encoding

```rust
use rusty_mp3::{Error, Mp3Encoder, Mp3EncoderConfig};

fn main() -> Result<(), Error> {
    let rate = 44_100;
    let pcm: Vec<f32> = (0..2 * rate)
        .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin())
        .collect();

    let mut encoder = Mp3Encoder::new(Mp3EncoderConfig {
        bitrate_kbps: 192, // CBR; snapped to the nearest legal Layer III bitrate
        vbr_quality: None, // or Some(rusty_mp3::vbr_quality_index(2.0)) for VBR
    });
    encoder.push_pcm_f32(&pcm, 1, rate)?; // mono, 44.1 kHz
    encoder.finish();                      // flush the tail and complete the Info tag

    let mut mp3 = Vec::new();
    while let Ok(packet) = encoder.next_packet() {
        mp3.extend_from_slice(&packet);
    }
    std::fs::write("out.mp3", mp3).expect("write output");
    Ok(())
}
```

PCM can be pushed as `f32` or `i16` slices, or directly as little-endian bytes
with `push_pcm_f32le` / `push_pcm_s16le`, the layout of a WAV `data` chunk.
The encoder converts its input in one pass and buffers at most a few frames,
however much audio each call delivers.

To write packets while encoding, drain `next_packet` after each push. The first
packet is then a placeholder: once `finish` has run, write `lame_tag_frame()` over it,
so that players can trim the encoder's delay and padding.

To encode a complete buffer on several threads, call
`encoder.encode_f32_parallel(&pcm, channels, rate, threads)` in place of the push,
finish and drain steps. The output is byte-identical to the streaming encoder's.
CBR at 32 to 48 kHz and up to 256 kbps runs in parallel; everything else runs on
the calling thread.

## API overview

| Type / function | Purpose |
|---|---|
| `Mp3Decoder` | Streaming decoder: `push`, `next_frame`, `flush` |
| `decode_pipelined` | Two-thread decode of a complete byte slice |
| `Mp3Encoder::encode_f32_parallel` | Multi-threaded encode of a complete buffer, with identical output |
| `Mp3Encoder`, `Mp3EncoderConfig` | Streaming encoder: `push_pcm_*`, `next_packet`, `finish` |
| `vbr_quality_index` | Maps an FFmpeg/LAME-style `-q:a` value (0 = best, 9 = smallest) to a VBR target |
| `Error` | Typed errors; `Again` and `Eof` follow FFmpeg's drain protocol |
| `header`, `decode`, `encode` | Frame-level building blocks: header parsing, per-frame decode and encode |

## Conformance and quality

**Decoder.** All 16 Layer III vectors from ISO/IEC 11172-4 and 13818-4 pass,
including mixed blocks and both forms of intensity stereo. On a 678-stream
corpus (streams from three encoders across nine sample rates, mono and stereo,
CBR and VBR) the output matches FFmpeg bit for bit. There is one deliberate
divergence: for MPEG-2 intensity stereo at positions FFmpeg does not
implement, rusty_mp3 follows the standard and the ISO reference output.

**Encoder.** PEAQ scores (ODG: 0 is no audible difference, −4 very annoying), the
mean over 14 stereo clips of 10 seconds: music, speech, applause and a live
recording, at 44.1 kHz. LAME is FFmpeg's `libmp3lame` at its defaults.

| CBR | rusty_mp3 1.6.0 | LAME | rusty_mp3 1.4.0 |
|---|--:|--:|--:|
| 64 kbps | −2.59 | −2.52 | −3.18 |
| 96 kbps | −1.06 | −1.08 | −2.03 |
| 128 kbps | −0.41 | −0.44 | −1.40 |
| 160 kbps | −0.17 | −0.16 | −1.29 |
| 192 kbps | −0.06 | −0.01 | −0.99 |

| VBR | rusty_mp3 1.6.0 | LAME |
|---|--:|--:|
| `-q 0` | +0.02 at 251 kbps | −0.04 at 238 kbps |
| `-q 2` | −0.06 at 191 kbps | −0.09 at 189 kbps |
| `-q 4` | −0.18 at 161 kbps | −0.40 at 158 kbps |
| `-q 6` | −0.67 at 112 kbps | −1.22 at 117 kbps |

A mean hides the spread: at 128 kbps rusty_mp3 scores higher on 8 of the 14 clips
and LAME on 6. LAME stays ahead at 48 and 64 kbps, and with MPEG-2 sample rates
(22.05 kHz at 64 and 96 kbps, by 0.12 and 0.25). Ten of the clips were used to
tune the encoder; on the other four the two are within 0.07 from 128 kbps up, and
LAME is 0.15 ahead at 96. The method is in the
[development history](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/docs/history.md).

## Performance

Measured on Linux (WSL2) on one core of an Intel Core i7-14650HX, against
FFmpeg 8.0.1. All arms are pinned to the same core, run in rotating order for
20 rounds, and report the time of their own codec work; the table gives
medians. The input is real 44.1 kHz stereo music, looped.

**Decode** (a 60-minute LAME 192 kbps CBR stream, output as interleaved f32):

| Decoder | Median | Speed |
|---|--:|--:|
| rusty_mp3 1.2.4 | 3.17 s | ~1,140× real time |
| rusty_mp3 1.2.3 | 3.62 s | ~1,000× real time |
| FFmpeg `mp3float`, `-threads 1`, `-c:a pcm_f32le` | 7.21 s | ~500× real time |

1.2.4 is 1.12× faster than 1.2.3 (faster in 17 of 20 rounds). It is 2.0×
faster than FFmpeg by best run, or 1.7× after subtracting the 0.6 s FFmpeg
spends only demuxing the file (measured with `-c:a copy`).

**Encode** (a 10-minute track at 192 kbps CBR):

| Encoder | Median | Speed |
|---|--:|--:|
| rusty_mp3 1.2.4 | 3.95 s | ~155× real time |
| rusty_mp3 1.2.2 | 5.66 s | ~108× real time |
| LAME (FFmpeg `libmp3lame`, default settings) | 7.69 s | ~80× real time |

The encoder in 1.2.3 and later is 1.43× faster than 1.2.2 (19 of 20 rounds),
with byte-identical output. It is about 2× faster than LAME (20 of 20 rounds),
though LAME still scores higher on PEAQ: by up to 0.1 ODG at 160 kbps and
above, and by more at lower bitrates (see the table above).

**1.3.0** is faster again, with byte-identical output: 1.37× at encoding (19 of
20 rounds) and 1.13× at decoding (15 of 20) against 1.2.5, by the same method
and on the same kind of input. The machine was shared during that run, so the
tables above keep their earlier timings and only the round-by-round ratios are
given here. Instruction counts, which do not depend on load, fall 18–27% for
the encoder and 14–16% for the decoder.

**Encoding on several threads** (1.4.0, `encode_f32_parallel`, stereo music at
128 kbps CBR, output identical to one thread), as a speedup over one thread:

| Length | 2 threads | 4 threads | 8 threads | 16 threads |
|---|--:|--:|--:|--:|
| 10 s | 1.42× | 2.20× | 2.25× | 1.89× |
| 30 s | 1.53× | 2.54× | 3.23× | 3.73× |
| 3 min | 1.71× | 2.67× | 4.03× | 5.95× |
| 10 min | 1.78× | 2.95× | 4.36× | 6.39× |

These are from Windows on the same processor (8 performance and 8 efficiency
cores): medians of 11 rounds, the lower of two runs, with about 17% of the
machine in use by other programs.

**1.5.0** encodes as fast as 1.4.0 (a median of 1.00× over 21 paired runs) with the
new masking model and noise shaping.

A two-stage threaded decoder, `decode_pipelined`, is also available for
spreading one stream over two cores.

## Platform support

| Target | Kernels | Status |
|---|---|---|
| x86-64 | AVX (runtime-detected), portable fallback | Primary; all measurements above |
| AArch64 | NEON | Bit-identical to the portable path (verified under emulation) |
| WebAssembly (`wasm32-unknown-unknown`, `wasm32-wasip1`) | Portable | Bit-identical to native, with no host imports |
| Any other Rust target | Portable | Supported |

A release build never reads the environment. For A/B testing, the `env-tuning`
cargo feature (off by default) adds switches:
- `MP3_ISA=scalar` forces the portable kernels.
- `MP3_CENSUS=1` prints, when a decoder is dropped, how much of the decode each
  kernel arm took.
- `MP3_RESERVOIR`, `MP3_RESV_GAIN`, `MP3_RESV_LOOKAHEAD`, `MP3_SHORT_SHAPE`,
  `RFF_MP3_XRPOW`, `MP3_THR_CAP` and `MP3_SMR_DB` change how the encoder uses the bit
  reservoir, shapes short blocks, raises lines to the 3/4 power and sets masking
  thresholds.

## Damaged input

A frame that cannot be what an encoder wrote is dropped, not decoded:

- Layer I/II: an allocation that asks for more bits than the frame holds (the
  check minimp3 makes), or the forbidden Layer I allocation 15.
- Layer III: side information with more than 288 `big_values` pairs, the
  reserved block type, or granules longer than the main data the frame can
  reach (the checks minimp3 and FFmpeg make). A granule whose main data lies
  before what the decoder holds (a stream cut ahead of it) is silent, as in
  FFmpeg.
- Any layer: a frame with a sample beyond `MAX_OUTPUT_AMPLITUDE` (8.0, +18 dB
  over full scale, the bound the encoder puts on its input). This is the
  backstop for damage that is still valid syntax, and it is not a clamp: like
  FFmpeg's float decoder, rusty_mp3 does not limit real audio to `[-1, 1]`.
  Real streams do exceed full scale: an ISO 11172-4 conformance vector
  (`l3-si_huff`) peaks at 7.85, and encodes of hard-clipped masters at 2.5
  (LAME, 96 kbps) to 5.4 (shine), in FFmpeg's float decoder as in this one.

The frame-level decoders report such a frame as `Error::InvalidData`
(`Mp3Decode::decode_frame`, `Layer12Decode::try_decode_frame`), and `Mp3Decoder`
skips it. `Layer12Decode::decode_frame` gives silence for it once a frame of
the stream has decoded, and nothing before. Intact streams decode bit for bit
as before.

`Mp3Decoder` frames raw bytes by the rule `rff-format-mp3` applies (minimp3's):
a header is not a frame until its stream vouches for it. A frame that starts
where the one before it ended is taken when the header after it continues the
stream (Layer III; a Layer I/II frame there is taken on sight, and refused for
what it decodes to). Anywhere else (the first frame, after damage or junk) up
to ten headers of its stream must follow it, each where the frame before ends,
unless the data, a tag or zero padding ends first after at least one. A leading
ID3v2 tag is skipped by its size. Layer III frames that are nothing but silence
for missing main data are held until the stream gives real audio, and dropped
if it never does. So bytes that only look like MPEG audio (pictures, movies)
give nothing, instead of noise or a silent "decode".

## Security

The decoder treats every input byte as hostile, and a panic on malformed input
is treated as a bug.

- [Threat model](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/docs/threat-model.md):
  assets, adversaries, entry points, and a STRIDE analysis.
- [`UNSAFE.md`](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/UNSAFE.md):
  every `unsafe` block and the bounds argument for each.
- [Hardening audit](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/docs/plans/use-protection-please.md):
  gate-by-gate status, summarized at the end of this page.
- Continuous fuzzing of the decoder, the frame-level decoder and the encoder.
  The supply chain is checked with `cargo audit`, `cargo deny` and `cargo vet`;
  the crate has no runtime dependencies.
- Report vulnerabilities privately; see
  [`SECURITY.md`](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/SECURITY.md).

## Compatibility

- **Minimum supported Rust version: 1.85** for the library. The test suite and
  examples need Rust 1.88 or later, because of a development dependency.
- **Semantic versioning.** The 1.x public API is stable. Decoder output is
  bit-exact and stable across releases. Encoder output may change in minor
  releases when encoding quality improves; such changes are noted in the
  [changelog](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/CHANGELOG.md).

**Layers I and II.** `Mp3Decoder` decodes MP1 and MP2 streams too, frame by
frame as each header says: MPEG-1 and the MPEG-2 low sampling rates (16, 22.05
and 24 kHz), mono, stereo, dual channel and joint (intensity) stereo,
CRC-protected frames (the CRC is skipped, not checked) and free format. The
requantization follows FFmpeg's float decoder, and the polyphase synthesis is
the Layer III decoder's. The 15 ISO 11172-4 Layer I/II vectors, an MPEG-2
24 kHz stream and a free-format stream all decode within 1 LSB of their
reference output (`tests/layer12.rs`). A Layer I/II frame found anywhere but straight after the
previous frame is only decoded once the next two headers of its stream
confirm it, so garbage and false syncs do not become frames.

**Not supported:** free-format Layer III streams (the decoder rejects them) and
Layer I/II encoding. The encoder does not produce intensity stereo or mixed
blocks. It uses the bit reservoir for MPEG-1 CBR up to 256 kbps, and a fixed
per-frame budget elsewhere.

## Part of Remade With Rust

This crate is the MP3 engine of
**[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)**, a
ground-up, permissively licensed Rust rebuild of FFmpeg: a drop-in
`ffmpeg`/`ffprobe` CLI on pure-Rust codecs, with no copyleft. Related crates
include [`rusty_h264`](https://crates.io/crates/rusty_h264),
[`rusty_h265`](https://crates.io/crates/rusty_h265),
[`rusty_vp9`](https://crates.io/crates/rusty_vp9),
[`rusty_aac`](https://crates.io/crates/rusty_aac),
[`rusty_flac`](https://crates.io/crates/rusty_flac) and
[`rusty-opus`](https://crates.io/crates/rusty-opus). See also
**[FFAI](https://github.com/Remade-With-Rust/FFAI)**, media for an AI-first world.

## About Mata Network

<!-- ORG BOILERPLATE — keep identical across repos -->

[Mata Network](https://www.mata.network) builds sovereign, self-hostable
infrastructure. **Remade With Rust** is our open-source home for the
permissively-licensed building blocks that work depends on.

<!-- /ORG BOILERPLATE -->

## License

Apache-2.0. See the workspace
[LICENSE](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE).
The maths functions in `src/dmath` come from the Rust project's `libm` crate, under the
MIT licence in
[`LICENSE-libm.txt`](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/LICENSE-libm.txt).

---

<!-- HARDENING-TABLE:BEGIN generated by use-protection-please — edit docs/plans/use-protection-please.md, not this block -->
## Hardening status

**Tier** critical-path · **Audited** 2026-10-04 (deep) · **v1.0.0 gates** 14/15 · [Full checklist](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_mp3/docs/plans/use-protection-please.md)

`██████████████████░░` **91%** &nbsp;·&nbsp; 31 Completed · 0 Scheduled · 3 Incomplete · 21 N/A

| Phase | ✅ Completed | 🗓 Scheduled | ⬜ Incomplete | · N/A |
|---|--:|--:|--:|--:|
| 0 — Threat modeling | 2 | 0 | 0 | 0 |
| 1 — Toolchain | 3 | 0 | 1 | 0 |
| 2 — Supply chain | 8 | 0 | 0 | 0 |
| 3 — Code level | 6 | 0 | 0 | 1 |
| 4 — Static analysis | 1 | 0 | 0 | 0 |
| 5 — Dynamic analysis | 3 | 0 | 0 | 0 |
| 6 — Fuzzing and properties | 4 | 0 | 0 | 0 |
| 7 — Formal verification | 0 | 0 | 1 | 0 |
| 8 — Build and binary | 0 | 0 | 0 | 2 |
| 9 — Runtime privilege | 0 | 0 | 0 | 1 |
| 10 — Cryptography | 0 | 0 | 0 | 3 |
| 11 — CI/CD, release, and operations | 4 | 0 | 1 | 0 |
| 12 — Compliance controls | 0 | 0 | 0 | 14 |
| **Total** | **31** | **0** | **3** | **21** |

**Architect** — Tim Almond
<!-- HARDENING-TABLE:END -->
