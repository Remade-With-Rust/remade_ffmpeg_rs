# Benchmarks

Reproducible numbers, reported honestly — including when they aren't flattering.
The README's headline table states *targets*; this page is the *measurements*.

## How to reproduce

Single machine, single-thread, wall-clock:

```sh
# ours
cargo bench -p rff-codec-vp9

# ffmpeg's native VP9 decoder, same clip, same frame count (60 × 50 = 3000)
ffmpeg -threads 1 -benchmark -stream_loop 49 \
       -i crates/rff-codec-vp9/benches/data/vp9_720p.ivf -f null -
```

Clip: 1280×720 4:2:0 VP9, 60 frames (libvpx-vp9 `-crf 32`), committed at
`crates/rff-codec-vp9/benches/data/vp9_720p.ivf`. Machine: Intel Core
i7-14650HX. Throughput = frames × pixels ÷ time; absolute numbers are
machine-specific — the **ratio** is the point.

## VP9 decode

| Decoder | fps | Mpixels/s | vs ffmpeg (1T) |
|---------|----:|----------:|---------------:|
| **remade_ffmpeg_rs** — default release | 342 | 315 | **0.16×** |
| **remade_ffmpeg_rs** — `-C target-cpu=native` | 445 | 410 | 0.21× |
| ffmpeg native vp9, 1 thread *(reference)* | 2132 | 1965 | 1.0× |
| ffmpeg native vp9, multi-thread | 6186 | 5701 | — |

**The honest read:** our VP9 decoder is **bit-exact** (315/315 official libvpx
conformance vectors) and **memory-safe**, but **~5–6× slower** than ffmpeg's
decades-tuned native decoder, single-thread. That's a respectable *starting*
point for a young pure-Rust decoder — not parity, and we don't claim it.

**Where the time goes (profiled, this clip):**

| Phase | Share | Already SIMD? |
|-------|------:|---------------|
| Inter prediction (sub-pixel motion comp) | **~53%** | yes (AVX2) |
| Loop filter (deblocking) | **~41%** | yes (AVX2) |
| Inverse transform | ~2% | no (scalar) — *0.2 found AVX2 kernels here, missing `#[target_feature]`* |
| Intra prediction | ~2% | no (scalar) |
| Entropy / token decode | ~2% | no (scalar) |

The surprising, measured result: **motion compensation and the loop filter are
~94% of decode** — and both already use hand-written AVX2. The scalar paths
(transform / intra / entropy) are a rounding error.

### Optimization attempts — and what they revealed

Four bit-exact attempts (each gated by the conformance suite), and what each
measured:

| Attempt | Result | Kept? |
|---------|--------|-------|
| Tile-column threading (clone, then no-clone fork) | **~1.7–3× *slower*** — per-worker buffer + merge is ~2× the memory traffic | no |
| Compound (averaged) inter SIMD | **~1.8%** (closed a 100%-scalar gap) | yes |
| `madd_epi16` core convolution | **~0%** (best-of-N tied with `mullo`) | no |
| `target-cpu=native` / `-v2` / `-v3` build flags | **~0%** (interleaved best-of-N tied with default; `native` if anything slightly *slower*) | no |

The pattern is the lesson: **VP9 decode here is memory-bandwidth-bound, not
compute-bound.** Inter prediction is dominated by *copying reference pixels*
(integer-MV blocks) and the loop filter by *moving pixels* — so SIMD-ing the
*arithmetic* (madd, compound) barely moves the needle, telling the compiler to
use newer instructions (`target-cpu`) does nothing, and adding threads just adds
memory traffic. The ~5–6× gap to FFmpeg is mostly structural (memory
layout/prefetch + decades of tuning), not a missing multiply trick.

> **Correction.** An earlier draft of this doc claimed `target-cpu=native` buys
> "a free ~30%." That was wrong — an artifact of a single cold-build-vs-warm-build
> comparison. Careful *interleaved* best-of-N puts native within noise of the
> default (often slower). A compute-codegen flag can't speed up a memory-bound
> workload; the phantom win was thermal drift. Lesson recorded in Caveats.

**Conclusion (0.1, superseded — see below):** the decoder is at its practical
single-thread ceiling for a safe pure-Rust implementation. There is no free
build-flag or compute-SIMD lever left; the only real levers are algorithmic
memory-traffic reduction (hard) — or accepting the gap, since *bit-exact +
memory-safe* is the honest story.

### 0.2 — the ceiling was not the ceiling

> **Correction.** The conclusion above was wrong. A later campaign
> (`rusty_vp9` 0.2) measured on **instruction counts** (callgrind, deterministic)
> instead of the wall clock. It found **17.6–34.4% of decode instructions**
> removable, with the decoded frames unchanged. Most of it was overhead around
> kernels the table above lists as already SIMD or as negligible:
>
> - Motion compensation called a row kernel once per row, 26 calls per block. It now filters the whole block per call, 16 samples a step.
> - Frame-edge tiles were gathered one clamped sample at a time.
> - Four inverse-transform kernels had no `#[target_feature]`, so every intrinsic inside them was an out-of-line call.
>
> The wall clock ran into the same thermal noise the 0.1 attempts did, but the
> instruction count gave a stable verdict on each change.

Wall clock, 0.1 sources vs 0.2, single thread, pinned, ABBA-interleaved, minima
(i7-14650HX, WSL2, both built with rusty_alloc and thin LTO):

| workload | 0.1 | 0.2 | speed-up | pairs won |
|---|---:|---:|---:|---|
| decode park_joy 1080p (libvpx stream), ×3 | 1,186 ms | 1,064 ms | **1.11×** | 16/16 |
| decode this page's 720p clip, ×4 | 962 ms | 885 ms | **1.09×** | 16/16 |
| decode mobile CIF, high-rate, ×8 | 722 ms | 588 ms | **1.23×** | 16/16 |
| encode foreman CIF, crf 32, speed 3 | 708 ms | 417 ms | **1.70×** | 12/12 |
| encode akiyo CIF, crf 32, speed 3 | 351 ms | 174 ms | **2.02×** | 12/12 |
| encode mobile CIF, crf 32, speed 0 | 1,292 ms | 727 ms | **1.78×** | 8/8 |
| encode bus CIF, crf 32, speed 5 | 650 ms | 438 ms | **1.48×** | 12/12 |

Decode wall clock improves less than its instruction count. The 1080p frames are
memory-bound, and the benchmark binary hashes every output byte to prove the
output is unchanged, which adds the same fixed cost to both arms. The
FFmpeg comparison table above is from 0.1 and has **not** been re-measured
against 0.2.

## Vorbis

Measured December 2026 under WSL 2. The corpus is four 60-second stereo clips at
44.1 kHz: guitar, piano, vocals and applause. Everything ran on one pinned core with
the programs interleaved.

### Decode

Files made by libvorbis. Times are in milliseconds per 60-second clip. Our decoder
won 24 of 24 rounds against symphonia 0.5.5 and lewton 0.10.2 in every row, and two
runs of it agreed within 4%. FFmpeg 8.0.1 was timed as a process, less its time to copy
the stream without decoding, over 9 rounds.

| Clip | `-q` | rusty_vorbis | Times real time | vs symphonia | vs lewton | vs FFmpeg |
|---|---:|---:|---:|---:|---:|---:|
| guitar | 3 | 24.6 | 2,436× | 2.22× | 4.73× | 3.78× |
| guitar | 5 | 23.8 | 2,521× | 2.20× | 4.71× | 4.24× |
| guitar | 8 | 31.6 | 1,898× | 1.94× | 4.49× | 4.14× |
| piano | 3 | 19.3 | 3,111× | 2.41× | 5.03× | 3.73× |
| piano | 5 | 23.0 | 2,613× | 2.30× | 4.65× | 2.83× |
| piano | 8 | 22.7 | 2,644× | 2.19× | 4.78× | 2.86× |
| vocals | 3 | 15.8 | 3,800× | 2.54× | 5.13× | 3.10× |
| vocals | 5 | 17.8 | 3,362× | 2.42× | 4.95× | 3.03× |
| vocals | 8 | 19.0 | 3,158× | 2.41× | 4.89× | 3.05× |
| applause | 3 | 21.8 | 2,747× | 2.02× | 4.73× | 6.18× |
| applause | 5 | 30.3 | 1,982× | 1.80× | 4.86× | 5.22× |
| applause | 8 | 41.5 | 1,446× | 1.76× | 4.76× | 4.87× |

### Encode

The same `-q` means different things to the two encoders: ours writes 27 to 64 kbps at
`-q 3`, libvorbis 88 to 155. So the comparison holds quality, not `-q`. libvorbis ran at
`-q 3` through FFmpeg, with FFmpeg's input and output subtracted; 15 rounds, and ours was
faster in all 15 of each row.

| Clip | Our `-q` | Ours, ms | libvorbis, ms | Speed | kbps, ours / libvorbis | ODG, ours / libvorbis |
|---|---:|---:|---:|---:|---:|---:|
| guitar | 10 | 473 | 963 | 2.06× | 202 / 117 | −0.16 / −0.24 |
| piano | 10 | 357 | 790 | 2.21× | 159 / 96 | −0.18 / −0.22 |
| vocals | 8 | 419 | 906 | 2.19× | 113 / 88 | −0.29 / −0.30 |
| applause | 10 | 635 | 1,163 | 1.82× | 297 / 155 | −0.96 / −0.20 (not matched) |

ODG is PEAQ's score, from 0 (no audible difference) down to −4, averaged over both
channels of a 10-second excerpt.

**libvorbis gives better quality per bit.** At about the same bitrate:

| Clip | Ours | libvorbis |
|---|---|---|
| guitar | −0.86 at 107 kbps | −0.38 at 99 kbps |
| piano | −0.77 at 111 kbps | −0.04 at 114 kbps |
| vocals | −0.91 at 81 kbps | −0.30 at 87 kbps |
| applause | −2.06 at 146 kbps | −0.20 at 153 kbps |

On several cores our encoder works on many blocks at once, which libvorbis does not do
for one stream. An earlier run measured 5.2× at about 140 kbps on 24 cores; it has not
been repeated since the encoder became faster.

The PEAQ tools are in `tools/quality/` (`setup_peaq.py`, `peaq_align.py`).

## Caveats

- One machine, one synthetic clip, single-thread, wall-clock medians.
- Compared against ffmpeg's **native** VP9 decoder (faster than libvpx) — the
  decoder users actually run.
- **Cross-build comparisons need *interleaved* best-of-N.** Separate process
  invocations drift ±5–10% with thermal/scheduling state; a single
  before-vs-after run will manufacture phantom "wins" (we cited a phantom +30%
  from `target-cpu=native` before measuring properly). Alternate the two builds
  round-by-round and take the min — only a gap that survives that is real.
- Re-captured per release and as the decoder is optimized.

## Not yet benchmarked

MP3 / AAC / AVIF decode, and the remaining encode paths — same methodology, added as
they are tuned. (VP9 decode and Vorbis are measured above.)
