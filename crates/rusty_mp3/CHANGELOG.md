# Changelog — rusty_mp3

All notable changes to this crate. Security-relevant changes are listed first in
each release, under **Security**. The project follows
[Semantic Versioning](https://semver.org/): from 1.0.0 the public API is stable;
decoder output is bit-exact and stable; encoder output may change in minor
releases when quality improves. Engineering notes for releases before 1.0.0
are in [`docs/history.md`](docs/history.md).

## [Unreleased]

## [1.7.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.7.1...rusty_mp3-v1.7.2) - 2026-12-24

### Other

- Merge the last two commits of #370: a test for the silent-subband check
- *(rusty_mp3)* silent subband test sees one nonzero line in every lane
- *(rusty_mp3)* stereo synthesis Safety doc directly above its fn
- *(rusty_mp3)* end the stereo store blocks with a semicolon
- *(rusty_mp3)* test a subband for silence with simd128 compares on wasm
- *(rusty_mp3)* fused stereo synthesis on NEON
- *(rusty_mp3)* refill the pair bit cache only when a lookup needs it
- *(rusty_mp3)* fused stereo synthesis on wasm simd128
- *(rusty_mp3)* rustfmt the simd128 matrixing kernels
- *(rusty_mp3)* matrix the last two synthesis passes one at a time
- *(rusty_mp3)* whole long subband in simd128 registers on wasm
- *(rusty_mp3)* keep the wasm matrixing accumulators in registers
- *(rusty_mp3)* one pass fewer per granule, and escape tables looked up
- *(rusty_mp3)* changelog and unsafe audit for the encoder speed work
- *(rusty_mp3)* table selection and the split search compiled for AVX2
- *(rusty_mp3)* satisfy clippy in the attack detector's oracle test
- Merge remote-tracking branch 'origin/main' into integrate/mp3-360-365
- *(rusty_mp3)* cheaper region split search and attack detector, same output
- *(rusty_mp3)* expected hashes with #362, #363 and #364 together
- *(rusty_mp3)* run the huffman fuzz target; changelog and hardening notes for #360-#365
- Merge PR #364 into integrate/mp3-360-365
- Merge PR #363 into integrate/mp3-360-365
- Merge PR #362 into integrate/mp3-360-365
- Merge PR #365 into integrate/mp3-360-365
- Merge PR #361 into integrate/mp3-360-365
- *(rusty_mp3)* pin that a shaping try is reused only on a full repeat
- *(rusty_mp3)* code a shaping try once when it repeats the one before

### Quality

Encoder output changes. All three are from ishubham21, as are the parallel VBR, the
reused tries and the faster decoding below.

- **Cheapest split of the big-values region** (#362). Long granules priced one
  fixed split into thirds; the encoder now takes the cheapest of all 128 the
  side info can signal, passing over those that cannot win.
- **Block switching that looks ahead** (#363). Attacks are judged on the samples a
  granule's short windows really hold, against the energy before them, and the
  granule before an attack becomes a start window in time. Less pre-echo.
- **Granule 1 reuses granule 0's scalefactors** (#364) wherever a group of bands
  repeats them (`scfsi`).

### Performance

- **`encode_f32_parallel` runs VBR, CBR above 256 kbps and the MPEG-2/2.5
  rates on several threads.** Their frames are coded from the analysis state
  alone, so pieces meet as CBR pieces do; the VBR frame sizes are assembled
  afterwards, in order. Five minutes of stereo at VBR `-q:a 4`, 8 threads on an
  M4 Pro: 0.67 s to 0.12 s wall time. Output is byte-identical to one thread.
- **Shaping codes a try once when it repeats the one before.** About a fifth of
  the distance search's tries at 128 kbps stereo come to the same global gain
  and scalefactors as the try before; they reuse its bits instead of
  quantizing and costing the granule again. Byte-identical.
- **Decoding skips the transform on silent subbands** (#365). A long block's
  36-point IMDCT has a known answer when all its input lines are zero, so it is
  written instead of computed. The scalar transforms, used on WebAssembly
  without `simd128`, also keep their sums independent of each other.
  Byte-identical on every target.
- **Stereo decoding on ARM and WebAssembly `simd128` synthesises both channels
  together** (#370, from ishubham21), and long blocks have a `simd128` transform of
  their own. On every target the Huffman reader refills its bits only when it runs
  low. Byte-identical.
- **Choosing Huffman tables uses AVX2 where the CPU has it**, for every try of the
  rate search and for the split search above. The search also keeps the granule
  it has when its last plan is the one that granule was coded with. Output is
  the same with and without AVX2.
- **One pass less over every granule.** The split search prices the last coding of
  a granule as well, and at VBR, where the distance is given, there is no trial
  coding before it. Tables with escapes are looked up by the size of the peak,
  codewords are written with their escapes and signs as one field, and the attack
  detector sums each block once for the granules that share it.
  Two rare cases come out differently from pricing the long way: a VBR granule
  whose trial would have passed 4,095 bits keeps its quality target, and an attack
  within rounding of the detector's threshold may be judged the other way.

### Testing

- A `huffman` fuzz target for the entropy stage (#365), run by CI with the others.

## [1.7.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.7.0...rusty_mp3-v1.7.1) - 2026-12-22

### Performance

- **Faster on ARM and in the browser, the same bytes everywhere** (#352, from
  ishubham21). New NEON kernels for the encoder's noise-measure error sum and for
  decoder synthesis, which now matrixes four passes at a time. New wasm `simd128`
  kernels for decoder synthesis and the 36-point IMDCT, and for the encoder's
  filterbank, line quantizer and error sum. One thread, CPU time: decoding is 17%
  faster on aarch64 and 44% faster on wasm32 with `simd128`; encoding is 3% faster
  on aarch64 and 17% faster on wasm32 with `simd128`. Every kernel keeps the
  scalar code's lane order with a separate multiply and add, so output is
  byte-identical to 1.7.0 on every target.

### Changed

- `decode::isa::simd_available()` returns `true` on wasm32 builds with `simd128`
  enabled (the wasm kernels are chosen at compile time; there is no runtime
  detection on wasm).
- The encoder's stage clock is behind the `profile` feature, as the decoder's
  already was. Without it, `encode::prof::time` runs the stage untimed and the
  stage counters (`FILTERBANK`, `PSY`, `MDCT`, `QUANT`, `HUFF`) stay at zero;
  `prof::dump` says so. `encprof` needs `--features profile` for its stage times.

## [1.7.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.6.0...rusty_mp3-v1.7.0) - 2026-12-21

### Changed

- **VBR sizes each frame by its content** (#344, from ishubham21). 1.6.0's VBR gave
  nearly every frame the same bitrate, so `-q` bought about the same file size for
  every kind of material. Each long granule is now shaped at a fixed distance
  between its noise and its masking threshold, set by the quality level, and the
  frame takes the smallest bitrate that holds it, using the bit reservoir. On our
  set at `-q 4`, speech now gets 64 kbps (1.6.0: 160), piano 134 (161), rock 209.
  Sizes at each level are close to LAME's `-V` at the same number. VBR output bytes
  change at 44.1 and 48 kHz; CBR is unchanged.
- 32 kHz and the MPEG-2/2.5 rates keep 1.6.0's VBR, byte for byte.

### Known issue

- Speech at low rates: compared with LAME at the same bitrate, our 44.1 kHz stereo
  speech clip scores +0.06 at 108 kbps and +0.04 at 78, but −0.15 at 64 and −0.69
  at 46 (PEAQ ODG), so `-q 4` to `-q 6` on speech sound worse than LAME's. The
  weakness was already in 1.6.0 at higher rates; work on it is in #349.

## [1.6.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.5.0...rusty_mp3-v1.6.0) - 2026-12-20

### Added

- **The same bytes on every platform.** Encoding and decoding no longer use the
  platform's maths library, so a given input gives the same MP3, and a given MP3 the
  same samples, on every target. The functions are copied into the crate from the Rust
  project's `libm`, and it still has no runtime dependencies. Encoder output differs
  from 1.5.0's in the last bits; its PEAQ scores do not change.
  Contributed by @ishubham21
  ([#343](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/343)).

### Changed

- **CBR encoding streams.** With the bit reservoir (MPEG-1 up to 256 kbps) every frame
  was held until `finish`, so memory grew with the input. `next_packet` now returns each
  frame as soon as its bytes are final, as VBR already did. Contributed by @ishubham21.
  - If you write packets out before calling `finish`, replace the first one with
    `lame_tag_frame()` afterwards. It is a placeholder until then, and without the
    final one players cannot trim the encoder's delay and padding.

### Fixed

- The encoder no longer reads `MP3_RESERVOIR`, `MP3_RESV_GAIN`, `MP3_RESV_LOOKAHEAD`,
  `MP3_SHORT_SHAPE`, `RFF_MP3_XRPOW`, `MP3_THR_CAP` or `MP3_SMR_DB` from the environment
  unless it is built with the `env-tuning` feature. Contributed by @ishubham21.

## [1.5.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.4.0...rusty_mp3-v1.5.0) - 2026-12-19

### Changed

- **Encoded files sound better at the same size.** On stereo music the encoder is now
  level with LAME by PEAQ from 96 kbps up (1.4.0 was about 1 ODG behind), and ahead
  of it in VBR. Its output changes for every setting; the speed does not.
  - A new masking model, aligned with the transform it serves.
  - Every band gets the same distance between its noise and what it hides.
  - Mid and side are judged by both speakers, and used unless they need clearly more
    bits than left and right.
  - Nothing is coded above a cutoff that follows the bitrate (17 kHz at 128 kbps).

  Thanks to @ishubham21, who showed how large the gap was and found the misaligned
  analysis ([#339](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/339)).

### Removed

- The encoder no longer reads `MP3_STEREO`, `MP3_SHAPE`, `MP3_PICK` and `MP3_PSY_DOMAIN`
  from the environment. `Mp3Encoder::with_stereo_mode` sets the stereo mode.

## [1.4.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.3.1...rusty_mp3-v1.4.0) - 2026-12-18

### Added

- `Mp3Encoder::encode_f32_parallel` encodes a whole buffer on several threads, with
  exactly the bytes of the one-thread encoder. 10 minutes of stereo music at 128 kbps
  take about a sixth of the time on 16 threads. CBR up to 256 kbps at 32, 44.1 and
  48 kHz runs in parallel; everything else runs on the calling thread. Contributed by
  @ishubham21 ([#336](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/336)).

## [1.3.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.3.0...rusty_mp3-v1.3.1) - 2026-12-17

### Other

- update Cargo.toml dependencies

## [1.3.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.2.5...rusty_mp3-v1.3.0) - 2026-12-16

### Added

- The stereo mode can be chosen per encoder: joint stereo (the default, and
  unchanged), stereo, or dual channel, with `Mp3Encoder::with_stereo_mode` and
  the new `StereoMode`. Every frame and the Info tag carry the chosen mode.
  Contributed by [@sramki](https://github.com/sramki)
  ([#312](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/312), closes [#311](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/issues/311)).
  `StereoMode` is `#[non_exhaustive]`.

### Changed

- `encode::lametag::tag_frame` records the stereo mode of the header it is
  given. It used to write "joint" for any two-channel header.

### Performance

Output is byte-identical to 1.2.5, encoder and decoder. On the clock, encoding is
1.37× faster (19 of 20 rounds) and decoding 1.13× (15 of 20), medians of pinned,
alternating rounds. Instruction counts are from callgrind over real music and
speech.

- **Encoder: 18–27% fewer instructions.** All of it is in choosing Huffman
  tables, which was a quarter of a CBR encode. The search costs every codebook in
  one pass over the spectrum, a row of costs per pair of lines, where it built a
  histogram per region and walked it once per candidate table. Escape tables that
  share a codebook are costed once, and pair indices are formed eight at a time.
- **Decoder: 14–16% fewer instructions.** Synthesis writes PCM straight into
  the output buffer, which is no longer zeroed first. The reused spectrum is
  cleared only where the last granule wrote. The synthesis buffer is a ring that
  stays a ring between granules, instead of being rotated back 1,024 samples per
  channel each time. Lines coded as -1, 0 or +1 skip the power table.

## [1.2.5](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.2.4...rusty_mp3-v1.2.5) - 2026-12-05

### Other

- first hardening audit (use-protection-please), two fuzz-found decoder fixes; retire rusty_mp3 H-27 waiver ([#295](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/295))

## [1.2.4](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.2.3...rusty_mp3-v1.2.4) - 2026-12-04

### Performance

- Decoder 1.12× faster than 1.2.3 in wall time, with byte-identical output
  ([#286](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/286)):
  a 60-minute 192 kbps stream decodes in 3.17 s against 3.62 s (median of
  20 pinned rounds, faster in 17 of 20), about 1,140× real time and 1.7–2.0×
  faster than FFmpeg's native decoder. Instruction counts fall 15–19%.
  Redundant zero-fills are gone: the dequantizer clears only the lines above
  the last coded value, and the granule spectrum and IMDCT output reuse their
  buffers instead of starting from zeroed arrays. Huffman codewords longer
  than the 12-bit lookup table now use a second-level table instead of a
  bit-by-bit scan of the whole codebook.
- The README's speed section is re-measured against FFmpeg 8.0.1 and LAME.

## [1.2.3](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.2.2...rusty_mp3-v1.2.3) - 2026-12-04

### Performance

- Encoder runs 41–44% fewer instructions, with byte-identical output
  ([#283](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/283)).
  Measured with callgrind: 128 kbit/s CBR stereo −42.3%, VBR stereo −43.5%,
  64 kbit/s mono −40.6%. The gains come from per-table codeword-length
  arrays in the Huffman table search, FFT butterflies without bounds checks
  plus fused first three stages and cached bit-reversal, one reverse scan
  for the region ends, a 64-bit accumulator in the bit writer, and an
  interchanged long-block MDCT loop. These are instruction counts, not
  wall-clock time. The decoder is unchanged.

## [1.2.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.2.1...rusty_mp3-v1.2.2) - 2026-11-23

### Other

- update Cargo.toml dependencies

## [1.2.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.2.0...rusty_mp3-v1.2.1) - 2026-11-22

### Other

- update Cargo.toml dependencies

## [1.2.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.1.0...rusty_mp3-v1.2.0) - 2026-11-21

### Added

- *(rusty_mp3)* refuse frames that cannot be decoded sanely

### Fixed

- *(mp3)* frame raw bytes by the demuxer's rule; no silent decode of non-audio
- *(rusty_mp3)* read MP3_CENSUS and MP3_ISA only with the env-tuning feature

## [1.1.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.6...rusty_mp3-v1.1.0) - 2026-11-19

### Added

- *(mp3)* MPEG-1/2 Layer I and Layer II decoding in rusty_mp3 (#125 phase D)

### Fixed

- *(mp3)* route pipelined decode by the serial syncer, not by layer lock
- *(mp3)* a Layer III stream stays Layer III, so pipelined decode equals serial

## [1.0.6](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.5...rusty_mp3-v1.0.6) - 2026-11-13

### Other

- update Cargo.toml dependencies

## [1.0.5](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.4...rusty_mp3-v1.0.5) - 2026-10-24

### Other

- Merge pull request #78 from Remade-With-Rust/release-plz-2026-10-24T09-31-44Z

## [1.0.4](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.3...rusty_mp3-v1.0.4) - 2026-10-24

### Fixed

- *(ci)* stop the vet-import release loop: exclude supply-chain/ from the published mp3/aac crates

## [1.0.3](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.2...rusty_mp3-v1.0.3) - 2026-10-24

### Other

- clippy -D warnings clean for the new decode paths
- fuse long-block requantization into the Huffman decode
- do the long-block IMDCT window, mirror and overlap-add in registers
- expand the synthesis matrixing in registers, straight into the FIFO
- decprof streams its decode instead of collecting every frame
- run stereo synthesis for both channels at once, written interleaved
- requantize band scales from an exact 2^(q/4) table
- put the decode stage clock behind a `profile` feature
- decode Huffman pairs/quads through one flat table + 64-bit bit cache

## [1.0.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.1...rusty_mp3-v1.0.2) - 2026-10-22

### Other

- *(vet)* refresh mp3/aac imports for the 0.2.4 release and rusty_alloc-api 2.2.6
- Merge pull request #36 from Remade-With-Rust/ci/vet-imports

## [1.0.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_mp3-v1.0.0...rusty_mp3-v1.0.1) - 2026-10-17

### Other

- rusty_alloc-api 2.2.5; rff-cli and rff-server 0.3.0

## 1.0.0 — 2026-10-04

First stable release. The public API is now covered by Semantic Versioning, and
the crate has passed a full security-hardening audit
([`docs/plans/use-protection-please.md`](docs/plans/use-protection-please.md)).

### Security

- **Encoder: hostile PCM could panic the process.** Input far beyond full scale
  (integer-valued "f32" samples, random bit patterns) could not be quantised under
  the frame budget, and the bit-reservoir assembly `expect`-panicked (56 of 3,000
  hostile encodes). Samples are now sanitised at the push boundary (NaN → 0,
  everything else clamped to `MAX_INPUT_AMPLITUDE` = 8× full scale — identity on
  all ordinary input), and the assembly degrades instead of panicking.
- **Encoder: unbounded memory growth on sample-rate changes.** The psychoacoustic
  band-model cache leaked a ~2.4 KB model on every change of sample rate, on every
  thread. Found by the `encode` fuzz target under LeakSanitizer; now a fixed
  per-process table of nine models.
- Xing/Info header totals saturate instead of wrapping on streams over 4 GiB.

### Hardening (no output change)

- Threat model (`docs/threat-model.md`), `UNSAFE.md`, a SAFETY comment on every
  `unsafe` block; ring-buffer SIMD kernels mask their own index.
- cargo-fuzz harness (`fuzz/`): decoder, frame-level decoder, encoder, and
  pipelined-vs-serial equivalence targets, seeded.
- Supply chain: `cargo vet` 14/14 fully audited, `cargo audit` and `cargo deny`
  clean on the crate's closure (`tools/hardening/standalone_supply_chain.sh`).
- clippy pedantic + nursery clean under `-D warnings`; narrowing casts are
  lint-enforced in every module that parses untrusted bytes.
- Test suite clean under Miri (86 tests), `cargo careful`, ASan +
  LeakSanitizer, TSan and MSan; property tests for every documented invariant
  (`tests/properties.rs`); a CI gate runs on every change, plus daily fuzzing
  and advisory scans.

### Added

- `Mp3Encoder::push_pcm_s16le` / `push_pcm_f32le`: push the container's
  little-endian bytes directly.
- `MAX_INPUT_AMPLITUDE`.
- `Mp3EncoderConfig` is now `Copy`.

### Performance

- The encoder converts and deinterleaves input straight into a one-frame buffer
  (no whole-file staging): whole-input push peak memory 13.5× lower.
- Decoder front end allocation-free (6.02 → 1.02 allocations per frame); encoder
  steady state 12.03 → 4.02.

### Documentation

- README rewritten as a product overview; release engineering notes moved to
  `docs/history.md`; new `CHANGELOG.md`, `UNSAFE.md`, threat model.

## 0.9.0 and earlier

See the [crates.io version history](https://crates.io/crates/rusty_mp3/versions)
and [`docs/history.md`](docs/history.md).
