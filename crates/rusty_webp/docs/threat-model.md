# rusty_webp — threat model

**Scope**: the `rusty_webp` library crate (WebP decoder + lossless encoder), as
published to crates.io and as embedded by `rff-codec-webp` / `rff-format-webp`.
**Reviewed**: 2026-12-04, against `main` at 0.2.3. **Re-review**: after any new
entry point, any `unsafe`, any new dependency, the lossy (VP8) encoder landing,
or by 2027-03-04, whichever is first (H-02).

## What the crate is

A pure-Rust WebP codec forked from image-rs/image-webp 0.2.4: VP8 (lossy) and
VP8L (lossless) decode, the extended container (ALPH, ICCP, EXIF, XMP), animated
WebP (ANIM/ANMF) with canvas compositing, and a VP8L lossless encoder.
**`#![forbid(unsafe_code)]`; two small runtime dependencies (`byteorder-lite`,
`quick-error`, both macro/helper crates with no I/O); no networking, no threads,
no global state, no secrets.** The decoder reads from any `BufRead + Seek` the
caller hands it; the encoder writes to any `Write`.

## Assets

| Asset | Why it matters |
|---|---|
| Memory safety of the host process | The crate runs in-process. With `forbid(unsafe_code)` and only safe dependencies, a memory-safety bug would have to be in `std` or the compiler. |
| Availability of the host | A panic, hang, or unbounded allocation on a hostile file takes the caller down. This is the live threat. |
| Integrity of the output | Wrong pixels are silent corruption downstream; decode is gated bit-exact against libwebp. |

There is no confidentiality asset: the crate holds no keys, credentials or
personal data. Metadata chunks (EXIF/XMP, which may carry personal data such as
GPS) are returned to the caller verbatim and never logged or interpreted.

## Adversaries

1. **A malicious image supplier** — controls every byte of the file (an upload,
   a thumbnail request, a web crawl). The primary adversary.
2. **A malicious pixel supplier** — controls the encoder's pixel buffer,
   dimensions and colour type.
3. **A compromised dependency** — `byteorder-lite` and `quick-error` at runtime;
   both are certified in the crate's `supply-chain/` store (H-10).

Out of scope: an attacker who already runs code in the host process; side
channels (nothing secret is processed).

## Entry points (the untrusted surface)

| Entry point | Input | Notes |
|---|---|---|
| `WebPDecoder::new` / `new_with_options` | any `BufRead + Seek` | RIFF walk, VP8X flags, chunk table; rejects bad signatures and chunk sizes |
| `dimensions`, `has_alpha`, `is_animated`, `num_frames`, `loop_count`, `loop_duration`, `background_color_hint` | — | header fields only |
| `icc_profile` / `exif_metadata` / `xmp_metadata` | chunk payload | bounded by `set_memory_limit` |
| `read_image(&mut [u8])` | the image data | buffer must equal `output_buffer_size()`; lossy, lossless, ALPH, or the first animation frame |
| `read_yuv420()` | VP8 data | raw planes for still lossy images |
| `read_frame(&mut [u8])` / `reset_animation()` | ANMF frames | per-frame VP8 / VP8L / ALPH+VP8, dispose + blend onto the canvas |
| `vp8::Vp8Decoder::decode_frame(R)` | a raw VP8 bitstream | public frame-level API |
| `WebPEncoder::encode(data, w, h, color)` | pixels | rejects 0 or > 16384 dimensions; panics (documented) if `data` does not match `w * h * bpp` |

## STRIDE pass

| Threat | Applies? | Analysis / mitigation |
|---|---|---|
| **S**poofing | No | No identities or authentication. |
| **T**ampering | Output integrity | Tampered input yields wrong-but-valid pixels by design (WebP has no integrity check). Decode conformance: 34/34 libwebp 1.6.0 fixtures bit-exact (`tests/libwebp_oracle.rs`, lossy / lossless / alpha / metadata / three animations). |
| **R**epudiation | No | No actions to attribute. |
| **I**nformation disclosure | Memory reads | Only through an out-of-bounds read, which `forbid(unsafe_code)` turns into a bounds-check panic (DoS, below). |
| **D**enial of service | **Yes — the live threat** | (a) *Panics*: coverage-guided fuzzing over six targets (`fuzz/`) found two, both fixed with regression tests: an ANMF ALPH+VP8 frame whose VP8 size disagreed with the frame (slice out of range), and an `i32` overflow in the VP8 sign read under overflow checks. (b) *Hangs*: every loop is bounded by declared dimensions or chunk sizes; the VP8 bool decoder returns zeros past EOF, so a truncated frame costs at most one full-frame decode. (c) *Memory*: dimensions are capped at 16384 per VP8/VP8L frame, but the VP8X canvas is 24-bit per side, so `output_buffer_size()` can claim up to ~1 PiB. **The host must check `output_buffer_size()` against its own budget before allocating** — the decoder allocates its internal frame buffers from the declared size, and `set_memory_limit` bounds only metadata chunks today. (d) *Found by review, fixed 2026-12-05*: the animation canvas was sized with a `u32` product (`width * height * 4` in `WebPDecoder::read_frame`), which wrapped for canvases over 4 GiB; it is now computed in `usize` with checked steps and returns `ImageTooLarge` (`canvas_len`, with unit tests). Risk R-003, closed. |
| **E**levation of privilege | No | No `unsafe`, no FFI, no code loading. |

## Highest-value attack path

A crafted file that panics the decoder (DoS of the host) — mitigated by
bounds-checked safe Rust and the fuzz campaign; continuous fuzzing (H-27) is
accruing. Next: a file declaring a huge canvas that makes the host allocate —
mitigated only by the caller checking `output_buffer_size()` (documented above;
residual risk R-002 in the plan file).

## Residual risks

Tracked with owners and review dates in the plan file's register:
[`docs/plans/use-protection-please.md`](plans/use-protection-please.md).
