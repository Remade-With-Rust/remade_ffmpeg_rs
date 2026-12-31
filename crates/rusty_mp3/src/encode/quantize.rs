//! The quantizer: which step every band gets, for the bits a granule has.
//!
//! For one noise-to-mask distance, each band's step follows from what it can hide
//! (`shape`); the smallest distance that fits the budget is the granule's. One
//! unknown is solved for, rather than bands amplified one after another and the
//! rate loop run again for each.
//!
//! Produces the quantized integer spectrum plus the side-info fields (global
//! gain, scalefactors, `scalefac_compress`, block flags) that describe it.

use std::sync::OnceLock;

use crate::frame::{BlockType, GranuleSideInfo, GRANULE_LINES};
use crate::header::FrameHeader;
use crate::powers::{self, exp2_16};

use super::masking::{log2, sum_of};
use super::psychoacoustic::PsyResult;
use crate::dmath::Det;

// ── Brick N4: the nonuniform quantizer power law ──────────────────────────────
//
// The decoder requantizes `xr = sign(is)·|is|^(4/3)·scale` (see
// `decode/requantize.rs`). The encoder inverts the `|is|^(4/3)` core: a magnitude
// `xr` quantizes to the integer level `ix = nint(|xr|^(3/4) − BIAS)`. The two are
// exact inverses on the integer lattice — `quantize_level(requant_magnitude(ix))
// == ix` for every representable `ix` — which is N4's verification gate. The
// global-gain / scalefactor `scale` is applied by the rate loop (C2); N4 is the
// unit-step power law it builds on.

/// Largest Huffman magnitude reachable with `linbits` (matches the decoder).
pub const MAX_LEVEL: i32 = 8206;

/// ISO rounding bias subtracted before the round in the forward quantizer
/// (ISO/IEC 11172-3 2.4.2.7). It biases the decision boundary so the truncating
/// `nint` recovers the intended level.
pub const QUANT_BIAS: f64 = 0.0946;

/// `|level|^(4/3)`, table-backed for the `0..=MAX_LEVEL` magnitudes — the
/// requantization power law (the same curve the decoder applies, factored out so
/// the encoder's rate loop can predict what the decoder will reconstruct).
#[must_use]
pub fn requant_magnitude(level: i32) -> f64 {
    powers::power(powers::low(), level.unsigned_abs())
}

/// Forward-quantize a (positive) frequency-line magnitude to its integer level
/// under unit step: `ix = nint(|xr|^(3/4) − BIAS)`, clamped to `[0, MAX_LEVEL]`.
/// The sign is carried separately, exactly as the bitstream does.
#[must_use]
pub fn quantize_level(xr: f64) -> i32 {
    level_from(xr.abs().dpowf(0.75))
}

/// Round a pre-powered magnitude `p = |xr|^(3/4)` to its quantized level:
/// `nint(p − BIAS)`, clamped to `[0, MAX_LEVEL]`. Factored out so the hot rate
/// loop can supply `p` from a precomputed `|xr|^(3/4)` (see [`xrpow`]).
///
/// **C (vectorization):** written branchlessly — clamp in `f64` before the cast
/// instead of an `if m <= 0` guard — so the per-line quantize loops auto-vectorize.
/// Byte-identical to the guarded form: for `m ≤ 0`, `round(m).clamp(0,·)` is `0`
/// (round of a non-positive is ≤ 0); for `m > 0` it is `round(m).min(MAX)`, the
/// same as the old `i32` clamp since `round(m) ≥ 0`. Pinned by `level_from_*` tests.
#[inline]
pub(crate) fn level_from(powered: f64) -> i32 {
    let m = powered - QUANT_BIAS;
    // Round-half-AWAY-from-zero, then clamp — with no call and no branch.
    //
    // `f64::round` is ties-away-from-zero, which **no x86 instruction
    // implements**, so it lowers to a libm CALL. One call per element is a hard
    // barrier that keeps the whole loop scalar however branchless the rest of it
    // is, and the emitted assembly confirmed it: `inner_gain` — ~59% of encode
    // time — held a `call round` per frequency line and **zero** packed
    // operations. (`floor`/`ceil`/`trunc` are no better: they need SSE4.1, above
    // the portable x86-64 baseline.)
    //
    // The result is clamped to `[0, MAX_LEVEL]` regardless, and over that
    // non-negative domain rounding half away from zero is exactly "add a half and
    // truncate toward zero" — and truncation IS baseline (`cvttsd2si`, which
    // vectorizes as `cvttpd2dq`). Clamping *before* the add keeps the value in
    // range so the cast cannot saturate, and makes the sequence pure arithmetic.
    //
    // Exact at the tie points, not merely close: `level_from_matches_guarded`
    // sweeps the working range and every half-integer midpoint against the
    // original guarded form. The magic-number ties-to-EVEN trick was tried first
    // and rejected here — it is bit-identical on all 24 corpus encodes but
    // differs at constructed ties, and weakening a standing exactness gate to buy
    // speed is the wrong trade when an exact form is available.
    (m.clamp(0.0, f64::from(MAX_LEVEL)) + 0.5) as i32
}

/// **A1** — precompute `|freq[i]|^(3/4)` for the whole granule, once. The forward
/// quantizer needs `(|freq|·scale)^(3/4)`; since that equals `|freq|^(3/4)·scale^(3/4)`,
/// hoisting the per-line `powf` out of the rate/distortion loops turns each later
/// quantize pass into a multiply-and-round. (The two factor orders differ only by a
/// last-ULP rounding, which the byte-identical-output gate verifies in practice.)
///
/// **Prometheus keeper `perf001`** (profiled: quantize = 62.7% of encode time;
/// this `powf` is its hot transcendental). Strength reduction: `x^(3/4) = √(x·√x)`
/// — two hardware `sqrt`s replace one libm `powf`, ~8× on this kernel at
/// **byte-identical** quantizer output (1 ULP absorbed by integer rounding).
///
/// **`perf003` (AVX2 xrpow) — PRUNED 2026-07-08, and its stated REASON was wrong
/// (corrected 2026-09-10).** The prune stands; the explanation did not.
///
/// The old note claimed this loop "already auto-vectorizes" because `sqrt` is
/// SSE2-baseline, so perf001 had captured the SIMD win implicitly. **It does not
/// vectorize.** The emitted assembly contains `sqrtsd` here and **not one
/// `sqrtpd` anywhere in the crate** — the loop is scalar, and a strength
/// reduction to a baseline-SIMD op does not by itself make a loop wide.
///
/// The real reason not to vectorize it is SIZE, measured rather than argued. A
/// doubling probe (compute `xrpow` twice, discard one — a stub probe is invalid
/// because these values steer the gain search) puts its marginal cost at ~0.8%
/// of encode on the min, against an arithmetic estimate of ~2.9%; the two
/// dependent `sqrt`s per element make it latency-bound, and a doubling probe
/// reads LOW on latency-bound code, so the truth is between. Halving that with
/// 2-wide SSE2 buys ~1%, which is inside this box's noise floor — and that, not
/// an imagined auto-vectorization, is why perf003 measured 0.97x.
///
/// Left as-is deliberately. Recorded so the next reader does not conclude from
/// the old comment that `sqrt` loops in this crate are already wide.
#[must_use]
pub fn xrpow(freq: &[f32; GRANULE_LINES]) -> [f64; GRANULE_LINES] {
    let mut p = [0f64; GRANULE_LINES];
    if xrpow_use_powf() {
        for (pi, &f) in p.iter_mut().zip(freq.iter()) {
            *pi = f64::from(f.abs()).dpowf(0.75); // the scalar `powf` oracle
        }
    } else {
        #[cfg(target_arch = "x86_64")]
        if crate::decode::isa::use_simd() {
            // SAFETY: `use_simd()` means AVX here. Safe code otherwise.
            unsafe { three_quarter_powers_avx(freq, &mut p) };
            return p;
        }
        three_quarter_powers(freq, &mut p);
    }
    p
}

#[allow(clippy::inline_always)] // compiled a second time in `three_quarter_powers_avx`
#[inline(always)]
fn three_quarter_powers(freq: &[f32; GRANULE_LINES], p: &mut [f64; GRANULE_LINES]) {
    for (pi, &f) in p.iter_mut().zip(freq.iter()) {
        // x^0.75 = x^0.5 · x^0.25 = √(x·√x). 1 ULP vs powf, absorbed by the
        // quantizer's integer rounding. `sqrt` is SSE2-baseline so this loop
        // auto-vectorizes for free (see perf003 prune above).
        let a = f64::from(f.abs());
        *pi = (a * a.sqrt()).sqrt();
    }
}

/// [`three_quarter_powers`] compiled for AVX: the same operations, four at a time.
///
/// # Safety
/// The CPU must have AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn three_quarter_powers_avx(freq: &[f32; GRANULE_LINES], p: &mut [f64; GRANULE_LINES]) {
    three_quarter_powers(freq, p);
}

/// Whether to use the original `powf` path (the oracle). Read once — an env
/// lookup per granule would perturb the very timing this optimizes. Default is
/// the fast `sqrt` identity; `RFF_MP3_XRPOW=powf` forces the oracle.
fn xrpow_use_powf() -> bool {
    static USE_POWF: OnceLock<bool> = OnceLock::new();
    *USE_POWF.get_or_init(|| crate::tuning("RFF_MP3_XRPOW").is_ok_and(|v| v == "powf"))
}

/// One granule's quantized output.
#[derive(Debug, Clone)]
pub struct QuantizedGranule {
    /// Quantized integer spectrum (`is`), 576 lines.
    pub coeffs: [i32; GRANULE_LINES],
    /// Side-info describing how to dequantize it (gain, tables, regions, flags).
    pub side: GranuleSideInfo,
    /// Scalefactors per band (long: 22; short: 3×13 packed).
    pub scalefactors: [u8; 39],
}

impl Default for QuantizedGranule {
    fn default() -> Self {
        // Arrays larger than 32 don't derive Default.
        Self {
            coeffs: [0; GRANULE_LINES],
            side: GranuleSideInfo::default(),
            scalefactors: [0; 39],
        }
    }
}

/// `2^(0.75 · SF_MULT · s)`, indexed by the raw `u8` scalefactor.
///
/// Sized 256 rather than `MAX_SF + 1` on purpose: the index is a `u8` from a
/// `[u8; 22]`, and nothing tells the compiler it is <= 15, so a 16-entry table
/// costs a `cmp` and a branch-to-panic on EVERY band of every gain probe. A table
/// covering the whole index type is provably in range, so the guard disappears.
/// Only the first sixteen entries are ever read, so the rest never load.
///
/// The per-band step is `2^(0.75·(base + SF_MULT·s))`, which factors exactly into
/// a per-GRANULE `2^(0.75·base)` times a per-BAND term that depends only on the
/// scalefactor — and `s` is an integer in `0..=MAX_SF`, so that term is a
/// 16-entry table. `exp2` has no SIMD instruction and cannot be vectorized, so
/// trading 22 of them per call for one plus 22 multiplies is the whole point.
///
/// Prometheus `perf002` pruned this factoring on 2026-07-08 as "byte-identical
/// but not measurably faster". That measurement was taken while `level_from`
/// still called libm `round` once per frequency line, which dominated the same
/// loop; with that call gone the baseline moved, and a refutation expires when
/// its baseline moves.
static SF_STEP: [f64; 256] = sixteenths(0, 6);

/// `2^(-SF_MULT · s)` — the requantization mirror of [`SF_STEP`].
static SF_INV: [f64; 256] = sixteenths(0, -8);

/// Largest non-clipping quantized level. Above this the value would saturate at
/// `MAX_LEVEL`, losing precision — so a gain that produces it is *too fine*.
const MAX_UNCLIPPED: i32 = 8191;
/// Scalefactor multiplier when `scalefac_scale = 0` (the half-step we use).
const SF_MULT: f64 = 0.5;
/// Largest scalefactor value (a 4-bit `slen` field caps it).
const MAX_SF: u8 = 15;

/// Largest scalefactor the bitstream can actually carry for band `b`.
///
/// `scalefac_compress` selects one `(slen1, slen2)` pair for the whole granule:
/// `slen1` bits for bands 0..10, `slen2` for bands 11..20. The MPEG-1 table
/// ([`crate::tables::SCALEFAC_COMPRESS_V1`]) tops out at `slen1 = 4` but only
/// `slen2 = 3` — so the high group holds 0..7, not 0..15.
///
/// Amplifying past this does not fail loudly: `choose_compress` finds no
/// covering entry, falls back to `(4, 3)`, and the serializer writes the value
/// with 3 bits, silently truncating 8..15 down to 0..7. The decoder then
/// requantizes that band with a scalefactor up to 16x too small and it comes
/// back far too loud — one granule of near-full-scale garbage (measured: peak
/// 1.92 against a source peaking at 1.30, max sample error 1.24).
///
/// It stayed dormant only because nothing shaped: the CBR loop was inert, and
/// `loops_vbr` amplifies rarely enough that `prof::SF_OVERFLOW` counts 0 across
/// the whole `-q:a` ladder on the music corpus. The moment the slack refinement
/// started shaping, it corrupted a granule on the first clip.
#[inline]
const fn max_sf(b: usize) -> u8 {
    if b < 11 {
        MAX_SF
    } else {
        7
    }
}
/// [`max_sf`] of each band that has a scalefactor.
const MOST_SF: [i32; 21] = {
    let mut most = [0; 21];
    let mut b = 0;
    while b < 21 {
        most[b] = max_sf(b) as i32;
        b += 1;
    }
    most
};
/// Outer distortion-loop iteration cap.
const MAX_OUTER: usize = 24;

/// Quantize one granule at `global_gain` with per-band scalefactors applied:
/// band `b` is amplified by `2^(SF_MULT·sf[b])` before quantizing (finer step →
/// less noise there), the forward of the decoder's per-band requantization.
fn quantize_with_sf(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    gain: i32,
    sf: &[u8; 22],
) -> [i32; GRANULE_LINES] {
    let mut out = [0i32; GRANULE_LINES];
    quantize_into(header, freq, xrp, gain, sf, &mut out);
    out
}

/// [`quantize_with_sf`] writing through a caller-owned buffer.
///
/// The by-value form returns `[i32; 576]` — 2,304 bytes — and the rate loop calls
/// it once per gain probe, so the return alone moved tens of megabytes per clip.
/// Every line of `out` is written here (the band loop spans all 576), so the
/// caller's buffer needs no pre-clear.
fn quantize_into(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    gain: i32,
    sf: &[u8; 22],
    out: &mut [i32; GRANULE_LINES],
) {
    let off = crate::tables::sfb_long_offsets(header.sample_rate);
    let step_base = exp2_16(-3 * (gain - 210));
    // Band 21 is uncoded, i.e. always scalefactor 0. Expressing that as
    // `if b < 21 { sf[b] } else { 0 }` puts two compares and a branch INSIDE the
    // band loop for a condition true 21 times out of 22; zeroing the entry once
    // folds it out.
    let mut sfx = *sf;
    sfx[21] = 0;
    let mut steps = [0f64; 22];
    for b in 0..22 {
        let s = sfx[b];
        // step = scale_inv^(3/4): the per-band factor applied to the precomputed
        // |freq|^(3/4), instead of re-powering |freq|·scale_inv per line.
        steps[b] = step_base * SF_STEP[s as usize];
    }
    quantize_bands(off, &steps, freq, xrp, out);
}

/// Quantize lines `off[b]..off[b + 1]` with `steps[b]` for every `b`, by this CPU's
/// kernel.
fn quantize_bands(
    off: &[u16; 23],
    steps: &[f64; 22],
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    let simd = crate::decode::isa::use_simd();
    if simd {
        // SAFETY: `use_simd()` checked the ISA.
        unsafe { quantize_lines_simd(off, steps, freq, xrp, out) };
    } else {
        quantize_lines_scalar(off, steps, freq, xrp, out);
    }
    // Kernel-reach census, once per call (never per line).
    super::prof::QUANT_CALLS[usize::from(simd)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The per-line quantizer for all 22 bands: `sign(freq)·level_from(xrp·step[b])`.
/// The scalar ORACLE for [`quantize_lines_simd`].
#[inline]
fn quantize_lines_scalar(
    off: &[u16; 23],
    steps: &[f64; 22],
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    for b in 0..22 {
        let step = steps[b];
        let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
        for i in lo..hi {
            let mag = level_from(xrp[i] * step);
            out[i] = if freq[i] < 0.0 { -mag } else { mag };
        }
    }
}

/// AVX twin of [`quantize_lines_scalar`], four lines per step. BIT-identical:
/// the same f64 multiply, `level_from`'s exact sequence (subtract the bias, clamp
/// to `[0, MAX_LEVEL]`, add one half, truncate -- `max_pd`/`min_pd` equal
/// `f64::clamp` on these finite non-NaN inputs, and `cvttpd2dq` is the same
/// truncation as `as i32`), and the sign applied as `(m ^ mask) - mask` where
/// `mask` is `freq < 0.0` (so `-0.0` keeps its magnitude, as the scalar does).
/// The rate loop calls this ~8x per granule; the 22-band loop lives INSIDE the
/// `#[target_feature]` function, so each call crosses that boundary once.
///
/// # Safety
/// AVX must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn quantize_lines_avx(
    off: &[u16; 23],
    steps: &[f64; 22],
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    use std::arch::x86_64::*;
    let (bias, zero, max, half) = (
        _mm256_set1_pd(QUANT_BIAS),
        _mm256_setzero_pd(),
        _mm256_set1_pd(f64::from(MAX_LEVEL)),
        _mm256_set1_pd(0.5),
    );
    let fzero = _mm_setzero_ps();
    for b in 0..22 {
        let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
        let vstep = _mm256_set1_pd(steps[b]);
        let mut i = lo;
        while i + 4 <= hi {
            // SAFETY: the loop guard `i + 4 <= hi` with `hi <= GRANULE_LINES` keeps all four lanes inside `xrp`, `freq` and `out` (each `[_; 576]`), whatever `off` holds.
            unsafe {
                let p = _mm256_mul_pd(_mm256_loadu_pd(xrp.as_ptr().add(i)), vstep);
                let m = _mm256_sub_pd(p, bias);
                let c = _mm256_min_pd(_mm256_max_pd(m, zero), max);
                let mag = _mm256_cvttpd_epi32(_mm256_add_pd(c, half));
                let neg = _mm_castps_si128(_mm_cmplt_ps(_mm_loadu_ps(freq.as_ptr().add(i)), fzero));
                let q = _mm_sub_epi32(_mm_xor_si128(mag, neg), neg);
                // `storeu` is the UNALIGNED store: the cast pointer is never
                // dereferenced as an aligned `__m128i`.
                #[allow(clippy::cast_ptr_alignment)]
                _mm_storeu_si128(out.as_mut_ptr().add(i).cast::<__m128i>(), q);
            }
            i += 4;
        }
        let step = steps[b];
        while i < hi {
            let mag = level_from(xrp[i] * step);
            out[i] = if freq[i] < 0.0 { -mag } else { mag };
            i += 1;
        }
    }
}

/// NEON twin of [`quantize_lines_scalar`], two lines per step (f64x2). Same
/// sequence: `vmaxq`/`vminq` clamp, `+0.5`, `vcvtq_s64_f64` truncation, narrowed to
/// i32 (in range after the clamp), sign via `(m ^ mask) - mask`. BIT-identical.
///
/// # Safety
/// NEON is baseline on AArch64; every access is bounded inside (`hi` is capped at
/// `GRANULE_LINES`), whatever `off` holds.
#[cfg(target_arch = "aarch64")]
unsafe fn quantize_lines_neon(
    off: &[u16; 23],
    steps: &[f64; 22],
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on AArch64; every load/store is guarded by `i + 2 <= hi` with `hi <= GRANULE_LINES`, inside `xrp`, `freq` and `out` (each `[_; 576]`), whatever `off` holds.
    unsafe {
        let (bias, zero, max, half) = (
            vdupq_n_f64(QUANT_BIAS),
            vdupq_n_f64(0.0),
            vdupq_n_f64(MAX_LEVEL as f64),
            vdupq_n_f64(0.5),
        );
        for b in 0..22 {
            let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
            let vstep = vdupq_n_f64(steps[b]);
            let mut i = lo;
            while i + 2 <= hi {
                let p = vmulq_f64(vld1q_f64(xrp.as_ptr().add(i)), vstep);
                let c = vminq_f64(vmaxq_f64(vsubq_f64(p, bias), zero), max);
                let mag = vmovn_s64(vcvtq_s64_f64(vaddq_f64(c, half)));
                let neg =
                    vreinterpret_s32_u32(vclt_f32(vld1_f32(freq.as_ptr().add(i)), vdup_n_f32(0.0)));
                let q = vsub_s32(veor_s32(mag, neg), neg);
                vst1_s32(out.as_mut_ptr().add(i), q);
                i += 2;
            }
            let step = steps[b];
            while i < hi {
                let mag = level_from(xrp[i] * step);
                out[i] = if freq[i] < 0.0 { -mag } else { mag };
                i += 1;
            }
        }
    }
}

/// wasm `simd128` twin of [`quantize_lines_neon`]: f64x2, the same clamp, `+0.5`
/// and truncation (`i32x4_trunc_sat_f64x2_zero`, in range after the clamp), sign
/// via `(m ^ mask) - mask`. BIT-identical.
///
/// # Safety
/// `simd128` is a compile-time feature here; every access is bounded inside.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn quantize_lines_wasm(
    off: &[u16; 23],
    steps: &[f64; 22],
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    use std::arch::wasm32::*;
    let (bias, zero, max, half) = (
        f64x2_splat(QUANT_BIAS),
        f64x2_splat(0.0),
        f64x2_splat(f64::from(MAX_LEVEL)),
        f64x2_splat(0.5),
    );
    for b in 0..22 {
        let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
        let vstep = f64x2_splat(steps[b]);
        let mut i = lo;
        while i + 2 <= hi {
            // SAFETY: `i + 2 <= hi <= GRANULE_LINES` keeps both lanes inside `xrp`.
            let p = f64x2_mul(unsafe { v128_load(xrp.as_ptr().add(i).cast()) }, vstep);
            let c = f64x2_min(f64x2_max(f64x2_sub(p, bias), zero), max);
            let mag = i32x4_trunc_sat_f64x2_zero(f64x2_add(c, half));
            let x = f32x4(freq[i], freq[i + 1], 0.0, 0.0);
            let neg = f32x4_lt(x, f32x4_splat(0.0));
            let q = i32x4_sub(v128_xor(mag, neg), neg);
            out[i] = i32x4_extract_lane::<0>(q);
            out[i + 1] = i32x4_extract_lane::<1>(q);
            i += 2;
        }
        let step = steps[b];
        while i < hi {
            let mag = level_from(xrp[i] * step);
            out[i] = if freq[i] < 0.0 { -mag } else { mag };
            i += 1;
        }
    }
}

/// This arch's quantizer twin (AVX / NEON / scalar).
///
/// # Safety
/// Caller checked [`crate::decode::isa::simd_available`].
#[inline]
unsafe fn quantize_lines_simd(
    off: &[u16; 23],
    steps: &[f64; 22],
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: forwards this fn's contract (the caller checked `simd_available()`).
    unsafe {
        quantize_lines_avx(off, steps, freq, xrp, out);
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: forwards this fn's contract (the caller checked `simd_available()`).
    unsafe {
        quantize_lines_neon(off, steps, freq, xrp, out)
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: forwards this fn's contract (`simd128` is enabled).
    unsafe {
        quantize_lines_wasm(off, steps, freq, xrp, out);
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    quantize_lines_scalar(off, steps, freq, xrp, out);
}

/// Re-quantize ONE band in place, leaving every other line untouched.
///
/// Each band's levels depend only on `gain` and its own scalefactor, so when the
/// refinement bumps band `b` the other twenty-one are already correct. Walking
/// all 576 lines to recompute them is the "once per candidate" redundancy;
/// byte-identical to a full [`quantize_with_sf`] because it runs the same
/// arithmetic on the same inputs for the lines it does touch.
fn quantize_band_in_place(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    gain: i32,
    sf_b: u8,
    b: usize,
    coeffs: &mut [i32; GRANULE_LINES],
) {
    let off = crate::tables::sfb_long_offsets(header.sample_rate);
    let s = i32::from(if b < 21 { sf_b } else { 0 });
    let step = exp2_16(6 * s - 3 * (gain - 210));
    let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
    for i in lo..hi {
        let mag = level_from(xrp[i] * step);
        coeffs[i] = if freq[i] < 0.0 { -mag } else { mag };
    }
}

/// Quantization-noise energy for ONE band -- the per-band half of [`band_noise`],
/// so the refinement can update only the band it changed.
fn band_noise_one(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    coeffs: &[i32; GRANULE_LINES],
    gain: i32,
    sf_b: u8,
    b: usize,
) -> f32 {
    let off = crate::tables::sfb_long_offsets(header.sample_rate);
    let scale = exp2_16(4 * (gain - 210)) * SF_INV[sf_b as usize];
    let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
    let mut e = 0f64;
    for i in lo..hi {
        let xr = f64::from(coeffs[i].signum()) * requant_magnitude(coeffs[i]) * scale;
        let d = f64::from(freq[i]) - xr;
        e += d * d;
    }
    e as f32
}

/// Per-band quantization-noise energy: `Σ (freq − requantized)²` over each of the
/// 21 coded long bands, using the decoder's exact requantization.
fn band_noise(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    coeffs: &[i32; GRANULE_LINES],
    gain: i32,
    sf: &[u8; 22],
) -> [f32; 21] {
    let off = crate::tables::sfb_long_offsets(header.sample_rate);
    let mut noise = [0f32; 21];
    // Same factoring as `quantize_with_sf`: the granule term is one `exp2`, the
    // per-band term is a table lookup on the integer scalefactor.
    let scale_base = exp2_16(4 * (gain - 210));
    for (b, n) in noise.iter_mut().enumerate() {
        let scale = scale_base * SF_INV[sf[b] as usize];
        let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
        let mut e = 0f64;
        for i in lo..hi {
            let xr = f64::from(coeffs[i].signum()) * requant_magnitude(coeffs[i]) * scale;
            let d = f64::from(freq[i]) - xr;
            e += d * d;
        }
        *n = e as f32;
    }
    noise
}

/// Bits to represent values `0..=v`.
fn bits_for(v: u8) -> u8 {
    if v == 0 {
        0
    } else {
        (8 - v.leading_zeros()) as u8
    }
}

/// Pick the smallest `scalefac_compress` covering the current scalefactors, and
/// its scalefactor-bit cost (`11·slen1 + 10·slen2`).
fn choose_compress(sf: &[u8; 22]) -> (u16, usize) {
    let max1 = sf[0..11].iter().copied().max().unwrap_or(0);
    let max2 = sf[11..21].iter().copied().max().unwrap_or(0);
    let (need1, need2) = (bits_for(max1), bits_for(max2));
    for (idx, &(slen1, slen2)) in crate::tables::SCALEFAC_COMPRESS_V1.iter().enumerate() {
        if slen1 >= need1 && slen2 >= need2 {
            return (idx as u16, 11 * slen1 as usize + 10 * slen2 as usize);
        }
    }
    // No covering entry. The fallback below writes the high group with 3 bits,
    // which TRUNCATES any value above 7 and hands the decoder a scalefactor up to
    // 16x too small. Callers must clamp with `max_sf`, so reaching here is a bug
    // in the caller, not a representable encoding choice.
    debug_assert!(
        false,
        "scalefactors exceed the scalefac_compress table (need slen1>={need1}, slen2>={need2}); \
         the caller must clamp each band with max_sf()"
    );
    (15, 11 * 4 + 10 * 3)
}

/// Huffman bit cost of a coefficient set under the best table selection for
/// `block_type` (long vs window-switched regions — the emit must use the same).
fn huff_cost(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    // C (redundancy): select already computed the winning bit cost while choosing
    // the tables — take it directly instead of re-walking the spectrum.
    super::huffman::select(header, coeffs, block_type)
}

/// Quantize `lines` at one `step`, leaving `out` as it is around them.
pub(super) fn quantize_even(
    lines: std::ops::Range<usize>,
    step: f64,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    out: &mut [i32; GRANULE_LINES],
) {
    // One band instead of twenty-two, for the same kernel.
    let mut off = [lines.end as u16; 23];
    off[0] = lines.start as u16;
    quantize_bands(&off, &[step; 22], freq, xrp, out);
}

/// The finest gain for all bands that fits `huff_budget`, its coefficients in `out`,
/// which has to come zeroed. The side info is `None` if the search never tried that
/// gain, and `out` is then to be filled.
///
/// "Fits" is taken to hold from some gain on, which the bits do but for a few places;
/// the search asks at the same gains whatever it can tell without coding.
fn inner_gain(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    huff_budget: usize,
    block_type: BlockType,
    out: &mut [i32; GRANULE_LINES],
) -> (i32, Option<GranuleSideInfo>) {
    // Finer than this a line would clip, so it does not fit.
    let floor = nonclip_floor(xrp);
    // Zeros quantize to the zeros the buffers hold.
    let live = xrp.iter().rposition(|&x| x != 0.0).map_or(0, |i| i + 1);
    let upto = live.next_multiple_of(8);
    // The try at hand and the best: whichever buffer that is, swapped by reference.
    let mut spare = [0i32; GRANULE_LINES];
    let (mut probe, mut best) = (&mut spare, out);
    let mut won = None;
    let (mut lo, mut hi) = (0i32, 255i32);
    let mut swapped = false;
    while lo < hi {
        let mid = (lo + hi) / 2;
        if mid >= floor {
            quantize_even(0..upto, GAINS.0[mid as usize], freq, xrp, probe);
            let (side, bits) = huff_cost(header, probe, block_type);
            if bits <= huff_budget {
                std::mem::swap(&mut probe, &mut best);
                swapped = !swapped;
                won = Some((mid, side));
                hi = mid;
                continue;
            }
        }
        lo = mid + 1;
    }
    if swapped {
        // `best` is the spare one, `probe` the caller's.
        probe.copy_from_slice(best);
    }
    (lo, won.filter(|w| w.0 == lo).map(|w| w.1))
}

/// Quantize one granule of long blocks within `bit_budget`, scalefactors
/// included.
///
/// MPEG-1 granules are shaped (`shape`). MPEG-2 and 2.5 ones take one gain for
/// all bands (`flat`), see `shaping_allowed`.
#[must_use]
pub fn loops(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    psy: &PsyResult,
    bit_budget: usize,
    block_type: BlockType,
) -> QuantizedGranule {
    loops_from(header, freq, psy, bit_budget, block_type, &mut 0, None)
}

/// [`loops`], its big values split where [`super::huffman::resplit`] would, told
/// how far off the first guess was for the granule before of the
/// same channel, and telling the next.
pub(crate) fn loops_from(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    psy: &PsyResult,
    bit_budget: usize,
    block_type: BlockType,
    off_by: &mut i32,
    distance: Option<i32>,
) -> QuantizedGranule {
    if crate::silent(freq) {
        return silence(header, bit_budget, block_type, off_by, distance);
    }
    loops_over(header, freq, psy, bit_budget, block_type, off_by, distance)
}

/// What [`loops_over`] makes of a spectrum of zeros, without its searches: every gain
/// fits and hides all, so [`flat`] takes the first and [`shape`] the last.
fn silence(
    header: &FrameHeader,
    bit_budget: usize,
    block_type: BlockType,
    off_by: &mut i32,
    distance: Option<i32>,
) -> QuantizedGranule {
    let shaped = shaping_allowed(header);
    let mut granule = QuantizedGranule::default();
    granule.side = huff_cost(header, &granule.coeffs, block_type).0;
    granule.side.global_gain = if shaped { 255 } else { 0 };
    granule.side.scalefac_compress = choose_compress(&[0; 22]).0;
    super::huffman::resplit(header, &mut granule);
    if shaped && distance.is_none() {
        // The search guesses the nearest distance and goes down to it from its start,
        // unless the first try meets the budget exactly.
        *off_by = if bit_budget == 0 {
            (*off_by).clamp(0, FARTHEST - NEAREST)
        } else {
            0
        };
    }
    granule
}

/// [`loops_from`] for a spectrum with something in it.
fn loops_over(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    psy: &PsyResult,
    bit_budget: usize,
    block_type: BlockType,
    off_by: &mut i32,
    distance: Option<i32>,
) -> QuantizedGranule {
    let xrp = xrpow(freq);
    let flat = || {
        let mut granule = flat(header, freq, &xrp, bit_budget, block_type);
        super::huffman::resplit(header, &mut granule);
        granule
    };
    if !shaping_allowed(header) {
        return flat();
    }
    // The thresholds in the domain of the spectrum: `psy` gives them on the scale
    // of its own `signal_energy`.
    let energy = sum_of(freq, |x| x * x);
    let scale = if psy.signal_energy > 1e-20 && energy > 1e-20 {
        energy / psy.signal_energy
    } else {
        1.0
    };
    let hidden = psy.thresholds.map(|t| t * scale);
    distance
        .and_then(|d| {
            shape(
                header,
                freq,
                &xrp,
                &hidden,
                bit_budget,
                block_type,
                Reach::At(d),
            )
        })
        .or_else(|| {
            let reach = Reach::Search(off_by);
            shape(header, freq, &xrp, &hidden, bit_budget, block_type, reach)
        })
        .unwrap_or_else(flat)
}

/// Whether this stream's scalefactors can carry per-band shaping at all.
///
/// `bitstream` serializes them with [`crate::tables::SCALEFAC_COMPRESS_V1`]
/// unconditionally, but MPEG-2/2.5 (LSF) read `scalefac_compress` as a different,
/// 9-bit four-group field — so a non-zero scalefactor written under the V1 layout
/// is decoded as something else entirely. V2/V2.5 have always emitted flat
/// scalefactors, which is why that never mattered; shaping only became reachable
/// when the distortion loop started firing, and it took MPEG-2 round-trip SNR to
/// 5.7 dB. Until the LSF scalefactor scheme is implemented, shape MPEG-1 only.
#[inline]
fn shaping_allowed(header: &FrameHeader) -> bool {
    header.version == crate::header::MpegVersion::V1
}

/// One gain for every band: the finest that fits.
pub(super) fn flat(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    bit_budget: usize,
    block_type: BlockType,
) -> QuantizedGranule {
    let sf = [0u8; 22];
    let (compress, sf_bits) = choose_compress(&sf);
    let mut coeffs = [0i32; GRANULE_LINES];
    let budget = bit_budget.saturating_sub(sf_bits);
    let (gain, side) = inner_gain(header, freq, xrp, budget, block_type, &mut coeffs);
    // The rate loop has usually quantized at the winning gain already.
    let mut side = side.unwrap_or_else(|| {
        quantize_into(header, freq, xrp, gain, &sf, &mut coeffs);
        huff_cost(header, &coeffs, block_type).0
    });
    side.global_gain = gain as u8;
    side.scalefac_compress = compress;
    QuantizedGranule {
        coeffs,
        side,
        scalefactors: [0; 39],
    }
}

/// `2^(-3/16 (g - 210))`, the quantizer's factor on `|x|^(3/4)`, and
/// `2^(1/4 (g - 210))`, the decoder's on `level^(4/3)`, for every gain.
static GAINS: ([f64; 256], [f64; 256]) = (sixteenths(3 * 210, -3), sixteenths(-4 * 210, 4));

/// `2^((from + by * i) / 16)` for every `i`.
const fn sixteenths(from: i32, by: i32) -> [f64; 256] {
    let mut t = [0.0; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = exp2_16(from + by * i as i32);
        i += 1;
    }
    t
}

/// `level`, which is below `N`, in a form that shows the compiler it is.
#[allow(clippy::inline_always)] // compiled for its caller's lanes
#[inline(always)]
const fn within<const N: usize>(level: usize) -> usize {
    if N.is_power_of_two() {
        level & (N - 1)
    } else if level < N {
        level
    } else {
        N - 1
    }
}

/// The squared error of quantizing lines with the encoder's factor `step` and the
/// decoder's `scale`, in four sums side by side, so no addition waits for the one
/// before. `levels` holds `level^(4/3)` for every level the lines come to at `step`.
/// The scalar ORACLE for [`error_sum_avx`].
#[allow(clippy::inline_always)] // the kernels' last lines, with their table
#[inline(always)]
fn error_sum_scalar<const N: usize>(
    freq: &[f32],
    xrp: &[f64],
    step: f64,
    scale: f64,
    levels: &[f64; N],
) -> f64 {
    let error = |x: f32, p: f64| {
        let level = level_from(p * step) as usize;
        let d = f64::from(x.abs()) - levels[within::<N>(level)] * scale;
        d * d
    };
    let mut sums = [0f64; 4];
    let (x4, p4) = (freq.chunks_exact(4), xrp.chunks_exact(4));
    let mut rest = 0f64;
    for (x, p) in x4.remainder().iter().zip(p4.remainder()) {
        rest += error(*x, *p);
    }
    for (x, p) in x4.zip(p4) {
        for (sum, (x, p)) in sums.iter_mut().zip(x.iter().zip(p)) {
            *sum += error(*x, *p);
        }
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3]) + rest
}

/// AVX twin of [`error_sum_scalar`]: the same operations on four lines at once, the
/// table read one by one -- bit-identical.
///
/// # Safety
/// AVX must be available. All loads are from `chunks_exact(4)`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn error_sum_avx<const N: usize>(
    freq: &[f32],
    xrp: &[f64],
    step: f64,
    scale: f64,
    levels: &[f64; N],
) -> f64 {
    use std::arch::x86_64::*;
    let vstep = _mm256_set1_pd(step);
    let vscale = _mm256_set1_pd(scale);
    let (bias, zero, max, half) = (
        _mm256_set1_pd(QUANT_BIAS),
        _mm256_setzero_pd(),
        _mm256_set1_pd(f64::from(MAX_LEVEL)),
        _mm256_set1_pd(0.5),
    );
    let sign = _mm_set1_ps(-0.0);
    let mut sums = _mm256_setzero_pd();
    let (x4, p4) = (freq.chunks_exact(4), xrp.chunks_exact(4));
    let (rest_x, rest_p) = (x4.remainder(), p4.remainder());
    for (x, p) in x4.zip(p4) {
        // SAFETY: both chunks are four long.
        let (x, p) = unsafe { (_mm_loadu_ps(x.as_ptr()), _mm256_loadu_pd(p.as_ptr())) };
        let m = _mm256_sub_pd(_mm256_mul_pd(p, vstep), bias);
        let c = _mm256_min_pd(_mm256_max_pd(m, zero), max);
        let level = _mm256_cvttpd_epi32(_mm256_add_pd(c, half));
        let at = |i: i32| levels[within::<N>(i as u32 as usize)];
        let value = _mm256_set_pd(
            at(_mm_extract_epi32::<3>(level)),
            at(_mm_extract_epi32::<2>(level)),
            at(_mm_extract_epi32::<1>(level)),
            at(_mm_cvtsi128_si32(level)),
        );
        let x = _mm256_cvtps_pd(_mm_andnot_ps(sign, x));
        let d = _mm256_sub_pd(x, _mm256_mul_pd(value, vscale));
        sums = _mm256_add_pd(sums, _mm256_mul_pd(d, d));
    }
    let mut lanes = [0f64; 4];
    // SAFETY: four lanes into four.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), sums) };
    let rest = error_sum_scalar(rest_x, rest_p, step, scale, levels);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + rest
}

/// NEON twin of [`error_sum_scalar`]: the four sums as two f64x2 halves, the same
/// operations on four lines at once, the table read one by one -- bit-identical.
///
/// # Safety
/// NEON is baseline on AArch64. All loads are from `chunks_exact(4)`.
#[cfg(target_arch = "aarch64")]
unsafe fn error_sum_neon<const N: usize>(
    freq: &[f32],
    xrp: &[f64],
    step: f64,
    scale: f64,
    levels: &[f64; N],
) -> f64 {
    use std::arch::aarch64::*;
    let (x4, p4) = (freq.chunks_exact(4), xrp.chunks_exact(4));
    let (rest_x, rest_p) = (x4.remainder(), p4.remainder());
    // SAFETY: NEON is baseline on AArch64; both chunks are four long, and every
    // table index is clamped to `MAX_LEVEL`.
    let lanes = unsafe {
        let (vstep, vscale) = (vdupq_n_f64(step), vdupq_n_f64(scale));
        let (bias, zero, max, half) = (
            vdupq_n_f64(QUANT_BIAS),
            vdupq_n_f64(0.0),
            vdupq_n_f64(f64::from(MAX_LEVEL)),
            vdupq_n_f64(0.5),
        );
        let level = |p: float64x2_t| {
            let m = vsubq_f64(vmulq_f64(p, vstep), bias);
            vcvtq_s64_f64(vaddq_f64(vminq_f64(vmaxq_f64(m, zero), max), half))
        };
        let at = |i: i64| levels[within::<N>(i as usize)];
        let value = |l: int64x2_t| {
            let v = vdupq_n_f64(at(vgetq_lane_s64::<0>(l)));
            vsetq_lane_f64::<1>(at(vgetq_lane_s64::<1>(l)), v)
        };
        let (mut lo, mut hi) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
        for (x, p) in x4.zip(p4) {
            let (la, lb) = (
                level(vld1q_f64(p.as_ptr())),
                level(vld1q_f64(p.as_ptr().add(2))),
            );
            let x = vabsq_f32(vld1q_f32(x.as_ptr()));
            let (xa, xb) = (vcvt_f64_f32(vget_low_f32(x)), vcvt_high_f64_f32(x));
            let da = vsubq_f64(xa, vmulq_f64(value(la), vscale));
            let db = vsubq_f64(xb, vmulq_f64(value(lb), vscale));
            lo = vaddq_f64(lo, vmulq_f64(da, da));
            hi = vaddq_f64(hi, vmulq_f64(db, db));
        }
        [
            vgetq_lane_f64::<0>(lo),
            vgetq_lane_f64::<1>(lo),
            vgetq_lane_f64::<0>(hi),
            vgetq_lane_f64::<1>(hi),
        ]
    };
    let rest = error_sum_scalar(rest_x, rest_p, step, scale, levels);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + rest
}

/// wasm `simd128` twin of [`error_sum_neon`]: the four sums as two f64x2 halves,
/// the table read one by one -- bit-identical.
///
/// # Safety
/// `simd128` is a compile-time feature here. All loads are from `chunks_exact(4)`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn error_sum_wasm<const N: usize>(
    freq: &[f32],
    xrp: &[f64],
    step: f64,
    scale: f64,
    levels: &[f64; N],
) -> f64 {
    use std::arch::wasm32::*;
    let (x4, p4) = (freq.chunks_exact(4), xrp.chunks_exact(4));
    let (rest_x, rest_p) = (x4.remainder(), p4.remainder());
    let (vstep, vscale) = (f64x2_splat(step), f64x2_splat(scale));
    let (bias, zero, max, half) = (
        f64x2_splat(QUANT_BIAS),
        f64x2_splat(0.0),
        f64x2_splat(f64::from(MAX_LEVEL)),
        f64x2_splat(0.5),
    );
    let at = |i: i32| levels[within::<N>(i as usize)];
    let value = |p: v128| {
        let m = f64x2_sub(f64x2_mul(p, vstep), bias);
        let l = i32x4_trunc_sat_f64x2_zero(f64x2_add(f64x2_min(f64x2_max(m, zero), max), half));
        f64x2(
            at(i32x4_extract_lane::<0>(l)),
            at(i32x4_extract_lane::<1>(l)),
        )
    };
    let (mut lo, mut hi) = (f64x2_splat(0.0), f64x2_splat(0.0));
    for (x, p) in x4.zip(p4) {
        // SAFETY: both chunks are four long.
        let (x, pa, pb) = unsafe {
            (
                f32x4_abs(v128_load(x.as_ptr().cast())),
                v128_load(p.as_ptr().cast()),
                v128_load(p.as_ptr().add(2).cast()),
            )
        };
        let (xa, xb) = (
            f64x2_promote_low_f32x4(x),
            f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(x, x)),
        );
        let da = f64x2_sub(xa, f64x2_mul(value(pa), vscale));
        let db = f64x2_sub(xb, f64x2_mul(value(pb), vscale));
        lo = f64x2_add(lo, f64x2_mul(da, da));
        hi = f64x2_add(hi, f64x2_mul(db, db));
    }
    let lanes = [
        f64x2_extract_lane::<0>(lo),
        f64x2_extract_lane::<1>(lo),
        f64x2_extract_lane::<0>(hi),
        f64x2_extract_lane::<1>(hi),
    ];
    let rest = error_sum_scalar(rest_x, rest_p, step, scale, levels);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + rest
}

/// [`error_sum_scalar`] by this CPU's kernel.
#[inline]
fn error_sum<const N: usize>(
    freq: &[f32],
    xrp: &[f64],
    step: f64,
    scale: f64,
    levels: &[f64; N],
) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::isa::use_simd() {
        // SAFETY: `use_simd()` means AVX here.
        return unsafe { error_sum_avx(freq, xrp, step, scale, levels) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::decode::isa::use_simd() {
        // SAFETY: NEON is baseline on AArch64.
        return unsafe { error_sum_neon(freq, xrp, step, scale, levels) };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if crate::decode::isa::use_simd() {
        // SAFETY: `simd128` is enabled.
        return unsafe { error_sum_wasm(freq, xrp, step, scale, levels) };
    }
    error_sum_scalar(freq, xrp, step, scale, levels)
}

/// How fast noise rises with the gain, in powers of two: a step `d` makes noise
/// `d * d / 12`, and the power law gives a line of size `x` the step
/// `4/3 * 2^(3/16 gain) * x^(1/4)`.
const RISE: f32 = 0.375;

/// What the bands of a granule share: its largest `|x|^(3/4)` and the table for the
/// levels of all but the loudest and finest.
#[derive(Clone, Copy)]
struct Shared {
    peak: f64,
    low: &'static [f64; powers::LOW],
}

/// The noise one band makes, measured at a few gains and worked out between them.
///
/// To quantize a band at every gain in question costs more than the rest of the
/// encoder together, and tells little: the noise follows [`RISE`] closely while
/// steps are fine, and bends smoothly as lines start to fall to zero.
struct Noise<'a> {
    freq: &'a [f32],
    xrp: &'a [f64],
    shared: Shared,
    /// Gains measured, lowest first, and `log2` of the noise there.
    known: [(i32, f32); 16],
    count: usize,
}

impl<'a> Noise<'a> {
    fn new(freq: &'a [f32], xrp: &'a [f64], shared: Shared) -> Self {
        Self {
            freq,
            xrp,
            shared,
            known: [(0, 0.0); 16],
            count: 0,
        }
    }

    /// `log2` of the noise at `gain`, by quantizing there.
    #[inline]
    fn measure(&self, gain: i32) -> f32 {
        let g = gain.clamp(0, 255) as usize;
        let (step, scale) = (GAINS.0[g], GAINS.1[g]);
        let Shared { peak, low } = self.shared;
        // Rounding adds less than one.
        let top = peak * step + 1.0;
        let sum = if top < powers::LOW as f64 {
            error_sum(self.freq, self.xrp, step, scale, low)
        } else if top < powers::MID as f64 {
            error_sum(self.freq, self.xrp, step, scale, powers::mid())
        } else {
            error_sum(self.freq, self.xrp, step, scale, powers::all())
        };
        log2(sum as f32 + 1e-30)
    }

    /// The coarsest gain up to two past `about` that keeps the noise at or under
    /// `2^most`, by measuring; down to two before it. Where the lines happen to lie
    /// makes some gains cleaner than their neighbours, and this finds those.
    fn settle(&self, most: f32, about: i32, floor: i32) -> i32 {
        let known = &self.known[..self.count];
        for gain in (about - 1..=about + 2).rev() {
            let noise = known.iter().find(|k| k.0 == gain).map(|k| k.1);
            if (floor..=255).contains(&gain) && noise.unwrap_or_else(|| self.measure(gain)) <= most
            {
                return gain;
            }
        }
        (about - 2).max(floor)
    }

    /// The coarsest gain of at least `floor` that keeps the noise at or under
    /// `2^most`, to a step or so.
    fn coarsest(&mut self, most: f32, floor: i32) -> i32 {
        /// Gains this far from a measured one are worked out from it.
        const NEAR: f32 = 3.0;
        if self.count == 0 {
            // `4/27 * sum sqrt(x)`, the noise of fine steps at gain 210.
            let roots = sum_of(self.freq, |x| x.abs().sqrt());
            let first = 210.0 + (most - log2(4.0 / 27.0 * roots + 1e-30)) / RISE;
            let first = (first as i32).clamp(floor, 255);
            self.known[0] = (first, self.measure(first));
            self.count = 1;
        }
        loop {
            let known = &self.known[..self.count];
            let below = known.iter().rposition(|k| k.1 <= most).map(|i| known[i]);
            let over = known
                .iter()
                .find(|k| k.1 > most && below.is_none_or(|lo| k.0 > lo.0))
                .copied();
            // Between two measured gains, or on from the last.
            let (from, slope, room) = match (below, over) {
                (Some(lo), Some(hi)) => {
                    let wide = (hi.0 - lo.0) as f32;
                    (lo, (hi.1 - lo.1) / wide, wide)
                }
                (Some(from), None) | (None, Some(from)) => (from, RISE, f32::MAX),
                (None, None) => return floor,
            };
            let ahead = ((most - from.1) / slope.max(0.05)).clamp(-256.0, 256.0);
            let gain = (from.0 as f32 + ahead).floor() as i32;
            let gain = gain.clamp(floor, 255);
            let moved = (gain - from.0).abs() as f32;
            let near = moved <= NEAR || room - moved <= NEAR;
            if near || self.count == self.known.len() || known.iter().any(|k| k.0 == gain) {
                return gain;
            }
            let noise = self.measure(gain);
            let at = known.partition_point(|k| k.0 < gain);
            self.known.copy_within(at..self.count, at + 1);
            self.known[at] = (gain, noise);
            self.count += 1;
        }
    }
}

/// The part of a band's noise target that follows what it can hide; the rest
/// follows its own energy. Fitted.
const BY_MASK: f32 = 0.7;
/// The most noise an audible band may get, as a part of its energy, while there
/// are bits for that: with more, it drops out of some granules and comes back in
/// others, which is heard as warbling. Fitted.
const MOST_NOISE: f32 = 0.4;

/// **Shape the noise**: give every band the same distance between its noise and
/// what it can hide, and find by bisection the smallest distance that fits the
/// budget.
///
/// For one distance, each band takes the coarsest step that stays under its
/// target. The global gain then has to be within the scalefactors' reach of every
/// band's step, and the scalefactors make up the difference. `None` when nothing
/// fits, which only a budget of a few bits brings about.
///
/// The granule comes back with its big values split at the cheapest boundaries.
/// Tries are priced with the cheaper fixed split of [`super::huffman::select`].
fn shape(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    hidden: &[f32; 22],
    bit_budget: usize,
    block_type: BlockType,
    reach: Reach<'_>,
) -> Option<QuantizedGranule> {
    let (fixed, mut off_by) = match reach {
        Reach::At(d) => (Some(d), None),
        Reach::Search(off_by) => (None, Some(off_by)),
    };
    let off = crate::tables::sfb_long_offsets(header.sample_rate);
    let energy: [f32; 21] = std::array::from_fn(|b| {
        let lines = usize::from(off[b])..usize::from(off[b + 1]).min(GRANULE_LINES);
        sum_of(&freq[lines], |x| x * x)
    });
    let used = energy.map(|e| e > 1e-12);
    // In powers of two from here on: the target, and what a band has.
    let whole = energy.map(|e| log2(e + 1e-30));
    let target: [f32; 21] =
        std::array::from_fn(|b| BY_MASK * log2(hidden[b].max(1e-30)) + (1.0 - BY_MASK) * whole[b]);
    let peak = peak_of(xrp);
    let shared = Shared {
        peak,
        low: powers::low(),
    };
    let mut noise: [Noise; 21] = std::array::from_fn(|b| {
        let lines = usize::from(off[b])..usize::from(off[b + 1]).min(GRANULE_LINES);
        Noise::new(&freq[lines.clone()], &xrp[lines], shared)
    });
    let floor = unclipped_from(peak);

    // Bits for a distance before anything is quantized: half a bit a line for every
    // power of two its band has over its noise, and something for the sign and the
    // table. It only has to start the search near its end.
    let width: [f32; 21] = std::array::from_fn(|b| {
        if used[b] {
            f32::from(off[b + 1] - off[b])
        } else {
            0.0
        }
    });
    let room: [f32; 21] = std::array::from_fn(|b| whole[b] - target[b]);
    let bits_for = |far: i32| -> f32 {
        // Worked out side by side, then added in order.
        let mut bits = [0f32; 21];
        for ((bits, &width), &room) in bits.iter_mut().zip(&width).zip(&room) {
            let over = room - far as f32 * QUARTER_DB;
            *bits = width * (0.5 * over + 0.85).max(0.0);
        }
        bits.iter().sum()
    };
    let (mut near, mut far) = (NEAREST, FARTHEST);
    while near < far {
        let mid = (near + far).div_euclid(2);
        if bits_for(mid) <= bit_budget as f32 {
            far = mid;
        } else {
            near = mid + 1;
        }
    }
    let guess = near;
    let start = fixed.unwrap_or_else(|| guess + off_by.as_deref().copied().unwrap_or(0));

    // At low bitrates there may be no keeping every band: then the most masked
    // ones go.
    [crate::dmath::log2f(MOST_NOISE), f32::INFINITY]
        .into_iter()
        .find_map(|most| {
            let (mut near, mut far) = fixed.map_or((NEAREST, FARTHEST), |d| (d, d));
            let mut best = None;
            // The plan `best` was coded with.
            let mut kept: Option<Plan> = None;
            let mut settled = None;
            let mut mid = start;
            let mut last: Option<(i32, i32)> = None;
            let mut repeat: Repeat = None;
            // At a given distance (VBR) there is nothing to search for: the last
            // coding is the first, and what a try would code is only for when that
            // does not fit the granule's 4,095 bits.
            let mut untried = None;
            for tries in 0.. {
                if near > far {
                    break;
                }
                // Where the last try says the budget is met, or the middle once that
                // has had its chance.
                mid = if tries < 6 {
                    mid.clamp(near, far)
                } else {
                    (near + far).div_euclid(2)
                };
                // Whether any band would still take more noise at a greater distance.
                let mut gives = false;
                let allowed: [f32; 21] = std::array::from_fn(|b| {
                    let allowed = target[b] + mid as f32 * QUARTER_DB;
                    if target[b] < whole[b] && allowed > whole[b] + most {
                        return whole[b] + most;
                    }
                    gives |= used[b];
                    allowed
                });
                let want: [i32; 21] = std::array::from_fn(|b| {
                    if used[b] {
                        noise[b].coarsest(allowed[b], floor)
                    } else {
                        255
                    }
                });
                // Steps that differ often come to the global gain and scalefactors
                // of the try before, a fifth of the time at 128 kbps in stereo, and
                // those code to the same granule: that one is in `best` if it fit.
                let plan = plan_steps(&want, &used, floor);
                if fixed.is_some() {
                    settled = Some((want, allowed));
                    untried = Some(plan);
                    break;
                }
                let (granule, bits) = match repeat {
                    Some((_, bits)) if repeats(&repeat, &plan) => (None, bits),
                    _ => {
                        let granule = code(header, freq, xrp, &plan, block_type, Split::Fixed);
                        let bits = granule.as_ref().map(|(granule, bits)| {
                            // In 32 bits, for as many lanes as the lines have.
                            let coded = granule.coeffs.iter();
                            let coded = coded.fold(0u32, |n, &c| n + u32::from(c != 0));
                            (*bits, coded as usize)
                        });
                        (granule, bits)
                    }
                };
                repeat = Some((plan, bits));
                // A line that is coded at all costs a bit more for every 6 dB, so this
                // many bits a quarter of a decibel -- or what the last two tries say.
                let (over, coded) = bits.map_or((576, 96), |(bits, coded)| {
                    (bits as i32 - bit_budget as i32, coded.max(24) as i32)
                });
                let expected = coded as f32 / 24.0;
                let slope = match last {
                    Some((at, then)) if at != mid => {
                        let seen = (then - over) as f32 / (mid - at) as f32;
                        seen.clamp(expected / 3.0, expected * 3.0)
                    }
                    _ => expected,
                };
                last = Some((mid, over));
                let step = (over as f32 / slope).ceil() as i32;
                if over <= 0 {
                    if let Some((granule, _)) = granule {
                        best = Some(granule);
                        kept = Some(plan);
                    }
                    settled = Some((want, allowed));
                    if let Some(off_by) = off_by.as_deref_mut() {
                        *off_by = mid - guess;
                    }
                    // The next granule gets what this one leaves, so a little does not
                    // matter.
                    if step >= 0 || -over * 32 <= bit_budget as i32 {
                        break;
                    }
                    far = mid - 1;
                } else {
                    if !gives {
                        break; // no distance saves another bit
                    }
                    near = mid + 1;
                }
                mid += step;
            }
            // The search went by estimates; now each band's step to the gain.
            let (about, allowed) = settled?;
            let want: [i32; 21] = std::array::from_fn(|b| {
                if used[b] {
                    noise[b].settle(allowed[b], about[b], floor)
                } else {
                    about[b]
                }
            });
            let plan = plan_steps(&want, &used, floor);
            // Coding the plan of `best` again would give `best`.
            if kept != Some(plan) {
                match code(header, freq, xrp, &plan, block_type, Split::Cheapest) {
                    Some((granule, bits)) if bits <= bit_budget => return Some(granule),
                    _ => {}
                }
            }
            if let Some(plan) = untried {
                return code(header, freq, xrp, &plan, block_type, Split::Cheapest)
                    .filter(|&(_, bits)| bits <= bit_budget)
                    .map(|(granule, _)| granule);
            }
            best.map(|mut granule| {
                super::huffman::resplit(header, &mut granule);
                granule
            })
        })
}

/// How [`shape`] picks the distance between each band's noise and what it can
/// hide: at a given distance, or by searching for the smallest that fits the
/// budget, starting from how far off the previous granule's first guess was.
enum Reach<'a> {
    At(i32),
    Search(&'a mut i32),
}

/// A quarter of a decibel, the unit of noise-to-mask distances, in powers of two.
const QUARTER_DB: f32 = 0.025 * std::f32::consts::LOG2_10;
/// The least and the greatest distance.
const NEAREST: i32 = -120;
const FARTHEST: i32 = 240;

/// The global gain and the scalefactors a granule is coded with.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Plan {
    gain: i32,
    sf: [u8; 22],
    doubled: bool,
}

/// The last try's plan in [`shape`], with the bits and non-zero lines it coded
/// to, `None` for those if a line would clip.
type Repeat = Option<(Plan, Option<(usize, usize)>)>;

/// Whether `plan` is the last try's, so codes to what that one did.
fn repeats(repeat: &Repeat, plan: &Plan) -> bool {
    repeat.is_some_and(|(before, _)| before == *plan)
}

/// The global gain and scalefactors that give the bands gains as near to `want`
/// as one global gain and the scalefactors allow, never coarser than `want`
/// unless out of reach.
fn plan_steps(want: &[i32; 21], used: &[bool; 21], floor: i32) -> Plan {
    let top = (0..21).filter(|&b| used[b]).map(|b| want[b]).max();
    let top = top.unwrap_or(255);
    // A scalefactor is worth two gain steps, or four with `scalefac_scale`: a shift
    // of 1 or 2.
    let plan = |shift: u32| {
        let mut reach = i32::MAX;
        for (&want, &most) in want.iter().zip(&MOST_SF) {
            reach = reach.min(want + (most << shift));
        }
        let gain = top.min(reach).max(floor);
        let mut sf = [0u8; 22];
        for ((sf, &want), &most) in sf.iter_mut().zip(want).zip(&MOST_SF) {
            // Rounded up, so that no band is coarser than it wants.
            let steps = ((gain - want).max(0) + (1 << shift) - 1) >> shift;
            *sf = steps.min(most) as u8;
        }
        (gain, sf)
    };
    let (mut gain, mut sf) = plan(1);
    let mut doubled = false;
    if gain < top {
        let wide = plan(2);
        if wide.0 > gain {
            (gain, sf) = wide;
            doubled = true;
        }
    }
    Plan { gain, sf, doubled }
}

/// How [`code`] splits the big values into regions.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Split {
    /// Where [`super::huffman::select`] puts the boundaries.
    Fixed,
    /// Where they cost the least.
    Cheapest,
}

/// The granule `plan` codes, and its bits, those of the fixed split either way.
/// `None` if a line would clip.
fn code(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    xrp: &[f64; GRANULE_LINES],
    plan: &Plan,
    block_type: BlockType,
    split: Split,
) -> Option<(QuantizedGranule, usize)> {
    let Plan { gain, sf, doubled } = *plan;
    let (compress, sf_bits) = choose_compress(&sf);
    let steps = sf.map(|v| v << u8::from(doubled));
    let mut coeffs = [0i32; GRANULE_LINES];
    quantize_into(header, freq, xrp, gain, &steps, &mut coeffs);
    // No early exit, so it vectorizes: a clip is rare.
    if coeffs
        .iter()
        .fold(false, |clips, c| clips | (c.abs() > MAX_UNCLIPPED))
    {
        return None;
    }
    let (mut side, bits) = match split {
        Split::Fixed => huff_cost(header, &coeffs, block_type),
        Split::Cheapest => super::huffman::select_split(header, &coeffs, block_type),
    };
    side.global_gain = gain as u8;
    side.scalefac_compress = compress;
    side.scalefac_scale = doubled;
    let mut scalefactors = [0u8; 39];
    scalefactors[..22].copy_from_slice(&sf);
    let granule = QuantizedGranule {
        coeffs,
        side,
        scalefactors,
    };
    Some((granule, bits + sf_bits))
}

/// Smallest gain whose flat-scalefactor quantization doesn't clip — the finest
/// representable step for this spectrum.
pub(super) fn nonclip_floor(xrp: &[f64; GRANULE_LINES]) -> i32 {
    // Levels rise with `|x|`, so the loudest line decides.
    unclipped_from(peak_of(xrp))
}

/// The largest of `xrp`.
fn peak_of(xrp: &[f64; GRANULE_LINES]) -> f64 {
    let mut peaks = [0f64; 8];
    for chunk in xrp.chunks_exact(8) {
        for (peak, &x) in peaks.iter_mut().zip(chunk) {
            *peak = if x > *peak { x } else { *peak };
        }
    }
    peaks.into_iter().fold(0.0, f64::max)
}

/// [`nonclip_floor`] of a spectrum whose largest `|x|^(3/4)` is `peak`.
fn unclipped_from(peak: f64) -> i32 {
    let steps = &GAINS.0;
    let clips = |s: &f64| level_from(peak * s) > MAX_UNCLIPPED;
    steps.partition_point(clips).min(255) as i32
}

/// **R2 (VBR)** — quantize to a *quality* target instead of a bit budget. Picks the
/// coarsest gain whose peak noise-to-mask ratio stays under `target_nmr` (fewest
/// bits that still meet quality), never finer than the no-clip floor, then shapes
/// scalefactors under the threshold. The resulting bit count — and hence the
/// frame's bitrate — varies with content.
pub fn loops_vbr(
    header: &FrameHeader,
    freq: &[f32; GRANULE_LINES],
    psy: &PsyResult,
    target_nmr: f32,
    block_type: BlockType,
) -> QuantizedGranule {
    let flat = [0u8; 22];
    let xrp = xrpow(freq);
    // Put the thresholds in the SAME domain as the noise before comparing them.
    //
    // `psy.thresholds` are FFT power-spectrum energies (windowed, 1024-point);
    // `band_noise` measures in the MDCT domain (576 lines, different
    // normalisation). On real content the two scales differ by ~10^4, which made
    // every absolute test pass: `peak(255)` — the COARSEST possible quantization,
    // where nearly everything rounds to zero — read 2.5e-4 against a target of
    // 1.0, so the search saturated at gain 255 for 97.5% of granules and VBR
    // emitted ~39 kbps at every `-q:a`. Rescaling by the ratio of total energies
    // is self-calibrating: no magic constant, and it tracks the content.
    let mdct_energy: f32 = freq.iter().map(|x| x * x).sum();
    let domain_scale = if psy.signal_energy > 1e-20 && mdct_energy > 1e-20 {
        mdct_energy / psy.signal_energy
    } else {
        1.0
    };
    let peak = |g: i32| {
        let coeffs = quantize_with_sf(header, freq, &xrp, g, &flat);
        let noise = band_noise(header, freq, &coeffs, g, &flat);
        noise
            .iter()
            .enumerate()
            .map(|(b, &n)| n / (psy.thresholds[b] * domain_scale).max(1e-20))
            .fold(0f32, f32::max)
    };
    // Largest gain (coarsest → fewest bits) whose peak NMR meets the target.
    let (mut lo, mut hi) = (0i32, 255i32);
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if peak(mid) <= target_nmr {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let floor = nonclip_floor(&xrp);
    let gain = lo.max(floor);

    // Distortion loop at the fixed gain: raise the worst over-threshold band.
    let mut sf = [0u8; 22];
    for _ in 0..MAX_OUTER {
        let coeffs = quantize_with_sf(header, freq, &xrp, gain, &sf);
        let noise = band_noise(header, freq, &coeffs, gain, &sf);
        let mut worst = None;
        let mut worst_nmr = f32::NEG_INFINITY;
        for (b, &n) in noise.iter().enumerate() {
            // Same domain correction as the gain search above — an absolute
            // "is this band over threshold?" test needs the scaled threshold.
            let thr = (psy.thresholds[b] * domain_scale).max(1e-20);
            let nmr = n / thr;
            if n > thr && nmr > worst_nmr && sf[b] >= max_sf(b) && sf[b] < MAX_SF {
                // The pre-fix guard would have amplified here and the serializer
                // would have truncated the value.
                super::prof::SF_OVERFLOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if n > thr && sf[b] < max_sf(b) && nmr > worst_nmr {
                worst_nmr = nmr;
                worst = Some(b);
            }
        }
        match worst {
            Some(b) => sf[b] += 1,
            None => break,
        }
    }

    let coeffs = quantize_with_sf(header, freq, &xrp, gain, &sf);
    let (compress, _) = choose_compress(&sf);
    let (mut side, _) = super::huffman::select(header, &coeffs, block_type);
    side.global_gain = gain as u8;
    side.scalefac_compress = compress;
    let mut scalefactors = [0u8; 39];
    scalefactors[..22].copy_from_slice(&sf);
    QuantizedGranule {
        coeffs,
        side,
        scalefactors,
    }
}

#[cfg(test)]
mod c2_tests {
    use super::*;
    use crate::decode::scalefactors::ScaleFactors;
    use crate::frame::ChannelMode;
    use crate::header::MpegVersion;

    fn hdr() -> FrameHeader {
        FrameHeader {
            version: MpegVersion::V1,
            crc_protected: false,
            bitrate_kbps: 128,
            sample_rate: 44100,
            padding: false,
            channel_mode: ChannelMode::Mono,
            copyright: false,
            original: true,
            emphasis: 0,
        }
    }

    /// A try is coded again unless its plan is the last one's in every field
    /// that changes the granule: the gain, each scalefactor and `doubled`.
    #[test]
    fn a_try_is_reused_only_when_every_field_of_its_plan_repeats() {
        let header = hdr();
        let freq: [f32; GRANULE_LINES] = std::array::from_fn(|i| {
            if i < 400 {
                0.3 * ((i as f32) * 0.37).sin()
            } else {
                0.0
            }
        });
        let xrp = xrpow(&freq);
        let mut sf = [0u8; 22];
        sf[3] = 2;
        sf[10] = 1;
        let plan = Plan {
            gain: 150,
            sf,
            doubled: false,
        };
        let coded = |p: &Plan| {
            code(&header, &freq, &xrp, p, BlockType::Long, Split::Fixed)
                .map(|(g, bits)| (g.coeffs, bits))
        };
        let memo = Some((plan, Some((1, 2))));
        assert!(repeats(&memo, &plan));
        let mut other_sf = sf;
        other_sf[3] = 1;
        for other in [
            Plan { gain: 151, ..plan },
            Plan {
                sf: other_sf,
                ..plan
            },
            Plan {
                doubled: true,
                ..plan
            },
        ] {
            assert!(
                coded(&other) != coded(&plan),
                "a field that changes nothing"
            );
            assert!(!repeats(&memo, &other));
        }
        assert!(!repeats(&None, &plan));
    }

    /// A1 invariant: quantizing via the precomputed `|freq|^(3/4)` table must
    /// reproduce the per-line `powf` reference. The two differ only by last-ULP
    /// float rounding, so we allow an off-by-one at a quantization boundary but
    /// require it to be vanishingly rare (the byte-identical-output gate is the
    /// real proof; this catches any systematic error).
    #[test]
    fn xrpow_path_matches_powf_reference() {
        let header = hdr();
        let mut s = 0xABCD_1234u32;
        let mut total = 0usize;
        let mut diffs = 0usize;
        for trial in 0..40 {
            let mut freq = [0f32; GRANULE_LINES];
            for f in &mut freq {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // magnitudes spanning the quantizer's working range
                *f = ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * 1000.0;
            }
            let xrp = xrpow(&freq);
            let off = crate::tables::sfb_long_offsets(header.sample_rate);
            for &gain in &[120i32, 180, 210, 230] {
                let mut sf = [0u8; 22];
                for (b, sfb) in sf.iter_mut().enumerate() {
                    *sfb = ((trial + b) % 4) as u8;
                }
                let got = quantize_with_sf(&header, &freq, &xrp, gain, &sf);
                // Reference: the original per-line powf path.
                let base = -0.25 * f64::from(gain - 210);
                for b in 0..22 {
                    let sv = f64::from(if b < 21 { sf[b] } else { 0 });
                    let scale_inv = 2f64.powf(base + SF_MULT * sv);
                    let (lo, hi) = (off[b] as usize, (off[b + 1] as usize).min(GRANULE_LINES));
                    for i in lo..hi {
                        let mag = quantize_level(f64::from(freq[i].abs()) * scale_inv);
                        let want = if freq[i] < 0.0 { -mag } else { mag };
                        total += 1;
                        if got[i] != want {
                            assert!(
                                (got[i] - want).abs() <= 1,
                                "line {i}: table {} vs powf {want} (gain {gain})",
                                got[i]
                            );
                            diffs += 1;
                        }
                    }
                }
            }
        }
        // Expect near-perfect agreement: well under 0.1% of lines may ULP-flip.
        assert!(
            diffs * 1000 < total,
            "too many xrpow/powf mismatches: {diffs}/{total}"
        );
        eprintln!("[A1] xrpow vs powf: {diffs}/{total} off-by-one (ULP) lines");
    }

    #[test]
    fn spectrum_roundtrip_through_quantizer() {
        // A small synthetic spectrum: quantize then requantize should recover it.
        let header = hdr();
        let mut freq = [0f32; GRANULE_LINES];
        freq[40] = 5.0;
        freq[41] = -3.0;
        freq[100] = 1.2;
        freq[200] = 0.6;

        let psy = PsyResult::default();
        let q = loops(&header, &freq, &psy, 100_000, BlockType::Long); // generous → fine gain
        eprintln!(
            "[C2dbg] gain={} part2_3={} nz_coeffs={}",
            q.side.global_gain,
            q.side.part2_3_length,
            q.coeffs.iter().filter(|&&c| c != 0).count()
        );

        // Requantize the way the decoder does, with the granule's scalefactors.
        let mut sf = ScaleFactors::default();
        sf.long.copy_from_slice(&q.scalefactors[..22]);
        let mut out = [0f32; GRANULE_LINES];
        let nz = q.coeffs.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
        crate::decode::requantize::apply(&header, &q.side, &sf, &q.coeffs, nz, &mut out);

        let mut maxerr = 0f32;
        for i in 0..GRANULE_LINES {
            maxerr = maxerr.max((out[i] - freq[i]).abs());
        }
        eprintln!(
            "[C2dbg] requant maxerr={maxerr} out[40]={} out[41]={}",
            out[40], out[41]
        );
        assert!(maxerr < 0.2, "spectrum round-trip error {maxerr}");
    }
}

#[cfg(test)]
mod q6_tests {
    use super::*;
    use crate::frame::{BlockType, ChannelMode, GranuleSideInfo};
    use crate::header::MpegVersion;

    fn hdr() -> FrameHeader {
        FrameHeader {
            version: MpegVersion::V1,
            crc_protected: false,
            bitrate_kbps: 128,
            sample_rate: 44100,
            padding: false,
            channel_mode: ChannelMode::Mono,
            copyright: false,
            original: true,
            emphasis: 0,
        }
    }

    #[test]
    fn silence_is_what_the_searches_make_of_it() {
        let mut freq = [0f32; GRANULE_LINES];
        freq[7] = -0.0;
        let mut case = 0;
        for (version, sample_rate) in [
            (crate::header::MpegVersion::V1, 44_100),
            (crate::header::MpegVersion::V1, 32_000),
            (crate::header::MpegVersion::V2, 24_000),
        ] {
            let header = FrameHeader {
                version,
                sample_rate,
                ..hdr()
            };
            for block_type in [BlockType::Long, BlockType::Start, BlockType::Stop] {
                for budget in [0, 1, 40, 700, 4095] {
                    for off in [-300, -7, 0, 7, 90, 400] {
                        for distance in [None, Some(-20), Some(60)] {
                            for hidden in [1e-9, 1.0] {
                                // Miri interprets every search, so it takes one case in
                                // 97: a prime, so that every value above gets its turn.
                                case += 1;
                                if cfg!(miri) && case % 97 != 0 {
                                    continue;
                                }
                                let psy = PsyResult {
                                    block_type,
                                    thresholds: [hidden; 22],
                                    perceptual_entropy: 0.0,
                                    signal_energy: 0.0,
                                };
                                let (mut a, mut b) = (off, off);
                                let want = loops_over(
                                    &header, &freq, &psy, budget, block_type, &mut a, distance,
                                );
                                let got = loops_from(
                                    &header, &freq, &psy, budget, block_type, &mut b, distance,
                                );
                                let what = format!(
                                    "{sample_rate} Hz {block_type:?} {budget} {off} {distance:?}"
                                );
                                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{what}");
                                assert_eq!(a, b, "{what}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Peak noise-to-mask ratio (dB) of a granule under `thresholds`.
    fn peak_nmr_db(
        header: &FrameHeader,
        freq: &[f32; GRANULE_LINES],
        g: &QuantizedGranule,
        thresholds: &[f32; 22],
    ) -> f32 {
        let mut sf = [0u8; 22];
        for (steps, v) in sf.iter_mut().zip(&g.scalefactors) {
            *steps = v << u8::from(g.side.scalefac_scale);
        }
        let noise = band_noise(header, freq, &g.coeffs, i32::from(g.side.global_gain), &sf);
        let mut peak = f32::NEG_INFINITY;
        for (b, &n) in noise.iter().enumerate() {
            peak = peak.max(10.0 * (n / thresholds[b].max(1e-20)).log10());
        }
        peak
    }

    #[test]
    fn distortion_loop_beats_flat_on_a_complex_signal() {
        // Two tones in different critical bands → low-masking bands sit next to
        // high-masking ones, so shaping noise to the threshold helps.
        let header = hdr();
        let sr = 44100.0;
        let pcm: Vec<f32> = (0..1152)
            .map(|i| {
                let t = i as f32 / sr;
                0.35 * (2.0 * std::f32::consts::PI * 600.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 5200.0 * t).sin()
            })
            .collect();

        let psy = super::super::psychoacoustic::analyze(&pcm, 44100);

        // Forward path to the MDCT spectrum.
        let mut fifo = [0f32; 512];
        let sub = super::super::filterbank::analyze(&pcm, &mut fifo);
        let mut overlap = [0f32; GRANULE_LINES];
        let mut freq = super::super::mdct::forward(&sub, BlockType::Long, &mut overlap);
        super::super::antialias::expand(&GranuleSideInfo::default(), &mut freq);

        let budget = 1600;
        let shaped = loops(&header, &freq, &psy, budget, BlockType::Long);
        let plain = flat(&header, &freq, &xrpow(&freq), budget, BlockType::Long);

        let nmr_shaped = peak_nmr_db(&header, &freq, &shaped, &psy.thresholds);
        let nmr_plain = peak_nmr_db(&header, &freq, &plain, &psy.thresholds);
        eprintln!("[Q6] peak NMR: shaped {nmr_shaped:.1} dB vs flat {nmr_plain:.1} dB");
        assert!(
            nmr_shaped <= nmr_plain + 0.01,
            "psymodel shaping must not worsen peak NMR: {nmr_shaped} vs {nmr_plain}"
        );
    }
}

#[cfg(test)]
mod n4_tests {
    use super::*;

    #[test]
    fn requant_magnitude_matches_power_law() {
        for level in [0, 1, 2, 3, 17, 255, 1024, MAX_LEVEL] {
            let expect = f64::from(level).powf(4.0 / 3.0);
            assert!((requant_magnitude(level) - expect).abs() < 1e-9);
        }
        // Sign is carried separately, so the magnitude ignores it.
        assert_eq!(requant_magnitude(-3), requant_magnitude(3));
    }

    #[test]
    fn forward_inverse_round_trip_on_the_lattice() {
        // The verification gate: every representable level survives
        // requantize → quantize unchanged. If the BIAS or the power law were
        // wrong, some level would round to a neighbour.
        for level in 0..=MAX_LEVEL {
            let xr = requant_magnitude(level);
            assert_eq!(
                quantize_level(xr),
                level,
                "round-trip failed at level {level} (xr={xr})"
            );
        }
    }

    #[test]
    fn quantizer_clamps_and_zeroes() {
        assert_eq!(quantize_level(0.0), 0);
        // A value just below 1^(4/3) still rounds to 0 (below the first lattice
        // point, the bias pulls it under 0.5).
        assert_eq!(quantize_level(0.3), 0);
        // Saturates at MAX_LEVEL rather than overflowing.
        assert_eq!(quantize_level(1.0e9), MAX_LEVEL);
    }

    /// C gate: the branchless `level_from` must equal the original guarded form
    /// for every input, including the boundaries (≤0, the rounding seam, and the
    /// saturation knee) — a wide dense sweep plus the exact lattice midpoints.
    /// The SIMD quantizer must be BIT-identical to the scalar oracle -- including
    /// at the rounding seams (exact half-integer + bias), past saturation, at zero
    /// and below the bias, and for `-0.0` frequencies (which keep a positive sign).
    #[test]
    fn quantize_lines_simd_matches_scalar() {
        if !crate::decode::isa::simd_available() {
            eprintln!("no SIMD twin on this host - scalar path only, gate skipped");
            return;
        }
        let mut st = 0x6C07_8965u32;
        let mut r = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st
        };
        for &rate in &[44100u32, 32000, 22050, 8000] {
            let off = crate::tables::sfb_long_offsets(rate);
            for trial in 0..64 {
                let mut freq = [0f32; GRANULE_LINES];
                let mut xrp = [0f64; GRANULE_LINES];
                for i in 0..GRANULE_LINES {
                    let k = r();
                    freq[i] = match k % 7 {
                        0 => -0.0,
                        1 => 0.0,
                        _ => ((k >> 3) as f32 / 2.0e8) - 10.0,
                    };
                    xrp[i] = match (k >> 8) % 5 {
                        0 => f64::from(k % 9000) + 0.5 + QUANT_BIAS, // a rounding seam
                        1 => 1.0e9,                                  // past saturation
                        2 => 0.0,
                        _ => f64::from(k >> 4) / 1.0e5,
                    };
                }
                let mut steps = [0f64; 22];
                for s in &mut steps {
                    *s = [1.0, 0.5, 2.0, 0.123_456_7][(r() % 4) as usize];
                }
                let (mut a, mut b) = ([0i32; GRANULE_LINES], [0i32; GRANULE_LINES]);
                quantize_lines_scalar(off, &steps, &freq, &xrp, &mut a);
                // SAFETY: gated on simd_available(); off spans 0..576.
                unsafe { quantize_lines_simd(off, &steps, &freq, &xrp, &mut b) };
                assert_eq!(
                    a, b,
                    "quantizer SIMD/scalar mismatch at rate {rate} trial {trial}"
                );
            }
        }
    }

    /// Every band length there is, at gains from silence to clipping.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn error_sum_avx_matches_scalar() {
        if !crate::decode::isa::simd_available() {
            eprintln!("no AVX on this host, gate skipped");
            return;
        }
        let mut st = 0x1234_5677u32;
        let freq: [f32; GRANULE_LINES] = std::array::from_fn(|i| {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = (st >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
            if i % 11 == 0 {
                -0.0
            } else {
                x * 10f32.powi((i % 7) as i32 - 5)
            }
        });
        let xrp = xrpow(&freq);
        for len in 0..80 {
            for g in (0..256).step_by(5) {
                let (step, scale) = (GAINS.0[g], GAINS.1[g]);
                let from = len * 3;
                let (x, p) = (&freq[from..from + len], &xrp[from..from + len]);
                let plain = error_sum_scalar(x, p, step, scale, powers::all());
                // SAFETY: gated on AVX above.
                let wide = unsafe { error_sum_avx(x, p, step, scale, powers::all()) };
                assert_eq!(plain.to_bits(), wide.to_bits(), "{len} lines at gain {g}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    use super::error_sum_neon as error_sum_vector;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    use super::error_sum_wasm as error_sum_vector;

    /// Every band length there is, at gains from silence to clipping, then
    /// lengths up to a whole granule over hostile lines: signed zeros,
    /// denormals, `f32::MAX`, infinities and NaN.
    #[test]
    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    fn error_sum_vector_matches_scalar() {
        let mut st = 0x1234_5677u32;
        let freq: [f32; GRANULE_LINES] = std::array::from_fn(|i| {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let x = (st >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
            if i % 11 == 0 {
                -0.0
            } else {
                x * 10f32.powi((i % 7) as i32 - 5)
            }
        });
        let xrp = xrpow(&freq);
        for len in 0..80 {
            for g in (0..256).step_by(5) {
                let (step, scale) = (GAINS.0[g], GAINS.1[g]);
                let from = len * 3;
                let (x, p) = (&freq[from..from + len], &xrp[from..from + len]);
                let plain = error_sum_scalar(x, p, step, scale, powers::all());
                // SAFETY: this arch's SIMD is a compile-time baseline.
                let wide = unsafe { error_sum_vector(x, p, step, scale, powers::all()) };
                assert_eq!(plain.to_bits(), wide.to_bits(), "{len} lines at gain {g}");
            }
        }
        let mut st = 0x9e37_79b9u32;
        let mut r = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st
        };
        for trial in 0..256 {
            let freq: [f32; GRANULE_LINES] = std::array::from_fn(|_| {
                let k = r();
                match k % 12 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => f32::from_bits(k >> 9),
                    3 => f32::INFINITY,
                    4 => f32::NEG_INFINITY,
                    5 if trial % 4 == 0 => f32::NAN,
                    6 => f32::MAX,
                    7 => -f32::MAX,
                    _ => ((k >> 3) as f32 / 2.0e5) - 10_000.0,
                }
            });
            let xrp = xrpow(&freq);
            for len in [0, 1, 2, 3, 4, 5, 7, 8, 13, 31, 64, 191, 418, 575, 576] {
                let from = r() as usize % (GRANULE_LINES - len + 1);
                let g = (r() % 256) as usize;
                let (step, scale) = (GAINS.0[g], GAINS.1[g]);
                let (x, p) = (&freq[from..from + len], &xrp[from..from + len]);
                let plain = error_sum_scalar(x, p, step, scale, powers::all());
                // SAFETY: this arch's SIMD is a compile-time baseline.
                let wide = unsafe { error_sum_vector(x, p, step, scale, powers::all()) };
                assert!(
                    plain.to_bits() == wide.to_bits() || (plain.is_nan() && wide.is_nan()),
                    "trial {trial}: {len} lines at gain {g}: {plain:e} vs {wide:e}"
                );
            }
        }
    }

    /// The SIMD quantizer at steps no real gain reaches -- zero, denormal, huge
    /// and infinite (so `0 * inf` is NaN) -- over hostile lines.
    #[test]
    fn quantize_lines_simd_matches_scalar_at_extreme_steps() {
        if !crate::decode::isa::simd_available() {
            eprintln!("no SIMD twin on this host - scalar path only, gate skipped");
            return;
        }
        let mut st = 0x2545_f491u32;
        let mut r = move || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st
        };
        let off = crate::tables::sfb_long_offsets(44100);
        for trial in 0..128 {
            let freq: [f32; GRANULE_LINES] = std::array::from_fn(|_| {
                let k = r();
                match k % 8 {
                    0 => -0.0,
                    1 => f32::from_bits(k >> 9),
                    2 => f32::INFINITY,
                    3 => -f32::MAX,
                    4 => f32::NAN,
                    _ => ((k >> 3) as f32 / 2.0e5) - 10_000.0,
                }
            });
            let xrp = xrpow(&freq);
            let mut steps = [0f64; 22];
            for s in &mut steps {
                *s = [1.0e300, 0.0, 1.0e-310, f64::INFINITY, 0.5][(r() % 5) as usize];
            }
            let (mut a, mut b) = ([0i32; GRANULE_LINES], [0i32; GRANULE_LINES]);
            quantize_lines_scalar(off, &steps, &freq, &xrp, &mut a);
            // SAFETY: gated on simd_available(); off spans 0..576.
            unsafe { quantize_lines_simd(off, &steps, &freq, &xrp, &mut b) };
            assert_eq!(a, b, "trial {trial}");
        }
    }

    #[test]
    fn level_from_matches_guarded() {
        // The reference: the pre-optimisation guarded implementation.
        let guarded = |powered: f64| -> i32 {
            let m = powered - QUANT_BIAS;
            if m <= 0.0 {
                0
            } else {
                (m.round() as i32).clamp(0, MAX_LEVEL)
            }
        };
        // Dense sweep across the working range and a bit past saturation.
        let mut p = -1.0f64;
        // A float-stepped sweep is the point here (it lands near many rounding seams).
        #[allow(clippy::while_float)]
        while p < 9000.0 {
            assert_eq!(level_from(p), guarded(p), "level_from mismatch at {p}");
            p += 0.013; // irrational-ish step to land near many rounding seams
        }
        // Exact half-integer + bias midpoints (the rounding boundary itself).
        for n in 0..50 {
            let mid = f64::from(n) + 0.5 + QUANT_BIAS;
            assert_eq!(level_from(mid), guarded(mid), "midpoint {mid}");
        }
        // Extremes.
        for &p in &[f64::from(0), 1e9, f64::from(MAX_LEVEL) + 5.0] {
            assert_eq!(level_from(p), guarded(p));
        }
    }
}

#[cfg(test)]
mod sf_range_tests {
    use super::*;

    /// Every scalefactor the loops can produce must be representable.
    ///
    /// `scalefac_compress` gives bands 11..20 only `slen2` bits, and the MPEG-1
    /// table stops at `slen2 = 3` — so 7 is the ceiling there, not `MAX_SF`. The
    /// old guard used `MAX_SF` for every band; `choose_compress` then found no
    /// covering entry and the serializer truncated the value, which the decoder
    /// read as a scalefactor up to 16x too small (one granule of near-full-scale
    /// garbage). This pins the ceiling per band group.
    #[test]
    fn max_sf_is_representable_for_every_band() {
        for b in 0..21 {
            let mut sf = [0u8; 22];
            sf[b] = max_sf(b);
            let (idx, _bits) = choose_compress(&sf);
            let (slen1, slen2) = crate::tables::SCALEFAC_COMPRESS_V1[idx as usize];
            let slen = if b < 11 { slen1 } else { slen2 };
            let representable = if slen == 0 { 0 } else { (1u16 << slen) - 1 };
            assert!(
                u16::from(sf[b]) <= representable,
                "band {b}: sf {} needs more than slen {slen} ({representable} max)",
                sf[b]
            );
        }
    }

    /// The high group really is the tighter one — a regression guard on the table
    /// itself, so a future table edit cannot quietly widen the ceiling.
    #[test]
    fn high_band_ceiling_is_seven() {
        assert_eq!(max_sf(0), 15);
        assert_eq!(max_sf(10), 15);
        assert_eq!(max_sf(11), 7);
        assert_eq!(max_sf(20), 7);
        let max_slen2 = crate::tables::SCALEFAC_COMPRESS_V1
            .iter()
            .map(|&(_, s2)| s2)
            .max()
            .unwrap();
        assert_eq!(max_slen2, 3, "slen2 ceiling moved; revisit max_sf()");
    }

    /// A granule whose bands fall by 3 dB each, with noise-like lines.
    fn falling() -> ([f32; GRANULE_LINES], [f32; 22]) {
        let off = crate::tables::sfb_long_offsets(44_100);
        let mut seed = 77u32;
        let mut freq = [0f32; GRANULE_LINES];
        let mut hidden = [0f32; 22];
        for b in 0..22 {
            let level = 0.5 * 10f32.powf(-0.15 * b as f32);
            for x in &mut freq[usize::from(off[b])..usize::from(off[b + 1])] {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *x = ((seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * level;
            }
            let lines = f32::from(off[b + 1] - off[b]);
            // Every other band hides ten times as much.
            hidden[b] = lines * level * level * if b % 2 == 0 { 0.003 } else { 0.03 };
        }
        (freq, hidden)
    }

    /// The noise a decoder would hear in each band.
    fn heard(header: &FrameHeader, freq: &[f32; GRANULE_LINES], q: &QuantizedGranule) -> [f32; 21] {
        let off = crate::tables::sfb_long_offsets(header.sample_rate);
        std::array::from_fn(|b| {
            let steps = i32::from(q.scalefactors[b]) << u8::from(q.side.scalefac_scale);
            let scale =
                2f64.powf(0.25 * f64::from(i32::from(q.side.global_gain) - 210 - 2 * steps));
            (usize::from(off[b])..usize::from(off[b + 1]))
                .map(|i| {
                    let level = f64::from(q.coeffs[i].signum()) * requant_magnitude(q.coeffs[i]);
                    (f64::from(freq[i]) - level * scale).powi(2) as f32
                })
                .sum()
        })
    }

    #[test]
    fn shaping_puts_the_noise_where_it_hides_and_uses_more_bits_for_less_of_it() {
        let header = crate::encoder_header(44_100, 2, 128).unwrap();
        let (freq, hidden) = falling();
        let xrp = xrpow(&freq);
        let mut before = f32::MAX;
        for budget in [700, 1100, 1600, 2400] {
            let q = shape(
                &header,
                &freq,
                &xrp,
                &hidden,
                budget,
                BlockType::Long,
                Reach::Search(&mut 0),
            )
            .unwrap();
            let (_, bits) = huff_cost(&header, &q.coeffs, BlockType::Long);
            let (_, sf_bits) = choose_compress(&std::array::from_fn(|b| q.scalefactors[b]));
            assert!(bits + sf_bits <= budget);
            let noise = heard(&header, &freq, &q);
            let total: f32 = noise.iter().zip(&hidden).map(|(n, h)| n / h).sum();
            assert!(total < before, "{budget}: {total} against {before}");
            before = total;
            if budget < 1600 {
                continue; // every band is near the most noise it may get
            }
            // Neighbours differ by how much they hide, not by their energy.
            let of = |odd: usize| -> f32 {
                (0..20)
                    .filter(|b| b % 2 == odd)
                    .map(|b| (noise[b] / hidden[b] * if odd == 0 { 0.003 } else { 0.03 }).log10())
                    .sum::<f32>()
                    / 10.0
            };
            assert!(of(1) - of(0) > 0.2, "{budget}: {} and {}", of(0), of(1));
        }
    }

    #[test]
    fn nothing_audible_is_dropped_when_there_are_bits_for_it() {
        let header = crate::encoder_header(44_100, 2, 128).unwrap();
        let (freq, hidden) = falling();
        let q = shape(
            &header,
            &freq,
            &xrpow(&freq),
            &hidden,
            1600,
            BlockType::Long,
            Reach::Search(&mut 0),
        )
        .unwrap();
        let off = crate::tables::sfb_long_offsets(44_100);
        for b in 0..21 {
            let lines = usize::from(off[b])..usize::from(off[b + 1]);
            assert!(q.coeffs[lines].iter().any(|&c| c != 0), "band {b} is empty");
        }
    }

    #[test]
    fn silence_and_budgets_of_nothing_still_give_a_granule() {
        let header = crate::encoder_header(44_100, 2, 128).unwrap();
        let psy = PsyResult {
            block_type: BlockType::Long,
            thresholds: [1e-6; 22],
            perceptual_entropy: 0.0,
            signal_energy: 0.0,
        };
        let silent = loops(&header, &[0.0; GRANULE_LINES], &psy, 1000, BlockType::Long);
        assert!(silent.coeffs.iter().all(|&c| c == 0));
        let (freq, _) = falling();
        for budget in [0, 1, 40] {
            let q = loops(&header, &freq, &psy, budget, BlockType::Long);
            assert!(huff_cost(&header, &q.coeffs, BlockType::Long).1 <= budget.max(40));
        }
    }

    #[test]
    fn the_finest_gain_that_does_not_clip_is_the_one_a_search_finds() {
        for peak in [1e-6f32, 0.02, 1.0, 8.0, 3000.0] {
            let mut freq = [0f32; GRANULE_LINES];
            freq[40] = -peak;
            let xrp = xrpow(&freq);
            let clips = |g: i32| level_from(xrp[40] * GAINS.0[g as usize]) > MAX_UNCLIPPED;
            let floor = nonclip_floor(&xrp);
            assert!(!clips(floor) && (floor == 0 || clips(floor - 1)), "{peak}");
        }
    }
}
