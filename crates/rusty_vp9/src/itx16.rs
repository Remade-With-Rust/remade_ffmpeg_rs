//! Inverse transforms in 16-bit lanes (AVX2).
//!
//! The scalar transforms in [`crate::transform`] compute in 32 bits with 64-bit
//! products. Real residuals are far smaller: when the coefficients of a block
//! add up, in magnitude, to no more than [`MAX_ABS_SUM`], every value either
//! pass can produce fits `i16`, and the same arithmetic runs 8 or 16 lines at a
//! time with `pmaddwd`. The sum comes with the load, so the check is nearly
//! free. A 16x16 or 32x32 block above it may still have every row, then every
//! column, within it; any other takes the 32-bit path.
//!
//! The butterflies are written once, as a macro over a lane type. The tests
//! instantiate the same text with a type that tracks, for every intermediate,
//! its weight on each input and its rounding error: that is the proof of the
//! bound (`max_abs_sum_is_safe`).

use crate::transform::{TxType, COSPI, SINPI};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Largest sum of absolute coefficients the 16-bit passes are exact for.
pub(crate) const MAX_ABS_SUM: i32 = 22_000;

const fn c(i: usize) -> i32 {
    COSPI[i] as i32
}
const S1: i32 = SINPI[1] as i32;
const S2: i32 = SINPI[2] as i32;
const S3: i32 = SINPI[3] as i32;
const S4: i32 = SINPI[4] as i32;

/// The 1-D transforms over whatever `V` and operations the surrounding module
/// defines. `mix(a, b, p, q, r, s)` is the rounded pair `(a*p + b*q, a*r + b*s)`,
/// `half(x)` the rounded `x * cospi_16_64`, `prod` an unrounded `a*p + b*q`, and
/// `rsum` / `rdiff` round the sum and difference of two of those.
///
/// `NZ` is how many leading inputs may be non-zero; the rest are known zero,
/// which turns their rotations into single products.
macro_rules! butterflies {
    () => {
        /// `mix` where either input may be known to be zero.
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn mixz(
            (a, a_zero): (V, bool),
            (b, b_zero): (V, bool),
            p: i32,
            q: i32,
            r: i32,
            s: i32,
        ) -> (V, V) {
            if a_zero && b_zero {
                (a, a)
            } else if b_zero {
                (scale(a, p), scale(a, r))
            } else if a_zero {
                (scale(b, q), scale(b, s))
            } else {
                mix(a, b, p, q, r, s)
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn idct4(i: [V; 4]) -> [V; 4] {
            let s0 = half(add(i[0], i[2]));
            let s1 = half(sub(i[0], i[2]));
            let (s2, s3) = mix(i[1], i[3], c(24), -c(8), c(8), c(24));
            [add(s0, s3), add(s1, s2), sub(s1, s2), sub(s0, s3)]
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn idct8<const NZ: usize>(i: [V; 8]) -> [V; 8] {
            let z = |k: usize| (i[k], k >= NZ);
            let (a4, a7) = mixz(z(1), z(7), c(28), -c(4), c(4), c(28));
            let (a5, a6) = mixz(z(5), z(3), c(12), -c(20), c(20), c(12));
            let b0 = half(add(i[0], i[4]));
            let b1 = half(sub(i[0], i[4]));
            let (b2, b3) = mixz(z(2), z(6), c(24), -c(8), c(8), c(24));
            let (b4, b5, b6, b7) = (add(a4, a5), sub(a4, a5), sub(a7, a6), add(a6, a7));
            let (d0, d1, d2, d3) = (add(b0, b3), add(b1, b2), sub(b1, b2), sub(b0, b3));
            let d5 = half(sub(b6, b5));
            let d6 = half(add(b5, b6));
            [
                add(d0, b7),
                add(d1, d6),
                add(d2, d5),
                add(d3, b4),
                sub(d3, b4),
                sub(d2, d5),
                sub(d1, d6),
                sub(d0, b7),
            ]
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn idct16<const NZ: usize>(i: &[V; 16]) -> [V; 16] {
            let ev = [i[0], i[2], i[4], i[6], i[8], i[10], i[12], i[14]];
            let e = if NZ <= 8 {
                idct8::<4>(ev)
            } else {
                idct8::<8>(ev)
            };
            let z = |k: usize| (i[k], k >= NZ);
            let (s8, s15) = mixz(z(1), z(15), c(30), -c(2), c(2), c(30));
            let (s9, s14) = mixz(z(9), z(7), c(14), -c(18), c(18), c(14));
            let (s10, s13) = mixz(z(5), z(11), c(22), -c(10), c(10), c(22));
            let (s11, s12) = mixz(z(13), z(3), c(6), -c(26), c(26), c(6));
            let (t8, t9, t10, t11) = (add(s8, s9), sub(s8, s9), sub(s11, s10), add(s10, s11));
            let (t12, t13, t14, t15) = (add(s12, s13), sub(s12, s13), sub(s15, s14), add(s14, s15));
            let (u9, u14) = mix(t9, t14, -c(8), c(24), c(24), c(8));
            let (u10, u13) = mix(t10, t13, -c(24), -c(8), -c(8), c(24));
            let (w8, w9, v10, v11) = (add(t8, t11), add(u9, u10), sub(u9, u10), sub(t8, t11));
            let (v12, v13, w14, w15) = (sub(t15, t12), sub(u14, u13), add(u13, u14), add(t12, t15));
            let w10 = half(sub(v13, v10));
            let w13 = half(add(v10, v13));
            let w11 = half(sub(v12, v11));
            let w12 = half(add(v11, v12));
            [
                add(e[0], w15),
                add(e[1], w14),
                add(e[2], w13),
                add(e[3], w12),
                add(e[4], w11),
                add(e[5], w10),
                add(e[6], w9),
                add(e[7], w8),
                sub(e[7], w8),
                sub(e[6], w9),
                sub(e[5], w10),
                sub(e[4], w11),
                sub(e[3], w12),
                sub(e[2], w13),
                sub(e[1], w14),
                sub(e[0], w15),
            ]
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn idct32<const NZ: usize>(i: &[V; 32]) -> [V; 32] {
            let ev = [
                i[0], i[2], i[4], i[6], i[8], i[10], i[12], i[14], i[16], i[18], i[20], i[22],
                i[24], i[26], i[28], i[30],
            ];
            let e = if NZ <= 16 {
                idct16::<8>(&ev)
            } else {
                idct16::<16>(&ev)
            };
            let z = |k: usize| (i[k], k >= NZ);
            // stage 1
            let (t0, t15) = mixz(z(1), z(31), c(31), -c(1), c(1), c(31));
            let (t1, t14) = mixz(z(17), z(15), c(15), -c(17), c(17), c(15));
            let (t2, t13) = mixz(z(9), z(23), c(23), -c(9), c(9), c(23));
            let (t3, t12) = mixz(z(25), z(7), c(7), -c(25), c(25), c(7));
            let (t4, t11) = mixz(z(5), z(27), c(27), -c(5), c(5), c(27));
            let (t5, t10) = mixz(z(21), z(11), c(11), -c(21), c(21), c(11));
            let (t6, t9) = mixz(z(13), z(19), c(19), -c(13), c(13), c(19));
            let (t7, t8) = mixz(z(29), z(3), c(3), -c(29), c(29), c(3));
            // stage 2
            let (u0, u1, u2, u3) = (add(t0, t1), sub(t0, t1), sub(t3, t2), add(t2, t3));
            let (u4, u5, u6, u7) = (add(t4, t5), sub(t4, t5), sub(t7, t6), add(t6, t7));
            let (u8, u9, u10, u11) = (add(t8, t9), sub(t8, t9), sub(t11, t10), add(t10, t11));
            let (u12, u13, u14, u15) = (add(t12, t13), sub(t12, t13), sub(t15, t14), add(t14, t15));
            // stage 3
            let (v1, v14) = mix(u1, u14, -c(4), c(28), c(28), c(4));
            let (v2, v13) = mix(u2, u13, -c(28), -c(4), -c(4), c(28));
            let (v5, v10) = mix(u5, u10, -c(20), c(12), c(12), c(20));
            let (v6, v9) = mix(u6, u9, -c(12), -c(20), -c(20), c(12));
            // stage 4
            let (w0, w1, w2, w3) = (add(u0, u3), add(v1, v2), sub(v1, v2), sub(u0, u3));
            let (w4, w5, w6, w7) = (sub(u7, u4), sub(v6, v5), add(v5, v6), add(u4, u7));
            let (w8, w9, w10, w11) = (add(u8, u11), add(v9, v10), sub(v9, v10), sub(u8, u11));
            let (w12, w13, w14, w15) = (sub(u15, u12), sub(v14, v13), add(v13, v14), add(u12, u15));
            // stage 5
            let (x2, x13) = mix(w2, w13, -c(8), c(24), c(24), c(8));
            let (x3, x12) = mix(w3, w12, -c(8), c(24), c(24), c(8));
            let (x4, x11) = mix(w4, w11, -c(24), -c(8), -c(8), c(24));
            let (x5, x10) = mix(w5, w10, -c(24), -c(8), -c(8), c(24));
            // stage 6
            let (y0, y1, y2, y3) = (add(w0, w7), add(w1, w6), add(x2, x5), add(x3, x4));
            let (y4, y5, y6, y7) = (sub(x3, x4), sub(x2, x5), sub(w1, w6), sub(w0, w7));
            let (y8, y9, y10, y11) = (sub(w15, w8), sub(w14, w9), sub(x13, x10), sub(x12, x11));
            let (y12, y13, y14, y15) = (add(x11, x12), add(x10, x13), add(w9, w14), add(w8, w15));
            // stage 7
            let o = [
                y15,
                y14,
                y13,
                y12,
                half(add(y4, y11)),
                half(add(y5, y10)),
                half(add(y6, y9)),
                half(add(y7, y8)),
                half(sub(y8, y7)),
                half(sub(y9, y6)),
                half(sub(y10, y5)),
                half(sub(y11, y4)),
                y3,
                y2,
                y1,
                y0,
            ];
            let mut out = [e[0]; 32];
            for k in 0..16 {
                out[k] = add(e[k], o[k]);
                out[31 - k] = sub(e[k], o[k]);
            }
            out
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn iadst4(i: [V; 4]) -> [V; 4] {
            // `S1 + S2 == S4`, which folds the last output's three terms.
            [
                rsum(prod(i[0], i[2], S1, S4), prod(i[1], i[3], S3, S2)),
                rsum(prod(i[0], i[2], S2, -S1), prod(i[1], i[3], S3, -S4)),
                rsum(prod(i[0], i[2], S3, -S3), prod(i[1], i[3], 0, S3)),
                rdiff(prod(i[0], i[2], S4, S2), prod(i[1], i[3], S3, S1)),
            ]
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn iadst8(i: [V; 8]) -> [V; 8] {
            // stage 1
            let s0 = prod(i[7], i[0], c(2), c(30));
            let s1 = prod(i[7], i[0], c(30), -c(2));
            let s2 = prod(i[5], i[2], c(10), c(22));
            let s3 = prod(i[5], i[2], c(22), -c(10));
            let s4 = prod(i[3], i[4], c(18), c(14));
            let s5 = prod(i[3], i[4], c(14), -c(18));
            let s6 = prod(i[1], i[6], c(26), c(6));
            let s7 = prod(i[1], i[6], c(6), -c(26));
            let (x0, x1, x2, x3) = (rsum(s0, s4), rsum(s1, s5), rsum(s2, s6), rsum(s3, s7));
            let (x4, x5, x6, x7) = (rdiff(s0, s4), rdiff(s1, s5), rdiff(s2, s6), rdiff(s3, s7));
            // stage 2
            let s4 = prod(x4, x5, c(8), c(24));
            let s5 = prod(x4, x5, c(24), -c(8));
            let s6 = prod(x6, x7, -c(24), c(8));
            let s7 = prod(x6, x7, c(8), c(24));
            let (x0, x1, x2, x3) = (add(x0, x2), add(x1, x3), sub(x0, x2), sub(x1, x3));
            let (x4, x5, x6, x7) = (rsum(s4, s6), rsum(s5, s7), rdiff(s4, s6), rdiff(s5, s7));
            // stage 3
            [
                x0,
                neg(x4),
                half(add(x6, x7)),
                neg(half(add(x2, x3))),
                half(sub(x2, x3)),
                neg(half(sub(x6, x7))),
                x5,
                neg(x1),
            ]
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub(super) unsafe fn iadst16(i: &[V; 16]) -> [V; 16] {
            // stage 1
            let s0 = prod(i[15], i[0], c(1), c(31));
            let s1 = prod(i[15], i[0], c(31), -c(1));
            let s2 = prod(i[13], i[2], c(5), c(27));
            let s3 = prod(i[13], i[2], c(27), -c(5));
            let s4 = prod(i[11], i[4], c(9), c(23));
            let s5 = prod(i[11], i[4], c(23), -c(9));
            let s6 = prod(i[9], i[6], c(13), c(19));
            let s7 = prod(i[9], i[6], c(19), -c(13));
            let s8 = prod(i[7], i[8], c(17), c(15));
            let s9 = prod(i[7], i[8], c(15), -c(17));
            let s10 = prod(i[5], i[10], c(21), c(11));
            let s11 = prod(i[5], i[10], c(11), -c(21));
            let s12 = prod(i[3], i[12], c(25), c(7));
            let s13 = prod(i[3], i[12], c(7), -c(25));
            let s14 = prod(i[1], i[14], c(29), c(3));
            let s15 = prod(i[1], i[14], c(3), -c(29));
            let (x0, x8) = (rsum(s0, s8), rdiff(s0, s8));
            let (x1, x9) = (rsum(s1, s9), rdiff(s1, s9));
            let (x2, x10) = (rsum(s2, s10), rdiff(s2, s10));
            let (x3, x11) = (rsum(s3, s11), rdiff(s3, s11));
            let (x4, x12) = (rsum(s4, s12), rdiff(s4, s12));
            let (x5, x13) = (rsum(s5, s13), rdiff(s5, s13));
            let (x6, x14) = (rsum(s6, s14), rdiff(s6, s14));
            let (x7, x15) = (rsum(s7, s15), rdiff(s7, s15));
            // stage 2
            let s8 = prod(x8, x9, c(4), c(28));
            let s9 = prod(x8, x9, c(28), -c(4));
            let s10 = prod(x10, x11, c(20), c(12));
            let s11 = prod(x10, x11, c(12), -c(20));
            let s12 = prod(x12, x13, -c(28), c(4));
            let s13 = prod(x12, x13, c(4), c(28));
            let s14 = prod(x14, x15, -c(12), c(20));
            let s15 = prod(x14, x15, c(20), c(12));
            let (x0, x4) = (add(x0, x4), sub(x0, x4));
            let (x1, x5) = (add(x1, x5), sub(x1, x5));
            let (x2, x6) = (add(x2, x6), sub(x2, x6));
            let (x3, x7) = (add(x3, x7), sub(x3, x7));
            let (x8, x12) = (rsum(s8, s12), rdiff(s8, s12));
            let (x9, x13) = (rsum(s9, s13), rdiff(s9, s13));
            let (x10, x14) = (rsum(s10, s14), rdiff(s10, s14));
            let (x11, x15) = (rsum(s11, s15), rdiff(s11, s15));
            // stage 3
            let s4 = prod(x4, x5, c(8), c(24));
            let s5 = prod(x4, x5, c(24), -c(8));
            let s6 = prod(x6, x7, -c(24), c(8));
            let s7 = prod(x6, x7, c(8), c(24));
            let s12 = prod(x12, x13, c(8), c(24));
            let s13 = prod(x12, x13, c(24), -c(8));
            let s14 = prod(x14, x15, -c(24), c(8));
            let s15 = prod(x14, x15, c(8), c(24));
            let (x0, x2) = (add(x0, x2), sub(x0, x2));
            let (x1, x3) = (add(x1, x3), sub(x1, x3));
            let (x4, x6) = (rsum(s4, s6), rdiff(s4, s6));
            let (x5, x7) = (rsum(s5, s7), rdiff(s5, s7));
            let (x8, x10) = (add(x8, x10), sub(x8, x10));
            let (x9, x11) = (add(x9, x11), sub(x9, x11));
            let (x12, x14) = (rsum(s12, s14), rdiff(s12, s14));
            let (x13, x15) = (rsum(s13, s15), rdiff(s13, s15));
            // stage 4
            [
                x0,
                neg(x8),
                x12,
                neg(x4),
                half(add(x6, x7)),
                half(neg(add(x14, x15))),
                half(add(x10, x11)),
                half(neg(add(x2, x3))),
                half(sub(x2, x3)),
                half(sub(x11, x10)),
                half(sub(x14, x15)),
                half(sub(x7, x6)),
                x5,
                neg(x13),
                x9,
                neg(x1),
            ]
        }
    };
}

/// The lane operations on one register width. `$wide` says whether the high
/// half of each 128-bit lane carries data: a 4-wide transform skips it.
macro_rules! ops {
    ($v:ty, $add:ident, $sub:ident, $zero:ident, $set:ident, $set32:ident, $hrs:ident,
     $lo:ident, $hi:ident, $madd:ident, $add32:ident, $sub32:ident, $sra:ident, $pack:ident,
     $wide:expr) => {
        pub(super) type V = $v;
        type W = ($v, $v);

        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn add(a: V, b: V) -> V {
            $add(a, b)
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn sub(a: V, b: V) -> V {
            $sub(a, b)
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn neg(a: V) -> V {
            $sub($zero(), a)
        }
        /// Rounded `a * k / 2^14`, for `|k| < 2^14`: `pmulhrsw` at twice `k`.
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn scale(a: V, k: i32) -> V {
            $hrs(a, $set((2 * k) as i16))
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn half(a: V) -> V {
            scale(a, c(16))
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn round((lo, hi): W) -> V {
            let r = $set32(1 << 13);
            let lo = $sra::<14>($add32(lo, r));
            if $wide {
                $pack(lo, $sra::<14>($add32(hi, r)))
            } else {
                $pack(lo, lo)
            }
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn mix(a: V, b: V, p: i32, q: i32, r: i32, s: i32) -> (V, V) {
            (round(prod(a, b, p, q)), round(prod(a, b, r, s)))
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn prod(a: V, b: V, p: i32, q: i32) -> W {
            let k = $set32((q << 16) | (p & 0xffff));
            let lo = $madd($lo(a, b), k);
            (lo, if $wide { $madd($hi(a, b), k) } else { lo })
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn rsum(a: W, b: W) -> V {
            round(($add32(a.0, b.0), $add32(a.1, b.1)))
        }
        #[target_feature(enable = "avx2")]
        #[inline]
        unsafe fn rdiff(a: W, b: W) -> V {
            round(($sub32(a.0, b.0), $sub32(a.1, b.1)))
        }
        butterflies!();
    };
}

/// Four lanes: the low half of an SSE register.
#[allow(dead_code)]
mod x4 {
    use super::*;
    ops!(
        __m128i,
        _mm_add_epi16,
        _mm_sub_epi16,
        _mm_setzero_si128,
        _mm_set1_epi16,
        _mm_set1_epi32,
        _mm_mulhrs_epi16,
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16,
        _mm_madd_epi16,
        _mm_add_epi32,
        _mm_sub_epi32,
        _mm_srai_epi32,
        _mm_packs_epi32,
        false
    );
}

/// Eight lanes.
#[allow(dead_code)]
mod x8 {
    use super::*;
    ops!(
        __m128i,
        _mm_add_epi16,
        _mm_sub_epi16,
        _mm_setzero_si128,
        _mm_set1_epi16,
        _mm_set1_epi32,
        _mm_mulhrs_epi16,
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16,
        _mm_madd_epi16,
        _mm_add_epi32,
        _mm_sub_epi32,
        _mm_srai_epi32,
        _mm_packs_epi32,
        true
    );
}

/// Sixteen lanes.
#[allow(dead_code)]
mod x16 {
    use super::*;
    ops!(
        __m256i,
        _mm256_add_epi16,
        _mm256_sub_epi16,
        _mm256_setzero_si256,
        _mm256_set1_epi16,
        _mm256_set1_epi32,
        _mm256_mulhrs_epi16,
        _mm256_unpacklo_epi16,
        _mm256_unpackhi_epi16,
        _mm256_madd_epi16,
        _mm256_add_epi32,
        _mm256_sub_epi32,
        _mm256_srai_epi32,
        _mm256_packs_epi32,
        true
    );
}

/// 8x8 transpose of 16-bit lanes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose8(m: [__m128i; 8]) -> [__m128i; 8] {
    let a0 = _mm_unpacklo_epi16(m[0], m[1]);
    let a1 = _mm_unpackhi_epi16(m[0], m[1]);
    let a2 = _mm_unpacklo_epi16(m[2], m[3]);
    let a3 = _mm_unpackhi_epi16(m[2], m[3]);
    let a4 = _mm_unpacklo_epi16(m[4], m[5]);
    let a5 = _mm_unpackhi_epi16(m[4], m[5]);
    let a6 = _mm_unpacklo_epi16(m[6], m[7]);
    let a7 = _mm_unpackhi_epi16(m[6], m[7]);
    let b0 = _mm_unpacklo_epi32(a0, a2);
    let b1 = _mm_unpackhi_epi32(a0, a2);
    let b2 = _mm_unpacklo_epi32(a1, a3);
    let b3 = _mm_unpackhi_epi32(a1, a3);
    let b4 = _mm_unpacklo_epi32(a4, a6);
    let b5 = _mm_unpackhi_epi32(a4, a6);
    let b6 = _mm_unpacklo_epi32(a5, a7);
    let b7 = _mm_unpackhi_epi32(a5, a7);
    [
        _mm_unpacklo_epi64(b0, b4),
        _mm_unpackhi_epi64(b0, b4),
        _mm_unpacklo_epi64(b1, b5),
        _mm_unpackhi_epi64(b1, b5),
        _mm_unpacklo_epi64(b2, b6),
        _mm_unpackhi_epi64(b2, b6),
        _mm_unpacklo_epi64(b3, b7),
        _mm_unpackhi_epi64(b3, b7),
    ]
}

/// The magnitude of 8 values, summed pairwise into 32-bit lanes. They have been
/// saturated to 16 bits, so a coefficient too large to represent still counts
/// as at least 32767 and fails the bound.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn abs_sum(x: __m128i) -> __m128i {
    _mm_madd_epi16(x, _mm_sign_epi16(_mm_set1_epi16(1), x))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum(x: __m128i) -> i32 {
    let x = _mm_add_epi32(x, _mm_unpackhi_epi64(x, x));
    _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32::<0x55>(x)))
}

/// Inverse transform and add, in 16-bit lanes. Returns `false`, having written
/// nothing, when a line of the block is outside [`MAX_ABS_SUM`].
///
/// # Safety
/// AVX2 is present. `n` is 4, 8, 16 or 32, and 32 only with `DctDct`.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn inverse_add(
    coeffs: &[i32],
    n: usize,
    tx: TxType,
    dest: &mut [u16],
    stride: usize,
    max: i32,
    nz_rows: usize,
) -> bool {
    assert!(coeffs.len() >= n * n && dest.len() >= (n - 1) * stride + n);
    assert!((1..=n).contains(&nz_rows));
    let (row_adst, col_adst) = match tx {
        TxType::DctDct => (false, false),
        TxType::AdstDct => (false, true),
        TxType::DctAdst => (true, false),
        TxType::AdstAdst => (true, true),
    };
    let (src, dst) = (coeffs.as_ptr(), dest.as_mut_ptr());
    match n {
        4 => add4(src, row_adst, col_adst, dst, stride, max),
        8 => add8(src, row_adst, col_adst, dst, stride, max, nz_rows),
        16 => add_large::<16>(src, row_adst, col_adst, dst, stride, max, nz_rows),
        _ => add_large::<32>(src, false, false, dst, stride, max, nz_rows),
    }
}

/// # Safety
/// AVX2; 16 readable coefficients; 4 writable rows of 4 at `stride`.
#[target_feature(enable = "avx2")]
unsafe fn add4(
    src: *const i32,
    row_adst: bool,
    col_adst: bool,
    dst: *mut u16,
    stride: usize,
    max: i32,
) -> bool {
    let row = |r: usize| _mm_loadu_si128(src.add(4 * r) as *const __m128i);
    let r01 = _mm_packs_epi32(row(0), row(1));
    let r23 = _mm_packs_epi32(row(2), row(3));
    if hsum(_mm_add_epi32(abs_sum(r01), abs_sum(r23))) > MAX_ABS_SUM {
        return false;
    }
    // Two lines to a register in, four registers of one line each out.
    let transpose = |a: __m128i, b: __m128i| {
        let (x, y) = (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
        let (p, q) = (_mm_unpacklo_epi16(x, y), _mm_unpackhi_epi16(x, y));
        [p, _mm_unpackhi_epi64(p, p), q, _mm_unpackhi_epi64(q, q)]
    };
    let i = transpose(r01, r23);
    let o = if row_adst {
        x4::iadst4(i)
    } else {
        x4::idct4(i)
    };
    let i = transpose(
        _mm_unpacklo_epi64(o[0], o[1]),
        _mm_unpacklo_epi64(o[2], o[3]),
    );
    let o = if col_adst {
        x4::iadst4(i)
    } else {
        x4::idct4(i)
    };
    let (round, maxv) = (_mm_set1_epi16(1 << (15 - 4)), _mm_set1_epi16(max as i16));
    for k in 0..2 {
        let (p0, p1) = (dst.add(2 * k * stride), dst.add((2 * k + 1) * stride));
        let d = _mm_unpacklo_epi64(
            _mm_loadl_epi64(p0 as *const __m128i),
            _mm_loadl_epi64(p1 as *const __m128i),
        );
        let res = _mm_mulhrs_epi16(_mm_unpacklo_epi64(o[2 * k], o[2 * k + 1]), round);
        let s = _mm_max_epi16(_mm_add_epi16(d, res), _mm_setzero_si128());
        let s = _mm_min_epi16(s, maxv);
        _mm_storel_epi64(p0 as *mut __m128i, s);
        _mm_storel_epi64(p1 as *mut __m128i, _mm_unpackhi_epi64(s, s));
    }
    true
}

/// # Safety
/// AVX2; 64 readable coefficients; 8 writable rows of 8 at `stride`.
#[target_feature(enable = "avx2")]
unsafe fn add8(
    src: *const i32,
    row_adst: bool,
    col_adst: bool,
    dst: *mut u16,
    stride: usize,
    max: i32,
    nz_rows: usize,
) -> bool {
    let mut rows = [_mm_setzero_si128(); 8];
    let mut sum = _mm_setzero_si128();
    for (r, v) in rows.iter_mut().enumerate().take(nz_rows) {
        let p = src.add(8 * r) as *const __m128i;
        *v = _mm_packs_epi32(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
        sum = _mm_add_epi32(sum, abs_sum(*v));
    }
    if hsum(sum) > MAX_ABS_SUM {
        return false;
    }
    let i = transpose8(rows);
    let o = if row_adst {
        x8::iadst8(i)
    } else {
        x8::idct8::<8>(i)
    };
    let i = transpose8(o);
    let o = if col_adst {
        x8::iadst8(i)
    } else if nz_rows <= 4 {
        x8::idct8::<4>(i)
    } else {
        x8::idct8::<8>(i)
    };
    let (round, maxv) = (_mm_set1_epi16(1 << (15 - 5)), _mm_set1_epi16(max as i16));
    for (r, &v) in o.iter().enumerate() {
        let p = dst.add(r * stride) as *mut __m128i;
        let s = _mm_add_epi16(_mm_loadu_si128(p), _mm_mulhrs_epi16(v, round));
        let s = _mm_min_epi16(_mm_max_epi16(s, _mm_setzero_si128()), maxv);
        _mm_storeu_si128(p, s);
    }
    true
}

/// 16x16 and 32x32. The row pass takes 8 rows at a time, the column pass 16
/// columns, through a buffer of the intermediate rows.
///
/// # Safety
/// AVX2; `N * N` readable coefficients; `N` writable rows of `N` at `stride`.
#[target_feature(enable = "avx2")]
unsafe fn add_large<const N: usize>(
    src: *const i32,
    row_adst: bool,
    col_adst: bool,
    dst: *mut u16,
    stride: usize,
    max: i32,
    nz_rows: usize,
) -> bool {
    let mut buf = MaybeUninit::<[i16; 1024]>::uninit();
    let buf = buf.as_mut_ptr() as *mut i16;
    let rows = nz_rows.next_multiple_of(8);

    // Coefficients to 16 bits, and their magnitude by columns of 8. Each sum is
    // at most 32 rows of 8 saturated values, so none wraps.
    let mut sums = [_mm_setzero_si128(); 4];
    for r in 0..nz_rows {
        for (k, sum) in sums.iter_mut().enumerate().take(N / 8) {
            let p = src.add(r * N + 8 * k) as *const __m128i;
            let v = _mm_packs_epi32(_mm_loadu_si128(p), _mm_loadu_si128(p.add(1)));
            _mm_storeu_si128(buf.add(r * N + 8 * k) as *mut __m128i, v);
            *sum = _mm_add_epi32(*sum, abs_sum(v));
        }
    }
    for r in nz_rows..rows {
        for k in 0..N / 8 {
            _mm_storeu_si128(buf.add(r * N + 8 * k) as *mut __m128i, _mm_setzero_si128());
        }
    }
    let s1 = hsum(sums[1]);
    let s23 = hsum(_mm_add_epi32(sums[2], sums[3]));
    // The whole block within the bound is enough for both passes. Failing that,
    // each needs only its own lines within it: rows now, columns once they are
    // known. Large blocks at a coarse quantizer get here.
    let by_line = hsum(sums[0]) + s1 + s23 > MAX_ABS_SUM;
    if by_line && !rows_fit::<N>(buf, nz_rows) {
        return false;
    }
    let cols = if s23 != 0 {
        32
    } else if s1 != 0 {
        16
    } else {
        8
    };

    for g in (0..rows).step_by(8) {
        let base = buf.add(g * N);
        let mut i = [_mm_setzero_si128(); N];
        for k in (0..cols).step_by(8) {
            let mut m = [_mm_setzero_si128(); 8];
            for (r, v) in m.iter_mut().enumerate() {
                *v = _mm_loadu_si128(base.add(r * N + k) as *const __m128i);
            }
            i[k..k + 8].copy_from_slice(&transpose8(m));
        }
        let mut o = [_mm_setzero_si128(); N];
        if N == 16 {
            let i: &[__m128i; 16] = i[..].try_into().unwrap();
            o.copy_from_slice(&if row_adst {
                x8::iadst16(i)
            } else if cols == 8 {
                x8::idct16::<8>(i)
            } else {
                x8::idct16::<16>(i)
            });
        } else {
            let i: &[__m128i; 32] = i[..].try_into().unwrap();
            o.copy_from_slice(&match cols {
                8 => x8::idct32::<8>(i),
                16 => x8::idct32::<16>(i),
                _ => x8::idct32::<32>(i),
            });
        }
        for k in (0..N).step_by(8) {
            let m: [__m128i; 8] = o[k..k + 8].try_into().unwrap();
            for (r, v) in transpose8(m).into_iter().enumerate() {
                _mm_storeu_si128(base.add(r * N + k) as *mut __m128i, v);
            }
        }
    }

    if by_line && !columns_fit::<N>(buf, rows) {
        return false;
    }

    let round = _mm256_set1_epi16(1 << (15 - 6));
    let maxv = _mm256_set1_epi16(max as i16);
    for x in (0..N).step_by(16) {
        let mut i = [_mm256_setzero_si256(); N];
        for (r, v) in i.iter_mut().enumerate().take(rows) {
            *v = _mm256_loadu_si256(buf.add(r * N + x) as *const __m256i);
        }
        let mut o = [_mm256_setzero_si256(); N];
        if N == 16 {
            let i: &[__m256i; 16] = i[..].try_into().unwrap();
            o.copy_from_slice(&if col_adst {
                x16::iadst16(i)
            } else if rows == 8 {
                x16::idct16::<8>(i)
            } else {
                x16::idct16::<16>(i)
            });
        } else {
            let i: &[__m256i; 32] = i[..].try_into().unwrap();
            o.copy_from_slice(&match rows {
                8 => x16::idct32::<8>(i),
                16 => x16::idct32::<16>(i),
                _ => x16::idct32::<32>(i),
            });
        }
        for (r, &v) in o.iter().enumerate() {
            let p = dst.add(r * stride + x) as *mut __m256i;
            let s = _mm256_add_epi16(_mm256_loadu_si256(p), _mm256_mulhrs_epi16(v, round));
            let s = _mm256_min_epi16(_mm256_max_epi16(s, _mm256_setzero_si256()), maxv);
            _mm256_storeu_si256(p, s);
        }
    }
    true
}

/// Whether each of the first `rows` rows sums, in magnitude, to at most
/// [`MAX_ABS_SUM`].
///
/// # Safety
/// AVX2; `rows * N` readable values.
#[target_feature(enable = "avx2")]
#[cold]
unsafe fn rows_fit<const N: usize>(buf: *const i16, rows: usize) -> bool {
    (0..rows).all(|r| {
        let mut sum = _mm_setzero_si128();
        for k in (0..N).step_by(8) {
            let v = _mm_loadu_si128(buf.add(r * N + k) as *const __m128i);
            sum = _mm_add_epi32(sum, abs_sum(v));
        }
        hsum(sum) <= MAX_ABS_SUM
    })
}

/// The same of each column.
///
/// # Safety
/// AVX2; `rows * N` readable values.
#[target_feature(enable = "avx2")]
#[cold]
unsafe fn columns_fit<const N: usize>(buf: *const i16, rows: usize) -> bool {
    let mut over = _mm256_setzero_si256();
    for k in (0..N).step_by(16) {
        let mut sum = _mm256_setzero_si256();
        for r in 0..rows {
            let v = _mm256_loadu_si256(buf.add(r * N + k) as *const __m256i);
            sum = _mm256_adds_epu16(sum, _mm256_abs_epi16(v));
        }
        let past = _mm256_subs_epu16(sum, _mm256_set1_epi16(MAX_ABS_SUM as i16));
        over = _mm256_or_si256(over, past);
    }
    _mm256_testz_si256(over, over) != 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::inverse_transform_add_rows_wide;

    /// The butterflies over a bound instead of a value.
    #[allow(dead_code)]
    mod track {
        use super::super::*;
        use std::cell::Cell;

        /// Weights on the 32 inputs, and the rounding error so far.
        #[derive(Clone, Copy)]
        pub struct V {
            pub w: [f64; 32],
            pub err: f64,
        }
        type W = V;
        thread_local! {
            /// Largest weight and error of anything held in a 16-bit lane.
            pub static PEAK: Cell<(f64, f64)> = const { Cell::new((0.0, 0.0)) };
        }
        fn seen(v: V) -> V {
            let w = v.w.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            PEAK.with(|p| p.set((p.get().0.max(w), p.get().1.max(v.err))));
            v
        }
        fn lin(a: V, b: V, p: f64, q: f64) -> V {
            V {
                w: std::array::from_fn(|k| a.w[k] * p + b.w[k] * q),
                err: a.err * p.abs() + b.err * q.abs(),
            }
        }
        fn rounded(mut v: V) -> V {
            v.err += 0.5;
            seen(v)
        }
        unsafe fn add(a: V, b: V) -> V {
            seen(lin(a, b, 1.0, 1.0))
        }
        unsafe fn sub(a: V, b: V) -> V {
            seen(lin(a, b, 1.0, -1.0))
        }
        unsafe fn neg(a: V) -> V {
            seen(lin(a, a, -1.0, 0.0))
        }
        unsafe fn scale(a: V, k: i32) -> V {
            rounded(lin(a, a, k as f64 / 16384.0, 0.0))
        }
        unsafe fn half(a: V) -> V {
            scale(a, c(16))
        }
        unsafe fn prod(a: V, b: V, p: i32, q: i32) -> W {
            lin(a, b, p as f64 / 16384.0, q as f64 / 16384.0)
        }
        unsafe fn mix(a: V, b: V, p: i32, q: i32, r: i32, s: i32) -> (V, V) {
            (rounded(prod(a, b, p, q)), rounded(prod(a, b, r, s)))
        }
        unsafe fn rsum(a: W, b: W) -> V {
            rounded(lin(a, b, 1.0, 1.0))
        }
        unsafe fn rdiff(a: W, b: W) -> V {
            rounded(lin(a, b, 1.0, -1.0))
        }
        butterflies!();
    }

    /// Every 16-bit value in both passes stays in range at [`MAX_ABS_SUM`].
    ///
    /// Each is a linear function of the pass's inputs plus a bounded rounding
    /// error, so it is at most `weight * sum + error`. After the row pass the
    /// magnitudes down a column add up to at most `row weight * sum` plus one
    /// output error per row, which the column pass then weighs again.
    #[test]
    fn max_abs_sum_is_safe() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        fn inputs<const N: usize>() -> [track::V; N] {
            std::array::from_fn(|k| {
                let mut w = [0.0; 32];
                w[k] = 1.0;
                track::V { w, err: 0.0 }
            })
        }
        let run = |n: usize, f: &dyn Fn() -> Vec<track::V>| {
            track::PEAK.with(|p| p.set((0.0, 0.0)));
            let out = f();
            let (w, e) = track::PEAK.with(|p| p.get());
            let out_w = out.iter().flat_map(|v| v.w);
            let out_w = out_w.fold(0.0f64, |m, x| m.max(x.abs()));
            let out_e = out.iter().fold(0.0f64, |m, v| m.max(v.err));
            (n, w, e, out_w, out_e)
        };
        // SAFETY: AVX2 checked above.
        let all = unsafe {
            [
                run(4, &|| track::idct4(inputs()).to_vec()),
                run(4, &|| track::iadst4(inputs()).to_vec()),
                run(8, &|| track::idct8::<8>(inputs()).to_vec()),
                run(8, &|| track::iadst8(inputs()).to_vec()),
                run(16, &|| track::idct16::<16>(&inputs()).to_vec()),
                run(16, &|| track::iadst16(&inputs()).to_vec()),
                run(32, &|| track::idct32::<32>(&inputs()).to_vec()),
            ]
        };
        for (n, w, e, _, _) in all {
            for (_, _, _, row_w, row_e) in all.iter().filter(|a| a.0 == n) {
                let col_sum = row_w.max(1.0) * MAX_ABS_SUM as f64 + n as f64 * row_e;
                let peak = w * col_sum + e;
                assert!(peak < 32767.0, "{n}: weight {w} error {e} peak {peak}");
            }
        }
    }

    /// Byte-exact against the 32-bit transforms, over every size, type, row and
    /// column extent, with magnitudes up to and past the bound.
    #[test]
    fn matches_wide() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s as usize >> 8
        };
        let (mut took, mut declined, mut past) = (0, 0, 0);
        for n in [4usize, 8, 16, 32] {
            for tx in [
                TxType::DctDct,
                TxType::AdstDct,
                TxType::DctAdst,
                TxType::AdstAdst,
            ] {
                if n == 32 && tx != TxType::DctDct {
                    continue;
                }
                for it in 0..3000usize {
                    let (nz_rows, nz_cols) = (1 + rnd() % n, 1 + rnd() % n);
                    // Dense blocks at the bound, and single coefficients that
                    // use all of it.
                    let count = 1 + rnd() % (nz_rows * nz_cols);
                    let budget = [300, 5000, MAX_ABS_SUM, MAX_ABS_SUM * 3][it % 4];
                    let mag = (budget / count as i32).max(1);
                    let mut co = vec![0i32; n * n];
                    for _ in 0..count {
                        let p = (rnd() % nz_rows) * n + rnd() % nz_cols;
                        co[p] = if rnd() & 1 == 0 { mag } else { -mag };
                    }
                    if it % 97 == 0 {
                        co[0] = if it % 2 == 0 { i32::MIN } else { i32::MAX };
                    }
                    let max = [255, 1023, 4095][it % 3];
                    let stride = n + rnd() % 9;
                    let base: Vec<u16> = (0..(n - 1) * stride + n)
                        .map(|_| (rnd() % (max as usize + 1)) as u16)
                        .collect();
                    let sum: i64 = co.iter().map(|&v| (v as i64).abs()).sum();
                    let mut got = base.clone();
                    // SAFETY: AVX2 checked; `n` and `tx` as documented.
                    let ok = unsafe { inverse_add(&co, n, tx, &mut got, stride, max, nz_rows) };
                    assert!(ok || sum > MAX_ABS_SUM as i64, "{n} {tx:?} sum {sum}");
                    past += (ok && sum > MAX_ABS_SUM as i64) as usize;
                    let mut want = base;
                    if ok {
                        took += 1;
                        inverse_transform_add_rows_wide(
                            &co, n, tx, &mut want, stride, max, nz_rows,
                        );
                    } else {
                        declined += 1;
                    }
                    assert_eq!(got, want, "{n} {tx:?} rows {nz_rows} cols {nz_cols}");
                }
            }
        }
        assert!(
            took > 20_000 && declined > 2_000 && past > 500,
            "{took} {declined} {past}"
        );
    }
}
