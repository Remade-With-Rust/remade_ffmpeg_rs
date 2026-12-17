//! The deblocking kernels in 16-bit lanes (AVX2).
//!
//! Samples are at most 4095, so every quantity of the three filters fits 16
//! bits: the 15-tap sums reach `16 * 4095 + 8`, an unsigned 16-bit value. One
//! 8-sample edge is an SSE register to a position; two neighbouring edges of
//! the same width class filter together in one AVX register.
//!
//! The order of filtering is the one in [`crate::loopfilter`], up to edges that
//! share no sample: the columns of a horizontal pass, and the rows of a
//! vertical one.

use crate::loopfilter::{SbMasks, Thresh, MAX_LOOP_FILTER, MI_BLOCK_SIZE};
use std::arch::x86_64::*;

/// One filter level's thresholds, spread over the lanes of an edge.
#[derive(Clone, Copy)]
#[repr(C)]
struct Level {
    mblim: [i16; 8],
    lim: [i16; 8],
    hev: [i16; 8],
}

/// [`Level`] for every filter level.
pub(crate) struct Levels([Level; MAX_LOOP_FILTER + 1]);

impl Levels {
    pub(crate) fn new(thr: &[Thresh; MAX_LOOP_FILTER + 1]) -> Levels {
        Levels(thr.map(|t| Level {
            mblim: [t.mblim as i16; 8],
            lim: [t.lim as i16; 8],
            hev: [t.hev_thr as i16; 8],
        }))
    }
}

macro_rules! kernels {
    ($name:ident, $v:ty, $edges:literal,
     $and:ident, $or:ident, $andnot:ident, $add:ident, $sub:ident, $abs:ident, $max:ident,
     $min:ident, $gt:ident, $srai:ident, $srli:ident, $slli:ident, $blend:ident, $testz:ident,
     $set:ident, $zero:ident,
     $lo16:ident, $hi16:ident, $lo32:ident, $hi32:ident, $lo64:ident, $hi64:ident,
     $load_lanes:expr, $store_lanes:expr, $load_rows:expr, $store_rows:expr, $store_half:expr,
     $level:expr) => {
        mod $name {
            use super::*;

            /// Transpose an 8x8 tile of 16-bit samples, one in each 128-bit lane.
            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn transpose8(m: [$v; 8]) -> [$v; 8] {
                let (a0, a1) = ($lo16(m[0], m[1]), $hi16(m[0], m[1]));
                let (a2, a3) = ($lo16(m[2], m[3]), $hi16(m[2], m[3]));
                let (a4, a5) = ($lo16(m[4], m[5]), $hi16(m[4], m[5]));
                let (a6, a7) = ($lo16(m[6], m[7]), $hi16(m[6], m[7]));
                let (b0, b1) = ($lo32(a0, a2), $hi32(a0, a2));
                let (b2, b3) = ($lo32(a1, a3), $hi32(a1, a3));
                let (b4, b5) = ($lo32(a4, a6), $hi32(a4, a6));
                let (b6, b7) = ($lo32(a5, a7), $hi32(a5, a7));
                [
                    $lo64(b0, b4),
                    $hi64(b0, b4),
                    $lo64(b1, b5),
                    $hi64(b1, b5),
                    $lo64(b2, b6),
                    $hi64(b2, b6),
                    $lo64(b3, b7),
                    $hi64(b3, b7),
                ]
            }

            /// The 8x8 tile of columns `at..at + 8` from `edge`, as columns.
            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn load_tile(edge: *mut u16, stride: isize, at: isize) -> [$v; 8] {
                let mut m = [$zero(); 8];
                for (l, v) in m.iter_mut().enumerate() {
                    *v = $load_rows(edge.offset(l as isize * stride + at), stride);
                }
                transpose8(m)
            }

            #[target_feature(enable = "avx2")]
            #[inline]
            unsafe fn store_tile(edge: *mut u16, stride: isize, at: isize, cols: [$v; 8]) {
                for (l, v) in transpose8(cols).into_iter().enumerate() {
                    $store_rows(edge.offset(l as isize * stride + at), stride, v);
                }
            }

            /// Filter one edge of width class `W` (4, 8 or 16) in each 128-bit
            /// lane. `edge` is the first sample past the edge; `VERT` is a
            /// vertical edge, whose next one lies 8 rows below.
            ///
            /// # Safety
            /// AVX2; the samples within `W / 2` (at least 4) of the edge, on
            /// both sides and along it, are readable and writable.
            #[target_feature(enable = "avx2")]
            pub unsafe fn edge<const W: usize, const VERT: bool>(
                edge: *mut u16,
                stride: isize,
                levels: [&Level; $edges],
                bd: i32,
            ) {
                let n = if W == 16 { 8 } else { 4 };
                let mut p = [$zero(); 8];
                let mut q = [$zero(); 8];
                if VERT {
                    if W == 16 {
                        let lo = load_tile(edge, stride, -8);
                        for k in 0..8 {
                            p[k] = lo[7 - k];
                        }
                        q = load_tile(edge, stride, 0);
                    } else {
                        let t = load_tile(edge, stride, -4);
                        for k in 0..4 {
                            p[k] = t[3 - k];
                            q[k] = t[4 + k];
                        }
                    }
                } else {
                    for k in 0..n {
                        p[k] = $load_lanes(edge.offset(-(k as isize + 1) * stride));
                        q[k] = $load_lanes(edge.offset(k as isize * stride));
                    }
                }
                let [p0, p1, p2, p3, p4, p5, p6, p7] = p;
                let [q0, q1, q2, q3, q4, q5, q6, q7] = q;

                // Write back the `m` samples each side that may have changed.
                macro_rules! put {
                    (2, $np:expr, $nq:expr) => {{
                        let (np, nq): ([$v; 2], [$v; 2]) = ($np, $nq);
                        if VERT {
                            let (a, b) = ($lo16(np[1], np[0]), $hi16(np[1], np[0]));
                            let (c, d) = ($lo16(nq[0], nq[1]), $hi16(nq[0], nq[1]));
                            let rows = [$lo32(a, c), $hi32(a, c), $lo32(b, d), $hi32(b, d)];
                            for (l, v) in rows.into_iter().enumerate() {
                                let at = edge.offset(2 * l as isize * stride - 2);
                                $store_half(at, stride, v);
                            }
                        } else {
                            for k in 0..2 {
                                $store_lanes(edge.offset(-(k as isize + 1) * stride), np[k]);
                                $store_lanes(edge.offset(k as isize * stride), nq[k]);
                            }
                        }
                    }};
                    (3, $np:expr, $nq:expr) => {{
                        let (np, nq): ([$v; 3], [$v; 3]) = ($np, $nq);
                        if VERT {
                            let t = [p3, np[2], np[1], np[0], nq[0], nq[1], nq[2], q3];
                            store_tile(edge, stride, -4, t);
                        } else {
                            for k in 0..3 {
                                $store_lanes(edge.offset(-(k as isize + 1) * stride), np[k]);
                                $store_lanes(edge.offset(k as isize * stride), nq[k]);
                            }
                        }
                    }};
                }

                let ad = |a, b| $abs($sub(a, b));
                let sel = |m, a, b| $blend(b, a, m);
                let [mblim, lim, hev_thr] = $level(levels);

                // Where the edge is filtered at all.
                let (dp1, dq1) = (ad(p1, p0), ad(q1, q0));
                let d1 = $max(dp1, dq1);
                let steps = $max(
                    $max(d1, $max(ad(p3, p2), ad(p2, p1))),
                    $max(ad(q3, q2), ad(q2, q1)),
                );
                let grad = $add($slli::<1>(ad(p0, q0)), $srli::<1>(ad(p1, q1)));
                let off = $or($gt(steps, lim), $gt(grad, mblim));
                let ones = $set(-1);
                let mask = $andnot(off, ones);
                if $testz(mask, mask) != 0 {
                    return;
                }

                // filter4: a correction across the edge, clamped as the
                // reference's signed arithmetic is.
                let half = 1i16 << (bd - 1);
                let (lo, hi) = ($set(-half), $set(half - 1));
                let px = $set((1i32 << bd) as i16 - 1);
                let hev = $gt(d1, hev_thr);
                let clamp = |v| $max($min(v, hi), lo);
                let d0 = $sub(q0, p0);
                let filt = $and(clamp($sub(p1, q1)), hev);
                let filt = clamp($add(filt, $add(d0, $slli::<1>(d0))));
                let filt = $and(filt, mask);
                let f1 = $srai::<3>($min($add(filt, $set(4)), hi));
                let f2 = $srai::<3>($min($add(filt, $set(3)), hi));
                let pixel = |v| $min($max(v, $zero()), px);
                let f3 = $andnot(hev, $srai::<1>($add(f1, $set(1))));
                // (`filt` is 0 off the mask, and so are all three shifts.)
                let r0 = [pixel($add(p0, f2)), pixel($add(p1, f3))];
                let s0 = [pixel($sub(q0, f1)), pixel($sub(q1, f3))];
                if W == 4 {
                    put!(2, r0, s0);
                    return;
                }

                // filter8, where the samples are flat out to 3 from the edge.
                let ft = $set(1i16 << (bd - 8));
                let flat = $max(
                    $max(d1, $max(ad(p2, p0), ad(q2, q0))),
                    $max(ad(p3, p0), ad(q3, q0)),
                );
                let use8 = $andnot($gt(flat, ft), mask);
                if $testz(use8, use8) != 0 {
                    put!(2, r0, s0);
                    return;
                }
                // Each sum is the last with two samples out and two in.
                let next = |w, out: ($v, $v), inn: ($v, $v)| {
                    $add($sub(w, $add(out.0, out.1)), $add(inn.0, inn.1))
                };
                let w = $add($add($slli::<1>($add(p3, p2)), $add(p3, p1)), $add(p0, q0));
                let w = $add(w, $set(4));
                let e2 = $srli::<3>(w);
                let w = next(w, (p3, p2), (p1, q1));
                let e1 = $srli::<3>(w);
                let w = next(w, (p3, p1), (p0, q2));
                let e0 = $srli::<3>(w);
                let w = next(w, (p3, p0), (q0, q3));
                let g0 = $srli::<3>(w);
                let w = next(w, (p2, q0), (q1, q3));
                let g1 = $srli::<3>(w);
                let w = next(w, (p1, q1), (q2, q3));
                let g2 = $srli::<3>(w);
                let r = [
                    sel(use8, e0, r0[0]),
                    sel(use8, e1, r0[1]),
                    sel(use8, e2, p2),
                ];
                let s = [
                    sel(use8, g0, s0[0]),
                    sel(use8, g1, s0[1]),
                    sel(use8, g2, q2),
                ];
                if W == 8 {
                    put!(3, r, s);
                    return;
                }

                // filter16, where they are flat out to 7.
                let flat2 = $max(
                    $max($max(ad(p4, p0), ad(q4, q0)), $max(ad(p5, p0), ad(q5, q0))),
                    $max($max(ad(p6, p0), ad(q6, q0)), $max(ad(p7, p0), ad(q7, q0))),
                );
                let use16 = $andnot($gt(flat2, ft), use8);
                if $testz(use16, use16) != 0 {
                    put!(3, r, s);
                    return;
                }
                let w = $add($sub($slli::<3>(p7), p7), $slli::<1>(p6));
                let w = $add($add(w, $add(p5, p4)), $add($add(p3, p2), $add(p1, p0)));
                let w = $add(w, $add(q0, $set(8)));
                let wide = |w, old| sel(use16, $srli::<4>(w), old);
                let n6 = wide(w, p6);
                let w = next(w, (p7, p6), (p5, q1));
                let n5 = wide(w, p5);
                let w = next(w, (p7, p5), (p4, q2));
                let n4 = wide(w, p4);
                let w = next(w, (p7, p4), (p3, q3));
                let n3 = wide(w, p3);
                let w = next(w, (p7, p3), (p2, q4));
                let n2 = wide(w, r[2]);
                let w = next(w, (p7, p2), (p1, q5));
                let n1 = wide(w, r[1]);
                let w = next(w, (p7, p1), (p0, q6));
                let n0 = wide(w, r[0]);
                let w = next(w, (p7, p0), (q0, q7));
                let m0 = wide(w, s[0]);
                let w = next(w, (p6, q0), (q1, q7));
                let m1 = wide(w, s[1]);
                let w = next(w, (p5, q1), (q2, q7));
                let m2 = wide(w, s[2]);
                let w = next(w, (p4, q2), (q3, q7));
                let m3 = wide(w, q3);
                let w = next(w, (p3, q3), (q4, q7));
                let m4 = wide(w, q4);
                let w = next(w, (p2, q4), (q5, q7));
                let m5 = wide(w, q5);
                let w = next(w, (p1, q5), (q6, q7));
                let m6 = wide(w, q6);
                if VERT {
                    store_tile(edge, stride, -8, [p7, n6, n5, n4, n3, n2, n1, n0]);
                    store_tile(edge, stride, 0, [m0, m1, m2, m3, m4, m5, m6, q7]);
                } else {
                    for (k, v) in [n0, n1, n2, n3, n4, n5, n6].into_iter().enumerate() {
                        $store_lanes(edge.offset(-(k as isize + 1) * stride), v);
                    }
                    for (k, v) in [m0, m1, m2, m3, m4, m5, m6].into_iter().enumerate() {
                        $store_lanes(edge.offset(k as isize * stride), v);
                    }
                }
            }
        }
    };
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load1(p: *const u16) -> __m128i {
    _mm_loadu_si128(p as *const __m128i)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store1(p: *mut u16, v: __m128i) {
    _mm_storeu_si128(p as *mut __m128i, v)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_row1(p: *const u16, _: isize) -> __m128i {
    load1(p)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_row1(p: *mut u16, _: isize, v: __m128i) {
    store1(p, v)
}
/// Four samples to each of two consecutive rows.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_half1(p: *mut u16, stride: isize, v: __m128i) {
    _mm_storel_epi64(p as *mut __m128i, v);
    _mm_storeh_pd(p.offset(stride) as *mut f64, _mm_castsi128_pd(v));
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn level1([a]: [&Level; 1]) -> [__m128i; 3] {
    [
        load1(a.mblim.as_ptr() as *const u16),
        load1(a.lim.as_ptr() as *const u16),
        load1(a.hev.as_ptr() as *const u16),
    ]
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pair(a: __m128i, b: __m128i) -> __m256i {
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load2(p: *const u16) -> __m256i {
    _mm256_loadu_si256(p as *const __m256i)
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store2(p: *mut u16, v: __m256i) {
    _mm256_storeu_si256(p as *mut __m256i, v)
}
/// Eight samples of a row and of the row 8 below it.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_row2(p: *const u16, stride: isize) -> __m256i {
    pair(load1(p), load1(p.offset(8 * stride)))
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_row2(p: *mut u16, stride: isize, v: __m256i) {
    store1(p, _mm256_castsi256_si128(v));
    store1(p.offset(8 * stride), _mm256_extracti128_si256::<1>(v));
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store_half2(p: *mut u16, stride: isize, v: __m256i) {
    store_half1(p, stride, _mm256_castsi256_si128(v));
    let below = _mm256_extracti128_si256::<1>(v);
    store_half1(p.offset(8 * stride), stride, below);
}
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn level2([a, b]: [&Level; 2]) -> [__m256i; 3] {
    let ([a0, a1, a2], [b0, b1, b2]) = (level1([a]), level1([b]));
    [pair(a0, b0), pair(a1, b1), pair(a2, b2)]
}

kernels!(
    one,
    __m128i,
    1,
    _mm_and_si128,
    _mm_or_si128,
    _mm_andnot_si128,
    _mm_add_epi16,
    _mm_sub_epi16,
    _mm_abs_epi16,
    _mm_max_epi16,
    _mm_min_epi16,
    _mm_cmpgt_epi16,
    _mm_srai_epi16,
    _mm_srli_epi16,
    _mm_slli_epi16,
    _mm_blendv_epi8,
    _mm_testz_si128,
    _mm_set1_epi16,
    _mm_setzero_si128,
    _mm_unpacklo_epi16,
    _mm_unpackhi_epi16,
    _mm_unpacklo_epi32,
    _mm_unpackhi_epi32,
    _mm_unpacklo_epi64,
    _mm_unpackhi_epi64,
    load1,
    store1,
    load_row1,
    store_row1,
    store_half1,
    level1
);
kernels!(
    two,
    __m256i,
    2,
    _mm256_and_si256,
    _mm256_or_si256,
    _mm256_andnot_si256,
    _mm256_add_epi16,
    _mm256_sub_epi16,
    _mm256_abs_epi16,
    _mm256_max_epi16,
    _mm256_min_epi16,
    _mm256_cmpgt_epi16,
    _mm256_srai_epi16,
    _mm256_srli_epi16,
    _mm256_slli_epi16,
    _mm256_blendv_epi8,
    _mm256_testz_si256,
    _mm256_set1_epi16,
    _mm256_setzero_si256,
    _mm256_unpacklo_epi16,
    _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi32,
    _mm256_unpackhi_epi32,
    _mm256_unpacklo_epi64,
    _mm256_unpackhi_epi64,
    load2,
    store2,
    load_row2,
    store_row2,
    store_half2,
    level2
);

/// Filter the horizontal edges of `mask` (one bit per 8 columns) in the row at
/// `row`, neighbouring ones in pairs.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn horiz<const W: usize>(
    row: *mut u16,
    stride: isize,
    mut mask: u32,
    lv: &Levels,
    lfl: &[u8; MI_BLOCK_SIZE],
    bd: i32,
) {
    while mask != 0 {
        let col = mask.trailing_zeros() as usize & 7;
        let at = row.add(col * 8);
        let a = &lv.0[lfl[col] as usize & 63];
        if mask >> col & 2 != 0 {
            let b = &lv.0[lfl[(col + 1) & 7] as usize & 63];
            two::edge::<W, false>(at, stride, [a, b], bd);
            mask &= mask - 1;
        } else {
            one::edge::<W, false>(at, stride, [a], bd);
        }
        mask &= mask - 1;
    }
}

/// Deblock one superblock of one plane: every vertical edge, then every
/// horizontal one. `origin` is its first sample, `rows` how many 8-sample rows
/// of it (from the mask row step) lie in the frame.
///
/// # Safety
/// AVX2. The masks name only edges whose filter window lies inside the plane:
/// on the frame's first column and row the caller passes `left` / `top` to
/// drop them.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn superblock(
    origin: *mut u16,
    stride: isize,
    m: &SbMasks,
    lfl: &[u8; MI_BLOCK_SIZE * MI_BLOCK_SIZE],
    lv: &Levels,
    ss_y: usize,
    rows: usize,
    left: bool,
    top: bool,
    last_row_4x4: bool,
    bd: i32,
) {
    let levels = |r: usize| -> &[u8; MI_BLOCK_SIZE] {
        // SAFETY: `r < 8`, so the row is inside the 64 entries.
        unsafe { &*(lfl.as_ptr().add((r & 7) * MI_BLOCK_SIZE) as *const [u8; MI_BLOCK_SIZE]) }
    };
    // Mask rows advance by the vertical subsampling; `i` counts 8-sample rows.
    let n = rows.div_ceil(1 << ss_y);
    let border = if left { !1u32 } else { !0 };
    let mut i = 0;
    while i < n {
        let r = (i << ss_y) & 7;
        let y = origin.offset(i as isize * 8 * stride);
        let masks = |r: usize| {
            let r = r & 7;
            let c = [m.v16[r] & border, m.v8[r] & border, m.v4[r] & border];
            (c, m.m4x4_int[r])
        };
        let (a, ai) = masks(r);
        let la = levels(r);
        if i + 1 < n {
            // Two rows together, column by column.
            let r2 = r + (1 << ss_y);
            let (b, bi) = masks(r2);
            let lb = levels(r2);
            let mut any = a[0] | a[1] | a[2] | ai | b[0] | b[1] | b[2] | bi;
            while any != 0 {
                let col = any.trailing_zeros() as usize & 7;
                let (at, below) = (y.add(col * 8), y.offset(8 * stride).add(col * 8));
                let ta = &lv.0[la[col] as usize & 63];
                let tb = &lv.0[lb[col] as usize & 63];
                macro_rules! column {
                    ($w:literal, $at:expr, $below:expr, $a:expr, $b:expr) => {
                        match ($a >> col & 1 != 0, $b >> col & 1 != 0) {
                            (true, true) => two::edge::<$w, true>($at, stride, [ta, tb], bd),
                            (true, false) => one::edge::<$w, true>($at, stride, [ta], bd),
                            (false, true) => one::edge::<$w, true>($below, stride, [tb], bd),
                            (false, false) => {}
                        }
                    };
                }
                column!(16, at, below, a[0], b[0]);
                column!(8, at, below, a[1], b[1]);
                column!(4, at, below, a[2], b[2]);
                column!(4, at.add(4), below.add(4), ai, bi);
                any &= any - 1;
            }
            i += 2;
        } else {
            let mut any = a[0] | a[1] | a[2] | ai;
            while any != 0 {
                let col = any.trailing_zeros() as usize & 7;
                let at = y.add(col * 8);
                let ta = &lv.0[la[col] as usize & 63];
                let bit = 1 << col;
                if a[0] & bit != 0 {
                    one::edge::<16, true>(at, stride, [ta], bd);
                }
                if a[1] & bit != 0 {
                    one::edge::<8, true>(at, stride, [ta], bd);
                }
                if a[2] & bit != 0 {
                    one::edge::<4, true>(at, stride, [ta], bd);
                }
                if ai & bit != 0 {
                    one::edge::<4, true>(at.add(4), stride, [ta], bd);
                }
                any &= any - 1;
            }
            i += 1;
        }
    }

    for i in 0..n {
        let r = (i << ss_y) & 7;
        let y = origin.offset(i as isize * 8 * stride);
        let l = levels(r);
        if !(top && i == 0) {
            horiz::<16>(y, stride, m.m16x16[r], lv, l, bd);
            horiz::<8>(y, stride, m.m8x8[r], lv, l, bd);
            horiz::<4>(y, stride, m.m4x4[r], lv, l, bd);
        }
        if !(last_row_4x4 && i + 1 == n) {
            let inner = y.offset(4 * stride);
            horiz::<4>(inner, stride, m.m4x4_int[r], lv, l, bd);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loopfilter::scalar_ref::filter_edge;

    fn rng() -> impl FnMut(usize) -> usize {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        move |n| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as usize % n
        }
    }

    /// One edge and a pair of them against the per-sample reference: every
    /// width, both directions, all bit depths, different levels in a pair, over
    /// content that takes each filter and mixes them along an edge.
    #[test]
    fn edges_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rnd = rng();
        let stride = 48usize;
        let base = 16 * stride + 16;
        let mut changed = 0;
        for it in 0..30_000usize {
            let bd = [8, 10, 12][it % 3];
            let scale = 1usize << (bd - 8);
            let top = 256 * scale;
            // A level and sharpness as the frame header would give them.
            let mut thr = || {
                let (lvl, sharp) = (1 + rnd(63) as i32, rnd(8) as i32);
                let mut lim = lvl >> ((sharp > 0) as i32 + (sharp > 4) as i32);
                if sharp > 0 {
                    lim = lim.min(9 - sharp);
                }
                let lim = lim.max(1);
                let s = bd - 8;
                Thresh {
                    lim: lim << s,
                    mblim: (2 * (lvl + 2) + lim) << s,
                    hev_thr: (lvl >> 4) << s,
                }
            };
            let t = [thr(), thr()];
            let mut all = [Thresh::default(); MAX_LOOP_FILTER + 1];
            (all[1], all[2]) = (t[0], t[1]);
            let lv = Levels::new(&all);
            let noise = [1, 2, 3, 12, 60, 256][rnd(6)] * scale;
            let (mid, step) = (rnd(top), rnd(40 * scale));
            let buf: Vec<u16> = (0..stride * 48)
                .map(|i| {
                    let side = (i % stride >= 16) as usize ^ (i / stride >= 16) as usize;
                    // Some lines are noisier than others.
                    let n = if (i / stride + i % stride) % 7 == 0 {
                        noise
                    } else {
                        noise.min(2 * scale)
                    };
                    (mid + side * step + rnd(n)).min(top - 1) as u16
                })
                .collect();
            for vert in [false, true] {
                for width in [4usize, 8, 16] {
                    for two_edges in [false, true] {
                        let mut want = buf.clone();
                        for k in 0..8 * (1 + two_edges as usize) {
                            let (at, across) = if vert {
                                (base + k * stride, 1)
                            } else {
                                (base + k, stride)
                            };
                            filter_edge(&mut want, at, across, width, &t[k / 8], bd);
                        }
                        let mut got = buf.clone();
                        let at = got[base..].as_mut_ptr();
                        let (a, b, s) = (&lv.0[1], &lv.0[2], stride as isize);
                        // SAFETY: AVX2 checked; the buffer has 16 samples and
                        // rows on every side of the edge.
                        unsafe {
                            match (width, vert, two_edges) {
                                (4, false, false) => one::edge::<4, false>(at, s, [a], bd),
                                (8, false, false) => one::edge::<8, false>(at, s, [a], bd),
                                (16, false, false) => one::edge::<16, false>(at, s, [a], bd),
                                (4, true, false) => one::edge::<4, true>(at, s, [a], bd),
                                (8, true, false) => one::edge::<8, true>(at, s, [a], bd),
                                (16, true, false) => one::edge::<16, true>(at, s, [a], bd),
                                (4, false, true) => two::edge::<4, false>(at, s, [a, b], bd),
                                (8, false, true) => two::edge::<8, false>(at, s, [a, b], bd),
                                (16, false, true) => two::edge::<16, false>(at, s, [a, b], bd),
                                (4, true, true) => two::edge::<4, true>(at, s, [a, b], bd),
                                (8, true, true) => two::edge::<8, true>(at, s, [a, b], bd),
                                _ => two::edge::<16, true>(at, s, [a, b], bd),
                            }
                        }
                        changed += (want != buf) as usize;
                        assert!(got == want, "bd {bd} w {width} vert {vert} two {two_edges}");
                    }
                }
            }
        }
        assert!(changed > 100_000, "{changed}");
    }
}
