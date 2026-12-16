//! Motion compensation for 8-bit content (AVX2).
//!
//! Planes hold `u16` samples whatever the bit depth. At 8 bits each fits a
//! byte, so a pair of them fits a lane and `pmaddubsw` applies two taps to 16
//! outputs at once, where the kernels in [`crate::inter`] widen to 32 bits.
//!
//! The four tap-pair products are summed with saturation, the one that can be
//! largest last. Only a sum past 32767 or below -32768 can saturate, and those
//! round and clamp to 255 and 0 whatever their size, so the output equals the
//! 32-bit kernels' (`matches_wide_kernels`).

use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Rows of the 2-D intermediate: a 64-high block and the 7 rows of tap reach.
const TMP_ROWS: usize = 64 + 7;

macro_rules! per_width {
    ($name:ident, $v:ty, $load:ident, $store:ident, $set16:ident, $maddubs:ident, $adds:ident,
     $add:ident, $min:ident, $max:ident, $hrs:ident, $zero:ident, $or:ident, $sll:ident,
     $avg:ident, $ptr:ty) => {
        mod $name {
            use super::*;

            /// `[f0 f1 ..]`, `[f2 f3 ..]`, ...: one tap pair to a register.
            #[target_feature(enable = "avx2")]
            #[inline]
            pub unsafe fn taps(f: &[i32; 8]) -> [$v; 4] {
                let p = |k: usize| $set16(((f[k + 1] << 8) | (f[k] & 0xff)) as i16);
                [p(0), p(2), p(4), p(6)]
            }

            /// The filtered, rounded and clamped outputs of four tap-pair
            /// inputs, each holding two neighbouring samples to a lane.
            #[target_feature(enable = "avx2")]
            #[inline]
            pub unsafe fn filter(x: [$v; 4], f: &[$v; 4]) -> $v {
                let a = $maddubs(x[0], f[0]);
                let b = $maddubs(x[1], f[1]);
                let c = $maddubs(x[2], f[2]);
                let d = $maddubs(x[3], f[3]);
                // The outer pairs are small, so they cannot saturate with the
                // smaller inner one; the larger comes last.
                let s = $add($add(a, d), $min(b, c));
                let s = $adds(s, $max(b, c));
                // `(s + 64) >> 7`.
                let s = $hrs(s, $set16(1 << (15 - 7)));
                $min($max(s, $zero()), $set16(255))
            }

            /// Vertical 8-tap over one column strip of this width.
            #[target_feature(enable = "avx2")]
            #[inline]
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn vert<const AVG: bool>(
                src: *const u16,
                ss: usize,
                f: &[$v; 4],
                dst: *mut u16,
                ds: usize,
                h: usize,
            ) {
                let row = |y: usize| $load(src.add(y * ss) as *const $ptr);
                // Rows `y` and `y + 1` in the two bytes of each lane.
                let mut last = row(0);
                let mut pairs = [$zero(); 8];
                for (k, p) in pairs.iter_mut().enumerate().take(6) {
                    let next = row(k + 1);
                    *p = $or(last, $sll::<8>(next));
                    last = next;
                }
                // Two output rows a step, over alternating pairs.
                for y in (0..h).step_by(2) {
                    let (n0, n1) = (row(y + 7), row(y + 8));
                    pairs[6] = $or(last, $sll::<8>(n0));
                    pairs[7] = $or(n0, $sll::<8>(n1));
                    last = n1;
                    let mut even = filter([pairs[0], pairs[2], pairs[4], pairs[6]], f);
                    let mut odd = filter([pairs[1], pairs[3], pairs[5], pairs[7]], f);
                    let (d0, d1) = (
                        dst.add(y * ds) as *mut $ptr,
                        dst.add((y + 1) * ds) as *mut $ptr,
                    );
                    if AVG {
                        even = $avg(even, $load(d0));
                        odd = $avg(odd, $load(d1));
                    }
                    $store(d0, even);
                    $store(d1, odd);
                    for k in 0..6 {
                        pairs[k] = pairs[k + 2];
                    }
                }
            }
        }
    };
}

per_width!(
    x4,
    __m128i,
    _mm_loadl_epi64,
    _mm_storel_epi64,
    _mm_set1_epi16,
    _mm_maddubs_epi16,
    _mm_adds_epi16,
    _mm_add_epi16,
    _mm_min_epi16,
    _mm_max_epi16,
    _mm_mulhrs_epi16,
    _mm_setzero_si128,
    _mm_or_si128,
    _mm_slli_epi16,
    _mm_avg_epu16,
    __m128i
);
per_width!(
    x8,
    __m128i,
    _mm_loadu_si128,
    _mm_storeu_si128,
    _mm_set1_epi16,
    _mm_maddubs_epi16,
    _mm_adds_epi16,
    _mm_add_epi16,
    _mm_min_epi16,
    _mm_max_epi16,
    _mm_mulhrs_epi16,
    _mm_setzero_si128,
    _mm_or_si128,
    _mm_slli_epi16,
    _mm_avg_epu16,
    __m128i
);
per_width!(
    x16,
    __m256i,
    _mm256_loadu_si256,
    _mm256_storeu_si256,
    _mm256_set1_epi16,
    _mm256_maddubs_epi16,
    _mm256_adds_epi16,
    _mm256_add_epi16,
    _mm256_min_epi16,
    _mm256_max_epi16,
    _mm256_mulhrs_epi16,
    _mm256_setzero_si256,
    _mm256_or_si256,
    _mm256_slli_epi16,
    _mm256_avg_epu16,
    __m256i
);

/// Byte positions of the sample pair `(j + k, j + k + 1)` for outputs `j`, in a
/// register packed from samples `0..8` and then `second..second + 8`.
const fn pair_mask(k: usize, second: usize) -> [u8; 32] {
    let mut m = [0u8; 32];
    let mut j = 0;
    while j < 32 {
        let s = (j % 16) / 2 + k + j % 2;
        // A 4-wide output never reaches past sample 10, its second half.
        m[j] = if s < 8 {
            s as u8
        } else if s - second < 8 {
            (8 + s - second) as u8
        } else {
            0x80
        };
        j += 1;
    }
    m
}

const fn pair_masks(second: usize) -> [[u8; 32]; 4] {
    [
        pair_mask(0, second),
        pair_mask(2, second),
        pair_mask(4, second),
        pair_mask(6, second),
    ]
}

/// For 8 outputs a lane: samples `0..8` and `7..15`.
static MASK_8: [[u8; 32]; 4] = pair_masks(7);
/// For 4 outputs a lane: samples `0..8` and `3..11`.
static MASK_4: [[u8; 32]; 4] = pair_masks(3);

/// Horizontal 8-tap over a `W x h` block. `src` is the first tap of the first
/// output.
///
/// # Safety
/// AVX2; `h` rows of `W + 7` readable samples, each at most 255; `h` writable
/// rows of `W`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn horiz<const W: usize, const AVG: bool>(
    src: *const u16,
    ss: usize,
    f: &[__m256i; 4],
    dst: *mut u16,
    ds: usize,
    h: usize,
) {
    let masks = if W == 4 { &MASK_4 } else { &MASK_8 };
    let m = |k: usize| _mm256_loadu_si256(masks[k].as_ptr() as *const __m256i);
    let m = [m(0), m(1), m(2), m(3)];
    if W >= 16 {
        for y in 0..h {
            let (s, d) = (src.add(y * ss), dst.add(y * ds));
            for x in (0..W).step_by(16) {
                // Lanes: samples 0..8, 7..15 | 8..16, 15..23.
                let a = _mm256_loadu_si256(s.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(s.add(x + 7) as *const __m256i);
                let b = _mm256_packus_epi16(a, b);
                let t = |k: usize| _mm256_shuffle_epi8(b, m[k]);
                let mut v = x16::filter([t(0), t(1), t(2), t(3)], f);
                let d = d.add(x) as *mut __m256i;
                if AVG {
                    v = _mm256_avg_epu16(v, _mm256_loadu_si256(d));
                }
                _mm256_storeu_si256(d, v);
            }
        }
        return;
    }
    // Two rows at a time, one to a lane.
    let second = if W == 4 { 3 } else { 7 };
    for y in (0..h).step_by(2) {
        // An odd last row is filtered twice and stored once.
        let two = y + 1 < h;
        let (s0, d0) = (src.add(y * ss), dst.add(y * ds));
        let (s1, d1) = if two {
            (s0.add(ss), d0.add(ds))
        } else {
            (s0, d0)
        };
        let rows = |k: usize| {
            _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_loadu_si128(s0.add(k) as *const __m128i)),
                _mm_loadu_si128(s1.add(k) as *const __m128i),
            )
        };
        let b = _mm256_packus_epi16(rows(0), rows(second));
        let t = |k: usize| _mm256_shuffle_epi8(b, m[k]);
        let v = x16::filter([t(0), t(1), t(2), t(3)], f);
        let mut v0 = _mm256_castsi256_si128(v);
        let mut v1 = _mm256_extracti128_si256::<1>(v);
        let (p0, p1) = (d0 as *mut __m128i, d1 as *mut __m128i);
        if W == 4 {
            if AVG {
                v0 = _mm_avg_epu16(v0, _mm_loadl_epi64(p0));
                v1 = _mm_avg_epu16(v1, _mm_loadl_epi64(p1));
            }
            _mm_storel_epi64(p0, v0);
            if two {
                _mm_storel_epi64(p1, v1);
            }
        } else {
            if AVG {
                v0 = _mm_avg_epu16(v0, _mm_loadu_si128(p0));
                v1 = _mm_avg_epu16(v1, _mm_loadu_si128(p1));
            }
            _mm_storeu_si128(p0, v0);
            if two {
                _mm_storeu_si128(p1, v1);
            }
        }
    }
}

/// Vertical 8-tap over a `W x h` block, `h` even. `src` is the first tap row.
///
/// # Safety
/// AVX2; `h + 7` rows of `W` readable samples, each at most 255; `h` writable
/// rows of `W`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn vert<const W: usize, const AVG: bool>(
    src: *const u16,
    ss: usize,
    f: &[i32; 8],
    dst: *mut u16,
    ds: usize,
    h: usize,
) {
    match W {
        4 => x4::vert::<AVG>(src, ss, &x4::taps(f), dst, ds, h),
        8 => x8::vert::<AVG>(src, ss, &x8::taps(f), dst, ds, h),
        _ => {
            let f = x16::taps(f);
            for x in (0..W).step_by(16) {
                x16::vert::<AVG>(src.add(x), ss, &f, dst.add(x), ds, h);
            }
        }
    }
}

/// # Safety
/// As [`predict`], for a `W`-wide block.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn block<const W: usize, const AVG: bool>(
    src: *const u16,
    ss: usize,
    fx: Option<&[i32; 8]>,
    fy: Option<&[i32; 8]>,
    dst: *mut u16,
    ds: usize,
    h: usize,
) {
    match (fx, fy) {
        (Some(fx), None) => horiz::<W, AVG>(src.sub(3), ss, &x16::taps(fx), dst, ds, h),
        (None, Some(fy)) => vert::<W, AVG>(src.sub(3 * ss), ss, fy, dst, ds, h),
        (Some(fx), Some(fy)) => {
            let mut tmp = MaybeUninit::<[[u16; 64]; TMP_ROWS]>::uninit();
            let t = tmp.as_mut_ptr() as *mut u16;
            horiz::<W, false>(src.sub(3 * ss + 3), ss, &x16::taps(fx), t, W, h + 7);
            vert::<W, AVG>(t, W, fy, dst, ds, h);
        }
        (None, None) => {
            for y in 0..h {
                let (s, d) = (src.add(y * ss), dst.add(y * ds));
                if W == 4 {
                    let (s, d) = (s as *const __m128i, d as *mut __m128i);
                    let mut v = _mm_loadl_epi64(s);
                    if AVG {
                        v = _mm_avg_epu16(v, _mm_loadl_epi64(d));
                    }
                    _mm_storel_epi64(d, v);
                } else if W == 8 {
                    let (s, d) = (s as *const __m128i, d as *mut __m128i);
                    let mut v = _mm_loadu_si128(s);
                    if AVG {
                        v = _mm_avg_epu16(v, _mm_loadu_si128(d));
                    }
                    _mm_storeu_si128(d, v);
                } else {
                    for x in (0..W).step_by(16) {
                        let (s, d) = (s.add(x) as *const __m256i, d.add(x) as *mut __m256i);
                        let mut v = _mm256_loadu_si256(s);
                        if AVG {
                            v = _mm256_avg_epu16(v, _mm256_loadu_si256(d));
                        }
                        _mm256_storeu_si256(d, v);
                    }
                }
            }
        }
    }
}

/// Predict a `w x h` block from `src`, its full-pel origin in the reference;
/// `fx` / `fy` are the filters of the directions with a sub-pel phase. `avg`
/// averages into `dst`. Returns `false`, having written nothing, for a block
/// shape motion compensation does not use.
///
/// # Safety
/// AVX2. Samples in reach of the filters (3 before and 4 after the block in
/// each filtered direction) are readable at stride `ss` and at most 255. `h`
/// rows of `w` at stride `ds` are writable, and readable with `avg`. The two
/// do not overlap.
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn predict(
    src: *const u16,
    ss: usize,
    fx: Option<&[i32; 8]>,
    fy: Option<&[i32; 8]>,
    dst: *mut u16,
    ds: usize,
    w: usize,
    h: usize,
    avg: bool,
) -> bool {
    if h % 2 != 0 || h > 64 {
        return false;
    }
    macro_rules! go {
        ($w:literal) => {
            if avg {
                block::<$w, true>(src, ss, fx, fy, dst, ds, h)
            } else {
                block::<$w, false>(src, ss, fx, fy, dst, ds, h)
            }
        };
    }
    match w {
        4 => go!(4),
        8 => go!(8),
        16 => go!(16),
        32 => go!(32),
        64 => go!(64),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inter::SUBPEL_FILTERS;

    /// Every filter, phase pair kind, block shape and averaging against the
    /// definition, on noise and on content built to reach the largest sums.
    #[test]
    fn matches_definition() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as usize
        };
        let fir = |v: [i32; 8], f: &[i32; 8]| {
            let sum: i32 = v.iter().zip(f).map(|(a, b)| a * b).sum();
            ((sum + 64) >> 7).clamp(0, 255)
        };
        let shapes: Vec<(usize, usize)> = [4, 8, 16, 32, 64]
            .iter()
            .flat_map(|&w| [4, 8, 16, 32, 64].map(|h| (w, h)))
            .collect();
        for filter in &SUBPEL_FILTERS {
            for px in 0..16 {
                for py in 0..16 {
                    let (w, h) = shapes[(rnd()) % shapes.len()];
                    let (fx, fy) = (&filter[px], &filter[py]);
                    // Exactly the samples in reach, so an overread shows up
                    // under a sanitizer.
                    let (l, t) = (3 * (px != 0) as usize, 3 * (py != 0) as usize);
                    let (cols, rows) = (w + l + l / 3 * 4, h + t + t / 3 * 4);
                    let ss = cols + rnd() % 5;
                    let kind = rnd() % 3;
                    let src: Vec<u16> = (0..(rows - 1) * ss + cols)
                        .map(|i| match kind {
                            0 => (rnd() % 256) as u16,
                            // 255 under the positive taps, 0 under the rest.
                            1 => 255 * (fx[(i % ss) % 8] > 0) as u16,
                            _ => 255 * (fy[(i / ss) % 8] <= 0) as u16,
                        })
                        .collect();
                    let at = |x: i32, y: i32| {
                        let p = (y + t as i32) as usize * ss + (x + l as i32) as usize;
                        src[p] as i32
                    };
                    let row = |x: i32, y: i32| match px {
                        0 => at(x, y),
                        _ => fir(std::array::from_fn(|k| at(x + k as i32 - 3, y)), fx),
                    };
                    for avg in [false, true] {
                        let ds = w + rnd() % 5;
                        let base: Vec<u16> = (0..h * ds).map(|_| (rnd() % 256) as u16).collect();
                        let mut got = base.clone();
                        // SAFETY: AVX2 checked; `src` holds the block and its
                        // tap reach, `got` the block.
                        let done = unsafe {
                            predict(
                                src.as_ptr().add(t * ss + l),
                                ss,
                                (px != 0).then_some(fx),
                                (py != 0).then_some(fy),
                                got.as_mut_ptr(),
                                ds,
                                w,
                                h,
                                avg,
                            )
                        };
                        assert!(done);
                        let mut want = base;
                        for y in 0..h {
                            for x in 0..w {
                                let (xi, yi) = (x as i32, y as i32);
                                let v = match py {
                                    0 => row(xi, yi),
                                    _ => {
                                        fir(std::array::from_fn(|k| row(xi, yi + k as i32 - 3)), fy)
                                    }
                                };
                                let d = &mut want[y * ds + x];
                                *d = if avg {
                                    ((v + *d as i32 + 1) >> 1) as u16
                                } else {
                                    v as u16
                                };
                            }
                        }
                        assert!(got == want, "{px} {py} {w}x{h} avg {avg} kind {kind}");
                    }
                }
            }
        }
    }

    /// The order of the saturating sum: for every filter and phase, the two
    /// outer pairs and the smaller inner one stay inside `i16` together.
    #[test]
    fn only_the_last_addition_can_saturate() {
        for f in SUBPEL_FILTERS.iter().flatten().filter(|f| f[3] != 128) {
            let hi = |k: usize| 255 * (f[k].max(0) + f[k + 1].max(0));
            let lo = |k: usize| 255 * (f[k].min(0) + f[k + 1].min(0));
            for k in [0, 2, 4, 6] {
                assert!(hi(k) <= i16::MAX as i32 && lo(k) >= i16::MIN as i32);
                assert!(f[k].abs() < 128 && f[k + 1].abs() < 128);
            }
            // min(b, c) is at most the smaller of the two maxima.
            assert!(hi(0) + hi(6) + hi(2).min(hi(4)) <= i16::MAX as i32, "{f:?}");
            assert!(lo(0) + lo(6) + lo(2).min(lo(4)) >= i16::MIN as i32, "{f:?}");
            // A saturated total still clamps to the right end.
            assert!(lo(0) + lo(2) + lo(4) + lo(6) >= i16::MIN as i32);
        }
    }
}
