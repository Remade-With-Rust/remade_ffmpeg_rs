//! Vorbis filterbank: the Vorbis window + forward MDCT, matched to lewton's IMDCT.
//!
//! Vorbis windows both on encode (here) and decode (during overlap-add). The window
//! satisfies the Princen–Bradley condition `w[i]² + w[i+n/2]² = 1`, so
//! encode-window → forward-MDCT → IMDCT → decode-window → 50%-overlap-add perfectly
//! reconstructs the input. lewton's IMDCT is an *unnormalized* DCT-IV + unfold, so the
//! forward transform carries the `2/M` normalization (verified by the round-trip test).

use crate::simd::{as_blocks, as_blocks_mut, with_avx};
use std::borrow::Cow;
use std::cell::RefCell;
use std::f32::consts::PI;
use std::f64::consts::PI as PI64;
use std::sync::OnceLock;

/// The Vorbis window slope (rising half), length `n_half = blocksize/2`:
/// `slope[x] = sin(π/2 · sin²(π/2 · (x+½)/n_half))`.
pub fn window_slope(n_half: usize) -> Vec<f32> {
    (0..n_half)
        .map(|x| {
            let v = (0.5 * PI * (x as f32 + 0.5) / n_half as f32).sin();
            (0.5 * PI * v * v).sin()
        })
        .collect()
}

/// The full symmetric Vorbis window of length `blocksize` (both neighbours same size).
pub fn vorbis_window(blocksize: usize) -> Vec<f32> {
    let n_half = blocksize / 2;
    let slope = window_slope(n_half);
    let mut w = vec![0.0f32; blocksize];
    w[..n_half].copy_from_slice(&slope);
    for i in n_half..blocksize {
        w[i] = slope[blocksize - 1 - i];
    }
    w
}

/// Block-switching Vorbis window of size `n`, matched to lewton's decode windowing. A long block
/// adjacent to a short one gets a *narrow* (`short/2`) transition ramp on that side
/// instead of the full `n/2` ramp; short blocks (`n = short`) are always symmetric. `prev_long` /
/// `next_long` are the neighbour block sizes. The ramp regions are lewton's `left/right_win_*`:
/// full side → `[0, n/2)` / `[n/2, n)`; transition side → `[(n∓short)/4, (n±short)/4)` centred on
/// `n/4` / `3n/4`. The analysis window here is the same as the synthesis window (Princen–Bradley).
pub fn vorbis_window_bs(n: usize, short: usize, prev_long: bool, next_long: bool) -> Vec<f32> {
    let (lws, lwe) = if prev_long {
        (0, n / 2)
    } else {
        ((n - short) / 4, (n + short) / 4)
    };
    let (rws, rwe) = if next_long {
        (n / 2, n)
    } else {
        ((3 * n - short) / 4, (3 * n + short) / 4)
    };
    let lslope = window_slope(lwe - lws);
    let rslope = window_slope(rwe - rws);
    let mut w = vec![0.0f32; n];
    for (i, s) in (lws..lwe).zip(&lslope) {
        w[i] = *s;
    }
    for wi in w[lwe..rws].iter_mut() {
        *wi = 1.0;
    }
    for i in rws..rwe {
        w[i] = rslope[rwe - 1 - i];
    }
    w
}

/// The place of a block size in a table of what is computed once for each that the encoder uses.
fn kept_at(n: usize) -> Option<usize> {
    [256, 512, 1024, 2048].iter().position(|&kept| kept == n)
}

/// [`vorbis_window_bs`], computed once per shape for the block sizes the encoder uses.
pub(crate) fn window_for(
    n: usize,
    short: usize,
    prev_long: bool,
    next_long: bool,
) -> Cow<'static, [f32]> {
    static KEPT: [[OnceLock<Vec<f32>>; 4]; 4] = [const { [const { OnceLock::new() }; 4] }; 4];
    let window = || vorbis_window_bs(n, short, prev_long, next_long);
    // Blocks of 2048 go with ones of 256, and all the others with ones of 512 or their own size.
    let usual = short == if n == 2048 { 256 } else { n.min(512) };
    match kept_at(n).filter(|_| usual) {
        Some(size) => {
            let shape = usize::from(prev_long) * 2 + usize::from(next_long);
            Cow::Borrowed(KEPT[size][shape].get_or_init(window))
        }
        None => Cow::Owned(window()),
    }
}

/// Lewton's per-block window regions `(left_win_start, right_win_start)` for size `n`. The decoder
/// emits `right_win_start − left_win_start` PCM samples per block, so these drive the encoder's
/// output cursor + read position (block reads `n` samples starting `left_win_start` before its
/// first output sample).
pub fn window_bounds(n: usize, short: usize, prev_long: bool, next_long: bool) -> (usize, usize) {
    let lws = if prev_long { 0 } else { (n - short) / 4 };
    let rws = if next_long {
        n / 2
    } else {
        (3 * n - short) / 4
    };
    (lws, rws)
}

/// In-place radix-2 Cooley–Tukey FFT (forward, `exp(-i2πkn/N)`) of data already in bit-reversed
/// order; `re.len()` must be a power of two and equal `im.len()`. Walks precomputed per-stage
/// twiddles (`tw_c`/`tw_s`, flattened over stages), so a transform is pure multiply-add. The plain
/// form of what [`transform`] does in blocks of four; small sizes and the tests use it.
fn butterfly_stages(re: &mut [f64], im: &mut [f64], tw_c: &[f64], tw_s: &[f64]) {
    let n = re.len();
    let (mut tw_c, mut tw_s) = (tw_c, tw_s);
    let mut half = 1usize;
    while half < n {
        let ((wr, rest_c), (wi, rest_s)) = (tw_c.split_at(half), tw_s.split_at(half));
        let blocks = re.chunks_exact_mut(2 * half);
        for (re, im) in blocks.zip(im.chunks_exact_mut(2 * half)) {
            let ((ra, rb), (ia, ib)) = (re.split_at_mut(half), im.split_at_mut(half));
            let a = ra.iter_mut().zip(ia);
            let b = rb.iter_mut().zip(ib);
            for (((ra, ia), (rb, ib)), (cr, ci)) in a.zip(b).zip(wr.iter().zip(wi)) {
                let tr = cr * *rb - ci * *ib;
                let ti = cr * *ib + ci * *rb;
                *rb = *ra - tr;
                *ib = *ia - ti;
                *ra += tr;
                *ia += ti;
            }
        }
        (tw_c, tw_s) = (rest_c, rest_s);
        half *= 2;
    }
}

/// Precomputed MDCT twiddles for one block size: pre-rotation, post-rotation, and the FFT's
/// per-stage factors — so a transform touches no `cos`/`sin` at runtime.
struct MdctTwiddles {
    pre_c: Vec<f64>,
    pre_s: Vec<f64>,
    post_c: Vec<f64>,
    post_s: Vec<f64>,
    fft_c: Vec<f64>,
    fft_s: Vec<f64>,
    /// Where point `p` goes in the FFT's input: its index with the bits reversed.
    place: Vec<u16>,
}

impl MdctTwiddles {
    fn build(n: usize) -> MdctTwiddles {
        // N/4-FFT MDCT: fold N→L=N/2, an M=N/4 complex FFT, pre/post rotations
        // (shares the exact cosine basis with the direct oracle — see mdct_forward).
        let l = n / 2;
        let m = n / 4;
        let (mut pre_c, mut pre_s) = (vec![0f64; m], vec![0f64; m]);
        for p in 0..m {
            let th = PI64 * (4.0 * p as f64 + 1.0) / (4.0 * l as f64);
            pre_c[p] = th.cos();
            pre_s[p] = th.sin();
        }
        let (mut post_c, mut post_s) = (vec![0f64; m], vec![0f64; m]);
        for p in 0..m {
            let ph = PI64 * p as f64 / l as f64;
            post_c[p] = ph.cos();
            post_s[p] = ph.sin();
        }
        // FFT stage twiddles for the M-point transform (flattened over stages).
        let (mut fft_c, mut fft_s) = (Vec::new(), Vec::new());
        let mut len = 2usize;
        while len <= m {
            for k in 0..len / 2 {
                let ang = -2.0 * PI64 * k as f64 / len as f64;
                fft_c.push(ang.cos());
                fft_s.push(ang.sin());
            }
            len <<= 1;
        }
        let bits = m.trailing_zeros();
        let place = (0..m as u32).map(|p| (p.reverse_bits() >> (32 - bits)) as u16);
        MdctTwiddles {
            place: place.collect(),
            pre_c,
            pre_s,
            post_c,
            post_s,
            fft_c,
            fft_s,
        }
    }
}

/// The block sizes the encoder uses get cached twiddles; any other size (tests) builds a fresh set
/// on demand.
fn mdct_twiddles(n: usize) -> Option<&'static MdctTwiddles> {
    static KEPT: [OnceLock<MdctTwiddles>; 4] = [const { OnceLock::new() }; 4];
    kept_at(n).map(|size| KEPT[size].get_or_init(|| MdctTwiddles::build(n)))
}

/// Forward MDCT (O(N log N)): `blocksize` windowed samples → `blocksize/2` coefficients, matched
/// to lewton's IMDCT. The textbook N/4 method — fold the N real inputs to L=N/2 (TDAC), pack into
/// M=N/4 complex with a pre-rotation, one **M-point** FFT, then a post-rotation unpacks the N/2
/// coefficients (4× fewer FFT points than a length-N transform). The `2/M` (=`2/l`) Vorbis scale
/// replaces AAC's `×2`; the cosine basis is identical, so this matches `mdct_direct` (the
/// test-only O(N²) oracle) within f32 rounding. `blocksize` is a power of two ≥ 4.
pub fn mdct_forward(xw: &[f32]) -> Vec<f32> {
    let n = xw.len();
    let (l, m) = (n / 2, n / 4);
    if n < 8 {
        return mdct_direct_f64(xw);
    }
    let owned;
    let tw = match mdct_twiddles(n) {
        Some(t) => t,
        None => {
            owned = MdctTwiddles::build(n);
            &owned
        }
    };
    let mut out = crate::kernels::zeros(l);
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.resize(2 * m, 0.0);
        let (re, im) = scratch.split_at_mut(m);
        if m >= 16 {
            transform(xw, tw, re, im, &mut out);
        } else {
            transform_plain(xw, tw, re, im, &mut out);
        }
    });
    out
}

/// Fold, rotate, FFT, rotate, one value at a time.
fn transform_plain(xw: &[f32], tw: &MdctTwiddles, re: &mut [f64], im: &mut [f64], out: &mut [f32]) {
    fold_and_rotate(xw, tw, re, im);
    butterfly_stages(re, im, &tw.fft_c, &tw.fft_s);
    // Post-rotate W = V·e^{-iπp/L}; X[2p]=Re(W), X[L-1-2p]=-Im(W); output scaled ×(2/M). Written
    // in output order: the even line of pair `p` with the odd one of `m - 1 - p`.
    let scale = 2.0 / out.len() as f64;
    let points = re.iter().zip(&*im).zip(tw.post_c.iter().zip(&tw.post_s));
    let pairs = points.clone().zip(points.rev());
    for (o, (((vr, vi), (c, s)), ((ur, ui), (uc, us)))) in out.chunks_exact_mut(2).zip(pairs) {
        o[0] = (scale * (vr * c + vi * s)) as f32;
        o[1] = (scale * (ur * us - ui * uc)) as f32;
    }
}

/// Four neighbouring values.
type Quad = [f64; 4];

/// Four complex points, real and imaginary parts.
type Points = (Quad, Quad);

/// `f` in each lane.
#[inline(always)]
fn lanes(f: impl Fn(usize) -> f64) -> Quad {
    std::array::from_fn(f)
}

/// `(a + b·w, a - b·w)`.
#[inline(always)]
fn butterfly(a: Points, b: Points, w: Points) -> (Points, Points) {
    let tr = lanes(|i| w.0[i] * b.0[i] - w.1[i] * b.1[i]);
    let ti = lanes(|i| w.0[i] * b.1[i] + w.1[i] * b.0[i]);
    let sum = (lanes(|i| a.0[i] + tr[i]), lanes(|i| a.1[i] + ti[i]));
    let dif = (lanes(|i| a.0[i] - tr[i]), lanes(|i| a.1[i] - ti[i]));
    (sum, dif)
}

/// [`transform_plain`] for `re.len() >= 16`, four lanes wide: the same products and sums, so the
/// same bits. The fold, the bit reversal and the first two FFT stages are one walk, and the later
/// stages go two at a time, so a point is loaded and stored about half as often.
fn transform(xw: &[f32], tw: &MdctTwiddles, re: &mut [f64], im: &mut [f64], out: &mut [f32]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx") {
        // SAFETY: AVX was just detected, and the lengths are what `first_pass_avx` asserts.
        unsafe { first_pass_avx(xw, tw, re, im) };
        later_passes(re, im, tw, out);
        return;
    }
    first_pass(xw, tw, re, im);
    later_passes(re, im, tw, out);
}

with_avx!(
    fn later_passes = later_passes_body(
        re: &mut [f64],
        im: &mut [f64],
        tw: &MdctTwiddles,
        out: &mut [f32]
    )
);

#[inline(always)]
fn later_passes_body(re: &mut [f64], im: &mut [f64], tw: &MdctTwiddles, out: &mut [f32]) {
    late_stages(re, im, &tw.fft_c[3..], &tw.fft_s[3..]);
    post_rotate(re, im, tw, out);
}

/// [`first_pass`] in AVX: the compiler takes its lanes apart again.
///
/// # Safety
/// AVX must be available. The lengths are asserted.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn first_pass_avx(xw: &[f32], tw: &MdctTwiddles, re: &mut [f64], im: &mut [f64]) {
    use std::arch::x86_64::*;
    let m = re.len();
    // Every access below is within `4 * m` samples, `m` rotations and `m` points: `k + 4 <= m / 2`,
    // and `place` holds multiples of 4 below `m` for indices below `m / 4`.
    assert!(m >= 16 && m.is_power_of_two() && xw.len() == 4 * m && im.len() == m);
    assert!(tw.pre_c.len() == m && tw.pre_s.len() == m && tw.place.len() == m);
    assert!(tw.fft_c.len() >= 3 && tw.fft_s.len() >= 3);
    let (a, pre_c, pre_s) = (xw.as_ptr(), tw.pre_c.as_ptr(), tw.pre_s.as_ptr());
    let (b, c, d) = (a.add(m), a.add(2 * m), a.add(3 * m));
    // Samples `2k, 2k + 2, ..` from the front, and `m - 1 - 2k, m - 3 - 2k, ..` from the back.
    let front = |x: *const f32, k: usize| {
        let (lo, hi) = (_mm_loadu_ps(x.add(2 * k)), _mm_loadu_ps(x.add(2 * k + 4)));
        _mm256_cvtps_pd(_mm_shuffle_ps::<0b10_00_10_00>(lo, hi))
    };
    let back = |x: *const f32, k: usize| {
        let x = x.add(m - 8 - 2 * k);
        let (lo, hi) = (_mm_loadu_ps(x), _mm_loadu_ps(x.add(4)));
        _mm256_cvtps_pd(_mm_shuffle_ps::<0b01_11_01_11>(hi, lo))
    };
    let minus = _mm256_set1_pd(-0.0);
    let minus_sum = |x, y| _mm256_sub_pd(_mm256_xor_pd(x, minus), y);
    let rotate = |yr, yi, p: usize| {
        let (c, s) = (_mm256_loadu_pd(pre_c.add(p)), _mm256_loadu_pd(pre_s.add(p)));
        (
            _mm256_add_pd(_mm256_mul_pd(yr, c), _mm256_mul_pd(yi, s)),
            _mm256_sub_pd(_mm256_mul_pd(yi, c), _mm256_mul_pd(yr, s)),
        )
    };
    let first = |k: usize| {
        let yr = minus_sum(back(c, k), front(d, k));
        rotate(yr, _mm256_sub_pd(back(a, k), front(b, k)), k)
    };
    let second = |k: usize| {
        let yr = _mm256_sub_pd(front(a, k), back(b, k));
        rotate(yr, minus_sum(front(c, k), back(d, k)), m / 2 + k)
    };
    let butterfly = |a: (__m256d, __m256d), b: (__m256d, __m256d), w: (__m256d, __m256d)| {
        let tr = _mm256_sub_pd(_mm256_mul_pd(w.0, b.0), _mm256_mul_pd(w.1, b.1));
        let ti = _mm256_add_pd(_mm256_mul_pd(w.0, b.1), _mm256_mul_pd(w.1, b.0));
        let sum = (_mm256_add_pd(a.0, tr), _mm256_add_pd(a.1, ti));
        (sum, (_mm256_sub_pd(a.0, tr), _mm256_sub_pd(a.1, ti)))
    };
    let twiddle = |i: usize| (_mm256_set1_pd(tw.fft_c[i]), _mm256_set1_pd(tw.fft_s[i]));
    let (w0, w1, w2) = (twiddle(0), twiddle(1), twiddle(2));
    let store_columns = |r: [__m256d; 4], places: &[u16; 4], to: *mut f64| {
        let (lo0, hi0) = (
            _mm256_unpacklo_pd(r[0], r[1]),
            _mm256_unpackhi_pd(r[0], r[1]),
        );
        let (lo1, hi1) = (
            _mm256_unpacklo_pd(r[2], r[3]),
            _mm256_unpackhi_pd(r[2], r[3]),
        );
        let at = |i: usize| to.add(usize::from(places[i]));
        _mm256_storeu_pd(at(0), _mm256_permute2f128_pd::<0x20>(lo0, lo1));
        _mm256_storeu_pd(at(1), _mm256_permute2f128_pd::<0x20>(hi0, hi1));
        _mm256_storeu_pd(at(2), _mm256_permute2f128_pd::<0x31>(lo0, lo1));
        _mm256_storeu_pd(at(3), _mm256_permute2f128_pd::<0x31>(hi0, hi1));
    };
    for (q, places) in as_blocks::<_, 4>(&tw.place[..m / 4]).iter().enumerate() {
        let r = 4 * q;
        let (p0, p1) = butterfly(first(r), second(r), w0);
        let (p2, p3) = butterfly(first(r + m / 4), second(r + m / 4), w0);
        let (o0, o2) = butterfly(p0, p2, w1);
        let (o1, o3) = butterfly(p1, p3, w2);
        store_columns([o0.0, o1.0, o2.0, o3.0], places, re.as_mut_ptr());
        store_columns([o0.1, o1.1, o2.1, o3.1], places, im.as_mut_ptr());
    }
}

/// [`fold_and_rotate`] and the stages of half-length 1 and 2. Point `r` and those a quarter, a half
/// and three quarters further on make up one block of four FFT inputs, so four neighbouring `r` are
/// four such blocks side by side, and a transpose puts each in its place.
#[inline(always)]
fn first_pass(xw: &[f32], tw: &MdctTwiddles, re: &mut [f64], im: &mut [f64]) {
    let m = re.len();
    let (ab, cd) = xw.split_at(2 * m);
    let ((a, b), (c, d)) = (ab.split_at(m), cd.split_at(m));
    // Samples `2k, 2k + 2, ..` from the front, and `m - 1 - 2k, m - 3 - 2k, ..` from the back.
    let front = |x: &[f32], k: usize| {
        let x: [f32; 8] = x[2 * k..2 * k + 8].try_into().expect("eight");
        lanes(|i| f64::from(x[2 * i]))
    };
    let back = |x: &[f32], k: usize| {
        let x: [f32; 8] = x[m - 8 - 2 * k..m - 2 * k].try_into().expect("eight");
        lanes(|i| f64::from(x[7 - 2 * i]))
    };
    let (pre_c, pre_s) = (as_blocks::<_, 4>(&tw.pre_c), as_blocks::<_, 4>(&tw.pre_s));
    let rotate = |yr: Quad, yi: Quad, p: usize| {
        let (c, s) = (pre_c[p / 4], pre_s[p / 4]);
        let r = lanes(|i| yr[i] * c[i] + yi[i] * s[i]);
        (r, lanes(|i| yi[i] * c[i] - yr[i] * s[i]))
    };
    // Points `p = k..` and `p = m/2 + k..` (see `fold_and_rotate`).
    let first = |k: usize| {
        let (c, d, a, b) = (back(c, k), front(d, k), back(a, k), front(b, k));
        rotate(lanes(|i| -c[i] - d[i]), lanes(|i| a[i] - b[i]), k)
    };
    let second = |k: usize| {
        let (a, b, c, d) = (front(a, k), back(b, k), front(c, k), back(d, k));
        rotate(lanes(|i| a[i] - b[i]), lanes(|i| -c[i] - d[i]), m / 2 + k)
    };
    let twiddle = |i: usize| ([tw.fft_c[i]; 4], [tw.fft_s[i]; 4]);
    let (w0, w1, w2) = (twiddle(0), twiddle(1), twiddle(2));
    for (q, places) in as_blocks::<_, 4>(&tw.place[..m / 4]).iter().enumerate() {
        let r = 4 * q;
        let (p0, p1) = butterfly(first(r), second(r), w0);
        let (p2, p3) = butterfly(first(r + m / 4), second(r + m / 4), w0);
        let (o0, o2) = butterfly(p0, p2, w1);
        let (o1, o3) = butterfly(p1, p3, w2);
        store_columns([o0.0, o1.0, o2.0, o3.0], places, re);
        store_columns([o0.1, o1.1, o2.1, o3.1], places, im);
    }
}

/// Column `i` of `rows` to `to[places[i]..][..4]`.
#[inline(always)]
fn store_columns(rows: [Quad; 4], places: &[u16; 4], to: &mut [f64]) {
    for (i, &at) in places.iter().enumerate() {
        let column = lanes(|j| rows[j][i]);
        to[usize::from(at)..][..4].copy_from_slice(&column);
    }
}

/// The FFT stages from half-length 4 up; the twiddles start there too.
#[inline(always)]
fn late_stages(re: &mut [f64], im: &mut [f64], mut tw_c: &[f64], mut tw_s: &[f64]) {
    let n = re.len();
    let mut half = 4;
    while 2 * half < n {
        let h = half / 4; // in blocks of four
        let (w_c, w_s) = (&as_blocks::<_, 4>(tw_c)[..h], &as_blocks::<_, 4>(tw_s)[..h]);
        let next_c = as_blocks::<_, 4>(&tw_c[half..]).split_at(h);
        let next_s = as_blocks::<_, 4>(&tw_s[half..]).split_at(h);
        let (u_c, v_c) = (next_c.0, &next_c.1[..h]);
        let (u_s, v_s) = (next_s.0, &next_s.1[..h]);
        let blocks = as_blocks_mut::<_, 4>(re).chunks_exact_mut(4 * h);
        for (re, im) in blocks.zip(as_blocks_mut::<_, 4>(im).chunks_exact_mut(4 * h)) {
            let [ar, br, cr, dr] = quarters(re, h);
            let [ai, bi, ci, di] = quarters(im, h);
            for j in 0..h {
                let w = (w_c[j], w_s[j]);
                let (a, b) = butterfly((ar[j], ai[j]), (br[j], bi[j]), w);
                let (c, d) = butterfly((cr[j], ci[j]), (dr[j], di[j]), w);
                let (a, c) = butterfly(a, c, (u_c[j], u_s[j]));
                let (b, d) = butterfly(b, d, (v_c[j], v_s[j]));
                ((ar[j], ai[j]), (br[j], bi[j])) = (a, b);
                ((cr[j], ci[j]), (dr[j], di[j])) = (c, d);
            }
        }
        (tw_c, tw_s) = (&tw_c[3 * half..], &tw_s[3 * half..]);
        half *= 4;
    }
    if half < n {
        let h = half / 4;
        let (w_c, w_s) = (&as_blocks::<_, 4>(tw_c)[..h], &as_blocks::<_, 4>(tw_s)[..h]);
        let (ar, br) = as_blocks_mut::<_, 4>(re).split_at_mut(h);
        let (ai, bi) = as_blocks_mut::<_, 4>(im).split_at_mut(h);
        let (ai, br, bi) = (&mut ai[..h], &mut br[..h], &mut bi[..h]);
        for j in 0..h {
            let (a, b) = butterfly((ar[j], ai[j]), (br[j], bi[j]), (w_c[j], w_s[j]));
            ((ar[j], ai[j]), (br[j], bi[j])) = (a, b);
        }
    }
}

/// `s` in four parts of `h`.
#[inline(always)]
fn quarters(s: &mut [Quad], h: usize) -> [&mut [Quad]; 4] {
    let (a, rest) = s.split_at_mut(h);
    let (b, rest) = rest.split_at_mut(h);
    let (c, d) = rest.split_at_mut(h);
    [a, b, c, &mut d[..h]]
}

/// The last step of [`transform_plain`].
#[inline(always)]
fn post_rotate(re: &[f64], im: &[f64], tw: &MdctTwiddles, out: &mut [f32]) {
    let scale = 2.0 / out.len() as f64;
    let (re, im) = (as_blocks::<_, 4>(re), as_blocks::<_, 4>(im));
    let (post_c, post_s) = (as_blocks::<_, 4>(&tw.post_c), as_blocks::<_, 4>(&tw.post_s));
    let points = re.iter().zip(im).zip(post_c.iter().zip(post_s));
    let pairs = points.clone().zip(points.rev());
    let outs = as_blocks_mut::<_, 8>(out).iter_mut();
    for (o, (((vr, vi), (c, s)), ((ur, ui), (uc, us)))) in outs.zip(pairs) {
        let even: [f32; 4] =
            std::array::from_fn(|i| (scale * (vr[i] * c[i] + vi[i] * s[i])) as f32);
        let odd: [f32; 4] =
            std::array::from_fn(|i| (scale * (ur[i] * us[i] - ui[i] * uc[i])) as f32);
        *o = std::array::from_fn(|i| {
            if i % 2 == 0 {
                even[i / 2]
            } else {
                odd[3 - i / 2]
            }
        });
    }
}

thread_local! {
    /// The FFT's working storage (real parts, then imaginary), kept between transforms.
    static SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

/// TDAC-fold the N windowed samples to L = N/2 and pack them into M = N/4 complex points with the
/// pre-rotation `v[p] = (y[2p] + i·y[L-1-2p])·e^{-iπ(4p+1)/4L}`, each stored where the FFT wants it.
///
/// With the input in quarters `a b c d`, the fold is `y = [-c_r - d, a - b_r]` (`_r` reversed), so
/// points in the first half of `p` read `c`, `d` / `a`, `b` and those in the second half read `a`,
/// `b` / `c`, `d`: two straight loops, without a test per sample.
fn fold_and_rotate(xw: &[f32], tw: &MdctTwiddles, re: &mut [f64], im: &mut [f64]) {
    let m = re.len();
    let (ab, cd) = xw.split_at(xw.len() / 2);
    let ((a, b), (c, d)) = (ab.split_at(m), cd.split_at(m));
    let rotation = tw.pre_c.iter().zip(&tw.pre_s).zip(&tw.place);
    let mut store = |yr: f64, yi: f64, ((cos, sin), at): ((&f64, &f64), &u16)| {
        let at = usize::from(*at) & (m - 1);
        re[at] = yr * cos + yi * sin;
        im[at] = yi * cos - yr * sin;
    };
    let first = c.rchunks_exact(2).zip(d.chunks_exact(2));
    let first = first.zip(a.rchunks_exact(2).zip(b.chunks_exact(2)));
    for (((c, d), (a, b)), r) in first.zip(rotation.clone()) {
        let yr = -f64::from(c[1]) - f64::from(d[0]);
        let yi = f64::from(a[1]) - f64::from(b[0]);
        store(yr, yi, r);
    }
    let second = a.chunks_exact(2).zip(b.rchunks_exact(2));
    let second = second.zip(c.chunks_exact(2).zip(d.rchunks_exact(2)));
    for (((a, b), (c, d)), r) in second.zip(rotation.skip(m / 2)) {
        let yr = f64::from(a[0]) - f64::from(b[1]);
        let yi = -f64::from(c[0]) - f64::from(d[1]);
        store(yr, yi, r);
    }
}

/// Direct O(N²) MDCT in `f64` — the tiny-size (`N<4`) fallback the FFT path can't handle.
fn mdct_direct_f64(xw: &[f32]) -> Vec<f32> {
    let big_n = xw.len();
    let m = big_n / 2;
    let scale = 2.0 / m as f64;
    let inv_m = PI64 / m as f64;
    let mut out = vec![0.0f32; m];
    for (k, o) in out.iter_mut().enumerate() {
        let kf = k as f64 + 0.5;
        let mut acc = 0.0f64;
        for (n, &s) in xw.iter().enumerate() {
            acc += s as f64 * (inv_m * (n as f64 + 0.5 + m as f64 / 2.0) * kf).cos();
        }
        *o = (acc * scale) as f32;
    }
    out
}

/// Direct O(N²) MDCT with a per-call `cos` — the scalar oracle the table path is checked against.
#[cfg(test)]
pub fn mdct_direct(xw: &[f32]) -> Vec<f32> {
    let big_n = xw.len();
    let m = big_n / 2;
    let scale = 2.0 / m as f32;
    let inv_m = PI / m as f32;
    let mut out = vec![0.0f32; m];
    for (k, o) in out.iter_mut().enumerate() {
        let kf = k as f32 + 0.5;
        let mut acc = 0.0f32;
        for (n, &s) in xw.iter().enumerate() {
            acc += s * (inv_m * (n as f32 + 0.5 + m as f32 / 2.0) * kf).cos();
        }
        *o = acc * scale;
    }
    out
}

/// Window a block in place (encode-side analysis window).
pub fn apply_window(block: &mut [f32], window: &[f32]) {
    for (s, w) in block.iter_mut().zip(window) {
        *s *= *w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_4;

    /// The cached-table + vectorized MDCT must match the direct O(N²) oracle within f32 rounding.
    #[test]
    fn table_mdct_matches_direct() {
        for &bs in &[256usize, 2048] {
            let sig: Vec<f32> = (0..bs)
                .map(|i| (0.03 * i as f32).sin() + 0.2 * (0.11 * i as f32).cos())
                .collect();
            let fast = mdct_forward(&sig);
            let direct = mdct_direct(&sig);
            for (a, b) in fast.iter().zip(&direct) {
                assert!(
                    (a - b).abs() <= 1e-3 * (1.0 + b.abs()),
                    "bs={bs}: {a} vs {b}"
                );
            }
        }
    }

    /// The four-lane transform against the plain one, bit for bit, zeros of both signs included.
    #[test]
    fn transform_matches_plain() {
        for n in [64usize, 128, 256, 512, 1024, 2048, 4096] {
            for coded in [n, n / 3, 1, 0] {
                let xw: Vec<f32> = (0..n)
                    .map(|i| match (i * 7919 + 13) % 1009 {
                        _ if i >= coded => 0.0,
                        v if v % 11 == 0 => -0.0,
                        v => v as f32 / 504.0 - 1.0,
                    })
                    .collect();
                let tw = MdctTwiddles::build(n);
                let (mut re, mut im) = (vec![0.0; n / 4], vec![0.0; n / 4]);
                let (mut got, mut want) = (vec![0.0; n / 2], vec![0.0; n / 2]);
                transform(&xw, &tw, &mut re, &mut im, &mut got);
                transform_plain(&xw, &tw, &mut re, &mut im, &mut want);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "n={n} coded={coded}");
                first_pass(&xw, &tw, &mut re, &mut im);
                later_passes_body(&mut re, &mut im, &tw, &mut got);
                assert_eq!(bits(&got), bits(&want), "portable, n={n} coded={coded}");
            }
        }
    }

    /// Block switching TDAC: a mixed long→short-run→long sequence, analysis-windowed + MDCT'd per
    /// block, then IMDCT + synthesis-windowed + overlap-added at lewton's positions, must
    /// reconstruct the input in the steady region. Validates `vorbis_window_bs` + `window_bounds`.
    #[test]
    fn block_switch_windows_reconstruct() {
        // (n, prev_long, next_long) — 3 long, a long→short transition, 8 shorts, short→long, 2 long.
        let mut seq: Vec<(usize, bool, bool)> = vec![
            (2048, true, true),
            (2048, true, true),
            (2048, true, true),
            (2048, true, false), // last long before the short run (next is short)
        ];
        for _ in 0..8 {
            seq.push((256, true, true)); // shorts are always symmetric
        }
        seq.push((2048, false, true)); // resuming long (prev is short)
        seq.push((2048, true, true));
        seq.push((2048, true, true));

        let total = 16384usize;
        let signal: Vec<f32> = (0..total)
            .map(|i| {
                let t = i as f32;
                let base = 0.5 * (0.02 * t).sin() + 0.3 * (0.09 * t + 0.7).sin();
                // a transient burst mid-stream (where the short run sits)
                let tr = if (7000..7200).contains(&i) {
                    0.8 * (0.9 * t).sin()
                } else {
                    0.0
                };
                base + tr
            })
            .collect();

        let mut out = vec![0.0f32; total + 4096];
        let mut cursor: i64 = 0;
        for &(n, pl, nl) in &seq {
            let (lws, rws) = window_bounds(n, 256, pl, nl);
            let pos = cursor - lws as i64;
            let mut block = vec![0.0f32; n];
            for (i, b) in block.iter_mut().enumerate() {
                let s = pos + i as i64;
                if s >= 0 && (s as usize) < total {
                    *b = signal[s as usize];
                }
            }
            let w = vorbis_window_bs(n, 256, pl, nl);
            apply_window(&mut block, &w);
            let coeffs = mdct_forward(&block);
            let mut y = imdct_lewton(&coeffs);
            apply_window(&mut y, &w);
            for (i, &yi) in y.iter().enumerate() {
                let s = pos + i as i64;
                if s >= 0 && (s as usize) < out.len() {
                    out[s as usize] += yi;
                }
            }
            cursor += (rws - lws) as i64;
        }
        // Steady region (fully overlapped, spans the transition) must match the input.
        let mut max_err = 0.0f32;
        for i in 4000..cursor as usize - 2048 {
            max_err = max_err.max((out[i] - signal[i]).abs());
        }
        assert!(
            max_err < 1e-2,
            "block-switch reconstruction error {max_err}"
        );
    }

    /// Princen–Bradley: `w[i]² + w[i+n/2]² == 1`.
    #[test]
    fn window_satisfies_princen_bradley() {
        for &bs in &[256usize, 2048] {
            let w = vorbis_window(bs);
            let half = bs / 2;
            for i in 0..half {
                let s = w[i] * w[i] + w[i + half] * w[i + half];
                assert!((s - 1.0).abs() < 1e-5, "bs={bs} i={i} sum={s}");
            }
        }
    }

    // --- lewton's IMDCT, ported verbatim for round-trip validation ---

    fn dct_iv_slow(buffer: &mut [f32]) {
        let x = buffer.to_vec();
        let n = buffer.len();
        let nmask = (n << 3) - 1;
        let mcos: Vec<f32> = (0..8 * n)
            .map(|i| (FRAC_PI_4 * (i as f32) / (n as f32)).cos())
            .collect();
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc += x[j] * mcos[((2 * i + 1) * (2 * j + 1)) & nmask];
            }
            buffer[i] = acc;
        }
    }

    fn inverse_mdct_slow(buffer: &mut [f32]) {
        let n = buffer.len();
        let n4 = n >> 2;
        let n2 = n >> 1;
        let n3_4 = n - n4;
        let mut temp = buffer[0..n2].to_vec();
        dct_iv_slow(&mut temp);
        buffer[..n4].copy_from_slice(&temp[n4..2 * n4]);
        for i in n4..n3_4 {
            buffer[i] = -temp[n3_4 - i - 1];
        }
        for i in n3_4..n {
            buffer[i] = -temp[i - n3_4];
        }
    }

    /// M coefficients → N=2M time samples via lewton's exact IMDCT.
    fn imdct_lewton(coeffs: &[f32]) -> Vec<f32> {
        let m = coeffs.len();
        let mut buffer = vec![0.0f32; 2 * m];
        buffer[0..m].copy_from_slice(coeffs);
        inverse_mdct_slow(&mut buffer);
        buffer
    }

    /// End-to-end TDAC: window → forward MDCT → lewton IMDCT → window → overlap-add
    /// must reconstruct the input in steady state. Validates the MDCT *and* the 2/M scale.
    #[test]
    fn mdct_imdct_reconstructs_via_overlap_add() {
        for &bs in &[256usize, 2048] {
            let hop = bs / 2;
            let w = vorbis_window(bs);
            let siglen = bs * 4;
            // A deterministic mixed-tone signal (no RNG in this env).
            let signal: Vec<f32> = (0..siglen)
                .map(|i| {
                    let t = i as f32;
                    0.6 * (0.02 * t).sin() + 0.3 * (0.11 * t + 0.7).sin() + 0.1 * (0.37 * t).cos()
                })
                .collect();
            let mut out = vec![0.0f32; siglen];
            let mut pos = 0;
            while pos + bs <= siglen {
                let mut block = signal[pos..pos + bs].to_vec();
                apply_window(&mut block, &w);
                let coeffs = mdct_forward(&block);
                let mut y = imdct_lewton(&coeffs);
                apply_window(&mut y, &w);
                for i in 0..bs {
                    out[pos + i] += y[i];
                }
                pos += hop;
            }
            // Steady-state region (fully overlapped) must match the input.
            let mut max_err = 0.0f32;
            for i in bs..(siglen - bs) {
                max_err = max_err.max((out[i] - signal[i]).abs());
            }
            assert!(max_err < 1e-3, "bs={bs} max reconstruction error {max_err}");
        }
    }
}
