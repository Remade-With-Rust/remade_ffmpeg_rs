//! Vorbis filterbank: the Vorbis window + forward MDCT, matched to lewton's IMDCT.
//!
//! Vorbis windows both on encode (here) and decode (during overlap-add). The window
//! satisfies the Princen–Bradley condition `w[i]² + w[i+n/2]² = 1`, so
//! encode-window → forward-MDCT → IMDCT → decode-window → 50%-overlap-add perfectly
//! reconstructs the input. lewton's IMDCT is an *unnormalized* DCT-IV + unfold, so the
//! forward transform carries the `2/M` normalization (verified by the round-trip test).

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

/// The short blocksize used for the long-block transition ramps (Vorbis mode-0 / `blocksize_0`).
pub const BS0: usize = 256;

/// Block-switching Vorbis window of size `n`, matched to lewton's decode windowing. A long block
/// (`n = 2048`) adjacent to a short one gets a *narrow* (`BS0/2`) transition ramp on that side
/// instead of the full `n/2` ramp; short blocks (`n = 256`) are always symmetric. `prev_long` /
/// `next_long` are the neighbour block sizes. The ramp regions are lewton's `left/right_win_*`:
/// full side → `[0, n/2)` / `[n/2, n)`; transition side → `[(n∓BS0)/4, (n±BS0)/4)` centred on
/// `n/4` / `3n/4`. The analysis window here is the same as the synthesis window (Princen–Bradley).
pub fn vorbis_window_bs(n: usize, prev_long: bool, next_long: bool) -> Vec<f32> {
    let (lws, lwe) = if prev_long {
        (0, n / 2)
    } else {
        ((n - BS0) / 4, (n + BS0) / 4)
    };
    let (rws, rwe) = if next_long {
        (n / 2, n)
    } else {
        ((3 * n - BS0) / 4, (3 * n + BS0) / 4)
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

/// [`vorbis_window_bs`], computed once per shape for the block sizes the encoder uses.
pub(crate) fn window_for(n: usize, prev_long: bool, next_long: bool) -> Cow<'static, [f32]> {
    static LONG: [OnceLock<Vec<f32>>; 4] = [const { OnceLock::new() }; 4];
    static SHORT: [OnceLock<Vec<f32>>; 4] = [const { OnceLock::new() }; 4];
    let kept = match n {
        2048 => &LONG,
        BS0 => &SHORT,
        _ => return Cow::Owned(vorbis_window_bs(n, prev_long, next_long)),
    };
    let shape = usize::from(prev_long) * 2 + usize::from(next_long);
    Cow::Borrowed(kept[shape].get_or_init(|| vorbis_window_bs(n, prev_long, next_long)))
}

/// Lewton's per-block window regions `(left_win_start, right_win_start)` for size `n`. The decoder
/// emits `right_win_start − left_win_start` PCM samples per block, so these drive the encoder's
/// output cursor + read position (block reads `n` samples starting `left_win_start` before its
/// first output sample).
pub fn window_bounds(n: usize, prev_long: bool, next_long: bool) -> (usize, usize) {
    let lws = if prev_long { 0 } else { (n - BS0) / 4 };
    let rws = if next_long { n / 2 } else { (3 * n - BS0) / 4 };
    (lws, rws)
}

/// In-place radix-2 Cooley–Tukey FFT (forward, `exp(-i2πkn/N)`) of data already in bit-reversed
/// order; `re.len()` must be a power of two and equal `im.len()`. Pure in-house `f64` — the fast
/// MDCT's engine. Walks precomputed per-stage twiddles (`tw_c`/`tw_s`, flattened over stages), so a
/// transform is pure multiply-add.
#[inline]
fn butterflies(re: &mut [f64], im: &mut [f64], tw_c: &[f64], tw_s: &[f64]) {
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    if have_avx() {
        // SAFETY: AVX was detected; the function has no other requirement.
        return unsafe { butterflies_avx(re, im, tw_c, tw_s) };
    }
    butterfly_stages(re, im, tw_c, tw_s);
}

/// Whether the AVX builds of the transform's loops may run.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
fn have_avx() -> bool {
    static AVX: OnceLock<bool> = OnceLock::new();
    *AVX.get_or_init(|| std::arch::is_x86_feature_detected!("avx"))
}

/// [`butterfly_stages`] compiled for AVX: the same safe loop, four lanes instead of two. Rust never
/// fuses or reorders floating-point operations, so it rounds as the portable build does.
///
/// # Safety
/// AVX must be available.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[target_feature(enable = "avx")]
unsafe fn butterflies_avx(re: &mut [f64], im: &mut [f64], tw_c: &[f64], tw_s: &[f64]) {
    butterfly_stages(re, im, tw_c, tw_s);
}

// The body must inline into the `#[target_feature]` build for that build to mean anything.
#[inline(always)]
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

/// The Vorbis block sizes (2048 long, 256 short) get cached twiddles; any other size (tests)
/// builds a fresh set on demand.
fn mdct_twiddles(n: usize) -> Option<&'static MdctTwiddles> {
    static LONG: OnceLock<MdctTwiddles> = OnceLock::new();
    static SHORT: OnceLock<MdctTwiddles> = OnceLock::new();
    match n {
        2048 => Some(LONG.get_or_init(|| MdctTwiddles::build(2048))),
        256 => Some(SHORT.get_or_init(|| MdctTwiddles::build(256))),
        _ => None,
    }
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
    let mut out = Vec::with_capacity(l);
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.resize(2 * m, 0.0);
        let (re, im) = scratch.split_at_mut(m);
        fold_and_rotate(xw, tw, re, im);
        butterflies(re, im, &tw.fft_c, &tw.fft_s);
        // Post-rotate W = V·e^{-iπp/L}; X[2p]=Re(W), X[L-1-2p]=-Im(W); output scaled ×(2/M). Written
        // in output order: the even line of pair `p` with the odd one of `m - 1 - p`.
        let scale = 2.0 / l as f64;
        let points = re.iter().zip(&*im).zip(tw.post_c.iter().zip(&tw.post_s));
        for (((vr, vi), (c, s)), ((ur, ui), (uc, us))) in points.clone().zip(points.rev()) {
            let even = (scale * (vr * c + vi * s)) as f32;
            let odd = (scale * (ur * us - ui * uc)) as f32;
            out.extend_from_slice(&[even, odd]);
        }
    });
    out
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
            let (lws, rws) = window_bounds(n, pl, nl);
            let pos = cursor - lws as i64;
            let mut block = vec![0.0f32; n];
            for (i, b) in block.iter_mut().enumerate() {
                let s = pos + i as i64;
                if s >= 0 && (s as usize) < total {
                    *b = signal[s as usize];
                }
            }
            let w = vorbis_window_bs(n, pl, nl);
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
