//! The Vorbis IMDCT core: an f32 power-of-two DCT-IV (pre-rotation, an `L/2`
//! point complex FFT, post-rotation).
//!
//! **Provenance:** `Radix2Fft` and the DCT-IV factorisation are ported from
//! `rusty_aac::dsp` (`Radix2Fft`, `Pow2Dct4`) in this workspace — the transform
//! that ships in the AAC decoder, bit-identical across its scalar / AVX / NEON
//! paths. rusty_vorbis stays dependency-free, so the code is copied rather than
//! linked. Vorbis needs `L = n/2` for blocksizes 64..=8192, i.e. FFTs of
//! 16..=2048 points.
//!
//! The IMDCT of `n/2` coefficients is the unscaled DCT-IV `t` of length `n/2`
//! unfolded to `n` samples (lewton's `inverse_mdct`, Vorbis I §1.3.2 with no
//! normalisation):
//!
//! ```text
//! y[i] =  t[n/4 + i]        for i in 0..n/4
//! y[i] = -t[3n/4 - 1 - i]   for i in n/4..3n/4
//! y[i] = -t[i - 3n/4]       for i in 3n/4..n
//! ```

use std::f64::consts::PI;

/// In-place iterative radix-2 complex FFT in f32 (`Σ x·e^{-2πi jk/n}`).
/// The butterfly stages have an AVX twin on x86-64 (runtime-detected) and a
/// NEON twin on aarch64; both do exactly the scalar products and sums (no FMA),
/// so every path is bit-identical (`fft_simd_matches_scalar`).
pub(crate) struct Radix2Fft {
    n: usize,
    /// The bit-reversal permutation as its swaps (`i < rev(i)` only).
    swaps: Vec<(u16, u16)>,
    /// Per-stage twiddles, stage with half-length `h` at offset `h - 2`.
    stw: Vec<[f32; 2]>,
    /// Where the reordering sends input `r`, `r + n/2`, `r + n/4`, `r + 3n/4`
    /// (as a block of four), for `r` in `0..n/4`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    blocks: Vec<u16>,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    avx: bool,
}

impl Radix2Fft {
    pub(crate) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && (2..=1 << 16).contains(&n));
        let bits = n.trailing_zeros();
        let rev: Vec<u16> = (0..n)
            .map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16)
            .collect();
        let swaps = (0..n)
            .filter_map(|i| {
                let j = rev[i] as usize;
                (i < j).then_some((i as u16, j as u16))
            })
            .collect();
        let tw: Vec<[f32; 2]> = (0..n / 2)
            .map(|t| {
                let a = -2.0 * PI * t as f64 / n as f64;
                [a.cos() as f32, a.sin() as f32]
            })
            .collect();
        let mut stw = Vec::with_capacity(n.saturating_sub(2));
        let mut half = 2;
        while half < n {
            let step = n / (2 * half);
            stw.extend((0..half).map(|j| tw[j * step]));
            half *= 2;
        }
        Self {
            n,
            swaps,
            stw,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            blocks: rev[..n / 4].to_vec(),
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            avx: std::is_x86_feature_detected!("avx"),
        }
    }

    #[inline]
    pub(crate) fn run(&self, buf: &mut [[f32; 2]]) {
        let buf = &mut buf[..self.n];
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        {
            // SAFETY: NEON is baseline on aarch64; see `run_neon`.
            unsafe { self.run_neon(buf) };
            return;
        }
        #[allow(unreachable_code)]
        self.run_scalar(buf);
    }

    #[inline(always)]
    fn permute_and_first_stage(&self, buf: &mut [[f32; 2]]) {
        for &(i, j) in &self.swaps {
            buf.swap(i as usize, j as usize);
        }
        for pair in buf.chunks_exact_mut(2) {
            let (a, b) = (pair[0], pair[1]);
            pair[0] = [a[0] + b[0], a[1] + b[1]];
            pair[1] = [a[0] - b[0], a[1] - b[1]];
        }
    }

    /// The scalar reference (and the fallback without the twin ISA).
    pub(crate) fn run_scalar(&self, buf: &mut [[f32; 2]]) {
        let buf = &mut buf[..self.n];
        self.permute_and_first_stage(buf);
        let mut half = 2;
        while half < self.n {
            let w = &self.stw[half - 2..2 * half - 2];
            for block in buf.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for ((a, b), w) in lo.iter_mut().zip(hi.iter_mut()).zip(w) {
                    let t = [b[0] * w[0] - b[1] * w[1], b[0] * w[1] + b[1] * w[0]];
                    let x = *a;
                    *a = [x[0] + t[0], x[1] + t[1]];
                    *b = [x[0] - t[0], x[1] - t[1]];
                }
            }
            half *= 2;
        }
    }

    /// AVX twin of the stages from `half = 4` up (the first two are folded into
    /// [`Dct4::first_pass_avx`]), four butterflies per 256-bit op. The same two
    /// products and one sum per lane as the scalar path (bit-identical).
    ///
    /// # Safety
    /// AVX must be available and `buf.len() == self.n`. A stage pair touches
    /// `buf[s+j+k·half..+4]`, `k < 4`, with `s + 4·half <= n` and `j + 4 <= half`,
    /// and twiddles below `4·half - 2 <= n - 2`; a last single stage has
    /// `2·half == n`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx")]
    unsafe fn late_stages_avx(&self, buf: &mut [[f32; 2]]) {
        use std::arch::x86_64::*;
        let n = self.n;
        debug_assert!(buf.len() == n);
        let p = buf.as_mut_ptr().cast::<f32>();
        let twiddle = |at: usize| _mm256_loadu_ps(self.stw.as_ptr().add(at).cast::<f32>());
        let mut half = 4;
        // Two stages per walk: `a..d` are the quarters of a `4·half` block, and
        // the first stage's results feed the second in registers.
        while 2 * half < n {
            let q = 2 * half;
            let mut s = 0;
            while s < n {
                let mut j = 0;
                while j < half {
                    let pa = p.add(2 * (s + j));
                    let (pb, pc, pd) = (pa.add(q), pa.add(2 * q), pa.add(3 * q));
                    let w = twiddle(half - 2 + j);
                    let (a, c) = (_mm256_loadu_ps(pa), _mm256_loadu_ps(pc));
                    let t = complex_mul(_mm256_loadu_ps(pb), w);
                    let u = complex_mul(_mm256_loadu_ps(pd), w);
                    let (a, b) = (_mm256_add_ps(a, t), _mm256_sub_ps(a, t));
                    let (c, d) = (_mm256_add_ps(c, u), _mm256_sub_ps(c, u));
                    let t = complex_mul(c, twiddle(q - 2 + j));
                    let u = complex_mul(d, twiddle(q - 2 + half + j));
                    _mm256_storeu_ps(pa, _mm256_add_ps(a, t));
                    _mm256_storeu_ps(pb, _mm256_add_ps(b, u));
                    _mm256_storeu_ps(pc, _mm256_sub_ps(a, t));
                    _mm256_storeu_ps(pd, _mm256_sub_ps(b, u));
                    j += 4;
                }
                s += 4 * half;
            }
            half *= 4;
        }
        if half < n {
            let mut j = 0;
            while j < half {
                let pa = p.add(2 * j);
                let pb = pa.add(2 * half);
                let a = _mm256_loadu_ps(pa);
                let t = complex_mul(_mm256_loadu_ps(pb), twiddle(half - 2 + j));
                _mm256_storeu_ps(pa, _mm256_add_ps(a, t));
                _mm256_storeu_ps(pb, _mm256_sub_ps(a, t));
                j += 4;
            }
        }
    }

    /// NEON twin: two butterflies per 128-bit op; the even-lane sign of the
    /// complex multiply is a sign-bit flip (exact), so sums match the scalar.
    ///
    /// # Safety
    /// `buf.len() == self.n`; bounds as in `late_stages_avx` with two-wide vectors.
    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    #[target_feature(enable = "neon")]
    unsafe fn run_neon(&self, buf: &mut [[f32; 2]]) {
        use std::arch::aarch64::*;
        let n = self.n;
        self.permute_and_first_stage(buf);
        let p = buf.as_mut_ptr() as *mut f32;
        let mask = [0x8000_0000u32, 0, 0x8000_0000, 0];
        let neg_even = vld1q_u32(mask.as_ptr());
        let mut half = 2;
        while half < n {
            let wbase = self.stw.as_ptr().add(half - 2) as *const f32;
            let mut s = 0;
            while s < n {
                let mut j = 0;
                while j < half {
                    let pa = p.add(2 * (s + j));
                    let pb = p.add(2 * (s + j + half));
                    let a = vld1q_f32(pa);
                    let b = vld1q_f32(pb);
                    let w = vld1q_f32(wbase.add(2 * j));
                    let wr = vtrn1q_f32(w, w);
                    let wi = vtrn2q_f32(w, w);
                    let x = vmulq_f32(b, wr);
                    let y = vmulq_f32(vrev64q_f32(b), wi);
                    let y = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(y), neg_even));
                    let t = vaddq_f32(x, y);
                    vst1q_f32(pa, vaddq_f32(a, t));
                    vst1q_f32(pb, vsubq_f32(a, t));
                    j += 2;
                }
                s += 2 * half;
            }
            half *= 2;
        }
    }
}

/// Unscaled power-of-two DCT-IV: `out[m] = Σ x[k]·cos(π/L·(m+½)(k+½))`.
pub(crate) struct Dct4 {
    l: usize,
    /// `e^{-iθ_p} = [cos θ_p, -sin θ_p]`.
    pre: Vec<[f32; 2]>,
    /// `[cos φ_p, sin φ_p]`.
    post: Vec<[f32; 2]>,
    /// `[-sin φ_p, -cos φ_p]`: what the imaginary part is multiplied by.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    post_im: Vec<[f32; 2]>,
    fft: Radix2Fft,
}

impl Dct4 {
    /// `l`: power of two, 32..=4096 (Vorbis `n/2`).
    pub(crate) fn new(l: usize) -> Self {
        assert!(l.is_power_of_two() && l >= 4);
        let m = l / 2;
        let pre = (0..m)
            .map(|p| {
                let th = PI * (4.0 * p as f64 + 1.0) / (4.0 * l as f64);
                [th.cos() as f32, -th.sin() as f32]
            })
            .collect();
        let post: Vec<[f32; 2]> = (0..m)
            .map(|p| {
                let ph = PI * p as f64 / l as f64;
                [ph.cos() as f32, ph.sin() as f32]
            })
            .collect();
        Self {
            l,
            pre,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            post_im: post.iter().map(|&[c, s]| [-s, -c]).collect(),
            post,
            fft: Radix2Fft::new(m),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.l
    }

    /// `out[..L] = DCT-IV(x[..L])`, using `scratch[..L/2]`.
    pub(crate) fn run(&self, x: &[f32], out: &mut [f32], scratch: &mut [[f32; 2]]) {
        let x = &x[..self.l];
        let out = &mut out[..self.l];
        let v = &mut scratch[..self.l / 2];
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if self.fft.avx && self.l >= 32 {
            // SAFETY: AVX detected at construction; the three slices are exactly
            // `L`, `L` and `L/2` long and `L >= 32` is a power of two.
            unsafe {
                self.first_pass_avx(x, v);
                self.fft.late_stages_avx(v);
                self.post_rotate_avx(v, out);
            }
            return;
        }
        self.run_scalar(x, out, v);
    }

    /// The rotations in scalar code around whichever FFT the target has.
    fn run_scalar(&self, x: &[f32], out: &mut [f32], v: &mut [[f32; 2]]) {
        self.pre_rotate(x, v);
        self.fft.run(v);
        self.post_rotate(v, out);
    }

    fn pre_rotate(&self, x: &[f32], v: &mut [[f32; 2]]) {
        // Pre-rotation: v[p] = (x[2p] + i·x[L-1-2p])·e^{-iθ_p}.
        for (((vp, a), b), &[c, s]) in v
            .iter_mut()
            .zip(x.chunks_exact(2))
            .zip(x.rchunks_exact(2))
            .zip(&self.pre)
        {
            let (yr, yi) = (a[0], b[1]);
            *vp = [yr * c - yi * s, yi * c + yr * s];
        }
    }

    fn post_rotate(&self, v: &[[f32; 2]], out: &mut [f32]) {
        // out[2q] from v[q]; out[2q+1] = out[L-1-2p] from v[p], p = m-1-q.
        let post = v.iter().zip(&self.post);
        for ((o, (&[vr, vi], &[c, s])), (&[ur, ui], &[uc, us])) in out[..self.l]
            .chunks_exact_mut(2)
            .zip(post.clone())
            .zip(post.rev())
        {
            o[0] = vr * c + vi * s;
            o[1] = ur * us - ui * uc;
        }
    }

    /// Four pre-rotated points, `p..p + 4`: the even inputs from the front and
    /// the odd ones from the back, times `pre`.
    ///
    /// # Safety
    /// AVX must be available, `x.len() == L` and `p + 4 <= L/2`.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn pre_rotated(&self, x: &[f32], p: usize) -> std::arch::x86_64::__m256 {
        use std::arch::x86_64::*;
        debug_assert!(x.len() == self.l && p + 4 <= self.l / 2);
        let front = _mm256_loadu_ps(x.as_ptr().add(2 * p));
        let back = _mm256_loadu_ps(x.as_ptr().add(self.l - 8 - 2 * p));
        let z = _mm256_blend_ps::<0b1010_1010>(front, reverse_pairs(back));
        let w = _mm256_loadu_ps(self.pre.as_ptr().add(p).cast::<f32>());
        complex_mul(z, w)
    }

    /// The pre-rotation, the bit-reversal and the FFT's first two stages in one
    /// walk: input `r` and its three quarter-turns make up one block of four
    /// outputs, so four consecutive `r` are four butterflies side by side and a
    /// transpose puts each in its block. Same products and sums as the scalar
    /// code (the trivial-looking twiddles are multiplied too: `cos(-π/2)` is not
    /// exactly zero).
    ///
    /// # Safety
    /// AVX must be available; `x.len() == L`, `v.len() == L/2`, a multiple of 16.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx")]
    unsafe fn first_pass_avx(&self, x: &[f32], v: &mut [[f32; 2]]) {
        use std::arch::x86_64::*;
        let n = v.len();
        debug_assert!(n == self.l / 2 && n % 16 == 0 && self.fft.blocks.len() == n / 4);
        let twiddle = |k: usize| {
            _mm256_castpd_ps(_mm256_broadcast_sd(
                &*self.fft.stw.as_ptr().add(k).cast::<f64>(),
            ))
        };
        let (w0, w1) = (twiddle(0), twiddle(1));
        let pv = v.as_mut_ptr();
        for (i, at) in self.fft.blocks.chunks_exact(4).enumerate() {
            let r = 4 * i;
            let a = self.pre_rotated(x, r);
            let b = self.pre_rotated(x, r + n / 2);
            let c = self.pre_rotated(x, r + n / 4);
            let d = self.pre_rotated(x, r + 3 * n / 4);
            let (s0, d0) = (_mm256_add_ps(a, b), _mm256_sub_ps(a, b));
            let (s1, d1) = (_mm256_add_ps(c, d), _mm256_sub_ps(c, d));
            let (t0, t1) = (complex_mul(s1, w0), complex_mul(d1, w1));
            let y0 = _mm256_castps_pd(_mm256_add_ps(s0, t0));
            let y1 = _mm256_castps_pd(_mm256_add_ps(d0, t1));
            let y2 = _mm256_castps_pd(_mm256_sub_ps(s0, t0));
            let y3 = _mm256_castps_pd(_mm256_sub_ps(d0, t1));
            let (lo01, hi01) = (_mm256_unpacklo_pd(y0, y1), _mm256_unpackhi_pd(y0, y1));
            let (lo23, hi23) = (_mm256_unpacklo_pd(y2, y3), _mm256_unpackhi_pd(y2, y3));
            // `blocks` is the reordering of `0..n/4` times 4: `at + 4 <= n`.
            let store = |k: usize, y: __m256d| {
                _mm256_storeu_pd(pv.add(at[k] as usize).cast::<f64>(), y);
            };
            store(0, _mm256_permute2f128_pd::<0x20>(lo01, lo23));
            store(1, _mm256_permute2f128_pd::<0x20>(hi01, hi23));
            store(2, _mm256_permute2f128_pd::<0x31>(lo01, lo23));
            store(3, _mm256_permute2f128_pd::<0x31>(hi01, hi23));
        }
    }

    /// AVX twin of [`Self::post_rotate`]: the same two products and one sum per
    /// output. The four points at `q` and the four mirrored at `m - 4 - q` fill
    /// each other's odd outputs, so they go together.
    ///
    /// # Safety
    /// AVX must be available; `v.len() == L/2`, `out.len() == L`, with `L/2` a
    /// multiple of 8.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx")]
    unsafe fn post_rotate_avx(&self, v: &[[f32; 2]], out: &mut [f32]) {
        use std::arch::x86_64::*;
        let m = self.l / 2;
        debug_assert!(v.len() == m && out.len() == 2 * m && m % 8 == 0);
        let pv = v.as_ptr().cast::<f32>();
        let pw = self.post.as_ptr().cast::<f32>();
        let pi = self.post_im.as_ptr().cast::<f32>();
        let po = out.as_mut_ptr();
        // [vr·c + vi·s, vr·s - vi·c] of the four points at float offset `o`.
        let rotate = |o: usize| {
            let z = _mm256_loadu_ps(pv.add(o));
            let re = _mm256_mul_ps(_mm256_moveldup_ps(z), _mm256_loadu_ps(pw.add(o)));
            let im = _mm256_mul_ps(_mm256_movehdup_ps(z), _mm256_loadu_ps(pi.add(o)));
            _mm256_addsub_ps(re, im)
        };
        let mut lo = 0;
        let mut hi = 2 * m - 8;
        while lo < hi {
            let (a, b) = (rotate(lo), rotate(hi));
            let (ra, rb) = (reverse_pairs(a), reverse_pairs(b));
            _mm256_storeu_ps(po.add(lo), _mm256_blend_ps::<0b1010_1010>(a, rb));
            _mm256_storeu_ps(po.add(hi), _mm256_blend_ps::<0b1010_1010>(b, ra));
            lo += 8;
            hi -= 8;
        }
    }
}

/// `z·w` of four complex pairs: `[zr·wr - zi·wi, zi·wr + zr·wi]`.
///
/// # Safety
/// AVX must be available.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn complex_mul(
    z: std::arch::x86_64::__m256,
    w: std::arch::x86_64::__m256,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let swapped = _mm256_permute_ps::<0b10_11_00_01>(z);
    _mm256_addsub_ps(
        _mm256_mul_ps(z, _mm256_moveldup_ps(w)),
        _mm256_mul_ps(swapped, _mm256_movehdup_ps(w)),
    )
}

/// Reverse the order of the four `[f32; 2]` in `v`.
///
/// # Safety
/// AVX must be available.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn reverse_pairs(v: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let d = _mm256_castps_pd(_mm256_permute2f128_ps::<0x01>(v, v));
    _mm256_castpd_ps(_mm256_permute_pd::<0b0101>(d))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dct4_f64(x: &[f32]) -> Vec<f64> {
        let l = x.len();
        (0..l)
            .map(|m| {
                (0..l)
                    .map(|k| {
                        f64::from(x[k])
                            * (PI / l as f64 * (m as f64 + 0.5) * (k as f64 + 0.5)).cos()
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn dct4_matches_direct() {
        for &l in &[32usize, 64, 128, 1024] {
            let x: Vec<f32> = (0..l)
                .map(|i| ((i * 7919 % 211) as f32 / 105.0 - 1.0) * (1.0 + (i % 5) as f32))
                .collect();
            let d = Dct4::new(l);
            let mut out = vec![0.0; l];
            let mut scratch = vec![[0.0; 2]; l / 2];
            d.run(&x, &mut out, &mut scratch);
            let want = dct4_f64(&x);
            let peak = want.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
            for (o, w) in out.iter().zip(&want) {
                assert!((f64::from(*o) - w).abs() < 1e-5 * peak, "l={l}");
            }
        }
    }

    /// Whole transforms, SIMD against scalar code, bit for bit: dense input,
    /// one with a long run of zeros, and silence.
    #[test]
    fn dct4_simd_matches_scalar() {
        let mut l = 32;
        while l <= 4096 {
            for coded in [l, l / 3, 1, 0] {
                let x: Vec<f32> = (0..l)
                    .map(|i| {
                        let v = ((i * 7919 % 211) as f32 / 105.0 - 1.0) * (1.0 + (i % 5) as f32);
                        if i < coded {
                            v
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let d = Dct4::new(l);
                let mut v = vec![[0.0; 2]; l / 2];
                let mut want = vec![0.0; l];
                d.pre_rotate(&x, &mut v);
                d.fft.run_scalar(&mut v);
                d.post_rotate(&v, &mut want);
                let mut got = vec![0.0; l];
                d.run(&x, &mut got, &mut v);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "l={l} coded={coded}");
            }
            l *= 2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fft_simd_matches_scalar() {
        for &n in &[16usize, 64, 256, 2048] {
            let f = Radix2Fft::new(n);
            let src: Vec<[f32; 2]> = (0..n)
                .map(|i| {
                    [
                        ((i * 37 % 101) as f32) * 0.01 - 0.5,
                        ((i * 53 % 97) as f32) * 0.02 - 1.0,
                    ]
                })
                .collect();
            let mut a = src.clone();
            let mut b = src;
            f.run(&mut a);
            f.run_scalar(&mut b);
            assert_eq!(a, b, "n={n}");
        }
    }
}
