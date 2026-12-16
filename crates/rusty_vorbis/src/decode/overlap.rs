//! Windowing and overlap-add, straight from the DCT-IV outputs.
//!
//! The IMDCT `y` of a block is its DCT-IV `t` unfolded (see `imdct`), and both
//! halves of `y` mirror: around `n/4` the values are `±t[n/2 - 1 - j]`, around
//! `3n/4` they are `-t[j]`. So the previous block's right half needs no buffer of
//! its own (its `t` holds it), and the overlap of two centred windows is one
//! butterfly per pair of outputs.

/// Window slopes of one half-length `len`.
pub(super) struct Slope {
    /// Rising: `sin(π/2 · sin²(π/2 · (x+½)/len))`, x in `0..len`, computed in f64
    /// (FFmpeg ships the same curve as precomputed tables).
    rise: Vec<f32>,
    /// `-rise` reversed: the falling slope, negated.
    neg_fall: Vec<f32>,
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    avx: bool,
}

impl Slope {
    pub(super) fn new(len: usize) -> Self {
        use std::f64::consts::FRAC_PI_2;
        let rise: Vec<f32> = (0..len)
            .map(|x| {
                let v = (FRAC_PI_2 * (x as f64 + 0.5) / len as f64).sin();
                (FRAC_PI_2 * v * v).sin() as f32
            })
            .collect();
        let neg_fall = rise.iter().rev().map(|&w| -w).collect();
        Slope {
            rise,
            neg_fall,
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            avx: std::is_x86_feature_detected!("avx"),
        }
    }

    pub(super) fn len(&self) -> usize {
        self.rise.len()
    }

    /// `out[i] = y[start + i]·rise + y_old[i]·fall` for the `plen` overlapped
    /// samples, where `old` is the previous block's DCT-IV output and `t` this
    /// block's (`n/2` long).
    pub(super) fn overlap(&self, t: &[f32], old: &[f32], start: usize, out: &mut [f32]) {
        let plen = out.len();
        if plen == self.len() {
            // The windows are centred on each other: `start == n/4 - plen/2`.
            let half = plen / 2;
            let (lo, hi) = out.split_at_mut(half);
            let t = &t[t.len() - half..];
            let (rise, neg_fall) = (&self.rise[..half], &self.neg_fall[..half]);
            let old = &old[..half];
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if self.avx {
                // SAFETY: AVX was detected when the slope was built.
                unsafe { butterflies_avx(lo, hi, t, old, rise, neg_fall) };
                return;
            }
            butterflies(lo, hi, t, old, rise, neg_fall);
            return;
        }
        // A block that claims a long neighbour where the previous one was short
        // (broken or spliced streams): lewton's semantics, sample by sample.
        let n = 2 * t.len();
        let old = old[..plen / 2].iter().rev().chain(&old[..plen / 2]);
        for (i, (o, &p)) in out.iter_mut().zip(old).enumerate() {
            let mut x = [0.0];
            unfold(t, n, start + i, start + i + 1, &mut x);
            *o = x[0] * self.rise[i] + -p * self.rise[plen - 1 - i];
        }
    }
}

/// With `a = t[i]` and `b` the mirrored old value, output `i` is
/// `a·rise - b·fall` and its mirror `-a·fall - b·rise`.
///
/// Slope half-lengths are powers of two from 16 up. Blocks of eight, because
/// the compiler does not vectorise the mirrored walk by itself.
#[inline(always)]
fn butterflies(lo: &mut [f32], hi: &mut [f32], t: &[f32], old: &[f32], rise: &[f32], nf: &[f32]) {
    let outs = lo.chunks_exact_mut(8).zip(hi.rchunks_exact_mut(8));
    let ins = t.chunks_exact(8).zip(old.rchunks_exact(8));
    let win = rise.chunks_exact(8).zip(nf.chunks_exact(8));
    for (((lo, hi), (a, b)), (rise, nf)) in outs.zip(ins).zip(win) {
        let (a, b) = (block(a), block(b));
        let (rise, nf) = (block(rise), block(nf));
        let b: [f32; 8] = std::array::from_fn(|k| b[7 - k]);
        let l: [f32; 8] = std::array::from_fn(|k| a[k] * rise[k] + b[k] * nf[k]);
        let h: [f32; 8] = std::array::from_fn(|k| a[k] * nf[k] - b[k] * rise[k]);
        lo.copy_from_slice(&l);
        let h: [f32; 8] = std::array::from_fn(|k| h[7 - k]);
        hi.copy_from_slice(&h);
    }
}

/// [`butterflies`] compiled for AVX: the same operations, eight at a time.
///
/// # Safety
/// AVX must be available.
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx")]
unsafe fn butterflies_avx(
    lo: &mut [f32],
    hi: &mut [f32],
    t: &[f32],
    old: &[f32],
    rise: &[f32],
    nf: &[f32],
) {
    butterflies(lo, hi, t, old, rise, nf);
}

#[inline(always)]
fn block(s: &[f32]) -> [f32; 8] {
    s.try_into().expect("chunks of eight")
}

/// Write `y[a..b]` of the unscaled IMDCT of block size `n` (see `imdct`) from
/// the DCT-IV output `t` into `dst[..b-a]`.
pub(super) fn unfold(t: &[f32], n: usize, a: usize, b: usize, dst: &mut [f32]) {
    let n4 = n / 4;
    let n34 = 3 * n4;
    // Region 1: [0, n/4): t[n/4 + i].
    let (s, e) = (a.min(n4), b.min(n4));
    if s < e {
        dst[s - a..e - a].copy_from_slice(&t[n4 + s..n4 + e]);
    }
    // Region 2: [n/4, 3n/4): -t[3n/4 - 1 - i].
    let (s, e) = (a.max(n4).min(n34), b.max(n4).min(n34));
    if s < e {
        for (d, &v) in dst[s - a..e - a]
            .iter_mut()
            .zip(t[n34 - e..n34 - s].iter().rev())
        {
            *d = -v;
        }
    }
    // Region 3: [3n/4, n): -t[i - 3n/4].
    let (s, e) = (a.max(n34), b.max(n34));
    if s < e {
        for (d, &v) in dst[s - a..e - a].iter_mut().zip(&t[s - n34..e - n34]) {
            *d = -v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every window layout against the textbook way: unfold both blocks, window
    /// and add, bit for bit.
    #[test]
    fn overlap_matches_unfolded_blocks() {
        let mut seed = 0x2545_F491u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            // A few exact zeros of either sign among the values.
            match seed % 16 {
                0 => 0.0,
                1 => -0.0,
                _ => (seed >> 8) as f32 / (1 << 23) as f32 - 1.0,
            }
        };
        for (short, long) in [(64, 64), (64, 256), (256, 2048)] {
            let slopes = [Slope::new(short / 2), Slope::new(long / 2)];
            for (n_old, n, start, slope) in [
                (short, short, 0, 0),
                (long, long, 0, 1),
                // Short to long, then the mismatched claim of a long neighbour.
                (short, long, (long - short) / 4, 0),
                (short, long, 0, 1),
            ] {
                let plen = n_old / 2;
                let old: Vec<f32> = (0..n_old / 2).map(|_| next()).collect();
                let t: Vec<f32> = (0..n / 2).map(|_| next()).collect();
                let (mut x, mut p) = (vec![0.0; plen], vec![0.0; plen]);
                unfold(&t, n, start, start + plen, &mut x);
                unfold(&old, n_old, n_old / 2, n_old, &mut p);
                let w = &slopes[slope].rise[..plen];
                let want: Vec<u32> = (0..plen)
                    .map(|i| (x[i] * w[i] + p[i] * w[plen - 1 - i]).to_bits())
                    .collect();
                let mut got = vec![0.0; plen];
                slopes[slope].overlap(&t, &old, start, &mut got);
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want, "{n_old} -> {n} at {start}");
            }
        }
    }
}
