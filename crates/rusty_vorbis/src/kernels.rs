//! Elementwise loops the encoder and the decoder share, each compiled for AVX
//! as well. All are exact: one rounding per result, whatever the width.

use crate::simd::{as_blocks, as_blocks_mut, with_avx};

/// `n` zeros. `vec![0.0; n]` asks the allocator for cleared memory, which for buffers of a few
/// kilobytes costs several times what clearing them does.
#[allow(clippy::slow_vector_initialization)]
pub(crate) fn zeros(n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    out.resize(n, 0.0);
    out
}

with_avx!(
    /// `out[i] = a[i] * b[i]`.
    pub(crate) fn multiply = multiply_body(a: &[f32], b: &[f32], out: &mut [f32])
);

#[inline(always)]
fn multiply_body(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o = a * b;
    }
}

with_avx!(
    /// `x[i] /= by[i]`.
    pub(crate) fn divide = divide_body(x: &mut [f32], by: &[f32])
);

#[inline(always)]
fn divide_body(x: &mut [f32], by: &[f32]) {
    for (x, by) in x.iter_mut().zip(by) {
        *x /= by;
    }
}

with_avx!(
    /// `out` = `a[0], b[0], a[1], b[1], ..`.
    pub(crate) fn interleave = interleave_body(a: &[f32], b: &[f32], out: &mut [f32])
);

#[inline(always)]
pub(crate) fn interleave_body(a: &[f32], b: &[f32], out: &mut [f32]) {
    let done = a.len().min(b.len()) / 8 * 8;
    let blocks = as_blocks_mut::<_, 16>(out).iter_mut();
    for ((out, a), b) in blocks.zip(as_blocks::<_, 8>(a)).zip(as_blocks::<_, 8>(b)) {
        let (a, b) = (*a, *b);
        *out = std::array::from_fn(|i| if i % 2 == 0 { a[i / 2] } else { b[i / 2] });
    }
    let rest = out[2 * done..].chunks_exact_mut(2);
    for ((o, &a), &b) in rest.zip(&a[done..]).zip(&b[done..]) {
        (o[0], o[1]) = (a, b);
    }
}

with_avx!(
    /// The inverse of [`interleave`]: `a[i] = x[2i]`, `b[i] = x[2i + 1]`.
    pub(crate) fn deinterleave = deinterleave_body(x: &[f32], a: &mut [f32], b: &mut [f32])
);

#[inline(always)]
fn deinterleave_body(x: &[f32], a: &mut [f32], b: &mut [f32]) {
    let done = a.len().min(b.len()) / 8 * 8;
    let blocks = as_blocks_mut::<_, 8>(a)
        .iter_mut()
        .zip(as_blocks_mut::<_, 8>(b));
    for (x, (a, b)) in as_blocks::<_, 16>(x).iter().zip(blocks) {
        let x = *x;
        *a = std::array::from_fn(|i| x[2 * i]);
        *b = std::array::from_fn(|i| x[2 * i + 1]);
    }
    let rest = a[done..].iter_mut().zip(&mut b[done..]);
    for (x, (a, b)) in x[2 * done..].chunks_exact(2).zip(rest) {
        (*a, *b) = (x[0], x[1]);
    }
}

/// The energy of the second difference of `x`, which is two samples shorter than it.
pub(crate) fn bend_energy(x: &[f32]) -> f32 {
    let mut lanes = [0.0; 8];
    bends(x, &mut lanes);
    let done = (x.len() - 2) / 8 * 8;
    let rest = x[done..].windows(3).map(|w| w[2] - 2.0 * w[1] + w[0]);
    lanes.iter().sum::<f32>() + rest.map(|x| x * x).sum::<f32>()
}

with_avx!(fn bends = bends_body(x: &[f32], lanes: &mut [f32; 8]));

#[inline(always)]
fn bends_body(x: &[f32], lanes: &mut [f32; 8]) {
    let mut sum = *lanes;
    let (one, two) = (&x[1..], &x[2..]);
    let blocks = as_blocks::<_, 8>(x).iter().zip(as_blocks::<_, 8>(one));
    for ((a, b), c) in blocks.zip(as_blocks::<_, 8>(two)) {
        let bend: [f32; 8] = std::array::from_fn(|i| c[i] - 2.0 * b[i] + a[i]);
        sum = std::array::from_fn(|i| sum[i] + bend[i] * bend[i]);
    }
    *lanes = sum;
}

/// The largest magnitude in `x`, 0 when there is none; NaNs are passed over.
pub(crate) fn peak(x: &[f32]) -> f32 {
    let mut lanes = [0.0; 8];
    peaks(x, &mut lanes);
    let rest = &x[x.len() / 8 * 8..];
    lanes.iter().chain(rest).fold(0.0, |a, &x| a.max(x.abs()))
}

with_avx!(fn peaks = peaks_body(x: &[f32], lanes: &mut [f32; 8]));

#[inline(always)]
fn peaks_body(x: &[f32], lanes: &mut [f32; 8]) {
    let mut top = *lanes;
    for x in as_blocks::<_, 8>(x) {
        top = std::array::from_fn(|i| top[i].max(x[i].abs()));
    }
    *lanes = top;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_and_back() {
        for n in 0..40usize {
            let a: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect();
            let b: Vec<f32> = (0..n).map(|i| -(i as f32) - 1.0).collect();
            let mut out = vec![0.0; 2 * n];
            interleave(&a, &b, &mut out);
            let want: Vec<f32> = a.iter().zip(&b).flat_map(|(&a, &b)| [a, b]).collect();
            assert_eq!(out, want);
            let (mut c, mut d) = (vec![0.0; n], vec![0.0; n]);
            deinterleave(&out, &mut c, &mut d);
            assert_eq!((c, d), (a, b));
        }
    }

    #[test]
    fn bend_energy_matches_a_sum() {
        let x: Vec<f32> = (0..40).map(|i| (i * 37 % 11) as f32).collect();
        for to in 2..x.len() {
            let bends = x[..to].windows(3).map(|w| w[2] - 2.0 * w[1] + w[0]);
            assert_eq!(bend_energy(&x[..to]), bends.map(|x| x * x).sum::<f32>());
        }
    }

    #[test]
    fn peak_matches_a_fold() {
        let x: Vec<f32> = (0..100)
            .map(|i| match i * 37 % 101 {
                5 => f32::NAN,
                v => (v as f32 - 50.0) / 7.0,
            })
            .collect();
        for from in 0..20 {
            for to in from..=x.len() {
                let x = &x[from..to];
                let want = x.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                assert_eq!(peak(x).to_bits(), want.to_bits());
            }
        }
    }
}
