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

with_avx!(
    /// The energies of the second difference of `x`, `step` samples at a time from the third on.
    pub(crate) fn bend_energies = bend_energies_body(x: &[f32], step: usize, out: &mut [f32])
);

#[inline(always)]
fn bend_energies_body(x: &[f32], step: usize, out: &mut [f32]) {
    for (i, out) in out.iter_mut().enumerate() {
        let from = i * step;
        *out = bend_energy(&x[from..(from + step + 2).min(x.len())]);
    }
}

/// The energy of the second difference of `x`, which is two samples shorter than it.
#[inline(always)]
fn bend_energy(x: &[f32]) -> f32 {
    let mut lanes = [0.0; 8];
    bends_body(x, &mut lanes);
    let done = (x.len() - 2) / 8 * 8;
    let rest = x[done..].windows(3).map(|w| w[2] - 2.0 * w[1] + w[0]);
    lanes.iter().sum::<f32>() + rest.map(|x| x * x).sum::<f32>()
}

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

/// How many bands [`spread`] takes at a time.
pub(crate) const ROW: usize = 8;

with_avx!(
    /// Add up what every masker, the first of each pair being its energy, spreads to the bands. `shares`
    /// has a row as long as `sums` for each, in whole [`ROW`]s. Every sum takes the maskers in order.
    pub(crate) fn spread = spread_body(maskers: &[(f32, f32)], shares: &[f32], sums: &mut [f32])
);

#[inline(always)]
fn spread_body(maskers: &[(f32, f32)], shares: &[f32], sums: &mut [f32]) {
    let rows = sums.len() / ROW;
    let shares = &as_blocks::<_, ROW>(shares)[..maskers.len() * rows];
    for (column, sums) in as_blocks_mut::<_, ROW>(sums).iter_mut().enumerate() {
        let mut sum = *sums;
        for (&(energy, _), row) in maskers.iter().zip(shares.chunks_exact(rows)) {
            let share = &row[column];
            sum = std::array::from_fn(|i| sum[i] + energy * share[i]);
        }
        *sums = sum;
    }
}

/// For each stretch `start[b]..start[b + 1]` of `x`, the sum of its lines' powers (the squares, and
/// a trace so that none is zero) and the sum of the logarithms of those.
pub(crate) fn powers(x: &[f32], start: &[usize], sums: &mut [(f32, f32)]) {
    stretch_powers(x, start, sums);
}

with_avx!(
    fn stretch_powers = stretch_powers_body(x: &[f32], start: &[usize], sums: &mut [(f32, f32)])
);

#[inline(always)]
fn stretch_powers_body(x: &[f32], start: &[usize], sums: &mut [(f32, f32)]) {
    for (stretch, sums) in start.windows(2).zip(sums) {
        *sums = power_sums(&x[stretch[0]..stretch[1]]);
    }
}

/// The logarithm of a product is the sum of the logarithms, so one will do: that of the product of
/// the mantissas, next to the sum of the exponents. A lane multiplies at most [`LINES`] / 8 of them,
/// each under 2, so it stays under 2^64; the product of the lanes is taken in `f64`.
#[inline(always)]
fn power_sums(x: &[f32]) -> (f32, f32) {
    const LINES: usize = 512;
    const MANTISSA: u32 = (1 << 23) - 1;
    const ONE: u32 = 127 << 23;
    let (mut power, mut log) = (0.0, 0.0);
    for x in x.chunks(LINES) {
        let (mut sum, mut product, mut exponents) = ([0.0f32; 8], [1.0f32; 8], [0u32; 8]);
        let mut add = |x: [f32; 8]| {
            for i in 0..8 {
                let p = x[i] * x[i] + 1e-12;
                sum[i] += p;
                product[i] *= f32::from_bits(p.to_bits() & MANTISSA | ONE);
                exponents[i] += p.to_bits() >> 23;
            }
        };
        for x in as_blocks::<_, 8>(x) {
            add(*x);
        }
        let rest = &x[x.len() / 8 * 8..];
        for (i, &x) in rest.iter().enumerate() {
            let p = x * x + 1e-12;
            sum[i] += p;
            product[i] *= f32::from_bits(p.to_bits() & MANTISSA | ONE);
            exponents[i] += p.to_bits() >> 23;
        }
        power += sum.iter().sum::<f32>();
        let product: f64 = product.iter().map(|&p| f64::from(p)).product();
        let exponent = exponents.iter().sum::<u32>() as f64 - 127.0 * x.len() as f64;
        log += exponent * std::f64::consts::LN_2 + product.ln();
    }
    (power, log as f32)
}

with_avx!(
    /// The largest magnitude of every `size` (a multiple of 8) values of `x`.
    pub(crate) fn peaks_of = peaks_of_body(x: &[f32], size: usize, out: &mut [f32])
);

#[inline(always)]
fn peaks_of_body(x: &[f32], size: usize, out: &mut [f32]) {
    for (x, out) in x.chunks_exact(size).zip(out) {
        let mut lanes = [0.0; 8];
        peaks_body(x, &mut lanes);
        *out = lanes.iter().fold(0.0, |a, &b| a.max(b));
    }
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
        let mut steps = [0.0; 4];
        bend_energies(&x[..35], 9, &mut steps);
        let want = [0, 9, 18, 27].map(|i| bend_energy(&x[i..(i + 11).min(35)]));
        assert_eq!(steps, want);
    }

    #[test]
    fn powers_match_a_logarithm_per_line() {
        let x: Vec<f32> = (0..3000)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 10f32.powi(i % 13 - 9))
            .collect();
        let start = [0, 1, 4, 12, 20, 63, 200, 1000, 3000];
        let mut sums = [(0.0, 0.0); 8];
        powers(&x, &start, &mut sums);
        for (stretch, (power, log)) in start.windows(2).zip(sums) {
            let p = x[stretch[0]..stretch[1]]
                .iter()
                .map(|&x| f64::from(x * x + 1e-12));
            let (want, want_log) = p.fold((0.0, 0.0), |(s, l), p| (s + p, l + p.ln()));
            assert!((f64::from(power) - want).abs() <= want * 1e-6);
            assert!((f64::from(log) - want_log).abs() <= want_log.abs() * 1e-6 + 1e-5);
        }
    }

    #[test]
    fn peaks_of_matches_peak() {
        let x: Vec<f32> = (0..96).map(|i| (i * 37 % 101) as f32 - 50.0).collect();
        for size in [8, 16, 32] {
            let mut out = vec![0.0; 96 / size];
            peaks_of(&x, size, &mut out);
            let want: Vec<f32> = x.chunks(size).map(peak).collect();
            assert_eq!(out, want);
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
