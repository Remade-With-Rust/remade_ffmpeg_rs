//! VP9 encoder — forward quantization (Floor 1, brick Q1).
//!
//! Divide each forward-transform coefficient by the decoder's dequant step (the
//! same `DC/AC_QLOOKUP` tables, reused via [`crate::quant`]), round to nearest,
//! and emit both the integer **levels** the token coder will write and the
//! **dequantized** coefficients the reconstruction loop feeds back through the
//! inverse transform. The dequant `(level·step) >> dq_shift` is bit-identical to
//! the decoder's `decode_coefs`, so the encoder's reconstruction is exactly what
//! the decoder will produce from the same levels.

/// Quantize a forward-transformed block (`coeffs`, natural row-major order).
///
/// * `scan` — the coefficient scan, used only to place the EOB.
/// * `dc_step` / `ac_step` — dequant steps for the DC (scan pos 0) / AC coeffs.
/// * `ac_round` — the rounding offset for AC coefficients (DC always rounds to
///   nearest at `dc_step/2`). `ac_step/2` is round-to-nearest; a smaller value is
///   an RD-aware **deadzone** (rounds AC toward zero, trading a little distortion
///   for fewer bits — R5).
/// * `dq_shift` — the decoder's extra right-shift: 1 for 32×32, else 0.
///
/// Writes `levels` (signed integer levels) and `dqcoeff` (the dequantized
/// reconstruction), both natural order, and returns the EOB — the number of
/// scan positions up to and including the last non-zero level.
#[allow(clippy::too_many_arguments)]
pub fn quantize(
    coeffs: &[i32],
    scan: &[i16],
    dc_step: i32,
    ac_step: i32,
    ac_round: i64,
    dq_shift: u32,
    levels: &mut [i32],
    dqcoeff: &mut [i32],
) -> usize {
    let n = coeffs.len();
    // Early-out threshold: `level = (|c|·2^dq_shift + round) / step ≥ 1` iff
    // `|c| ≥ ceil((step − round) / 2^dq_shift)` — any coefficient below it
    // provably quantizes to 0, so the (expensive) i64 division is skipped for
    // the sub-threshold majority. Bit-identical: the skipped path would have
    // written level 0, which the upfront fill already did.
    let ac_thresh = ((ac_step as i64 - ac_round + ((1i64 << dq_shift) - 1)) >> dq_shift).max(0);

    // Eight at a time, in natural order; see `quantize_avx2`. The scan-order
    // loop below stays as the oracle and the fallback.
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && n % 8 == 0 && std::is_x86_feature_detected!("avx2") {
        let iscan = iscan_for(scan);
        let q = Quantizer {
            dc_step,
            ac_step,
            ac_round: ac_round as i32,
            dq_shift,
            ac_thresh: ac_thresh as i32,
        };
        // SAFETY: AVX2 confirmed; the slices are cut to the one length.
        let eob =
            unsafe { quantize_avx2(coeffs, &iscan[..n], &q, &mut levels[..n], &mut dqcoeff[..n]) };
        if let Some(eob) = eob {
            return eob;
        }
    }

    levels[..n].fill(0);
    dqcoeff[..n].fill(0);
    quantize_scan_loop(
        coeffs, scan, dc_step, ac_step, ac_round, dq_shift, ac_thresh, levels, dqcoeff,
    )
}

/// The scan-order reference loop (early-out on the AC threshold) — the oracle
/// and non-AVX2 fallback for [`quantize`].
#[allow(clippy::too_many_arguments)]
fn quantize_scan_loop(
    coeffs: &[i32],
    scan: &[i16],
    dc_step: i32,
    ac_step: i32,
    ac_round: i64,
    dq_shift: u32,
    ac_thresh: i64,
    levels: &mut [i32],
    dqcoeff: &mut [i32],
) -> usize {
    let mut eob = 0usize;
    for (idx, &p) in scan.iter().enumerate() {
        let pos = p as usize;
        let coeff = coeffs[pos] as i64;
        let (step, round) = if idx == 0 {
            (dc_step as i64, dc_step as i64 / 2)
        } else {
            if (coeff.unsigned_abs() as i64) < ac_thresh {
                continue;
            }
            (ac_step as i64, ac_round)
        };
        // (|coeff|·2^dq_shift + round) / step.
        let acoef = (coeff.unsigned_abs() << dq_shift) as i64;
        let level = ((acoef + round) / step) as i32;
        if level != 0 {
            // Dequant exactly as the decoder does: shift the *magnitude*, then
            // apply the sign. A signed arithmetic shift would round toward −∞ for
            // negative coefficients (off-by-one vs the decoder when `step` is odd
            // and `dq_shift > 0`, i.e. 32×32) — see `token::decode_coefs`.
            let mag = ((level as i64 * step) >> dq_shift) as i32;
            levels[pos] = if coeff < 0 { -level } else { level };
            dqcoeff[pos] = if coeff < 0 { -mag } else { mag };
            eob = idx + 1;
        }
    }
    eob
}

/// Inverse scan (`iscan[pos] = scan index`) for a static scan table, cached by
/// pointer identity (the scan tables are `'static`; there are ~10 of them).
fn iscan_for(scan: &[i16]) -> std::rc::Rc<[u16]> {
    use std::cell::RefCell;
    use std::rc::Rc;
    thread_local! {
        static CACHE: RefCell<Vec<(usize, Rc<[u16]>)>> = const { RefCell::new(Vec::new()) };
    }
    let key = scan.as_ptr() as usize;
    CACHE.with(|c| {
        if let Some((_, v)) = c.borrow().iter().find(|(k, _)| *k == key) {
            return v.clone();
        }
        let mut inv = vec![0u16; scan.len()];
        for (idx, &p) in scan.iter().enumerate() {
            inv[p as usize] = idx as u16;
        }
        let rc: Rc<[u16]> = inv.into();
        c.borrow_mut().push((key, rc.clone()));
        rc
    })
}

/// What [`quantize_avx2`] divides by and rounds with; [`quantize`]'s arguments.
#[cfg(target_arch = "x86_64")]
struct Quantizer {
    dc_step: i32,
    ac_step: i32,
    ac_round: i32,
    dq_shift: u32,
    /// Magnitudes below this quantize to 0.
    ac_thresh: i32,
}

/// [`quantize_scan_loop`], eight coefficients at a time in natural order. A
/// group with no magnitude at the threshold is two stores of zero; any other is
/// one division of eight, whatever its density. The EOB is the largest scan
/// index of a non-zero level.
///
/// The quotient is a single-precision division truncated. For integers
/// `a < 2^24` and `b >= 1` it is exact: `a / b` falls short of the next integer
/// by at least `1 / b`, more than half a unit in the last place of any quotient
/// below `2^24 / b`, so rounding cannot reach it. A block with a larger
/// numerator returns `None`, with nothing promised about the outputs.
///
/// # Safety
/// AVX2 present. All four slices have the same length, a multiple of 8. (No
/// coefficient is `i32::MIN`, whose magnitude reads as 0; a transform of
/// 16-bit residuals cannot produce one.)
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(
    coeffs: &[i32],
    iscan: &[u16],
    q: &Quantizer,
    levels: &mut [i32],
    dqcoeff: &mut [i32],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = coeffs.len();
    let zero = _mm256_setzero_si256();
    let shift = _mm_cvtsi32_si128(q.dq_shift as i32);
    // Every magnitude whose numerator could reach 2^24 is above this.
    let limit = _mm256_set1_epi32(((1 << 24) - 1 - q.ac_round.max(q.dc_step / 2)) >> q.dq_shift);

    let ac_step = _mm256_set1_epi32(q.ac_step);
    let ac_round = _mm256_set1_epi32(q.ac_round);
    let ac_under = _mm256_set1_epi32(q.ac_thresh - 1);
    // Position 0 is the DC in every scan: its own step, rounded to nearest.
    let mut step = _mm256_insert_epi32::<0>(ac_step, q.dc_step);
    let mut round = _mm256_insert_epi32::<0>(ac_round, q.dc_step / 2);
    let mut under = _mm256_insert_epi32::<0>(ac_under, 0);
    let mut over = zero;
    let mut last = zero;
    for p in (0..n).step_by(8) {
        let c = _mm256_loadu_si256(coeffs.as_ptr().add(p) as *const __m256i);
        let a = _mm256_abs_epi32(c);
        let lp = levels.as_mut_ptr().add(p) as *mut __m256i;
        let dp = dqcoeff.as_mut_ptr().add(p) as *mut __m256i;
        let live = _mm256_cmpgt_epi32(a, under);
        if _mm256_testz_si256(live, live) != 0 {
            _mm256_storeu_si256(lp, zero);
            _mm256_storeu_si256(dp, zero);
        } else {
            over = _mm256_or_si256(over, _mm256_xor_si256(_mm256_max_epu32(a, limit), limit));
            let num = _mm256_add_epi32(_mm256_sll_epi32(a, shift), round);
            let quot = _mm256_div_ps(_mm256_cvtepi32_ps(num), _mm256_cvtepi32_ps(step));
            let level = _mm256_cvttps_epi32(quot);
            let mag = _mm256_srl_epi32(_mm256_mullo_epi32(level, step), shift);
            _mm256_storeu_si256(lp, _mm256_sign_epi32(level, c));
            _mm256_storeu_si256(dp, _mm256_sign_epi32(mag, c));
            let at = _mm_loadu_si128(iscan.as_ptr().add(p) as *const __m128i);
            // Scan index + 1 where the level is non-zero.
            let at = _mm256_sub_epi32(_mm256_cvtepu16_epi32(at), _mm256_set1_epi32(-1));
            last = _mm256_max_epi32(
                last,
                _mm256_andnot_si256(_mm256_cmpeq_epi32(level, zero), at),
            );
        }
        (step, round, under) = (ac_step, ac_round, ac_under);
    }
    if _mm256_testz_si256(over, over) == 0 {
        return None;
    }
    let m = _mm_max_epi32(
        _mm256_castsi256_si128(last),
        _mm256_extracti128_si256::<1>(last),
    );
    let m = _mm_max_epi32(m, _mm_unpackhi_epi64(m, m));
    let m = _mm_max_epi32(m, _mm_shuffle_epi32::<0x55>(m));
    Some(_mm_cvtsi128_si32(m) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{ac_quant, dc_quant};
    use crate::token::get_scan;
    use crate::transform::{inverse_transform_add, TxType};

    fn xs(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// The single-precision quotient, where it is tightest: numerators one
    /// below, at and above a multiple of the step, up to the 2^24 limit; and the
    /// fallback past it.
    #[test]
    fn quotients_are_exact_to_the_limit() {
        let (scan, _) = get_scan(0, TxType::DctDct);
        let (mut l1, mut d1) = ([0i32; 16], [0i32; 16]);
        let (mut l2, mut d2) = ([0i32; 16], [0i32; 16]);
        for step in [4i32, 7, 33, 255, 1001, 1828, 21387] {
            let top = (1 << 24) / step;
            for k in (1..64).chain(top - 64..top + 8) {
                let coeffs: [i32; 16] =
                    std::array::from_fn(|i| (k + i as i32 / 3) * step + i as i32 % 3 - 1);
                for round in [0i64, step as i64 / 2] {
                    let thresh = (step as i64 - round).max(0);
                    let e1 = quantize_scan_loop(
                        &coeffs, scan, step, step, round, 0, thresh, &mut l1, &mut d1,
                    );
                    let e2 = quantize(&coeffs, scan, step, step, round, 0, &mut l2, &mut d2);
                    assert_eq!((e1, l1, d1), (e2, l2, d2), "step {step} k {k}");
                    (l1, d1) = ([0; 16], [0; 16]);
                }
            }
        }
    }

    /// The AVX2 quantizer must produce identical (levels, dqcoeff, eob) to the
    /// scan-order reference loop across sizes, qindexes (thresholds), deadzone
    /// roundings, densities, and the dq_shift=1 (32×32) path.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn quantize_avx2_matches_scan_loop() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut s = 0x5151_a3a3_7777_0202u64;
        for &(n, tx) in &[
            (4usize, TxType::DctDct),
            (4, TxType::AdstAdst),
            (8, TxType::DctDct),
            (8, TxType::AdstDct),
            (16, TxType::DctDct),
            (32, TxType::DctDct),
        ] {
            let tx_size = (n.trailing_zeros() - 2) as usize;
            let dq_shift = if n == 32 { 1u32 } else { 0 };
            let (scan, _) = get_scan(tx_size, tx);
            for &qindex in &[0i32, 32, 96, 200, 255] {
                let dc = dc_quant(qindex, 8);
                let ac = ac_quant(qindex, 8);
                for &round_div in &[2i64, 3] {
                    let ac_round = ac as i64 / round_div; // nearest + deadzone
                    let ac_thresh =
                        ((ac as i64 - ac_round + ((1i64 << dq_shift) - 1)) >> dq_shift).max(0);
                    for (density, top) in [(1u64, 2000), (4, 2000), (16, 2000), (64, 65_000)] {
                        let coeffs: Vec<i32> = (0..n * n)
                            .map(|_| {
                                if xs(&mut s) % density != 0 {
                                    0
                                } else {
                                    (xs(&mut s) % (2 * top + 1)) as i32 - top as i32
                                }
                            })
                            .collect();
                        let mut l1 = vec![0i32; n * n];
                        let mut d1 = vec![0i32; n * n];
                        // Every output is written, zeroes included.
                        let mut l2 = vec![77i32; n * n];
                        let mut d2 = vec![77i32; n * n];
                        let e1 = quantize_scan_loop(
                            &coeffs, scan, dc, ac, ac_round, dq_shift, ac_thresh, &mut l1, &mut d1,
                        );
                        let e2 =
                            quantize(&coeffs, scan, dc, ac, ac_round, dq_shift, &mut l2, &mut d2);
                        assert_eq!(e1, e2, "eob {n}x{n} q{qindex} rd{round_div}");
                        assert_eq!(l1, l2, "levels {n}x{n} q{qindex}");
                        assert_eq!(d1, d2, "dqcoeff {n}x{n} q{qindex}");
                    }
                }
            }
        }
    }

    /// T4 — the pixel↔coefficient core gate. For each size/tx/qindex:
    /// `residual → forward → quantize → dequant → inverse_transform_add → recon`.
    /// The dequant identity is exact by construction; the reconstruction error is
    /// bounded by the quantization step (the only loss), and tiny at the finest
    /// step (qindex 0).
    #[test]
    fn pixel_coeff_roundtrip_through_quant() {
        let sizes = [
            (4usize, TxType::DctDct),
            (8, TxType::DctDct),
            (16, TxType::DctDct),
            (32, TxType::DctDct),
            (4, TxType::AdstAdst),
            (8, TxType::AdstDct),
            (16, TxType::DctAdst),
        ];
        let mut s = 0xc0ff_ee00_1234_5678u64;
        let base = 512i32;
        for &(n, tx) in &sizes {
            let tx_size = (n.trailing_zeros() - 2) as usize;
            let dq_shift = if n == 32 { 1 } else { 0 };
            let (scan, _) = get_scan(tx_size, tx);
            for &qindex in &[0i32, 32, 96, 200] {
                let dc = dc_quant(qindex, 8);
                let ac = ac_quant(qindex, 8);
                let step = ac.max(dc);
                let mut max_err = 0i32;
                for _ in 0..40 {
                    let residual: Vec<i32> = (0..n * n)
                        .map(|_| (xs(&mut s) % 321) as i32 - 160)
                        .collect();
                    let mut coeffs = vec![0i32; n * n];
                    crate::encode::forward_transform(&residual, n, tx, &mut coeffs);
                    let mut levels = vec![0i32; n * n];
                    let mut dqcoeff = vec![0i32; n * n];
                    let eob = quantize(
                        &coeffs,
                        scan,
                        dc,
                        ac,
                        ac as i64 / 2, // round-to-nearest
                        dq_shift,
                        &mut levels,
                        &mut dqcoeff,
                    );

                    // Dequant identity: dqcoeff == (level·step) >> dq_shift.
                    for (idx, &p) in scan.iter().enumerate() {
                        let pos = p as usize;
                        let st = if idx == 0 { dc } else { ac };
                        let mag =
                            ((levels[pos].unsigned_abs() as i64 * st as i64) >> dq_shift) as i32;
                        let want = if levels[pos] < 0 { -mag } else { mag };
                        assert_eq!(dqcoeff[pos], want, "dequant identity {n}x{n} pos {pos}");
                        if idx >= eob {
                            assert_eq!(levels[pos], 0, "level past EOB must be zero");
                        }
                    }

                    // Reconstruct exactly as the decoder will, from dqcoeff.
                    let mut dest = vec![base as u16; n * n];
                    inverse_transform_add(&dqcoeff, n, tx, &mut dest, n, 4095);
                    for i in 0..n * n {
                        max_err = max_err.max((dest[i] as i32 - base - residual[i]).abs());
                    }
                }
                // The pixel error is bounded by the step; comfortably so.
                assert!(
                    max_err <= step,
                    "{n}x{n} {tx:?} q{qindex}: max pixel err {max_err} > step {step}"
                );
            }
        }
    }
}
