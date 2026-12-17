//! VP9 coefficient (token) decoding — ISO/VP9 §8.6.4 / libvpx
//! `vp9_detokenize.c::decode_coefs`. Walks the scan order of a transform block,
//! reading per-position an EOB / ZERO / token decision from the boolean
//! decoder, then category extra bits and the sign, dequantizing into the
//! coefficient block. The probability context for each position comes from the
//! energy class of already-decoded neighbours (`get_coef_context`).
//!
//! All fixed data (scan orders, neighbour tables, band maps) lives in
//! `scan_tables.rs`, extracted from libvpx and validated; the model coefficient
//! probabilities and Pareto expansion live in `prob_tables.rs`.

#![allow(dead_code)]

use crate::bits::{BoolDecoder, Window};
use crate::prob_tables::*;
use crate::scan_tables::*;
use crate::transform::TxType;

// Category base values (CATn_MIN_VAL) and their extra-bit probability tables.
const CAT_MIN_VAL: [i32; 6] = [5, 7, 11, 19, 35, 67];

/// Select (scan, neighbours) for a transform block. Key-frame luma uses the
/// tx_type-specific scan; chroma (and lossless / inter) use the default scan.
/// Mapping (libvpx `vp9_scan_orders`): DCT_DCT & ADST_ADST → default,
/// ADST_DCT → row, DCT_ADST → col. 32×32 is always the default scan.
pub fn get_scan(tx_size: usize, tx_type: TxType) -> (&'static [i16], &'static [i16]) {
    match tx_size {
        0 => match tx_type {
            TxType::DctDct | TxType::AdstAdst => (&DEFAULT_SCAN_4X4, &DEFAULT_SCAN_4X4_NEIGHBORS),
            TxType::AdstDct => (&ROW_SCAN_4X4, &ROW_SCAN_4X4_NEIGHBORS),
            TxType::DctAdst => (&COL_SCAN_4X4, &COL_SCAN_4X4_NEIGHBORS),
        },
        1 => match tx_type {
            TxType::DctDct | TxType::AdstAdst => (&DEFAULT_SCAN_8X8, &DEFAULT_SCAN_8X8_NEIGHBORS),
            TxType::AdstDct => (&ROW_SCAN_8X8, &ROW_SCAN_8X8_NEIGHBORS),
            TxType::DctAdst => (&COL_SCAN_8X8, &COL_SCAN_8X8_NEIGHBORS),
        },
        2 => match tx_type {
            TxType::DctDct | TxType::AdstAdst => {
                (&DEFAULT_SCAN_16X16, &DEFAULT_SCAN_16X16_NEIGHBORS)
            }
            TxType::AdstDct => (&ROW_SCAN_16X16, &ROW_SCAN_16X16_NEIGHBORS),
            TxType::DctAdst => (&COL_SCAN_16X16, &COL_SCAN_16X16_NEIGHBORS),
        },
        _ => (&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32_NEIGHBORS),
    }
}

/// Coefficient context from the two causal neighbours' energy classes
/// (libvpx `get_coef_context`): `(1 + cache[nb[2c]] + cache[nb[2c+1]]) >> 1`.
#[inline]
pub(crate) fn get_coef_context(nb: &[i16], cache: &[u8], c: usize) -> usize {
    ((1 + cache[nb[2 * c] as usize] as usize + cache[nb[2 * c + 1] as usize] as usize) >> 1)
        as usize
}

/// Read an `n`-bit magnitude MSB-first, each bit with its own probability
/// (libvpx `read_coeff`).
#[inline]
fn read_coeff(w: &mut Window, probs: &[u8], n: usize) -> i32 {
    let mut val = 0i32;
    for &p in &probs[..n] {
        val = (val << 1) | w.read(p) as i32;
    }
    val
}

/// What the token loop needs at one scan index, in one 8-byte load.
#[derive(Clone, Copy)]
pub struct ScanStep {
    /// Raster position of the coefficient.
    pub(crate) pos: u16,
    /// Raster positions of its two context neighbours.
    pub(crate) nb: [u16; 2],
    /// Its band times 6: `band6 + ctx` indexes the flattened `[band][ctx]`
    /// probability and count tables.
    pub(crate) band6: u16,
}

const fn scan_steps<const N: usize, const M: usize>(
    scan: &[i16; N],
    nb: &[i16; M],
    band: &[u8],
) -> [ScanStep; N] {
    let mut out = [ScanStep {
        pos: 0,
        nb: [0, 0],
        band6: 0,
    }; N];
    let mut c = 0;
    while c < N {
        out[c] = ScanStep {
            pos: scan[c] as u16,
            nb: [nb[2 * c] as u16, nb[2 * c + 1] as u16],
            band6: band[c] as u16 * 6,
        };
        c += 1;
    }
    out
}

/// The scan steps of a transform block: [`get_scan`]'s tables, with the band
/// map, interleaved for the decoder.
pub fn get_scan_steps(tx_size: usize, tx_type: TxType) -> &'static [ScanStep] {
    macro_rules! steps {
        ($scan:ident, $nb:ident, $band:ident) => {{
            static T: [ScanStep; $scan.len()] = scan_steps(&$scan, &$nb, &$band);
            &T
        }};
    }
    match (tx_size, tx_type) {
        (0, TxType::AdstDct) => steps!(ROW_SCAN_4X4, ROW_SCAN_4X4_NEIGHBORS, COEFBAND_4X4),
        (0, TxType::DctAdst) => steps!(COL_SCAN_4X4, COL_SCAN_4X4_NEIGHBORS, COEFBAND_4X4),
        (0, _) => steps!(DEFAULT_SCAN_4X4, DEFAULT_SCAN_4X4_NEIGHBORS, COEFBAND_4X4),
        (1, TxType::AdstDct) => steps!(ROW_SCAN_8X8, ROW_SCAN_8X8_NEIGHBORS, COEFBAND_8X8PLUS),
        (1, TxType::DctAdst) => steps!(COL_SCAN_8X8, COL_SCAN_8X8_NEIGHBORS, COEFBAND_8X8PLUS),
        (1, _) => steps!(
            DEFAULT_SCAN_8X8,
            DEFAULT_SCAN_8X8_NEIGHBORS,
            COEFBAND_8X8PLUS
        ),
        (2, TxType::AdstDct) => {
            steps!(ROW_SCAN_16X16, ROW_SCAN_16X16_NEIGHBORS, COEFBAND_8X8PLUS)
        }
        (2, TxType::DctAdst) => {
            steps!(COL_SCAN_16X16, COL_SCAN_16X16_NEIGHBORS, COEFBAND_8X8PLUS)
        }
        (2, _) => steps!(
            DEFAULT_SCAN_16X16,
            DEFAULT_SCAN_16X16_NEIGHBORS,
            COEFBAND_8X8PLUS
        ),
        _ => steps!(
            DEFAULT_SCAN_32X32,
            DEFAULT_SCAN_32X32_NEIGHBORS,
            COEFBAND_8X8PLUS
        ),
    }
}

/// Decode one transform block's coefficients into `dqcoeff` (row-major, the
/// scan maps index→position). Returns the end-of-block count (number of
/// coefficients before EOB). Exact port of libvpx `decode_coefs`.
///
/// * `coef_probs` — `[band][ctx][node]` model probs for this (tx, plane, ref).
/// * `dq` — `(dc_quant, ac_quant)`.
/// * `ctx` — initial above/left context (0..=2).
/// * `dqcoeff` — **must be all-zero over `[..max_eob]` on entry.** On return
///   every non-zero entry lies in rows `0..=max_row`; a caller that reuses the
///   buffer clears those rows once it has consumed them.
/// * `token_cache` — scratch; its contents on entry are irrelevant.
#[allow(clippy::too_many_arguments)]
pub fn decode_coefs(
    bd: &mut BoolDecoder,
    coef_probs: &[[[u8; 3]; 6]; 6],
    tx_size: usize,
    steps: &[ScanStep],
    dq: (i32, i32),
    mut ctx: usize,
    dqcoeff: &mut [i32],
    token_cache: &mut [u8],
    coef_cnt: &mut [[[u32; 4]; 6]; 6],
    eob_cnt: &mut [[u32; 6]; 6],
    bit_depth: u32,
) -> (usize, usize) {
    let max_eob = 16usize << (tx_size << 1);
    let row_shift = tx_size + 2; // log2 of the transform side; row = pos >> row_shift
    let mut max_pos = 0usize; // highest position holding a non-zero coefficient
                              // Every position and neighbour index below comes from a static scan table
                              // and is `< max_eob`, a power of two. Narrowing both buffers to exactly
                              // `max_eob` and masking the indices with `max_eob - 1` changes no value and
                              // lets the compiler drop the bounds check on each cache read and write (the
                              // context derivation alone reads the cache twice per token).
    let idx_mask = max_eob - 1;
    let dqcoeff = &mut dqcoeff[..max_eob];
    let token_cache = &mut token_cache[..max_eob];
    let dq_shift = if tx_size == 3 { 1 } else { 0 };
    // Category-6 token reads `14 + (bd-8)` extra bits with a bit-depth-specific
    // probability table (libvpx `cat6_prob` / `cat6_prob_high10/12`).
    let (cat6_prob, cat6_bits): (&[u8], usize) = match bit_depth {
        10 => (&CAT6_PROB_HIGH10, 16),
        12 => (&CAT6_PROB_HIGH12, 18),
        _ => (&CAT6_PROB, 14),
    };
    let mut dqv = dq.0; // DC quant for the first coefficient
                        // No clearing here (it used to zero `dqcoeff[..max_eob]` and
                        // `token_cache[..max_eob]` on every block, up to 5 KiB, even for the many
                        // blocks whose EOB is 0):
                        // * `dqcoeff` arrives all-zero by contract and the caller re-zeroes only the
                        //   rows `0..=max_row` this call can have written;
                        // * `token_cache` is only ever read at a position's two causal neighbours,
                        //   which precede it in scan order and were therefore written earlier in
                        //   this same call (see `coef_neighbours_precede_in_scan_order`).
    debug_assert!(dqcoeff[..max_eob].iter().all(|&v| v == 0));

    // Exactly `max_eob` steps, so the loop's own test bounds every read; and
    // `[band][ctx]` flattened, so one checked index serves all three tables.
    let steps = &steps[..max_eob];
    let coef_probs: &[[u8; 3]; 36] = coef_probs.as_flattened().try_into().unwrap();
    let coef_cnt: &mut [[u32; 4]; 36] = coef_cnt.as_flattened_mut().try_into().unwrap();
    let eob_cnt: &mut [u32; 36] = eob_cnt.as_flattened_mut().try_into().unwrap();
    let ctx_at = |cache: &[u8], s: &ScanStep| {
        (1 + cache[s.nb[0] as usize & idx_mask] as usize
            + cache[s.nb[1] as usize & idx_mask] as usize)
            >> 1
    };

    let mut w = bd.window();
    let mut c = 0usize;
    let mut step = steps[0];
    let eob = 'block: loop {
        let mut bc = step.band6 as usize + ctx;
        let mut prob = &coef_probs[bc];
        // EOB branch is visited every position; EOB_MODEL token counted on exit.
        eob_cnt[bc] += 1;
        if !w.read(prob[0]) {
            coef_cnt[bc][3] += 1; // EOB_MODEL_TOKEN
            break c;
        }
        // Run of ZERO tokens.
        while !w.read(prob[1]) {
            coef_cnt[bc][0] += 1; // ZERO_TOKEN
            token_cache[step.pos as usize & idx_mask] = 0;
            dqv = dq.1;
            c += 1;
            let Some(&next) = steps.get(c) else {
                break 'block c;
            };
            step = next;
            ctx = ctx_at(token_cache, &step);
            bc = step.band6 as usize + ctx;
            prob = &coef_probs[bc];
        }
        let pos = step.pos as usize & idx_mask;
        // Non-zero token. prob[2] is both the >=TWO decision and Pareto pivot.
        let two_plus = w.read(prob[2]);
        coef_cnt[bc][if two_plus { 2 } else { 1 }] += 1; // TWO+ / ONE token
        let v: i32 = if two_plus {
            let p = &PARETO8_FULL[prob[2] as usize - 1];
            if w.read(p[0]) {
                if w.read(p[3]) {
                    token_cache[pos] = 5;
                    let val = if w.read(p[5]) {
                        if w.read(p[7]) {
                            CAT_MIN_VAL[5] + read_coeff(&mut w, cat6_prob, cat6_bits)
                        } else {
                            CAT_MIN_VAL[4] + read_coeff(&mut w, &CAT5_PROB, 5)
                        }
                    } else if w.read(p[6]) {
                        CAT_MIN_VAL[3] + read_coeff(&mut w, &CAT4_PROB, 4)
                    } else {
                        CAT_MIN_VAL[2] + read_coeff(&mut w, &CAT3_PROB, 3)
                    };
                    (val * dqv) >> dq_shift
                } else {
                    token_cache[pos] = 4;
                    let val = if w.read(p[4]) {
                        CAT_MIN_VAL[1] + read_coeff(&mut w, &CAT2_PROB, 2)
                    } else {
                        CAT_MIN_VAL[0] + read_coeff(&mut w, &CAT1_PROB, 1)
                    };
                    (val * dqv) >> dq_shift
                }
            } else if w.read(p[1]) {
                token_cache[pos] = 3;
                ((3 + w.read(p[2]) as i32) * dqv) >> dq_shift
            } else {
                token_cache[pos] = 2;
                (2 * dqv) >> dq_shift
            }
        } else {
            token_cache[pos] = 1;
            dqv >> dq_shift
        };
        // Sign bit (probability 128 = equiprobable).
        dqcoeff[pos] = w.read_sign(v);
        max_pos = max_pos.max(pos);
        dqv = dq.1;
        c += 1;
        let Some(&next) = steps.get(c) else {
            break c;
        };
        step = next;
        ctx = ctx_at(token_cache, &step);
    };
    bd.restore(w);
    (eob, max_pos >> row_shift)
}

/// Default (un-updated) model coef probs for a (tx, plane, ref) — convenience
/// for tests and the initial frame context before compressed-header updates.
pub fn default_coef_probs(tx: usize, plane: usize, refr: usize) -> &'static [[[u8; 3]; 6]; 6] {
    &DEFAULT_COEF_PROBS[tx][plane][refr]
}

/// Generic boolean tree reader (libvpx `vpx_read_tree`): walk a tree encoded as
/// pairs of indices, branching on `read_bool(prob[i >> 1])`; a non-negative
/// entry is a leaf (negated token), a positive entry is the next node index.
/// Used by the partition / intra-mode decoders (stage E).
pub fn read_tree(bd: &mut BoolDecoder, tree: &[i8], probs: &[u8]) -> i32 {
    let mut w = bd.window();
    let mut i: usize = 0;
    let leaf = loop {
        let b = w.read(probs[i >> 1]) as usize;
        let next = tree[i + b];
        if next <= 0 {
            break (-next) as i32;
        }
        i = next as usize;
    };
    bd.restore(w);
    leaf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_selection_matches_libvpx_mapping() {
        // 4x4: ADST_DCT -> row scan, DCT_ADST -> col scan, others default.
        // (consts are inlined and have no stable address, so compare by value.)
        assert_eq!(get_scan(0, TxType::AdstDct).0, &ROW_SCAN_4X4[..]);
        assert_eq!(get_scan(0, TxType::DctAdst).0, &COL_SCAN_4X4[..]);
        assert_eq!(get_scan(0, TxType::DctDct).0, &DEFAULT_SCAN_4X4[..]);
        assert_eq!(get_scan(0, TxType::AdstAdst).0, &DEFAULT_SCAN_4X4[..]);
        // 32x32 ignores tx_type.
        assert_eq!(get_scan(3, TxType::AdstDct).0, &DEFAULT_SCAN_32X32[..]);
    }

    #[test]
    fn scan_tables_are_permutations() {
        for (scan, n) in [
            (&DEFAULT_SCAN_4X4[..], 16),
            (&ROW_SCAN_8X8[..], 64),
            (&COL_SCAN_16X16[..], 256),
            (&DEFAULT_SCAN_32X32[..], 1024),
        ] {
            let mut seen = vec![false; n];
            for &p in scan {
                seen[p as usize] = true;
            }
            assert!(seen.iter().all(|&b| b), "scan not a permutation");
        }
    }

    /// The decoder's interleaved steps say what the separate tables say.
    #[test]
    fn scan_steps_match_the_tables() {
        for tx_size in 0..4usize {
            for tx_type in [
                TxType::DctDct,
                TxType::AdstDct,
                TxType::DctAdst,
                TxType::AdstAdst,
            ] {
                let (scan, nb) = get_scan(tx_size, tx_type);
                let steps = get_scan_steps(tx_size, tx_type);
                assert_eq!(steps.len(), 16 << (2 * tx_size));
                for (c, s) in steps.iter().enumerate() {
                    let band = if tx_size == 0 {
                        COEFBAND_4X4[c]
                    } else {
                        COEFBAND_8X8PLUS[c]
                    };
                    assert_eq!(s.pos, scan[c] as u16);
                    assert_eq!(s.nb, [nb[2 * c] as u16, nb[2 * c + 1] as u16]);
                    assert_eq!(s.band6, band as u16 * 6);
                }
            }
        }
    }

    #[test]
    fn coef_context_formula() {
        // (1 + cache[nb[2c]] + cache[nb[2c+1]]) >> 1
        let nb = [0i16, 0, 1, 2];
        let cache = [4u8, 2, 5];
        assert_eq!(get_coef_context(&nb, &cache, 0), (1 + 4 + 4) >> 1); // 4
        assert_eq!(get_coef_context(&nb, &cache, 1), (1 + 2 + 5) >> 1); // 4
    }

    #[test]
    fn read_coeff_assembles_msb_first() {
        // read_coeff must equal calling read_bool n times and packing MSB-first.
        let data = [0x9Au8, 0x3C, 0x71, 0xE5, 0x42, 0x88];
        let probs = [200u8, 50, 130, 90];
        let a = BoolDecoder::new(&data).unwrap();
        let mut w = a.window();
        let got = read_coeff(&mut w, &probs, 4);
        let mut b = BoolDecoder::new(&data).unwrap();
        let mut want = 0i32;
        for i in 0..4 {
            want = (want << 1) | b.read_bool(probs[i]) as i32;
        }
        assert_eq!(got, want);
    }

    #[test]
    fn read_tree_walks_to_leaf() {
        // Minimal 2-leaf tree: node 0 -> {leaf 0, leaf 1}. prob 255 ~ always 0 bit.
        let tree = [0i8, -1]; // [b=0 -> leaf 0, b=1 -> leaf 1]
        let data = [0u8; 8];
        let mut bd = BoolDecoder::new(&data).unwrap();
        // With all-zero data the first bool is 0 -> leaf 0.
        assert_eq!(read_tree(&mut bd, &tree, &[128]), 0);
    }

    /// `decode_coefs` leaves `token_cache` uncleared between blocks. That is
    /// only sound if a coefficient's two context neighbours always come earlier
    /// in the scan, so they were written before they are read. Pin it for every
    /// scan table the codec has.
    #[test]
    fn coef_neighbours_precede_in_scan_order() {
        for tx_size in 0..4usize {
            for tx_type in [
                TxType::DctDct,
                TxType::AdstDct,
                TxType::DctAdst,
                TxType::AdstAdst,
            ] {
                let (scan, nb) = get_scan(tx_size, tx_type);
                let n = 16usize << (tx_size << 1);
                let mut order = vec![usize::MAX; n];
                for (c, &p) in scan[..n].iter().enumerate() {
                    order[p as usize] = c;
                }
                assert!(
                    order.iter().all(|&c| c != usize::MAX),
                    "scan is not a permutation"
                );
                for c in 1..n {
                    for t in 0..2 {
                        let p = nb[2 * c + t] as usize;
                        assert!(
                            order[p] < c,
                            "tx {tx_size} {tx_type:?}: neighbour {p} of scan index {c} is at {}",
                            order[p]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn decode_coefs_smoke_returns_within_bounds() {
        // Functional bounds check (exact values are proven end-to-end vs FFmpeg):
        // decode must never report more coefficients than the block holds.
        let data = [0x42u8, 0x9C, 0x17, 0xE3, 0x55, 0xAA, 0x01, 0xFF, 0x80, 0x33];
        let probs = default_coef_probs(0, 0, 0);
        let steps = get_scan_steps(0, TxType::DctDct);
        let mut bd = BoolDecoder::new(&data).unwrap();
        let mut out = [0i32; 16];
        let mut tc = [0u8; 16];
        let mut cc = [[[0u32; 4]; 6]; 6];
        let mut ec = [[0u32; 6]; 6];
        let (eob, _max_row) = decode_coefs(
            &mut bd,
            probs,
            0,
            steps,
            (20, 18),
            0,
            &mut out,
            &mut tc,
            &mut cc,
            &mut ec,
            8,
        );
        assert!(eob <= 16);
    }
}
