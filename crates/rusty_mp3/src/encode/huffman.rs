//! Huffman encoding of the quantized spectrum — the inverse of decode's spectrum
//! decode (`decode/huffman.rs`). Bricks **B1–B4** (+ **N8** linbits and **N9**
//! region maps, both reused from the decode side).
//!
//! The quantized lines are partitioned into the `big_values` region (coded as
//! pairs by up to three sub-regions, each picking one of the 32 ISO pair-tables)
//! and the `count1` region (quads of `{0,±1}`). Everything past the last non-zero
//! line is implicit `rzero`. We reuse the decoder's canonical codebooks
//! (`PAIR_TABLES`, `QUAD_A/B`) — encoding is the same `(code, len)` data indexed
//! by symbol instead of matched bit-by-bit — so a round-trip through
//! `decode::huffman::decode` reproduces the coefficients exactly. That is B's
//! verification gate.

use crate::bitio::BitWriter;
use crate::decode::codebooks::{PAIR_TABLES, QUAD_A, QUAD_B};
use crate::decode::huffman::{PairTable, QuadTable};
use crate::frame::{BlockType, GranuleSideInfo, GRANULE_LINES};
use crate::header::FrameHeader;
use crate::tables;

use super::quantize::QuantizedGranule;

// ── B1/B2: per-symbol cost + emit (pairs and quads) ───────────────────────────

/// Bits to code one coordinate's escape+sign under a pair table, or `None` if the
/// value is out of the table's range (no escape big enough).
fn coord_bits(t: &PairTable, v: i32) -> Option<usize> {
    let maxc = i32::from(t.dim) - 1;
    let a = v.abs();
    let sign = usize::from(v != 0);
    if t.linbits == 0 {
        if a > maxc {
            None
        } else {
            Some(sign)
        }
    } else if a >= maxc {
        if (a - maxc) as u32 >= (1u32 << t.linbits) {
            None
        } else {
            Some(t.linbits as usize + sign)
        }
    } else {
        Some(sign)
    }
}

/// Bit cost of coding pair `(x, y)` with pair table `t` (codeword + escapes +
/// signs), or `None` if either value is out of range.
fn pair_bits(t: &PairTable, x: i32, y: i32) -> Option<usize> {
    if t.dim == 0 {
        return if x == 0 && y == 0 { Some(0) } else { None };
    }
    let maxc = i32::from(t.dim) - 1;
    let cx = x.abs().min(maxc) as usize;
    let cy = y.abs().min(maxc) as usize;
    let idx = cx * t.dim as usize + cy;
    let (_, len) = t.book.code_len(idx)?;
    Some(len as usize + coord_bits(t, x)? + coord_bits(t, y)?)
}

/// Emit pair `(x, y)` with table `t`. Read order in the decoder is codeword, then
/// x-escape, x-sign, y-escape, y-sign -- mirrored here, as one field.
#[inline]
fn pair_emit(t: &PairTable, x: i32, y: i32, w: &mut BitWriter) {
    if t.dim == 0 {
        return;
    }
    let maxc = u32::from(t.dim) - 1;
    let (ax, ay) = (x.unsigned_abs(), y.unsigned_abs());
    let idx = ax.min(maxc) as usize * t.dim as usize + ay.min(maxc) as usize;
    let (code, len) = t.book.code_len(idx).expect("pair index in book");
    // At most a 19-bit codeword and twice 13 linbits and a sign: 47 bits.
    let mut field = u64::from(code);
    let mut bits = u32::from(len);
    for (c, a) in [(x, ax), (y, ay)] {
        if t.linbits != 0 && a >= maxc {
            field = (field << t.linbits) | u64::from(a - maxc);
            bits += u32::from(t.linbits);
        }
        field = (field << u32::from(c != 0)) | u64::from(c < 0);
        bits += u32::from(c != 0);
    }
    // `write` takes 32 bits, and ignores those above the ones it is asked for.
    if bits > 32 {
        w.write((field >> 32) as u32, bits - 32);
        bits = 32;
    }
    w.write(field as u32, bits);
}

fn quad_index(v: i32, w: i32, x: i32, y: i32) -> usize {
    (((v.abs() & 1) << 3) | ((w.abs() & 1) << 2) | ((x.abs() & 1) << 1) | (y.abs() & 1)) as usize
}

fn quad_bits(q: &QuadTable, v: i32, w: i32, x: i32, y: i32) -> usize {
    let (_, len) = q
        .book
        .code_len(quad_index(v, w, x, y))
        .expect("quad index 0..15");
    len as usize + [v, w, x, y].iter().filter(|&&c| c != 0).count()
}

fn quad_emit(q: &QuadTable, v: i32, w: i32, x: i32, y: i32, wr: &mut BitWriter) {
    let (code, len) = q
        .book
        .code_len(quad_index(v, w, x, y))
        .expect("quad index 0..15");
    // The codeword and the signs behind it, as one field.
    let mut field = u32::from(code);
    let mut bits = u32::from(len);
    for c in [v, w, x, y] {
        field = (field << u32::from(c != 0)) | u32::from(c < 0);
        bits += u32::from(c != 0);
    }
    wr.write(field, bits);
}

/// **B2** — estimate the bit cost of coding `coeffs` (an even-length pair region)
/// with pair `table`, without emitting. Non-covering tables cost "infinity" so the
/// selector skips them.
pub fn estimate_bits(coeffs: &[i32], table: u8) -> usize {
    let t = PAIR_TABLES[(table as usize).min(PAIR_TABLES.len() - 1)];
    let mut total = 0usize;
    let mut i = 0;
    while i + 1 < coeffs.len() {
        total =
            total.saturating_add(pair_bits(t, coeffs[i], coeffs[i + 1]).unwrap_or(usize::MAX / 4));
        i += 2;
    }
    total
}

// ── N9/B4: region boundaries + table/partition selection ──────────────────────

/// **N9** — long-block region boundaries from `(region0_count, region1_count)`,
/// the exact inverse of the decoder's `region_bounds` (long branch).
fn region_bounds_long(sfb: &[u16; 23], r0c: u8, r1c: u8, bv2: usize) -> (usize, usize) {
    let i1 = (r0c as usize + 1).min(22);
    let i2 = (r0c as usize + r1c as usize + 2).min(22);
    let r1 = (sfb[i1] as usize).min(bv2);
    let r2 = (sfb[i2] as usize).min(bv2).max(r1);
    (r1, r2)
}

/// Region boundaries for either block type, mirroring the decoder: window-switched
/// (short/start/stop) blocks use a fixed `(36, bv2)` split; long blocks derive
/// them from the region counts.
fn region_bounds(gi: &GranuleSideInfo, sfb: &[u16; 23], bv2: usize) -> (usize, usize) {
    if gi.window_switching && gi.block_type != BlockType::Long {
        (36.min(bv2), bv2)
    } else {
        region_bounds_long(sfb, gi.region0_count, gi.region1_count, bv2)
    }
}

/// Largest magnitude a pair table can represent: `dim−1` plus the linbits escape
/// range. A table can't code a region whose peak exceeds this.
fn pair_table_max(t: &PairTable) -> i32 {
    if t.dim == 0 {
        return 0; // the empty table codes only (0, 0)
    }
    let maxc = i32::from(t.dim) - 1;
    if t.linbits == 0 {
        maxc
    } else {
        maxc + (1i32 << t.linbits) - 1
    }
}

/// The first table of each escape family, and the `linbits` of its eight.
const ESCAPES: [(u8, [u8; 8]); 2] = [
    (16, [1, 2, 3, 4, 6, 8, 10, 13]),
    (24, [4, 5, 6, 7, 8, 9, 11, 13]),
];
/// The widest `linbits` there is.
const MOST_LINBITS: usize = 13;

/// For each family and each number of bits a peak needs beyond 15
/// ([`escape_width`]), the first table that has them, and its `linbits`.
const COVERING: [[(u8, u8); MOST_LINBITS + 1]; 2] = {
    let mut covering = [[(0, 0); MOST_LINBITS + 1]; 2];
    let mut family = 0;
    while family < 2 {
        let (first, linbits) = ESCAPES[family];
        let mut width = 0;
        while width <= MOST_LINBITS {
            let mut t = 0;
            while (linbits[t] as usize) < width {
                t += 1;
            }
            covering[family][width] = (first + t as u8, linbits[t]);
            width += 1;
        }
        family += 1;
    }
    covering
};

/// Bits the escape of a magnitude of up to `peak` takes: its part over 15. No
/// table has more than [`MOST_LINBITS`].
#[inline]
fn escape_width(peak: i32) -> usize {
    (i32::BITS - (peak - 15).max(0).leading_zeros()) as usize
}

/// The 15 distinct pair codebooks, by the first table that uses each, in table
/// order. The other tables are the empty ones (0, 4, 14) and the rest of the two
/// escape families (17-23 and 25-31 reuse the books of 16 and 24).
const BOOKS: [u8; 15] = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 24];

/// Cost of every clamped-magnitude cell `ax * 16 + ay` (`ax`, `ay` in `0..16`)
/// under every codebook. Entry `[cell][k]` is the pair's codeword length in table
/// `BOOKS[k]` plus its sign bits, or `UNCOVERED` if that book cannot code it;
/// lane 15 is how many of the two coordinates are clamped (escape in the books
/// that have linbits).
///
/// A row holds one cell under ALL the books, so the table search adds whole rows
/// and has every table's cost after one pass over the region.
fn pair_costs() -> &'static [[u16; 16]; 256] {
    static COSTS: std::sync::OnceLock<[[u16; 16]; 256]> = std::sync::OnceLock::new();
    COSTS.get_or_init(|| {
        let mut costs = [[0u16; 16]; 256];
        for (cell, row) in costs.iter_mut().enumerate() {
            let (ax, ay) = (cell >> 4, cell & 15);
            let signs = u16::from(ax != 0) + u16::from(ay != 0);
            for (&table, cost) in BOOKS.iter().zip(row.iter_mut()) {
                let t = PAIR_TABLES[usize::from(table)];
                let dim = t.dim as usize;
                *cost = if ax < dim && ay < dim {
                    // Every in-range index of an ISO pair table has a codeword; a
                    // missing one would be a table transcription error.
                    let code = t.book.code_len(ax * dim + ay);
                    u16::from(code.expect("pair table is complete").1) + signs
                } else {
                    UNCOVERED
                };
            }
            row[15] = u16::from(ax == 15) + u16::from(ay == 15);
        }
        costs
    })
}

/// The cost of a pair a book cannot code. Sums of it saturate, so they stay put;
/// a real region cost is at most 288 pairs of 19 + 2 bits, 6,048.
const UNCOVERED: u16 = u16::MAX;

/// The [`pair_costs`] row of each pair in 16 lines: `min(|x|, 15) * 16 +
/// min(|y|, 15)`. SSE2 is part of x86-64, so there is nothing to detect.
#[cfg(target_arch = "x86_64")]
#[inline]
fn pair_cells(lines: &[i32; 16]) -> [u8; 8] {
    use std::arch::x86_64::*;
    let mut cells = [0u8; 8];
    // SAFETY: SSE2 is baseline on x86_64. The loads read `lines[4v..4v + 4]` for
    // `v < 4`, its 16 elements; the store writes the 8 bytes of `cells`.
    unsafe {
        let p = lines.as_ptr();
        // Saturating to i16 keeps every magnitude of 15 and up at 15 and up.
        let half = |v: usize| {
            let x = _mm_packs_epi32(
                _mm_loadu_si128(p.add(4 * v).cast()),
                _mm_loadu_si128(p.add(4 * v + 4).cast()),
            );
            let mag = _mm_max_epi16(x, _mm_subs_epi16(_mm_setzero_si128(), x));
            let clamped = _mm_min_epi16(mag, _mm_set1_epi16(15));
            // [x, y] -> x * 16 + y * 1
            _mm_madd_epi16(clamped, _mm_set1_epi32(0x0001_0010))
        };
        let pairs = _mm_packs_epi32(half(0), half(2));
        _mm_storel_epi64(cells.as_mut_ptr().cast(), _mm_packus_epi16(pairs, pairs));
    }
    cells
}

/// Scalar twin of the SSE2 `pair_cells`, and the oracle it is tested against.
#[cfg(any(test, not(target_arch = "x86_64")))]
#[inline]
fn pair_cells_scalar(lines: &[i32; 16]) -> [u8; 8] {
    let mag = |c: i32| c.unsigned_abs().min(15) as u8;
    std::array::from_fn(|i| mag(lines[2 * i]) * 16 + mag(lines[2 * i + 1]))
}

#[cfg(not(target_arch = "x86_64"))]
use pair_cells_scalar as pair_cells;

/// The cells of every pair below line `big_end`, formed once for the regions that
/// split them between them. (Whole blocks of 16 lines, so up to seven more.)
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn spectrum_cells(coeffs: &[i32; GRANULE_LINES], big_end: usize) -> [u8; GRANULE_LINES / 2] {
    let mut cells = [0u8; GRANULE_LINES / 2];
    let blocks = coeffs.chunks_exact(16).zip(cells.chunks_exact_mut(8));
    for (lines, out) in blocks.take(big_end.div_ceil(16)) {
        if let Some(lines) = lines.first_chunk() {
            out.copy_from_slice(&pair_cells(lines));
        }
    }
    cells
}

/// Sixteen costs, one for each lane of [`pair_costs`].
type Lanes = [u16; 16];

/// What the lanes 13 and 14, the escape books, gain per escape at each
/// [`escape_width`]: the `linbits` of [`COVERING`].
const LINBITS: [Lanes; MOST_LINBITS + 1] = {
    let mut linbits = [[0; 16]; MOST_LINBITS + 1];
    let mut width = 0;
    while width <= MOST_LINBITS {
        linbits[width][13] = COVERING[0][width].1 as u16;
        linbits[width][14] = COVERING[1][width].1 as u16;
        width += 1;
    }
    linbits
};
/// All ones in the lanes of the books that reach 15 without an escape, 13 and 15,
/// for a band with a value past that.
const PAST_15: [Lanes; 2] = {
    let mut past = [[0; 16]; 2];
    past[1][11] = u16::MAX;
    past[1][12] = u16::MAX;
    past
};

/// The sums over the lanes that the table search is made of. `WIDE` runs them on
/// AVX2, and only what is compiled for it may ask for that ([`select_avx2`] and
/// its like, which are called where the CPU has it).
struct Sums<const WIDE: bool>;

impl<const WIDE: bool> Sums<WIDE> {
    /// The rows of all `cells` added up, saturating.
    #[allow(clippy::inline_always)] // see `select_avx2`
    #[inline(always)]
    fn of(cells: &[u8]) -> Lanes {
        let costs = pair_costs();
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            // SAFETY: `WIDE` is only asked for where the CPU has AVX2.
            return unsafe { rows_avx2(cells, costs) };
        }
        rows(cells, costs)
    }

    /// See [`next_band`].
    #[allow(clippy::inline_always)] // see `select_avx2`
    #[inline(always)]
    fn next_band(band: &Lanes, width: usize, before: &Run) -> (Run, u16) {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            // SAFETY: as in `of`.
            return unsafe { next_band_avx2(band, width, before) };
        }
        next_band(band, width, before)
    }

    /// See [`cheapest`].
    #[allow(clippy::inline_always)] // see `select_avx2`
    #[inline(always)]
    fn cheapest(from: &Run, to: &Run, width: usize) -> u16 {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            // SAFETY: as in `of`.
            return unsafe { cheapest_avx2(from, to, width) };
        }
        cheapest(from, to, width)
    }
}

/// Running sums up to a band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Run {
    /// Cost per book (lanes as in `pair_costs`); a band a book cannot code adds 0.
    cost: Lanes,
    /// How many bands so far each book cannot code.
    miss: Lanes,
}

/// The rows of all `cells` added up, saturating.
#[inline]
fn rows(cells: &[u8], costs: &[Lanes; 256]) -> Lanes {
    let mut sums = [0u16; 16];
    for &cell in cells {
        for (sum, &cost) in sums.iter_mut().zip(&costs[usize::from(cell)]) {
            *sum = sum.saturating_add(cost);
        }
    }
    sums
}

/// The running sums past a band whose rows add up to `band` and whose peak has
/// that [`escape_width`], and the least the band can cost: under its cheapest book,
/// with the linbits its own peak takes, which a region of it and others has too, or
/// more.
#[inline]
fn next_band(band: &Lanes, width: usize, before: &Run) -> (Run, u16) {
    let (linbits, past) = (&LINBITS[width], &PAST_15[usize::from(width > 0)]);
    let mut after = *before;
    let mut least = UNCOVERED;
    for k in 0..16 {
        if band[k] == UNCOVERED || past[k] != 0 {
            after.miss[k] += 1;
        } else {
            after.cost[k] += band[k];
            if k < 15 {
                least = least.min(band[k] + linbits[k] * band[15]);
            }
        }
    }
    (after, least)
}

/// Bits of the bands between two running sums, whose peak has that
/// [`escape_width`], under their cheapest book.
///
/// No sum passes 6,048 and 13 linbits for each of 576 lines, so all of them are
/// far below the `i16::MAX` that stands for a book that cannot code the region.
#[inline]
fn cheapest(from: &Run, to: &Run, width: usize) -> u16 {
    let escapes = to.cost[15] - from.cost[15];
    let mut least = i16::MAX as u16;
    for k in 0..15 {
        if from.miss[k] == to.miss[k] {
            least = least.min(to.cost[k] - from.cost[k] + LINBITS[width][k] * escapes);
        }
    }
    least
}

/// AVX2 twin of [`rows`].
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn rows_avx2(cells: &[u8], costs: &[Lanes; 256]) -> Lanes {
    use std::arch::x86_64::*;
    let mut lanes = [0u16; 16];
    // SAFETY: every load is of a whole row of `costs`, the store of `lanes`, 16
    // lanes of 16 bits each.
    unsafe {
        let mut sums = _mm256_setzero_si256();
        for &cell in cells {
            let row = &costs[usize::from(cell)];
            sums = _mm256_adds_epu16(sums, _mm256_loadu_si256(row.as_ptr().cast()));
        }
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sums);
    }
    lanes
}

/// AVX2 twin of [`next_band`].
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn next_band_avx2(band: &Lanes, width: usize, before: &Run) -> (Run, u16) {
    use std::arch::x86_64::*;
    let (linbits, past) = (&LINBITS[width], &PAST_15[usize::from(width > 0)]);
    let mut after = *before;
    // SAFETY: every load and store is of a whole `Lanes`, 16 lanes of 16 bits.
    let least = unsafe {
        let load = |lanes: &Lanes| _mm256_loadu_si256(lanes.as_ptr().cast());
        let sums = load(band);
        let missed = _mm256_cmpeq_epi16(sums, _mm256_set1_epi16(-1));
        let missed = _mm256_or_si256(missed, load(past));
        let cost = _mm256_add_epi16(load(&before.cost), _mm256_andnot_si256(missed, sums));
        let miss = _mm256_sub_epi16(load(&before.miss), missed);
        _mm256_storeu_si256(after.cost.as_mut_ptr().cast(), cost);
        _mm256_storeu_si256(after.miss.as_mut_ptr().cast(), miss);
        let escapes = _mm256_set1_epi16(band[15] as i16);
        let whole = _mm256_add_epi16(sums, _mm256_mullo_epi16(load(linbits), escapes));
        least_avx2(_mm256_or_si256(
            whole,
            _mm256_or_si256(missed, load(&NO_BOOK)),
        ))
    };
    (after, least)
}

/// AVX2 twin of [`cheapest`].
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn cheapest_avx2(from: &Run, to: &Run, width: usize) -> u16 {
    use std::arch::x86_64::*;
    // SAFETY: every load is of a whole `Lanes`, 16 lanes of 16 bits.
    unsafe {
        let load = |lanes: &Lanes| _mm256_loadu_si256(lanes.as_ptr().cast());
        let escapes = _mm256_set1_epi16((to.cost[15] - from.cost[15]) as i16);
        let cost = _mm256_sub_epi16(load(&to.cost), load(&from.cost));
        let linbits = _mm256_mullo_epi16(load(&LINBITS[width]), escapes);
        let whole = _mm256_add_epi16(cost, linbits);
        let coded = _mm256_cmpeq_epi16(load(&from.miss), load(&to.miss));
        // All ones in a lane without a book for this, the largest there is.
        let missed = _mm256_xor_si256(coded, _mm256_set1_epi16(-1));
        let least = least_avx2(_mm256_or_si256(
            whole,
            _mm256_or_si256(missed, load(&NO_BOOK)),
        ));
        least.min(i16::MAX as u16)
    }
}

/// All ones in lane 15, which counts escapes and is no book's.
#[cfg(target_arch = "x86_64")]
const NO_BOOK: Lanes = {
    let mut none = [0; 16];
    none[15] = u16::MAX;
    none
};

/// The least of 16 unsigned lanes.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn least_avx2(lanes: std::arch::x86_64::__m256i) -> u16 {
    use std::arch::x86_64::*;
    let halves = _mm_min_epu16(
        _mm256_castsi256_si128(lanes),
        _mm256_extracti128_si256::<1>(lanes),
    );
    _mm_extract_epi16::<0>(_mm_minpos_epu16(halves)) as u16
}

/// Cheapest pair table covering `coeffs[lo..hi]` (whole pairs), and its bit cost;
/// `(0, usize::MAX)` if the region holds a value beyond every escape. `cells` is
/// [`spectrum_cells`] of `coeffs`, up to `hi` or further.
///
/// A pair's cost under a book is its codeword (of the magnitudes clamped at 15,
/// which no book's range exceeds), its sign bits, and `linbits` per clamped
/// coordinate in the escape books. All of that but the linbits is in
/// [`pair_costs`], so one pass adding a row per pair costs every table. The cost
/// comes back with the table, so callers never re-walk the region for it.
///
/// Pinned to costing all 32 tables one by one (`estimate_bits`) by
/// `best_pair_table_matches_ref`.
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn best_pair_table<const WIDE: bool>(
    coeffs: &[i32; GRANULE_LINES],
    cells: &[u8; GRANULE_LINES / 2],
    lo: usize,
    hi: usize,
) -> (u8, usize) {
    if lo >= hi {
        return (0, 0);
    }
    debug_assert!(lo % 2 == 0 && hi % 2 == 0, "regions are whole pairs");
    let cells = &cells[lo / 2..hi / 2];

    let sums = Sums::<WIDE>::of(cells);
    // Table 1 codes a (0, 0) pair in one bit and every other pair in three or more
    // (or not at all), so one bit a pair means the region is all zero -- which the
    // empty book codes at no cost.
    if usize::from(sums[0]) == cells.len() {
        return (0, 0);
    }

    // The escape books. A family (16-23, 24-31) is one codebook with `linbits` that
    // never fall as the table number rises, so its first covering table costs no
    // more than the rest, and a tie keeps the lower number anyway
    // (`escape_families_share_a_codebook`). The two books that reach 15 without an
    // escape (13 and 15) cannot tell 15 from a larger clamped value, so the true
    // peak decides for them.
    let escapes = usize::from(sums[15]);
    let peak = if escapes == 0 {
        0
    } else {
        let peak = coeffs[lo..hi].iter().map(|c| c.unsigned_abs()).max();
        peak.unwrap_or(0) as i32
    };
    let plain = if peak > 15 { 11 } else { 13 };
    let mut best = (usize::from(UNCOVERED), 0u8);
    for (&table, &cost) in BOOKS[..plain].iter().zip(&sums) {
        if usize::from(cost) < best.0 {
            best = (usize::from(cost), table);
        }
    }
    let width = escape_width(peak);
    if width > MOST_LINBITS {
        // Beyond every escape, which `MAX_UNCLIPPED` keeps out of the search.
        return (0, usize::MAX);
    }
    for (family, &cost) in COVERING.iter().zip(&sums[13..15]) {
        let (table, linbits) = family[width];
        let cost = usize::from(cost) + usize::from(linbits) * escapes;
        if cost < best.0 {
            best = (cost, table);
        }
    }
    (best.1, best.0)
}

/// The cheapest book for a region from its per-book sums (lanes as in
/// [`pair_costs`], unsaturated) and the [`escape_width`] of its peak, as
/// [`best_pair_table`] chooses: `None` if the region holds a value beyond every
/// escape.
fn book_for(sums: &[u32; 16], pairs: usize, width: usize) -> Option<(u8, usize)> {
    if pairs == 0 || sums[0] as usize == pairs {
        return Some((0, 0));
    }
    let plain = if width > 0 { 11 } else { 13 };
    let mut best = (usize::from(UNCOVERED), 0u8);
    for (&table, &cost) in BOOKS[..plain].iter().zip(sums) {
        if (cost as usize) < best.0 {
            best = (cost as usize, table);
        }
    }
    for (family, &cost) in COVERING.iter().zip(&sums[13..15]) {
        let &(table, linbits) = family.get(width)?;
        let cost = cost as usize + usize::from(linbits) * sums[15] as usize;
        if cost < best.0 {
            best = (cost, table);
        }
    }
    Some((best.1, best.0))
}

/// Per-band running sums for the split search.
struct BandSums {
    /// Up to each band's start.
    run: [Run; 23],
    /// Running sum of the least each band can cost: a lower bound.
    least: [usize; 23],
    /// How many bands so far hold a line that is not zero.
    loud: [u8; 23],
    /// The [`escape_width`] of each band's peak.
    width: [u8; 22],
    edge: [usize; 23],
    bands: usize,
}

impl BandSums {
    /// `None` if a value is beyond every escape.
    #[allow(clippy::inline_always)] // see `select_avx2`
    #[inline(always)]
    fn new<const WIDE: bool>(
        sfb: &[u16; 23],
        coeffs: &[i32; GRANULE_LINES],
        big_end: usize,
    ) -> Option<Self> {
        let cells = spectrum_cells(coeffs, big_end);
        let start = Run {
            cost: [0; 16],
            miss: [0; 16],
        };
        let mut s = Self {
            run: [start; 23],
            least: [0; 23],
            loud: [0; 23],
            width: [0; 22],
            edge: sfb.map(|e| usize::from(e).min(big_end)),
            bands: 22,
        };
        for i in 0..22 {
            let (lo, hi) = (s.edge[i], s.edge[i + 1]);
            let band = Sums::<WIDE>::of(&cells[lo / 2..hi / 2]);
            let mut width = 0;
            if band[15] > 0 {
                let peak = coeffs[lo..hi]
                    .iter()
                    .fold(0, |m, c| m.max(c.unsigned_abs()));
                width = escape_width(peak as i32);
                if width > MOST_LINBITS {
                    return None;
                }
            }
            s.width[i] = width as u8;
            // As in `best_pair_table`, one bit a pair means all zero.
            let loud = usize::from(band[0]) != (hi - lo) / 2;
            let (run, least) = Sums::<WIDE>::next_band(&band, width, &s.run[i]);
            s.run[i + 1] = run;
            s.least[i + 1] = s.least[i] + if loud { usize::from(least) } else { 0 };
            s.loud[i + 1] = s.loud[i] + u8::from(loud);
            if hi == big_end {
                s.bands = i + 1;
                break;
            }
        }
        Some(s)
    }

    /// The [`escape_width`] of the peak of bands `a..b`.
    fn width(&self, a: usize, b: usize) -> u8 {
        self.width[a..b].iter().fold(0, |m, &w| m.max(w))
    }

    /// Bits of bands `a..b`, with `width` that of their peak, under their cheapest
    /// table, as `book_for` finds them.
    #[allow(clippy::inline_always)] // see `select_avx2`
    #[inline(always)]
    fn price<const WIDE: bool>(&self, a: usize, b: usize, width: u8) -> usize {
        if self.loud[a] == self.loud[b] {
            return 0; // empty or all zero
        }
        // `new` let no wider one pass; `min` is for the compiler.
        let width = usize::from(width).min(MOST_LINBITS);
        usize::from(Sums::<WIDE>::cheapest(&self.run[a], &self.run[b], width))
    }

    fn table(&self, a: usize, b: usize) -> Option<u8> {
        let (from, to) = (&self.run[a], &self.run[b]);
        let sums: [u32; 16] = std::array::from_fn(|k| {
            if from.miss[k] == to.miss[k] {
                u32::from(to.cost[k] - from.cost[k])
            } else {
                1 << 20
            }
        });
        let pairs = (self.edge[b] - self.edge[a]) / 2;
        book_for(&sums, pairs, usize::from(self.width(a, b))).map(|t| t.0)
    }
}

/// The long-block region split, of every one `region0_count` and
/// `region1_count` can signal, whose three regions code `coeffs` below
/// `big_end` in the fewest bits, with their tables and that cost. `fixed` is a
/// split already in hand, to search from.
///
/// ISO/IEC 11172-3 2.4.2.7 leaves the split to the encoder: the decoder only
/// reads where each region ends, at a scalefactor band boundary. Each band's
/// cost under every book is summed once; a region's cost under a book is then a
/// difference of running sums.
///
/// Few of the 128 splits are priced. A region codes all its bands under one
/// book, so it costs at least the sum of each band's own cheapest, and a split
/// that cannot beat the best so far on that bound is passed over. The answer,
/// ties included, is that of pricing every split
/// (`split_search_matches_pricing_every_split`).
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn best_regions<const WIDE: bool>(
    sfb: &[u16; 23],
    coeffs: &[i32; GRANULE_LINES],
    big_end: usize,
    fixed: (u8, u8),
) -> Option<Regions> {
    let s = BandSums::new::<WIDE>(sfb, coeffs, big_end)?;
    let bands = s.bands;
    // The split in hand is one of those searched, so nothing dearer can win.
    let f1 = (usize::from(fixed.0) + 1).min(bands);
    let f2 = (usize::from(fixed.0) + usize::from(fixed.1) + 2).min(bands);
    let price = |a: usize, b: usize| s.price::<WIDE>(a, b, s.width(a, b));
    let in_hand = price(0, f1) + price(f1, f2) + price(f2, bands);
    let mut limit = in_hand + 1;
    // The bits of region 2 for each start of it.
    let mut tails = [0; 23];
    let mut width = 0;
    for i2 in (1..bands).rev() {
        width = width.max(s.width[i2]);
        tails[i2] = s.price::<WIDE>(i2, bands, width);
    }
    let mut best = None;
    let mut width0 = 0;
    for i1 in 1..=bands.min(16) {
        width0 = width0.max(s.width[i1 - 1]);
        let c0 = s.price::<WIDE>(0, i1, width0);
        // What region 0 costs over its bound never falls as it grows, so no
        // later start of region 1 can win either.
        let over = c0 - s.least[i1];
        if over + s.least[bands] >= limit {
            break;
        }
        // Splits past the last band cost what the one that ends there does, so
        // of those only the first is searched. With region 0 up to the last band,
        // that is the empty region 1.
        let mut width1 = 0;
        for i2 in (i1 + 1).min(bands)..=(i1 + 8).min(bands) {
            width1 = width1.max(s.width[i2 - 1]);
            if over + s.least[i2] + tails[i2] < limit {
                let bits = c0 + s.price::<WIDE>(i1, i2, width1) + tails[i2];
                if bits < limit {
                    limit = bits;
                    best = Some((i1, i2));
                }
            }
        }
    }
    let (i1, i2) = best?;
    Some(Regions {
        counts: ((i1 - 1) as u8, i2.saturating_sub(i1 + 1) as u8),
        tables: [s.table(0, i1)?, s.table(i1, i2)?, s.table(i2, bands)?],
        #[cfg(test)]
        bits: limit,
        in_hand,
    })
}

/// A long-block region split, as [`best_regions`] finds it.
struct Regions {
    /// `region0_count` and `region1_count`.
    counts: (u8, u8),
    tables: [u8; 3],
    /// What the three regions cost.
    #[cfg(test)]
    bits: usize,
    /// What the split the search started from costs.
    in_hand: usize,
}

/// Re-split a long granule's big-values region at the cheapest boundaries
/// ([`best_regions`]), keeping its quantized lines. The rate loop prices
/// candidates with the cheaper fixed split of [`select`]; this runs once on the
/// granule it settles on, unless [`select_split`] coded that, and the bits it frees
/// go to the granules after it.
pub fn resplit(header: &FrameHeader, quant: &mut super::quantize::QuantizedGranule) {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::isa::use_avx2() {
        // SAFETY: the CPU has AVX2. The function is safe code otherwise.
        return unsafe { resplit_avx2(header, quant) };
    }
    resplit_any::<false>(header, quant);
}

/// [`resplit_any`] compiled for AVX2, as [`select_avx2`] is.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn resplit_avx2(header: &FrameHeader, quant: &mut super::quantize::QuantizedGranule) {
    resplit_any::<true>(header, quant);
}

/// [`resplit`] on whatever the caller is compiled for.
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn resplit_any<const WIDE: bool>(
    header: &FrameHeader,
    quant: &mut super::quantize::QuantizedGranule,
) {
    let gi = &mut quant.side;
    if gi.window_switching || gi.big_values == 0 {
        return;
    }
    let sfb = tables::sfb_long_offsets(header.sample_rate);
    let big_end = (gi.big_values as usize * 2).min(GRANULE_LINES);
    let fixed = (gi.region0_count, gi.region1_count);
    if let Some(r) = best_regions::<WIDE>(sfb, &quant.coeffs, big_end, fixed) {
        (gi.region0_count, gi.region1_count) = r.counts;
        gi.table_select = r.tables;
    }
}

/// [`select`] and [`resplit`] in one pass over the spectrum: the side info of the
/// cheapest split, with the bits of `select`'s fixed one, which are what the rate
/// loop compares.
#[must_use]
pub fn select_split(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::isa::use_avx2() {
        // SAFETY: the CPU has AVX2. The function is safe code otherwise.
        return unsafe { select_split_avx2(header, coeffs, block_type) };
    }
    select_split_any::<false>(header, coeffs, block_type)
}

/// [`select_split_any`] compiled for AVX2, as [`select_avx2`] is.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_split_avx2(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    select_split_any::<true>(header, coeffs, block_type)
}

/// [`select_split`] on whatever the caller is compiled for.
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn select_split_any<const WIDE: bool>(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    if block_type != BlockType::Long {
        return select_any::<WIDE>(header, coeffs, block_type);
    }
    let (common, big_end, count1_bits) = ends(coeffs);
    if big_end == 0 {
        return select_any::<WIDE>(header, coeffs, block_type);
    }
    let sfb = tables::sfb_long_offsets(header.sample_rate);
    let Some(r) = best_regions::<WIDE>(sfb, coeffs, big_end, choose_regions(sfb, big_end)) else {
        return select_any::<WIDE>(header, coeffs, block_type);
    };
    let side = GranuleSideInfo {
        region0_count: r.counts.0,
        region1_count: r.counts.1,
        table_select: r.tables,
        ..common
    };
    (side, r.in_hand + count1_bits)
}

/// Codeword lengths of the 16 quad symbols under count1 tables A and B.
fn quad_lens() -> &'static [[u8; 16]; 2] {
    static LENS: std::sync::OnceLock<[[u8; 16]; 2]> = std::sync::OnceLock::new();
    LENS.get_or_init(|| {
        let mut lens = [[0u8; 16]; 2];
        for (q, row) in [&QUAD_A, &QUAD_B].into_iter().zip(lens.iter_mut()) {
            for (idx, len) in row.iter_mut().enumerate() {
                *len = q.book.code_len(idx).expect("quad index 0..15").1;
            }
        }
        lens
    })
}

/// Cheaper of the two count1 quad tables for `coeffs[lo..hi]` (`false`=A, `true`=B),
/// and that table's bit cost.
///
/// Every line here is -1, 0 or +1 (`lo` is `big_end`, past the last line with a
/// larger magnitude), so a quad's symbol index has one bit per non-zero line and
/// its sign-bit count is the index's popcount. Each quad's index is formed once
/// for both tables, and the lengths come from two 16-entry arrays: the same sums
/// as costing each quad through [`quad_bits`] under A and then under B.
fn best_quad_table(coeffs: &[i32; GRANULE_LINES], lo: usize, hi: usize) -> (bool, usize) {
    let [la, lb] = quad_lens();
    let (mut a, mut b, mut signs) = (0usize, 0usize, 0usize);
    let mut i = lo;
    while i + 4 <= hi {
        let (v, w, x, y) = (coeffs[i], coeffs[i + 1], coeffs[i + 2], coeffs[i + 3]);
        debug_assert!([v, w, x, y].iter().all(|c| c.unsigned_abs() <= 1));
        let idx = quad_index(v, w, x, y);
        a += la[idx] as usize;
        b += lb[idx] as usize;
        signs += idx.count_ones() as usize;
        i += 4;
    }
    let (a, b) = (a + signs, b + signs);
    if b < a {
        (true, b)
    } else {
        (false, a)
    }
}

/// Roughly split the big-values region into thirds at scalefactor-band boundaries.
fn choose_regions(sfb: &[u16; 23], big_end: usize) -> (u8, u8) {
    if big_end == 0 {
        return (0, 0);
    }
    let third = big_end / 3;
    let two_third = 2 * big_end / 3;
    let i1 = (1..=22).rfind(|&i| sfb[i] as usize <= third).unwrap_or(1);
    let i2 = (i1..=22)
        .rfind(|&i| sfb[i] as usize <= two_third)
        .unwrap_or(i1);
    ((i1 - 1).min(15) as u8, (i2 - i1).min(7) as u8)
}

/// The two ends of the coded spectrum: `big_end`, the even line count the
/// `big_values` pairs must cover (every line with |c| > 1, since count1 codes only
/// ±1), and `last_nz`, one past the last non-zero line.
///
/// One reverse walk finds both: the last non-zero line first, skipping the zero
/// tail eight lines at a time, then the last line with |c| > 1, which can only lie
/// at or below it. Two separate `rposition`s each walked the zero tail, on every
/// call of the rate loop. `coded_ends_matches_rposition` pins it to them.
fn coded_ends(coeffs: &[i32; GRANULE_LINES]) -> (usize, usize) {
    let last_nz = last_nonzero(coeffs);
    let mut big = last_nz;
    while big >= 8
        && coeffs[big - 8..big]
            .iter()
            .fold(0u32, |acc, &c| acc | u32::from(c.unsigned_abs() > 1))
            == 0
    {
        big -= 8;
    }
    while big > 0 && coeffs[big - 1].unsigned_abs() <= 1 {
        big -= 1;
    }
    // `big` is one past the last line with |c| > 1 (0 if none): round up to the
    // pair holding that line, as `(i / 2 + 1) * 2` of its index `i = big - 1`.
    let big_end = if big == 0 { 0 } else { ((big - 1) / 2 + 1) * 2 };
    (big_end, last_nz)
}

/// One past the last line that is not zero, 0 if all are.
#[inline]
fn last_nonzero(coeffs: &[i32; GRANULE_LINES]) -> usize {
    let mut last_nz = GRANULE_LINES;
    while last_nz >= 8
        && coeffs[last_nz - 8..last_nz]
            .iter()
            .fold(0, |acc, &c| acc | c)
            == 0
    {
        last_nz -= 8;
    }
    while last_nz > 0 && coeffs[last_nz - 1] == 0 {
        last_nz -= 1;
    }
    last_nz
}

/// **B4 / Q5** — partition a quantized spectrum and pick its codebooks, for any
/// `block_type`. Long blocks split into three region-count-derived regions; window-
/// switched blocks (short/start/stop) use the decoder's fixed `(36, bv2)` split.
/// Fills the Huffman side-info so [`encode`] and the decoder agree on the layout.
#[must_use]
pub fn select(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::isa::use_avx2() {
        // SAFETY: the CPU has AVX2. The function is safe code otherwise.
        return unsafe { select_avx2(header, coeffs, block_type) };
    }
    select_any::<false>(header, coeffs, block_type)
}

/// [`select_any`] compiled for AVX2: the same integer sums, a [`pair_costs`] row
/// of 16 lanes in one register where the baseline takes two.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn select_avx2(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    select_any::<true>(header, coeffs, block_type)
}

/// Where the big values of `coeffs` end, the side info that follows from the ends
/// alone, and the bits of the count1 region.
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn ends(coeffs: &[i32; GRANULE_LINES]) -> (GranuleSideInfo, usize, usize) {
    let (big_end, last_nz) = coded_ends(coeffs);
    let region_end = last_nz.max(big_end);
    let count1_quads = (region_end - big_end).div_ceil(4);
    let count1_end = (big_end + count1_quads * 4).min(GRANULE_LINES);
    debug_assert!(
        coeffs[count1_end..].iter().all(|&c| c == 0),
        "rzero invariant: no non-zero line past the coded region"
    );

    let (count1_select, count1_bits) = best_quad_table(coeffs, big_end, count1_end);
    let common = GranuleSideInfo {
        big_values: (big_end / 2) as u16,
        count1table_select: count1_select,
        ..Default::default()
    };
    (common, big_end, count1_bits)
}

/// [`select`] on whatever the caller is compiled for.
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn select_any<const WIDE: bool>(
    header: &FrameHeader,
    coeffs: &[i32; GRANULE_LINES],
    block_type: BlockType,
) -> (GranuleSideInfo, usize) {
    let (common, big_end, count1_bits) = ends(coeffs);

    let (side, big_bits) = if block_type == BlockType::Long {
        let sfb = tables::sfb_long_offsets(header.sample_rate);
        let (r0c, r1c) = choose_regions(sfb, big_end);
        let (r1, r2) = region_bounds_long(sfb, r0c, r1c, big_end);
        let cells = spectrum_cells(coeffs, big_end);
        let (t0, c0) = best_pair_table::<WIDE>(coeffs, &cells, 0, r1);
        let (t1, c1) = best_pair_table::<WIDE>(coeffs, &cells, r1, r2);
        let (t2, c2) = best_pair_table::<WIDE>(coeffs, &cells, r2, big_end);
        (
            GranuleSideInfo {
                region0_count: r0c,
                region1_count: r1c,
                table_select: [t0, t1, t2],
                ..common
            },
            c0 + c1 + c2,
        )
    } else {
        let (tables, big_bits) = windowed_tables::<WIDE>(coeffs, big_end);
        (
            GranuleSideInfo {
                window_switching: true,
                block_type,
                table_select: tables,
                ..common
            },
            big_bits,
        )
    };
    // Total part-3 bits = big_values + count1 — already summed here, so callers
    // never re-walk the spectrum (the `cost`-equals-this invariant is tested).
    (side, big_bits + count1_bits)
}

/// Pair-table selection for the window-switched fixed `(36, bv2)` region split
/// (used by short, start, and stop blocks), with the two regions' total bits.
/// Region 2 is empty.
#[must_use]
pub fn windowed_table_select(coeffs: &[i32; GRANULE_LINES], bv2: usize) -> ([u8; 3], usize) {
    windowed_tables::<false>(coeffs, bv2)
}

/// [`windowed_table_select`], its sums as wide as `WIDE` says ([`Sums`]).
#[allow(clippy::inline_always)] // see `select_avx2`
#[inline(always)]
fn windowed_tables<const WIDE: bool>(
    coeffs: &[i32; GRANULE_LINES],
    bv2: usize,
) -> ([u8; 3], usize) {
    let r1 = 36.min(bv2);
    let cells = spectrum_cells(coeffs, bv2);
    let (t0, c0) = best_pair_table::<WIDE>(coeffs, &cells, 0, r1);
    let (t1, c1) = best_pair_table::<WIDE>(coeffs, &cells, r1, bv2);
    ([t0, t1, 0], c0 + c1)
}

/// Huffman bit cost of a short-block coefficient set (counted, not emitted).
#[must_use]
pub fn cost_short(header: &FrameHeader, coeffs: &[i32; GRANULE_LINES]) -> usize {
    select(header, coeffs, BlockType::Short).1
}

// ── B3: emit the whole spectrum ───────────────────────────────────────────────

/// **B3** — encode one quantized granule's spectrum into `writer`, per the layout
/// in `quant.side`. Returns the number of Huffman bits written (the part3 length);
/// the caller adds the scalefactor (part2) bits to get `part2_3_length`.
pub fn encode(quant: &QuantizedGranule, header: &FrameHeader, writer: &mut BitWriter) -> usize {
    let start = writer.bit_len();
    let gi = &quant.side;
    let coeffs = &quant.coeffs;
    let sfb = tables::sfb_long_offsets(header.sample_rate);
    let bv2 = (gi.big_values as usize * 2).min(GRANULE_LINES);
    let (r1, r2) = region_bounds(gi, sfb, bv2);

    // big_values: pairs, table chosen per region.
    for (table, lo, hi) in [
        (gi.table_select[0], 0, r1),
        (gi.table_select[1], r1, r2),
        (gi.table_select[2], r2, bv2),
    ] {
        let t = PAIR_TABLES[usize::from(table).min(PAIR_TABLES.len() - 1)];
        for pair in coeffs[lo..hi].chunks_exact(2) {
            pair_emit(t, pair[0], pair[1], writer);
        }
    }
    let mut i = bv2;

    // count1: quads up to rzero (the decoder stops at the part2_3 budget, which the
    // caller sets from the returned length, so it reads exactly these).
    let quad = if gi.count1table_select {
        &QUAD_B
    } else {
        &QUAD_A
    };
    let rzero = last_nonzero(coeffs).max(bv2);
    while i + 4 <= GRANULE_LINES && i < rzero {
        quad_emit(
            quad,
            coeffs[i],
            coeffs[i + 1],
            coeffs[i + 2],
            coeffs[i + 3],
            writer,
        );
        i += 4;
    }

    writer.bit_len() - start
}

/// **A2** — bit cost of encoding `coeffs` under layout `gi`, counted without
/// emitting. Walks the exact regions [`encode`] does and sums `pair_bits` /
/// `quad_bits` (which equal the bits those coordinates emit), so the rate loop
/// can probe a gain without allocating a `BitWriter` or writing any codewords.
/// Returns the same value [`encode`] would return — pinned by a test.
pub fn cost(gi: &GranuleSideInfo, coeffs: &[i32; GRANULE_LINES], header: &FrameHeader) -> usize {
    let sfb = tables::sfb_long_offsets(header.sample_rate);
    let bv2 = (gi.big_values as usize * 2).min(GRANULE_LINES);
    let (r1, r2) = region_bounds(gi, sfb, bv2);
    let mut bits = 0usize;

    let mut i = 0;
    while i + 1 < bv2 {
        let t = if i < r1 {
            gi.table_select[0]
        } else if i < r2 {
            gi.table_select[1]
        } else {
            gi.table_select[2]
        } as usize;
        let pt = PAIR_TABLES[t.min(PAIR_TABLES.len() - 1)];
        bits =
            bits.saturating_add(pair_bits(pt, coeffs[i], coeffs[i + 1]).unwrap_or(usize::MAX / 4));
        i += 2;
    }

    let quad = if gi.count1table_select {
        &QUAD_B
    } else {
        &QUAD_A
    };
    let rzero = coeffs
        .iter()
        .rposition(|&c| c != 0)
        .map_or(0, |x| x + 1)
        .max(bv2);
    while i + 4 <= GRANULE_LINES && i < rzero {
        bits += quad_bits(quad, coeffs[i], coeffs[i + 1], coeffs[i + 2], coeffs[i + 3]);
        i += 4;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::ChannelMode;
    use crate::header::MpegVersion;

    fn hdr() -> FrameHeader {
        FrameHeader {
            version: MpegVersion::V1,
            crc_protected: false,
            bitrate_kbps: 128,
            sample_rate: 44100,
            padding: false,
            channel_mode: ChannelMode::Mono,
            copyright: false,
            original: true,
            emphasis: 0,
        }
    }

    /// Every split priced in turn: the oracle for `best_regions`.
    fn best_regions_full(
        sfb: &[u16; 23],
        coeffs: &[i32; GRANULE_LINES],
        big_end: usize,
    ) -> Option<(u8, u8, [u8; 3], usize)> {
        let cells = spectrum_cells(coeffs, big_end);
        let costs = pair_costs();
        let edge = |i: usize| (sfb[i] as usize).min(big_end);
        // Bands from here on lie past `big_end`: empty, as is any region of them.
        let bands = (1..=22).find(|&i| edge(i) == big_end).unwrap_or(22);
        let mut run = [[0u32; 16]; 23];
        let mut peaks = [0i32; 22];
        for i in 0..bands {
            // A band's sums fit 16 bits unless a book cannot code it, which then
            // saturates, as in `best_pair_table`.
            let mut band = [0u16; 16];
            for &cell in &cells[edge(i) / 2..edge(i + 1) / 2] {
                for (sum, &cost) in band.iter_mut().zip(&costs[usize::from(cell)]) {
                    *sum = sum.saturating_add(cost);
                }
            }
            run[i + 1] = std::array::from_fn(|k| {
                run[i][k]
                    + if band[k] == UNCOVERED {
                        1 << 20
                    } else {
                        u32::from(band[k])
                    }
            });
            // Only a region with an escape asks for its peak, and then a band with
            // none, all under 15, cannot be the one that sets it.
            if band[15] > 0 {
                peaks[i] = coeffs[edge(i)..edge(i + 1)]
                    .iter()
                    .map(|c| c.unsigned_abs() as i32)
                    .max()
                    .unwrap_or(0);
            }
        }
        let region = |a: usize, b: usize| {
            let (a, b) = (a.min(bands), b.min(bands));
            let sums: [u32; 16] = std::array::from_fn(|k| run[b][k] - run[a][k]);
            let peak = peaks[a..b].iter().copied().max().unwrap_or(0);
            book_for(&sums, (edge(b) - edge(a)) / 2, escape_width(peak))
        };
        let mut tails = [None; 23];
        let mut best: Option<(u8, u8, [u8; 3], usize)> = None;
        for r0c in 0..16u8 {
            let i1 = (usize::from(r0c) + 1).min(22);
            let Some((t0, c0)) = region(0, i1) else {
                continue;
            };
            for r1c in 0..8u8 {
                let i2 = (usize::from(r0c) + usize::from(r1c) + 2).min(22);
                let tail = *tails[i2].get_or_insert_with(|| region(i2, 22));
                if let (Some((t1, c1)), Some((t2, c2))) = (region(i1, i2), tail) {
                    let bits = c0 + c1 + c2;
                    if best.is_none_or(|b| bits < b.3) {
                        best = Some((r0c, r1c, [t0, t1, t2], bits));
                    }
                }
                // Splits past the last band cost what this one did.
                if i2 >= bands {
                    break;
                }
            }
            if i1 >= bands {
                break;
            }
        }
        best
    }

    /// Skipping hopeless splits changes nothing: every band table, silent bands,
    /// flat bands (ties), peaks around the escape, any even `big_end`, and a value
    /// no table reaches.
    #[test]
    fn split_search_matches_pricing_every_split() {
        let mut st = 0x9E37_79B9u32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        let rates = [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];
        for trial in 0..if cfg!(miri) { 36 } else { 9000usize } {
            let rate = rates[trial % rates.len()];
            let sfb = tables::sfb_long_offsets(rate);
            let mut c = [0i32; GRANULE_LINES];
            let flat = rng() & 1 == 0;
            for b in 0..22 {
                let top = [0i32, 0, 0, 1, 1, 2, 5, 14, 15, 16, 40, 8206][rng() as usize % 12];
                for v in &mut c[usize::from(sfb[b])..usize::from(sfb[b + 1])] {
                    let m = if flat { top } else { rng() as i32 % (top + 1) };
                    *v = if rng() & 1 == 0 { m } else { -m };
                }
            }
            if trial % 50 == 0 {
                c[rng() as usize % GRANULE_LINES] = 8207;
            }
            let big_end = 2 * (rng() as usize % (GRANULE_LINES / 2 + 1));
            let fixed = if trial % 3 == 0 {
                ((rng() % 16) as u8, (rng() % 8) as u8)
            } else {
                choose_regions(sfb, big_end)
            };
            assert_eq!(
                best_regions::<false>(sfb, &c, big_end, fixed)
                    .map(|r| (r.counts.0, r.counts.1, r.tables, r.bits)),
                best_regions_full(sfb, &c, big_end),
                "trial {trial}: rate {rate}, big_end {big_end}, from {fixed:?}"
            );
        }
    }

    /// The AVX2 sums are the plain ones: any cells, bands with and without books
    /// that miss them, every escape width, regions of one band and of many.
    #[test]
    #[cfg(target_arch = "x86_64")]
    #[cfg_attr(miri, ignore = "needs AVX2")]
    fn wide_sums_match_the_plain_ones() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut st = 0x0BAD_CAFEu32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (st >> 8) as usize
        };
        let costs = pair_costs();
        for trial in 0..3000 {
            let mut runs = vec![Run {
                cost: [0; 16],
                miss: [0; 16],
            }];
            let mut left = 288;
            while left > 0 && runs.len() < 23 {
                let n = (rng() % 40).min(left);
                left -= n;
                let top = [1, 2, 4, 8, 15, 16][rng() % 6];
                let cells: Vec<u8> = (0..n)
                    .map(|_| ((rng() % top) * 16 + rng() % top) as u8)
                    .collect();
                let band = rows(&cells, costs);
                // SAFETY: AVX2 was detected above.
                assert_eq!(unsafe { rows_avx2(&cells, costs) }, band, "trial {trial}");
                let width = if band[15] > 0 { rng() % 14 } else { 0 };
                let before = runs[runs.len() - 1];
                let plain = next_band(&band, width, &before);
                // SAFETY: AVX2 was detected above.
                let wide = unsafe { next_band_avx2(&band, width, &before) };
                assert_eq!(wide, plain, "trial {trial}: {band:?}, width {width}");
                runs.push(plain.0);
            }
            for _ in 0..40 {
                let b = 1 + rng() % (runs.len() - 1);
                let (from, to) = (&runs[rng() % b], &runs[b]);
                let width = rng() % (MOST_LINBITS + 1);
                let plain = cheapest(from, to, width);
                // SAFETY: AVX2 was detected above.
                let wide = unsafe { cheapest_avx2(from, to, width) };
                assert_eq!(wide, plain, "trial {trial}: {from:?} to {to:?}, {width}");
            }
        }
        // Enough cells to saturate every lane.
        let full = vec![0xFF; 33_000];
        // SAFETY: AVX2 was detected above.
        assert_eq!(unsafe { rows_avx2(&full, costs) }, rows(&full, costs));
    }

    /// The copies compiled for AVX2 choose what the baseline ones do: every block
    /// type, silence, small values, the escape edge and the largest codable ones.
    #[test]
    #[cfg(target_arch = "x86_64")]
    #[cfg_attr(miri, ignore = "needs AVX2")]
    fn wider_lanes_choose_the_same_tables() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut st = 0x6C07_8965u32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        let mut h = hdr();
        for trial in 0..6000usize {
            h.sample_rate = [44_100, 48_000, 32_000][trial % 3];
            let span = [0i32, 1, 2, 14, 15, 16, 40, 600, 8191, 8206][rng() as usize % 10];
            let fill = rng() as usize % (GRANULE_LINES + 1);
            let mut c = [0i32; GRANULE_LINES];
            for (i, v) in c.iter_mut().take(fill).enumerate() {
                let m = (rng() as i32 % (span + 1)) >> (i * 6 / GRANULE_LINES);
                *v = if rng() & 1 == 0 { m } else { -m };
            }
            for bt in [
                BlockType::Long,
                BlockType::Start,
                BlockType::Short,
                BlockType::Stop,
            ] {
                let base = select_any::<false>(&h, &c, bt);
                // SAFETY: AVX2 was detected above.
                let wide = unsafe { select_avx2(&h, &c, bt) };
                assert_eq!(wide, base, "trial {trial}: {bt:?}, span {span}");
                let granule = || QuantizedGranule {
                    coeffs: c,
                    side: base.0.clone(),
                    scalefactors: [0; 39],
                };
                let (mut a, mut b) = (granule(), granule());
                resplit_any::<false>(&h, &mut a);
                // SAFETY: AVX2 was detected above.
                unsafe { resplit_avx2(&h, &mut b) };
                assert_eq!(a.side, b.side, "trial {trial}: {bt:?}, span {span}");
                // One pass gives what the two give, at the fixed split's cost.
                let once = select_split_any::<false>(&h, &c, bt);
                assert_eq!(once, (a.side, base.1), "trial {trial}: {bt:?}, span {span}");
                // SAFETY: AVX2 was detected above.
                let wide = unsafe { select_split_avx2(&h, &c, bt) };
                assert_eq!(wide, once, "trial {trial}: {bt:?}, span {span}");
            }
        }
    }

    /// The searched split is never dearer than the fixed one, and `resplit`
    /// leaves side info whose cost is what `encode` writes.
    #[test]
    fn resplit_costs_no_more_and_round_trips() {
        let h = hdr();
        let mut st = 0x2545_F491u32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        let mut saved = 0usize;
        for trial in 0..if cfg!(miri) { 20 } else { 1500 } {
            let mut c = [0i32; GRANULE_LINES];
            let fill = (rng() as usize % 560) + 1;
            for (i, v) in c.iter_mut().take(fill).enumerate() {
                // Larger values low, as in music; an escape now and then.
                let span =
                    [24i32, 9, 3, 1][(i * 4 / fill).min(3)] * if trial % 7 == 0 { 40 } else { 1 };
                let m = (rng() as i32) % (span + 1);
                *v = if rng() & 1 == 0 { m } else { -m };
            }
            let (side, fixed) = select(&h, &c, BlockType::Long);
            let mut q = QuantizedGranule {
                coeffs: c,
                side,
                scalefactors: [0; 39],
            };
            resplit(&h, &mut q);
            let searched = cost(&q.side, &c, &h);
            assert!(searched <= fixed, "trial {trial}: {searched} > {fixed}");
            let mut w = BitWriter::with_capacity(4096);
            assert_eq!(encode(&q, &h, &mut w), searched, "trial {trial}");
            saved += fixed - searched;
        }
        assert!(saved > 0);
    }

    /// What lets `best_pair_table` cost one table per escape family: within 16-23
    /// and within 24-31 every codeword length is the same, `linbits` never falls,
    /// and all of them escape at 15.
    #[test]
    fn escape_families_share_a_codebook() {
        for (family, (first, linbits)) in COVERING.iter().zip(ESCAPES) {
            for (table, &linbits) in (first..).zip(&linbits) {
                assert_eq!(PAIR_TABLES[usize::from(table)].linbits, linbits);
            }
            for peak in 0..=8206 {
                let covering = (first..first + 8)
                    .find(|&t| pair_table_max(PAIR_TABLES[usize::from(t)]) >= peak)
                    .unwrap();
                let linbits = PAIR_TABLES[usize::from(covering)].linbits;
                assert_eq!(family[escape_width(peak)], (covering, linbits), "{peak}");
            }
        }
        assert_eq!(escape_width(8207), MOST_LINBITS + 1);
        for family in [16..24usize, 24..32] {
            let first = PAIR_TABLES[family.start];
            let mut linbits = 0;
            for t in family {
                let t = PAIR_TABLES[t];
                assert_eq!(t.dim, 16);
                assert!(t.linbits > 0 && t.linbits >= linbits, "linbits fell");
                linbits = t.linbits;
                for idx in 0..256 {
                    assert_eq!(t.book.code_len(idx), first.book.code_len(idx));
                }
            }
        }
        assert!(PAIR_TABLES[..16].iter().all(|t| t.linbits == 0));
        // And `BOOKS` names every non-empty table below 16, plus the two heads.
        let coded = (0..16u8).filter(|&t| PAIR_TABLES[usize::from(t)].dim > 0);
        assert!(coded.chain([16, 24]).eq(BOOKS));
    }

    /// Select tables, encode, decode back — coefficients must survive exactly.
    fn round_trip(coeffs: &[i32; GRANULE_LINES]) {
        let header = hdr();
        let (side, _) = select(&header, coeffs, BlockType::Long);
        let quant = QuantizedGranule {
            coeffs: *coeffs,
            side: side.clone(),
            scalefactors: [0; 39],
        };
        let mut w = BitWriter::new();
        let hlen = encode(&quant, &header, &mut w);
        let bits = w.finish();

        let mut pos = 0;
        let (out, _nz) = crate::decode::huffman::decode(&bits, &mut pos, hlen, &header, &side);
        assert_eq!(pos, hlen, "decoder must consume exactly the emitted bits");
        assert_eq!(out, *coeffs, "spectrum must round-trip exactly");
    }

    #[test]
    fn round_trip_count1_only() {
        // Small values + trailing zeros: count1-dominated.
        let mut c = [0i32; GRANULE_LINES];
        for (i, v) in c.iter_mut().take(40).enumerate() {
            *v = [(-1), 0, 1, 1, 0, -1, 0, 1][i % 8];
        }
        round_trip(&c);
    }

    #[test]
    fn round_trip_big_values_and_signs() {
        let mut c = [0i32; GRANULE_LINES];
        // Low-frequency big values (need pair tables), then small, then zeros.
        let seed = [12, -7, 3, -2, 5, 9, -4, 2, 1, -1, 1, 0, 2, -3];
        c[..seed.len()].copy_from_slice(&seed);
        for (i, v) in c.iter_mut().take(80).skip(seed.len()).enumerate() {
            *v = [0, 1, -1, 0, 1, 0, -1, 0][i % 8];
        }
        round_trip(&c);
    }

    #[test]
    fn round_trip_linbits_escape() {
        // Large magnitudes force the ESC (linbits) tables.
        let mut c = [0i32; GRANULE_LINES];
        c[0] = 600;
        c[1] = -432;
        c[2] = 87;
        c[3] = -15;
        c[4] = 1;
        c[5] = -1;
        round_trip(&c);
    }

    #[test]
    fn round_trip_all_zero() {
        round_trip(&[0i32; GRANULE_LINES]);
    }

    #[test]
    fn round_trip_dense_spectrum() {
        // A broad, deterministic spectrum with rzero in the top lines.
        let mut c = [0i32; GRANULE_LINES];
        let mut s = 0x9E3779B9u32;
        for v in c.iter_mut().take(500) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let r = (s >> 24) as i32; // 0..255
            *v = (r % 11) - 5; // -5..5
        }
        round_trip(&c);
    }

    /// A2 + C invariant: `select`'s returned bit cost and the standalone `cost`
    /// must both equal what `encode` actually writes, for every layout the rate
    /// loop might probe — so the redundancy-eliminated path stays bit-exact.
    fn assert_cost_matches(coeffs: &[i32; GRANULE_LINES]) {
        let header = hdr();
        for bt in [BlockType::Long, BlockType::Short] {
            let (side, sel_cost) = select(&header, coeffs, bt);
            let q = QuantizedGranule {
                coeffs: *coeffs,
                side: side.clone(),
                scalefactors: [0; 39],
            };
            let mut w = BitWriter::new();
            let emitted = encode(&q, &header, &mut w);
            assert_eq!(
                cost(&side, coeffs, &header),
                emitted,
                "cost vs encode ({bt:?})"
            );
            assert_eq!(sel_cost, emitted, "select cost vs encode ({bt:?})");
        }
    }

    #[test]
    fn cost_matches_encoded_bits() {
        let mut dense = [0i32; GRANULE_LINES];
        let mut s = 0x1234_5678u32;
        for v in dense.iter_mut().take(530) {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((s >> 23) as i32 % 21) - 10; // -10..10, exercises pairs+escapes+count1
        }
        assert_cost_matches(&dense);

        let mut esc = [0i32; GRANULE_LINES];
        esc[0] = 700;
        esc[1] = -512;
        esc[2] = 40;
        esc[3] = -1;
        esc[4] = 1;
        assert_cost_matches(&esc);

        assert_cost_matches(&[0i32; GRANULE_LINES]);
    }

    /// Reference: costing every covering table by itself with `estimate_bits`.
    fn best_pair_table_ref(coeffs: &[i32; GRANULE_LINES], lo: usize, hi: usize) -> (u8, usize) {
        if lo >= hi {
            return (0, 0);
        }
        let slice = &coeffs[lo..hi];
        let peak = slice.iter().map(|c| c.unsigned_abs()).max().unwrap_or(0) as i32;
        let mut best = (usize::MAX, 0u8);
        for table in 0u8..PAIR_TABLES.len() as u8 {
            if pair_table_max(PAIR_TABLES[table as usize]) < peak {
                continue;
            }
            let cost = estimate_bits(slice, table);
            if cost < best.0 {
                best = (cost, table);
            }
        }
        (best.1, best.0)
    }

    /// **C gate.** The one-pass table search must return the identical
    /// `(table, cost)` as the per-table reference — across small values (the common
    /// case), escape-range values and all-zero regions. Regions are whole pairs:
    /// their bounds are scalefactor-band offsets, 36, or the even `big_end`.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn best_pair_table_matches_ref() {
        let mut st = 0x517C_C1EFu32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        for trial in 0..4000 {
            let mut c = [0i32; GRANULE_LINES];
            // Vary the value range per trial: mostly small, sometimes large (escape).
            let span = [2i32, 4, 8, 16, 64, 600, 1, 15, 8206, 9000][trial % 10];
            let fill = (rng() as usize % 400) + 1;
            for v in c.iter_mut().take(fill) {
                let m = (rng() as i32) % (span + 1);
                *v = if rng() & 1 == 0 { m } else { -m };
            }
            // Random even-aligned region.
            let lo = (rng() as usize % 100) & !1;
            let hi = (lo + 2 + ((rng() as usize % 300) & !1)).min(GRANULE_LINES);
            assert_eq!(
                best_pair_table::<false>(&c, &spectrum_cells(&c, hi), lo, hi),
                best_pair_table_ref(&c, lo, hi),
                "trial {trial}: span {span}, region [{lo},{hi})"
            );
        }
    }

    /// The SSE2 cell former equals its scalar twin, extremes included.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn pair_cells_matches_scalar() {
        let mut st = 0x9E37_79B9u32;
        for trial in 0..if cfg!(miri) { 60 } else { 2000usize } {
            let lines: [i32; 16] = std::array::from_fn(|_| {
                st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let m = (st >> 8) as i32 % [2, 14, 16, 18, 8207, 1 << 20][trial % 6];
                match st & 63 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => -32768,
                    s if s & 4 == 0 => -m,
                    _ => m,
                }
            });
            assert_eq!(pair_cells(&lines), pair_cells_scalar(&lines), "{lines:?}");
        }
    }

    /// Every region bound is even, at every rate, so no region splits a pair.
    #[test]
    fn region_bounds_are_whole_pairs() {
        for rate in [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000] {
            let sfb = tables::sfb_long_offsets(rate);
            assert!(sfb.iter().all(|&o| o % 2 == 0), "{rate}: {sfb:?}");
        }
    }

    /// `coded_ends` is the two `rposition` scans it replaced, on spectra with every
    /// tail shape: all zero, a ±1 count1 tail above the last big value, a big value
    /// at the very top, and lone values at each 8-line block boundary.
    #[test]
    fn coded_ends_matches_rposition() {
        fn reference(c: &[i32; GRANULE_LINES]) -> (usize, usize) {
            let big_end = c
                .iter()
                .rposition(|&v| v.abs() > 1)
                .map_or(0, |i| (i / 2 + 1) * 2);
            let last_nz = c.iter().rposition(|&v| v != 0).map_or(0, |i| i + 1);
            (big_end, last_nz)
        }
        let mut st = 0x2545_F491u32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        let mut cases: Vec<[i32; GRANULE_LINES]> = vec![[0; GRANULE_LINES]];
        for at in [0usize, 1, 7, 8, 9, 15, 16, 567, 568, 574, 575] {
            for v in [-2, -1, 1, 2, 300] {
                let mut c = [0; GRANULE_LINES];
                c[at] = v;
                cases.push(c);
            }
        }
        for _ in 0..if cfg!(miri) { 60 } else { 3000 } {
            let mut c = [0i32; GRANULE_LINES];
            let big = rng() as usize % (GRANULE_LINES + 1);
            let tail = (big + rng() as usize % 200).min(GRANULE_LINES);
            for v in &mut c[..big] {
                *v = (rng() as i32 % 9) - 4;
            }
            for v in &mut c[big..tail] {
                *v = (rng() as i32 % 3) - 1;
            }
            cases.push(c);
        }
        for c in &cases {
            assert_eq!(coded_ends(c), reference(c));
        }
    }

    /// The quad-table choice through the length arrays and popcount is the
    /// per-quad `quad_bits` sum under each table it replaced.
    #[test]
    fn best_quad_table_matches_quad_bits() {
        let mut st = 0x9E37_79B9u32;
        let mut rng = || {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            st >> 8
        };
        for _ in 0..if cfg!(miri) { 100 } else { 2000 } {
            let mut c = [0i32; GRANULE_LINES];
            let lo = (rng() as usize % 300) & !1;
            let hi = (lo + 4 * (rng() as usize % 70)).min(GRANULE_LINES);
            for v in &mut c[lo..hi] {
                *v = (rng() as i32 % 3) - 1;
            }
            let (mut a, mut b) = (0, 0);
            let mut i = lo;
            while i + 4 <= hi {
                a += quad_bits(&QUAD_A, c[i], c[i + 1], c[i + 2], c[i + 3]);
                b += quad_bits(&QUAD_B, c[i], c[i + 1], c[i + 2], c[i + 3]);
                i += 4;
            }
            let want = if b < a { (true, b) } else { (false, a) };
            assert_eq!(best_quad_table(&c, lo, hi), want, "region [{lo},{hi})");
        }
    }

    #[test]
    fn estimate_matches_emitted_bits() {
        // B2's estimate must equal what B3 actually writes for a pure pair region.
        let mut c = [0i32; GRANULE_LINES];
        let seed = [4, -3, 2, -1, 5, 6, -2, 1];
        c[..seed.len()].copy_from_slice(&seed);
        let cells = spectrum_cells(&c, seed.len());
        let (table, _) = best_pair_table::<false>(&c, &cells, 0, seed.len());
        let est = estimate_bits(&c[0..seed.len()], table);

        let t = PAIR_TABLES[table as usize];
        let mut w = BitWriter::new();
        let mut i = 0;
        while i + 1 < seed.len() {
            pair_emit(t, c[i], c[i + 1], &mut w);
            i += 2;
        }
        assert_eq!(est, w.bit_len(), "estimate must match emitted bits");
    }
}
