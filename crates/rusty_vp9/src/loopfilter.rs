//! VP9 in-loop deblocking filter (ISO/VP9 §8.8 / libvpx `vp9_loopfilter.c` +
//! `vpx_dsp/loopfilter.c`). Applied to the reconstructed frame after intra/inter
//! reconstruction, before the frame is output or used as a reference.
//!
//! This is the general (`non420`) per-plane path, which is correct for every
//! subsampling. Filtering proceeds superblock by superblock: for each 64×64 it
//! builds per-edge masks (16/8/4-wide and the internal 4×4 edge) from each
//! block's transform size, then applies the vertical edges followed by the
//! horizontal edges. The leaf kernels (`filter4/8/16`) are transcribed verbatim.

use crate::block::ModeInfo;
use crate::geom_tables::MAX_TXSIZE;
use crate::FrameHeader;

pub(crate) const MAX_LOOP_FILTER: usize = 63;
pub(crate) const MI_BLOCK_SIZE: usize = 8; // mi units per superblock side

// Block geometry in 4×4 / 8×8 units, indexed by BLOCK_SIZE.
const NUM_4X4_W: [usize; 13] = [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16];
const NUM_4X4_H: [usize; 13] = [1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16];
const NUM_8X8_W: [usize; 13] = [1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8];
const NUM_8X8_H: [usize; 13] = [1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8];

/// `mode_lf_lut`: maps a prediction mode to its loop-filter mode-delta class.
/// All intra modes are class 0; for inter, ZEROMV is 0 and the rest are 1.
const MODE_LF_LUT: [u8; 14] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1];

/// Per-level thresholds (`loop_filter_thresh`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Thresh {
    // Pre-scaled by `<<(bd-8)` so the leaf masks compare directly (i32 because a
    // 12-bit `mblim` exceeds 8 bits).
    pub(crate) mblim: i32,
    pub(crate) lim: i32,
    pub(crate) hev_thr: i32,
}

/// All sharpness-derived thresholds plus the per-(segment,ref,mode) levels.
struct LfInfo {
    thr: [Thresh; MAX_LOOP_FILTER + 1],
    // lvl[seg][ref][mode_class]; only seg 0 / ref 0 used on a key frame.
    lvl: [[[u8; 2]; 4]; 8],
}

fn build_lf_info(h: &FrameHeader) -> LfInfo {
    let sharpness = h.loop_filter_sharpness as i32;
    // Threshold scale for high bit depth (`0` at 8-bit).
    let shift = (h.bit_depth.max(8) as i32) - 8;
    let mut thr = [Thresh::default(); MAX_LOOP_FILTER + 1];
    for (lvl, t) in thr.iter_mut().enumerate() {
        let lvl = lvl as i32;
        let mut bil = lvl >> ((sharpness > 0) as i32 + (sharpness > 4) as i32);
        if sharpness > 0 && bil > 9 - sharpness {
            bil = 9 - sharpness;
        }
        if bil < 1 {
            bil = 1;
        }
        t.lim = bil << shift;
        t.mblim = (2 * (lvl + 2) + bil) << shift;
        t.hev_thr = (lvl >> 4) << shift;
    }

    // Per-segment / ref / mode levels (`vp9_loop_filter_frame_init`).
    let base = h.loop_filter_level as i32;
    let scale = 1 << (base >> 5);
    let mut lvl = [[[0u8; 2]; 4]; 8];
    for (seg_id, seg) in lvl.iter_mut().enumerate() {
        // Per-segment base level via SEG_LVL_ALT_LF (feature index 1).
        let mut lvl_seg = base;
        if h.seg_enabled && h.seg_feature_enabled[seg_id][1] {
            let data = h.seg_feature_data[seg_id][1];
            lvl_seg =
                (if h.seg_abs_delta { data } else { base + data }).clamp(0, MAX_LOOP_FILTER as i32);
        }
        if !h.lf_delta_enabled {
            for refs in seg.iter_mut() {
                refs[0] = lvl_seg as u8;
                refs[1] = lvl_seg as u8;
            }
        } else {
            let intra = (lvl_seg + h.lf_ref_deltas[0] * scale).clamp(0, MAX_LOOP_FILTER as i32);
            seg[0][0] = intra as u8;
            for r in 1..4 {
                for m in 0..2 {
                    let v = lvl_seg + h.lf_ref_deltas[r] * scale + h.lf_mode_deltas[m] * scale;
                    seg[r][m] = v.clamp(0, MAX_LOOP_FILTER as i32) as u8;
                }
            }
        }
    }
    LfInfo { thr, lvl }
}

fn get_filter_level(lf: &LfInfo, mi: &ModeInfo) -> u8 {
    // Indexed by the block's reference (INTRA=0, LAST=1, GOLDEN=2, ALTREF=3) so
    // GOLDEN/ALTREF blocks pick up their own ref-delta level, not LAST's.
    let refidx = if mi.is_inter {
        (mi.ref_frame[0] as usize).clamp(1, 3)
    } else {
        0
    };
    lf.lvl[mi.segment_id as usize][refidx][MODE_LF_LUT[mi.mode as usize] as usize]
}

/// Chroma/luma transform size for a plane (4:4:4 / luma → identity).
fn plane_tx_size(mi: &ModeInfo, ss_x: usize, ss_y: usize) -> usize {
    let tx = mi.tx_size as usize;
    if ss_x == 0 && ss_y == 0 {
        return tx;
    }
    // uv_txsize: clamp to the max tx of the subsampled block size.
    tx.min(SS_MAX_TX[ss_x & 1][ss_y & 1][mi.sb_type as usize] as usize)
}

/// `MAX_TXSIZE[ss_size_lookup(bsize, ss_x, ss_y)]` for every block size and
/// subsampling, built at compile time. The run-time form searched the thirteen
/// block sizes for the subsampled dimensions on every 8x8 cell of every
/// subsampled plane. `ss_max_tx_table_matches_lookup` pins it to that search.
const SS_MAX_TX: [[[u8; 13]; 2]; 2] = build_ss_max_tx();

const fn build_ss_max_tx() -> [[[u8; 13]; 2]; 2] {
    let mut t = [[[0u8; 13]; 2]; 2];
    let mut sx = 0;
    while sx < 2 {
        let mut sy = 0;
        while sy < 2 {
            let mut b = 0;
            while b < 13 {
                let mut ssb = b;
                if sx != 0 || sy != 0 {
                    let w0 = NUM_4X4_W[b] >> sx;
                    let h0 = NUM_4X4_H[b] >> sy;
                    let w = if w0 < 1 { 1 } else { w0 };
                    let hgt = if h0 < 1 { 1 } else { h0 };
                    ssb = 0; // BLOCK_4X4 when nothing matches
                    let mut found = false;
                    let mut k = 0;
                    while k < 13 {
                        if !found && NUM_4X4_W[k] == w && NUM_4X4_H[k] == hgt {
                            ssb = k;
                            found = true;
                        }
                        k += 1;
                    }
                }
                t[sx][sy][b] = MAX_TXSIZE[ssb] as u8;
                b += 1;
            }
            sy += 1;
        }
        sx += 1;
    }
    t
}

/// `ss_size_lookup[bsize][ss_x][ss_y]` for the common 4:2:0/4:2:2/4:4:4 cases.
/// (The oracle for [`SS_MAX_TX`].)
#[cfg(test)]
fn ss_size_lookup(bsize: usize, ss_x: usize, ss_y: usize) -> usize {
    // Map a luma block size to the chroma block size under subsampling.
    // Derived from libvpx ss_size_lookup; BLOCK_INVALID cases clamp to 4x4.
    const BLOCK_4X4: usize = 0;
    if ss_x == 0 && ss_y == 0 {
        return bsize;
    }
    // num 4x4 reduced by subsampling, recomposed to a block size.
    let w = (NUM_4X4_W[bsize] >> ss_x).max(1);
    let hgt = (NUM_4X4_H[bsize] >> ss_y).max(1);
    // Find the block size with these 4x4 dims.
    for b in 0..13 {
        if NUM_4X4_W[b] == w && NUM_4X4_H[b] == hgt {
            return b;
        }
    }
    BLOCK_4X4
}

// ---- leaf kernels (vpx_dsp/loopfilter.c) -------------------------------
// The scalar single-position kernels below are the bit-exactness oracle for the
// SIMD `filter_edge8` (see the `filter_edge8_matches_scalar` test); the shipped
// decoder always goes through `filter_edge8`, so they are test-only.
#[cfg(test)]
pub(crate) mod scalar_ref {
    use super::*;

    // High-bit-depth aware leaf math. `base = 1<<(bd-1)` (128 at 8-bit); the signed
    // clamp range is `[-base, base-1]`. The mask thresholds are pre-scaled by
    // `<<(bd-8)` in `build_lf_info`, and the flat threshold is `1<<(bd-8)`.
    #[inline]
    fn sclamp(v: i32, base: i32) -> i32 {
        v.clamp(-base, base - 1)
    }
    #[inline]
    fn to_s(p: u16, base: i32) -> i32 {
        p as i32 - base
    }
    #[inline]
    fn from_s(v: i32, base: i32) -> u16 {
        (sclamp(v, base) + base) as u16
    }
    #[inline]
    fn rpo2(x: i32, n: u32) -> u16 {
        ((x + (1 << (n - 1))) >> n) as u16
    }

    #[inline]
    fn filter_mask(limit: i32, blimit: i32, p: [u16; 4], q: [u16; 4]) -> bool {
        let d = |a: u16, b: u16| (a as i32 - b as i32).unsigned_abs();
        let lim = limit as u32;
        d(p[3], p[2]) <= lim
            && d(p[2], p[1]) <= lim
            && d(p[1], p[0]) <= lim
            && d(q[1], q[0]) <= lim
            && d(q[2], q[1]) <= lim
            && d(q[3], q[2]) <= lim
            && d(p[0], q[0]) * 2 + d(p[1], q[1]) / 2 <= blimit as u32
    }

    #[inline]
    fn flat_mask4(p: [u16; 4], q: [u16; 4], flat_thr: u32) -> bool {
        let d = |a: u16, b: u16| (a as i32 - b as i32).unsigned_abs();
        d(p[1], p[0]) <= flat_thr
            && d(q[1], q[0]) <= flat_thr
            && d(p[2], p[0]) <= flat_thr
            && d(q[2], q[0]) <= flat_thr
            && d(p[3], p[0]) <= flat_thr
            && d(q[3], q[0]) <= flat_thr
    }

    #[inline]
    fn hev_mask(thresh: i32, p1: u16, p0: u16, q0: u16, q1: u16) -> bool {
        let d = |a: u16, b: u16| (a as i32 - b as i32).unsigned_abs();
        d(p1, p0) > thresh as u32 || d(q1, q0) > thresh as u32
    }

    /// 4-tap narrow filter. `buf[i]` is q0; pixels accessed at ±`st`.
    fn filter4(buf: &mut [u16], i: usize, st: usize, thresh: i32, base: i32) {
        let p1 = buf[i - 2 * st];
        let p0 = buf[i - st];
        let q0 = buf[i];
        let q1 = buf[i + st];
        let (ps1, ps0, qs0, qs1) = (
            to_s(p1, base),
            to_s(p0, base),
            to_s(q0, base),
            to_s(q1, base),
        );
        let hev = hev_mask(thresh, p1, p0, q0, q1);
        let mut filter = if hev { sclamp(ps1 - qs1, base) } else { 0 };
        filter = sclamp(filter + 3 * (qs0 - ps0), base);
        let filter1 = sclamp(filter + 4, base) >> 3;
        let filter2 = sclamp(filter + 3, base) >> 3;
        buf[i] = from_s(qs0 - filter1, base);
        buf[i - st] = from_s(ps0 + filter2, base);
        let f = if !hev { (filter1 + 1) >> 1 } else { 0 };
        buf[i + st] = from_s(qs1 - f, base);
        buf[i - 2 * st] = from_s(ps1 + f, base);
    }

    /// Apply the appropriate-width filter at a single edge position `i` (q0), with
    /// across-edge step `st`. `width` is 4, 8, or 16 (mblim is the wide limit).
    pub(crate) fn filter_edge(
        buf: &mut [u16],
        i: usize,
        st: usize,
        width: usize,
        t: &Thresh,
        bd: i32,
    ) {
        let base = 1 << (bd - 1);
        let flat_thr = 1u32 << (bd - 8);
        let g = |buf: &[u16], k: i32| buf[(i as i32 + k * st as i32) as usize];
        let p = [g(buf, -1), g(buf, -2), g(buf, -3), g(buf, -4)];
        let q = [g(buf, 0), g(buf, 1), g(buf, 2), g(buf, 3)];
        if !filter_mask(t.lim, t.mblim, p, q) {
            return;
        }
        let flat = flat_mask4(p, q, flat_thr);
        if width >= 16 && flat {
            // flat2 over the 8-wide neighbourhood.
            let pe = [g(buf, -5), g(buf, -6), g(buf, -7), g(buf, -8)];
            let qe = [g(buf, 4), g(buf, 5), g(buf, 6), g(buf, 7)];
            let d = |a: u16, b: u16| (a as i32 - b as i32).unsigned_abs();
            let flat2 = d(pe[0], p[0]) <= flat_thr
                && d(qe[0], q[0]) <= flat_thr
                && d(pe[1], p[0]) <= flat_thr
                && d(qe[1], q[0]) <= flat_thr
                && d(pe[2], p[0]) <= flat_thr
                && d(qe[2], q[0]) <= flat_thr
                && d(pe[3], p[0]) <= flat_thr
                && d(qe[3], q[0]) <= flat_thr;
            if flat2 {
                filter16(buf, i, st);
                return;
            }
        }
        if width >= 8 && flat {
            filter8(buf, i, st);
        } else {
            filter4(buf, i, st, t.hev_thr, base);
        }
    }

    /// 7-tap wide filter (used when `flat`).
    fn filter8(buf: &mut [u16], i: usize, st: usize) {
        let g = |k: i32| buf[(i as i32 + k * st as i32) as usize] as i32;
        let (p3, p2, p1, p0) = (g(-4), g(-3), g(-2), g(-1));
        let (q0, q1, q2, q3) = (g(0), g(1), g(2), g(3));
        buf[i - 3 * st] = rpo2(p3 + p3 + p3 + 2 * p2 + p1 + p0 + q0, 3);
        buf[i - 2 * st] = rpo2(p3 + p3 + p2 + 2 * p1 + p0 + q0 + q1, 3);
        buf[i - st] = rpo2(p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2, 3);
        buf[i] = rpo2(p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3, 3);
        buf[i + st] = rpo2(p1 + p0 + q0 + 2 * q1 + q2 + q3 + q3, 3);
        buf[i + 2 * st] = rpo2(p0 + q0 + q1 + 2 * q2 + q3 + q3 + q3, 3);
    }

    /// 15-tap wide filter (used when `flat` and `flat2`).
    fn filter16(buf: &mut [u16], i: usize, st: usize) {
        let g = |k: i32| buf[(i as i32 + k * st as i32) as usize] as i32;
        let p: Vec<i32> = (0..8).map(|k| g(-1 - k)).collect(); // p0..p7
        let q: Vec<i32> = (0..8).map(|k| g(k)).collect(); // q0..q7
        let s = |off: i32| (i as i32 + off * st as i32) as usize;
        let (p0, p1, p2, p3, p4, p5, p6, p7) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        let (q0, q1, q2, q3, q4, q5, q6, q7) = (q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        buf[s(-7)] = rpo2(p7 * 7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0, 4);
        buf[s(-6)] = rpo2(p7 * 6 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1, 4);
        buf[s(-5)] = rpo2(
            p7 * 5 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2,
            4,
        );
        buf[s(-4)] = rpo2(
            p7 * 4 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3,
            4,
        );
        buf[s(-3)] = rpo2(
            p7 * 3 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4,
            4,
        );
        buf[s(-2)] = rpo2(
            p7 * 2 + p6 + p5 + p4 + p3 + p2 + p1 * 2 + p0 + q0 + q1 + q2 + q3 + q4 + q5,
            4,
        );
        buf[s(-1)] = rpo2(
            p7 + p6 + p5 + p4 + p3 + p2 + p1 + p0 * 2 + q0 + q1 + q2 + q3 + q4 + q5 + q6,
            4,
        );
        buf[s(0)] = rpo2(
            p6 + p5 + p4 + p3 + p2 + p1 + p0 + q0 * 2 + q1 + q2 + q3 + q4 + q5 + q6 + q7,
            4,
        );
        buf[s(1)] = rpo2(
            p5 + p4 + p3 + p2 + p1 + p0 + q0 + q1 * 2 + q2 + q3 + q4 + q5 + q6 + q7 * 2,
            4,
        );
        buf[s(2)] = rpo2(
            p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 * 3,
            4,
        );
        buf[s(3)] = rpo2(
            p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 * 4,
            4,
        );
        buf[s(4)] = rpo2(
            p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 * 5,
            4,
        );
        buf[s(5)] = rpo2(p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 * 6, 4);
        buf[s(6)] = rpo2(p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 * 7, 4);
    }
} // mod scalar_ref

// ---- per-plane superblock filtering (vp9_filter_block_plane_non420) -----

#[allow(clippy::too_many_arguments)]
/// A/B switch for mask sharing (DEFAULT ON; set to rebuild per plane).
fn no_mask_share() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| crate::tune::var("VP9_NO_LF_MASK_SHARE").is_ok())
}

/// The per-superblock loop-filter masks. Built once per (subsampling, SB) and
/// reused across planes that share a subsampling — for 4:2:0/4:2:2/4:4:4 the U
/// and V planes always do, so this removes one of the three walks over the
/// `ModeInfo` grid that the loop filter used to make per superblock.
#[cfg_attr(test, derive(Debug, PartialEq))]
pub(crate) struct SbMasks {
    pub(crate) v16: [u32; MI_BLOCK_SIZE],
    pub(crate) v8: [u32; MI_BLOCK_SIZE],
    pub(crate) v4: [u32; MI_BLOCK_SIZE],
    pub(crate) m16x16: [u32; MI_BLOCK_SIZE],
    pub(crate) m8x8: [u32; MI_BLOCK_SIZE],
    pub(crate) m4x4: [u32; MI_BLOCK_SIZE],
    pub(crate) m4x4_int: [u32; MI_BLOCK_SIZE],
    pub(crate) lfl: [u8; MI_BLOCK_SIZE * MI_BLOCK_SIZE],
}

/// Build a superblock's masks block by block.
///
/// Blocks are aligned to their own size, so the first cell of the grid that
/// belongs to one is its corner: its bits are worked out there for all of its
/// rows, and later cells of it are stepped over.
#[allow(clippy::too_many_arguments)]
fn build_sb_masks(
    ss_x: usize,
    ss_y: usize,
    lf: &LfInfo,
    mi_grid: &[ModeInfo],
    mi_rows: usize,
    mi_cols: usize,
    mi_row: usize,
    mi_col: usize,
) -> SbMasks {
    let mut m = SbMasks {
        v16: [0; MI_BLOCK_SIZE],
        v8: [0; MI_BLOCK_SIZE],
        v4: [0; MI_BLOCK_SIZE],
        m16x16: [0; MI_BLOCK_SIZE],
        m8x8: [0; MI_BLOCK_SIZE],
        m4x4: [0; MI_BLOCK_SIZE],
        m4x4_int: [0; MI_BLOCK_SIZE],
        lfl: [0; MI_BLOCK_SIZE * MI_BLOCK_SIZE],
    };
    let (row_step, col_step) = (1 << ss_y, 1 << ss_x);
    // The cells of this superblock that lie inside the frame.
    let n_rows = MI_BLOCK_SIZE.min(mi_rows - mi_row);
    let n_cols = MI_BLOCK_SIZE.min(mi_cols - mi_col);
    // In a subsampled plane the frame's last mode-info column, when it is the
    // left half of a sample column, has no 16-wide filter and no inner edge.
    let border = if ss_x == 1 && mi_col + n_cols == mi_cols && n_cols % 2 == 1 {
        1u32 << (n_cols >> 1)
    } else {
        0
    };

    let mut r = 0;
    while r < n_rows {
        let cells = &mi_grid[(mi_row + r) * mi_cols + mi_col..][..n_cols];
        let mut c = 0;
        while c < n_cols {
            let mi = &cells[c];
            let sb_type = mi.sb_type as usize;
            let (w8, h8) = (NUM_8X8_W[sb_type], NUM_8X8_H[sb_type]);
            let at = c;
            c += w8.max(col_step);
            if r & (h8 - 1) != 0 {
                continue; // done from the block's first row
            }
            // The block's cells in this plane, and the rows they span.
            let cc = at >> ss_x;
            let end = (c.min(n_cols) - 1) >> ss_x;
            let cols = (2u32 << end) - (1 << cc);
            let r_end = (r + h8).min(n_rows);
            let level = get_filter_level(lf, mi);
            // Without a residual only the block's own edges are filtered.
            let bare = mi.skip && mi.is_inter;
            let tx_size = plane_tx_size(mi, ss_x, ss_y);
            let v = if bare { 1 << cc } else { cols };
            // Vertical edges by class; and which sample rows of 8 start a
            // transform row, with the class of the horizontal edge there.
            let (v16, v8, v4, int, tx_rows) = match tx_size {
                3 => (v & 0x11 & !border, v & 0x11 & border, 0, 0, 3),
                2 => (v & 0x55 & !border, v & 0x55 & border, 0, 0, 1),
                1 => (0, v, 0, 0, 0),
                _ => {
                    let int = if bare { 0 } else { cols & !border };
                    (0, v & 0x11, v & !0x11, int, 0)
                }
            };
            let mut rr = r & 7;
            loop {
                let row = &mut m.lfl[rr << 3..][..8];
                if cc == end {
                    row[cc] = level;
                } else {
                    row[cc..=end].fill(level);
                }
                if level != 0 {
                    m.v16[rr] |= v16;
                    m.v8[rr] |= v8;
                    m.v4[rr] |= v4;
                    m.m4x4_int[rr] |= int;
                    let line = rr >> ss_y;
                    if (!bare || rr == r) && line & tx_rows == 0 {
                        let last = ss_y == 1 && mi_row + rr == mi_rows - 1;
                        if tx_size >= 2 && !last {
                            m.m16x16[rr] |= cols;
                        } else if tx_size == 0 && line & 3 != 0 {
                            m.m4x4[rr] |= cols;
                        } else {
                            m.m8x8[rr] |= cols;
                        }
                    }
                }
                rr += row_step;
                if rr >= r_end {
                    break;
                }
            }
        }
        r += row_step;
    }
    m
}

/// Apply already-built masks to one plane.
#[allow(clippy::too_many_arguments)]
fn apply_sb_masks(
    buf: &mut [u16],
    stride: usize,
    base_x: usize,
    base_y: usize,
    ss_y: usize,
    lf: &LfInfo,
    m: &SbMasks,
    lfl: &[u8; MI_BLOCK_SIZE * MI_BLOCK_SIZE],
    mi_rows: usize,
    mi_row: usize,
    mi_col: usize,
    bd: i32,
    simd: Option<&Simd>,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(levels) = simd {
        let rows = MI_BLOCK_SIZE.min(mi_rows - mi_row);
        // The row holding the frame's last, odd mode-info row of a vertically
        // subsampled plane has no inner 4x4 edge.
        let last_row_4x4 = ss_y == 1 && rows % 2 == 1 && mi_row + rows == mi_rows;
        let origin = &mut buf[base_y * stride + base_x..];
        // SAFETY: `Simd` exists only where AVX2 was detected. The masks set a
        // bit only for an edge inside the coded frame, whose planes are padded
        // to whole superblocks, and the first column and row are dropped by the
        // two flags, so each filter window is inside `buf`.
        unsafe {
            crate::lf16::superblock(
                origin.as_mut_ptr(),
                stride as isize,
                m,
                lfl,
                levels,
                ss_y,
                rows,
                mi_col == 0,
                mi_row == 0,
                last_row_4x4,
                bd,
            );
        }
        return;
    }
    let _ = simd;
    let row_step = 1 << ss_y;
    let (v16, v8, v4) = (&m.v16, &m.v8, &m.v4);
    let (m16x16, m8x8, m4x4, m4x4_int) = (&m.m16x16, &m.m8x8, &m.m4x4, &m.m4x4_int);
    // Vertical pass. Split out of the build loop above: mask construction reads
    // only `mi_grid`, and vertical filtering of mi-row `r` touches only pixel
    // rows [row_y, row_y+8), so no row can observe another's filtering and the
    // reordering is exact.
    let mut r = 0;
    while r < MI_BLOCK_SIZE && mi_row + r < mi_rows {
        // Disable the frame's leftmost column.
        let border = if mi_col == 0 { !1u32 } else { !0u32 };
        let row_y = base_y + (r >> ss_y) * 8;
        filter_selectively_vert(
            buf,
            stride,
            base_x,
            row_y,
            v16[r] & border,
            v8[r] & border,
            v4[r] & border,
            m4x4_int[r],
            &lf.thr,
            &lfl[r << 3..],
            bd,
        );
        r += row_step;
    }

    // Horizontal pass.
    let mut r = 0;
    while r < MI_BLOCK_SIZE && mi_row + r < mi_rows {
        let skip_border_4x4_r = ss_y == 1 && mi_row + r == mi_rows - 1;
        let m4i = if skip_border_4x4_r { 0 } else { m4x4_int[r] };
        let (mut a16, mut a8, mut a4) = (m16x16[r], m8x8[r], m4x4[r]);
        if mi_row + r == 0 {
            a16 = 0;
            a8 = 0;
            a4 = 0;
        }
        let row_y = base_y + (r >> ss_y) * 8;
        filter_selectively_horiz(
            buf,
            stride,
            base_x,
            row_y,
            a16,
            a8,
            a4,
            m4i,
            &lf.thr,
            &lfl[r << 3..],
            bd,
        );
        r += row_step;
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_selectively_vert(
    buf: &mut [u16],
    stride: usize,
    base_x: usize,
    y: usize,
    m16: u32,
    m8: u32,
    m4: u32,
    m4i: u32,
    thr: &[Thresh],
    lfl: &[u8],
    bd: i32,
) {
    // Jump from one set bit to the next, in ascending column order as before.
    // The shift-through form walked every column up to the highest set bit, and
    // large blocks set one bit in four or eight.
    let mut any = m16 | m8 | m4 | m4i;
    while any != 0 {
        let col = any.trailing_zeros() as usize;
        let bit = 1u32 << col;
        let t = &thr[lfl[col] as usize];
        let x = base_x + col * 8;
        let base = y * stride + x;
        if m16 & bit != 0 {
            filter_edge8(buf, base, 1, stride, 16, t, bd);
        } else if m8 & bit != 0 {
            filter_edge8(buf, base, 1, stride, 8, t, bd);
        } else if m4 & bit != 0 {
            filter_edge8(buf, base, 1, stride, 4, t, bd);
        }
        if m4i & bit != 0 {
            filter_edge8(buf, base + 4, 1, stride, 4, t, bd);
        }
        any &= any - 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_selectively_horiz(
    buf: &mut [u16],
    stride: usize,
    base_x: usize,
    y: usize,
    m16: u32,
    m8: u32,
    m4: u32,
    m4i: u32,
    thr: &[Thresh],
    lfl: &[u8],
    bd: i32,
) {
    let mut any = m16 | m8 | m4 | m4i;
    while any != 0 {
        let col = any.trailing_zeros() as usize;
        let bit = 1u32 << col;
        let t = &thr[lfl[col] as usize];
        let x = base_x + col * 8;
        let base = y * stride + x;
        if m16 & bit != 0 {
            filter_edge8(buf, base, stride, 1, 16, t, bd);
        } else if m8 & bit != 0 {
            filter_edge8(buf, base, stride, 1, 8, t, bd);
            if m4i & bit != 0 {
                filter_edge8(buf, base + 4 * stride, stride, 1, 4, t, bd);
            }
        } else if m4 & bit != 0 {
            filter_edge8(buf, base, stride, 1, 4, t, bd);
            if m4i & bit != 0 {
                filter_edge8(buf, base + 4 * stride, stride, 1, 4, t, bd);
            }
        } else if m4i & bit != 0 {
            filter_edge8(buf, base + 4 * stride, stride, 1, 4, t, bd);
        }
        any &= any - 1;
    }
}

/// Edge filter in portable code: applies the width-4/8/16 deblock to **all 8
/// edge positions at once** in a branchless structure-of-arrays form. Identical
/// integer math to the scalar reference per lane (so bit-exact), but with no
/// data-dependent branches in the 8-wide loops.
///
/// `pos_stride` steps across the edge (the filter direction); `lane_stride`
/// steps between the 8 positions along the edge.
#[allow(clippy::needless_range_loop)]
fn filter_edge8(
    buf: &mut [u16],
    i: usize,
    pos_stride: usize,
    lane_stride: usize,
    width: usize,
    t: &Thresh,
    bd: i32,
) {
    let base = 1i32 << (bd - 1);
    let ft = 1i32 << (bd - 8); // flat threshold
    let (lim, blimit, hev_thr) = (t.lim, t.mblim, t.hev_thr);

    // Gather p0..p7 (toward -pos_stride) and q0..q7 (toward +pos_stride), one
    // i32 lane per edge position. The number of `pe` taps needed depends on the
    // filter width; load all 8 only for width 16.
    let outer = if width >= 16 { 8 } else { 4 };
    let mut p = [[0i32; 8]; 8];
    let mut q = [[0i32; 8]; 8];
    for l in 0..8 {
        let c = i + l * lane_stride;
        for k in 0..outer {
            p[k][l] = buf[c - (k + 1) * pos_stride] as i32;
            q[k][l] = buf[c + k * pos_stride] as i32;
        }
    }

    let ad =
        |a: [i32; 8], b: [i32; 8]| -> [i32; 8] { core::array::from_fn(|l| (a[l] - b[l]).abs()) };
    let le = |d: [i32; 8], t: i32| -> [i32; 8] { core::array::from_fn(|l| -((d[l] <= t) as i32)) };
    let gt = |d: [i32; 8], t: i32| -> [i32; 8] { core::array::from_fn(|l| -((d[l] > t) as i32)) };
    let and = |a: [i32; 8], b: [i32; 8]| -> [i32; 8] { core::array::from_fn(|l| a[l] & b[l]) };
    let andn = |a: [i32; 8], m: [i32; 8]| -> [i32; 8] { core::array::from_fn(|l| a[l] & !m[l]) };
    // select: m ? a : b   (m is 0 or -1 per lane)
    let sel = |m: [i32; 8], a: [i32; 8], b: [i32; 8]| -> [i32; 8] {
        core::array::from_fn(|l| (a[l] & m[l]) | (b[l] & !m[l]))
    };

    // filter_mask (8.8.1): all neighbour deltas within `lim`, and the cross-edge
    // gradient within `blimit`.
    let mut mask = and(le(ad(p[3], p[2]), lim), le(ad(p[2], p[1]), lim));
    mask = and(mask, le(ad(p[1], p[0]), lim));
    mask = and(mask, le(ad(q[1], q[0]), lim));
    mask = and(mask, le(ad(q[2], q[1]), lim));
    mask = and(mask, le(ad(q[3], q[2]), lim));
    let grad: [i32; 8] =
        core::array::from_fn(|l| (p[0][l] - q[0][l]).abs() * 2 + (p[1][l] - q[1][l]).abs() / 2);
    mask = and(mask, le(grad, blimit));

    // flat (flat_mask4) over the inner 4 taps.
    let mut flat = and(le(ad(p[1], p[0]), ft), le(ad(q[1], q[0]), ft));
    flat = and(flat, le(ad(p[2], p[0]), ft));
    flat = and(flat, le(ad(q[2], q[0]), ft));
    flat = and(flat, le(ad(p[3], p[0]), ft));
    flat = and(flat, le(ad(q[3], q[0]), ft));

    // hev (high edge variance).
    let hev: [i32; 8] =
        core::array::from_fn(|l| gt(ad(p[1], p[0]), hev_thr)[l] | gt(ad(q[1], q[0]), hev_thr)[l]);

    // --- filter4 (always computed; selected where !flat) ---
    let scl = |v: [i32; 8]| -> [i32; 8] { core::array::from_fn(|l| v[l].clamp(-base, base - 1)) };
    let ps1: [i32; 8] = core::array::from_fn(|l| p[1][l] - base);
    let ps0: [i32; 8] = core::array::from_fn(|l| p[0][l] - base);
    let qs0: [i32; 8] = core::array::from_fn(|l| q[0][l] - base);
    let qs1: [i32; 8] = core::array::from_fn(|l| q[1][l] - base);
    let f_hev = scl(core::array::from_fn(|l| ps1[l] - qs1[l]));
    let mut filt: [i32; 8] = core::array::from_fn(|l| f_hev[l] & hev[l]); // hev ? f_hev : 0
    filt = scl(core::array::from_fn(|l| filt[l] + 3 * (qs0[l] - ps0[l])));
    let filter1: [i32; 8] =
        core::array::from_fn(|l| scl(core::array::from_fn(|j| filt[j] + 4))[l] >> 3);
    let filter2: [i32; 8] =
        core::array::from_fn(|l| scl(core::array::from_fn(|j| filt[j] + 3))[l] >> 3);
    let f4q0: [i32; 8] =
        core::array::from_fn(|l| scl(core::array::from_fn(|j| qs0[j] - filter1[j]))[l] + base);
    let f4p0: [i32; 8] =
        core::array::from_fn(|l| scl(core::array::from_fn(|j| ps0[j] + filter2[j]))[l] + base);
    let ff: [i32; 8] = core::array::from_fn(|l| ((filter1[l] + 1) >> 1) & !hev[l]); // !hev ? (f1+1)>>1 : 0
    let f4q1: [i32; 8] =
        core::array::from_fn(|l| scl(core::array::from_fn(|j| qs1[j] - ff[j]))[l] + base);
    let f4p1: [i32; 8] =
        core::array::from_fn(|l| scl(core::array::from_fn(|j| ps1[j] + ff[j]))[l] + base);

    let r3 = |x: [i32; 8]| -> [i32; 8] { core::array::from_fn(|l| (x[l] + 4) >> 3) }; // round_pow2(.,3)

    if width < 8 {
        // width 4: filter4 where mask.
        let np0 = sel(mask, f4p0, p[0]);
        let np1 = sel(mask, f4p1, p[1]);
        let nq0 = sel(mask, f4q0, q[0]);
        let nq1 = sel(mask, f4q1, q[1]);
        scatter(
            buf,
            i,
            pos_stride,
            lane_stride,
            &[(0, np0), (1, np1)],
            &[(0, nq0), (1, nq1)],
        );
        return;
    }

    // --- filter8 (7-tap, computed for width>=8; selected where flat) ---
    let (p0, p1, p2, p3) = (p[0], p[1], p[2], p[3]);
    let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
    let f8p2 = r3(core::array::from_fn(|l| {
        p3[l] * 3 + 2 * p2[l] + p1[l] + p0[l] + q0[l]
    }));
    let f8p1 = r3(core::array::from_fn(|l| {
        p3[l] + p3[l] + p2[l] + 2 * p1[l] + p0[l] + q0[l] + q1[l]
    }));
    let f8p0 = r3(core::array::from_fn(|l| {
        p3[l] + p2[l] + p1[l] + 2 * p0[l] + q0[l] + q1[l] + q2[l]
    }));
    let f8q0 = r3(core::array::from_fn(|l| {
        p2[l] + p1[l] + p0[l] + 2 * q0[l] + q1[l] + q2[l] + q3[l]
    }));
    let f8q1 = r3(core::array::from_fn(|l| {
        p1[l] + p0[l] + q0[l] + 2 * q1[l] + q2[l] + q3[l] + q3[l]
    }));
    let f8q2 = r3(core::array::from_fn(|l| {
        p0[l] + q0[l] + q1[l] + 2 * q2[l] + q3[l] + q3[l] + q3[l]
    }));

    if width < 16 {
        let use8 = and(mask, flat);
        let use4 = andn(mask, flat);
        let np2 = sel(use8, f8p2, p2);
        let np1 = sel(use8, f8p1, sel(use4, f4p1, p1));
        let np0 = sel(use8, f8p0, sel(use4, f4p0, p0));
        let nq0 = sel(use8, f8q0, sel(use4, f4q0, q0));
        let nq1 = sel(use8, f8q1, sel(use4, f4q1, q1));
        let nq2 = sel(use8, f8q2, q2);
        scatter(
            buf,
            i,
            pos_stride,
            lane_stride,
            &[(0, np0), (1, np1), (2, np2)],
            &[(0, nq0), (1, nq1), (2, nq2)],
        );
        return;
    }

    // --- flat2 + filter16 (15-tap), width 16 ---
    let (p4, p5, p6, p7) = (p[4], p[5], p[6], p[7]);
    let (q4, q5, q6, q7) = (q[4], q[5], q[6], q[7]);
    let mut flat2 = and(le(ad(p4, p0), ft), le(ad(q4, q0), ft));
    flat2 = and(flat2, le(ad(p5, p0), ft));
    flat2 = and(flat2, le(ad(q5, q0), ft));
    flat2 = and(flat2, le(ad(p6, p0), ft));
    flat2 = and(flat2, le(ad(q6, q0), ft));
    flat2 = and(flat2, le(ad(p7, p0), ft));
    flat2 = and(flat2, le(ad(q7, q0), ft));
    let r4 = |x: [i32; 8]| -> [i32; 8] { core::array::from_fn(|l| (x[l] + 8) >> 4) };
    let s =
        |arr: &[[i32; 8]]| -> [i32; 8] { core::array::from_fn(|l| arr.iter().map(|a| a[l]).sum()) };
    let f16p6 = r4(s(&[mul(p7, 7), mul(p6, 2), p5, p4, p3, p2, p1, p0, q0]));
    let f16p5 = r4(s(&[mul(p7, 6), p6, mul(p5, 2), p4, p3, p2, p1, p0, q0, q1]));
    let f16p4 = r4(s(&[
        mul(p7, 5),
        p6,
        p5,
        mul(p4, 2),
        p3,
        p2,
        p1,
        p0,
        q0,
        q1,
        q2,
    ]));
    let f16p3 = r4(s(&[
        mul(p7, 4),
        p6,
        p5,
        p4,
        mul(p3, 2),
        p2,
        p1,
        p0,
        q0,
        q1,
        q2,
        q3,
    ]));
    let f16p2 = r4(s(&[
        mul(p7, 3),
        p6,
        p5,
        p4,
        p3,
        mul(p2, 2),
        p1,
        p0,
        q0,
        q1,
        q2,
        q3,
        q4,
    ]));
    let f16p1 = r4(s(&[
        mul(p7, 2),
        p6,
        p5,
        p4,
        p3,
        p2,
        mul(p1, 2),
        p0,
        q0,
        q1,
        q2,
        q3,
        q4,
        q5,
    ]));
    let f16p0 = r4(s(&[
        p7,
        p6,
        p5,
        p4,
        p3,
        p2,
        p1,
        mul(p0, 2),
        q0,
        q1,
        q2,
        q3,
        q4,
        q5,
        q6,
    ]));
    let f16q0 = r4(s(&[
        p6,
        p5,
        p4,
        p3,
        p2,
        p1,
        p0,
        mul(q0, 2),
        q1,
        q2,
        q3,
        q4,
        q5,
        q6,
        q7,
    ]));
    let f16q1 = r4(s(&[
        p5,
        p4,
        p3,
        p2,
        p1,
        p0,
        q0,
        mul(q1, 2),
        q2,
        q3,
        q4,
        q5,
        q6,
        mul(q7, 2),
    ]));
    let f16q2 = r4(s(&[
        p4,
        p3,
        p2,
        p1,
        p0,
        q0,
        q1,
        mul(q2, 2),
        q3,
        q4,
        q5,
        q6,
        mul(q7, 3),
    ]));
    let f16q3 = r4(s(&[
        p3,
        p2,
        p1,
        p0,
        q0,
        q1,
        q2,
        mul(q3, 2),
        q4,
        q5,
        q6,
        mul(q7, 4),
    ]));
    let f16q4 = r4(s(&[
        p2,
        p1,
        p0,
        q0,
        q1,
        q2,
        q3,
        mul(q4, 2),
        q5,
        q6,
        mul(q7, 5),
    ]));
    let f16q5 = r4(s(&[p1, p0, q0, q1, q2, q3, q4, mul(q5, 2), q6, mul(q7, 6)]));
    let f16q6 = r4(s(&[p0, q0, q1, q2, q3, q4, q5, mul(q6, 2), mul(q7, 7)]));

    let use16 = and(and(mask, flat), flat2); // mask & flat & flat2
    let notflat2: [i32; 8] = core::array::from_fn(|l| !flat2[l]);
    let use8 = and(and(mask, flat), notflat2); // mask & flat & !flat2
    let use4 = andn(mask, flat); // mask & !flat

    let np6 = sel(use16, f16p6, p6);
    let np5 = sel(use16, f16p5, p5);
    let np4 = sel(use16, f16p4, p4);
    let np3 = sel(use16, f16p3, p3);
    let np2 = sel(use16, f16p2, sel(use8, f8p2, p2));
    let np1 = sel(use16, f16p1, sel(use8, f8p1, sel(use4, f4p1, p1)));
    let np0 = sel(use16, f16p0, sel(use8, f8p0, sel(use4, f4p0, p0)));
    let nq0 = sel(use16, f16q0, sel(use8, f8q0, sel(use4, f4q0, q0)));
    let nq1 = sel(use16, f16q1, sel(use8, f8q1, sel(use4, f4q1, q1)));
    let nq2 = sel(use16, f16q2, sel(use8, f8q2, q2));
    let nq3 = sel(use16, f16q3, q3);
    let nq4 = sel(use16, f16q4, q4);
    let nq5 = sel(use16, f16q5, q5);
    let nq6 = sel(use16, f16q6, q6);
    scatter(
        buf,
        i,
        pos_stride,
        lane_stride,
        &[
            (0, np0),
            (1, np1),
            (2, np2),
            (3, np3),
            (4, np4),
            (5, np5),
            (6, np6),
        ],
        &[
            (0, nq0),
            (1, nq1),
            (2, nq2),
            (3, nq3),
            (4, nq4),
            (5, nq5),
            (6, nq6),
        ],
    );
}

#[inline]
fn mul(a: [i32; 8], k: i32) -> [i32; 8] {
    core::array::from_fn(|l| a[l] * k)
}

/// Scatter modified p/q lanes back: `pk` entries write `buf[i + l*lane_stride - (k+1)*pos_stride]`,
/// `qk` entries write `buf[i + l*lane_stride + k*pos_stride]`.
#[inline]
fn scatter(
    buf: &mut [u16],
    i: usize,
    pos_stride: usize,
    lane_stride: usize,
    pk: &[(usize, [i32; 8])],
    qk: &[(usize, [i32; 8])],
) {
    for l in 0..8 {
        let c = i + l * lane_stride;
        for &(k, v) in pk {
            buf[c - (k + 1) * pos_stride] = v[l] as u16;
        }
        for &(k, v) in qk {
            buf[c + k * pos_stride] = v[l] as u16;
        }
    }
}

/// The vector kernels' per-level thresholds, where those kernels can run.
#[cfg(target_arch = "x86_64")]
type Simd = crate::lf16::Levels;
#[cfg(not(target_arch = "x86_64"))]
type Simd = std::convert::Infallible;

/// Decided, and built, once per frame.
fn simd_levels(lf: &LfInfo) -> Option<Simd> {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2").then(|| Simd::new(&lf.thr))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = lf;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cell-by-cell mask build (libvpx `vp9_filter_block_plane_non420`).
    #[allow(clippy::too_many_arguments)]
    fn build_sb_masks_by_cell(
        ss_x: usize,
        ss_y: usize,
        lf: &LfInfo,
        mi_grid: &[ModeInfo],
        mi_rows: usize,
        mi_cols: usize,
        mi_row: usize,
        mi_col: usize,
    ) -> SbMasks {
        let row_step = 1 << ss_y;
        let col_step = 1 << ss_x;
        // Masks per mi-row (within the SB), indexed [r].
        let mut m16x16 = [0u32; MI_BLOCK_SIZE];
        let mut m8x8 = [0u32; MI_BLOCK_SIZE];
        let mut m4x4 = [0u32; MI_BLOCK_SIZE];
        let mut m4x4_int = [0u32; MI_BLOCK_SIZE];
        let mut lfl = [0u8; MI_BLOCK_SIZE * MI_BLOCK_SIZE];
        // Vertical-edge column masks, kept per mi-row so the whole mask build can
        // complete before any filtering starts — which is what lets the result be
        // shared between the U and V planes.
        let mut v16 = [0u32; MI_BLOCK_SIZE];
        let mut v8 = [0u32; MI_BLOCK_SIZE];
        let mut v4 = [0u32; MI_BLOCK_SIZE];

        // The cells of this superblock row that lie inside the frame.
        let n_cols = MI_BLOCK_SIZE.min(mi_cols - mi_col);
        let mut r = 0;
        while r < MI_BLOCK_SIZE && mi_row + r < mi_rows {
            // One slice (one bounds proof) per superblock row; the per-cell form
            // recomputed the 2-D index and re-checked it for every cell.
            let mi_row_cells = &mi_grid[(mi_row + r) * mi_cols + mi_col..][..n_cols];
            let mut c = 0;
            while c < n_cols {
                let mi = &mi_row_cells[c];
                let sb_type = mi.sb_type as usize;
                let skip_this = mi.skip && mi.is_inter;
                let block_edge_left = if NUM_4X4_W[sb_type] > 1 {
                    (c & (NUM_8X8_W[sb_type] - 1)) == 0
                } else {
                    true
                };
                let skip_this_c = skip_this && !block_edge_left;
                let block_edge_above = if NUM_4X4_H[sb_type] > 1 {
                    (r & (NUM_8X8_H[sb_type] - 1)) == 0
                } else {
                    true
                };
                let skip_this_r = skip_this && !block_edge_above;
                let tx_size = plane_tx_size(mi, ss_x, ss_y);
                let skip_border_4x4_c = ss_x == 1 && mi_col + c == mi_cols - 1;
                let skip_border_4x4_r = ss_y == 1 && mi_row + r == mi_rows - 1;
                let cc = c >> ss_x;

                let level = get_filter_level(lf, mi);
                lfl[(r << 3) + cc] = level;
                if level == 0 {
                    c += col_step;
                    continue;
                }

                if tx_size == 3 {
                    if !skip_this_c && (cc & 3) == 0 {
                        if !skip_border_4x4_c {
                            v16[r] |= 1 << cc
                        } else {
                            v8[r] |= 1 << cc
                        }
                    }
                    if !skip_this_r && ((r >> ss_y) & 3) == 0 {
                        if !skip_border_4x4_r {
                            m16x16[r] |= 1 << cc
                        } else {
                            m8x8[r] |= 1 << cc
                        }
                    }
                } else if tx_size == 2 {
                    if !skip_this_c && (cc & 1) == 0 {
                        if !skip_border_4x4_c {
                            v16[r] |= 1 << cc
                        } else {
                            v8[r] |= 1 << cc
                        }
                    }
                    if !skip_this_r && ((r >> ss_y) & 1) == 0 {
                        if !skip_border_4x4_r {
                            m16x16[r] |= 1 << cc
                        } else {
                            m8x8[r] |= 1 << cc
                        }
                    }
                } else {
                    if !skip_this_c {
                        if tx_size == 1 || (cc & 3) == 0 {
                            v8[r] |= 1 << cc
                        } else {
                            v4[r] |= 1 << cc
                        }
                    }
                    if !skip_this_r {
                        if tx_size == 1 || ((r >> ss_y) & 3) == 0 {
                            m8x8[r] |= 1 << cc
                        } else {
                            m4x4[r] |= 1 << cc
                        }
                    }
                    if !skip_this && tx_size == 0 && !skip_border_4x4_c {
                        m4x4_int[r] |= 1 << cc;
                    }
                }
                c += col_step;
            }
            r += row_step;
        }
        SbMasks {
            v16,
            v8,
            v4,
            m16x16,
            m8x8,
            m4x4,
            m4x4_int,
            lfl,
        }
    }

    /// Both mask builds over random partitionings of frames of every edge
    /// alignment, each block with its own transform size, skip and level.
    #[test]
    fn masks_by_block_match_by_cell() {
        let mut s = 0x0123_4567_89ab_cdefu64;
        let mut rnd = move |n: usize| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as usize % n
        };
        for it in 0..3000usize {
            let (mi_rows, mi_cols) = (1 + rnd(20), 1 + rnd(20));
            let mut grid = vec![ModeInfo::default(); mi_rows * mi_cols];
            // Split 64x64s at random: (row, col, size in 8x8 units).
            let mut todo: Vec<(usize, usize, usize)> = (0..mi_rows)
                .step_by(8)
                .flat_map(|r| (0..mi_cols).step_by(8).map(move |c| (r, c, 8)))
                .collect();
            while let Some((r, c, n)) = todo.pop() {
                if r >= mi_rows || c >= mi_cols {
                    continue;
                }
                let h = n / 2;
                let blocks: Vec<(usize, usize, usize)> = match rnd(5) {
                    // Types as BLOCK_SIZE orders them: N x N/2 below, N/2 x N
                    // two below the square one.
                    0 | 1 if n > 1 => {
                        todo.extend([(r, c, h), (r, c + h, h), (r + h, c, h), (r + h, c + h, h)]);
                        continue;
                    }
                    2 if n > 1 => vec![(r, c, 1), (r + h, c, 1)],
                    3 if n > 1 => vec![(r, c, 2), (r, c + h, 2)],
                    _ if n == 1 => vec![(r, c, rnd(4))],
                    _ => vec![(r, c, 0)],
                };
                let square = 3 + 3 * n.trailing_zeros() as usize;
                for (br, bc, back) in blocks {
                    let sb = square - back;
                    let is_inter = rnd(2) == 0;
                    let mi = ModeInfo {
                        sb_type: sb as u8,
                        tx_size: rnd(MAX_TXSIZE[sb] as usize + 1) as u8,
                        skip: rnd(2) == 0,
                        is_inter,
                        mode: if is_inter { 10 + rnd(4) as u8 } else { 0 },
                        ref_frame: if is_inter {
                            [1 + rnd(3) as i8, -1]
                        } else {
                            [0, -1]
                        },
                        segment_id: rnd(8) as u8,
                        ..Default::default()
                    };
                    for y in br..(br + NUM_8X8_H[sb]).min(mi_rows) {
                        for x in bc..(bc + NUM_8X8_W[sb]).min(mi_cols) {
                            grid[y * mi_cols + x] = mi;
                        }
                    }
                }
            }
            let mut lf = build_lf_info(&hdr(20, 0));
            for l in lf.lvl.iter_mut().flatten().flatten() {
                *l = [0, 5, 33, 63][rnd(4)];
            }
            for (ss_x, ss_y) in [(0, 0), (1, 1), (1, 0), (0, 1)] {
                for r in (0..mi_rows).step_by(8) {
                    for c in (0..mi_cols).step_by(8) {
                        let f = |f: fn(
                            usize,
                            usize,
                            &LfInfo,
                            &[ModeInfo],
                            usize,
                            usize,
                            usize,
                            usize,
                        ) -> SbMasks| {
                            f(ss_x, ss_y, &lf, &grid, mi_rows, mi_cols, r, c)
                        };
                        assert_eq!(
                            f(build_sb_masks),
                            f(build_sb_masks_by_cell),
                            "frame {it} {mi_rows}x{mi_cols} ss {ss_x}{ss_y} at {r},{c}"
                        );
                    }
                }
            }
        }
    }

    /// The branchless 8-wide [`filter_edge8`] must be bit-identical to applying
    /// the scalar [`filter_edge`] at each of the 8 edge positions, for every
    /// width, both orientations, and across flat / textured / step content that
    /// exercises filter4/8/16 selection and the filter-mask rejection path.
    #[test]
    fn filter_edge8_matches_scalar() {
        use super::scalar_ref::filter_edge;
        let mut s: u32 = 0x9e3779b9;
        let mut rng = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let stride = 40usize;
        let bd = 8;
        for &(lim, mblim, hev) in &[(8i32, 28, 1i32), (4, 16, 0), (16, 52, 2), (1, 9, 0)] {
            let t = Thresh {
                lim,
                mblim,
                hev_thr: hev,
            };
            for &width in &[4usize, 8, 16] {
                for kind in 0..3 {
                    let mut buf = vec![0u16; stride * 40];
                    for (idx, v) in buf.iter_mut().enumerate() {
                        *v = match kind {
                            0 => (rng() % 256) as u16,       // textured
                            1 => (110 + (rng() % 5)) as u16, // near-flat
                            _ => {
                                if (idx % stride) >= 20 {
                                    200
                                } else {
                                    40
                                }
                            } // step edge
                        };
                    }
                    let base = 16 * stride + 16;
                    // horizontal edge
                    let (mut a, mut b) = (buf.clone(), buf.clone());
                    for k in 0..8 {
                        filter_edge(&mut a, base + k, stride, width, &t, bd);
                    }
                    filter_edge8(&mut b, base, stride, 1, width, &t, bd);
                    assert_eq!(a, b, "horiz w={width} kind={kind} lim={lim}");
                    // vertical edge
                    let (mut a, mut b) = (buf.clone(), buf.clone());
                    for k in 0..8 {
                        filter_edge(&mut a, base + k * stride, 1, width, &t, bd);
                    }
                    filter_edge8(&mut b, base, 1, stride, width, &t, bd);
                    assert_eq!(a, b, "vert w={width} kind={kind} lim={lim}");
                }
            }
        }
    }

    fn hdr(level: u32, sharpness: u32) -> FrameHeader {
        let mut h = FrameHeader::default();
        h.loop_filter_level = level;
        h.loop_filter_sharpness = sharpness;
        h.lf_delta_enabled = false;
        h
    }

    #[test]
    fn ss_max_tx_table_matches_lookup() {
        for sx in 0..2 {
            for sy in 0..2 {
                for b in 0..13 {
                    assert_eq!(
                        SS_MAX_TX[sx][sy][b] as usize,
                        MAX_TXSIZE[ss_size_lookup(b, sx, sy)] as usize,
                        "bsize {b} ss ({sx},{sy})"
                    );
                }
            }
        }
    }

    #[test]
    fn thresholds_match_libvpx() {
        // sharpness 0: lim == level, mblim == 2*(level+2)+lim, hev == level>>4.
        let lf = build_lf_info(&hdr(20, 0));
        assert_eq!(lf.thr[4].lim, 4);
        assert_eq!(lf.thr[4].mblim, 2 * (4 + 2) + 4);
        assert_eq!(lf.thr[63].mblim, 2 * 65 + 63);
        assert_eq!(lf.thr[63].hev_thr, 3);
        // sharpness clamps the inside limit to (9 - sharpness) and floor 1.
        let lf = build_lf_info(&hdr(40, 5));
        // bil = 40 >> (1+1) = 10, clamped to 9-5 = 4.
        assert_eq!(lf.thr[40].lim, 4);
        // level 0 -> lim floored to 1.
        assert_eq!(lf.thr[0].lim, 1);
    }

    #[test]
    fn level_zero_is_noop() {
        // A zero level disables filtering entirely (handled in loop_filter_frame).
        let lf = build_lf_info(&hdr(0, 0));
        assert_eq!(lf.lvl[0][0][0], 0);
    }
}

/// Deblock a fully-reconstructed frame in place. `planes` are (buf, stride) per
/// plane with their subsampling; `mi_grid` is the row-major mode-info grid.
#[allow(clippy::too_many_arguments)]
pub fn loop_filter_frame(
    planes: &mut [(&mut [u16], usize, usize, usize)], // (buf, stride, ss_x, ss_y)
    mi_grid: &[ModeInfo],
    mi_rows: usize,
    mi_cols: usize,
    h: &FrameHeader,
) {
    if h.loop_filter_level == 0 {
        return;
    }
    // The kernels take 8 samples of an edge at a time. A chroma plane cut to the
    // width of an odd number of mode-info columns ends 4 samples into its last
    // step, which would run on into the next row: filter such a plane in a copy
    // with room for it. (The samples past the edge are written, never read by a
    // filter inside it.)
    let room = |stride: usize, ss_x: usize| {
        let need = mi_cols.div_ceil(1 << ss_x) * 8;
        (stride < need).then_some(need)
    };
    if let Some(k) = planes.iter().position(|p| room(p.1, p.2).is_some()) {
        let stride = planes[k].1;
        let need = room(stride, planes[k].2).unwrap_or(stride);
        let rows = planes[k].0.len() / stride;
        let mut wide = vec![0u16; need * rows];
        for (w, row) in wide.chunks_mut(need).zip(planes[k].0.chunks(stride)) {
            w[..row.len()].copy_from_slice(row);
        }
        let mut all: Vec<(&mut [u16], usize, usize, usize)> = planes
            .iter_mut()
            .map(|(buf, stride, ss_x, ss_y)| (&mut **buf, *stride, *ss_x, *ss_y))
            .collect();
        (all[k].0, all[k].1) = (&mut wide, need);
        loop_filter_frame(&mut all, mi_grid, mi_rows, mi_cols, h);
        for (w, row) in wide.chunks(need).zip(planes[k].0.chunks_mut(stride)) {
            row.copy_from_slice(&w[..row.len()]);
        }
        return;
    }
    let lf = build_lf_info(h);
    let bd = h.bit_depth.max(8) as i32;
    let simd = simd_levels(&lf);
    let mut mi_row = 0;
    while mi_row < mi_rows {
        let mut mi_col = 0;
        while mi_col < mi_cols {
            // Build the masks ONCE per distinct subsampling and reuse them.
            // The mask depends only on (ss_x, ss_y) and the mi grid, so the U
            // and V planes — which always share a subsampling — produce
            // byte-identical masks. This removes one of the three walks over
            // the ModeInfo grid the loop filter made per superblock.
            let mut cached: Option<((usize, usize), SbMasks)> = None;
            for (buf, stride, ss_x, ss_y) in planes.iter_mut() {
                let key = (*ss_x, *ss_y);
                let masks = match &cached {
                    Some((k, m)) if *k == key && !no_mask_share() => m,
                    _ => {
                        let m = build_sb_masks(
                            *ss_x, *ss_y, &lf, mi_grid, mi_rows, mi_cols, mi_row, mi_col,
                        );
                        cached = Some((key, m));
                        &cached.as_ref().unwrap().1
                    }
                };
                let base_x = (mi_col * 8) >> *ss_x;
                let base_y = (mi_row * 8) >> *ss_y;
                apply_sb_masks(
                    buf,
                    *stride,
                    base_x,
                    base_y,
                    *ss_y,
                    &lf,
                    masks,
                    &masks.lfl,
                    mi_rows,
                    mi_row,
                    mi_col,
                    bd,
                    simd.as_ref(),
                );
            }
            mi_col += MI_BLOCK_SIZE;
        }
        mi_row += MI_BLOCK_SIZE;
    }
}

/// The one filter level every block of the frame resolves to, if there is one:
/// a non-zero frame level with no ref/mode deltas and no per-segment level.
fn uniform_level(h: &FrameHeader) -> Option<u8> {
    if h.loop_filter_level == 0 || h.lf_delta_enabled {
        return None;
    }
    if h.seg_enabled && h.seg_feature_enabled.iter().any(|f| f[1]) {
        return None;
    }
    Some(h.loop_filter_level.min(MAX_LOOP_FILTER as u32) as u8)
}

/// One plane's loop-filter masks for a whole frame, reusable across filter
/// LEVELS (see [`build_plane_masks`]).
pub struct PlaneMasks {
    ss_x: usize,
    ss_y: usize,
    sbs: Vec<SbMasks>,
}

/// Build one plane's edge masks for the whole frame.
///
/// The masks depend on the filter level only through "is this block's level
/// zero". When every block resolves to the same non-zero level (no deltas, no
/// per-segment level) that never holds, so the masks are the same at EVERY
/// non-zero level and an encoder searching levels can build them once instead
/// of re-walking the mode-info grid per candidate. Returns `None` when the
/// frame is not in that regime; the caller then uses [`loop_filter_frame`].
pub fn build_plane_masks(
    ss_x: usize,
    ss_y: usize,
    mi_grid: &[ModeInfo],
    mi_rows: usize,
    mi_cols: usize,
    h: &FrameHeader,
) -> Option<PlaneMasks> {
    uniform_level(h)?;
    let lf = build_lf_info(h);
    let mut sbs =
        Vec::with_capacity(mi_rows.div_ceil(MI_BLOCK_SIZE) * mi_cols.div_ceil(MI_BLOCK_SIZE));
    let mut mi_row = 0;
    while mi_row < mi_rows {
        let mut mi_col = 0;
        while mi_col < mi_cols {
            sbs.push(build_sb_masks(
                ss_x, ss_y, &lf, mi_grid, mi_rows, mi_cols, mi_row, mi_col,
            ));
            mi_col += MI_BLOCK_SIZE;
        }
        mi_row += MI_BLOCK_SIZE;
    }
    Some(PlaneMasks { ss_x, ss_y, sbs })
}

/// Deblock one plane in place at `h`'s level using prebuilt masks — the same
/// result as [`loop_filter_frame`] on that plane. Returns `false`, leaving the
/// plane untouched, if `h` is not in the uniform-level regime the masks were
/// built for (then call [`loop_filter_frame`]).
pub fn loop_filter_plane_masked(
    buf: &mut [u16],
    stride: usize,
    masks: &PlaneMasks,
    mi_rows: usize,
    mi_cols: usize,
    h: &FrameHeader,
) -> bool {
    let Some(level) = uniform_level(h) else {
        return false;
    };
    let lf = build_lf_info(h);
    let bd = h.bit_depth.max(8) as i32;
    let simd = simd_levels(&lf);
    // Every mask bit belongs to a block at the uniform level, so the per-8x8
    // level map the masks were built with is this constant wherever it is read.
    let lfl = [level; MI_BLOCK_SIZE * MI_BLOCK_SIZE];
    let mut sb = masks.sbs.iter();
    let mut mi_row = 0;
    while mi_row < mi_rows {
        let mut mi_col = 0;
        while mi_col < mi_cols {
            let Some(m) = sb.next() else {
                return false; // masks built for a different frame geometry
            };
            let base_x = (mi_col * 8) >> masks.ss_x;
            let base_y = (mi_row * 8) >> masks.ss_y;
            apply_sb_masks(
                buf,
                stride,
                base_x,
                base_y,
                masks.ss_y,
                &lf,
                m,
                &lfl,
                mi_rows,
                mi_row,
                mi_col,
                bd,
                simd.as_ref(),
            );
            mi_col += MI_BLOCK_SIZE;
        }
        mi_row += MI_BLOCK_SIZE;
    }
    true
}
