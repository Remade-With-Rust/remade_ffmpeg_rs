//! Variance-partition content signal — the cheap, content-*invariant* measurement
//! the content-adaptive dispatcher steers on.
//!
//! The recursive RD partition search (`rd_pick_partition`) evaluates a full mode
//! decision (motion search + transform + quantize) at every node it visits, and the
//! number of nodes it visits scales ~15× with content complexity (akiyo ~132/frame →
//! mobile ~1969/frame). That is the root of the encoder's content-speed variance.
//!
//! This module is the alternative signal libvpx's realtime ladder (`VAR_BASED_PARTITION`,
//! cpu-used ≥ 4) uses instead: an O(pixels) variance tree over the 64×64 superblock,
//! aggregated 8×8 → 16×16 → 32×32 → 64×64. Its cost is *fixed* per pixel regardless of
//! content, so routing an SB through it — instead of the RD search — makes that SB's
//! encode time content-invariant. Whether to route is the dispatcher's job
//! (`decide_tile_var`); this module only produces the signal and the variance-driven
//! partition shape.
//!
//! Variance is computed over the *prediction residual* (source − reference) when a
//! reference plane is supplied (inter frames: the zero-MV co-located last-frame recon),
//! and over the raw source otherwise (key frames). Residual variance is the better
//! dispatch feature — it measures how hard the block is to *code*, not merely how
//! textured it is — so a flat region the reference already predicts well reads as
//! "easy" even if it is busy.
//!
//! Ported from libvpx `vp9_encodeframe.c` (`fill_variance`/`get_variance`/
//! `sum_2_variances`/`set_vt_partitioning`); the variance scale (`256·per-sample-var`)
//! and the split/take logic mirror the reference so the thresholds transfer.

/// Sum and sum-of-squares of a set of samples; the additive primitive of the tree.
#[derive(Clone, Copy, Default)]
pub struct Var {
    sum: i64,
    sum_sq: u64,
}

impl Var {
    #[inline]
    fn add(self, o: Var) -> Var {
        Var {
            sum: self.sum + o.sum,
            sum_sq: self.sum_sq + o.sum_sq,
        }
    }
    /// libvpx `get_variance`: `256 · (SSE − sum²/count) >> log2_count`, i.e. the
    /// per-sample variance scaled by 256. `log2_count` = log2 of the sample count.
    #[inline]
    fn variance(self, log2_count: u32) -> i64 {
        let mean_sq = ((self.sum * self.sum) as u64) >> log2_count;
        let centred = self.sum_sq.saturating_sub(mean_sq);
        (256u64.wrapping_mul(centred) >> log2_count) as i64
    }
}

/// The four levels: index 0 = 8×8 (64 leaves), 1 = 16×16 (16 nodes), 2 = 32×32
/// (4 nodes), 3 = 64×64 (1 node). Each node stores its aggregated `Var`; the grid
/// at level L is `(8 >> L)` on a side.
#[derive(Clone)]
pub struct VarTree {
    /// The `(8>>L)²` nodes of each level `L` in raster order within the SB, level
    /// after level.
    nodes: [Var; 64 + 16 + 4 + 1],
}

/// Where each level starts in [`VarTree`]'s nodes.
const LEVEL_AT: [usize; 4] = [0, 64, 80, 84];

const LOG2_COUNT: [u32; 4] = [6, 8, 10, 12]; // log2(64/256/1024/4096)

impl VarTree {
    #[inline]
    fn grid(level: usize) -> usize {
        8 >> level
    }

    /// Build the tree for the 64×64 superblock whose top-left source pixel is
    /// (`x0`,`y0`). `src`/`s_stride` describe the (edge-clamped) source plane;
    /// `refp`/`r_stride` optionally describe an aligned reference plane — when
    /// `Some`, variance is over the residual (source − reference). Samples past the
    /// frame edge are clamped to the last in-frame pixel (matches how the encoder
    /// pads and codes overhang blocks), so the tree is always full 64×64.
    pub fn build(
        src: &[u16],
        s_stride: usize,
        refp: Option<(&[u16], usize)>,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> VarTree {
        let mut nodes = [Var::default(); 85];
        let inside = x0 + 64 <= w && y0 + 64 <= h;
        for by in 0..8 {
            for bx in 0..8 {
                let (x, y) = (x0 + bx * 8, y0 + by * 8);
                nodes[by * 8 + bx] = if inside {
                    let at = |p| (p, y, x);
                    block_var(at((src, s_stride)), refp.map(at))
                } else {
                    block_var_clamped(src, s_stride, refp, x, y, w, h)
                };
            }
        }

        // Aggregate each level from four children of the level below.
        for l in 1..4 {
            let (g, cg) = (Self::grid(l), Self::grid(l - 1));
            let (below, above) = nodes.split_at_mut(LEVEL_AT[l]);
            let below = &below[LEVEL_AT[l - 1]..];
            for r in 0..g {
                for c in 0..g {
                    let k = r * 2 * cg + c * 2;
                    above[r * g + c] = below[k]
                        .add(below[k + 1])
                        .add(below[k + cg])
                        .add(below[k + cg + 1]);
                }
            }
        }
        VarTree { nodes }
    }

    /// Node `none` variance at `level` (0..3) and node grid position (`r`,`c`).
    #[inline]
    pub fn variance(&self, level: usize, r: usize, c: usize) -> i64 {
        self.nodes[LEVEL_AT[level] + r * Self::grid(level) + c].variance(LOG2_COUNT[level])
    }

    /// The four children `(TL, TR, BL, BR)` of node (`level`,`r`,`c`) — for the
    /// horz/vert split checks. `level` must be ≥ 1.
    #[inline]
    fn children(&self, level: usize, r: usize, c: usize) -> [Var; 4] {
        let cl = level - 1;
        let cg = Self::grid(cl);
        let (r2, c2) = (r * 2, c * 2);
        [
            self.nodes[LEVEL_AT[cl] + r2 * cg + c2],
            self.nodes[LEVEL_AT[cl] + r2 * cg + c2 + 1],
            self.nodes[LEVEL_AT[cl] + (r2 + 1) * cg + c2],
            self.nodes[LEVEL_AT[cl] + (r2 + 1) * cg + c2 + 1],
        ]
    }

    /// `horz[0], horz[1]` (top-row / bottom-row halves) variances of node (level,r,c).
    #[inline]
    pub fn horz_variance(&self, level: usize, r: usize, c: usize) -> (i64, i64) {
        let ch = self.children(level, r, c);
        let lc = LOG2_COUNT[level] - 1; // half the samples
        (ch[0].add(ch[1]).variance(lc), ch[2].add(ch[3]).variance(lc))
    }

    /// `vert[0], vert[1]` (left-col / right-col halves) variances of node (level,r,c).
    #[inline]
    pub fn vert_variance(&self, level: usize, r: usize, c: usize) -> (i64, i64) {
        let ch = self.children(level, r, c);
        let lc = LOG2_COUNT[level] - 1;
        (ch[0].add(ch[2]).variance(lc), ch[1].add(ch[3]).variance(lc))
    }
}

/// A plane and its stride.
type Samples<'a> = (&'a [u16], usize);

/// [`Var`] of the 8x8 block at (`x`, `y`), samples past the `w x h` frame
/// repeating its last row and column.
fn block_var_clamped(
    src: &[u16],
    s_stride: usize,
    refp: Option<Samples>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Var {
    let mut var = Var::default();
    for sy in (y..y + 8).map(|v| v.min(h - 1)) {
        for sx in (x..x + 8).map(|v| v.min(w - 1)) {
            let s = src[sy * s_stride + sx] as i64;
            let v = s - refp.map_or(0, |(rp, rs)| rp[sy * rs + sx] as i64);
            var.sum += v;
            var.sum_sq += (v * v) as u64;
        }
    }
    var
}

/// [`Var`] of an 8x8 block wholly inside the frame: `(plane, y, x)` of the
/// source, and of the reference if there is one.
#[inline]
fn block_var(src: (Samples, usize, usize), refp: Option<(Samples, usize, usize)>) -> Var {
    let line = |((p, stride), y, x): (Samples, usize, usize), r: usize| -> [i16; 8] {
        let row: &[u16; 8] = p[(y + r) * stride + x..][..8].try_into().unwrap();
        // Samples are at most 4095.
        row.map(|v| v as i16)
    };
    let (mut sum, mut sum_sq) = ([0i32; 4], [0i32; 4]);
    for r in 0..8 {
        let s = line(src, r);
        let d = refp.map_or([0; 8], |q| line(q, r));
        add_row(&s, &d, &mut sum, &mut sum_sq);
    }
    Var {
        sum: sum.iter().map(|&v| v as i64).sum(),
        sum_sq: sum_sq.iter().map(|&v| v as u64).sum(),
    }
}

/// Add the differences of 8 samples, and their squares, into four lanes each:
/// at most `16 * 4095^2` to a lane over a block, inside `i32`.
#[inline(always)]
fn add_row(s: &[i16; 8], d: &[i16; 8], sum: &mut [i32; 4], sum_sq: &mut [i32; 4]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of x86_64, and every load and store is 16 bytes of an
    // array of 16.
    unsafe {
        use std::arch::x86_64::*;
        let load = |p: *const i16| _mm_loadu_si128(p as *const __m128i);
        let add = |acc: &mut [i32; 4], v: __m128i| {
            let p = acc.as_mut_ptr() as *mut __m128i;
            _mm_storeu_si128(p, _mm_add_epi32(_mm_loadu_si128(p), v));
        };
        let v = _mm_sub_epi16(load(s.as_ptr()), load(d.as_ptr()));
        add(sum, _mm_madd_epi16(v, _mm_set1_epi16(1)));
        add(sum_sq, _mm_madd_epi16(v, v));
    }
    #[cfg(not(target_arch = "x86_64"))]
    for k in 0..8 {
        let v = (s[k] - d[k]) as i32;
        sum[k / 2] += v;
        sum_sq[k / 2] += v * v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Brute-force per-sample variance over an arbitrary region (the oracle).
    fn brute(src: &[u16], stride: usize, x0: usize, y0: usize, sz: usize) -> i64 {
        let (mut sum, mut sum_sq, n) = (0i64, 0u64, (sz * sz) as u64);
        for y in 0..sz {
            for x in 0..sz {
                let v = src[(y0 + y) * stride + x0 + x] as i64;
                sum += v;
                sum_sq += (v * v) as u64;
            }
        }
        let log2 = n.trailing_zeros();
        let mean_sq = ((sum * sum) as u64) >> log2;
        (256u64.wrapping_mul(sum_sq.saturating_sub(mean_sq)) >> log2) as i64
    }

    #[test]
    fn variance_matches_bruteforce_all_levels() {
        // A deterministic textured 64×64 source (no edge clamping needed).
        let (w, h) = (64usize, 64usize);
        let mut src = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                // A gradient + a higher-frequency ripple so variances differ per region.
                src[y * w + x] =
                    ((x * 3 + y * 5) as u16 & 0xff) ^ (((x / 4 + y / 4) as u16 * 17) & 0x3f);
            }
        }
        let vt = VarTree::build(&src, w, None, 0, 0, w, h);

        // Level 3 (whole 64×64), level 2 (32×32), level 1 (16×16), level 0 (8×8).
        for (level, sz) in [(3usize, 64usize), (2, 32), (1, 16), (0, 8)] {
            let g = 8 >> level;
            for r in 0..g {
                for c in 0..g {
                    let got = vt.variance(level, r, c);
                    let want = brute(&src, w, c * sz, r * sz, sz);
                    assert_eq!(
                        got, want,
                        "variance mismatch level={} r={} c={}",
                        level, r, c
                    );
                }
            }
        }
    }

    #[test]
    fn residual_variance_is_zero_when_ref_equals_src() {
        let (w, h) = (64usize, 64usize);
        let mut src = vec![0u16; w * h];
        for (i, p) in src.iter_mut().enumerate() {
            *p = (i as u16 * 7) & 0xff;
        }
        let refp = src.clone();
        let vt = VarTree::build(&src, w, Some((&refp, w)), 0, 0, w, h);
        // Perfect prediction ⇒ residual is all-zero ⇒ variance 0 everywhere.
        for level in 0..4 {
            let g = 8 >> level;
            for r in 0..g {
                for c in 0..g {
                    assert_eq!(vt.variance(level, r, c), 0);
                }
            }
        }
    }

    #[test]
    fn edge_clamp_fills_full_sb() {
        // A 20×12 frame — the SB (64×64) mostly overhangs; build must not panic and
        // clamped samples equal the last in-frame pixel.
        let (w, h) = (20usize, 12usize);
        let mut src = vec![0u16; w * h];
        for (i, p) in src.iter_mut().enumerate() {
            *p = (i as u16) & 0xff;
        }
        let vt = VarTree::build(&src, w, None, 0, 0, w, h);
        // A leaf fully inside the clamped (constant) region has zero variance.
        let v = vt.variance(0, 7, 7); // bottom-right 8×8, entirely past the frame
        assert_eq!(v, 0);
    }

    /// Blocks inside the frame take the vector path: same sums as the clamped
    /// one, at the extremes of 12-bit content too.
    #[test]
    fn inside_blocks_match_clamped() {
        let mut s = 0x1111_2222_3333_4445u64;
        let mut rnd = move |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 9) % n
        };
        for it in 0..500 {
            let mut px = || -> Vec<u16> {
                let top = [256, 4096][it % 2];
                (0..24 * 20)
                    .map(|_| match it % 5 {
                        0 => ((top - 1) * rnd(2)) as u16,
                        _ => rnd(top) as u16,
                    })
                    .collect()
            };
            let (src, refp) = (px(), px());
            let (src, refp) = ((&src[..], 24), (&refp[..], 24));
            for r in [None, Some(refp)] {
                let (x, y) = (it % 13, it % 11);
                let a = block_var((src, y, x), r.map(|r| (r, y, x)));
                let b = block_var_clamped(src.0, src.1, r, x, y, 24, 20);
                assert_eq!((a.sum, a.sum_sq), (b.sum, b.sum_sq));
            }
        }
    }
}
