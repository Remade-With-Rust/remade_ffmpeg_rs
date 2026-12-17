//! VP9 intra prediction (ISO/VP9 §8.5.2 / libvpx `vpx_dsp/intrapred.c` +
//! `vp9_reconintra.c`). Ten prediction modes build a block from the
//! reconstructed `above` row and `left` column; `build_intra_predictors`
//! assembles those edges from the frame buffer with the exact availability
//! rules (127 above / 129 left when absent, above-right extension at frame
//! borders). VP9 applies no intra edge-smoothing filter.
//!
//! The predictors are a direct port of the C reference, cross-checked
//! bit-exact against an independent Python port (see the embedded vectors);
//! the edge assembly is proven end-to-end against FFmpeg in stage H.
//!
//! `above[0]` is the above-left corner (the C `above[-1]`), so the C index
//! `above[k]` maps to `above[k + 1]` here.

#![allow(dead_code)]

#[inline]
fn avg2(a: u16, b: u16) -> u16 {
    ((a as u32 + b as u32 + 1) >> 1) as u16
}
#[inline]
fn avg3(a: u16, b: u16, c: u16) -> u16 {
    ((a as u32 + 2 * b as u32 + c as u32 + 2) >> 2) as u16
}
// Prediction modes.
pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const D45_PRED: u8 = 3;
pub const D135_PRED: u8 = 4;
pub const D117_PRED: u8 = 5;
pub const D153_PRED: u8 = 6;
pub const D207_PRED: u8 = 7;
pub const D63_PRED: u8 = 8;
pub const TM_PRED: u8 = 9;

/// `extend_modes`: which edges each mode requires (NEED_LEFT=2, ABOVE=4,
/// ABOVERIGHT=8), from libvpx.
pub const NEED_LEFT: u8 = 1 << 1;
pub const NEED_ABOVE: u8 = 1 << 2;
pub const NEED_ABOVERIGHT: u8 = 1 << 3;
pub const EXTEND_MODES: [u8; 10] = [
    NEED_ABOVE | NEED_LEFT, // DC
    NEED_ABOVE,             // V
    NEED_LEFT,              // H
    NEED_ABOVERIGHT,        // D45
    NEED_LEFT | NEED_ABOVE, // D135
    NEED_LEFT | NEED_ABOVE, // D117
    NEED_LEFT | NEED_ABOVE, // D153
    NEED_LEFT,              // D207
    NEED_ABOVERIGHT,        // D63
    NEED_LEFT | NEED_ABOVE, // TM
];

/// One output row as a fixed-size array, so each copy into it is inline moves
/// behind a single bounds check.
#[inline(always)]
fn row<const N: usize>(dst: &mut [u16], stride: usize, r: usize) -> &mut [u16; N] {
    (&mut dst[r * stride..][..N]).try_into().unwrap()
}

/// `N` consecutive samples of `src` from `at`.
#[inline(always)]
fn win<const N: usize>(src: &[u16], at: usize) -> &[u16; N] {
    src[at..][..N].try_into().unwrap()
}

fn v_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16]) {
    // Every row is the samples above the block (`above[0]` is the corner).
    let src = *win::<N>(above, 1);
    for r in 0..N {
        *row(dst, stride, r) = src;
    }
}

fn h_pred<const N: usize>(dst: &mut [u16], stride: usize, left: &[u16]) {
    for (r, &v) in win::<N>(left, 0).iter().enumerate() {
        *row(dst, stride, r) = [v; N];
    }
}

fn tm_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16], left: &[u16], max: i32) {
    // Samples are at most 4095, so `left + above - corner` fits `i16`.
    let tl = above[0] as i16;
    let ab = *win::<N>(above, 1);
    let max = max as i16;
    for (r, &l) in win::<N>(left, 0).iter().enumerate() {
        let base = l as i16 - tl;
        for (o, &av) in row::<N>(dst, stride, r).iter_mut().zip(&ab) {
            *o = base.wrapping_add(av as i16).max(0).min(max) as u16;
        }
    }
}

fn dc_pred<const N: usize>(
    dst: &mut [u16],
    stride: usize,
    above: &[u16],
    left: &[u16],
    left_avail: bool,
    up_avail: bool,
    max: i32,
) {
    let sum = |s: &[u16; N]| s.iter().map(|&v| v as u32).sum::<u32>();
    let n = N as u32;
    let dc = match (up_avail, left_avail) {
        (true, true) => (sum(win(above, 1)) + sum(win(left, 0)) + n) / (2 * n),
        (true, false) => (sum(win(above, 1)) + n / 2) / n,
        (false, true) => (sum(win(left, 0)) + n / 2) / n,
        (false, false) => (max as u32 + 1) >> 1,
    } as u16;
    for r in 0..N {
        *row(dst, stride, r) = [dc; N];
    }
}

// The directional predictors. Along the prediction direction every sample
// repeats, so each block is one or two borders of filtered edge samples and a
// row is a window into one of them, moved by a fixed step per row.

/// Longest border: `3 * 32` samples.
type Border = [u16; 96];

fn d45_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16]) {
    let mut e: Border = [0; 96];
    let src = &above[1..][..2 * N];
    // libvpx ships a *distinct* 4×4 predictor (`vpx_d45_predictor_4x4_c`) that
    // uses the full above-right diagonal, whereas the 8×8/16×16/32×32
    // `d45_predictor` plateaus the lower-right triangle at `above[bs-1]`. The
    // encoder mirrors this split, so we must too.
    let (filtered, last) = if N == 4 {
        (6, src[7])
    } else {
        (N - 1, src[N - 1])
    };
    for (o, w) in e[..filtered].iter_mut().zip(src.windows(3)) {
        *o = avg3(w[0], w[1], w[2]);
    }
    e[filtered..2 * N].fill(last);
    for r in 0..N {
        *row(dst, stride, r) = *win::<N>(&e, r);
    }
}

fn d63_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16]) {
    let (mut even, mut odd): (Border, Border) = ([0; 96], [0; 96]);
    let src = &above[1..][..2 * N];
    // Like d45, the 4×4 predictor (`vpx_d63_predictor_4x4_c`) uses the full
    // above-right diagonal; the 8×8+ `d63_predictor` plateaus at `above[bs-1]`,
    // but not in its first two rows.
    let filtered = if N == 4 { N + 1 } else { N };
    for ((e, o), w) in even[..filtered]
        .iter_mut()
        .zip(&mut odd[..filtered])
        .zip(src.windows(3))
    {
        *e = avg2(w[0], w[1]);
        *o = avg3(w[0], w[1], w[2]);
    }
    *row(dst, stride, 0) = *win::<N>(&even, 0);
    *row(dst, stride, 1) = *win::<N>(&odd, 0);
    if N != 4 {
        even[N - 1..2 * N].fill(src[N - 1]);
        odd[N - 1..2 * N].fill(src[N - 1]);
    }
    for h in 1..N / 2 {
        *row(dst, stride, 2 * h) = *win::<N>(&even, h);
        *row(dst, stride, 2 * h + 1) = *win::<N>(&odd, h);
    }
}

fn d207_pred<const N: usize>(dst: &mut [u16], stride: usize, left: &[u16]) {
    let left = win::<N>(left, 0);
    let last = left[N - 1];
    // Both columns of a row side by side, then the bottom sample for ever.
    let mut e: Border = [last; 96];
    for (o, w) in e.chunks_exact_mut(2).zip(left.windows(3)) {
        o[0] = avg2(w[0], w[1]);
        o[1] = avg3(w[0], w[1], w[2]);
    }
    e[2 * (N - 2)] = avg2(left[N - 2], last);
    e[2 * (N - 2) + 1] = avg3(left[N - 2], last, last);
    for r in 0..N {
        *row(dst, stride, r) = *win::<N>(&e, 2 * r);
    }
}

/// The edge as one run: `left` upwards, the corner, then `above`. The corner is
/// at index `N`.
#[inline(always)]
fn around<const N: usize>(above: &[u16], left: &[u16]) -> Border {
    let mut e: Border = [0; 96];
    for (o, &v) in e[..N].iter_mut().zip(win::<N>(left, 0).iter().rev()) {
        *o = v;
    }
    e[N] = above[0];
    *<&mut [u16; N]>::try_from(&mut e[N + 1..][..N]).unwrap() = *win::<N>(above, 1);
    e
}

fn d117_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16], left: &[u16]) {
    let a = around::<N>(above, left);
    let (mut even, mut odd): (Border, Border) = ([0; 96], [0; 96]);
    // Rows 0 and 1, at `N / 2` in their borders.
    let h = N / 2;
    for c in 0..N {
        even[h + c] = avg2(a[N + c], a[N + c + 1]);
        odd[h + c] = avg3(a[N + c - 1], a[N + c], a[N + c + 1]);
    }
    // Each later row pair brings one filtered left sample in at the front.
    for r in 2..N {
        let v = avg3(a[N + 2 - r], a[N + 1 - r], a[N - r]);
        if r % 2 == 0 {
            even[h - r / 2] = v;
        } else {
            odd[h - r / 2] = v;
        }
    }
    for k in 0..h {
        *row(dst, stride, 2 * k) = *win::<N>(&even, h - k);
        *row(dst, stride, 2 * k + 1) = *win::<N>(&odd, h - k);
    }
}

fn d135_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16], left: &[u16]) {
    let a = around::<N>(above, left);
    let mut e: Border = [0; 96];
    for (o, w) in e[..2 * N - 1].iter_mut().zip(a[..2 * N + 1].windows(3)) {
        *o = avg3(w[0], w[1], w[2]);
    }
    for r in 0..N {
        *row(dst, stride, r) = *win::<N>(&e, N - 1 - r);
    }
}

fn d153_pred<const N: usize>(dst: &mut [u16], stride: usize, above: &[u16], left: &[u16]) {
    let a = around::<N>(above, left);
    let mut e: Border = [0; 96];
    // Two samples per row from the left edge, bottom row first, then the
    // filtered above edge behind row 0's pair.
    for (r, o) in e[..2 * N].chunks_exact_mut(2).enumerate() {
        o[0] = avg2(a[r], a[r + 1]);
        o[1] = avg3(a[r], a[r + 1], a[r + 2]);
    }
    for (o, w) in e[2 * N..3 * N - 2].iter_mut().zip(a[N..].windows(3)) {
        *o = avg3(w[0], w[1], w[2]);
    }
    for r in 0..N {
        *row(dst, stride, r) = *win::<N>(&e, 2 * (N - 1 - r));
    }
}

/// Run intra prediction for `mode` into `dst`. `above` holds the above-left
/// corner at index 0 then the above row (length ≥ `1 + 2*bs`); `left` holds the
/// left column (length ≥ `bs`).
#[allow(clippy::too_many_arguments)]
pub fn predict(
    dst: &mut [u16],
    stride: usize,
    mode: u8,
    bs: usize,
    above: &[u16],
    left: &[u16],
    left_avail: bool,
    up_avail: bool,
    max: i32,
) {
    let f = match bs {
        4 => predict_n::<4>,
        8 => predict_n::<8>,
        16 => predict_n::<16>,
        _ => predict_n::<32>,
    };
    f(dst, stride, mode, above, left, left_avail, up_avail, max)
}

#[allow(clippy::too_many_arguments)]
fn predict_n<const N: usize>(
    dst: &mut [u16],
    stride: usize,
    mode: u8,
    above: &[u16],
    left: &[u16],
    left_avail: bool,
    up_avail: bool,
    max: i32,
) {
    match mode {
        DC_PRED => dc_pred::<N>(dst, stride, above, left, left_avail, up_avail, max),
        V_PRED => v_pred::<N>(dst, stride, above),
        H_PRED => h_pred::<N>(dst, stride, left),
        D45_PRED => d45_pred::<N>(dst, stride, above),
        D135_PRED => d135_pred::<N>(dst, stride, above, left),
        D117_PRED => d117_pred::<N>(dst, stride, above, left),
        D153_PRED => d153_pred::<N>(dst, stride, above, left),
        D207_PRED => d207_pred::<N>(dst, stride, left),
        D63_PRED => d63_pred::<N>(dst, stride, above),
        TM_PRED => tm_pred::<N>(dst, stride, above, left, max),
        _ => unreachable!(),
    }
}

/// Copy a run of 4, 8, 16 or 32 samples as fixed-size moves, any other length
/// as a slice.
#[inline(always)]
fn copy_run(dst: &mut [u16], src: &[u16], n: usize) {
    let (dst, src) = (&mut dst[..n], &src[..n]);
    macro_rules! fixed {
        ($n:literal) => {
            *<&mut [u16; $n]>::try_from(dst).unwrap() = *<&[u16; $n]>::try_from(src).unwrap()
        };
    }
    match n {
        4 => fixed!(4),
        8 => fixed!(8),
        16 => fixed!(16),
        32 => fixed!(32),
        _ => dst.copy_from_slice(src),
    }
}

/// Build the `above` (index 0 = above-left, then the above row of length
/// `2*bs`) and `left` (length `bs`) edge buffers from the reconstructed frame,
/// then run the predictor for `mode`. Exact port of libvpx
/// `build_intra_predictors`: 129 for an absent left, 127 for an absent above,
/// and the frame-border extension / above-right replication rules. `x0`,`y0`
/// are the block's pixel position in the plane; `mb_to_*_edge` are the coding
/// block's signed distances to the frame edges (negative ⇒ needs extension).
#[allow(clippy::too_many_arguments)]
pub fn build_intra_edges(
    mode: u8,
    bs: usize,
    up_avail: bool,
    left_avail: bool,
    right_avail: bool,
    frame: &[u16],
    stride: usize,
    frame_w: i32,
    frame_h: i32,
    x0: i32,
    y0: i32,
    mb_to_right_edge: i32,
    mb_to_bottom_edge: i32,
    above: &mut [u16],
    left: &mut [u16],
    max: i32,
) {
    let em = EXTEND_MODES[mode as usize];
    let base = y0 as usize * stride + x0 as usize; // index of `ref`
    let ar = base.wrapping_sub(stride); // `above_ref` = ref - stride
                                        // Absent-edge defaults scale with bit depth: 127/129 at 8-bit become
                                        // `(1<<(bd-1))∓1`. `pbase` is `1<<(bd-1)` = `(max+1)/2`.
    let pbase = ((max + 1) >> 1) as u16;
    let (def_above, def_left) = (pbase - 1, pbase + 1);

    if em & NEED_LEFT != 0 {
        if left_avail {
            if mb_to_bottom_edge < 0 && y0 + bs as i32 > frame_h {
                // Partial / fully-below-frame block: read the in-frame rows, then
                // replicate the bottom-most in-frame left pixel (row frame_h-1).
                // `ext` can be 0 when the block starts at/under the frame edge
                // (4×4 sub-block in the bottom-padding of a non-8-aligned height),
                // so clamp instead of computing `(ext-1)` in `usize`.
                let ext = (frame_h - y0).max(0) as usize;
                let n_in = ext.min(bs);
                for i in 0..n_in {
                    left[i] = frame[base + i * stride - 1];
                }
                if n_in < bs {
                    let rep = frame[(frame_h - 1).max(0) as usize * stride + x0 as usize - 1];
                    for i in n_in..bs {
                        left[i] = rep;
                    }
                }
            } else {
                let col = &frame[base - 1..base + (bs - 1) * stride];
                for (i, l) in left[..bs].iter_mut().enumerate() {
                    // SAFETY: `i < bs`, and `col` was cut to end at the sample
                    // of row `bs - 1`.
                    *l = unsafe { *col.get_unchecked(i * stride) };
                }
            }
        } else {
            left[..bs].fill(def_left);
        }
    }

    if em & (NEED_ABOVE | NEED_ABOVERIGHT) != 0 {
        // The samples to fill, and how many of them come from the frame: only a
        // 4x4 block with its right neighbour decoded reads past its own width.
        let (want, have) = if em & NEED_ABOVERIGHT == 0 {
            (bs, bs)
        } else if bs == 4 && right_avail {
            (2 * bs, 2 * bs)
        } else {
            (2 * bs, bs)
        };
        if up_avail {
            let in_frame = if mb_to_right_edge < 0 {
                (frame_w - x0).min(have as i32)
            } else {
                have as i32
            };
            // (Negative: the block starts past the frame edge, and keeps the
            // zeroes the caller passed.)
            if in_frame >= 0 {
                let n = in_frame as usize;
                copy_run(&mut above[1..], &frame[ar..], n);
                let last = above[n];
                above[1 + n..1 + want].fill(last);
            }
            above[0] = if left_avail { frame[ar - 1] } else { def_left };
        } else {
            above[..1 + want].fill(def_above);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict_ref as reference;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Every mode, size, availability and bit depth against the per-sample
    /// transcription.
    #[test]
    fn predict_matches_reference() {
        let mut rng = Rng(0x1357_9bdf_2468_ace1);
        for it in 0..40_000 {
            let mode = (it % 10) as u8;
            let bs = [4, 8, 16, 32][it / 10 % 4];
            let max = [255, 1023, 4095][it / 40 % 3];
            let mut px = |n: usize| -> Vec<u16> {
                let flat = rng.next(4) == 0;
                (0..n)
                    .map(|_| match flat {
                        true => [0, max][rng.next(2)] as u16,
                        false => rng.next(max + 1) as u16,
                    })
                    .collect()
            };
            let (above, left) = (px(65), px(32));
            let (up, lf) = (it / 120 % 2 == 0, it / 240 % 2 == 0);
            let stride = bs + it % 3;
            let mut got = vec![7u16; stride * bs];
            let mut want = got.clone();
            let max = max as i32;
            predict(&mut got, stride, mode, bs, &above, &left, lf, up, max);
            reference::predict(&mut want, stride, mode, bs, &above, &left, lf, up, max);
            assert_eq!(got, want, "mode {mode} bs {bs} up {up} left {lf}");
        }
    }

    /// The edges, over blocks inside, across and past the frame border.
    #[test]
    fn edges_match_reference() {
        let mut rng = Rng(0xfeed_5eed_0bad_cafe);
        let (stride, rows) = (160, 128);
        let frame: Vec<u16> = (0..stride * rows).map(|_| rng.next(256) as u16).collect();
        for it in 0..200_000 {
            let mode = (it % 10) as u8;
            let bs = [4, 8, 16, 32][it / 10 % 4];
            let (x0, y0) = (4 + 4 * rng.next(22), 4 + 4 * rng.next(22));
            let (fw, fh) = (40 + rng.next(56) as i32, 40 + rng.next(56) as i32);
            let (up, lf, right) = (rng.next(4) > 0, rng.next(4) > 0, rng.next(2) > 0);
            let (to_right, to_bottom) = (rng.next(3) as i32 - 1, rng.next(3) as i32 - 1);
            let run = |f: fn(
                u8,
                usize,
                bool,
                bool,
                bool,
                &[u16],
                usize,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                &mut [u16],
                &mut [u16],
                i32,
            )| {
                let (mut above, mut left) = ([0u16; 65], [0u16; 32]);
                f(
                    mode, bs, up, lf, right, &frame, stride, fw, fh, x0 as i32, y0 as i32,
                    to_right, to_bottom, &mut above, &mut left, 255,
                );
                (above, left)
            };
            assert_eq!(
                run(build_intra_edges),
                run(reference::build_intra_edges),
                "mode {mode} bs {bs} at {x0},{y0} in {fw}x{fh} up {up} left {lf} right {right}"
            );
        }
    }

    // above-left = 100; above row (incl. above-right) = 110..180; left = 90,80,70,60.
    fn edges() -> (Vec<u16>, Vec<u16>) {
        let above = vec![100u16, 110, 120, 130, 140, 150, 160, 170, 180];
        let left = vec![90u16, 80, 70, 60];
        (above, left)
    }

    fn run(mode: u8) -> Vec<u16> {
        let (above, left) = edges();
        let mut dst = vec![0u16; 16];
        predict(&mut dst, 4, mode, 4, &above, &left, true, true, 255);
        dst
    }

    // Expected outputs from the independent Python port of intrapred.c.
    #[test]
    fn predictors_match_reference_vectors() {
        assert_eq!(
            run(DC_PRED),
            [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
        );
        assert_eq!(
            run(V_PRED),
            [110, 120, 130, 140, 110, 120, 130, 140, 110, 120, 130, 140, 110, 120, 130, 140]
        );
        assert_eq!(
            run(H_PRED),
            [90, 90, 90, 90, 80, 80, 80, 80, 70, 70, 70, 70, 60, 60, 60, 60]
        );
        assert_eq!(
            run(D45_PRED),
            [120, 130, 140, 150, 130, 140, 150, 160, 140, 150, 160, 170, 150, 160, 170, 180]
        );
        assert_eq!(
            run(D135_PRED),
            [100, 110, 120, 130, 90, 100, 110, 120, 80, 90, 100, 110, 70, 80, 90, 100]
        );
        assert_eq!(
            run(D117_PRED),
            [105, 115, 125, 135, 100, 110, 120, 130, 90, 105, 115, 125, 80, 100, 110, 120]
        );
        assert_eq!(
            run(D153_PRED),
            [95, 100, 110, 120, 85, 90, 95, 100, 75, 80, 85, 90, 65, 70, 75, 80]
        );
        assert_eq!(
            run(D207_PRED),
            [85, 80, 75, 70, 75, 70, 65, 63, 65, 63, 60, 60, 60, 60, 60, 60]
        );
        assert_eq!(
            run(D63_PRED),
            [115, 125, 135, 145, 120, 130, 140, 150, 125, 135, 145, 155, 130, 140, 150, 160]
        );
        assert_eq!(
            run(TM_PRED),
            [100, 110, 120, 130, 90, 100, 110, 120, 80, 90, 100, 110, 70, 80, 90, 100]
        );
    }

    #[test]
    fn edges_interior_copies_frame() {
        // 16×16 frame with frame[i] = i; block at (4,4), interior, all available.
        let frame: Vec<u16> = (0..256u32).map(|i| i as u16).collect();
        let mut above = [0u16; 1 + 8];
        let mut left = [0u16; 4];
        build_intra_edges(
            V_PRED, 4, true, true, true, &frame, 16, 16, 16, 4, 4, 64, 64, &mut above, &mut left,
            255,
        );
        // above row = the 4 pixels at row 3, cols 4..8; above-left = (3,3).
        assert_eq!(
            &above[1..5],
            &[3 * 16 + 4, 3 * 16 + 5, 3 * 16 + 6, 3 * 16 + 7]
        );
        assert_eq!(above[0], 3 * 16 + 3);
        // H mode reads the left column (4,3),(5,3),(6,3),(7,3).
        build_intra_edges(
            H_PRED, 4, true, true, true, &frame, 16, 16, 16, 4, 4, 64, 64, &mut above, &mut left,
            255,
        );
        assert_eq!(left, [4 * 16 + 3, 5 * 16 + 3, 6 * 16 + 3, 7 * 16 + 3]);
    }

    #[test]
    fn edges_unavailable_defaults() {
        let frame = vec![50u16; 256];
        let mut above = [0u16; 1 + 8];
        let mut left = [0u16; 4];
        // No above → above row 127, above-left 127.
        build_intra_edges(
            V_PRED, 4, false, true, false, &frame, 16, 16, 16, 4, 4, 64, 64, &mut above, &mut left,
            255,
        );
        assert!(above[..5].iter().all(|&v| v == 127));
        // No left → left column 129.
        build_intra_edges(
            H_PRED, 4, true, false, false, &frame, 16, 16, 16, 4, 4, 64, 64, &mut above, &mut left,
            255,
        );
        assert!(left.iter().all(|&v| v == 129));
    }

    #[test]
    fn dc_variants() {
        let (above, left) = edges();
        let mut dst = vec![0u16; 16];
        // top-only: average of above (110+120+130+140+2)/4 = 125.
        predict(&mut dst, 4, DC_PRED, 4, &above, &left, false, true, 255);
        assert!(dst.iter().all(|&v| v == 125));
        // left-only: (90+80+70+60+2)/4 = 75.
        predict(&mut dst, 4, DC_PRED, 4, &above, &left, true, false, 255);
        assert!(dst.iter().all(|&v| v == 75));
        // neither: 128.
        predict(&mut dst, 4, DC_PRED, 4, &above, &left, false, false, 255);
        assert!(dst.iter().all(|&v| v == 128));
    }
}
