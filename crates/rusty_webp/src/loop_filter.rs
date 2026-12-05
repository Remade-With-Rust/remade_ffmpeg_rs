//! Does loop filtering on webp lossy images
//!
//! The decoder runs the batched kernels further down. The per-pixel filters
//! at the top are the specification written out one crossing at a time: they
//! are kept as the oracles the batched kernels are tested against, and are
//! otherwise unused.
#![cfg_attr(not(test), allow(dead_code))]

#[inline]
fn c(val: i32) -> i32 {
    val.clamp(-128, 127)
}

//unsigned to signed
#[inline]
fn u2s(val: u8) -> i32 {
    i32::from(val) - 128
}

//signed to unsigned
#[inline]
fn s2u(val: i32) -> u8 {
    (c(val) + 128) as u8
}

#[inline]
const fn diff(val1: u8, val2: u8) -> u8 {
    u8::abs_diff(val1, val2)
}

/// Used in both the simple and normal filters described in 15.2 and 15.3
///
/// Adjusts the 2 middle pixels in a vertical loop filter
fn common_adjust_vertical(
    use_outer_taps: bool,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) -> i32 {
    let p1 = u2s(pixels[point - 2 * stride]);
    let p0 = u2s(pixels[point - stride]);
    let q0 = u2s(pixels[point]);
    let q1 = u2s(pixels[point + stride]);

    //value for the outer 2 pixels
    let outer = if use_outer_taps { c(p1 - q1) } else { 0 };

    let a = c(outer + 3 * (q0 - p0));

    let b = (c(a + 3)) >> 3;

    let a = (c(a + 4)) >> 3;

    pixels[point] = s2u(q0 - a);
    pixels[point - stride] = s2u(p0 + b);

    a
}

/// Used in both the simple and normal filters described in 15.2 and 15.3
///
/// Adjusts the 2 middle pixels in a horizontal loop filter
fn common_adjust_horizontal(use_outer_taps: bool, pixels: &mut [u8]) -> i32 {
    let p1 = u2s(pixels[2]);
    let p0 = u2s(pixels[3]);
    let q0 = u2s(pixels[4]);
    let q1 = u2s(pixels[5]);

    //value for the outer 2 pixels
    let outer = if use_outer_taps { c(p1 - q1) } else { 0 };

    let a = c(outer + 3 * (q0 - p0));

    let b = (c(a + 3)) >> 3;

    let a = (c(a + 4)) >> 3;

    pixels[4] = s2u(q0 - a);
    pixels[3] = s2u(p0 + b);

    a
}

#[inline]
fn simple_threshold_vertical(
    filter_limit: i32,
    pixels: &[u8],
    point: usize,
    stride: usize,
) -> bool {
    i32::from(diff(pixels[point - stride], pixels[point])) * 2
        + i32::from(diff(pixels[point - 2 * stride], pixels[point + stride])) / 2
        <= filter_limit
}

#[inline]
fn simple_threshold_horizontal(filter_limit: i32, pixels: &[u8]) -> bool {
    assert!(pixels.len() >= 6); // one bounds check up front eliminates all subsequent checks in this function
    i32::from(diff(pixels[3], pixels[4])) * 2 + i32::from(diff(pixels[2], pixels[5])) / 2
        <= filter_limit
}

fn should_filter_vertical(
    interior_limit: u8,
    edge_limit: u8,
    pixels: &[u8],
    point: usize,
    stride: usize,
) -> bool {
    simple_threshold_vertical(i32::from(edge_limit), pixels, point, stride)
        // this looks like an erroneous way to compute differences between 8 points, but isn't:
        // there are actually only 6 diff comparisons required as per the spec:
        // https://www.rfc-editor.org/rfc/rfc6386#section-20.6
        && diff(pixels[point - 4 * stride], pixels[point - 3 * stride]) <= interior_limit
        && diff(pixels[point - 3 * stride], pixels[point - 2 * stride]) <= interior_limit
        && diff(pixels[point - 2 * stride], pixels[point - stride]) <= interior_limit
        && diff(pixels[point + 3 * stride], pixels[point + 2 * stride]) <= interior_limit
        && diff(pixels[point + 2 * stride], pixels[point + stride]) <= interior_limit
        && diff(pixels[point + stride], pixels[point]) <= interior_limit
}

fn should_filter_horizontal(interior_limit: u8, edge_limit: u8, pixels: &[u8]) -> bool {
    assert!(pixels.len() >= 8); // one bounds check up front eliminates all subsequent checks in this function
    simple_threshold_horizontal(i32::from(edge_limit), pixels)
        // this looks like an erroneous way to compute differences between 8 points, but isn't:
        // there are actually only 6 diff comparisons required as per the spec:
        // https://www.rfc-editor.org/rfc/rfc6386#section-20.6
        && diff(pixels[0], pixels[1]) <= interior_limit
        && diff(pixels[1], pixels[2]) <= interior_limit
        && diff(pixels[2], pixels[3]) <= interior_limit
        && diff(pixels[7], pixels[6]) <= interior_limit
        && diff(pixels[6], pixels[5]) <= interior_limit
        && diff(pixels[5], pixels[4]) <= interior_limit
}

#[inline]
fn high_edge_variance_vertical(threshold: u8, pixels: &[u8], point: usize, stride: usize) -> bool {
    diff(pixels[point - 2 * stride], pixels[point - stride]) > threshold
        || diff(pixels[point + stride], pixels[point]) > threshold
}

#[inline]
fn high_edge_variance_horizontal(threshold: u8, pixels: &[u8]) -> bool {
    diff(pixels[2], pixels[3]) > threshold || diff(pixels[5], pixels[4]) > threshold
}

/// Part of the simple filter described in 15.2 in the specification
///
/// Affects 4 pixels on an edge(2 each side)
pub(crate) fn simple_segment_vertical(
    edge_limit: u8,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) {
    if simple_threshold_vertical(i32::from(edge_limit), pixels, point, stride) {
        common_adjust_vertical(true, pixels, point, stride);
    }
}

/// Part of the simple filter described in 15.2 in the specification
///
/// Affects 4 pixels on an edge(2 each side)
pub(crate) fn simple_segment_horizontal(edge_limit: u8, pixels: &mut [u8]) {
    if simple_threshold_horizontal(i32::from(edge_limit), pixels) {
        common_adjust_horizontal(true, pixels);
    }
}

/// Part of the normal filter described in 15.3 in the specification
///
/// Filters on the 8 pixels on the edges between subblocks inside a macroblock
pub(crate) fn subblock_filter_vertical(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) {
    if should_filter_vertical(interior_limit, edge_limit, pixels, point, stride) {
        let hv = high_edge_variance_vertical(hev_threshold, pixels, point, stride);

        let a = (common_adjust_vertical(hv, pixels, point, stride) + 1) >> 1;

        if !hv {
            pixels[point + stride] = s2u(u2s(pixels[point + stride]) - a);
            pixels[point - 2 * stride] = s2u(u2s(pixels[point - 2 * stride]) + a);
        }
    }
}

/// Part of the normal filter described in 15.3 in the specification
///
/// Filters on the 8 pixels on the edges between subblocks inside a macroblock
pub(crate) fn subblock_filter_horizontal(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
) {
    if should_filter_horizontal(interior_limit, edge_limit, pixels) {
        let hv = high_edge_variance_horizontal(hev_threshold, pixels);

        let a = (common_adjust_horizontal(hv, pixels) + 1) >> 1;

        if !hv {
            pixels[5] = s2u(u2s(pixels[5]) - a);
            pixels[2] = s2u(u2s(pixels[2]) + a);
        }
    }
}

/// Part of the normal filter described in 15.3 in the specification
///
/// Filters on the 8 pixels on the vertical edges between macroblocks\
/// The point passed in must be the first vertical pixel on the bottom macroblock
pub(crate) fn macroblock_filter_vertical(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) {
    if should_filter_vertical(interior_limit, edge_limit, pixels, point, stride) {
        if !high_edge_variance_vertical(hev_threshold, pixels, point, stride) {
            // p0-3 are the pixels on the left macroblock from right to left
            let p2 = u2s(pixels[point - 3 * stride]);
            let p1 = u2s(pixels[point - 2 * stride]);
            let p0 = u2s(pixels[point - stride]);
            // q0-3 are the pixels on the right macroblock from left to right
            let q0 = u2s(pixels[point]);
            let q1 = u2s(pixels[point + stride]);
            let q2 = u2s(pixels[point + 2 * stride]);

            let w = c(c(p1 - q1) + 3 * (q0 - p0));

            let a = c((27 * w + 63) >> 7);

            pixels[point] = s2u(q0 - a);
            pixels[point - stride] = s2u(p0 + a);

            let a = c((18 * w + 63) >> 7);

            pixels[point + stride] = s2u(q1 - a);
            pixels[point - 2 * stride] = s2u(p1 + a);

            let a = c((9 * w + 63) >> 7);

            pixels[point + 2 * stride] = s2u(q2 - a);
            pixels[point - 3 * stride] = s2u(p2 + a);
        } else {
            common_adjust_vertical(true, pixels, point, stride);
        }
    }
}

/// Part of the normal filter described in 15.3 in the specification
///
/// Filters on the 8 pixels on the horizontal edges between macroblocks\
/// The pixels passed in must be a slice containing the 4 pixels on each macroblock
pub(crate) fn macroblock_filter_horizontal(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
) {
    assert!(pixels.len() >= 8);
    if should_filter_horizontal(interior_limit, edge_limit, pixels) {
        if !high_edge_variance_horizontal(hev_threshold, pixels) {
            // p0-3 are the pixels on the left macroblock from right to left
            let p2 = u2s(pixels[1]);
            let p1 = u2s(pixels[2]);
            let p0 = u2s(pixels[3]);
            // q0-3 are the pixels on the right macroblock from left to right
            let q0 = u2s(pixels[4]);
            let q1 = u2s(pixels[5]);
            let q2 = u2s(pixels[6]);

            let w = c(c(p1 - q1) + 3 * (q0 - p0));

            let a = c((27 * w + 63) >> 7);

            pixels[4] = s2u(q0 - a);
            pixels[3] = s2u(p0 + a);

            let a = c((18 * w + 63) >> 7);

            pixels[5] = s2u(q1 - a);
            pixels[2] = s2u(p1 + a);

            let a = c((9 * w + 63) >> 7);

            pixels[6] = s2u(q2 - a);
            pixels[1] = s2u(p2 + a);
        } else {
            common_adjust_horizontal(true, pixels);
        }
    }
}

// ---------------------------------------------------------------------------
// Batched edge filters
//
// The per-pixel functions above filter one crossing at a time behind
// data-dependent branches, which blocks vectorization. These process a whole
// edge (N = 16 luma / 8 chroma lanes) as straight-line select arithmetic on
// i16 lanes — bit-exact with the scalar versions (same integer formulas per
// lane), which the tests below assert on random data.
//
// Overflow: every lane holds a centred pixel in -128..=127. The loads
// subtract 128 from a `u8`, and every value a core computes for a lane is
// `clamp8`ed (or is an input lane passed through). So the largest
// intermediate is `27 * 127 + 63 = 3492` (`a27` in `mb_edge_core`), and
// every sum, difference, product and `abs` below stays far inside `i16`.
// The arithmetic is spelled `wrapping_*` because a build with
// `overflow-checks = true` would otherwise put a panic branch on every lane
// operation, and the branches keep the select loops from vectorizing
// (measured: the loop filter ran 6x slower). It never wraps; the cores
// `debug_assert` the lane range on entry.
// ---------------------------------------------------------------------------

#[inline(always)]
fn clamp8(v: i16) -> i16 {
    v.clamp(-128, 127)
}

/// `|a - b|` of two centred lanes: 0..=255.
#[inline(always)]
fn absdiff(a: i16, b: i16) -> i16 {
    a.wrapping_sub(b).wrapping_abs()
}

/// The filter's edge-difference measure `2 |p0 - q0| + |p1 - q1| / 2`
/// (at most 637).
#[inline(always)]
fn edge_diff(p1: i16, p0: i16, q0: i16, q1: i16) -> i16 {
    absdiff(p0, q0)
        .wrapping_mul(2)
        .wrapping_add(absdiff(p1, q1) / 2)
}

/// The common adjustment's filter value `clamp8(outer + 3 (q0 - p0))`.
#[inline(always)]
fn base_adjust(outer: i16, p0: i16, q0: i16) -> i16 {
    clamp8(outer.wrapping_add(q0.wrapping_sub(p0).wrapping_mul(3)))
}

/// Every lane of `t` is a centred pixel.
fn lanes_centred<const N: usize, const R: usize>(t: &[[i16; N]; R]) -> bool {
    t.iter().flatten().all(|v| (-128..=127).contains(v))
}

/// Normal-filter macroblock-edge core on centred (value − 128) lanes.
/// Taps ordered [p3, p2, p1, p0, q0, q1, q2, q3]; writes p2..q2.
fn mb_edge_core<const N: usize>(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    t: &mut [[i16; N]; 8],
) {
    debug_assert!(lanes_centred(t));
    let il = i16::from(interior_limit);
    let el = i16::from(edge_limit);
    let hev_t = i16::from(hev_threshold);
    let [p3, p2, p1, p0, q0, q1, q2, q3] = t;
    for i in 0..N {
        let (v3, v2, v1, v0) = (p3[i], p2[i], p1[i], p0[i]);
        let (w0, w1, w2, w3) = (q0[i], q1[i], q2[i], q3[i]);

        // Bitwise (not short-circuit) combining: every operand is a pure
        // comparison, and `&`/`|` keep the lane body branch-free so the whole
        // loop vectorizes as selects.
        let fmask = (edge_diff(v1, v0, w0, w1) <= el)
            & (absdiff(v3, v2) <= il)
            & (absdiff(v2, v1) <= il)
            & (absdiff(v1, v0) <= il)
            & (absdiff(w3, w2) <= il)
            & (absdiff(w2, w1) <= il)
            & (absdiff(w1, w0) <= il);
        let hev = (absdiff(v1, v0) > hev_t) | (absdiff(w1, w0) > hev_t);

        // hev lanes: common adjust with outer taps
        let a = base_adjust(clamp8(v1.wrapping_sub(w1)), v0, w0);
        let b_ca = clamp8(a.wrapping_add(3)) >> 3;
        let a_ca = clamp8(a.wrapping_add(4)) >> 3;
        let q0_ca = clamp8(w0.wrapping_sub(a_ca));
        let p0_ca = clamp8(v0.wrapping_add(b_ca));

        // non-hev lanes: full six-tap filter (w equals `a` above)
        let a27 = clamp8(a.wrapping_mul(27).wrapping_add(63) >> 7);
        let a18 = clamp8(a.wrapping_mul(18).wrapping_add(63) >> 7);
        let a9 = clamp8(a.wrapping_mul(9).wrapping_add(63) >> 7);
        let q0_bf = clamp8(w0.wrapping_sub(a27));
        let p0_bf = clamp8(v0.wrapping_add(a27));
        let q1_bf = clamp8(w1.wrapping_sub(a18));
        let p1_bf = clamp8(v1.wrapping_add(a18));
        let q2_bf = clamp8(w2.wrapping_sub(a9));
        let p2_bf = clamp8(v2.wrapping_add(a9));

        let np0 = if hev { p0_ca } else { p0_bf };
        let nq0 = if hev { q0_ca } else { q0_bf };
        let np1 = if hev { v1 } else { p1_bf };
        let nq1 = if hev { w1 } else { q1_bf };
        let np2 = if hev { v2 } else { p2_bf };
        let nq2 = if hev { w2 } else { q2_bf };

        p0[i] = if fmask { np0 } else { v0 };
        q0[i] = if fmask { nq0 } else { w0 };
        p1[i] = if fmask { np1 } else { v1 };
        q1[i] = if fmask { nq1 } else { w1 };
        p2[i] = if fmask { np2 } else { v2 };
        q2[i] = if fmask { nq2 } else { w2 };
    }
}

/// Normal-filter subblock-edge core on centred lanes; writes p1..q1.
fn sb_edge_core<const N: usize>(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    t: &mut [[i16; N]; 8],
) {
    debug_assert!(lanes_centred(t));
    let il = i16::from(interior_limit);
    let el = i16::from(edge_limit);
    let hev_t = i16::from(hev_threshold);
    let [p3, p2, p1, p0, q0, q1, q2, q3] = t;
    for i in 0..N {
        let (v3, v2, v1, v0) = (p3[i], p2[i], p1[i], p0[i]);
        let (w0, w1, w2, w3) = (q0[i], q1[i], q2[i], q3[i]);

        // Bitwise (not short-circuit) combining: every operand is a pure
        // comparison, and `&`/`|` keep the lane body branch-free so the whole
        // loop vectorizes as selects.
        let fmask = (edge_diff(v1, v0, w0, w1) <= el)
            & (absdiff(v3, v2) <= il)
            & (absdiff(v2, v1) <= il)
            & (absdiff(v1, v0) <= il)
            & (absdiff(w3, w2) <= il)
            & (absdiff(w2, w1) <= il)
            & (absdiff(w1, w0) <= il);
        let hev = (absdiff(v1, v0) > hev_t) | (absdiff(w1, w0) > hev_t);

        let outer = if hev { clamp8(v1.wrapping_sub(w1)) } else { 0 };
        let a = base_adjust(outer, v0, w0);
        let b_ca = clamp8(a.wrapping_add(3)) >> 3;
        let a_ca = clamp8(a.wrapping_add(4)) >> 3;
        let nq0 = clamp8(w0.wrapping_sub(a_ca));
        let np0 = clamp8(v0.wrapping_add(b_ca));

        let a3 = a_ca.wrapping_add(1) >> 1;
        let nq1 = if hev { w1 } else { clamp8(w1.wrapping_sub(a3)) };
        let np1 = if hev { v1 } else { clamp8(v1.wrapping_add(a3)) };

        p0[i] = if fmask { np0 } else { v0 };
        q0[i] = if fmask { nq0 } else { w0 };
        p1[i] = if fmask { np1 } else { v1 };
        q1[i] = if fmask { nq1 } else { w1 };
    }
}

/// A pixel as a centred lane: -128..=127.
#[inline(always)]
fn centre(v: u8) -> i16 {
    i16::from(v).wrapping_sub(128)
}

/// A centred lane (always -128..=127 here) back to its pixel.
#[inline(always)]
fn uncentre(v: i16) -> u8 {
    v.wrapping_add(128) as u8
}

/// Load 8 tap rows of N contiguous columns around a horizontal edge
/// (`point` = first q0 pixel), centred to i16.
#[inline(always)]
fn load_rows<const N: usize>(pixels: &[u8], point: usize, stride: usize) -> [[i16; N]; 8] {
    let mut t = [[0i16; N]; 8];
    // One slice per tap row: a single bounds check, then a fixed-width
    // widen-and-centre the compiler vectorizes (the indexed form checked and
    // loaded every pixel on its own).
    let mut rows = pixels[point - 4 * stride..].chunks(stride);
    for row in &mut t {
        let src: &[u8; N] = rows.next().unwrap()[..N].try_into().unwrap();
        for i in 0..N {
            row[i] = centre(src[i]);
        }
    }
    t
}

#[inline(always)]
fn store_rows<const N: usize>(
    pixels: &mut [u8],
    point: usize,
    stride: usize,
    t: &[[i16; N]; 8],
    from: usize,
    to: usize,
) {
    let rows = pixels[point - 4 * stride..].chunks_mut(stride);
    for (row, dst) in t[from..to].iter().zip(rows.skip(from)) {
        let dst: &mut [u8; N] = (&mut dst[..N]).try_into().unwrap();
        for i in 0..N {
            dst[i] = uncentre(row[i]);
        }
    }
}

/// Load 8 contiguous taps for N rows around a vertical edge (`base` = the
/// p3 pixel of the first row), centred to i16 — a small transpose.
#[inline(always)]
fn load_cols<const N: usize>(pixels: &[u8], base: usize, stride: usize) -> [[i16; N]; 8] {
    let mut t = [[0i16; N]; 8];
    // The 8 taps of a row are contiguous: take them as one fixed-size window
    // (one bounds check per row instead of one per tap).
    let mut rows = pixels[base..].chunks(stride);
    for i in 0..N {
        let src: &[u8; 8] = rows.next().unwrap()[..8].try_into().unwrap();
        for (tap, &s) in t.iter_mut().zip(src) {
            tap[i] = centre(s);
        }
    }
    t
}

#[inline(always)]
fn store_cols<const N: usize>(
    pixels: &mut [u8],
    base: usize,
    stride: usize,
    t: &[[i16; N]; 8],
    from: usize,
    to: usize,
) {
    let rows = pixels[base..].chunks_mut(stride);
    for (i, row) in rows.take(N).enumerate() {
        let dst: &mut [u8; 8] = (&mut row[..8]).try_into().unwrap();
        for k in from..to {
            dst[k] = uncentre(t[k][i]);
        }
    }
}

/// Batched [`macroblock_filter_vertical`]: N consecutive columns across a
/// horizontal macroblock edge, `point` = first pixel of the lower block.
pub(crate) fn macroblock_filter_vertical_batch<const N: usize>(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) {
    let mut t = load_rows::<N>(pixels, point, stride);
    mb_edge_core(hev_threshold, interior_limit, edge_limit, &mut t);
    store_rows(pixels, point, stride, &t, 1, 7);
}

/// Batched [`subblock_filter_vertical`]: N consecutive columns across a
/// horizontal subblock edge.
pub(crate) fn subblock_filter_vertical_batch<const N: usize>(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) {
    let mut t = load_rows::<N>(pixels, point, stride);
    sb_edge_core(hev_threshold, interior_limit, edge_limit, &mut t);
    store_rows(pixels, point, stride, &t, 2, 6);
}

/// Batched [`macroblock_filter_horizontal`]: N consecutive rows across a
/// vertical macroblock edge, `base` = the p3 pixel (x0 − 4) of the first row.
pub(crate) fn macroblock_filter_horizontal_batch<const N: usize>(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
    base: usize,
    stride: usize,
) {
    let mut t = load_cols::<N>(pixels, base, stride);
    mb_edge_core(hev_threshold, interior_limit, edge_limit, &mut t);
    store_cols(pixels, base, stride, &t, 1, 7);
}

/// Batched [`subblock_filter_horizontal`]: N consecutive rows across a
/// vertical subblock edge.
pub(crate) fn subblock_filter_horizontal_batch<const N: usize>(
    hev_threshold: u8,
    interior_limit: u8,
    edge_limit: u8,
    pixels: &mut [u8],
    base: usize,
    stride: usize,
) {
    let mut t = load_cols::<N>(pixels, base, stride);
    sb_edge_core(hev_threshold, interior_limit, edge_limit, &mut t);
    store_cols(pixels, base, stride, &t, 2, 6);
}

/// Simple-filter core on centred lanes, taps ordered [p1, p0, q0, q1];
/// writes p0 and q0. The same integer formulas per lane as
/// [`simple_segment_vertical`].
fn simple_edge_core<const N: usize>(edge_limit: u8, t: &mut [[i16; N]; 4]) {
    debug_assert!(lanes_centred(t));
    let el = i16::from(edge_limit);
    let [p1, p0, q0, q1] = t;
    for i in 0..N {
        let (v1, v0, w0, w1) = (p1[i], p0[i], q0[i], q1[i]);
        let fmask = edge_diff(v1, v0, w0, w1) <= el;
        let a = base_adjust(clamp8(v1.wrapping_sub(w1)), v0, w0);
        let b_ca = clamp8(a.wrapping_add(3)) >> 3;
        let a_ca = clamp8(a.wrapping_add(4)) >> 3;
        p0[i] = if fmask {
            clamp8(v0.wrapping_add(b_ca))
        } else {
            v0
        };
        q0[i] = if fmask {
            clamp8(w0.wrapping_sub(a_ca))
        } else {
            w0
        };
    }
}

/// Batched [`simple_segment_vertical`]: N consecutive columns across a
/// horizontal edge, `point` = first pixel below the edge.
pub(crate) fn simple_filter_vertical_batch<const N: usize>(
    edge_limit: u8,
    pixels: &mut [u8],
    point: usize,
    stride: usize,
) {
    let mut t = [[0i16; N]; 4];
    let mut rows = pixels[point - 2 * stride..].chunks(stride);
    for row in &mut t {
        let src: &[u8; N] = rows.next().unwrap()[..N].try_into().unwrap();
        for i in 0..N {
            row[i] = centre(src[i]);
        }
    }
    simple_edge_core(edge_limit, &mut t);
    let rows = pixels[point - stride..].chunks_mut(stride);
    for (row, dst) in t[1..3].iter().zip(rows) {
        let dst: &mut [u8; N] = (&mut dst[..N]).try_into().unwrap();
        for i in 0..N {
            dst[i] = uncentre(row[i]);
        }
    }
}

/// Batched [`simple_segment_horizontal`]: N consecutive rows across a
/// vertical edge, `base` = the p1 pixel (x0 − 2) of the first row.
pub(crate) fn simple_filter_horizontal_batch<const N: usize>(
    edge_limit: u8,
    pixels: &mut [u8],
    base: usize,
    stride: usize,
) {
    let mut t = [[0i16; N]; 4];
    let mut rows = pixels[base..].chunks(stride);
    for i in 0..N {
        let src: &[u8; 4] = rows.next().unwrap()[..4].try_into().unwrap();
        for (tap, &s) in t.iter_mut().zip(src) {
            tap[i] = centre(s);
        }
    }
    simple_edge_core(edge_limit, &mut t);
    let rows = pixels[base..].chunks_mut(stride);
    for (i, row) in rows.take(N).enumerate() {
        let dst: &mut [u8; 4] = (&mut row[..4]).try_into().unwrap();
        dst[1] = uncentre(t[1][i]);
        dst[2] = uncentre(t[2][i]);
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;

    fn lcg(state: &mut u64) -> u8 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u8
    }

    /// Batched filters must be bit-exact with the per-pixel oracles over
    /// random content and every (hev, interior, edge) parameter mix.
    #[test]
    fn batch_matches_scalar() {
        let stride = 40usize;
        let mut seed = 0x00c0ffee_u64;
        let mut params = vec![(0u8, 1u8, 2u8), (5, 15, 15), (2, 63, 40), (10, 30, 80)];
        // the extremes of every limit, and a spread of random mixes
        for &h in &[0u8, 255] {
            for &i in &[0u8, 255] {
                for &e in &[0u8, 254, 255] {
                    params.push((h, i, e));
                }
            }
        }
        for _ in 0..200 {
            params.push((lcg(&mut seed) >> 2, lcg(&mut seed) >> 1, lcg(&mut seed)));
        }
        for (hev_t, il, el) in params {
            let mut base = vec![0u8; stride * 40];
            // Half the cases are noise (mostly unfiltered), half a noisy
            // ramp, where the edge tests pass and every filter arm runs.
            let smooth = lcg(&mut seed) & 1 == 0;
            for (n, v) in base.iter_mut().enumerate() {
                let r = lcg(&mut seed);
                *v = if smooth {
                    (100 + (n % 40) as u8).wrapping_add(r % 12)
                } else {
                    r
                };
            }

            // vertical (across a horizontal edge), 16 columns at point (8, 8)
            let point = 8 * stride + 8;
            let mut a = base.clone();
            for x in 0..16 {
                macroblock_filter_vertical(hev_t, il, el, &mut a, point + x, stride);
            }
            let mut b = base.clone();
            macroblock_filter_vertical_batch::<16>(hev_t, il, el, &mut b, point, stride);
            assert_eq!(a, b, "mb vertical mismatch");

            let mut a = base.clone();
            for x in 0..16 {
                subblock_filter_vertical(hev_t, il, el, &mut a, point + x, stride);
            }
            let mut b = base.clone();
            subblock_filter_vertical_batch::<16>(hev_t, il, el, &mut b, point, stride);
            assert_eq!(a, b, "sb vertical mismatch");

            // horizontal (across a vertical edge), 16 rows at x0 = 8
            let mut a = base.clone();
            for y in 0..16 {
                let o = (8 + y) * stride + 8 - 4;
                macroblock_filter_horizontal(hev_t, il, el, &mut a[o..][..8]);
            }
            let mut b = base.clone();
            macroblock_filter_horizontal_batch::<16>(
                hev_t,
                il,
                el,
                &mut b,
                8 * stride + 8 - 4,
                stride,
            );
            assert_eq!(a, b, "mb horizontal mismatch");

            let mut a = base.clone();
            for y in 0..16 {
                let o = (8 + y) * stride + 8 - 4;
                subblock_filter_horizontal(hev_t, il, el, &mut a[o..][..8]);
            }
            let mut b = base.clone();
            subblock_filter_horizontal_batch::<16>(
                hev_t,
                il,
                el,
                &mut b,
                8 * stride + 8 - 4,
                stride,
            );
            assert_eq!(a, b, "sb horizontal mismatch");

            // simple filter, both directions
            let mut a = base.clone();
            for x in 0..16 {
                simple_segment_vertical(el, &mut a, point + x, stride);
            }
            let mut b = base.clone();
            simple_filter_vertical_batch::<16>(el, &mut b, point, stride);
            assert_eq!(a, b, "simple vertical mismatch");

            let mut a = base.clone();
            for y in 0..16 {
                let o = (8 + y) * stride + 8 - 4;
                simple_segment_horizontal(el, &mut a[o..][..8]);
            }
            let mut b = base.clone();
            simple_filter_horizontal_batch::<16>(el, &mut b, 8 * stride + 8 - 2, stride);
            assert_eq!(a, b, "simple horizontal mismatch");
        }
    }
}

#[cfg(all(test, feature = "_benchmarks"))]
mod benches {
    use super::*;
    use test::{black_box, Bencher};

    #[rustfmt::skip]
    const TEST_DATA: [u8; 8 * 8] = [
        177, 192, 179, 181, 185, 174, 186, 193,
        185, 180, 175, 179, 175, 190, 189, 190,
        185, 181, 177, 190, 190, 174, 176, 188,
        192, 179, 186, 175, 190, 184, 190, 175,
        175, 183, 183, 190, 187, 186, 176, 181,
        183, 177, 182, 185, 183, 179, 178, 181,
        191, 183, 188, 181, 180, 193, 185, 180,
        177, 182, 177, 178, 179, 178, 191, 178,
    ];

    #[bench]
    fn measure_horizontal_macroblock_filter(b: &mut Bencher) {
        let hev_threshold = 5;
        let interior_limit = 15;
        let edge_limit = 15;

        let mut data = TEST_DATA.clone();
        let stride = 8;

        b.iter(|| {
            for y in 0..8 {
                black_box(macroblock_filter_horizontal(
                    hev_threshold,
                    interior_limit,
                    edge_limit,
                    &mut data[y * stride..][..8],
                ));
            }
        });
    }

    #[bench]
    fn measure_vertical_macroblock_filter(b: &mut Bencher) {
        let hev_threshold = 5;
        let interior_limit = 15;
        let edge_limit = 15;

        let mut data = TEST_DATA.clone();
        let stride = 8;

        b.iter(|| {
            for x in 0..8 {
                black_box(macroblock_filter_vertical(
                    hev_threshold,
                    interior_limit,
                    edge_limit,
                    &mut data,
                    4 * stride + x,
                    stride,
                ));
            }
        });
    }

    #[bench]
    fn measure_horizontal_subblock_filter(b: &mut Bencher) {
        let hev_threshold = 5;
        let interior_limit = 15;
        let edge_limit = 15;

        let mut data = TEST_DATA.clone();
        let stride = 8;

        b.iter(|| {
            for y in 0usize..8 {
                black_box(subblock_filter_horizontal(
                    hev_threshold,
                    interior_limit,
                    edge_limit,
                    &mut data[y * stride..][..8],
                ))
            }
        });
    }

    #[bench]
    fn measure_vertical_subblock_filter(b: &mut Bencher) {
        let hev_threshold = 5;
        let interior_limit = 15;
        let edge_limit = 15;

        let mut data = TEST_DATA.clone();
        let stride = 8;

        b.iter(|| {
            for x in 0..8 {
                black_box(subblock_filter_vertical(
                    hev_threshold,
                    interior_limit,
                    edge_limit,
                    &mut data,
                    4 * stride + x,
                    stride,
                ))
            }
        });
    }

    #[bench]
    fn measure_simple_segment_horizontal_filter(b: &mut Bencher) {
        let edge_limit = 15;

        let mut data = TEST_DATA.clone();
        let stride = 8;

        b.iter(|| {
            for y in 0usize..8 {
                black_box(simple_segment_horizontal(
                    edge_limit,
                    &mut data[y * stride..][..8],
                ))
            }
        });
    }

    #[bench]
    fn measure_simple_segment_vertical_filter(b: &mut Bencher) {
        let edge_limit = 15;

        let mut data = TEST_DATA.clone();
        let stride = 8;

        b.iter(|| {
            for x in 0usize..16 {
                black_box(simple_segment_vertical(
                    edge_limit,
                    &mut data,
                    4 * stride + x,
                    stride,
                ))
            }
        });
    }
}
