//! Floor decode (packet side) and curve synthesis, multiplied straight into the
//! channel's spectrum.
//!
//! Floor 1 follows lewton 0.10.2's `floor_one_decode` /
//! `floor_one_curve_compute_amplitude` / `floor_one_curve_synthesis` exactly —
//! including its integer semantics on out-of-range post values (wrapping `u32`
//! / `i32` arithmetic, clamping only after all posts are predicted), so a
//! hostile packet never panics and a valid one is bit-exact — but with the
//! neighbour search precomputed at setup and the rendered line multiplied into
//! the spectrum in place (no floor vector).
//!
//! Floor 0 (LSP) follows lewton's `floor_zero_decode` / `floor_zero_compute_curve`.

use super::bits::BitReader;
use super::header::{Codebook, Floor0, Floor1};
use crate::curve::{self, MAX_POINTS};

/// Outcome of a channel's floor decode.
pub(crate) enum FloorDecode {
    /// Nonzero flag clear, or end of packet inside the floor: channel is silent.
    Unused,
    Used,
    /// Spec "undecodable packet" (floor 0 book number out of range, or a book
    /// without a VQ lookup).
    BadPacket,
}

/// Decode floor-1 post values into `y` (length >= `posts.len()`).
pub(crate) fn floor1_decode(
    fl: &Floor1,
    books: &[Codebook],
    br: &mut BitReader,
    y: &mut [u32],
) -> FloorDecode {
    if !br.read_bool() || br.eop() {
        return FloorDecode::Unused;
    }
    y[0] = br.read(fl.ybits);
    y[1] = br.read(fl.ybits);
    if br.eop() {
        return FloorDecode::Unused;
    }
    let mut k = 2;
    for &c in &fl.partition_class {
        let c = c as usize;
        let cdim = fl.class_dims[c];
        let cbits = u32::from(fl.class_subclasses[c]);
        let csub = (1u32 << cbits) - 1;
        let mut cval = 0u32;
        if cbits > 0 {
            let book = &books[fl.class_masterbook[c] as usize];
            if !book.usable() {
                return FloorDecode::Unused;
            }
            cval = book.decode(br);
            if br.eop() {
                return FloorDecode::Unused;
            }
        }
        for _ in 0..cdim {
            let b = fl.subclass_books[c][(cval & csub) as usize];
            cval >>= cbits;
            y[k] = if b >= 0 {
                let book = &books[b as usize];
                if !book.usable() {
                    return FloorDecode::Unused;
                }
                let v = book.decode(br);
                if br.eop() {
                    return FloorDecode::Unused;
                }
                v
            } else {
                0
            };
            k += 1;
        }
    }
    FloorDecode::Used
}

/// Where a floor's posts lie, with everything about their prediction that does
/// not depend on the packet.
pub(crate) struct Posts {
    /// Posts `2..`, in stream order.
    predicted: Vec<Post>,
    /// `(x, post)` in ascending `x`: post 0 (at 0) first, post 1 (at the end of
    /// the range, above every other) last.
    order: Vec<(u32, u8)>,
}

struct Post {
    /// The nearest earlier posts below and above (§7.2.4).
    low: u8,
    high: u8,
    /// Distance to `low`, and between the two.
    dx: u32,
    adx: u32,
    /// `dx / adx` as a fraction of `2^SHIFT`, rounded up.
    slope: u64,
    /// Bits of this post and of its two neighbours, see [`Posts::bit`].
    marks: u64,
}

/// `(ady · slope) >> SHIFT == ady · dx / adx` for `ady < 256`, `dx < adx <=
/// 2^15`: the excess is below `ady · dx / 2^SHIFT < 2^-17`, the distance from a
/// quotient to the next integer at least `1 / adx >= 2^-15`.
const SHIFT: u32 = 40;

impl Posts {
    /// `x_list`: 2..=65 positions, the first 0 and the second above all others.
    /// `None` when two are equal.
    pub(crate) fn new(x_list: &[u32]) -> Option<Posts> {
        let mut order: Vec<(u32, u8)> = x_list.iter().copied().zip(0..).collect();
        order.sort_unstable();
        if order.windows(2).any(|w| w[0].0 == w[1].0) {
            return None;
        }
        let predicted = (2..x_list.len())
            .map(|i| {
                let x = x_list[i];
                let earlier = || (0..i).map(|k| (x_list[k], k));
                let (below, low) = earlier().filter(|e| e.0 < x).max()?;
                let (above, high) = earlier().filter(|e| e.0 > x).min()?;
                let (dx, adx) = (x - below, above - below);
                Some(Post {
                    low: low as u8,
                    high: high as u8,
                    dx,
                    adx,
                    slope: (u64::from(dx) * (1 << SHIFT)).div_ceil(adx.into()),
                    marks: Self::bit(&order, i) | Self::bit(&order, low) | Self::bit(&order, high),
                })
            })
            .collect::<Option<_>>()?;
        Some(Posts { predicted, order })
    }

    /// A post's bit in a set: its place among the inner posts in ascending `x`.
    /// The two outermost are in every curve and have none.
    fn bit(order: &[(u32, u8)], post: usize) -> u64 {
        let rank = order.iter().position(|&(_, i)| usize::from(i) == post);
        match rank {
            Some(r) if r > 0 && r + 1 < order.len() => 1 << (r - 1),
            _ => 0,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.order.len()
    }
}

/// lewton's `render_point` between `y0` and `y1`, with its release-mode wrapping
/// semantics on values no valid packet has.
#[inline(always)]
fn predict(post: &Post, y0: u32, y1: u32) -> i32 {
    let dy = (y1 as i32).wrapping_sub(y0 as i32);
    let ady = dy.wrapping_abs() as u32;
    let off = if ady < 256 {
        ((u64::from(ady) * post.slope) >> SHIFT) as u32
    } else {
        ady.wrapping_mul(post.dx) / post.adx
    };
    let y = if dy < 0 {
        y0.wrapping_sub(off)
    } else {
        y0.wrapping_add(off)
    };
    y as i32
}

/// Floor-1 curve synthesis multiplied into `spec` (up to `n/2` lines); `curve` is
/// scratch of at least `spec.len() + PAD`.
pub(crate) fn floor1_apply(fl: &Floor1, y: &[u32], curve: &mut [f32], spec: &mut [f32]) {
    let range = fl.range;
    // 128 places, so that a masked index needs no bounds check.
    let mut fy = [0u32; 128];
    let at = |i: u8| usize::from(i & 127);
    (fy[0], fy[1]) = (y[0], y[1]);
    let mut used = 0u64;
    for ((post, &val), i) in fl.posts.predicted.iter().zip(&y[2..]).zip(2u8..) {
        let predicted = predict(post, fy[at(post.low)], fy[at(post.high)]);
        let val = val as i32;
        if val <= 0 {
            fy[at(i)] = predicted as u32;
            continue;
        }
        used |= post.marks;
        let highroom = range.wrapping_sub(predicted);
        let lowroom = predicted;
        let room = highroom.min(lowroom).wrapping_mul(2);
        fy[at(i)] = if val >= room {
            if highroom > lowroom {
                predicted.wrapping_add(val).wrapping_sub(lowroom)
            } else {
                predicted
                    .wrapping_sub(val)
                    .wrapping_add(highroom)
                    .wrapping_sub(1)
            }
        } else {
            let t = if val % 2 == 1 { -val - 1 } else { val };
            predicted.wrapping_add(t >> 1)
        } as u32;
    }
    let order = &fl.posts.order[..];
    let point = |rank: usize| {
        let (x, i) = order[rank];
        (
            x,
            fy[at(i)].min(range as u32 - 1) as i32 * fl.multiplier as i32,
        )
    };
    let mut points = [(0u32, 0i32); MAX_POINTS];
    points[0] = point(0);
    let mut n = 1;
    while used != 0 {
        points[n] = point(used.trailing_zeros() as usize + 1);
        used &= used - 1;
        n += 1;
    }
    points[n] = point(order.len() - 1);
    curve::render(&points[..=n], spec.len(), curve);
    curve::scale(spec, curve);
}

/// Decode floor-0 LSP coefficients (stored as `cos(coefficient)`, like
/// lewton) into `coeffs`; returns the amplitude, or the special case.
pub(crate) fn floor0_decode(
    fl: &Floor0,
    books: &[Codebook],
    br: &mut BitReader,
    coeffs: &mut Vec<f32>,
) -> Result<u64, FloorDecode> {
    let amplitude = br.read_u64(fl.amp_bits);
    if br.eop() || amplitude == 0 {
        return Err(FloorDecode::Unused);
    }
    let booknum = br.read(fl.book_bits) as usize;
    if br.eop() {
        return Err(FloorDecode::Unused);
    }
    let Some(&bi) = fl.books.get(booknum) else {
        return Err(FloorDecode::BadPacket);
    };
    let book = &books[bi as usize];
    if !book.usable() {
        return Err(FloorDecode::BadPacket);
    }
    let order = fl.order as usize;
    coeffs.clear();
    let mut last = 0.0f32;
    loop {
        let e = book.decode(br);
        // lewton's order: end of packet inside the codeword first (floor
        // unused), only then "book has no VQ lookup" (undecodable packet).
        if br.eop() {
            return Err(FloorDecode::Unused);
        }
        if !book.has_vq {
            return Err(FloorDecode::BadPacket);
        }
        let mut last_new = last;
        for &v in book.row(e) {
            coeffs.push((last + v).cos());
            last_new = v;
            if coeffs.len() == order {
                return Ok(amplitude);
            }
        }
        last += last_new;
        if coeffs.len() >= order {
            return Ok(amplitude);
        }
    }
}

/// Floor-0 curve synthesis (lewton's `floor_zero_compute_curve`) multiplied
/// into `spec`; `cos_omega` has `spec.len()` entries.
pub(crate) fn floor0_apply(
    fl: &Floor0,
    coeffs: &[f32],
    amplitude: u64,
    cos_omega: &[f32],
    spec: &mut [f32],
) {
    let order = fl.order as usize;
    let denom = ((1u64 << fl.amp_bits) - 1) as f32;
    let lfv_common = amplitude as f32 * fl.amp_offset as f32 / denom;
    let n = spec.len().min(cos_omega.len());
    let mut i = 0;
    while i < n {
        let cw = cos_omega[i];
        let (mut p, mut q) = if order & 1 == 1 {
            (1.0 - cw * cw, 0.25)
        } else {
            ((1.0 - cw) / 2.0, (1.0 + cw) / 2.0)
        };
        let mut j = 1;
        while j < order {
            let pm = coeffs[j] - cw;
            p *= 4.0 * pm * pm;
            j += 2;
        }
        let mut j = 0;
        while j < order {
            let qm = coeffs[j] - cw;
            q *= 4.0 * qm * qm;
            j += 2;
        }
        let lfv = (0.115_129_25 * (lfv_common / (p + q).sqrt() - fl.amp_offset as f32)).exp();
        // Runs of equal cos(omega) share the value. Always advance at least one
        // bin: a degenerate header (rate or bark map size 0) yields NaN here.
        spec[i] *= lfv;
        i += 1;
        while i < n && cos_omega[i] == cw {
            spec[i] *= lfv;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::floor::FLOOR1_INV_DB;

    /// lewton 0.10.2 `floor_one_curve_compute_amplitude` + `floor_one_curve_synthesis`,
    /// transcribed (O(n^2) neighbour search, full floor vector) as the oracle.
    fn lewton_floor1(fl: &Floor1, x: &[u32], y: &[u32], n: usize) -> Vec<f32> {
        let low = |i: usize| -> (usize, u32) {
            let mut best: Option<(usize, u32)> = None;
            for (k, &v) in x[..i].iter().enumerate() {
                if v < x[i] && best.is_none_or(|b| v > b.1) {
                    best = Some((k, v));
                }
            }
            best.unwrap()
        };
        let high = |i: usize| -> (usize, u32) {
            let mut best: Option<(usize, u32)> = None;
            for (k, &v) in x[..i].iter().enumerate() {
                if v > x[i] && best.is_none_or(|b| v < b.1) {
                    best = Some((k, v));
                }
            }
            best.unwrap()
        };
        let range = fl.range;
        let mut step2 = vec![true, true];
        let mut fy = vec![y[0], y[1]];
        for i in 2..x.len() {
            let (lo, lx) = low(i);
            let (hi, hx) = high(i);
            let predicted = render_point(lx, fy[lo], hx, fy[hi], x[i]) as i32;
            let val = y[i] as i32;
            let highroom = range - predicted;
            let lowroom = predicted;
            let room = highroom.min(lowroom) * 2;
            if val > 0 {
                step2[lo] = true;
                step2[hi] = true;
                step2.push(true);
                fy.push(if val >= room {
                    if highroom > lowroom {
                        predicted + val - lowroom
                    } else {
                        predicted - val + highroom - 1
                    }
                } else {
                    predicted + (if val % 2 == 1 { -val - 1 } else { val } >> 1)
                } as u32);
            } else {
                fy.push(predicted as u32);
                step2.push(false);
            }
        }
        for v in &mut fy {
            *v = (*v).min(range as u32 - 1);
        }
        let mut sorted: Vec<(usize, u32)> = x.iter().copied().enumerate().collect();
        sorted.sort_by_key(|a| a.1);
        let mut floor: Vec<u32> = Vec::new();
        let render_line = |x0: u32, y0: u32, x1: u32, y1: u32, v: &mut Vec<u32>| {
            let dy = y1 as i32 - y0 as i32;
            let adx = x1 as i32 - x0 as i32;
            let base = dy / adx;
            let mut y = y0 as i32;
            let mut err = 0;
            let sy = base + if dy < 0 { -1 } else { 1 };
            let ady = dy.abs() - base.abs() * adx;
            v.push(y as u32);
            for _ in (x0 + 1)..x1 {
                err += ady;
                if err >= adx {
                    err -= adx;
                    y += sy;
                } else {
                    y += base;
                }
                v.push(y as u32);
            }
        };
        let (mut hx, mut lx, mut hy) = (0u32, 0u32, 0u32);
        let mut ly = fy[sorted[0].0] * fl.multiplier;
        for &(idx, xv) in &sorted[1..] {
            if step2[idx] {
                hy = fy[idx] * fl.multiplier;
                hx = xv;
                render_line(lx, ly, hx, hy, &mut floor);
                lx = hx;
                ly = hy;
            }
        }
        if hx < n as u32 {
            render_line(hx, hy, n as u32, hy, &mut floor);
        } else if hx > n as u32 {
            floor.truncate(n);
        }
        floor
            .into_iter()
            .map(|i| FLOOR1_INV_DB[i as usize])
            .collect()
    }

    /// lewton's `render_point`.
    fn render_point(x0: u32, y0: u32, x1: u32, y1: u32, x: u32) -> u32 {
        let dy = y1 as i32 - y0 as i32;
        let off = dy.unsigned_abs() * (x - x0) / (x1 - x0);
        if dy < 0 {
            y0 - off
        } else {
            y0 + off
        }
    }

    /// The reciprocal against the division it stands for: every distance the
    /// header can code, over every height a valid packet has.
    #[test]
    fn prediction_matches_division() {
        for adx in (2..600u32).chain((600..=1 << 15).step_by(if cfg!(miri) { 5003 } else { 97 })) {
            for dx in [1, 2, adx / 3, adx / 2, adx - 1] {
                if dx == 0 || dx >= adx {
                    continue;
                }
                let posts = Posts::new(&[0, adx, dx]).unwrap();
                for ady in 0..256 {
                    let want = ady * dx / adx;
                    let up = predict(&posts.predicted[0], 0, ady);
                    let down = predict(&posts.predicted[0], 255, 255 - ady);
                    assert_eq!(
                        (up, down),
                        (want as i32, 255 - want as i32),
                        "{ady}*{dx}/{adx}"
                    );
                }
            }
        }
    }

    fn make_floor(x_list: &[u32], multiplier: u32) -> Floor1 {
        Floor1 {
            partition_class: Vec::new(),
            class_dims: [0; 16],
            class_subclasses: [0; 16],
            class_masterbook: [0; 16],
            subclass_books: [[-1; 8]; 16],
            multiplier,
            range: [256, 128, 86, 64][(multiplier - 1) as usize],
            ybits: 8,
            posts: Posts::new(x_list).unwrap(),
        }
    }

    #[test]
    fn floor1_matches_lewton_transcription() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |m: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % m
        };
        for case in 0..3000 {
            let rangebits = 4 + next(7) as u32;
            let nposts = 2 + next(20) as usize;
            let mut xs = vec![0u32, 1 << rangebits];
            while xs.len() < nposts.min((1 << rangebits) as usize) {
                let v = next(1 << rangebits) as u32;
                if !xs.contains(&v) {
                    xs.push(v);
                }
            }
            let mult = 1 + next(4) as u32;
            let fl = make_floor(&xs, mult);
            let range = fl.range as u64;
            // Values within the legal coded range (no wrap-around).
            let y: Vec<u32> = (0..xs.len())
                .map(|i| {
                    if i < 2 {
                        next(range) as u32
                    } else {
                        next(range) as u32 * (next(3) as u32 / 2)
                    }
                })
                .collect();
            let n = [16usize, 32, 64, 128, 1024][next(5) as usize];
            let want = lewton_floor1(&fl, &xs, &y, n);
            let mut spec = vec![1.0f32; n];
            let mut curve = vec![0.0; n + curve::PAD];
            floor1_apply(&fl, &y, &mut curve, &mut spec);
            assert_eq!(spec, want, "case {case}: x={:?} y={y:?} n={n}", xs);
        }
    }
}
