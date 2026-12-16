//! Floor-1 curve rendering (Vorbis I §7.2.4 step 2), for the decoder and the
//! encoder's own reconstruction.

use crate::floor::FLOOR1_INV_DB;
use crate::simd::with_avx;

/// Extra room [`render`] needs past the curve: it writes eight gains at a time.
pub(crate) const PAD: usize = 8;

/// Points a floor can have: 65 posts.
pub(crate) const MAX_POINTS: usize = 65;

with_avx!(
    /// Render the gains of lines `0..len` into `curve[..len]`: straight lines in
    /// dB between `points`, given as `(line, dB index)` in ascending order from
    /// line 0, and flat after the last. `curve` has at least `len + PAD` places;
    /// those past `len` are scribbled on.
    pub(crate) fn render = render_body(points: &[(u32, i32)], len: usize, curve: &mut [f32])
);

#[inline(always)]
fn render_body(points: &[(u32, i32)], len: usize, curve: &mut [f32]) {
    let curve = &mut curve[..len + PAD];
    let mut from = points[0];
    for &to in &points[1..] {
        if from.0 as usize >= len {
            return;
        }
        render_line(from, to, len, curve);
        from = to;
    }
    if (from.0 as usize) < len {
        fill(curve, from.0 as usize, len, gain(from.1));
    }
}

with_avx!(
    /// `spec[i] *= curve[i]`.
    pub(crate) fn scale = scale_body(spec: &mut [f32], curve: &[f32])
);

#[inline(always)]
fn scale_body(spec: &mut [f32], curve: &[f32]) {
    for (s, &g) in spec.iter_mut().zip(curve) {
        *s *= g;
    }
}

#[inline(always)]
fn gain(y: i32) -> f32 {
    FLOOR1_INV_DB[(y & 255) as usize]
}

/// `curve[from..to] = g` for `from < to`, and up to seven places past `to`. Most
/// runs are short: one or two stores of eight do them, and the next run writes
/// over what was too much. (As a loop, the compiler sets up for long runs.)
#[inline(always)]
fn fill(curve: &mut [f32], from: usize, to: usize, g: f32) {
    let mut eight = |at: usize| {
        if let Some(run) = curve[at..].first_chunk_mut::<PAD>() {
            *run = [g; PAD];
        }
    };
    eight(from);
    if to - from > PAD {
        eight(from + PAD);
        if to - from > 2 * PAD {
            curve[from + 2 * PAD..to].fill(g);
        }
    }
}

/// One line of the curve, up to but not including its end point — lewton's
/// `render_line`, bit for bit, but drawn as runs of one gain.
///
/// lewton's Bresenham keeps `err` in `[0, adx)`, so after `k` steps it has taken
/// `floor(k·ady/adx)` extra steps: `y(k) = y0 + k·base + sign·floor(k·ady/adx)`.
/// For a shallow line (`base == 0`, nearly every one) `y` changes only at
/// `ceil(c·adx/ady)`, whose successive values follow from one division.
#[inline(always)]
fn render_line(from: (u32, i32), to: (u32, i32), len: usize, curve: &mut [f32]) {
    let ((x0, y0), (x1, y1)) = (from, to);
    let end = (x1 as usize).min(len);
    let mut at = x0 as usize;
    let adx = x1 - x0;
    let dy = y1 - y0;
    let ady = dy.unsigned_abs();
    let sign = if dy < 0 { -1 } else { 1 };
    let mut y = y0;
    if ady < adx {
        if ady == 0 {
            fill(curve, at, end, gain(y));
            return;
        }
        let (quot, rem) = ((adx / ady) as usize, (adx % ady) as i32);
        // `short`: how far `ady · (steps so far)` is ahead of `c · adx`.
        let (mut next, mut short) = (at, 0i32);
        while at < end {
            next += quot;
            short -= rem;
            if short < 0 {
                short += ady as i32;
                next += 1;
            }
            fill(curve, at, next.min(end), gain(y));
            at = next;
            y += sign;
        }
        return;
    }
    let base = dy / adx as i32;
    let extra = ady - base.unsigned_abs() * adx;
    let mut err = 0;
    for g in &mut curve[at..end] {
        *g = gain(y);
        err += extra;
        y += base;
        if err >= adx {
            err -= adx;
            y += sign;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// lewton 0.10.2's `render_line`.
    fn lewton_line(x0: u32, y0: i32, x1: u32, y1: i32, v: &mut Vec<f32>) {
        let dy = y1 - y0;
        let adx = x1 as i32 - x0 as i32;
        let base = dy / adx;
        let mut y = y0;
        let mut err = 0;
        let sy = base + if dy < 0 { -1 } else { 1 };
        let ady = dy.abs() - base.abs() * adx;
        v.push(gain(y));
        for _ in (x0 + 1)..x1 {
            err += ady;
            if err >= adx {
                err -= adx;
                y += sy;
            } else {
                y += base;
            }
            v.push(gain(y));
        }
    }

    /// Every slope over short lines and a sweep over long ones, cut at every
    /// kind of length.
    #[test]
    fn lines_match_lewton() {
        let mut curve = vec![0.0f32; 1100 + PAD];
        for adx in (1..40).chain([63, 64, 100, 257, 1000]) {
            for (y0, y1) in (0..=255)
                .step_by(5)
                .flat_map(|y| [(y, 60), (60, y), (255, y)])
            {
                let mut want = Vec::new();
                lewton_line(0, y0, 3, y0, &mut want);
                lewton_line(3, y0, 3 + adx, y1, &mut want);
                let posts = [(0, y0), (3, y0), (3 + adx, y1)];
                for len in [want.len() + 20, want.len(), want.len() / 2, 1] {
                    render(&posts, len, &mut curve);
                    let want = want.iter().copied().chain(std::iter::repeat(gain(y1)));
                    for (i, (&got, want)) in curve[..len].iter().zip(want).enumerate() {
                        assert_eq!(got, want, "{y0}..{y1} over {adx}, line {i} of {len}");
                    }
                }
            }
        }
    }
}
