//! Moving samples between interleaved and per-channel (planar) buffers.
//!
//! Planar buffers hold channel `c` at `c * stride`.

/// De-interleave `iv` (frames of `chans.len()` values) into the channels
/// `chans` (ascending) of `planar`, zeroing `iv` on the way.
pub(super) fn split(iv: &mut [f32], chans: &[u8], planar: &mut [f32], stride: usize) {
    let nv = chans.len();
    let frames = iv.len() / nv;
    let mut planes = planar
        .chunks_exact_mut(stride)
        .enumerate()
        .filter(|(c, _)| chans.contains(&(*c as u8)))
        .map(|(_, plane)| &mut plane[..frames]);
    if nv == 2 {
        if let (Some(a), Some(b)) = (planes.next(), planes.next()) {
            split_pair(iv, a, b);
        }
        return;
    }
    let mut at = 0;
    while at + 4 <= nv {
        if let (Some(a), Some(b), Some(c), Some(d)) =
            (planes.next(), planes.next(), planes.next(), planes.next())
        {
            split_four(iv, nv, at, [a, b, c, d]);
        }
        at += 4;
    }
    for (j, plane) in (at..nv).zip(planes) {
        for (d, frame) in plane.iter_mut().zip(iv.chunks_exact(nv)) {
            *d = frame[j];
        }
    }
    iv.fill(0.0);
}

fn split_pair(iv: &mut [f32], a: &mut [f32], b: &mut [f32]) {
    let mut blocks = iv.chunks_exact_mut(8);
    let (mut pa, mut pb) = (a.chunks_exact_mut(4), b.chunks_exact_mut(4));
    for ((iv, a), b) in (&mut blocks).zip(&mut pa).zip(&mut pb) {
        let v: [f32; 8] = (&*iv).try_into().expect("chunks of eight");
        a.copy_from_slice(&[v[0], v[2], v[4], v[6]]);
        b.copy_from_slice(&[v[1], v[3], v[5], v[7]]);
        iv.copy_from_slice(&[0.0; 8]);
    }
    let rest = blocks.into_remainder();
    for ((iv, a), b) in rest
        .chunks_exact_mut(2)
        .zip(pa.into_remainder())
        .zip(pb.into_remainder())
    {
        (*a, *b) = (iv[0], iv[1]);
        iv.fill(0.0);
    }
}

/// Values `at..at + 4` of every frame into four planes, four frames at a time.
fn split_four(iv: &[f32], nv: usize, at: usize, planes: [&mut [f32]; 4]) {
    let [a, b, c, d] = planes;
    let frames = a.len();
    let mut f = 0;
    while f + 4 <= frames {
        let row = |k: usize| four(&iv[(f + k) * nv + at..]);
        let [p, q, r, s] = transpose([row(0), row(1), row(2), row(3)]);
        a[f..f + 4].copy_from_slice(&p);
        b[f..f + 4].copy_from_slice(&q);
        c[f..f + 4].copy_from_slice(&r);
        d[f..f + 4].copy_from_slice(&s);
        f += 4;
    }
    for f in f..frames {
        let v = four(&iv[f * nv + at..]);
        (a[f], b[f], c[f], d[f]) = (v[0], v[1], v[2], v[3]);
    }
}

/// Interleave the first `frames` samples of every channel of `planar` into
/// `out` (`frames * ch` values).
pub(super) fn join(planar: &[f32], stride: usize, frames: usize, out: &mut [f32]) {
    let ch = planar.len() / stride;
    let out = &mut out[..frames * ch];
    let plane = |c: usize| &planar[c * stride..][..frames];
    if ch == 1 {
        out.copy_from_slice(plane(0));
        return;
    }
    if ch == 2 {
        for ((o, &a), &b) in out.chunks_exact_mut(2).zip(plane(0)).zip(plane(1)) {
            (o[0], o[1]) = (a, b);
        }
        return;
    }
    let mut at = 0;
    while at + 4 <= ch {
        join_four(
            [plane(at), plane(at + 1), plane(at + 2), plane(at + 3)],
            ch,
            at,
            out,
        );
        at += 4;
    }
    for c in at..ch {
        for (frame, &s) in out.chunks_exact_mut(ch).zip(plane(c)) {
            frame[c] = s;
        }
    }
}

/// Four planes into values `at..at + 4` of every frame, four frames at a time.
fn join_four(planes: [&[f32]; 4], ch: usize, at: usize, out: &mut [f32]) {
    let [a, b, c, d] = planes;
    let frames = a.len();
    let mut f = 0;
    while f + 4 <= frames {
        let rows = transpose([four(&a[f..]), four(&b[f..]), four(&c[f..]), four(&d[f..])]);
        for (k, row) in rows.iter().enumerate() {
            out[(f + k) * ch + at..][..4].copy_from_slice(row);
        }
        f += 4;
    }
    for f in f..frames {
        out[f * ch + at..][..4].copy_from_slice(&[a[f], b[f], c[f], d[f]]);
    }
}

#[inline(always)]
fn four(s: &[f32]) -> [f32; 4] {
    [s[0], s[1], s[2], s[3]]
}

#[inline(always)]
fn transpose(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every channel count, lengths around the block sizes: each value lands in
    /// its place, nothing else is touched, and `join` undoes `split`.
    #[test]
    fn split_and_join_place_every_sample() {
        for ch in 1..=9usize {
            for frames in [0, 1, 3, 4, 7, 8, 9, 33] {
                let stride = frames + 5;
                let src: Vec<f32> = (0..frames * ch).map(|i| i as f32 + 1.0).collect();
                // One channel more than the stream, left out of `chans`.
                let chans: Vec<u8> = (0..=ch as u8).filter(|&c| c != 1).collect();
                let mut planar = vec![-1.0; (ch + 1) * stride];
                let mut iv = src.clone();
                split(&mut iv, &chans, &mut planar, stride);
                assert!(iv.iter().all(|v| v.to_bits() == 0));
                for (c, plane) in planar.chunks_exact(stride).enumerate() {
                    let j = chans.iter().position(|&x| usize::from(x) == c);
                    for (f, &v) in plane.iter().enumerate() {
                        let want = match j {
                            Some(j) if f < frames => src[f * ch + j],
                            _ => -1.0,
                        };
                        assert_eq!(v, want, "ch={ch} frames={frames} c={c} f={f}");
                    }
                }
                let packed: Vec<f32> = chans
                    .iter()
                    .flat_map(|&c| planar[usize::from(c) * stride..][..stride].to_vec())
                    .collect();
                let mut out = vec![0.0; frames * ch];
                join(&packed, stride, frames, &mut out);
                assert_eq!(out, src, "ch={ch} frames={frames}");
            }
        }
    }
}
