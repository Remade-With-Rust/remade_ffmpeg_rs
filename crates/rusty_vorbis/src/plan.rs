//! Block switching: where a stream is cut into long and short blocks.
//!
//! A long block spreads its quantization noise over 2048 samples, so an attack late in one is heard
//! as a hiss ahead of it. The planner finds the attacks, gives a run of short blocks to every one
//! that would fall under a long window, and goes back to long blocks as soon as it is behind.

use crate::kernels;

/// The block sizes of the embedded setup.
pub(crate) const LONG: usize = 2048;
pub(crate) const SHORT: usize = 256;
/// Samples between the middles of two short blocks, and the grid the attacks are found on.
const STEP: usize = SHORT / 2;
/// From the middle of a long block to the middle of a short one next to it.
const LONG_TO_SHORT: usize = (LONG + SHORT) / 4;

/// How many times the energy of the steps before makes an attack.
const ATTACK: f32 = 8.0;
/// The steps an attack is measured against.
const BEFORE: usize = 4;
/// Mean energy of a sample below which a step is as good as silent.
const QUIET: f32 = 1e-6;

/// Short blocks come where the sound is loud and short-lived, and take eight times the side
/// information; they are coded this much coarser than long ones, in dB.
const SHORT_COARSER: f32 = 8.0;

/// How fast the masking by a sound that has ended fades, in dB per step of 2.9 ms, and the most it
/// is trusted with.
const FADE: f32 = 1.5;
const MOST_MASKED: f32 = 15.0;

/// One block of a stream: its size, those of its neighbours, and where it lies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Block {
    pub long: bool,
    pub prev_long: bool,
    pub next_long: bool,
    /// The first sample of its window.
    pub at: usize,
    /// Samples from the middle of the block before (the start of the stream for the first) to its
    /// own, which is what it lets the decoder finish.
    pub samples: usize,
    /// How much coarser it is to be coded than the quality asks for, in dB.
    pub coarser: f32,
}

/// The blocks for `channels`, all of one length: the first is a long one over the first 2048
/// samples, and the last reaches the end.
pub(crate) fn plan(channels: &[Vec<f32>]) -> Vec<Block> {
    let energies: Vec<Vec<f32>> = channels.iter().map(|c| step_energies(c)).collect();
    let mut blocks = cut(&attacks(&energies), channels.first().map_or(0, Vec::len));
    let mut short: Vec<&mut Block> = blocks.iter_mut().filter(|b| !b.long).collect();
    let steps: Vec<usize> = short.iter().map(|b| (b.at + SHORT / 2) / STEP).collect();
    for (block, masked) in short.iter_mut().zip(masked_by_the_past(&energies, &steps)) {
        block.coarser += masked;
    }
    blocks
}

/// How far each of the steps `wanted`, in ascending order, lies under what the sound before it still
/// masks, in dB. Steps after the end are not masked.
fn masked_by_the_past(energies: &[Vec<f32>], wanted: &[usize]) -> Vec<f32> {
    let steps = energies.first().map_or(0, Vec::len);
    let fade = 10f32.powf(-FADE / 10.0);
    let (mut masked, mut next) = (0.0f32, 0);
    let mut under = |&step: &usize| {
        let mut energy = masked;
        while next <= step && next < steps {
            energy = energies.iter().map(|e| e[next]).sum::<f32>() + 1e-9 * STEP as f32;
            masked = energy.max(masked * fade);
            next += 1;
        }
        if step < steps {
            (10.0 * (masked / energy).log10()).min(MOST_MASKED)
        } else {
            0.0
        }
    };
    wanted.iter().map(&mut under).collect()
}

/// Cut `total` samples into blocks around the attacks, given as ascending positions.
fn cut(attacks: &[usize], total: usize) -> Vec<Block> {
    if total == 0 {
        return Vec::new();
    }
    let attack_in = |from: usize, to: usize| {
        let next = attacks.partition_point(|&at| at < from);
        attacks.get(next).is_some_and(|&at| at < to)
    };
    // The middles of the blocks. The second is long whatever it holds: decoders drop what the first
    // one has before the overlap, and the stream is to start in the same place every time.
    let (mut at, mut long) = (LONG / 2, true);
    let mut middles = vec![(at, long)];
    if at < total {
        at += LONG / 2;
        middles.push((at, long));
    }
    while at < total {
        // The next block can be long if there is no attack between this one and the end of its
        // window, which is early when a short block follows.
        let (clear, to_long) = if long {
            (at, LONG / 2)
        } else {
            (at + STEP, LONG_TO_SHORT)
        };
        (at, long) = match (attack_in(clear, at + to_long + LONG_TO_SHORT), long) {
            (false, _) => (at + to_long, true),
            (true, true) => (at + LONG_TO_SHORT, false),
            (true, false) => (at + STEP, false),
        };
        middles.push((at, long));
    }
    let neighbour = |i: Option<usize>| i.and_then(|i| middles.get(i)).is_none_or(|b| b.1);
    let mut before = 0;
    middles
        .iter()
        .enumerate()
        .map(|(i, &(middle, long))| Block {
            long,
            prev_long: neighbour(i.checked_sub(1)),
            next_long: neighbour(Some(i + 1)),
            at: middle - if long { LONG } else { SHORT } / 2,
            samples: middle - std::mem::replace(&mut before, middle),
            coarser: if long { 0.0 } else { SHORT_COARSER },
        })
        .collect()
}

/// The energy of each 128-sample step of a channel, high frequencies first: that of the second
/// difference of the samples.
fn step_energies(channel: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(channel.len().div_ceil(STEP));
    for at in (0..channel.len()).step_by(STEP) {
        let to = (at + STEP).min(channel.len());
        out.push(if at == 0 {
            let before = |i: usize, n: usize| i.checked_sub(n).map_or(0.0, |i| channel[i]);
            let high = (0..to).map(|i| channel[i] - 2.0 * before(i, 1) + before(i, 2));
            high.map(|x| x * x).sum()
        } else {
            kernels::bend_energy(&channel[at - 2..to])
        });
    }
    out
}

/// Where the sound starts suddenly in any channel: the starts of the steps with far more energy than
/// the ones before.
fn attacks(energies: &[Vec<f32>]) -> Vec<usize> {
    let steps = energies.first().map_or(0, Vec::len);
    let quiet = QUIET * STEP as f32;
    let sudden = |e: &Vec<f32>, i: usize| {
        let before: f32 = e[i - BEFORE..i].iter().sum();
        e[i] > ATTACK / BEFORE as f32 * before + quiet
    };
    (BEFORE..steps)
        .filter(|&i| energies.iter().any(|e| sudden(e, i)))
        .map(|i| i * STEP)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdct::window_bounds;

    #[test]
    fn without_attacks_every_block_is_long() {
        for total in [1, 1024, 1025, 5000] {
            let blocks = cut(&[], total);
            assert_eq!(blocks.len(), total.div_ceil(LONG / 2));
            for (i, b) in blocks.iter().enumerate() {
                assert!(b.long && b.prev_long && b.next_long);
                assert_eq!((b.at, b.samples), (i * LONG / 2, LONG / 2));
            }
        }
        assert!(cut(&[], 0).is_empty());
    }

    /// Wherever the attacks are: the blocks line up as the decoder will lay them, cover the stream,
    /// and (after the first two) no long window has an attack behind a stretch it would smear over.
    #[test]
    fn blocks_tile_the_stream_around_the_attacks() {
        let mut seed = 1u32;
        for round in 0..200 {
            let total = 3000 + round * 97;
            let mut attacks = Vec::new();
            for step in 0..total / STEP {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if seed >> 16 < (round as u32 % 8) * 900 {
                    attacks.push(step * STEP);
                }
            }
            let blocks = cut(&attacks, total);
            let size = |b: &Block| if b.long { LONG } else { SHORT };
            let middles: Vec<usize> = blocks.iter().map(|b| b.at + size(b) / 2).collect();
            assert!(*middles.last().unwrap() >= total);
            assert_eq!(
                blocks.iter().map(|b| b.samples).sum::<usize>(),
                *middles.last().unwrap()
            );
            for (i, pair) in blocks.windows(2).enumerate() {
                let (a, b) = (&pair[0], &pair[1]);
                assert_eq!((a.next_long, b.prev_long), (b.long, a.long));
                // The overlap starts at the same sample seen from either side.
                let right = window_bounds(size(a), a.prev_long, a.next_long).1;
                let left = window_bounds(size(b), b.prev_long, b.next_long).0;
                assert_eq!(a.at + right, b.at + left);
                if b.long && i > 0 {
                    let from = middles[i] + if a.long { 0 } else { STEP };
                    let to = middles[i + 1] + LONG_TO_SHORT;
                    assert!(!attacks.iter().any(|t| (from..to).contains(t)));
                }
            }
        }
    }

    #[test]
    fn the_past_masks_for_a_while() {
        let energies = [vec![1e-3, 1.0, 1e-3, 1e-3, 1.0, 10.0], vec![0.0; 6]];
        let masked = masked_by_the_past(&energies, &[0, 1, 2, 3, 4, 5, 6]);
        let want = [0.0, 0.0, MOST_MASKED, MOST_MASKED, 0.0, 0.0, 0.0];
        assert_eq!(masked, want);
        assert_eq!(masked_by_the_past(&energies, &[3, 5]), [MOST_MASKED, 0.0]);
        let fading = masked_by_the_past(&[vec![1.0, 0.5, 0.5, 0.5]], &[0, 1, 2, 3]);
        assert!(fading[1] > 1.4 && fading[2] < 0.1 && fading[3] == 0.0);
    }

    #[test]
    fn a_burst_is_an_attack_and_a_tone_is_not() {
        let tone = |i: usize| 0.1 * (i as f32 * 0.05).sin();
        let mut x: Vec<f32> = (0..8192).map(tone).collect();
        assert!(attacks(&[step_energies(&x)]).is_empty());
        for (i, x) in x.iter_mut().enumerate().skip(5000).take(300) {
            *x += if i % 2 == 0 { 0.3 } else { -0.3 };
        }
        assert_eq!(attacks(&[step_energies(&x)])[0], 5000 / STEP * STEP);
    }
}
