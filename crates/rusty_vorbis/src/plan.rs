//! Block switching: where a stream is cut into long and short blocks.
//!
//! A long block spreads its quantization noise over 2048 samples, so an attack late in one is heard
//! as a hiss ahead of it. The planner finds the attacks, gives a run of short blocks to every one
//! that would fall under a long window, and goes back to long blocks as soon as it is behind.

use std::collections::VecDeque;

use crate::kernels;
use crate::profile::BlockSizes;

impl BlockSizes {
    /// Samples between the middles of two short blocks, and the grid the attacks are found on.
    fn step(self) -> usize {
        self.short / 2
    }

    /// From the middle of a long block to the middle of a short one next to it.
    fn long_to_short(self) -> usize {
        (self.long + self.short) / 4
    }
}

/// How many times the energy of the steps before makes an attack.
const ATTACK: f32 = 8.0;
/// The steps an attack is measured against.
const BEFORE: usize = 4;
/// Mean energy of a sample below which a step is as good as silent.
const QUIET: f32 = 1e-6;

/// Short blocks come where the sound is loud and short-lived, and take more side information than
/// long ones; they are coded this much coarser, in dB, for every doubling of size between the two.
const SHORT_COARSER: f32 = 8.0 / 3.0;

/// How fast the masking by a sound that has ended fades, in dB per 128 samples at 44.1 kHz (2.9
/// ms), and the most it is trusted with.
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

/// The blocks for `channels`, all of one length: the first is a long one over the first samples,
/// and the last reaches the end.
pub(crate) fn plan(channels: &[Vec<f32>], sizes: BlockSizes, rate: u32) -> Vec<Block> {
    let mut planner = Planner::new(channels.len(), sizes, rate);
    planner.listen(channels, 0, true);
    std::iter::from_fn(|| planner.next()).collect()
}

/// Cuts a stream into blocks as its samples come in. What it decides does not depend on how many
/// come at a time.
pub(crate) struct Planner {
    sizes: BlockSizes,
    /// The factor by which the masking by what is past fades in a step.
    fade: f32,
    /// How many samples there are so far, and whether that is all.
    seen: usize,
    finished: bool,
    /// The energies of the last [`BEFORE`] steps of each channel.
    recent: Vec<[f32; BEFORE]>,
    /// The number of steps listened to.
    steps: usize,
    /// What the past masks at the last step, as an energy.
    masked: f32,
    /// For the steps up to `steps`, what is masked and what is there; the older ones are dropped.
    levels: VecDeque<(f32, f32)>,
    /// Where the sound starts suddenly, from the middle of the last block on.
    attacks: VecDeque<usize>,
    /// The middles of the blocks decided on but not given out, and whether they are long.
    middles: VecDeque<(usize, bool)>,
    /// The last one decided on, how many there were, and whether it ends the stream.
    last: (usize, bool),
    count: usize,
    ended: bool,
    /// The last one given out.
    before: (usize, bool),
}

impl Planner {
    pub fn new(channels: usize, sizes: BlockSizes, rate: u32) -> Planner {
        let step = sizes.step();
        let fade = FADE * (step as f32 / 128.0) * (44_100.0 / rate.max(1) as f32);
        Planner {
            sizes,
            fade: 10f32.powf(-fade / 10.0),
            seen: 0,
            finished: false,
            recent: vec![[0.0; BEFORE]; channels],
            steps: 0,
            masked: 0.0,
            levels: VecDeque::new(),
            attacks: VecDeque::new(),
            middles: VecDeque::new(),
            last: (0, true),
            count: 0,
            ended: false,
            before: (0, true),
        }
    }

    fn switches(&self) -> bool {
        self.sizes.short != self.sizes.long
    }

    /// Take notice of the samples of `channels`, which start at sample `base` of the stream. Those
    /// from [`Self::needed`] on have to be there.
    pub fn listen(&mut self, channels: &[Vec<f32>], base: usize, finished: bool) {
        self.seen = base + channels.first().map_or(0, Vec::len);
        self.finished = finished;
        if !self.switches() {
            return;
        }
        let step = self.sizes.step();
        // Whole steps, and what is left at the end.
        let steps = match finished {
            true => self.seen.div_ceil(step),
            false => self.seen / step,
        };
        let new = steps - self.steps;
        if new == 0 {
            return;
        }
        let energies: Vec<Vec<f32>> = channels
            .iter()
            .map(|c| step_energies(c, base, self.steps, new, step))
            .collect();
        let quiet = QUIET * step as f32;
        let trace = 1e-9 * step as f32;
        for i in 0..new {
            let at = self.steps + i;
            let mut sudden = false;
            for (recent, e) in self.recent.iter_mut().zip(&energies) {
                let before: f32 = recent.iter().sum();
                sudden |= e[i] > ATTACK / BEFORE as f32 * before + quiet;
                recent.rotate_left(1);
                recent[BEFORE - 1] = e[i];
            }
            if sudden && at >= BEFORE {
                self.attacks.push_back(at * step);
            }
            let energy = energies.iter().map(|e| e[i]).sum::<f32>() + trace;
            self.masked = energy.max(self.masked * self.fade);
            self.levels.push_back((self.masked, energy));
        }
        self.steps = steps;
    }

    /// The first sample that is still needed: by the next blocks, or to go on listening.
    pub fn needed(&self) -> usize {
        // The step after the last one looks two samples back.
        let listening = match self.switches() {
            true => (self.steps * self.sizes.step()).saturating_sub(2),
            false => self.seen,
        };
        let (middle, _) = self.middles.front().unwrap_or(&self.last);
        listening.min(middle.saturating_sub(self.sizes.long / 2))
    }

    /// The next block, as soon as it and the size of the one after it are settled and its samples
    /// are there.
    pub fn next(&mut self) -> Option<Block> {
        while self.middles.len() < 2 && self.decide() {}
        let &(middle, long) = self.middles.front()?;
        let next_long = match self.middles.get(1) {
            Some(&(_, long)) => long,
            None if self.ended => true,
            None => return None,
        };
        let size = if long {
            self.sizes.long
        } else {
            self.sizes.short
        };
        if !self.finished && middle + size / 2 > self.seen {
            return None;
        }
        let step = middle / self.sizes.step();
        let coarser = if long {
            0.0
        } else {
            SHORT_COARSER * (self.sizes.long / self.sizes.short).ilog2() as f32 + self.masked(step)
        };
        // Blocks to come do not look at steps before the middle of this one.
        let first = self.steps - self.levels.len();
        self.levels
            .drain(..step.saturating_sub(first).min(self.levels.len()));
        self.middles.pop_front();
        let (before, prev_long) = std::mem::replace(&mut self.before, (middle, long));
        Some(Block {
            long,
            prev_long,
            next_long,
            at: middle - size / 2,
            samples: middle - before,
            coarser,
        })
    }

    /// How far a step lies under what the sound before it still masks, in dB. Steps after the end are
    /// not masked.
    fn masked(&self, step: usize) -> f32 {
        let first = self.steps - self.levels.len();
        let level = step.checked_sub(first).and_then(|i| self.levels.get(i));
        level.map_or(0.0, |(masked, energy)| {
            (10.0 * (masked / energy).log10()).min(MOST_MASKED)
        })
    }

    /// Decide on one more block, if what has been heard is enough for that.
    fn decide(&mut self) -> bool {
        let (at, long) = self.last;
        let half = self.sizes.long / 2;
        // Every block but the first is there for the samples after the middle of the one before.
        if self.ended || self.seen <= at {
            self.ended |= self.finished;
            return false;
        }
        let (step, long_to_short) = (self.sizes.step(), self.sizes.long_to_short());
        let next = if self.count < 2 || !self.switches() {
            // The second is long whatever it holds: decoders drop what the first one has before the
            // overlap, and the stream is to start in the same place every time.
            (at + half, true)
        } else {
            // The next block can be long if there is no attack between this one and the end of its
            // window, which is early when a short block follows.
            let (clear, to_long) = if long {
                (at, half)
            } else {
                (at + step, long_to_short)
            };
            let end = at + to_long + long_to_short;
            if !self.finished && self.steps * step < end {
                return false;
            }
            while self.attacks.front().is_some_and(|&a| a < clear) {
                self.attacks.pop_front();
            }
            match (self.attacks.front().is_some_and(|&a| a < end), long) {
                (false, _) => (at + to_long, true),
                (true, true) => (at + long_to_short, false),
                (true, false) => (at + step, false),
            }
        };
        self.middles.push_back(next);
        self.last = next;
        self.count += 1;
        true
    }
}

/// The energies of `count` steps of `step` samples from the `first` on, high frequencies first: those
/// of the second difference of the samples. `channel` starts at sample `base` of the stream.
fn step_energies(
    channel: &[f32],
    base: usize,
    first: usize,
    count: usize,
    step: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; count];
    let mut rest = &mut out[..];
    if first == 0 {
        // There is silence before the stream.
        let before = |i: usize, n: usize| i.checked_sub(n).map_or(0.0, |i| channel[i]);
        let high = |i: usize| channel[i] - 2.0 * before(i, 1) + before(i, 2);
        rest[0] = (0..step.min(channel.len()))
            .map(|i| high(i) * high(i))
            .sum();
        rest = &mut rest[1..];
    }
    if !rest.is_empty() {
        let from = first.max(1) * step - 2 - base;
        kernels::bend_energies(&channel[from..], step, rest);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mdct::window_bounds;

    const ALL: [BlockSizes; 3] = [BlockSizes::HIGH, BlockSizes::MIDDLE, BlockSizes::LOW];

    /// The planner that had the whole stream before it, which the one that goes along has to match.
    mod whole {
        use super::super::*;

        /// The blocks for `channels`, all of one length: the first is a long one over the first samples,
        /// and the last reaches the end.
        pub fn plan(channels: &[Vec<f32>], sizes: BlockSizes, rate: u32) -> Vec<Block> {
            let total = channels.first().map_or(0, Vec::len);
            if sizes.short == sizes.long {
                return cut(&[], total, sizes);
            }
            let step = sizes.step();
            let energies: Vec<Vec<f32>> = channels.iter().map(|c| step_energies(c, step)).collect();
            let mut blocks = cut(&attacks(&energies, step), total, sizes);
            let mut short: Vec<&mut Block> = blocks.iter_mut().filter(|b| !b.long).collect();
            let steps: Vec<usize> = short
                .iter()
                .map(|b| (b.at + sizes.short / 2) / step)
                .collect();
            let fade = FADE * (step as f32 / 128.0) * (44_100.0 / rate.max(1) as f32);
            for (block, masked) in short
                .iter_mut()
                .zip(masked_by_the_past(&energies, &steps, step, fade))
            {
                block.coarser += masked;
            }
            blocks
        }

        /// How far each of the steps `wanted`, in ascending order, lies under what the sound before it still
        /// masks, in dB. Steps after the end are not masked.
        pub fn masked_by_the_past(
            energies: &[Vec<f32>],
            wanted: &[usize],
            step: usize,
            fade: f32,
        ) -> Vec<f32> {
            let trace = 1e-9 * step as f32;
            let steps = energies.first().map_or(0, Vec::len);
            let fade = 10f32.powf(-fade / 10.0);
            let (mut masked, mut next) = (0.0f32, 0);
            let mut under = |&step: &usize| {
                let mut energy = masked;
                while next <= step && next < steps {
                    energy = energies.iter().map(|e| e[next]).sum::<f32>() + trace;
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
        pub fn cut(attacks: &[usize], total: usize, sizes: BlockSizes) -> Vec<Block> {
            let (half, step, long_to_short) = (sizes.long / 2, sizes.step(), sizes.long_to_short());
            if total == 0 {
                return Vec::new();
            }
            let attack_in = |from: usize, to: usize| {
                let next = attacks.partition_point(|&at| at < from);
                attacks.get(next).is_some_and(|&at| at < to)
            };
            // The middles of the blocks. The second is long whatever it holds: decoders drop what the first
            // one has before the overlap, and the stream is to start in the same place every time.
            let (mut at, mut long) = (half, true);
            let mut middles = vec![(at, long)];
            if at < total {
                at += half;
                middles.push((at, long));
            }
            while at < total {
                // The next block can be long if there is no attack between this one and the end of its
                // window, which is early when a short block follows.
                let (clear, to_long) = if long {
                    (at, half)
                } else {
                    (at + step, long_to_short)
                };
                (at, long) = match (attack_in(clear, at + to_long + long_to_short), long) {
                    (false, _) => (at + to_long, true),
                    (true, true) => (at + long_to_short, false),
                    (true, false) => (at + step, false),
                };
                middles.push((at, long));
            }
            let neighbour = |i: Option<usize>| i.and_then(|i| middles.get(i)).is_none_or(|b| b.1);
            let mut before = 0;
            let coarser = SHORT_COARSER * (sizes.long / sizes.short).ilog2() as f32;
            middles
                .iter()
                .enumerate()
                .map(|(i, &(middle, long))| Block {
                    long,
                    prev_long: neighbour(i.checked_sub(1)),
                    next_long: neighbour(Some(i + 1)),
                    at: middle - if long { sizes.long } else { sizes.short } / 2,
                    samples: middle - std::mem::replace(&mut before, middle),
                    coarser: if long { 0.0 } else { coarser },
                })
                .collect()
        }

        /// The energy of each step of `step` samples of a channel, high frequencies first: that of the second
        /// difference of the samples.
        pub fn step_energies(channel: &[f32], step: usize) -> Vec<f32> {
            let mut out = vec![0.0; channel.len().div_ceil(step)];
            if let Some((first, rest)) = out.split_first_mut() {
                let before = |i: usize, n: usize| i.checked_sub(n).map_or(0.0, |i| channel[i]);
                let high = |i: usize| channel[i] - 2.0 * before(i, 1) + before(i, 2);
                *first = (0..step.min(channel.len()))
                    .map(|i| high(i) * high(i))
                    .sum();
                if !rest.is_empty() {
                    kernels::bend_energies(&channel[step - 2..], step, rest);
                }
            }
            out
        }

        /// Where the sound starts suddenly in any channel: the starts of the steps with far more energy than
        /// the ones before.
        pub fn attacks(energies: &[Vec<f32>], step: usize) -> Vec<usize> {
            let steps = energies.first().map_or(0, Vec::len);
            let quiet = QUIET * step as f32;
            let sudden = |e: &Vec<f32>, i: usize| {
                let before: f32 = e[i - BEFORE..i].iter().sum();
                e[i] > ATTACK / BEFORE as f32 * before + quiet
            };
            (BEFORE..steps)
                .filter(|&i| energies.iter().any(|e| sudden(e, i)))
                .map(|i| i * step)
                .collect()
        }
    }
    use whole::{attacks, cut, masked_by_the_past, step_energies};

    /// However a stream comes in, its blocks are those of the whole; no sample that has been let go
    /// is asked for again; and a block is given out soon after its samples are there.
    #[test]
    fn blocks_do_not_depend_on_the_pieces() {
        let mut seed = 3u32;
        let mut random = move |below: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % below
        };
        for round in 0..240 {
            let sizes = ALL[round % 3];
            let total = [0, 1, 300, 1024, 5000, 40_000, 100_001][round % 7];
            let rate = [8000, 44_100, 96_000][round % 5 % 3];
            let channels: Vec<Vec<f32>> = (0..1 + round % 2)
                .map(|_| {
                    let mut loud = 0.0f32;
                    (0..total)
                        .map(|_| {
                            // Bursts that die away.
                            loud = if random(6000) == 0 { 0.8 } else { loud * 0.998 };
                            (loud + 0.001) * (random(2000) as f32 / 1000.0 - 1.0)
                        })
                        .collect()
                })
                .collect();
            let want = whole::plan(&channels, sizes, rate);
            assert_eq!(plan(&channels, sizes, rate), want);

            let mut planner = Planner::new(channels.len(), sizes, rate);
            let mut held: Vec<Vec<f32>> = vec![Vec::new(); channels.len()];
            let (mut base, mut seen, mut got) = (0, 0, Vec::new());
            let most = [1, 100, 2000, 30_000][round % 4].min(total / 50 + 1);
            loop {
                let more = (1 + random(most)).min(total - seen);
                for (held, channel) in held.iter_mut().zip(&channels) {
                    held.extend_from_slice(&channel[seen..seen + more]);
                }
                seen += more;
                planner.listen(&held, base, seen == total);
                while let Some(block) = planner.next() {
                    assert!(block.at >= base);
                    got.push(block);
                }
                let late = seen.saturating_sub(got.last().map_or(0, |b| b.at));
                assert!(seen == total || late <= 3 * sizes.long, "{late}");
                let keep = planner.needed();
                held.iter_mut().for_each(|h| drop(h.drain(..keep - base)));
                base = keep;
                if seen == total {
                    break;
                }
            }
            assert_eq!(got, want, "round {round}");
        }
    }

    #[test]
    fn without_attacks_every_block_is_long() {
        for sizes in ALL {
            let half = sizes.long / 2;
            for total in [1, 1024, 1025, 5000] {
                let blocks = cut(&[], total, sizes);
                assert_eq!(blocks.len(), total.div_ceil(half));
                for (i, b) in blocks.iter().enumerate() {
                    assert!(b.long && b.prev_long && b.next_long);
                    assert_eq!((b.at, b.samples), (i * half, half));
                }
            }
            assert!(cut(&[], 0, sizes).is_empty());
        }
    }

    /// Wherever the attacks are: the blocks line up as the decoder will lay them, cover the stream,
    /// and (after the first two) no long window has an attack behind a stretch it would smear over.
    #[test]
    fn blocks_tile_the_stream_around_the_attacks() {
        let mut seed = 1u32;
        for round in 0..400 {
            let sizes = ALL[round % 2];
            let step = sizes.step();
            let total = 3000 + round * 97;
            let mut attacks = Vec::new();
            for i in 0..total / step {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if seed >> 16 < (round as u32 % 8) * 900 {
                    attacks.push(i * step);
                }
            }
            let blocks = cut(&attacks, total, sizes);
            let size = |b: &Block| if b.long { sizes.long } else { sizes.short };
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
                let right = window_bounds(size(a), sizes.short, a.prev_long, a.next_long).1;
                let left = window_bounds(size(b), sizes.short, b.prev_long, b.next_long).0;
                assert_eq!(a.at + right, b.at + left);
                if b.long && i > 0 {
                    let from = middles[i] + if a.long { 0 } else { step };
                    let to = middles[i + 1] + sizes.long_to_short();
                    assert!(!attacks.iter().any(|t| (from..to).contains(t)));
                }
            }
        }
    }

    #[test]
    fn the_past_masks_for_a_while() {
        let masked_by_the_past = |energies: &[Vec<f32>], wanted: &[usize]| {
            masked_by_the_past(energies, wanted, 128, FADE)
        };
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
        assert!(attacks(&[step_energies(&x, 128)], 128).is_empty());
        for (i, x) in x.iter_mut().enumerate().skip(5000).take(300) {
            *x += if i % 2 == 0 { 0.3 } else { -0.3 };
        }
        assert_eq!(attacks(&[step_energies(&x, 128)], 128)[0], 5000 / 128 * 128);
    }
}
