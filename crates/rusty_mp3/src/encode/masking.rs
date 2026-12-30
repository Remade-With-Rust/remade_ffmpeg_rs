//! What a granule can hide: the noise each scalefactor band may carry before it
//! is heard, for the two channels of a frame and for their mid and side.
//!
//! The model is built from published sources:
//!
//! - Bands a quarter of a Bark wide, on Schroeder's scale
//!   `z = 7 asinh(f / 650)`.
//! - Spreading of excitation as in ITU-R BS.1387 (PEAQ): 27 dB per Bark towards
//!   low frequencies, towards high ones a slope that flattens with level, added
//!   up with an exponent of 0.4 and normalised by what a flat spectrum gives.
//! - Johnston's tonality from spectral flatness ("Transform coding of audio
//!   signals using perceptual noise criteria", 1988): 14.5 dB below a tone,
//!   5.5 dB below noise.
//! - A floor under that offset in the low bands, the purpose of the `minval`
//!   column of ISO/IEC 11172-3 Annex D; the line used here was fitted.
//! - Terhardt's threshold in quiet, held below 200 Hz, where the formula rises
//!   far past anything a listener's volume setting would justify.
//! - Mid and side judged by both ears at once, after Johnston and Ferreira
//!   ("Sum-difference stereo transform coding", 1992).
//!
//! The constants marked "fitted" were set by PEAQ on ten stereo clips and
//! checked on four others (`docs/history.md`).

use std::sync::OnceLock;

use super::fft;
use super::lanes::{Lanes, Plain};
use crate::dmath::{self, Det};
use crate::frame::SFB_LONG;
use crate::tables;

/// Samples one analysis covers.
pub const WINDOW: usize = fft::SIZE;
/// How far before its granule's first sample the analysis starts. The MDCT of a
/// granule is centred on samples that came in well before it: the filterbank
/// delays them by 240 and the lapped transform looks back a granule. Fitted;
/// 640 to 896 are alike.
pub const LAG: usize = 768;

const BINS: usize = WINDOW / 2 + 1;
/// Band width, in Bark.
const DZ: f64 = 0.25;
/// More bands than any rate has.
const MOST_BANDS: usize = 128;
/// The exponent excitations are added with.
const ADD: f32 = 0.4;
/// The level of a full-scale sine, dB SPL.
const FULL_SCALE_DB: f32 = 96.0;
/// The power spectrum's value for that sine.
const FULL_SCALE: f32 = 65_536.0;
/// MDCT energy over spectrum power, per line: -51 dB, measured.
const TO_MDCT: f32 = 7.943_282e-6;
/// Least offset below a low-frequency masker, dB, and the Bark it has faded by
/// (fitted).
const LOW_OFFSET: f64 = 24.0;
const LOW_OFFSET_END: f64 = 20.0;

/// One coding of a frame's channels: per granule and channel, the thresholds in
/// MDCT energy and the perceptual entropy.
#[derive(Clone, Copy, Default)]
pub struct Hidden {
    pub thresholds: [f32; SFB_LONG],
    pub entropy: f32,
}

struct Band {
    /// The bins its edges fall in, and how far into them.
    edges: [(usize, f64); 2],
    /// `24 + 230 / f` of the upward slope, dB per Bark.
    slope: f32,
    quiet: f32,
    /// First and last bin of the stretch its flatness is taken over.
    around: (usize, usize),
    /// One over the bins in that stretch.
    narrow: f64,
    /// Least offset, dB.
    least: f32,
}

struct Model {
    bands: Vec<Band>,
    /// Per scalefactor band, its masking bands with their share of one MDCT line.
    lines: Vec<Vec<(usize, f32)>>,
    /// Per scalefactor band, its bins.
    bins: [(usize, usize); SFB_LONG],
    width: [f32; SFB_LONG],
}

/// `log2`, to 1e-6 of the result or better, in plain arithmetic: the compiler
/// can run it on several values at once, which it cannot do with a call into the
/// maths library, and every platform gives the same bits.
// `always`: part of what [`listen`] compiles twice.
#[allow(clippy::inline_always)]
#[inline(always)]
pub fn log2(x: f32) -> f32 {
    // `x = m * 2^e` with `m` around 1, and `ln m = 2 atanh((m - 1) / (m + 1))`.
    let bits = x.to_bits().wrapping_sub(0x3F35_04F3);
    let e = (bits as i32) >> 23;
    let m = f32::from_bits((bits & 0x007F_FFFF).wrapping_add(0x3F35_04F3));
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    let series = 1.0 + q * (1.0 / 3.0 + q * (0.2 + q * (1.0 / 7.0)));
    e as f32 + s * series * (2.0 * std::f32::consts::LOG2_E)
}

/// `2^x`, as [`log2`].
// `always`: part of what [`listen`] compiles twice.
#[allow(clippy::inline_always)]
#[inline(always)]
fn exp2(x: f32) -> f32 {
    let x = x.clamp(-126.0, 126.0);
    let whole = (x + 126.5) as i32 - 126;
    let f = (x - whole as f32) * std::f32::consts::LN_2;
    let power =
        1.0 + f * (1.0 + f * (0.5 + f * (1.0 / 6.0 + f * (1.0 / 24.0 + f * (1.0 / 120.0)))));
    f32::from_bits(((whole + 127) << 23) as u32) * power
}

/// The sum of `of` over `values` in eight lanes: one after another, every addition
/// would wait for the one before.
// `always`: part of what [`listen`] compiles twice.
#[allow(clippy::inline_always)]
#[inline(always)]
pub fn sum_of(values: &[f32], of: impl Fn(f32) -> f32) -> f32 {
    let mut lanes = [0f32; 8];
    let chunks = values.chunks_exact(8);
    let rest: f32 = chunks.remainder().iter().map(|&v| of(v)).sum();
    for chunk in chunks {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane += of(v);
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    ((a + e) + (b + f)) + ((c + g) + (d + h)) + rest
}

fn bark(hz: f64) -> f64 {
    7.0 * dmath::asinh(hz / 650.0)
}

fn hertz(z: f64) -> f64 {
    650.0 * dmath::sinh(z / 7.0)
}

impl Model {
    fn new(sample_rate: u32) -> Self {
        let rate = f64::from(sample_rate);
        let bin = rate / WINDOW as f64;
        let line = rate / 1152.0;
        let count = ((bark(rate / 2.0) / DZ) as usize).min(MOST_BANDS);
        let edge = |i: usize| hertz(i as f64 * DZ);
        // Bins are centred on their frequency.
        let place = |hz: f64| {
            let at = (hz / bin + 0.5).min(BINS as f64 - 1e-6);
            (at as usize, at.fract())
        };
        let bands = (0..count)
            .map(|i| {
                let z = (i as f64 + 0.5) * DZ;
                let hz = hertz(z);
                let khz = (hz / 1000.0).max(0.2);
                let quiet = 3.64 * khz.dpowf(-0.8) - 6.5 * (-0.6 * (khz - 3.3).dpowf(2.0)).dexp()
                    + 1e-3 * khz.dpowf(4.0);
                let first = place(edge(i.saturating_sub(2))).0;
                let last = place(edge((i + 3).min(count))).0;
                let last = last.max(first + 4).min(BINS - 1);
                Band {
                    edges: [place(edge(i)), place(edge(i + 1))],
                    slope: (24.0 + 230.0 / hz) as f32,
                    quiet: (f64::from(FULL_SCALE)
                        * 10f64.dpowf((quiet.min(90.0) - f64::from(FULL_SCALE_DB)) / 10.0))
                        as f32,
                    around: (first.min(last - 4), last),
                    narrow: 1.0 / (last + 1 - first.min(last - 4)) as f64,
                    least: (LOW_OFFSET
                        * ((LOW_OFFSET_END - z) / (LOW_OFFSET_END - 2.0)).clamp(0.0, 1.0))
                        as f32,
                }
            })
            .collect();
        let off = tables::sfb_long_offsets(sample_rate);
        let lines = (0..SFB_LONG)
            .map(|b| {
                let at =
                    |n: u16| ((bark((f64::from(n) + 0.5) * line) / DZ) as usize).min(count - 1);
                (at(off[b])..=at(off[b + 1] - 1))
                    .map(|i| (i, (line / (edge(i + 1) - edge(i))) as f32))
                    .collect()
            })
            .collect();
        let bins = std::array::from_fn(|b| {
            let lo = (usize::from(off[b]) * 512 / 576).max(1);
            let hi = (usize::from(off[b + 1]) * 512).div_ceil(576).min(512);
            (lo, hi.max(lo + 1))
        });
        Self {
            bands,
            lines,
            bins,
            width: std::array::from_fn(|b| f32::from(off[b + 1] - off[b])),
        }
    }

    /// The model for a sample rate, one per MPEG rate for the life of the
    /// process.
    fn get(sample_rate: u32) -> &'static Self {
        const RATES: [u32; 9] = [
            8000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000,
        ];
        static MODELS: [OnceLock<Model>; 9] = [const { OnceLock::new() }; 9];
        // Any other rate takes the nearest one's tables.
        let i = (0..9)
            .min_by_key(|&i| RATES[i].abs_diff(sample_rate))
            .unwrap_or(7);
        MODELS[i].get_or_init(|| Self::new(RATES[i]))
    }

    /// The noise each scalefactor band can hide under `power`, as spectrum power.
    // `always`: part of what [`listen`] compiles twice.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn thresholds(&self, power: &[f32; BINS]) -> [f32; SFB_LONG] {
        /// Decibels in a factor of two.
        const OCTAVE: f32 = 10.0 * std::f32::consts::LOG10_2;
        /// Excitation this far down adds nothing that counts.
        const FAINT: f32 = 1e-2;
        let n = self.bands.len();
        // Sums up to each bin, for the flatness of any stretch.
        let mut logs = [0f32; BINS];
        for (l, &p) in logs.iter_mut().zip(power) {
            *l = log2(p + 1e-9);
        }
        let mut sums = [[0f64; 2]; BINS + 1];
        let mut sum = [0f64; 2];
        for ((to, &p), &l) in sums[1..].iter_mut().zip(power).zip(&logs) {
            sum = [sum[0] + f64::from(p), sum[1] + f64::from(l)];
            *to = sum;
        }
        // Per band: what it has, and around it the mean and the mean logarithm.
        let mut octaves = [0f32; MOST_BANDS];
        let mut means = [0f32; MOST_BANDS];
        let mut mean_logs = [0f32; MOST_BANDS];
        for (i, band) in self.bands.iter().enumerate() {
            let upto = |(k, part): (usize, f64)| sums[k][0] + part * f64::from(power[k]);
            octaves[i] = (upto(band.edges[1]) - upto(band.edges[0])).max(0.0) as f32 + 1e-9;
            let (a, b) = band.around;
            means[i] = ((sums[b + 1][0] - sums[a][0]) * band.narrow) as f32 + 1e-9;
            mean_logs[i] = ((sums[b + 1][1] - sums[a][1]) * band.narrow) as f32;
        }
        for x in &mut octaves[..n] {
            *x = log2(*x);
        }
        for x in &mut means[..n] {
            *x = log2(*x);
        }
        // The exponents of what each sends out and of its upward slope, a masking
        // band a step.
        let mut source = [0f32; MOST_BANDS];
        let mut up = [0f32; MOST_BANDS];
        let full_scale = dmath::log2f(FULL_SCALE);
        for (i, band) in self.bands.iter().enumerate() {
            let flatness = OCTAVE * (mean_logs[i] - means[i]);
            let tonal = (flatness * (-1.0 / 30.0)).clamp(0.0, 1.0);
            let offset = (tonal * 14.5 + (1.0 - tonal) * 5.5).max(band.least);
            let level = OCTAVE * (octaves[i] - full_scale) + FULL_SCALE_DB;
            let slope = (band.slope - 0.2 * level).max(4.0);
            source[i] = (octaves[i] - offset * (1.0 / OCTAVE)) * ADD;
            up[i] = -slope * (DZ as f32 * ADD / OCTAVE);
        }
        let (source, up) = (&mut source[..n], &mut up[..n]);
        for x in &mut *source {
            *x = exp2(*x);
        }
        for x in &mut *up {
            *x = exp2(*x);
        }
        // Upwards every band has a slope of its own. One distance for all bands, then
        // the next: going band by band, each would read what the one before has just
        // written, half from one store and half from another, and wait for both.
        let mut heard = [0f32; MOST_BANDS];
        let mut flat = [0f32; MOST_BANDS];
        let mut left = [1f32; MOST_BANDS];
        let (heard, flat) = (&mut heard[..n], &mut flat[..n]);
        for far in 0..n {
            let reach = n - far;
            for ((h, f), ((l, s), u)) in heard[far..].iter_mut().zip(&mut flat[far..]).zip(
                left[..reach]
                    .iter_mut()
                    .zip(&source[..reach])
                    .zip(&up[..reach]),
            ) {
                *h += s * *l;
                *f += *l;
                *l *= u;
            }
            // Looking costs as much as a step does.
            if far % 4 != 3 {
                continue;
            }
            let most = left[..reach]
                .iter()
                .fold(0f32, |a, &l| if l > a { l } else { a });
            if most < FAINT {
                break;
            }
        }
        // Downwards they share one, so what is heard of all above is a factor of
        // what is heard one band up.
        let down = exp2(-27.0 * DZ as f32 * ADD / OCTAVE);
        let (mut from_above, mut flat_above) = (0f32, 0f32);
        for i in (0..n).rev() {
            heard[i] += from_above;
            flat[i] += flat_above;
            from_above = (from_above + source[i]) * down;
            flat_above = (flat_above + 1.0) * down;
        }
        let mut masked = [0f32; MOST_BANDS];
        let masked = &mut masked[..n];
        for (m, (h, f)) in masked.iter_mut().zip(heard.iter().zip(flat.iter())) {
            *m = exp2(log2(h / f) / ADD);
        }
        for (m, band) in masked.iter_mut().zip(&self.bands) {
            *m = m.max(band.quiet);
        }
        // Noise is spread evenly over a band's lines, so its least masked part
        // decides.
        std::array::from_fn(|b| {
            let least = self.lines[b]
                .iter()
                .map(|&(i, share)| masked[i] * share)
                .fold(f32::MAX, f32::min);
            least * self.width[b]
        })
    }

    /// Bits the bands need to bring `power` down to `thresholds`, roughly.
    // `always`: part of what [`listen`] compiles twice.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn entropy(&self, power: &[f32; BINS], thresholds: &[f32; SFB_LONG]) -> f32 {
        (0..SFB_LONG)
            .map(|b| {
                let (lo, hi) = self.bins[b];
                let mean = sum_of(&power[lo..hi], |p| p) / (hi - lo) as f32;
                let energy = mean * self.width[b];
                self.width[b] * log2(1.0 + energy / thresholds[b])
            })
            .sum()
    }
}

fn hann() -> &'static [f32; WINDOW] {
    static W: OnceLock<[f32; WINDOW]> = OnceLock::new();
    W.get_or_init(|| {
        std::array::from_fn(|i| {
            (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / WINDOW as f64).dcos()) as f32
        })
    })
}

/// The result of [`listen`] for one granule: left and right (mono is left), and
/// mid and side.
pub struct Granule {
    pub sides: [Hidden; 2],
    pub sum_difference: [Hidden; 2],
}

/// Judge one granule of one or two channels. `pcm` starts [`LAG`] samples before
/// the granule.
pub fn listen(pcm: [&[f32]; 2], channels: usize, sample_rate: u32) -> Granule {
    let model = Model::get(sample_rate);
    #[cfg(target_arch = "x86_64")]
    if crate::decode::isa::use_avx2() {
        // SAFETY: the CPU has AVX2. The function is safe code otherwise.
        return unsafe { judge_avx2(model, pcm, channels) };
    }
    judge::<Plain>(model, pcm, channels)
}

/// [`judge`] compiled for AVX2: the same operations in the same order, eight at a
/// time where the baseline does four.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn judge_avx2(model: &Model, pcm: [&[f32]; 2], channels: usize) -> Granule {
    judge::<super::lanes::Avx>(model, pcm, channels)
}

fn whole(x: &[f32]) -> &[f32; WINDOW] {
    x.first_chunk().expect("a window")
}

/// The power of left, right, mid and side in each bin, of left alone for one
/// channel, from the transform of left with right as its imaginary part.
#[allow(clippy::inline_always)] // see `judge_avx2`
#[inline(always)]
fn split_powers<L: Lanes>(
    re: &fft::Eights,
    im: &fft::Eights,
    channels: usize,
    power: &mut [[f32; BINS]; 4],
) {
    let (re, im) = (whole(re.as_flattened()), whole(im.as_flattened()));
    let half = L::all(0.5);
    for i in 0..=WINDOW / 16 {
        // Bin `k` and its mirror `WINDOW - k`: the eight from `WINDOW - k - 7` on,
        // backwards. Bin 0 is its own.
        let mirror = |x: &[f32; WINDOW]| {
            if i == 0 {
                let mut m = [x[0]; 8];
                m[1..].copy_from_slice(&x[WINDOW - 7..]);
                m[1..].reverse();
                L::load(&m)
            } else {
                fft::eight::<L>(x, WINDOW - 7 - 8 * i).reversed()
            }
        };
        let (a, b) = (fft::eight::<L>(re, 8 * i), fft::eight::<L>(im, 8 * i));
        let (c, d) = (mirror(re), mirror(im));
        // The last eight hold one bin.
        let mut put = |to: usize, x: L| {
            if let Some(to) = power[to][8 * i..].first_chunk_mut() {
                x.store(to);
            } else {
                let mut last = [0f32; 8];
                x.store(&mut last);
                power[to][BINS - 1] = last[0];
            }
        };
        let (lr, li) = (half.mul(a.add(c)), half.mul(b.sub(d)));
        let left = lr.mul(lr).add(li.mul(li));
        put(0, left);
        if channels == 2 {
            let (rr, ri) = (half.mul(b.add(d)), half.mul(c.sub(a)));
            let right = rr.mul(rr).add(ri.mul(ri));
            put(1, right);
            let cross = lr.mul(rr).add(li.mul(ri));
            let mean = half.mul(left.add(right));
            put(2, mean.add(cross));
            put(3, mean.sub(cross).max(L::all(0.0)));
        }
    }
}

#[allow(clippy::inline_always)] // see `judge_avx2`
#[inline(always)]
fn judge<L: Lanes>(model: &Model, pcm: [&[f32]; 2], channels: usize) -> Granule {
    // Two real signals in one complex transform, taken apart by symmetry.
    let time = [
        whole(pcm[0]),
        if channels == 2 { whole(pcm[1]) } else { &[0.0; WINDOW] },
    ];
    let mut re = [[0f32; 8]; WINDOW / 8];
    let mut im = [[0f32; 8]; WINDOW / 8];
    fft::fft_fixed::<L>(time, hann(), &mut re, &mut im);
    let mut power = [[0f32; BINS]; 4];
    split_powers::<L>(&re, &im, channels, &mut power);
    let hidden = |power: &[f32; BINS], thresholds: &[f32; SFB_LONG]| Hidden {
        thresholds: thresholds.map(|t| t * TO_MDCT),
        entropy: model.entropy(power, thresholds),
    };
    let left = model.thresholds(&power[0]);
    let mut out = Granule {
        sides: [hidden(&power[0], &left), Hidden::default()],
        sum_difference: [Hidden::default(); 2],
    };
    if channels == 2 {
        let right = model.thresholds(&power[1]);
        out.sides[1] = hidden(&power[1], &right);
        // Noise in mid or side comes out of both speakers, so it has to hide
        // under the one that masks it least.
        let both = std::array::from_fn(|b| left[b].min(right[b]));
        out.sum_difference = [hidden(&power[2], &both), hidden(&power[3], &both)];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, level: f32) -> Vec<f32> {
        (0..WINDOW)
            .map(|i| level * (2.0 * std::f32::consts::PI * hz * i as f32 / 44_100.0).sin())
            .collect()
    }

    fn noise(seed: u32, level: f32) -> Vec<f32> {
        let mut s = seed;
        (0..WINDOW)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * level
            })
            .collect()
    }

    #[test]
    fn the_short_formulas_are_close_to_the_library() {
        for i in 1..20_000 {
            let x = 1e-12 * 1.004f32.powi(i.min(16_000)) * (1.0 + i as f32 * 1e-5);
            assert!(
                (log2(x) - x.log2()).abs() < 4e-6 * x.log2().abs().max(1.0),
                "{x}"
            );
            let y = (i as f32 - 10_000.0) * 0.0123;
            assert!((exp2(y) / y.exp2() - 1.0).abs() < 1e-5, "{y}");
        }
    }

    /// The copy compiled for AVX2 gives the same bits.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn wider_lanes_change_nothing() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("no AVX2 on this host, gate skipped");
            return;
        }
        for (a, b) in [
            (tone(440.0, 0.9), noise(4, 0.01)),
            (noise(8, 7.0), vec![0.0; WINDOW]),
            (noise(2, 1e-20), tone(9000.0, 1e-6)),
        ] {
            for (rate, channels) in [(44_100, 2), (8000, 2), (48_000, 1)] {
                let model = Model::get(rate);
                let plain = judge::<Plain>(model, [&a, &b], channels);
                // SAFETY: gated on AVX2 above.
                let wide = unsafe { judge_avx2(model, [&a, &b], channels) };
                let bits = |g: &Granule| -> Vec<u32> {
                    g.sides
                        .iter()
                        .chain(&g.sum_difference)
                        .flat_map(|h| {
                            h.thresholds
                                .iter()
                                .chain([&h.entropy])
                                .map(|x| x.to_bits())
                                .collect::<Vec<_>>()
                        })
                        .collect()
                };
                assert_eq!(bits(&plain), bits(&wide), "{rate} {channels}");
            }
        }
    }

    #[test]
    fn two_channels_in_one_transform_are_judged_as_they_are_alone() {
        let (a, b) = (tone(1000.0, 0.5), noise(3, 0.1));
        let both = listen([&a, &b], 2, 44_100);
        for (pcm, got) in [&a, &b].into_iter().zip(both.sides) {
            let alone = listen([pcm, pcm], 1, 44_100).sides[0];
            for (x, y) in got.thresholds.iter().zip(alone.thresholds) {
                assert!((x / y - 1.0).abs() < 0.02, "{x} against {y}");
            }
        }
    }

    /// Silence on one side leaves nothing to hide noise under there, whatever
    /// the other side plays.
    #[test]
    fn mid_and_side_hide_only_what_both_speakers_do() {
        let (loud, silent) = (noise(1, 0.5), vec![0.0; WINDOW]);
        let g = listen([&loud, &silent], 2, 44_100);
        for b in 0..SFB_LONG {
            let least = g.sides[0].thresholds[b].min(g.sides[1].thresholds[b]);
            assert_eq!(g.sum_difference[0].thresholds[b], least);
            assert_eq!(g.sum_difference[1].thresholds[b], least);
        }
    }

    #[test]
    fn a_tone_masks_more_above_it_than_below_and_less_than_noise_does() {
        let g = listen([&tone(2000.0, 0.5), &[]], 1, 44_100).sides[0].thresholds;
        // 2 kHz is in band 11 at 44.1 kHz. Three bands off, what is heard of the
        // tone is far over the threshold in quiet above it, and not below it.
        let quiet = listen([&[0.0; WINDOW], &[]], 1, 44_100).sides[0].thresholds;
        let over = |b: usize| g[b] / quiet[b];
        let peak = (0..18)
            .max_by(|&a, &b| over(a).total_cmp(&over(b)))
            .unwrap();
        assert!((10..=12).contains(&peak), "{peak}");
        assert!(over(14) > 4.0 * over(8), "{} {}", over(14), over(8));
        let n = noise(5, 0.2);
        let hidden = listen([&n, &[]], 1, 44_100).sides[0];
        assert!(hidden.entropy > 0.0 && hidden.thresholds.iter().all(|t| *t > 0.0));
    }

    /// Deep bass is heard: the threshold in quiet must not swallow it.
    #[test]
    fn deep_bass_is_not_taken_for_silence() {
        let g = listen([&tone(60.0, 0.5), &[]], 1, 44_100).sides[0];
        let energy = 0.5f32 * 0.5 / 2.0 * 576.0 * 0.5;
        assert!(g.thresholds[0] < energy * 0.02, "{}", g.thresholds[0]);
    }

    #[test]
    fn silence_and_every_rate_give_usable_numbers() {
        for rate in [
            8000, 11_025, 12_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 7,
        ] {
            for pcm in [vec![0.0; WINDOW], noise(9, 8.0)] {
                let g = listen([&pcm, &pcm], 2, rate);
                for h in g.sides.iter().chain(&g.sum_difference) {
                    assert!(h.entropy.is_finite() && h.entropy >= 0.0);
                    assert!(h.thresholds.iter().all(|t| t.is_finite() && *t > 0.0));
                }
            }
        }
    }
}
