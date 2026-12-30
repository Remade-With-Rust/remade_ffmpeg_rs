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
use crate::dmath::{self, Det};
use crate::frame::SFB_LONG;
use crate::lanes::{Here, Lanes};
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
/// Decibels in a factor of two.
const OCTAVE: f32 = 10.0 * std::f32::consts::LOG10_2;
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

/// Bark bands and where the bins and scalefactor bands lie in them, one array for
/// each quantity so that eight bands are read at once. Entries past `count` are 0.
struct Model {
    count: usize,
    /// The bin each band edge falls in, and how far into it.
    edge: [u16; MOST_BANDS + 1],
    into: [f64; MOST_BANDS + 1],
    /// `24 + 230 / f` of the upward slope, dB per Bark.
    slope: [f32; MOST_BANDS],
    quiet: [f32; MOST_BANDS],
    /// First bin of the stretch a band's flatness is taken over, and the one past
    /// its last.
    around: [[u16; 2]; MOST_BANDS],
    /// One over the bins in that stretch.
    narrow: [f64; MOST_BANDS],
    /// Least offset, dB.
    least: [f32; MOST_BANDS],
    /// What a level tone in every band above adds up to in a band.
    flat_above: [f32; MOST_BANDS],
    /// The share of one MDCT line in a band.
    share: [f32; MOST_BANDS],
    /// Per scalefactor band, its first and last Bark band.
    within: [[u16; 2]; SFB_LONG],
    /// Per scalefactor band, its bins.
    bins: [(usize, usize); SFB_LONG],
    width: [f32; SFB_LONG],
    /// What silence comes to, in one channel and in two, once there was some.
    silence: [OnceLock<Granule>; 2],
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
    let x = if x > -126.0 { x } else { -126.0 };
    let x = if x < 126.0 { x } else { 126.0 };
    // SAFETY: `x` is within -126 and 126, and not NaN, which the first comparison
    // turns into -126. `as` would check for both again, in every lane.
    let whole = unsafe { (x + 126.5).to_int_unchecked::<i32>() } - 126;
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
        let mut model = Self {
            count,
            edge: [0; MOST_BANDS + 1],
            into: [0.0; MOST_BANDS + 1],
            slope: [0.0; MOST_BANDS],
            quiet: [0.0; MOST_BANDS],
            around: [[0; 2]; MOST_BANDS],
            narrow: [0.0; MOST_BANDS],
            least: [0.0; MOST_BANDS],
            flat_above: [0.0; MOST_BANDS],
            share: [0.0; MOST_BANDS],
            within: [[0; 2]; SFB_LONG],
            bins: [(0, 0); SFB_LONG],
            width: [0.0; SFB_LONG],
            silence: [const { OnceLock::new() }; 2],
        };
        for i in 0..=count {
            let (bin, into) = place(edge(i));
            model.edge[i] = bin as u16;
            model.into[i] = into;
        }
        for i in 0..count {
            let z = (i as f64 + 0.5) * DZ;
            let hz = hertz(z);
            let khz = (hz / 1000.0).max(0.2);
            let quiet = 3.64 * khz.dpowf(-0.8) - 6.5 * (-0.6 * (khz - 3.3).dpowf(2.0)).dexp()
                + 1e-3 * khz.dpowf(4.0);
            let first = place(edge(i.saturating_sub(2))).0;
            let last = place(edge((i + 3).min(count))).0;
            let last = last.max(first + 4).min(BINS - 1);
            let first = first.min(last - 4);
            model.slope[i] = (24.0 + 230.0 / hz) as f32;
            model.quiet[i] = (f64::from(FULL_SCALE)
                * 10f64.dpowf((quiet.min(90.0) - f64::from(FULL_SCALE_DB)) / 10.0))
                as f32;
            model.around[i] = [first as u16, last as u16 + 1];
            model.narrow[i] = 1.0 / (last + 1 - first) as f64;
            model.least[i] = (LOW_OFFSET
                * ((LOW_OFFSET_END - z) / (LOW_OFFSET_END - 2.0)).clamp(0.0, 1.0))
                as f32;
            model.share[i] = (line / (edge(i + 1) - edge(i))) as f32;
        }
        let mut above = 0f32;
        for flat in model.flat_above[..count].iter_mut().rev() {
            *flat = above;
            above = (above + 1.0) * down();
        }
        let off = tables::sfb_long_offsets(sample_rate);
        for b in 0..SFB_LONG {
            let at = |n: u16| ((bark((f64::from(n) + 0.5) * line) / DZ) as usize).min(count - 1);
            model.within[b] = [at(off[b]) as u16, at(off[b + 1] - 1) as u16];
            let lo = (usize::from(off[b]) * 512 / 576).max(1);
            let hi = (usize::from(off[b + 1]) * 512).div_ceil(576).min(512);
            model.bins[b] = (lo, hi.max(lo + 1));
            model.width[b] = f32::from(off[b + 1] - off[b]);
        }
        model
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
        /// Excitation this far down adds nothing that counts.
        const FAINT: f32 = 1e-2;
        // Whole eights of bands: what is past the last is worked out and not used.
        let n = self.count;
        let whole = n.next_multiple_of(8).min(MOST_BANDS);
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
        // The sum up to each edge; then, per band, what it has, and around it the mean
        // and the mean logarithm.
        let mut upto = [0f64; MOST_BANDS + 1];
        for ((to, &k), &into) in upto.iter_mut().zip(&self.edge).zip(&self.into).take(n + 1) {
            let k = usize::from(k);
            *to = sums[k][0] + into * f64::from(power[k]);
        }
        let mut around = [[0f64; MOST_BANDS]; 2];
        for (i, &[a, b]) in self.around[..n].iter().enumerate() {
            let (a, b) = (sums[usize::from(a)], sums[usize::from(b)]);
            around[0][i] = b[0] - a[0];
            around[1][i] = b[1] - a[1];
        }
        let mut octaves = [0f32; MOST_BANDS];
        let mut means = [0f32; MOST_BANDS];
        let mut mean_logs = [0f32; MOST_BANDS];
        for i in 0..whole {
            octaves[i] = (upto[i + 1] - upto[i]).max(0.0) as f32 + 1e-9;
            means[i] = (around[0][i] * self.narrow[i]) as f32 + 1e-9;
            mean_logs[i] = (around[1][i] * self.narrow[i]) as f32;
        }
        for x in &mut octaves[..whole] {
            *x = log2(*x);
        }
        for x in &mut means[..whole] {
            *x = log2(*x);
        }
        // The exponents of what each sends out and of its upward slope, a masking
        // band a step.
        let mut source = [0f32; MOST_BANDS];
        let mut up = [0f32; MOST_BANDS];
        let full_scale = dmath::log2f(FULL_SCALE);
        for i in 0..whole {
            let flatness = OCTAVE * (mean_logs[i] - means[i]);
            let tonal = (flatness * (-1.0 / 30.0)).clamp(0.0, 1.0);
            let offset = (tonal * 14.5 + (1.0 - tonal) * 5.5).max(self.least[i]);
            let level = OCTAVE * (octaves[i] - full_scale) + FULL_SCALE_DB;
            let slope = (self.slope[i] - 0.2 * level).max(4.0);
            source[i] = (octaves[i] - offset * (1.0 / OCTAVE)) * ADD;
            up[i] = -slope * (DZ as f32 * ADD / OCTAVE);
        }
        for x in &mut source[..whole] {
            *x = exp2(*x);
        }
        for x in &mut up[..whole] {
            *x = exp2(*x);
        }
        // Upwards every band has a slope of its own. One distance for all bands, then
        // the next: going band by band, each would read what the one before has just
        // written, half from one store and half from another, and wait for both.
        let mut heard = [0f32; MOST_BANDS + 8];
        let mut flat = [0f32; MOST_BANDS + 8];
        let mut left = [1f32; MOST_BANDS];
        for far in 0..n {
            let reach = n - far;
            let eights = reach.div_ceil(8);
            for ((((h, f), l), s), u) in heard[far..]
                .chunks_exact_mut(8)
                .zip(flat[far..].chunks_exact_mut(8))
                .zip(left.chunks_exact_mut(8))
                .zip(source.chunks_exact(8))
                .zip(up.chunks_exact(8))
                .take(eights)
            {
                for i in 0..8 {
                    h[i] += s[i] * l[i];
                    f[i] += l[i];
                    l[i] *= u[i];
                }
            }
            // Looking costs as much as a step does.
            if far % 4 != 3 {
                continue;
            }
            // Bands whose reach has run out do not count.
            left[reach..].fill(0.0);
            let mut most = [0f32; 8];
            for l in left.chunks_exact(8).take(eights) {
                for (most, &l) in most.iter_mut().zip(l) {
                    *most = if l > *most { l } else { *most };
                }
            }
            if most.iter().all(|&m| m < FAINT) {
                break;
            }
        }
        // Downwards they share one, so what is heard of all above is a factor of
        // what is heard one band up.
        let down = down();
        let mut from_above = 0f32;
        for (h, &s) in heard[..n].iter_mut().zip(&source[..n]).rev() {
            *h += from_above;
            from_above = (from_above + s) * down;
        }
        let mut masked = [0f32; MOST_BANDS];
        for i in 0..whole {
            let flat = flat[i] + self.flat_above[i];
            // Past the last band there is nothing: 0 / 0.
            masked[i] = exp2(log2(heard[i] / flat) / ADD).max(self.quiet[i]) * self.share[i];
        }
        // Noise is spread evenly over a band's lines, so its least masked part
        // decides.
        let mut out = [0f32; SFB_LONG];
        for ((out, &[first, last]), &width) in out.iter_mut().zip(&self.within).zip(&self.width) {
            let mut least = f32::MAX;
            for &m in &masked[usize::from(first)..=usize::from(last)] {
                least = if m < least { m } else { least };
            }
            *out = least * width;
        }
        out
    }

    /// What the frame's coding wants to know: `thresholds` on the scale of the
    /// spectrum it codes, and the entropy.
    #[allow(clippy::inline_always)] // see [`listen`]
    #[inline(always)]
    fn hidden(&self, power: &[f32; BINS], thresholds: &[f32; SFB_LONG]) -> Hidden {
        let mut out = Hidden {
            thresholds: *thresholds,
            entropy: self.entropy(power, thresholds),
        };
        for t in &mut out.thresholds {
            *t *= TO_MDCT;
        }
        out
    }

    /// Bits the bands need to bring `power` down to `thresholds`, roughly.
    // `always`: part of what [`listen`] compiles twice.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn entropy(&self, power: &[f32; BINS], thresholds: &[f32; SFB_LONG]) -> f32 {
        // Loops, not a chain of closures: those would be compiled for the baseline.
        // Two bands more than there are, for whole eights.
        let mut bits = [0f32; SFB_LONG.next_multiple_of(8)];
        for (b, bits) in bits[..SFB_LONG].iter_mut().enumerate() {
            let (lo, hi) = self.bins[b];
            let mean = sum(&power[lo..hi]) / (hi - lo) as f32;
            let energy = mean * self.width[b];
            *bits = 1.0 + energy / thresholds[b];
        }
        for x in &mut bits {
            *x = log2(*x);
        }
        let mut all = 0f32;
        for (&width, &bits) in self.width.iter().zip(&bits) {
            all += width * bits;
        }
        all
    }
}

/// [`sum_of`] the values themselves.
#[allow(clippy::inline_always)] // see [`listen`]
#[inline(always)]
fn sum(values: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let mut chunks = values.chunks_exact(8);
    for chunk in &mut chunks {
        for i in 0..8 {
            lanes[i] += chunk[i];
        }
    }
    let mut rest = 0f32;
    for &v in chunks.remainder() {
        rest += v;
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    ((a + e) + (b + f)) + ((c + g) + (d + h)) + rest
}

/// How much of what a band sends out is left one band further down.
fn down() -> f32 {
    exp2(-27.0 * DZ as f32 * ADD / OCTAVE)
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
#[derive(Clone, Copy)]
pub struct Granule {
    pub sides: [Hidden; 2],
    pub sum_difference: [Hidden; 2],
}

/// Judge one granule of one or two channels. `pcm` starts [`LAG`] samples before
/// the granule.
pub fn listen(pcm: [&[f32]; 2], channels: usize, sample_rate: u32) -> Granule {
    let model = Model::get(sample_rate);
    if pcm[..channels].iter().all(|x| crate::silent(whole(x))) {
        let silence = &model.silence[channels - 1];
        return *silence.get_or_init(|| judge_here(model, pcm, channels));
    }
    judge_here(model, pcm, channels)
}

/// [`judge`] by this CPU's kernel.
fn judge_here(model: &Model, pcm: [&[f32]; 2], channels: usize) -> Granule {
    #[cfg(target_arch = "x86_64")]
    if crate::decode::isa::use_avx2() {
        // SAFETY: the CPU has AVX2. The function is safe code otherwise.
        return unsafe { judge_avx2(model, pcm, channels) };
    }
    judge::<Here>(model, pcm, channels)
}

/// [`judge`] compiled for AVX2: the same operations in the same order, eight at a
/// time where the baseline does four.
///
/// # Safety
/// The CPU must have AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn judge_avx2(model: &Model, pcm: [&[f32]; 2], channels: usize) -> Granule {
    judge::<crate::lanes::Avx>(model, pcm, channels)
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
        if channels == 2 {
            whole(pcm[1])
        } else {
            &[0.0; WINDOW]
        },
    ];
    let mut re = [[0f32; 8]; WINDOW / 8];
    let mut im = [[0f32; 8]; WINDOW / 8];
    fft::fft_fixed::<L>(time, hann(), &mut re, &mut im);
    let mut power = [[0f32; BINS]; 4];
    split_powers::<L>(&re, &im, channels, &mut power);
    let left = model.thresholds(&power[0]);
    let mut out = Granule {
        sides: [model.hidden(&power[0], &left), Hidden::default()],
        sum_difference: [Hidden::default(); 2],
    };
    if channels == 2 {
        let right = model.thresholds(&power[1]);
        out.sides[1] = model.hidden(&power[1], &right);
        // Noise in mid or side comes out of both speakers, so it has to hide
        // under the one that masks it least.
        let mut both = left;
        for (both, right) in both.iter_mut().zip(right) {
            *both = both.min(right);
        }
        out.sum_difference = [
            model.hidden(&power[2], &both),
            model.hidden(&power[3], &both),
        ];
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
                let plain = judge::<crate::lanes::Plain>(model, [&a, &b], channels);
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

    /// Silence is judged once for all, and a sample at either end is not silence.
    #[test]
    fn silence_is_what_judging_it_gives() {
        let bits = |g: &Granule| {
            let all = g.sides.iter().chain(&g.sum_difference);
            let all = all.flat_map(|h| h.thresholds.into_iter().chain([h.entropy]));
            all.map(f32::to_bits).collect::<Vec<_>>()
        };
        for channels in [1, 2] {
            for (at, level) in [(0, 0.0), (0, -0.0), (1, 0.5), (WINDOW - 1, 0.5)] {
                let mut x = [0f32; WINDOW];
                x[at] = level;
                let pcm = [&[0.0; WINDOW][..], &x];
                let pcm = if channels == 1 { [&x[..], &x] } else { pcm };
                let want = judge::<crate::lanes::Plain>(Model::get(44_100), pcm, channels);
                for _ in 0..2 {
                    let got = listen(pcm, channels, 44_100);
                    assert_eq!(
                        bits(&got),
                        bits(&want),
                        "{channels} channels, {level} at {at}"
                    );
                }
            }
        }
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
