//! Psychoacoustic model (brick 5): a masking threshold used as the floor-1 target.
//!
//! The floor is the perceptual noise floor — quantization noise sitting at the floor is
//! ~inaudible. So instead of an energy envelope (brick 3), the floor tracks a **masking
//! threshold**: per-Bark-band energy, spread across bands (a loud tone masks its neighbours),
//! sat a tonality-dependent ratio below the spread signal, and floored at a per-frame noise
//! floor. `quality` (0 = low, 1 = high) shifts the whole threshold — lower threshold → more
//! of the spectrum rises above the floor → more residue bits → higher quality.

use crate::kernels;
use std::sync::{Arc, Mutex, PoisonError};

/// Env-tunable psychoacoustic parameters, loaded once. Defaults reproduce the shipped model, so
/// an unset environment is a no-op; the `VORBIS_*` overrides drive PEAQ-gated A/B tuning.
pub(crate) struct PsyTune {
    pub smr_base: f32,  // base signal-to-mask ratio (dB) added to every band
    pub smr_tonal: f32, // extra SMR (dB) for fully tonal bands (deeper mask → coded finer)
    pub spread_up: f32, // spreading slope (dB/Bark) toward higher bands
    pub spread_dn: f32, // spreading slope (dB/Bark) toward lower bands
    pub q_scale: f32,   // dB the quality knob shifts the threshold across [0,1]
    pub ceil: f32,      // floor ceiling as a fraction of frame peak
    pub nfloor: f32,    // noise floor as a fraction of frame peak (at DC)
    pub ath_tilt: f32,  // extra noise floor (dB, magnitude) at 22 kHz vs DC — a crude ATH: the
    // ear can't hear quiet HF, so raise the floor there and don't waste bits coding it
    pub ps_gate: f32, // point-stereo active below this quality
    pub ps_hz: f32,   // point-stereo cutoff frequency (Hz)
}

fn envf(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

pub(crate) fn tune() -> &'static PsyTune {
    use std::sync::OnceLock;
    static T: OnceLock<PsyTune> = OnceLock::new();
    T.get_or_init(|| PsyTune {
        smr_base: envf("VORBIS_SMR_BASE", 6.0),
        smr_tonal: envf("VORBIS_SMR_TONAL", 18.0),
        spread_up: envf("VORBIS_SPREAD_UP", -14.5),
        spread_dn: envf("VORBIS_SPREAD_DN", -27.0),
        q_scale: envf("VORBIS_Q_SCALE", 30.0),
        ceil: envf("VORBIS_CEIL", 2.0),
        nfloor: envf("VORBIS_NFLOOR", 1.0e-5),
        ath_tilt: envf("VORBIS_ATH_TILT", 60.0),
        ps_gate: envf("VORBIS_PS_GATE", 0.55),
        ps_hz: envf("VORBIS_PS_HZ", 5500.0),
    })
}

/// Traunmüller Hz→Bark (critical-band rate).
fn hz_to_bark(f: f32) -> f32 {
    let f = f.max(1.0);
    26.81 * f / (1960.0 + f) - 0.53
}

/// Energy spreading of a masker to a maskee `dz` Bark away: steep toward lower bands, gentle
/// upward (matches the AAC model). Slopes are tunable (`spread_up`/`spread_dn`).
fn spreading(dz: f32, t: &PsyTune) -> f32 {
    let slope_db = if dz >= 0.0 { t.spread_up } else { t.spread_dn };
    10f32.powf(slope_db * dz.abs() / 10.0)
}

/// What the model needs to know about the bands, which is the same for every block of a stream:
/// it depends on the block size, the sample rate and the quality only.
struct Bands {
    key: (usize, u32, u32),
    /// Band `b` is the bins `start[b]..start[b + 1]`; ~0.5 Bark each.
    start: Vec<usize>,
    /// Bark value of each band's centre.
    bark: Vec<f32>,
    /// How far each band's noise floor sits above the one at DC (the crude ATH), as a factor.
    ath: Vec<f32>,
    /// What to divide a band's threshold by for the lines it has: wide bands sum up more energy,
    /// but each of their lines is masked by little more.
    width: Vec<f32>,
    /// [`stereo_limit`] of every [`STEREO_STEP`] lines.
    stereo: Vec<f32>,
    /// How much of masker `j`'s energy spreads to each band: a row for every masker, filled up
    /// with zeros to whole [`kernels::ROW`]s.
    spread: Vec<f32>,
}

impl Bands {
    fn new(m: usize, sample_rate: u32, quality: f32) -> Bands {
        let t = tune();
        let bin_hz = sample_rate as f32 / (2.0 * m as f32);
        let mut start = vec![0usize];
        let mut last_bark = hz_to_bark(0.5 * bin_hz);
        for k in 1..m {
            let bark = hz_to_bark((k as f32 + 0.5) * bin_hz);
            if bark - last_bark >= 0.5 {
                start.push(k);
                last_bark = bark;
            }
        }
        start.push(m);
        // The ATH tilt only helps at LOWER rates — at high `-q` the quiet HF is actually audible and
        // must be coded, so ramp the tilt fully off by q≈0.78 (measured: win ≤ q0.7, neutral by q0.8).
        let ath = t.ath_tilt * ((0.78 - quality) / 0.10).clamp(0.0, 1.0);
        let centre = |w: &[usize]| (w[0] + w[1]) as f32 / 2.0 * bin_hz;
        // Crude ATH: raise the noise floor toward 22 kHz (∝ f²), so quiet high-frequency content
        // that sits below the raised floor isn't coded (inaudible → bits go elsewhere). Where a low
        // sample rate ends, hearing does not: 8 kHz is raised by an eighth of it, whatever the rate.
        let tilt = |fc: f32| {
            let frac = (fc / 22_050.0).clamp(0.0, 1.0);
            10f32.powf(ath * frac * frac / 20.0)
        };
        let bark: Vec<f32> = start.windows(2).map(|w| hz_to_bark(centre(w))).collect();
        let masker = |from: f32| bark.iter().map(move |to| spreading(to - from, t));
        let whole = bark.len().next_multiple_of(kernels::ROW);
        let filling = std::iter::repeat_n(0.0, whole - bark.len());
        Bands {
            key: (m, sample_rate, quality.to_bits()),
            spread: bark
                .iter()
                .flat_map(|&from| masker(from).chain(filling.clone()))
                .collect(),
            bark,
            stereo: (0..m.div_ceil(STEREO_STEP))
                .map(|i| stereo_limit((i * STEREO_STEP) as f32 * bin_hz, quality))
                .collect(),
            width: start
                .windows(2)
                .map(|w| ((w[1] - w[0]) as f32).powf(0.2))
                .collect(),
            ath: start.windows(2).map(|w| tilt(centre(w))).collect(),
            start,
        }
    }

    /// The bands for these parameters, kept from the last time they were asked for. A stream uses
    /// two (its block sizes), so a handful serves several encoders at once.
    fn get(m: usize, sample_rate: u32, quality: f32) -> Arc<Bands> {
        const KEEP: usize = 8;
        static RECENT: Mutex<Vec<Arc<Bands>>> = Mutex::new(Vec::new());
        let key = (m, sample_rate, quality.to_bits());
        // The list is only ever pushed to and popped from, so a panic elsewhere leaves it usable.
        let mut recent = RECENT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(bands) = recent.iter().find(|b| b.key == key) {
            return Arc::clone(bands);
        }
        let bands = Arc::new(Bands::new(m, sample_rate, quality));
        if recent.len() == KEEP {
            recent.remove(0);
        }
        recent.push(Arc::clone(&bands));
        bands
    }
}

/// Per-bin masking threshold (magnitude) for one channel's `m` MDCT coefficients.
/// `quality` in [0, 1] shifts the threshold (higher = lower threshold = more bits).
pub fn masking_curve(spectrum: &[f32], sample_rate: u32, quality: f32) -> Vec<f32> {
    threshold(spectrum, sample_rate, quality, 0.0)
}

/// [`masking_curve`], raised by `coarser` dB (but never over the sound itself).
pub(crate) fn threshold(
    spectrum: &[f32],
    sample_rate: u32,
    quality: f32,
    coarser: f32,
) -> Vec<f32> {
    /// Decibels in a factor of e.
    const DB: f32 = 10.0 * std::f32::consts::LOG10_E;
    let m = spectrum.len();
    let bands = Bands::get(m, sample_rate, quality);
    let band_start = &bands.start;
    let nb = bands.bark.len();

    // Per-band energy and tonality (from spectral flatness).
    let mut powers = vec![(0.0f32, 0.0f32); nb];
    kernels::powers(spectrum, band_start, &mut powers);
    let tonal = |b: usize| {
        let (sum, logsum) = powers[b];
        let cnt = (band_start[b + 1] - band_start[b]) as f32;
        // Spectral flatness in dB (geo/arith mean): ~0 = noise-like, -60 and less = tonal.
        let flatness = logsum / cnt - (sum / cnt + 1e-20).ln();
        (flatness * (DB / -60.0)).clamp(0.0, 1.0)
    };

    // Spread + threshold per band. Tonal bands get a deeper mask (coded more precisely);
    // noise-like bands a shallower one (coded coarsely). `quality` shifts it globally.
    let t = tune();
    let q_db = (quality - 0.5) * t.q_scale - coarser;
    let mut thr = vec![0.0f32; nb.next_multiple_of(kernels::ROW)];
    kernels::spread(&powers, &bands.spread, &mut thr);
    for (i, thr) in thr[..nb].iter_mut().enumerate() {
        let spread = *thr;
        // Signal-to-mask ratio (dB), clamped ≥ 0 so the threshold never rises above the
        // spread signal — the loudest content is always coded (no total dropout at low `-q`).
        let offset_db = (t.smr_base + tonal(i) * t.smr_tonal + q_db).max(0.0);
        *thr = spread * 10f32.powf(-offset_db / 10.0) / bands.width[i];
    }

    // Per-bin magnitude threshold, bounded to `[noise_floor, ceil·peak]`. The lower bound is a
    // crude ATH; the upper bound keeps the floor below the frame peak so the loudest content
    // is always coded — dense signals whose summed masking exceeds every bin don't black out.
    let peak = kernels::peak(spectrum);
    let noise_floor = peak * t.nfloor;
    let ceiling = peak * t.ceil;
    let mut out = Vec::with_capacity(m);
    for b in 0..nb {
        let nf_b = noise_floor * bands.ath[b];
        let tv = thr[b].max(0.0).sqrt().clamp(nf_b, ceiling.max(nf_b));
        out.resize(band_start[b + 1], tv);
    }
    out
}

/// Map a normalized quality `q01` in [0, 1] to the residue rate-distortion `lambda`
/// (higher quality → less rate pressure). Paired with the masking threshold's `quality`
/// shift, this gives one `-q` knob two coordinated effects.
pub fn lambda_for_quality(q01: f32) -> f32 {
    // 0.1 at q=0.5, ~0.025 at q=1, ~0.4 at q=0.
    0.1 * 2f32.powf((0.5 - q01) * 4.0)
}

/// Lines that share a limit for merging the channels.
pub(crate) const STEREO_STEP: usize = 16;

/// The [`stereo_limit`] of every [`STEREO_STEP`] lines of a block with `m`.
pub(crate) struct StereoLimits(Arc<Bands>);

impl StereoLimits {
    pub(crate) fn new(m: usize, sample_rate: u32, quality: f32) -> StereoLimits {
        StereoLimits(Bands::get(m, sample_rate, quality))
    }

    pub(crate) fn get(&self) -> &[f32] {
        &self.0.stereo
    }
}

/// How far over the floor both channels of a line can be and still be coded as one value: under the
/// floor at the bottom of the spectrum, where the ear places sounds by their phase, up to three
/// times it from 6 kHz on, and less of both at high quality.
pub(crate) fn stereo_limit(hz: f32, quality: f32) -> f32 {
    const LOW: (f32, f32) = (1000.0, 0.9);
    const HIGH: (f32, f32) = (6000.0, 3.0);
    let octaves = (hz.max(LOW.0) / LOW.0).log2() / (HIGH.0 / LOW.0).log2();
    let limit = LOW.1 + (HIGH.1 - LOW.1) * octaves.min(1.0);
    limit * (1.0 - 1.5 * (quality - 0.7)).max(0.0)
}

/// Point-stereo cutoff bin: above this frequency the coupling angle is collapsed to a point
/// (mono). Collapsing *audible* high-frequency stereo is what actually saves bits (dropping
/// already-masked content saves nothing), so it is a genuine quality/rate trade reserved for
/// **low bitrate**: active only below q 0.5 with an aggressive ~6–9 kHz cutoff, and off (full
/// stereo preserved) at normal/high quality. A no-op for correlated stereo (angle already ~0).
#[deprecated(note = "the encoder merges the channels line by line, by level")]
pub fn point_stereo_bin(quality: f32, m: usize, sample_rate: u32) -> usize {
    let t = tune();
    if quality >= t.ps_gate {
        return m; // preserve full stereo at normal/high quality
    }
    // Low bitrate: collapse audible high-frequency stereo (from ~`ps_hz`) for bits.
    let bin = (t.ps_hz * 2.0 * m as f32 / sample_rate as f32) as usize;
    bin.min(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_drops_with_quality() {
        // A tone: higher quality must not raise the threshold anywhere (→ never fewer bits).
        let mut spec = vec![0.01f32; 1024];
        spec[40] = 1.0;
        let lo = masking_curve(&spec, 44_100, 0.2);
        let hi = masking_curve(&spec, 44_100, 0.8);
        for (l, h) in lo.iter().zip(&hi) {
            assert!(*h <= *l + 1e-6, "higher quality raised the threshold");
        }
    }

    #[test]
    fn masks_near_a_loud_tone() {
        // Spreading: a loud tone lifts the threshold of its spectral neighbours above a
        // distant quiet region's.
        let mut spec = vec![1e-4f32; 1024];
        spec[200] = 1.0;
        let curve = masking_curve(&spec, 44_100, 0.5);
        assert!(curve[210] > curve[900], "no masking spread near the tone");
    }

    #[test]
    fn lambda_monotonic_in_quality() {
        assert!(lambda_for_quality(0.0) > lambda_for_quality(0.5));
        assert!(lambda_for_quality(0.5) > lambda_for_quality(1.0));
    }
}
