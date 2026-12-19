use super::dmath::Det;
use crate::frame::SFB_LONG;
use std::sync::OnceLock;

const N_FFT: usize = 1024;
const BINS: usize = N_FFT / 2 + 1;
const WIDTH_BARK: f64 = 0.34;
const RATES: [u32; 9] = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000];
const OFFSETS: [f64; 9] = [
    1.0, 0.79433, 0.63096, 0.63096, 0.63096, 0.63096, 0.63096, 0.25119, 0.11749,
];
const NEAR: [i32; 9] = [2, 2, 2, 1, 1, 1, 0, 0, -1];
const NEAR_BOOST: [f64; 10] = [
    1.333_52 * 1.333_52,
    1.358_79 * 1.358_79,
    1.384_54 * 1.384_54,
    1.394_97 * 1.394_97,
    1.405_48 * 1.405_48,
    1.3537 * 1.3537,
    1.303_82 * 1.303_82,
    1.223_21 * 1.223_21,
    1.147_58 * 1.147_58,
    1.0,
];

struct Model {
    first: Vec<usize>,
    lines: Vec<usize>,
    spread: Vec<Vec<(usize, f64)>>,
    floor: Vec<f64>,
    band_end: [usize; SFB_LONG],
    band_weight: [f64; SFB_LONG],
}

fn bark(hz: f64) -> f64 {
    let khz = hz.max(0.0) * 0.001;
    13.0 * (0.76 * khz).datan() + 3.5 * (khz * khz / 56.25).datan()
}

fn spreading(dz: f64) -> f64 {
    let x = if dz >= 0.0 { dz * 3.0 } else { dz * 1.5 };
    let bump = if (0.5..=2.5).contains(&x) {
        let t = x - 0.5;
        8.0 * (t * t - 2.0 * t)
    } else {
        0.0
    };
    let y = x + 0.474;
    let level = 15.811_389 + 7.5 * y - 17.5 * (1.0 + y * y).sqrt();
    if level <= -60.0 {
        return 0.0;
    }
    ((bump + level) * std::f64::consts::LN_10 / 10.0).dexp() / 0.660_919_3
}

fn build(sample_rate: u32) -> Model {
    let per_bin = f64::from(sample_rate) / N_FFT as f64;
    let mut first = Vec::new();
    let mut lines = Vec::new();
    let mut part_of = [0usize; BINS];
    let mut j = 0usize;
    while j < BINS {
        let start = bark(per_bin * j as f64);
        let mut end = j;
        while end < BINS && bark(per_bin * end as f64) - start < WIDTH_BARK {
            end += 1;
        }
        let end = end.max(j + 1);
        for p in part_of.iter_mut().take(end).skip(j) {
            *p = first.len();
        }
        first.push(j);
        lines.push(end - j);
        j = end;
    }
    let parts = first.len();
    let centre: Vec<f64> = (0..parts)
        .map(|p| {
            0.5 * (bark(per_bin * first[p] as f64)
                + bark(per_bin * (first[p] + lines[p] - 1) as f64))
        })
        .collect();
    let width: Vec<f64> = (0..parts)
        .map(|p| {
            bark(per_bin * (first[p] as f64 + lines[p] as f64 - 0.5))
                - bark(per_bin * (first[p] as f64 - 0.5))
        })
        .collect();
    let spread = (0..parts)
        .map(|i| {
            (0..parts)
                .filter_map(|k| {
                    let v = spreading(centre[i] - centre[k]) * width[k];
                    (v > 0.0).then_some((k, v))
                })
                .collect()
        })
        .collect();
    let floor = (0..parts)
        .map(|p| {
            let mut x = 20.0 * (centre[p] / 10.0 - 1.0);
            if x > 6.0 {
                x = 30.0;
            }
            x = x.max(-2.0);
            if sample_rate < 44_000 {
                x = 30.0;
            }
            ((x - 8.0) * std::f64::consts::LN_10 / 10.0).dexp() * lines[p] as f64
        })
        .collect();
    let offsets = crate::tables::sfb_long_offsets(sample_rate);
    let per_line = f64::from(sample_rate) / 1152.0;
    let ratio = N_FFT as f64 / 1152.0;
    let mut band_end = [0usize; SFB_LONG];
    let mut band_weight = [1.0f64; SFB_LONG];
    for b in 0..SFB_LONG {
        let end = f64::from(offsets[b + 1]);
        let bin = ((0.5 + ratio * (end - 0.5)).floor() as usize).min(BINS - 1);
        let p = part_of[bin];
        band_end[b] = p;
        let lo = per_bin * first[p] as f64;
        let hi = per_bin * (first[p] + lines[p]) as f64;
        band_weight[b] = ((per_line * end - lo) / (hi - lo)).clamp(0.0, 1.0);
    }
    Model {
        first,
        lines,
        spread,
        floor,
        band_end,
        band_weight,
    }
}

fn model(sample_rate: u32) -> Option<&'static Model> {
    static MODELS: [OnceLock<Model>; 9] = [const { OnceLock::new() }; 9];
    let i = RATES.iter().position(|&r| r == sample_rate)?;
    Some(MODELS[i].get_or_init(|| build(sample_rate)))
}

fn add(m1: f64, m2: f64, distance: i32, near: i32) -> f64 {
    let (m1, m2) = (m1.max(0.0), m2.max(0.0));
    if m1 <= 0.0 {
        return m2;
    }
    if m2 <= 0.0 {
        return m1;
    }
    let ratio = if m2 > m1 { m2 / m1 } else { m1 / m2 };
    if distance.abs() <= near {
        if ratio >= 3.651_741_272_548_377 {
            return m1 + m2;
        }
        let i = ((ratio.dlog10() * 16.0) as usize).min(9);
        return (m1 + m2) * NEAR_BOOST[i];
    }
    if ratio < 31.622_776_601_683_793 {
        return m1 + m2;
    }
    m1.max(m2)
}

fn knob_db(name: &str) -> f64 {
    super::knob(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

pub fn thresholds(power: &[f32], sample_rate: u32) -> Option<[f32; SFB_LONG]> {
    static LEVEL: OnceLock<f64> = OnceLock::new();
    static HIGH: OnceLock<f64> = OnceLock::new();
    let m = model(sample_rate)?;
    let level =
        *LEVEL.get_or_init(|| (-knob_db("MP3_PART_DB") * std::f64::consts::LN_10 / 10.0).dexp());
    let high =
        *HIGH.get_or_init(|| (-knob_db("MP3_PART_HIGH") * std::f64::consts::LN_10 / 10.0).dexp());
    let offsets = crate::tables::sfb_long_offsets(sample_rate);
    let parts = m.first.len();
    let mut energy = vec![0f64; parts];
    let mut peak = vec![0f64; parts];
    let mut mean = vec![0f64; parts];
    for p in 0..parts {
        for k in m.first[p]..m.first[p] + m.lines[p] {
            let e = f64::from(power.get(k).copied().unwrap_or(0.0));
            energy[p] += e;
            peak[p] = peak[p].max(e);
        }
        mean[p] = energy[p] / m.lines[p] as f64;
    }
    let index: Vec<usize> = (0..parts)
        .map(|p| {
            let lo = p.saturating_sub(1);
            let hi = (p + 1).min(parts - 1);
            let span = hi - lo + 1;
            let avg: f64 = mean[lo..=hi].iter().sum();
            if avg <= 0.0 {
                return 0;
            }
            let top = peak[lo..=hi].iter().copied().fold(0.0, f64::max);
            let count: usize = m.lines[lo..=hi].iter().sum();
            let a = 20.0 * (top * span as f64 - avg) / (avg * (count.max(2) - 1) as f64);
            (a.max(0.0) as usize).min(8)
        })
        .collect();
    let mut thr = vec![0f64; parts];
    for b in 0..parts {
        let near = NEAR[index[b]];
        let mut masked = 0f64;
        let (mut sum, mut n) = (0usize, 0usize);
        for &(k, s) in &m.spread[b] {
            sum += index[k];
            n += 1;
            let x = s * energy[k] * OFFSETS[index[k]];
            masked = add(masked, x, k as i32 - b as i32, near);
        }
        let avg_offset = OFFSETS[((1 + 2 * sum) / (2 * n.max(1))).min(8)] * 0.5;
        masked *= avg_offset;
        thr[b] = masked.min(peak[b] * m.floor[b] * avg_offset);
    }
    let mut out = [0f32; SFB_LONG];
    let mut p = 0usize;
    let mut t = 0f64;
    for b in 0..SFB_LONG {
        let end = m.band_end[b].min(parts);
        while p < end {
            t += thr[p];
            p += 1;
        }
        if p >= parts {
            out[b] = t.max(1e-20) as f32;
            t = 0.0;
            continue;
        }
        let w = m.band_weight[b];
        out[b] = (t + w * thr[p]).max(1e-20) as f32;
        t = (1.0 - w) * thr[p];
        p += 1;
    }
    for (b, o) in out.iter_mut().enumerate() {
        let centre =
            (f64::from(offsets[b]) + f64::from(offsets[b + 1])) * 0.5 * f64::from(sample_rate)
                / 1152.0;
        let gain = if centre > 4500.0 { level * high } else { level };
        *o = (f64::from(*o) * gain).max(1e-20) as f32;
    }
    Some(out)
}
