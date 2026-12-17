//! Vorbis audio-packet assembly.
//!
//! Inverts lewton's decode path step for step: window + forward MDCT → a fitted floor-1
//! spectral envelope ([`super::floor`], brick 3) → forward channel coupling → rate-distortion
//! residue-2 partition/classify/cascade-VQ (brick 4) → the packet bitstream. Brick 5 adds the
//! perceptual (masking-driven) bit allocation on top of the `LAMBDA` / floor-scale knobs.

use crate::kernels;
use crate::simd::with_avx;
use crate::{Error, Result};

use super::mdct::{mdct_forward, window_bounds, window_for};
use super::setup::{Codebook, Floor, Mapping, Residue, SetupTables};
use super::{floor, psy, BitWriter};

/// Long-block size (mode 1) and its output hop (n/2), and the short-block size (mode 0).
const LONG: usize = 2048;
const HOP: usize = LONG / 2; // 1024 — one "long period" of PCM output
const SHORT: usize = 256;

/// Lines that share a limit for merging the channels.
const STEREO_STEP: usize = 16;

/// vorbis `ilog`.
fn ilog(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Residue-class shortlist half-width: `2·W+1` classes trialed around the energy-predicted centre
/// (plus class 0, always a candidate) instead of trialing all classifications. **Default 3** — a
/// PEAQ-validated speed/quality operating point (2.3× faster classify; ΔODG ≤ 0.03 vs trialing all
/// 10, i.e. perceptually neutral, on the CC0/PD music corpus at q 0.6–0.8). A large value (e.g.
/// `VORBIS_CLASS_WINDOW=100`) restores the exhaustive RD baseline; smaller trades quality for speed.
fn class_window() -> usize {
    use std::sync::OnceLock;
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("VORBIS_CLASS_WINDOW")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3)
    })
}

/// Predict the residue class whose typical energy matches a partition of residual energy `energy`
/// (linear scale). Fitted to the codebook-determined class energy ladder (medians ≈ 0.47·dB−2.3
/// classes, monotone in energy); the shortlist window absorbs the residual + `lambda` dependence.
fn predict_class(energy: f32, nclasses: usize) -> usize {
    let db = 10.0 * (energy + 1e-20).log10();
    (0.47 * db - 2.3).round().clamp(0.0, (nclasses - 1) as f32) as usize
}

/// Forward channel coupling: given the two per-channel residues `(m_out, a_out)` that
/// the decoder must reconstruct, return the encoded `(m, a)`. Exact inverse of lewton's
/// `inverse_couple` (verified in tests).
#[inline(always)]
fn forward_couple(m_out: f32, a_out: f32) -> (f32, f32) {
    if m_out > 0.0 {
        if a_out < m_out {
            (m_out, m_out - a_out)
        } else {
            (a_out, m_out - a_out)
        }
    } else if a_out > m_out {
        (m_out, a_out - m_out)
    } else {
        (a_out, a_out - m_out)
    }
}

with_avx!(
    /// [`forward_couple`] over two channels, in place.
    fn couple = couple_body(m_row: &mut [f32], a_row: &mut [f32])
);

#[inline(always)]
fn couple_body(m_row: &mut [f32], a_row: &mut [f32]) {
    for (m, a) in m_row.iter_mut().zip(a_row) {
        (*m, *a) = forward_couple(*m, *a);
    }
}

with_avx!(
    /// Give the lines of two channels that are both under `limit` one value in both: the mean of
    /// their magnitudes, with the sign of their sum. Their angle is then zero, and free to code.
    fn merge_faint = merge_faint_body(left: &mut [f32], right: &mut [f32], limit: f32)
);

#[inline(always)]
fn merge_faint_body(left: &mut [f32], right: &mut [f32], limit: f32) {
    for (l, r) in left.iter_mut().zip(right) {
        let faint = l.abs().max(r.abs()) < limit;
        let same = ((l.abs() + r.abs()) * 0.5).copysign(*l + *r);
        (*l, *r) = if faint { (same, same) } else { (*l, *r) };
    }
}

/// Write the codeword for entry `e` of `book`. Errors if the entry is unused (length 0).
fn write_entry(bw: &mut BitWriter, book: &Codebook, e: u32) -> Result<()> {
    let (cw, len) = book.encode(e);
    if len == 0 {
        return Err(Error::invalid(
            "vorbis encode: tried to emit an unused codebook entry",
        ));
    }
    bw.write(cw, len as u32);
    Ok(())
}

/// Rate-distortion cost (`distortion + λ·bits`) of coding `seg` with the cascade `books`, or
/// `None` once it is certain not to be below `best`. `least_bits` is the least the cascade can
/// take (every codeword the shortest of its book).
///
/// The trial is abandoned when the bits spent so far plus the least the rest can take, with the
/// distortion of the vectors already final, cost `best` or more. The distortion is a running sum of
/// squares in order, so a prefix of it is a partial sum of the finished one and never above it; the
/// bits are whole numbers; and rounding keeps the order of both.
///
/// `work` and `entries` are caller-owned buffers (reused across the classify trials to avoid a
/// per-trial allocation); their prior contents are overwritten. `entries` receives the codebook
/// entries chosen, pass by pass, which is what the emitter writes if this class wins.
fn cascade_cost(
    seg: &[f32],
    books: &[i16; 8],
    codebooks: &[Codebook],
    lambda: f32,
    (mut least_bits, best): (u32, f32),
    work: &mut Vec<f32>,
    entries: &mut Vec<u32>,
) -> Option<f32> {
    work.clear();
    work.extend_from_slice(seg);
    entries.clear();
    let mut distortion = 0.0f32;
    let mut passes = books.iter().filter(|&&b| b >= 0).peekable();
    while let Some(&b) = passes.next() {
        let book = &codebooks[b as usize];
        let last = passes.peek().is_none();
        let dim = usize::from(book.dimensions);
        let rows = book
            .vq
            .as_ref()
            .expect("residue book must have a VQ lookup");
        let mut vectors = work.chunks_exact_mut(dim);
        for x in &mut vectors {
            let e = book.quantize_vector(x, lambda) as usize;
            entries.push(e as u32);
            least_bits += u32::from(book.lengths[e] - book.min_len);
            for (x, u) in x.iter_mut().zip(&rows[e * dim..(e + 1) * dim]) {
                *x -= u;
                if last {
                    distortion += *x * *x;
                }
            }
            if distortion + lambda * least_bits as f32 >= best {
                return None;
            }
        }
        if last {
            for x in vectors.into_remainder() {
                distortion += *x * *x;
            }
        }
    }
    let cost = distortion + lambda * least_bits as f32;
    (cost < best).then_some(cost)
}

/// Encode a residue-2 submap: interleave the channel vectors, partition, classify each
/// partition by rate-distortion, then emit classifications + cascade VQ in lewton's exact order.
fn encode_residue2(
    bw: &mut BitWriter,
    resid: &Residue,
    codebooks: &[Codebook],
    channels: &[Vec<f32>],
    m: usize,
    lambda: f32,
) -> Result<()> {
    let ch = channels.len();
    let begin = (resid.begin as usize).min(ch * m);
    let end = (resid.end as usize).min(ch * m);
    // Interleave the lines the residue covers: v[ch*i + j] = channel j at bin i.
    let lines = end.div_ceil(ch);
    let mut v = Vec::with_capacity(lines * ch);
    if let [left, right] = channels {
        v.resize(lines * ch, 0.0);
        kernels::interleave(&left[..lines], &right[..lines], &mut v);
    } else {
        v.extend((0..lines).flat_map(|i| channels.iter().map(move |chan| chan[i])));
    }

    let psize = resid.partition_size as usize;
    let n_to_read = end - begin;
    let partitions = n_to_read / psize;
    if partitions == 0 {
        return Ok(());
    }
    let classbook = &codebooks[resid.classbook as usize];
    let cpw = classbook.dimensions as usize;
    let nclasses = resid.classifications as u32;

    // 1. Classify each partition by rate-distortion: min (distortion + λ·bits).
    #[cfg(test)]
    let _tc = std::time::Instant::now();
    let nclasses_us = resid.classifications as usize;
    let window = class_window();
    let mut classes = vec![0u8; partitions];
    let mut work = Vec::with_capacity(psize);
    // The winning trials' codebook entries, partition after partition, each in pass order; and
    // where the next pass of each partition starts.
    let mut chosen: Vec<u32> = Vec::with_capacity(v.len());
    let mut next = vec![0u32; partitions];
    let (mut trial, mut winner) = (Vec::with_capacity(3 * psize), Vec::with_capacity(3 * psize));
    // Per class, two bounds that rule a trial out before it is run.
    // - The peak below which every book of its cascade returns the all-zero vector: the class then
    //   leaves the partition as it is and pays bits for it, so class 0 cannot lose.
    // - The least rate its cascade can cost, with every codeword the shortest of its book. The cost
    //   of a trial is that rate or more plus a distortion that is never negative, and rounding
    //   keeps the order of both, so it cannot come out below.
    let bounds: Vec<(f32, u32)> = resid
        .books
        .iter()
        .map(|books| {
            let (mut radius, mut bits) = (f32::INFINITY, 0u32);
            for &b in books.iter().filter(|&&b| b >= 0) {
                let book = &codebooks[b as usize];
                radius = radius.min(book.zero_radius);
                let vectors = psize / usize::from(book.dimensions).max(1);
                bits += vectors as u32 * u32::from(book.min_len);
            }
            (radius, bits)
        })
        .collect();
    // Above this energy some line is outside every radius, so the peak need not be looked for.
    let widest = bounds.iter().skip(1).fold(0.0f32, |a, b| a.max(b.0));
    let peak_matters = psize as f32 * widest * widest * 1.01;
    for (p, cl) in classes.iter_mut().enumerate() {
        let seg = &v[begin + p * psize..begin + (p + 1) * psize];
        // Class 0 has no books: its RD cost is exactly the partition residual energy (0 bits).
        let energy: f32 = seg.iter().map(|x| x * x).sum();
        // Magnitudes order as their bit patterns do, and an integer maximum vectorizes.
        let peak = if energy < peak_matters {
            let bits = seg.iter().map(|x| x.abs().to_bits() as i32).max();
            f32::from_bits(bits.unwrap_or(0) as u32)
        } else {
            f32::INFINITY
        };
        let mut best_c = 0usize;
        let mut best_cost = energy;
        // Which non-zero classes to trial: all of them (byte-identical RD baseline), or a window
        // around the energy-predicted class (the shortlist speed lever).
        let (lo, hi) = if window >= nclasses_us {
            (1, nclasses_us - 1)
        } else {
            let center = predict_class(energy, nclasses_us);
            (
                center.saturating_sub(window).max(1),
                (center + window).min(nclasses_us - 1),
            )
        };
        let trials = bounds.iter().enumerate().take(hi + 1).skip(lo);
        for (c, &(radius, least_bits)) in trials {
            if peak < radius || best_cost <= lambda * least_bits as f32 {
                continue;
            }
            let limits = (least_bits, best_cost);
            let books = &resid.books[c];
            if let Some(cost) =
                cascade_cost(seg, books, codebooks, lambda, limits, &mut work, &mut trial)
            {
                best_cost = cost;
                best_c = c;
                std::mem::swap(&mut trial, &mut winner);
            }
        }
        *cl = best_c as u8;
        next[p] = chosen.len() as u32;
        if best_c != 0 {
            chosen.extend_from_slice(&winner);
        }
        #[cfg(test)]
        if classdump::ON.load(std::sync::atomic::Ordering::Relaxed) {
            classdump::DATA.lock().unwrap().push((energy, best_c as u8));
        }
    }
    #[cfg(test)]
    prof::CLASSIFY_NS.fetch_add(
        _tc.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );

    // 2. Emit — exactly mirroring residue_packet_decode_inner's pass/partition order.
    #[cfg(test)]
    let _te = std::time::Instant::now();
    for pass in 0..8 {
        let mut pc = 0;
        while pc < partitions {
            if pass == 0 {
                // One classbook word covers `cpw` partitions (base-`nclasses` digits,
                // most-significant first). Pad past the end with class 0.
                let mut entry = 0u32;
                for i in 0..cpw {
                    let c = if pc + i < partitions {
                        classes[pc + i] as u32
                    } else {
                        0
                    };
                    entry = entry * nclasses + c;
                }
                write_entry(bw, classbook, entry)?;
            }
            for _ in 0..cpw {
                if pc >= partitions {
                    break;
                }
                let c = classes[pc] as usize;
                let book = resid.books[c][pass];
                if book >= 0 {
                    let book = &codebooks[book as usize];
                    let from = next[pc] as usize;
                    let to = from + psize / usize::from(book.dimensions);
                    for &e in &chosen[from..to] {
                        write_entry(bw, book, e)?;
                    }
                    next[pc] = to as u32;
                }
                pc += 1;
            }
        }
    }
    #[cfg(test)]
    prof::EMIT_NS.fetch_add(
        _te.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    Ok(())
}

/// Test-only phase counters for profiling the residue coder (the encode hot path).
#[cfg(test)]
pub(crate) mod prof {
    use std::sync::atomic::AtomicU64;
    pub static MDCT_NS: AtomicU64 = AtomicU64::new(0);
    pub static FLOOR_NS: AtomicU64 = AtomicU64::new(0);
    pub static CLASSIFY_NS: AtomicU64 = AtomicU64::new(0);
    pub static EMIT_NS: AtomicU64 = AtomicU64::new(0);
}

/// Test-only collector: `(partition residual energy, RD-chosen class)` pairs, for studying how
/// well energy predicts the class (the premise of an energy-bucket class shortlist).
#[cfg(test)]
pub(crate) mod classdump {
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;
    pub static ON: AtomicBool = AtomicBool::new(false);
    pub static DATA: Mutex<Vec<(f32, u8)>> = Mutex::new(Vec::new());
}

/// Encode one long block (mode 1, n=2048) for all channels into a Vorbis audio packet.
/// `ch_blocks[c]` is the raw (un-windowed) 2048-sample block for channel `c`. `quality` in
/// [0, 1] drives the masking threshold + residue rate-distortion `lambda`.
pub fn encode_long_packet(
    setup: &SetupTables,
    ch_blocks: &[Vec<f32>],
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<u8>> {
    let mode_idx = setup
        .modes
        .iter()
        .position(|m| m.blockflag)
        .ok_or_else(|| Error::invalid("vorbis encode: no long-block mode"))?;
    encode_block(setup, ch_blocks, mode_idx, true, true, sample_rate, quality)
}

/// [`encode_long_packet`] from blocks borrowed out of the stream's buffers.
pub(crate) fn encode_long_packet_from(
    setup: &SetupTables,
    ch_blocks: &[&[f32]],
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<u8>> {
    let mode_idx = setup
        .modes
        .iter()
        .position(|m| m.blockflag)
        .ok_or_else(|| Error::invalid("vorbis encode: no long-block mode"))?;
    encode_block_from(setup, ch_blocks, mode_idx, true, true, sample_rate, quality)
}

/// Encode one block of any size/mode for all channels into a Vorbis audio packet. `mode_idx`
/// selects long (blockflag) or short; `prev_long`/`next_long` are the neighbour sizes, driving the
/// long block's transition window + its emitted window flags (short blocks are always symmetric and
/// emit no flags). `ch_blocks[c]` is the raw block of `1<<blocksize` samples for channel `c`.
pub fn encode_block(
    setup: &SetupTables,
    ch_blocks: &[Vec<f32>],
    mode_idx: usize,
    prev_long: bool,
    next_long: bool,
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<u8>> {
    let blocks: Vec<&[f32]> = ch_blocks.iter().map(Vec::as_slice).collect();
    encode_block_from(
        setup,
        &blocks,
        mode_idx,
        prev_long,
        next_long,
        sample_rate,
        quality,
    )
}

/// [`encode_block`] from borrowed blocks: the window is applied on the way out of them, so a block
/// is never copied first.
fn encode_block_from(
    setup: &SetupTables,
    ch_blocks: &[&[f32]],
    mode_idx: usize,
    prev_long: bool,
    next_long: bool,
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<u8>> {
    let mode = &setup.modes[mode_idx];
    let mapping: &Mapping = &setup.mappings[mode.mapping as usize];
    let n = ch_blocks[0].len();
    let m = n / 2;
    let window = window_for(n, prev_long, next_long);
    let channels = ch_blocks.len();

    // Window + forward MDCT per channel.
    #[cfg(test)]
    let _tm = std::time::Instant::now();
    let mut spectra = Vec::with_capacity(channels);
    let mut windowed = vec![0.0f32; n];
    for block in ch_blocks {
        kernels::multiply(block, &window, &mut windowed);
        spectra.push(mdct_forward(&windowed));
    }
    #[cfg(test)]
    prof::MDCT_NS.fetch_add(
        _tm.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );

    // Bitstream header.
    let mut bw = BitWriter::new();
    bw.write(0, 1); // audio packet
    let mode_bits = ilog(setup.modes.len() as u32 - 1);
    bw.write(mode_idx as u32, mode_bits);
    if mode.blockflag {
        bw.write(prev_long as u32, 1); // previous window flag (1 = prev is long)
        bw.write(next_long as u32, 1); // next window flag (1 = next is long)
    }

    // Per-channel floor-1: fit the floor to the masking threshold, emit its bits, then
    // residue = spectrum / floor curve.
    #[cfg(test)]
    let _tf = std::time::Instant::now();
    for (c, spectrum) in spectra.iter_mut().enumerate() {
        let submap = mapping.mux[c] as usize;
        let floor_cfg = &setup.floors[mapping.submap_floors[submap] as usize];
        let Floor::One(fl) = floor_cfg else {
            return Err(Error::invalid("vorbis encode: expected floor type 1"));
        };
        let target = psy::masking_curve(spectrum, sample_rate, quality);
        let curve = floor::fit_and_encode_floor(&mut bw, &target, fl, &setup.codebooks, m)?;
        // The curve is made of table gains, all positive, so every line has a quotient.
        kernels::divide(spectrum, &curve);
    }
    let mut residue = spectra;
    #[cfg(test)]
    prof::FLOOR_NS.fetch_add(
        _tf.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );

    // Forward channel coupling (in order; decode inverse-couples in reverse).
    for &(mag, angle) in &mapping.coupling {
        let (mag, angle) = (mag as usize, angle as usize);
        // Borrow the two distinct channel rows simultaneously (mag != angle per spec).
        let (left, right) = residue.split_at_mut(mag.max(angle));
        let (m_row, a_row) = if mag < angle {
            (&mut left[mag], &mut right[0])
        } else {
            (&mut right[0], &mut left[angle])
        };
        // Faint lines carry little of the stereo image, but their angles cost as much to code as
        // the lines themselves.
        let rows = m_row.chunks_mut(STEREO_STEP);
        for (i, (l, r)) in rows.zip(a_row.chunks_mut(STEREO_STEP)).enumerate() {
            let hz = (i * STEREO_STEP) as f32 * sample_rate as f32 / n as f32;
            merge_faint(l, r, psy::stereo_limit(hz, quality));
        }
        couple(m_row, a_row);
    }

    // Residue per submap (q4 has a single submap covering all channels).
    let resid = &setup.residues[mapping.submap_residues[0] as usize];
    let lambda = psy::lambda_for_quality(quality);
    encode_residue2(&mut bw, resid, &setup.codebooks, &residue, m, lambda)?;

    Ok(bw.into_bytes())
}

/// Transient-detection attack ratio: a 128-sample sub-block whose energy jumps by more than this
/// factor over the previous one marks the long period for a short-block run. `VORBIS_TRANSIENT`
/// overrides it; a huge value disables block switching (all long blocks).
fn transient_ratio() -> f32 {
    use std::sync::OnceLock;
    static R: OnceLock<f32> = OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("VORBIS_TRANSIENT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6.0)
    })
}

/// Flag each `HOP`-sample long period that contains a transient attack (a sudden energy rise in a
/// 128-sample sub-block vs the preceding one, summed over channels) — those periods are coded with
/// short blocks to time-localize the attack and avoid pre-echo.
fn detect_transients(channels: &[Vec<f32>], total: usize) -> Vec<bool> {
    let ratio = transient_ratio();
    let nsub = total.div_ceil(SHORT / 2); // 128-sample sub-blocks
    let mut sub_e = vec![0.0f32; nsub + 1];
    for ch in channels {
        for (s, &x) in ch.iter().enumerate() {
            sub_e[s / (SHORT / 2)] += x * x;
        }
    }
    let peak = sub_e.iter().fold(0.0f32, |a, &e| a.max(e));
    let floor = peak * 1e-3; // ignore attacks in near-silence
    let n_periods = total.div_ceil(HOP);
    let mut out = vec![false; n_periods];
    for (p, o) in out.iter_mut().enumerate() {
        let base = p * (HOP / (SHORT / 2)); // 8 sub-blocks per period
        for k in 0..(HOP / (SHORT / 2)) {
            let i = base + k;
            if i == 0 || i >= nsub {
                continue;
            }
            if sub_e[i] > ratio * (sub_e[i - 1] + 1e-9) && sub_e[i] > floor {
                *o = true;
            }
        }
    }
    out
}

/// Encode a whole multi-channel signal into Vorbis audio packets **with block switching**: long
/// blocks by default, a short-block run bracketed by long start/stop transition blocks over each
/// transient period. Returns one packet per block. Positions follow lewton's window geometry
/// ([`window_bounds`]) via an output cursor, so the packets overlap-add to the original PCM.
pub fn encode_stream_bs(
    setup: &SetupTables,
    channels: &[Vec<f32>],
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<Vec<u8>>> {
    let total = channels[0].len();
    let long_mode = setup
        .modes
        .iter()
        .position(|m| m.blockflag)
        .ok_or_else(|| Error::invalid("vorbis encode: no long-block mode"))?;
    let short_mode = setup
        .modes
        .iter()
        .position(|m| !m.blockflag)
        .ok_or_else(|| Error::invalid("vorbis encode: no short-block mode"))?;
    let trans = detect_transients(channels, total);
    let n_periods = total.div_ceil(HOP);

    // Build the block-size sequence (true = long). A transient period becomes a short-block run
    // bracketed by a long start (→short) and long stop (short→): [L, S×8, L], spanning 3 periods.
    let mut sizes: Vec<bool> = Vec::new();
    let mut p = 0;
    while p < n_periods {
        // Trigger one period early so the short run covers the attack, not the long-start's tail.
        let transient_soon =
            trans.get(p + 1).copied().unwrap_or(false) || trans.get(p).copied().unwrap_or(false);
        if transient_soon && p + 3 <= n_periods {
            sizes.push(true); // long start
            sizes.resize(sizes.len() + 8, false); // short run (8 shorts = one long period)
            sizes.push(true); // long stop
            p += 3;
        } else {
            sizes.push(true);
            p += 1;
        }
    }

    // Encode each block at its cursor-driven position.
    let mut packets = Vec::with_capacity(sizes.len());
    let mut cursor: i64 = 0;
    for i in 0..sizes.len() {
        let is_long = sizes[i];
        let prev_long = if i == 0 { true } else { sizes[i - 1] };
        let next_long = if i + 1 == sizes.len() {
            true
        } else {
            sizes[i + 1]
        };
        let (n, mode_idx) = if is_long {
            (LONG, long_mode)
        } else {
            (SHORT, short_mode)
        };
        let (lws, rws) = window_bounds(n, prev_long, next_long);
        let pos = cursor - lws as i64;
        let ch_blocks: Vec<Vec<f32>> = channels
            .iter()
            .map(|ch| {
                (0..n)
                    .map(|k| {
                        let s = pos + k as i64;
                        if s >= 0 && (s as usize) < total {
                            ch[s as usize]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        packets.push(encode_block(
            setup,
            &ch_blocks,
            mode_idx,
            prev_long,
            next_long,
            sample_rate,
            quality,
        )?);
        cursor += (rws - lws) as i64;
    }
    Ok(packets)
}

#[cfg(test)]
mod tests {
    use super::super::setup::{parse_setup, SETUP_Q4_STEREO};
    use super::super::{
        write_comment_header, write_ident_header, BITRATE_NOMINAL, BS0_LOG2, BS1_LOG2,
    };
    use super::*;

    // --- Minimal Ogg pager (test-only, for the ffmpeg cross-decoder check) ---

    fn ogg_crc(data: &[u8]) -> u32 {
        // Ogg's CRC-32: poly 0x04c11db7, init 0, no reflection, no final xor.
        let mut crc: u32 = 0;
        for &b in data {
            crc ^= (b as u32) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04c1_1db7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    fn ogg_page(serial: u32, seq: u32, granule: i64, htype: u8, packet: &[u8]) -> Vec<u8> {
        let mut segs = Vec::new();
        let mut l = packet.len();
        while l >= 255 {
            segs.push(255u8);
            l -= 255;
        }
        segs.push(l as u8);
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS");
        page.push(0); // version
        page.push(htype);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
        page.push(segs.len() as u8);
        page.extend_from_slice(&segs);
        page.extend_from_slice(packet);
        let crc = ogg_crc(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    /// Build a complete `.ogg` from the 3 headers + audio packets (one packet per page).
    fn build_ogg(headers: &[Vec<u8>], audio: &[Vec<u8>]) -> Vec<u8> {
        let serial = 0xC0FFEE;
        let mut out = Vec::new();
        let mut seq = 0u32;
        // ident on its own BOS page, then comment + setup.
        out.extend(ogg_page(serial, seq, 0, 0x02, &headers[0]));
        seq += 1;
        out.extend(ogg_page(serial, seq, 0, 0x00, &headers[1]));
        seq += 1;
        out.extend(ogg_page(serial, seq, 0, 0x00, &headers[2]));
        seq += 1;
        let mut granule: i64 = 0;
        for (i, pkt) in audio.iter().enumerate() {
            let last = i + 1 == audio.len();
            granule += 1024; // long-block hop
            let htype = if last { 0x04 } else { 0x00 };
            out.extend(ogg_page(serial, seq, granule, htype, pkt));
            seq += 1;
        }
        out
    }

    /// Opt-in: writes a `.ogg` of our encoder's output to `$VORBIS_OGG_OUT` for external
    /// (ffmpeg) validation. Ignored by default (no external dependency in CI).
    #[test]
    #[ignore]
    fn emit_ogg_for_ffmpeg() {
        let Ok(path) = std::env::var("VORBIS_OGG_OUT") else {
            return;
        };
        let setup = parse_setup(SETUP_Q4_STEREO, 2).unwrap();
        let headers = vec![
            write_ident_header(2, 44_100, BS0_LOG2, BS1_LOG2, BITRATE_NOMINAL),
            write_comment_header("remade_ffmpeg_rs", &[]),
            SETUP_Q4_STEREO.to_vec(),
        ];
        let n = 2048usize;
        let hop = n / 2;
        let total = n * 20;
        let signal: Vec<Vec<f32>> = (0..2)
            .map(|ch| {
                (0..total)
                    .map(|i| {
                        let f = if ch == 0 { 0.02 } else { 0.023 };
                        0.5 * (f * i as f32).sin()
                    })
                    .collect()
            })
            .collect();
        let mut audio = Vec::new();
        let mut pos = 0;
        while pos + n <= total {
            let blocks: Vec<Vec<f32>> =
                (0..2).map(|ch| signal[ch][pos..pos + n].to_vec()).collect();
            audio.push(encode_long_packet(&setup, &blocks, 44_100, 0.5).unwrap());
            pos += hop;
        }
        let ogg = build_ogg(&headers, &audio);
        std::fs::write(&path, &ogg).unwrap();
        eprintln!("wrote {} bytes to {path}", ogg.len());
    }

    /// Opt-in: profile the residue coder — classify vs emit vs the rest.
    #[test]
    #[ignore]
    fn profile_residue() {
        use std::sync::atomic::Ordering::Relaxed;
        let setup = parse_setup(SETUP_Q4_STEREO, 2).unwrap();
        let n = 2048usize;
        let hop = n / 2;
        let total = n * 80;
        let sig: Vec<Vec<f32>> = (0..2)
            .map(|ch| {
                (0..total)
                    .map(|i| {
                        let t = i as f32;
                        let mut s = 0.0f32;
                        for k in 1..64 {
                            s += 0.5 / (k as f32).sqrt()
                                * (0.02 * k as f32 * t + ch as f32 + 1.3 * k as f32).sin();
                        }
                        s * 0.1
                    })
                    .collect()
            })
            .collect();
        prof::MDCT_NS.store(0, Relaxed);
        prof::FLOOR_NS.store(0, Relaxed);
        prof::CLASSIFY_NS.store(0, Relaxed);
        prof::EMIT_NS.store(0, Relaxed);
        let t0 = std::time::Instant::now();
        let (mut pos, mut nblk) = (0usize, 0usize);
        while pos + n <= total {
            let blocks: Vec<Vec<f32>> = (0..2).map(|c| sig[c][pos..pos + n].to_vec()).collect();
            encode_long_packet(&setup, &blocks, 44_100, 0.6).unwrap();
            pos += hop;
            nblk += 1;
        }
        let tot = t0.elapsed().as_secs_f64();
        let md = prof::MDCT_NS.load(Relaxed) as f64 / 1e9;
        let fl = prof::FLOOR_NS.load(Relaxed) as f64 / 1e9;
        let cl = prof::CLASSIFY_NS.load(Relaxed) as f64 / 1e9;
        let em = prof::EMIT_NS.load(Relaxed) as f64 / 1e9;
        eprintln!(
            "PROFILE {nblk} blocks {tot:.3}s | mdct {md:.3}s ({:.0}%) | floor+psy {fl:.3}s ({:.0}%) | classify {cl:.3}s ({:.0}%) | emit {em:.3}s ({:.0}%)",
            100.0 * md / tot,
            100.0 * fl / tot,
            100.0 * cl / tot,
            100.0 * em / tot
        );
    }

    #[test]
    fn forward_couple_inverts_lewton() {
        // lewton's inverse_couple, verbatim.
        fn inverse_couple(m: f32, a: f32) -> (f32, f32) {
            if m > 0.0 {
                if a > 0.0 {
                    (m, m - a)
                } else {
                    (m + a, m)
                }
            } else if a > 0.0 {
                (m, m + a)
            } else {
                (m - a, m)
            }
        }
        for &m in &[-3.0f32, -1.0, 0.0, 2.0, 5.0] {
            for &a in &[-4.0f32, -2.0, 0.0, 1.0, 6.0] {
                let (cm, ca) = forward_couple(m, a);
                let (rm, ra) = inverse_couple(cm, ca);
                assert!(
                    (rm - m).abs() < 1e-4 && (ra - a).abs() < 1e-4,
                    "m={m} a={a}"
                );
            }
        }
    }

    /// Average audio-packet size (bytes) for a stereo signal at a given quality.
    fn avg_packet_bytes(setup: &SetupTables, sig: &[Vec<f32>], q: f32) -> usize {
        let n = 2048usize;
        let hop = n / 2;
        let total = sig[0].len();
        let (mut bytes, mut pkts, mut pos) = (0usize, 0usize, 0usize);
        while pos + n <= total {
            let blocks: Vec<Vec<f32>> = (0..sig.len())
                .map(|c| sig[c][pos..pos + n].to_vec())
                .collect();
            bytes += encode_long_packet(setup, &blocks, 44_100, q).unwrap().len();
            pkts += 1;
            pos += hop;
        }
        bytes / pkts.max(1)
    }

    /// Coupling must compress correlated stereo well below decorrelated stereo (the angle
    /// channel vanishes for L=R).
    #[test]
    fn coupling_compresses_correlated_stereo() {
        let setup = parse_setup(SETUP_Q4_STEREO, 2).unwrap();
        let n = 2048usize;
        let total = n * 6;
        let broadband = |seed: f32| -> Vec<f32> {
            (0..total)
                .map(|i| {
                    let t = i as f32;
                    let mut s = 0.0f32;
                    for k in 1..120 {
                        s += 0.5 / (k as f32).sqrt()
                            * (0.02 * k as f32 * t + seed * k as f32 * (k as f32 + 1.0)).sin();
                    }
                    s * 0.1
                })
                .collect()
        };
        let l = broadband(1.3);
        let r = broadband(2.7);
        // High quality: below it the channels of faint lines are merged, whatever they hold.
        let cor = avg_packet_bytes(&setup, &[l.clone(), l.clone()], 0.8);
        let dec = avg_packet_bytes(&setup, &[l, r], 0.8);
        assert!(
            dec as f32 > cor as f32 * 1.2,
            "coupling should compress correlated stereo: correlated={cor} decorrelated={dec}"
        );
    }

    #[test]
    fn only_faint_lines_lose_their_angle() {
        let mut left = [0.5, -0.5, 0.2, -2.5, 3.0, 0.0];
        let mut right = [0.3, -0.1, -0.6, 2.0, 0.1, 0.0];
        merge_faint(&mut left, &mut right, 2.6);
        assert_eq!(left, [0.4, -0.3, -0.4, -2.25, 3.0, 0.0]);
        assert_eq!(right, [0.4, -0.3, -0.4, -2.25, 0.1, 0.0]);
    }

    /// Minimal WAV reader (PCM s16) → (sample_rate, channels, interleaved f32).
    fn read_wav(path: &str) -> (u32, usize, Vec<f32>) {
        let d = std::fs::read(path).unwrap();
        let rate = u32::from_le_bytes([d[24], d[25], d[26], d[27]]);
        let channels = u16::from_le_bytes([d[22], d[23]]) as usize;
        // Find the "data" chunk.
        let mut i = 12;
        while &d[i..i + 4] != b"data" {
            let sz = u32::from_le_bytes([d[i + 4], d[i + 5], d[i + 6], d[i + 7]]) as usize;
            i += 8 + sz;
        }
        let sz = u32::from_le_bytes([d[i + 4], d[i + 5], d[i + 6], d[i + 7]]) as usize;
        let pcm = &d[i + 8..i + 8 + sz];
        let samples = (0..pcm.len() / 2)
            .map(|k| i16::from_le_bytes([pcm[2 * k], pcm[2 * k + 1]]) as f32 / 32768.0)
            .collect();
        (rate, channels, samples)
    }

    /// Opt-in: study how well partition energy predicts the RD-chosen residue class (the premise
    /// of an energy-bucket class shortlist). Encodes `$VORBIS_WAV_IN` at `$VORBIS_Q`, then prints
    /// per-class energy ranges + a per-dB-bucket class histogram.
    #[test]
    #[ignore]
    fn dump_class_stats() {
        let Ok(inp) = std::env::var("VORBIS_WAV_IN") else {
            return;
        };
        let q: f32 = std::env::var("VORBIS_Q")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.8);
        let (rate, channels, inter) = read_wav(&inp);
        assert_eq!(channels, 2);
        let n = 2048usize;
        let hop = n / 2;
        let frames = inter.len() / channels;
        let sig: Vec<Vec<f32>> = (0..2)
            .map(|c| (0..frames).map(|i| inter[i * channels + c]).collect())
            .collect();
        let setup = parse_setup(SETUP_Q4_STEREO, 2).unwrap();
        classdump::DATA.lock().unwrap().clear();
        classdump::ON.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut pos = 0;
        while pos + n <= frames {
            let blocks: Vec<Vec<f32>> = (0..2).map(|c| sig[c][pos..pos + n].to_vec()).collect();
            encode_long_packet(&setup, &blocks, rate, q).unwrap();
            pos += hop;
        }
        classdump::ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let data = classdump::DATA.lock().unwrap();
        let total = data.len();
        eprintln!("=== {inp}  q={q}  {total} partitions ===");
        // Per-class: count + energy percentiles (dB).
        let db = |e: f32| 10.0 * (e + 1e-20).log10();
        for c in 0u8..10 {
            let mut es: Vec<f32> = data
                .iter()
                .filter(|(_, cc)| *cc == c)
                .map(|(e, _)| db(*e))
                .collect();
            if es.is_empty() {
                continue;
            }
            es.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let pct = |p: f32| es[((es.len() - 1) as f32 * p) as usize];
            eprintln!(
                "class {c}: n={:5} ({:4.1}%)  dB[p5={:6.1} p50={:6.1} p95={:6.1}]",
                es.len(),
                100.0 * es.len() as f32 / total as f32,
                pct(0.05),
                pct(0.5),
                pct(0.95)
            );
        }
        // Per-dB-bucket: which classes appear, and how concentrated.
        eprintln!("--- per-2dB-bucket class histogram ---");
        let mut buckets: std::collections::BTreeMap<i32, [u32; 10]> =
            std::collections::BTreeMap::new();
        for (e, c) in data.iter() {
            let b = (db(*e) / 2.0).floor() as i32 * 2;
            buckets.entry(b).or_default()[*c as usize] += 1;
        }
        for (b, h) in &buckets {
            let tot: u32 = h.iter().sum();
            if tot < 10 {
                continue;
            }
            // classes sorted by count desc, showing coverage of the top-3
            let mut idx: Vec<usize> = (0..10).collect();
            idx.sort_by_key(|&i| std::cmp::Reverse(h[i]));
            let top3: u32 = idx[..3].iter().map(|&i| h[i]).sum();
            let shown: Vec<String> = idx
                .iter()
                .filter(|&&i| h[i] > 0)
                .map(|&i| format!("{i}:{:.0}%", 100.0 * h[i] as f32 / tot as f32))
                .collect();
            eprintln!(
                "dB {b:4}: n={tot:5}  top3cover={:4.1}%  [{}]",
                100.0 * top3 as f32 / tot as f32,
                shown.join(" ")
            );
        }
    }
}
