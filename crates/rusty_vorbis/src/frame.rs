//! Vorbis audio-packet assembly.
//!
//! Inverts lewton's decode path step for step: window + forward MDCT → a fitted floor-1
//! spectral envelope ([`super::floor`], brick 3) → forward channel coupling → rate-distortion
//! residue-2 partition/classify/cascade-VQ (brick 4) → the packet bitstream. Brick 5 adds the
//! perceptual (masking-driven) bit allocation on top of the `LAMBDA` / floor-scale knobs.

use std::cell::RefCell;
use std::thread::LocalKey;

use crate::kernels;
use crate::simd::{as_blocks, as_blocks_mut, with_avx};
use crate::{Error, Result};

use super::mdct::{mdct_forward, window_for};
use super::plan::{self, Block};
use super::profile::{coarser, Layout};
use super::psy::STEREO_STEP;
use super::setup::{Codebook, Floor, Mapping, Residue, SetupTables};
use super::{floor, psy, BitWriter};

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

/// What the decoder makes of a coupled pair (lewton's `inverse_couple`).
#[inline(always)]
fn inverse_couple(m: f32, a: f32) -> (f32, f32) {
    let moved = if (m > 0.0) == (a > 0.0) { m - a } else { m + a };
    if a > 0.0 {
        (m, moved)
    } else {
        (moved, m)
    }
}

with_avx!(
    /// Two channels made ready for the residue, a line at a time: lines under their limit
    /// ([`merge_faint`]) are merged; the pairs that gives go to `heard`, and coupled to `coded`.
    /// There is a limit for every [`STEREO_STEP`] lines.
    fn join = join_body(
        left: &[f32],
        right: &[f32],
        limits: &[f32],
        heard: &mut [f32],
        coded: &mut [f32]
    )
);

#[inline(always)]
fn join_body(left: &[f32], right: &[f32], limits: &[f32], heard: &mut [f32], coded: &mut [f32]) {
    let whole = left.len() / STEREO_STEP;
    let from = as_blocks::<_, STEREO_STEP>(left).iter();
    let from = from.zip(as_blocks::<_, STEREO_STEP>(right)).zip(limits);
    let to = as_blocks_mut::<_, { 2 * STEREO_STEP }>(heard).iter_mut();
    let to = to.zip(as_blocks_mut::<_, { 2 * STEREO_STEP }>(coded));
    for (((left, right), &limit), (heard, coded)) in from.zip(to) {
        let (mut l, mut r) = (*left, *right);
        merge_faint(&mut l, &mut r, limit);
        kernels::interleave_body(&l, &r, heard);
        couple(&mut l, &mut r);
        kernels::interleave_body(&l, &r, coded);
    }
    for i in whole * STEREO_STEP..left.len() {
        let (mut l, mut r) = ([left[i]], [right[i]]);
        merge_faint(&mut l, &mut r, limits[whole]);
        (heard[2 * i], heard[2 * i + 1]) = (l[0], r[0]);
        (coded[2 * i], coded[2 * i + 1]) = forward_couple(l[0], r[0]);
    }
}

/// Give the lines of two channels that are both under `limit` one value in both: the mean of their
/// magnitudes, with the sign of their sum. Their angle is then zero, and free to code.
#[inline(always)]
fn merge_faint<const N: usize>(left: &mut [f32; N], right: &mut [f32; N], limit: f32) {
    for (l, r) in left.iter_mut().zip(right) {
        let faint = l.abs().max(r.abs()) < limit;
        let same = ((l.abs() + r.abs()) * 0.5).copysign(*l + *r);
        (*l, *r) = if faint { (same, same) } else { (*l, *r) };
    }
}

/// [`forward_couple`] over two channels, in place.
#[inline(always)]
fn couple(m_row: &mut [f32; STEREO_STEP], a_row: &mut [f32; STEREO_STEP]) {
    for (m, a) in m_row.iter_mut().zip(a_row) {
        (*m, *a) = forward_couple(*m, *a);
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
/// The distortion is that of the channels as they are heard, `heard` being their lines in the place
/// of the coupled pairs in `seg`: half the squared error of both. An error in the magnitude goes
/// into both channels and one in the angle into one, which the coupled pair itself does not show.
/// Where the lines are not coupled (`heard` is `None`) it is the squared error.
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
    heard: Option<&[f32]>,
    books: &[i16; 8],
    codebooks: &[Codebook],
    lambda: f32,
    (mut least_bits, best): (u32, f32),
    (work, entries): (&mut Vec<f32>, &mut Vec<u32>),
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
        let mut at = 0;
        for x in &mut vectors {
            let e = book.quantize_vector(x, lambda) as usize;
            entries.push(e as u32);
            least_bits += u32::from(book.lengths[e] - book.min_len);
            for (x, u) in x.iter_mut().zip(&rows[e * dim..(e + 1) * dim]) {
                *x -= u;
            }
            if last {
                distortion += match heard {
                    Some(heard) => misheard(&heard[at..at + dim], &seg[at..at + dim], x),
                    None => x.iter().map(|x| x * x).sum(),
                };
                at += dim;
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

/// Half the squared error of both channels: `heard` holds the two, line by line, `seg` the coupled
/// pairs they make, and `left` what of those is not coded.
#[inline(always)]
fn misheard(heard: &[f32], seg: &[f32], left: &[f32]) -> f32 {
    let pairs = heard.chunks_exact(2).zip(seg.chunks_exact(2));
    let errors = pairs.zip(left.chunks_exact(2)).map(|((h, s), x)| {
        let (l, r) = inverse_couple(s[0] - x[0], s[1] - x[1]);
        (h[0] - l) * (h[0] - l) + (h[1] - r) * (h[1] - r)
    });
    0.5 * errors.sum::<f32>()
}

/// The least distortion a cascade that reaches up to `reach` leaves in a partition with a line of
/// magnitude `peak`. Over a magnitude line the error goes whole into one of the channels, or at
/// least that of the two that was as loud; over an angle line it is shared by the two at best, and
/// half the square of each makes a quarter. The last percent is for rounding.
fn unreached(peak: f32, reach: f32) -> f32 {
    let over = (peak - reach).max(0.0);
    0.25 * 0.99 * over * over
}

/// Encode a residue-2 submap, `v` being the channels' lines interleaved: partition, classify each
/// partition by rate-distortion, then emit classifications + cascade VQ in lewton's exact order.
/// `heard` holds the lines of the two channels before they were coupled, as pairs (nothing if they
/// are not). Returns whether anything but zeros was coded.
fn encode_residue2(
    bw: &mut BitWriter,
    resid: &Residue,
    codebooks: &[Codebook],
    v: &[f32],
    heard: &[f32],
    lambda: f32,
) -> Result<bool> {
    let begin = (resid.begin as usize).min(v.len());
    let end = (resid.end as usize).min(v.len());
    let psize = resid.partition_size as usize;
    let n_to_read = end - begin;
    let partitions = n_to_read / psize;
    if partitions == 0 {
        return Ok(false);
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
    // Per class, three bounds that rule a trial out before it is run.
    // - The peak below which every book of its cascade returns the all-zero vector: the class then
    //   leaves the partition as it is and pays bits for it, so class 0 cannot lose.
    // - The least rate its cascade can cost, with every codeword the shortest of its book. The cost
    //   of a trial is that rate or more plus a distortion that is never negative, and rounding
    //   keeps the order of both, so it cannot come out below.
    // - How far its books reach together. No line it codes is larger than that, and neither is either
    //   channel of a pair it codes, so a peak beyond it leaves an error: see `unreached`.
    let bounds: Vec<(f32, u32, f32)> = resid
        .books
        .iter()
        .map(|books| {
            let (mut radius, mut bits, mut reach) = (f32::INFINITY, 0u32, 0.0);
            for &b in books.iter().filter(|&&b| b >= 0) {
                let book = &codebooks[b as usize];
                radius = radius.min(book.zero_radius);
                reach += book.reach;
                let vectors = psize / usize::from(book.dimensions).max(1);
                bits += vectors as u32 * u32::from(book.min_len);
            }
            (radius, bits, reach)
        })
        .collect();
    let mut peaks = vec![0.0; partitions];
    kernels::peaks_of(&v[begin..], psize, &mut peaks);
    let digit_bits = classbook.digit_bits(nclasses_us);
    for p in 0..partitions {
        let seg = &v[begin + p * psize..begin + (p + 1) * psize];
        let energy: f32 = seg.iter().map(|x| x * x).sum();
        // Class 0 has no books: its RD cost is the distortion of leaving it all out (0 bits).
        let seg_heard = heard.get(begin + p * psize..begin + (p + 1) * psize);
        let left_out = match seg_heard {
            Some(heard) => 0.5 * heard.iter().map(|x| x * x).sum::<f32>(),
            None => energy,
        };
        let peak = peaks[p];
        // What the class itself costs: for the last partition of a classword that of the word, for
        // the ones before it that of their digit.
        let place = p % cpw;
        let word = |c: usize| {
            let before = classes[p - place..p].iter();
            before.fold(0, |word, &c| word * nclasses_us + usize::from(c)) * nclasses_us + c
        };
        let class_bits = |c: usize| match place {
            0 if cpw > 1 => digit_bits[c],
            place if place + 1 < cpw => 0.0,
            _ => match classbook.lengths[word(c)] {
                0 => f32::INFINITY,
                bits => f32::from(bits),
            },
        };
        let mut best_c = 0usize;
        let mut best_cost = left_out + lambda * class_bits(0);
        // Which non-zero classes to trial: those up to `window` away from the energy-predicted one,
        // the closest first, so that a good one is there early to abandon the others by.
        let center = predict_class(energy, nclasses_us);
        let nearest = (0..=2 * window.min(nclasses_us)).filter_map(|i| match i % 2 {
            0 => Some(center + i / 2),
            _ => center.checked_sub(i / 2 + 1),
        });
        for c in nearest.filter(|c| (1..nclasses_us).contains(c)) {
            let (radius, least_bits, reach) = bounds[c];
            let class_cost = lambda * class_bits(c);
            let best = best_cost - class_cost;
            let least = lambda * least_bits as f32;
            let hopeless = peak > reach && best <= unreached(peak, reach) + least;
            if peak < radius || best <= least || hopeless {
                continue;
            }
            let limits = (least_bits, best);
            let books = &resid.books[c];
            let buffers = (&mut work, &mut trial);
            let cost = cascade_cost(seg, seg_heard, books, codebooks, lambda, limits, buffers);
            if let Some(cost) = cost {
                best_cost = cost + class_cost;
                best_c = c;
                std::mem::swap(&mut trial, &mut winner);
            }
        }
        classes[p] = best_c as u8;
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
    Ok(classes.iter().any(|&c| c != 0))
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
    let mode_idx = mode_for(setup, true)?;
    encode_block(setup, ch_blocks, mode_idx, true, true, sample_rate, quality)
}

/// The index of the mode for long (or short) blocks; a setup with one size has one mode.
fn mode_for(setup: &SetupTables, long: bool) -> Result<usize> {
    let long = long && setup.sizes.short != setup.sizes.long;
    let found = setup.modes.iter().position(|m| m.blockflag == long);
    found.ok_or_else(|| Error::invalid("vorbis encode: the setup lacks a block size"))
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
        (prev_long, next_long),
        sample_rate,
        quality,
        0.0,
    )
}

thread_local! {
    static WINDOWED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static CODED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static HEARD: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Run `f` on the first `n` values of a thread's buffer, which hold whatever was left there. A
/// buffer of its own for every block would have to be cleared, only to be written over.
fn scratch<R>(
    buffer: &'static LocalKey<RefCell<Vec<f32>>>,
    n: usize,
    f: impl FnOnce(&mut [f32]) -> R,
) -> R {
    buffer.with_borrow_mut(|buffer| {
        if buffer.len() < n {
            buffer.resize(n, 0.0);
        }
        f(&mut buffer[..n])
    })
}

/// [`encode_block`] from borrowed blocks: the window is applied on the way out of them, so a block
/// is never copied first. The noise is let up by `coarser` dB over what `quality` gives.
fn encode_block_from(
    setup: &SetupTables,
    ch_blocks: &[&[f32]],
    mode_idx: usize,
    shape: (bool, bool),
    sample_rate: u32,
    quality: f32,
    coarser: f32,
) -> Result<Vec<u8>> {
    let bw = packet_header(setup, mode_idx, shape);
    let settings = (sample_rate, quality, coarser);
    let mut split = 0;
    let coded = encode_group(setup, ch_blocks, mode_idx, shape, settings, bw, &mut split)?;
    let mut bw = match coded {
        (bw, true) => return Ok(bw.into_bytes()),
        // Nothing but zeros, whatever the floors: say so with a clear bit in place of each.
        _ => packet_header(setup, mode_idx, shape),
    };
    for _ in ch_blocks {
        bw.write(0, 1);
    }
    Ok(bw.into_bytes())
}

/// What an audio packet starts with.
fn packet_header(
    setup: &SetupTables,
    mode_idx: usize,
    (prev_long, next_long): (bool, bool),
) -> BitWriter {
    let mut bw = BitWriter::new();
    bw.write(0, 1); // audio packet
    let mode_bits = ilog(setup.modes.len() as u32 - 1);
    bw.write(mode_idx as u32, mode_bits);
    if setup.modes[mode_idx].blockflag {
        bw.write(prev_long as u32, 1); // previous window flag (1 = prev is long)
        bw.write(next_long as u32, 1); // next window flag (1 = next is long)
    }
    bw
}

/// Encode one block of the channels `setup` is for after what is in `bw`: the floors, and from bit
/// `split` on the residue. Returns whether it has anything but zeros.
fn encode_group(
    setup: &SetupTables,
    ch_blocks: &[&[f32]],
    mode_idx: usize,
    (prev_long, next_long): (bool, bool),
    (sample_rate, quality, coarser): (u32, f32, f32),
    mut bw: BitWriter,
    split: &mut usize,
) -> Result<(BitWriter, bool)> {
    let mode = &setup.modes[mode_idx];
    let mapping: &Mapping = &setup.mappings[mode.mapping as usize];
    let n = ch_blocks[0].len();
    let m = n / 2;
    let window = window_for(n, setup.sizes.short, prev_long, next_long);
    let channels = ch_blocks.len();

    // Window + forward MDCT per channel.
    #[cfg(test)]
    let _tm = std::time::Instant::now();
    let mut spectra = Vec::with_capacity(channels);
    scratch(&WINDOWED, n, |windowed| {
        for block in ch_blocks {
            kernels::multiply(block, &window, windowed);
            spectra.push(mdct_forward(windowed));
        }
    });
    #[cfg(test)]
    prof::MDCT_NS.fetch_add(
        _tm.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );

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
        let target = psy::threshold(spectrum, sample_rate, quality, coarser);
        let curve = floor::fit_and_encode_floor(&mut bw, &target, fl, &setup.codebooks, m)?;
        // The curve is made of table gains, all positive, so every line has a quotient.
        kernels::divide(spectrum, &curve);
    }
    *split = bw.bit_len();
    let mut residue = spectra;
    #[cfg(test)]
    prof::FLOOR_NS.fetch_add(
        _tf.elapsed().as_nanos() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );

    // Residue per submap (q4 has a single submap covering all channels). Only the lines it covers
    // are looked at.
    let resid = &setup.residues[mapping.submap_residues[0] as usize];
    let lines = (resid.end as usize).min(channels * m).div_ceil(channels);
    let lambda = psy::lambda_for_quality(quality);
    let books = &setup.codebooks;
    let all = lines * channels;
    let something = if let ([left, right], [(0, 1)]) = (&residue[..], &mapping.coupling[..]) {
        // Faint lines carry little of the stereo image, but their angles cost as much to code as
        // the lines themselves: they are merged on the way.
        let limits = psy::StereoLimits::new(m, sample_rate, quality);
        let (left, right) = (&left[..lines], &right[..lines]);
        scratch(&CODED, all, |coded| {
            scratch(&HEARD, all, |heard| {
                join(left, right, limits.get(), heard, coded);
                encode_residue2(&mut bw, resid, books, coded, heard, lambda)
            })
        })?
    } else {
        // Forward channel coupling (in order; decode inverse-couples in reverse).
        for &(mag, angle) in &mapping.coupling {
            let mut mag_row = std::mem::take(&mut residue[mag as usize]);
            for (m, a) in mag_row.iter_mut().zip(&mut residue[angle as usize]) {
                (*m, *a) = forward_couple(*m, *a);
            }
            residue[mag as usize] = mag_row;
        }
        scratch(&CODED, all, |coded| {
            for (c, row) in residue.iter().enumerate() {
                let row = row[..lines].iter();
                row.zip(coded[c..].iter_mut().step_by(channels))
                    .for_each(|(&x, out)| *out = x);
            }
            encode_residue2(&mut bw, resid, books, coded, &[], lambda)
        })?
    };
    Ok((bw, something))
}

/// Encode one block of a planned stream, whatever its channels.
pub(crate) fn encode_layout(
    layout: &Layout,
    channels: &[Vec<f32>],
    block: &Block,
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<u8>> {
    let setup = &layout.tables;
    if !layout.one_by_one {
        let quality = quality - coarser(channels.len(), sample_rate);
        return encode_planned(setup, channels, block, sample_rate, quality);
    }
    let shape = (block.prev_long, block.next_long);
    let mode = mode_for(setup, block.long)?;
    let settings = (
        sample_rate,
        quality - coarser(1, sample_rate),
        block.coarser,
    );
    // Every channel by itself: its floor, and its residue from `split` on.
    let mut coded = Vec::with_capacity(channels.len());
    for channel in channels {
        let mut split = 0;
        let (bw, something) = with_blocks(setup, [channel].into_iter(), block, |blocks| {
            let bw = BitWriter::new();
            encode_group(setup, blocks, mode, shape, settings, bw, &mut split)
        })?;
        let all = bw.bit_len();
        coded.push(something.then(|| (bw.into_bytes(), split, all)));
    }
    // The floors come first, then the residues.
    let mut bw = packet_header(setup, mode, shape);
    for channel in &coded {
        match channel {
            Some((bytes, split, _)) => bw.copy(bytes, 0, *split),
            None => bw.write(0, 1), // silent
        }
    }
    for (bytes, split, all) in coded.iter().flatten() {
        bw.copy(bytes, *split, *all);
    }
    Ok(bw.into_bytes())
}

/// Encode one block of a planned stream; samples past the end are silence.
pub(crate) fn encode_planned(
    setup: &SetupTables,
    channels: &[Vec<f32>],
    block: &Block,
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<u8>> {
    let shape = (block.prev_long, block.next_long);
    let mode = mode_for(setup, block.long)?;
    with_blocks(setup, channels.iter(), block, |blocks| {
        encode_block_from(
            setup,
            blocks,
            mode,
            shape,
            sample_rate,
            quality,
            block.coarser,
        )
    })
}

/// Run `f` on the samples of `channels` under the window of `block`.
fn with_blocks<'a, R>(
    setup: &SetupTables,
    channels: impl Iterator<Item = &'a Vec<f32>> + Clone,
    block: &Block,
    f: impl FnOnce(&[&[f32]]) -> R,
) -> R {
    let sizes = setup.sizes;
    let n = if block.long { sizes.long } else { sizes.short };
    let padded: Vec<Vec<f32>>;
    let whole = channels.clone().all(|c| block.at + n <= c.len());
    let blocks: Vec<&[f32]> = if whole {
        channels.map(|c| &c[block.at..][..n]).collect()
    } else {
        let cut = |c: &Vec<f32>| {
            let mut samples = c.get(block.at..).unwrap_or(&[]).to_vec();
            samples.truncate(n);
            samples.resize(n, 0.0);
            samples
        };
        padded = channels.map(cut).collect();
        padded.iter().map(Vec::as_slice).collect()
    };
    f(&blocks)
}

/// Encode a whole multi-channel signal into Vorbis audio packets **with block switching**: long
/// blocks, and short ones where the sound starts suddenly. Returns one packet per block; they
/// overlap-add to the original from half a long block on. [`crate::VorbisEncoder`] does this to its
/// input with as many samples put before it, on all cores.
pub fn encode_stream_bs(
    setup: &SetupTables,
    channels: &[Vec<f32>],
    sample_rate: u32,
    quality: f32,
) -> Result<Vec<Vec<u8>>> {
    plan::plan(channels, setup.sizes, sample_rate)
        .iter()
        .map(|block| encode_planned(setup, channels, block, sample_rate, quality))
        .collect()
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
        fn lewton(m: f32, a: f32) -> (f32, f32) {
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
                assert_eq!((rm, ra), lewton(cm, ca));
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

    /// [`join`] is the three steps one after the other, and only faint lines lose their angle.
    #[test]
    fn join_merges_couples_and_interleaves() {
        let mut seed = 7u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            match seed >> 29 {
                0 => 0.0,
                1 => -0.0,
                _ => (seed as i32 >> 8) as f32 / (1 << 21) as f32,
            }
        };
        for n in [1usize, 7, 16, 100, 112, 880] {
            let left: Vec<f32> = (0..n).map(|_| noise()).collect();
            let right: Vec<f32> = (0..n).map(|_| noise()).collect();
            let limits: Vec<f32> = (0..n.div_ceil(STEREO_STEP))
                .map(|i| i as f32 * 0.5)
                .collect();
            let (mut heard, mut coded) = (vec![9.0; 2 * n], vec![9.0; 2 * n]);
            join(&left, &right, &limits, &mut heard, &mut coded);
            for i in 0..n {
                let (l, r) = (left[i], right[i]);
                let same = ((l.abs() + r.abs()) * 0.5).copysign(l + r);
                let faint = l.abs().max(r.abs()) < limits[i / STEREO_STEP];
                let want = if faint { (same, same) } else { (l, r) };
                assert_eq!((heard[2 * i], heard[2 * i + 1]), want);
                let (m, a) = forward_couple(want.0, want.1);
                assert_eq!((coded[2 * i], coded[2 * i + 1]), (m, a));
            }
        }
    }

    /// No trial of a class costs less than the bound that rules it out, whatever the partition.
    #[test]
    fn cascades_cannot_beat_their_bound() {
        let setup = parse_setup(SETUP_Q4_STEREO, 2).unwrap();
        let resid = &setup.residues[1];
        let mut seed = 11u32;
        let mut noise = |size: f32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 >> 8) as f32 / (1 << 23) as f32 * size
        };
        let (mut work, mut entries) = (Vec::new(), Vec::new());
        for round in 0..300 {
            let mut heard = [0.0; 32];
            heard.fill_with(|| noise([0.7, 1.5, 4.0, 12.0, 40.0][round % 5]));
            heard[round % 32] *= 3.0;
            let mut seg = heard;
            for pair in seg.chunks_exact_mut(2) {
                (pair[0], pair[1]) = forward_couple(pair[0], pair[1]);
            }
            let peak = seg.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            for books in &resid.books[1..] {
                let used = books.iter().filter(|&&b| b >= 0);
                let reach = used.map(|&b| setup.codebooks[b as usize].reach).sum();
                for heard in [Some(&heard[..]), None] {
                    let buffers = (&mut work, &mut entries);
                    let limits = (0, f32::INFINITY);
                    let cost =
                        cascade_cost(&seg, heard, books, &setup.codebooks, 0.0, limits, buffers);
                    assert!(cost.unwrap() >= unreached(peak, reach));
                }
            }
        }
    }

    /// Silence takes no floors: one byte a packet, and the decoder agrees that it is silent.
    #[test]
    fn silent_blocks_are_a_byte() {
        let setup = parse_setup(SETUP_Q4_STEREO, 2).unwrap();
        let packets = encode_stream_bs(&setup, &[vec![0.0; 9000], vec![0.0; 9000]], 44_100, 0.6);
        assert!(packets.unwrap().iter().all(|p| p.len() == 1));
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
