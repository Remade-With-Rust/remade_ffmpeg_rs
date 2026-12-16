//! Residue decode (Vorbis I §8), straight into the channel spectra.
//!
//! Semantics follow lewton 0.10.2's `residue_packet_decode_inner`: the
//! begin/end limits are clamped to the vector size (the corrected spec), the
//! classification words are read in pass 0, end of packet ends the residue
//! decode normally (everything decoded so far is kept), and in formats 1/2 a
//! codebook vector that would run past the end of the channel vector ends that
//! partition. Residue 2 decodes into one interleaved vector and is
//! de-interleaved into the channels afterwards.

use super::bits::BitReader;
use super::header::{Codebook, Residue};
use super::prof;

/// The packet is undecodable (classbook with zero dimensions).
pub(crate) struct BadPacket;

/// Add one partition of format 1/2 VQ vectors of a book with dimension `D`,
/// which divides `v.len()`, the partition size. Returns `true` on end of packet.
///
/// The only form real streams take. While the packet has bits for the longest
/// codewords the partition could hold, its end needs no check per codeword; the
/// bit reader is a local copy that stays in registers for the whole partition.
#[inline(always)]
fn partition_whole<const D: usize>(book: &Codebook, br: &mut BitReader, v: &mut [f32]) -> bool {
    if br.bits_left() >= v.len() / D * book.max_len as usize {
        partition_vectors::<D, false>(book, br, v)
    } else {
        partition_vectors::<D, true>(book, br, v)
    }
}

#[inline(always)]
fn partition_vectors<const D: usize, const CHECK_END: bool>(
    book: &Codebook,
    br: &mut BitReader,
    v: &mut [f32],
) -> bool {
    let mut r = *br;
    let first = book.first_level();
    let rows = as_rows::<D>(&book.vq);
    for dst in v.chunks_exact_mut(D) {
        let e = book.decode_with(first, &mut r) as usize;
        prof::count(prof::EV_CODEWORDS, 1);
        prof::count(prof::EV_SCALARS, D as u64);
        if CHECK_END && r.eop() {
            *br = r;
            return true;
        }
        add_row(dst.try_into().expect("a chunk"), &rows[e]);
    }
    *br = r;
    false
}

/// `vq` as rows of `D` (a remainder, which no book has, is left out).
#[inline(always)]
fn as_rows<const D: usize>(vq: &[f32]) -> &[[f32; D]] {
    // SAFETY: `[f32; D]` has the layout of `D` consecutive `f32`, and the rows
    // cover at most `vq.len()` of them.
    unsafe { std::slice::from_raw_parts(vq.as_ptr().cast(), vq.len() / D) }
}

#[inline(always)]
fn add_row<const D: usize>(dst: &mut [f32; D], row: &[f32; D]) {
    #[cfg(target_arch = "x86_64")]
    if D == 2 {
        use std::arch::x86_64::*;
        // SSE2 is part of x86-64. The compiler sums a pair as two scalars and
        // glues them together in an integer register.
        // SAFETY: both arrays are `D == 2` floats, the eight bytes each access
        // covers.
        unsafe {
            let a = _mm_loadl_epi64(dst.as_ptr().cast());
            let b = _mm_loadl_epi64(row.as_ptr().cast());
            let sum = _mm_add_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b));
            _mm_storel_epi64(dst.as_mut_ptr().cast(), _mm_castps_si128(sum));
        }
        return;
    }
    // Summed by value: the compiler then needs no proof that the two are apart,
    // and adds four lanes at a time.
    let (a, b) = (*dst, *row);
    *dst = std::array::from_fn(|k| a[k] + b[k]);
}

/// The general form of [`partition_whole`] (lewton semantics): the last vector
/// may spill past the partition into the rest of the channel vector `v`, or end
/// the partition.
fn partition_spill(book: &Codebook, br: &mut BitReader, v: &mut [f32], psize: usize) -> bool {
    let dim = book.dim;
    let mut i = 0;
    while i < psize {
        let e = book.decode(br);
        prof::count(prof::EV_CODEWORDS, 1);
        prof::count(prof::EV_SCALARS, dim as u64);
        if br.eop() {
            return true;
        }
        let Some(dst) = v.get_mut(i..i + dim) else {
            break;
        };
        for (d, s) in dst.iter_mut().zip(book.row(e)) {
            *d += *s;
        }
        i += dim;
    }
    false
}

/// Format 0: vector `i` scatters with stride `psize / dim`.
#[inline]
fn partition_0(book: &Codebook, br: &mut BitReader, v: &mut [f32], psize: usize) -> bool {
    let dim = book.dim;
    let step = psize / dim;
    for i in 0..step {
        let e = book.decode(br);
        if br.eop() {
            return true;
        }
        for (j, &s) in book.row(e).iter().enumerate() {
            v[i + j * step] += s;
        }
    }
    false
}

/// How a partition is read, settled when the setup header is parsed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Path {
    /// The class has no book in this pass.
    Skip,
    /// The book has no codewords: the residue ends here.
    Unusable,
    /// Formats 1 and 2 with a book dimension that divides the partition.
    Dim1,
    Dim2,
    Dim4,
    /// What libvorbis uses for 5.1.
    Dim5,
    Dim8,
    /// Formats 1 and 2, any other dimension.
    Spill,
    /// Format 0.
    Scatter,
}

/// One pass of one classification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    pub book: u8,
    pub path: Path,
}

/// One classification.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Class {
    /// Bit `p` is set when pass `p` has a book.
    pub cascade: u8,
    pub steps: [Step; 8],
}

impl Class {
    /// No book in any pass.
    pub const SILENT: Class = Class {
        cascade: 0,
        steps: [Step {
            book: 0,
            path: Path::Skip,
        }; 8],
    };
}

impl Step {
    /// `book`: index into `books`, or negative for none.
    pub fn new(kind: u32, book: i16, psize: usize, books: &[Codebook]) -> Self {
        let Ok(index) = u8::try_from(book) else {
            let path = Path::Skip;
            return Step { book: 0, path };
        };
        let b = &books[usize::from(index)];
        let path = match b.dim {
            _ if !b.usable() => Path::Unusable,
            _ if kind == 0 => Path::Scatter,
            1 => Path::Dim1,
            2 if psize % 2 == 0 => Path::Dim2,
            4 if psize % 4 == 0 => Path::Dim4,
            5 if psize % 5 == 0 => Path::Dim5,
            8 if psize % 8 == 0 => Path::Dim8,
            _ => Path::Spill,
        };
        Step { book: index, path }
    }
}

/// The classes one class word carries: its digits in base `classifications`,
/// most significant first.
pub(crate) fn split_classes(mut word: u32, classifications: u32, row: &mut [u8]) {
    for c in row.iter_mut().rev() {
        *c = (word % classifications) as u8;
        word /= classifications;
    }
}

/// A partition whose class has cascade books beyond the pass at hand.
#[derive(Clone, Copy, Default)]
#[repr(align(8))]
struct Live {
    /// First scalar of the partition in `out`.
    at: u32,
    vec: u16,
    cls: u16,
}

/// A vector that is coded in this packet.
#[derive(Clone, Copy)]
struct Active {
    vec: u16,
    /// First scalar of the vector's next partition.
    at: usize,
    /// Where the classes of its current class word start.
    row: usize,
}

/// Reusable scratch of [`decode_inner`].
#[derive(Default)]
pub(crate) struct Scratch {
    /// Classes of the current class word per vector, when they are computed.
    classes: Vec<u8>,
    active: Vec<Active>,
    live: Vec<Live>,
}

/// Decode `skip.len()` vectors of `size` scalars each into `out`, vector `j` at
/// `j * stride`, skipping those with `skip[j]` set.
///
/// Pass 0 visits every partition, because the classifications are read along
/// with it. It lists the partitions whose class has a later book, and the
/// following passes walk that list, shortened as the cascades end.
///
/// Returns the coded extent: no scalar at or past it, in any vector, was
/// written.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_inner(
    res: &Residue,
    books: &[Codebook],
    br: &mut BitReader,
    size: usize,
    stride: usize,
    skip: &[bool],
    out: &mut [f32],
    scratch: &mut Scratch,
) -> Result<usize, BadPacket> {
    let mut coded = 0;
    decode_passes(res, books, br, size, stride, skip, out, scratch, &mut coded)?;
    Ok(coded.min(size))
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_passes(
    res: &Residue,
    books: &[Codebook],
    br: &mut BitReader,
    size: usize,
    stride: usize,
    skip: &[bool],
    out: &mut [f32],
    scratch: &mut Scratch,
    coded: &mut usize,
) -> Result<(), BadPacket> {
    let Scratch {
        classes,
        active,
        live,
    } = scratch;
    let nvec = skip.len();
    let begin = (res.begin as usize).min(size);
    let end = (res.end as usize).min(size);
    let n_to_read = end - begin;
    if n_to_read == 0 {
        return Ok(());
    }
    let classbook = &books[res.classbook as usize];
    let cpc = classbook.dim;
    if cpc == 0 {
        return Err(BadPacket);
    }
    let psize = res.partition_size as usize;
    let partitions = n_to_read / psize;
    active.clear();
    active.extend((0..nvec).filter(|&j| !skip[j]).map(|j| Active {
        vec: j as u16,
        at: j * stride + begin,
        row: 0,
    }));
    let tabled = !res.class_rows.is_empty();
    if !tabled {
        classes.resize(nvec * cpc, 0);
    }
    if live.len() < nvec * partitions {
        live.resize(nvec * partitions, Live::default());
    }
    let mut n_live = 0;
    // Decode one partition as `step` says; `true` ends the residue.
    let mut decode = |step: Step, at: usize, vec: u16, br: &mut BitReader| {
        let book = &books[step.book as usize];
        prof::count(prof::EV_PARTITIONS, 1);
        match step.path {
            Path::Skip => false,
            Path::Unusable => true,
            Path::Dim1 => partition_whole::<1>(book, br, &mut out[at..at + psize]),
            Path::Dim2 => partition_whole::<2>(book, br, &mut out[at..at + psize]),
            Path::Dim4 => partition_whole::<4>(book, br, &mut out[at..at + psize]),
            Path::Dim5 => partition_whole::<5>(book, br, &mut out[at..at + psize]),
            Path::Dim8 => partition_whole::<8>(book, br, &mut out[at..at + psize]),
            Path::Spill => {
                let end = vec as usize * stride + size;
                partition_spill(book, br, &mut out[at..end], psize)
            }
            Path::Scatter => partition_0(book, br, &mut out[at..at + psize], psize),
        }
    };
    if !active.is_empty() && !classbook.usable() {
        return Ok(());
    }
    let mut pc = 0;
    while pc < partitions {
        for (j, v) in active.iter_mut().enumerate() {
            let word = classbook.decode(br);
            prof::count(prof::EV_CLASSWORDS, 1);
            if br.eop() {
                return Ok(());
            }
            if tabled {
                v.row = word as usize * cpc;
            } else {
                v.row = j * cpc;
                split_classes(word, res.classifications, &mut classes[v.row..][..cpc]);
            }
        }
        let table = if tabled { &res.class_rows } else { &*classes };
        for k in 0..cpc.min(partitions - pc) {
            pc += 1;
            for v in active.iter_mut() {
                let at = v.at;
                v.at += psize;
                let cls = table[v.row + k] & 63;
                let class = &res.classes[cls as usize];
                if class.cascade == 0 {
                    continue;
                }
                *coded = begin + pc * psize + res.spill;
                live[n_live] = Live {
                    at: at as u32,
                    vec: v.vec,
                    cls: cls.into(),
                };
                n_live += usize::from(class.cascade > 1);
                if class.cascade & 1 != 0 && decode(class.steps[0], at, v.vec, br) {
                    return Ok(());
                }
            }
        }
    }
    let live = &mut live[..n_live];
    for pass in 1..8 {
        let mut kept = 0;
        for i in 0..n_live {
            let p = live[i];
            let class = &res.classes[(p.cls & 63) as usize];
            let cascade = class.cascade >> pass;
            live[kept] = p;
            kept += usize::from(cascade > 1);
            if cascade & 1 != 0 && decode(class.steps[pass], p.at as usize, p.vec, br) {
                return Ok(());
            }
        }
        n_live = kept;
    }
    Ok(())
}
