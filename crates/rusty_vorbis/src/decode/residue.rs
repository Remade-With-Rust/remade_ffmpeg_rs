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

/// Add one partition of format 1/2 VQ vectors into `v[..]` starting at 0.
/// Returns `true` on end of packet.
///
/// Fast path (the only one libvorbis streams take): `D` is the book's
/// dimension and divides `psize`, so the partition is exactly `psize / D`
/// fixed-size vectors — no per-vector bounds or spill checks — and the bit
/// reader is a local copy that stays in registers for the whole partition.
#[inline(always)]
fn partition_12<const D: usize>(
    book: &Codebook,
    br: &mut BitReader,
    v: &mut [f32],
    psize: usize,
) -> bool {
    if D != 0 && psize % D == 0 && psize <= v.len() {
        let mut r = *br;
        let vq = &book.vq[..];
        let mut eop = false;
        for dst in v[..psize].chunks_exact_mut(D) {
            let e = book.decode(&mut r) as usize;
            prof::count(prof::EV_CODEWORDS, 1);
            prof::count(prof::EV_SCALARS, D as u64);
            if r.eop() {
                eop = true;
                break;
            }
            let row: &[f32; D] = vq[e * D..e * D + D].try_into().unwrap();
            for (d, s) in dst.iter_mut().zip(row) {
                *d += *s;
            }
        }
        *br = r;
        return eop;
    }
    // General form (lewton semantics): the last vector may spill past the
    // partition into the rest of the channel vector, or end the partition.
    let dim = book.dim;
    let mut i = 0;
    while i < psize {
        let e = book.decode(br);
        prof::count(prof::EV_CODEWORDS, 1);
        prof::count(prof::EV_SCALARS, dim as u64);
        if br.eop() {
            return true;
        }
        let row = &book.vq[e as usize * dim..e as usize * dim + dim];
        let Some(dst) = v.get_mut(i..i + dim) else {
            break;
        };
        for (d, s) in dst.iter_mut().zip(row) {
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

#[inline]
fn partition(kind: u8, book: &Codebook, br: &mut BitReader, v: &mut [f32], psize: usize) -> bool {
    if kind == 0 {
        return partition_0(book, br, v, psize);
    }
    match book.dim {
        1 => partition_12::<1>(book, br, v, psize),
        2 => partition_12::<2>(book, br, v, psize),
        4 => partition_12::<4>(book, br, v, psize),
        8 => partition_12::<8>(book, br, v, psize),
        _ => partition_12::<0>(book, br, v, psize),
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
struct Live {
    /// First scalar of the partition in `out`.
    at: u32,
    vec: u8,
    cls: u8,
}

/// Reusable scratch of [`decode_inner`].
#[derive(Default)]
pub(crate) struct Scratch {
    /// Classes of the current class word per vector, when they are computed.
    classes: Vec<u8>,
    /// Per vector: where its classes start.
    rows: Vec<usize>,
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
        rows,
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
    rows.clear();
    rows.resize(nvec, 0);
    let tabled = !res.class_rows.is_empty();
    if !tabled {
        classes.resize(nvec * cpc, 0);
    }
    let kind = res.kind;
    if live.len() < nvec * partitions {
        live.resize(nvec * partitions, Live::default());
    }
    let mut n_live = 0;
    // Decode one partition with book `b`; `true` ends the residue.
    let mut decode = |b: i16, at: usize, vec: usize, br: &mut BitReader| {
        let book = &books[b as usize];
        if !book.usable() {
            return true;
        }
        prof::count(prof::EV_PARTITIONS, 1);
        partition(kind, book, br, &mut out[at..vec * stride + size], psize)
    };
    let mut pc = 0;
    while pc < partitions {
        for j in 0..nvec {
            if skip[j] {
                continue;
            }
            if !classbook.usable() {
                return Ok(());
            }
            let word = classbook.decode(br);
            prof::count(prof::EV_CLASSWORDS, 1);
            if br.eop() {
                return Ok(());
            }
            if tabled {
                rows[j] = word as usize * cpc;
            } else {
                rows[j] = j * cpc;
                split_classes(word, res.classifications, &mut classes[j * cpc..][..cpc]);
            }
        }
        let table = if tabled { &res.class_rows } else { &*classes };
        for k in 0..cpc.min(partitions - pc) {
            let offs = begin + pc * psize;
            for j in 0..nvec {
                if skip[j] {
                    continue;
                }
                let cls = table[rows[j] + k];
                let at = j * stride + offs;
                let cascade = res.cascade[cls as usize];
                if cascade != 0 {
                    *coded = offs + psize + res.spill;
                }
                live[n_live] = Live {
                    at: at as u32,
                    vec: j as u8,
                    cls,
                };
                n_live += usize::from(cascade > 1);
                let b = res.books[cls as usize][0];
                if b >= 0 && decode(b, at, j, br) {
                    return Ok(());
                }
            }
            pc += 1;
        }
    }
    for pass in 1..8 {
        let mut kept = 0;
        for i in 0..n_live {
            let p = live[i];
            let cascade = res.cascade[p.cls as usize] >> pass;
            live[kept] = p;
            kept += usize::from(cascade > 1);
            if cascade & 1 != 0
                && decode(
                    res.books[p.cls as usize][pass],
                    p.at as usize,
                    p.vec as usize,
                    br,
                )
            {
                return Ok(());
            }
        }
        n_live = kept;
    }
    Ok(())
}
