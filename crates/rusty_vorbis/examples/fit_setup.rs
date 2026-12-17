//! Fit the codeword lengths of a Vorbis setup header to what this encoder writes with it.
//!
//! ```text
//! cargo run --release --example fit_setup -- 2 44100 in.bin out.bin 6,7,8 clip.f32 ...
//! ```
//!
//! The first two arguments are the channels and the sample rate of the clips, which are raw `f32`.
//! They are encoded at every quality given (on the encoder's own scale: 7.5 is `-q 3`), the codebook
//! entries used are counted, and each book gets the Huffman code for its counts; three times over,
//! since the encoder's choices follow the lengths. Dictionaries, floors, residues, and which entries
//! exist are left alone. The `src/setup_*.bin` were made from headers of libvorbis q4 files this way.

#[path = "../tests/common/count.rs"]
mod count;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use rusty_vorbis::{frame, setup, BlockSizes};

#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

/// How much the old lengths weigh against the counts.
const PRIOR: f64 = 0.02;

struct BitReader<'a>(&'a [u8], usize);

impl BitReader<'_> {
    fn read(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |value, i| {
            let bit = self.0[self.1 / 8] >> (self.1 % 8) & 1;
            self.1 += 1;
            value | u32::from(bit) << i
        })
    }
}

struct BitWriter(Vec<bool>);

impl BitWriter {
    fn write(&mut self, value: u32, bits: u32) {
        self.0.extend((0..bits).map(|i| value >> i & 1 == 1));
    }

    /// Copy `bits` of `from`, and return them.
    fn copy(&mut self, from: &mut BitReader, bits: u32) -> u32 {
        let value = from.read(bits);
        self.write(value, bits);
        value
    }
}

/// Huffman codeword lengths for `counts`.
fn huffman(counts: &[f64]) -> Vec<u8> {
    let mut lengths = vec![0; counts.len()];
    let mut groups: Vec<Vec<usize>> = (0..counts.len()).map(|i| vec![i]).collect();
    let weigh = |(i, &c): (usize, &f64)| Reverse(((c * 1e4) as u64, i));
    let mut heap: BinaryHeap<_> = counts.iter().enumerate().map(weigh).collect();
    while heap.len() > 1 {
        let (Some(Reverse((a, i))), Some(Reverse((b, j)))) = (heap.pop(), heap.pop()) else {
            break;
        };
        let mut both = std::mem::take(&mut groups[i]);
        both.append(&mut groups[j]);
        both.iter().for_each(|&entry| lengths[entry] += 1);
        heap.push(Reverse((a + b, groups.len())));
        groups.push(both);
    }
    lengths
}

/// `header` with the lengths of every book that was used fitted to `counts`.
fn refit(header: &[u8], counts: &[Vec<f64>]) -> Vec<u8> {
    let old = setup::parse_setup(header, 2).unwrap();
    let (mut from, mut to) = (BitReader(&header[7..], 0), BitWriter(Vec::new()));
    to.copy(&mut from, 8); // how many books
    for (book, counts) in old.codebooks.iter().zip(counts) {
        to.copy(&mut from, 24); // sync pattern
        to.copy(&mut from, 16); // dimensions
        let entries = to.copy(&mut from, 24);
        // Skip the old lengths, in either of their forms.
        if from.read(1) == 1 {
            from.read(5);
            let mut done = 0;
            while done < entries {
                done += from.read(32 - (entries - done).leading_zeros());
            }
        } else {
            let sparse = from.read(1) == 1;
            for _ in 0..entries {
                if !sparse || from.read(1) == 1 {
                    from.read(5);
                }
            }
        }
        let mut lengths = book.lengths.clone();
        let used: Vec<usize> = (0..lengths.len()).filter(|&i| lengths[i] > 0).collect();
        let total: f64 = counts.iter().sum();
        if total > 200.0 && used.len() > 1 {
            let prior = |i: usize| PRIOR * total.min(2e4) * 0.5f64.powi(lengths[i].into()) + 0.05;
            let counts: Vec<f64> = used.iter().map(|&i| counts[i] + prior(i)).collect();
            let fitted = huffman(&counts);
            used.iter().zip(fitted).for_each(|(&i, l)| lengths[i] = l);
        }
        let sparse = used.len() < lengths.len();
        to.write(0, 1);
        to.write(sparse.into(), 1);
        for &length in &lengths {
            if sparse {
                to.write((length > 0).into(), 1);
            }
            if length > 0 {
                to.write(u32::from(length) - 1, 5);
            }
        }
        // The dictionary.
        let kind = to.copy(&mut from, 4);
        if kind > 0 {
            to.copy(&mut from, 32);
            to.copy(&mut from, 32);
            let bits = to.copy(&mut from, 4) + 1;
            to.copy(&mut from, 1);
            let dims = u32::from(book.dimensions);
            let values = match kind {
                1 => (1u64..)
                    .take_while(|v| v.pow(dims) <= entries.into())
                    .count() as u32,
                _ => entries * dims,
            };
            for _ in 0..values {
                to.copy(&mut from, bits);
            }
        }
    }
    // Everything else, to the framing bit: the last one set.
    let body = from.0;
    let framing = (0..body.len() * 8)
        .rev()
        .find(|i| body[i / 8] >> (i % 8) & 1 == 1);
    while from.1 <= framing.unwrap() {
        to.copy(&mut from, 1);
    }
    let byte = |bits: &[bool]| bits.iter().rev().fold(0, |b, &bit| b << 1 | u8::from(bit));
    let mut out = header[..7].to_vec();
    out.extend(to.0.chunks(8).map(byte));
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [count, rate, input, output, qualities, clips @ ..] = &args[..] else {
        panic!("usage: fit_setup channels rate in.bin out.bin q,q,.. clip.f32 ..");
    };
    let (count, rate): (u8, u32) = (count.parse().unwrap(), rate.parse().unwrap());
    let original = std::fs::read(input).unwrap();
    let mut header = original.clone();
    for round in 0..3 {
        let mut tables = setup::parse_setup(&header, count).unwrap();
        tables.sizes = BlockSizes::for_rate(rate);
        let entries = tables.codebooks.iter().map(|b| vec![0.0; b.lengths.len()]);
        let mut counts: Vec<Vec<f64>> = entries.collect();
        let mut total = 0;
        for clip in clips {
            let raw = std::fs::read(clip).unwrap();
            let samples = raw
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            let mut channels = vec![Vec::new(); count.into()];
            samples
                .enumerate()
                .for_each(|(i, x)| channels[i % usize::from(count)].push(x));
            for q in qualities.split(',') {
                let quality = (q.parse::<f32>().unwrap() + 1.0) / 11.0;
                let packets = frame::encode_stream_bs(&tables, &channels, rate, quality).unwrap();
                let bytes: usize = packets.iter().map(Vec::len).sum();
                total += bytes;
                // Every clip and quality has the same say.
                for (book, entry) in count::entries(&tables, &packets) {
                    counts[book][entry] += 1e5 / bytes as f64;
                }
            }
        }
        eprintln!("round {round}: {total} bytes before the fit");
        header = refit(&original, &counts);
    }
    setup::parse_setup(&header, count).unwrap();
    std::fs::write(output, header).unwrap();
}
