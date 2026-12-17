//! Which codebook entries a stream's packets are made of.

use std::collections::HashMap;

use rusty_vorbis::setup::{Floor, SetupTables};

struct Packet<'a> {
    data: &'a [u8],
    at: usize,
}

impl Packet<'_> {
    fn read(&mut self, bits: u32) -> u32 {
        (0..bits).fold(0, |value, i| {
            let bit = self.data[self.at / 8] >> (self.at % 8) & 1;
            self.at += 1;
            value | u32::from(bit) << i
        })
    }

    fn entry(&mut self, codes: &HashMap<(u8, u32), usize>) -> usize {
        let mut word = 0;
        for length in 0..32 {
            word |= self.read(1) << length;
            if let Some(&entry) = codes.get(&(length + 1, word)) {
                return entry;
            }
        }
        panic!("no such codeword");
    }
}

/// Every `(book, entry)` in `packets`, a stream's.
pub fn entries(setup: &SetupTables, packets: &[Vec<u8>]) -> Vec<(usize, usize)> {
    let codes: Vec<HashMap<(u8, u32), usize>> = setup
        .codebooks
        .iter()
        .map(|b| {
            let used = (0..b.lengths.len()).filter(|&e| b.lengths[e] > 0);
            used.map(|e| ((b.lengths[e], b.codewords[e]), e)).collect()
        })
        .collect();
    let mut found = Vec::new();
    for data in packets {
        let mut packet = Packet { data, at: 0 };
        let mut next = |packet: &mut Packet, book: usize| {
            let entry = packet.entry(&codes[book]);
            found.push((book, entry));
            entry
        };
        packet.read(1);
        let mode =
            &setup.modes[packet.read(setup.modes.len().next_power_of_two().ilog2()) as usize];
        packet.read(if mode.blockflag { 2 } else { 0 });
        let mapping = &setup.mappings[usize::from(mode.mapping)];
        let size = match mode.blockflag {
            true => setup.sizes.long,
            false => setup.sizes.short,
        };
        let lines = size / 2 * mapping.mux.len();
        let mut silent = true;
        for &submap in &mapping.mux {
            let floor = usize::from(mapping.submap_floors[usize::from(submap)]);
            let Floor::One(floor) = &setup.floors[floor] else {
                panic!("expected floor type 1");
            };
            if packet.read(1) == 0 {
                continue;
            }
            silent = false;
            packet.read(2 * [8, 7, 7, 6][usize::from(floor.multiplier) - 1]);
            for &class in &floor.partition_class {
                let class = usize::from(class);
                let bits = floor.class_subclasses[class];
                let mut subclasses = match bits {
                    0 => 0,
                    _ => next(&mut packet, floor.class_masterbooks[class].into()),
                };
                for _ in 0..floor.class_dimensions[class] {
                    let book = floor.subclass_books[class][subclasses & ((1 << bits) - 1)];
                    subclasses >>= bits;
                    if let Ok(book) = usize::try_from(book) {
                        next(&mut packet, book);
                    }
                }
            }
        }
        if silent {
            continue;
        }
        let residue = &setup.residues[usize::from(mapping.submap_residues[0])];
        let size = residue.partition_size as usize;
        let partitions = ((residue.end as usize).min(lines) - residue.begin as usize) / size;
        let classbook = usize::from(residue.classbook);
        let per_word = usize::from(setup.codebooks[classbook].dimensions);
        let mut classes = vec![0; partitions.next_multiple_of(per_word)];
        for pass in 0..8 {
            for p in 0..partitions {
                if pass == 0 && p % per_word == 0 {
                    let mut word = next(&mut packet, classbook);
                    for class in classes[p..p + per_word].iter_mut().rev() {
                        *class = word % usize::from(residue.classifications);
                        word /= usize::from(residue.classifications);
                    }
                }
                if let Ok(book) = usize::try_from(residue.books[classes[p]][pass]) {
                    for _ in 0..size / usize::from(setup.codebooks[book].dimensions) {
                        next(&mut packet, book);
                    }
                }
            }
        }
    }
    found
}
