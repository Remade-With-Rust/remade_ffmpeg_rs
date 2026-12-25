//! The hash of the examples, which tells frames apart. Needs no GPU.

#[path = "../examples/support/mod.rs"]
mod support;

use support::{hash, HASH_START};

#[test]
fn every_byte_and_the_length_count() {
    let mut seen = std::collections::HashSet::new();
    let mut new = |data: &[u8]| assert!(seen.insert(hash(HASH_START, data)), "{data:?}");
    // Zeros, which the end of the data is filled up with.
    for len in 0..100 {
        new(&vec![0; len]);
    }
    for len in [1, 7, 8, 31, 32, 33, 64, 97] {
        let data: Vec<u8> = (0..len).map(|i| i as u8 ^ 0x5a).collect();
        new(&data);
        for at in 0..len {
            for flip in [1, 0x80, 0xff] {
                let mut other = data.clone();
                other[at] ^= flip;
                new(&other);
            }
        }
    }
}

#[test]
fn a_hash_goes_on_from_the_one_before() {
    let (a, b) = (hash(HASH_START, b"first"), hash(HASH_START, b"other"));
    assert_ne!(hash(a, b"second"), hash(b, b"second"));
    assert_eq!(hash(a, b"second"), hash(a, b"second"));
}
