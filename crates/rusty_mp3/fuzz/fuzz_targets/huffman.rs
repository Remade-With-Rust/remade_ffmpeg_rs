//! The entropy stage on hostile main data: a header and side info parsed from
//! the input, then scalefactors, the Huffman decode and the fused long-block
//! dequant for every granule and channel, over main data of any length and a
//! `part2_3_length` that may run past it. Must never panic or read out of
//! bounds. The table decode must match the pre-D9 decode (`decode_reference`)
//! bit for bit: every coefficient, the line count and the end position. The
//! fused dequant must agree on the line count and the position.
#![no_main]
use libfuzzer_sys::fuzz_target;
use rusty_mp3::decode::{huffman, scalefactors, sideinfo};
use rusty_mp3::frame::{BlockType, GRANULE_LINES};
use rusty_mp3::header::FrameHeader;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let Ok(h) = FrameHeader::parse([0xFF, data[1] | 0xE0, data[2], data[3]]) else {
        return;
    };
    let rest = &data[4..];
    let si_len = h.side_info_len().min(rest.len());
    let (si_bytes, main) = rest.split_at(si_len);
    let Ok(si) = sideinfo::parse(&h, si_bytes) else {
        return;
    };
    let mut pos = 0usize;
    let mut first = [None, None];
    for gr in 0..h.version.granules() {
        for ch in 0..h.channel_mode.channels() {
            let gi = &si.granules[gr][ch];
            let start = pos;
            let sf = scalefactors::decode(main, &mut pos, &h, &si, gr, ch, first[ch].as_ref());
            let end = start + usize::from(gi.part2_3_length);
            let mut a = pos;
            let (lines, nz) = huffman::decode(main, &mut a, end, &h, gi);
            assert!(nz <= GRANULE_LINES);
            let mut r = pos;
            let (want, nz_ref) = huffman::decode_reference(main, &mut r, end, &h, gi);
            assert_eq!(lines, want);
            assert_eq!(nz, nz_ref);
            assert_eq!(a, r);
            if !(gi.window_switching && gi.block_type == BlockType::Short) {
                let mut b = pos;
                let mut out = [0f32; GRANULE_LINES];
                let nz2 = huffman::decode_dequant_long(main, &mut b, end, &h, gi, &sf, &mut out);
                assert_eq!(nz, nz2);
                assert_eq!(a, b);
            }
            pos = end;
            if gr == 0 {
                first[ch] = Some(sf);
            }
        }
    }
});
