//! The entropy stage on hostile main data: a header and side info parsed from
//! the input, then scalefactors, the Huffman decode and the fused long-block
//! dequant for every granule and channel, over main data of any length and a
//! `part2_3_length` that may run past it. Must never panic or read out of
//! bounds, and both decodes must agree on the line count they report.
#![no_main]
use libfuzzer_sys::fuzz_target;
use rusty_mp3::decode::{huffman, scalefactors, sideinfo};
use rusty_mp3::frame::{BlockType, GRANULE_LINES};
use rusty_mp3::header::FrameHeader;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let Ok(h) = FrameHeader::parse([0xFF, data[0] | 0xE0, data[1], data[2]]) else {
        return;
    };
    let rest = &data[3..];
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
            let (_, nz) = huffman::decode(main, &mut a, end, &h, gi);
            assert!(nz <= GRANULE_LINES);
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
