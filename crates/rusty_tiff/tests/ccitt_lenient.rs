//! `ccitt::Recovery::Lenient` (libtiff's recovery from damaged fax data) and
//! the bytes a decode consumed.
//!
//! The behaviour on damaged data is pinned against libtiff 4.7 by the WSL
//! harness (see the PR that added this); these tests pin the properties:
//! strict output unchanged, lenient output equal to strict wherever strict
//! succeeds, repairs reported, and every input bounded and panic-free.

use std::io::Cursor;
use std::path::PathBuf;

use rusty_tiff::ccitt::{
    self, decode_filter, decode_with, Coding, FilterOptions, Options, Recovery, WarningKind,
};
use rusty_tiff::encoder::{colortype, Compression, TiffEncoder};
use rusty_tiff::{Decoder, DecodingResult, Limits, Tag};

const CODINGS: [Coding; 4] = [
    Coding::ModifiedHuffman,
    Coding::Group3_1D,
    Coding::Group3_2D,
    Coding::Group4,
];

/// Rows of runs of varied length, some rows repeating the one above.
fn image(w: u32, h: u32, seed: u32) -> Vec<u8> {
    let stride = w.div_ceil(8) as usize;
    let mut px = vec![0u8; stride * h as usize];
    let mut s = seed;
    for y in 0..h as usize {
        let (mut x, mut black) = (0usize, false);
        while x < w as usize {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let run = match s >> 29 {
                0 => (s >> 8) % 400,
                1 => (s >> 8) % 60,
                _ => (s >> 8) % 9,
            } as usize;
            if y > 0 && s & 0x300 == 0x300 {
                let (a, b) = px.split_at_mut(y * stride);
                b[..stride].copy_from_slice(&a[(y - 1) * stride..]);
                break;
            }
            if black {
                for xx in x..(x + run).min(w as usize) {
                    px[y * stride + (xx >> 3)] |= 0x80 >> (xx & 7);
                }
            }
            x += run;
            black = !black;
        }
    }
    px
}

#[test]
fn strict_is_decode_and_counts_every_byte() {
    for &(w, h) in &[(1u32, 1u32), (13, 7), (200, 30), (1728, 12)] {
        for seed in 0..3 {
            let px = image(w, h, seed);
            for coding in CODINGS {
                let o = Options::new(coding, w).with_rows(h);
                let coded = ccitt::encode(&px, &o).unwrap();
                let d = decode_with(&coded, &o, Recovery::Strict).unwrap();
                assert_eq!(d.data, ccitt::decode(&coded, &o).unwrap());
                assert_eq!(d.data, px);
                assert_eq!((d.rows, d.warnings.len()), (h, 0));
                // The encoder ends with RTC / EOFB (none for MH), aligned.
                assert_eq!(d.bytes_consumed, coded.len(), "{coding:?} {w}x{h}");
                // Unknown row count: the same rows, the same bytes.
                let mut open = o.clone();
                open.rows = None;
                let d = decode_with(&coded, &open, Recovery::Strict).unwrap();
                assert_eq!((d.rows, d.bytes_consumed), (h, coded.len()), "{coding:?}");
                // What follows the image is not consumed.
                let mut more = coded.clone();
                more.extend_from_slice(b"\nshowpage\n");
                let d = decode_with(&more, &o, Recovery::Strict).unwrap();
                assert_eq!(d.bytes_consumed, coded.len(), "{coding:?} + trailer");
                // Lenient agrees exactly on intact data.
                let l = decode_with(&coded, &o, Recovery::Lenient).unwrap();
                assert!(l.is_intact());
                assert_eq!((l.data, l.bytes_consumed), (px.clone(), coded.len()));
            }
        }
    }
}

#[test]
fn cut_data_keeps_the_rows_before_the_cut() {
    let (w, h) = (300u32, 40u32);
    let stride = w.div_ceil(8) as usize;
    let px = image(w, h, 7);
    for coding in CODINGS {
        let o = Options::new(coding, w).with_rows(h);
        let coded = ccitt::encode(&px, &o).unwrap();
        // Find the cut's row from the strict decode of the uncut prefix.
        let cut = &coded[..coded.len() / 2];
        assert!(ccitt::decode(cut, &o).is_err());
        let d = decode_with(cut, &o, Recovery::Lenient).unwrap();
        assert_eq!(d.data.len(), stride * h as usize);
        let t = d.warnings.last().unwrap();
        assert_eq!(
            t.kind,
            WarningKind::Truncated,
            "{coding:?}: {:?}",
            d.warnings
        );
        let r = t.row as usize;
        assert!(r > 0 && r < h as usize, "{coding:?} cut at row {r}");
        // Every row before the cut is intact; every row after it white.
        assert_eq!(d.data[..r * stride], px[..r * stride], "{coding:?}");
        assert!(
            d.data[(r + 1) * stride..].iter().all(|&b| b == 0),
            "{coding:?}"
        );
        assert_eq!(d.bytes_consumed, cut.len());
    }
}

#[test]
fn group_3_resumes_at_the_next_eol() {
    let (w, h) = (500u32, 30u32);
    let stride = w.div_ceil(8) as usize;
    let px = image(w, h, 3);
    for coding in [Coding::Group3_1D, Coding::Group3_2D] {
        let mut o = Options::new(coding, w).with_rows(h);
        // A 1-D row every 5 rows, so 2-D damage stops at the next one.
        o.k = 5;
        let coded = ccitt::encode(&px, &o).unwrap();
        // Eight zeros and a one in the middle: no code, and no EOL (that
        // needs 11 zeros) unless the bits before end in three zeros.
        let mut bad = coded.clone();
        let mut at = coded.len() / 2;
        while bad[at - 1].trailing_zeros() >= 3 {
            at += 1;
        }
        bad[at] = 0x00;
        bad[at + 1] = 0x80 | (bad[at + 1] & 0x3F);
        // The strict decoder may read the bits as other codes (a 1-D row
        // need not start with an EOL for it); libtiff's rules catch it.
        let d = decode_with(&bad, &o, Recovery::Lenient).unwrap();
        assert!(!d.warnings.is_empty());
        assert!(d
            .warnings
            .iter()
            .all(|w| w.kind == WarningKind::ConcealedRow));
        let first = d.warnings[0].row as usize;
        let last = d.warnings.last().unwrap().row as usize;
        assert_eq!(d.data[..first * stride], px[..first * stride], "{coding:?}");
        // After the damage (and, in 2-D, the rows coded against it) the
        // rows are exact again.
        let back = if coding == Coding::Group3_2D {
            (last + 5).min(h as usize)
        } else {
            last + 1
        };
        assert_eq!(d.data[back * stride..], px[back * stride..], "{coding:?}");
    }
}

#[test]
fn modified_huffman_resumes_at_the_next_byte_row() {
    let (w, h) = (64u32, 10u32);
    let stride = 8;
    let px = image(w, h, 11);
    let o = Options::new(Coding::ModifiedHuffman, w).with_rows(h);
    let coded = ccitt::encode(&px, &o).unwrap();
    // Row starts: MH rows are byte-aligned; find row 4's from the codes of
    // rows 0..4.
    let head = ccitt::encode(&px[..4 * stride], &o.clone().with_rows(4)).unwrap();
    let mut bad = coded.clone();
    // An invalid white code (eight zeros, then 1) at the start of row 4.
    bad[head.len()] = 0x00;
    bad[head.len() + 1] |= 0x80;
    let d = decode_with(&bad, &o, Recovery::Lenient).unwrap();
    assert_eq!(d.warnings[0].row, 4);
    assert_eq!(d.data[..4 * stride], px[..4 * stride]);
    // Row 4 is white from the bad code on; later rows may be off only as
    // far as row 4's remaining bytes are read as rows.
    assert!(d.data[4 * stride..5 * stride].iter().all(|&b| b == 0));
}

#[test]
fn black_is_0_inverts_the_repairs_too() {
    let (w, h) = (21u32, 6u32);
    let px = image(w, h, 5);
    let mut o = Options::new(Coding::Group3_1D, w).with_rows(h);
    let coded = ccitt::encode(&px, &o).unwrap();
    let cut = &coded[..coded.len() / 2];
    let one = decode_with(cut, &o, Recovery::Lenient).unwrap();
    o.black_is_1 = false;
    let zero = decode_with(cut, &o, Recovery::Lenient).unwrap();
    for (a, b) in one.data.chunks(3).zip(zero.data.chunks(3)) {
        assert_eq!([!a[0], !a[1], !a[2] & 0xF8], [b[0], b[1], b[2]]);
    }
    assert_eq!(one.warnings, zero.warnings);
}

#[test]
fn bad_options_are_errors_in_both_modes() {
    for r in [Recovery::Strict, Recovery::Lenient] {
        assert!(decode_with(&[1, 2, 3], &Options::new(Coding::Group4, 0), r).is_err());
        let mut o = Options::new(Coding::Group4, 64).with_rows(1000);
        o.max_output_bytes = 100;
        assert!(decode_with(&[1, 2, 3], &o, r).is_err());
    }
}

fn read(name: &str) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/ccitt-pdf")
        .join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

#[test]
fn filter_end_of_line_without_codes() {
    // Two 8-pixel rows, K 0, each row on a byte, no EOL codes: EndOfLine is
    // set but the codes are missing. White 2, black 3, white 3 = 0111 11
    // 1000; white 8 = 10011.
    let o = Options::new(Coding::Group3_1D, 8).with_rows(2);
    let coded = [0b0111_1010, 0b0000_0000, 0b1001_1000];
    let mut f = FilterOptions::new(o)
        .with_end_of_line(true)
        .with_encoded_byte_align(true);
    // Strict: the standard requires the codes with EndOfLine.
    assert_eq!(decode_filter(&coded, &f).unwrap_err().row, 0);
    f = f.with_recovery(Recovery::Lenient);
    let d = decode_filter(&coded, &f).unwrap();
    assert_eq!((d.rows, &d.data[..]), (2, &[0b0011_1000, 0][..]));
    assert_eq!(d.warnings.len(), 1);
    assert_eq!(d.warnings[0].kind, WarningKind::MissingEndOfLine);
    assert_eq!(d.bytes_consumed, 3);
}

#[test]
fn filter_bytes_consumed() {
    let img = read("img.raw");
    for name in [
        "k0_eol0_al0_eob1.fax",
        "k0_eol1_al0_eob1.fax",
        "k0_eol1_al1_eob1.fax",
        "k4_eol1_al0_eob1.fax",
        "k4_eol1_al1_eob1.fax",
        "k-1_eol0_al0_eob1.fax",
        "k-1_eol0_al1_eob1.fax",
    ] {
        let data = read(name);
        let k: i32 = name[1..name.find('_').unwrap()].parse().unwrap();
        let aligned = name.contains("al1");
        for rows in [0, 40] {
            let f = FilterOptions::from_pdf(k, 123, rows).with_encoded_byte_align(aligned);
            let mut more = data.clone();
            more.extend_from_slice(b"\n%%EOF Q\n");
            for d in [&data, &more] {
                let out = decode_filter(d, &f).unwrap();
                assert_eq!(out.data, img, "{name}");
                assert_eq!(out.bytes_consumed, data.len(), "{name} rows {rows}");
                assert!(out.warnings.is_empty());
            }
        }
    }
}

#[test]
fn filter_lenient_conceals_framed_rows_and_cuts_unframed_ones() {
    let data = read("k0_eol1_al0_eob1.fax");
    let f = FilterOptions::from_pdf(0, 123, 40);
    let mut bad = data.clone();
    let mut at = data.len() / 2;
    while bad[at - 1].trailing_zeros() >= 3 {
        at += 1;
    }
    bad[at] = 0x00;
    bad[at + 1] = 0x80 | (bad[at + 1] & 0x3F);
    // Strict without EndOfLine: an error.
    let strict = decode_filter(&bad, &f);
    let lenient = decode_filter(&bad, &f.clone().with_recovery(Recovery::Lenient)).unwrap();
    if strict.is_err() {
        assert!(!lenient.warnings.is_empty());
    }
    assert_eq!(lenient.rows, 40);
    assert!(lenient
        .warnings
        .iter()
        .all(|w| w.kind == WarningKind::ConcealedRow));
    assert_eq!(lenient.damaged_rows as usize, lenient.warnings.len());
    // Group 4 has nothing to resume at: the output ends at the damage.
    let mut g4 = read("k-1_eol0_al0_eob1.fax");
    let img = read("img.raw");
    g4[60..70].fill(0x01);
    let f4 = FilterOptions::from_pdf(-1, 123, 40).with_recovery(Recovery::Lenient);
    let out = decode_filter(&g4, &f4).unwrap();
    assert!(out.rows < 40);
    assert_eq!(out.warnings.last().unwrap().kind, WarningKind::Truncated);
    assert_eq!(out.data[..], img[..out.rows as usize * 16]);
    assert!(out.bytes_consumed <= 71);
}

/// Mutations of valid data never panic, lenient output always has the
/// declared rows, and lenient never fails where options are valid.
#[test]
fn mutations_are_bounded_and_panic_free() {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for round in 0..600u32 {
        let w = 1 + (next() % 700) as u32;
        let h = 1 + (next() % 25) as u32;
        let stride = w.div_ceil(8) as usize;
        let coding = CODINGS[round as usize % 4];
        let px = image(w, h, round);
        let mut o = Options::new(coding, w).with_rows(h);
        o.k = 1 + (next() % 6) as u32;
        let mut data = ccitt::encode(&px, &o).unwrap();
        match next() % 4 {
            0 => {
                let n = 1 + next() % 8;
                for _ in 0..n {
                    let i = (next() as usize) % data.len();
                    data[i] ^= 1 << (next() % 8);
                }
            }
            1 => data.truncate((next() as usize) % (data.len() + 1)),
            2 => {
                let i = (next() as usize) % data.len();
                let n = ((next() as usize) % 16).min(data.len() - i);
                let v = next() as u8;
                data[i..i + n].fill(v);
            }
            _ => {
                let i = (next() as usize) % (data.len() + 1);
                let junk: Vec<u8> = (0..next() % 12).map(|_| next() as u8).collect();
                data.splice(i..i, junk);
            }
        }
        for opts in [o.clone(), {
            let mut u = o.clone();
            u.rows = None;
            u.max_output_bytes = 1 << 16;
            u
        }] {
            let strict = decode_with(&data, &opts, Recovery::Strict);
            let d = match decode_with(&data, &opts, Recovery::Lenient) {
                Ok(d) => d,
                // Without a row count, garbage can ask for more rows than
                // the output cap: an error in both modes.
                Err(e) => {
                    assert!(
                        opts.rows.is_none() && e.message.contains("max_output_bytes"),
                        "{e}"
                    );
                    continue;
                }
            };
            assert!(d.bytes_consumed <= data.len());
            assert_eq!(d.data.len(), d.rows as usize * stride);
            if opts.rows.is_some() {
                assert_eq!(d.rows, h);
            }
            match strict {
                // Strict output stands unless libtiff's rules found damage
                // the strict rules let pass.
                Ok(s) if d.is_intact() => assert_eq!(s.data, d.data),
                Ok(_) => {}
                Err(_) => assert!(!d.warnings.is_empty()),
            }
            let f = FilterOptions::new(opts.clone()).with_recovery(Recovery::Lenient);
            let fd = decode_filter(&data, &f).unwrap();
            assert!(fd.bytes_consumed <= data.len());
        }
    }
}

#[test]
fn tiff_decoder_lenient_reports_repairs() {
    let (w, h) = (160u32, 48u32);
    let px = image(w, h, 9);
    // The encoder takes black-is-zero greyscale: a 1 bit is white.
    let grey: Vec<u8> = px.iter().map(|b| !b).collect();
    let mut file = Cursor::new(Vec::new());
    TiffEncoder::new(&mut file)
        .unwrap()
        .with_compression(Compression::Fax3)
        .write_image::<colortype::Gray1>(w, h, &grey)
        .unwrap();
    let mut bytes = file.into_inner();
    let mut probe = Decoder::new(Cursor::new(&bytes)).unwrap();
    let offset = probe.get_tag_u32_vec(Tag::StripOffsets).unwrap()[0] as usize;
    let count = probe.get_tag_u32_vec(Tag::StripByteCounts).unwrap()[0] as usize;
    // Eight zeros and a one: no code, no EOL.
    let at = offset + count / 2;
    bytes[at] = 0x00;
    bytes[at + 1] = 0x80;
    let mut limits = Limits::default();
    limits.ccitt_recovery = Recovery::Lenient;
    let mut dec = Decoder::new(Cursor::new(&bytes))
        .unwrap()
        .with_limits(limits);
    let DecodingResult::U8(out) = dec.read_image().unwrap() else {
        panic!("1-bit image")
    };
    assert_eq!(out.len(), grey.len());
    assert!(!dec.warnings().is_empty());
    assert_eq!(dec.warnings()[0].chunk, 0);
    // The rows before the damage are the image's.
    let first = dec.warnings()[0].warning.row as usize;
    assert!(first > 0);
    assert_eq!(out[..first * 20], grey[..first * 20]);
}

/// libtiff ends a Group 3 strip with no RTC, its last byte zero fill. The
/// fill and a newline after it look like an EOL; the count must not take it.
#[test]
fn bytes_consumed_ignores_a_lone_eol_lookalike_after_the_image() {
    // One 256-pixel row from libtiff (EOL, codes, zero fill to two bytes).
    let row = [
        0b0000_0000,
        0b0001_0001,
        0b0100_0100,
        0b0010_0110,
        0b1001_0101,
        0b1010_1001,
        0b0000_1101,
        0b0000_0000,
    ];
    let o = Options::new(Coding::Group3_1D, 256).with_rows(1);
    let mut more = row.to_vec();
    more.extend_from_slice(b"\nshowpage\n");
    let f = FilterOptions::new(o.clone()).with_end_of_block(false);
    let alone = decode_filter(&row, &f).unwrap();
    let followed = decode_filter(&more, &f).unwrap();
    assert_eq!(alone.data, followed.data);
    assert_eq!(alone.bytes_consumed, followed.bytes_consumed);
    let a = decode_with(&row, &o, Recovery::Strict).unwrap();
    let b = decode_with(&more, &o, Recovery::Strict).unwrap();
    assert_eq!(a.bytes_consumed, alone.bytes_consumed);
    assert_eq!(b.bytes_consumed, alone.bytes_consumed);
}

fn pdfjs(k: i32, eob: bool) -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/ccitt-pdfjs")
        .join(format!("k{k}_eob{}.fax", u8::from(eob)));
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// pdf.js's `ccitt_EndOfBlock_false.pdf`: intact streams strict mode reads
/// are intact in lenient mode too, through both entry points. (0.1.12's
/// `decode_with` read the K 0 stream, whose rows have no EOL codes and whose
/// RTC has, by libtiff's rules and reported rows 0-4 as damaged.)
#[test]
fn pdfjs_intact_streams_stay_intact_in_lenient_mode() {
    for k in [-1, 0, 1] {
        for eob in [false, true] {
            let data = pdfjs(k, eob);
            let f = FilterOptions::from_pdf(k, 81, 26).with_end_of_block(eob);
            let strict = ccitt::decode(&data, &f.options).unwrap();
            assert_eq!(strict.len(), 26 * 11);
            let l = decode_with(&data, &f.options, Recovery::Lenient).unwrap();
            assert!(l.is_intact(), "k{k} eob{eob}: {:?}", l.warnings);
            assert_eq!(l.data, strict, "k{k} eob{eob}");
            assert_eq!(l.bytes_consumed, data.len(), "k{k} eob{eob}");
            let fs = decode_filter(&data, &f).unwrap();
            let fl = decode_filter(&data, &f.clone().with_recovery(Recovery::Lenient)).unwrap();
            assert_eq!(
                (fl.rows, &fl.data, fl.bytes_consumed),
                (26, &fs.data, data.len())
            );
            assert_eq!(fs.data, strict);
            assert!(
                fl.warnings.is_empty() && fs.warnings.is_empty(),
                "k{k} eob{eob}"
            );
        }
    }
}

/// The same streams cut in half: every entry point that returns fewer rows
/// than `Rows` says where with a `Truncated`. (0.1.12's lenient
/// `decode_filter` returned 12 of the K 1 / `EndOfBlock` false stream's 26
/// rows with only a `ConcealedRow`.)
#[test]
fn pdfjs_cut_streams_report_the_missing_rows() {
    for k in [-1, 0, 1] {
        for eob in [false, true] {
            let full = pdfjs(k, eob);
            let data = &full[..full.len() / 2];
            let f = FilterOptions::from_pdf(k, 81, 26).with_end_of_block(eob);
            for r in [Recovery::Strict, Recovery::Lenient] {
                let Ok(d) = decode_filter(data, &f.clone().with_recovery(r)) else {
                    assert_eq!(r, Recovery::Strict);
                    continue;
                };
                assert!(d.rows < 26, "k{k} eob{eob} {r:?}");
                let t: Vec<_> = d
                    .warnings
                    .iter()
                    .filter(|w| w.kind == WarningKind::Truncated)
                    .collect();
                assert_eq!(t.len(), 1, "k{k} eob{eob} {r:?}: {:?}", d.warnings);
                assert_eq!(t[0].row, d.rows, "k{k} eob{eob} {r:?}");
                // The rows before the damage are the intact stream's.
                let whole = decode_filter(&full, &f).unwrap();
                let first = d.warnings[0].row as usize;
                assert_eq!(d.data[..first * 11], whole.data[..first * 11]);
            }
            let l = decode_with(data, &f.options, Recovery::Lenient).unwrap();
            assert_eq!(l.rows, 26);
            assert!(
                l.warnings.iter().any(|w| w.kind == WarningKind::Truncated),
                "k{k} eob{eob}"
            );
        }
    }
}

/// The intact-data gate: wherever strict `decode` succeeds on intact data,
/// lenient `decode_with` is intact and gives the same rows. Over every
/// Ghostscript-encoded parameter combination and the pdf.js streams.
#[test]
fn lenient_is_intact_wherever_strict_decodes_intact_data() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let mut checked = 0;
    for (sub, w, h) in [("ccitt-pdf", 123u32, 40u32), ("ccitt-pdfjs", 81, 26)] {
        for e in std::fs::read_dir(dir.join(sub)).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let Some(stem) = name.strip_suffix(".fax") else {
                continue;
            };
            let k: i32 = stem[1..stem.find('_').unwrap()].parse().unwrap();
            let data = std::fs::read(&p).unwrap();
            for rows in [Some(h), None] {
                let mut o = FilterOptions::from_pdf(k, w, h).options;
                o.rows = rows;
                o.encoded_byte_align = stem.contains("al1");
                let Ok(strict) = ccitt::decode(&data, &o) else {
                    continue;
                };
                let l = decode_with(&data, &o, Recovery::Lenient).unwrap();
                assert!(l.is_intact(), "{name} rows {rows:?}: {:?}", l.warnings);
                assert_eq!(l.data, strict, "{name} rows {rows:?}");
                checked += 1;
            }
        }
    }
    assert!(checked >= 30, "{checked}");
}
