//! CCITT T.4 (Group 3, 1-D and 2-D) and T.6 (Group 4) bilevel fax coding.
//!
//! Self-contained: no TIFF types, so a PDF `CCITTFaxDecode` filter can use it
//! directly. The [`Options`] fields map one to one onto the PDF filter
//! parameters: `K` selects [`Coding`] (`K < 0` is [`Coding::Group4`], `K = 0`
//! [`Coding::Group3_1D`], `K > 0` [`Coding::Group3_2D`]), `Columns`,
//! `Rows`, `EncodedByteAlign` and `BlackIs1` are fields of the same name.
//! [`FilterOptions`] and [`decode_filter`] add that filter's `EndOfLine`,
//! `EndOfBlock` and `DamagedRowsBeforeError`.
//!
//! Output is packed 1-bit rows, most significant bit first, each row padded to
//! a whole byte. With `black_is_1` (the TIFF convention, and what libtiff
//! produces before applying `PhotometricInterpretation`) a black pixel is a 1
//! bit; PDF's default `BlackIs1 = false` wants `black_is_1: false`.
//!
//! Decoding is bounded: every code consumes at least one bit, a row ends when
//! it reaches `columns`, and output never exceeds [`Options::max_output_bytes`].
//!
//! ```
//! use rusty_tiff::ccitt::{self, Coding, Options};
//! // 16x2 image: row 0 all white, row 1 left half black.
//! let pixels = [0x00, 0x00, 0xFF, 0x00];
//! let opts = Options::new(Coding::Group4, 16).with_rows(2);
//! let coded = ccitt::encode(&pixels, &opts).unwrap();
//! assert_eq!(ccitt::decode_g4(&coded, 16, 2, &opts).unwrap(), pixels);
//! ```

use std::fmt;
use std::sync::OnceLock;

/// The coding scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum Coding {
    /// Modified Huffman as TIFF compression 2 uses it: 1-D, no EOL codes,
    /// every row starting on a byte boundary.
    ModifiedHuffman,
    /// T.4 Group 3, 1-D: each row is preceded by an EOL code (TIFF
    /// compression 3 without the 2-D bit; PDF `K = 0`).
    Group3_1D,
    /// T.4 Group 3, 2-D: EOL plus a tag bit selecting 1-D or 2-D coding per
    /// row (TIFF compression 3 with `T4Options` bit 0; PDF `K > 0`).
    Group3_2D,
    /// T.6 Group 4: 2-D coding against the previous row, no EOLs, optional
    /// EOFB (TIFF compression 4; PDF `K < 0`).
    Group4,
}

/// Decoder (and encoder) parameters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// The coding scheme.
    pub coding: Coding,
    /// Pixels per row.
    pub columns: u32,
    /// Number of rows, if known. `None` decodes until an end-of-block /
    /// return-to-control code or the end of the data.
    pub rows: Option<u32>,
    /// Rows begin on byte boundaries (PDF `EncodedByteAlign`). For Group 3
    /// the fill before an EOL is skipped regardless of this flag.
    pub encoded_byte_align: bool,
    /// Black is a 1 bit in the output (input, for [`encode`]).
    pub black_is_1: bool,
    /// Upper bound on decoded bytes; exceeding it is an error.
    pub max_output_bytes: usize,
    /// For encoding [`Coding::Group3_2D`]: one 1-D row every `k` rows.
    pub k: u32,
}

impl Options {
    /// Options for `coding` at `columns` pixels per row, unknown row count,
    /// black = 1, no byte alignment, 256 MiB output cap, `k = 4`.
    #[must_use]
    pub fn new(coding: Coding, columns: u32) -> Self {
        Self {
            coding,
            columns,
            rows: None,
            encoded_byte_align: false,
            black_is_1: true,
            max_output_bytes: 256 << 20,
            k: 4,
        }
    }

    /// Set a known row count.
    #[must_use]
    pub fn with_rows(mut self, rows: u32) -> Self {
        self.rows = Some(rows);
        self
    }
}

/// A CCITT decoding (or encoding) failure, with the row it happened on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CcittError {
    /// Row index where decoding failed.
    pub row: u32,
    /// What went wrong.
    pub message: String,
}

impl fmt::Display for CcittError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "row {}: {}", self.row, self.message)
    }
}

impl std::error::Error for CcittError {}

mod recover;

/// How a decode treats damaged data.
///
/// [`Recovery::Strict`], the default, refuses data that breaks the coding
/// rules: an unknown code, an EOL code inside a row where none may be, data
/// that ends before the last row.
///
/// [`Recovery::Lenient`] decodes such data as far as it goes, the way libtiff
/// 4.7 (and so most fax viewers) does, and says what it repaired in
/// [`Decoding::warnings`] / [`Decoded::warnings`]. Intact data decodes
/// exactly as in strict mode, with no warnings. Some damage passes the strict
/// rules (they let a Group 3 row start without its EOL code, so bits a
/// damaged row left unused are read as the next row); libtiff's rules catch
/// it, and lenient mode then gives libtiff's reading with a warning.
///
/// A lenient picture is only as good as its warnings say. Rows with no
/// warning before the first one are exact. A [`WarningKind::ConcealedRow`]
/// row is exact up to the damage and white after it; in 2-D coding the rows
/// after it, up to the next 1-D row, are decoded against that repaired row
/// and can be wrong without a warning of their own. After a
/// [`WarningKind::Truncated`] row everything is fill. And a bit flip that
/// turns one valid code into another can't be seen by any decoder: the row
/// decodes, wrongly, with no warning, as it does in strict mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Recovery {
    /// Refuse damaged data (an error).
    #[default]
    Strict,
    /// Decode damaged data as far as it goes and report every repair.
    Lenient,
}

/// What a [`Warning`] reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum WarningKind {
    /// The row is damaged and was repaired; decoding went on after it.
    /// [`decode_with`] keeps the pixels decoded before the damage and makes
    /// the rest of the row white, as libtiff does. [`decode_filter`] (PDF
    /// `DamagedRowsBeforeError`) repeats the row before instead.
    ConcealedRow,
    /// Decoding stopped in this row: the data ended, or what followed could
    /// not be decoded at all. With a known row count the row keeps the pixels
    /// decoded before that point and the rest of it, and every later row, is
    /// white. Without one, the output ends here.
    Truncated,
    /// `EndOfLine` was set but a row had no EOL code; it was decoded anyway.
    /// The pixels are what the codes say; only the framing was missing.
    MissingEndOfLine,
}

/// A repair a lenient decode made (see [`Recovery`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Warning {
    /// The row it concerns (0-based, in output rows).
    pub row: u32,
    /// What happened.
    pub kind: WarningKind,
    /// Details, for a person.
    pub message: String,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "row {}: {}", self.row, self.message)
    }
}

/// What [`decode_with`] produced.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Decoding {
    /// Packed rows, as [`decode`] returns them.
    pub data: Vec<u8>,
    /// Rows in `data`: `rows` from the options when it is set.
    pub rows: u32,
    /// Bytes of the input the decode used: up to the end of the last row, or
    /// of the end-of-block code (RTC or EOFB) right after it, rounded up to
    /// a whole byte; the whole input when it ran out early. Bytes past this
    /// belong to whatever follows the image.
    pub bytes_consumed: usize,
    /// Every repair, in row order. Empty when the data decoded under the
    /// strict rules and libtiff's rules read the same pixels (and always
    /// empty in strict mode). With a row count, rows the data did not reach
    /// are reported as [`WarningKind::Truncated`] at the first of them.
    pub warnings: Vec<Warning>,
}

impl Decoding {
    /// No repair was needed: the data decoded under the strict rules, and
    /// this is the strict decode.
    #[must_use]
    pub fn is_intact(&self) -> bool {
        self.warnings.is_empty()
    }
}

fn err<T>(row: u32, msg: impl Into<String>) -> Result<T, CcittError> {
    Err(CcittError {
        row,
        message: msg.into(),
    })
}

// ---------------------------------------------------------------------------
// Code tables (ITU-T T.4 tables 2 and 3): (code, length, run).

const WHITE: &[(u16, u8, u16)] = &[
    (0b00110101, 8, 0),
    (0b000111, 6, 1),
    (0b0111, 4, 2),
    (0b1000, 4, 3),
    (0b1011, 4, 4),
    (0b1100, 4, 5),
    (0b1110, 4, 6),
    (0b1111, 4, 7),
    (0b10011, 5, 8),
    (0b10100, 5, 9),
    (0b00111, 5, 10),
    (0b01000, 5, 11),
    (0b001000, 6, 12),
    (0b000011, 6, 13),
    (0b110100, 6, 14),
    (0b110101, 6, 15),
    (0b101010, 6, 16),
    (0b101011, 6, 17),
    (0b0100111, 7, 18),
    (0b0001100, 7, 19),
    (0b0001000, 7, 20),
    (0b0010111, 7, 21),
    (0b0000011, 7, 22),
    (0b0000100, 7, 23),
    (0b0101000, 7, 24),
    (0b0101011, 7, 25),
    (0b0010011, 7, 26),
    (0b0100100, 7, 27),
    (0b0011000, 7, 28),
    (0b00000010, 8, 29),
    (0b00000011, 8, 30),
    (0b00011010, 8, 31),
    (0b00011011, 8, 32),
    (0b00010010, 8, 33),
    (0b00010011, 8, 34),
    (0b00010100, 8, 35),
    (0b00010101, 8, 36),
    (0b00010110, 8, 37),
    (0b00010111, 8, 38),
    (0b00101000, 8, 39),
    (0b00101001, 8, 40),
    (0b00101010, 8, 41),
    (0b00101011, 8, 42),
    (0b00101100, 8, 43),
    (0b00101101, 8, 44),
    (0b00000100, 8, 45),
    (0b00000101, 8, 46),
    (0b00001010, 8, 47),
    (0b00001011, 8, 48),
    (0b01010010, 8, 49),
    (0b01010011, 8, 50),
    (0b01010100, 8, 51),
    (0b01010101, 8, 52),
    (0b00100100, 8, 53),
    (0b00100101, 8, 54),
    (0b01011000, 8, 55),
    (0b01011001, 8, 56),
    (0b01011010, 8, 57),
    (0b01011011, 8, 58),
    (0b01001010, 8, 59),
    (0b01001011, 8, 60),
    (0b00110010, 8, 61),
    (0b00110011, 8, 62),
    (0b00110100, 8, 63),
    (0b11011, 5, 64),
    (0b10010, 5, 128),
    (0b010111, 6, 192),
    (0b0110111, 7, 256),
    (0b00110110, 8, 320),
    (0b00110111, 8, 384),
    (0b01100100, 8, 448),
    (0b01100101, 8, 512),
    (0b01101000, 8, 576),
    (0b01100111, 8, 640),
    (0b011001100, 9, 704),
    (0b011001101, 9, 768),
    (0b011010010, 9, 832),
    (0b011010011, 9, 896),
    (0b011010100, 9, 960),
    (0b011010101, 9, 1024),
    (0b011010110, 9, 1088),
    (0b011010111, 9, 1152),
    (0b011011000, 9, 1216),
    (0b011011001, 9, 1280),
    (0b011011010, 9, 1344),
    (0b011011011, 9, 1408),
    (0b010011000, 9, 1472),
    (0b010011001, 9, 1536),
    (0b010011010, 9, 1600),
    (0b011000, 6, 1664),
    (0b010011011, 9, 1728),
];

const BLACK: &[(u16, u8, u16)] = &[
    (0b0000110111, 10, 0),
    (0b010, 3, 1),
    (0b11, 2, 2),
    (0b10, 2, 3),
    (0b011, 3, 4),
    (0b0011, 4, 5),
    (0b0010, 4, 6),
    (0b00011, 5, 7),
    (0b000101, 6, 8),
    (0b000100, 6, 9),
    (0b0000100, 7, 10),
    (0b0000101, 7, 11),
    (0b0000111, 7, 12),
    (0b00000100, 8, 13),
    (0b00000111, 8, 14),
    (0b000011000, 9, 15),
    (0b0000010111, 10, 16),
    (0b0000011000, 10, 17),
    (0b0000001000, 10, 18),
    (0b00001100111, 11, 19),
    (0b00001101000, 11, 20),
    (0b00001101100, 11, 21),
    (0b00000110111, 11, 22),
    (0b00000101000, 11, 23),
    (0b00000010111, 11, 24),
    (0b00000011000, 11, 25),
    (0b000011001010, 12, 26),
    (0b000011001011, 12, 27),
    (0b000011001100, 12, 28),
    (0b000011001101, 12, 29),
    (0b000001101000, 12, 30),
    (0b000001101001, 12, 31),
    (0b000001101010, 12, 32),
    (0b000001101011, 12, 33),
    (0b000011010010, 12, 34),
    (0b000011010011, 12, 35),
    (0b000011010100, 12, 36),
    (0b000011010101, 12, 37),
    (0b000011010110, 12, 38),
    (0b000011010111, 12, 39),
    (0b000001101100, 12, 40),
    (0b000001101101, 12, 41),
    (0b000011011010, 12, 42),
    (0b000011011011, 12, 43),
    (0b000001010100, 12, 44),
    (0b000001010101, 12, 45),
    (0b000001010110, 12, 46),
    (0b000001010111, 12, 47),
    (0b000001100100, 12, 48),
    (0b000001100101, 12, 49),
    (0b000001010010, 12, 50),
    (0b000001010011, 12, 51),
    (0b000000100100, 12, 52),
    (0b000000110111, 12, 53),
    (0b000000111000, 12, 54),
    (0b000000100111, 12, 55),
    (0b000000101000, 12, 56),
    (0b000001011000, 12, 57),
    (0b000001011001, 12, 58),
    (0b000000101011, 12, 59),
    (0b000000101100, 12, 60),
    (0b000001011010, 12, 61),
    (0b000001100110, 12, 62),
    (0b000001100111, 12, 63),
    (0b0000001111, 10, 64),
    (0b000011001000, 12, 128),
    (0b000011001001, 12, 192),
    (0b000001011011, 12, 256),
    (0b000000110011, 12, 320),
    (0b000000110100, 12, 384),
    (0b000000110101, 12, 448),
    (0b0000001101100, 13, 512),
    (0b0000001101101, 13, 576),
    (0b0000001001010, 13, 640),
    (0b0000001001011, 13, 704),
    (0b0000001001100, 13, 768),
    (0b0000001001101, 13, 832),
    (0b0000001110010, 13, 896),
    (0b0000001110011, 13, 960),
    (0b0000001110100, 13, 1024),
    (0b0000001110101, 13, 1088),
    (0b0000001110110, 13, 1152),
    (0b0000001110111, 13, 1216),
    (0b0000001010010, 13, 1280),
    (0b0000001010011, 13, 1344),
    (0b0000001010100, 13, 1408),
    (0b0000001010101, 13, 1472),
    (0b0000001011010, 13, 1536),
    (0b0000001011011, 13, 1600),
    (0b0000001100100, 13, 1664),
    (0b0000001100101, 13, 1728),
];

/// Extended make-up codes 1792..=2560, shared by both colours.
const EXTENDED: &[(u16, u8, u16)] = &[
    (0b00000001000, 11, 1792),
    (0b00000001100, 11, 1856),
    (0b00000001101, 11, 1920),
    (0b000000010010, 12, 1984),
    (0b000000010011, 12, 2048),
    (0b000000010100, 12, 2112),
    (0b000000010101, 12, 2176),
    (0b000000010110, 12, 2240),
    (0b000000010111, 12, 2304),
    (0b000000011100, 12, 2368),
    (0b000000011101, 12, 2432),
    (0b000000011110, 12, 2496),
    (0b000000011111, 12, 2560),
];

const LOOKUP_BITS: u32 = 13;
const RUN_EOL: i16 = -2;
const RUN_INVALID: i16 = -1;

/// A 13-bit-indexed decode table entry: (code length, run or marker).
type RunTable = Vec<(u8, i16)>;

fn build_run_table(codes: &[(u16, u8, u16)]) -> RunTable {
    let mut t = vec![(0u8, RUN_INVALID); 1 << LOOKUP_BITS];
    let mut put = |code: u16, len: u8, val: i16| {
        let shift = LOOKUP_BITS - u32::from(len);
        let base = (code as usize) << shift;
        for e in &mut t[base..base + (1 << shift)] {
            *e = (len, val);
        }
    };
    for &(c, l, r) in codes.iter().chain(EXTENDED) {
        put(c, l, r as i16);
    }
    put(1, 12, RUN_EOL);
    t
}

fn tables() -> &'static (RunTable, RunTable) {
    static T: OnceLock<(RunTable, RunTable)> = OnceLock::new();
    T.get_or_init(|| (build_run_table(WHITE), build_run_table(BLACK)))
}

// 2-D mode codes, decoded from a 7-bit peek.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Pass,
    Horizontal,
    Vertical(i8),
    Extension,
    /// Seven zero bits: an EOL (or garbage) follows.
    Zeros,
}

fn mode_of(peek7: u32) -> (u8, Mode) {
    if peek7 & 0x40 != 0 {
        (1, Mode::Vertical(0))
    } else if peek7 & 0x20 != 0 {
        // 01x
        if peek7 & 0x10 != 0 {
            (3, Mode::Vertical(1))
        } else {
            (3, Mode::Vertical(-1))
        }
    } else if peek7 & 0x10 != 0 {
        (3, Mode::Horizontal) // 001
    } else if peek7 & 0x08 != 0 {
        (4, Mode::Pass) // 0001
    } else if peek7 & 0x04 != 0 {
        // 00001x
        if peek7 & 0x02 != 0 {
            (6, Mode::Vertical(2))
        } else {
            (6, Mode::Vertical(-2))
        }
    } else if peek7 & 0x02 != 0 {
        // 000001x
        if peek7 & 0x01 != 0 {
            (7, Mode::Vertical(3))
        } else {
            (7, Mode::Vertical(-3))
        }
    } else if peek7 & 0x01 != 0 {
        (7, Mode::Extension) // 0000001
    } else {
        (0, Mode::Zeros)
    }
}

// ---------------------------------------------------------------------------
// Bit reader.

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bit index just past the last 1 bit in `data` (0 if all zero).
    end_of_ones: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        let end_of_ones = data
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |i| i * 8 + 8 - data[i].trailing_zeros() as usize);
        Self {
            data,
            pos: 0,
            end_of_ones,
        }
    }
}

impl Bits<'_> {
    #[inline]
    fn peek(&self, n: u32) -> u32 {
        let byte = self.pos >> 3;
        let mut w = 0u32;
        for i in 0..4 {
            w = (w << 8) | u32::from(*self.data.get(byte + i).unwrap_or(&0));
        }
        (w << (self.pos & 7)) >> (32 - n)
    }
    #[inline]
    fn consume(&mut self, n: u32) {
        self.pos += n as usize;
    }
    fn total(&self) -> usize {
        self.data.len() * 8
    }
    fn overrun(&self) -> bool {
        self.pos > self.total()
    }
    fn at_end(&self) -> bool {
        self.pos >= self.total()
    }
    /// True when no 1 bit remains (end of data or only zero fill left).
    fn rest_is_zero(&self) -> bool {
        self.pos >= self.end_of_ones
    }
    fn align(&mut self) {
        self.pos = (self.pos + 7) & !7;
    }
    /// If the next bits are fill zeros then an EOL (>= 11 zeros, a 1),
    /// consume them and return true; otherwise consume nothing.
    fn take_eol(&mut self) -> bool {
        let total = self.total();
        let mut p = self.pos;
        while p < total && (self.data[p >> 3] >> (7 - (p & 7))) & 1 == 0 {
            p += 1;
        }
        if p < total && p - self.pos >= 11 {
            self.pos = p + 1;
            true
        } else {
            false
        }
    }
}

enum RowEnd {
    Done,
    /// An EOL code interrupted the row (the rest of the row is white).
    Eol,
}

/// Read one run of the given colour (make-up codes summed).
fn read_run(b: &mut Bits<'_>, white: bool, row: u32) -> Result<Option<u32>, CcittError> {
    let (wt, bt) = tables();
    let t = if white { wt } else { bt };
    let mut total = 0u32;
    loop {
        let (len, val) = t[b.peek(LOOKUP_BITS) as usize];
        if val == RUN_INVALID {
            return err(
                row,
                format!("invalid {} run code", if white { "white" } else { "black" }),
            );
        }
        b.consume(u32::from(len));
        if b.overrun() {
            return err(row, "data ended inside a run code");
        }
        if val == RUN_EOL {
            return Ok(None);
        }
        let v = val as u32;
        total += v;
        if v < 64 {
            return Ok(Some(total));
        }
        if total > 1 << 24 {
            return err(row, "run length overflow");
        }
    }
}

/// Append a changing element, cancelling a zero-length run.
#[inline]
fn push_change(cur: &mut Vec<u32>, p: u32, width: u32) {
    if p >= width {
        return;
    }
    if cur.last() == Some(&p) {
        cur.pop();
    } else {
        cur.push(p);
    }
}

fn decode_1d_row(
    b: &mut Bits<'_>,
    width: u32,
    cur: &mut Vec<u32>,
    row: u32,
) -> Result<RowEnd, CcittError> {
    cur.clear();
    let mut a0 = 0u32;
    let mut white = true;
    while a0 < width {
        let Some(run) = read_run(b, white, row)? else {
            return Ok(RowEnd::Eol);
        };
        let a1 = a0.saturating_add(run).min(width);
        push_change(cur, a1, width);
        a0 = a1;
        white = !white;
    }
    Ok(RowEnd::Done)
}

/// `reference` holds the previous row's changing elements followed by at
/// least three `width` sentinels.
fn decode_2d_row(
    b: &mut Bits<'_>,
    width: u32,
    reference: &[u32],
    cur: &mut Vec<u32>,
    row: u32,
) -> Result<RowEnd, CcittError> {
    cur.clear();
    let w = i64::from(width);
    let mut a0: i64 = -1;
    let mut white = true;
    let mut bi = 0usize;
    while a0 < w {
        // b1: first change on the reference line right of a0 whose colour is
        // opposite a0's (even index = change to black).
        while bi > 0 && i64::from(reference[bi - 1]) > a0 {
            bi -= 1;
        }
        let parity = usize::from(!white);
        while i64::from(reference[bi]) <= a0 || (bi & 1) != parity {
            bi += 1;
        }
        let b1 = i64::from(reference[bi]);
        let b2 = i64::from(reference[bi + 1]);

        let (len, mode) = mode_of(b.peek(7));
        match mode {
            Mode::Zeros => {
                if b.peek(12) == 1 {
                    b.consume(12);
                    if b.overrun() {
                        return err(row, "data ended inside an EOL");
                    }
                    return Ok(RowEnd::Eol);
                }
                return err(row, "invalid 2-D mode code");
            }
            Mode::Extension => return err(row, "uncompressed-mode extension not supported"),
            _ => {}
        }
        b.consume(u32::from(len));
        if b.overrun() {
            return err(row, "data ended inside a mode code");
        }
        match mode {
            Mode::Pass => {
                a0 = b2;
            }
            Mode::Horizontal => {
                let start = a0.max(0);
                let (Some(r1), Some(r2)) = (read_run(b, white, row)?, read_run(b, !white, row)?)
                else {
                    return err(row, "EOL inside horizontal mode");
                };
                let a1 = (start + i64::from(r1)).min(w);
                let a2 = (a1 + i64::from(r2)).min(w);
                push_change(cur, a1 as u32, width);
                push_change(cur, a2 as u32, width);
                a0 = a2;
            }
            Mode::Vertical(d) => {
                // A damaged code can put a1 left of a0; libtiff clamps it to
                // a0 (a zero-length run) and carries on, so does this. Every
                // mode consumes bits, so a stuck a0 still terminates.
                let a1 = (b1 + i64::from(d)).max(a0.max(0)).min(w);
                push_change(cur, a1 as u32, width);
                a0 = a1;
                white = !white;
            }
            Mode::Extension | Mode::Zeros => unreachable!(),
        }
    }
    Ok(RowEnd::Done)
}

/// Paint pixels `s..e` of a packed MSB-first row black: a head mask, whole
/// bytes, a tail mask. Setting one bit per pixel was 55% of a G4 decode.
#[inline]
fn paint_span(out: &mut [u8], s: usize, e: usize, black_is_1: bool) {
    if s >= e {
        return;
    }
    let (sb, eb) = (s >> 3, e >> 3);
    let head = 0xFFu8 >> (s & 7);
    // Bits of byte `eb` before `e` (none when `e` is byte-aligned).
    let tail = !(0xFFu8 >> (e & 7));
    let apply = |b: &mut u8, m: u8| {
        if black_is_1 {
            *b |= m;
        } else {
            *b &= !m;
        }
    };
    if sb == eb {
        apply(&mut out[sb], head & tail);
        return;
    }
    apply(&mut out[sb], head);
    let fill = if black_is_1 { 0xFF } else { 0 };
    let mid = &mut out[sb + 1..eb];
    if mid.len() <= 16 {
        for b in mid {
            *b = fill;
        }
    } else {
        mid.fill(fill);
    }
    if tail != 0 {
        apply(&mut out[eb], tail);
    }
}

fn render_row(changes: &[u32], width: u32, out: &mut [u8], black_is_1: bool) {
    // White background; padding bits are cleared below so they are always 0.
    out.fill(if black_is_1 { 0 } else { 0xFF });
    let mut k = 0;
    while k < changes.len() {
        let s = changes[k] as usize;
        let e = changes.get(k + 1).map_or(width, |&x| x) as usize;
        paint_span(out, s, e, black_is_1);
        k += 2;
    }
    if !black_is_1 && !width.is_multiple_of(8) {
        let last = out.len() - 1;
        out[last] &= 0xFFu8 << (8 - width % 8);
    }
}

/// Decode with explicit options. Returns packed rows (see the module docs).
pub fn decode(data: &[u8], opts: &Options) -> Result<Vec<u8>, CcittError> {
    let mut out = Vec::new();
    decode_append(data, opts, &mut out)?;
    Ok(out)
}

/// [`decode`], appending the rows to `out`: each row is rendered straight
/// into its place (no per-row buffer copy, and the TIFF decoder needs no
/// copy of a whole decoded strip into the image).
pub(crate) fn decode_append(
    data: &[u8],
    opts: &Options,
    out: &mut Vec<u8>,
) -> Result<(), CcittError> {
    decode_core(data, opts, out).map(|_| ())
}

/// [`decode_append`], returning the rows decoded, the bit position the last
/// one ended at and (Group 3) how many rows had an EOL code before them.
// In line, so `decode_append` compiles to the loop it was before this was
// split out of it (the extra results are dead there).
#[allow(clippy::inline_always)]
#[inline(always)]
fn decode_core(
    data: &[u8],
    opts: &Options,
    out: &mut Vec<u8>,
) -> Result<(u32, usize, u32), CcittError> {
    let width = opts.columns;
    if width == 0 || width > 1 << 20 {
        return err(0, format!("unsupported column count {width}"));
    }
    let stride = width.div_ceil(8) as usize;
    if let Some(rows) = opts.rows {
        if (rows as usize).saturating_mul(stride) > opts.max_output_bytes {
            return err(0, "output would exceed max_output_bytes");
        }
    }
    let base = out.len();
    out.reserve(opts.rows.map_or(0, |r| r as usize * stride));
    let mut b = Bits::new(data);
    let mut reference: Vec<u32> = vec![width; 3];
    let mut cur: Vec<u32> = Vec::new();
    let mut eol_pending = false;
    let mut row: u32 = 0;
    let mut eol_rows: u32 = 0;

    loop {
        if let Some(rows) = opts.rows {
            if row >= rows {
                break;
            }
        } else if b.rest_is_zero() {
            // Unknown row count: trailing fill (or nothing) ends the image.
            break;
        } else if out.len() - base + stride > opts.max_output_bytes {
            return err(row, "output would exceed max_output_bytes");
        }
        let end = match opts.coding {
            Coding::ModifiedHuffman => {
                b.align();
                if b.at_end() {
                    if opts.rows.is_none() {
                        break;
                    }
                    return err(row, "data ended");
                }
                decode_1d_row(&mut b, width, &mut cur, row)?
            }
            Coding::Group4 => {
                if opts.encoded_byte_align {
                    b.align();
                }
                // EOFB (two EOLs) ends the image.
                if b.peek(24) == 0x001001 {
                    break;
                }
                if b.at_end() {
                    if opts.rows.is_none() {
                        break;
                    }
                    return err(row, "data ended");
                }
                decode_2d_row(&mut b, width, &reference, &mut cur, row)?
            }
            Coding::Group3_1D | Coding::Group3_2D => {
                let row_start = b.pos;
                let mut had_eol = eol_pending || b.take_eol();
                if !had_eol && opts.encoded_byte_align {
                    b.align();
                    had_eol = b.take_eol();
                }
                eol_pending = false;
                if had_eol {
                    // Another EOL straight away (after an optional tag bit in
                    // 2-D mode) is RTC: end of page.
                    let save = b.pos;
                    if opts.coding == Coding::Group3_2D {
                        b.consume(1);
                    }
                    if b.take_eol() {
                        // `decode_with` measures the RTC from its start.
                        b.pos = row_start;
                        break;
                    }
                    b.pos = save;
                }
                // Rows framed by an EOL (RTC's first EOL frames none).
                eol_rows += u32::from(had_eol);
                if b.at_end() {
                    if opts.rows.is_none() {
                        break;
                    }
                    return err(row, "data ended");
                }
                let two_d = if opts.coding == Coding::Group3_2D {
                    let tag = b.peek(1);
                    b.consume(1);
                    tag == 0
                } else {
                    false
                };
                if two_d {
                    decode_2d_row(&mut b, width, &reference, &mut cur, row)?
                } else {
                    decode_1d_row(&mut b, width, &mut cur, row)?
                }
            }
        };
        if matches!(end, RowEnd::Eol) {
            match opts.coding {
                Coding::Group3_1D | Coding::Group3_2D => {
                    // A premature EOL: keep what was decoded, rest white, and
                    // let the EOL frame the next row.
                    eol_pending = true;
                }
                Coding::Group4 => {
                    if cur.is_empty() {
                        // EOFB at a row start.
                        break;
                    }
                    return err(row, "EOL inside a Group 4 row");
                }
                Coding::ModifiedHuffman => return err(row, "EOL in Modified Huffman data"),
            }
        }
        let at = out.len();
        out.resize(at + stride, 0);
        render_row(&cur, width, &mut out[at..], opts.black_is_1);
        reference.clear();
        reference.extend_from_slice(&cur);
        reference.extend_from_slice(&[width; 3]);
        row += 1;
    }
    if let Some(rows) = opts.rows {
        if row < rows {
            return err(row, format!("only {row} of {rows} rows present"));
        }
    }
    Ok((row, b.pos, eol_rows))
}

/// [`decode`] with a choice of [`Recovery`], reporting the rows, the bytes
/// of input used and, in lenient mode, every repair.
///
/// In strict mode the output is [`decode`]'s, and so are the errors. In
/// lenient mode damaged data is decoded the way libtiff decodes it (see
/// [`Recovery`]); the only errors are bad options (`columns` 0 or over
/// 2^20, output over `max_output_bytes`).
///
/// This is the TIFF reading: lenient mode repairs by libtiff's rules, which
/// assume TIFF's framing (every Group 3 row after an EOL code, a known row
/// count, no end-of-block code to look for). Data the strict rules accept
/// is never changed unless libtiff's rules read its pixels differently, and
/// then only Group 3 data framed with EOL codes, or Group 4 / Modified
/// Huffman. PDF and PostScript callers want [`decode_filter`] with the
/// filter's parameters (`EndOfLine`, `EndOfBlock`, `Rows`,
/// `DamagedRowsBeforeError`), which repairs by those instead.
///
/// ```
/// use rusty_tiff::ccitt::{self, Coding, Options, Recovery, WarningKind};
/// // 16x4, Group 3 1-D: every row starts with an EOL code.
/// let pixels = [0x00, 0x00, 0xFF, 0x00, 0x0F, 0xF0, 0x00, 0x00];
/// let opts = Options::new(Coding::Group3_1D, 16).with_rows(4);
/// let mut coded = ccitt::encode(&pixels, &opts).unwrap();
/// let whole = ccitt::decode_with(&coded, &opts, Recovery::Strict).unwrap();
/// assert_eq!((whole.data.as_slice(), whole.bytes_consumed), (&pixels[..], coded.len()));
///
/// coded.truncate(7); // the data now ends inside row 2
/// assert!(ccitt::decode(&coded, &opts).is_err());
/// let cut = ccitt::decode_with(&coded, &opts, Recovery::Lenient).unwrap();
/// assert_eq!(cut.data[..4], pixels[..4]); // rows 0 and 1 are intact
/// assert_eq!(cut.data[6..], [0, 0]); // the last row is white
/// assert_eq!(cut.warnings[0].kind, WarningKind::Truncated);
/// ```
pub fn decode_with(
    data: &[u8],
    opts: &Options,
    recovery: Recovery,
) -> Result<Decoding, CcittError> {
    let mut out = Vec::new();
    let strict = match decode_core(data, opts, &mut out) {
        Ok((rows, pos, eol_rows)) => {
            let mut b = Bits::new(data);
            b.pos = pos;
            skip_end_code(&mut b, opts.coding, opts.encoded_byte_align);
            let intact = Decoding {
                data: out,
                rows,
                bytes_consumed: bytes_of(&b),
                warnings: Vec::new(),
            };
            let g3 = matches!(opts.coding, Coding::Group3_1D | Coding::Group3_2D);
            // libtiff's rules need an EOL code before every Group 3 row and
            // know no byte-aligned Group 3 or 4 (PDF's EncodedByteAlign):
            // data like that which decodes is as good as it gets. Group 3
            // rows without EOL codes are like that unless an EOL code hides
            // in the bits the rows were read from, or follows the end of the
            // decode (past the RTC, if there is one): those are EOL-framed
            // rows that damage made the strict rules read another way. An
            // RTC alone does not count: EOL-less PDF data ends with one.
            let no_eols = g3 && eol_rows == 0 && !has_eol_outside(data, pos..b.pos);
            if recovery == Recovery::Strict || no_eols || opts.encoded_byte_align {
                return Ok(intact);
            }
            Ok(intact)
        }
        Err(e) => Err(e),
    };
    let width = opts.columns;
    let stride = width.div_ceil(8) as usize;
    let bad_options = width == 0
        || width > 1 << 20
        || opts
            .rows
            .is_some_and(|r| (r as usize).saturating_mul(stride) > opts.max_output_bytes);
    let e = match strict {
        Err(e) if recovery == Recovery::Strict || bad_options => return Err(e),
        s => s,
    };
    let mut out = Vec::new();
    let mut warnings = recover::Warnings::default();
    let done = match recover::decode(
        data,
        opts.coding,
        width,
        opts.rows,
        opts.encoded_byte_align,
        &mut out,
        opts.max_output_bytes,
        &mut warnings,
    ) {
        Ok(done) => done,
        Err(_) if e.is_ok() => return e,
        Err(row) => {
            return err(row, "output would exceed max_output_bytes");
        }
    };
    if !opts.black_is_1 {
        for row in out.chunks_exact_mut(stride) {
            for byte in row.iter_mut() {
                *byte = !*byte;
            }
            if !width.is_multiple_of(8) {
                row[stride - 1] &= 0xFFu8 << (8 - width % 8);
            }
        }
    }
    let rows = opts.rows.unwrap_or(done.rows);
    let mut warnings = warnings.list;
    // Rows the decode never reached are fill: say where they start.
    if let Some(n) = opts.rows {
        if done.rows < n && !warnings.iter().any(|w| w.kind == WarningKind::Truncated) {
            warnings.push(Warning {
                row: done.rows,
                kind: WarningKind::Truncated,
                message: format!("only {} of {n} rows decoded; the rest are white", done.rows),
            });
        }
    }
    let e = match e {
        // Where both rule sets read the same pixels, the strict decode
        // stands and nothing was repaired, whatever libtiff's rules would
        // have warned about.
        Ok(intact) if intact.data == out => return Ok(intact),
        // The strict rules accepted the data but libtiff's read it
        // differently: damage the strict rules let pass (a Group 3 row
        // without its EOL code reads the bits a damaged row left as the
        // next row). libtiff's reading wins, with its warnings, or the first
        // row where the two part.
        Ok(_) if !warnings.is_empty() => {
            return Ok(Decoding {
                data: out,
                rows,
                bytes_consumed: done.bits.div_ceil(8).min(data.len()),
                warnings,
            })
        }
        Ok(intact) => {
            let at = intact
                .data
                .chunks(stride)
                .zip(out.chunks(stride))
                .position(|(a, b)| a != b)
                .unwrap_or(0) as u32;
            warnings.push(Warning {
                row: at,
                kind: WarningKind::ConcealedRow,
                message: "the codes from this row on read differently under the strict \
                          rules; damaged data, decoded as libtiff decodes it"
                    .into(),
            });
            return Ok(Decoding {
                data: out,
                rows,
                bytes_consumed: done.bits.div_ceil(8).min(data.len()),
                warnings,
            });
        }
        Err(e) => e,
    };
    if warnings.is_empty() {
        // The strict decoder refused something libtiff's rules let pass
        // (say a row with no EOL code before it): still a repair.
        warnings.push(Warning {
            row: e.row,
            kind: WarningKind::ConcealedRow,
            message: e.message,
        });
    }
    Ok(Decoding {
        data: out,
        rows,
        bytes_consumed: done.bits.div_ceil(8).min(data.len()),
        warnings,
    })
}

/// Whether the data holds an EOL code anywhere: eleven zero bits, then a 1.
fn has_eol(data: &[u8]) -> bool {
    let mut zeros = 0u32;
    for &byte in data {
        if byte == 0 {
            zeros += 8;
            continue;
        }
        // Zero runs inside a byte are shorter than 11: only the run that
        // reaches into this byte from the ones before can make an EOL.
        if zeros + byte.leading_zeros() >= 11 {
            return true;
        }
        zeros = byte.trailing_zeros();
    }
    false
}

/// Whether the data holds an EOL code (eleven zero bits, then a 1) outside
/// the bit range `skip` (an end-of-block code already accounted for).
fn has_eol_outside(data: &[u8], skip: std::ops::Range<usize>) -> bool {
    if skip.is_empty() {
        return has_eol(data);
    }
    let mut zeros = 0usize;
    for (i, &byte) in data.iter().enumerate() {
        let base = i * 8;
        if base + 8 <= skip.start || base >= skip.end {
            // A whole byte outside the range.
            if byte == 0 {
                zeros += 8;
                continue;
            }
            if zeros + byte.leading_zeros() as usize >= 11 {
                return true;
            }
            zeros = byte.trailing_zeros() as usize;
            continue;
        }
        for k in 0..8 {
            let at = base + k;
            if skip.contains(&at) {
                zeros = 0;
            } else if byte & (0x80 >> k) == 0 {
                zeros += 1;
            } else {
                if zeros >= 11 {
                    return true;
                }
                zeros = 0;
            }
        }
    }
    false
}

/// Bytes used up to the reader's position, rounded up, within the data.
fn bytes_of(b: &Bits<'_>) -> usize {
    b.pos.div_ceil(8).min(b.data.len())
}

/// Consume the end-of-block code that follows the last row, if one does:
/// EOFB for Group 4 (byte-aligned with `encoded_byte_align` when it is
/// there), RTC for Group 3 (two or more EOL codes, the 2-D tag bit after
/// each). A lone EOL is left alone: the zero fill after the last row and
/// the bytes after the image (PostScript, in an EPS file) can look like
/// one, and the decode must not run into them.
fn skip_end_code(b: &mut Bits<'_>, coding: Coding, aligned: bool) {
    match coding {
        Coding::ModifiedHuffman => b.align(),
        Coding::Group4 => {
            let save = b.pos;
            if aligned && b.peek(24) != 0x00_1001 {
                b.align();
            }
            if b.peek(24) == 0x00_1001 {
                b.consume(24);
            } else {
                b.pos = save;
            }
        }
        Coding::Group3_1D | Coding::Group3_2D => {
            if at_rtc(b, coding) {
                skip_eols(b, coding, 6);
            }
        }
    }
}

/// Consume a run of up to `max` EOL codes (with fill). In 2-D a tag bit
/// after an EOL is consumed when another EOL follows it, or when it ends a
/// run of two or more (RTC's last tag bit). At most RTC's six: the zero fill
/// after the last one and the bytes after the image can look like another.
fn skip_eols(b: &mut Bits<'_>, coding: Coding, max: u32) {
    let mut n = 0u32;
    while n < max && b.take_eol() {
        n += 1;
        if coding == Coding::Group3_2D && b.peek(1) == 1 {
            let save = b.pos;
            b.consume(1);
            if n < 2 && !at_eol(b, Coding::Group3_1D) {
                b.pos = save;
                break;
            }
        }
    }
}

/// Decode Group 4 (T.6) data of `width` x `height` pixels. `opts.coding`,
/// `columns` and `rows` are overridden; the other fields apply.
pub fn decode_g4(
    data: &[u8],
    width: u32,
    height: u32,
    opts: &Options,
) -> Result<Vec<u8>, CcittError> {
    let o = Options {
        coding: Coding::Group4,
        columns: width,
        rows: Some(height),
        ..opts.clone()
    };
    decode(data, &o)
}

/// Decode Group 3 (T.4) data, 1-D or 2-D per `two_d`.
pub fn decode_g3(
    data: &[u8],
    width: u32,
    height: u32,
    two_d: bool,
    opts: &Options,
) -> Result<Vec<u8>, CcittError> {
    let o = Options {
        coding: if two_d {
            Coding::Group3_2D
        } else {
            Coding::Group3_1D
        },
        columns: width,
        rows: Some(height),
        ..opts.clone()
    };
    decode(data, &o)
}

// ---------------------------------------------------------------------------
// PDF CCITTFaxDecode semantics.

/// Decoder parameters with the PDF `CCITTFaxDecode` end conditions
/// (ISO 32000-1, 7.4.6): [`Options`] plus `EndOfLine`, `EndOfBlock` and
/// `DamagedRowsBeforeError`. Used by [`decode_filter`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct FilterOptions {
    /// Coding, columns, rows, alignment, polarity and the output cap.
    pub options: Options,
    /// `EndOfLine`: an EOL code is required before every Group 3 row. EOL
    /// codes are accepted either way. Default false.
    ///
    /// The requirement is the standard's (ISO 32000-1 table 11: the codes
    /// "shall" be present), so in strict mode a row without one is an error,
    /// and with no `damaged_rows_before_error` the decode fails at row 0 on
    /// data that has none at all. Writers do set the flag on such data, and
    /// viewers read it anyway: [`Recovery::Lenient`] decodes the rows and
    /// reports one [`WarningKind::MissingEndOfLine`].
    pub end_of_line: bool,
    /// `EndOfBlock`: the data ends with an end-of-block code (EOFB or RTC),
    /// which overrides `rows`: rows are decoded until it, or until the data
    /// ends. If false, decoding stops after `rows` rows or at the end of the
    /// data, whichever comes first. Default true.
    ///
    /// Writers often leave the code out, so data that ends at a row boundary
    /// is accepted either way, unless `rows` asks for more; and bytes after
    /// `rows` rows that do not decode are ignored.
    ///
    /// Whenever the output has fewer rows than `rows` (in either mode, and
    /// whichever way it came to end) [`Decoded::warnings`] holds a
    /// [`WarningKind::Truncated`] at the first missing row.
    pub end_of_block: bool,
    /// `DamagedRowsBeforeError`: how many damaged rows to tolerate. It applies
    /// only if `end_of_line` is set and the coding is Group 3. A damaged row
    /// is replaced by the row before it, or by a white row if that one was
    /// damaged too, and decoding resumes at the next EOL. Default 0.
    pub damaged_rows_before_error: u32,
    /// What to do with damaged data. Default [`Recovery::Strict`].
    ///
    /// [`Recovery::Lenient`] never fails on damaged data:
    /// - Group 3 rows without an EOL code are decoded even when
    ///   `end_of_line` is set (one [`WarningKind::MissingEndOfLine`]).
    /// - Once the data has had an EOL code, any number of damaged rows are
    ///   repaired as `damaged_rows_before_error` repairs them
    ///   ([`WarningKind::ConcealedRow`] each).
    /// - Damage with no EOL code to resume at (Group 4, Modified Huffman,
    ///   Group 3 without EOLs), and data that ends before `rows` rows or the
    ///   end-of-block code, end the output there
    ///   ([`WarningKind::Truncated`]); the rows before are returned.
    pub recovery: Recovery,
}

impl FilterOptions {
    /// The PDF defaults for the end conditions around `options`.
    #[must_use]
    pub fn new(options: Options) -> Self {
        Self {
            options,
            end_of_line: false,
            end_of_block: true,
            damaged_rows_before_error: 0,
            recovery: Recovery::Strict,
        }
    }

    /// Set [`FilterOptions::recovery`].
    #[must_use]
    pub fn with_recovery(mut self, v: Recovery) -> Self {
        self.recovery = v;
        self
    }

    /// The PDF filter's parameters as they appear in `DecodeParms`: `K`,
    /// `Columns` and `Rows` (0 or absent: unknown). Everything else gets its
    /// PDF default, including `BlackIs1 = false`.
    #[must_use]
    pub fn from_pdf(k: i32, columns: u32, rows: u32) -> Self {
        let coding = match k {
            0 => Coding::Group3_1D,
            1.. => Coding::Group3_2D,
            _ => Coding::Group4,
        };
        let mut o = Options::new(coding, columns);
        o.rows = (rows != 0).then_some(rows);
        o.black_is_1 = false;
        if k > 0 {
            o.k = k as u32;
        }
        Self::new(o)
    }

    /// Set [`FilterOptions::end_of_line`].
    #[must_use]
    pub fn with_end_of_line(mut self, v: bool) -> Self {
        self.end_of_line = v;
        self
    }

    /// Set [`FilterOptions::end_of_block`].
    #[must_use]
    pub fn with_end_of_block(mut self, v: bool) -> Self {
        self.end_of_block = v;
        self
    }

    /// Set [`FilterOptions::damaged_rows_before_error`].
    #[must_use]
    pub fn with_damaged_rows_before_error(mut self, v: u32) -> Self {
        self.damaged_rows_before_error = v;
        self
    }

    /// Set `EncodedByteAlign`.
    #[must_use]
    pub fn with_encoded_byte_align(mut self, v: bool) -> Self {
        self.options.encoded_byte_align = v;
        self
    }

    /// Set `BlackIs1`.
    #[must_use]
    pub fn with_black_is_1(mut self, v: bool) -> Self {
        self.options.black_is_1 = v;
        self
    }
}

/// What [`decode_filter`] produced.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Decoded {
    /// Packed rows, as [`decode`] returns them.
    pub data: Vec<u8>,
    /// Rows in `data`. The end-of-block code decides, so this can differ from
    /// `rows` in the options.
    pub rows: u32,
    /// How many of them replace damaged ones.
    pub damaged_rows: u32,
    /// Bytes of the input the decode used: through the end-of-block code
    /// (and any EOL codes right after the last row), or through the last
    /// row when there is none, rounded up to a whole byte. When the output
    /// was cut short by damage ([`WarningKind::Truncated`]), the bytes up to
    /// where decoding stopped. A PostScript `CCITTFaxDecode` filter reads on
    /// from here.
    pub bytes_consumed: usize,
    /// Every repair: the damaged rows, and in lenient mode missing EOL codes
    /// and where the output was cut short. Empty for intact data.
    pub warnings: Vec<Warning>,
}

/// How one row attempt ended.
enum Next {
    Row,
    EndOfBlock,
    /// The data is used up, at a row boundary.
    EndOfData,
}

/// Decode with the PDF filter's end-of-line, end-of-block and damaged-row
/// rules. [`decode`] is the simpler call for data of known height.
///
/// ```
/// use rusty_tiff::ccitt::{self, FilterOptions};
/// // /K -1 /Columns 16, rows unknown, BlackIs1 false.
/// let f = FilterOptions::from_pdf(-1, 16, 0);
/// let mut enc = f.options.clone();
/// enc.rows = Some(2);
/// let pixels = [0xFF, 0xFF, 0x00, 0xFF];
/// let coded = ccitt::encode(&pixels, &enc).unwrap();
/// let out = ccitt::decode_filter(&coded, &f).unwrap();
/// assert_eq!((out.rows, &out.data[..]), (2, &pixels[..]));
/// ```
pub fn decode_filter(data: &[u8], opts: &FilterOptions) -> Result<Decoded, CcittError> {
    let o = &opts.options;
    let width = o.columns;
    if width == 0 || width > 1 << 20 {
        return err(0, format!("unsupported column count {width}"));
    }
    let stride = width.div_ceil(8) as usize;
    let g3 = matches!(o.coding, Coding::Group3_1D | Coding::Group3_2D);
    let lenient = opts.recovery == Recovery::Lenient;
    let mut out = Decoded {
        data: Vec::new(),
        rows: 0,
        damaged_rows: 0,
        bytes_consumed: 0,
        warnings: Vec::new(),
    };
    let mut r = RowReader {
        b: Bits::new(data),
        reference: vec![width; 3],
        cur: Vec::new(),
        eol_pending: false,
        // In lenient mode only EOL codes really in the data count.
        eols: opts.end_of_line && !lenient,
        lenient,
        warnings: Vec::new(),
    };
    // Changing elements of the last row, which a damaged one repeats, and
    // whether that row was itself damaged.
    let mut previous: Vec<u32> = Vec::new();
    let mut previous_damaged = true;
    // Where the last row ended.
    let mut end = 0usize;
    // How the loop ended: at an end-of-block code (consumed after the loop),
    // after the rows asked for (EOL codes or an EOFB right after them are
    // consumed too), or elsewhere (nothing more is consumed).
    let mut at_block_end = false;
    // Group 3: the reader stopped at the RTC's first EOL, not past it.
    let mut rtc_ahead = false;
    let mut after_rows = false;
    loop {
        let row = out.rows;
        let enough = o.rows.is_some_and(|n| row >= n);
        if enough && !opts.end_of_block {
            after_rows = true;
            break;
        }
        let before = r.b.pos;
        let damage = match r.next(opts, row) {
            Ok(Next::Row) => None,
            Ok(Next::EndOfBlock) => {
                at_block_end = true;
                rtc_ahead = r.b.pos == before;
                break;
            }
            Ok(Next::EndOfData) => {
                if opts.end_of_block && o.rows.is_some_and(|n| row < n) {
                    if !lenient {
                        return err(row, "data ended before the end-of-block code");
                    }
                    let n = o.rows.unwrap_or(0);
                    r.warnings.push(Warning {
                        row,
                        kind: WarningKind::Truncated,
                        message: format!("data ended after {row} of {n} rows"),
                    });
                }
                break;
            }
            // Past the declared rows there was no end-of-block code to find.
            Err(_) if enough => {
                after_rows = true;
                break;
            }
            Err(e) => {
                // Damaged rows are repaired only where an EOL code can
                // frame the next row.
                let tolerant = g3 && if lenient { r.eols } else { opts.end_of_line };
                if tolerant && (lenient || out.damaged_rows < opts.damaged_rows_before_error) {
                    Some(e.message)
                } else if lenient {
                    r.warnings.push(Warning {
                        row,
                        kind: WarningKind::Truncated,
                        message: format!("{}; no EOL code to resume at, output ends", e.message),
                    });
                    end = r.b.pos.min(r.b.total());
                    break;
                } else {
                    return Err(e);
                }
            }
        };
        let damaged = damage.is_some();
        if let Some(message) = damage {
            if !r.eol_pending {
                while !r.b.rest_is_zero() && !r.eol_pending {
                    r.eol_pending = r.b.take_eol();
                    if !r.eol_pending {
                        r.b.consume(1);
                    }
                }
            }
            out.damaged_rows += 1;
            r.warnings.push(Warning {
                row,
                kind: WarningKind::ConcealedRow,
                message: format!("{message}; row replaced by the one before"),
            });
            r.cur.clear();
            if !previous_damaged {
                r.cur.extend_from_slice(&previous);
            }
        }
        if out.data.len() + stride > o.max_output_bytes {
            return err(row, "output would exceed max_output_bytes");
        }
        let at = out.data.len();
        out.data.resize(at + stride, 0);
        render_row(&r.cur, width, &mut out.data[at..], o.black_is_1);
        r.reference.clear();
        r.reference.extend_from_slice(&r.cur);
        r.reference.extend_from_slice(&[width; 3]);
        previous.clone_from(&r.cur);
        previous_damaged = damaged;
        out.rows += 1;
        // A damaged row ends where its EOL code starts (already consumed).
        end = r.b.pos;
    }
    if at_block_end {
        // The reader stands at the code, or for Group 3 just past its first
        // EOL (before a 2-D tag bit).
        if g3 {
            let save = r.b.pos;
            if o.coding == Coding::Group3_2D && r.b.peek(1) == 1 {
                r.b.consume(1);
                if !at_eol(&mut r.b, Coding::Group3_1D) {
                    r.b.pos = save;
                }
            }
            // Unless the reader is at its start, the first of RTC's six EOLs
            // is behind it.
            skip_eols(&mut r.b, o.coding, if rtc_ahead { 6 } else { 5 });
        } else if r.b.peek(24) == 0x00_1001 || o.encoded_byte_align {
            skip_end_code(&mut r.b, o.coding, o.encoded_byte_align);
        } else if r.b.peek(12) == 1 {
            // The second half of an EOFB whose first EOL ended a row.
            r.b.consume(12);
        }
        end = r.b.pos;
    } else if after_rows && o.coding != Coding::ModifiedHuffman {
        r.b.pos = end;
        skip_end_code(&mut r.b, o.coding, o.encoded_byte_align);
        end = r.b.pos;
    } else if o.coding == Coding::ModifiedHuffman {
        end = end.div_ceil(8) * 8;
    }
    out.bytes_consumed = end.div_ceil(8).min(data.len());
    // Fewer rows than `rows` asked for: say where the output ends, however
    // it came to end (data used up, damage with nothing to resume at), in
    // either mode.
    if let Some(n) = o.rows {
        if out.rows < n && !r.warnings.iter().any(|w| w.kind == WarningKind::Truncated) {
            r.warnings.push(Warning {
                row: out.rows,
                kind: WarningKind::Truncated,
                message: format!(
                    "the data gave {} of {n} rows; the output ends there",
                    out.rows
                ),
            });
        }
    }
    out.warnings = r.warnings;
    Ok(out)
}

struct RowReader<'a> {
    b: Bits<'a>,
    reference: Vec<u32>,
    cur: Vec<u32>,
    /// An EOL has been consumed that belongs to the next row.
    eol_pending: bool,
    /// Rows have EOLs (always expected when required, in strict mode).
    eols: bool,
    /// [`Recovery::Lenient`].
    lenient: bool,
    warnings: Vec<Warning>,
}

/// Whether an EOL follows, after the tag bit of the one before in 2-D mode.
fn at_eol(b: &mut Bits<'_>, coding: Coding) -> bool {
    let save = b.pos;
    if coding == Coding::Group3_2D {
        b.consume(1);
    }
    let found = b.take_eol();
    b.pos = save;
    found
}

/// Whether two EOLs in a row follow.
fn at_rtc(b: &mut Bits<'_>, coding: Coding) -> bool {
    let save = b.pos;
    let found = b.take_eol() && at_eol(b, coding);
    b.pos = save;
    found
}

impl RowReader<'_> {
    /// Decode the next row into `cur`. After an error nothing but the bit
    /// position (and `eol_pending`) is meaningful.
    fn next(&mut self, opts: &FilterOptions, row: u32) -> Result<Next, CcittError> {
        let o = &opts.options;
        let width = o.columns;
        let b = &mut self.b;
        let mut two_d = o.coding == Coding::Group4;
        match o.coding {
            Coding::ModifiedHuffman => b.align(),
            Coding::Group4 => {
                if o.encoded_byte_align {
                    b.align();
                }
                if b.peek(24) == 0x00_1001 {
                    return Ok(Next::EndOfBlock);
                }
            }
            Coding::Group3_1D | Coding::Group3_2D => {
                let had_eol = if self.eol_pending {
                    self.eol_pending = false;
                    true
                } else if o.encoded_byte_align && !self.eols {
                    // Alignment zeros and a code that starts with zeros can
                    // look like an EOL: without EOLs so far, only one at the
                    // boundary counts. RTC need not be aligned.
                    if at_rtc(b, o.coding) {
                        return Ok(Next::EndOfBlock);
                    }
                    b.align();
                    b.take_eol()
                } else {
                    b.take_eol() || {
                        if o.encoded_byte_align {
                            b.align();
                        }
                        b.take_eol()
                    }
                };
                self.eols |= had_eol;
                // Another EOL straight away is RTC.
                if had_eol && at_eol(b, o.coding) {
                    return Ok(Next::EndOfBlock);
                }
                if b.rest_is_zero() {
                    return Ok(Next::EndOfData);
                }
                if opts.end_of_line && !had_eol {
                    if !self.lenient {
                        return err(row, "end-of-line code missing");
                    }
                    if !self
                        .warnings
                        .iter()
                        .any(|w| w.kind == WarningKind::MissingEndOfLine)
                    {
                        self.warnings.push(Warning {
                            row,
                            kind: WarningKind::MissingEndOfLine,
                            message:
                                "EndOfLine is set but the row has no EOL code; decoded without"
                                    .into(),
                        });
                    }
                }
                if o.coding == Coding::Group3_2D {
                    two_d = b.peek(1) == 0;
                    b.consume(1);
                }
            }
        }
        // Only fill bits (or nothing) left: the data is used up.
        if b.rest_is_zero() {
            return Ok(Next::EndOfData);
        }
        let end = if two_d {
            decode_2d_row(b, width, &self.reference, &mut self.cur, row)?
        } else {
            decode_1d_row(b, width, &mut self.cur, row)?
        };
        if matches!(end, RowEnd::Eol) {
            match o.coding {
                Coding::Group3_1D | Coding::Group3_2D => {
                    // A premature EOL frames the next row. The short row is
                    // white from there, or damaged when rows are framed.
                    self.eol_pending = true;
                    if opts.end_of_line {
                        return err(row, "row ended early");
                    }
                }
                Coding::Group4 if self.cur.is_empty() => return Ok(Next::EndOfBlock),
                Coding::Group4 => return err(row, "EOL inside a Group 4 row"),
                Coding::ModifiedHuffman => return err(row, "EOL in Modified Huffman data"),
            }
        }
        Ok(Next::Row)
    }
}

// ---------------------------------------------------------------------------
// Encoder.

struct BitOut {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitOut {
    /// Append the low `len` bits of `code` (at most 24), most significant
    /// first. `n` (under 8) bits wait in the low end of `acc`; the code is
    /// shifted in whole and every complete byte leaves, so a code costs a
    /// shift and one or two pushes, where it was a loop turn per bit.
    #[inline]
    fn put(&mut self, code: u32, len: u32) {
        self.acc = (self.acc << len) | (code & ((1 << len) - 1));
        self.n += len;
        while self.n >= 8 {
            self.n -= 8;
            self.out.push((self.acc >> self.n) as u8);
        }
    }
    fn align(&mut self) {
        if self.n > 0 {
            self.put(0, 8 - self.n);
        }
    }
}

/// The code and its length for one terminating or make-up `run`, or
/// `(0, 0)` for a run that has no code.
///
/// The tables are in run order (64 terminating codes for 0..=63, then the
/// make-up codes for 64, 128, ..=1728; the extended ones for 1792..=2560
/// are in `EXTENDED`), so the entry is indexed. Searching the table for the
/// run was up to 104 compares per code.
fn code_for(table: &[(u16, u8, u16)], run: u32) -> (u32, u32) {
    let hit = if run < 64 {
        table.get(run as usize)
    } else if run <= 1728 {
        table.get(63 + (run / 64) as usize)
    } else {
        EXTENDED.get((run.saturating_sub(1792) / 64) as usize)
    };
    hit.filter(|&&(_, _, r)| u32::from(r) == run)
        .map_or((0, 0), |&(c, l, _)| (u32::from(c), u32::from(l)))
}

fn put_run(o: &mut BitOut, white: bool, mut run: u32) {
    let t = if white { WHITE } else { BLACK };
    while run >= 2560 {
        let (c, l) = code_for(t, 2560);
        o.put(c, l);
        run -= 2560;
    }
    if run >= 64 {
        let (c, l) = code_for(t, run / 64 * 64);
        o.put(c, l);
        run %= 64;
    }
    let (c, l) = code_for(t, run);
    o.put(c, l);
}

/// The changing elements of a packed row: every pixel whose colour differs
/// from the pixel on its left (white before the row).
///
/// A byte at a time: with black as 1, `b ^ (b >> 1 | left << 7)` has a bit
/// set exactly where a pixel differs from its left neighbour, so a byte
/// without a change (most of a scanned page) costs one test, and each change
/// is one `leading_zeros`. Testing one pixel per loop turn was 17 Ir a pixel.
fn row_changes(row: &[u8], width: u32, black_is_1: bool, out: &mut Vec<u32>) {
    out.clear();
    let width = width as usize;
    let flip = if black_is_1 { 0 } else { 0xFF };
    // The pixel left of the current byte (1 = black).
    let mut left = 0u8;
    for (i, &raw) in row[..width.div_ceil(8)].iter().enumerate() {
        let b = raw ^ flip;
        let mut t = b ^ ((b >> 1) | (left << 7));
        left = b & 1;
        let base = i * 8;
        if base + 8 > width {
            // The last byte: its pad bits are not pixels.
            t &= !(0xFFu8 >> (width - base));
        }
        while t != 0 {
            let k = t.leading_zeros();
            out.push(base as u32 + k);
            t &= !(0x80u8 >> k);
        }
    }
}

fn encode_1d_row(o: &mut BitOut, changes: &[u32], width: u32) {
    let mut a0 = 0u32;
    let mut white = true;
    for &c in changes.iter().chain(std::iter::once(&width)) {
        put_run(o, white, c - a0);
        a0 = c;
        white = !white;
    }
}

fn encode_2d_row(o: &mut BitOut, cur: &[u32], reference: &[u32], width: u32) {
    // Both lists carry three trailing `width` sentinels.
    let w = i64::from(width);
    let mut a0: i64 = -1;
    let mut white = true;
    let mut ai = 0usize;
    let mut bi = 0usize;
    while a0 < w {
        while i64::from(cur[ai]) <= a0 {
            ai += 1;
        }
        let a1 = i64::from(cur[ai]);
        while bi > 0 && i64::from(reference[bi - 1]) > a0 {
            bi -= 1;
        }
        let parity = usize::from(!white);
        while i64::from(reference[bi]) <= a0 || (bi & 1) != parity {
            bi += 1;
        }
        let b1 = i64::from(reference[bi]);
        let b2 = i64::from(reference[bi + 1]);
        if b2 < a1 {
            o.put(0b0001, 4);
            a0 = b2;
        } else if (a1 - b1).abs() <= 3 {
            let (c, l) = match a1 - b1 {
                0 => (1, 1),
                1 => (0b011, 3),
                2 => (0b000011, 6),
                3 => (0b0000011, 7),
                -1 => (0b010, 3),
                -2 => (0b000010, 6),
                _ => (0b0000010, 7),
            };
            o.put(c, l);
            a0 = a1;
            white = !white;
        } else {
            let a2 = i64::from(cur[ai + 1]);
            o.put(0b001, 3);
            put_run(o, white, (a1 - a0.max(0)) as u32);
            put_run(o, !white, (a2 - a1) as u32);
            a0 = a2;
        }
    }
}

/// Encode packed 1-bit rows (`opts.columns` wide, `opts.rows` rows, black per
/// `opts.black_is_1`). Group 3 output starts every row with an EOL and ends
/// with RTC; Group 4 output ends with EOFB.
pub fn encode(pixels: &[u8], opts: &Options) -> Result<Vec<u8>, CcittError> {
    let width = opts.columns;
    let Some(rows) = opts.rows else {
        return err(0, "encoding needs a row count");
    };
    if width == 0 {
        return err(0, "zero columns");
    }
    let stride = width.div_ceil(8) as usize;
    if pixels.len() < stride * rows as usize {
        return err(0, "pixel buffer too short");
    }
    let mut o = BitOut {
        out: Vec::new(),
        acc: 0,
        n: 0,
    };
    let mut reference = vec![width; 3];
    let mut cur = Vec::new();
    for r in 0..rows {
        let row = &pixels[r as usize * stride..][..stride];
        row_changes(row, width, opts.black_is_1, &mut cur);
        match opts.coding {
            Coding::ModifiedHuffman => {
                encode_1d_row(&mut o, &cur, width);
                o.align();
            }
            Coding::Group3_1D => {
                o.put(1, 12);
                encode_1d_row(&mut o, &cur, width);
            }
            Coding::Group3_2D => {
                o.put(1, 12);
                let one_d = r % opts.k.max(1) == 0;
                o.put(u32::from(one_d), 1);
                if one_d {
                    encode_1d_row(&mut o, &cur, width);
                } else {
                    let mut c = cur.clone();
                    c.extend_from_slice(&[width; 3]);
                    encode_2d_row(&mut o, &c, &reference, width);
                }
            }
            Coding::Group4 => {
                if opts.encoded_byte_align {
                    o.align();
                }
                let mut c = cur.clone();
                c.extend_from_slice(&[width; 3]);
                encode_2d_row(&mut o, &c, &reference, width);
            }
        }
        reference.clear();
        reference.extend_from_slice(&cur);
        reference.extend_from_slice(&[width; 3]);
    }
    match opts.coding {
        Coding::ModifiedHuffman => {}
        Coding::Group3_1D => {
            for _ in 0..6 {
                o.put(1, 12);
            }
        }
        Coding::Group3_2D => {
            for _ in 0..6 {
                o.put(1, 12);
                o.put(1, 1);
            }
        }
        Coding::Group4 => {
            o.put(1, 12);
            o.put(1, 12);
        }
    }
    o.align();
    Ok(o.out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_changes_matches_per_pixel_scan() {
        let mut seed = 21u32;
        let mut out = Vec::new();
        for width in [1u32, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 200] {
            for density in [0u32, 1, 8, 128, 255] {
                for black_is_1 in [false, true] {
                    let row: Vec<u8> = (0..width.div_ceil(8))
                        .map(|_| {
                            // Runs of equal bits of varying length (and
                            // plain noise at the top density).
                            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                            let r = (seed >> 16) as u8;
                            if u32::from(r) < density {
                                (seed >> 8) as u8
                            } else if r & 1 == 0 {
                                0
                            } else {
                                0xFF
                            }
                        })
                        .collect();
                    let mut want = Vec::new();
                    let mut prev_black = false;
                    for x in 0..width as usize {
                        let bit = (row[x >> 3] >> (7 - (x & 7))) & 1 == 1;
                        let black = bit == black_is_1;
                        if black != prev_black {
                            want.push(x as u32);
                            prev_black = black;
                        }
                    }
                    row_changes(&row, width, black_is_1, &mut out);
                    assert_eq!(out, want, "width {width} density {density} {black_is_1}");
                }
            }
        }
    }

    #[test]
    fn bit_writer_matches_per_bit_writes() {
        let mut seed = 9u32;
        let mut o = BitOut {
            out: Vec::new(),
            acc: 0,
            n: 0,
        };
        // The definition: one bit at a time into a byte.
        let (mut want, mut acc, mut n) = (Vec::new(), 0u8, 0u32);
        for i in 0..5000u32 {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let len = (seed >> 16) % 14;
            let code = seed >> 8;
            o.put(code, len);
            for k in (0..len).rev() {
                acc = (acc << 1) | ((code >> k) & 1) as u8;
                n += 1;
                if n == 8 {
                    want.push(acc);
                    (acc, n) = (0, 0);
                }
            }
            if i % 97 == 0 {
                o.align();
                if n > 0 {
                    want.push(acc << (8 - n));
                    (acc, n) = (0, 0);
                }
            }
        }
        o.align();
        if n > 0 {
            want.push(acc << (8 - n));
        }
        assert_eq!(o.out, want);
    }

    #[test]
    fn code_for_matches_a_table_search() {
        for table in [WHITE, BLACK] {
            for run in 0..3000u32 {
                let want = table
                    .iter()
                    .chain(EXTENDED)
                    .find(|&&(_, _, r)| u32::from(r) == run)
                    .map_or((0, 0), |&(c, l, _)| (u32::from(c), u32::from(l)));
                assert_eq!(code_for(table, run), want, "run {run}");
            }
        }
    }

    #[test]
    fn paint_span_matches_per_bit() {
        for width in 1..70usize {
            let bytes = width.div_ceil(8);
            for s in 0..=width {
                for e in s..=width {
                    for black_is_1 in [true, false] {
                        let init = if black_is_1 { 0u8 } else { 0xFF };
                        let mut want = vec![init; bytes];
                        for x in s..e {
                            if black_is_1 {
                                want[x >> 3] |= 0x80 >> (x & 7);
                            } else {
                                want[x >> 3] &= !(0x80 >> (x & 7));
                            }
                        }
                        let mut got = vec![init; bytes];
                        paint_span(&mut got, s, e, black_is_1);
                        assert_eq!(got, want, "{width} {s} {e} {black_is_1}");
                    }
                }
            }
        }
    }

    #[test]
    fn tables_are_prefix_free_and_complete() {
        // build_run_table would silently overwrite on a collision; check none.
        for codes in [WHITE, BLACK] {
            let all: Vec<_> = codes.iter().chain(EXTENDED).copied().collect();
            for (i, &(c1, l1, _)) in all.iter().enumerate() {
                for &(c2, l2, _) in &all[i + 1..] {
                    let l = l1.min(l2);
                    assert_ne!(
                        c1 >> (l1 - l),
                        c2 >> (l2 - l),
                        "prefix clash {c1:b}/{l1} {c2:b}/{l2}"
                    );
                }
            }
            for r in 0..64 {
                assert!(codes.iter().any(|e| u32::from(e.2) == r));
            }
            assert_eq!(codes.len(), 64 + 27);
        }
    }

    fn pseudo_image(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let stride = w.div_ceil(8) as usize;
        let mut px = vec![0u8; stride * h as usize];
        let mut s = seed;
        for y in 0..h as usize {
            let mut x = 0usize;
            let mut black = false;
            while x < w as usize {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let run = match s >> 29 {
                    0 => (s >> 8) % 3000,
                    1 => (s >> 8) % 200,
                    _ => (s >> 8) % 12,
                } as usize;
                if y > 0 && s & 0x100 != 0 {
                    // Copy the row above, for vertical-mode coverage.
                    let (a, b) = px.split_at_mut(y * stride);
                    b[..stride].copy_from_slice(&a[(y - 1) * stride..]);
                    break;
                }
                for xx in x..(x + run).min(w as usize) {
                    if black {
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
    fn self_round_trip_all_codings() {
        for &(w, h) in &[(1u32, 1u32), (7, 3), (64, 10), (1728, 40), (3000, 5)] {
            for seed in 0..4 {
                let px = pseudo_image(w, h, seed);
                for coding in [
                    Coding::ModifiedHuffman,
                    Coding::Group3_1D,
                    Coding::Group3_2D,
                    Coding::Group4,
                ] {
                    for black_is_1 in [true, false] {
                        let mut o = Options::new(coding, w).with_rows(h);
                        o.black_is_1 = black_is_1;
                        let src = if black_is_1 {
                            px.clone()
                        } else {
                            let mut v: Vec<u8> = px.iter().map(|b| !b).collect();
                            if w % 8 != 0 {
                                let stride = w.div_ceil(8) as usize;
                                for r in 0..h as usize {
                                    v[r * stride + stride - 1] &= 0xFFu8 << (8 - w % 8);
                                }
                            }
                            v
                        };
                        let enc = encode(&src, &o).unwrap();
                        assert_eq!(decode(&enc, &o).unwrap(), src, "{coding:?} {w}x{h}");
                        // Unknown row count stops at RTC/EOFB or end of data.
                        o.rows = None;
                        assert_eq!(decode(&enc, &o).unwrap(), src, "{coding:?} rows=None");
                    }
                }
            }
        }
    }

    #[test]
    fn garbage_is_bounded() {
        let mut s = 99u32;
        for i in 0..3000 {
            let n = (i % 200) as usize;
            let data: Vec<u8> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (s >> 16) as u8
                })
                .collect();
            for coding in [
                Coding::ModifiedHuffman,
                Coding::Group3_1D,
                Coding::Group3_2D,
                Coding::Group4,
            ] {
                let mut o = Options::new(coding, 1 + (i % 300));
                o.max_output_bytes = 1 << 16;
                let _ = decode(&data, &o);
                let _ = decode(&data, &o.clone().with_rows(50));
            }
        }
    }
}
