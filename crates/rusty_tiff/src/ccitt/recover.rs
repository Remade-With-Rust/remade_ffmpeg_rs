//! Lenient decoding: libtiff's recovery from damaged fax data.
//!
//! [`super::decode_with`] with [`super::Recovery::Lenient`] runs this when the
//! strict decoder refuses the data. It reproduces what libtiff 4.7's fax
//! decoder (`tif_fax3.c`, `tif_fax3.h`) does with the same bits, so a damaged
//! fax shows here as it does in libtiff-based viewers:
//!
//! - A code that is not in the tables ends the row. The pixels decoded before
//!   it stay, the rest of the row is white. Group 3 then skips to the next
//!   EOL code (every Group 3 row starts with one, so the next row is read
//!   from its start); Modified Huffman skips to the next byte, where its next
//!   row starts; Group 4 has neither and reads on from where it stopped.
//! - An EOL code inside a row ends the row the same way.
//! - When the data runs out, the row in progress keeps what it has, rest
//!   white, and decoding stops; the rows after it are white.
//! - libtiff's bounds on its run arrays (a row of `columns` pixels holds at
//!   most a fixed number of runs) end the decode the same way.
//!
//! The state is libtiff's: a row is a list of run lengths, white first, with
//! libtiff's integer arithmetic (32-bit, wrapping), its bit accumulator
//! (including the zero padding it reads past the last byte), its reference
//! line (which keeps stale runs past the current row's end) and its clamping
//! when a row is painted. On damaged data those details decide the pixels,
//! which is why this is a separate decoder and not the strict one with the
//! errors turned off. Every repair is reported as a [`Warning`].

use super::{mode_of, paint_span, tables, Coding, Mode, Warning, WarningKind, RUN_INVALID};

/// How a table lookup classified the next bits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    /// A terminating code: the run is complete.
    Term,
    /// A make-up code: more of the same run follows.
    MakeUp,
    /// Eleven zero bits: an EOL code (its final 1 bit is not consumed).
    Eol,
    /// Not a code. Consumes nothing.
    Null,
}

/// Why a row decode stopped early.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stop {
    /// The data ran out. The row has been completed with white and is
    /// painted; decoding ends.
    Eof,
    /// A run array is full (libtiff's "buffer overflow"). Decoding ends at
    /// once and the row is not painted.
    Overflow,
}

type Step = Result<(), Stop>;

/// The warnings of one decode, at most one of each kind per row.
#[derive(Default)]
pub(super) struct Warnings {
    pub list: Vec<Warning>,
}

impl Warnings {
    pub fn push(&mut self, row: u32, kind: WarningKind, message: impl FnOnce() -> String) {
        // Only the first truncation counts: everything after it is fill
        // or guesswork.
        if self.list.iter().any(|w| w.kind == WarningKind::Truncated) {
            return;
        }
        // A truncated row is not also reported as concealed.
        if let Some(last) = self.list.last() {
            if last.row == row && (last.kind == kind || last.kind == WarningKind::Truncated) {
                return;
            }
            if last.row == row
                && kind == WarningKind::Truncated
                && last.kind == WarningKind::ConcealedRow
            {
                self.list.pop();
            }
        }
        self.list.push(Warning {
            row,
            kind,
            message: message(),
        });
    }
}

/// What [`decode`] did.
pub(super) struct Outcome {
    /// Rows painted (the last one may be partial).
    pub rows: u32,
    /// Bits of input consumed.
    pub bits: usize,
}

/// libtiff's decoder state for one strip.
struct Lt<'a, 'w> {
    data: &'a [u8],
    /// Next byte to load.
    cp: usize,
    /// Loaded bits, most significant first; `avail` of them are valid (some
    /// may be the zero padding past the end of the data).
    acc: u64,
    avail: i32,
    lastx: i32,
    /// Capacity of each run array.
    nruns: usize,
    cur: Vec<u32>,
    refr: Vec<u32>,
    /// Runs in `cur`.
    pa: usize,
    /// Next run of `refr`.
    pb: usize,
    a0: i32,
    b1: i32,
    run_length: i32,
    /// An EOL code was read inside a row.
    eol: bool,
    /// Valid bits in `acc` that come from the data (the rest of `avail` is
    /// libtiff's zero padding past its end).
    real: i32,
    /// A code took padding bits: the data ended inside it.
    padded: bool,
    /// libtiff asked for bits when none were left.
    exhausted: bool,
    /// Bits other than fill were skipped on the way to an EOL code.
    skipped: bool,
    line: u32,
    w: &'w mut Warnings,
}

impl Lt<'_, '_> {
    /// libtiff's `NeedBits`: false when no valid bit is left. Bits wanted
    /// past the end of the data are zeros as long as one valid bit remains.
    #[inline]
    fn need(&mut self, n: i32) -> bool {
        while self.avail < n {
            if let Some(&byte) = self.data.get(self.cp) {
                self.acc |= u64::from(byte) << (56 - self.avail);
                self.cp += 1;
                self.avail += 8;
                self.real += 8;
            } else {
                if self.avail <= 0 {
                    self.exhausted = true;
                    return false;
                }
                self.avail = n;
            }
        }
        true
    }

    #[inline]
    fn get(&self, n: u32) -> u32 {
        (self.acc >> (64 - n)) as u32
    }

    #[inline]
    fn clr(&mut self, n: u32) {
        self.acc <<= n;
        self.avail -= n as i32;
        if n as i32 > self.real {
            self.padded = true;
            self.real = 0;
        } else {
            self.real -= n as i32;
        }
    }

    fn bits_consumed(&self) -> usize {
        if self.padded || self.exhausted {
            return self.data.len() * 8;
        }
        let loaded = self.cp as i64 * 8;
        (loaded - i64::from(self.real)).clamp(0, self.data.len() as i64 * 8) as usize
    }

    fn lookup(&self, white: bool) -> (State, u32, i32) {
        let (wt, bt) = tables();
        let (n, t) = if white { (12, wt) } else { (13, bt) };
        let v = self.get(n);
        if v >> (n - 11) == 0 {
            return (State::Eol, 11, 0);
        }
        // The tables are indexed by 13 bits; white codes are at most 12
        // long, so the 13th bit does not matter.
        let (len, val) = t[(v << (13 - n)) as usize];
        if val == RUN_INVALID {
            (State::Null, 0, 0)
        } else if val < 64 {
            (State::Term, u32::from(len), i32::from(val))
        } else {
            (State::MakeUp, u32::from(len), i32::from(val))
        }
    }

    /// libtiff's `SETVALUE`.
    #[inline]
    fn set_value(&mut self, x: i32) -> Step {
        if self.pa >= self.nruns {
            return Err(Stop::Overflow);
        }
        self.cur[self.pa] = self.run_length.wrapping_add(x) as u32;
        self.pa += 1;
        self.a0 = self.a0.wrapping_add(x);
        self.run_length = 0;
        Ok(())
    }

    fn concealed(&mut self, message: impl FnOnce() -> String) {
        self.w.push(self.line, WarningKind::ConcealedRow, message);
    }

    fn bad_code(&mut self, table: &str) {
        let a0 = self.a0;
        self.concealed(|| format!("bad {table} code at x {a0}; rest of the row white"));
    }

    /// libtiff's `CLEANUP_RUNS`: make the runs add up to the row width,
    /// white after what was decoded.
    fn cleanup(&mut self) -> Step {
        if self.run_length != 0 {
            self.set_value(0)?;
        }
        if self.a0 != self.lastx {
            let (a0, lastx) = (self.a0, self.lastx);
            self.concealed(|| {
                if a0 < lastx {
                    format!("row ended after {a0} of {lastx} pixels; rest white")
                } else {
                    format!("row runs to {a0}, past its {lastx} pixels; trimmed")
                }
            });
            while self.a0 > self.lastx && self.pa > 0 {
                self.pa -= 1;
                self.a0 = (self.a0 as u32).wrapping_sub(self.cur[self.pa]) as i32;
            }
            if self.a0 < self.lastx {
                self.a0 = self.a0.max(0);
                if self.pa & 1 == 1 {
                    self.set_value(0)?;
                }
                self.set_value(self.lastx - self.a0)?;
            } else if self.a0 > self.lastx {
                self.set_value(self.lastx)?;
                self.set_value(0)?;
            }
        }
        Ok(())
    }

    /// The data ran out inside a row.
    fn eof_in_row(&mut self) -> Stop {
        let (line, a0) = (self.line, self.a0);
        self.w.push(line, WarningKind::Truncated, || {
            format!("data ended in row {line} at x {a0}; rest of the image white")
        });
        match self.cleanup() {
            Ok(()) => Stop::Eof,
            Err(e) => e,
        }
    }

    /// libtiff's `SYNC_EOL`: skip to just past the next EOL code (after an
    /// EOL read inside the previous row, just past its final 1 bit).
    fn sync_eol(&mut self) -> bool {
        if !self.eol {
            loop {
                if !self.need(11) {
                    return false;
                }
                if self.get(11) == 0 {
                    break;
                }
                // Fill before an EOL is zeros: a 1 here is data the row
                // before did not use. libtiff skips it without a word.
                self.skipped |= self.get(1) == 1;
                self.clr(1);
            }
        }
        loop {
            if !self.need(8) {
                return false;
            }
            if self.get(8) != 0 {
                break;
            }
            self.clr(8);
        }
        while self.get(1) == 0 {
            self.clr(1);
        }
        self.clr(1);
        self.eol = false;
        true
    }

    /// One run of a colour inside a horizontal-mode code. `Ok(false)`: not
    /// a code of that colour.
    fn run_2d(&mut self, white: bool) -> Result<bool, Stop> {
        loop {
            if !self.need(if white { 12 } else { 13 }) {
                return Err(self.eof_in_row());
            }
            let (state, width, param) = self.lookup(white);
            self.clr(width);
            match state {
                State::Term => {
                    self.set_value(param)?;
                    return Ok(true);
                }
                State::MakeUp => {
                    self.a0 = self.a0.wrapping_add(param);
                    self.run_length = self.run_length.wrapping_add(param);
                }
                State::Eol | State::Null => return Ok(false),
            }
        }
    }

    /// libtiff's `EXPAND1D`.
    fn expand_1d(&mut self) -> Step {
        loop {
            for white in [true, false] {
                loop {
                    if !self.need(if white { 12 } else { 13 }) {
                        return Err(self.eof_in_row());
                    }
                    let (state, width, param) = self.lookup(white);
                    self.clr(width);
                    match state {
                        State::Eol => {
                            self.eol = true;
                            return self.cleanup();
                        }
                        State::Term => {
                            self.set_value(param)?;
                            break;
                        }
                        State::MakeUp => {
                            self.a0 = self.a0.wrapping_add(param);
                            self.run_length = self.run_length.wrapping_add(param);
                        }
                        State::Null => {
                            self.bad_code(if white { "white run" } else { "black run" });
                            return self.cleanup();
                        }
                    }
                }
                if self.a0 >= self.lastx {
                    return self.cleanup();
                }
            }
            if self.pa >= 2 && self.cur[self.pa - 1] == 0 && self.cur[self.pa - 2] == 0 {
                self.pa -= 2;
            }
        }
    }

    /// libtiff's `CHECK_b1`.
    fn check_b1(&mut self) -> Step {
        if self.pa != 0 {
            while self.b1 <= self.a0 && self.b1 < self.lastx {
                if self.pb + 1 >= self.nruns {
                    return Err(Stop::Overflow);
                }
                let step = self.refr[self.pb].wrapping_add(self.refr[self.pb + 1]);
                self.b1 = (self.b1 as u32).wrapping_add(step) as i32;
                self.pb += 2;
            }
        }
        Ok(())
    }

    /// `b1 += *pb++`.
    fn advance_b1(&mut self) -> Step {
        if self.pb >= self.nruns {
            return Err(Stop::Overflow);
        }
        self.b1 = (self.b1 as u32).wrapping_add(self.refr[self.pb]) as i32;
        self.pb += 1;
        Ok(())
    }

    /// libtiff's `EXPAND2D`.
    fn expand_2d(&mut self) -> Step {
        while self.a0 < self.lastx {
            if self.pa >= self.nruns {
                return Err(Stop::Overflow);
            }
            if !self.need(7) {
                return Err(self.eof_in_row());
            }
            let (len, mode) = mode_of(self.get(7));
            self.clr(if mode == Mode::Zeros {
                7
            } else {
                u32::from(len)
            });
            match mode {
                Mode::Pass => {
                    self.check_b1()?;
                    if self.pb + 1 >= self.nruns {
                        return Err(Stop::Overflow);
                    }
                    self.advance_b1()?;
                    self.run_length = self.run_length.wrapping_add(self.b1.wrapping_sub(self.a0));
                    self.a0 = self.b1;
                    self.advance_b1()?;
                }
                Mode::Horizontal => {
                    let first_white = self.pa & 1 == 0;
                    for white in [first_white, !first_white] {
                        if !self.run_2d(white)? {
                            self.bad_code(if white { "white run" } else { "black run" });
                            return self.cleanup();
                        }
                    }
                    self.check_b1()?;
                }
                Mode::Vertical(d) if d >= 0 => {
                    self.check_b1()?;
                    self.set_value(self.b1.wrapping_sub(self.a0).wrapping_add(i32::from(d)))?;
                    self.advance_b1()?;
                }
                Mode::Vertical(d) => {
                    self.check_b1()?;
                    let p = -i32::from(d);
                    if self.b1 < self.a0.wrapping_add(p) {
                        self.bad_code("vertical-left");
                        return self.cleanup();
                    }
                    self.set_value(self.b1.wrapping_sub(self.a0).wrapping_sub(p))?;
                    // `b1 -= *--pb` (pb is at least 1 here; see CHECK_b1).
                    self.pb = self.pb.saturating_sub(1);
                    let back = self.refr.get(self.pb).copied().unwrap_or(0);
                    self.b1 = (self.b1 as u32).wrapping_sub(back) as i32;
                }
                Mode::Extension => {
                    self.cur[self.pa] = self.lastx.wrapping_sub(self.a0) as u32;
                    self.pa += 1;
                    let a0 = self.a0;
                    self.concealed(|| {
                        format!("uncompressed-mode extension (not supported) at x {a0}; rest of the row white")
                    });
                    return self.cleanup();
                }
                Mode::Zeros => {
                    self.cur[self.pa] = self.lastx.wrapping_sub(self.a0) as u32;
                    self.pa += 1;
                    if !self.need(4) {
                        return Err(self.eof_in_row());
                    }
                    if self.get(4) != 0 {
                        self.bad_code("EOL");
                    }
                    self.clr(4);
                    self.eol = true;
                    return self.cleanup();
                }
            }
        }
        if self.run_length != 0 {
            if self.run_length.wrapping_add(self.a0) < self.lastx {
                // A final V0 is expected.
                if !self.need(1) {
                    return Err(self.eof_in_row());
                }
                if self.get(1) == 0 {
                    self.bad_code("mode");
                    return self.cleanup();
                }
                self.clr(1);
            }
            self.set_value(0)?;
        }
        self.cleanup()
    }

    /// libtiff's `_TIFFFax3fillruns` into a zeroed row: runs are clamped to
    /// the row (in place: the next row's reference sees the clamped runs).
    fn fill(&mut self, row: &mut [u8]) {
        let mut n = self.pa;
        if n & 1 == 1 {
            if n < self.nruns {
                self.cur[n] = 0;
            }
            n += 1;
        }
        let lastx = self.lastx as u32;
        let mut x = 0u32;
        for i in 0..n {
            let mut run = self.cur.get(i).copied().unwrap_or(0);
            if x.wrapping_add(run) > lastx || run > lastx {
                run = lastx - x;
                if i < self.nruns {
                    self.cur[i] = run;
                }
            }
            if run != 0 {
                if i & 1 == 1 {
                    paint_span(row, x as usize, (x + run) as usize, true);
                }
                x += run;
            }
        }
    }
}

/// Decode `data` the way libtiff does, black as 1 bits.
///
/// With `rows` known, `rows` zeroed rows are appended to `out` and painted
/// in place; rows the data does not reach stay zero (white).
/// With `rows` unknown, rows are appended to `out` until the data runs out
/// or an end-of-block code (RTC, EOFB) comes, within `max_output_bytes`;
/// `Err(row)` when that limit is hit.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode(
    data: &[u8],
    coding: Coding,
    width: u32,
    rows: Option<u32>,
    byte_align: bool,
    out: &mut Vec<u8>,
    max_output_bytes: usize,
    warnings: &mut Warnings,
) -> Result<Outcome, u32> {
    let stride = width.div_ceil(8) as usize;
    let two_d = matches!(coding, Coding::Group3_2D | Coding::Group4);
    // libtiff: room for every run of a row of `width` pixels, twice when a
    // reference line is kept.
    let nruns = ((width as usize + 1).div_ceil(32) * 32) * if two_d { 2 } else { 1 };
    let mut refr = vec![0u32; if two_d { nruns } else { 0 }];
    if two_d {
        refr[0] = width;
    }
    let mut lt = Lt {
        data,
        cp: 0,
        acc: 0,
        avail: 0,
        lastx: width as i32,
        nruns,
        cur: vec![0u32; nruns],
        refr,
        pa: 0,
        pb: 0,
        a0: 0,
        b1: 0,
        run_length: 0,
        eol: false,
        real: 0,
        padded: false,
        exhausted: false,
        skipped: false,
        line: 0,
        w: warnings,
    };
    // For an unknown row count: where the data ends, and the end codes.
    let mut probe = super::Bits::new(data);
    let base = out.len();
    if let Some(n) = rows {
        out.resize(base + n as usize * stride, 0);
    }
    let mut row: u32 = 0;
    loop {
        match rows {
            Some(n) if row >= n => break,
            Some(_) => {}
            None => {
                probe.pos = lt.bits_consumed();
                if probe.rest_is_zero() || at_end_code(&mut probe, coding) {
                    break;
                }
                if out.len() - base + stride > max_output_bytes {
                    return Err(row);
                }
                out.resize(out.len() + stride, 0);
            }
        }
        let at = base + row as usize * stride;
        lt.a0 = 0;
        lt.run_length = 0;
        lt.pa = 0;
        lt.line = row;
        let result = match coding {
            Coding::ModifiedHuffman => lt.expand_1d(),
            Coding::Group3_1D | Coding::Group3_2D => {
                lt.skipped = false;
                let synced = lt.sync_eol();
                if lt.skipped {
                    let r = row.saturating_sub(1);
                    lt.w.push(r, WarningKind::ConcealedRow, || {
                        if row == 0 {
                            "data before the first EOL code was not used; skipped".to_string()
                        } else {
                            format!(
                                "data after row {r} up to the next EOL code was not used; skipped"
                            )
                        }
                    });
                }
                if synced && (coding == Coding::Group3_1D || lt.need(1)) {
                    let is_1d = coding == Coding::Group3_1D || {
                        let t = lt.get(1) == 1;
                        lt.clr(1);
                        t
                    };
                    lt.pb = 1;
                    lt.b1 = lt.refr.first().map_or(0, |&r| r as i32);
                    if is_1d {
                        lt.expand_1d()
                    } else {
                        lt.expand_2d()
                    }
                } else if rows.is_none() {
                    // No EOL left to start a row with: what remains is not
                    // fax data. Without a row count there is no row to fill.
                    lt.w.push(row, WarningKind::Truncated, || {
                        format!("no EOL code for row {row}; decoding stopped")
                    });
                    break;
                } else {
                    // libtiff's EOF1D / EOF2D: a white row, then the end.
                    lt.w.push(row, WarningKind::Truncated, || {
                        format!("data ended before row {row}; rest of the image white")
                    });
                    match lt.cleanup() {
                        Ok(()) => Err(Stop::Eof),
                        Err(e) => Err(e),
                    }
                }
            }
            Coding::Group4 => {
                if byte_align {
                    let n = (lt.avail & 7) as u32;
                    lt.clr(n);
                }
                lt.pb = 1;
                lt.b1 = lt.refr[0] as i32;
                lt.expand_2d()
            }
        };
        if result.is_ok() && lt.padded {
            // libtiff completed the row's last code with zeros past the end
            // of the data: the row is a guess from there.
            lt.w.push(row, WarningKind::Truncated, || {
                format!("data ended inside row {row}; its last code was completed with zero bits")
            });
        }
        match result {
            Ok(()) => {
                if coding == Coding::Group4 && lt.eol {
                    // libtiff's EOFG4: an EOL (EOFB) ends the strip; this
                    // row is painted with what it has.
                    if lt.need(13) {
                        lt.clr(13);
                    }
                    lt.fill(&mut out[at..at + stride]);
                    let more = rows.is_some_and(|n| row + 1 < n);
                    if more {
                        lt.w.push(row, WarningKind::Truncated, || {
                            format!("end-of-block code in row {row}; rest of the image white")
                        });
                    }
                    row += 1;
                    break;
                }
                lt.fill(&mut out[at..at + stride]);
                match coding {
                    Coding::ModifiedHuffman => {
                        // Rows start on byte boundaries.
                        let n = (lt.avail & 7) as u32;
                        lt.clr(n);
                    }
                    Coding::Group3_2D => {
                        if lt.pa < lt.nruns {
                            // An imaginary change for the reference line.
                            let _ = lt.set_value(0);
                        }
                        std::mem::swap(&mut lt.cur, &mut lt.refr);
                    }
                    Coding::Group4 => {
                        if lt.set_value(0).is_err() {
                            lt.w.push(row + 1, WarningKind::Truncated, || {
                                "too many runs in a row; rest of the image white".to_string()
                            });
                            row += 1;
                            break;
                        }
                        std::mem::swap(&mut lt.cur, &mut lt.refr);
                    }
                    Coding::Group3_1D => {}
                }
                row += 1;
            }
            Err(Stop::Eof) => {
                lt.fill(&mut out[at..at + stride]);
                row += 1;
                break;
            }
            Err(Stop::Overflow) => {
                lt.w.push(row, WarningKind::Truncated, || {
                    format!("too many runs in row {row}; rest of the image white")
                });
                break;
            }
        }
    }
    if rows.is_none() {
        out.truncate(base + row as usize * stride);
    }
    Ok(Outcome {
        rows: row,
        bits: lt.bits_consumed(),
    })
}

/// An end-of-block code at the reader: RTC (two EOLs, the tag bit between
/// them in 2-D) for Group 3, EOFB for Group 4.
fn at_end_code(b: &mut super::Bits<'_>, coding: Coding) -> bool {
    match coding {
        Coding::Group3_1D | Coding::Group3_2D => super::at_rtc(b, coding),
        Coding::Group4 => b.peek(24) == 0x00_1001,
        Coding::ModifiedHuffman => false,
    }
}
