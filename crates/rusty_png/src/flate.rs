//! DEFLATE through rusty_zlib, the house pure-Rust zlib (a fork of zlib-rs
//! 0.6.9 whose compressed output is byte-identical to it).
//!
//! The writers drive rusty_zlib exactly as flate2's `write::ZlibEncoder` and
//! `write::DeflateEncoder` drove zlib-rs (same 32 KiB output buffer, same
//! call and flush sequence), so the bytes are the ones this crate wrote
//! through flate2. Deflate output can depend on how much output room each
//! call has (stored blocks at level 0 are cut to it), which is why the call
//! pattern is reproduced rather than approximated.
//!
//! The inflate side replaces fdeflate's `decompress_to_vec[_bounded]`, with
//! fdeflate's error names.

use std::io::{self, Write};

use rusty_zlib::{Deflate, DeflateFlush, Inflate, InflateFlush, Status};

/// flate2's `zio::Writer` buffer: `Vec::with_capacity(32 * 1024)`.
const OUT_BUF: usize = 32 * 1024;

/// A compressing writer: flate2's `ZlibEncoder` (zlib framing) or
/// `DeflateEncoder` (raw), over rusty_zlib.
pub(crate) struct ZlibWriter<W: Write> {
    obj: Option<W>,
    c: Deflate,
    buf: Vec<u8>,
    filled: usize,
    pos: usize,
    finished: bool,
}

impl<W: Write> ZlibWriter<W> {
    /// A zlib stream (2-byte header, Adler-32 trailer) at `level` (0-9).
    pub(crate) fn new(w: W, level: u32) -> Self {
        Self::with_framing(w, level, true)
    }

    /// A raw deflate stream at `level` (0-9).
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    pub(crate) fn raw(w: W, level: u32) -> Self {
        Self::with_framing(w, level, false)
    }

    fn with_framing(w: W, level: u32, zlib: bool) -> Self {
        Self {
            obj: Some(w),
            c: Deflate::new(level.min(9) as i32, zlib, 15),
            buf: vec![0; OUT_BUF],
            filled: 0,
            pos: 0,
            finished: false,
        }
    }

    /// One deflate call into the free part of the buffer: (input consumed,
    /// status).
    fn run(&mut self, input: &[u8], flush: DeflateFlush) -> io::Result<(usize, Status)> {
        let (i, o) = (self.c.total_in(), self.c.total_out());
        let r = self.c.compress(input, &mut self.buf[self.filled..], flush);
        self.filled += (self.c.total_out() - o) as usize;
        let consumed = (self.c.total_in() - i) as usize;
        match r {
            Ok(st) => Ok((consumed, st)),
            Err(e) => Err(io::Error::other(e.as_str())),
        }
    }

    fn dump(&mut self) -> io::Result<()> {
        let obj = self.obj.as_mut().expect("writer taken");
        while self.pos < self.filled {
            let n = obj.write(&self.buf[self.pos..self.filled])?;
            if n == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            self.pos += n;
        }
        self.filled = 0;
        self.pos = 0;
        Ok(())
    }

    fn finish_inner(&mut self) -> io::Result<()> {
        if self.finished {
            return self.dump();
        }
        loop {
            self.dump()?;
            let before = self.c.total_out();
            let (_, st) = self.run(&[], DeflateFlush::Finish)?;
            if st == Status::StreamEnd {
                self.finished = true;
                return self.dump();
            }
            if before == self.c.total_out() {
                return Ok(());
            }
        }
    }

    /// Finish the stream and return the inner writer.
    pub(crate) fn finish(mut self) -> io::Result<W> {
        self.finish_inner()?;
        Ok(self.obj.take().expect("writer taken"))
    }
}

impl<W: Write> Write for ZlibWriter<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        loop {
            self.dump()?;
            let (written, st) = match self.run(data, DeflateFlush::NoFlush) {
                Ok(r) => r,
                Err(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "corrupt deflate stream",
                    ))
                }
            };
            let end = st == Status::StreamEnd;
            if !data.is_empty() && written == 0 && !end && self.filled != 0 {
                continue;
            }
            if end {
                self.finished = true;
            }
            return Ok(written);
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        loop {
            self.dump()?;
            self.run(&[], DeflateFlush::SyncFlush)?;
            if self.filled < self.buf.len() {
                self.dump()?;
                break;
            }
        }
        self.obj.as_mut().expect("writer taken").flush()
    }
}

impl<W: Write> Drop for ZlibWriter<W> {
    fn drop(&mut self) {
        if self.obj.is_some() {
            let _ = self.finish_inner();
        }
    }
}

/// Why a zlib stream did not inflate. The names are fdeflate's, so the
/// `Debug` text in a "Corrupt deflate stream." error reads as it did; a zlib
/// message with no fdeflate counterpart is carried as `Other`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecompressionError {
    /// The zlib header is corrupt.
    BadZlibHeader,
    /// All input was consumed, but the end of the stream hasn't been reached.
    InsufficientInput,
    /// A block header specifies an invalid block type.
    InvalidBlockType,
    /// An uncompressed block's NLEN value is invalid.
    InvalidUncompressedBlockLength,
    /// Too many literal/length or distance codes were specified.
    InvalidHlit,
    /// Attempted to repeat a previous code before reading any codes, or past
    /// the end of the code lengths.
    InvalidCodeLengthRepeat,
    /// The code-length Huffman tree is invalid.
    BadCodeLengthHuffmanTree,
    /// The literal/length Huffman tree is invalid.
    BadLiteralLengthHuffmanTree,
    /// The distance Huffman tree is invalid.
    BadDistanceHuffmanTree,
    /// The stream contains a literal/length code the header did not allow.
    InvalidLiteralLengthCode,
    /// The stream contains a distance code the header did not allow.
    InvalidDistanceCode,
    /// The stream contains a back-reference that is too far back.
    DistanceTooFarBack,
    /// The Adler-32 checksum is incorrect.
    WrongChecksum,
    /// Any other zlib error, with zlib's message.
    Other(&'static str),
}

impl DecompressionError {
    /// The error behind the inflater's last failure.
    pub(crate) fn of(d: &Inflate) -> Self {
        match d.error_message() {
            Some(m) => Self::from_message(m),
            None => Self::Other("inflate failed"),
        }
    }

    fn from_message(m: &'static str) -> Self {
        match m {
            "incorrect header check" | "unknown compression method" | "invalid window size" => {
                Self::BadZlibHeader
            }
            "invalid block type" => Self::InvalidBlockType,
            "invalid stored block lengths" => Self::InvalidUncompressedBlockLength,
            "too many length or distance symbols" => Self::InvalidHlit,
            "invalid bit length repeat" => Self::InvalidCodeLengthRepeat,
            "invalid code lengths set" => Self::BadCodeLengthHuffmanTree,
            "invalid literal/lengths set" | "invalid code -- missing end-of-block" => {
                Self::BadLiteralLengthHuffmanTree
            }
            "invalid distances set" => Self::BadDistanceHuffmanTree,
            "invalid literal/length code" => Self::InvalidLiteralLengthCode,
            "invalid distance code" => Self::InvalidDistanceCode,
            "invalid distance too far back" | "invalid distance code too far back" => {
                Self::DistanceTooFarBack
            }
            "incorrect data check" => Self::WrongChecksum,
            other => Self::Other(other),
        }
    }
}

/// fdeflate's zlib header check: method 8, a window of at most 32 KiB, no
/// preset dictionary, check bits making `CMF * 256 + FLG` a multiple of 31.
pub(crate) fn zlib_header_ok(cmf: u8, flg: u8) -> bool {
    cmf & 0x0f == 0x08
        && cmf & 0xf0 <= 0x70
        && flg & 0x20 == 0
        && (u16::from(cmf) << 8 | u16::from(flg)) % 31 == 0
}

/// fdeflate's `BoundedDecompressionError`.
pub(crate) enum BoundedDecompressionError {
    /// The input is not a valid zlib stream.
    DecompressionError { inner: DecompressionError },
    /// The output is larger than the bound.
    OutputTooLarge,
}

/// Inflate a whole zlib stream (Adler-32 checked; bytes after it ignored),
/// failing if it holds more than `maxlen` bytes.
pub(crate) fn decompress_to_vec_bounded(
    input: &[u8],
    maxlen: usize,
) -> Result<Vec<u8>, BoundedDecompressionError> {
    use BoundedDecompressionError as E;
    let bad = |inner| E::DecompressionError { inner };
    if input.len() >= 2 && !zlib_header_ok(input[0], input[1]) {
        return Err(bad(DecompressionError::BadZlibHeader));
    }
    let mut d = Inflate::new(true, 15);
    // One byte past `maxlen` tells "exactly `maxlen`" from "more".
    let cap = maxlen.saturating_add(1);
    let mut out = vec![0u8; 1024.min(cap)];
    let mut filled = 0usize;
    loop {
        let (i, o) = (d.total_in(), d.total_out());
        let r = d.decompress(
            &input[i as usize..],
            &mut out[filled..],
            InflateFlush::NoFlush,
        );
        filled += (d.total_out() - o) as usize;
        if filled > maxlen {
            return Err(E::OutputTooLarge);
        }
        match r {
            Err(rusty_zlib::InflateError::NeedDict { .. }) => {
                return Err(bad(DecompressionError::BadZlibHeader))
            }
            Err(_) => return Err(bad(DecompressionError::of(&d))),
            Ok(Status::StreamEnd) => {
                out.truncate(filled);
                return Ok(out);
            }
            Ok(_) => {
                if filled == out.len() {
                    let len = filled.saturating_add(32 * 1024).min(cap);
                    out.resize(len, 0);
                } else if d.total_in() == i && d.total_out() == o {
                    return Err(bad(DecompressionError::InsufficientInput));
                }
            }
        }
    }
}

/// Inflate a whole zlib stream (Adler-32 checked; bytes after it ignored).
pub(crate) fn decompress_to_vec(input: &[u8]) -> Result<Vec<u8>, DecompressionError> {
    match decompress_to_vec_bounded(input, usize::MAX >> 1) {
        Ok(v) => Ok(v),
        Err(BoundedDecompressionError::DecompressionError { inner }) => Err(inner),
        Err(BoundedDecompressionError::OutputTooLarge) => Err(DecompressionError::Other(
            "output larger than the address space",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_round_trips_and_errors_are_named() {
        let data: Vec<u8> = (0..200_000u32)
            .map(|i| (i % 251) as u8 ^ (i >> 9) as u8)
            .collect();
        for level in [0, 1, 6, 9] {
            let mut w = ZlibWriter::new(Vec::new(), level);
            for part in data.chunks(7_777) {
                w.write_all(part).unwrap();
            }
            let z = w.finish().unwrap();
            assert_eq!(decompress_to_vec(&z).unwrap(), data);
            assert!(matches!(
                decompress_to_vec_bounded(&z, data.len()),
                Ok(ref v) if *v == data
            ));
            assert!(matches!(
                decompress_to_vec_bounded(&z, data.len() - 1),
                Err(BoundedDecompressionError::OutputTooLarge)
            ));
            let mut bad = z.clone();
            let l = bad.len();
            bad[l - 1] ^= 1;
            assert_eq!(
                decompress_to_vec(&bad).unwrap_err(),
                DecompressionError::WrongChecksum
            );
            assert_eq!(
                decompress_to_vec(&z[..z.len() - 2]).unwrap_err(),
                DecompressionError::InsufficientInput
            );
        }
        assert_eq!(
            decompress_to_vec(&[0x78, 0x9d, 0]).unwrap_err(),
            DecompressionError::BadZlibHeader
        );
    }
}
