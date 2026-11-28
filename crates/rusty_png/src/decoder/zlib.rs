use super::{stream::FormatErrorInner, DecodingError, CHUNK_BUFFER_SIZE};

use crate::flate::DecompressionError;
use rusty_zlib::{Inflate, InflateError, InflateFlush, Status};

/// The IDAT/fdAT inflater: one zlib stream fed in arbitrary pieces, through
/// rusty_zlib.
///
/// rusty_zlib keeps its own 32 KiB window, so decoded bytes go straight to
/// the caller through a reused scratch buffer. The Adler-32 is ignored by
/// default (`ignore_adler32`), as fdeflate did here and as libpng does: the
/// inflater still reads the four checksum bytes before it reports the end of
/// the stream, it just does not compare them.
///
/// Each call is given exactly the output room fdeflate's look-back buffer
/// gave it (`room_len`/`room_pos` replay that buffer's growth and compaction
/// without holding its bytes), and a call that fails hands over none of its
/// output, as before. So on a damaged stream the rows that reach the caller
/// before the error are the ones fdeflate let through.
pub(super) struct ZlibStream {
    /// The inflater, built on first use and reset between streams.
    state: Option<Inflate>,
    /// If there has been a call to decompress already.
    started: bool,
    /// The whole zlib stream, checksum included, has been read.
    done: bool,
    /// Scratch the inflater writes into, copied onto the caller's data.
    out_buffer: Vec<u8>,
    /// fdeflate's buffer length and write position, replayed.
    room_len: usize,
    room_pos: usize,
    /// Limit on how many bytes can be decompressed in total. Sizes the
    /// output room (as it sized fdeflate's buffer).
    max_total_output: usize,
    /// Ignore and do not calculate the Adler-32 checksum. Defaults to `true`.
    ///
    /// This flag should not be modified after decompression has started.
    ignore_adler32: bool,
}

impl ZlibStream {
    pub(crate) fn new() -> Self {
        ZlibStream {
            state: None,
            started: false,
            done: false,
            out_buffer: Vec::new(),
            room_len: 0,
            room_pos: 0,
            max_total_output: usize::MAX,
            ignore_adler32: true,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.started = false;
        self.done = false;
        self.room_len = 0;
        self.room_pos = 0;
        self.max_total_output = usize::MAX;
    }

    pub(crate) fn set_max_total_output(&mut self, n: usize) {
        self.max_total_output = n;
    }

    /// Set the `ignore_adler32` flag and return `true` if the flag was
    /// successfully set.
    ///
    /// The default is `true`.
    ///
    /// This flag cannot be modified after decompression has started until the
    /// [ZlibStream] is reset.
    pub(crate) fn set_ignore_adler32(&mut self, flag: bool) -> bool {
        if !self.started {
            self.ignore_adler32 = flag;
            true
        } else {
            false
        }
    }

    /// Return the `ignore_adler32` flag.
    pub(crate) fn ignore_adler32(&self) -> bool {
        self.ignore_adler32
    }

    /// Fill the decoded buffer as far as possible from `data`.
    /// On success returns the number of consumed input bytes.
    pub(crate) fn decompress(
        &mut self,
        data: &[u8],
        image_data: &mut Vec<u8>,
    ) -> Result<usize, DecodingError> {
        // There may be more data past the adler32 checksum at the end of the deflate stream. We
        // match libpng's default behavior and ignore any trailing data. In the future we may want
        // to add a flag to control this behavior.
        if self.done {
            return Ok(data.len());
        }
        if !self.started {
            self.begin();
        }
        let (taken, _, _) = self.inflate(data, image_data)?;
        Ok(taken)
    }

    /// Start the inflater for this stream.
    fn begin(&mut self) {
        self.started = true;
        let d = match &mut self.state {
            Some(d) => {
                d.reset(true);
                d
            }
            None => self.state.insert(Inflate::new(true, 15)),
        };
        // After the reset, which turns the check back on.
        d.set_validate_checksum(!self.ignore_adler32);
    }

    /// fdeflate's `prepare_vec_for_appending`, on lengths only.
    fn prepare_room(&mut self) {
        if self.room_pos >= self.max_total_output {
            self.max_total_output = usize::MAX;
        }
        let desired = self
            .room_pos
            .saturating_add(CHUNK_BUFFER_SIZE)
            .min(self.max_total_output);
        if self.room_len >= desired {
            return;
        }
        self.room_len = self
            .room_len
            .saturating_add(CHUNK_BUFFER_SIZE.max(self.room_len))
            .min(isize::MAX as usize)
            .min(self.max_total_output);
    }

    /// One inflate call into the room fdeflate would have had; its output
    /// goes onto `image_data` only if the call succeeds. Returns (input
    /// taken, output produced, output room).
    fn inflate(
        &mut self,
        data: &[u8],
        image_data: &mut Vec<u8>,
    ) -> Result<(usize, usize, usize), DecodingError> {
        self.prepare_room();
        let room = self.room_len - self.room_pos;
        if self.out_buffer.len() < room {
            self.out_buffer.resize(room, 0);
        }
        let d = self.state.as_mut().expect("begun");
        let (i, o) = (d.total_in(), d.total_out());
        let r = d.decompress(data, &mut self.out_buffer[..room], InflateFlush::NoFlush);
        let produced = (d.total_out() - o) as usize;
        let taken = (d.total_in() - i) as usize;
        match r {
            // fdeflate refused a preset dictionary as a bad header.
            Err(InflateError::NeedDict { .. }) => {
                return Err(corrupt(DecompressionError::BadZlibHeader))
            }
            Err(_) => return Err(corrupt(DecompressionError::of(d))),
            Ok(Status::StreamEnd) => self.done = true,
            Ok(_) => {}
        }
        image_data.extend_from_slice(&self.out_buffer[..produced]);
        self.room_pos += produced;
        // fdeflate's `compact_out_buffer_if_needed`: keep 32 KiB of look-back.
        const LOOKBACK_SIZE: usize = 32768;
        if self.room_pos > LOOKBACK_SIZE * 4 {
            self.room_pos = LOOKBACK_SIZE;
        }
        Ok((taken, produced, room))
    }

    /// Called after all consecutive IDAT chunks were handled.
    ///
    /// The compressed stream can be split on arbitrary byte boundaries. This flushes any data
    /// the inflater still holds, and reports a stream that ended early.
    pub(crate) fn finish_compressed_chunks(
        &mut self,
        image_data: &mut Vec<u8>,
    ) -> Result<(), DecodingError> {
        if !self.started {
            return Ok(());
        }
        while !self.done {
            // fdeflate, told the input had ended, failed a call that left the
            // stream unfinished with output room to spare (and handed over
            // none of that call's output).
            let mark = image_data.len();
            let (_, produced, room) = self.inflate(&[], image_data)?;
            if !self.done && produced < room {
                image_data.truncate(mark);
                return Err(corrupt(DecompressionError::InsufficientInput));
            }
        }
        Ok(())
    }
}

fn corrupt(err: DecompressionError) -> DecodingError {
    DecodingError::Format(FormatErrorInner::CorruptFlateStream { err }.into())
}
