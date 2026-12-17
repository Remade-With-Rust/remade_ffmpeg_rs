//! Ogg container, carrying Opus (`.opus` / `.ogg`).
//!
//! Ogg is a page-based stream: each page has the `OggS` header (with a CRC over
//! the whole page) and a *segment table* whose lacing values split the page's
//! bytes into packets. For Opus, the first packet is `OpusHead` (channels +
//! input sample rate), the second is `OpusTags`, and the rest are Opus audio
//! packets.
//!
//! FLAC in Ogg (the `0x7F "FLAC"` mapping, `.oga`) is read too: the first
//! packet's STREAMINFO becomes the stream's `extradata` (`fLaC` + the block),
//! the metadata packets after it are dropped, and each audio packet is one
//! FLAC frame for the [`flac`](rff-codec-flac) decoder. Packets that are not
//! FLAC frames (by their sync code) are dropped too, so a mapping whose
//! header count is 0 ("unknown") still reads.
//!
//! This implementation exposes a single Opus, Vorbis or FLAC stream. The demuxer
//! streams: it reads one page at a time from a plain (non-seekable) reader,
//! reassembles packets across pages per logical stream (serial number), and
//! exposes the first logical stream whose first packet is `OpusHead` or a
//! Vorbis identification header; other multiplexed streams are skipped, and a
//! chained link of the same codec (a new BOS page after the stream's EOS) is
//! followed with its header packets dropped. `read_header` reads only up to
//! the codec headers, so opening a file costs memory proportional to its
//! header and `read_packet` holds at most one page plus one packet.
//!
//! Every page's CRC is verified. A page that fails it is dropped, as FFmpeg
//! does, and reading resyncs at the next `OggS` capture pattern (searched for
//! from just past the bad one, at most one page's length ahead); a packet of
//! the exposed stream that ran into or out of a dropped page (detected by the
//! gap in its page sequence numbers) is discarded rather than spliced. A bad
//! page among the codec headers is an error. Otherwise reading stops at the
//! first position that is not a complete `OggS` page header, and a final page
//! cut short by end of input is dropped, as libogg and FFmpeg drop it: its CRC
//! cannot be checked, and the packet it cuts would decode to audio that is not
//! in the file (#118). A truncated file therefore reads as an exact prefix of
//! the whole file's packets.
//! Vorbis and Opus packets carry their start and length, worked out from the
//! sizes of their blocks; those of other codecs carry no timestamps. No duration is
//! declared — the last page's granule position would need the end of the
//! stream. What each packet does carry is the page's granule position, on the last packet
//! completing that page ([`Packet::end_position`]), and an end-of-stream flag
//! on the final packet of the EOS page: decoders trim the stream's end padding
//! from those, as FFmpeg and libvorbis do.
//!
//! The muxer gives each codec header its own page, then fills pages of about 4 KB with audio
//! packets, as libogg does, and sends each as soon as the next is begun. Several streams can go
//! into a file; the demuxer exposes the first.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{Read, Write};

use rff_core::{CodecId, Dictionary, Error, Packet, Rational, Result, SampleFormat};
use rff_format::{
    vorbis_comment, Demuxer, Format, FormatRegistry, Input, MuxCaps, Muxer, Output, Stream,
};

/// Register the Ogg format into a [`FormatRegistry`].
pub fn register(registry: &mut FormatRegistry) {
    registry.register(Format {
        name: "ogg",
        long_name: "Ogg (Opus / Vorbis / FLAC)",
        extensions: &["ogg", "opus", "oga"],
        demuxer: Some(|input| Box::new(OggDemuxer::new(input))),
        muxer: Some(|output| Box::new(OggMuxer::new(output))),
        muxer_path: None,
        probe: Some(probe_ogg),
        mux_caps: MuxCaps::container(&[CodecId::Opus, CodecId::Vorbis]),
    });
}

/// Sniff Ogg by the `OggS` capture pattern.
fn probe_ogg(data: &[u8]) -> i32 {
    if data.len() >= 4 && &data[0..4] == b"OggS" {
        100
    } else {
        0
    }
}

/// Ogg's CRC-32 (polynomial 0x04c11db7, no reflection, no final xor).
fn ogg_crc32(data: &[u8]) -> u32 {
    crc_update(0, data)
}

/// Slicing-by-16 tables (16 KiB): `CRC_TABLES[0]` is the classic
/// byte-at-a-time table and `CRC_TABLES[k][b]` is `CRC_TABLES[k - 1][b]`
/// advanced over one more zero byte, so 16 input bytes fold in with 16
/// independent lookups. About 3 GB/s on one core, 1.3x slicing-by-8.
static CRC_TABLES: [[u32; 256]; 16] = crc_tables();

const fn crc_tables() -> [[u32; 256]; 16] {
    let mut t = [[0u32; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 0x8000_0000 != 0 {
                (c << 1) ^ 0x04c1_1db7
            } else {
                c << 1
            };
            bit += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 16 {
        let mut i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = (prev << 8) ^ t[0][(prev >> 24) as usize];
            i += 1;
        }
        k += 1;
    }
    t
}

/// Continue an Ogg CRC over `data`.
fn crc_update(mut crc: u32, data: &[u8]) -> u32 {
    let t = &CRC_TABLES;
    let mut chunks = data.chunks_exact(16);
    for c in &mut chunks {
        let w = |i: usize| u32::from_be_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
        let (a, b, d, e) = (crc ^ w(0), w(4), w(8), w(12));
        crc = t[15][(a >> 24) as usize]
            ^ t[14][((a >> 16) & 0xff) as usize]
            ^ t[13][((a >> 8) & 0xff) as usize]
            ^ t[12][(a & 0xff) as usize]
            ^ t[11][(b >> 24) as usize]
            ^ t[10][((b >> 16) & 0xff) as usize]
            ^ t[9][((b >> 8) & 0xff) as usize]
            ^ t[8][(b & 0xff) as usize]
            ^ t[7][(d >> 24) as usize]
            ^ t[6][((d >> 16) & 0xff) as usize]
            ^ t[5][((d >> 8) & 0xff) as usize]
            ^ t[4][(d & 0xff) as usize]
            ^ t[3][(e >> 24) as usize]
            ^ t[2][((e >> 16) & 0xff) as usize]
            ^ t[1][((e >> 8) & 0xff) as usize]
            ^ t[0][(e & 0xff) as usize];
    }
    for &byte in chunks.remainder() {
        crc = (crc << 8) ^ t[0][((crc >> 24) ^ byte as u32) as usize];
    }
    crc
}

// ---------------------------------------------------------------------------
// Page / packet parsing
// ---------------------------------------------------------------------------

/// Page header flag: the page's first packet continues one from the page before.
const FLAG_CONTINUED: u8 = 0x01;
/// Page header flag: this page begins a logical stream.
const FLAG_BOS: u8 = 0x02;
/// Page header flag: this page ends a logical stream.
const FLAG_EOS: u8 = 0x04;

/// One Ogg page, as read off the wire.
struct Page {
    header_type: u8,
    /// Absolute granule position: the stream position once the last packet
    /// completing on this page is decoded; `-1` when no packet completes here.
    granule: i64,
    serial: u32,
    /// Page sequence number within the logical stream.
    seq: u32,
    /// The segment (lacing) table.
    laces: Vec<u8>,
    /// The page body. Shorter than the laces declare only when the input
    /// ended mid-page.
    body: Vec<u8>,
}

impl Page {
    fn is_bos(&self) -> bool {
        self.header_type & FLAG_BOS != 0
    }

    fn is_eos(&self) -> bool {
        self.header_type & FLAG_EOS != 0
    }

    fn is_continued(&self) -> bool {
        self.header_type & FLAG_CONTINUED != 0
    }

    /// Split the page body by its lacing values, appending to `partial` (the
    /// stream's packet carried over from earlier pages) and calling `emit` for
    /// every packet that completes on this page. A lace of 255 continues the
    /// packet; anything shorter ends it. (The page reader only hands over
    /// whole pages; the clamp below is a guard, not a path.) Packets come
    /// out as stream-0 [`Packet`]s; the last one completing on the page carries
    /// the page's granule position and, on an EOS page, the end-of-stream flag.
    ///
    /// `drop_head` discards the page's leading continued segments (up to the
    /// first that ends a packet): the tail of a packet whose earlier part was
    /// lost.
    fn split(&self, partial: &mut Vec<u8>, mut drop_head: bool, mut emit: impl FnMut(Packet)) {
        let last = self.laces.iter().rposition(|&l| l < 255);
        let mut data = 0usize;
        for (i, &lace) in self.laces.iter().enumerate() {
            let end = (data + lace as usize).min(self.body.len());
            if drop_head {
                data = end;
                drop_head = lace == 255;
                continue;
            }
            partial.extend_from_slice(&self.body[data..end]);
            data = end;
            if lace < 255 {
                let mut packet = Packet::from_data(0, std::mem::take(partial));
                if Some(i) == last {
                    // -1 = "no packet completes here"; never on a page that
                    // completes one, but a hostile file may say so anyway.
                    packet.end_position = (self.granule >= 0).then_some(self.granule);
                    packet.flags.end_of_stream = self.is_eos();
                }
                emit(packet);
            }
        }
    }
}

/// Fill `buf` from `r` as far as the input allows; returns the bytes read
/// (short only at end of input).
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(got)
}

/// The longest possible page: header, 255 lacing values, 255 × 255 body
/// bytes. A resync gives up after scanning this far without a capture pattern
/// (FFmpeg's `MAX_PAGE_SIZE`).
const MAX_PAGE: usize = 27 + 255 + 255 * 255;

/// Bytes of CRC-failed pages a stream may re-scan beyond [`WASTE_PER_BYTE`]
/// times its length before reading gives up.
const WASTE_ALLOWANCE: u64 = 1 << 20;
/// How many bytes of failed pages each byte of input may cost. Every failed
/// page is re-scanned from just past its capture pattern, so input packed with
/// fake capture patterns could otherwise make a few bytes of input cost a
/// whole page of CRC each; this keeps the work linear in the input.
const WASTE_PER_BYTE: u64 = 8;

/// The input, with the bytes of a CRC-failed page pushed back in front so a
/// page starting inside them is still found.
struct Source {
    r: std::io::BufReader<Input>,
    back: Vec<u8>,
    back_pos: usize,
    /// Bytes taken from `r` (each byte of input counted once).
    fresh: u64,
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.back_pos < self.back.len() {
            let n = buf.len().min(self.back.len() - self.back_pos);
            buf[..n].copy_from_slice(&self.back[self.back_pos..self.back_pos + n]);
            self.back_pos += n;
            return Ok(n);
        }
        let n = self.r.read(buf)?;
        self.fresh += n as u64;
        Ok(n)
    }
}

impl Source {
    /// Append the next `len` bytes to `out` (fewer only at end of input).
    /// Straight from the `BufReader` once the pushed-back bytes are used up:
    /// its own `read_to_end` skips zero-filling the destination.
    fn read_body(&mut self, len: u64, out: &mut Vec<u8>) -> std::io::Result<()> {
        let from_back = (self.back.len() - self.back_pos).min(len as usize);
        out.extend_from_slice(&self.back[self.back_pos..self.back_pos + from_back]);
        self.back_pos += from_back;
        let n = (&mut self.r)
            .take(len - from_back as u64)
            .read_to_end(out)?;
        self.fresh += n as u64;
        Ok(())
    }

    /// Make `bytes` the next ones read, ahead of anything already pushed back.
    fn unread(&mut self, bytes: &[&[u8]]) {
        let pending = &self.back[self.back_pos..];
        let mut back =
            Vec::with_capacity(bytes.iter().map(|b| b.len()).sum::<usize>() + pending.len());
        for b in bytes {
            back.extend_from_slice(b);
        }
        back.extend_from_slice(pending);
        self.back = back;
        self.back_pos = 0;
    }
}

/// Streams Ogg pages one at a time off a plain (non-seekable) reader.
struct PageReader {
    src: Source,
    /// Set once the input is exhausted or stopped looking like Ogg.
    done: bool,
    /// The last page failed its CRC: look for the next capture pattern
    /// instead of expecting one right here.
    resync: bool,
    /// Pages dropped for a bad CRC since [`take_dropped`](Self::take_dropped).
    dropped: u32,
    /// Bytes of CRC-failed pages so far (each is re-scanned once).
    wasted: u64,
}

impl PageReader {
    fn new(input: Input) -> PageReader {
        PageReader {
            src: Source {
                r: std::io::BufReader::new(input),
                back: Vec::new(),
                back_pos: 0,
                fresh: 0,
            },
            done: false,
            resync: false,
            dropped: 0,
            wasted: 0,
        }
    }

    /// How many pages failed their CRC (and were dropped) since the last call.
    fn take_dropped(&mut self) -> u32 {
        std::mem::take(&mut self.dropped)
    }

    /// Scan for the next `OggS`, consuming it; `false` if none starts within
    /// [`MAX_PAGE`] bytes (or before end of input).
    fn find_capture(&mut self) -> Result<bool> {
        let mut window = 0u32;
        let mut byte = [0u8];
        for _ in 0..MAX_PAGE {
            if read_full(&mut self.src, &mut byte)? == 0 {
                return Ok(false);
            }
            window = (window << 8) | byte[0] as u32;
            if window == u32::from_be_bytes(*b"OggS") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The next page whose CRC checks out, or `None` at end of input. Reading
    /// stops (without error) at the first position that does not hold a
    /// complete `OggS` page header + segment table, or a whole body: a page cut
    /// short by end of input is dropped, as libogg and FFmpeg drop it (#118).
    /// A page failing its CRC is dropped and counted (see
    /// [`take_dropped`](Self::take_dropped)), and the search resumes just
    /// past its capture pattern, FFmpeg's way.
    ///
    /// `first` makes a missing capture pattern, or a bad CRC, on the very
    /// first page an error instead of a quiet end of stream.
    fn next_page(&mut self, first: bool) -> Result<Option<Page>> {
        loop {
            if self.done {
                return Ok(None);
            }
            let mut hdr = [0u8; 27];
            if self.resync {
                if !self.find_capture()? {
                    self.done = true;
                    return Ok(None);
                }
                hdr[..4].copy_from_slice(b"OggS");
                if read_full(&mut self.src, &mut hdr[4..])? < 23 {
                    self.done = true;
                    return Ok(None);
                }
            } else {
                let got = read_full(&mut self.src, &mut hdr)?;
                if first && (got < 4 || &hdr[0..4] != b"OggS") {
                    self.done = true;
                    return Err(Error::invalid("ogg demux: not an Ogg file"));
                }
                if got < 27 || &hdr[0..4] != b"OggS" {
                    self.done = true;
                    return Ok(None);
                }
            }
            let mut laces = vec![0u8; hdr[26] as usize];
            if read_full(&mut self.src, &mut laces)? < laces.len() {
                self.done = true;
                return Ok(None);
            }
            // At most 255 * 255 bytes; `take` caps the read at what is
            // declared, and the allocation grows only with what is there.
            let body_len: u64 = laces.iter().map(|&l| l as u64).sum();
            let mut body = Vec::new();
            self.src.read_body(body_len, &mut body)?;
            let page = Page {
                header_type: hdr[5],
                granule: i64::from_le_bytes([
                    hdr[6], hdr[7], hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13],
                ]),
                serial: u32::from_le_bytes([hdr[14], hdr[15], hdr[16], hdr[17]]),
                seq: u32::from_le_bytes([hdr[18], hdr[19], hdr[20], hdr[21]]),
                laces,
                body,
            };
            if (page.body.len() as u64) < body_len {
                self.done = true;
                // Cut short by end of input: there is nothing to check the CRC
                // against, and a packet it ends would come out short and
                // decode to audio that is not in the file. Dropped, as libogg
                // and FFmpeg drop it (#118); the packet it began or carried on
                // stays incomplete and is never emitted.
                return Ok(None);
            }
            // The CRC covers the whole page with its own field zeroed.
            let crc = crc_update(0, &hdr[..22]);
            let crc = crc_update(crc, &[0; 4]);
            let crc = crc_update(crc, &hdr[26..]);
            let crc = crc_update(crc, &page.laces);
            let crc = crc_update(crc, &page.body);
            if crc == u32::from_le_bytes([hdr[22], hdr[23], hdr[24], hdr[25]]) {
                self.resync = false;
                return Ok(Some(page));
            }
            if first {
                self.done = true;
                return Err(Error::invalid("ogg demux: the first page fails its CRC"));
            }
            self.dropped = self.dropped.saturating_add(1);
            let size = (27 + page.laces.len() + page.body.len()) as u64;
            self.wasted = self.wasted.saturating_add(size);
            let budget = WASTE_PER_BYTE
                .saturating_mul(self.src.fresh)
                .saturating_add(WASTE_ALLOWANCE);
            if self.wasted > budget {
                self.done = true;
                return Ok(None);
            }
            // A real page may begin anywhere after the bad capture pattern:
            // a corrupt lacing table makes the "page" swallow the next one.
            self.src.unread(&[&hdr[4..], &page.laces, &page.body]);
            self.resync = true;
        }
    }
}

/// What a logical stream's first packet says it carries.
struct Mapping {
    codec_id: CodecId,
    channels: u16,
    sample_rate: u32,
    sample_format: SampleFormat,
    /// Header packets that precede the audio (Opus 2, Vorbis 3).
    headers: usize,
}

/// Identify the Ogg-mapped codec from a logical stream's first packet.
fn identify(first: &[u8]) -> Option<Mapping> {
    if first.len() >= 19 && &first[0..8] == b"OpusHead" {
        Some(Mapping {
            codec_id: CodecId::Opus,
            channels: first[9] as u16,
            // OpusHead's rate field is the encoder's *input* rate, for
            // information only: Ogg Opus decodes, and counts granules and
            // pre-skip, at 48 kHz — as FFmpeg reports it.
            sample_rate: 48_000,
            sample_format: SampleFormat::F32,
            headers: 2,
        })
    } else if first.len() >= 16 && first[0] == 1 && &first[1..7] == b"vorbis" {
        Some(Mapping {
            codec_id: CodecId::Vorbis,
            channels: first[11] as u16,
            sample_rate: u32::from_le_bytes([first[12], first[13], first[14], first[15]]),
            // The Vorbis decoder emits float, as FFmpeg's does.
            sample_format: SampleFormat::F32,
            headers: 3,
        })
    } else if first.len() >= 51
        && first[0] == 0x7F
        && &first[1..5] == b"FLAC"
        && &first[9..13] == b"fLaC"
    {
        // 0x7F "FLAC", version (2), header packet count (2), "fLaC", then
        // the STREAMINFO block: its 4-byte header at 13, its body at 17.
        let si = &first[17..];
        Some(Mapping {
            codec_id: CodecId::Flac,
            channels: ((si[12] >> 1) & 7) as u16 + 1,
            sample_rate: ((si[10] as u32) << 12) | ((si[11] as u32) << 4) | ((si[12] as u32) >> 4),
            // The FLAC decoder emits float, as the native FLAC demuxer says.
            sample_format: SampleFormat::F32,
            // Only the mapping packet is needed; metadata packets after it
            // are dropped by `is_flac_frame`, whatever their declared count.
            headers: 1,
        })
    } else {
        None
    }
}

/// Whether an Ogg FLAC packet is an audio frame: it opens with the 14-bit
/// frame sync code. Metadata blocks open with a block type (0..=0x7E, plus the
/// last-block flag), never 0xFF.
fn is_flac_frame(p: &[u8]) -> bool {
    p.len() >= 2 && p[0] == 0xFF && p[1] & 0xFE == 0xF8
}

// ---------------------------------------------------------------------------
// Page / OpusHead building
// ---------------------------------------------------------------------------

/// A page is sent once it holds this many bytes, or this many packets (a second of Opus).
const PAGE_BYTES: usize = 4096;
const PAGE_PACKETS: usize = 50;

/// Lays packets out as the pages of one logical stream.
struct PageWriter {
    serial: u32,
    seq: u32,
    /// The page being filled: its lacing values, its body, and how many packets end on it.
    laces: Vec<u8>,
    body: Vec<u8>,
    ended: usize,
    /// The granule position after the last packet that ends on it.
    granule: u64,
    /// It starts with the rest of a packet from the page before.
    continued: bool,
}

impl PageWriter {
    fn new(serial: u32) -> PageWriter {
        PageWriter {
            serial,
            seq: 0,
            laces: Vec::new(),
            body: Vec::new(),
            ended: 0,
            granule: 0,
            continued: false,
        }
    }

    /// Add a packet after which the stream stands at `granule`. Pages that are full go to `out`, but
    /// not before there is something for the next: the last one is marked.
    fn packet(&mut self, out: &mut Vec<u8>, packet: &[u8], granule: u64) {
        if self.body.len() >= PAGE_BYTES || self.ended >= PAGE_PACKETS {
            self.flush(out, false);
        }
        // A packet ends with a lace below 255, which is 0 if its length is a multiple of 255.
        let whole = packet.chunks_exact(255);
        let rest = whole.remainder();
        for segment in whole.chain([rest]) {
            if self.laces.len() == 255 {
                self.flush(out, false);
                self.continued = segment.as_ptr() != packet.as_ptr();
            }
            self.laces.push(segment.len() as u8);
            self.body.extend_from_slice(segment);
        }
        self.ended += 1;
        self.granule = granule;
    }

    /// Send the page, `last` being the end of the stream.
    fn flush(&mut self, out: &mut Vec<u8>, last: bool) {
        if self.laces.is_empty() {
            return;
        }
        let mut flags = 0;
        for (on, flag) in [
            (self.continued, FLAG_CONTINUED),
            (self.seq == 0, FLAG_BOS),
            (last, FLAG_EOS),
        ] {
            flags |= if on { flag } else { 0 };
        }
        let granule = if self.ended > 0 {
            self.granule
        } else {
            u64::MAX
        };
        let start = out.len();
        out.extend_from_slice(b"OggS");
        out.extend_from_slice(&[0, flags]); // version, flags
        out.extend_from_slice(&granule.to_le_bytes());
        out.extend_from_slice(&self.serial.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&[0; 4]); // CRC, below
        out.push(self.laces.len() as u8);
        out.extend_from_slice(&self.laces);
        out.extend_from_slice(&self.body);
        let crc = ogg_crc32(&out[start..]);
        out[start + 22..start + 26].copy_from_slice(&crc.to_le_bytes());

        self.seq += 1;
        self.laces.clear();
        self.body.clear();
        self.ended = 0;
        self.continued = false;
    }
}

fn opus_head(channels: u8, sample_rate: u32) -> Vec<u8> {
    let mut v = b"OpusHead".to_vec();
    v.push(1); // version
    v.push(channels);
    v.extend_from_slice(&0u16.to_le_bytes()); // pre-skip
    v.extend_from_slice(&sample_rate.to_le_bytes()); // input sample rate
    v.extend_from_slice(&0u16.to_le_bytes()); // output gain
    v.push(0); // channel mapping family 0 (mono/stereo)
    v
}

fn opus_tags(tags: &Dictionary) -> Vec<u8> {
    let mut v = b"OpusTags".to_vec();
    v.extend(vorbis_comment::write(b"remade_ffmpeg_rs", tags));
    v
}

/// What a Vorbis comment header starts with.
const COMMENT_HEADER: &[u8] = b"\x03vorbis";

/// The comment header `header` with `tags` in place of its own.
fn with_tags(header: &[u8], tags: &Dictionary) -> Vec<u8> {
    let Some(body) = header.strip_prefix(COMMENT_HEADER) else {
        return header.to_vec();
    };
    let (vendor, _) = vorbis_comment::parse(body);
    let mut v = COMMENT_HEADER.to_vec();
    v.extend(vorbis_comment::write(vendor, tags));
    v.push(1); // framing bit
    v
}

/// Headers packed by [`pack_headers`], or none if that is not what `packed` is.
fn unpack_headers(mut packed: &[u8]) -> Vec<Vec<u8>> {
    let mut headers = Vec::new();
    while let Some((length, rest)) = packed.split_first_chunk::<4>() {
        let length = u32::from_le_bytes(*length) as usize;
        let Some(header) = rest.get(..length) else {
            return Vec::new();
        };
        headers.push(header.to_vec());
        packed = &rest[length..];
    }
    headers
}

/// How long the packets of a stream are.
enum Timing {
    Vorbis(VorbisTiming),
    Opus,
}

impl Timing {
    fn new(codec: CodecId, headers: &[Vec<u8>]) -> Option<Timing> {
        match codec {
            CodecId::Vorbis => VorbisTiming::new(headers).map(Timing::Vorbis),
            CodecId::Opus => Some(Timing::Opus),
            _ => None,
        }
    }

    /// How many samples the next packet adds to the stream.
    fn samples(&mut self, packet: &[u8]) -> Option<u64> {
        match self {
            Timing::Vorbis(t) => t.samples(packet),
            Timing::Opus => opus_samples(packet),
        }
    }
}

/// The samples at 48 kHz in an Opus packet, from its first bytes (RFC 6716, 3.1).
fn opus_samples(packet: &[u8]) -> Option<u64> {
    let toc = *packet.first()?;
    let (config, size) = (toc >> 3, usize::from(toc >> 3 & 3));
    let frame = match config {
        0..12 => [480, 960, 1920, 2880][size],
        12..16 => [480, 960][size & 1],
        _ => [120, 240, 480, 960][size],
    };
    let frames = match toc & 3 {
        0 => 1,
        3 => packet.get(1)? & 0x3F,
        _ => 2,
    };
    Some(frame * u64::from(frames))
}

/// How long the packets of a Vorbis stream are, from its headers: FFmpeg's way of finding the modes,
/// which are at the end of the setup header, without reading what is before them.
struct VorbisTiming {
    sizes: [u64; 2],
    /// Whether each mode has the larger block.
    long: Vec<bool>,
    /// The size of the block before.
    before: Option<u64>,
}

impl VorbisTiming {
    fn new(headers: &[Vec<u8>]) -> Option<VorbisTiming> {
        let [ident, _, setup] = headers else {
            return None;
        };
        let sizes = *ident.get(28)?;
        let body = setup.strip_prefix(b"\x05vorbis")?;
        let bit = |i: usize| body[i / 8] >> (i % 8) & 1 == 1;
        let number = |from: usize, bits: usize| {
            (0..bits).fold(0usize, |n, i| n | usize::from(bit(from + i)) << i)
        };
        // The framing bit is the last one set.
        let end = (0..body.len() * 8).rev().find(|&i| bit(i))?;
        // Each mode is a flag, two zero fields of 16 bits and the number of a mapping, and their
        // count, less one, is in the 6 bits before the first. Of the counts that fit, the largest
        // is right: what looks like one among the modes has to agree with a whole row of them.
        let plausible = |count: usize| {
            let first = end.checked_sub(41 * count)?;
            let modes = (0..count).map(|m| first + 41 * m);
            let zero = modes.clone().all(|at| number(at + 1, 32) == 0);
            let counted = first >= 6 && number(first - 6, 6) + 1 == count;
            (zero && counted).then(|| modes.map(bit).collect())
        };
        Some(VorbisTiming {
            sizes: [1 << (sizes & 15), 1 << (sizes >> 4)],
            long: (1..=64).rev().find_map(plausible)?,
            before: None,
        })
    }

    /// How many samples the next packet adds to the stream.
    fn samples(&mut self, packet: &[u8]) -> Option<u64> {
        let first = u64::from(*packet.first()?);
        if first & 1 == 1 {
            return None; // not audio
        }
        let bits = self.long.len().next_power_of_two().ilog2();
        let mode = first >> 1 & ((1 << bits) - 1);
        let size = self.sizes[usize::from(*self.long.get(mode as usize)?)];
        let before = self.before.replace(size);
        Some(before.map_or(0, |before| (before + size) / 4))
    }
}

/// Pack header packets length-prefixed (`u32 LE` + bytes) for a codec's
/// `extradata` — Vorbis needs its three setup headers handed to the decoder.
fn pack_headers(headers: &[&[u8]]) -> Vec<u8> {
    let mut v = Vec::new();
    for h in headers {
        v.extend_from_slice(&(h.len() as u32).to_le_bytes());
        v.extend_from_slice(h);
    }
    v
}

// ---------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------

/// The logical stream exposed as stream 0.
struct Target {
    serial: u32,
    codec_id: CodecId,
    /// Header packets still to drop before audio resumes (OpusTags when
    /// `read_header` stopped at OpusHead, or a chained link's headers).
    skip: usize,
    /// The packet carried over from this stream's previous page.
    partial: Vec<u8>,
    /// This stream's EOS page has passed: a new BOS page may chain on.
    ended: bool,
    /// A chained link whose first packet has not been identified yet.
    verify: bool,
    /// The sequence number this stream's next page should carry.
    next_seq: u32,
    /// A page failed its CRC since this stream's last page: if the next one
    /// is not `next_seq`, the dropped page was ours and its packets are lost.
    damaged: bool,
}

/// Streaming Ogg demuxer: pages are read one at a time, so memory is bounded
/// by the largest packet, not the file. `read_header` reads only as far as
/// the chosen stream's codec headers; audio packets it had to read past are
/// queued for [`read_packet`](Demuxer::read_packet).
struct OggDemuxer {
    input: Option<Input>,
    pages: Option<PageReader>,
    target: Option<Target>,
    queue: VecDeque<Packet>,
    /// The exposed stream's time base (1 / sample rate): granule units.
    time_base: Rational,
    /// The tags of its comment header.
    tags: Dictionary,
    /// What tells how long packets are, and where the stream is.
    timing: Option<Timing>,
    position: i64,
    /// Samples at the start that are not to be heard: the stream's time starts after them.
    delay: i64,
}

impl OggDemuxer {
    fn new(input: Input) -> OggDemuxer {
        OggDemuxer {
            input: Some(input),
            pages: None,
            target: None,
            queue: VecDeque::new(),
            time_base: Rational::new(1, 1000),
            tags: Dictionary::new(),
            timing: None,
            position: 0,
            delay: 0,
        }
    }

    /// Give a packet its time: it starts where the one before ended. Its duration is what it
    /// decodes to, also where the stream ends sooner.
    fn time(&mut self, packet: &mut Packet) {
        let samples = self.timing.as_mut().and_then(|t| t.samples(&packet.data));
        if let Some(samples) = samples {
            packet.pts = Some(self.position - self.delay);
            packet.duration = samples as i64;
            self.position += samples as i64;
        }
        if let Some(end) = packet.end_position {
            self.position = end;
        }
    }
}

impl Demuxer for OggDemuxer {
    fn read_header(&mut self) -> Result<Vec<Stream>> {
        let input = self
            .input
            .take()
            .ok_or_else(|| Error::invalid("ogg demux: header already read"))?;
        let mut pages = PageReader::new(input);

        // Logical streams whose first packet is still being reassembled.
        let mut pending: HashMap<u32, Vec<u8>> = HashMap::new();
        // Logical streams whose first packet named no codec we map.
        let mut ignored: HashSet<u32> = HashSet::new();
        let mut any_packet = false;
        // The chosen stream, its packets so far, and its carried-over packet.
        let mut chosen: Option<(u32, Mapping)> = None;
        let mut got: Vec<Packet> = Vec::new();
        let mut partial: Vec<u8> = Vec::new();
        let mut ended = false;
        let mut next_seq = 0u32;
        let mut first = true;
        loop {
            if let Some((_, m)) = &chosen {
                // Opus has its tags in the second packet; Vorbis needs all three.
                let need = match m.codec_id {
                    CodecId::Vorbis => 3,
                    CodecId::Opus => 2,
                    _ => 1,
                };
                if got.len() >= need {
                    break;
                }
            }
            let page = pages.next_page(first)?;
            if pages.take_dropped() > 0 {
                return Err(Error::invalid(
                    "ogg demux: a page among the stream headers fails its CRC",
                ));
            }
            let Some(page) = page else {
                break;
            };
            first = false;
            if let Some((serial, _)) = &chosen {
                if page.serial == *serial {
                    next_seq = page.seq.wrapping_add(1);
                    page.split(&mut partial, false, |p| got.push(p));
                    ended |= page.is_eos();
                }
                continue;
            }
            if ignored.contains(&page.serial) {
                // BOS pages all come first: once a stream we already gave up
                // on continues and nothing else is mid-identification, no
                // later page can introduce a codec we map.
                if !page.is_bos() && pending.is_empty() {
                    break;
                }
                continue;
            }
            let mut completed = Vec::new();
            page.split(pending.entry(page.serial).or_default(), false, |p| {
                completed.push(p)
            });
            if completed.is_empty() {
                continue;
            }
            any_packet = true;
            let left = pending.remove(&page.serial).unwrap_or_default();
            let mut packets = completed.into_iter();
            let Some(head) = packets.next() else {
                continue;
            };
            match identify(&head.data) {
                Some(m) => {
                    chosen = Some((page.serial, m));
                    next_seq = page.seq.wrapping_add(1);
                    got.push(head);
                    got.extend(packets);
                    partial = left;
                    ended = page.is_eos();
                    pending.clear(); // other logical streams are not exposed
                }
                None => {
                    ignored.insert(page.serial);
                }
            }
        }

        let Some((serial, m)) = chosen else {
            return Err(if any_packet {
                Error::unsupported("ogg demux: unrecognized codec (expected Opus, Vorbis or FLAC)")
            } else {
                Error::invalid("ogg demux: no packets")
            });
        };
        let extradata = match m.codec_id {
            CodecId::Vorbis => {
                if got.len() < 3 {
                    return Err(Error::invalid("ogg demux: Vorbis is missing setup headers"));
                }
                let three: Vec<&[u8]> = got.iter().take(3).map(|p| p.data.as_slice()).collect();
                pack_headers(&three)
            }
            CodecId::Flac => got[0].data[9..].to_vec(),
            _ => got[0].data.clone(),
        };
        let comments = got.get(1).and_then(|p| match m.codec_id {
            CodecId::Vorbis => p.data.strip_prefix(COMMENT_HEADER),
            CodecId::Opus => p.data.strip_prefix(b"OpusTags"),
            _ => None,
        });
        if let Some(comments) = comments {
            self.tags = vorbis_comment::parse(comments).1;
        }
        self.timing = Timing::new(m.codec_id, &unpack_headers(&extradata));
        if let (CodecId::Opus, Some([low, high])) = (m.codec_id, extradata.get(10..12)) {
            self.delay = u16::from_le_bytes([*low, *high]).into();
        }
        let consumed = got.len().min(m.headers);
        self.queue = got
            .drain(consumed..)
            .filter(|p| m.codec_id != CodecId::Flac || is_flac_frame(&p.data))
            .collect();
        self.target = Some(Target {
            serial,
            codec_id: m.codec_id,
            skip: m.headers - consumed,
            partial,
            ended,
            verify: false,
            next_seq,
            damaged: false,
        });
        self.pages = Some(pages);

        let mut stream = Stream::new(0, m.codec_id);
        stream.channels = m.channels;
        stream.sample_rate = if m.sample_rate == 0 {
            48_000
        } else {
            m.sample_rate
        };
        stream.sample_format = Some(m.sample_format);
        stream.extradata = extradata;
        if self.delay > 0 {
            stream.codec_delay_ns = self.delay as u64 * 1_000_000_000 / 48_000;
            stream.seek_preroll_ns = 80_000_000;
        }
        stream.time_base = Rational::new(1, stream.sample_rate.max(1) as i32);
        self.time_base = stream.time_base;
        Ok(vec![stream])
    }

    fn metadata(&self) -> Option<&Dictionary> {
        Some(&self.tags)
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(mut packet) = self.queue.pop_front() {
                packet.time_base = self.time_base;
                self.time(&mut packet);
                return Ok(packet);
            }
            let (Some(pages), Some(t)) = (self.pages.as_mut(), self.target.as_mut()) else {
                return Err(Error::Eof);
            };
            let page = pages.next_page(false)?;
            if pages.take_dropped() > 0 {
                // Still dropping header packets (OpusTags, say): a lost one
                // would shift every packet after it. Fail cleanly instead.
                if t.skip > 0 && t.skip != usize::MAX {
                    return Err(Error::invalid(
                        "ogg demux: a page among the stream headers fails its CRC",
                    ));
                }
                t.damaged = true;
            }
            let Some(page) = page else {
                return Err(Error::Eof);
            };
            if page.serial != t.serial {
                if !(t.ended && page.is_bos()) {
                    continue; // another logical stream: not exposed
                }
                // A chained link starts: follow it if it carries the same codec.
                *t = Target {
                    serial: page.serial,
                    codec_id: t.codec_id,
                    skip: 0,
                    partial: Vec::new(),
                    ended: false,
                    verify: true,
                    next_seq: page.seq,
                    damaged: false,
                };
            }
            // A gap after a CRC failure means the dropped page was this
            // stream's. The packet it ended (carried in `partial`) and the one
            // it began (continued on this page) are both incomplete: drop
            // them rather than splice the pieces together.
            let lost = std::mem::take(&mut t.damaged) && page.seq != t.next_seq;
            t.next_seq = page.seq.wrapping_add(1);
            if lost {
                t.partial.clear();
            }
            let drop_head = lost && page.is_continued();
            let Target {
                codec_id,
                skip,
                partial,
                ended,
                verify,
                ..
            } = t;
            let queue = &mut self.queue;
            page.split(partial, drop_head, |p| {
                if *verify {
                    *verify = false;
                    match identify(&p.data) {
                        Some(m) if m.codec_id == *codec_id => *skip = m.headers - 1,
                        _ => {
                            // Different codec: drop this link, await another.
                            *skip = usize::MAX;
                            *ended = true;
                        }
                    }
                } else if *skip > 0 {
                    *skip -= 1;
                } else if *codec_id != CodecId::Flac || is_flac_frame(&p.data) {
                    queue.push_back(p);
                }
            });
            *ended |= page.is_eos();
        }
    }
}

// ---------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------

struct OggMuxer {
    out: Output,
    tracks: Vec<Track>,
    /// Audio that came before the headers of every stream were there: those all go first.
    early: Vec<(usize, Vec<u8>, Time)>,
    started: bool,
    /// All the tags the file is to have; without them, those in the headers stay.
    tags: Option<Dictionary>,
}

/// One of the streams.
struct Track {
    codec: CodecId,
    /// Vorbis has three: the encoder emits them as the first three packets, and a stream that is
    /// copied has them in its extradata instead.
    headers: Vec<Vec<u8>>,
    pages: PageWriter,
    timing: Option<Timing>,
    granule: u64,
    /// The number of audio packets so far.
    packets: u64,
}

/// What is known of a packet's place in the stream.
struct Time {
    /// Where the stream stands after it.
    end: Option<i64>,
    /// How long it is, 0 if unknown.
    duration: i64,
    /// Samples at its end that are not to be heard.
    padding: u32,
}

impl Track {
    fn new(stream: &Stream, serial: u32) -> Track {
        let headers = match stream.codec_id {
            CodecId::Vorbis => unpack_headers(&stream.extradata),
            _ if stream.extradata.starts_with(b"OpusHead") => vec![stream.extradata.clone()],
            _ => {
                let channels = stream.channels.clamp(1, 255) as u8;
                vec![opus_head(channels, stream.sample_rate.max(1))]
            }
        };
        Track {
            codec: stream.codec_id,
            headers,
            pages: PageWriter::new(serial),
            timing: None,
            granule: 0,
            packets: 0,
        }
    }

    /// Whether its headers are all there.
    fn ready(&self) -> bool {
        self.codec != CodecId::Vorbis || self.headers.len() >= 3
    }

    /// Put the tags where they go, and get to know the stream.
    fn start(&mut self, tags: Option<&Dictionary>) {
        match (self.codec, tags) {
            (CodecId::Vorbis, Some(tags)) => {
                if let Some(comment) = self.headers.get_mut(1) {
                    *comment = with_tags(comment, tags);
                }
            }
            (CodecId::Vorbis, None) => {}
            (_, tags) => self
                .headers
                .push(opus_tags(tags.unwrap_or(&Dictionary::new()))),
        }
        self.timing = Timing::new(self.codec, &self.headers);
    }

    /// Give each of these headers a page.
    fn write_headers(&mut self, out: &mut Vec<u8>, which: std::ops::Range<usize>) {
        for header in self.headers.get(which).unwrap_or_default() {
            self.pages.packet(out, header, 0);
            self.pages.flush(out, false);
        }
    }

    /// The granule after a packet is its end position; without that, what the packet says it adds;
    /// and at the end, less what is not to be heard.
    ///
    /// The first packet of Vorbis, which decodes to nothing, has a page of its own: FFmpeg cuts 576
    /// samples too many off a stream that is all on one page.
    fn write(&mut self, out: &mut Vec<u8>, packet: &[u8], time: &Time) {
        if self.codec == CodecId::Vorbis && self.packets == 1 && self.granule == 0 {
            self.pages.flush(out, false);
        }
        let samples = self.timing.as_mut().and_then(|t| t.samples(packet));
        self.granule = match (time.end, samples) {
            (Some(end), _) => end.max(0) as u64,
            (None, Some(samples)) => {
                (self.granule + samples).saturating_sub(u64::from(time.padding))
            }
            // Not a packet of such a stream: a long block, unless it is said to be shorter.
            (None, None) if time.duration > 0 => self.granule + time.duration as u64,
            (None, None) => self.granule + 1024,
        };
        self.packets += 1;
        self.pages.packet(out, packet, self.granule);
    }
}

impl OggMuxer {
    fn new(out: Output) -> OggMuxer {
        OggMuxer {
            out,
            tracks: Vec::new(),
            early: Vec::new(),
            started: false,
            tags: None,
        }
    }

    /// The headers: the first of every stream, then the others, then what had to wait for them.
    fn start(&mut self, out: &mut Vec<u8>) {
        self.started = true;
        for track in &mut self.tracks {
            track.start(self.tags.as_ref());
            track.write_headers(out, 0..1);
        }
        for track in &mut self.tracks {
            let all = track.headers.len();
            track.write_headers(out, 1..all);
        }
        for (track, packet, time) in std::mem::take(&mut self.early) {
            self.tracks[track].write(out, &packet, &time);
        }
    }

    /// Hand pages on at once, so that a stream can be heard while it is made.
    fn send(&mut self, pages: &[u8]) -> Result<()> {
        if !pages.is_empty() {
            self.out.write_all(pages)?;
            self.out.flush()?;
        }
        Ok(())
    }
}

impl Muxer for OggMuxer {
    fn set_metadata(&mut self, metadata: &Dictionary) {
        self.tags = Some(metadata.clone());
    }

    fn write_header(&mut self, streams: &[Stream]) -> Result<()> {
        let fits = |s: &Stream| matches!(s.codec_id, CodecId::Opus | CodecId::Vorbis);
        if streams.is_empty() || !streams.iter().all(fits) {
            return Err(Error::unsupported(
                "ogg mux: holds `opus` and `vorbis` streams only",
            ));
        }
        self.tracks = (1..).zip(streams).map(|(n, s)| Track::new(s, n)).collect();
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let index = packet.stream_index;
        let Some(track) = self.tracks.get_mut(index) else {
            return Err(Error::invalid("ogg mux: no such stream"));
        };
        let mut pages = Vec::new();
        if track.codec == CodecId::Vorbis && packet.data.get(1..7) == Some(b"vorbis") {
            if !track.ready() {
                track.headers.push(packet.data.clone());
            }
        } else {
            let time = Time {
                end: packet.end_position,
                duration: packet.duration,
                padding: packet.discard_padding,
            };
            if self.started {
                track.write(&mut pages, &packet.data, &time);
            } else {
                self.early.push((index, packet.data.clone(), time));
            }
        }
        if !self.started && self.tracks.iter().all(Track::ready) {
            self.start(&mut pages);
        }
        self.send(&pages)
    }

    fn write_trailer(&mut self) -> Result<()> {
        let mut pages = Vec::new();
        if !self.started {
            self.start(&mut pages);
        }
        for track in &mut self.tracks {
            track.pages.flush(&mut pages, true);
        }
        self.send(&pages)?;
        self.out.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);
    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Oracle: the whole-buffer parser the streaming demuxer replaced, kept so
    /// equivalence is checked, not assumed; since #118 it drops a final page
    /// whose body is cut short, as libogg does.
    fn reference_packets(buf: &[u8]) -> Vec<Vec<u8>> {
        let mut packets = Vec::new();
        let mut partial: Vec<u8> = Vec::new();
        let mut i = 0;
        while i + 27 <= buf.len() && &buf[i..i + 4] == b"OggS" {
            let num_segments = buf[i + 26] as usize;
            let table_end = i + 27 + num_segments;
            if table_end > buf.len() {
                break;
            }
            let segment_table = &buf[i + 27..table_end];
            let body: usize = segment_table.iter().map(|&l| l as usize).sum();
            if table_end + body > buf.len() {
                break;
            }
            let mut data = table_end;
            for &lace in segment_table {
                let end = data + lace as usize;
                partial.extend_from_slice(&buf[data..end]);
                data = end;
                if lace < 255 {
                    packets.push(std::mem::take(&mut partial));
                }
            }
            i = data;
        }
        packets
    }

    /// (codec, extradata, audio packets) as the old whole-file demuxer saw them.
    type Demuxed = (CodecId, Vec<u8>, Vec<Vec<u8>>);

    fn reference_demux(buf: &[u8]) -> std::result::Result<Demuxed, ()> {
        if probe_ogg(buf) == 0 {
            return Err(());
        }
        let packets = reference_packets(buf);
        let first = packets.first().ok_or(())?;
        let (codec, headers, extradata) = if first.len() >= 19 && &first[0..8] == b"OpusHead" {
            (CodecId::Opus, 2, first.clone())
        } else if first.len() >= 16 && first[0] == 1 && &first[1..7] == b"vorbis" {
            if packets.len() < 3 {
                return Err(());
            }
            let three: Vec<&[u8]> = packets.iter().take(3).map(|p| p.as_slice()).collect();
            (CodecId::Vorbis, 3, pack_headers(&three))
        } else {
            return Err(());
        };
        Ok((
            codec,
            extradata,
            packets.into_iter().skip(headers).collect(),
        ))
    }

    fn demux_all(input: Input) -> std::result::Result<Demuxed, ()> {
        let mut dem = OggDemuxer::new(input);
        let streams = dem.read_header().map_err(|_| ())?;
        let mut packets = Vec::new();
        loop {
            match dem.read_packet() {
                Ok(p) => {
                    assert_eq!(p.stream_index, 0);
                    packets.push(p.data);
                }
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected demux error {e}"),
            }
        }
        Ok((streams[0].codec_id, streams[0].extradata.clone(), packets))
    }

    fn demux_bytes(buf: &[u8]) -> std::result::Result<Demuxed, ()> {
        demux_all(Box::new(Cursor::new(buf.to_vec())))
    }

    /// Demux to the end or the first error, whatever it is.
    fn demux_lenient(buf: &[u8]) -> Vec<Vec<u8>> {
        let mut dem = OggDemuxer::new(Box::new(Cursor::new(buf.to_vec())));
        let mut packets = Vec::new();
        if dem.read_header().is_ok() {
            while let Ok(p) = dem.read_packet() {
                packets.push(p.data);
            }
        }
        packets
    }

    /// Mux `n` pseudo-random "Opus" packets of up to `max_len` bytes.
    fn muxed_opus(n: usize, max_len: usize) -> Vec<u8> {
        let sink = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        let mut mux = OggMuxer::new(Box::new(sink.clone()));
        let mut s = Stream::new(0, CodecId::Opus);
        s.channels = 2;
        s.sample_rate = 48_000;
        mux.write_header(&[s]).unwrap();
        let mut x = 0x9E37_79B9u32;
        for i in 0..n {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let len = 1 + (x as usize % max_len);
            let data: Vec<u8> = (0..len).map(|k| (k as u32 ^ x ^ i as u32) as u8).collect();
            mux.write_packet(&Packet::from_data(0, data)).unwrap();
        }
        mux.write_trailer().unwrap();
        let file = sink.0.lock().unwrap().clone();
        file
    }

    /// A raw page with the given segment table and body (CRC filled in).
    fn raw_page(header_type: u8, serial: u32, seq: u32, segments: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = b"OggS".to_vec();
        out.push(0);
        out.push(header_type);
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.push(segments.len() as u8);
        out.extend_from_slice(segments);
        out.extend_from_slice(body);
        let crc = ogg_crc32(&out);
        out[22..26].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Lay `packet` out as pages of at most `per_page` lacing segments each,
    /// so long packets continue across pages.
    fn paged(
        header_type: u8,
        serial: u32,
        seq: &mut u32,
        packet: &[u8],
        per_page: usize,
    ) -> Vec<u8> {
        let mut laces = vec![255u8; packet.len() / 255];
        laces.push((packet.len() % 255) as u8);
        let mut out = Vec::new();
        let mut at = 0usize;
        for (i, chunk) in laces.chunks(per_page).enumerate() {
            let len: usize = chunk.iter().map(|&l| l as usize).sum();
            let ht = if i == 0 { header_type } else { 0x01 }; // continued
            out.extend(raw_page(ht, serial, *seq, chunk, &packet[at..at + len]));
            at += len;
            *seq += 1;
        }
        out
    }

    fn head_opus() -> Vec<u8> {
        opus_head(2, 48_000)
    }

    /// Counts the bytes the demuxer pulls from its input.
    struct Counting {
        inner: Cursor<Vec<u8>>,
        read: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Read for Counting {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.read.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
            Ok(n)
        }
    }

    #[test]
    fn streaming_matches_whole_file_parser_on_muxed_files() {
        for (n, max_len) in [
            (0, 1),
            (1, 1),
            (50, 254),
            (300, 255),
            (200, 700),
            (40, 20_000),
        ] {
            let file = muxed_opus(n, max_len);
            let want = reference_demux(&file).unwrap();
            assert_eq!(demux_bytes(&file).unwrap(), want, "n={n} max_len={max_len}");
            assert_eq!(want.2.len(), n);
        }
    }

    #[test]
    fn read_header_reads_only_the_header() {
        // ~4 MB of audio: opening it must touch only the first page or two.
        let file = muxed_opus(8_000, 1_000);
        assert!(file.len() > 3_000_000, "{}", file.len());
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut dem = OggDemuxer::new(Box::new(Counting {
            inner: Cursor::new(file.clone()),
            read: read.clone(),
        }));
        let streams = dem.read_header().unwrap();
        assert_eq!(streams[0].codec_id, CodecId::Opus);
        let consumed = read.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            consumed < 64 * 1024,
            "read_header consumed {consumed} bytes"
        );
        // ...and packets stream: reading one doesn't pull the file in either.
        dem.read_packet().unwrap();
        let consumed = read.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            consumed < 64 * 1024,
            "first packet consumed {consumed} bytes"
        );
        let mut n = 1;
        while dem.read_packet().is_ok() {
            n += 1;
        }
        assert_eq!(n, 8_000);
        assert_eq!(read.load(std::sync::atomic::Ordering::Relaxed), file.len());
    }

    #[test]
    fn vorbis_header_cost_and_queued_audio() {
        // Vorbis headers spanning pages, with audio sharing the setup's last
        // page: read_header must stop there and queue (not lose) the audio.
        let mut ident = vec![1u8];
        ident.extend_from_slice(b"vorbis");
        ident.extend_from_slice(&0u32.to_le_bytes());
        ident.push(2);
        ident.extend_from_slice(&44_100u32.to_le_bytes());
        ident.resize(30, 0);
        let comment: Vec<u8> = (0..3000u32).map(|i| i as u8).collect();
        let setup: Vec<u8> = (0..9000u32).map(|i| (i * 3) as u8).collect();
        let a = vec![0x10u8; 100];
        let b = vec![0x20u8; 70];
        let mut file = raw_page(0x02, 7, 0, &[30], &ident);
        let mut seq = 1;
        file.extend(paged(0, 7, &mut seq, &comment, 4));
        // The setup's tail page also carries packets a and b.
        let mut laces = vec![255u8; setup.len() / 255];
        laces.push((setup.len() % 255) as u8);
        let (head, tail) = laces.split_at(laces.len() - 2);
        let head_len: usize = head.iter().map(|&l| l as usize).sum();
        file.extend(raw_page(0, 7, seq, head, &setup[..head_len]));
        let mut tail = tail.to_vec();
        tail.extend_from_slice(&[100, 70]);
        let mut body = setup[head_len..].to_vec();
        body.extend_from_slice(&a);
        body.extend_from_slice(&b);
        file.extend(raw_page(0x01, 7, seq + 1, &tail, &body));
        let audio: Vec<u8> = vec![0x30u8; 60];
        for i in 0..20_000 {
            file.extend(raw_page(0, 7, seq + 2 + i, &[60], &audio));
        }

        let want = reference_demux(&file).unwrap();
        let read = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut dem = OggDemuxer::new(Box::new(Counting {
            inner: Cursor::new(file.clone()),
            read: read.clone(),
        }));
        let streams = dem.read_header().unwrap();
        assert!(read.load(std::sync::atomic::Ordering::Relaxed) < 64 * 1024);
        assert_eq!(streams[0].codec_id, CodecId::Vorbis);
        assert_eq!(streams[0].extradata, want.1);
        assert_eq!(dem.read_packet().unwrap().data, a);
        assert_eq!(dem.read_packet().unwrap().data, b);
        assert_eq!(demux_bytes(&file).unwrap(), want);
    }

    #[test]
    fn every_truncation_matches_the_whole_file_parser() {
        // Includes packets continued across pages and > 255-byte packets.
        let mut seq = 0;
        let mut file = paged(0x02, 3, &mut seq, &head_opus(), 255);
        file.extend(paged(0, 3, &mut seq, &opus_tags(&Dictionary::new()), 255));
        for i in 0..12usize {
            let p: Vec<u8> = (0..(i * 211 % 900 + 1)).map(|k| (k + i) as u8).collect();
            file.extend(paged(0, 3, &mut seq, &p, 2));
        }
        for cut in 0..=file.len() {
            let buf = &file[..cut];
            assert_eq!(demux_bytes(buf), reference_demux(buf), "cut at {cut}");
        }
    }

    #[test]
    fn a_cut_short_final_page_is_dropped_so_the_packets_are_a_prefix() {
        // #118: a page cut inside its body used to be emitted clamped, and the
        // packet it cut decoded to audio that is not in the file.
        let mut seq = 0;
        let mut file = paged(0x02, 3, &mut seq, &head_opus(), 255);
        file.extend(paged(0, 3, &mut seq, &opus_tags(&Dictionary::new()), 255));
        let mut whole = Vec::new();
        for i in 0..8usize {
            let p: Vec<u8> = (0..(300 + i * 97)).map(|k| (k * 3 + i) as u8).collect();
            file.extend(paged(0, 3, &mut seq, &p, 255));
            whole.push(p);
        }
        let (_, _, all) = demux_bytes(&file).unwrap();
        assert_eq!(all, whole);
        for cut in 1..400 {
            let (_, _, got) = demux_bytes(&file[..file.len() - cut]).unwrap();
            assert!(
                got.len() < whole.len(),
                "cut {cut}: the cut packet is dropped"
            );
            assert_eq!(got[..], whole[..got.len()], "cut {cut}: an exact prefix");
        }
    }

    #[test]
    fn interleaved_streams_are_reassembled_per_serial() {
        // Two logical streams whose pages interleave mid-packet. The old
        // parser spliced them together; the exposed stream must be intact.
        let a1: Vec<u8> = (0..700u32).map(|i| i as u8).collect();
        let a2: Vec<u8> = vec![0xA2; 40];
        let b1: Vec<u8> = (0..600u32).map(|i| (i * 7) as u8).collect();
        let mut file = raw_page(0x02, 1, 0, &[19], &head_opus());
        let mut vorbis_ident = vec![1u8];
        vorbis_ident.extend_from_slice(b"vorbis");
        vorbis_ident.resize(30, 1);
        file.extend(raw_page(0x02, 2, 0, &[30], &vorbis_ident));
        file.extend(raw_page(0, 1, 1, &[10], b"OpusTags.."));
        file.extend(raw_page(0, 1, 2, &[255, 255], &a1[..510]));
        file.extend(raw_page(0, 2, 1, &[255, 255], &b1[..510]));
        file.extend(raw_page(
            0x01,
            1,
            3,
            &[190, 40],
            &[&a1[510..], &a2[..]].concat(),
        ));
        file.extend(raw_page(0x05, 2, 2, &[90], &b1[510..]));
        let (codec, extradata, packets) = demux_bytes(&file).unwrap();
        assert_eq!(codec, CodecId::Opus);
        assert_eq!(extradata, head_opus());
        assert_eq!(packets, vec![a1, a2]);
    }

    #[test]
    fn unmapped_first_stream_falls_through_to_a_mapped_one() {
        // A Theora-like BOS first, then an Opus BOS: Opus is exposed.
        let mut file = raw_page(0x02, 9, 0, &[7], b"\x80theora");
        file.extend(raw_page(0x02, 4, 0, &[19], &head_opus()));
        file.extend(raw_page(0, 9, 1, &[3], b"xyz"));
        file.extend(raw_page(0, 4, 1, &[10, 5], b"OpusTags..hello"));
        let (codec, _, packets) = demux_bytes(&file).unwrap();
        assert_eq!(codec, CodecId::Opus);
        assert_eq!(packets, vec![b"hello".to_vec()]);
        // Only unmapped streams: unsupported, decided without reading on.
        let mut file = raw_page(0x02, 9, 0, &[7], b"\x80theora");
        file.extend(raw_page(0, 9, 1, &[3], b"xyz"));
        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        assert!(matches!(dem.read_header(), Err(Error::Unsupported(_))));
    }

    #[test]
    fn chained_links_of_the_same_codec_are_followed() {
        let mut file = raw_page(0x02, 1, 0, &[19], &head_opus());
        file.extend(raw_page(0, 1, 1, &[10], b"OpusTags.."));
        file.extend(raw_page(0x04, 1, 2, &[3], b"one"));
        file.extend(raw_page(0x02, 2, 0, &[19], &head_opus()));
        file.extend(raw_page(0, 2, 1, &[10, 3], b"OpusTags..two"));
        file.extend(raw_page(0x04, 2, 2, &[5], b"three"));
        let (_, _, packets) = demux_bytes(&file).unwrap();
        assert_eq!(
            packets,
            vec![b"one".to_vec(), b"two".to_vec(), b"three".to_vec()]
        );
    }

    /// An Ogg FLAC mapping packet: 44.1 kHz stereo 16-bit STREAMINFO, with
    /// `headers` declared metadata packets.
    fn flac_mapping(headers: u16) -> Vec<u8> {
        let mut p = vec![0x7F];
        p.extend_from_slice(b"FLAC");
        p.extend_from_slice(&[1, 0]);
        p.extend_from_slice(&headers.to_be_bytes());
        p.extend_from_slice(b"fLaC");
        p.extend_from_slice(&[0x00, 0, 0, 34]); // STREAMINFO block header
        let mut si = vec![0x10, 0x00, 0x10, 0x00, 0, 0, 0, 0, 0, 0];
        // 44100 Hz (20 bits), 2 channels (3 bits: 1), 16 bits (5 bits: 15).
        let rate = 44_100u32;
        si.push((rate >> 12) as u8);
        si.push((rate >> 4) as u8);
        si.push(((rate & 0xF) << 4) as u8 | (1 << 1));
        si.push(15 << 4);
        si.extend_from_slice(&[0; 20]);
        p.extend_from_slice(&si);
        assert_eq!(p.len(), 51);
        p
    }

    #[test]
    fn flac_in_ogg_exposes_streaminfo_and_frames() {
        let frames = [vec![0xFF, 0xF8, 1, 2, 3], vec![0xFF, 0xF9, 4, 5]];
        let comment = vec![0x84, 0, 0, 2, 0xAA, 0xBB]; // VORBIS_COMMENT, last block
        for declared in [1u16, 0] {
            // Mapping page, then the comment and both frames on one page.
            let mut file = raw_page(0x02, 7, 0, &[51], &flac_mapping(declared));
            let body: Vec<u8> = [comment.clone(), frames[0].clone(), frames[1].clone()].concat();
            file.extend(raw_page(0x04, 7, 1, &[6, 5, 4], &body));
            let mut dem = OggDemuxer::new(Box::new(Cursor::new(file.clone())));
            let s = dem.read_header().unwrap().remove(0);
            assert_eq!(
                (s.codec_id, s.channels, s.sample_rate),
                (CodecId::Flac, 2, 44_100)
            );
            assert_eq!(&s.extradata[..4], b"fLaC");
            assert_eq!(s.extradata.len(), 42);
            let (_, _, packets) = demux_bytes(&file).unwrap();
            assert_eq!(
                packets, frames,
                "declared {declared}: metadata dropped, frames kept"
            );
        }
    }

    #[test]
    fn granule_and_eos_ride_on_the_packet_completing_the_page() {
        let with_granule = |mut page: Vec<u8>, granule: i64| {
            page[6..14].copy_from_slice(&granule.to_le_bytes());
            page[22..26].copy_from_slice(&[0; 4]);
            let crc = ogg_crc32(&page);
            page[22..26].copy_from_slice(&crc.to_le_bytes());
            page
        };
        let c: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        let mut file = raw_page(0x02, 5, 0, &[19], &head_opus());
        file.extend(raw_page(0, 5, 1, &[10], b"OpusTags.."));
        file.extend(with_granule(raw_page(0, 5, 2, &[1, 2], b"abb"), 1920));
        // `c` starts on a page where nothing completes (granule -1)...
        file.extend(with_granule(raw_page(0, 5, 3, &[255], &c[..255]), -1));
        // ...and ends on the EOS page, ahead of `d`.
        let body = [&c[255..], b"ddd"].concat();
        file.extend(with_granule(raw_page(0x05, 5, 4, &[45, 3], &body), 5000));

        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        dem.read_header().unwrap();
        let mut got = Vec::new();
        while let Ok(p) = dem.read_packet() {
            assert_eq!(p.time_base, Rational::new(1, 48_000));
            got.push((p.data, p.end_position, p.flags.end_of_stream));
        }
        assert_eq!(
            got,
            vec![
                (b"a".to_vec(), None, false),
                (b"bb".to_vec(), Some(1920), false),
                (c, None, false),
                (b"ddd".to_vec(), Some(5000), true),
            ]
        );
    }

    /// OpusHead's rate field is the encoder's input rate; Ogg Opus is 48 kHz.
    #[test]
    fn opus_stream_is_48k_whatever_the_input_rate() {
        let mut file = raw_page(0x02, 1, 0, &[19], &opus_head(2, 44_100));
        file.extend(raw_page(0, 1, 1, &[10, 3], b"OpusTags..abc"));
        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        let streams = dem.read_header().unwrap();
        assert_eq!(streams[0].sample_rate, 48_000);
        assert_eq!(streams[0].time_base, Rational::new(1, 48_000));
        assert_eq!(streams[0].extradata, opus_head(2, 44_100));
    }

    #[test]
    fn garbage_never_panics_and_terminates() {
        assert!(demux_bytes(b"").is_err());
        assert!(demux_bytes(b"Og").is_err());
        assert!(demux_bytes(b"OggS").is_err());
        assert!(demux_bytes(b"RIFF....WAVEfmt ").is_err());
        // Pages that declare far more body than exists.
        let mut big = raw_page(0x02, 1, 0, &[255; 255], &[]);
        big.truncate(27 + 255 + 10);
        assert!(demux_bytes(&big).is_err());
        // Mutated real files: any result is fine, panics and hangs are not.
        let base = muxed_opus(60, 600);
        let mut x = 0x1234_5678u32;
        for _ in 0..400 {
            let mut buf = base.clone();
            for _ in 0..8 {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let at = x as usize % buf.len();
                buf[at] = (x >> 24) as u8;
            }
            // Most mutations now fail a CRC; one in the OpusTags page is a
            // clean mid-stream error.
            let _ = demux_lenient(&buf);
        }
    }

    #[test]
    fn ogg_crc_matches_known_vector() {
        assert_eq!(ogg_crc32(&[]), 0);
        // FFmpeg's oggdec.c seeds its page CRC with `0x4fa9b05f` for "OggS":
        // the same value, in av_crc's byte-swapped form.
        assert_eq!(ogg_crc32(b"OggS"), 0x4fa9_b05fu32.swap_bytes());
    }

    /// The bit-at-a-time CRC the table-driven one replaced, as its oracle.
    fn bitwise_crc(data: &[u8]) -> u32 {
        let mut crc: u32 = 0;
        for &byte in data {
            crc ^= (byte as u32) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04c1_1db7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    #[test]
    fn sliced_crc_matches_bitwise() {
        let mut x = 0x9e37_79b9u32;
        let data: Vec<u8> = (0..70_000)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect();
        for len in (0..64).chain([255, 4097, MAX_PAGE, 70_000]) {
            let want = bitwise_crc(&data[..len]);
            assert_eq!(ogg_crc32(&data[..len]), want, "len {len}");
            // Fed in two pieces (the page reader's way), from any split.
            let cut = (len / 3 + len % 7).min(len);
            let two = crc_update(crc_update(0, &data[..cut]), &data[cut..len]);
            assert_eq!(two, want, "len {len} cut {cut}");
        }
    }

    /// Flip one bit of a page's last body byte (a payload byte).
    fn damaged(mut page: Vec<u8>) -> Vec<u8> {
        let n = page.len();
        page[n - 1] ^= 0x01;
        page
    }

    fn opus_headers(serial: u32) -> Vec<u8> {
        let mut file = raw_page(0x02, serial, 0, &[19], &head_opus());
        file.extend(raw_page(0, serial, 1, &[10], b"OpusTags.."));
        file
    }

    #[test]
    fn a_page_failing_its_crc_is_dropped() {
        let build = |bad: bool| {
            let mut file = opus_headers(7);
            file.extend(raw_page(0, 7, 2, &[1, 2], b"abb"));
            let page = raw_page(0, 7, 3, &[3, 4], b"cccdddd");
            file.extend(if bad { damaged(page) } else { page });
            file.extend(raw_page(0x04, 7, 4, &[1], b"e"));
            file
        };
        let (_, _, packets) = demux_bytes(&build(false)).unwrap();
        assert_eq!(packets.len(), 5);
        let (_, _, packets) = demux_bytes(&build(true)).unwrap();
        assert_eq!(packets, vec![b"a".to_vec(), b"bb".to_vec(), b"e".to_vec()]);
    }

    /// `x` runs from page 2 into the bad page 3, `y` from it into page 4:
    /// both are dropped, not spliced from the pieces either side.
    #[test]
    fn packets_spanning_a_dropped_page_are_dropped() {
        let x: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        let y: Vec<u8> = (0..400u32).map(|i| (i * 3) as u8).collect();
        let build = |bad: bool| {
            let mut file = opus_headers(7);
            file.extend(raw_page(0, 7, 2, &[1, 255], &[b"a", &x[..255]].concat()));
            let body = [&x[255..], b"m", &y[..255]].concat();
            let page = raw_page(0x01, 7, 3, &[45, 1, 255], &body);
            file.extend(if bad { damaged(page) } else { page });
            let body = [&y[255..], b"zz"].concat();
            file.extend(raw_page(0x01, 7, 4, &[145, 2], &body));
            file.extend(raw_page(0x04, 7, 5, &[1], b"e"));
            file
        };
        let (a, m, zz, e) = (b"a".to_vec(), b"m".to_vec(), b"zz".to_vec(), b"e".to_vec());
        let (_, _, packets) = demux_bytes(&build(false)).unwrap();
        assert_eq!(
            packets,
            vec![a.clone(), x.clone(), m, y.clone(), zz.clone(), e.clone()]
        );
        let (_, _, packets) = demux_bytes(&build(true)).unwrap();
        assert_eq!(packets, vec![a, zz, e]);
    }

    /// Another logical stream's bad page between two of ours: our page
    /// sequence has no gap, so the packet spanning them is kept.
    #[test]
    fn another_streams_bad_page_leaves_ours_intact() {
        let x: Vec<u8> = (0..300u32).map(|i| (i * 5) as u8).collect();
        let mut file = raw_page(0x02, 9, 0, &[7], b"\x80theora");
        file.extend(opus_headers(4));
        file.extend(raw_page(0, 4, 2, &[255], &x[..255]));
        file.extend(damaged(raw_page(0, 9, 1, &[3], b"xyz")));
        file.extend(raw_page(0x05, 4, 3, &[45, 1], &[&x[255..], b"b"].concat()));
        let (_, _, packets) = demux_bytes(&file).unwrap();
        assert_eq!(packets, vec![x, b"b".to_vec()]);
    }

    #[test]
    fn a_bad_crc_among_the_headers_is_an_error() {
        let build = |bad_seq: usize| {
            let pages = [
                raw_page(0x02, 7, 0, &[19], &head_opus()),
                raw_page(0, 7, 1, &[10], b"OpusTags.."),
                raw_page(0x04, 7, 2, &[1], b"a"),
            ];
            let mut file = Vec::new();
            for (seq, page) in pages.into_iter().enumerate() {
                file.extend(if seq == bad_seq { damaged(page) } else { page });
            }
            file
        };
        // OpusHead: read_header fails.
        let mut dem = OggDemuxer::new(Box::new(Cursor::new(build(0))));
        assert!(matches!(dem.read_header(), Err(Error::InvalidData(_))));
        // OpusTags: the same, not a stream whose first audio packet is taken
        // for the tags.
        let mut dem = OggDemuxer::new(Box::new(Cursor::new(build(1))));
        assert!(matches!(dem.read_header(), Err(Error::InvalidData(_))));
        // Vorbis reads all three setup headers in read_header.
        let mut ident = vec![1u8];
        ident.extend_from_slice(b"vorbis");
        ident.resize(30, 1);
        let mut file = raw_page(0x02, 3, 0, &[30], &ident);
        file.extend(damaged(raw_page(0, 3, 1, &[9, 5], b"\x03vorbis..\x05vorb")));
        file.extend(raw_page(0x04, 3, 2, &[1], b"a"));
        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        assert!(matches!(dem.read_header(), Err(Error::InvalidData(_))));
    }

    /// A corrupt segment count makes the bad "page" swallow the next one;
    /// the resync finds that page's capture pattern inside the bytes read.
    #[test]
    fn resyncs_inside_a_page_with_a_corrupt_lacing_table() {
        let mut file = opus_headers(7);
        file.extend(raw_page(0, 7, 2, &[1], b"a"));
        let mut bad = raw_page(0, 7, 3, &[2], b"bb");
        bad[26] = 3; // lacing values 2, 98, 98: a 198-byte body
        file.extend(bad);
        let mut want = vec![b"a".to_vec()];
        for seq in 4..12u32 {
            let p = vec![b'c' + seq as u8; 3];
            let flags = if seq == 11 { 0x04 } else { 0 };
            file.extend(raw_page(flags, 7, seq, &[3], &p));
            want.push(p);
        }
        let (_, _, packets) = demux_bytes(&file).unwrap();
        assert_eq!(packets, want);
    }

    /// Input packed with capture patterns, every one a page that fails its
    /// CRC and is re-scanned from 4 bytes on: the reader must give up within
    /// its waste budget instead of doing a page of CRC work per 4 bytes.
    #[test]
    fn hostile_capture_patterns_cost_bounded_work() {
        let mut file = opus_headers(7);
        file.extend(raw_page(0, 7, 2, &[1], b"a"));
        file.extend(b"OggS".repeat(1 << 18)); // 1 MiB
        let mut pages = PageReader::new(Box::new(Cursor::new(file.clone())));
        let mut good = 0;
        while pages.next_page(good == 0).unwrap().is_some() {
            good += 1;
        }
        assert_eq!(good, 3);
        let fresh = pages.src.fresh;
        assert!(fresh <= file.len() as u64);
        assert!(
            pages.wasted <= WASTE_ALLOWANCE + WASTE_PER_BYTE * fresh + MAX_PAGE as u64,
            "wasted {} for {fresh} bytes read",
            pages.wasted
        );
        // Through the demuxer: the packet before the garbage, then the end.
        assert_eq!(demux_lenient(&file), vec![b"a".to_vec()]);
        // No capture pattern within a page's length: the scan stops there.
        let mut file = opus_headers(7);
        file.extend(damaged(raw_page(0, 7, 2, &[1], b"a")));
        file.extend(vec![0u8; MAX_PAGE + 10]);
        file.extend(raw_page(0x04, 7, 3, &[1], b"b"));
        assert_eq!(demux_lenient(&file), Vec::<Vec<u8>>::new());
    }

    #[test]
    fn ogg_mux_then_demux_roundtrips_opus_packets() {
        // Two arbitrary "Opus" payloads (the container doesn't decode them).
        let a = vec![0xDEu8; 40];
        let b = vec![0xADu8; 300]; // >255 → exercises lacing

        let sink = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        {
            let mut mux = OggMuxer::new(Box::new(sink.clone()));
            let mut s = Stream::new(0, CodecId::Opus);
            s.channels = 2;
            s.sample_rate = 48_000;
            mux.write_header(&[s]).unwrap();
            mux.write_packet(&Packet::from_data(0, a.clone())).unwrap();
            mux.write_packet(&Packet::from_data(0, b.clone())).unwrap();
            mux.write_trailer().unwrap();
        }
        let file = sink.0.lock().unwrap().clone();
        assert_eq!(&file[0..4], b"OggS");
        assert_eq!(probe_ogg(&file), 100);

        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        let streams = dem.read_header().unwrap();
        assert_eq!(streams[0].codec_id, CodecId::Opus);
        assert_eq!(streams[0].channels, 2);
        assert_eq!(streams[0].sample_rate, 48_000);
        assert_eq!(dem.read_packet().unwrap().data, a);
        assert_eq!(dem.read_packet().unwrap().data, b);
        assert!(matches!(dem.read_packet(), Err(Error::Eof)));
    }

    /// Small packets share pages, long ones run over several, and every page says where the last
    /// packet that ends on it ends.
    #[test]
    fn pages_are_filled_and_packets_continue() {
        let sizes = (0..400).map(|i| match i % 100 {
            7 => 255 * (i / 10),
            50 => 70_000,
            51 => 255 * 255,
            52 => 0,
            _ => 1 + i % 90,
        });
        let packets: Vec<Vec<u8>> = sizes.map(|n| vec![n as u8; n]).collect();
        let sink = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        let mut mux = OggMuxer::new(Box::new(sink.clone()));
        let mut s = Stream::new(0, CodecId::Opus);
        s.channels = 2;
        s.sample_rate = 48_000;
        mux.write_header(&[s]).unwrap();
        for (p, end) in packets.iter().zip((1..).map(|n| 960 * n)) {
            let mut packet = Packet::from_data(0, p.clone());
            packet.end_position = Some(end);
            mux.write_packet(&packet).unwrap();
        }
        mux.write_trailer().unwrap();
        let file = sink.0.lock().unwrap().clone();
        assert_eq!(demux_bytes(&file).unwrap().2, packets);

        let (mut at, mut seq, mut ended, mut open, mut body_bytes) = (0, 0u32, 0u64, false, 0);
        while at < file.len() {
            assert_eq!(&file[at..at + 4], b"OggS");
            let laces = &file[at + 27..][..usize::from(file[at + 26])];
            let body: usize = laces.iter().map(|&l| usize::from(l)).sum();
            let end = at + 27 + laces.len() + body;
            let flags = file[at + 5];
            assert_eq!(flags & FLAG_CONTINUED != 0, open);
            assert_eq!(flags & FLAG_BOS != 0, at == 0);
            assert_eq!(flags & FLAG_EOS != 0, end == file.len());
            assert_eq!(file[at + 18..at + 22], seq.to_le_bytes());
            let here = laces.iter().filter(|&&l| l < 255).count() as u64;
            ended += here;
            let granule = match (here, seq) {
                (0, _) => u64::MAX,
                (_, 0 | 1) => 0,
                _ => 960 * (ended - 2),
            };
            assert_eq!(file[at + 6..at + 14], granule.to_le_bytes());
            assert!(here <= PAGE_PACKETS as u64);
            open = laces.last() == Some(&255);
            (at, seq, body_bytes) = (end, seq + 1, body_bytes + body);
        }
        assert_eq!(ended, 402);
        assert!(
            file.len() < body_bytes + body_bytes / 100,
            "over 1% of framing"
        );
    }

    #[test]
    fn ogg_mux_then_demux_roundtrips_vorbis() {
        // Real-shaped Vorbis headers (ident/comment/setup) + two audio packets.
        let mut ident = vec![1u8];
        ident.extend_from_slice(b"vorbis");
        ident.extend_from_slice(&0u32.to_le_bytes());
        ident.push(2); // channels @ 11
        ident.extend_from_slice(&44_100u32.to_le_bytes()); // rate @ 12
        ident.resize(30, 0);
        let comment = {
            let mut v = vec![3u8];
            v.extend_from_slice(b"vorbis");
            v.resize(20, 0);
            v
        };
        let setup = {
            let mut v = vec![5u8];
            v.extend_from_slice(b"vorbis");
            v.resize(64, 0);
            v
        };
        let a = vec![0x00u8; 60]; // audio packet (type bit clear)
        let b = vec![0x00u8; 300]; // >255 → exercises lacing

        let sink = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        {
            let mut mux = OggMuxer::new(Box::new(sink.clone()));
            let mut s = Stream::new(0, CodecId::Vorbis);
            s.channels = 2;
            s.sample_rate = 44_100;
            mux.write_header(&[s]).unwrap();
            for p in [&ident, &comment, &setup, &a, &b] {
                let mut packet = Packet::from_data(0, p.clone());
                // A long block next to a short one; the packet before leaves it open.
                packet.duration = if p == &b { 576 } else { 0 };
                mux.write_packet(&packet).unwrap();
            }
            mux.write_trailer().unwrap();
        }
        let file = sink.0.lock().unwrap().clone();
        assert_eq!(&file[0..4], b"OggS");
        let last = file.windows(4).rposition(|w| w == b"OggS").unwrap();
        assert_eq!(file[last + 6..last + 14], (1024u64 + 576).to_le_bytes());

        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        let streams = dem.read_header().unwrap();
        assert_eq!(streams[0].codec_id, CodecId::Vorbis);
        assert_eq!(streams[0].channels, 2);
        assert_eq!(streams[0].sample_rate, 44_100);
        assert!(!streams[0].extradata.is_empty()); // 3 headers packed
        assert_eq!(dem.read_packet().unwrap().data, a);
        assert_eq!(dem.read_packet().unwrap().data, b);
        assert!(matches!(dem.read_packet(), Err(Error::Eof)));
    }

    /// Two streams in a file: their first headers lead, then come the others, and only then audio,
    /// though one stream has its headers late. Pages go out while packets still come in.
    #[test]
    fn streams_share_a_file_and_pages_go_out_early() {
        let sink = SharedBuf(Arc::new(Mutex::new(Vec::new())));
        let mut mux = OggMuxer::new(Box::new(sink.clone()));
        let streams = [CodecId::Opus, CodecId::Vorbis].map(|c| {
            let mut s = Stream::new(0, c);
            (s.channels, s.sample_rate) = (2, 48_000);
            s
        });
        mux.write_header(&streams).unwrap();
        let mut send = |stream: usize, data: &[u8]| {
            mux.write_packet(&Packet::from_data(stream, data.to_vec()))
                .unwrap();
            sink.0.lock().unwrap().len()
        };
        // 20 ms of Opus a packet (CELT, full band).
        let opus = [&[0xF8u8][..], &[7; 99]].concat();
        assert_eq!(send(0, &opus), 0);
        for head in [&b"\x01vorbis1"[..], b"\x03vorbis2"] {
            assert_eq!(send(1, head), 0);
        }
        let headers = send(1, b"\x05vorbis3");
        assert!(headers > 0);
        let sizes: Vec<usize> = (0..200)
            .map(|i| match i % 2 {
                0 => send(0, &opus),
                _ => send(1, &[0; 80]),
            })
            .collect();
        assert!(sizes[90] > headers && sizes[199] > sizes[100] + 4096);
        mux.write_trailer().unwrap();
        assert!(mux.write_packet(&Packet::from_data(2, vec![0])).is_err());

        let file = sink.0.lock().unwrap().clone();
        let mut pages = PageReader::new(Box::new(Cursor::new(file.clone())));
        let mut seen = Vec::new();
        let mut last = [0u64; 2];
        while let Some(page) = pages.next_page(false).unwrap() {
            let stream = page.serial as usize - 1;
            seen.push((stream, page.is_bos(), page.is_eos()));
            last[stream] = page.granule as u64;
        }
        assert_eq!(seen[..2], [(0, true, false), (1, true, false)]);
        assert_eq!(
            seen[2..5].iter().map(|p| p.0).collect::<Vec<_>>(),
            [0, 1, 1]
        );
        assert_eq!(seen.iter().filter(|p| p.1).count(), 2);
        assert_eq!(seen[seen.len() - 2..], [(0, false, true), (1, false, true)]);
        assert_eq!(last[0], 101 * 960);
        // The first is the one that is read back.
        let (codec, _, packets) = demux_bytes(&file).unwrap();
        assert_eq!((codec, packets.len()), (CodecId::Opus, 101));
    }

    #[test]
    fn opus_packets_tell_their_length() {
        let samples = |toc: u8, second: u8| opus_samples(&[toc, second]).unwrap();
        assert_eq!(samples(0xF8, 0), 960); // CELT, 20 ms
        assert_eq!(samples(0x80, 0), 120); // CELT, 2.5 ms
        assert_eq!(samples(0x18 | 1, 0), 2 * 2880); // SILK, twice 60 ms
        assert_eq!(samples(0x68, 0), 960); // hybrid, 20 ms
        assert_eq!(samples(0xE0 | 3, 0x80 | 6), 6 * 120); // CELT, six times 2.5 ms
        assert!(opus_samples(&[]).is_none() && opus_samples(&[3]).is_none());
    }

    /// Setup headers end in their modes, whatever comes before them.
    #[test]
    fn packet_lengths_come_from_the_headers() {
        let mut ident = vec![1u8];
        ident.extend_from_slice(b"vorbis");
        ident.resize(28, 0);
        ident.extend_from_slice(&[0xB8, 1]); // blocks of 256 and 2048
                                             // Some bits, then two modes: short with mapping 0 and long with mapping 1.
        let mut bits = vec![true, false, true, true, false, true, true];
        bits.extend((0..6).map(|i| 1 >> i & 1 == 1));
        for (long, mapping) in [(false, 0u32), (true, 1)] {
            bits.push(long);
            bits.extend([false; 32]);
            bits.extend((0..8).map(|i| mapping >> i & 1 == 1));
        }
        bits.push(true);
        let mut setup = b"\x05vorbis".to_vec();
        setup.extend(bits.chunks(8).map(|c| {
            c.iter()
                .enumerate()
                .fold(0, |b, (i, &on)| b | u8::from(on) << i)
        }));
        let headers = [ident, b"\x03vorbis".to_vec(), setup];
        let mut timing = VorbisTiming::new(&headers).unwrap();
        assert_eq!(timing.long, [false, true]);
        // Long, long, short, short, long; the first only starts the overlap.
        let packets = [[0b010u8], [0b010], [0], [0], [0b010]];
        let samples = packets.map(|p| timing.samples(&p).unwrap());
        assert_eq!(samples, [0, 1024, 576, 128, 576]);
        assert!(timing.samples(&[1]).is_none() && timing.samples(&[]).is_none());
        assert!(VorbisTiming::new(&headers[..2]).is_none());
        // Nothing but zeros has no framing bit.
        let zeros = [headers[0].clone(), vec![], b"\x05vorbis\0\0\0".to_vec()];
        assert!(VorbisTiming::new(&zeros).is_none());
    }

    #[test]
    fn demux_detects_vorbis_and_skips_three_headers() {
        // Synthetic Vorbis identification header: type 1 + "vorbis", then
        // version(4), channels@11, sample_rate@12.
        let mut ident = vec![1u8];
        ident.extend_from_slice(b"vorbis");
        ident.extend_from_slice(&0u32.to_le_bytes()); // vorbis_version
        ident.push(2); // channels
        ident.extend_from_slice(&44_100u32.to_le_bytes()); // sample rate

        let comment = b"fake-comment-header".to_vec();
        let setup = b"fake-setup-header".to_vec();
        let a = vec![0x11u8; 50];
        let b = vec![0x22u8; 70];

        // Hand-build the Ogg stream, a page per packet.
        let mut file = Vec::new();
        let flags = [FLAG_BOS, 0, 0, 0, FLAG_EOS];
        let packets = [&ident, &comment, &setup, &a, &b];
        for (seq, (flags, packet)) in flags.into_iter().zip(packets).enumerate() {
            let laces = [packet.len() as u8];
            file.extend(raw_page(flags, 1, seq as u32, &laces, packet));
        }

        let mut dem = OggDemuxer::new(Box::new(Cursor::new(file)));
        let streams = dem.read_header().unwrap();
        assert_eq!(streams[0].codec_id, CodecId::Vorbis);
        assert_eq!(streams[0].channels, 2);
        assert_eq!(streams[0].sample_rate, 44_100);
        // The Vorbis decoder emits float, like FFmpeg's: advertise that.
        assert_eq!(streams[0].sample_format, Some(SampleFormat::F32));
        // The three setup headers are packed into extradata for the decoder.
        assert!(!streams[0].extradata.is_empty());
        // Only the audio packets are yielded.
        assert_eq!(dem.read_packet().unwrap().data, a);
        assert_eq!(dem.read_packet().unwrap().data, b);
        assert!(matches!(dem.read_packet(), Err(Error::Eof)));
    }
}
