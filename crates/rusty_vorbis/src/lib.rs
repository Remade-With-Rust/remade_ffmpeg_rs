//! Pure-Rust **Vorbis I encoder and decoder**, no C and no FFI.
//!
//! Extracted from (and the engine of) the
//! [`remade_ffmpeg_rs`](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)
//! project. The crate has **zero dependencies**. To our knowledge this is the
//! first pure-Rust, permissively-licensed Vorbis *encoder*; it also ships a
//! fast pure-Rust **decoder** ([`decode::Decoder`]).
//!
//! **Decoder** ([`decode`]): packet level and Ogg-agnostic — build it from the
//! three header packets, then feed audio packets; output is `f32`,
//! interleaved into a caller buffer or planar, in Vorbis channel order, with
//! no per-packet allocation. Full Vorbis I coverage (floor 0/1, residue
//! 0/1/2, lookup types 1/2, submaps, coupling, block switching, up to 255
//! channels). Gated against FFmpeg 8.1 and lewton 0.10.2 (max |diff| vs
//! FFmpeg <= 3e-8 on the libvorbis corpus) and measured ~1.4-1.6x faster than
//! symphonia 0.5.5 and ~2.4-3.1x faster than lewton, single-threaded.
//!
//! **Encoder**: 1 to 8 channels, built brick by brick like the FLAC / MP3 / AAC encoders,
//! validated against the lewton decoder oracle + ffmpeg: window → forward MDCT
//! ([`mdct`]) → a Bark-scale masking-threshold floor ([`psy`] + [`floor`]) →
//! forward channel coupling + point stereo → rate-distortion residue VQ
//! ([`frame`]), emitting an embedded libvorbis setup header ([`setup`]).
//! Quality is driven by the Vorbis-style `-q` knob (see
//! [`quality01_from_vorbis_q`]).
//!
//! - This module: the LSB-first bit writer, the three header writers, the
//!   streaming [`VorbisEncoder`] (buffers input, emits headers, then encodes
//!   all blocks **in parallel across cores** at [`VorbisEncoder::finish`]).
//! - [`setup`]: parses the embedded reference setup into encode-side codebook
//!   tables (Huffman codewords + VQ dictionaries) and the
//!   floor/residue/mapping/mode configs.
//!
//! The `simd` feature (default) enables the runtime-detected AVX2 residue-VQ
//! distance kernel on x86_64 (encoder) and the AVX / NEON FFT twins
//! (decoder IMDCT) — each bit-exact vs its scalar path;
//! `--no-default-features` gives a 100%-safe scalar build. The `profile`
//! feature adds the decoder's stage profiler ([`decode::prof`]).

#![allow(dead_code)]

mod curve;
pub mod decode;
mod error;
pub mod floor;
pub mod frame;
mod kernels;
pub mod mdct;
mod plan;
mod profile;
pub mod psy;
pub mod setup;
mod simd;

use std::collections::VecDeque;

pub use error::{Error, Result};
pub use profile::BlockSizes;

use profile::Layout;

/// log2 of the two blocksizes used from 20 kHz up (256 = 2^8, 2048 = 2^11); see [`BlockSizes`].
pub const BS0_LOG2: u8 = 8;
pub const BS1_LOG2: u8 = 11;
pub const BITRATE_NOMINAL: i32 = 128_000;

// ---------------------------------------------------------------------------
// LSB-first bit writer. Vorbis packs bits least-significant-first within each
// byte — the opposite of AAC/MP3's MSB-first framing.
// ---------------------------------------------------------------------------

pub struct BitWriter {
    bytes: Vec<u8>,
    /// The bits not in `bytes` yet, the next one to go at bit 0.
    cur: u64,
    /// How many bits `cur` holds; under 32 between writes.
    bit: u32,
}

impl BitWriter {
    pub fn new() -> BitWriter {
        BitWriter {
            bytes: Vec::new(),
            cur: 0,
            bit: 0,
        }
    }

    /// Write the low `n` (at most 32) bits of `val`, least-significant bit first.
    #[inline]
    pub fn write(&mut self, val: u32, n: u32) {
        debug_assert!(n <= 32);
        self.cur |= (u64::from(val) & ((1u64 << n) - 1)) << self.bit;
        self.bit += n;
        if self.bit >= 32 {
            self.bytes
                .extend_from_slice(&(self.cur as u32).to_le_bytes());
            self.cur >>= 32;
            self.bit -= 32;
        }
    }

    /// Write bits `from..to` of `bytes`, counted from the lowest of the first byte.
    pub(crate) fn copy(&mut self, bytes: &[u8], from: usize, to: usize) {
        let mut at = from;
        while at < to {
            let mut word = [0; 8];
            let rest = &bytes[at / 8..];
            let there = rest.len().min(8);
            word[..there].copy_from_slice(&rest[..there]);
            let bits = (to - at).min(32);
            let value = (u64::from_le_bytes(word) >> (at % 8)) & ((1 << bits) - 1);
            self.write(value as u32, bits as u32);
            at += bits;
        }
    }

    pub fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.bit as usize
    }

    /// Flush the partial byte (zero-padded) and return the packet bytes.
    pub fn into_bytes(mut self) -> Vec<u8> {
        let left = self.bit.div_ceil(8) as usize;
        self.bytes
            .extend_from_slice(&self.cur.to_le_bytes()[..left]);
        self.bytes
    }
}

impl Default for BitWriter {
    fn default() -> Self {
        BitWriter::new()
    }
}

// ---------------------------------------------------------------------------
// The three Vorbis headers (ident, comment, setup). ident + comment are
// byte-aligned little-endian records; setup is embedded verbatim.
// ---------------------------------------------------------------------------

/// Identification header (ISO Vorbis I §4.2.2): version, channels, rate, bitrate
/// hints, blocksizes, framing bit. `bs0/bs1` are the log2 blocksizes.
pub fn write_ident_header(channels: u8, rate: u32, bs0: u8, bs1: u8, bitrate_nom: i32) -> Vec<u8> {
    let mut h = Vec::with_capacity(30);
    h.push(0x01);
    h.extend_from_slice(b"vorbis");
    h.extend_from_slice(&0u32.to_le_bytes()); // vorbis_version
    h.push(channels);
    h.extend_from_slice(&rate.to_le_bytes());
    h.extend_from_slice(&0i32.to_le_bytes()); // bitrate_maximum (unset)
    h.extend_from_slice(&bitrate_nom.to_le_bytes()); // bitrate_nominal
    h.extend_from_slice(&0i32.to_le_bytes()); // bitrate_minimum (unset)
    h.push(bs0 | (bs1 << 4)); // blocksize_0 | blocksize_1
    h.push(0x01); // framing flag
    h
}

/// Comment header (§4.2.3): vendor string + user comment list + framing bit.
pub fn write_comment_header(vendor: &str, comments: &[(&str, &str)]) -> Vec<u8> {
    let mut h = Vec::new();
    h.push(0x03);
    h.extend_from_slice(b"vorbis");
    h.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    h.extend_from_slice(vendor.as_bytes());
    h.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for (k, v) in comments {
        let c = format!("{k}={v}");
        h.extend_from_slice(&(c.len() as u32).to_le_bytes());
        h.extend_from_slice(c.as_bytes());
    }
    h.push(0x01); // framing flag
    h
}

/// The three header packets (ident, comment, setup) for a stream. The Ogg muxer
/// takes these as the stream's `extradata` (length-prefixed) or as the first three
/// packets.
fn header_packets(channels: u8, rate: u32, nominal: i32) -> Vec<Vec<u8>> {
    let sizes = BlockSizes::for_rate(rate);
    let [short, long] = [sizes.short, sizes.long].map(|n| n.ilog2() as u8);
    vec![
        write_ident_header(channels, rate, short, long, nominal),
        write_comment_header("remade_ffmpeg_rs (rff-codec-vorbis)", &[]),
        // The embedded setups parse, so there is one.
        Layout::new(channels, rate).map_or_else(|_| Vec::new(), |l| l.header),
    ]
}

// ---------------------------------------------------------------------------
// The streaming encoder. Buffers input like the AAC encoder; all blocks are
// encoded in parallel at finish (window → MDCT → floor → residue → packet).
// ---------------------------------------------------------------------------

/// One encoded Vorbis packet with its timing.
///
/// The first three packets pulled from [`VorbisEncoder::next_packet`] are the
/// identification / comment / setup **header packets** (`pts` 0, `duration` 0);
/// the Ogg muxer pages them ahead of the audio (the natural Ogg logical-stream
/// order). Audio packets carry `pts` = the granule position, which is how many
/// samples of the input (per channel) are complete once this packet is decoded,
/// and `duration` = how many of them this packet adds. The first one adds none.
/// The last one's `pts` is the length of the input.
#[derive(Debug, Clone)]
pub struct EncodedPacket {
    pub data: Vec<u8>,
    /// Granule position after this packet (0 for header packets).
    pub pts: i64,
    /// Samples per channel this packet contributes (0 for header packets).
    pub duration: i64,
    /// Samples per channel it decodes to beyond those, which are to be dropped: the
    /// last block runs past the end of the input. Decoders of Ogg files do so by the
    /// granule position; other containers need to be told.
    pub padding: u32,
}

/// Encoder configuration. `Default` is `-q 3`, the default of `oggenc` and FFmpeg.
#[derive(Debug, Clone, Copy)]
pub struct VorbisEncoderConfig {
    /// The average bitrate to aim for, in bits per second of audio packets. The encoder then
    /// finds the quality that gives it, and `quality` is not used.
    pub bitrate_bps: Option<u32>,
    /// How fine the coding noise is kept, on the encoder's own scale: 0.59 is `-q -1` and 1.36 is
    /// `-q 10`. Take it from a Vorbis-style `-q` with [`quality01_from_vorbis_q`].
    pub quality: f32,
}

impl Default for VorbisEncoderConfig {
    fn default() -> Self {
        VorbisEncoderConfig {
            bitrate_bps: None,
            quality: quality01_from_vorbis_q(3.0),
        }
    }
}

/// A sample beyond this (120 dB over full scale), or not a number, is taken as silence.
const LOUDEST: f32 = 1e6;

/// Map a Vorbis-style `-q` (−1 to 10, fractions included) to [`VorbisEncoderConfig::quality`].
///
/// A value sounds about as good as the same one does with libvorbis, and takes about the same
/// bitrate. Values outside the range count as its ends.
pub fn quality01_from_vorbis_q(q: f64) -> f32 {
    let q = q.clamp(-1.0, 10.0);
    // Set by PEAQ over 14 clips against libvorbis at `-q 0` to `-q 6`.
    let step = if q <= 6.0 {
        6.0 + q / 2.0
    } else {
        9.0 + (q - 6.0) * 1.25
    };
    ((step + 1.0) / 11.0) as f32
}

pub struct VorbisEncoder {
    sample_rate: u32,
    channels: usize,
    /// See [`VorbisEncoderConfig::bitrate_bps`].
    bitrate: Option<u32>,
    /// See [`VorbisEncoderConfig::quality`].
    quality: f32,
    /// The input, after `lead` samples of silence.
    chans: Vec<Vec<f32>>,
    lead: usize,
    layout: Option<Layout>,
    initialized: bool,
    queue: VecDeque<EncodedPacket>,
    flushed: bool,
    drained: bool,
}

impl VorbisEncoder {
    pub fn new(config: VorbisEncoderConfig) -> Self {
        VorbisEncoder {
            sample_rate: 0,
            channels: 0,
            bitrate: config.bitrate_bps,
            quality: config.quality,
            chans: Vec::new(),
            lead: 0,
            layout: None,
            initialized: false,
            queue: VecDeque::new(),
            flushed: false,
            drained: false,
        }
    }

    /// Set the [`VorbisEncoderConfig::quality`] (takes effect for packets not yet
    /// produced — production happens at [`VorbisEncoder::finish`]).
    pub fn set_quality(&mut self, quality: f32) {
        self.quality = quality;
        self.bitrate = None;
    }

    /// Aim for an average bitrate instead of a quality: [`VorbisEncoderConfig::bitrate_bps`].
    /// It goes into the headers too, so set it before the first push.
    pub fn set_bitrate_bps(&mut self, bps: u32) {
        self.bitrate = Some(bps);
    }

    /// The three Vorbis setup headers for the stream. They depend on the channels and the sample
    /// rate, so ask after the first push.
    pub fn headers(&self) -> Vec<Vec<u8>> {
        let nominal = self
            .bitrate
            .map_or(BITRATE_NOMINAL, |bps| bps.min(i32::MAX as u32) as i32);
        header_packets(self.channels.max(1) as u8, self.sample_rate, nominal)
    }

    /// The three setup headers packed as length-prefixed `extradata` (`u32 LE len + bytes`
    /// each) — the format the Ogg muxer and the Vorbis decoder both use.
    pub fn extradata(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for h in self.headers() {
            out.extend_from_slice(&(h.len() as u32).to_le_bytes());
            out.extend_from_slice(&h);
        }
        out
    }

    /// Feed interleaved `f32` PCM in [-1, 1]. The first push fixes the stream's
    /// channel count + sample rate and queues the three header packets — the
    /// first packets out of [`VorbisEncoder::next_packet`].
    ///
    /// A sample that is not finite is taken as silence.
    ///
    /// Input is buffered only; all blocks are encoded in parallel at
    /// [`VorbisEncoder::finish`] (each is an independent pure function of its
    /// window, so there's no benefit to encoding incrementally).
    pub fn push_pcm_f32(
        &mut self,
        interleaved: &[f32],
        channels: u16,
        sample_rate: u32,
    ) -> Result<()> {
        self.init_stream(channels, sample_rate)?;
        if let [left, right] = &mut self.chans[..] {
            let (from, frames) = (left.len(), interleaved.len() / 2);
            left.resize(from + frames, 0.0);
            right.resize(from + frames, 0.0);
            kernels::deinterleave(interleaved, &mut left[from..], &mut right[from..]);
        } else {
            self.append(interleaved, |x| x);
        }
        Ok(())
    }

    /// Split whole interleaved frames into the per-channel buffers.
    fn append<T: Copy>(&mut self, interleaved: &[T], to_f32: impl Fn(T) -> f32) {
        for (c, chan) in self.chans.iter_mut().enumerate() {
            let frames = interleaved.chunks_exact(self.channels);
            chan.extend(frames.map(|frame| to_f32(frame[c])));
        }
    }

    /// Feed interleaved `i16` PCM (converted as `sample / 32768.0`, the exact
    /// math the rff adapter always used). See [`VorbisEncoder::push_pcm_f32`].
    pub fn push_pcm_s16(
        &mut self,
        interleaved: &[i16],
        channels: u16,
        sample_rate: u32,
    ) -> Result<()> {
        self.init_stream(channels, sample_rate)?;
        self.append(interleaved, |x| f32::from(x) / 32768.0);
        Ok(())
    }

    /// First-push initialization: fix the stream layout, parse the embedded
    /// setup, and queue the three header packets ahead of any audio.
    fn init_stream(&mut self, channels: u16, sample_rate: u32) -> Result<()> {
        if self.initialized {
            return Ok(());
        }
        if !(1..=8).contains(&channels) {
            return Err(Error::unsupported(format!(
                "vorbis encode: {channels} channels (Vorbis has an order for 1 to 8)"
            )));
        }
        self.sample_rate = sample_rate;
        self.channels = channels.into();
        // Decoders put nothing out for the first half of the first block, so it is over silence, and
        // the input is heard from its first sample.
        self.lead = BlockSizes::for_rate(sample_rate).long / 2;
        self.chans = vec![vec![0.0; self.lead]; self.channels];
        // Parse the embedded setup into encode-side codebook tables now that we
        // know the channel count.
        self.layout = Some(Layout::new(channels as u8, sample_rate)?);
        // Emit the three setup headers as the first packets — the Ogg muxer pages them
        // ahead of the audio (the natural Ogg logical-stream order).
        for h in self.headers() {
            self.queue.push_back(EncodedPacket {
                data: h,
                pts: 0,
                duration: 0,
                padding: 0,
            });
        }
        self.initialized = true;
        Ok(())
    }

    /// Pull the next packet (FFmpeg-style drain semantics): `Err(Again)` until
    /// [`VorbisEncoder::finish`] has been called, then every packet in order,
    /// then `Err(Eof)`.
    pub fn next_packet(&mut self) -> Result<EncodedPacket> {
        if self.flushed && !self.drained {
            self.produce_all()?;
            self.drained = true;
        }
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        if self.flushed {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    /// Signal end of input; the buffered stream is encoded on the next
    /// [`VorbisEncoder::next_packet`] pull.
    pub fn finish(&mut self) {
        self.flushed = true;
    }

    /// Cut the buffered stream into long and short blocks ([`plan`]) and encode them into audio
    /// packets, **in parallel across cores** — each block is a pure function of its window, and
    /// libvorbis is single-threaded per stream, so this is the structural speed win. Called once at
    /// flush. The granule / packet pts advances to the middle of each block: the sample of the
    /// input up to which the decoder can put it out; for the last one it is the end of the input.
    fn produce_all(&mut self) -> Result<()> {
        for x in self.chans.iter_mut().flatten() {
            // False for NaN too.
            let sound = x.abs() <= LOUDEST;
            *x = if sound { *x } else { 0.0 };
        }
        let end = self.chans.first().map_or(0, Vec::len);
        if end <= self.lead {
            return Ok(());
        }
        let sizes = BlockSizes::for_rate(self.sample_rate);
        let blocks = plan::plan(&self.chans, sizes, self.sample_rate);
        let out = match self.bitrate {
            Some(bps) => self.encode_at_bitrate(&blocks, f64::from(bps))?,
            None => self.encode(&blocks, self.quality)?,
        };

        let (mut middle, mut granule) = (0, 0);
        for (data, block) in out.into_iter().zip(&blocks) {
            middle += block.samples;
            let before = std::mem::replace(&mut granule, middle.min(end) - self.lead);
            self.queue.push_back(EncodedPacket {
                data,
                pts: granule as i64,
                duration: (granule - before) as i64,
                padding: middle.saturating_sub(end) as u32,
            });
        }
        Ok(())
    }
}

impl VorbisEncoder {
    /// The packets of `blocks` at a quality, encoded on all cores.
    fn encode(&self, blocks: &[plan::Block], quality: f32) -> Result<Vec<Vec<u8>>> {
        let Some(layout) = self.layout.as_ref() else {
            return Err(Error::invalid("vorbis encode: no stream"));
        };
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(blocks.len());
        let mut out: Vec<Result<Vec<u8>>> = blocks.iter().map(|_| Ok(Vec::new())).collect();
        let (chans, sr) = (&self.chans, self.sample_rate);
        let q = if quality.is_nan() {
            0.0
        } else {
            quality.clamp(0.0, 2.0)
        };
        let chunk = blocks.len().div_ceil(threads).max(1);
        std::thread::scope(|s| {
            for (slots, blocks) in out.chunks_mut(chunk).zip(blocks.chunks(chunk)) {
                s.spawn(move || {
                    for (slot, block) in slots.iter_mut().zip(blocks) {
                        *slot = frame::encode_layout(layout, chans, block, sr, q);
                    }
                });
            }
        });
        out.into_iter().collect()
    }

    /// The packets of `blocks` at the quality that gives them `bps` on average, or the end of the
    /// scale that comes closest. The quality is searched for on some of the blocks, spread over the
    /// stream, and corrected by what all of them come to.
    fn encode_at_bitrate(&self, blocks: &[plan::Block], bps: f64) -> Result<Vec<Vec<u8>>> {
        /// Blocks to search on, if there are as many.
        const SAMPLE: usize = 400;
        /// How far off the size may be, and how many times to encode everything.
        const CLOSE: f64 = 0.015;
        const TRIES: usize = 3;

        let total: usize = blocks.iter().map(|b| b.samples).sum();
        let seconds = total as f64 / f64::from(self.sample_rate.max(1));
        let wanted = (bps * seconds / 8.0).max(1.0);
        let size = |packets: &[Vec<u8>]| packets.iter().map(Vec::len).sum::<usize>() as f64;

        let step = (blocks.len() / SAMPLE).max(1);
        let some: Vec<plan::Block> = blocks.iter().step_by(step).copied().collect();
        // What all of the blocks take for every byte of the sample, as far as is known.
        let mut scale = blocks.len() as f64 / some.len() as f64;
        let mut quality = VorbisEncoderConfig::default().quality;
        let mut best: Option<(f64, Vec<Vec<u8>>)> = None;
        for _ in 0..TRIES {
            let (found, bytes) = self.search(&some, wanted / scale, quality, &size)?;
            quality = found;
            let packets = self.encode(blocks, quality)?;
            let all = size(&packets);
            let off = (all / wanted).ln().abs();
            let better = best.as_ref().is_none_or(|(least, _)| off < *least);
            if better {
                best = Some((off, packets));
            }
            // The sample was everything, or it is close, or a correction has not helped.
            if step == 1 || off < CLOSE || !better {
                break;
            }
            scale = all / bytes.max(1.0);
        }
        Ok(best.map(|(_, packets)| packets).unwrap_or_default())
    }

    /// The quality at which `blocks` come to `wanted` bytes, from `quality` on, and what they do
    /// come to there.
    fn search(
        &self,
        blocks: &[plan::Block],
        wanted: f64,
        mut quality: f32,
        size: &impl Fn(&[Vec<u8>]) -> f64,
    ) -> Result<(f32, f64)> {
        // The logarithm of the size grows about evenly with the quality.
        const GROWTH: f64 = 3.2;
        let (mut low, mut high) = (0.1f32, quality01_from_vorbis_q(10.0));
        let mut growth = GROWTH;
        let mut before: Option<(f32, f64)> = None;
        let mut best = (quality, 0.0, f64::INFINITY);
        for _ in 0..10 {
            let bytes = size(&self.encode(blocks, quality)?).max(1.0);
            let off = (wanted / bytes).ln();
            if off.abs() < best.2 {
                best = (quality, bytes, off.abs());
            }
            if off.abs() < 0.005 || high - low < 1e-3 {
                break;
            }
            if off > 0.0 {
                low = quality;
            } else {
                high = quality;
            }
            if let Some((q, b)) = before.replace((quality, bytes)) {
                let seen = (bytes / b).ln() / f64::from(quality - q);
                if seen.is_finite() && seen > 0.5 {
                    growth = seen.min(20.0);
                }
            }
            let next = quality + (off / growth) as f32;
            // Into the range that is left, but not onto its ends, where the search would stand still.
            let margin = (high - low) * 0.02;
            let next = if (low..=high).contains(&next) {
                next.clamp(low + margin, high - margin)
            } else if off > 0.0 {
                high - margin
            } else {
                low + margin
            };
            quality = next;
        }
        Ok((best.0, best.1))
    }
}

impl Default for VorbisEncoder {
    fn default() -> Self {
        VorbisEncoder::new(VorbisEncoderConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whole-word writes lay down the bits a bit-at-a-time writer does.
    #[test]
    fn bit_writer_matches_one_bit_at_a_time() {
        let mut st = 0x2545_F491u32;
        let (mut w, mut bits) = (BitWriter::new(), Vec::new());
        for i in 0..4000u32 {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let (val, n) = (st.rotate_left(i % 32), (st >> 7) % 33);
            w.write(val, n); // the bits of `val` above `n` must not leak
            bits.extend((0..n).map(|b| (val >> b) & 1));
            assert_eq!(w.bit_len(), bits.len());
        }
        let want: Vec<u8> = bits
            .chunks(8)
            .map(|c| c.iter().enumerate().map(|(i, b)| (*b << i) as u8).sum())
            .collect();
        assert_eq!(w.into_bytes(), want);
    }

    /// The streaming encoder (push_pcm_f32 → next_packet, fed in odd-sized chunks) must
    /// emit the three header packets first (ident/comment/setup, in order), then multiple
    /// audio packets with a hop-advancing granule pts — the packet-ordering contract the
    /// Ogg muxer depends on. (The lewton decode of this exact stream lives in the
    /// rff-codec-vorbis adapter's tests, where the decoder dependency is allowed.)
    #[test]
    fn streaming_encode_emits_headers_then_audio() {
        let mut enc = VorbisEncoder::default();
        let sr = 44_100u32;
        let total = 2048 * 6usize;
        let sample = |ch: usize, i: usize| -> f32 {
            let f = if ch == 0 { 0.02 } else { 0.023 };
            0.4 * (f * i as f32).sin()
        };
        // Feed in 1000-sample chunks to exercise arbitrary frame boundaries.
        let mut i = 0;
        while i < total {
            let chunk = 1000.min(total - i);
            let mut pcm = Vec::with_capacity(chunk * 2);
            for k in 0..chunk {
                for ch in 0..2 {
                    pcm.push(sample(ch, i + k));
                }
            }
            enc.push_pcm_f32(&pcm, 2, sr).unwrap();
            i += chunk;
        }
        let mut packets = Vec::new();
        loop {
            match enc.next_packet() {
                Ok(p) => packets.push(p),
                Err(Error::Again) => break,
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        enc.finish();
        loop {
            match enc.next_packet() {
                Ok(p) => packets.push(p),
                Err(Error::Eof) => break,
                Err(e) => panic!("unexpected error: {e}"),
            }
        }
        assert!(
            packets.len() >= 5,
            "expected multiple audio packets, got {}",
            packets.len()
        );
        // The first three packets are the setup headers, byte-equal to `headers()`.
        let headers = enc.headers();
        for (h, p) in headers.iter().zip(&packets) {
            assert_eq!(&p.data, h, "header packet mismatch");
            assert_eq!(p.pts, 0);
            assert_eq!(p.duration, 0);
        }
        // Audio packets: nothing for the first, then the granule advances one hop (1024) per packet.
        assert_eq!(packets.len(), 3 + total / 1024 + 1);
        for (k, p) in packets[3..].iter().enumerate() {
            assert_eq!(p.pts, 1024 * k as i64);
            assert_eq!(p.duration, if k == 0 { 0 } else { 1024 });
            assert_eq!(p.padding, 0);
        }
    }

    /// `-q` rises all the way, has its ends where they belong, and is 3 unless asked otherwise.
    #[test]
    fn q_scale() {
        let scale: Vec<f32> = (-10..=100)
            .map(|q| quality01_from_vorbis_q(f64::from(q) / 10.0))
            .collect();
        assert!(scale.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(quality01_from_vorbis_q(-9.0), scale[0]);
        assert_eq!(quality01_from_vorbis_q(99.0), scale[110]);
        let default = VorbisEncoderConfig::default().quality;
        assert_eq!(default, quality01_from_vorbis_q(3.0));
    }

    /// More `-q` is more bits; samples that are no numbers, or far too loud, end in packets or in an
    /// error, never in a panic.
    #[test]
    fn every_quality_and_any_sample() {
        let encode = |pcm: &[f32], quality: f32| {
            let mut enc = VorbisEncoder::new(VorbisEncoderConfig {
                quality,
                ..VorbisEncoderConfig::default()
            });
            enc.push_pcm_f32(pcm, 2, 44_100).unwrap();
            enc.finish();
            let mut bytes = 0;
            loop {
                match enc.next_packet() {
                    Ok(p) => bytes += p.data.len(),
                    Err(Error::Eof) => return Ok(bytes),
                    Err(e) => return Err(e),
                }
            }
        };
        let mut seed = 5u32;
        let noise: Vec<f32> = (0..24_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as i32 >> 8) as f32 / (1 << 25) as f32
            })
            .collect();
        let sizes: Vec<usize> = (-1..=10)
            .map(|q| encode(&noise, quality01_from_vorbis_q(f64::from(q))).unwrap())
            .collect();
        assert!(sizes.windows(2).all(|w| w[0] < w[1]), "{sizes:?}");
        for odd in [f32::NAN, f32::INFINITY, f32::MAX, -1e20, 1e-40] {
            let mut pcm = noise.clone();
            pcm[9_000..9_100].fill(odd);
            encode(&pcm, 0.8).unwrap();
            encode(&vec![odd; 9_000], 0.8).unwrap();
        }
        for quality in [f32::NAN, f32::NEG_INFINITY, -5.0, 9.0, f32::INFINITY] {
            encode(&noise[..9_000], quality).unwrap();
        }
    }

    /// Whatever the length, the granules end at it, and the blocks decode to all of it and the
    /// padding; the start is as close to the input as the rest.
    #[test]
    fn inputs_come_back_whole() {
        for (channels, rate) in [1u16, 2]
            .into_iter()
            .flat_map(|c| [8000u32, 16_000, 24_000, 44_100, 96_000].map(|r| (c, r)))
        {
            for n in [0usize, 1, 100, 1000, 1023, 1024, 1025, 2048, 5000, 30_000] {
                let tone = |i: usize| 0.4 * (0.05 * (i / usize::from(channels)) as f32 + 1.0).sin();
                let pcm: Vec<f32> = (0..n * usize::from(channels)).map(tone).collect();
                let mut enc = VorbisEncoder::default();
                enc.push_pcm_f32(&pcm, channels, rate).unwrap();
                enc.finish();
                let mut packets = Vec::new();
                while let Ok(p) = enc.next_packet() {
                    packets.push(p);
                }
                let (headers, audio) = packets.split_at(3);
                let [ident, comment, setup] = headers else {
                    unreachable!()
                };
                let mut dec =
                    decode::Decoder::new(&ident.data, &comment.data, &setup.data).unwrap();
                let mut buf = vec![0.0; dec.max_frames_per_packet() * dec.channels()];
                let (mut out, mut granule) = (Vec::new(), 0);
                for p in audio {
                    let frames = dec.decode_interleaved(&p.data, &mut buf).unwrap();
                    out.extend_from_slice(&buf[..frames * dec.channels()]);
                    granule += p.duration;
                    assert_eq!(p.pts, granule);
                }
                assert_eq!(granule, n as i64);
                assert_eq!(audio.first().map_or(0, |p| p.duration), 0);
                let padding = audio.last().map_or(0, |p| p.padding as usize);
                assert_eq!(out.len(), (n + padding) * usize::from(channels));
                // As close at the start as everywhere. Shorter inputs are clicks, coded coarsely.
                for range in [0..1024, 0..n].map(|r| r.start..r.end * usize::from(channels)) {
                    let Some(pcm) = pcm.get(range.clone()).filter(|_| n >= 1024) else {
                        continue;
                    };
                    let power: f32 = pcm.iter().map(|x| x * x).sum();
                    let error = pcm.iter().zip(&out[range]).map(|(a, b)| (a - b) * (a - b));
                    let error: f32 = error.sum();
                    assert!(
                        error < power / 30.0,
                        "{n} of {channels} at {rate}: {error} of {power}"
                    );
                }
            }
        }
        let refused = VorbisEncoder::default().push_pcm_f32(&[0.0; 18], 9, 48_000);
        assert!(matches!(refused, Err(Error::Unsupported(_))));
    }

    /// The average comes out as asked, and what cannot be had ends in the nearest there is.
    #[test]
    fn bitrate_is_met() {
        let mut seed = 5u32;
        let mut level = 0.0f32;
        let pcm: Vec<f32> = (0..2 * 44_100 * 12)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                // Louder and softer noise under a tone.
                level = 0.02 + 0.2 * (i as f32 * 1e-5).sin().abs();
                (seed as i32 >> 8) as f32 / (1 << 23) as f32 * level
                    + 0.2 * (0.03 * (i / 2) as f32).sin()
            })
            .collect();
        let bitrate = |target: u32| {
            let mut enc = VorbisEncoder::default();
            enc.set_bitrate_bps(target);
            enc.push_pcm_f32(&pcm, 2, 44_100).unwrap();
            assert_eq!(enc.headers()[0][20..24], (target as i32).to_le_bytes());
            enc.finish();
            let mut bytes = 0;
            while let Ok(p) = enc.next_packet() {
                bytes += if p.duration > 0 { p.data.len() } else { 0 };
            }
            bytes as f64 * 8.0 / 12.0
        };
        for target in [64_000, 96_000, 160_000, 256_000] {
            let got = bitrate(target);
            let off = got / f64::from(target) - 1.0;
            assert!(off.abs() < 0.03, "{target}: {got}");
        }
        assert!(bitrate(1) > 1.0);
        assert!(bitrate(i32::MAX as u32) > 256_000.0);
        // A quality set later is what counts.
        let mut enc = VorbisEncoder::default();
        enc.set_bitrate_bps(64_000);
        enc.set_quality(0.8);
        assert!(enc.bitrate.is_none());
    }

    /// What `channels` decode to, encoded together.
    fn there_and_back(channels: &[Vec<f32>], rate: u32) -> Vec<Vec<f32>> {
        let n = channels[0].len();
        let pcm: Vec<f32> = (0..n)
            .flat_map(|i| channels.iter().map(move |c| c[i]))
            .collect();
        let mut enc = VorbisEncoder::default();
        enc.push_pcm_f32(&pcm, channels.len() as u16, rate).unwrap();
        enc.finish();
        let mut packets = Vec::new();
        while let Ok(p) = enc.next_packet() {
            packets.push(p.data);
        }
        let mut dec = decode::Decoder::new(&packets[0], &packets[1], &packets[2]).unwrap();
        assert_eq!(dec.channels(), channels.len());
        let mut heard = vec![Vec::new(); channels.len()];
        for p in &packets[3..] {
            let frames = dec.decode(p).unwrap();
            for (c, heard) in heard.iter_mut().enumerate() {
                heard.extend_from_slice(&dec.channel(c)[..frames]);
            }
        }
        heard
    }

    /// Each channel of surround sound comes back in its place as if there were no other, whatever the
    /// kind of block. The last one is silent.
    #[test]
    fn surround_channels_are_coded_one_by_one() {
        let clicks = |i: usize| if i % 7000 == 3500 { 0.5 } else { 0.0 };
        let sound = |c: usize| -> Vec<f32> {
            let tone = |i: usize| 0.2 * (0.03 * (c + 1) as f32 * i as f32).sin();
            (0..20_000).map(|i| tone(i) + clicks(i)).collect()
        };
        for rate in [8000u32, 16_000, 44_100, 48_000] {
            let mut channels: Vec<Vec<f32>> = (0..8).map(sound).collect();
            channels[7].fill(0.0);
            let alone: Vec<_> = channels
                .iter()
                .map(|c| there_and_back(std::slice::from_ref(c), rate).remove(0))
                .collect();
            for count in 3..=8 {
                let heard = there_and_back(&channels[..count], rate);
                for (c, (heard, alone)) in heard.iter().zip(&alone).enumerate() {
                    let n = channels[c].len();
                    assert!(heard[..n] == alone[..n], "{c} of {count} at {rate}");
                }
            }
        }
    }

    /// LSB-first packing: the first bit written is bit 0 of byte 0.
    #[test]
    fn bitwriter_lsb_first() {
        let mut w = BitWriter::new();
        w.write(0b1, 1); // bit 0
        w.write(0b0, 1); // bit 1
        w.write(0b1, 1); // bit 2
        w.write(0b1111, 4); // bits 3..7
        w.write(0b1, 1); // bit 7
        assert_eq!(w.bit_len(), 8);
        // byte = bit0=1, bit2=1, bits3-6=1111, bit7=1 -> 1111_1101 = 0xFD
        assert_eq!(w.into_bytes(), vec![0b1111_1101]);
    }

    /// The generated ident header must carry the exact configured fields at the
    /// spec'd byte offsets (§4.2.2) — the parse-side twin of this assertion
    /// (lewton reading it back) lives in the rff-codec-vorbis adapter tests.
    #[test]
    fn ident_header_layout() {
        let h = write_ident_header(2, 44_100, BS0_LOG2, BS1_LOG2, BITRATE_NOMINAL);
        assert_eq!(h[0], 0x01);
        assert_eq!(&h[1..7], b"vorbis");
        assert_eq!(u32::from_le_bytes([h[7], h[8], h[9], h[10]]), 0); // version
        assert_eq!(h[11], 2); // channels
        assert_eq!(u32::from_le_bytes([h[12], h[13], h[14], h[15]]), 44_100);
        assert_eq!(
            i32::from_le_bytes([h[20], h[21], h[22], h[23]]),
            BITRATE_NOMINAL
        );
        assert_eq!(h[28], BS0_LOG2 | (BS1_LOG2 << 4)); // blocksizes
        assert_eq!(h[29], 0x01); // framing flag
        assert_eq!(h.len(), 30);
    }
}
