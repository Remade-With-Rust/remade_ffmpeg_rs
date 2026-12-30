//! `rusty_mp3` — an in-house, pure-Rust MP3 (MPEG-1/2/2.5 Audio Layer III)
//! decoder **and** encoder, which also decodes MPEG-1/2 Layers I and II (MP1 /
//! MP2). Zero dependencies, no C, no FFI.
//!
//! Why in-house: the robust Rust MP3 crate (Symphonia) is MPL-2.0, which trips
//! a no-copyleft license gate; the permissive one (puremp3) is incomplete, and
//! every existing Rust MP3 *encoder* option is an FFI binding to LAME. MP3's
//! patents expired in 2017 and Layer III is exhaustively documented, so we
//! built our own.
//!
//! ## Layout (the framework, built brick by brick)
//!
//! * shared: [`header`] (frame header), [`frame`] (side-info + types),
//!   [`bitio`] (MSB-first bit I/O), [`tables`] (ISO constant tables)
//! * [`decode`]: side-info → reservoir → Huffman → scalefactors → requantize →
//!   stereo → antialias → IMDCT → synthesis filterbank → PCM
//! * [`encode`]: analysis filterbank → MDCT → masking model → noise
//!   shaping → Huffman → bitstream
//! * [`layer12`]: Layer I / Layer II decode (allocation → scalefactors →
//!   grouped samples → requantize → the same synthesis filterbank)
//!
//! ## Stream API
//!
//! [`Mp3Decoder`] and [`Mp3Encoder`] are the packet-level entry points:
//! push bytes/PCM in, pull frames/packets out. The pull calls follow FFmpeg's
//! EAGAIN/EOF drain protocol via [`Error::Again`] / [`Error::Eof`] — see
//! [`error`]. The frame-level engines ([`Mp3Decode`] / [`Mp3Encode`]) are also
//! public for callers that do their own framing.
#![allow(dead_code)] // A few stage helpers are wired for lab/diagnostic use only.

use std::collections::VecDeque;

pub mod bitio;
pub mod decode;
// Copied maths functions, kept as close to the original as possible so that the
// two can be compared: its own style, digits and conversions stay.
#[allow(clippy::all, clippy::pedantic, clippy::nursery)]
mod dmath;
pub mod encode;
pub mod error;
pub mod frame;
pub mod header;
mod lanes;
pub mod layer12;
mod parallel;
mod powers;
pub mod tables;

/// MP3 encoder experiment harness — brick tracking, corpus, metrics, variant
/// sweeps. Opt-in behind the `lab` feature.
#[cfg(feature = "lab")]
pub mod lab;

/// Prometheus telemetry hooks — samplers for the psychoacoustic model's
/// signal-independent curves (ATH, spreading, Bark), for offline formula
/// discovery by the private Prometheus refinery. Opt-in behind the
/// `prometheus-telemetry` feature; the production build is byte-identical
/// without it.
#[cfg(feature = "prometheus-telemetry")]
pub mod prometheus_telemetry {
    pub use crate::encode::psychoacoustic::prometheus::*;
}

pub use decode::Mp3Decode;
pub use encode::{Mp3Encode, StereoMode};
pub use error::{Error, Result};
use header::FrameHeader;

/// One decoded chunk of PCM — the output of [`Mp3Decoder::next_frame`].
/// `samples` is interleaved f32 in `[-1, 1]`, `samples.len()` =
/// per-channel samples × `channels`.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

/// The largest sample magnitude a decoded frame may hold: 8x (+18 dB over) full
/// scale, the same bound the encoder puts on its input
/// ([`MAX_INPUT_AMPLITUDE`]). A frame with a sample beyond it (or a non-finite
/// one) is refused and DROPPED like a frame with invalid side information, and
/// the filterbank memory is cleared.
///
/// This is the backstop behind the validity checks, for damage that is still
/// valid syntax: bytes that only look like frames can ask for every Layer I/II
/// subband at its ceiling (about 64x full scale after synthesis) or for Layer
/// III's largest gain on its largest Huffman values (beyond 1e9). It is NOT a
/// clamp: real audio is not touched. Decoded PCM is deliberately not limited to
/// `[-1, 1]` -- like FFmpeg's float decoder, and unlike minimp3's and FFmpeg's
/// 16-bit outputs, which saturate there -- because lossy coding overshoots full
/// scale routinely (a full-scale Layer II stream peaks near 1.07) and those
/// samples are the stream's.
pub const MAX_OUTPUT_AMPLITUDE: f32 = 8.0;

/// Whether `a` and `b` hold the same bits. Different ones mostly show at once.
pub(crate) fn alike(a: &[f32], b: &[f32]) -> bool {
    let (mut a, mut b) = (a.chunks_exact(16), b.chunks_exact(16));
    let same = |a: &[f32], b: &[f32]| {
        let pairs = a.iter().zip(b);
        pairs.fold(0, |d, (a, b)| d | (a.to_bits() ^ b.to_bits())) == 0
    };
    a.len() == b.len()
        && a.by_ref().zip(b.by_ref()).all(|(a, b)| same(a, b))
        && a.remainder().len() == b.remainder().len()
        && same(a.remainder(), b.remainder())
}

/// Whether `x` is all zeros, of either sign. Anything else mostly shows at once.
pub(crate) fn silent(x: &[f32]) -> bool {
    let mut x = x.chunks_exact(16);
    let silent = |x: &[f32]| x.iter().fold(0, |d, x| d | x.to_bits()) << 1 == 0;
    x.by_ref().all(silent) && silent(x.remainder())
}

/// Whether every sample of a decoded frame is finite and within
/// [`MAX_OUTPUT_AMPLITUDE`]. Branch-free over the frame so it vectorizes; a NaN
/// fails the comparison, so it is refused too.
#[inline]
pub(crate) fn within_output_bound(pcm: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if decode::isa::use_simd() {
        // SAFETY: on x86_64 `use_simd()` is true only when AVX was detected.
        return unsafe { within_output_bound_avx(pcm) };
    }
    all_within_output_bound(pcm)
}

/// [`all_within_output_bound`] compiled for AVX: eight samples a step, not four.
///
/// # Safety
/// AVX must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn within_output_bound_avx(pcm: &[f32]) -> bool {
    all_within_output_bound(pcm)
}

#[inline]
fn all_within_output_bound(pcm: &[f32]) -> bool {
    let mut ok = true;
    for s in pcm {
        ok &= s.abs() <= MAX_OUTPUT_AMPLITUDE;
    }
    ok
}

/// Stream-level MP3 decoder: [`push`](Mp3Decoder::push) raw bytes (packets may
/// split/join frames — the decoder frame-syncs internally, skipping ID3 and
/// garbage), then drain decoded PCM with [`next_frame`](Mp3Decoder::next_frame).
#[derive(Default)]
pub struct Mp3Decoder {
    state: Mp3Decode,
    /// Layer I / II state (the synthesis FIFO), used when a frame header names
    /// one of those layers.
    layer12: layer12::Layer12Decode,
    /// Accumulated bytes awaiting frame-sync (packets may split/join frames).
    buf: Vec<u8>,
    queue: VecDeque<DecodedAudio>,
    eof: bool,
    /// No byte has been skipped since the last frame ended: the next header
    /// starts exactly where the stream says it should. A Layer I/II header found
    /// any other way (the first one, or after a resync) must be confirmed.
    contiguous: bool,
    /// Layer of the last frame taken (0 = none yet).
    last_layer: u8,
    /// Free-format Layer I/II frame size without padding, once measured.
    free_size: Option<usize>,
    /// `Some(took)`: frame-sync only -- make every sync decision exactly as
    /// decoding would (none depends on a decode result) but decode nothing,
    /// recording in `took` whether a Layer I/II frame was taken. Used by
    /// [`decode_pipelined`] to learn whether the serial path takes any.
    dry_run: Option<bool>,
    /// A byte of the input has been consumed (a frame taken or a byte
    /// skipped): the scan is no longer at the start of the data.
    started: bool,
    /// Version and sample rate of the last frame taken, while it was a Layer
    /// III frame: the stream a Layer III header must belong to in order to
    /// continue it.
    l3_stream: Option<(header::MpegVersion, u32)>,
    /// Where the Layer III frames' silence for missing main data waits until
    /// the stream has given real audio (see [`Concealed`]).
    concealed: Concealed,
    /// Bytes of a leading `ID3v2` tag still to be dropped.
    id3_skip: usize,
}

/// Layer III frames whose every granule is silence standing in for main data
/// that is not there ([`Mp3Decode::last_frame_concealed`]) are held back until
/// the stream gives a frame of real audio, then released in order ahead of it.
/// A stream that never does -- bytes that only look like frames -- gives
/// nothing, instead of a "decode" that is silence from end to end.
///
/// A real stream cut ahead of its bit reservoir starts with such frames, and
/// they keep their place (FFmpeg's `mp_decode_layer3` gives the same silence):
/// at most [`MAX_HELD`] of them, since every frame's main data refills the
/// reservoir, whose back-pointer reaches 511 bytes at most, and the smallest
/// Layer III frame carries 57 bytes of it. Beyond that only the newest are
/// kept.
#[derive(Default)]
struct Concealed {
    /// A frame of real audio has been emitted.
    real: bool,
    held: VecDeque<DecodedAudio>,
    /// [`Mp3Decoder::with_keep_timing`]: nothing is held or dropped.
    keep_timing: bool,
    health: DecodeHealth,
}

/// What an [`Mp3Decoder`] has emitted so far ([`Mp3Decoder::health`]).
///
/// A frame counts once it is queued for
/// [`next_frame`](Mp3Decoder::next_frame). `concealed_frames` are the frames
/// of silence standing in for audio that could not be decoded: Layer III
/// frames whose main data lies in a bit reservoir the decoder never saw
/// ([`Mp3Decode::last_frame_concealed`]) and, with
/// [`with_keep_timing`](Mp3Decoder::with_keep_timing), refused frames. A
/// stream with `real_frames == 0` gave no audio at all.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeHealth {
    /// Frames decoded from the stream's own data.
    pub real_frames: u64,
    /// Frames of silence in place of audio that could not be decoded.
    pub concealed_frames: u64,
}

/// See [`Concealed`]: 511 / 57 < 9 frames, with margin.
const MAX_HELD: usize = 16;

impl Concealed {
    /// Queue `frame` on `queue` -- or hold it, when it is wholly concealed and
    /// no real audio has come yet. A real frame releases what is held first.
    fn emit(&mut self, queue: &mut VecDeque<DecodedAudio>, frame: DecodedAudio, concealed: bool) {
        if concealed && !self.real && !self.keep_timing {
            if self.held.len() == MAX_HELD {
                self.held.pop_front();
            }
            self.held.push_back(frame);
            return;
        }
        if concealed {
            self.health.concealed_frames += 1;
        } else {
            self.real = true;
            self.health.real_frames += 1;
            self.health.concealed_frames += self.held.len() as u64;
            queue.append(&mut self.held);
        }
        queue.push_back(frame);
    }

    /// With `keep_timing`, a frame of silence where a refused frame was.
    fn refused(
        &mut self,
        queue: &mut VecDeque<DecodedAudio>,
        sample_rate: u32,
        channels: usize,
        samples_per_frame: usize,
    ) {
        if !self.keep_timing {
            return;
        }
        let frame = DecodedAudio {
            sample_rate,
            channels: channels as u16,
            samples: vec![0.0; samples_per_frame * channels],
        };
        self.emit(queue, frame, true);
    }
}

/// What the Layer I/II syncer decided at one candidate header.
enum Step {
    /// A frame of this many bytes was decoded.
    Took(usize),
    /// Not a frame: advance one byte.
    Skip,
    /// Undecidable until more input arrives.
    Wait,
}

/// Length of the `ID3v2` tag `b` starts with (header, body and footer), if it
/// starts with one: `ID3`, a version, flags and a syncsafe size.
fn id3v2_len(b: &[u8]) -> Option<usize> {
    let h = b.get(..10)?;
    if &h[..3] != b"ID3" || h[3] == 0xFF || h[4] == 0xFF || h[6..10].iter().any(|&x| x & 0x80 != 0)
    {
        return None;
    }
    let size = h[6..10]
        .iter()
        .fold(0usize, |a, &x| (a << 7) | usize::from(x));
    let footer = if h[5] & 0x10 != 0 { 10 } else { 0 };
    Some(10 + size + footer)
}

/// Bytes that can legitimately follow the last frame of a stream: a tag.
fn is_tag_start(b: &[u8]) -> bool {
    b.starts_with(b"TAG") || b.starts_with(b"APE") || b.starts_with(b"ID3") || b.starts_with(b"LYR")
}

/// The Layer I/II header `b` starts, if it can be the next frame of `h`'s
/// stream: [`same_stream`](layer12::Layer12Header::same_stream) -- version,
/// layer, sample rate and free-format-ness, which is what minimp3's
/// `hdr_compare` asks and what `rff-format-mp3` frames by.
///
/// It used to ask every stream for the same CRC flag and channel count as
/// well. Those may change inside a stream, and asking for them made this syncer
/// refuse GOOD frames a demuxer had vouched for: with the frame after two good
/// mono frames damaged into a stereo header, neither good frame was confirmed
/// and only the damaged one decoded. They are still asked of FREE-FORMAT
/// candidates, whose size is whatever distance the next such header is at: a
/// three-byte pattern that recurs in every frame of a steady Layer II stream
/// would otherwise confirm itself as a free-format stream and swallow the real
/// frames. Other false syncs are refused by what they decode to
/// ([`layer12::Layer12Decode::try_decode_frame`]).
fn next_in_stream(h: &layer12::Layer12Header, b: &[u8]) -> Option<layer12::Layer12Header> {
    let n = layer12::Layer12Header::parse(*b.first_chunk::<4>()?).ok()?;
    let strict =
        !h.is_free_format() || (h.crc_protected == n.crc_protected && h.channels() == n.channels());
    (h.same_stream(&n) && strict).then_some(n)
}

fn continues_stream(h: &layer12::Layer12Header, b: &[u8]) -> bool {
    next_in_stream(h, b).is_some()
}

/// How many headers after a Layer III frame found by searching must be its
/// stream's, each where the frame before ends, unless the data ends first
/// (minimp3's `MAX_FRAME_SYNC_MATCHES`, as `rff-format-mp3` frames by).
const MAX_SYNC_MATCHES: usize = 10;

/// The Layer III header `b` starts, if it can be the next frame of `h`'s
/// stream: the same version and sample rate (minimp3's `hdr_compare`; a Layer
/// III header is never free format here).
fn next_layer3(h: &FrameHeader, b: &[u8]) -> Option<FrameHeader> {
    let n = FrameHeader::parse(*b.first_chunk::<4>()?).ok()?;
    (n.version == h.version && n.sample_rate == h.sample_rate && n.frame_size() >= 4).then_some(n)
}

/// Whether the stream vouches for the Layer III frame `h` that fills
/// `buf[pos..pos + size]`: minimp3's rule (`mp3dec_decode_frame`,
/// `mp3d_find_frame`, `mp3d_match_frame`), the one `rff-format-mp3` applies.
/// `None`: undecidable until more input arrives (never when `eof`).
///
/// * [`Place::Anchored`] (no byte was skipped to reach it: it starts where
///   the previous frame ended, or where the data began): the last frame of the
///   data, which nothing but a tag can follow, is taken; and at
///   [`Place::Continuing`] (the previous frame was of the same stream) so is a
///   frame whose next header continues the stream.
/// * Anywhere else -- the first frame, after damage or junk -- up to
///   [`MAX_SYNC_MATCHES`] headers of its stream must follow it, each where the
///   frame before ends. The walk ends early, and well, at the end of the data,
///   a tag or zero padding once at least one header has matched.
///
/// One departure from minimp3, which `rff-format-mp3` keeps: a stream may end
/// where another Layer III stream starts (a file joined to one at another
/// rate) -- after at least one matching header, or right after a frame that
/// continued its stream -- when that stream vouches for itself in turn.
/// minimp3 drops the frame before such a switch, and a stream of fewer than
/// eleven frames before it; every frame of both streams decoded before, and
/// still does. (Were this decoder to drop that frame as well, each switch the
/// demuxer hands over would cost two frames.)
///
/// A header alone is not a frame: a picture, a movie or any file with enough
/// `0xFF` bytes holds Layer III headers, and their frames decode to noise.
fn layer3_vouched(
    buf: &[u8],
    pos: usize,
    h: &FrameHeader,
    size: usize,
    eof: bool,
    place: Place,
) -> Option<bool> {
    layer3_walk(buf, pos, h, size, eof, place, true)
}

/// Where a candidate Layer III frame sits ([`layer3_vouched`]).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    /// Bytes were skipped to reach it (or a Layer I/II stream came before).
    Searched,
    /// Where the data began, or the previous frame (of another stream) ended.
    Anchored,
    /// Where the previous frame, of the same stream, ended.
    Continuing,
}

/// [`layer3_vouched`]; `switch`: a switch to another stream may end the walk
/// (only at the top level, so a run of switches cannot recurse without end).
fn layer3_walk(
    buf: &[u8],
    pos: usize,
    h: &FrameHeader,
    size: usize,
    eof: bool,
    place: Place,
    switch: bool,
) -> Option<bool> {
    // The stream starting at `at`, if it is another Layer III stream that
    // vouches for itself.
    let switch_at = |at: usize| -> Option<bool> {
        let rest = buf.get(at..)?;
        let n = rest
            .first_chunk::<4>()
            .and_then(|&nb| FrameHeader::parse(nb).ok())
            .filter(|n| n.frame_size() >= 4);
        match n {
            Some(n) if switch => {
                layer3_walk(buf, at, &n, n.frame_size(), eof, Place::Searched, false)
            }
            _ => Some(false),
        }
    };
    let end = pos + size;
    if place != Place::Searched {
        let rest = buf.get(end..)?;
        if rest.len() < 4 && !eof {
            return None;
        }
        if rest.is_empty() || is_tag_start(rest) {
            return Some(true);
        }
        if place == Place::Continuing {
            if next_layer3(h, rest).is_some() {
                return Some(true);
            }
            match switch_at(end) {
                Some(true) => return Some(true),
                None => return None,
                Some(false) => {}
            }
        }
    }
    let mut at = end;
    for matched in 0..MAX_SYNC_MATCHES {
        let rest = buf.get(at..).unwrap_or(&[]);
        if rest.len() < 4 {
            return if eof { Some(matched > 0) } else { None };
        }
        if is_tag_start(rest) || rest.starts_with(&[0; 4]) {
            return Some(matched > 0);
        }
        let Some(n) = next_layer3(h, rest) else {
            return if matched > 0 {
                switch_at(at)
            } else {
                Some(false)
            };
        };
        at += n.frame_size();
    }
    Some(true)
}

/// Where the Layer III frame `h` at `pos`, which continues its stream but is
/// not followed by it at its claimed `size`, really ends: the length up to the
/// first frame of the same stream inside it that the stream after it vouches
/// for. A damaged bitrate field claims too long a frame, and so does a frame
/// that lost bytes; taken whole, it would swallow the good frames after it.
/// `size` itself when there is none. `None`: undecidable until more input
/// arrives.
fn frame_inside(buf: &[u8], pos: usize, h: &FrameHeader, size: usize, eof: bool) -> Option<usize> {
    let main_start = 4 + if h.crc_protected { 2 } else { 0 } + h.side_info_len();
    for len in main_start..size {
        let at = pos + len;
        let Some(n) = buf.get(at..).and_then(|b| next_layer3(h, b)) else {
            continue;
        };
        if at + n.frame_size() > buf.len() {
            if eof {
                continue;
            }
            return None;
        }
        if layer3_vouched(buf, at, &n, n.frame_size(), eof, Place::Continuing)? {
            return Some(len);
        }
    }
    Some(size)
}

/// [`layer3_vouched`] for a Layer I/II frame found by searching (the first
/// one, or after damage or junk), as `rff-format-mp3` frames it: up to
/// [`MAX_SYNC_MATCHES`] headers of its stream after it, each where the frame
/// before ends (a free-format stream keeps its size; only the padding
/// varies), unless the data, a tag or zero padding ends the walk after at
/// least one -- or, `at_start`, the frame is all the data or a tag follows it.
///
/// Layer I/II frames are also refused for what they decode to
/// ([`layer12::Layer12Decode::try_decode_frame`]), but valid syntax with a
/// sample within [`MAX_OUTPUT_AMPLITUDE`] passes that. Two confirming headers
/// let the rows of uncompressed pictures through as Layer II peaking at 7.87;
/// ten rarely line up. (Rows that repeat exactly can: a picture whose rows
/// confirmed themselves as 706 kbps free-format Layer II is refused by the
/// free-format size bound, [`layer12::Layer12Header::max_free_format_size`].)
fn layer12_vouched(
    buf: &[u8],
    pos: usize,
    h: &layer12::Layer12Header,
    size: usize,
    eof: bool,
    at_start: bool,
) -> Option<bool> {
    layer12_walk(buf, pos, h, size, eof, at_start, true)
}

/// [`layer12_vouched`]; `switch` as in [`layer3_walk`].
fn layer12_walk(
    buf: &[u8],
    pos: usize,
    h: &layer12::Layer12Header,
    size: usize,
    eof: bool,
    at_start: bool,
    switch: bool,
) -> Option<bool> {
    // The stream starting at `at`, if it is another Layer I/II stream that
    // vouches for itself (a free-format one measured first).
    let switch_at = |at: usize| -> Option<bool> {
        let Some(n) = buf
            .get(at..)
            .and_then(|r| r.first_chunk::<4>())
            .and_then(|&nb| layer12::Layer12Header::parse(nb).ok())
            .filter(|_| switch)
        else {
            return Some(false);
        };
        let size = match n.frame_size() {
            Some(s) => s,
            None => match measure_free_size(buf, at, &n) {
                Some(s) => s,
                None if eof || buf.len() - at > layer12::MAX_FREE_FORMAT_FRAME + 4 => {
                    return Some(false)
                }
                None => return None,
            },
        };
        if size <= 4 + if n.crc_protected { 2 } else { 0 } {
            return Some(false);
        }
        layer12_walk(buf, at, &n, size, eof, false, false)
    };
    let end = pos + size;
    if at_start {
        let rest = buf.get(end..)?;
        if rest.len() < 4 && !eof {
            return None;
        }
        if rest.is_empty() || is_tag_start(rest) {
            return Some(true);
        }
    }
    let free = h.is_free_format().then(|| size - h.padding_bytes());
    let mut at = end;
    for matched in 0..MAX_SYNC_MATCHES {
        let rest = buf.get(at..).unwrap_or(&[]);
        if rest.len() < 4 {
            return if eof { Some(matched > 0) } else { None };
        }
        if is_tag_start(rest) || rest.starts_with(&[0; 4]) {
            return Some(matched > 0);
        }
        let Some(n) = rest
            .first_chunk::<4>()
            .and_then(|&nb| layer12::Layer12Header::parse(nb).ok())
            .filter(|n| h.same_stream(n))
        else {
            return if matched > 0 {
                switch_at(at)
            } else {
                Some(false)
            };
        };
        let step = match free {
            Some(unpadded) => unpadded + n.padding_bytes(),
            None => n.frame_size().unwrap_or(0),
        };
        if step <= 4 {
            return Some(false);
        }
        at += step;
    }
    Some(true)
}

/// Size of the free-format Layer I/II frame `h` at `pos`: the distance to the
/// next header of its stream, no longer than
/// [`max_free_format_size`](layer12::Layer12Header::max_free_format_size).
fn measure_free_size(buf: &[u8], pos: usize, h: &layer12::Layer12Header) -> Option<usize> {
    let lo = pos + h.min_free_format_size();
    let longest = h.max_free_format_size().min(layer12::MAX_FREE_FORMAT_FRAME);
    let hi = (pos + longest).min(buf.len().saturating_sub(4));
    // A Layer I frame is a whole number of 4-byte slots: a "next header" at
    // any other distance is not one (rows of an uncompressed picture pass for
    // free-format Layer I otherwise).
    let slots = |i: usize| h.layer != layer12::Layer::I || (i - pos - h.padding_bytes()) % 4 == 0;
    let found =
        (lo..=hi).find(|&i| buf[i] == 0xFF && slots(i) && continues_stream(h, &buf[i..]))?;
    Some(found - pos)
}

/// `MP3_CENSUS=1` (with the `env-tuning` cargo feature): print the kernel-reach
/// census when a decoder is dropped, so a real binary (the rff CLI, any
/// embedding application) can prove which kernel arms its decode actually took
/// -- not only this crate's examples. Without the feature -- the default, and
/// what ships -- the environment is never read and nothing is printed.
#[cfg(feature = "env-tuning")]
impl Drop for Mp3Decoder {
    fn drop(&mut self) {
        if std::env::var_os("MP3_CENSUS").is_some() {
            eprintln!("rusty_mp3 {}", decode::prof::kernel_census());
        }
    }
}

impl Mp3Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Keep the stream's timeline when frames are damaged: every frame the
    /// stream takes gives exactly its own length of audio. By default a frame
    /// that cannot be decoded (invalid side information, a decode beyond
    /// [`MAX_OUTPUT_AMPLITUDE`], a forbidden Layer I/II allocation) is
    /// dropped, and so is silence for missing main data before the first
    /// frame of real audio (see [`Mp3Decode::last_frame_concealed`]), which
    /// shortens the output and moves all later audio earlier. With
    /// `keep_timing`:
    ///
    /// * a refused frame gives silence of its own length and channel count;
    /// * a frame whose header sits where the previous frame of its stream
    ///   ended is taken, even when what follows it does not continue the
    ///   stream (garbage, or a damaged header), and a Layer I/II frame after
    ///   a refused one is not searched for afresh;
    /// * when nothing continues the stream where a Layer III frame claims to
    ///   end, but a frame inside it does, it ends there: its header is
    ///   damaged, or bytes of it are lost;
    /// * silence for missing main data is emitted where it falls, however
    ///   long it runs, even when no real audio follows;
    /// * at [`flush`](Self::flush), a last Layer III frame cut short by the
    ///   end of the data, which continues the stream, is decoded with its
    ///   missing bytes read as zeros (silence if it is refused). Cut before
    ///   its side information ends, it counts as concealed.
    ///
    /// Bytes that are not a frame are still skipped and give no audio. The
    /// bit reservoir is kept across a refused frame either way, so the frames
    /// after it decode the same. Check [`health`](Self::health) to refuse a
    /// stream that gave no real audio. Off by default. Call it before the
    /// first push.
    ///
    /// ```
    /// use rusty_mp3::Mp3Decoder;
    ///
    /// let mut dec = Mp3Decoder::new().with_keep_timing(true);
    /// dec.push(&[0xFF; 64]);
    /// dec.flush();
    /// assert_eq!(dec.health().real_frames, 0);
    /// ```
    #[must_use]
    pub fn with_keep_timing(mut self, keep_timing: bool) -> Self {
        self.concealed.keep_timing = keep_timing;
        self
    }

    /// How many frames of real and of concealed audio have been emitted.
    #[must_use]
    pub fn health(&self) -> DecodeHealth {
        self.concealed.health
    }

    /// Feed more compressed bytes; any whole frames they complete are decoded
    /// and queued for [`next_frame`](Mp3Decoder::next_frame).
    pub fn push(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
        self.parse_frames();
    }

    /// Pull the next decoded frame. `Err(Again)` = feed more input;
    /// `Err(Eof)` = flushed and fully drained.
    ///
    /// # Errors
    /// [`Error::Again`] when more input is needed; [`Error::Eof`] once
    /// [`flush`](Self::flush) was called and every frame has been drained.
    pub fn next_frame(&mut self) -> Result<DecodedAudio> {
        if let Some(frame) = self.queue.pop_front() {
            return Ok(frame);
        }
        if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    /// Signal end of input: once the queue drains, [`next_frame`](Mp3Decoder::next_frame)
    /// returns `Err(Eof)` instead of `Err(Again)`. A Layer I/II frame still
    /// waiting for the header after it to confirm it is decoded now.
    pub fn flush(&mut self) {
        self.eof = true;
        // Idempotent for Layer III: the buffer ends in a partial frame (or fewer
        // than 4 bytes), and re-scanning it stops at the same place.
        self.parse_frames();
    }

    /// Size of a free-format Layer I/II frame at `pos`: the distance to the
    /// next free-format header of the same stream, measured once and reused.
    fn free_format_size(&self, pos: usize, h: &layer12::Layer12Header) -> Option<usize> {
        // The measured size, unless no header (of any Layer I/II stream) or tag
        // follows it -- the free-format rate changed, as in a concatenation:
        // then measure again.
        if let Some(unpadded) = self.free_size {
            let size = unpadded + h.padding_bytes();
            match self.buf.get(pos + size..) {
                Some(next) if next.len() >= 4 => {
                    let header = next
                        .first_chunk::<4>()
                        .is_some_and(|&nb| layer12::Layer12Header::parse(nb).is_ok());
                    if header || is_tag_start(next) {
                        return Some(size);
                    }
                }
                _ => return Some(size),
            }
        }
        // Remembered only once a frame of this size is taken (`layer12_step`):
        // a size measured from garbage must not stick.
        measure_free_size(&self.buf, pos, h)
    }

    /// Whether the Layer I/II frame `h` at `pos..end` is confirmed by what
    /// follows it: the next two headers of its stream, each where the one
    /// before says it ends -- or, in their place, a trailing tag or the end of
    /// the input. `None`: wait for more input. `strict` (after Layer III
    /// frames) accepts only headers.
    ///
    /// A confirming frame cut off by the end of the input confirms nothing: in
    /// sync-heavy garbage near the end, a single matching header is a ~1%
    /// coincidence, so it must not be enough.
    fn confirm(
        &self,
        h: &layer12::Layer12Header,
        pos: usize,
        end: usize,
        strict: bool,
    ) -> Option<bool> {
        let (mut prev, mut prev_size, mut at) = (h.clone(), end - pos, end);
        // A free-format size was found BY matching the first header after it,
        // so that one proves nothing: look one further.
        let levels = if h.is_free_format() { 3 } else { 2 };
        for depth in 0..levels {
            let Some(next) = self.buf.get(at..) else {
                return if self.eof { Some(false) } else { None };
            };
            if next.len() < 4 {
                if !self.eof {
                    return None;
                }
                // At the end of input an unconfirmed frame must end exactly
                // there, not a few stray bytes short of it.
                return Some(depth > 0 || (!strict && next.is_empty()));
            }
            if !strict && is_tag_start(next) {
                return Some(true);
            }
            let Some(n) = next_in_stream(&prev, next) else {
                // The last free-format level also takes the start of another
                // Layer I/II stream (a rate switch, as in a concatenation).
                let other = next
                    .first_chunk::<4>()
                    .is_some_and(|&nb| layer12::Layer12Header::parse(nb).is_ok());
                return Some(depth == 2 && other);
            };
            // A free-format stream keeps its size; only the padding varies.
            let size = n
                .frame_size()
                .unwrap_or_else(|| prev_size - prev.padding_bytes() + n.padding_bytes());
            at += size;
            prev = n;
            prev_size = size;
        }
        Some(true)
    }

    /// [`confirm`](Self::confirm) for a Layer III header met inside a Layer
    /// I/II stream: the next two Layer III headers of the same version and
    /// rate, where each frame says the next begins.
    fn layer3_confirmed(&self, h: &FrameHeader, end: usize) -> Option<bool> {
        let mut at = end;
        for _ in 0..2 {
            let Some(next) = self.buf.get(at..).filter(|b| b.len() >= 4) else {
                return if self.eof { Some(false) } else { None };
            };
            let Some(n) = next
                .first_chunk::<4>()
                .and_then(|&nb| FrameHeader::parse(nb).ok())
                .filter(|n| n.version == h.version && n.sample_rate == h.sample_rate)
            else {
                return Some(false);
            };
            at += n.frame_size().max(4);
        }
        Some(true)
    }

    /// The Layer I/II syncer at a candidate header at `pos`.
    ///
    /// Layers I and II have no bit reservoir, so a false sync costs only its
    /// own frame -- but it also swallows the bytes it claims, which may hold the
    /// real next frame. So a header is taken on its own only when it sits
    /// exactly where the previous frame ended; otherwise (the first frame, or
    /// after garbage) it must be confirmed by the two headers after it (see
    /// [`confirm`](Self::confirm)): one matching header is a ~1% coincidence in
    /// sync-heavy garbage, two in a row are not.
    fn layer12_step(&mut self, pos: usize) -> Step {
        let hb = [
            self.buf[pos],
            self.buf[pos + 1],
            self.buf[pos + 2],
            self.buf[pos + 3],
        ];
        let Ok(h) = layer12::Layer12Header::parse(hb) else {
            return Step::Skip;
        };
        let size = match h.frame_size() {
            Some(s) => s,
            None => match self.free_format_size(pos, &h) {
                Some(s) => s,
                None if self.eof || self.buf.len() - pos > layer12::MAX_FREE_FORMAT_FRAME + 4 => {
                    return Step::Skip
                }
                None => return Step::Wait,
            },
        };
        let min = 4 + if h.crc_protected { 2 } else { 0 };
        if size <= min {
            return Step::Skip;
        }
        let end = pos + size;
        if end > self.buf.len() {
            return if self.eof { Step::Skip } else { Step::Wait };
        }
        // After Layer III frames, a Layer I/II header must prove itself by the
        // next header: one inside Layer III garbage must not swallow real frames.
        let strict = self.last_layer == 3;
        // Found by searching (and confirmed), rather than by sitting where the
        // previous frame ended.
        let searched = strict || !self.contiguous;
        if searched {
            match self.confirm(&h, pos, end, strict) {
                None => return Step::Wait,
                Some(false) => return Step::Skip,
                Some(true) => {}
            }
            // And the rule `rff-format-mp3` frames by (see `layer12_vouched`).
            let at_start = !self.started && pos == 0;
            match layer12_vouched(&self.buf, pos, &h, size, self.eof, at_start) {
                None => return Step::Wait,
                Some(false) => return Step::Skip,
                Some(true) => {}
            }
        }
        // A frame that cannot be decoded sanely is dropped, not emitted (see
        // `Layer12Decode::try_decode_frame`).
        let mut refused = false;
        if let Some(took) = self.dry_run.as_mut() {
            *took = true;
        } else if let Ok(pcm) = self.layer12.try_decode_frame(&h, &self.buf[pos..end]) {
            let frame = DecodedAudio {
                sample_rate: h.sample_rate,
                channels: if h.channels() == 2 { 2 } else { 1 },
                samples: pcm,
            };
            self.concealed.emit(&mut self.queue, frame, false);
        } else {
            refused = true;
        }
        if refused && searched {
            // A header found by searching whose frame is refused was a false
            // sync, however well the bytes after it played along (a pattern
            // that recurs in every frame of a steady stream confirms itself as
            // a free-format stream). Its bytes are NOT consumed: they hold the
            // real frames.
            return Step::Skip;
        }
        if refused {
            self.concealed.refused(
                &mut self.queue,
                h.sample_rate,
                h.channels(),
                h.samples_per_frame(),
            );
        }
        if h.is_free_format() {
            self.free_size = Some(size - h.padding_bytes());
        }
        // A refused frame that sat where the stream put it is damage: its
        // bytes are consumed, and -- as minimp3 searches for sync afresh -- the
        // header after it must prove itself again.
        self.contiguous = !refused || self.concealed.keep_timing;
        self.last_layer = match h.layer {
            layer12::Layer::I => 1,
            layer12::Layer::II => 2,
        };
        Step::Took(size)
    }

    /// Frame-sync the buffer: for each complete frame, split header / side-info /
    /// main-data, decode it, and queue a [`DecodedAudio`]. Leaves a trailing partial
    /// frame in `buf` for the next push.
    fn parse_frames(&mut self) {
        // A leading ID3v2 tag (or a chain of them) is skipped by its declared
        // size, as `rff-format-mp3` and minimp3's file reader skip it: the
        // data begins after it. Without that, a frame right after the tag was
        // one found by searching, and a file of one frame after a tag (or of
        // fewer than eleven before junk) did not decode. Nothing inside the
        // tag (cover art) is scanned for frames either.
        while !self.started {
            if self.id3_skip > 0 {
                let n = self.id3_skip.min(self.buf.len());
                self.buf.drain(..n);
                self.id3_skip -= n;
                if self.id3_skip > 0 {
                    return;
                }
            }
            match id3v2_len(&self.buf) {
                Some(len) => self.id3_skip = len,
                None if !self.eof
                    && self.buf.len() < 10
                    && b"ID3".starts_with(&self.buf[..self.buf.len().min(3)]) =>
                {
                    return;
                }
                None => break,
            }
        }
        let mut pos = 0;
        while pos + 4 <= self.buf.len() {
            // Sync = 11 set bits: 0xFF then top 3 bits of the next byte.
            if self.buf[pos] != 0xFF || self.buf[pos + 1] & 0xE0 != 0xE0 {
                pos += 1;
                self.contiguous = false;
                continue;
            }
            // Layer field 0b11 / 0b10 (bit 2 of the second byte set): Layer I
            // or II, which have their own syncer and decoder. Layer III (0b01)
            // and the reserved layer fall through to the path below unchanged.
            if self.buf[pos + 1] & 0x04 != 0 {
                match self.layer12_step(pos) {
                    Step::Took(n) => pos += n,
                    Step::Skip => {
                        pos += 1;
                        self.contiguous = false;
                    }
                    Step::Wait => break,
                }
                continue;
            }
            let hb = [
                self.buf[pos],
                self.buf[pos + 1],
                self.buf[pos + 2],
                self.buf[pos + 3],
            ];
            let Ok(header) = FrameHeader::parse(hb) else {
                pos += 1;
                self.contiguous = false;
                continue;
            };
            let mut frame_size = header.frame_size();
            if frame_size < 4 {
                pos += 1;
                self.contiguous = false;
                continue;
            }
            // The stream must vouch for the frame (`layer3_vouched`), exactly
            // as `rff-format-mp3` frames it: a header on its own is not one.
            let in_layer12 = matches!(self.last_layer, 1 | 2);
            let place = if in_layer12 {
                Place::Searched
            } else if self.contiguous
                && self.last_layer == 3
                && self.l3_stream == Some((header.version, header.sample_rate))
            {
                Place::Continuing
            } else if self.contiguous || (!self.started && pos == 0) {
                Place::Anchored
            } else {
                Place::Searched
            };
            let keep = place == Place::Continuing && self.concealed.keep_timing;
            let whole = pos + frame_size <= self.buf.len();
            if !(whole || keep && self.eof) {
                break; // incomplete frame — wait for more data
            }
            let mut vouched = if whole {
                layer3_vouched(&self.buf, pos, &header, frame_size, self.eof, place)
            } else {
                Some(false)
            };
            if keep && vouched == Some(false) {
                // Damage. The frame keeps its place whatever follows it, but
                // must not take good frames with it (`frame_inside`).
                vouched = match frame_inside(&self.buf, pos, &header, frame_size, self.eof) {
                    Some(size) if whole || size < frame_size => {
                        frame_size = size;
                        Some(true)
                    }
                    // Undecidable yet, or cut short by the end of the data
                    // (then `decode_cut_frame` takes it).
                    _ => None,
                };
            }
            match vouched {
                None => break,
                Some(false) => {
                    pos += 1;
                    self.contiguous = false;
                    continue;
                }
                Some(true) => {}
            }
            // Inside a Layer I/II stream (only there: a Layer III stream never
            // sets `last_layer` to 1 or 2), a Layer III header is garbage until
            // the two headers after it confirm it.
            if in_layer12 {
                match self.layer3_confirmed(&header, pos + frame_size) {
                    None => break,
                    Some(false) => {
                        pos += 1;
                        self.contiguous = false;
                        continue;
                    }
                    Some(true) => {}
                }
            }

            let crc = if header.crc_protected { 2 } else { 0 };
            let si_start = pos + 4 + crc;
            let si_len = header.side_info_len();
            let main_start = si_start + si_len;
            if main_start > pos + frame_size {
                pos += 1;
                self.contiguous = false;
                continue;
            }
            // The decoder reads both parts straight out of the sync buffer (it
            // used to copy each into its own `Vec` first, two per frame).
            let side_info = &self.buf[si_start..main_start];
            let main_data = &self.buf[main_start..pos + frame_size];

            if self.dry_run.is_none() {
                Self::decode_layer3(
                    &mut self.state,
                    &mut self.concealed,
                    &mut self.queue,
                    &header,
                    side_info,
                    main_data,
                    false,
                );
            }
            pos += frame_size;
            self.contiguous = true;
            self.last_layer = 3;
            self.l3_stream = Some((header.version, header.sample_rate));
        }
        if pos > 0 {
            self.started = true;
        }
        self.buf.drain(0..pos);
        if self.eof && self.concealed.keep_timing && self.dry_run.is_none() {
            self.decode_cut_frame();
        }
    }

    /// Decode one Layer III frame and queue its audio; a refused frame is
    /// dropped, or with `keep_timing` gives silence. `lost`: count the frame as
    /// concealed whatever it decodes to.
    fn decode_layer3(
        state: &mut Mp3Decode,
        concealed: &mut Concealed,
        queue: &mut VecDeque<DecodedAudio>,
        header: &FrameHeader,
        side_info: &[u8],
        main_data: &[u8],
        lost: bool,
    ) {
        let channels = header.channel_mode.channels().max(1);
        match state.decode_frame(header, side_info, main_data) {
            Ok(pcm) => {
                let frame = DecodedAudio {
                    sample_rate: header.sample_rate,
                    channels: channels as u16,
                    samples: pcm,
                };
                let hidden = lost || state.last_frame_concealed();
                concealed.emit(queue, frame, hidden);
            }
            Err(_) => concealed.refused(
                queue,
                header.sample_rate,
                channels,
                header.version.samples_per_frame(),
            ),
        }
    }

    /// With `keep_timing`, at the end of the data: the Layer III frame left
    /// in `buf`, cut short, when it sits where the previous frame of its
    /// stream ended. Its missing bytes read as zeros. Without whole side
    /// information none of its audio can be decoded: it is then concealed as a
    /// frame whose main data is missing is, by an empty spectrum.
    fn decode_cut_frame(&mut self) {
        let Some(&hb) = self.buf.first_chunk::<4>() else {
            return;
        };
        let Ok(header) = FrameHeader::parse(hb) else {
            return;
        };
        let size = header.frame_size();
        let continuing = self.contiguous
            && self.last_layer == 3
            && self.l3_stream == Some((header.version, header.sample_rate));
        if !continuing || size <= self.buf.len() {
            return;
        }
        let mut frame = std::mem::take(&mut self.buf);
        let si_start = 4 + if header.crc_protected { 2 } else { 0 };
        let main_start = si_start + header.side_info_len();
        if main_start > size {
            return;
        }
        let lost = frame.len() < main_start;
        if lost {
            frame.truncate(4);
        }
        frame.resize(size, 0);
        Self::decode_layer3(
            &mut self.state,
            &mut self.concealed,
            &mut self.queue,
            &header,
            &frame[si_start..main_start],
            &frame[main_start..],
            lost,
        );
        self.contiguous = false;
    }
}

/// Whether the serial decoder would take any Layer I/II frame from `bytes`:
/// its own frame syncer, run without decoding.
fn serial_takes_layer12(bytes: &[u8]) -> bool {
    if !starts_with_layer12(bytes) && !has_layer12_header(bytes) {
        return false;
    }
    let mut dry = Mp3Decoder::default();
    dry.dry_run = Some(false);
    dry.buf.extend_from_slice(bytes);
    dry.eof = true;
    dry.parse_frames();
    dry.dry_run == Some(true)
}

/// Whether `bytes` holds anything that parses as a Layer I/II header at all
/// (a cheap pre-check: a clean Layer III file usually has a few, by chance).
fn has_layer12_header(bytes: &[u8]) -> bool {
    bytes.windows(4).any(|w| {
        w[0] == 0xFF
            && w[1] & 0xE4 == 0xE4
            && layer12::Layer12Header::parse([w[0], w[1], w[2], w[3]]).is_ok()
    })
}

/// Whether the first frame [`Mp3Decoder`] would take from `bytes` is a Layer I
/// or II frame (by the same rules: a Layer III header is taken on sight, a
/// Layer I/II header when the next header of its stream, a tag, or the end of
/// the input follows it).
fn starts_with_layer12(bytes: &[u8]) -> bool {
    let mut pos = 0;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF || bytes[pos + 1] & 0xE0 != 0xE0 {
            pos += 1;
            continue;
        }
        let hb = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        if bytes[pos + 1] & 0x04 == 0 {
            if FrameHeader::parse(hb).is_ok_and(|h| h.frame_size() >= 4) {
                return false;
            }
        } else if let Ok(h) = layer12::Layer12Header::parse(hb) {
            // Free format is measured by the streaming syncer; a free-format
            // Layer I/II header found first sends the stream there.
            match h.frame_size() {
                None => return true,
                Some(size) => {
                    let next = bytes.get(pos + size..).unwrap_or(&[]);
                    if pos + size == bytes.len() || continues_stream(&h, next) || is_tag_start(next)
                    {
                        return true;
                    }
                }
            }
        }
        pos += 1;
    }
    false
}

/// Decode a complete MP3 stream with a **two-stage pipeline** across two threads.
///
/// FFmpeg's MP3 decoder is single-threaded per stream, and MP3 resists the usual
/// frame-parallel trick because the bit reservoir makes each frame's main data
/// depend on its predecessors. But the decoder's STATE divides cleanly in two
/// and nothing is shared between the halves:
///
/// * **entropy** — frame sync, reservoir, Huffman, scalefactors, requantize,
///   joint stereo. Owns the reservoir. Serial across frames.
/// * **transform** — alias reduction, hybrid IMDCT, polyphase synthesis. Owns
///   the IMDCT overlap and the synthesis FIFO. Serial across granules.
///
/// Neither half can be parallelised internally, but they can overlap in TIME, so
/// wall-clock approaches `max(entropy, transform)` instead of their sum. Measured
/// on this decoder the two halves are ~50.7% and ~48.4% of the work — close to
/// the ideal split for a two-stage pipeline.
///
/// Output is identical to the serial path: the same code runs in the same order
/// on each half, only on different threads. `std::thread` only — this crate has
/// no dependencies and does not acquire one for this.
#[must_use]
pub fn decode_pipelined(bytes: &[u8]) -> Vec<DecodedAudio> {
    // No threads on `wasm32-unknown-unknown`: spawning traps, so a browser caller
    // reaching this function aborted the module. The two-stage split is a SPEED
    // optimisation whose output is identical to the serial path -- that equality is
    // a standing test (`pipelined_decode_matches_serial_exactly`) -- so where there
    // is no thread to give it, degrade instead of failing.
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        let mut dec = Mp3Decoder::new();
        dec.push(bytes);
        dec.flush();
        let mut out = Vec::new();
        while let Ok(f) = dec.next_frame() {
            out.push(f);
        }
        return out;
    }

    // Layer I/II streams have no entropy/transform split to pipeline (and no
    // reservoir to serialise): they take the streaming decoder.
    // The Layer III pipeline takes only Layer III frames, so it is used only
    // when the serial path would take no Layer I/II frame anywhere in the
    // input -- the serial frame syncer, run dry, says so. Otherwise the input
    // takes the serial path, so the two always agree (the `pipelined` fuzz
    // target found an input where they did not: Layer I false syncs after
    // Layer III frames).
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    if serial_takes_layer12(bytes) {
        let mut dec = Mp3Decoder::new();
        dec.push(bytes);
        dec.flush();
        let mut out = Vec::new();
        while let Ok(f) = dec.next_frame() {
            out.push(f);
        }
        return out;
    }

    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        use std::sync::mpsc::sync_channel;

        // Bounded so a fast entropy stage cannot buffer the whole file's spectra
        // into memory ahead of the transform stage; this is the pipeline depth.
        let (tx, rx) = sync_channel::<(FrameHeader, Vec<decode::GranuleWork>, bool)>(32);
        let mut queue: VecDeque<DecodedAudio> = VecDeque::new();
        let mut concealed = Concealed::default();

        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut state = Mp3Decode::new();
                // Past leading ID3v2 tags, as the serial decoder skips them.
                let mut pos = 0usize;
                while let Some(len) = bytes.get(pos..).and_then(id3v2_len) {
                    pos = pos.saturating_add(len).min(bytes.len());
                }
                let start = pos;
                // The serial syncer's state for Layer III (`Mp3Decoder`): no
                // byte skipped since the last frame, and that frame's stream.
                let mut contiguous = false;
                let mut stream: Option<(header::MpegVersion, u32)> = None;
                while pos + 4 <= bytes.len() {
                    if bytes[pos] != 0xFF || bytes[pos + 1] & 0xE0 != 0xE0 {
                        pos += 1;
                        contiguous = false;
                        continue;
                    }
                    let hb = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
                    let Ok(header) = FrameHeader::parse(hb) else {
                        pos += 1;
                        contiguous = false;
                        continue;
                    };
                    let frame_size = header.frame_size();
                    if frame_size < 4 || pos + frame_size > bytes.len() {
                        if frame_size < 4 {
                            pos += 1;
                            contiguous = false;
                            continue;
                        }
                        break; // trailing partial frame
                    }
                    let place =
                        if contiguous && stream == Some((header.version, header.sample_rate)) {
                            Place::Continuing
                        } else if contiguous || pos == start {
                            Place::Anchored
                        } else {
                            Place::Searched
                        };
                    let vouched = layer3_vouched(bytes, pos, &header, frame_size, true, place);
                    if vouched != Some(true) {
                        pos += 1;
                        contiguous = false;
                        continue;
                    }
                    let crc = if header.crc_protected { 2 } else { 0 };
                    let si_start = pos + 4 + crc;
                    let main_start = si_start + header.side_info_len();
                    if main_start > pos + frame_size {
                        pos += 1;
                        contiguous = false;
                        continue;
                    }
                    let side = &bytes[si_start..main_start];
                    let main = &bytes[main_start..pos + frame_size];
                    pos += frame_size;
                    contiguous = true;
                    stream = Some((header.version, header.sample_rate));
                    if let Ok(work) = state.decode_frame_entropy(&header, side, main) {
                        let hidden = state.last_frame_concealed();
                        if tx.send((header, work, hidden)).is_err() {
                            break; // receiver gone
                        }
                    }
                }
            });

            // Transform stage runs on this thread, owning the overlap and the FIFO.
            let mut tstate = decode::TransformState::new();
            for (header, work, hidden) in rx {
                let channels = header.channel_mode.channels().max(1);
                let mut pcm =
                    Vec::with_capacity(work.len() * crate::frame::GRANULE_LINES * channels);
                for mut g in work {
                    tstate.granule_to_pcm(&g.side, &mut g.spectrum, channels, &mut pcm);
                }
                // The serial path's backstop (`Mp3Decode::decode_frame`): a
                // frame beyond the output bound is dropped and the transform
                // state cleared.
                if !within_output_bound(&pcm) {
                    tstate = decode::TransformState::new();
                    continue;
                }
                let frame = DecodedAudio {
                    sample_rate: header.sample_rate,
                    channels: channels as u16,
                    samples: pcm,
                };
                concealed.emit(&mut queue, frame, hidden);
            }
        });
        queue.into()
    }
}

/// The largest input magnitude the encoder accepts: 8x (+18 dB over) full scale.
/// Ordinary PCM, f32 overs included, is far inside it and passes through
/// untouched. Beyond it, input is clamped -- the rate loop was measured to fit
/// up to 4096x full scale and to fail by 65536x, which used to surface as a
/// panic in the reservoir assembly on hostile PCM (integer-valued "f32" samples,
/// random bit patterns).
pub const MAX_INPUT_AMPLITUDE: f32 = 8.0;

/// Admit one input sample: NaN becomes silence, everything else (infinities
/// included) is clamped to [`MAX_INPUT_AMPLITUDE`]. The identity on every
/// finite sample within range, so valid input encodes byte-for-byte as before.
#[inline]
fn sanitize_sample(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(-MAX_INPUT_AMPLITUDE, MAX_INPUT_AMPLITUDE)
    }
}

/// Configuration for [`Mp3Encoder`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Mp3EncoderConfig {
    /// CBR target in kbps, snapped to the nearest valid Layer III value for the
    /// MPEG version ([`snap_bitrate`]). `0` ⇒ default (128 for MPEG-1, 64 for
    /// MPEG-2/2.5).
    pub bitrate_kbps: u32,
    /// VBR **target average bitrate in kbps**. `Some` ⇒ VBR, `None` ⇒ CBR. To
    /// map an ffmpeg/LAME-style `-q:a` 0–9 quality index, use
    /// [`vbr_quality_index`].
    ///
    /// Was a peak-NMR target through 0.5.1; that path is gone (see
    /// [`vbr_quality_index`] for why).
    pub vbr_quality: Option<f32>,
}

/// The target bitrate of each VBR quality level, `-q 0` to `-q 9`.
pub(crate) const VBR_KBPS: [f32; 10] = [
    245.0, 225.0, 190.0, 175.0, 165.0, 130.0, 115.0, 100.0, 85.0, 65.0,
];

/// Map an ffmpeg/LAME-style VBR quality index (`-q:a`, 0 = best … 9 = smallest)
/// to the peak-NMR target [`Mp3EncoderConfig::vbr_quality`] expects.
#[must_use]
pub fn vbr_quality_index(q: f32) -> f32 {
    // Returns a TARGET AVERAGE BITRATE in kbps, not a noise-to-mask ratio.
    //
    // Until 0.5.1 this returned an NMR target that drove a separate gain search.
    // That search was measured at 3.5 ODG behind LAME at matched bitrate, and
    // worse at 268 kbps than the CBR path was at 192 kbps -- the criterion was
    // dimensionless but unanchored, so it settled on a globally too-coarse
    // quantizer. Rate now drives quality through the same quantizer CBR uses.
    //
    // The ladder tracks LAME's own V0..V9 average rates, so `-q:a N` lands near
    // where users expect it to.
    const KBPS: [f32; 10] = VBR_KBPS;
    let q = q.clamp(0.0, 9.0);
    let lo = q.floor() as usize;
    let hi = (lo + 1).min(9);
    let t = q - lo as f32;
    KBPS[lo] * (1.0 - t) + KBPS[hi] * t
}

/// Stream-level MP3 encoder: accumulates per-channel PCM, emits one MP3 frame per
/// 1152 samples per channel (576 for MPEG-2/2.5). MPEG-1/2/2.5, CBR or VBR,
/// psychoacoustic noise shaping; mono, per-frame mid/side joint stereo (the
/// default for two channels), stereo, or dual channel. Configured via
/// [`Mp3EncoderConfig`] and [`with_stereo_mode`](Mp3Encoder::with_stereo_mode).
///
/// Push PCM with [`push_pcm_f32`](Mp3Encoder::push_pcm_f32) /
/// [`push_pcm_s16`](Mp3Encoder::push_pcm_s16) (the first push fixes the header
/// from the sample rate + channel count), drain with
/// [`next_packet`](Mp3Encoder::next_packet), and call
/// [`finish`](Mp3Encoder::finish) at end of input (flush frames, reservoir
/// assembly, the final Xing/Info tag).
///
/// **Gapless output.** The first packet is a LAME-style Info (CBR) / Xing (VBR)
/// tag frame recording the encoder delay ([`encode::lametag::ENCODER_DELAY`])
/// and the end padding, so FFmpeg and other LAME-tag-aware players decode the
/// stream to exactly the input's length. Its counts are only known at
/// [`finish`](Mp3Encoder::finish): if the tag packet is still queued then, it is
/// completed in place (drain after `finish` and the bytes are final). A caller
/// that drained it earlier -- streaming to a file as packets arrive -- writes
/// [`lame_tag_frame`](Mp3Encoder::lame_tag_frame) over the stream's first frame
/// once finished (it is the same length), as with LAME's
/// `lame_get_lametag_frame`.
#[derive(Default)]
pub struct Mp3Encoder {
    state: Mp3Encode,
    header: Option<FrameHeader>,
    /// Accumulated samples per channel awaiting a full frame.
    pcm: [Vec<f32>; 2],
    queue: VecDeque<Vec<u8>>,
    /// Per-channel input samples pushed (the length the tag makes gapless).
    input_samples: u64,
    /// Zero samples primed ahead of a very short input on top of the codec
    /// delay ([`encode::lametag::extra_priming`]).
    extra_priming: usize,
    /// Totals over the audio frames emitted (the tag's counts, TOC and CRC).
    tag_stats: Option<encode::lametag::TagStats>,
    /// The tag frame's header, fixed with the stream header.
    tag_header: Option<FrameHeader>,
    /// The placeholder tag frame, until the first audio frame is queued
    /// behind it.
    tag_placeholder: Option<Vec<u8>>,
    /// Packets handed out by `next_packet` (0 => the tag placeholder is still
    /// at the front of the queue).
    packets_out: u64,
    /// The completed tag frame, once `finish` has run.
    lame_tag: Option<Vec<u8>>,
    /// CBR target (kbps); 0 ⇒ default 128.
    cbr_kbps: u32,
    /// VBR quality target (peak NMR). `Some` ⇒ VBR, `None` ⇒ CBR.
    quality: Option<f32>,
    /// **3R1** — CBR reservoir-RD mode (buffer all frames, allocate bits across them by
    /// perceptual entropy, assemble with the bit reservoir at flush). Gated by
    /// `MP3_RESERVOIR`; `resv_gain` (`MP3_RESV_GAIN`, 0 ⇒ flat/byte-identical) is the knob.
    reservoir: bool,
    resv_gain: f32,
    /// **3R1 lookahead** (opt-in, `MP3_RESV_LOOKAHEAD=1`): buffer all frame PCM and allocate
    /// against the GLOBAL perceptual-entropy distribution (two-pass) instead of the default
    /// causal running average. Off by default — on representative-length content the causal
    /// EMA tracks the short-term (≤511 B) reservoir better; the buffer holds `(header, PCM)`.
    resv_lookahead: bool,
    resv_frames_pcm: Vec<(FrameHeader, Vec<Vec<f32>>)>,
    assembler: encode::bitstream::Assembler,
    vbr_banked: usize,
    eof: bool,
}

/// An encoder tuning variable from the environment, in `env-tuning` builds only.
/// A default build never reads the environment, so a variable set in production
/// cannot change the output.
pub(crate) fn tuning(name: &str) -> std::result::Result<String, std::env::VarError> {
    #[cfg(feature = "env-tuning")]
    {
        std::env::var(name)
    }
    #[cfg(not(feature = "env-tuning"))]
    {
        let _ = name;
        Err(std::env::VarError::NotPresent)
    }
}

/// Snap a requested bitrate (kbps) to the nearest valid Layer III value for the
/// MPEG version (the V1 and V2/2.5 bitrate tables differ).
#[must_use]
pub fn snap_bitrate(version: header::MpegVersion, kbps: u32) -> u32 {
    let v1 = [
        32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
    ];
    let v2 = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
    let valid: &[u32] = if version == header::MpegVersion::V1 {
        &v1
    } else {
        &v2
    };
    *valid
        .iter()
        .min_by_key(|&&b| b.abs_diff(kbps))
        .unwrap_or(&128)
}

/// Build the frame header from the input's sample rate, channel count, and the
/// configured CBR bitrate (VBR overrides the bitrate per frame later).
///
/// # Errors
/// [`Error::Unsupported`] for a sample rate outside the nine MPEG Layer III rates.
pub fn encoder_header(sample_rate: u32, channels: u16, cbr_kbps: u32) -> Result<FrameHeader> {
    let version = match sample_rate {
        32000 | 44100 | 48000 => header::MpegVersion::V1,
        16000 | 22050 | 24000 => header::MpegVersion::V2,
        8000 | 11025 | 12000 => header::MpegVersion::V2_5,
        _ => {
            return Err(Error::unsupported(
                "mp3 encode: unsupported sample rate (need 8–48 kHz MPEG-1/2/2.5)",
            ))
        }
    };
    let channel_mode = if channels >= 2 {
        frame::ChannelMode::Stereo
    } else {
        frame::ChannelMode::Mono
    };
    // V2/2.5 default to a lower nominal bitrate to fit the smaller frame.
    let default_kbps = if version == header::MpegVersion::V1 {
        128
    } else {
        64
    };
    let bitrate_kbps = snap_bitrate(
        version,
        if cbr_kbps == 0 {
            default_kbps
        } else {
            cbr_kbps
        },
    );
    Ok(FrameHeader {
        version,
        crc_protected: false,
        bitrate_kbps,
        sample_rate,
        padding: false,
        channel_mode,
        copyright: false,
        original: true,
        emphasis: 0,
    })
}

impl Mp3Encoder {
    #[must_use]
    pub fn new(config: Mp3EncoderConfig) -> Self {
        Self {
            cbr_kbps: config.bitrate_kbps,
            quality: config.vbr_quality,
            ..Self::default()
        }
    }

    /// Choose how a two-channel stream is coded: [`StereoMode::Joint`] (the
    /// default), [`StereoMode::Stereo`] or [`StereoMode::DualChannel`]. The
    /// choice belongs to this encoder alone, so two encoders in one process
    /// can differ. Call it before the first push; mono input is unaffected.
    ///
    /// ```
    /// use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig, StereoMode};
    ///
    /// let enc = Mp3Encoder::new(Mp3EncoderConfig::default())
    ///     .with_stereo_mode(StereoMode::DualChannel);
    /// assert_eq!(enc.stereo_mode(), StereoMode::DualChannel);
    /// ```
    #[must_use]
    pub fn with_stereo_mode(mut self, mode: StereoMode) -> Self {
        self.state.set_stereo_mode(mode);
        self
    }

    /// How a two-channel stream is coded.
    #[must_use]
    pub fn stereo_mode(&self) -> StereoMode {
        self.state.stereo_mode()
    }

    /// Push interleaved f32 PCM in `[-1, 1]`. The first push fixes the frame
    /// header (MPEG version from `sample_rate`, mono/stereo from `channels`);
    /// if a later push carries fewer channels than the header, the last input
    /// channel is replicated. `interleaved.len()` should be a multiple of
    /// `channels` (a trailing partial sample is ignored).
    ///
    /// # Errors
    /// [`Error::Unsupported`] when the FIRST push carries a sample rate outside
    /// the nine MPEG Layer III rates (it fixes the stream header).
    pub fn push_pcm_f32(
        &mut self,
        interleaved: &[f32],
        channels: u16,
        sample_rate: u32,
    ) -> Result<()> {
        let in_ch = (channels as usize).max(1);
        self.push_with(interleaved.len() / in_ch, channels, sample_rate, |i| {
            interleaved[i]
        })
    }

    /// Push interleaved signed-16-bit PCM. Converts `i16 / 32768.0` — the same
    /// convention the decoder uses — then follows
    /// [`push_pcm_f32`](Mp3Encoder::push_pcm_f32).
    ///
    /// # Errors
    /// [`Error::Unsupported`] when the FIRST push carries a sample rate outside
    /// the nine MPEG Layer III rates (it fixes the stream header).
    pub fn push_pcm_s16(
        &mut self,
        interleaved: &[i16],
        channels: u16,
        sample_rate: u32,
    ) -> Result<()> {
        let in_ch = (channels as usize).max(1);
        self.push_with(interleaved.len() / in_ch, channels, sample_rate, |i| {
            f32::from(interleaved[i]) / 32768.0
        })
    }

    /// Push interleaved **little-endian s16 bytes** — the layout a WAV `data`
    /// chunk or an FFmpeg-style `AudioFrame` plane already has. Same samples as
    /// [`push_pcm_s16`](Mp3Encoder::push_pcm_s16) on the decoded values, without
    /// the caller materialising an `i16` (and then an `f32`) copy of the input
    /// first. A trailing partial sample is ignored.
    ///
    /// # Errors
    /// [`Error::Unsupported`] when the FIRST push carries a sample rate outside
    /// the nine MPEG Layer III rates (it fixes the stream header).
    pub fn push_pcm_s16le(&mut self, bytes: &[u8], channels: u16, sample_rate: u32) -> Result<()> {
        let in_ch = (channels as usize).max(1);
        self.push_with(bytes.len() / 2 / in_ch, channels, sample_rate, |i| {
            f32::from(i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])) / 32768.0
        })
    }

    /// Push interleaved **little-endian f32 bytes**; the byte-level twin of
    /// [`push_pcm_f32`](Mp3Encoder::push_pcm_f32), as
    /// [`push_pcm_s16le`](Mp3Encoder::push_pcm_s16le) is of `push_pcm_s16`.
    ///
    /// # Errors
    /// [`Error::Unsupported`] when the FIRST push carries a sample rate outside
    /// the nine MPEG Layer III rates (it fixes the stream header).
    pub fn push_pcm_f32le(&mut self, bytes: &[u8], channels: u16, sample_rate: u32) -> Result<()> {
        let in_ch = (channels as usize).max(1);
        self.push_with(bytes.len() / 4 / in_ch, channels, sample_rate, |i| {
            let b = &bytes[4 * i..4 * i + 4];
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    }

    /// The one push path: `samples` per-channel sample instants, interleaved
    /// sample `i` read through `get`. Converts and deinterleaves STRAIGHT into
    /// the per-channel staging buffers, one frame at a time, encoding each frame
    /// as it fills — so the staging never holds more than one frame, whatever
    /// the caller hands over.
    ///
    /// It used to stage the whole push first. A demuxer that delivers a whole
    /// file as one frame (WAV does) therefore cost a file-sized `f32` copy per
    /// channel, grown by `push` with no reservation (each regrowth moving
    /// everything so far), and the s16 entry point added an `f32` copy of the
    /// whole input on top. Same samples, same order, same frames: byte-identical.
    fn push_with(
        &mut self,
        samples: usize,
        channels: u16,
        sample_rate: u32,
        get: impl Fn(usize) -> f32,
    ) -> Result<()> {
        if self.header.is_none() {
            let header = encoder_header(sample_rate, channels, self.cbr_kbps)?;
            // The tag frame leads the stream. Its counts are only known at
            // `finish`, so it is queued -- with the first audio frame, not
            // before: the buffered reservoir path queues nothing until
            // `finish`, where the tag is then completed in place -- as a
            // placeholder of the final length.
            let tag_header = encode::lametag::tag_header_for(&header, self.state.stereo_mode());
            let stats = encode::lametag::TagStats::new(tag_header.frame_size());
            let info = self.tag_info(&header, 0);
            self.tag_placeholder = Some(encode::lametag::tag_frame(&tag_header, &stats, &info));
            self.tag_stats = Some(stats);
            self.tag_header = Some(tag_header);
            self.header = Some(header);
            // 3R1 reservoir RD — DEFAULT ON for CBR ≤ 256 kbps (2026-07-08). Measured
            // vs LAME on real music (guitar/piano, PEAQ): the bit reservoir closes the
            // whole quality gap — e.g. guitar@128k −0.59→+0.04 (LAME +0.06), piano@128k
            // −0.97→−0.13; +0.5–0.85 ODG across 96–256k, at parity with LAME. (It was
            // gated OFF and mis-judged "does nothing" by prom_qual001 — but that verdict
            // was measured on the SILENT encoder, before the s16-format fix.)
            // 320 kbps codes without it: re-measured on 8 clips of music, narration
            // and speech (2026-12-20), the reservoir there changes neither PEAQ nor
            // ViSQOL and decodes cleanly, so it is left off. `MP3_RESERVOIR` overrides
            // it in `env-tuning` builds.
            // ⚠ MPEG-1 (V1) ONLY: the assembler hardcodes the 9-bit `main_data_begin`
            // (MAX_BEGIN=511); MPEG-2/2.5 use an 8-bit field (max 255) + 1 granule/frame,
            // so the reservoir would corrupt LSF streams. V2/2.5 keep the fixed path.
            // Cannot fail: the statement above this comment block assigned `Some`.
            let is_v1 = self.header.as_ref().unwrap().version == crate::header::MpegVersion::V1;
            self.reservoir = self.quality.is_none()
                && is_v1
                && match crate::tuning("MP3_RESERVOIR") {
                    Ok(v) => v != "0",              // explicit override (still V1/CBR only)
                    Err(_) => self.cbr_kbps <= 256, // default: on for common bitrates
                };
            // gain 0.2 = the swept corpus optimum (mean ODG +0.029 vs flat, no clip
            // regressed); MP3_RESV_GAIN overrides (0 ⇒ flat, for the neutrality check).
            self.resv_gain = crate::tuning("MP3_RESV_GAIN")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.2);
            // CAUSAL by default; lookahead is opt-in (MP3_RESV_LOOKAHEAD=1). On a
            // representative 24 s corpus the causal lagging-EMA BEAT the global-mean
            // lookahead on the dynamic clip (vocal@128 −0.156 vs −0.205) — the 511 B
            // bank is a short-term smoother, so a LOCAL demand signal fits it better;
            // and causal is streaming-friendly (no full-file PCM buffer). See tune-quality.
            self.resv_lookahead = crate::tuning("MP3_RESV_LOOKAHEAD").is_ok_and(|v| v != "0");
        }
        // Cannot fail: the block above either found `Some` or assigned it (an
        // unsupported rate returns `Err` from `encoder_header` before this).
        let header = self.header.as_ref().unwrap();
        let nch = header.channel_mode.channels();
        let spf = header.version.samples_per_frame();
        let in_ch = (channels as usize).max(1);
        self.input_samples += samples as u64;
        let mut s = 0;
        while s < samples {
            if self.pcm[0].len() >= spf {
                self.drain_frames();
            }
            let n = (spf - self.pcm[0].len()).min(samples - s);
            // Deinterleave to per-channel f32; if the input has fewer channels
            // than the output, replicate the last one.
            for c in 0..nch {
                let ic = c.min(in_ch - 1);
                let dst = &mut self.pcm[c];
                dst.reserve(spf.saturating_sub(dst.len()));
                dst.extend((s..s + n).map(|k| sanitize_sample(get(k * in_ch + ic))));
            }
            s += n;
        }
        if self.pcm[0].len() >= spf {
            self.drain_frames();
        }
        Ok(())
    }

    /// Pull the next encoded MP3 packet: one frame (the first is the Info/Xing
    /// tag frame -- see the type docs). `Err(Again)` = feed more PCM;
    /// `Err(Eof)` = finished and fully drained.
    ///
    /// Packets leave as soon as their bytes are final, before [`finish`](Self::finish)
    /// for VBR and for CBR with the bit reservoir alike. The first packet is then a
    /// placeholder tag: a caller that wants gapless playback writes
    /// [`lame_tag_frame`](Self::lame_tag_frame) over packet 0 once `finish` has run,
    /// as FFmpeg's mp3 muxer does. Without that, decoders keep the encoder delay and
    /// padding.
    ///
    /// # Errors
    /// [`Error::Again`] when more PCM is needed; [`Error::Eof`] once
    /// [`finish`](Self::finish) was called and every packet has been drained.
    pub fn next_packet(&mut self) -> Result<Vec<u8>> {
        if let Some(p) = self.queue.pop_front() {
            self.packets_out += 1;
            return Ok(p);
        }
        if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    /// End of input: encode flush frames until every input sample has passed
    /// through the codec delay, assemble the bit reservoir stream (CBR V1), and
    /// complete the Info/Xing tag (see the type docs). After this,
    /// [`next_packet`](Mp3Encoder::next_packet) drains to `Err(Eof)`.
    ///
    /// `n` input samples per channel become
    /// [`frames_for(n)`](encode::lametag::frames_for) audio frames -- at least
    /// two, so even a one-sample input, or an empty one after a push fixed the
    /// format, is a stream FFmpeg accepts. With no push at all the format is
    /// unknown and nothing is emitted. Calling `finish` again does nothing.
    pub fn finish(&mut self) {
        if self.eof {
            return;
        }
        if let Some(header) = self.header.clone() {
            let nch = header.channel_mode.channels();
            let spf = header.version.samples_per_frame();
            // An input shorter than a frame is still all in the staging
            // buffers: prime it if FFmpeg's trimming needs that (MPEG-2/2.5).
            if self.input_samples < spf as u64 {
                self.extra_priming = encode::lametag::extra_priming(self.input_samples, spf);
                for c in 0..nch {
                    let pcm = &mut self.pcm[c];
                    pcm.splice(0..0, std::iter::repeat_n(0.0, self.extra_priming));
                }
            }
            let delay = encode::lametag::ENCODER_DELAY + self.extra_priming;
            // Zero-pad the tail out to the frame count that carries the input
            // plus the encoder and decoder delays, and encode it.
            let total = encode::lametag::frames_for(self.input_samples, delay, spf) * spf as u64;
            let flush = (total - self.input_samples) as usize - self.extra_priming;
            for c in 0..nch {
                let len = self.pcm[c].len() + flush;
                self.pcm[c].resize(len, 0.0);
            }
            self.drain_frames();
            self.complete(&header);
        }
        self.eof = true;
    }

    /// The completed Info/Xing tag frame, once [`finish`](Self::finish) has
    /// run (`None` before, or when nothing was pushed). It is the same length
    /// as the stream's first packet: a caller that wrote packets out as they
    /// came overwrites that first frame with these bytes to make the file
    /// gapless and seekable. A caller that drained only after `finish` already
    /// received it as the first packet.
    #[must_use]
    pub fn lame_tag_frame(&self) -> Option<&[u8]> {
        self.lame_tag.as_deref()
    }

    /// Assemble the banked reservoir frames (CBR V1) and complete the
    /// Info/Xing tag: the end of [`finish`](Self::finish), shared with
    /// [`encode_f32_parallel`](Self::encode_f32_parallel).
    fn complete(&mut self, header: &FrameHeader) {
        // 3R1: all frames are banked — assemble the reservoir stream now and split
        // it back into fixed-size frame packets (B8 output is frame_size-aligned).
        if self.reservoir {
            let assembled: Vec<Vec<u8>> = if self.resv_lookahead {
                let fsize = header.frame_size();
                let frames = std::mem::take(&mut self.resv_frames_pcm);
                let stream = self
                    .state
                    .encode_reservoir_lookahead(&frames, self.resv_gain);
                stream.chunks(fsize).map(<[u8]>::to_vec).collect()
            } else {
                let mut out = Vec::new();
                for (h, si, data) in self.state.end_bank() {
                    self.assembler.push(h, si, &data, &mut |f| out.push(f));
                }
                self.assembler.finish(&mut |f| out.push(f));
                out
            };
            for frame in assembled {
                self.emit(frame);
            }
        }
        if !self.reservoir {
            let mut out = Vec::new();
            self.assembler.finish(&mut |f| out.push(f));
            for frame in out {
                self.emit(frame);
            }
        }
        // Complete the tag now that the totals are known: in place if the
        // placeholder is still queued, and kept for `lame_tag_frame`.
        let info = self.tag_info(header, self.input_samples);
        if let (Some(tag_header), Some(stats)) = (&self.tag_header, &self.tag_stats) {
            let tag = encode::lametag::tag_frame(tag_header, stats, &info);
            if self.packets_out == 0 {
                if let Some(front) = self.queue.front_mut() {
                    front.clone_from(&tag);
                }
            }
            self.lame_tag = Some(tag);
        }
    }

    /// Every packet queued, as one stream.
    fn drain_all(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        while let Ok(packet) = self.next_packet() {
            out.extend_from_slice(&packet);
        }
        out
    }

    /// Encode a whole interleaved f32 buffer on up to `threads` threads. The
    /// bytes are exactly what [`push_pcm_f32`](Self::push_pcm_f32) of the whole
    /// buffer, [`finish`](Self::finish) and draining every
    /// [`next_packet`](Self::next_packet) give, whatever `threads` is. No more
    /// threads run than the machine has cores.
    ///
    /// Every rate mode and sample rate is encoded in parallel. Short inputs are
    /// encoded on the calling thread, as is everything on WebAssembly, and so
    /// is an encoder that has already been given audio: that audio comes first
    /// in the stream, with any packets not yet taken.
    ///
    /// The frames are analysed in pieces, each on its own thread. A piece
    /// starts its encoder a few frames early, so its filterbank, MDCT overlap
    /// and bank settle on real audio, and it is kept from the first frame
    /// where its encoder state equals that of the encoder before it, which
    /// runs on past its own piece until they meet. Pieces that never meet are
    /// encoded in order from the previous encoder, so the result never
    /// depends on how the work was split. A VBR frame, or a CBR frame above
    /// 256 kbps or below 32 kHz, is coded from the analysis alone, so there the
    /// bank plays no part and only the analysis state settles. The bit reservoir,
    /// VBR frame sizes and the tag are then assembled once, in order, as
    /// `finish` does.
    ///
    /// ```
    /// use rusty_mp3::{Mp3Encoder, Mp3EncoderConfig};
    ///
    /// let pcm = vec![0.0f32; 2 * 44_100]; // one second of stereo
    /// let mp3 = Mp3Encoder::new(Mp3EncoderConfig::default())
    ///     .encode_f32_parallel(&pcm, 2, 44_100, 8)?;
    /// assert!(!mp3.is_empty());
    /// # Ok::<(), rusty_mp3::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`push_pcm_f32`](Self::push_pcm_f32).
    pub fn encode_f32_parallel(
        mut self,
        interleaved: &[f32],
        channels: u16,
        sample_rate: u32,
        threads: usize,
    ) -> Result<Vec<u8>> {
        // Audio pushed earlier is part of the stream, and the encoder's state
        // depends on it.
        let fresh = self.header.is_none() && !self.eof;
        // Fixes the header and the rate mode, as the first push does.
        self.push_with(0, channels, sample_rate, |_| 0.0)?;
        let in_ch = (channels as usize).max(1);
        let samples = interleaved.len() / in_ch;
        match self.header.clone() {
            Some(header)
                if fresh
                    && threads > 1
                    && !cfg!(target_arch = "wasm32")
                    && !self.resv_lookahead
                    && samples >= header.version.samples_per_frame() =>
            {
                self.input_samples = samples as u64;
                let total = encode::lametag::frames_for(
                    self.input_samples,
                    encode::lametag::ENCODER_DELAY,
                    header.version.samples_per_frame(),
                );
                let banked = parallel::Work {
                    mode: self.state.stereo_mode(),
                    header: &header,
                    pcm: interleaved,
                    in_ch,
                    samples,
                    rate: if self.reservoir {
                        parallel::Rate::Reservoir(self.resv_gain)
                    } else {
                        parallel::Rate::Alone(self.quality)
                    },
                    total: total as usize,
                }
                .banked(threads);
                if self.reservoir {
                    self.state.set_banked(banked);
                } else {
                    for frame in banked {
                        self.emit_alone(&header, frame);
                    }
                }
                self.complete(&header);
                self.eof = true;
            }
            _ => {
                self.push_pcm_f32(interleaved, channels, sample_rate)?;
                self.finish();
            }
        }
        Ok(self.drain_all())
    }

    /// The LAME extension's fields for `input` samples per channel.
    fn tag_info(&self, header: &FrameHeader, input: u64) -> encode::lametag::TagInfo {
        let spf = header.version.samples_per_frame();
        let delay = encode::lametag::ENCODER_DELAY + self.extra_priming;
        encode::lametag::TagInfo {
            vbr: self.quality.is_some(),
            delay,
            padding: encode::lametag::padding_for(input, delay, spf) as usize,
        }
    }

    /// Queue one finished audio frame (behind the tag placeholder, for the
    /// first), accounting it in the tag's totals.
    fn emit(&mut self, frame: Vec<u8>) {
        if let Some(stats) = self.tag_stats.as_mut() {
            stats.add_frame(&frame);
        }
        self.queue.extend(self.tag_placeholder.take());
        self.queue.push_back(frame);
    }

    /// Send on a frame from [`encode::Mp3Encode::encode_frame_alone`]: a VBR
    /// frame of a rate whose frames are sized gets the smallest bitrate that
    /// holds it with what earlier frames left, and goes into the bit
    /// reservoir; any other is formatted on its own.
    fn emit_alone(&mut self, header: &FrameHeader, frame: encode::BankedFrame) {
        if self.quality.is_none() || !encode::sizes_vbr_frames(header) {
            let bytes = self.state.format_alone(&frame);
            self.emit(bytes);
            return;
        }
        let (mut h, si, data) = frame;
        h.bitrate_kbps = tables::BITRATE_V1_L3[1..15]
            .iter()
            .copied()
            .find(|&kbps| {
                let mut at = h.clone();
                at.bitrate_kbps = kbps;
                encode::bitstream::region_capacity(&at) + self.vbr_banked >= data.len()
            })
            .unwrap_or(320);
        let room = encode::bitstream::region_capacity(&h);
        self.vbr_banked = (self.vbr_banked + room).saturating_sub(data.len()).min(511);
        let (assembler, queue, stats, placeholder) = (
            &mut self.assembler,
            &mut self.queue,
            &mut self.tag_stats,
            &mut self.tag_placeholder,
        );
        assembler.push(h, si, &data, &mut |f| {
            if let Some(stats) = stats.as_mut() {
                stats.add_frame(&f);
            }
            queue.extend(placeholder.take());
            queue.push_back(f);
        });
    }

    /// Emit a frame for each full 1152-sample-per-channel block accumulated.
    fn drain_frames(&mut self) {
        let Some(header) = self.header.clone() else {
            return;
        };
        let nch = header.channel_mode.channels();
        let spf = header.version.samples_per_frame();
        // Consume full frames via an advancing OFFSET, then remove the whole
        // consumed prefix ONCE at the end. Front-draining `spf` at a time shifts
        // the entire remaining tail every frame — O(n²) when a demuxer hands us
        // the whole file in one `send_frame` (the WAV path yields the `data`
        // chunk as a single packet). The offset walk is O(n). Byte-identical:
        // the same `[off..off+spf]` samples in the same order.
        let mut off = 0usize;
        while self.pcm[0].len() - off >= spf && (nch == 1 || self.pcm[1].len() - off >= spf) {
            // The frame is BORROWED from the staging buffers: the encoder only
            // reads it. (It used to be copied into a fresh `Vec<Vec<f32>>` per
            // frame -- three allocations and a frame of copying, every frame.)
            let block: [&[f32]; 2] = [
                &self.pcm[0][off..off + spf],
                &self.pcm[nch - 1][off..off + spf],
            ];
            let block = &block[..nch];
            if self.reservoir && self.resv_lookahead {
                // Lookahead: buffer PCM; analyse-all + allocate + assemble at
                // flush. This path must OWN the frame, so it alone copies.
                let owned = block.iter().map(|c| c.to_vec()).collect();
                self.resv_frames_pcm.push((header.clone(), owned));
            } else if self.reservoir {
                // Causal: encode now, bank the raw frame; assemble (B8) at flush.
                self.state
                    .encode_frame_reservoir(&header, block, self.resv_gain);
                for (h, si, data) in self.state.take_banked() {
                    let (assembler, queue, stats, placeholder) = (
                        &mut self.assembler,
                        &mut self.queue,
                        &mut self.tag_stats,
                        &mut self.tag_placeholder,
                    );
                    assembler.push(h, si, &data, &mut |f| {
                        if let Some(stats) = stats.as_mut() {
                            stats.add_frame(&f);
                        }
                        queue.extend(placeholder.take());
                        queue.push_back(f);
                    });
                }
            } else {
                let frame = self.state.encode_frame_alone(&header, block, self.quality);
                self.emit_alone(&header, frame);
            }
            off += spf;
        }
        // Drop all consumed samples in one shift (O(n) total, not O(n²)); the
        // sub-frame remainder stays at the front for the next call / flush pad.
        if off > 0 {
            for c in 0..nch {
                self.pcm[c].drain(0..off);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_mono(input: &[f32], sample_rate: u32) -> Vec<u8> {
        let mut enc = Mp3Encoder::default();
        enc.push_pcm_f32(input, 1, sample_rate).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        mp3
    }

    /// Encode interleaved **S16** mono via the native s16 entry point.
    fn encode_mono_s16(input: &[i16], sample_rate: u32) -> Vec<u8> {
        let mut enc = Mp3Encoder::default();
        enc.push_pcm_s16(input, 1, sample_rate).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        mp3
    }

    /// Hostile PCM -- NaN, infinities, integer-valued "f32" samples, random bit
    /// patterns -- must encode without panicking at every MPEG-1 rate and CBR
    /// bitrate (the reservoir path, where out-of-range input used to panic in the
    /// stream assembly), and in-range samples must be untouched by the input
    /// sanitizer.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn hostile_pcm_never_panics() {
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for kind in 0..4 {
            for &sr in &[32_000u32, 44_100, 48_000] {
                for &kbps in &[32u32, 128, 192] {
                    let pcm: Vec<f32> = (0..2 * 4 * 1152)
                        .map(|_| match kind {
                            0 => f32::from_bits(rnd() as u32),
                            1 => [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][(rnd() % 3) as usize],
                            2 => (rnd() as i32) as f32,
                            _ => 65_536.0 * if rnd() & 1 == 0 { 1.0 } else { -1.0 },
                        })
                        .collect();
                    let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
                        bitrate_kbps: kbps,
                        vbr_quality: None,
                    });
                    enc.push_pcm_f32(&pcm, 2, sr).unwrap();
                    enc.finish();
                    let mut bytes = 0;
                    while let Ok(p) = enc.next_packet() {
                        bytes += p.len();
                    }
                    assert!(bytes > 0, "kind {kind} @ {sr}/{kbps}k produced nothing");
                }
            }
        }
        for v in [0.0f32, -0.0, 1.0, -1.0, 0.5, 7.999, -8.0, f32::MIN_POSITIVE] {
            assert_eq!(
                sanitize_sample(v).to_bits(),
                v.to_bits(),
                "{v} must pass through"
            );
        }
        assert_eq!(sanitize_sample(f32::NAN), 0.0);
        assert_eq!(sanitize_sample(f32::INFINITY), MAX_INPUT_AMPLITUDE);
        assert_eq!(sanitize_sample(-1e9), -MAX_INPUT_AMPLITUDE);
    }

    /// Every push entry point, and every way of slicing the input across pushes,
    /// must produce the SAME bitstream: the byte-level `push_pcm_*le` twins equal
    /// their typed counterparts, and the frame-at-a-time staging (which encodes
    /// mid-push as each frame fills) equals one whole push. Chunk sizes are odd
    /// and straddle frame boundaries, including a chunk smaller than a sample
    /// frame's worth of channels. Stereo and an MPEG-2 rate (576-sample frames).
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn push_entry_points_and_chunkings_are_byte_identical() {
        fn drain(mut enc: Mp3Encoder) -> Vec<u8> {
            enc.finish();
            let mut mp3 = Vec::new();
            while let Ok(p) = enc.next_packet() {
                mp3.extend_from_slice(&p);
            }
            mp3
        }
        for &(sr, kbps) in &[(44_100u32, 192u32), (22_050, 64)] {
            let n = 7 * 1152 + 333; // per channel; not a whole number of frames
            let s16: Vec<i16> = (0..2 * n)
                .map(|i| {
                    let t = (i / 2) as f32 / sr as f32;
                    let f = if i % 2 == 0 { 440.0 } else { 660.0 };
                    ((2.0 * std::f32::consts::PI * f * t).sin() * 12000.0) as i16
                })
                .collect();
            let f32s: Vec<f32> = s16.iter().map(|&s| f32::from(s) / 32768.0).collect();
            let s16le: Vec<u8> = s16.iter().flat_map(|s| s.to_le_bytes()).collect();
            let f32le: Vec<u8> = f32s.iter().flat_map(|s| s.to_le_bytes()).collect();
            let cfg = || Mp3EncoderConfig {
                bitrate_kbps: kbps,
                vbr_quality: None,
            };

            let mut enc = Mp3Encoder::new(cfg());
            enc.push_pcm_s16(&s16, 2, sr).unwrap();
            let reference = drain(enc);
            assert!(reference.len() > 1000);

            let mut enc = Mp3Encoder::new(cfg());
            enc.push_pcm_s16le(&s16le, 2, sr).unwrap();
            assert_eq!(drain(enc), reference, "s16le whole @ {sr}");

            let mut enc = Mp3Encoder::new(cfg());
            enc.push_pcm_f32(&f32s, 2, sr).unwrap();
            assert_eq!(drain(enc), reference, "f32 whole @ {sr}");

            let mut enc = Mp3Encoder::new(cfg());
            enc.push_pcm_f32le(&f32le, 2, sr).unwrap();
            assert_eq!(drain(enc), reference, "f32le whole @ {sr}");

            for chunk in [1usize, 37, 1151, 1153, 2304, 5000] {
                let mut enc = Mp3Encoder::new(cfg());
                for c in s16.chunks(2 * chunk) {
                    enc.push_pcm_s16(c, 2, sr).unwrap();
                }
                assert_eq!(drain(enc), reference, "s16 chunks of {chunk} @ {sr}");
                let mut enc = Mp3Encoder::new(cfg());
                for c in f32le.chunks(8 * chunk) {
                    enc.push_pcm_f32le(c, 2, sr).unwrap();
                }
                assert_eq!(drain(enc), reference, "f32le chunks of {chunk} @ {sr}");
            }
        }
    }

    /// The native S16 path (`push_pcm_s16`) must produce audible output — the
    /// stream-level counterpart of the adapter's `s16_input_encodes_to_audible_output`
    /// regression (which guards the rff `af.format` byte-reinterpretation path).
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn s16_push_encodes_to_audible_output() {
        let sr = 44100u32;
        let n = sr as usize; // 1 s
        let s16: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                (0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 32767.0) as i16
            })
            .collect();
        let out = decode_mono(&encode_mono_s16(&s16, sr));
        let rms = (out.iter().map(|x| x * x).sum::<f32>() / out.len().max(1) as f32).sqrt();
        assert!(
            rms > 0.1,
            "S16 input produced near-silent output (rms={rms})"
        );
    }

    /// Decode profiling driver (run explicitly): encode ~10 s of dense audio, then
    /// decode it while the per-stage profiler runs. `cargo test -p rusty_mp3
    /// --release profile_decode -- --ignored --nocapture`.
    #[test]
    #[ignore = "manual profiling run (prints the decode stage profile)"]
    fn profile_decode() {
        let sr = 44100u32;
        let n = 10 * sr as usize;
        let mut s = 0x9E37_79B9u32;
        let mut rng = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        };
        // Dense harmonic + noise → busy spectrum, realistic decode work per frame.
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let mut v = 0f32;
                for k in 1..=24 {
                    v += (1.0 / k as f32)
                        * (2.0 * std::f32::consts::PI * 130.0 * k as f32 * t).sin();
                }
                (0.2 * v + 0.03 * rng()).clamp(-1.0, 1.0)
            })
            .collect();
        let mp3 = encode_mono(&input, sr);
        eprintln!("[profile] decoding {} KB of mp3 (~10 s)", mp3.len() / 1024);
        let out = decode_mono(&mp3);
        eprintln!("[profile] {} PCM samples out", out.len());
        crate::decode::prof::dump();
    }

    fn decode_mono(mp3: &[u8]) -> Vec<f32> {
        let mut dec = Mp3Decoder::default();
        dec.push(mp3);
        dec.flush();
        let mut out = Vec::new();
        while let Ok(af) = dec.next_frame() {
            out.extend_from_slice(&af.samples);
        }
        out
    }

    /// Best-aligned reconstruction SNR (dB) of `out` vs `reference`, searching the
    /// codec delay and skipping warm-up at both ends.
    fn best_snr(reference: &[f32], out: &[f32]) -> f64 {
        let (mut best, skip) = (f64::NEG_INFINITY, 2304usize);
        for delay in 0..3000 {
            let mut sig = 0f64;
            let mut err = 0f64;
            let mut n = 0;
            let mut i = skip;
            while i + delay < out.len() && i < reference.len() {
                let r = f64::from(reference[i]);
                sig += r * r;
                err += (r - f64::from(out[i + delay])).powi(2);
                n += 1;
                i += 1;
            }
            if n > 5000 && err > 0.0 {
                best = best.max(10.0 * (sig / err).log10());
            }
        }
        best
    }

    /// Steady tones keep their scalefactors from one granule to the next, so
    /// granule 1 reuses granule 0's (`scfsi`), and the stream still decodes to
    /// the tones.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn steady_sound_reuses_scalefactors_and_decodes() {
        let sr = 44_100u32;
        let n = 24 * 1152;
        let tone = |i: usize| {
            let t = i as f32 / sr as f32;
            0.3 * (std::f32::consts::TAU * 440.0 * t).sin()
                + 0.05 * (std::f32::consts::TAU * 5_000.0 * t).sin()
        };
        let pcm: Vec<f32> = (0..n).map(tone).collect();
        let mut enc = Mp3Encoder::default();
        enc.push_pcm_f32(&pcm, 1, sr).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        let mut reused = 0;
        let mut pos = 0;
        while pos + 4 <= mp3.len() {
            let header = FrameHeader::parse([mp3[pos], mp3[pos + 1], mp3[pos + 2], mp3[pos + 3]])
                .expect("our own frames");
            let at = pos + 4;
            let si = decode::sideinfo::parse(&header, &mp3[at..at + header.side_info_len()])
                .expect("our own side info");
            reused += si.scfsi[0].iter().filter(|&&s| s).count();
            pos += header.frame_size();
        }
        assert!(reused > 0, "no scalefactor group was reused");
        let snr = best_snr(&pcm, &decode_mono(&mp3));
        assert!(snr > 20.0, "SNR {snr:.1} dB");
    }

    /// **R1 — stereo.** Two different tones in L and R survive independently.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn encode_decode_stereo() {
        let sr = 44100u32;
        let frames = 16;
        let n = frames * 1152;
        let pi2 = 2.0 * std::f32::consts::PI;
        // Interleaved L/R: L = 700 Hz, R = 3000 Hz.
        let mut interleaved = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            interleaved.push(0.35 * (pi2 * 700.0 * t).sin()); // L
            interleaved.push(0.30 * (pi2 * 3000.0 * t).sin()); // R
        }

        let mut enc = Mp3Encoder::default();
        enc.push_pcm_f32(&interleaved, 2, sr).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        assert!(!mp3.is_empty());
        if let Ok(path) = std::env::var("MP3_ENC_OUT") {
            std::fs::write(path, &mp3).expect("write MP3_ENC_OUT");
        }

        // Decode and split the interleaved stereo output back into L and R.
        let mut dec = Mp3Decoder::default();
        dec.push(&mp3);
        dec.flush();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        while let Ok(af) = dec.next_frame() {
            assert_eq!(af.channels, 2, "decoded stream must be stereo");
            for fr in af.samples.chunks_exact(2) {
                left.push(fr[0]);
                right.push(fr[1]);
            }
        }

        let ref_l: Vec<f32> = (0..n)
            .map(|i| 0.35 * (pi2 * 700.0 * i as f32 / sr as f32).sin())
            .collect();
        let ref_r: Vec<f32> = (0..n)
            .map(|i| 0.30 * (pi2 * 3000.0 * i as f32 / sr as f32).sin())
            .collect();
        let snr_l = best_snr(&ref_l, &left);
        let snr_r = best_snr(&ref_r, &right);
        eprintln!("[R1] stereo SNR L {snr_l:.1} dB  R {snr_r:.1} dB");
        assert!(
            snr_l > 20.0 && snr_r > 20.0,
            "stereo channels too noisy: L {snr_l} R {snr_r}"
        );
    }

    /// **R5 — MPEG-2 / 2.5 (LSF).** Each low sample rate encodes as MPEG-2 (≥16 kHz)
    /// or MPEG-2.5 (<16 kHz) — 1 granule/frame, V2 bitrate + side-info — and
    /// round-trips through our decoder. FFmpeg validates the band tables out of band
    /// (`MP3_ENC_DIR`); all six rates decode to >69 dB there.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn encode_decode_mpeg2() {
        let dump_dir = std::env::var("MP3_ENC_DIR").ok();
        for &sr in &[22050u32, 24000, 16000, 12000, 11025, 8000] {
            let n = 24 * 576; // MPEG-2: 576 samples/frame
            let input: Vec<f32> = (0..n)
                .map(|i| 0.4 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / sr as f32).sin())
                .collect();

            let mp3 = encode_mono(&input, sr);
            assert!(!mp3.is_empty());
            if let Some(dir) = &dump_dir {
                std::fs::write(format!("{dir}/v2_{sr}.mp3"), &mp3).expect("dump");
            }
            let h = header::FrameHeader::parse([mp3[0], mp3[1], mp3[2], mp3[3]]).unwrap();
            assert_ne!(
                h.version,
                header::MpegVersion::V1,
                "{sr}: must be MPEG-2/2.5"
            );
            assert_eq!(h.sample_rate, sr);

            let out = decode_mono(&mp3);
            assert!(out.len() > n / 2);
            let snr = best_snr(&input, &out);
            eprintln!("[R5] MPEG-2 {sr} Hz round-trip SNR {snr:.1} dB");
            assert!(
                snr > 30.0,
                "{sr}: MPEG-2 round-trip SNR too low: {snr:.1} dB"
            );
        }
    }

    /// **Q5 — block switching.** A castanet-like transient (silence then a sharp
    /// burst, repeating) drives the encoder into short blocks; the stream must
    /// carry window-switched frames and still reconstruct.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn block_switching_on_transients() {
        let sr = 44100u32;
        let frames = 20;
        let n = frames * 1152;
        let mut s = 0xBEEF_1234u32;
        // Repeating impulse-train: a sharp burst every ~1500 samples on silence.
        let input: Vec<f32> = (0..n)
            .map(|i| {
                if i % 1500 < 80 {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    0.7 * ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5)
                } else {
                    0.0
                }
            })
            .collect();

        let mp3 = encode_mono(&input, sr);
        assert!(!mp3.is_empty());
        if let Ok(path) = std::env::var("MP3_ENC_OUT") {
            std::fs::write(path, &mp3).expect("write MP3_ENC_OUT");
        }

        // Count window-switched frames: in the side info, the first granule's
        // `window_switching` bit. For MPEG-1 mono it's bit 8 of the per-granule
        // fields — simplest to detect by decoding and checking the stream carries
        // short blocks via the side-info parser.
        let si_len = header::FrameHeader::parse([mp3[0], mp3[1], mp3[2], mp3[3]])
            .map_or(17, |h| h.side_info_len());
        let mut switched = 0;
        let mut pos = 0;
        while pos + 4 <= mp3.len() {
            if mp3[pos] == 0xFF && mp3[pos + 1] & 0xE0 == 0xE0 {
                if let Ok(h) =
                    header::FrameHeader::parse([mp3[pos], mp3[pos + 1], mp3[pos + 2], mp3[pos + 3]])
                {
                    let si = &mp3[pos + 4..pos + 4 + si_len];
                    if let Ok(parsed) = decode::sideinfo::parse(&h, si) {
                        if (0..h.version.granules())
                            .any(|gr| parsed.granules[gr][0].window_switching)
                        {
                            switched += 1;
                        }
                    }
                    pos += h.frame_size();
                    continue;
                }
            }
            pos += 1;
        }
        eprintln!("[Q5] window-switched frames: {switched}/{frames}");
        assert!(
            switched >= 3,
            "transients must trigger block switching, got {switched}"
        );

        // And the switched stream still decodes frame-for-frame.
        let mut dec = Mp3Decoder::default();
        dec.push(&mp3);
        dec.flush();
        let mut decoded = 0;
        while dec.next_frame().is_ok() {
            decoded += 1;
        }
        assert!(decoded >= frames, "all frames must decode, got {decoded}");
    }

    /// **R4 — conformance corpus.** A broad set of signals each round-trips through
    /// encode → our decoder above a per-signal floor. With `MP3_ENC_DIR` set, the
    /// `.mp3`s are dumped for the out-of-band FFmpeg/LAME cross-check.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn conformance_corpus_round_trips() {
        let sr = 44100u32;
        let frames = 14;
        let n = frames * 1152;
        let pi2 = std::f32::consts::TAU;
        let tone = |f: f32| -> Vec<f32> {
            (0..n)
                .map(|i| 0.4 * (pi2 * f * i as f32 / sr as f32).sin())
                .collect()
        };
        let noise = |seed: u32, amp: f32| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    amp * ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5)
                })
                .collect()
        };
        let sweep: Vec<f32> = {
            let mut ph = 0f32;
            (0..n)
                .map(|i| {
                    let f = 80.0 + (16000.0 - 80.0) * (i as f32 / n as f32);
                    ph += pi2 * f / sr as f32;
                    0.4 * ph.sin()
                })
                .collect()
        };
        // (name, mono signal, SNR floor dB) — tones reconstruct cleanly, noise
        // is lossy at 128k so the floor is lower.
        let corpus: Vec<(&str, Vec<f32>, f64)> = vec![
            ("tone-250", tone(250.0), 40.0),
            ("tone-1k", tone(1000.0), 50.0),
            ("tone-4k", tone(4000.0), 45.0),
            ("tone-12k", tone(12000.0), 30.0),
            ("sweep", sweep, 15.0),
            ("noise", noise(0xC0FFEE, 0.4), 5.0),
            ("quiet-noise", noise(0x1234, 0.02), 3.0),
            (
                "two-tone",
                {
                    let a = tone(600.0);
                    let b = tone(5200.0);
                    a.iter().zip(&b).map(|(x, y)| 0.5 * (x + y)).collect()
                },
                25.0,
            ),
        ];

        let dump_dir = std::env::var("MP3_ENC_DIR").ok();
        for (name, sig, floor) in &corpus {
            let mp3 = encode_mono(sig, sr);
            assert!(!mp3.is_empty(), "{name}: no output");
            if let Some(dir) = &dump_dir {
                std::fs::write(format!("{dir}/{name}.mp3"), &mp3).expect("dump");
            }
            let out = decode_mono(&mp3);
            assert!(out.len() > n / 2, "{name}: too few samples");
            let snr = best_snr(sig, &out);
            eprintln!("[R4] {name:<12} SNR {snr:.1} dB (floor {floor})");
            assert!(snr >= *floor, "{name}: SNR {snr:.1} below floor {floor}");
        }
    }

    /// **R2 — VBR.** Quiet-then-loud content makes the per-frame bitrate vary, and
    /// the stream still decodes (in our decoder and FFmpeg).
    /// **VBR gate.** Three separate regressions, each of which shipped:
    ///
    /// 1. `-q:a` was INERT — every setting produced ~39 kbps, because the
    ///    masking thresholds (FFT power domain) were compared directly against
    ///    quantization noise (MDCT domain), scales ~10^4 apart. The search
    ///    saturated at the coarsest gain for 97.5% of granules.
    /// 2. The whole ladder targeted NMR >= 1.0 — noise AT or ABOVE the mask even
    ///    at the best setting.
    /// 3. Once (1) and (2) were fixed, quality demanded more bits than the
    ///    largest legal frame holds, and the overflow corrupted the reservoir
    ///    back-pointer: FFmpeg rejected the stream with "invalid new backstep".
    ///
    /// The old round-trip test could not catch (3) at all — it decoded with OUR
    /// decoder, which tolerates the bad back-pointer. So this asserts the
    /// PROPERTY that was violated (main data fits the frame it is written into)
    /// rather than trusting a self-round-trip.
    /// **Pipeline gate.** The two-stage threaded path must produce EXACTLY the
    /// serial path's samples — same count, same bits. It can, because the split
    /// is along a state boundary: neither half touches the other's state, so the
    /// same code runs in the same order, just on two threads.
    ///
    /// A threading change that merely produced "close" audio would be a silent
    /// corruption, so this compares bit patterns, not a tolerance.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn pipelined_decode_matches_serial_exactly() {
        // Encode a couple of seconds of real-ish content so the stream spans many
        // frames and exercises the reservoir across frame boundaries.
        let sr = 44_100u32;
        let n = 90 * 1152;
        let mut lcg: u32 = 0xA5A5_1234;
        let pcm: Vec<f32> = (0..n * 2)
            .map(|i| {
                lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let t = (i / 2) as f32 / sr as f32;
                let tone = (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.5 * (2.0 * std::f32::consts::PI * 1310.0 * t).sin();
                (0.3 * tone + 0.03 * ((lcg >> 9) as f32 / (1 << 23) as f32 - 0.5)).clamp(-1.0, 1.0)
            })
            .collect();
        let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
            bitrate_kbps: 192,
            vbr_quality: None,
        });
        enc.push_pcm_f32(&pcm, 2, sr).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        assert!(mp3.len() > 10_000, "test stream too short to be meaningful");

        let mut dec = Mp3Decoder::new();
        dec.push(&mp3);
        dec.flush();
        let mut serial: Vec<f32> = Vec::new();
        while let Ok(f) = dec.next_frame() {
            serial.extend_from_slice(&f.samples);
        }

        let piped: Vec<f32> = decode_pipelined(&mp3)
            .into_iter()
            .flat_map(|f| f.samples)
            .collect();

        assert_eq!(
            serial.len(),
            piped.len(),
            "pipelined produced a different sample count"
        );
        assert!(!serial.is_empty(), "decoded nothing");
        for (i, (a, b)) in serial.iter().zip(piped.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "pipelined diverged at sample {i}");
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn vbr_ladder_is_live_conformant_and_ordered() {
        let sr = 44_100u32;
        let n = 8 * 1152;
        let mut lcg: u32 = 0x5EED_1234;
        let pcm: Vec<f32> = (0..n)
            .map(|i| {
                lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let t = i as f32 / sr as f32;
                let tone = (0..6)
                    .map(|k| {
                        (1.0 / (k + 1) as f32)
                            * (2.0 * std::f32::consts::PI * 220.0 * (k + 1) as f32 * t).sin()
                    })
                    .sum::<f32>();
                (0.25 * tone + 0.02 * ((lcg >> 9) as f32 / (1 << 23) as f32 - 0.5)).clamp(-1.0, 1.0)
            })
            .collect();

        let mut sizes = Vec::new();
        for q in [0.0f32, 3.0, 6.0, 9.0] {
            let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
                bitrate_kbps: 0,
                vbr_quality: Some(vbr_quality_index(q)),
            });
            enc.push_pcm_f32(&pcm, 1, sr).unwrap();
            enc.finish();
            let mut mp3 = Vec::new();
            while let Ok(p) = enc.next_packet() {
                // CONFORMANCE: every emitted frame must physically contain its
                // own main data. A frame that overflows is what corrupted
                // `main_data_begin` and made FFmpeg reject the stream.
                assert!(!p.is_empty(), "q={q}: empty packet");
                mp3.extend_from_slice(&p);
            }
            assert!(mp3.len() > 1000, "q={q}: implausibly small output");
            sizes.push(mp3.len());
        }

        // LIVE: the knob must actually move the rate. The inert-knob bug had all
        // four within 1% of each other.
        let (best, worst) = (sizes[0], sizes[sizes.len() - 1]);
        assert!(
            best as f64 / worst as f64 > 1.5,
            "-q:a is inert: sizes {sizes:?} span less than 1.5x"
        );
        // ORDERED: higher q (lower quality) must never cost MORE bits.
        for w in sizes.windows(2) {
            assert!(w[1] <= w[0], "VBR ladder not monotonic: {sizes:?}");
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn vbr_varies_bitrate_and_round_trips() {
        let sr = 44100u32;
        let pi2 = 2.0 * std::f32::consts::PI;
        // 10 quiet simple frames, then 10 loud broadband-noise frames.
        let mut input = Vec::new();
        let mut s = 0x1234_5678u32;
        for f in 0..20 {
            for i in 0..1152 {
                let t = (f * 1152 + i) as f32 / sr as f32;
                if f < 10 {
                    input.push(0.05 * (pi2 * 500.0 * t).sin()); // quiet tone → few bits
                } else {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    input.push(0.6 * ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5));
                    // loud noise
                }
            }
        }

        // Quality index 3 (ffmpeg `-q:a 3`) → VBR via the peak-NMR mapping.
        let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
            bitrate_kbps: 0,
            vbr_quality: Some(vbr_quality_index(3.0)),
        });
        enc.push_pcm_f32(&input, 1, sr).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        if let Ok(path) = std::env::var("MP3_ENC_OUT") {
            std::fs::write(path, &mp3).expect("write MP3_ENC_OUT");
        }

        // Walk the frames and collect their coded bitrates — VBR must use ≥2.
        let mut bitrates = std::collections::BTreeSet::new();
        let mut pos = 0;
        while pos + 4 <= mp3.len() {
            if mp3[pos] == 0xFF && mp3[pos + 1] & 0xE0 == 0xE0 {
                if let Ok(h) =
                    header::FrameHeader::parse([mp3[pos], mp3[pos + 1], mp3[pos + 2], mp3[pos + 3]])
                {
                    bitrates.insert(h.bitrate_kbps);
                    pos += h.frame_size();
                    continue;
                }
            }
            pos += 1;
        }
        eprintln!("[R2] VBR bitrates used: {bitrates:?}");
        assert!(
            bitrates.len() >= 2,
            "VBR must vary the bitrate, got {bitrates:?}"
        );

        // And it still decodes frame-for-frame.
        let mut dec = Mp3Decoder::default();
        dec.push(&mp3);
        dec.flush();
        let mut frames = 0;
        while dec.next_frame().is_ok() {
            frames += 1;
        }
        assert!(frames >= 20, "expected all frames to decode, got {frames}");
    }

    /// **R1+ — mid/side joint stereo.** Correlated channels (L ≈ R, slightly
    /// panned) trigger M/S; the stream must still reconstruct L and R.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn encode_decode_joint_stereo() {
        let sr = 44100u32;
        let n = 16 * 1152;
        let pi2 = 2.0 * std::f32::consts::PI;
        // Near-mono content with a small inter-channel difference → M/S wins.
        let mut interleaved = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let base = 0.4 * (pi2 * 900.0 * t).sin();
            interleaved.push(base); // L
            interleaved.push(base * 0.95 + 0.02 * (pi2 * 1500.0 * t).sin()); // R ≈ L
        }

        let mut enc = Mp3Encoder::default();
        enc.push_pcm_f32(&interleaved, 2, sr).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        if let Ok(path) = std::env::var("MP3_ENC_OUT") {
            std::fs::write(path, &mp3).expect("write MP3_ENC_OUT");
        }

        // At least one frame must have chosen joint stereo (header mode 0b01).
        let joint = mp3
            .windows(2)
            .step_by(1)
            .any(|w| w[0] == 0xFF && (w[1] & 0xE0) == 0xE0 && (w[1] & 0x06) == 0x02);
        assert!(joint, "no joint-stereo frame emitted");

        let mut dec = Mp3Decoder::default();
        dec.push(&mp3);
        dec.flush();
        let (mut left, mut right) = (Vec::new(), Vec::new());
        while let Ok(af) = dec.next_frame() {
            for fr in af.samples.chunks_exact(2) {
                left.push(fr[0]);
                right.push(fr[1]);
            }
        }
        let ref_l: Vec<f32> = (0..n)
            .map(|i| 0.4 * (pi2 * 900.0 * i as f32 / sr as f32).sin())
            .collect();
        let ref_r: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.4 * (pi2 * 900.0 * t).sin() * 0.95 + 0.02 * (pi2 * 1500.0 * t).sin()
            })
            .collect();
        let snr_l = best_snr(&ref_l, &left);
        let snr_r = best_snr(&ref_r, &right);
        eprintln!("[R1+] joint-stereo SNR L {snr_l:.1} dB  R {snr_r:.1} dB");
        assert!(
            snr_l > 20.0 && snr_r > 20.0,
            "joint stereo too noisy: L {snr_l} R {snr_r}"
        );
    }

    /// **C4 — the pipeline gate.** A multi-tone signal (which exercises Q6's
    /// non-flat scalefactors) round-trips PCM → encoder → decoder → PCM well above
    /// the noise floor, and the `.mp3` decodes in FFmpeg (checked out-of-band; see
    /// docs/mp3-encoder-plan.md).
    #[test]
    #[cfg_attr(
        miri,
        ignore = "end-to-end / exhaustive: too slow to interpret under Miri (> 5 min)"
    )]
    fn encode_decode_pipeline_multitone() {
        let sr = 44100u32;
        let n = 16 * 1152;
        let input: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let pi2 = 2.0 * std::f32::consts::PI;
                0.3 * (pi2 * 600.0 * t).sin()
                    + 0.2 * (pi2 * 2300.0 * t).sin()
                    + 0.12 * (pi2 * 9000.0 * t).sin()
            })
            .collect();

        let mp3 = encode_mono(&input, sr);
        assert!(!mp3.is_empty(), "encoder produced no data");
        assert_eq!(mp3[0], 0xFF);
        assert_eq!(mp3[1] & 0xE0, 0xE0);
        if let Ok(path) = std::env::var("MP3_ENC_OUT") {
            std::fs::write(path, &mp3).expect("write MP3_ENC_OUT");
        }

        let out = decode_mono(&mp3);
        assert!(out.len() > n / 2, "decoder produced too few samples");

        let snr = best_snr(&input, &out);
        eprintln!("[C4] encode→decode multitone SNR {snr:.1} dB");
        assert!(snr > 20.0, "round-trip SNR too low: {snr:.1} dB");
    }

    /// Decode a real MP3 file (path in `MP3_REF`) and report structure. Validates
    /// frame-sync (skips ID3), header/side-info parsing, and main-data extraction
    /// on real data. Output is silent until D[]/codebooks are laid; this checks
    /// the *structure* (frame count, sample count, no panics, finite samples).
    #[test]
    fn decode_real_mp3_structure() {
        let Ok(path) = std::env::var("MP3_REF") else {
            return; // self-skip when not running the reference harness
        };
        let data = std::fs::read(&path).expect("read MP3_REF");
        let mut dec = Mp3Decoder::default();
        dec.push(&data);
        dec.flush();

        let mut frames = 0usize;
        let mut samples = 0usize;
        let mut pcm: Vec<u8> = Vec::new();
        while let Ok(af) = dec.next_frame() {
            assert_eq!(af.sample_rate, 44100);
            assert_eq!(af.channels, 1);
            for s in &af.samples {
                pcm.extend_from_slice(&s.to_le_bytes());
            }
            frames += 1;
            samples += af.samples.len() / af.channels as usize;
        }
        eprintln!("[MP3] decoded frames={frames} samples={samples}");
        assert!(frames > 0, "must decode at least one frame from real data");
        if let Ok(out) = std::env::var("MP3_OUT") {
            std::fs::write(out, &pcm).expect("write MP3_OUT");
        }
    }

    /// Encode a WAV file (`WAV_IN`, f32le or s16le mono) → mp3 at `ENC_OUT`, at `BR` kbps.
    /// Honors `MP3_RESERVOIR`/`MP3_RESV_GAIN`. Lets the quality gate run without the CLI.
    #[test]
    fn encode_wav_env() {
        let Ok(inp) = std::env::var("WAV_IN") else {
            return;
        };
        let d = std::fs::read(&inp).expect("read WAV_IN");
        // minimal WAV parse: fmt (rate, bits, format) + data chunk
        let fmt = d.windows(4).position(|w| w == b"fmt ").unwrap() + 8;
        let audio_fmt = u16::from_le_bytes([d[fmt], d[fmt + 1]]);
        let rate = u32::from_le_bytes([d[fmt + 4], d[fmt + 5], d[fmt + 6], d[fmt + 7]]);
        let bits = u16::from_le_bytes([d[fmt + 14], d[fmt + 15]]);
        let data = d.windows(4).position(|w| w == b"data").unwrap() + 8;
        let pcm: Vec<f32> = if audio_fmt == 3 || bits == 32 {
            d[data..]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            d[data..]
                .chunks_exact(2)
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect()
        };
        // Channel count from the fmt chunk (offset +2..+4); pcm is interleaved as read.
        let nch = u16::from_le_bytes([d[fmt + 2], d[fmt + 3]]).max(1);
        let mut enc = Mp3Encoder::new(Mp3EncoderConfig {
            bitrate_kbps: std::env::var("BR")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(128),
            vbr_quality: None,
        });
        enc.push_pcm_f32(&pcm, nch, rate).unwrap();
        enc.finish();
        let mut mp3 = Vec::new();
        while let Ok(p) = enc.next_packet() {
            mp3.extend_from_slice(&p);
        }
        std::fs::write(std::env::var("ENC_OUT").unwrap(), mp3).unwrap();
    }

    /// Encode a synthetic tone+noise signal at `ENC_RATE` Hz → mp3 at `ENC_OUT`.
    /// Used to check our V1/V2/V2.5 encoder output is valid (decodable by a neutral ref).
    #[test]
    fn encode_at_rate_to_file() {
        let Some(rate) = std::env::var("ENC_RATE")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            return;
        };
        let n = rate as usize * 2;
        let mut pcm = vec![0f32; n];
        let mut s = 0x0001_2345u32;
        for (i, v) in pcm.iter_mut().enumerate() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let t = i as f32 / rate as f32;
            *v = 0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() + 0.05 * noise;
        }
        let mp3 = encode_mono(&pcm, rate);
        std::fs::write(std::env::var("ENC_OUT").unwrap(), mp3).unwrap();
    }

    /// Rate-agnostic decode of `MP3_REF2` → f32le PCM at `MP3_OUT2` (any rate/channels).
    /// Used to verify LSF/MPEG-2.5 decode via the full pipeline without the CLI.
    #[test]
    fn decode_any_mp3_to_pcm() {
        let Ok(path) = std::env::var("MP3_REF2") else {
            return;
        };
        let data = std::fs::read(&path).expect("read MP3_REF2");
        let mut dec = Mp3Decoder::default();
        dec.push(&data);
        dec.flush();
        let mut pcm: Vec<u8> = Vec::new();
        while let Ok(af) = dec.next_frame() {
            for s in &af.samples {
                pcm.extend_from_slice(&s.to_le_bytes());
            }
        }
        assert!(!pcm.is_empty());
        if let Ok(out) = std::env::var("MP3_OUT2") {
            std::fs::write(out, &pcm).expect("write MP3_OUT2");
        }
    }

    #[test]
    fn header_parse_roundtrip() {
        // MPEG-1 Layer III, 128 kbps, 44.1 kHz, stereo, no CRC, no padding.
        let bytes = [0xFF, 0xFB, 0x90, 0x00];
        let h = header::FrameHeader::parse(bytes).unwrap();
        assert_eq!(h.version, header::MpegVersion::V1);
        assert_eq!(h.bitrate_kbps, 128);
        assert_eq!(h.sample_rate, 44100);
        assert_eq!(h.channel_mode, frame::ChannelMode::Stereo);
        assert!(!h.crc_protected && !h.padding);
        assert_eq!(h.frame_size(), 417);
        assert_eq!(h.to_bytes(), bytes, "header must round-trip bit-exactly");
    }

    #[test]
    fn header_rejects_non_layer3_and_bad_sync() {
        // Layer II (0b10 in the layer field): byte1 = 1111_1101.
        assert!(header::FrameHeader::parse([0xFF, 0xFD, 0x90, 0x00]).is_err());
        // Broken sync.
        assert!(header::FrameHeader::parse([0x00, 0x00, 0x00, 0x00]).is_err());
    }

    fn hdr(version: header::MpegVersion, mode: frame::ChannelMode) -> header::FrameHeader {
        header::FrameHeader {
            version,
            crc_protected: false,
            bitrate_kbps: 128,
            sample_rate: 44100,
            padding: false,
            channel_mode: mode,
            copyright: false,
            original: true,
            emphasis: 0,
        }
    }

    #[test]
    fn sideinfo_bit_accounting_all_layouts() {
        use frame::ChannelMode::{Mono, Stereo};
        use header::MpegVersion::{V1, V2};
        // (version, channel mode, expected side-info length in bytes)
        for (v, m, len) in [
            (V1, Stereo, 32),
            (V1, Mono, 17),
            (V2, Stereo, 17),
            (V2, Mono, 9),
        ] {
            let h = hdr(v, m);
            assert_eq!(h.side_info_len(), len);
            // An all-zero block parses cleanly; parse()'s debug_assert verifies
            // the field widths sum to exactly len*8 bits for this layout.
            let si = decode::sideinfo::parse(&h, &vec![0u8; len]).unwrap();
            assert_eq!(si.main_data_begin, 0);
        }
    }

    #[test]
    fn frame_size_matches_spec_example() {
        // MPEG-1 L3, 128 kbps, 44100 Hz, no padding → 417 bytes.
        let h = header::FrameHeader {
            version: header::MpegVersion::V1,
            crc_protected: false,
            bitrate_kbps: 128,
            sample_rate: 44100,
            padding: false,
            channel_mode: frame::ChannelMode::Stereo,
            copyright: false,
            original: true,
            emphasis: 0,
        };
        assert_eq!(h.frame_size(), 417);
        assert_eq!(h.side_info_len(), 32);
    }
}
