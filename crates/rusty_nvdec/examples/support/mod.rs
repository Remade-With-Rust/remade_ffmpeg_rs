//! What the examples share: cutting a file into packets, and a hash.
//!
//! Files: `.264`/`.h264`/`.avc`/`.jsv` and `.265`/`.h265`/`.hevc` Annex B
//! streams, cut into access units (a field picture is a packet of its own);
//! `.m1v`, `.m2v`, `.m4v` and `.vc1` elementary streams, cut likewise; `.ivf`
//! for VP8, VP9 and AV1, whose frames are the packets.

#![allow(dead_code)]

use std::ops::Range;

use rusty_nvdec::Codec;

/// One packet: a range of the file, and its timestamp.
pub type Packet = (Range<usize>, Option<i64>);

/// A stream cut into packets.
pub struct Stream {
    pub codec: Codec,
    pub data: Vec<u8>,
    pub packets: Vec<Packet>,
}

impl Stream {
    /// Reads and cuts a file.
    pub fn open(path: &str) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Self::parse(path, data)
    }

    /// Cuts bytes read from a file called `path`.
    pub fn parse(path: &str, data: Vec<u8>) -> Result<Self, String> {
        let extension = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        let (codec, packets) = if data.starts_with(b"DKIF") {
            ivf(&data)?
        } else {
            let codec = match extension.as_str() {
                "264" | "h264" | "avc" | "jsv" => Codec::H264,
                "265" | "h265" | "hevc" => Codec::Hevc,
                "m1v" => Codec::Mpeg1,
                "m2v" => Codec::Mpeg2,
                "m4v" => Codec::Mpeg4,
                "vc1" => Codec::Vc1,
                _ => {
                    return Err(format!(
                        "{path}: not a .264, .265, .m1v, .m2v, .m4v, .vc1 or .ivf file"
                    ))
                }
            };
            let packets = match codec {
                Codec::H264 | Codec::Hevc => access_units(&data, codec),
                _ => pictures(&data, codec),
            };
            (codec, packets)
        };
        Ok(Self {
            codec,
            data,
            packets,
        })
    }

    /// Cuts the same bytes into pieces of `size` bytes without timestamps
    /// instead (streams with start codes only).
    pub fn rechunk(&mut self, size: usize) {
        let len = self.data.len();
        self.packets = (0..len)
            .step_by(size.max(1))
            .map(|at| (at..(at + size).min(len), None))
            .collect();
    }

    /// Rewrites the temporal units of an AV1 stream in the length-delimited
    /// format: every OBU without a size of its own, all in one frame unit.
    pub fn rewrite_as_annex_b(&mut self) -> Result<(), String> {
        if self.codec != Codec::Av1 {
            return Err("only AV1 has a length-delimited format".into());
        }
        let mut out = Vec::new();
        for (range, _) in &mut self.packets {
            let mut unit = &self.data[range.clone()];
            let mut frame = Vec::new();
            while let Some((&header, rest)) = unit.split_first() {
                let extension = usize::from(header >> 2 & 1);
                if header & 2 == 0 || rest.len() < extension {
                    return Err("an OBU without a size".into());
                }
                let (extension, mut rest) = rest.split_at(extension);
                let mut size = 0;
                for i in 0.. {
                    let (&byte, after) = rest.split_first().ok_or("a damaged OBU size")?;
                    rest = after;
                    size |= usize::from(byte & 0x7f) << (7 * i);
                    if byte & 0x80 == 0 {
                        break;
                    }
                }
                let payload = rest.get(..size).ok_or("an OBU that is cut short")?;
                leb128(&mut frame, 1 + extension.len() + size);
                frame.push(header & !2);
                frame.extend_from_slice(extension);
                frame.extend_from_slice(payload);
                unit = &rest[size..];
            }
            let mut sized = Vec::new();
            leb128(&mut sized, frame.len());
            let start = out.len();
            leb128(&mut out, sized.len() + frame.len());
            out.extend(sized);
            out.extend(frame);
            *range = start..out.len();
        }
        self.data = out;
        Ok(())
    }
}

fn leb128(out: &mut Vec<u8>, mut value: usize) {
    while value > 0x7f {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn ivf(data: &[u8]) -> Result<(Codec, Vec<Packet>), String> {
    let codec = match data.get(8..12) {
        Some(b"VP90") => Codec::Vp9,
        Some(b"AV01") => Codec::Av1,
        Some(b"VP80") => Codec::Vp8,
        _ => return Err("an IVF file that is not VP8, VP9 or AV1".into()),
    };
    let mut packets = Vec::new();
    let mut at = usize::from(u16::from_le_bytes([data[6], data[7]]));
    while let Some(header) = data.get(at..at + 12) {
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let mut pts = [0; 8];
        pts.copy_from_slice(&header[4..]);
        let end = (at + 12).saturating_add(size).min(data.len());
        packets.push((at + 12..end, Some(i64::from_le_bytes(pts))));
        at = end;
    }
    Ok((codec, packets))
}

/// Cuts an Annex B stream in front of every picture. Timestamps count the
/// packets.
fn access_units(data: &[u8], codec: Codec) -> Vec<Packet> {
    // Where each picture's first NAL unit starts, its start code included.
    let mut cuts = vec![0];
    let mut have_slice = false;
    let mut at = 0;
    while let Some(offset) = data[at..].windows(3).position(|w| w == [0, 0, 1]) {
        let start = at + offset;
        let nal = &data[start + 3..];
        at = start + 3;
        let Some(&first) = nal.first() else { break };
        let (slice, starts_picture, starts_unit) = if codec == Codec::H264 {
            let kind = first & 31;
            let slice = matches!(kind, 1 | 2 | 5);
            // `first_mb_in_slice` is 0: its code is a single one bit.
            let zero = nal.get(1).is_some_and(|b| b & 0x80 != 0);
            (slice, slice && zero, matches!(kind, 6..=9 | 14..=18))
        } else {
            let kind = first >> 1 & 63;
            // `first_slice_segment_in_pic_flag`, after the 2-byte header.
            let zero = nal.get(2).is_some_and(|b| b & 0x80 != 0);
            let slice = kind < 32;
            let unit = matches!(kind, 32..=35 | 39 | 41..=44 | 48..=55);
            (slice, slice && zero, unit)
        };
        if have_slice && (starts_picture || starts_unit) {
            // The zero byte in front of a 4-byte start code goes with it.
            let zero = usize::from(start > 0 && data[start - 1] == 0);
            cuts.push(start - zero);
            have_slice = false;
        }
        have_slice |= slice;
    }
    cuts.push(data.len());
    between(&cuts)
}

/// The packets between these places.
fn between(cuts: &[usize]) -> Vec<Packet> {
    cuts.windows(2)
        .enumerate()
        .map(|(i, w)| (w[0]..w[1], Some(i as i64)))
        .collect()
}

/// Cuts an MPEG or VC-1 elementary stream in front of every picture and the
/// headers before it.
fn pictures(data: &[u8], codec: Codec) -> Vec<Packet> {
    let mut cuts = vec![0];
    let mut have_picture = false;
    for at in 0..data.len().saturating_sub(3) {
        if data[at..at + 3] != [0, 0, 1] {
            continue;
        }
        let code = data[at + 3];
        let (picture, header) = match codec {
            // VOP; visual objects, their layers and groups of VOPs.
            Codec::Mpeg4 => (code == 0xb6, matches!(code, 0..=0x2f | 0xb0 | 0xb3 | 0xb5)),
            // Frame; entry point and sequence. A second field stays with its
            // frame.
            Codec::Vc1 => (code == 0x0d, matches!(code, 0x0e | 0x0f)),
            // Picture; sequence and group of pictures.
            _ => (code == 0, matches!(code, 0xb3 | 0xb8)),
        };
        if have_picture && (picture || header) {
            cuts.push(at);
            have_picture = false;
        }
        have_picture |= picture;
    }
    cuts.push(data.len());
    between(&cuts)
}

/// 64 bits to tell frames apart, not to secure anything. It takes 32 bytes at
/// a time, eight in each of four lanes. No step loses anything of a lane, so
/// data that differ in a single byte never have the same hash.
pub fn hash(seed: u64, data: &[u8]) -> u64 {
    // Odd: the multiplication can be undone.
    const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |lane: u64, word: u64| (lane ^ word).wrapping_mul(FACTOR).rotate_left(31);
    let mut lanes = [0, 1, 2, 3].map(|i| mix(seed, i));
    let mut take = |chunk: &[u8; 32]| {
        for (lane, word) in lanes.iter_mut().zip(chunk.chunks_exact(8)) {
            let word = word.iter().rev().fold(0, |w, &b| w << 8 | u64::from(b));
            *lane = mix(*lane, word);
        }
    };
    let mut rest = data;
    while let Some((chunk, after)) = rest.split_first_chunk() {
        take(chunk);
        rest = after;
    }
    let mut last = [0; 32];
    last[..rest.len()].copy_from_slice(rest);
    take(&last);
    lanes.into_iter().fold(data.len() as u64, mix)
}

/// The start value of [`hash`].
pub const HASH_START: u64 = 0xcbf2_9ce4_8422_2325;
