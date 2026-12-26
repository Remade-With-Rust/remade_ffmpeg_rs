//! [`rusty_nvdec`] as an rff [`Decoder`].

use rff_codec::{CodecParams, Decoder};
use rff_core::{CodecId, Error, Frame, Packet, PixelFormat, Result, VideoFrame};
use rusty_nvdec::{Codec, Config, FrameRef, PixelFormat as NvFormat};

use super::HardwareCodec;

/// How many frames stay in the GPU while packets keep coming. Taking a frame
/// waits until it is decoded, so taking each at once would leave the GPU idle
/// between packets. Below the crate's limit of 8, where it takes no more
/// packets.
const IN_FLIGHT: usize = 4;

pub(super) struct NvdecDecoder {
    name: &'static str,
    inner: rusty_nvdec::Decoder,
    /// Parameter sets from the container, to go in front of the first packet.
    headers: Vec<u8>,
    /// Whether every packet so far had a timestamp. The driver invents one
    /// for a packet that has none, in units of its own.
    timed: bool,
    /// Frames taken early, to make room for a packet.
    ready: std::collections::VecDeque<Frame>,
    /// The last packet was sent.
    ended: bool,
    /// What went wrong while flushing, which cannot report it.
    failed: Option<Error>,
}

fn explain(name: &str, e: &rusty_nvdec::Error) -> Error {
    match e {
        rusty_nvdec::Error::InvalidStream { .. } => Error::InvalidData(format!("{name}: {e}")),
        _ => Error::Unsupported(format!("{name}: {e}")),
    }
}

impl NvdecDecoder {
    /// Loads the driver and makes a decoder on the first GPU.
    pub(super) fn open(known: HardwareCodec, params: &CodecParams) -> Result<Self> {
        let codec = match known.codec {
            CodecId::H264 => Codec::H264,
            CodecId::Hevc => Codec::Hevc,
            CodecId::Avif => Codec::Av1,
            CodecId::Vp9 => Codec::Vp9,
            CodecId::Vp8 => Codec::Vp8,
            CodecId::Mpeg2Video => Codec::Mpeg2,
            CodecId::Mpeg1Video => Codec::Mpeg1,
            other => return Err(Error::DecoderNotFound(other)),
        };
        let inner =
            rusty_nvdec::Decoder::new(&Config::new(codec)).map_err(|e| explain(known.name, &e))?;
        Ok(Self {
            name: known.name,
            inner,
            headers: start_code_headers(&params.extradata),
            timed: true,
            ready: std::collections::VecDeque::new(),
            ended: false,
            failed: None,
        })
    }

    /// The next frame in display order, waiting for the GPU to finish it.
    fn take(&mut self) -> Result<Option<Frame>> {
        let rgb = self
            .inner
            .format()
            .is_some_and(|f| f.matrix_coefficients == 0);
        let timed = self.timed;
        self.inner
            .receive_frame_with(|frame| to_rff(frame, rgb, timed))
            .map_err(|e| explain(self.name, &e))?
            .transpose()
    }
}

/// The container's headers if they are a byte stream with start codes. The
/// records of MP4 and Matroska are not: their demuxers put the parameter sets
/// into the packets.
fn start_code_headers(extradata: &[u8]) -> Vec<u8> {
    if extradata.starts_with(&[0, 0, 1]) || extradata.starts_with(&[0, 0, 0, 1]) {
        extradata.to_vec()
    } else {
        Vec::new()
    }
}

impl Decoder for NvdecDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let joined;
        let data = if self.headers.is_empty() {
            &packet.data
        } else {
            let mut headers = std::mem::take(&mut self.headers);
            headers.extend_from_slice(&packet.data);
            joined = headers;
            &joined
        };
        self.timed &= packet.pts.is_some();
        loop {
            match self.inner.send_packet(data, packet.pts) {
                Err(rusty_nvdec::Error::QueueFull) => match self.take()? {
                    Some(frame) => self.ready.push_back(frame),
                    None => return Err(explain(self.name, &rusty_nvdec::Error::QueueFull)),
                },
                other => return other.map_err(|e| explain(self.name, &e)),
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(frame) = self.ready.pop_front() {
            return Ok(frame);
        }
        if self.ended || self.inner.queued_frames() > IN_FLIGHT {
            if let Some(frame) = self.take()? {
                return Ok(frame);
            }
        }
        match self.failed.take() {
            Some(e) => Err(e),
            None if self.ended => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) {
        if !self.ended {
            self.ended = true;
            self.failed = self.inner.finish().err().map(|e| explain(self.name, &e));
        }
    }
}

/// Copies a decoded picture into rff's planar layout.
fn to_rff(frame: FrameRef<'_>, rgb: bool, timed: bool) -> Result<Frame> {
    let info = frame.info();
    let planes: Vec<&[u8]> = (0..info.format.planes())
        .filter_map(|i| frame.plane(i))
        .collect();
    let format = match info.format {
        NvFormat::Nv12 => PixelFormat::Yuv420p,
        NvFormat::P010 => PixelFormat::Yuv420p10,
        NvFormat::P012 => PixelFormat::Yuv420p12,
        NvFormat::Yuv444 => PixelFormat::Yuv444p,
        NvFormat::Yuv444P10 => PixelFormat::Yuv444p10,
        NvFormat::Yuv444P12 => PixelFormat::Yuv444p12,
        _ => return Err(Error::unsupported("NVDEC: an unknown pixel layout")),
    };
    if rgb && planes.len() == 3 {
        return Err(Error::unsupported(
            "NVDEC: this stream holds RGB; decode it in software",
        ));
    }
    let shift = match info.format.bit_depth() {
        8 => None,
        depth => Some(16 - u32::from(depth)),
    };
    let (planes, strides) = planar(&planes, info.stride(), info.width as usize, shift);
    Ok(Frame::Video(VideoFrame {
        width: info.width,
        height: info.height,
        format,
        planes,
        strides,
        pts: timed.then_some(info.timestamp),
    }))
}

/// Splits interleaved chroma and, for samples of 16 bits, moves their value
/// down from the high bits, by `shift`. Every plane given has rows of `stride`
/// bytes. Returns tightly packed planes and their strides.
fn planar(
    planes: &[&[u8]],
    stride: usize,
    width: usize,
    shift: Option<u32>,
) -> (Vec<Vec<u8>>, Vec<usize>) {
    let bytes = if shift.is_some() { 2 } else { 1 };
    // With interleaved chroma the rows of an odd width are one sample longer
    // than the picture, to hold the last pair.
    let cut = |plane: &[u8]| -> Vec<u8> {
        let row = width * bytes;
        let mut out = if row == stride {
            plane.to_vec()
        } else {
            plane
                .chunks_exact(stride.max(1))
                .flat_map(|r| &r[..row])
                .copied()
                .collect()
        };
        lower(&mut out, shift);
        out
    };
    match planes {
        [luma, chroma] => {
            let samples = chroma.len() / (2 * bytes);
            let (mut u, mut v) = (vec![0; samples * bytes], vec![0; samples * bytes]);
            if bytes == 1 {
                for ((pair, u), v) in chroma.chunks_exact(2).zip(&mut u).zip(&mut v) {
                    (*u, *v) = (pair[0], pair[1]);
                }
            } else {
                for ((pair, u), v) in chroma
                    .chunks_exact(4)
                    .zip(u.chunks_exact_mut(2))
                    .zip(v.chunks_exact_mut(2))
                {
                    u.copy_from_slice(&pair[..2]);
                    v.copy_from_slice(&pair[2..]);
                }
            }
            lower(&mut u, shift);
            lower(&mut v, shift);
            let half = stride / 2;
            (vec![cut(luma), u, v], vec![width * bytes, half, half])
        }
        _ => (
            planes.iter().map(|p| cut(p)).collect(),
            vec![width * bytes; planes.len()],
        ),
    }
}

/// Moves little-endian 16-bit samples down by `shift` bits.
fn lower(samples: &mut [u8], shift: Option<u32>) {
    if let Some(shift) = shift {
        for s in samples.chunks_exact_mut(2) {
            let v = u16::from_le_bytes([s[0], s[1]]) >> shift;
            s.copy_from_slice(&v.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_chroma_is_split_and_the_padding_of_an_odd_width_cut() {
        // 3x2: rows of 4 bytes, one chroma row of two pairs.
        let luma = [1, 2, 3, 99, 4, 5, 6, 99];
        let chroma = [10, 20, 11, 21];
        let (planes, strides) = planar(&[&luma, &chroma], 4, 3, None);
        assert_eq!(planes, [vec![1, 2, 3, 4, 5, 6], vec![10, 11], vec![20, 21]]);
        assert_eq!(strides, [3, 2, 2]);
    }

    #[test]
    fn ten_bit_samples_come_down_from_the_high_bits() {
        let high =
            |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|s| (s << 6).to_le_bytes()).collect() };
        let low = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|s| s.to_le_bytes()).collect() };
        let (luma, chroma) = (high(&[1023, 0, 512, 7]), high(&[1, 1022]));
        let (planes, strides) = planar(&[&luma, &chroma], 4, 2, Some(6));
        assert_eq!(planes, [low(&[1023, 0, 512, 7]), low(&[1]), low(&[1022])]);
        assert_eq!(strides, [4, 2, 2]);
        // 4:4:4: three planes of the same size.
        let p = high(&[5, 6]);
        let (planes, strides) = planar(&[&p, &p, &p], 4, 2, Some(6));
        assert_eq!((planes.len(), &planes[2]), (3, &low(&[5, 6])));
        assert_eq!(strides, [4, 4, 4]);
    }

    #[test]
    fn only_start_code_headers_go_in_front_of_the_stream() {
        assert_eq!(start_code_headers(&[0, 0, 0, 1, 0x67]), [0, 0, 0, 1, 0x67]);
        assert!(start_code_headers(&[1, 0x64, 0, 0x1f]).is_empty());
        assert!(start_code_headers(&[]).is_empty());
    }
}
