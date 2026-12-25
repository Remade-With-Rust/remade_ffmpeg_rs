//! Decoded frames, and what the stream says about them.

use std::sync::Arc;

use crate::{ChromaFormat, Codec, Metadata};

/// The layout of a decoded frame: a luma plane, then the chroma.
///
/// In 4:2:0 that is one plane of interleaved samples (U first) at half the
/// width and height, in 4:4:4 a U and a V plane of the full size. A 4:4:4
/// stream may hold RGB instead ([`VideoFormat::matrix_coefficients`] is 0);
/// the planes are then green, blue and red.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum PixelFormat {
    /// 8 bits per sample.
    Nv12,
    /// 10 bits in the high bits of little-endian 16-bit samples; the low 6
    /// are zero. FFmpeg's `p010le`.
    P010,
    /// 12 bits in the high bits of little-endian 16-bit samples; the low 4
    /// are zero. FFmpeg's `p012le`.
    P012,
    /// 4:4:4 with 8 bits per sample. FFmpeg's `yuv444p`.
    Yuv444,
    /// 4:4:4 with 10 bits in the high bits of little-endian 16-bit samples,
    /// as in [`PixelFormat::P010`]. FFmpeg's `yuv444p10msble`.
    Yuv444P10,
    /// 4:4:4 with 12 bits in the high bits of little-endian 16-bit samples,
    /// as in [`PixelFormat::P012`]. FFmpeg's `yuv444p12msble`.
    Yuv444P12,
}

impl PixelFormat {
    /// Bytes per sample: 1 or 2.
    #[must_use]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Nv12 | Self::Yuv444 => 1,
            Self::P010 | Self::P012 | Self::Yuv444P10 | Self::Yuv444P12 => 2,
        }
    }

    /// Significant bits per sample: 8, 10 or 12.
    #[must_use]
    pub const fn bit_depth(self) -> u8 {
        match self {
            Self::Nv12 | Self::Yuv444 => 8,
            Self::P010 | Self::Yuv444P10 => 10,
            Self::P012 | Self::Yuv444P12 => 12,
        }
    }

    /// Planes, luma included: 2 with interleaved chroma, 3 without.
    #[must_use]
    pub const fn planes(self) -> usize {
        match self {
            Self::Nv12 | Self::P010 | Self::P012 => 2,
            Self::Yuv444 | Self::Yuv444P10 | Self::Yuv444P12 => 3,
        }
    }

    /// Whether the chroma planes have half the rows of the luma plane.
    /// (4:2:2 would have all of them in two planes.)
    pub(crate) const fn halves_rows(self) -> bool {
        match self {
            Self::Nv12 | Self::P010 | Self::P012 => true,
            Self::Yuv444 | Self::Yuv444P10 | Self::Yuv444P12 => false,
        }
    }
}

/// What the hardware reported about one decoded picture
/// (`cuvidGetDecodeStatus`).
///
/// It speaks of that picture's own data alone. A picture predicted from a
/// wrong or missing one is [`DecodeStatus::Ok`] and still wrong.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum DecodeStatus {
    /// Decoded without errors.
    Ok,
    /// Damaged; the hardware concealed the damage.
    Concealed,
    /// Damaged, and not concealed.
    Damaged,
    /// The driver does not say. It never did for VP9 in our tests.
    Unknown,
}

/// How a picture was coded.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum PictureType {
    /// Decoding can start here: an IDR picture (H.264), an IRAP picture
    /// (HEVC), a key frame (VP8, VP9, AV1).
    Key,
    /// Predicted from no other picture. In MPEG-1, MPEG-2, MPEG-4 and VC-1,
    /// which have no key pictures, decoding can start at most of them.
    Intra,
    /// Predicted from others.
    Inter,
}

/// The messages that came with a picture; `None` rather than an empty list,
/// which would be allocated.
pub(crate) type Messages = Option<Arc<[Metadata]>>;

/// The size and format of a decoded frame, and what the stream says about it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct FrameInfo {
    /// Width in pixels: the stream's display area, not its coded size.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The sample layout.
    pub format: PixelFormat,
    /// The timestamp of the packet the frame came from. If the packet had
    /// none, or holds more frames than this one, a frame counts on from the
    /// one before, by the stream's frame rate, in units of 100 ns.
    pub timestamp: i64,
    /// Coded as two fields, or from an interlaced source. The two fields are
    /// woven into one frame; nothing is deinterlaced.
    pub interlaced: bool,
    /// The top field is shown first (interlaced frames).
    pub top_field_first: bool,
    /// Only one field of the frame was coded.
    pub unpaired_field: bool,
    /// How many extra fields to show the frame for (telecine): 1 is one
    /// field, 2 doubles the frame, 4 triples it.
    pub repeat_fields: u8,
    /// How it was coded; if as two fields, the first.
    pub picture_type: PictureType,
    /// Whether the hardware met damage in this picture.
    pub status: DecodeStatus,
}

impl FrameInfo {
    /// Bytes between rows of a tightly packed host copy, the same for all
    /// planes. With interleaved chroma an odd width is rounded up by one
    /// sample, to hold the last pair.
    #[must_use]
    pub const fn stride(&self) -> usize {
        let samples = match self.format.planes() {
            2 => self.width.next_multiple_of(2),
            _ => self.width,
        };
        samples as usize * self.format.bytes_per_sample()
    }

    /// Rows of each chroma plane.
    #[must_use]
    pub const fn chroma_rows(&self) -> usize {
        if self.format.halves_rows() {
            self.height.div_ceil(2) as usize
        } else {
            self.height as usize
        }
    }

    /// Bytes of a tightly packed host copy, all planes.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        let chroma = (self.format.planes() - 1) * self.chroma_rows();
        self.stride() * (self.height as usize + chroma)
    }

    /// Where a plane of a tightly packed host copy is.
    fn plane(&self, index: usize) -> Option<core::ops::Range<usize>> {
        let luma = self.stride() * self.height as usize;
        let chroma = self.stride() * self.chroma_rows();
        match index {
            0 => Some(0..luma),
            _ if index < self.format.planes() => {
                let start = luma + (index - 1) * chroma;
                Some(start..start + chroma)
            }
            _ => None,
        }
    }
}

/// A decoded frame in host memory, borrowed from the decoder.
///
/// The planes follow each other directly, luma first, all at the same stride
/// ([`FrameInfo::stride`]).
#[derive(Clone, Copy, Debug)]
pub struct FrameRef<'a> {
    info: FrameInfo,
    data: &'a [u8],
    metadata: &'a [Metadata],
}

impl<'a> FrameRef<'a> {
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn new(info: FrameInfo, data: &'a [u8], metadata: &'a [Metadata]) -> Self {
        debug_assert_eq!(data.len(), info.byte_len());
        Self {
            info,
            data,
            metadata,
        }
    }

    /// Size, format and timing.
    #[must_use]
    pub fn info(&self) -> &FrameInfo {
        &self.info
    }

    /// The messages the stream carries with this picture (HDR, captions, time
    /// codes), in its order.
    #[must_use]
    pub fn metadata(&self) -> &'a [Metadata] {
        self.metadata
    }

    /// All planes, luma first.
    #[must_use]
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// One plane, luma being 0. `None` from [`PixelFormat::planes`] on.
    #[must_use]
    pub fn plane(&self, index: usize) -> Option<&'a [u8]> {
        self.data.get(self.info.plane(index)?)
    }

    /// The luma plane.
    #[must_use]
    pub fn luma(&self) -> &'a [u8] {
        &self.data[..self.info.stride() * self.info.height as usize]
    }

    /// Everything after the luma plane: the interleaved chroma plane, or the
    /// U plane and then the V plane.
    #[must_use]
    pub fn chroma(&self) -> &'a [u8] {
        &self.data[self.info.stride() * self.info.height as usize..]
    }

    /// An owned copy.
    #[must_use]
    pub fn to_owned(&self) -> Frame {
        Frame {
            info: self.info,
            data: self.data.to_vec(),
            metadata: (!self.metadata.is_empty()).then(|| self.metadata.into()),
        }
    }
}

/// A decoded frame in host memory.
#[derive(Clone, PartialEq, Eq)]
pub struct Frame {
    pub(crate) info: FrameInfo,
    pub(crate) data: Vec<u8>,
    pub(crate) metadata: Messages,
}

impl Frame {
    /// Size, format and timing.
    #[must_use]
    pub fn info(&self) -> &FrameInfo {
        &self.info
    }

    /// The frame, borrowed: planes and strides are on [`FrameRef`].
    #[must_use]
    pub fn as_ref(&self) -> FrameRef<'_> {
        FrameRef {
            info: self.info,
            data: &self.data,
            metadata: self.metadata(),
        }
    }

    /// The messages the stream carries with this picture (HDR, captions, time
    /// codes), in its order.
    #[must_use]
    pub fn metadata(&self) -> &[Metadata] {
        self.metadata.as_deref().unwrap_or(&[])
    }

    /// All planes, luma first.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Takes the buffer: all planes, luma first.
    #[must_use]
    pub fn into_data(self) -> Vec<u8> {
        self.data
    }
}

impl core::fmt::Debug for Frame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Frame")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

/// What the stream's headers say, from the parser.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct VideoFormat {
    /// The codec.
    pub codec: Codec,
    /// Chroma sampling.
    pub chroma: ChromaFormat,
    /// Bits per luma sample.
    pub bit_depth: u8,
    /// Coded size in pixels: the display size rounded up to whole blocks.
    pub coded_size: (u32, u32),
    /// The part of the coded picture to show: left, top, right, bottom.
    /// Frames are cropped to it.
    pub display_area: (u32, u32, u32, u32),
    /// Every picture is progressive.
    pub progressive: bool,
    /// Frames per second as numerator and denominator, or `None` if the
    /// stream does not say.
    pub frame_rate: Option<(u32, u32)>,
    /// Display aspect ratio, or `None` if the stream does not say.
    pub display_aspect_ratio: Option<(u32, u32)>,
    /// Samples use the full range rather than the limited one.
    pub full_range: bool,
    /// Colour primaries, as the code of H.273 (2 is unspecified).
    pub color_primaries: u8,
    /// Transfer characteristics, as the code of H.273.
    pub transfer_characteristics: u8,
    /// Matrix coefficients, as the code of H.273.
    pub matrix_coefficients: u8,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(width: u32, height: u32, format: PixelFormat) -> FrameInfo {
        FrameInfo {
            width,
            height,
            format,
            timestamp: 0,
            interlaced: false,
            top_field_first: false,
            unpaired_field: false,
            repeat_fields: 0,
            picture_type: PictureType::Key,
            status: DecodeStatus::Unknown,
        }
    }

    #[test]
    fn sizes_cover_both_planes() {
        assert_eq!(info(64, 36, PixelFormat::Nv12).byte_len(), 64 * 54);
        assert_eq!(info(64, 36, PixelFormat::P010).byte_len(), 128 * 54);
        // Odd sizes: 35 luma columns need 18 chroma pairs, 17 rows need 9.
        let odd = info(35, 17, PixelFormat::Nv12);
        assert_eq!((odd.stride(), odd.chroma_rows()), (36, 9));
        assert_eq!(odd.byte_len(), 36 * 26);
        // 4:4:4 has as many chroma samples as luma samples.
        let full = info(35, 17, PixelFormat::Yuv444P10);
        assert_eq!((full.stride(), full.chroma_rows()), (70, 17));
        assert_eq!(full.byte_len(), 70 * 51);
    }

    #[test]
    fn planes_split_where_luma_ends() {
        let info = info(4, 2, PixelFormat::Nv12);
        let data: Vec<u8> = (0..12).collect();
        let frame = FrameRef::new(info, &data, &[]);
        assert_eq!(frame.luma(), &data[..8]);
        assert_eq!(frame.chroma(), &data[8..]);
        assert_eq!((frame.plane(1), frame.plane(2)), (Some(&data[8..]), None));
        assert_eq!(frame.to_owned().data(), &data[..]);
        let info = FrameInfo {
            format: PixelFormat::Yuv444,
            ..info
        };
        let data: Vec<u8> = (0..24).collect();
        let frame = FrameRef::new(info, &data, &[]);
        assert_eq!(frame.plane(0), Some(&data[..8]));
        assert_eq!(frame.plane(1), Some(&data[8..16]));
        assert_eq!(frame.plane(2), Some(&data[16..]));
        assert_eq!(frame.plane(3), None);
    }
}
