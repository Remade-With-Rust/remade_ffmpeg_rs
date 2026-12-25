//! From the parser's `CUVIDEOFORMAT` to the decoder's sizes: which part of
//! the coded picture is shown, and what the hardware is asked to output.

use crate::abi::CUVIDEOFORMAT;
use crate::{ChromaFormat, Codec, Error, PixelFormat, VideoFormat};

/// Sizes and format of one coded sequence.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Geometry {
    /// Coded size.
    pub coded: (u32, u32),
    /// Top left corner of the display area in the coded picture.
    pub origin: (u32, u32),
    /// Size of the display area: the size of the frames handed out.
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub chroma: ChromaFormat,
}

impl Geometry {
    /// Reads and checks the parser's numbers. They come from the bitstream,
    /// so nothing about them is taken for granted.
    pub fn new(codec: Codec, raw: &CUVIDEOFORMAT) -> Result<Self, Error> {
        let (mut width, mut height) = (raw.coded_width, raw.coded_height);
        if matches!(codec, Codec::Mpeg1 | Codec::Mpeg2) {
            // The parser gives the size to show. The decoder leaves out a
            // block that is not whole in the size it is made for. The fields
            // of MPEG-2 have a whole number of blocks each.
            let fields = codec == Codec::Mpeg2 && raw.progressive_sequence == 0;
            let rows = if fields { 32 } else { 16 };
            let whole = |size: u32, block: u32| size.div_ceil(block).saturating_mul(block);
            (width, height) = (whole(width, 16), whole(height, rows));
        }
        let chroma = ChromaFormat::from_abi(raw.chroma_format).ok_or(Error::InvalidStream {
            reason: "the parser reported an unknown chroma format",
        })?;
        let luma_depth = raw.bit_depth_luma_minus8.saturating_add(8);
        let unsupported = |reason| Error::UnsupportedStream {
            codec,
            chroma,
            bit_depth: luma_depth,
            width,
            height,
            reason,
        };
        if chroma != ChromaFormat::Monochrome
            && raw.bit_depth_chroma_minus8 != raw.bit_depth_luma_minus8
        {
            return Err(unsupported("luma and chroma have different bit depths"));
        }
        let formats = match chroma {
            // Monochrome comes out as 4:2:0 with chroma in the middle.
            ChromaFormat::Yuv420 | ChromaFormat::Monochrome => {
                [PixelFormat::Nv12, PixelFormat::P010, PixelFormat::P012]
            }
            ChromaFormat::Yuv444 => [
                PixelFormat::Yuv444,
                PixelFormat::Yuv444P10,
                PixelFormat::Yuv444P12,
            ],
            // It needs surface formats that came with SDK 13.0.
            ChromaFormat::Yuv422 => return Err(unsupported("4:2:2 is not supported")),
        };
        let format = formats
            .into_iter()
            .find(|format| u32::from(format.bit_depth()) == u32::from(luma_depth))
            .ok_or_else(|| unsupported("the bit depth is not 8, 10 or 12"))?;
        const BAD_AREA: Error = Error::InvalidStream {
            reason: "the display area is not inside the coded picture",
        };
        let area = &raw.display_area;
        let edge = |v: i32| u32::try_from(v).map_err(|_| BAD_AREA);
        let (left, top) = (edge(area.left)?, edge(area.top)?);
        let (right, bottom) = (edge(area.right)?, edge(area.bottom)?);
        // The create info holds the area as 16-bit numbers.
        let limit = i16::MAX as u32;
        if left >= right
            || top >= bottom
            || right > width
            || bottom > height
            || width >= limit
            || height >= limit
        {
            return Err(BAD_AREA);
        }
        Ok(Self {
            coded: (width, height),
            origin: (left, top),
            width: right - left,
            height: bottom - top,
            format,
            chroma,
        })
    }

    /// The same format with another picture size, all of it shown: what an
    /// error says about a VP9 picture that does not fit the decoder.
    pub fn resized(&self, (width, height): (u32, u32)) -> Self {
        Self {
            coded: (width, height),
            origin: (0, 0),
            width,
            height,
            ..*self
        }
    }

    /// The size of the hardware's output surface: the display size rounded
    /// up to even numbers, as the driver requires.
    pub fn target(&self) -> (u32, u32) {
        (
            self.width.next_multiple_of(2),
            self.height.next_multiple_of(2),
        )
    }

    /// The area the hardware reads: exactly as large as [`Geometry::target`],
    /// so that nothing is ever scaled. Left, top, right, bottom.
    pub fn source_area(&self) -> [i16; 4] {
        let (width, height) = self.target();
        // `new` keeps every edge below `i16::MAX`, and rounding up to even
        // adds at most one.
        let edge = |v: u32| v.min(i16::MAX as u32) as i16;
        [
            edge(self.origin.0),
            edge(self.origin.1),
            edge(self.origin.0 + width),
            edge(self.origin.1 + height),
        ]
    }

    /// Bytes in one row of the output surface.
    pub fn row_bytes(&self) -> usize {
        self.target().0 as usize * self.format.bytes_per_sample()
    }

    /// Rows of each chroma plane of the output surface.
    pub fn chroma_rows(&self) -> usize {
        let rows = self.target().1 as usize;
        if self.format.halves_rows() {
            rows / 2
        } else {
            rows
        }
    }

    /// Rows of the output surface, all planes.
    pub fn surface_rows(&self) -> usize {
        self.target().1 as usize + (self.format.planes() - 1) * self.chroma_rows()
    }
}

/// The public description of the same numbers.
pub(crate) fn video_format(codec: Codec, raw: &CUVIDEOFORMAT, geometry: &Geometry) -> VideoFormat {
    type Signal = crate::abi::CUVIDSIGNALDESCRIPTION;
    let signal = &raw.video_signal_description;
    let rate = &raw.frame_rate;
    let aspect = (
        u32::try_from(raw.display_aspect_ratio.x).unwrap_or(0),
        u32::try_from(raw.display_aspect_ratio.y).unwrap_or(0),
    );
    let (left, top) = geometry.origin;
    VideoFormat {
        codec,
        chroma: geometry.chroma,
        bit_depth: geometry.format.bit_depth(),
        coded_size: geometry.coded,
        display_area: (left, top, left + geometry.width, top + geometry.height),
        progressive: raw.progressive_sequence != 0,
        frame_rate: (rate.numerator != 0 && rate.denominator != 0)
            .then_some((rate.numerator, rate.denominator)),
        display_aspect_ratio: (aspect.0 != 0 && aspect.1 != 0).then_some(aspect),
        full_range: Signal::video_full_range_flag.extract(signal.bitfields1.into()) != 0,
        color_primaries: signal.color_primaries,
        transfer_characteristics: signal.transfer_characteristics,
        matrix_coefficients: signal.matrix_coefficients,
    }
}

/// The parser rounds odd sizes of VP8 down to even ones. Puts back the size
/// that is in the key frame.
pub(crate) fn restore_odd_size(raw: &mut CUVIDEOFORMAT, (width, height): (u32, u32)) {
    let area = &mut raw.display_area;
    for (edge, coded, size) in [
        (&mut area.right, &mut raw.coded_width, width),
        (&mut area.bottom, &mut raw.coded_height, height),
    ] {
        // Sizes have 14 bits.
        if size & 1 == 1 && *edge == (size - 1) as i32 {
            *edge += 1;
            *coded = size.max(*coded);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{self, Zeroed, CUVIDRECT32};

    fn raw(coded: (u32, u32), area: [i32; 4]) -> CUVIDEOFORMAT {
        let mut raw = CUVIDEOFORMAT::ZERO;
        raw.chroma_format = abi::cudaVideoChromaFormat_420;
        (raw.coded_width, raw.coded_height) = coded;
        let [left, top, right, bottom] = area;
        raw.display_area = CUVIDRECT32 {
            left,
            top,
            right,
            bottom,
        };
        raw
    }

    #[test]
    fn a_1080p_picture_is_cropped_from_1088() {
        let g = Geometry::new(Codec::H264, &raw((1920, 1088), [0, 0, 1920, 1080])).unwrap();
        assert_eq!(
            (g.width, g.height, g.format),
            (1920, 1080, PixelFormat::Nv12)
        );
        assert_eq!(g.source_area(), [0, 0, 1920, 1080]);
        assert_eq!((g.row_bytes(), g.surface_rows()), (1920, 1620));
    }

    #[test]
    fn an_offset_crop_keeps_its_origin() {
        let g = Geometry::new(Codec::H264, &raw((352, 288), [16, 4, 336, 280])).unwrap();
        assert_eq!((g.width, g.height), (320, 276));
        assert_eq!(g.source_area(), [16, 4, 336, 280]);
    }

    /// The area read and the surface written must have the same size, or the
    /// hardware scales the picture.
    #[test]
    fn odd_sizes_round_both_sides_alike() {
        let g = Geometry::new(Codec::Vp9, &raw((176, 144), [0, 0, 175, 143])).unwrap();
        assert_eq!((g.width, g.height, g.target()), (175, 143, (176, 144)));
        assert_eq!(g.source_area(), [0, 0, 176, 144]);
    }

    #[test]
    fn ten_bits_double_the_row() {
        let mut raw = raw((64, 64), [0, 0, 64, 64]);
        raw.bit_depth_luma_minus8 = 2;
        raw.bit_depth_chroma_minus8 = 2;
        let g = Geometry::new(Codec::Hevc, &raw).unwrap();
        assert_eq!((g.format, g.row_bytes()), (PixelFormat::P010, 128));
    }

    #[test]
    fn full_chroma_has_three_planes() {
        let mut raw = raw((176, 144), [0, 0, 175, 143]);
        raw.chroma_format = abi::cudaVideoChromaFormat_444;
        for (bits, format, row) in [
            (0, PixelFormat::Yuv444, 176),
            (2, PixelFormat::Yuv444P10, 352),
            (4, PixelFormat::Yuv444P12, 352),
        ] {
            raw.bit_depth_luma_minus8 = bits;
            raw.bit_depth_chroma_minus8 = bits;
            let g = Geometry::new(Codec::Hevc, &raw).unwrap();
            assert_eq!((g.format, g.row_bytes()), (format, row));
            assert_eq!((g.chroma_rows(), g.surface_rows()), (144, 3 * 144));
        }
    }

    /// The parser reports 98x66 for a picture that is 112x80 in the stream.
    #[test]
    fn mpeg_pictures_have_whole_blocks() {
        let mut raw = raw((98, 66), [0, 0, 98, 66]);
        for (codec, progressive, coded) in [
            (Codec::Mpeg2, 1, (112, 80)),
            (Codec::Mpeg2, 0, (112, 96)),
            (Codec::Mpeg1, 1, (112, 80)),
            (Codec::Mpeg4, 0, (98, 66)),
            (Codec::Vp8, 1, (98, 66)),
        ] {
            raw.progressive_sequence = progressive;
            let g = Geometry::new(codec, &raw).unwrap();
            assert_eq!((g.coded, g.width, g.height), (coded, 98, 66));
        }
    }

    #[test]
    fn odd_vp8_sizes_are_restored() {
        for (parsed, size) in [
            ((174, 142), (175, 143)),
            ((96, 64), (97, 65)),
            ((98, 64), (98, 65)),
            ((98, 66), (98, 66)),
        ] {
            let mut raw = raw(parsed, [0, 0, parsed.0 as i32, parsed.1 as i32]);
            restore_odd_size(&mut raw, size);
            let g = Geometry::new(Codec::Vp8, &raw).unwrap();
            assert_eq!(((g.width, g.height), g.coded), (size, size));
        }
        // Not the size the parser speaks of: left alone.
        let mut other = raw((98, 66), [0, 0, 98, 66]);
        restore_odd_size(&mut other, (175, 143));
        assert_eq!((other.coded_width, other.display_area.right), (98, 98));
    }

    #[test]
    fn hostile_numbers_are_typed_errors() {
        for area in [
            [0, 0, 0, 64],
            [32, 0, 16, 64],
            [-2, 0, 64, 64],
            [0, 0, 66, 64],
            [0, i32::MIN, 64, i32::MAX],
        ] {
            let e = Geometry::new(Codec::Av1, &raw((64, 64), area)).unwrap_err();
            assert!(matches!(e, Error::InvalidStream { .. }), "{area:?}: {e}");
        }
        let huge = raw((u32::MAX, u32::MAX), [0, 0, i32::MAX, i32::MAX]);
        assert!(Geometry::new(Codec::Av1, &huge).is_err());
        let mut depth = raw((64, 64), [0, 0, 64, 64]);
        depth.bit_depth_luma_minus8 = 255;
        depth.bit_depth_chroma_minus8 = 255;
        assert!(matches!(
            Geometry::new(Codec::Av1, &depth),
            Err(Error::UnsupportedStream { .. })
        ));
        let mut mixed = raw((64, 64), [0, 0, 64, 64]);
        mixed.bit_depth_chroma_minus8 = 2;
        assert!(Geometry::new(Codec::Hevc, &mixed).is_err());
        let mut chroma = raw((64, 64), [0, 0, 64, 64]);
        chroma.chroma_format = abi::cudaVideoChromaFormat_422;
        assert!(Geometry::new(Codec::Hevc, &chroma).is_err());
    }
}
