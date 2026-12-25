//! What a stream says about its colours: the colour description of the
//! sequence headers ([`ColorDescription`]) and HDR10's static metadata
//! ([`HdrMetadata`]).
//!
//! The colour description is written by the driver. The metadata is written
//! here, into each keyframe's packet on its way out: the driver decides which
//! pictures become keyframes, and only then is it known. The driver is never
//! handed a pointer to it, so nothing has to outlive a picture it holds back.

use crate::abi;
use crate::caps::Codec;
use crate::Error;

/// A colour description, as the numbers of ITU-T H.273, which H.264, HEVC and
/// AV1 share. A player that finds none guesses, usually BT.709 for HD.
///
/// 4:2:0 frames (NV12, P010, planar) must already be in the colours it names:
/// it labels them and converts nothing.
///
/// # BGRA
///
/// [`PixelFormat::Bgra8`](crate::PixelFormat::Bgra8) frames are converted to
/// 4:2:0 by the GPU, with the matrix (1, 5, 6 or 9) and to the range named
/// here: textures, slices of texture arrays and frames from CPU memory alike.
/// [`ColorDescription::BGRA_DESKTOP`] is the label for a desktop or a game.
///
/// Without a label the GPU goes by the picture size, to limited range: BT.601
/// at 640x360, BT.709 at 1024x576 and above. The stream then does not say
/// which, and a player that guesses otherwise shows shifted reds and greens.
///
/// Measured with H.264 and HEVC on driver 616.64. Where between the two sizes
/// it changes, and whether a [`resize`](crate::Encoder::resize) across that
/// size changes it in a running stream, was not measured: a label settles it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct ColorDescription {
    /// `color_primaries` (1 is BT.709, 9 BT.2020, 2 unspecified).
    pub primaries: u32,
    /// `transfer_characteristics` (1 is BT.709, 13 sRGB, 16 PQ, 18 HLG, 2
    /// unspecified).
    pub transfer: u32,
    /// `matrix_coefficients` (1 is BT.709, 5 and 6 BT.601, 9 BT.2020, 2
    /// unspecified).
    pub matrix: u32,
    /// `color_range`: full range when true, studio (limited) range when
    /// false.
    pub full_range: bool,
}

impl ColorDescription {
    /// Primaries, transfer and matrix unspecified (2), limited range.
    pub const UNSPECIFIED: Self = Self::new(2, 2, 2, false);

    /// HD video: BT.709 throughout, limited range.
    pub const BT709: Self = Self::new(1, 1, 1, false);

    /// HDR10 video: BT.2020 primaries, the PQ transfer (SMPTE ST 2084),
    /// BT.2020 non-constant luminance, limited range.
    pub const BT2020_PQ: Self = Self::new(9, 16, 9, false);

    /// HLG video: as [`Self::BT2020_PQ`] with the hybrid log-gamma transfer.
    pub const BT2020_HLG: Self = Self::new(9, 18, 9, false);

    /// The right label for [`PixelFormat::Bgra8`](crate::PixelFormat::Bgra8)
    /// frames of a Windows desktop or a game: sRGB pixels (BT.709
    /// primaries, sRGB transfer), converted with the BT.601 matrix to limited
    /// range. `ColorDescription::new(1, 13, 1, false)` has them converted with
    /// the BT.709 matrix instead. [Without a label](Self#bgra) the picture
    /// size decides.
    ///
    /// (FFmpeg names the matrix and the range of RGB input, and leaves the
    /// other two at what the input says: `ColorDescription::new(2, 2, 5,
    /// false)` gives its bytes.)
    pub const BGRA_DESKTOP: Self = Self::new(1, 13, 5, false);

    /// A colour description from its four parts.
    #[must_use]
    pub const fn new(primaries: u32, transfer: u32, matrix: u32, full_range: bool) -> Self {
        Self {
            primaries,
            transfer,
            matrix,
            full_range,
        }
    }

    /// The checks [`Config::validate`](crate::Config::validate) makes.
    /// `bgra`: the GPU makes the 4:2:0 picture, with the matrix and range named here.
    pub(crate) fn validate(&self, bgra: bool) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        // Each is one byte in the stream; 0 and 3 are reserved, except that
        // matrix 0 is RGB, which 4:2:0 video cannot be.
        let known = |v: u32| (1..=255).contains(&v) && v != 3;
        if !known(self.primaries) || !known(self.transfer) || !known(self.matrix) {
            return invalid("a colour description number is 1 to 255 and not 3 (H.273)");
        }
        if bgra && !matches!(self.matrix, 1 | 5 | 6 | 9) {
            return invalid(
                "BGRA is converted with the matrix named: 1 (BT.709), 5 or 6 (BT.601) or 9 \
                 (BT.2020), as in ColorDescription::BGRA_DESKTOP",
            );
        }
        Ok(())
    }

    /// Writes it into the VUI of H.264 and HEVC.
    pub(crate) fn apply_vui(&self, vui: &mut abi::NV_ENC_CONFIG_H264_VUI_PARAMETERS) {
        vui.videoSignalTypePresentFlag = 1;
        vui.videoFormat = abi::NV_ENC_VUI_VIDEO_FORMAT_UNSPECIFIED;
        vui.videoFullRangeFlag = u32::from(self.full_range);
        // As FFmpeg: three unspecified numbers are left out.
        let named = (self.primaries, self.transfer, self.matrix) != (2, 2, 2);
        vui.colourDescriptionPresentFlag = u32::from(named);
        vui.colourPrimaries = abi::NV_ENC_VUI_COLOR_PRIMARIES(self.primaries);
        vui.transferCharacteristics = abi::NV_ENC_VUI_TRANSFER_CHARACTERISTIC(self.transfer);
        vui.colourMatrix = abi::NV_ENC_VUI_MATRIX_COEFFS(self.matrix);
    }

    /// Writes it into AV1's sequence header fields.
    pub(crate) fn apply_av1(&self, av1: &mut abi::NV_ENC_CONFIG_AV1) {
        av1.colorPrimaries = abi::NV_ENC_VUI_COLOR_PRIMARIES(self.primaries);
        av1.transferCharacteristics = abi::NV_ENC_VUI_TRANSFER_CHARACTERISTIC(self.transfer);
        av1.matrixCoefficients = abi::NV_ENC_VUI_MATRIX_COEFFS(self.matrix);
        av1.colorRange = u32::from(self.full_range);
    }
}

/// The screen a video was graded on (SMPTE ST 2086).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct MasteringDisplay {
    /// Chromaticity (x, y) of the red primary, in units of 0.00002.
    pub red: (u16, u16),
    /// Of the green primary.
    pub green: (u16, u16),
    /// Of the blue primary.
    pub blue: (u16, u16),
    /// Of the white point.
    pub white: (u16, u16),
    /// The brightest it shows, in units of 0.0001 cd/m2.
    pub max_luminance: u32,
    /// The darkest it shows, in units of 0.0001 cd/m2.
    pub min_luminance: u32,
}

impl MasteringDisplay {
    /// A display with the BT.2020 primaries and a D65 white point. The
    /// luminances are in units of 0.0001 cd/m2: 10,000,000 is 1000 cd/m2.
    #[must_use]
    pub const fn bt2020(max_luminance: u32, min_luminance: u32) -> Self {
        Self::new(
            (35400, 14600),
            (8500, 39850),
            (6550, 2300),
            (15635, 16450),
            max_luminance,
            min_luminance,
        )
    }

    /// As [`MasteringDisplay::bt2020`] with the Display P3 primaries, which
    /// most HDR10 films are graded on.
    #[must_use]
    pub const fn display_p3(max_luminance: u32, min_luminance: u32) -> Self {
        Self::new(
            (34000, 16000),
            (13250, 34500),
            (7500, 3000),
            (15635, 16450),
            max_luminance,
            min_luminance,
        )
    }

    /// A display from its parts, in the units of the fields.
    #[must_use]
    pub const fn new(
        red: (u16, u16),
        green: (u16, u16),
        blue: (u16, u16),
        white: (u16, u16),
        max_luminance: u32,
        min_luminance: u32,
    ) -> Self {
        Self {
            red,
            green,
            blue,
            white,
            max_luminance,
            min_luminance,
        }
    }
}

/// How bright the video itself gets (CTA-861.3), in cd/m2. 0 is unknown.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct ContentLight {
    /// The brightest pixel (MaxCLL).
    pub max_content: u16,
    /// The brightest frame average (MaxFALL).
    pub max_frame_average: u16,
}

impl ContentLight {
    /// From MaxCLL and MaxFALL.
    #[must_use]
    pub const fn new(max_content: u16, max_frame_average: u16) -> Self {
        Self {
            max_content,
            max_frame_average,
        }
    }
}

/// HDR10's static metadata, for HEVC and AV1. It is written in front of the
/// picture of every keyframe, so a player that joins there has it: two SEI
/// messages in HEVC, two metadata OBUs in AV1.
///
/// It describes and converts nothing. HDR10 is this together with 10-bit
/// frames ([`PixelFormat::P010`](crate::PixelFormat::P010)) and
/// [`ColorDescription::BT2020_PQ`].
///
/// ```
/// use rusty_nvenc::{
///     ColorDescription, Config, ContentLight, HdrMetadata, MasteringDisplay, PixelFormat,
/// };
///
/// let mut config = Config::hevc(3840, 2160);
/// config.pixel_format = PixelFormat::P010;
/// config.color = Some(ColorDescription::BT2020_PQ);
/// config.hdr = Some(HdrMetadata::new(
///     // 1000 cd/m2 at the brightest, 0.005 at the darkest.
///     Some(MasteringDisplay::display_p3(10_000_000, 50)),
///     Some(ContentLight::new(1000, 400)),
/// ));
/// assert!(config.validate().is_ok());
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct HdrMetadata {
    /// The screen the video was graded on.
    pub mastering_display: Option<MasteringDisplay>,
    /// How bright the video gets.
    pub content_light: Option<ContentLight>,
}

impl HdrMetadata {
    /// From its two parts, at least one of which is needed.
    #[must_use]
    pub const fn new(
        mastering_display: Option<MasteringDisplay>,
        content_light: Option<ContentLight>,
    ) -> Self {
        Self {
            mastering_display,
            content_light,
        }
    }

    pub(crate) fn validate(&self, codec: Codec) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        if codec == Codec::H264 {
            return invalid("HDR metadata is for HEVC and AV1");
        }
        if self.mastering_display.is_none() && self.content_light.is_none() {
            return invalid("HDR metadata needs a mastering display or a content light level");
        }
        if let Some(d) = self.mastering_display {
            let points = [d.red, d.green, d.blue, d.white];
            // 0.00002 units: 50,000 is 1.0.
            if points.iter().any(|&(x, y)| x > 50_000 || y > 50_000) {
                return invalid("a chromaticity is at most 50000 (1.0)");
            }
            if d.max_luminance <= d.min_luminance {
                return invalid(
                    "the mastering display's maximum luminance must be above its minimum",
                );
            }
        }
        Ok(())
    }
}

/// The metadata as it stands in a stream of one codec, made once: whole NAL
/// units or OBUs.
pub(crate) struct HdrUnits {
    codec: Codec,
    units: Vec<u8>,
}

const OBU_FRAME_HEADER: u8 = 3;
const OBU_FRAME: u8 = 6;

impl HdrUnits {
    pub(crate) fn new(codec: Codec, hdr: &HdrMetadata) -> Self {
        let mut units = Vec::new();
        if let Some(d) = hdr.mastering_display {
            let mut body = Vec::with_capacity(24);
            if codec == Codec::Av1 {
                // 0.16 fixed point; 50,000 units are 1.0.
                let point = |v: u16| {
                    let v = (u32::from(v) * 65_536 + 25_000) / 50_000;
                    u16::try_from(v).unwrap_or(u16::MAX).to_be_bytes()
                };
                for (x, y) in [d.red, d.green, d.blue, d.white] {
                    body.extend(point(x));
                    body.extend(point(y));
                }
                let fixed = |v: u32, bits: u32| {
                    let v = ((u64::from(v) << bits) + 5_000) / 10_000;
                    u32::try_from(v).unwrap_or(u32::MAX).to_be_bytes()
                };
                body.extend(fixed(d.max_luminance, 8));
                body.extend(fixed(d.min_luminance, 14));
                push_metadata_obu(&mut units, 2, &body);
            } else {
                for (x, y) in [d.green, d.blue, d.red, d.white] {
                    body.extend(x.to_be_bytes());
                    body.extend(y.to_be_bytes());
                }
                body.extend(d.max_luminance.to_be_bytes());
                body.extend(d.min_luminance.to_be_bytes());
                push_sei(&mut units, 137, &body);
            }
        }
        if let Some(l) = hdr.content_light {
            let mut body = Vec::with_capacity(4);
            body.extend(l.max_content.to_be_bytes());
            body.extend(l.max_frame_average.to_be_bytes());
            if codec == Codec::Av1 {
                push_metadata_obu(&mut units, 1, &body);
            } else {
                push_sei(&mut units, 144, &body);
            }
        }
        Self { codec, units }
    }

    /// `packet` with the metadata in front of its first picture data, after
    /// the parameter sets and any SEI of the driver's (a buffering period
    /// must stay first). `out` is overwritten.
    pub(crate) fn insert(&self, packet: &[u8], out: &mut Vec<u8>) {
        let at = if self.codec == Codec::Av1 {
            first_frame_obu(packet)
        } else {
            first_hevc_slice(packet)
        }
        .unwrap_or(packet.len());
        out.clear();
        out.reserve(packet.len() + self.units.len());
        out.extend_from_slice(&packet[..at]);
        out.extend_from_slice(&self.units);
        out.extend_from_slice(&packet[at..]);
    }
}

/// One HEVC prefix SEI NAL unit with one message.
fn push_sei(out: &mut Vec<u8>, kind: u8, body: &[u8]) {
    out.extend([0, 0, 0, 1, 39 << 1, 1]);
    let mut zeros = 0;
    let size = body.len() as u8; // 24 or 4
    for b in [kind, size].iter().chain(body).chain(&[0x80]) {
        // Emulation prevention.
        if zeros >= 2 && *b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(*b);
        zeros = if *b == 0 { zeros + 1 } else { 0 };
    }
}

/// One AV1 metadata OBU.
fn push_metadata_obu(out: &mut Vec<u8>, kind: u8, body: &[u8]) {
    let size = body.len() as u8 + 2; // under 128: one byte of leb128
    out.extend([(5 << 3) | 2, size, kind]);
    out.extend(body);
    out.push(0x80);
}

/// Where the start code of the first slice begins in an access unit.
fn first_hevc_slice(data: &[u8]) -> Option<usize> {
    let mut i = 0;
    while let Some(&[a, b, c, header]) = data.get(i..i + 4) {
        if (a, b, c) == (0, 0, 1) {
            if (header >> 1) & 0x3f < 32 {
                return Some(i - usize::from(i > 0 && data[i - 1] == 0));
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    None
}

/// Where the first frame or frame header OBU begins in a temporal unit.
fn first_frame_obu(data: &[u8]) -> Option<usize> {
    let mut i = 0;
    while let Some(&header) = data.get(i) {
        if matches!((header >> 3) & 15, OBU_FRAME | OBU_FRAME_HEADER) {
            return Some(i);
        }
        let mut at = i + 1 + usize::from(header & 4 != 0);
        let (mut size, mut shift) = (0usize, 0);
        loop {
            let b = *data.get(at)?;
            at += 1;
            size |= usize::from(b & 0x7f) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
            if shift > 28 {
                return None;
            }
        }
        i = at.checked_add(size)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Zeroed;
    use crate::{Config, PixelFormat};

    fn hdr() -> HdrMetadata {
        HdrMetadata::new(
            Some(MasteringDisplay::display_p3(10_000_000, 1)),
            Some(ContentLight::new(1000, 400)),
        )
    }

    #[test]
    fn hevc_messages_are_the_two_standard_ones() {
        let units = HdrUnits::new(Codec::Hevc, &hdr()).units;
        #[rustfmt::skip]
        let expected = [
            0, 0, 0, 1, 0x4e, 1, 137, 24,
            0x33, 0xc2, 0x86, 0xc4, // green
            0x1d, 0x4c, 0x0b, 0xb8, // blue
            0x84, 0xd0, 0x3e, 0x80, // red
            0x3d, 0x13, 0x40, 0x42, // white
            0, 0x98, 0x96, 0x80,
            0, 0, 3, 0, 1, 0x80, // 1, with an emulation prevention byte
            0, 0, 0, 1, 0x4e, 1, 144, 4, 0x03, 0xe8, 0x01, 0x90, 0x80,
        ];
        assert_eq!(units, expected);
    }

    #[test]
    fn av1_metadata_is_in_fixed_point() {
        let units = HdrUnits::new(Codec::Av1, &hdr()).units;
        assert_eq!(units[..3], [0x2a, 26, 2]);
        let u16_at = |i: usize| u16::from_be_bytes([units[i], units[i + 1]]);
        // Red first, 0.68 and 0.32 in 0.16 bits.
        assert_eq!((u16_at(3), u16_at(5)), (44_564, 20_972));
        assert_eq!(units[19..23], (1000u32 << 8).to_be_bytes());
        // 0.0001 cd/m2 is 1.6 units of 2^-14.
        assert_eq!(units[23..27], 2u32.to_be_bytes());
        assert_eq!(
            units[27..],
            [0x80, 0x2a, 6, 1, 0x03, 0xe8, 0x01, 0x90, 0x80]
        );
    }

    #[test]
    fn metadata_goes_right_in_front_of_the_picture() {
        let set = HdrUnits::new(Codec::Hevc, &hdr());
        // SPS, a driver's SEI, an IDR slice, each with a four-byte code.
        let before = [0, 0, 0, 1, 66, 1, 7, 0, 0, 0, 1, 78, 1, 0, 0x80];
        let slice = [0, 0, 0, 1, 40, 1, 9, 9];
        let mut out = vec![1, 2, 3];
        set.insert(&[&before[..], &slice].concat(), &mut out);
        assert_eq!(out, [&before[..], &set.units, &slice].concat());

        let set = HdrUnits::new(Codec::Av1, &hdr());
        let before = [0x12, 0, 0x0a, 2, 5, 5];
        let frame = [0x32, 1, 0x10];
        set.insert(&[&before[..], &frame].concat(), &mut out);
        assert_eq!(out, [&before[..], &set.units, &frame].concat());

        // Nothing it knows: at the end, and no panic on broken data.
        for junk in [&[][..], &[0, 0, 1], &[0x0a, 0xff, 0xff], &[0x0a, 200]] {
            for codec in [Codec::Hevc, Codec::Av1] {
                HdrUnits::new(codec, &hdr()).insert(junk, &mut out);
                assert!(out.starts_with(junk));
            }
        }
    }

    #[test]
    fn wrong_colours_are_refused() {
        let mut c = Config::hevc(640, 360);
        for (p, t, m) in [(0, 1, 1), (1, 3, 1), (1, 1, 0), (256, 1, 1)] {
            c.color = Some(ColorDescription::new(p, t, m, false));
            assert!(matches!(c.validate(), Err(Error::InvalidConfig { .. })));
        }
        c.color = Some(ColorDescription::BT709);
        assert_eq!(c.validate(), Ok(()));
        // BGRA is converted with the matrix that is named, if the GPU has it.
        c.pixel_format = PixelFormat::Bgra8;
        for (matrix, full, ok) in [
            (1, false, true),
            (5, false, true),
            (6, false, true),
            (2, false, false),
            (4, false, false),
            (9, false, true),
            (5, true, true),
        ] {
            c.color = Some(ColorDescription::new(1, 13, matrix, full));
            assert_eq!(c.validate().is_ok(), ok, "{matrix} {full}");
        }
        c.color = Some(ColorDescription::BGRA_DESKTOP);
        assert_eq!(c.validate(), Ok(()));
        // AV1's own option and this one say the same thing twice.
        let mut c = Config::av1(640, 360);
        c.color = Some(ColorDescription::BT709);
        assert_eq!(c.validate(), Ok(()));
        c.av1.color = Some(ColorDescription::BT709);
        assert!(c.validate().is_err());
    }

    #[test]
    fn wrong_hdr_metadata_is_refused() {
        let mut c = Config::hevc(640, 360);
        c.hdr = Some(hdr());
        assert_eq!(c.validate(), Ok(()));
        let bad = [
            HdrMetadata::new(None, None),
            HdrMetadata::new(Some(MasteringDisplay::bt2020(50, 50)), None),
            HdrMetadata::new(
                Some(MasteringDisplay::new(
                    (50_001, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    9,
                    0,
                )),
                None,
            ),
        ];
        for b in bad {
            c.hdr = Some(b);
            assert!(matches!(c.validate(), Err(Error::InvalidConfig { .. })));
        }
        let mut c = Config::h264(640, 360);
        c.hdr = Some(hdr());
        assert!(c.validate().is_err());
    }

    #[test]
    fn the_description_fills_the_vui() {
        let mut vui = abi::NV_ENC_CONFIG_H264_VUI_PARAMETERS::ZERO;
        ColorDescription::BT2020_PQ.apply_vui(&mut vui);
        assert_eq!(vui.videoSignalTypePresentFlag, 1);
        assert_eq!(vui.colourDescriptionPresentFlag, 1);
        assert_eq!(vui.colourPrimaries.0, 9);
        assert_eq!(vui.transferCharacteristics.0, 16);
        assert_eq!(vui.colourMatrix.0, 9);
        ColorDescription::UNSPECIFIED.apply_vui(&mut vui);
        assert_eq!(vui.colourDescriptionPresentFlag, 0);
    }

    /// Four different values, so that two of them changing places shows, in
    /// what each codec is handed.
    #[test]
    fn every_codec_is_told_the_colour() {
        let color = Some(ColorDescription::new(1, 13, 6, true));
        let vui = |v: &abi::NV_ENC_CONFIG_H264_VUI_PARAMETERS| {
            let there = (v.videoSignalTypePresentFlag, v.colourDescriptionPresentFlag);
            let named = (
                v.colourPrimaries.0,
                v.transferCharacteristics.0,
                v.colourMatrix.0,
            );
            (there, named, v.videoFullRangeFlag)
        };
        let want = ((1, 1), (1, 13, 6), 1);

        let mut c = Config::h264(640, 360);
        let (mut config, mut h264) = (abi::NV_ENC_CONFIG::ZERO, abi::NV_ENC_CONFIG_H264::ZERO);
        c.apply(&mut config, &mut h264);
        assert_eq!(vui(&h264.h264VUIParameters), ((0, 0), (0, 0, 0), 0));
        c.color = color;
        c.apply(&mut config, &mut h264);
        assert_eq!(vui(&h264.h264VUIParameters), want);

        let mut c = Config::hevc(640, 360);
        let mut hevc = abi::NV_ENC_CONFIG_HEVC::ZERO;
        c.color = color;
        c.apply_hevc(&mut config, &mut hevc);
        assert_eq!(vui(&hevc.hevcVUIParameters), want);

        let mut c = Config::av1(640, 360);
        for own_option in [false, true] {
            (c.color, c.av1.color) = if own_option {
                (None, color)
            } else {
                (color, None)
            };
            let mut av1 = abi::NV_ENC_CONFIG_AV1::ZERO;
            c.apply_av1(&mut config, &mut av1);
            let named = (
                av1.colorPrimaries.0,
                av1.transferCharacteristics.0,
                av1.matrixCoefficients.0,
            );
            assert_eq!((named, av1.colorRange), ((1, 13, 6), 1));
        }
    }
}
