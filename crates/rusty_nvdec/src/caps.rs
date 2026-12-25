//! What a GPU's decoder can do.

use crate::abi;
use crate::{ChromaFormat, Codec, PixelFormat};

impl Codec {
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) const fn to_abi(self) -> abi::cudaVideoCodec {
        match self {
            Self::H264 => abi::cudaVideoCodec_H264,
            Self::Hevc => abi::cudaVideoCodec_HEVC,
            Self::Vp9 => abi::cudaVideoCodec_VP9,
            Self::Av1 => abi::cudaVideoCodec_AV1,
            Self::Vp8 => abi::cudaVideoCodec_VP8,
            Self::Mpeg1 => abi::cudaVideoCodec_MPEG1,
            Self::Mpeg2 => abi::cudaVideoCodec_MPEG2,
            Self::Mpeg4 => abi::cudaVideoCodec_MPEG4,
            Self::Vc1 => abi::cudaVideoCodec_VC1,
        }
    }
}

#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
impl ChromaFormat {
    pub(crate) const fn to_abi(self) -> abi::cudaVideoChromaFormat {
        match self {
            Self::Monochrome => abi::cudaVideoChromaFormat_Monochrome,
            Self::Yuv420 => abi::cudaVideoChromaFormat_420,
            Self::Yuv422 => abi::cudaVideoChromaFormat_422,
            Self::Yuv444 => abi::cudaVideoChromaFormat_444,
        }
    }

    pub(crate) fn from_abi(value: abi::cudaVideoChromaFormat) -> Option<Self> {
        [Self::Monochrome, Self::Yuv420, Self::Yuv422, Self::Yuv444]
            .into_iter()
            .find(|c| c.to_abi() == value)
    }
}

#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
impl PixelFormat {
    /// The surface the hardware writes for it.
    pub(crate) const fn to_abi(self) -> abi::cudaVideoSurfaceFormat {
        match self {
            Self::Nv12 => abi::cudaVideoSurfaceFormat_NV12,
            Self::P010 | Self::P012 => abi::cudaVideoSurfaceFormat_P016,
            Self::Yuv444 => abi::cudaVideoSurfaceFormat_YUV444,
            Self::Yuv444P10 | Self::Yuv444P12 => abi::cudaVideoSurfaceFormat_YUV444_16Bit,
        }
    }
}

/// What the GPU's decoder can do for one codec, chroma format and bit depth
/// (`cuvidGetDecoderCaps`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Capabilities {
    /// The combination can be decoded at all. When false, every other field
    /// is zero.
    pub supported: bool,
    /// Decoder engines on the GPU that can do it.
    pub engines: u8,
    /// Smallest coded size.
    pub min_size: (u32, u32),
    /// Largest coded size.
    pub max_size: (u32, u32),
    /// Most 16x16 blocks in one picture.
    pub max_macroblocks: u32,
    /// One bit per surface format it can write.
    outputs: u16,
}

impl Capabilities {
    /// Whether frames can come out in this format.
    #[must_use]
    pub fn outputs(&self, format: PixelFormat) -> bool {
        u32::from(self.outputs) >> format.to_abi().0 & 1 == 1
    }
}

#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
impl Capabilities {
    pub(crate) fn from_abi(caps: &abi::CUVIDDECODECAPS) -> Self {
        Self {
            supported: caps.bIsSupported != 0,
            engines: caps.nNumNVDECs,
            min_size: (caps.nMinWidth.into(), caps.nMinHeight.into()),
            max_size: (caps.nMaxWidth, caps.nMaxHeight),
            max_macroblocks: caps.nMaxMBCount,
            outputs: caps.nOutputFormatMask,
        }
    }

    /// Why a stream of this coded size cannot be decoded, or `None` if it
    /// can.
    pub(crate) fn refusal(&self, width: u32, height: u32) -> Option<&'static str> {
        let macroblocks = u64::from(width) * u64::from(height) / 256;
        if !self.supported {
            Some("this GPU's decoder does not support the codec, chroma format and bit depth")
        } else if width < self.min_size.0 || height < self.min_size.1 {
            Some("the picture is smaller than this GPU's decoder accepts")
        } else if width > self.max_size.0 || height > self.max_size.1 {
            Some("the picture is larger than this GPU's decoder accepts")
        } else if macroblocks > u64::from(self.max_macroblocks) {
            Some("the picture has more macroblocks than this GPU's decoder accepts")
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Zeroed;

    fn caps() -> Capabilities {
        let mut raw = abi::CUVIDDECODECAPS::ZERO;
        raw.bIsSupported = 1;
        raw.nNumNVDECs = 1;
        raw.nOutputFormatMask = 0b01;
        (raw.nMinWidth, raw.nMinHeight) = (48, 16);
        (raw.nMaxWidth, raw.nMaxHeight) = (4096, 4096);
        raw.nMaxMBCount = 40000;
        Capabilities::from_abi(&raw)
    }

    #[test]
    fn output_mask_bits_are_the_surface_format_numbers() {
        let mut caps = caps();
        assert!(caps.outputs(PixelFormat::Nv12) && !caps.outputs(PixelFormat::P010));
        assert!(!caps.outputs(PixelFormat::Yuv444));
        caps.outputs = 0b1010;
        assert!(caps.outputs(PixelFormat::P012) && caps.outputs(PixelFormat::Yuv444P10));
        assert!(!caps.outputs(PixelFormat::Nv12) && !caps.outputs(PixelFormat::Yuv444));
    }

    #[test]
    fn limits_are_inclusive() {
        let caps = caps();
        assert_eq!(caps.refusal(48, 16), None);
        assert!(caps.refusal(47, 16).is_some());
        assert!(caps.refusal(48, 15).is_some());
        assert_eq!(caps.refusal(4096, 2500), None, "exactly 40000 macroblocks");
        assert!(caps.refusal(4096, 2512).is_some(), "too many macroblocks");
        assert!(caps.refusal(4112, 16).is_some());
        let none = Capabilities::from_abi(&abi::CUVIDDECODECAPS::ZERO);
        assert!(none.refusal(48, 16).is_some());
    }

    #[test]
    fn chroma_formats_round_trip() {
        for c in [
            ChromaFormat::Monochrome,
            ChromaFormat::Yuv420,
            ChromaFormat::Yuv422,
            ChromaFormat::Yuv444,
        ] {
            assert_eq!(ChromaFormat::from_abi(c.to_abi()), Some(c));
        }
        assert_eq!(ChromaFormat::from_abi(abi::cudaVideoChromaFormat(9)), None);
    }
}
