//! What the GPU's encoder can do: codecs, profiles, presets, input formats
//! and per-codec limits.
//!
//! The types here are plain data and exist on every target. They are filled
//! in by `Session::capabilities`, which needs a GPU.

use core::fmt;

use crate::abi::{self, GUID, NV_ENC_BUFFER_FORMAT, NV_ENC_CAPS, NV_ENC_TUNING_INFO};

/// Declares an enum whose variants each stand for one GUID of the header.
macro_rules! guid_enum {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $variant:ident = $guid:ident, $text:literal;)* }) => {
        $(#[$m])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[non_exhaustive]
        pub enum $name {
            $($(#[$vm])* $variant,)*
        }

        impl $name {
            /// Every value this API version names, in the header's order.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            /// The GUID the driver knows this value by.
            #[must_use]
            pub const fn guid(self) -> GUID {
                match self {
                    $(Self::$variant => abi::$guid,)*
                }
            }

            /// The value a driver GUID stands for, or `None` for a GUID this
            /// API version does not name.
            #[must_use]
            pub fn from_guid(guid: &GUID) -> Option<Self> {
                Self::ALL.iter().copied().find(|v| v.guid() == *guid)
            }

            /// A short lower-case name, as FFmpeg spells it where FFmpeg has
            /// one.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $text,)*
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.name())
            }
        }
    };
}

guid_enum! {
    /// A codec NVENC can encode.
    Codec {
        /// H.264 / AVC.
        H264 = NV_ENC_CODEC_H264_GUID, "h264";
        /// H.265 / HEVC.
        Hevc = NV_ENC_CODEC_HEVC_GUID, "hevc";
        /// AV1 (RTX 40 series and later).
        Av1 = NV_ENC_CODEC_AV1_GUID, "av1";
    }
}

guid_enum! {
    /// An encoding profile. Each belongs to one codec, except
    /// [`Profile::Auto`].
    Profile {
        /// Let the driver choose from the rest of the configuration.
        Auto = NV_ENC_CODEC_PROFILE_AUTOSELECT_GUID, "auto";
        /// H.264 Baseline.
        H264Baseline = NV_ENC_H264_PROFILE_BASELINE_GUID, "baseline";
        /// H.264 Main.
        H264Main = NV_ENC_H264_PROFILE_MAIN_GUID, "main";
        /// H.264 High.
        H264High = NV_ENC_H264_PROFILE_HIGH_GUID, "high";
        /// H.264 High 4:4:4 Predictive.
        H264High444 = NV_ENC_H264_PROFILE_HIGH_444_GUID, "high444p";
        /// H.264 Stereo High (MVC).
        H264Stereo = NV_ENC_H264_PROFILE_STEREO_GUID, "stereo";
        /// H.264 Progressive High.
        H264ProgressiveHigh = NV_ENC_H264_PROFILE_PROGRESSIVE_HIGH_GUID, "progressive_high";
        /// H.264 Constrained High.
        H264ConstrainedHigh = NV_ENC_H264_PROFILE_CONSTRAINED_HIGH_GUID, "constrained_high";
        /// HEVC Main.
        HevcMain = NV_ENC_HEVC_PROFILE_MAIN_GUID, "main";
        /// HEVC Main 10.
        HevcMain10 = NV_ENC_HEVC_PROFILE_MAIN10_GUID, "main10";
        /// HEVC Range Extensions (4:4:4).
        HevcFrext = NV_ENC_HEVC_PROFILE_FREXT_GUID, "rext";
        /// AV1 Main.
        Av1Main = NV_ENC_AV1_PROFILE_MAIN_GUID, "main";
    }
}

guid_enum! {
    /// A speed/quality preset: P1 is the fastest, P7 the best quality.
    Preset {
        /// Fastest.
        P1 = NV_ENC_PRESET_P1_GUID, "p1";
        /// Faster.
        P2 = NV_ENC_PRESET_P2_GUID, "p2";
        /// Fast.
        P3 = NV_ENC_PRESET_P3_GUID, "p3";
        /// Medium (FFmpeg's default).
        P4 = NV_ENC_PRESET_P4_GUID, "p4";
        /// Slow.
        P5 = NV_ENC_PRESET_P5_GUID, "p5";
        /// Slower.
        P6 = NV_ENC_PRESET_P6_GUID, "p6";
        /// Slowest, best quality.
        P7 = NV_ENC_PRESET_P7_GUID, "p7";
    }
}

/// What the encoder is tuned for. It selects, with the [`Preset`], the
/// driver's default configuration.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Tuning {
    /// High quality (FFmpeg's `-tune hq`): latency-tolerant encoding.
    HighQuality,
    /// Low latency (`-tune ll`).
    LowLatency,
    /// Ultra low latency (`-tune ull`).
    UltraLowLatency,
    /// Lossless (`-tune lossless`).
    Lossless,
    /// Ultra high quality (`-tune uhq`), for HEVC and AV1: the preset brings a
    /// long lookahead, more B-frames and the temporal filter. Usually fewer
    /// bits for the same quality than [`Tuning::HighQuality`], a slower encode,
    /// and tens of frames of delay. The filter is off if
    /// [`crate::Config::b_frames`] is below 4, every picture is a keyframe, the
    /// reorder delay is zero or the stream has an intra refresh. Needs a newer driver than the rest (see
    /// [`crate::Config::required_api`]).
    UltraHighQuality,
}

impl Tuning {
    /// The header's `NV_ENC_TUNING_INFO` value.
    #[must_use]
    pub const fn to_abi(self) -> NV_ENC_TUNING_INFO {
        match self {
            Self::HighQuality => abi::NV_ENC_TUNING_INFO_HIGH_QUALITY,
            Self::LowLatency => abi::NV_ENC_TUNING_INFO_LOW_LATENCY,
            Self::UltraLowLatency => abi::NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
            Self::Lossless => abi::NV_ENC_TUNING_INFO_LOSSLESS,
            Self::UltraHighQuality => abi::NV_ENC_TUNING_INFO_ULTRA_HIGH_QUALITY,
        }
    }

    /// FFmpeg's name for the tuning.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::HighQuality => "hq",
            Self::LowLatency => "ll",
            Self::UltraLowLatency => "ull",
            Self::Lossless => "lossless",
            Self::UltraHighQuality => "uhq",
        }
    }
}

/// An input pixel layout the encoder accepts (`NV_ENC_BUFFER_FORMAT`).
///
/// It keeps the raw value, so a format a newer driver reports stays
/// representable.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferFormat(pub NV_ENC_BUFFER_FORMAT);

impl BufferFormat {
    /// 8-bit 4:2:0, a luma plane then one interleaved chroma plane.
    pub const NV12: Self = Self(abi::NV_ENC_BUFFER_FORMAT_NV12);

    /// The header's name without its `NV_ENC_BUFFER_FORMAT_` prefix, or
    /// `None` for a value this API version does not define.
    #[must_use]
    pub fn name(self) -> Option<&'static str> {
        const NAMES: [(NV_ENC_BUFFER_FORMAT, &str); 12] = [
            (abi::NV_ENC_BUFFER_FORMAT_NV12, "NV12"),
            (abi::NV_ENC_BUFFER_FORMAT_YV12, "YV12"),
            (abi::NV_ENC_BUFFER_FORMAT_IYUV, "IYUV"),
            (abi::NV_ENC_BUFFER_FORMAT_YUV444, "YUV444"),
            (abi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT, "YUV420_10BIT"),
            (abi::NV_ENC_BUFFER_FORMAT_YUV444_10BIT, "YUV444_10BIT"),
            (abi::NV_ENC_BUFFER_FORMAT_ARGB, "ARGB"),
            (abi::NV_ENC_BUFFER_FORMAT_ARGB10, "ARGB10"),
            (abi::NV_ENC_BUFFER_FORMAT_AYUV, "AYUV"),
            (abi::NV_ENC_BUFFER_FORMAT_ABGR, "ABGR"),
            (abi::NV_ENC_BUFFER_FORMAT_ABGR10, "ABGR10"),
            (abi::NV_ENC_BUFFER_FORMAT_U8, "U8"),
        ];
        NAMES
            .iter()
            .find(|(format, _)| *format == self.0)
            .map(|(_, name)| *name)
    }
}

impl fmt::Display for BufferFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => f.write_str(name),
            None => write!(f, "unknown format {:#x}", self.0 .0),
        }
    }
}

impl fmt::Debug for BufferFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BufferFormat({self})")
    }
}

/// Every capability API 12.1 lets a client query, and the three API 12.2
/// added, with the header's name minus its `NV_ENC_CAPS_` prefix. In the
/// header's order; the value is the index (checked by a unit test).
pub(crate) const CAP_NAMES: [(NV_ENC_CAPS, &str); 58] = [
    (abi::NV_ENC_CAPS_NUM_MAX_BFRAMES, "NUM_MAX_BFRAMES"),
    (
        abi::NV_ENC_CAPS_SUPPORTED_RATECONTROL_MODES,
        "SUPPORTED_RATECONTROL_MODES",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_FIELD_ENCODING,
        "SUPPORT_FIELD_ENCODING",
    ),
    (abi::NV_ENC_CAPS_SUPPORT_MONOCHROME, "SUPPORT_MONOCHROME"),
    (abi::NV_ENC_CAPS_SUPPORT_FMO, "SUPPORT_FMO"),
    (abi::NV_ENC_CAPS_SUPPORT_QPELMV, "SUPPORT_QPELMV"),
    (
        abi::NV_ENC_CAPS_SUPPORT_BDIRECT_MODE,
        "SUPPORT_BDIRECT_MODE",
    ),
    (abi::NV_ENC_CAPS_SUPPORT_CABAC, "SUPPORT_CABAC"),
    (
        abi::NV_ENC_CAPS_SUPPORT_ADAPTIVE_TRANSFORM,
        "SUPPORT_ADAPTIVE_TRANSFORM",
    ),
    (abi::NV_ENC_CAPS_SUPPORT_STEREO_MVC, "SUPPORT_STEREO_MVC"),
    (
        abi::NV_ENC_CAPS_NUM_MAX_TEMPORAL_LAYERS,
        "NUM_MAX_TEMPORAL_LAYERS",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_HIERARCHICAL_PFRAMES,
        "SUPPORT_HIERARCHICAL_PFRAMES",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_HIERARCHICAL_BFRAMES,
        "SUPPORT_HIERARCHICAL_BFRAMES",
    ),
    (abi::NV_ENC_CAPS_LEVEL_MAX, "LEVEL_MAX"),
    (abi::NV_ENC_CAPS_LEVEL_MIN, "LEVEL_MIN"),
    (
        abi::NV_ENC_CAPS_SEPARATE_COLOUR_PLANE,
        "SEPARATE_COLOUR_PLANE",
    ),
    (abi::NV_ENC_CAPS_WIDTH_MAX, "WIDTH_MAX"),
    (abi::NV_ENC_CAPS_HEIGHT_MAX, "HEIGHT_MAX"),
    (
        abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_SVC,
        "SUPPORT_TEMPORAL_SVC",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_DYN_RES_CHANGE,
        "SUPPORT_DYN_RES_CHANGE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_DYN_BITRATE_CHANGE,
        "SUPPORT_DYN_BITRATE_CHANGE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_DYN_FORCE_CONSTQP,
        "SUPPORT_DYN_FORCE_CONSTQP",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_DYN_RCMODE_CHANGE,
        "SUPPORT_DYN_RCMODE_CHANGE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_SUBFRAME_READBACK,
        "SUPPORT_SUBFRAME_READBACK",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_CONSTRAINED_ENCODING,
        "SUPPORT_CONSTRAINED_ENCODING",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_INTRA_REFRESH,
        "SUPPORT_INTRA_REFRESH",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_CUSTOM_VBV_BUF_SIZE,
        "SUPPORT_CUSTOM_VBV_BUF_SIZE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_DYNAMIC_SLICE_MODE,
        "SUPPORT_DYNAMIC_SLICE_MODE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_REF_PIC_INVALIDATION,
        "SUPPORT_REF_PIC_INVALIDATION",
    ),
    (abi::NV_ENC_CAPS_PREPROC_SUPPORT, "PREPROC_SUPPORT"),
    (
        abi::NV_ENC_CAPS_ASYNC_ENCODE_SUPPORT,
        "ASYNC_ENCODE_SUPPORT",
    ),
    (abi::NV_ENC_CAPS_MB_NUM_MAX, "MB_NUM_MAX"),
    (abi::NV_ENC_CAPS_MB_PER_SEC_MAX, "MB_PER_SEC_MAX"),
    (
        abi::NV_ENC_CAPS_SUPPORT_YUV444_ENCODE,
        "SUPPORT_YUV444_ENCODE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE,
        "SUPPORT_LOSSLESS_ENCODE",
    ),
    (abi::NV_ENC_CAPS_SUPPORT_SAO, "SUPPORT_SAO"),
    (abi::NV_ENC_CAPS_SUPPORT_MEONLY_MODE, "SUPPORT_MEONLY_MODE"),
    (abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD, "SUPPORT_LOOKAHEAD"),
    (abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ, "SUPPORT_TEMPORAL_AQ"),
    (
        abi::NV_ENC_CAPS_SUPPORT_10BIT_ENCODE,
        "SUPPORT_10BIT_ENCODE",
    ),
    (abi::NV_ENC_CAPS_NUM_MAX_LTR_FRAMES, "NUM_MAX_LTR_FRAMES"),
    (
        abi::NV_ENC_CAPS_SUPPORT_WEIGHTED_PREDICTION,
        "SUPPORT_WEIGHTED_PREDICTION",
    ),
    (
        abi::NV_ENC_CAPS_DYNAMIC_QUERY_ENCODER_CAPACITY,
        "DYNAMIC_QUERY_ENCODER_CAPACITY",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_BFRAME_REF_MODE,
        "SUPPORT_BFRAME_REF_MODE",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_EMPHASIS_LEVEL_MAP,
        "SUPPORT_EMPHASIS_LEVEL_MAP",
    ),
    (abi::NV_ENC_CAPS_WIDTH_MIN, "WIDTH_MIN"),
    (abi::NV_ENC_CAPS_HEIGHT_MIN, "HEIGHT_MIN"),
    (
        abi::NV_ENC_CAPS_SUPPORT_MULTIPLE_REF_FRAMES,
        "SUPPORT_MULTIPLE_REF_FRAMES",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_ALPHA_LAYER_ENCODING,
        "SUPPORT_ALPHA_LAYER_ENCODING",
    ),
    (abi::NV_ENC_CAPS_NUM_ENCODER_ENGINES, "NUM_ENCODER_ENGINES"),
    (
        abi::NV_ENC_CAPS_SINGLE_SLICE_INTRA_REFRESH,
        "SINGLE_SLICE_INTRA_REFRESH",
    ),
    (
        abi::NV_ENC_CAPS_DISABLE_ENC_STATE_ADVANCE,
        "DISABLE_ENC_STATE_ADVANCE",
    ),
    (
        abi::NV_ENC_CAPS_OUTPUT_RECON_SURFACE,
        "OUTPUT_RECON_SURFACE",
    ),
    (abi::NV_ENC_CAPS_OUTPUT_BLOCK_STATS, "OUTPUT_BLOCK_STATS"),
    (abi::NV_ENC_CAPS_OUTPUT_ROW_STATS, "OUTPUT_ROW_STATS"),
    (
        abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_FILTER,
        "SUPPORT_TEMPORAL_FILTER",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD_LEVEL,
        "SUPPORT_LOOKAHEAD_LEVEL",
    ),
    (
        abi::NV_ENC_CAPS_SUPPORT_UNIDIRECTIONAL_B,
        "SUPPORT_UNIDIRECTIONAL_B",
    ),
];

/// The driver's B-frame limit for AV1 without a hierarchical GOP.
const AV1_MAX_FLAT_GOP_B_FRAMES: u32 = 7;

/// The smallest AV1 frame the driver encodes (measured on driver 616.64; it
/// reports 192x128 and refuses 129 wide or 65 high).
const AV1_MIN_WIDTH: u32 = 130;
/// See [`AV1_MIN_WIDTH`].
const AV1_MIN_HEIGHT: u32 = 66;

/// What the GPU's encoder supports for one codec.
///
/// Built by `Session::capabilities`. The named accessors cover the limits a
/// caller usually needs; [`CodecCapabilities::get`] and
/// [`CodecCapabilities::iter`] reach every capability the API defines.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CodecCapabilities {
    /// The codec these capabilities describe.
    pub codec: Codec,
    /// The profiles the driver offers for the codec.
    pub profiles: Vec<Profile>,
    /// The presets the driver offers for the codec.
    pub presets: Vec<Preset>,
    /// The input pixel layouts the driver accepts for the codec.
    pub input_formats: Vec<BufferFormat>,
    /// Profile and preset GUIDs the driver reported that this API version
    /// does not name. Empty with a driver no newer than the API.
    pub unknown_guids: Vec<GUID>,
    /// One value per entry of `CAP_NAMES`, in the same order; `None` where
    /// the driver refused the query.
    pub(crate) values: Vec<Option<i32>>,
}

impl CodecCapabilities {
    /// The value of one capability, or `None` if the driver did not answer
    /// for it (or the capability is newer than this API version).
    #[must_use]
    pub fn get(&self, cap: NV_ENC_CAPS) -> Option<i32> {
        self.values.get(cap.0 as usize).copied().flatten()
    }

    /// Every capability the driver answered for, as (name, value). The name
    /// is the header's, without the `NV_ENC_CAPS_` prefix.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, i32)> + '_ {
        CAP_NAMES
            .iter()
            .zip(&self.values)
            .filter_map(|((_, name), value)| value.map(|v| (*name, v)))
    }

    fn flag(&self, cap: NV_ENC_CAPS) -> bool {
        self.get(cap).is_some_and(|v| v != 0)
    }

    fn size(&self, cap: NV_ENC_CAPS) -> u32 {
        self.get(cap)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0)
    }

    /// Largest frame width, in pixels.
    #[must_use]
    pub fn max_width(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_WIDTH_MAX)
    }

    /// Largest frame height, in pixels.
    #[must_use]
    pub fn max_height(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_HEIGHT_MAX)
    }

    /// Smallest frame width, in pixels, as the driver reports it
    /// (`NV_ENC_CAPS_WIDTH_MIN`). For H.264 and HEVC the driver refuses
    /// this width itself and takes everything above it (measured on driver
    /// 616.64: H.264 reports 145 and takes 146, HEVC reports 129 and takes
    /// 130); [`CodecCapabilities::supports_size`] applies that. For AV1 the
    /// driver reports 192 and takes 130.
    #[must_use]
    pub fn min_width(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_WIDTH_MIN)
    }

    /// Smallest frame height, in pixels, as the driver reports it
    /// (`NV_ENC_CAPS_HEIGHT_MIN`); exclusive for H.264 and HEVC, as for
    /// [`CodecCapabilities::min_width`] (H.264 reports 49 and takes 50,
    /// HEVC reports 33 and takes 34; AV1 reports 128 and takes 66).
    #[must_use]
    pub fn min_height(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_HEIGHT_MIN)
    }

    /// Most consecutive B-frames; 0 means the codec has no B-frames here.
    #[must_use]
    pub fn max_b_frames(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_NUM_MAX_BFRAMES)
    }

    /// Most consecutive B-frames in the flat (non-hierarchical) GOP this
    /// crate configures: [`CodecCapabilities::max_b_frames`], except that
    /// AV1 stops at 7 whatever the capability says. The capability (31 for
    /// AV1 on driver 616.64) counts hierarchical GOPs; with a flat one the
    /// driver refuses more than 7 ("For non-Hierarchical-GOP, number of
    /// B-frames must be <= 7").
    #[must_use]
    pub fn max_b_frames_flat_gop(&self) -> u32 {
        match self.codec {
            Codec::Av1 => self.max_b_frames().min(AV1_MAX_FLAT_GOP_B_FRAMES),
            _ => self.max_b_frames(),
        }
    }

    /// Whether 10-bit encoding is supported.
    #[must_use]
    pub fn supports_10bit(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_10BIT_ENCODE)
    }

    /// Whether 4:4:4 encoding is supported.
    #[must_use]
    pub fn supports_yuv444(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_YUV444_ENCODE)
    }

    /// Whether lossless encoding is supported.
    #[must_use]
    pub fn supports_lossless(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_LOSSLESS_ENCODE)
    }

    /// Whether lookahead is supported.
    #[must_use]
    pub fn supports_lookahead(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD)
    }

    /// Whether the temporal filter ([`crate::Config::temporal_filter`]) is
    /// supported. `false` from a session of API 12.1, which cannot ask.
    #[must_use]
    pub fn supports_temporal_filter(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_FILTER)
    }

    /// The highest [`crate::LookaheadLevel`] supported, 0 to 3. 0 from a
    /// session of API 12.1, which cannot ask (see [`crate::Session::open_with_api`]).
    #[must_use]
    pub fn max_lookahead_level(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD_LEVEL)
    }

    /// Whether temporal adaptive quantization is supported.
    #[must_use]
    pub fn supports_temporal_aq(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ)
    }

    /// Whether intra refresh is supported
    /// ([`Config::intra_refresh`](crate::Config::intra_refresh)).
    #[must_use]
    pub fn supports_intra_refresh(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_INTRA_REFRESH)
    }

    /// Whether reference pictures can be given up after a loss
    /// (`Encoder::invalidate_from`).
    #[must_use]
    pub fn supports_reference_invalidation(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_REF_PIC_INVALIDATION)
    }

    /// Whether weighted prediction is supported.
    #[must_use]
    pub fn supports_weighted_prediction(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_WEIGHTED_PREDICTION)
    }

    /// Whether B-frames can be used as references (the value is the
    /// driver's mode mask; non-zero means some mode is available).
    #[must_use]
    pub fn supports_b_frames_as_reference(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_BFRAME_REF_MODE)
    }

    /// Whether interlaced (field) encoding is supported.
    #[must_use]
    pub fn supports_field_encoding(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_FIELD_ENCODING)
    }

    /// Whether CABAC entropy coding is supported (H.264).
    #[must_use]
    pub fn supports_cabac(&self) -> bool {
        self.flag(abi::NV_ENC_CAPS_SUPPORT_CABAC)
    }

    /// The number of encoder engines on the GPU.
    #[must_use]
    pub fn encoder_engines(&self) -> u32 {
        self.size(abi::NV_ENC_CAPS_NUM_ENCODER_ENGINES)
    }

    /// Whether frames of `width` by `height` pixels are within the codec's
    /// size limits on this GPU.
    ///
    /// The maxima are inclusive. The minima are exclusive for H.264 and
    /// HEVC: at the reported minimum width or height the driver refuses the
    /// encoder ("Frame dimensions are less than the minimum supported
    /// value"), one pixel more on that axis it accepts, odd sizes included.
    ///
    /// AV1 reports a minimum (192x128 on driver 616.64) that is above what
    /// the driver takes: it refuses 129 wide and 65 high with the same
    /// message and encodes 130x66 and everything above, with every preset,
    /// tuning, B-frame count and bit depth tried. For AV1 the minimum is
    /// therefore the smaller of the reported one and 130x66, inclusive
    /// (`docs/plans/nvenc-enc.md`, 15.4).
    #[must_use]
    pub fn supports_size(&self, width: u32, height: u32) -> bool {
        let (min_w, min_h) = match self.codec {
            Codec::Av1 => (
                self.min_width().min(AV1_MIN_WIDTH),
                self.min_height().min(AV1_MIN_HEIGHT),
            ),
            _ => (
                self.min_width().saturating_add(1),
                self.min_height().saturating_add(1),
            ),
        };
        (min_w..=self.max_width()).contains(&width) && (min_h..=self.max_height()).contains(&height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `CodecCapabilities::get` indexes by the capability's number, so the
    /// table must list every capability at its own index, and must end where
    /// the header's count says the list ends.
    #[test]
    fn cap_names_are_in_the_headers_order() {
        for (i, (cap, name)) in CAP_NAMES.iter().enumerate() {
            assert_eq!(cap.0 as usize, i, "{name} is out of order");
        }
        assert_eq!(
            CAP_NAMES.len(),
            abi::NV_ENC_CAPS_EXPOSED_COUNT.0 as usize + 3
        );
    }

    #[test]
    fn guids_round_trip_and_are_distinct() {
        for &codec in Codec::ALL {
            assert_eq!(Codec::from_guid(&codec.guid()), Some(codec));
        }
        for &preset in Preset::ALL {
            assert_eq!(Preset::from_guid(&preset.guid()), Some(preset));
        }
        for &profile in Profile::ALL {
            assert_eq!(Profile::from_guid(&profile.guid()), Some(profile));
        }
        assert_eq!(
            (Codec::ALL.len(), Profile::ALL.len(), Preset::ALL.len()),
            (3, 12, 7)
        );
        // A codec GUID is not a preset or a profile.
        assert_eq!(Preset::from_guid(&Codec::H264.guid()), None);
        assert_eq!(Profile::from_guid(&Codec::H264.guid()), None);
    }

    impl CodecCapabilities {
        /// H.264's, with these answers and no others.
        pub(crate) fn with(values: &[(NV_ENC_CAPS, i32)]) -> Self {
            let mut all = vec![None; CAP_NAMES.len()];
            for (cap, value) in values {
                all[cap.0 as usize] = Some(*value);
            }
            Self {
                codec: Codec::H264,
                profiles: Vec::new(),
                presets: Vec::new(),
                input_formats: Vec::new(),
                unknown_guids: Vec::new(),
                values: all,
            }
        }
    }

    fn caps_with(values: &[(NV_ENC_CAPS, i32)]) -> CodecCapabilities {
        CodecCapabilities::with(values)
    }

    /// The driver's answers on the dev machine (section 14 of the plan):
    /// H.264 reports a minimum of 145x49 and refuses 145x50, 146x49 and
    /// 145x49 itself, takes 146x50 and 147x51; HEVC the same one step
    /// lower. The maxima are taken as reported.
    #[test]
    fn size_limits_are_per_axis_with_exclusive_minima_for_h264_and_hevc() {
        let mut caps = caps_with(&[
            (abi::NV_ENC_CAPS_WIDTH_MIN, 145),
            (abi::NV_ENC_CAPS_HEIGHT_MIN, 49),
            (abi::NV_ENC_CAPS_WIDTH_MAX, 4096),
            (abi::NV_ENC_CAPS_HEIGHT_MAX, 4096),
        ]);
        for codec in [Codec::H264, Codec::Hevc] {
            caps.codec = codec;
            assert!(caps.supports_size(146, 50), "{codec}");
            assert!(caps.supports_size(147, 51), "{codec}");
            assert!(!caps.supports_size(145, 49), "{codec}: the minimum itself");
            assert!(!caps.supports_size(145, 50), "{codec}");
            assert!(!caps.supports_size(146, 49), "{codec}");
            assert!(caps.supports_size(4096, 4096), "{codec}");
            assert!(!caps.supports_size(4097, 1080), "{codec}");
            assert!(!caps.supports_size(1920, 4097), "{codec}");
        }
        // AV1 takes, per axis, the smaller of the reported minimum and the
        // measured 130x66, inclusive: here 130 wide (measured) and 49 high
        // (reported).
        caps.codec = Codec::Av1;
        assert!(caps.supports_size(130, 49));
        assert!(!caps.supports_size(129, 49));
        assert!(!caps.supports_size(130, 48));
    }

    /// AV1 on the dev machine (section 15.4 of the plan): the driver
    /// reports 192x128, refuses 129 wide or 65 high, encodes 130x66.
    #[test]
    fn av1_size_limits_use_the_measured_minimum_under_the_reported_one() {
        let mut caps = caps_with(&[
            (abi::NV_ENC_CAPS_WIDTH_MIN, 192),
            (abi::NV_ENC_CAPS_HEIGHT_MIN, 128),
            (abi::NV_ENC_CAPS_WIDTH_MAX, 8192),
            (abi::NV_ENC_CAPS_HEIGHT_MAX, 8192),
        ]);
        caps.codec = Codec::Av1;
        assert_eq!(
            (caps.min_width(), caps.min_height()),
            (192, 128),
            "as reported"
        );
        for (w, h) in [
            (130, 66),
            (131, 67),
            (144, 128),
            (192, 80),
            (192, 128),
            (8192, 66),
        ] {
            assert!(caps.supports_size(w, h), "{w}x{h}");
        }
        for (w, h) in [
            (129, 66),
            (130, 65),
            (129, 65),
            (128, 128),
            (192, 64),
            (8194, 66),
        ] {
            assert!(!caps.supports_size(w, h), "{w}x{h}");
        }
        // The same minimum for H.264 would be exclusive and far higher.
        caps.codec = Codec::Hevc;
        assert!(!caps.supports_size(192, 128));
        assert!(caps.supports_size(193, 129));
    }

    /// AV1's flat-GOP B-frame cap: the capability's 31 counts hierarchical
    /// GOPs, the driver refuses more than 7 without one.
    #[test]
    fn av1_b_frames_stop_at_7_with_a_flat_gop() {
        let mut caps = caps_with(&[(abi::NV_ENC_CAPS_NUM_MAX_BFRAMES, 31)]);
        caps.codec = Codec::Av1;
        assert_eq!((caps.max_b_frames(), caps.max_b_frames_flat_gop()), (31, 7));
        let mut caps = caps_with(&[(abi::NV_ENC_CAPS_NUM_MAX_BFRAMES, 4)]);
        caps.codec = Codec::Av1;
        assert_eq!(caps.max_b_frames_flat_gop(), 4, "a lower capability wins");
        caps.codec = Codec::Hevc;
        let caps = CodecCapabilities {
            values: caps_with(&[(abi::NV_ENC_CAPS_NUM_MAX_BFRAMES, 5)]).values,
            ..caps
        };
        assert_eq!(caps.max_b_frames_flat_gop(), 5, "HEVC is not capped");
    }

    /// An unanswered capability reads as "not supported" and as size 0, so
    /// no size passes; it never reads as a default that happens to work.
    #[test]
    fn unanswered_capabilities_are_refusals() {
        let caps = caps_with(&[]);
        assert_eq!(caps.get(abi::NV_ENC_CAPS_WIDTH_MAX), None);
        assert!(!caps.supports_10bit());
        assert!(!caps.supports_size(1280, 720));
        assert_eq!(caps.iter().count(), 0);
        // A capability number past the table is `None`, not a panic.
        assert_eq!(caps.get(NV_ENC_CAPS(CAP_NAMES.len() as u32)), None);
        // A negative answer is not a size.
        let odd = caps_with(&[(abi::NV_ENC_CAPS_WIDTH_MAX, -1)]);
        assert_eq!(odd.max_width(), 0);
    }

    #[test]
    fn buffer_formats_have_the_headers_names() {
        assert_eq!(BufferFormat::NV12.to_string(), "NV12");
        assert_eq!(
            BufferFormat(abi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT).to_string(),
            "YUV420_10BIT"
        );
        assert_eq!(
            BufferFormat(NV_ENC_BUFFER_FORMAT(0x8000_0000)).to_string(),
            "unknown format 0x80000000"
        );
    }
}
