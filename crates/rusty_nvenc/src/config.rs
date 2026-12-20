//! What the caller hands the encoder and gets back: [`Config`], [`Frame`]
//! and [`Packet`].
//!
//! Plain data, on every target. This module also holds the pure part of
//! configuring the driver: turning a [`Config`] into the fields of
//! `NV_ENC_CONFIG`. It makes no driver call, so it is unit-tested without a
//! GPU.

use crate::abi::{
    self, NV_ENC_BUFFER_FORMAT, NV_ENC_CONFIG, NV_ENC_CONFIG_AV1, NV_ENC_CONFIG_H264,
    NV_ENC_CONFIG_HEVC, NV_ENC_PIC_TYPE, NV_ENC_QP,
};
use crate::caps::{Codec, Preset, Profile, Tuning};
use crate::Error;

/// The layout of the frames an encoder takes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum PixelFormat {
    /// 8-bit 4:2:0: a luma plane, then one plane of interleaved Cb/Cr
    /// samples at half resolution each way. Frames are [`Frame`]s of `u8`.
    Nv12,
    /// 10-bit 4:2:0 in 16-bit samples, laid out as NV12, each sample's ten
    /// significant bits in the high bits (the low six are ignored). FFmpeg's
    /// `p010le`, NVENC's `NV_ENC_BUFFER_FORMAT_YUV420_10BIT`. Frames are
    /// [`P010Frame`]s (`Frame` of `u16`). HEVC (it encodes Main 10) and AV1
    /// (a 10-bit Main stream).
    P010,
    /// 8-bit blue, green, red, alpha, one byte each: what Windows captures and
    /// games draw. The GPU converts it to 4:2:0 as it encodes. Only as a
    /// Direct3D 11 texture (`Encoder::with_d3d11`), not from CPU memory.
    Bgra8,
}

impl PixelFormat {
    /// The sample type of the format's frames, in bytes; a whole pixel for
    /// [`PixelFormat::Bgra8`].
    #[must_use]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Nv12 => 1,
            Self::P010 => 2,
            Self::Bgra8 => 4,
        }
    }

    /// The driver's buffer format for it.
    #[must_use]
    pub const fn to_abi(self) -> NV_ENC_BUFFER_FORMAT {
        match self {
            Self::Nv12 => abi::NV_ENC_BUFFER_FORMAT_NV12,
            Self::P010 => abi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT,
            Self::Bgra8 => abi::NV_ENC_BUFFER_FORMAT_ARGB,
        }
    }
}

pub(crate) mod sealed {
    /// A buffer of samples of either type.
    #[derive(Debug)]
    pub enum Stored {
        Eight(Vec<u8>),
        Ten(Vec<u16>),
    }

    pub trait Sealed: Sized {
        fn store(samples: Vec<Self>) -> Stored;
        /// The buffer again, or a new one if it holds the other type.
        fn reuse(stored: Stored) -> Vec<Self>;
    }

    impl Sealed for u8 {
        fn store(samples: Vec<Self>) -> Stored {
            Stored::Eight(samples)
        }
        fn reuse(stored: Stored) -> Vec<Self> {
            match stored {
                Stored::Eight(samples) => samples,
                Stored::Ten(_) => Vec::new(),
            }
        }
    }

    impl Sealed for u16 {
        fn store(samples: Vec<Self>) -> Stored {
            Stored::Ten(samples)
        }
        fn reuse(stored: Stored) -> Vec<Self> {
            match stored {
                Stored::Ten(samples) => samples,
                Stored::Eight(_) => Vec::new(),
            }
        }
    }
}

/// A sample type a [`Frame`] can hold: `u8` for [`PixelFormat::Nv12`],
/// `u16` for [`PixelFormat::P010`]. Sealed: no other type implements it.
pub trait Sample: Copy + sealed::Sealed + 'static {
    /// The pixel format whose frames have samples of this type.
    const FORMAT: PixelFormat;
}

impl Sample for u8 {
    const FORMAT: PixelFormat = PixelFormat::Nv12;
}

impl Sample for u16 {
    const FORMAT: PixelFormat = PixelFormat::P010;
}

/// How the encoder spends bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum RateControl {
    /// A fixed quantizer per picture type. No rate control at all: quality is
    /// constant and the size follows the content.
    ConstQp {
        /// QP of intra pictures.
        intra: u8,
        /// QP of P pictures.
        inter_p: u8,
        /// QP of B pictures.
        inter_b: u8,
    },
    /// Constant bitrate (`NV_ENC_PARAMS_RC_CBR`, FFmpeg's `-rc cbr`): the
    /// driver holds [`Bitrate::average`] and keeps every picture inside the
    /// VBV buffer. With a buffer of one frame's worth of bits
    /// ([`Bitrate::one_frame_vbv`]) frame sizes stay even, which is what a
    /// low-latency streaming host wants.
    Cbr(Bitrate),
    /// Variable bitrate (`NV_ENC_PARAMS_RC_VBR`, FFmpeg's `-rc vbr`): the
    /// average is a target, [`Bitrate::max`] a ceiling, and the VBV buffer
    /// bounds the bursts. With a low-latency tuning this is NVENC's
    /// low-latency VBR.
    Vbr(Bitrate),
}

impl RateControl {
    /// Constant QP with the same quantizer for every picture type, as
    /// FFmpeg's `-rc constqp -qp N` gives.
    #[must_use]
    pub const fn const_qp(qp: u8) -> Self {
        Self::ConstQp {
            intra: qp,
            inter_p: qp,
            inter_b: qp,
        }
    }

    /// Constant bitrate at `bits_per_second`, the VBV buffer left to the
    /// driver. Set [`Bitrate::vbv_buffer_size`] for a buffer of your own.
    #[must_use]
    pub const fn cbr(bits_per_second: u32) -> Self {
        Self::Cbr(Bitrate::new(bits_per_second))
    }

    /// Variable bitrate with an average of `average` and a ceiling of `max`
    /// bits per second.
    #[must_use]
    pub const fn vbr(average: u32, max: u32) -> Self {
        let mut b = Bitrate::new(average);
        b.max = Some(max);
        Self::Vbr(b)
    }

    /// The bitrate settings of a bitrate mode; `None` for constant QP.
    #[must_use]
    pub const fn bitrate(&self) -> Option<&Bitrate> {
        match self {
            Self::Cbr(b) | Self::Vbr(b) => Some(b),
            Self::ConstQp { .. } => None,
        }
    }
}

/// The numbers of a bitrate mode ([`RateControl::Cbr`], [`RateControl::Vbr`]).
/// Every value is in bits (per second for the rates). `None` leaves the
/// preset's (driver's) choice in place.
///
/// Build one with [`Bitrate::new`] and set the fields; new settings are added
/// without a breaking release.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Bitrate {
    /// The target bitrate (`averageBitRate`, FFmpeg's `-b:v`).
    pub average: u32,
    /// The peak bitrate (`maxBitRate`, FFmpeg's `-maxrate`). For VBR, the
    /// ceiling; at least `average`.
    pub max: Option<u32>,
    /// The VBV (HRD) buffer size in bits (`vbvBufferSize`, FFmpeg's
    /// `-bufsize`). The driver keeps every picture within it. FFmpeg puts
    /// twice the average here when `-bufsize` is not given; this crate leaves
    /// the driver's default.
    pub vbv_buffer_size: Option<u32>,
    /// How full the VBV buffer is at the start, in bits (`vbvInitialDelay`),
    /// at most the buffer size.
    pub vbv_initial_delay: Option<u32>,
    /// The QPs the rate controller starts from, as (intra, P, B)
    /// (`enableInitialRCQP`, `initialRCQP`; FFmpeg's `-init_qpI`,
    /// `-init_qpP`, `-init_qpB`). FFmpeg's VBR always sets them, by default
    /// to (21, 26, 34); under the low-latency tunings they change the
    /// stream, so matching FFmpeg's VBR bytes needs them.
    pub initial_qp: Option<(u8, u8, u8)>,
}

impl Bitrate {
    /// `average` bits per second, everything else the driver's default.
    #[must_use]
    pub const fn new(average: u32) -> Self {
        Self {
            average,
            max: None,
            vbv_buffer_size: None,
            vbv_initial_delay: None,
            initial_qp: None,
        }
    }

    /// The size of one frame's worth of bits at this average and a frame
    /// rate of `num / den` frames per second, rounded down and at least 1:
    /// the "one-frame VBV" low-latency streaming uses. `None` if `num` is 0.
    #[must_use]
    pub const fn one_frame_vbv(&self, frame_rate: (u32, u32)) -> Option<u32> {
        let (num, den) = frame_rate;
        if num == 0 {
            return None;
        }
        let bits = self.average as u64 * den as u64 / num as u64;
        Some(if bits == 0 {
            1
        } else if bits > u32::MAX as u64 {
            u32::MAX
        } else {
            bits as u32
        })
    }

    /// The checks [`Config::validate`] makes on a bitrate mode.
    fn validate(&self) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        if self.average == 0 {
            return invalid("a bitrate mode needs a non-zero average bitrate");
        }
        if self.max.is_some_and(|m| m < self.average) {
            return invalid("the maximum bitrate must be at least the average");
        }
        if self.vbv_buffer_size == Some(0) {
            return invalid("the VBV buffer size must be non-zero (or None for the default)");
        }
        if let (Some(delay), Some(size)) = (self.vbv_initial_delay, self.vbv_buffer_size) {
            if delay > size {
                return invalid("the VBV initial delay must not exceed the buffer size");
            }
        }
        Ok(())
    }
}

impl RateControl {
    /// The checks on a bitrate mode that need no codec: a non-zero average,
    /// a maximum not below it, a non-zero VBV buffer that holds its initial
    /// delay. A constant QP is checked against the codec by
    /// [`Config::validate`].
    pub(crate) fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Cbr(b) | Self::Vbr(b) => b.validate(),
            Self::ConstQp { .. } => Ok(()),
        }
    }

    /// Writes the mode and its numbers into the preset's rate-control
    /// parameters. Fields a [`Bitrate`] leaves `None` keep the preset's
    /// values.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn apply(&self, rc: &mut abi::NV_ENC_RC_PARAMS) {
        let bitrate = match *self {
            Self::ConstQp {
                intra,
                inter_p,
                inter_b,
            } => {
                rc.rateControlMode = abi::NV_ENC_PARAMS_RC_CONSTQP;
                rc.constQP = NV_ENC_QP {
                    qpInterP: u32::from(inter_p),
                    qpInterB: u32::from(inter_b),
                    qpIntra: u32::from(intra),
                };
                return;
            }
            Self::Cbr(b) => {
                rc.rateControlMode = abi::NV_ENC_PARAMS_RC_CBR;
                b
            }
            Self::Vbr(b) => {
                rc.rateControlMode = abi::NV_ENC_PARAMS_RC_VBR;
                b
            }
        };
        rc.averageBitRate = bitrate.average;
        if let Some(max) = bitrate.max {
            rc.maxBitRate = max;
        }
        if let Some(size) = bitrate.vbv_buffer_size {
            rc.vbvBufferSize = size;
        }
        if let Some(delay) = bitrate.vbv_initial_delay {
            rc.vbvInitialDelay = delay;
        }
        if let Some((intra, inter_p, inter_b)) = bitrate.initial_qp {
            rc.bitfields = abi::NV_ENC_RC_PARAMS::enableInitialRCQP.insert(rc.bitfields, 1);
            rc.initialRCQP = NV_ENC_QP {
                qpInterP: u32::from(inter_p),
                qpInterB: u32::from(inter_b),
                qpIntra: u32::from(intra),
            };
        }
        // FFmpeg writes its `-multipass` (default: disabled) into every
        // bitrate-mode configuration; a one-pass encode is also what low
        // latency wants. (At constant QP the field has no effect.)
        rc.multiPass = abi::NV_ENC_MULTI_PASS_DISABLED;
    }
}

/// H.264 entropy coding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntropyCoding {
    /// Context-adaptive binary arithmetic coding (Main and High profiles).
    Cabac,
    /// Context-adaptive variable-length coding (every profile).
    Cavlc,
}

/// H.264-specific settings. `None` leaves the preset's choice in place.
///
/// Set fields on the `h264` field of a [`Config`]; new settings are added
/// without a breaking release.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub struct H264Options {
    /// Entropy coding mode.
    pub entropy_coding: Option<EntropyCoding>,
    /// Whether the 8x8 transform may be used (High profile).
    pub transform_8x8: Option<bool>,
    /// Whether each picture carries a picture timing SEI message.
    pub picture_timing_sei: Option<bool>,
    /// Whether each IDR carries a buffering period SEI message (HRD). FFmpeg
    /// turns it on under constant bitrate.
    pub buffering_period_sei: Option<bool>,
    /// Whether the SPS carries the bitstream restriction part of the VUI
    /// (motion vector range, reorder depth, DPB size).
    pub bitstream_restriction: Option<bool>,
    /// The number of slices per picture.
    pub slices: Option<u32>,
}

/// HEVC-specific settings. `None` leaves the preset's choice in place.
///
/// Set fields on the `hevc` field of a [`Config`]; new settings are added
/// without a breaking release.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub struct HevcOptions {
    /// Whether each picture carries a picture timing SEI message.
    pub picture_timing_sei: Option<bool>,
    /// Whether each IDR carries a buffering period SEI message (HRD). FFmpeg
    /// turns it on under constant bitrate.
    pub buffering_period_sei: Option<bool>,
    /// The number of slices per picture.
    pub slices: Option<u32>,
    /// Whether each access unit starts with an access unit delimiter.
    pub access_unit_delimiters: Option<bool>,
}

/// AV1-specific settings. `None` leaves the preset's choice in place.
///
/// Set fields on the `av1` field of a [`Config`]; new settings are added
/// without a breaking release.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub struct Av1Options {
    /// Whether the sequence header carries timing information (FFmpeg's
    /// `-timing-info`).
    pub timing_info: Option<bool>,
    /// Encode a 10-bit stream from 8-bit NV12 input (FFmpeg's
    /// `-highbitdepth`). 10-bit (P010) input is always encoded at 10 bits.
    pub high_bit_depth: Option<bool>,
    /// The colour description written into the sequence header.
    pub color: Option<Av1Color>,
}

/// The colour description of an AV1 sequence header (`color_config`), as
/// the numbers of ITU-T H.273, which AV1 uses unchanged.
///
/// [`Av1Color::UNSPECIFIED`] is what FFmpeg's `av1_nvenc` writes for input
/// that does not say otherwise.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct Av1Color {
    /// `color_primaries` (1 is BT.709, 2 unspecified).
    pub primaries: u32,
    /// `transfer_characteristics` (1 is BT.709, 2 unspecified).
    pub transfer: u32,
    /// `matrix_coefficients` (1 is BT.709, 2 unspecified).
    pub matrix: u32,
    /// `color_range`: full range when true, studio (limited) range when
    /// false.
    pub full_range: bool,
}

impl Av1Color {
    /// Primaries, transfer and matrix unspecified (2), limited range.
    pub const UNSPECIFIED: Self = Self {
        primaries: 2,
        transfer: 2,
        matrix: 2,
        full_range: false,
    };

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
}

/// A deliberate mistake in what is sent to the driver, for the negative
/// controls of the test suite: each one must end in a typed error or in a
/// stream whose quality gate fails, never in a stream that passes.
///
/// Only with the `fault-injection` feature, which nothing but the hardware
/// tests enables.
#[cfg(feature = "fault-injection")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Fault {
    /// Send `NV_ENC_INITIALIZE_PARAMS` with this version word.
    InitializeParamsVersion(u32),
    /// Send `NV_ENC_CONFIG` with this version word.
    ConfigVersion(u32),
    /// Send `NV_ENC_PIC_PARAMS` with this version word.
    PicParamsVersion(u32),
    /// Register input surfaces with this row pitch instead of the real one.
    RegisterPitch(u32),
    /// Pass this row pitch in `NV_ENC_PIC_PARAMS` instead of the real one.
    PicParamsPitch(u32),
    /// Register the NV12 surfaces as planar IYUV.
    RegisterAsIyuv,
    /// Send this `pixelBitDepthMinus8` in the HEVC configuration instead of
    /// the one the pixel format needs.
    HevcBitDepthMinus8(u32),
    /// Send this `inputPixelBitDepthMinus8` in the AV1 configuration instead
    /// of the one the pixel format needs.
    Av1InputBitDepthMinus8(u32),
    /// `WatchedEncoder` only: opening the session never returns. The driver is
    /// not called, so this works on a machine without a GPU.
    StuckOpen,
    /// `WatchedEncoder` only: encoding the frame with this number (counted
    /// from 0) never returns.
    StuckEncode(u32),
}

/// Everything needed to start an encoder.
///
/// Build one with [`Config::h264`], [`Config::hevc`] or [`Config::av1`] and
/// change the public fields.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Config {
    /// The codec: [`Codec::H264`], [`Codec::Hevc`] or [`Codec::Av1`].
    pub codec: Codec,
    /// The layout of the frames the encoder takes. [`PixelFormat::P010`]
    /// (10-bit) is for HEVC and AV1.
    pub pixel_format: PixelFormat,
    /// Frame width in pixels. Must be even.
    pub width: u32,
    /// Frame height in pixels. Must be even.
    pub height: u32,
    /// Frame rate as numerator and denominator (30000/1001 for 29.97).
    pub frame_rate: (u32, u32),
    /// Speed/quality preset.
    pub preset: Preset,
    /// What the preset is tuned for. [`Tuning::Lossless`] is refused for
    /// now: it needs settings this crate does not make yet.
    pub tuning: Tuning,
    /// Profile; [`Profile::Auto`] lets the driver choose, except that 10-bit
    /// HEVC input always encodes [`Profile::HevcMain10`] and AV1 always
    /// encodes [`Profile::Av1Main`] (its only profile for 4:2:0).
    pub profile: Profile,
    /// Rate control. QPs run from 0 to 51 for H.264 and HEVC; for AV1 they
    /// are quantizer indices, 0 to 255.
    pub rate_control: RateControl,
    /// Distance between keyframes in frames; `None` keeps the preset's. A
    /// distance of 1 makes every picture a keyframe;
    /// [`Config::INFINITE_GOP`] makes only the first one a keyframe, and the
    /// rest come only when asked for ([`Frame::force_keyframe`]). The
    /// low-latency tunings default to an infinite GOP.
    pub gop_length: Option<u32>,
    /// Consecutive B-frames; `None` keeps the preset's.
    pub b_frames: Option<u32>,
    /// Zero reorder delay (`zeroReorderDelay`, FFmpeg's `-zerolatency 1`):
    /// the driver hands a picture out as soon as it is coded, never holding
    /// it back for reordering. Meant for streams without B-frames; `None`
    /// keeps the preset's.
    pub zero_reorder_delay: Option<bool>,
    /// Spatial adaptive quantization (`enableAQ`, `aqStrength`): fewer bits in
    /// busy areas, more in flat ones. `Some(0)` turns it off, 1 to 15 is its
    /// strength; `None` keeps the preset's (off). Not with constant QP.
    pub spatial_aq: Option<u8>,
    /// Temporal adaptive quantization (`enableTemporalAQ`): more bits for
    /// what stays still across frames. `None` keeps the preset's (off). Not
    /// with constant QP.
    pub temporal_aq: Option<bool>,
    /// H.264 settings. Must be left at their defaults for another codec.
    pub h264: H264Options,
    /// HEVC settings. Must be left at their defaults for another codec.
    pub hevc: HevcOptions,
    /// AV1 settings. Must be left at their defaults for another codec.
    pub av1: Av1Options,
    /// How many pictures the encoder keeps back while the GPU works on
    /// them: `Encoder::receive_packet` hands a picture out only once this
    /// many newer ones have been started. `None` is 0 for the low-latency
    /// tunings; otherwise [`Config::DEFAULT_OUTPUT_DELAY`] when B-frames are
    /// off (`b_frames = Some(0)`) on a preset without lookahead (P1-P5), and
    /// [`Config::REORDER_OUTPUT_DELAY`] when the stream may reorder or look
    /// ahead (B-frames on or left to the preset, or P6/P7). At most
    /// [`Config::MAX_OUTPUT_DELAY`].
    ///
    /// It trades latency for throughput and changes no byte of the stream.
    /// At 0 every packet is collected as soon as its picture has been
    /// started, so the caller waits for the GPU to finish it and the GPU
    /// then waits for the caller to upload the next frame. With a delay the
    /// two overlap. (FFmpeg's `-delay` is the same idea.)
    pub output_delay: Option<u32>,
    /// The largest size [`Encoder::resize`](crate::Encoder::resize) may change
    /// to, as (width, height). `None`: the frame size, and for H.264 twice it
    /// each way (within the GPU's limit). The encoder's buffers are sized for
    /// it. For AV1 it is written into the sequence header, so set it only when
    /// you will resize: the bytes then differ from FFmpeg's.
    pub max_size: Option<(u32, u32)>,
    /// The GPU, by CUDA ordinal. Used by `Encoder::new`, which creates its
    /// own device context.
    pub device: u32,
    /// A deliberate mistake, for the negative controls.
    #[cfg(feature = "fault-injection")]
    pub fault: Option<Fault>,
}

impl Config {
    /// The output delay of the high-quality tuning when
    /// [`Config::output_delay`] is `None` and the stream neither reorders
    /// nor looks ahead.
    pub const DEFAULT_OUTPUT_DELAY: u32 = 2;

    /// The output delay of the high-quality tuning when
    /// [`Config::output_delay`] is `None` and the stream may carry B-frames
    /// or lookahead. Measured natively on Windows (RTX 4060, 1080p, P4 with
    /// two B-frames): 4 is level with 8 for H.264, HEVC and AV1; 2 is level
    /// for the first two and 3% slower for AV1. (It was 8 while uploads still
    /// waited behind queued pictures.) The stream is identical at every delay.
    pub const REORDER_OUTPUT_DELAY: u32 = 4;

    /// The largest [`Config::output_delay`].
    pub const MAX_OUTPUT_DELAY: u32 = 32;

    /// A [`Config::gop_length`] that never repeats: one keyframe at the
    /// start, the rest on request (`NVENC_INFINITE_GOPLENGTH`, FFmpeg's
    /// `-g -1` under a low-latency tuning).
    pub const INFINITE_GOP: u32 = abi::NVENC_INFINITE_GOPLENGTH;

    /// The output delay the encoder runs with: the configured one, or the
    /// tuning's default.
    #[must_use]
    pub fn effective_output_delay(&self) -> u32 {
        self.output_delay.unwrap_or(match self.tuning {
            Tuning::LowLatency | Tuning::UltraLowLatency => 0,
            _ if self.b_frames == Some(0) && !matches!(self.preset, Preset::P6 | Preset::P7) => {
                Self::DEFAULT_OUTPUT_DELAY
            }
            _ => Self::REORDER_OUTPUT_DELAY,
        })
    }

    /// H.264 at `width` by `height`: preset P4, high-quality tuning, the
    /// driver's choice of profile, 30 frames per second, constant QP 23, and
    /// the preset's own keyframe distance and B-frame count.
    #[must_use]
    pub fn h264(width: u32, height: u32) -> Self {
        Self {
            codec: Codec::H264,
            pixel_format: PixelFormat::Nv12,
            width,
            height,
            frame_rate: (30, 1),
            preset: Preset::P4,
            tuning: Tuning::HighQuality,
            profile: Profile::Auto,
            rate_control: RateControl::const_qp(23),
            gop_length: None,
            b_frames: None,
            zero_reorder_delay: None,
            spatial_aq: None,
            temporal_aq: None,
            h264: H264Options::default(),
            hevc: HevcOptions::default(),
            av1: Av1Options::default(),
            output_delay: None,
            max_size: None,
            device: 0,
            #[cfg(feature = "fault-injection")]
            fault: None,
        }
    }

    /// HEVC at `width` by `height` from 8-bit NV12 frames, with the same
    /// defaults as [`Config::h264`]: preset P4, high-quality tuning, the
    /// driver's choice of profile, 30 frames per second, constant QP 23, and
    /// the preset's own keyframe distance and B-frame count.
    ///
    /// For 10-bit input set [`Config::pixel_format`] to
    /// [`PixelFormat::P010`]; the stream is then Main 10.
    #[must_use]
    pub fn hevc(width: u32, height: u32) -> Self {
        Self {
            codec: Codec::Hevc,
            ..Self::h264(width, height)
        }
    }

    /// AV1 at `width` by `height` from 8-bit NV12 frames: preset P4,
    /// high-quality tuning, AV1 Main, 30 frames per second, constant
    /// quantizer index [`Config::DEFAULT_AV1_QP`] for every picture type, and
    /// the preset's own keyframe distance and B-frame count.
    ///
    /// For 10-bit input set [`Config::pixel_format`] to
    /// [`PixelFormat::P010`]; the stream is then 10-bit Main. AV1 encoding
    /// needs an RTX 40 series GPU or later; on older GPUs the encoder refuses
    /// the configuration with [`Error::UnsupportedConfig`].
    #[must_use]
    pub fn av1(width: u32, height: u32) -> Self {
        Self {
            codec: Codec::Av1,
            rate_control: RateControl::const_qp(Self::DEFAULT_AV1_QP),
            ..Self::h264(width, height)
        }
    }

    /// The constant quantizer index of [`Config::av1`]. AV1's index runs
    /// from 0 to 255, so H.264's default of 23 would be close to lossless;
    /// this one gives about the PSNR of H.264 at QP 23.
    pub const DEFAULT_AV1_QP: u8 = 100;

    /// The profile the encoder asks the driver for: the configured one, or
    /// with [`Profile::Auto`], [`Profile::HevcMain10`] for 10-bit HEVC input
    /// (the driver's own choice would not follow the input's bit depth) and
    /// [`Profile::Av1Main`] for AV1 (FFmpeg sets it the same way).
    #[must_use]
    pub fn effective_profile(&self) -> Profile {
        match (self.profile, self.codec, self.pixel_format) {
            (Profile::Auto, Codec::Av1, _) => Profile::Av1Main,
            (Profile::Auto, _, PixelFormat::P010) => Profile::HevcMain10,
            (profile, _, _) => profile,
        }
    }

    /// The largest constant QP of the codec: 51 for H.264 and HEVC, 255
    /// (the largest quantizer index) for AV1.
    #[must_use]
    pub const fn max_qp(&self) -> u8 {
        match self.codec {
            Codec::Av1 => 255,
            _ => MAX_QP,
        }
    }

    /// The bit depth of the stream: 10 for P010 input and for AV1 with
    /// [`Av1Options::high_bit_depth`], 8 otherwise.
    #[must_use]
    pub fn stream_bit_depth(&self) -> u32 {
        let high = self.pixel_format == PixelFormat::P010
            || (self.codec == Codec::Av1 && self.av1.high_bit_depth == Some(true));
        if high {
            10
        } else {
            8
        }
    }

    /// Checks everything that can be checked without a GPU.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] naming the first problem found.
    pub fn validate(&self) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        if self.tuning == Tuning::Lossless {
            return invalid("lossless encoding is not supported yet");
        }
        if self.width == 0 || self.height == 0 {
            return invalid("width and height must be non-zero");
        }
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return invalid("width and height must be even for 4:2:0 input");
        }
        if self.frame_rate.0 == 0 || self.frame_rate.1 == 0 {
            return invalid("the frame rate needs a non-zero numerator and denominator");
        }
        match self.rate_control {
            RateControl::ConstQp {
                intra,
                inter_p,
                inter_b,
            } => {
                if intra.max(inter_p).max(inter_b) > self.max_qp() {
                    return invalid("a QP is at most 51 for H.264 and HEVC");
                }
            }
            RateControl::Cbr(_) | RateControl::Vbr(_) => self.rate_control.validate()?,
        }
        if self.h264.slices == Some(0) || self.hevc.slices == Some(0) {
            return invalid("a picture has at least one slice");
        }
        if self.codec != Codec::H264 && self.h264 != H264Options::default() {
            return invalid("H.264 options are set on a configuration for another codec");
        }
        if self.codec != Codec::Hevc && self.hevc != HevcOptions::default() {
            return invalid("HEVC options are set on a configuration for another codec");
        }
        if self.codec != Codec::Av1 && self.av1 != Av1Options::default() {
            return invalid("AV1 options are set on a configuration for another codec");
        }
        if self.pixel_format == PixelFormat::P010 {
            match self.codec {
                Codec::H264 => return invalid("10-bit (P010) input is for HEVC and AV1 only"),
                Codec::Hevc if !matches!(self.profile, Profile::Auto | Profile::HevcMain10) => {
                    return invalid("10-bit (P010) input needs the Main 10 profile");
                }
                _ => {}
            }
        }
        if self
            .output_delay
            .is_some_and(|d| d > Self::MAX_OUTPUT_DELAY)
        {
            return invalid("the output delay is at most 32 pictures");
        }
        if let Some((w, h)) = self.max_size {
            if w < self.width || h < self.height || w % 2 != 0 || h % 2 != 0 {
                return invalid("the maximum size must be even and at least the frame size");
            }
        }
        if self.spatial_aq.is_some_and(|s| s > 15) {
            return invalid("the spatial AQ strength is 0 (off) to 15");
        }
        let aq = self.spatial_aq.is_some_and(|s| s > 0) || self.temporal_aq == Some(true);
        if aq && matches!(self.rate_control, RateControl::ConstQp { .. }) {
            return invalid("adaptive quantization needs a bitrate mode, not a constant QP");
        }
        if self.gop_length == Some(0) {
            return invalid("the keyframe distance must be at least 1");
        }
        if let (Some(gop), Some(b)) = (self.gop_length, self.b_frames) {
            // A distance of 1 is intra-only and ignores the B-frame count.
            // Otherwise the driver refuses a GOP that does not hold a whole
            // run of B-frames and the P picture after it, plus one.
            if gop != 1 && u64::from(gop) <= u64::from(b) + 1 {
                return invalid("the keyframe distance must be more than the B-frame count plus 1");
            }
        }
        let profile_fits = match self.codec {
            Codec::H264 => matches!(
                self.profile,
                Profile::Auto
                    | Profile::H264Baseline
                    | Profile::H264Main
                    | Profile::H264High
                    | Profile::H264High444
                    | Profile::H264ProgressiveHigh
                    | Profile::H264ConstrainedHigh
            ),
            Codec::Hevc => matches!(
                self.profile,
                Profile::Auto | Profile::HevcMain | Profile::HevcMain10
            ),
            Codec::Av1 => matches!(self.profile, Profile::Auto | Profile::Av1Main),
        };
        if !profile_fits {
            return invalid(match self.codec {
                Codec::H264 => "the profile does not belong to H.264",
                Codec::Hevc if self.profile == Profile::HevcFrext => {
                    "the HEVC range extensions profile (4:4:4) is not supported yet"
                }
                Codec::Hevc => "the profile does not belong to HEVC",
                Codec::Av1 => "the profile does not belong to AV1",
            });
        }
        Ok(())
    }

    /// Writes this configuration over a preset's `NV_ENC_CONFIG`.
    ///
    /// The codec-specific part is handed in separately because it lives in a
    /// union: the caller reads it out of `config` and stores it back.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn apply(&self, config: &mut NV_ENC_CONFIG, h264: &mut NV_ENC_CONFIG_H264) {
        self.apply_common(config);
        // Every keyframe is an IDR, and every IDR carries its parameter
        // sets, so the stream can be cut or joined at any keyframe.
        h264.idrPeriod = config.gopLength;
        h264.bitfields = NV_ENC_CONFIG_H264::repeatSPSPPS.insert(h264.bitfields, 1);
        match self.h264.entropy_coding {
            Some(EntropyCoding::Cabac) => {
                h264.entropyCodingMode = abi::NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
            }
            Some(EntropyCoding::Cavlc) => {
                h264.entropyCodingMode = abi::NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC;
            }
            None => {}
        }
        match self.h264.transform_8x8 {
            Some(true) => {
                h264.adaptiveTransformMode = abi::NV_ENC_H264_ADAPTIVE_TRANSFORM_ENABLE;
            }
            Some(false) => {
                h264.adaptiveTransformMode = abi::NV_ENC_H264_ADAPTIVE_TRANSFORM_DISABLE;
            }
            None => {}
        }
        if let Some(on) = self.h264.picture_timing_sei {
            h264.bitfields =
                NV_ENC_CONFIG_H264::outputPictureTimingSEI.insert(h264.bitfields, u32::from(on));
        }
        if let Some(on) = self.h264.buffering_period_sei {
            h264.bitfields =
                NV_ENC_CONFIG_H264::outputBufferingPeriodSEI.insert(h264.bitfields, u32::from(on));
        }
        if let Some(on) = self.h264.bitstream_restriction {
            h264.h264VUIParameters.bitstreamRestrictionFlag = u32::from(on);
        }
        if let Some(slices) = self.h264.slices {
            // Slice mode 3: `sliceModeData` is the number of slices per picture.
            h264.sliceMode = 3;
            h264.sliceModeData = slices;
        }
    }

    /// Writes this configuration over a preset's `NV_ENC_CONFIG` for HEVC;
    /// the HEVC member of the union is handed in separately, as for
    /// [`Config::apply`].
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn apply_hevc(&self, config: &mut NV_ENC_CONFIG, hevc: &mut NV_ENC_CONFIG_HEVC) {
        self.apply_common(config);
        // As for H.264: every keyframe an IDR with its parameter sets.
        hevc.idrPeriod = config.gopLength;
        let mut bits = NV_ENC_CONFIG_HEVC::repeatSPSPPS.insert(hevc.bitfields, 1);
        // 4:2:0, and the input's bit depth: API 12.1 has one depth for the
        // input and the stream (FFmpeg sets the same two fields).
        bits = NV_ENC_CONFIG_HEVC::chromaFormatIDC.insert(bits, 1);
        let depth_minus_8 = match self.pixel_format {
            PixelFormat::Nv12 | PixelFormat::Bgra8 => 0,
            PixelFormat::P010 => 2,
        };
        #[cfg(feature = "fault-injection")]
        let depth_minus_8 = match self.fault {
            Some(Fault::HevcBitDepthMinus8(n)) => n,
            _ => depth_minus_8,
        };
        bits = NV_ENC_CONFIG_HEVC::pixelBitDepthMinus8.insert(bits, depth_minus_8);
        if let Some(on) = self.hevc.picture_timing_sei {
            bits = NV_ENC_CONFIG_HEVC::outputPictureTimingSEI.insert(bits, u32::from(on));
        }
        if let Some(on) = self.hevc.buffering_period_sei {
            bits = NV_ENC_CONFIG_HEVC::outputBufferingPeriodSEI.insert(bits, u32::from(on));
        }
        if let Some(on) = self.hevc.access_unit_delimiters {
            bits = NV_ENC_CONFIG_HEVC::outputAUD.insert(bits, u32::from(on));
        }
        hevc.bitfields = bits;
        if let Some(slices) = self.hevc.slices {
            // Slice mode 3: `sliceModeData` is the number of slices per picture.
            hevc.sliceMode = 3;
            hevc.sliceModeData = slices;
        }
    }

    /// Writes this configuration over a preset's `NV_ENC_CONFIG` for AV1;
    /// the AV1 member of the union is handed in separately, as for
    /// [`Config::apply`].
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn apply_av1(&self, config: &mut NV_ENC_CONFIG, av1: &mut NV_ENC_CONFIG_AV1) {
        self.apply_common(config);
        // Every keyframe a key frame with the sequence header in front of
        // it, so the stream can be cut or joined at any keyframe (FFmpeg sets
        // the same three fields: MP4 needs the header on every keyframe).
        av1.idrPeriod = config.gopLength;
        let mut bits = NV_ENC_CONFIG_AV1::repeatSeqHdr.insert(av1.bitfields, 1);
        bits = NV_ENC_CONFIG_AV1::disableSeqHdr.insert(bits, 0);
        // Low-overhead OBUs with a size field each (the format of `.obu`
        // files, MP4 and Matroska), not the Annex B length-prefixed format.
        bits = NV_ENC_CONFIG_AV1::outputAnnexBFormat.insert(bits, 0);
        // 4:2:0; the input's bit depth, and the stream's.
        bits = NV_ENC_CONFIG_AV1::chromaFormatIDC.insert(bits, 1);
        let input_minus_8 = match self.pixel_format {
            PixelFormat::Nv12 | PixelFormat::Bgra8 => 0,
            PixelFormat::P010 => 2,
        };
        let stream_minus_8 = self.stream_bit_depth() - 8;
        #[cfg(feature = "fault-injection")]
        let input_minus_8 = match self.fault {
            Some(Fault::Av1InputBitDepthMinus8(n)) => n,
            _ => input_minus_8,
        };
        bits = NV_ENC_CONFIG_AV1::inputPixelBitDepthMinus8.insert(bits, input_minus_8);
        bits = NV_ENC_CONFIG_AV1::pixelBitDepthMinus8.insert(bits, stream_minus_8);
        if let Some(on) = self.av1.timing_info {
            bits = NV_ENC_CONFIG_AV1::enableTimingInfo.insert(bits, u32::from(on));
        }
        av1.bitfields = bits;
        if let Some(color) = self.av1.color {
            av1.colorPrimaries = abi::NV_ENC_VUI_COLOR_PRIMARIES(color.primaries);
            av1.transferCharacteristics = abi::NV_ENC_VUI_TRANSFER_CHARACTERISTIC(color.transfer);
            av1.matrixCoefficients = abi::NV_ENC_VUI_MATRIX_COEFFS(color.matrix);
            av1.colorRange = u32::from(color.full_range);
        }
    }

    /// The codec-independent part of [`Config::apply`],
    /// [`Config::apply_hevc`] and [`Config::apply_av1`].
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    fn apply_common(&self, config: &mut NV_ENC_CONFIG) {
        config.version = abi::NV_ENC_CONFIG_VER;
        let profile = self.effective_profile();
        if profile != Profile::Auto {
            config.profileGUID = profile.guid();
        }
        if let Some(gop) = self.gop_length {
            config.gopLength = gop;
        }
        if let Some(b) = self.b_frames {
            // `frameIntervalP` is the distance between P pictures: one more
            // than the B-frames between them.
            config.frameIntervalP = i32::try_from(b.saturating_add(1)).unwrap_or(i32::MAX);
        }
        if config.gopLength == 1 {
            // Every picture a keyframe: the header's value for "intra only"
            // is a P distance of 0, and there is nothing to put B-frames
            // between. (FFmpeg does the same for `-g 1`.)
            config.frameIntervalP = 0;
        }
        if let Some(on) = self.zero_reorder_delay {
            config.rcParams.bitfields = abi::NV_ENC_RC_PARAMS::zeroReorderDelay
                .insert(config.rcParams.bitfields, u32::from(on));
        }
        let rc = &mut config.rcParams;
        if let Some(strength) = self.spatial_aq {
            rc.bitfields =
                abi::NV_ENC_RC_PARAMS::enableAQ.insert(rc.bitfields, u32::from(strength > 0));
            rc.bitfields =
                abi::NV_ENC_RC_PARAMS::aqStrength.insert(rc.bitfields, u32::from(strength));
        }
        if let Some(on) = self.temporal_aq {
            rc.bitfields =
                abi::NV_ENC_RC_PARAMS::enableTemporalAQ.insert(rc.bitfields, u32::from(on));
        }
        self.rate_control.apply(&mut config.rcParams);
    }
}

/// The largest quantizer NVENC takes at constant QP, for H.264 and HEVC
/// (the driver's range at 10 bits too).
const MAX_QP: u8 = 51;

/// One 4:2:0 picture to encode, in NV12 layout: a luma plane, then one plane
/// of interleaved Cb/Cr samples at half resolution each way.
///
/// `S` is the sample type: `u8` for 8-bit NV12 (the default, and what
/// [`Frame::from_nv12`] makes), `u16` for 10-bit P010 ([`P010Frame`],
/// [`Frame::from_p010`]), whose samples hold their ten bits in the high bits.
/// Strides count samples, so for `u8` they are bytes.
///
/// The planes are borrowed. The encoder uploads them to the GPU during the
/// call that takes the frame and keeps no reference afterwards.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a, S: Sample = u8> {
    /// Luma: `height` rows of `width` samples, `y_stride` samples apart.
    pub y: &'a [S],
    /// Samples from one luma row to the next; at least `width`.
    pub y_stride: usize,
    /// Chroma: `height / 2` rows of `width / 2` Cb/Cr pairs (`width`
    /// samples), `uv_stride` samples apart.
    pub uv: &'a [S],
    /// Samples from one chroma row to the next; at least `width`.
    pub uv_stride: usize,
    /// Presentation timestamp, in any unit the caller likes; it comes back
    /// on the packet unchanged.
    pub pts: u64,
    /// Duration, in the same unit; it comes back on the packet unchanged.
    pub duration: u64,
    /// Ask for a keyframe (IDR) here.
    pub force_keyframe: bool,
}

/// One 10-bit 4:2:0 picture in P010 layout: [`Frame`] of 16-bit samples.
pub type P010Frame<'a> = Frame<'a, u16>;

impl<'a> Frame<'a, u8> {
    /// A frame over one contiguous NV12 buffer with no row padding: `width *
    /// height` luma bytes followed by `width * height / 2` chroma bytes.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if `data` is shorter than that.
    pub fn from_nv12(data: &'a [u8], width: u32, height: u32, pts: u64) -> Result<Self, Error> {
        Self::split(data, width, height, pts)
    }
}

impl<'a> Frame<'a, u16> {
    /// A frame over one contiguous P010 buffer with no row padding: `width *
    /// height` luma samples followed by `width * height / 2` chroma samples,
    /// each sample's ten bits in its high bits.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if `data` is shorter than that.
    pub fn from_p010(data: &'a [u16], width: u32, height: u32, pts: u64) -> Result<Self, Error> {
        Self::split(data, width, height, pts)
    }
}

impl<'a, S: Sample> Frame<'a, S> {
    fn split(data: &'a [S], width: u32, height: u32, pts: u64) -> Result<Self, Error> {
        let (w, h) = (width as usize, height as usize);
        let luma = w.checked_mul(h);
        let total = luma.and_then(|l| l.checked_add(l / 2));
        match (luma, total) {
            (Some(luma), Some(total)) if data.len() >= total => Ok(Self {
                y: &data[..luma],
                y_stride: w,
                uv: &data[luma..total],
                uv_stride: w,
                pts,
                duration: 0,
                force_keyframe: false,
            }),
            _ => Err(Error::InvalidFrame {
                reason: "the buffer is shorter than one frame of this size",
            }),
        }
    }
}

/// The kind of picture a packet holds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum PictureType {
    /// Instantaneous decoder refresh: a keyframe a decoder can start at.
    Idr,
    /// Intra picture that is not a decoder refresh point.
    I,
    /// Forward-predicted picture.
    P,
    /// Bidirectionally predicted picture.
    B,
    /// Any other value the driver reports (the raw `NV_ENC_PIC_TYPE`).
    Other(u32),
}

impl PictureType {
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn from_abi(t: NV_ENC_PIC_TYPE) -> Self {
        match t {
            abi::NV_ENC_PIC_TYPE_IDR => Self::Idr,
            abi::NV_ENC_PIC_TYPE_I => Self::I,
            abi::NV_ENC_PIC_TYPE_P | abi::NV_ENC_PIC_TYPE_NONREF_P => Self::P,
            abi::NV_ENC_PIC_TYPE_B | abi::NV_ENC_PIC_TYPE_BI => Self::B,
            other => Self::Other(other.0),
        }
    }
}

/// One encoded picture: an access unit in Annex B byte-stream form (H.264
/// and HEVC), or for AV1 one temporal unit of low-overhead OBUs (a temporal
/// delimiter first, then the sequence header on key frames, then the frame
/// OBUs; with B-frames a hidden frame can travel with the frame shown).
///
/// Packets come out in decode order, which differs from the order frames
/// went in only when B-frames are on, and then only for H.264 and HEVC: an
/// AV1 encoder codes the future frame hidden inside an earlier temporal unit
/// and shows it later, so its packets stay in input order.
///
/// Only the encoder makes packets; new fields are added without a breaking
/// release.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Packet {
    /// The bitstream.
    pub data: Vec<u8>,
    /// The timestamp of the frame this packet encodes, as given on the
    /// [`Frame`].
    pub pts: u64,
    /// The decode timestamp, in the unit of `pts`: when a container should
    /// hand the packet to a decoder. Without B-frames, and always for AV1
    /// (whose packets stay in input order), it is `pts`. With B-frames in
    /// H.264 and HEVC, packets take the frames' timestamps in input order,
    /// shifted back by the B-frame count, so it can be negative at the start
    /// of a stream. For frame timestamps that rise it rises from packet to
    /// packet and is never after `pts`.
    pub dts: i64,
    /// The frame's duration, as given on the [`Frame`].
    pub duration: u64,
    /// Whether a decoder can start here (an IDR picture; for HEVC an
    /// `IDR_W_RADL` or `IDR_N_LP` one; for AV1 a shown key frame).
    pub keyframe: bool,
    /// The picture type the driver chose.
    pub picture_type: PictureType,
    /// The position of the frame in input order, counted from 0.
    pub frame_index: u32,
    /// The average quantizer the driver reports for the picture.
    pub average_qp: u32,
}

/// An encoded picture borrowed from the driver's output buffer, as handed to
/// the closure of `Encoder::receive_packet_with`. The fields are those of
/// [`Packet`], with `data` borrowed instead of owned: it is valid only
/// inside the closure, and copying it out costs what
/// `Encoder::receive_packet` would have cost.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct PacketRef<'a> {
    /// The bitstream, read straight from the driver's buffer.
    pub data: &'a [u8],
    /// As [`Packet::pts`].
    pub pts: u64,
    /// As [`Packet::dts`].
    pub dts: i64,
    /// As [`Packet::duration`].
    pub duration: u64,
    /// As [`Packet::keyframe`].
    pub keyframe: bool,
    /// As [`Packet::picture_type`].
    pub picture_type: PictureType,
    /// As [`Packet::frame_index`].
    pub frame_index: u32,
    /// As [`Packet::average_qp`].
    pub average_qp: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Zeroed;

    /// The default output delay follows the tuning; a configured one wins.
    #[test]
    fn the_output_delay_defaults_by_tuning() {
        let mut c = Config::h264(1280, 720);
        // B-frames left to the preset: the stream may reorder.
        assert_eq!(c.effective_output_delay(), Config::REORDER_OUTPUT_DELAY);
        c.b_frames = Some(2);
        assert_eq!(c.effective_output_delay(), Config::REORDER_OUTPUT_DELAY);
        c.b_frames = Some(0);
        assert_eq!(c.effective_output_delay(), Config::DEFAULT_OUTPUT_DELAY);
        // P6/P7 look ahead even without B-frames.
        c.preset = Preset::P7;
        assert_eq!(c.effective_output_delay(), Config::REORDER_OUTPUT_DELAY);
        c.preset = Preset::P1;
        assert_eq!(c.effective_output_delay(), Config::DEFAULT_OUTPUT_DELAY);
        c.tuning = Tuning::LowLatency;
        assert_eq!(c.effective_output_delay(), 0);
        c.tuning = Tuning::UltraLowLatency;
        assert_eq!(c.effective_output_delay(), 0);
        c.output_delay = Some(5);
        assert_eq!(c.effective_output_delay(), 5);
        c.tuning = Tuning::HighQuality;
        c.output_delay = Some(0);
        assert_eq!(c.effective_output_delay(), 0);
    }

    #[test]
    fn validation_names_each_problem() {
        let ok = Config::h264(1280, 720);
        assert_eq!(ok.validate(), Ok(()));
        let reason = |c: &Config| match c.validate() {
            Err(Error::InvalidConfig { reason }) => reason,
            other => panic!("expected InvalidConfig, got {other:?}"),
        };
        let mut c = ok.clone();
        c.width = 1279;
        assert!(reason(&c).contains("even"));
        c = ok.clone();
        c.height = 0;
        assert!(reason(&c).contains("non-zero"));
        c = ok.clone();
        c.codec = Codec::Av1;
        assert_eq!(c.validate(), Ok(()), "every codec NVENC has is encoded");
        c.profile = Profile::H264High;
        assert!(reason(&c).contains("does not belong to AV1"));
        c = ok.clone();
        c.tuning = Tuning::Lossless;
        assert!(reason(&c).contains("lossless"));
        c = ok.clone();
        c.frame_rate = (30, 0);
        assert!(reason(&c).contains("frame rate"));
        c = ok.clone();
        c.output_delay = Some(Config::MAX_OUTPUT_DELAY);
        assert_eq!(c.validate(), Ok(()));
        c.output_delay = Some(Config::MAX_OUTPUT_DELAY + 1);
        assert!(reason(&c).contains("output delay"));
        c = ok.clone();
        c.rate_control = RateControl::const_qp(52);
        assert!(reason(&c).contains("51"));
        c.rate_control = RateControl::const_qp(51);
        assert_eq!(c.validate(), Ok(()), "51 is the last valid QP");
        c = ok.clone();
        c.gop_length = Some(0);
        assert!(reason(&c).contains("keyframe"));
        // GOP against B-frames: the driver's own rule, at its boundary.
        c = ok.clone();
        (c.gop_length, c.b_frames) = (Some(3), Some(2));
        assert!(reason(&c).contains("B-frame count plus 1"));
        (c.gop_length, c.b_frames) = (Some(4), Some(2));
        assert_eq!(
            c.validate(),
            Ok(()),
            "4 is the first GOP that holds 2 B-frames"
        );
        (c.gop_length, c.b_frames) = (Some(2), Some(0));
        assert_eq!(c.validate(), Ok(()));
        (c.gop_length, c.b_frames) = (Some(1), Some(3));
        assert_eq!(c.validate(), Ok(()), "intra-only ignores the B-frame count");
        (c.gop_length, c.b_frames) = (Some(5), Some(u32::MAX));
        assert!(reason(&c).contains("B-frame count plus 1"), "no overflow");
        c = ok.clone();
        c.profile = Profile::HevcMain;
        assert!(reason(&c).contains("profile"));
        c = ok.clone();
        c.pixel_format = PixelFormat::P010;
        assert!(reason(&c).contains("HEVC and AV1 only"), "no 10-bit H.264");
        c = ok.clone();
        c.hevc.slices = Some(2);
        assert!(reason(&c).contains("HEVC options"));
    }

    #[test]
    fn hevc_validation_names_each_problem() {
        let ok = Config::hevc(1920, 1080);
        assert_eq!(
            (ok.codec, ok.pixel_format),
            (Codec::Hevc, PixelFormat::Nv12)
        );
        assert_eq!(ok.validate(), Ok(()));
        let reason = |c: &Config| match c.validate() {
            Err(Error::InvalidConfig { reason }) => reason,
            other => panic!("expected InvalidConfig, got {other:?}"),
        };
        let mut c = ok.clone();
        for profile in [Profile::Auto, Profile::HevcMain, Profile::HevcMain10] {
            c.profile = profile;
            assert_eq!(c.validate(), Ok(()), "{profile:?}");
        }
        c.profile = Profile::H264High;
        assert!(reason(&c).contains("does not belong to HEVC"));
        c.profile = Profile::HevcFrext;
        assert!(reason(&c).contains("not supported yet"));
        c = ok.clone();
        c.pixel_format = PixelFormat::P010;
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(c.effective_profile(), Profile::HevcMain10);
        c.profile = Profile::HevcMain10;
        assert_eq!(c.validate(), Ok(()));
        c.profile = Profile::HevcMain;
        assert!(reason(&c).contains("Main 10"), "Main is 8-bit only");
        c = ok.clone();
        c.h264.entropy_coding = Some(EntropyCoding::Cavlc);
        assert!(reason(&c).contains("H.264 options"));
        c = ok.clone();
        c.hevc.slices = Some(0);
        assert!(reason(&c).contains("slice"));
        c.hevc.slices = Some(1);
        assert_eq!(c.validate(), Ok(()));
        c.rate_control = RateControl::const_qp(52);
        assert!(reason(&c).contains("51"));
        // The rules that do not depend on the codec hold for HEVC too.
        c = ok.clone();
        (c.gop_length, c.b_frames) = (Some(3), Some(2));
        assert!(reason(&c).contains("B-frame count plus 1"));
        c = ok.clone();
        c.width = 321;
        assert!(reason(&c).contains("even"));
        // 8-bit input keeps the driver's choice of profile.
        assert_eq!(ok.effective_profile(), Profile::Auto);
    }

    /// The HEVC fields are written where the H.264 ones are, the preset's
    /// own choices survive where the config says `None`, and the bit depth
    /// follows the pixel format.
    #[test]
    fn apply_hevc_sets_depth_profile_and_options() {
        let mut preset = NV_ENC_CONFIG::ZERO;
        preset.gopLength = 250;
        preset.frameIntervalP = 4;
        preset.profileGUID = abi::NV_ENC_HEVC_PROFILE_MAIN_GUID;
        let mut hevc_preset = NV_ENC_CONFIG_HEVC::ZERO;
        hevc_preset.bitfields = NV_ENC_CONFIG_HEVC::outputBufferingPeriodSEI.insert(0, 1);
        hevc_preset.level = 120;

        let (mut cfg, mut hevc) = (preset, hevc_preset);
        let mut c = Config::hevc(1280, 720);
        c.apply_hevc(&mut cfg, &mut hevc);
        assert_eq!(cfg.version, abi::NV_ENC_CONFIG_VER);
        assert_eq!((cfg.gopLength, cfg.frameIntervalP), (250, 4));
        assert!(cfg.profileGUID == abi::NV_ENC_HEVC_PROFILE_MAIN_GUID);
        assert_eq!(cfg.rcParams.rateControlMode, abi::NV_ENC_PARAMS_RC_CONSTQP);
        assert_eq!(hevc.idrPeriod, 250);
        assert_eq!(hevc.level, 120, "left alone");
        let field = |f: abi::Bits, bits| f.extract(bits);
        assert_eq!(field(NV_ENC_CONFIG_HEVC::repeatSPSPPS, hevc.bitfields), 1);
        assert_eq!(
            field(NV_ENC_CONFIG_HEVC::chromaFormatIDC, hevc.bitfields),
            1
        );
        assert_eq!(
            field(NV_ENC_CONFIG_HEVC::pixelBitDepthMinus8, hevc.bitfields),
            0
        );
        assert_eq!(
            field(NV_ENC_CONFIG_HEVC::outputBufferingPeriodSEI, hevc.bitfields),
            1,
            "other bits of the unit are left alone"
        );
        assert_eq!(
            field(NV_ENC_CONFIG_HEVC::outputPictureTimingSEI, hevc.bitfields),
            0
        );
        assert_eq!((hevc.sliceMode, hevc.sliceModeData), (0, 0));

        let (mut cfg, mut hevc) = (preset, hevc_preset);
        c.pixel_format = PixelFormat::P010;
        c.hevc.picture_timing_sei = Some(true);
        c.hevc.access_unit_delimiters = Some(true);
        c.hevc.slices = Some(1);
        c.gop_length = Some(1);
        c.apply_hevc(&mut cfg, &mut hevc);
        assert!(cfg.profileGUID == abi::NV_ENC_HEVC_PROFILE_MAIN10_GUID);
        assert_eq!(
            field(NV_ENC_CONFIG_HEVC::pixelBitDepthMinus8, hevc.bitfields),
            2
        );
        assert_eq!(
            field(NV_ENC_CONFIG_HEVC::outputPictureTimingSEI, hevc.bitfields),
            1
        );
        assert_eq!(field(NV_ENC_CONFIG_HEVC::outputAUD, hevc.bitfields), 1);
        assert_eq!((hevc.sliceMode, hevc.sliceModeData), (3, 1));
        assert_eq!(
            (cfg.gopLength, cfg.frameIntervalP, hevc.idrPeriod),
            (1, 0, 1),
            "intra-only"
        );
    }

    #[test]
    fn av1_validation_names_each_problem() {
        let ok = Config::av1(1920, 1080);
        assert_eq!((ok.codec, ok.pixel_format), (Codec::Av1, PixelFormat::Nv12));
        assert_eq!(
            ok.rate_control,
            RateControl::const_qp(Config::DEFAULT_AV1_QP)
        );
        assert_eq!(ok.validate(), Ok(()));
        let reason = |c: &Config| match c.validate() {
            Err(Error::InvalidConfig { reason }) => reason,
            other => panic!("expected InvalidConfig, got {other:?}"),
        };
        // AV1's quantizer index runs to 255; H.264 and HEVC stop at 51.
        let mut c = ok.clone();
        c.rate_control = RateControl::const_qp(255);
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(c.max_qp(), 255);
        c.codec = Codec::Hevc;
        assert!(reason(&c).contains("51"));
        // Profiles.
        let mut c = ok.clone();
        for profile in [Profile::Auto, Profile::Av1Main] {
            c.profile = profile;
            assert_eq!(c.validate(), Ok(()), "{profile:?}");
            assert_eq!(c.effective_profile(), Profile::Av1Main);
        }
        c.profile = Profile::HevcMain10;
        assert!(reason(&c).contains("does not belong to AV1"));
        // 10-bit: from P010, and from NV12 with high bit depth.
        let mut c = ok.clone();
        c.pixel_format = PixelFormat::P010;
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(
            (c.effective_profile(), c.stream_bit_depth()),
            (Profile::Av1Main, 10)
        );
        let mut c = ok.clone();
        assert_eq!(c.stream_bit_depth(), 8);
        c.av1.high_bit_depth = Some(true);
        assert_eq!((c.validate(), c.stream_bit_depth()), (Ok(()), 10));
        // Options of another codec, and AV1 options on another codec.
        let mut c = ok.clone();
        c.hevc.slices = Some(1);
        assert!(reason(&c).contains("HEVC options"));
        let mut c = Config::hevc(1920, 1080);
        c.av1.timing_info = Some(true);
        assert!(reason(&c).contains("AV1 options"));
        let mut c = Config::h264(1920, 1080);
        c.pixel_format = PixelFormat::P010;
        assert!(reason(&c).contains("HEVC and AV1 only"));
        // The codec-independent rules hold for AV1 too.
        let mut c = ok.clone();
        (c.gop_length, c.b_frames) = (Some(3), Some(2));
        assert!(reason(&c).contains("B-frame count plus 1"));
        c = ok.clone();
        c.height = 1079;
        assert!(reason(&c).contains("even"));
    }

    /// The AV1 fields are written where FFmpeg writes them; the preset's
    /// choices survive where the config says `None`.
    #[test]
    fn apply_av1_sets_depth_sequence_header_and_options() {
        let mut preset = NV_ENC_CONFIG::ZERO;
        preset.gopLength = 250;
        preset.frameIntervalP = 4;
        let mut av1_preset = NV_ENC_CONFIG_AV1::ZERO;
        // What driver 616.64's P4 preset holds: 4:2:0, level auto, the
        // colour description unspecified.
        av1_preset.bitfields = NV_ENC_CONFIG_AV1::chromaFormatIDC.insert(0, 1);
        av1_preset.level = 24;
        av1_preset.colorPrimaries = abi::NV_ENC_VUI_COLOR_PRIMARIES_UNSPECIFIED;
        av1_preset.numTileColumns = 0;

        let field = |f: abi::Bits, bits| f.extract(bits);
        let (mut cfg, mut av1) = (preset, av1_preset);
        let mut c = Config::av1(1280, 720);
        c.apply_av1(&mut cfg, &mut av1);
        assert_eq!(cfg.version, abi::NV_ENC_CONFIG_VER);
        assert!(cfg.profileGUID == abi::NV_ENC_AV1_PROFILE_MAIN_GUID);
        assert_eq!((cfg.gopLength, cfg.frameIntervalP), (250, 4));
        let qp = cfg.rcParams.constQP;
        assert_eq!(
            (qp.qpIntra, qp.qpInterP, qp.qpInterB),
            (100, 100, 100),
            "one quantizer index for every picture type"
        );
        assert_eq!(av1.idrPeriod, 250);
        assert_eq!(av1.level, 24, "left alone");
        assert_eq!(field(NV_ENC_CONFIG_AV1::repeatSeqHdr, av1.bitfields), 1);
        assert_eq!(field(NV_ENC_CONFIG_AV1::disableSeqHdr, av1.bitfields), 0);
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::outputAnnexBFormat, av1.bitfields),
            0
        );
        assert_eq!(field(NV_ENC_CONFIG_AV1::chromaFormatIDC, av1.bitfields), 1);
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::inputPixelBitDepthMinus8, av1.bitfields),
            0
        );
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::pixelBitDepthMinus8, av1.bitfields),
            0
        );
        assert_eq!(field(NV_ENC_CONFIG_AV1::enableTimingInfo, av1.bitfields), 0);
        assert_eq!((av1.numTileColumns, av1.numTileRows), (0, 0));
        assert_eq!(
            av1.colorPrimaries,
            abi::NV_ENC_VUI_COLOR_PRIMARIES_UNSPECIFIED
        );

        let (mut cfg, mut av1) = (preset, av1_preset);
        c.pixel_format = PixelFormat::P010;
        c.av1.timing_info = Some(true);
        c.av1.color = Some(Av1Color::new(1, 1, 1, true));
        c.gop_length = Some(1);
        c.apply_av1(&mut cfg, &mut av1);
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::inputPixelBitDepthMinus8, av1.bitfields),
            2
        );
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::pixelBitDepthMinus8, av1.bitfields),
            2
        );
        assert_eq!(field(NV_ENC_CONFIG_AV1::enableTimingInfo, av1.bitfields), 1);
        assert_eq!(
            (
                av1.colorPrimaries.0,
                av1.transferCharacteristics.0,
                av1.matrixCoefficients.0,
                av1.colorRange
            ),
            (1, 1, 1, 1)
        );
        assert_eq!(
            (cfg.gopLength, cfg.frameIntervalP, av1.idrPeriod),
            (1, 0, 1),
            "intra-only"
        );

        // 8-bit input, 10-bit stream.
        let (mut cfg, mut av1) = (preset, av1_preset);
        let mut c = Config::av1(1280, 720);
        c.av1.high_bit_depth = Some(true);
        c.apply_av1(&mut cfg, &mut av1);
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::inputPixelBitDepthMinus8, av1.bitfields),
            0
        );
        assert_eq!(
            field(NV_ENC_CONFIG_AV1::pixelBitDepthMinus8, av1.bitfields),
            2
        );
    }

    /// The preset's own choices survive wherever the config says `None`, and
    /// are replaced wherever it says something.
    #[test]
    fn apply_overrides_only_what_is_set() {
        let mut preset = NV_ENC_CONFIG::ZERO;
        preset.gopLength = 250;
        preset.frameIntervalP = 4;
        preset.profileGUID = abi::NV_ENC_H264_PROFILE_HIGH_GUID;
        preset.rcParams.rateControlMode = abi::NV_ENC_PARAMS_RC_VBR;
        let mut h264_preset = NV_ENC_CONFIG_H264::ZERO;
        h264_preset.entropyCodingMode = abi::NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        h264_preset.bitfields = NV_ENC_CONFIG_H264::outputAUD.insert(0, 1);

        let (mut cfg, mut h264) = (preset, h264_preset);
        let mut c = Config::h264(1280, 720);
        c.rate_control = RateControl::ConstQp {
            intra: 20,
            inter_p: 23,
            inter_b: 25,
        };
        c.apply(&mut cfg, &mut h264);
        assert_eq!(cfg.version, abi::NV_ENC_CONFIG_VER);
        assert_eq!((cfg.gopLength, cfg.frameIntervalP), (250, 4));
        assert!(cfg.profileGUID == abi::NV_ENC_H264_PROFILE_HIGH_GUID);
        assert_eq!(cfg.rcParams.rateControlMode, abi::NV_ENC_PARAMS_RC_CONSTQP);
        let qp = cfg.rcParams.constQP;
        assert_eq!((qp.qpIntra, qp.qpInterP, qp.qpInterB), (20, 23, 25));
        assert_eq!(h264.idrPeriod, 250);
        assert_eq!(
            h264.entropyCodingMode,
            abi::NV_ENC_H264_ENTROPY_CODING_MODE_CABAC
        );
        assert_eq!(NV_ENC_CONFIG_H264::repeatSPSPPS.extract(h264.bitfields), 1);
        assert_eq!(
            NV_ENC_CONFIG_H264::outputAUD.extract(h264.bitfields),
            1,
            "other bitfields of the unit are left alone"
        );

        let (mut cfg, mut h264) = (preset, h264_preset);
        c.gop_length = Some(30);
        c.b_frames = Some(0);
        c.profile = Profile::H264Main;
        c.h264.entropy_coding = Some(EntropyCoding::Cavlc);
        c.h264.transform_8x8 = Some(false);
        c.apply(&mut cfg, &mut h264);
        assert_eq!((cfg.gopLength, cfg.frameIntervalP), (30, 1));
        assert!(cfg.profileGUID == abi::NV_ENC_H264_PROFILE_MAIN_GUID);
        assert_eq!(h264.idrPeriod, 30);
        assert_eq!(
            h264.entropyCodingMode,
            abi::NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC
        );
        assert_eq!(
            h264.adaptiveTransformMode,
            abi::NV_ENC_H264_ADAPTIVE_TRANSFORM_DISABLE
        );
        assert_eq!((h264.sliceMode, h264.sliceModeData), (0, 0), "left alone");
        c.h264.slices = Some(4);
        c.h264.picture_timing_sei = Some(true);
        c.h264.bitstream_restriction = Some(true);
        c.apply(&mut cfg, &mut h264);
        assert_eq!((h264.sliceMode, h264.sliceModeData), (3, 4));
        assert_eq!(
            NV_ENC_CONFIG_H264::outputPictureTimingSEI.extract(h264.bitfields),
            1
        );
        assert_eq!(h264.h264VUIParameters.bitstreamRestrictionFlag, 1);
        // Two B-frames means a P picture every third frame.
        c.b_frames = Some(2);
        c.apply(&mut cfg, &mut h264);
        assert_eq!(cfg.frameIntervalP, 3);
        // A keyframe distance of 1 is intra-only, whatever was asked of B.
        c.gop_length = Some(1);
        c.apply(&mut cfg, &mut h264);
        assert_eq!(
            (cfg.gopLength, cfg.frameIntervalP, h264.idrPeriod),
            (1, 0, 1)
        );
        // 2 is the first distance that has a P picture again.
        c.gop_length = Some(2);
        c.b_frames = Some(0);
        c.apply(&mut cfg, &mut h264);
        assert_eq!((cfg.gopLength, cfg.frameIntervalP), (2, 1));
    }

    /// The bitrate modes: what is checked, and what is written over the
    /// preset (only the fields that are set, plus one pass).
    #[test]
    fn bitrate_modes_validate_and_apply() {
        let reason = |c: &Config| match c.validate() {
            Err(Error::InvalidConfig { reason }) => reason,
            other => panic!("expected InvalidConfig, got {other:?}"),
        };
        let mut c = Config::hevc(1920, 1080);
        c.rate_control = RateControl::cbr(20_000_000);
        assert_eq!(c.validate(), Ok(()));
        c.rate_control = RateControl::cbr(0);
        assert!(reason(&c).contains("non-zero average"));
        c.rate_control = RateControl::vbr(5_000_000, 4_000_000);
        assert!(reason(&c).contains("at least the average"));
        c.rate_control = RateControl::vbr(5_000_000, 5_000_000);
        assert_eq!(c.validate(), Ok(()));
        let mut b = Bitrate::new(8_000_000);
        b.vbv_buffer_size = Some(0);
        c.rate_control = RateControl::Cbr(b);
        assert!(reason(&c).contains("VBV buffer size"));
        b.vbv_buffer_size = Some(100_000);
        b.vbv_initial_delay = Some(100_001);
        c.rate_control = RateControl::Cbr(b);
        assert!(reason(&c).contains("initial delay"));
        b.vbv_initial_delay = Some(100_000);
        c.rate_control = RateControl::Cbr(b);
        assert_eq!(c.validate(), Ok(()));

        // One frame's worth of bits, in the unit the driver counts.
        let b = Bitrate::new(20_000_000);
        assert_eq!(b.one_frame_vbv((60, 1)), Some(333_333));
        assert_eq!(b.one_frame_vbv((60_000, 1001)), Some(333_666));
        assert_eq!(b.one_frame_vbv((0, 1)), None);
        assert_eq!(Bitrate::new(1).one_frame_vbv((60, 1)), Some(1), "never 0");

        let mut preset = NV_ENC_CONFIG::ZERO;
        preset.rcParams.rateControlMode = abi::NV_ENC_PARAMS_RC_VBR;
        preset.rcParams.maxBitRate = 7;
        preset.rcParams.vbvBufferSize = 8;
        preset.rcParams.vbvInitialDelay = 9;
        preset.rcParams.multiPass = abi::NV_ENC_TWO_PASS_QUARTER_RESOLUTION;
        let mut hevc = NV_ENC_CONFIG_HEVC::ZERO;
        let mut cfg = preset;
        let mut c = Config::hevc(1920, 1080);
        c.rate_control = RateControl::cbr(6_000_000);
        c.apply_hevc(&mut cfg, &mut hevc);
        let rc = cfg.rcParams;
        assert_eq!(rc.rateControlMode, abi::NV_ENC_PARAMS_RC_CBR);
        assert_eq!(
            (
                rc.averageBitRate,
                rc.maxBitRate,
                rc.vbvBufferSize,
                rc.vbvInitialDelay
            ),
            (6_000_000, 7, 8, 9),
            "unset fields keep the preset's"
        );
        assert_eq!(rc.multiPass, abi::NV_ENC_MULTI_PASS_DISABLED);
        assert_eq!(
            abi::NV_ENC_RC_PARAMS::zeroReorderDelay.extract(rc.bitfields),
            0
        );

        let mut cfg = preset;
        let mut b = Bitrate::new(6_000_000);
        b.max = Some(9_000_000);
        b.vbv_buffer_size = Some(100_000);
        b.vbv_initial_delay = Some(50_000);
        b.initial_qp = Some((21, 26, 34));
        c.rate_control = RateControl::Vbr(b);
        c.zero_reorder_delay = Some(true);
        c.gop_length = Some(Config::INFINITE_GOP);
        c.hevc.buffering_period_sei = Some(true);
        c.apply_hevc(&mut cfg, &mut hevc);
        let rc = cfg.rcParams;
        assert_eq!(rc.rateControlMode, abi::NV_ENC_PARAMS_RC_VBR);
        assert_eq!(
            (
                rc.averageBitRate,
                rc.maxBitRate,
                rc.vbvBufferSize,
                rc.vbvInitialDelay
            ),
            (6_000_000, 9_000_000, 100_000, 50_000)
        );
        assert_eq!(
            abi::NV_ENC_RC_PARAMS::zeroReorderDelay.extract(rc.bitfields),
            1
        );
        assert_eq!(
            abi::NV_ENC_RC_PARAMS::enableInitialRCQP.extract(rc.bitfields),
            1
        );
        let q = rc.initialRCQP;
        assert_eq!((q.qpIntra, q.qpInterP, q.qpInterB), (21, 26, 34));
        assert_eq!((cfg.gopLength, hevc.idrPeriod), (u32::MAX, u32::MAX));
        assert_eq!(
            NV_ENC_CONFIG_HEVC::outputBufferingPeriodSEI.extract(hevc.bitfields),
            1
        );
    }

    #[test]
    fn nv12_frame_splits_the_buffer_at_the_luma_size() {
        let data = vec![0u8; 16 * 8 * 3 / 2];
        let f = Frame::from_nv12(&data, 16, 8, 7).expect("exact size");
        assert_eq!((f.y.len(), f.uv.len()), (128, 64));
        assert_eq!((f.y_stride, f.uv_stride, f.pts), (16, 16, 7));
        // One byte short is refused; extra bytes are ignored.
        assert!(Frame::from_nv12(&data[..data.len() - 1], 16, 8, 0).is_err());
        let longer = vec![0u8; 16 * 8 * 3 / 2 + 5];
        assert_eq!(
            Frame::from_nv12(&longer, 16, 8, 0)
                .expect("longer")
                .uv
                .len(),
            64
        );
        // A size whose byte count overflows is refused, not wrapped.
        assert!(Frame::from_nv12(&data, u32::MAX, u32::MAX, 0).is_err());
    }

    #[test]
    fn picture_types_map_from_the_driver() {
        assert_eq!(
            PictureType::from_abi(abi::NV_ENC_PIC_TYPE_IDR),
            PictureType::Idr
        );
        assert_eq!(
            PictureType::from_abi(abi::NV_ENC_PIC_TYPE_I),
            PictureType::I
        );
        assert_eq!(
            PictureType::from_abi(abi::NV_ENC_PIC_TYPE_P),
            PictureType::P
        );
        assert_eq!(
            PictureType::from_abi(abi::NV_ENC_PIC_TYPE_B),
            PictureType::B
        );
        assert_eq!(
            PictureType::from_abi(abi::NV_ENC_PIC_TYPE_UNKNOWN),
            PictureType::Other(0xff)
        );
    }
}
