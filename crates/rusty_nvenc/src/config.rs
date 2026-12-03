//! What the caller hands the encoder and gets back: [`Config`], [`Frame`]
//! and [`Packet`].
//!
//! Plain data, on every target. This module also holds the pure part of
//! configuring the driver: turning a [`Config`] into the fields of
//! `NV_ENC_CONFIG`. It makes no driver call, so it is unit-tested without a
//! GPU.

use crate::abi::{self, NV_ENC_CONFIG, NV_ENC_CONFIG_H264, NV_ENC_PIC_TYPE, NV_ENC_QP};
use crate::caps::{Codec, Preset, Profile, Tuning};
use crate::Error;

/// How the encoder spends bits.
///
/// Only constant QP so far; the bitrate modes are brick B8 of the plan.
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
    /// Whether the SPS carries the bitstream restriction part of the VUI
    /// (motion vector range, reorder depth, DPB size).
    pub bitstream_restriction: Option<bool>,
    /// The number of slices per picture.
    pub slices: Option<u32>,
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
}

/// Everything needed to start an encoder.
///
/// Build one with [`Config::h264`] and change the public fields.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Config {
    /// The codec. Only [`Codec::H264`] encodes so far.
    pub codec: Codec,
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
    /// Profile; [`Profile::Auto`] lets the driver choose.
    pub profile: Profile,
    /// Rate control.
    pub rate_control: RateControl,
    /// Distance between keyframes in frames; `None` keeps the preset's. A
    /// distance of 1 makes every picture a keyframe.
    pub gop_length: Option<u32>,
    /// Consecutive B-frames; `None` keeps the preset's.
    pub b_frames: Option<u32>,
    /// H.264 settings.
    pub h264: H264Options,
    /// How many pictures the encoder keeps back while the GPU works on
    /// them: `Encoder::receive_packet` hands a picture out only once this
    /// many newer ones have been started. `None` is
    /// [`Config::DEFAULT_OUTPUT_DELAY`] for the high-quality tuning and 0
    /// for the low-latency tunings; at most [`Config::MAX_OUTPUT_DELAY`].
    ///
    /// It trades latency for throughput and changes no byte of the stream.
    /// At 0 every packet is collected as soon as its picture has been
    /// started, so the caller waits for the GPU to finish it and the GPU
    /// then waits for the caller to upload the next frame. With a delay the
    /// two overlap. (FFmpeg's `-delay` is the same idea.)
    pub output_delay: Option<u32>,
    /// The GPU, by CUDA ordinal. Used by `Encoder::new`, which creates its
    /// own device context.
    pub device: u32,
    /// A deliberate mistake, for the negative controls.
    #[cfg(feature = "fault-injection")]
    pub fault: Option<Fault>,
}

impl Config {
    /// The output delay of the high-quality tuning when
    /// [`Config::output_delay`] is `None`.
    pub const DEFAULT_OUTPUT_DELAY: u32 = 2;

    /// The largest [`Config::output_delay`].
    pub const MAX_OUTPUT_DELAY: u32 = 32;

    /// The output delay the encoder runs with: the configured one, or the
    /// tuning's default.
    #[must_use]
    pub fn effective_output_delay(&self) -> u32 {
        self.output_delay.unwrap_or(match self.tuning {
            Tuning::LowLatency | Tuning::UltraLowLatency => 0,
            _ => Self::DEFAULT_OUTPUT_DELAY,
        })
    }

    /// H.264 at `width` by `height`: preset P4, high-quality tuning, the
    /// driver's choice of profile, 30 frames per second, constant QP 23, and
    /// the preset's own keyframe distance and B-frame count.
    #[must_use]
    pub fn h264(width: u32, height: u32) -> Self {
        Self {
            codec: Codec::H264,
            width,
            height,
            frame_rate: (30, 1),
            preset: Preset::P4,
            tuning: Tuning::HighQuality,
            profile: Profile::Auto,
            rate_control: RateControl::const_qp(23),
            gop_length: None,
            b_frames: None,
            h264: H264Options::default(),
            output_delay: None,
            device: 0,
            #[cfg(feature = "fault-injection")]
            fault: None,
        }
    }

    /// Checks everything that can be checked without a GPU.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] naming the first problem found.
    pub fn validate(&self) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        if self.codec != Codec::H264 {
            return invalid("only H.264 can be encoded so far");
        }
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
        let RateControl::ConstQp {
            intra,
            inter_p,
            inter_b,
        } = self.rate_control;
        if intra.max(inter_p).max(inter_b) > H264_MAX_QP {
            return invalid("an H.264 QP is at most 51");
        }
        if self.h264.slices == Some(0) {
            return invalid("a picture has at least one slice");
        }
        if self
            .output_delay
            .is_some_and(|d| d > Self::MAX_OUTPUT_DELAY)
        {
            return invalid("the output delay is at most 32 pictures");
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
        if !matches!(
            self.profile,
            Profile::Auto
                | Profile::H264Baseline
                | Profile::H264Main
                | Profile::H264High
                | Profile::H264High444
                | Profile::H264ProgressiveHigh
                | Profile::H264ConstrainedHigh
        ) {
            return invalid("the profile does not belong to H.264");
        }
        Ok(())
    }

    /// Writes this configuration over a preset's `NV_ENC_CONFIG`.
    ///
    /// The codec-specific part is handed in separately because it lives in a
    /// union: the caller reads it out of `config` and stores it back.
    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub(crate) fn apply(&self, config: &mut NV_ENC_CONFIG, h264: &mut NV_ENC_CONFIG_H264) {
        config.version = abi::NV_ENC_CONFIG_VER;
        if self.profile != Profile::Auto {
            config.profileGUID = self.profile.guid();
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
        let RateControl::ConstQp {
            intra,
            inter_p,
            inter_b,
        } = self.rate_control;
        config.rcParams.rateControlMode = abi::NV_ENC_PARAMS_RC_CONSTQP;
        config.rcParams.constQP = NV_ENC_QP {
            qpInterP: u32::from(inter_p),
            qpInterB: u32::from(inter_b),
            qpIntra: u32::from(intra),
        };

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
        if let Some(on) = self.h264.bitstream_restriction {
            h264.h264VUIParameters.bitstreamRestrictionFlag = u32::from(on);
        }
        if let Some(slices) = self.h264.slices {
            // Slice mode 3: `sliceModeData` is the number of slices per picture.
            h264.sliceMode = 3;
            h264.sliceModeData = slices;
        }
    }
}

/// The largest H.264 quantizer for 8-bit video.
const H264_MAX_QP: u8 = 51;

/// One 8-bit 4:2:0 picture to encode, in NV12 layout: a luma plane, then one
/// plane of interleaved Cb/Cr samples at half resolution each way.
///
/// The planes are borrowed. The encoder uploads them to the GPU during the
/// call that takes the frame and keeps no reference afterwards.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    /// Luma: `height` rows of `width` samples, `y_stride` bytes apart.
    pub y: &'a [u8],
    /// Bytes from one luma row to the next; at least `width`.
    pub y_stride: usize,
    /// Chroma: `height / 2` rows of `width / 2` Cb/Cr pairs (`width` bytes),
    /// `uv_stride` bytes apart.
    pub uv: &'a [u8],
    /// Bytes from one chroma row to the next; at least `width`.
    pub uv_stride: usize,
    /// Presentation timestamp, in any unit the caller likes; it comes back
    /// on the packet unchanged.
    pub pts: u64,
    /// Duration, in the same unit; it comes back on the packet unchanged.
    pub duration: u64,
    /// Ask for a keyframe (IDR) here.
    pub force_keyframe: bool,
}

impl<'a> Frame<'a> {
    /// A frame over one contiguous NV12 buffer with no row padding: `width *
    /// height` luma bytes followed by `width * height / 2` chroma bytes.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if `data` is shorter than that.
    pub fn from_nv12(data: &'a [u8], width: u32, height: u32, pts: u64) -> Result<Self, Error> {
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
                reason: "the buffer is shorter than one NV12 frame of this size",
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
        not(all(target_os = "linux", target_arch = "x86_64")),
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

/// One encoded picture: an access unit in Annex B byte-stream form for
/// H.264.
///
/// Packets come out in decode order, which differs from the order frames
/// went in only when B-frames are on.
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
    /// hand the packet to a decoder. Without B-frames it is `pts`. With
    /// them, packets take the frames' timestamps in input order, shifted
    /// back by the B-frame count, so it can be negative at the start of a
    /// stream. For frame timestamps that rise it rises from packet to
    /// packet and is never after `pts`.
    pub dts: i64,
    /// The frame's duration, as given on the [`Frame`].
    pub duration: u64,
    /// Whether a decoder can start here (an IDR picture).
    pub keyframe: bool,
    /// The picture type the driver chose.
    pub picture_type: PictureType,
    /// The position of the frame in input order, counted from 0.
    pub frame_index: u32,
    /// The average quantizer the driver reports for the picture.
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
        c.codec = Codec::Hevc;
        assert!(reason(&c).contains("H.264"));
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
