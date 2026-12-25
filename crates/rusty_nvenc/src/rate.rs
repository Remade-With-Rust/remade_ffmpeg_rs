//! The parts of rate control beyond a bitrate and a constant QP: a target
//! quality ([`TargetQuality`]), looking ahead ([`Lookahead`]) and coding each
//! picture twice ([`MultiPass`]), and how they are written into
//! `NV_ENC_RC_PARAMS`.
//!
//! Plain data and pure functions, like the rest of the configuration.

#![cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]

use crate::abi::{self, NV_ENC_QP, NV_ENC_RC_PARAMS};
use crate::{Error, RateControl};

/// A QP for each picture type, as (intra, P, B).
type Qps = (u8, u8, u8);

/// How a constant quality encode spends bits
/// ([`RateControl::ConstantQuality`](crate::RateControl::ConstantQuality)):
/// the driver aims at a quality, not at a bitrate, and the size follows the
/// content. FFmpeg's `-rc vbr -cq Q -b:v 0`.
///
/// Unlike a constant QP the driver still chooses the quantizer of every
/// picture and block, so adaptive quantization, lookahead, two passes, QP
/// limits and a ceiling on the bitrate all work with it.
///
/// AV1 at a target of 22 or lower: the level the driver picks is then 7.3
/// (driver 616.64, without a ceiling, on every clip tried at 640x360 and
/// 1080p), which AV1 does not define, and libaom refuses the whole stream.
/// Set [`Av1Options::level`](crate::Av1Options::level) there.
///
/// Above 22 the driver picks a level that fits the picture size, and that
/// level caps the bitrate. At 1080p, 30 frames per second, it is 4.0, and
/// targets 23 and 24 gave the same bytes on both clips tried; with level 5.1
/// set they were 33 to 63% larger. So set the level for a good AV1 picture.
///
/// In [`Encoder::reconfigure`](crate::Encoder::reconfigure), a `None` keeps
/// the running encoder's value if it aims at a quality already.
///
/// ```
/// use rusty_nvenc::{Config, Lookahead, RateControl, TargetQuality};
///
/// let mut quality = TargetQuality::new(24);
/// quality.max_bitrate = Some(20_000_000); // hard scenes stop here
/// let mut config = Config::hevc(1920, 1080);
/// config.rate_control = RateControl::ConstantQuality(quality);
/// config.lookahead = Some(Lookahead::new(16));
/// assert!(config.validate().is_ok());
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct TargetQuality {
    /// The target in steps of 1/256 (`targetQuality`, `targetQualityLSB`):
    /// 24.5 is `24 * 256 + 128`. Lower is better and larger. At least 1, and at
    /// most [`TargetQuality::MAX`] for H.264 and HEVC or
    /// [`TargetQuality::MAX_AV1`] for AV1. It is on a QP-like scale, but not
    /// a QP: 24 here and a constant QP of 24 are different sizes.
    pub quality_256: u16,
    /// A ceiling on the bitrate, in bits per second (`maxBitRate`, FFmpeg's
    /// `-maxrate`). Content that would need more gets less quality than the
    /// target. `None`: no ceiling. (To lift one from a running encoder, set
    /// `u32::MAX`.)
    pub max_bitrate: Option<u32>,
    /// The VBV (HRD) buffer size in bits (`vbvBufferSize`), over which the
    /// ceiling holds: smaller is stricter. `None` leaves it to the driver, as
    /// FFmpeg does (its `-bufsize` does nothing with `-cq`). Only with a
    /// ceiling.
    pub vbv_buffer_size: Option<u32>,
    /// As [`Bitrate::initial_qp`](crate::Bitrate::initial_qp).
    pub initial_qp: Option<(u8, u8, u8)>,
    /// As [`Bitrate::min_qp`](crate::Bitrate::min_qp).
    pub min_qp: Option<(u8, u8, u8)>,
    /// As [`Bitrate::max_qp`](crate::Bitrate::max_qp).
    pub max_qp: Option<(u8, u8, u8)>,
}

impl TargetQuality {
    /// The largest (worst) target for H.264 and HEVC.
    pub const MAX: u8 = 51;

    /// The largest (worst) target for AV1.
    pub const MAX_AV1: u8 = 63;

    /// A whole-numbered target, with no ceiling.
    #[must_use]
    pub const fn new(quality: u8) -> Self {
        Self::from_256ths(quality as u16 * 256)
    }

    /// A target in steps of 1/256, with no ceiling.
    #[must_use]
    pub const fn from_256ths(quality_256: u16) -> Self {
        Self {
            quality_256,
            max_bitrate: None,
            vbv_buffer_size: None,
            initial_qp: None,
            min_qp: None,
            max_qp: None,
        }
    }

    /// The checks that need the codec's largest QP.
    pub(crate) fn validate(&self, codec_max_qp: u8) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        if self.quality_256 < 256 {
            return invalid(
                "the target quality is at least 1 (below it the driver sees no target)",
            );
        }
        let max = if codec_max_qp > Self::MAX {
            Self::MAX_AV1
        } else {
            Self::MAX
        };
        if self.quality_256 > u16::from(max) * 256 {
            return invalid("the target quality is at most 51 for H.264 and HEVC and 63 for AV1");
        }
        if self.max_bitrate == Some(0) {
            return invalid("the maximum bitrate must be non-zero (or None for no ceiling)");
        }
        match self.vbv_buffer_size {
            Some(0) => {
                return invalid("the VBV buffer size must be non-zero (or None for the default)");
            }
            Some(_) if self.max_bitrate.is_none() => {
                return invalid("a VBV buffer needs a maximum bitrate to hold it to");
            }
            _ => {}
        }
        check_qps(self.min_qp, self.max_qp, self.initial_qp, codec_max_qp)
    }

    /// Writes the mode over a preset's (or a running encoder's) parameters.
    pub(crate) fn apply(&self, rc: &mut NV_ENC_RC_PARAMS) {
        rc.rateControlMode = abi::NV_ENC_PARAMS_RC_VBR;
        // No average: with one the driver would treat it as the target.
        rc.averageBitRate = 0;
        rc.vbvInitialDelay = 0;
        if (rc.targetQuality, rc.targetQualityLSB) == (0, 0) {
            // The preset's ceiling and buffer are for a bitrate. (With a
            // target there already, these are the running encoder's own.)
            (rc.maxBitRate, rc.vbvBufferSize) = (0, 0);
        }
        rc.maxBitRate = self.max_bitrate.unwrap_or(rc.maxBitRate);
        rc.vbvBufferSize = self.vbv_buffer_size.unwrap_or(rc.vbvBufferSize);
        [rc.targetQuality, rc.targetQualityLSB] = self.quality_256.to_be_bytes();
        if let Some(qp) = self.initial_qp {
            rc.bitfields = NV_ENC_RC_PARAMS::enableInitialRCQP.insert(rc.bitfields, 1);
            rc.initialRCQP = to_abi(qp);
        }
        apply_limits(self.min_qp, self.max_qp, rc);
    }
}

/// How far the driver looks ahead before it codes a picture
/// ([`Config::lookahead`](crate::Config::lookahead)). It takes in `depth`
/// frames first and spreads the bits over them.
///
/// It holds back `depth` more frames, so packets come that much later, and
/// takes that many more input surfaces of GPU memory (about 3 MB each for
/// 1080p NV12). Textures and CUDA pictures that are read in place are the
/// caller's: `Encoder::send_texture` says how many it takes, or the stream stops
/// for good, since every one is waiting for a frame that has none. FFmpeg's
/// `-rc-lookahead`, `-no-scenecut` and `-b_adapt`.
///
/// Of the driver's presets, P6 and P7 of H.264 have it on under the
/// high-quality tuning (16 and 28 frames, driver 616.64), and none of HEVC and
/// AV1 has; the ultra-high-quality tuning brings its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct Lookahead {
    /// Frames to look ahead, up to [`Lookahead::MAX_DEPTH`] together with
    /// the B-frames, those of the preset included (for AV1 five of them on
    /// every high-quality preset). 0 turns lookahead off, also on the presets
    /// that have it on.
    pub depth: u16,
    /// Let the driver put extra intra pictures at scene cuts (FFmpeg's
    /// `-no-scenecut 0`). They come on top of
    /// [`Config::gop_length`](crate::Config::gop_length).
    pub adaptive_i: bool,
    /// Let the driver use fewer B-frames where they do not pay (FFmpeg's
    /// `-b_adapt 1`). Nothing without B-frames.
    ///
    /// It is passed on, but do not expect an effect: with driver 616.64, P4,
    /// depth 16 and 2 or 3 B-frames, on and off gave the same bytes for all
    /// three codecs on each of four clips, and the same count of B-frames.
    pub adaptive_b: bool,
}

impl Lookahead {
    /// The largest lookahead depth and B-frame count together.
    pub const MAX_DEPTH: u16 = 31;

    /// Lookahead turned off.
    pub const OFF: Self = Self::new(0);

    /// `depth` frames, both kinds of adaptive picture type on, as FFmpeg's
    /// `-rc-lookahead depth` gives.
    #[must_use]
    pub const fn new(depth: u16) -> Self {
        Self {
            depth,
            adaptive_i: true,
            adaptive_b: true,
        }
    }

    /// `b_frames` is 0 where the preset's number is not known yet; the
    /// session asks again when it is.
    pub(crate) fn validate(&self, b_frames: u32) -> Result<(), Error> {
        if u32::from(self.depth).saturating_add(b_frames) > u32::from(Self::MAX_DEPTH)
            && self.depth > 0
        {
            return Err(Error::InvalidConfig {
                reason: "the lookahead depth and the B-frames are at most 31 frames together",
            });
        }
        Ok(())
    }

    pub(crate) fn apply(&self, rc: &mut NV_ENC_RC_PARAMS) {
        let on = self.depth > 0;
        let mut bits = NV_ENC_RC_PARAMS::enableLookahead.insert(rc.bitfields, u32::from(on));
        if on {
            bits = NV_ENC_RC_PARAMS::disableIadapt.insert(bits, u32::from(!self.adaptive_i));
            bits = NV_ENC_RC_PARAMS::disableBadapt.insert(bits, u32::from(!self.adaptive_b));
        }
        rc.bitfields = bits;
        rc.lookaheadDepth = self.depth;
    }
}

/// Whether each picture is coded once or twice in a bitrate or constant
/// quality mode ([`Config::multi_pass`](crate::Config::multi_pass)): the
/// first pass tells the rate controller what the picture costs. FFmpeg's
/// `-multipass`. It holds for the whole session: a change to a constant QP
/// pauses it, and the next bitrate or quality has it again.
///
/// The driver's ultra-low-latency presets come with a quarter-resolution
/// first pass. This crate and FFmpeg turn it off unless asked, so there
/// [`MultiPass::QuarterResolution`] is the driver's own recommendation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum MultiPass {
    /// One pass.
    #[default]
    Disabled,
    /// A first pass at a quarter of the resolution (`-multipass qres`).
    QuarterResolution,
    /// A first pass at full resolution (`-multipass fullres`).
    FullResolution,
}

impl MultiPass {
    pub(crate) const fn to_abi(self) -> abi::NV_ENC_MULTI_PASS {
        match self {
            Self::Disabled => abi::NV_ENC_MULTI_PASS_DISABLED,
            Self::QuarterResolution => abi::NV_ENC_TWO_PASS_QUARTER_RESOLUTION,
            Self::FullResolution => abi::NV_ENC_TWO_PASS_FULL_RESOLUTION,
        }
    }
}

const fn to_abi((intra, p, b): Qps) -> NV_ENC_QP {
    NV_ENC_QP {
        qpInterP: p as u32,
        qpInterB: b as u32,
        qpIntra: intra as u32,
    }
}

/// The QP limits and the starting QPs of a mode against the codec's range and
/// each other.
pub(crate) fn check_qps(
    min: Option<Qps>,
    max: Option<Qps>,
    initial: Option<Qps>,
    codec_max_qp: u8,
) -> Result<(), Error> {
    let invalid = |reason| Err(Error::InvalidConfig { reason });
    let each = |a: Qps, b: Qps| a.0 <= b.0 && a.1 <= b.1 && a.2 <= b.2;
    let top = (codec_max_qp, codec_max_qp, codec_max_qp);
    if !each(min.unwrap_or_default(), top) || !each(max.unwrap_or_default(), top) {
        return invalid("a QP limit is at most 51 for H.264 and HEVC and 255 for AV1");
    }
    if !each(min.unwrap_or_default(), max.unwrap_or(top)) {
        return invalid("a minimum QP is above the maximum QP of its picture type");
    }
    if !each(initial.unwrap_or_default(), top) {
        return invalid("an initial QP is at most 51 for H.264 and HEVC and 255 for AV1");
    }
    if initial.is_some_and(|q| !each(min.unwrap_or_default(), q) || !each(q, max.unwrap_or(top))) {
        return invalid("an initial QP is outside the minimum and maximum QP");
    }
    Ok(())
}

/// Writes the QP limits that are set; one that is `None` stays as it is.
pub(crate) fn apply_limits(min: Option<Qps>, max: Option<Qps>, rc: &mut NV_ENC_RC_PARAMS) {
    if let Some(qp) = min {
        rc.bitfields = NV_ENC_RC_PARAMS::enableMinQP.insert(rc.bitfields, 1);
        rc.minQP = to_abi(qp);
    }
    if let Some(qp) = max {
        rc.bitfields = NV_ENC_RC_PARAMS::enableMaxQP.insert(rc.bitfields, 1);
        rc.maxQP = to_abi(qp);
    }
}

/// Changes a running encoder's rate control. Between two bitrate modes, or
/// from one target quality to another, a `None` keeps the value the encoder
/// runs with. A change between the two kinds starts from the preset, as a new
/// encoder does. A constant QP touches nothing else, so what ran before it
/// counts for the change after it (QP limits too, which the driver must not
/// see meanwhile: [`open_limits_at_const_qp`]); the passes stop while it runs, and
/// `passes` ([`Config::multi_pass`](crate::Config::multi_pass)) come back
/// with the next bitrate or quality.
pub(crate) fn change(
    rc: &mut NV_ENC_RC_PARAMS,
    new: &RateControl,
    preset: &NV_ENC_RC_PARAMS,
    passes: Option<MultiPass>,
    codec_max_qp: u8,
) -> Result<(), Error> {
    let had_target = (rc.targetQuality, rc.targetQualityLSB) != (0, 0);
    let from_preset = match new {
        RateControl::ConstQp { .. } => false,
        RateControl::ConstantQuality(_) => !had_target,
        RateControl::Cbr(_) | RateControl::Vbr(_) => had_target,
    };
    if from_preset {
        start_from_preset(rc, preset, codec_max_qp);
    }
    new.apply(rc);
    if let Some(passes) = passes {
        rc.multiPass = match new {
            RateControl::ConstQp { .. } => abi::NV_ENC_MULTI_PASS_DISABLED,
            _ => passes.to_abi(),
        };
    }
    let (min, max) = (rc.minQP, rc.maxQP);
    let both = NV_ENC_RC_PARAMS::enableMinQP.extract(rc.bitfields) != 0
        && NV_ENC_RC_PARAMS::enableMaxQP.extract(rc.bitfields) != 0;
    if both
        && (min.qpIntra > max.qpIntra || min.qpInterP > max.qpInterP || min.qpInterB > max.qpInterB)
    {
        return Err(Error::InvalidConfig {
            reason: "a minimum QP is above the maximum QP the encoder runs with, or the reverse",
        });
    }
    // `check_qps` has seen the new values only, and each `None` kept what ran.
    let on = |f: abi::Bits| f.extract(rc.bitfields) != 0;
    let q = rc.initialRCQP;
    let below = q.qpIntra < min.qpIntra || q.qpInterP < min.qpInterP || q.qpInterB < min.qpInterB;
    let above = q.qpIntra > max.qpIntra || q.qpInterP > max.qpInterP || q.qpInterB > max.qpInterB;
    if on(NV_ENC_RC_PARAMS::enableInitialRCQP)
        && (on(NV_ENC_RC_PARAMS::enableMinQP) && below
            || on(NV_ENC_RC_PARAMS::enableMaxQP) && above)
    {
        return Err(Error::InvalidConfig {
            reason: "the initial QP the encoder runs with is outside the new QP limits, or the new one outside those it runs with: set `initial_qp` too",
        });
    }
    Ok(())
}

/// Opens the QP limits of the last bitrate or quality mode in what is handed
/// to the driver while a constant QP runs: the H.264 encoder applies them to
/// the constant QP as well.
pub(crate) fn open_limits_at_const_qp(rc: &mut NV_ENC_RC_PARAMS, codec_max_qp: u8) {
    if rc.rateControlMode == abi::NV_ENC_PARAMS_RC_CONSTQP {
        open_limits(rc, codec_max_qp);
    }
}

fn open_limits(rc: &mut NV_ENC_RC_PARAMS, codec_max_qp: u8) {
    if NV_ENC_RC_PARAMS::enableMinQP.extract(rc.bitfields) != 0 {
        rc.minQP = to_abi((0, 0, 0));
    }
    if NV_ENC_RC_PARAMS::enableMaxQP.extract(rc.bitfields) != 0 {
        rc.maxQP = to_abi((codec_max_qp, codec_max_qp, codec_max_qp));
    }
}

/// Puts back every field a [`TargetQuality`] or a
/// [`Bitrate`](crate::Bitrate) writes. QP limits are opened to the codec's
/// whole range and not switched off: the H.264 encoder was seen to go on with
/// a limit whose enable bit had been cleared.
fn start_from_preset(rc: &mut NV_ENC_RC_PARAMS, preset: &NV_ENC_RC_PARAMS, codec_max_qp: u8) {
    open_limits(rc, codec_max_qp);
    let initial = NV_ENC_RC_PARAMS::enableInitialRCQP;
    rc.bitfields = initial.insert(rc.bitfields, initial.extract(preset.bitfields));
    rc.initialRCQP = preset.initialRCQP;
    (rc.targetQuality, rc.targetQualityLSB) = (0, 0);
    rc.averageBitRate = preset.averageBitRate;
    rc.maxBitRate = preset.maxBitRate;
    rc.vbvBufferSize = preset.vbvBufferSize;
    rc.vbvInitialDelay = preset.vbvInitialDelay;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Zeroed;
    use crate::{Bitrate, Config, Preset, Tuning};

    fn reason(c: &Config) -> &'static str {
        match c.validate() {
            Err(Error::InvalidConfig { reason }) => reason,
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
    }

    fn quality(q: TargetQuality) -> RateControl {
        RateControl::ConstantQuality(q)
    }

    #[test]
    fn target_quality_is_checked_against_the_codec() {
        let mut c = Config::hevc(1920, 1080);
        c.rate_control = RateControl::constant_quality(51);
        assert_eq!(c.validate(), Ok(()));
        c.rate_control = quality(TargetQuality::from_256ths(51 * 256 + 1));
        assert!(reason(&c).contains("at most 51"));
        c.rate_control = RateControl::constant_quality(0);
        assert!(reason(&c).contains("at least 1"));
        c.rate_control = quality(TargetQuality::from_256ths(255));
        assert!(reason(&c).contains("at least 1"));
        c.rate_control = quality(TargetQuality::from_256ths(256));
        assert_eq!(c.validate(), Ok(()));
        let mut c = Config::av1(1920, 1080);
        c.rate_control = RateControl::constant_quality(63);
        assert_eq!(c.validate(), Ok(()));
        c.rate_control = RateControl::constant_quality(64);
        assert!(reason(&c).contains("63 for AV1"));

        let mut q = TargetQuality::new(24);
        q.max_bitrate = Some(0);
        c.rate_control = quality(q);
        assert!(reason(&c).contains("maximum bitrate"));
        q.max_bitrate = None;
        q.vbv_buffer_size = Some(1);
        c.rate_control = quality(q);
        assert!(reason(&c).contains("needs a maximum bitrate"));
        q.max_bitrate = Some(1);
        c.rate_control = quality(q);
        assert_eq!(c.validate(), Ok(()));
        q.vbv_buffer_size = Some(0);
        c.rate_control = quality(q);
        assert!(reason(&c).contains("VBV buffer size"));
        // Adaptive quantization works with a target quality.
        c.rate_control = RateControl::constant_quality(24);
        (c.spatial_aq, c.temporal_aq) = (Some(8), Some(true));
        assert_eq!(c.validate(), Ok(()));
        assert!(c.rate_control.bitrate().is_none());
    }

    #[test]
    fn qp_limits_are_checked_against_the_codec_and_each_other() {
        let mut c = Config::h264(1280, 720);
        let set = |c: &mut Config, min, max, initial| {
            let mut b = Bitrate::new(1_000_000);
            (b.min_qp, b.max_qp, b.initial_qp) = (min, max, initial);
            c.rate_control = RateControl::Vbr(b);
            let mut q = TargetQuality::new(20);
            (q.min_qp, q.max_qp, q.initial_qp) = (min, max, initial);
            // The two modes have the same rules.
            let bitrate = c.validate();
            c.rate_control = quality(q);
            assert_eq!(bitrate, c.validate());
        };
        set(&mut c, Some((51, 51, 51)), None, None);
        assert_eq!(c.validate(), Ok(()));
        set(&mut c, Some((0, 52, 0)), None, None);
        assert!(reason(&c).contains("QP limit"));
        set(&mut c, None, Some((0, 0, 52)), None);
        assert!(reason(&c).contains("QP limit"));
        set(&mut c, None, None, Some((0, 52, 0)));
        assert!(reason(&c).contains("initial QP is at most 51"));
        set(&mut c, Some((20, 20, 20)), Some((20, 20, 20)), None);
        assert_eq!(c.validate(), Ok(()));
        set(&mut c, Some((20, 20, 21)), Some((20, 20, 20)), None);
        assert!(reason(&c).contains("above the maximum QP"));
        set(&mut c, Some((20, 20, 20)), None, Some((20, 20, 19)));
        assert!(reason(&c).contains("initial QP"));
        set(&mut c, None, Some((20, 20, 20)), Some((21, 20, 20)));
        assert!(reason(&c).contains("initial QP"));
        c = Config::av1(1280, 720);
        set(&mut c, Some((200, 200, 200)), Some((255, 255, 255)), None);
        assert_eq!(c.validate(), Ok(()));
    }

    #[test]
    fn lookahead_and_two_passes_are_checked() {
        let mut c = Config::hevc(1280, 720);
        c.lookahead = Some(Lookahead::new(31));
        assert_eq!(c.validate(), Ok(()));
        c.b_frames = Some(1);
        assert!(reason(&c).contains("31 frames together"));
        c.lookahead = Some(Lookahead::new(30));
        assert_eq!(c.validate(), Ok(()));
        c.lookahead = Some(Lookahead::new(u16::MAX));
        c.b_frames = Some(u32::MAX);
        assert!(reason(&c).contains("31 frames together"), "no overflow");

        let mut c = Config::hevc(1280, 720);
        c.multi_pass = Some(MultiPass::Disabled);
        assert_eq!(c.validate(), Ok(()));
        c.multi_pass = Some(MultiPass::QuarterResolution);
        assert!(reason(&c).contains("two passes"), "constant QP");
        for rc in [
            RateControl::cbr(1),
            RateControl::vbr(1, 2),
            RateControl::constant_quality(20),
        ] {
            c.rate_control = rc;
            assert_eq!(c.validate(), Ok(()));
        }
    }

    /// Lookahead moves the default output delay as P6 and P7 do, and turning
    /// it off there moves it back.
    #[test]
    fn the_output_delay_follows_lookahead() {
        let mut c = Config::h264(1280, 720);
        c.b_frames = Some(0);
        assert_eq!(c.effective_output_delay(), Config::DEFAULT_OUTPUT_DELAY);
        c.lookahead = Some(Lookahead::new(8));
        assert_eq!(c.effective_output_delay(), Config::REORDER_OUTPUT_DELAY);
        c.preset = Preset::P7;
        c.lookahead = Some(Lookahead::OFF);
        assert_eq!(c.effective_output_delay(), Config::DEFAULT_OUTPUT_DELAY);
        c.lookahead = None;
        assert_eq!(c.effective_output_delay(), Config::REORDER_OUTPUT_DELAY);
        c.tuning = Tuning::LowLatency;
        c.lookahead = Some(Lookahead::new(8));
        assert_eq!(c.effective_output_delay(), 0);
    }

    fn apply(c: &Config, preset: NV_ENC_RC_PARAMS) -> NV_ENC_RC_PARAMS {
        let mut cfg = abi::NV_ENC_CONFIG::ZERO;
        cfg.rcParams = preset;
        let mut hevc = abi::NV_ENC_CONFIG_HEVC::ZERO;
        c.apply_hevc(&mut cfg, &mut hevc);
        cfg.rcParams
    }

    #[test]
    fn every_field_reaches_the_driver_and_none_leaves_the_preset() {
        type Rc = NV_ENC_RC_PARAMS;
        let mut preset = Rc::ZERO;
        preset.bitfields = Rc::enableLookahead.insert(0, 1);
        preset.lookaheadDepth = 7;
        preset.averageBitRate = 1;
        preset.maxBitRate = 2;
        preset.vbvBufferSize = 3;
        preset.vbvInitialDelay = 4;
        preset.multiPass = abi::NV_ENC_TWO_PASS_QUARTER_RESOLUTION;
        let bit = |f: abi::Bits, rc: &Rc| f.extract(rc.bitfields);

        // Nothing set: lookahead as in the preset, one pass, no limits.
        let mut c = Config::hevc(1280, 720);
        c.rate_control = RateControl::cbr(9);
        let rc = apply(&c, preset);
        assert_eq!((bit(Rc::enableLookahead, &rc), rc.lookaheadDepth), (1, 7));
        assert_eq!(rc.multiPass, abi::NV_ENC_MULTI_PASS_DISABLED);
        assert_eq!(bit(Rc::enableMinQP, &rc) + bit(Rc::enableMaxQP, &rc), 0);
        assert_eq!((rc.targetQuality, rc.targetQualityLSB), (0, 0));

        let mut q = TargetQuality::from_256ths(24 * 256 + 128);
        q.min_qp = Some((1, 2, 3));
        q.max_qp = Some((4, 5, 6));
        q.initial_qp = Some((3, 4, 5));
        c.rate_control = quality(q);
        c.multi_pass = Some(MultiPass::FullResolution);
        let mut look = Lookahead::new(20);
        look.adaptive_b = false;
        c.lookahead = Some(look);
        assert_eq!(c.validate(), Ok(()));
        let rc = apply(&c, preset);
        assert_eq!(rc.rateControlMode, abi::NV_ENC_PARAMS_RC_VBR);
        assert_eq!((rc.targetQuality, rc.targetQualityLSB), (24, 128));
        assert_eq!(
            (rc.averageBitRate, rc.maxBitRate, rc.vbvBufferSize),
            (0, 0, 0),
            "neither an average nor the preset's ceiling"
        );
        assert_eq!(rc.multiPass, abi::NV_ENC_TWO_PASS_FULL_RESOLUTION);
        assert_eq!((bit(Rc::enableLookahead, &rc), rc.lookaheadDepth), (1, 20));
        assert_eq!(bit(Rc::disableIadapt, &rc), 0);
        assert_eq!(bit(Rc::disableBadapt, &rc), 1);
        let (min, max) = (rc.minQP, rc.maxQP);
        assert_eq!((min.qpIntra, min.qpInterP, min.qpInterB), (1, 2, 3));
        assert_eq!((max.qpIntra, max.qpInterP, max.qpInterB), (4, 5, 6));
        for f in [Rc::enableMinQP, Rc::enableMaxQP, Rc::enableInitialRCQP] {
            assert_eq!(bit(f, &rc), 1);
        }
        q.max_bitrate = Some(50);
        q.vbv_buffer_size = Some(60);
        c.rate_control = quality(q);
        c.lookahead = Some(Lookahead::OFF);
        let rc = apply(&c, preset);
        assert_eq!((rc.maxBitRate, rc.vbvBufferSize), (50, 60));
        assert_eq!((bit(Rc::enableLookahead, &rc), rc.lookaheadDepth), (0, 0));
    }

    /// What a change on a running encoder keeps and what it takes from the
    /// preset.
    #[test]
    fn a_change_keeps_what_runs_within_a_kind_and_starts_anew_across() {
        type Rc = NV_ENC_RC_PARAMS;
        let mut preset = Rc::ZERO;
        (preset.averageBitRate, preset.maxBitRate) = (1, 2);
        (preset.vbvBufferSize, preset.vbvInitialDelay) = (3, 4);
        let bit = |f: abi::Bits, rc: &Rc| f.extract(rc.bitfields);
        let rates = |rc: &Rc| {
            let r = rc;
            (
                r.averageBitRate,
                r.maxBitRate,
                r.vbvBufferSize,
                r.vbvInitialDelay,
            )
        };
        let full = |q: u32, rc: &Rc| (rc.minQP.qpIntra, rc.maxQP.qpInterB) == (0, q);
        let two = Some(MultiPass::FullResolution);
        let go = |rc: &mut Rc, new: RateControl| change(rc, &new, &preset, two, 51);
        let mut b = Bitrate::new(9);
        (b.min_qp, b.max_qp) = (Some((1, 1, 1)), Some((40, 40, 40)));
        (b.initial_qp, b.max) = (Some((5, 5, 5)), Some(77));
        b.vbv_buffer_size = Some(88);

        // Between bitrates every `None` keeps what runs.
        let mut rc = preset;
        assert_eq!(go(&mut rc, RateControl::Cbr(b)), Ok(()));
        let before = rc;
        assert_eq!(go(&mut rc, RateControl::vbr(10, 77)), Ok(()));
        assert_eq!(rates(&rc), (10, 77, 88, 4));
        assert_eq!(rc.bitfields, before.bitfields);
        assert_eq!((rc.minQP.qpIntra, rc.maxQP.qpInterB), (1, 40));
        assert_eq!(rc.multiPass, abi::NV_ENC_TWO_PASS_FULL_RESOLUTION);
        // A limit goes when it is opened, and must agree with the other one.
        let mut open = Bitrate::new(10);
        open.min_qp = Some((0, 0, 0));
        open.max_qp = Some((51, 51, 51));
        assert_eq!(go(&mut rc, RateControl::Vbr(open)), Ok(()));
        assert!(full(51, &rc));
        rc = before;
        open.min_qp = Some((41, 41, 41));
        open.max_qp = None;
        assert!(matches!(
            go(&mut rc, RateControl::Vbr(open)),
            Err(Error::InvalidConfig { .. })
        ));

        // The initial QP that runs, 5, must agree with a new limit, and a new
        // one with the limits that run.
        let mut above = Bitrate::new(10);
        above.min_qp = Some((20, 20, 20));
        let mut start = Bitrate::new(10);
        start.initial_qp = Some((41, 41, 41));
        for wrong in [above, start] {
            rc = before;
            let changed = go(&mut rc, RateControl::Cbr(wrong));
            assert!(matches!(changed, Err(Error::InvalidConfig { .. })));
        }
        rc = before;
        above.initial_qp = Some((20, 30, 40));
        assert_eq!(go(&mut rc, RateControl::Cbr(above)), Ok(()));

        // A constant QP runs in one pass; the next bitrate has two again and
        // the values from before.
        rc = before;
        assert_eq!(go(&mut rc, RateControl::const_qp(30)), Ok(()));
        assert_eq!(rc.multiPass, abi::NV_ENC_MULTI_PASS_DISABLED);
        assert_eq!(go(&mut rc, RateControl::cbr(11)), Ok(()));
        assert_eq!(rc.multiPass, abi::NV_ENC_TWO_PASS_FULL_RESOLUTION);
        assert_eq!(rates(&rc), (11, 77, 88, 4));

        // To a quality: nothing of the bitrate is left.
        assert_eq!(go(&mut rc, RateControl::constant_quality(20)), Ok(()));
        assert_eq!(rates(&rc), (0, 0, 0, 0));
        assert!(full(51, &rc));
        assert_eq!(bit(Rc::enableInitialRCQP, &rc), 0);
        // Between qualities a `None` keeps, also across a constant QP.
        let mut q = TargetQuality::new(20);
        (q.max_bitrate, q.vbv_buffer_size) = (Some(50), Some(60));
        (q.min_qp, q.initial_qp) = (Some((7, 7, 7)), Some((8, 8, 8)));
        assert_eq!(go(&mut rc, quality(q)), Ok(()));
        let mut driver = rc;
        open_limits_at_const_qp(&mut driver, 51);
        assert_eq!(driver.minQP.qpIntra, 7, "not at a constant QP");
        assert_eq!(go(&mut rc, RateControl::const_qp(30)), Ok(()));
        driver = rc;
        open_limits_at_const_qp(&mut driver, 51);
        assert_eq!(driver.minQP.qpIntra, 0);
        assert_eq!(go(&mut rc, RateControl::constant_quality(30)), Ok(()));
        assert_eq!(rates(&rc), (0, 50, 60, 0));
        assert_eq!((rc.targetQuality, rc.minQP.qpIntra), (30, 7));
        assert_eq!(bit(Rc::enableInitialRCQP, &rc), 1);
        // And back to a bitrate: the preset's.
        assert_eq!(go(&mut rc, RateControl::vbr(9, 9)), Ok(()));
        assert_eq!(rates(&rc), (9, 9, 3, 4));
        assert_eq!((rc.targetQuality, rc.targetQualityLSB), (0, 0));
        assert!(full(51, &rc));
        assert_eq!(bit(Rc::enableInitialRCQP, &rc), 0);

        // Limits that were never set are not switched on by any change.
        let mut rc = preset;
        assert_eq!(go(&mut rc, RateControl::constant_quality(20)), Ok(()));
        assert_eq!(go(&mut rc, RateControl::cbr(9)), Ok(()));
        assert_eq!(rc.bitfields, 0);
    }
}
