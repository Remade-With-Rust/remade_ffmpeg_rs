//! Getting a receiver that lost data going again without a keyframe:
//! intra refresh, and the reference pictures that
//! `Encoder::invalidate_from` can fall back to.
//!
//! Plain data and the pure part of configuring the driver, as in `config`.

use crate::abi::{self, NV_ENC_CONFIG_AV1, NV_ENC_CONFIG_H264, NV_ENC_CONFIG_HEVC};
use crate::caps::{Codec, CodecCapabilities};
use crate::config::Config;
use crate::Error;

/// Intra refresh (FFmpeg's `-intra-refresh`), for H.264 and HEVC: every
/// `period` frames, a band coded without prediction moves over the picture in
/// `count` frames. Once a whole wave has passed, a receiver that lost
/// something, or joined in the middle, has the right picture again. No single
/// frame is as large as a keyframe, and nothing has to be reported back.
///
/// The stream has one keyframe, at the start ([`Config::gop_length`] is
/// [`Config::INFINITE_GOP`]), and no B-frames; both follow by themselves when
/// left at `None`. A receiver that joins later needs
/// `Encoder::parameter_sets` first. [`Config::hdr`] goes out with the keyframe
/// only, and the parameter sets do not have it: for a receiver that joins
/// later, force a keyframe or send the metadata by another way.
///
/// The stream marks the start of each wave with a recovery point SEI. Take
/// only the start from it, and count `count` frames in the receiver: for HEVC
/// the driver writes a negative number of frames there (measured, driver
/// 616.64; FFmpeg's `hevc_nvenc` streams have the same).
///
/// AV1 is refused: its decoders carry the entropy coder's state from frame to
/// frame, so after a loss they cannot read the wave. Use
/// `Encoder::invalidate_from` there.
///
/// ```
/// use rusty_nvenc::{Config, IntraRefresh, Tuning};
///
/// let mut config = Config::hevc(1920, 1080);
/// config.tuning = Tuning::UltraLowLatency;
/// // At 60 frames per second: a wave of half a second, every second.
/// config.intra_refresh = Some(IntraRefresh::new(60, 30));
/// assert!(config.validate().is_ok());
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub struct IntraRefresh {
    /// Frames from the start of one wave to the start of the next.
    pub period: u32,
    /// Frames a wave takes; less than `period`. More frames make each one
    /// smaller, and recovery later. A wave moves by at least one row of
    /// blocks a frame, so on a small picture it can take fewer.
    pub count: u32,
    /// Keep damage out of the part already refreshed, so that the picture
    /// after a wave is exactly the encoder's (the default). Predicting from
    /// several pictures brings damage back from those before the wave, and
    /// HEVC's loop filters carry it over the edge of the band: this uses one
    /// reference picture, unless [`Config::reference_frames`] says otherwise,
    /// and does not filter across HEVC slices.
    ///
    /// `false` leaves both as the preset has them, which gives the same coded
    /// pictures as FFmpeg, and leaves damage behind.
    pub exact: bool,
}

impl IntraRefresh {
    /// A wave of `count` frames every `period` frames.
    #[must_use]
    pub const fn new(period: u32, count: u32) -> Self {
        Self {
            period,
            count,
            exact: true,
        }
    }
}

/// The frames `Encoder::invalidate_from` has taken away since the last IDR, so
/// that a loss reported again does not take away the frame that recovered from
/// it. Frames are counted from 0 and never wrap.
#[derive(Default, Debug)]
pub(crate) struct Losses {
    /// The last IDR known of. Nothing after it depends on a frame before it.
    idr: u64,
    /// Invalidated frames, oldest first: from the first up to the second,
    /// which was not sent yet at the time.
    ranges: Vec<(u64, u64)>,
}

impl Losses {
    /// The encoder never predicts from further back (H.264's and HEVC's most
    /// reference pictures).
    const MAX_REFERENCES: u64 = 16;

    /// `frame` is an IDR.
    pub(crate) fn keyframe(&mut self, frame: u64) {
        self.idr = self.idr.max(frame);
        self.ranges.retain(|r| r.1 > frame);
    }

    /// The frames to invalidate, with `sent` frames sent, when `lost` did not
    /// arrive: every frame from it on may have been made from it. None if it
    /// is older than the IDR or was invalidated before: the frames sent since
    /// were not made from it.
    pub(crate) fn to_invalidate(&self, lost: u64, sent: u64) -> Vec<u64> {
        let gone = |f: u64| self.ranges.iter().any(|r| (r.0..r.1).contains(&f));
        if lost < self.idr || gone(lost) {
            return Vec::new();
        }
        let first = lost.max(sent.saturating_sub(Self::MAX_REFERENCES));
        (first..sent).filter(|&f| !gone(f)).collect()
    }

    /// Those frames have been invalidated.
    pub(crate) fn invalidated(&mut self, lost: u64, sent: u64) {
        if self.to_invalidate(lost, sent).is_empty() {
            return;
        }
        self.ranges.retain(|r| r.0 < lost);
        self.ranges.push((lost, sent));
        // Forgetting an old one is safe: reported again, it is invalidated
        // again.
        if self.ranges.len() > 64 {
            self.ranges.remove(0);
        }
    }
}

/// The most reference pictures a stream of the codec may keep.
const fn max_reference_frames(codec: Codec) -> u32 {
    match codec {
        Codec::Av1 => 8,
        _ => 16,
    }
}

/// The checks [`Config::validate`] makes on this module's options.
pub(crate) fn validate(c: &Config) -> Result<(), Error> {
    let invalid = |reason| Err(Error::InvalidConfig { reason });
    if c.reference_frames
        .is_some_and(|n| n == 0 || n > max_reference_frames(c.codec))
    {
        return invalid("the number of reference frames is 1 to 16, for AV1 1 to 8");
    }
    let Some(r) = c.intra_refresh else {
        return Ok(());
    };
    if r.count == 0 || r.count >= r.period {
        return invalid("an intra refresh wave takes at least 1 frame and fewer than its period");
    }
    if c.gop_length.is_some_and(|g| g != Config::INFINITE_GOP) {
        return invalid("intra refresh replaces keyframes: it needs an infinite GOP");
    }
    if c.b_frames.is_some_and(|b| b != 0) {
        return invalid("intra refresh does not work with B-frames");
    }
    if c.codec == Codec::Av1 {
        return invalid("an AV1 decoder cannot recover by intra refresh: it is for H.264 and HEVC");
    }
    Ok(())
}

/// Whether the GPU can do what this module's options ask for.
pub(crate) fn check_capabilities(c: &Config, caps: &CodecCapabilities) -> Result<(), Error> {
    if c.intra_refresh.is_some() && !caps.supports_intra_refresh() {
        return Err(Error::UnsupportedConfig {
            reason: "this GPU does not support intra refresh for the codec",
        });
    }
    Ok(())
}

/// The keyframe distance and B-frame count of an intra refresh stream.
pub(crate) fn apply_common(c: &Config, config: &mut abi::NV_ENC_CONFIG) {
    if c.intra_refresh.is_some() {
        config.gopLength = Config::INFINITE_GOP;
        config.frameIntervalP = 1;
    }
}

/// The reference pictures to ask for; `None` keeps the preset's.
fn reference_frames(c: &Config) -> Option<u32> {
    let exact = c.intra_refresh.is_some_and(|r| r.exact);
    c.reference_frames.or(exact.then_some(1))
}

pub(crate) fn apply_h264(c: &Config, h264: &mut NV_ENC_CONFIG_H264) {
    if let Some(n) = reference_frames(c) {
        h264.maxNumRefFrames = n;
    }
    if let Some(r) = c.intra_refresh {
        let bits = NV_ENC_CONFIG_H264::enableIntraRefresh.insert(h264.bitfields, 1);
        // Tells a decoder that starts here when its picture is right.
        h264.bitfields = NV_ENC_CONFIG_H264::outputRecoveryPointSEI.insert(bits, 1);
        h264.intraRefreshPeriod = r.period;
        h264.intraRefreshCnt = r.count;
    }
}

pub(crate) fn apply_hevc(c: &Config, hevc: &mut NV_ENC_CONFIG_HEVC) {
    if let Some(n) = reference_frames(c) {
        hevc.maxNumRefFramesInDPB = n;
    }
    if let Some(r) = c.intra_refresh {
        let mut bits = NV_ENC_CONFIG_HEVC::enableIntraRefresh.insert(hevc.bitfields, 1);
        bits = NV_ENC_CONFIG_HEVC::outputRecoveryPointSEI.insert(bits, 1);
        if r.exact {
            bits = NV_ENC_CONFIG_HEVC::disableDeblockAcrossSliceBoundary.insert(bits, 1);
        }
        hevc.bitfields = bits;
        hevc.intraRefreshPeriod = r.period;
        hevc.intraRefreshCnt = r.count;
    }
}

pub(crate) fn apply_av1(c: &Config, av1: &mut NV_ENC_CONFIG_AV1) {
    if let Some(n) = reference_frames(c) {
        av1.maxNumRefFramesInDPB = n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Zeroed;

    #[test]
    fn wrong_recovery_settings_are_refused() {
        let good = |mut c: Config| {
            c.intra_refresh = Some(IntraRefresh::new(20, 10));
            assert_eq!(c.validate(), Ok(()));
            c
        };
        let refused =
            |c: &Config| assert!(matches!(c.validate(), Err(Error::InvalidConfig { .. })));
        for c in [Config::h264(640, 360), Config::hevc(640, 360)] {
            let c = good(c);
            for (period, count) in [(10, 0), (10, 10), (10, 11), (0, 0)] {
                let mut c = c.clone();
                c.intra_refresh = Some(IntraRefresh::new(period, count));
                refused(&c);
            }
            let (mut gop, mut b) = (c.clone(), c.clone());
            gop.gop_length = Some(30);
            refused(&gop);
            gop.gop_length = Some(Config::INFINITE_GOP);
            assert_eq!(gop.validate(), Ok(()));
            b.b_frames = Some(2);
            refused(&b);
            let mut refs = c;
            for (n, ok) in [(0, false), (1, true), (16, true), (17, false)] {
                refs.reference_frames = Some(n);
                assert_eq!(refs.validate().is_ok(), ok, "{n}");
            }
        }
        let mut av1 = Config::av1(640, 360);
        av1.reference_frames = Some(9);
        refused(&av1);
        av1.reference_frames = Some(8);
        assert_eq!(av1.validate(), Ok(()));
        av1.intra_refresh = Some(IntraRefresh::new(20, 10));
        refused(&av1);
    }

    /// A loss reported again, or late, leaves the frames after the recovery
    /// alone; one from before the invalidated frames does not.
    #[test]
    fn a_loss_is_invalidated_once() {
        let mut l = Losses::default();
        let report = |l: &mut Losses, lost, sent| {
            let frames = l.to_invalidate(lost, sent);
            l.invalidated(lost, sent);
            frames
        };
        assert_eq!(report(&mut l, 12, 15), [12, 13, 14]);
        // Again on the next frames, and for a frame lost with it.
        for (lost, sent) in [(12, 15), (12, 16), (12, 17), (14, 17)] {
            assert!(report(&mut l, lost, sent).is_empty(), "{lost} {sent}");
        }
        // A second loss, then the first reported once more.
        assert_eq!(report(&mut l, 18, 20), [18, 19]);
        assert!(report(&mut l, 12, 21).is_empty());
        assert!(report(&mut l, 19, 21).is_empty());
        // The recovery frame itself was lost: it was good, and is not now.
        assert_eq!(report(&mut l, 15, 22), [15, 16, 17, 20, 21]);
        assert!(report(&mut l, 20, 23).is_empty());
        // Older than all of them: everything from there.
        assert_eq!(report(&mut l, 10, 24), [10, 11, 22, 23]);
        assert!(report(&mut l, 12, 25).is_empty());
        // Only the last 16 can be references.
        assert_eq!(report(&mut l, 30, 60), (44..60).collect::<Vec<_>>());

        // Nothing after an IDR depends on what was before it.
        l.keyframe(62);
        assert!(report(&mut l, 61, 65).is_empty());
        assert!(report(&mut l, 30, 65).is_empty());
        assert_eq!(report(&mut l, 62, 65), [62, 63, 64]);
        // Heard of late, when its packet comes out: ranges after it stay.
        l.keyframe(60);
        assert!(report(&mut l, 63, 66).is_empty());
        assert_eq!(report(&mut l, 65, 66), [65]);
    }

    #[test]
    fn h264_and_av1_get_theirs_too() {
        type H = NV_ENC_CONFIG_H264;
        let mut c = Config::h264(640, 360);
        let apply = |c: &Config| {
            let (mut config, mut h264) = (abi::NV_ENC_CONFIG::ZERO, H::ZERO);
            h264.maxNumRefFrames = 7;
            c.apply(&mut config, &mut h264);
            let on = |f: abi::Bits| f.extract(h264.bitfields);
            (
                h264.maxNumRefFrames,
                (h264.intraRefreshPeriod, h264.intraRefreshCnt),
                (on(H::enableIntraRefresh), on(H::outputRecoveryPointSEI)),
            )
        };
        assert_eq!(apply(&c), (7, (0, 0), (0, 0)));
        c.intra_refresh = Some(IntraRefresh::new(20, 5));
        assert_eq!(apply(&c), (1, (20, 5), (1, 1)));
        c.reference_frames = Some(3);
        assert_eq!(apply(&c), (3, (20, 5), (1, 1)));

        let mut c = Config::av1(640, 360);
        for (set, want) in [(None, 7), (Some(4), 4)] {
            c.reference_frames = set;
            let mut config = abi::NV_ENC_CONFIG::ZERO;
            let mut av1 = NV_ENC_CONFIG_AV1::ZERO;
            av1.maxNumRefFramesInDPB = 7;
            c.apply_av1(&mut config, &mut av1);
            assert_eq!(av1.maxNumRefFramesInDPB, want);
        }
    }

    /// An exact wave has one reference picture unless told otherwise.
    #[test]
    fn the_settings_reach_the_driver_structs() {
        let mut c = Config::hevc(640, 360);
        let apply = |c: &Config| {
            let (mut config, mut hevc) = (abi::NV_ENC_CONFIG::ZERO, NV_ENC_CONFIG_HEVC::ZERO);
            hevc.maxNumRefFramesInDPB = 7;
            config.gopLength = 250;
            config.frameIntervalP = 3;
            c.apply_hevc(&mut config, &mut hevc);
            let get = |f: abi::Bits| f.extract(hevc.bitfields);
            (
                (config.gopLength, hevc.idrPeriod, config.frameIntervalP),
                hevc.maxNumRefFramesInDPB,
                (hevc.intraRefreshPeriod, hevc.intraRefreshCnt),
                get(NV_ENC_CONFIG_HEVC::enableIntraRefresh),
                get(NV_ENC_CONFIG_HEVC::disableDeblockAcrossSliceBoundary),
            )
        };
        assert_eq!(apply(&c), ((250, 250, 3), 7, (0, 0), 0, 0));
        c.intra_refresh = Some(IntraRefresh::new(20, 10));
        let inf = Config::INFINITE_GOP;
        assert_eq!(apply(&c), ((inf, inf, 1), 1, (20, 10), 1, 1));
        c.reference_frames = Some(3);
        assert_eq!(apply(&c).1, 3);
        c.reference_frames = None;
        c.intra_refresh = c.intra_refresh.map(|r| IntraRefresh { exact: false, ..r });
        assert_eq!(apply(&c), ((inf, inf, 1), 7, (20, 10), 1, 0));
    }
}
