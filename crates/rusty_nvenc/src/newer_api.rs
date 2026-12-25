//! Compression features that need an NVENC API newer than 12.1: the temporal
//! filter, lookahead levels and the ultra-high-quality tuning.
//!
//! A [`Config`] that asks for none of them speaks API 12.1, with the same
//! bytes and on the same drivers as before they existed. One that asks for
//! some of them speaks the lowest version that has them all
//! ([`Config::required_api`]).
//!
//! Like the rest of `config`, this is the pure part: no driver call.

use crate::abi::{
    self, NV_ENC_CAPS, NV_ENC_CONFIG, NV_ENC_CONFIG_AV1, NV_ENC_CONFIG_H264, NV_ENC_CONFIG_HEVC,
    NV_ENC_LOOKAHEAD_LEVEL, NV_ENC_RC_PARAMS,
};
use crate::{ApiVersion, Codec, CodecCapabilities, Config, Error, Tuning};

/// How hard the lookahead works (`lookaheadLevel`, FFmpeg's
/// `-lookahead_level`): a higher level may save bits and costs speed.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum LookaheadLevel {
    /// Level 0, the lookahead of API 12.1.
    Level0,
    /// Level 1.
    Level1,
    /// Level 2.
    Level2,
    /// Level 3.
    Level3,
    /// The driver chooses.
    Auto,
}

impl LookaheadLevel {
    /// The header's `NV_ENC_LOOKAHEAD_LEVEL` value.
    #[must_use]
    pub const fn to_abi(self) -> NV_ENC_LOOKAHEAD_LEVEL {
        match self {
            Self::Level0 => abi::NV_ENC_LOOKAHEAD_LEVEL_0,
            Self::Level1 => abi::NV_ENC_LOOKAHEAD_LEVEL_1,
            Self::Level2 => abi::NV_ENC_LOOKAHEAD_LEVEL_2,
            Self::Level3 => abi::NV_ENC_LOOKAHEAD_LEVEL_3,
            Self::Auto => abi::NV_ENC_LOOKAHEAD_LEVEL_AUTOSELECT,
        }
    }
}

/// The smallest P distance the temporal filter works with (the header:
/// "supported only if frameIntervalP >= 5"), so four B-frames.
const FILTER_MIN_P_DISTANCE: i32 = 5;

/// What the header asks of a configuration with the temporal filter.
fn filter_fits(config: &NV_ENC_CONFIG) -> bool {
    config.frameIntervalP >= FILTER_MIN_P_DISTANCE && !zero_reorder(config)
}

fn zero_reorder(config: &NV_ENC_CONFIG) -> bool {
    NV_ENC_RC_PARAMS::zeroReorderDelay.extract(config.rcParams.bitfields) != 0
}

impl Config {
    /// The NVENC API version this configuration needs: 12.1, unless it asks
    /// for a feature that came later.
    ///
    /// | Asked for | H.264 | HEVC | AV1 |
    /// |---|---|---|---|
    /// | [`Config::lookahead_level`] | 12.2 | 12.2 | 12.2 |
    /// | [`Config::temporal_filter`] `Some(true)` | 13.0 | 12.2 | 13.0 |
    /// | [`Tuning::UltraHighQuality`] | | 12.2 | 13.0 |
    ///
    /// The encoder opens its session at this version, and reports
    /// [`Error::DriverTooOld`] if the installed driver does not have it. API
    /// 12.2 came with driver 551.76 on Windows and 550.54.14 on Linux, 13.0
    /// with 570.
    #[must_use]
    pub fn required_api(&self) -> ApiVersion {
        let ultra = self.tuning == Tuning::UltraHighQuality;
        let filter = self.temporal_filter == Some(true);
        if (filter && self.codec != Codec::Hevc) || (ultra && self.codec == Codec::Av1) {
            ApiVersion::V13_0
        } else if filter || ultra || self.lookahead_level.is_some() {
            ApiVersion::V12_2
        } else {
            ApiVersion::REQUIRED
        }
    }

    /// The part of [`Config::validate`] that concerns these features.
    pub(crate) fn validate_newer(&self) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        let ultra = self.tuning == Tuning::UltraHighQuality;
        if ultra && self.codec == Codec::H264 {
            return invalid("the ultra-high-quality tuning is for HEVC and AV1");
        }
        if self.lookahead_level.is_some() && self.lookahead.is_some_and(|l| l.depth == 0) {
            return invalid("a lookahead level needs a lookahead of at least 1 frame");
        }
        if self.temporal_filter == Some(true) {
            // The preset may bring enough B-frames; `check_newer` looks at
            // what it brought.
            if self.b_frames.is_some_and(|b| b < 4) || self.gop_length == Some(1) {
                return invalid("the temporal filter needs at least 4 B-frames");
            }
            if self.zero_reorder_delay == Some(true) {
                return invalid("the temporal filter does not work with a zero reorder delay");
            }
            if self.intra_refresh.is_some() {
                return invalid("the temporal filter needs B-frames, and intra refresh has none");
            }
        }
        Ok(())
    }

    /// An error of loading the driver, naming the API version this
    /// configuration needs and not only the oldest one the crate speaks.
    pub(crate) fn name_needed_api(&self, error: Error) -> Error {
        match error {
            Error::DriverTooOld { have, need } => Error::DriverTooOld {
                have,
                need: need.max(self.required_api()),
            },
            other => other,
        }
    }

    /// The capabilities [`Config::supported_newer`] looks at; none if the
    /// configuration asks for none of the features. Temporal adaptive
    /// quantization, of API 12.1, is asked for with them.
    pub(crate) fn newer_capabilities(&self) -> Vec<NV_ENC_CAPS> {
        let mut caps = Vec::new();
        if self.temporal_aq == Some(true) {
            caps.push(abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ);
        }
        if self.temporal_filter == Some(true) {
            caps.push(abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_FILTER);
        }
        if self.lookahead_level.is_some() {
            caps.push(abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD_LEVEL);
        }
        caps
    }

    /// Whether this GPU can do them, from the capabilities a session of
    /// [`Config::required_api`] reports.
    pub(crate) fn supported_newer(&self, caps: &CodecCapabilities) -> Result<(), Error> {
        let unsupported = |reason| Err(Error::UnsupportedConfig { reason });
        if self.temporal_aq == Some(true) && !caps.supports_temporal_aq() {
            return unsupported("this GPU has no temporal adaptive quantization for the codec");
        }
        if self.temporal_filter == Some(true) && !caps.supports_temporal_filter() {
            return unsupported("this GPU has no temporal filter for the codec");
        }
        let level = match self.lookahead_level {
            None | Some(LookaheadLevel::Auto) => 0,
            Some(level) => level.to_abi().0,
        };
        if level > caps.max_lookahead_level() {
            return unsupported("this GPU does not have the lookahead level for the codec");
        }
        Ok(())
    }

    /// The codec-independent fields a session of a newer version has.
    pub(crate) fn apply_newer(&self, rc: &mut NV_ENC_RC_PARAMS) {
        if let Some(level) = self.lookahead_level {
            NV_ENC_RC_PARAMS::lookaheadLevel.set(&mut rc.reserved, level.to_abi().0);
        }
    }

    /// What `temporal_filter` writes; `None` leaves the preset's level (and
    /// in a session without the field, a reserved word that must stay zero).
    fn filter_level(&self, config: &NV_ENC_CONFIG) -> Option<u32> {
        let has_field = self.required_api() > ApiVersion::REQUIRED;
        match self.temporal_filter {
            Some(true) => Some(abi::NV_ENC_TEMPORAL_FILTER_LEVEL_4.0),
            Some(false) if has_field => Some(abi::NV_ENC_TEMPORAL_FILTER_LEVEL_0.0),
            None if self.rules_out_the_presets_filter(config) => {
                Some(abi::NV_ENC_TEMPORAL_FILTER_LEVEL_0.0)
            }
            _ => None,
        }
    }

    /// Whether the ultra-high-quality tuning brings a filter that the caller's
    /// own B-frames, keyframe distance, reorder delay or intra refresh leave
    /// no room for.
    fn rules_out_the_presets_filter(&self, config: &NV_ENC_CONFIG) -> bool {
        let changed = self.b_frames.is_some()
            || self.gop_length.is_some()
            || self.intra_refresh.is_some()
            || self.zero_reorder_delay.is_some();
        self.tuning == Tuning::UltraHighQuality
            && self.temporal_filter.is_none()
            && changed
            && !filter_fits(config)
    }

    /// The H.264 fields of an API version above 12.1, over what
    /// [`Config::apply`] wrote.
    pub(crate) fn newer_h264(
        &self,
        api: ApiVersion,
        config: &NV_ENC_CONFIG,
        h264: &mut NV_ENC_CONFIG_H264,
    ) {
        if api == ApiVersion::REQUIRED {
            return;
        }
        type C = NV_ENC_CONFIG_H264;
        C::inputBitDepth.set(&mut h264.reserved1, abi::NV_ENC_BIT_DEPTH_8.0);
        C::outputBitDepth.set(&mut h264.reserved1, abi::NV_ENC_BIT_DEPTH_8.0);
        if let (Some(level), true) = (self.filter_level(config), api >= ApiVersion::V13_0) {
            C::tfLevel.set(&mut h264.reserved1, level);
        }
    }

    /// The HEVC fields of an API version above 12.1, over what
    /// [`Config::apply_hevc`] wrote. The bit depth moves from a bitfield,
    /// whose bits are reserved there, to two words.
    pub(crate) fn newer_hevc(
        &self,
        api: ApiVersion,
        config: &NV_ENC_CONFIG,
        hevc: &mut NV_ENC_CONFIG_HEVC,
    ) {
        if api == ApiVersion::REQUIRED {
            return;
        }
        type C = NV_ENC_CONFIG_HEVC;
        let depth = 8 + C::pixelBitDepthMinus8.extract(hevc.bitfields);
        hevc.bitfields = C::pixelBitDepthMinus8.insert(hevc.bitfields, 0);
        C::inputBitDepth.set(&mut hevc.reserved1, depth);
        C::outputBitDepth.set(&mut hevc.reserved1, depth);
        if let Some(level) = self.filter_level(config) {
            C::tfLevel.set(&mut hevc.reserved1, level);
        }
    }

    /// The AV1 fields of an API version above 12.1, over what
    /// [`Config::apply_av1`] wrote. Two bitfields become words; from 13.0
    /// their bits mean other things.
    pub(crate) fn newer_av1(
        &self,
        api: ApiVersion,
        config: &NV_ENC_CONFIG,
        av1: &mut NV_ENC_CONFIG_AV1,
    ) {
        if api == ApiVersion::REQUIRED {
            return;
        }
        type C = NV_ENC_CONFIG_AV1;
        let input = 8 + C::inputPixelBitDepthMinus8.extract(av1.bitfields);
        let output = 8 + C::pixelBitDepthMinus8.extract(av1.bitfields);
        av1.bitfields = C::inputPixelBitDepthMinus8.insert(av1.bitfields, 0);
        av1.bitfields = C::pixelBitDepthMinus8.insert(av1.bitfields, 0);
        C::inputBitDepth.set(&mut av1.reserved1, input);
        C::outputBitDepth.set(&mut av1.reserved1, output);
        if let (Some(level), true) = (self.filter_level(config), api >= ApiVersion::V13_0) {
            C::tfLevel.set(&mut av1.reserved1, level);
        }
    }

    /// Later frames the temporal filter waits for before it codes one.
    ///
    /// Measured on driver 616.64: with the filter on, the newest one or two
    /// outputs the driver announces are not finished yet, for every codec at
    /// P1, P4 and P7, with four and five B-frames. With a long lookahead there are none, and
    /// two frames more or less do not matter there.
    pub(crate) fn filter_frames(&self, config: &NV_ENC_CONFIG) -> u32 {
        match (self.temporal_filter, self.tuning) {
            (Some(true), _) => 2,
            (None, Tuning::UltraHighQuality) if !self.rules_out_the_presets_filter(config) => 2,
            _ => 0,
        }
    }

    /// Whether what the preset brought and this configuration changed fit
    /// together. The driver would accept both mistakes and ignore the option.
    pub(crate) fn check_newer(&self, config: &NV_ENC_CONFIG) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidConfig { reason });
        if self.temporal_filter == Some(true) && config.frameIntervalP < FILTER_MIN_P_DISTANCE {
            return invalid(
                "the temporal filter needs at least 4 B-frames, and the preset has fewer: \
                 set `b_frames`",
            );
        }
        if self.temporal_filter == Some(true) && zero_reorder(config) {
            return invalid(
                "the temporal filter does not work with the preset's zero reorder delay",
            );
        }
        let looks_ahead = NV_ENC_RC_PARAMS::enableLookahead.extract(config.rcParams.bitfields) != 0;
        if self.lookahead_level.is_some() && !looks_ahead {
            return invalid(
                "a lookahead level needs lookahead, and the preset has none: set `lookahead`",
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{StructVersions, Zeroed};
    use crate::{Lookahead, PixelFormat};

    fn hevc() -> Config {
        Config::hevc(1280, 720)
    }

    #[test]
    fn only_the_filter_waits_for_more_frames() {
        let mut preset = NV_ENC_CONFIG::ZERO;
        preset.frameIntervalP = 6;
        let mut c = hevc();
        c.lookahead = Some(Lookahead::new(26));
        assert_eq!(c.filter_frames(&preset), 0);
        c.temporal_filter = Some(true);
        assert_eq!(c.filter_frames(&preset), 2);
        c.temporal_filter = None;
        c.tuning = Tuning::UltraHighQuality;
        assert_eq!(c.filter_frames(&preset), 2);
        c.temporal_filter = Some(false);
        assert_eq!(c.filter_frames(&preset), 0);
    }

    /// The tuning brings the filter unasked: where the caller's other settings
    /// rule it out it is written as off, and it is no error.
    #[test]
    fn the_presets_filter_gives_way_to_the_callers_settings() {
        type H = NV_ENC_CONFIG_HEVC;
        let level = |change: fn(&mut Config)| {
            let mut c = hevc();
            c.tuning = Tuning::UltraHighQuality;
            change(&mut c);
            assert_eq!(c.validate(), Ok(()));
            let mut out = NV_ENC_CONFIG::ZERO;
            out.frameIntervalP = 6;
            let mut codec = H::ZERO;
            H::tfLevel.set(&mut codec.reserved1, 4);
            c.apply_hevc(&mut out, &mut codec);
            c.newer_hevc(ApiVersion::V12_2, &out, &mut codec);
            assert_eq!(c.check_newer(&out), Ok(()));
            let level = H::tfLevel.get(&codec.reserved1);
            assert_eq!(c.filter_frames(&out), if level == 0 { 0 } else { 2 });
            level
        };
        assert_eq!(level(|_| ()), 4);
        assert_eq!(level(|c| c.b_frames = Some(4)), 4);
        assert_eq!(level(|c| c.gop_length = Some(250)), 4);
        assert_eq!(level(|c| c.b_frames = Some(3)), 0);
        assert_eq!(level(|c| c.b_frames = Some(0)), 0);
        assert_eq!(level(|c| c.gop_length = Some(1)), 0);
        assert_eq!(level(|c| c.zero_reorder_delay = Some(true)), 0);
        assert_eq!(
            level(|c| c.intra_refresh = Some(crate::IntraRefresh::new(30, 10))),
            0
        );
        assert_eq!(level(|c| c.temporal_filter = Some(false)), 0);
    }

    /// The options that decide about B-frames and lookahead, and the default
    /// output delay they lead to together.
    #[test]
    fn the_output_delay_follows_every_option_that_holds_frames_back() {
        let delay = |change: fn(&mut Config)| {
            let mut c = hevc();
            change(&mut c);
            assert_eq!(c.validate(), Ok(()));
            c.effective_output_delay()
        };
        let (short, long) = (Config::DEFAULT_OUTPUT_DELAY, Config::REORDER_OUTPUT_DELAY);
        let wave = Some(crate::IntraRefresh::new(30, 10));
        let ahead = Some(Lookahead::new(8));
        for (want, got) in [
            (long, delay(|_| ())),
            (short, delay(|c| c.zero_reorder_delay = Some(true))),
            (
                long,
                delay(|c| {
                    c.zero_reorder_delay = Some(true);
                    c.lookahead = Some(Lookahead::new(8));
                }),
            ),
            (
                long,
                delay(|c| {
                    c.tuning = Tuning::UltraHighQuality;
                    c.b_frames = Some(0);
                }),
            ),
            (
                short,
                delay(|c| {
                    c.tuning = Tuning::UltraHighQuality;
                    (c.b_frames, c.lookahead) = (Some(0), Some(Lookahead::OFF));
                }),
            ),
            (
                0,
                delay(|c| {
                    c.tuning = Tuning::LowLatency;
                    c.lookahead = Some(Lookahead::new(8));
                }),
            ),
        ] {
            assert_eq!(got, want);
        }
        let mut c = hevc();
        c.intra_refresh = wave;
        assert_eq!(c.effective_output_delay(), short);
        c.lookahead = ahead;
        assert_eq!(c.validate(), Ok(()));
        assert_eq!(c.effective_output_delay(), long);
    }

    /// The driver is asked about a feature only when it is set.
    #[test]
    fn capabilities_are_asked_for_what_is_set() {
        let mut c = hevc();
        c.lookahead = Some(Lookahead::new(8));
        c.temporal_filter = Some(false);
        c.temporal_aq = Some(false);
        assert_eq!(c.newer_capabilities(), []);
        (c.temporal_filter, c.lookahead_level) = (Some(true), Some(LookaheadLevel::Level1));
        assert_eq!(
            c.newer_capabilities(),
            [
                abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_FILTER,
                abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD_LEVEL
            ]
        );
    }

    #[test]
    fn temporal_aq_needs_a_gpu_that_has_it() {
        let cap = abi::NV_ENC_CAPS_SUPPORT_TEMPORAL_AQ;
        for (set, answer, ok) in [
            (Some(true), 1, true),
            (Some(true), 0, false),
            (Some(false), 0, true),
            (None, 0, true),
        ] {
            let mut c = hevc();
            c.temporal_aq = set;
            assert_eq!(c.newer_capabilities().contains(&cap), set == Some(true));
            let caps = CodecCapabilities::with(&[(cap, answer)]);
            assert_eq!(c.supported_newer(&caps).is_ok(), ok, "{set:?} {answer}");
        }
    }

    /// The driver version to install is the one the configuration needs.
    #[test]
    fn an_old_driver_is_told_what_the_configuration_needs() {
        let have = ApiVersion {
            major: 12,
            minor: 0,
        };
        let from_loading = Error::DriverTooOld {
            have,
            need: ApiVersion::REQUIRED,
        };
        let mut c = Config::av1(1280, 720);
        assert_eq!(c.name_needed_api(from_loading.clone()), from_loading);
        c.tuning = Tuning::UltraHighQuality;
        let need = ApiVersion::V13_0;
        assert_eq!(
            c.name_needed_api(from_loading),
            Error::DriverTooOld { have, need }
        );
        let other = Error::QueueFull;
        assert_eq!(c.name_needed_api(other.clone()), other);
    }

    /// The H.264 filter level is written from 13.0 on, over the preset's.
    #[test]
    fn the_h264_filter_level_needs_13_0() {
        type C = NV_ENC_CONFIG_H264;
        let mut c = Config::h264(1280, 720);
        for (set, api, want) in [
            (Some(true), ApiVersion::V13_0, 4),
            (Some(true), ApiVersion::V12_2, 1),
            (None, ApiVersion::V13_0, 1),
        ] {
            c.temporal_filter = set;
            let (out, mut codec) = (NV_ENC_CONFIG::ZERO, C::ZERO);
            C::tfLevel.set(&mut codec.reserved1, 1);
            c.newer_h264(api, &out, &mut codec);
            assert_eq!(C::tfLevel.get(&codec.reserved1), want, "{set:?} {api}");
            assert_eq!(C::inputBitDepth.get(&codec.reserved1), 8);
            assert_eq!(C::outputBitDepth.get(&codec.reserved1), 8);
        }
    }

    /// Lookahead, its level and two passes are written side by side, and a
    /// change of the rate control on the running encoder leaves them alone.
    #[test]
    fn a_rate_change_keeps_lookahead_its_level_and_the_passes() {
        let mut c = hevc();
        c.lookahead = Some(Lookahead::new(8));
        c.lookahead_level = Some(LookaheadLevel::Level3);
        c.multi_pass = Some(crate::MultiPass::FullResolution);
        c.rate_control = crate::RateControl::vbr(1_000_000, 2_000_000);
        assert_eq!(c.validate(), Ok(()));
        let preset = NV_ENC_CONFIG::ZERO;
        let mut out = preset;
        let mut codec = NV_ENC_CONFIG_HEVC::ZERO;
        c.apply_hevc(&mut out, &mut codec);
        let look = |rc: &NV_ENC_RC_PARAMS| {
            let on = NV_ENC_RC_PARAMS::enableLookahead.extract(rc.bitfields);
            (on, rc.lookaheadDepth, rc.reserved, rc.multiPass)
        };
        let full = abi::NV_ENC_TWO_PASS_FULL_RESOLUTION;
        assert_eq!(look(&out.rcParams), (1, 8, [3, 0, 0, 0], full));
        for new in [
            crate::RateControl::cbr(500_000),
            crate::RateControl::constant_quality(30),
        ] {
            let mut rc = out.rcParams;
            crate::rate::change(&mut rc, &new, &preset.rcParams, c.multi_pass, 51).unwrap();
            assert_eq!(look(&rc), look(&out.rcParams));
        }
    }

    /// Every configuration without one of these features stays at 12.1: that
    /// is what keeps old drivers working and the bytes unchanged.
    #[test]
    fn only_the_new_features_raise_the_api_version() {
        for mut c in [Config::h264(1280, 720), hevc(), Config::av1(1280, 720)] {
            assert_eq!(c.required_api(), ApiVersion::REQUIRED);
            // Lookahead is a 12.1 feature, and "no filter" is what 12.1 does.
            c.lookahead = Some(Lookahead::new(27));
            c.temporal_filter = Some(false);
            c.b_frames = Some(4);
            assert_eq!(c.required_api(), ApiVersion::REQUIRED);
            c.lookahead_level = Some(LookaheadLevel::Level1);
            assert_eq!(c.required_api(), ApiVersion::V12_2);
            c.temporal_filter = Some(true);
            let filter = match c.codec {
                Codec::Hevc => ApiVersion::V12_2,
                _ => ApiVersion::V13_0,
            };
            assert_eq!(c.required_api(), filter);
            assert_eq!(c.validate(), Ok(()));
        }
        let mut c = hevc();
        c.tuning = Tuning::UltraHighQuality;
        assert_eq!(c.required_api(), ApiVersion::V12_2);
        let mut c = Config::av1(1280, 720);
        c.tuning = Tuning::UltraHighQuality;
        assert_eq!(c.required_api(), ApiVersion::V13_0);
    }

    #[test]
    fn combinations_that_cannot_work_are_refused() {
        let refused = |change: fn(&mut Config)| {
            let mut c = hevc();
            change(&mut c);
            assert!(matches!(c.validate(), Err(Error::InvalidConfig { .. })));
        };
        refused(|c| c.lookahead = Some(Lookahead::new(32)));
        refused(|c| (c.lookahead, c.b_frames) = (Some(Lookahead::new(28)), Some(4)));
        refused(|c| {
            (c.lookahead, c.lookahead_level) = (Some(Lookahead::OFF), Some(LookaheadLevel::Auto))
        });
        refused(|c| (c.temporal_filter, c.b_frames) = (Some(true), Some(3)));
        refused(|c| (c.temporal_filter, c.gop_length) = (Some(true), Some(1)));
        refused(|c| (c.temporal_filter, c.zero_reorder_delay) = (Some(true), Some(true)));
        refused(|c| {
            c.temporal_filter = Some(true);
            c.intra_refresh = Some(crate::IntraRefresh::new(30, 10));
        });
        let mut c = Config::h264(1280, 720);
        c.tuning = Tuning::UltraHighQuality;
        assert!(matches!(c.validate(), Err(Error::InvalidConfig { .. })));
    }

    /// What depends on the preset is checked against what the preset brought.
    #[test]
    fn a_preset_with_too_little_is_an_error_not_an_ignored_option() {
        let mut preset = NV_ENC_CONFIG::ZERO;
        preset.frameIntervalP = 4;
        let mut c = hevc();
        assert_eq!(c.check_newer(&preset), Ok(()));
        c.temporal_filter = Some(true);
        assert!(c.check_newer(&preset).is_err());
        preset.frameIntervalP = 5;
        assert_eq!(c.check_newer(&preset), Ok(()));
        c.lookahead_level = Some(LookaheadLevel::Level2);
        assert!(c.check_newer(&preset).is_err());
        c.lookahead = Some(Lookahead::new(8));
        c.lookahead.unwrap().apply(&mut preset.rcParams);
        c.apply_newer(&mut preset.rcParams);
        assert_eq!(c.check_newer(&preset), Ok(()));
        assert_eq!(preset.rcParams.lookaheadDepth, 8);
        assert_eq!(preset.rcParams.reserved, [2, 0, 0, 0]);
        preset.rcParams.bitfields =
            NV_ENC_RC_PARAMS::zeroReorderDelay.insert(preset.rcParams.bitfields, 1);
        assert!(c.check_newer(&preset).is_err());
    }

    /// At 12.1 nothing is written outside the 12.1 fields.
    #[test]
    fn a_12_1_session_keeps_its_reserved_words_zero() {
        let mut c = hevc();
        c.lookahead = Some(Lookahead::new(16));
        c.temporal_filter = Some(false);
        let mut config = NV_ENC_CONFIG::ZERO;
        let mut codec = NV_ENC_CONFIG_HEVC::ZERO;
        c.apply_hevc(&mut config, &mut codec);
        let bits = codec.bitfields;
        c.newer_hevc(ApiVersion::REQUIRED, &config, &mut codec);
        assert_eq!(codec.bitfields, bits);
        assert!(codec.reserved1.iter().all(|&w| w == 0));
        assert_eq!(config.rcParams.reserved, [0; 4]);
    }

    /// The bit depths move from bitfields, reused from 13.0 on, to words.
    #[test]
    fn bit_depths_are_words_above_12_1() {
        type H = NV_ENC_CONFIG_HEVC;
        type A = NV_ENC_CONFIG_AV1;
        let mut c = hevc();
        c.pixel_format = PixelFormat::P010;
        c.temporal_filter = Some(true);
        let mut codec = H::ZERO;
        let mut out = NV_ENC_CONFIG::ZERO;
        c.apply_hevc(&mut out, &mut codec);
        assert_eq!(H::pixelBitDepthMinus8.extract(codec.bitfields), 2);
        c.newer_hevc(ApiVersion::V12_2, &out, &mut codec);
        assert_eq!(H::pixelBitDepthMinus8.extract(codec.bitfields), 0);
        assert_eq!(H::inputBitDepth.get(&codec.reserved1), 10);
        assert_eq!(H::outputBitDepth.get(&codec.reserved1), 10);
        assert_eq!(H::tfLevel.get(&codec.reserved1), 4);

        let mut c = Config::av1(1280, 720);
        c.av1.high_bit_depth = Some(true);
        c.temporal_filter = Some(true);
        let mut codec = A::ZERO;
        let mut out = NV_ENC_CONFIG::ZERO;
        c.apply_av1(&mut out, &mut codec);
        c.newer_av1(ApiVersion::V13_0, &out, &mut codec);
        assert_eq!(A::inputPixelBitDepthMinus8.extract(codec.bitfields), 0);
        assert_eq!(A::pixelBitDepthMinus8.extract(codec.bitfields), 0);
        assert_eq!(A::inputBitDepth.get(&codec.reserved1), 8);
        assert_eq!(A::outputBitDepth.get(&codec.reserved1), 10);
        assert_eq!(A::tfLevel.get(&codec.reserved1), 4);
    }

    /// The newer reconfiguration struct carries the same request.
    #[test]
    fn the_newer_initialize_params_copy_every_field() {
        let mut p = abi::NV_ENC_INITIALIZE_PARAMS::ZERO;
        p.version = StructVersions::V13_0.initialize_params;
        (p.encodeWidth, p.encodeHeight) = (1280, 720);
        (p.maxEncodeWidth, p.maxEncodeHeight) = (2560, 1440);
        (p.frameRateNum, p.frameRateDen) = (30, 1);
        p.enablePTD = 1;
        p.tuningInfo = abi::NV_ENC_TUNING_INFO_ULTRA_HIGH_QUALITY;
        p.bitfields = 1;
        p.presetGUID = crate::Preset::P4.guid();
        let r = abi::NV_ENC_INITIALIZE_PARAMS_R7::from_base(&p);
        assert_eq!(r.version, 0xf007_000d);
        assert_eq!((r.encodeWidth, r.encodeHeight), (1280, 720));
        assert_eq!((r.maxEncodeWidth, r.maxEncodeHeight), (2560, 1440));
        assert_eq!((r.frameRateNum, r.frameRateDen), (30, 1));
        assert_eq!((r.enablePTD, r.bitfields), (1, 1));
        assert_eq!(r.tuningInfo, p.tuningInfo);
        assert_eq!(r.presetGUID, p.presetGUID);
    }

    /// An old driver ends in the typed error, whatever the feature.
    #[test]
    fn versions_the_crate_does_not_speak_are_refused() {
        let v = |major, minor| ApiVersion { major, minor };
        assert_eq!(
            v(12, 2).struct_versions().unwrap().api,
            StructVersions::V12_2.api
        );
        for other in [v(12, 0), v(12, 3), v(13, 1), v(11, 1)] {
            assert!(matches!(
                other.struct_versions(),
                Err(Error::InvalidCall { .. })
            ));
        }
    }
}
