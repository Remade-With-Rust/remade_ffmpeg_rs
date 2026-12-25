//! What the driver's presets already switch on in rate control, per codec,
//! tuning and preset: the facts behind the documentation of
//! [`crate::Lookahead`], [`crate::MultiPass`] and
//! [`crate::Config::effective_output_delay`].
//!
//! Needs a GPU, so it is `#[ignore]`d:
//! `cargo test -p rusty_nvenc --lib preset_table -- --ignored --nocapture`.

use super::*;
use crate::abi::NV_ENC_RC_PARAMS as Rc;
use crate::{Preset, Tuning};

/// The preset's configuration as the driver gives it.
fn preset_config(s: &Session, codec: Codec, preset: Preset, tuning: Tuning) -> abi::NV_ENC_CONFIG {
    let get = s
        .driver
        .functions()
        .nvEncGetEncodePresetConfigEx
        .expect("in every driver this crate takes");
    let mut p = Box::new(NV_ENC_PRESET_CONFIG::ZERO);
    p.version = s.versions.preset_config;
    p.presetCfg.version = s.versions.config;
    let _current = s.device.make_current().expect("context");
    // SAFETY: as in `Session::initialize`: live session handle, context
    // current, `p` a live, writable struct with both version fields set and
    // everything else zero; the GUIDs and the tuning are passed by value.
    let status = unsafe {
        get(
            s.encoder.as_ptr(),
            codec.guid(),
            preset.guid(),
            tuning.to_abi(),
            &mut *p,
        )
    };
    assert_eq!(status, abi::NV_ENC_SUCCESS);
    p.presetCfg
}

#[test]
#[ignore = "needs an NVIDIA GPU and driver"]
fn what_each_preset_enables() {
    let driver = Arc::new(Driver::load().expect("driver"));
    let cuda = Arc::new(CudaContext::create(0).expect("CUDA"));
    let s = Session::open(Arc::clone(&driver), Arc::clone(&cuda)).expect("session");
    // The ultra-high-quality tuning is of the newer versions.
    let newer = Session::open_with_api(driver, cuda, ApiVersion::V13_0).expect("a session of 13.0");
    println!("codec tuning preset | B  bref | lookahead iadapt-off badapt-off | multipass | aq taq | min max init qp | avg max vbv delay target | ldkfs strict zero-reorder");
    for codec in s.codecs().expect("codecs") {
        for tuning in [
            Tuning::HighQuality,
            Tuning::LowLatency,
            Tuning::UltraLowLatency,
            Tuning::UltraHighQuality,
        ] {
            let s = match tuning {
                Tuning::UltraHighQuality if codec == Codec::H264 => continue,
                Tuning::UltraHighQuality => &newer,
                _ => &s,
            };
            for &preset in Preset::ALL {
                let c = preset_config(s, codec, preset, tuning);
                let rc = c.rcParams;
                let bit = |f: abi::Bits| f.extract(rc.bitfields);
                // SAFETY: the union was zeroed whole and the driver wrote
                // the codec's member; every field of the three members is an
                // integer or a raw pointer, so any bytes are a valid value.
                let b_ref = unsafe {
                    match codec {
                        Codec::H264 => c.encodeCodecConfig.h264Config.useBFramesAsRef.0,
                        Codec::Hevc => c.encodeCodecConfig.hevcConfig.useBFramesAsRef.0,
                        Codec::Av1 => c.encodeCodecConfig.av1Config.useBFramesAsRef.0,
                    }
                };
                println!(
                    "{codec} {tuning:?} {} | {} {b_ref} | {}x{} {} {} | {} | {} {} | {} {} {} | {} {} {} {} {}.{} | {} {} {}",
                    preset.name(),
                    c.frameIntervalP - 1,
                    bit(Rc::enableLookahead),
                    rc.lookaheadDepth,
                    bit(Rc::disableIadapt),
                    bit(Rc::disableBadapt),
                    rc.multiPass.0,
                    bit(Rc::enableAQ),
                    bit(Rc::enableTemporalAQ),
                    bit(Rc::enableMinQP),
                    bit(Rc::enableMaxQP),
                    bit(Rc::enableInitialRCQP),
                    rc.averageBitRate,
                    rc.maxBitRate,
                    rc.vbvBufferSize,
                    rc.vbvInitialDelay,
                    rc.targetQuality,
                    rc.targetQualityLSB,
                    rc.lowDelayKeyFrameScale,
                    bit(Rc::strictGOPTarget),
                    bit(Rc::zeroReorderDelay),
                );
            }
        }
    }
}
