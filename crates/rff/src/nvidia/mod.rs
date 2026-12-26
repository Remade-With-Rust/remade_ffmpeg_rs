//! Encoding and decoding on NVIDIA GPUs, through our own
//! [`rusty_nvenc`](https://crates.io/crates/rusty_nvenc) and
//! [`rusty_nvdec`](https://crates.io/crates/rusty_nvdec).
//!
//! Nothing here runs unless it is asked for by name. The codec registry keeps
//! its software codecs, and an engine that never names one of these never
//! loads NVIDIA's driver:
//!
//! * an encoder is named in [`StreamCodec::options`] under [`ENCODER`]
//!   (`-c:v hevc_nvenc` on the command line),
//! * a decoder in [`OutputSpec::format_options`] under [`DECODER`]
//!   (`-hwaccel cuda` or `-c:v h264_cuvid` before `-i`).
//!
//! The names are FFmpeg's. NVIDIA's driver does the work inside the calling
//! process: decode files from strangers in software, or in a process of their
//! own.
//!
//! [`StreamCodec::options`]: crate::transcode::StreamCodec::options
//! [`OutputSpec::format_options`]: crate::transcode::OutputSpec::format_options

mod decode;
mod encode;

use rff_codec::{CodecParams, Decoder, Encoder};
use rff_core::{CodecId, Error, Result};

/// The option that names the encoder: one of [`ENCODERS`].
pub const ENCODER: &str = "encoder";
/// The option that names the decoder of the input's video: one of
/// [`DECODERS`], or [`DECODER_AUTO`].
pub const DECODER: &str = "video_decoder";
/// The value of [`DECODER`] for "on the GPU if it can, otherwise in software"
/// (`-hwaccel cuda`).
pub const DECODER_AUTO: &str = "cuda";
/// The encoder option with the stream's frame rate, as `num/den`. The
/// pipeline sets it when it knows the rate.
pub(crate) const FRAME_RATE: &str = "frame_rate";
/// The encoder option with the length of one timestamp tick in seconds, as
/// `num/den`. The pipeline sets it.
pub(crate) const TIME_BASE: &str = "time_base";

/// An encoder or decoder of this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct HardwareCodec {
    /// The name FFmpeg has for it, such as `h264_nvenc`.
    pub name: &'static str,
    /// The codec it codes.
    pub codec: CodecId,
    /// What `-codecs` says of it.
    pub long_name: &'static str,
}

const fn hardware(name: &'static str, codec: CodecId, long_name: &'static str) -> HardwareCodec {
    HardwareCodec {
        name,
        codec,
        long_name,
    }
}

/// The encoders there are.
pub const ENCODERS: [HardwareCodec; 3] = [
    hardware(
        "h264_nvenc",
        CodecId::H264,
        "H.264 on an NVIDIA GPU (NVENC)",
    ),
    hardware("hevc_nvenc", CodecId::Hevc, "HEVC on an NVIDIA GPU (NVENC)"),
    hardware("av1_nvenc", CodecId::Avif, "AV1 on an NVIDIA GPU (NVENC)"),
];

/// The decoders there are.
pub const DECODERS: [HardwareCodec; 7] = [
    hardware(
        "h264_cuvid",
        CodecId::H264,
        "H.264 on an NVIDIA GPU (NVDEC)",
    ),
    hardware("hevc_cuvid", CodecId::Hevc, "HEVC on an NVIDIA GPU (NVDEC)"),
    hardware("av1_cuvid", CodecId::Avif, "AV1 on an NVIDIA GPU (NVDEC)"),
    hardware("vp9_cuvid", CodecId::Vp9, "VP9 on an NVIDIA GPU (NVDEC)"),
    hardware("vp8_cuvid", CodecId::Vp8, "VP8 on an NVIDIA GPU (NVDEC)"),
    hardware(
        "mpeg2_cuvid",
        CodecId::Mpeg2Video,
        "MPEG-2 on an NVIDIA GPU (NVDEC)",
    ),
    hardware(
        "mpeg1_cuvid",
        CodecId::Mpeg1Video,
        "MPEG-1 on an NVIDIA GPU (NVDEC)",
    ),
];

/// The encoder called `name`.
pub fn encoder_named(name: &str) -> Option<HardwareCodec> {
    ENCODERS.into_iter().find(|c| c.name == name)
}

/// The decoder called `name`.
pub fn decoder_named(name: &str) -> Option<HardwareCodec> {
    DECODERS.into_iter().find(|c| c.name == name)
}

/// Makes the encoder called `name`, which must encode `codec`.
pub(crate) fn new_encoder(name: &str, codec: CodecId) -> Result<Box<dyn Encoder>> {
    let known = encoder_named(name)
        .ok_or_else(|| Error::Option(format!("no hardware encoder is called `{name}`")))?;
    if known.codec != codec {
        return Err(Error::Option(format!(
            "`{name}` does not encode {}",
            codec.name()
        )));
    }
    Ok(Box::new(encode::NvencEncoder::new(known)))
}

/// Makes the decoder `name` asks for, configured for the stream. `None`, with
/// the reason, if [`DECODER_AUTO`] was asked for and the stream has to be
/// decoded in software.
pub(crate) fn new_decoder(
    name: &str,
    params: &CodecParams,
) -> Result<std::result::Result<Box<dyn Decoder>, String>> {
    let auto = name == DECODER_AUTO;
    let known = if auto {
        match DECODERS.into_iter().find(|c| c.codec == params.codec_id) {
            Some(known) => known,
            None => {
                return Ok(Err(format!(
                    "-hwaccel: {} is decoded in software",
                    params.codec_id.name()
                )))
            }
        }
    } else {
        decoder_named(name)
            .ok_or_else(|| Error::Option(format!("no hardware decoder is called `{name}`")))?
    };
    if known.codec != params.codec_id {
        return Err(Error::Option(format!(
            "`{name}` cannot decode this input: its video is {}",
            params.codec_id.name()
        )));
    }
    match decode::NvdecDecoder::open(known, params) {
        Ok(decoder) => Ok(Ok(Box::new(decoder))),
        Err(e) if auto => Ok(Err(format!("-hwaccel: decoding in software: {e}"))),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_looked_up_and_checked_against_the_codec() {
        for c in ENCODERS {
            assert_eq!(encoder_named(c.name), Some(c));
            assert!(new_encoder(c.name, c.codec).is_ok());
            assert!(new_encoder(c.name, CodecId::Png).is_err());
        }
        assert!(new_encoder("vp9_nvenc", CodecId::Vp9).is_err());
        assert_eq!(decoder_named("h264_nvenc"), None);
    }

    /// On a machine without a GPU, which is what CI has, this is the whole
    /// story: an error that names the encoder, before any output is written.
    #[test]
    fn without_a_driver_the_encoder_says_so_up_front() {
        for c in ENCODERS {
            let mut encoder = new_encoder(c.name, c.codec).expect("known");
            if let Err(e) = encoder.configure(&rff_core::Dictionary::new()) {
                assert!(e.to_string().contains(c.name), "{e}");
            }
        }
    }

    #[test]
    fn a_decoder_for_another_codec_is_refused_and_auto_falls_back() {
        let params = CodecParams {
            codec_id: CodecId::ProRes,
            ..CodecParams::default()
        };
        assert!(new_decoder("h264_cuvid", &params).is_err());
        assert!(new_decoder("nonsense", &params).is_err());
        let why = new_decoder(DECODER_AUTO, &params).expect("no error").err();
        assert!(why.expect("software").contains("prores"));
    }
}
