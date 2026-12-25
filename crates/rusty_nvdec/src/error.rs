//! The crate's error type.

use core::fmt;

use crate::{ChromaFormat, Codec};

/// Why NVDEC could not be used, or why a stream could not be decoded.
///
/// Failures that the driver or this crate detects come back as one of these.
/// Nothing falls back to a software decoder. NVIDIA's driver parses the
/// bitstream inside the caller's process, and this crate cannot isolate that:
/// decode streams you do not trust in a separate process.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Error {
    /// This build target cannot use NVDEC.
    Unsupported {
        /// Why not.
        reason: &'static str,
    },
    /// The NVIDIA decode library could not be opened: no NVIDIA driver is
    /// installed, or it is not on the library search path.
    NoDriver {
        /// The library name that was tried.
        library: &'static str,
        /// What the dynamic loader said.
        detail: String,
    },
    /// The CUDA driver library could not be opened.
    NoCuda {
        /// The library name that was tried.
        library: &'static str,
        /// What the dynamic loader said.
        detail: String,
    },
    /// A driver library opened but does not export a function this crate
    /// needs.
    MissingSymbol {
        /// The library that was opened.
        library: &'static str,
        /// The missing export.
        symbol: &'static str,
    },
    /// The installed driver does not support CUDA 12.1, as the drivers for the
    /// NVDEC API this crate speaks (12.1) do. Updating the NVIDIA driver fixes
    /// it.
    DriverTooOld {
        /// The CUDA version the driver supports, as `major * 1000 + minor * 10`.
        have: i32,
        /// The CUDA version that is needed.
        need: i32,
    },
    /// A call into the CUDA driver returned a failure code.
    Cuda {
        /// The CUDA function that failed.
        call: &'static str,
        /// The `CUresult` it returned.
        code: i32,
    },
    /// A call into the NVDEC driver returned a failure code.
    Nvdec {
        /// The `nvcuvid` function that failed.
        call: &'static str,
        /// The `CUresult` it returned.
        code: i32,
    },
    /// The configuration is wrong in itself.
    InvalidConfig {
        /// What is wrong.
        reason: &'static str,
    },
    /// The stream is one this GPU's decoder, or this crate, cannot decode.
    ///
    /// If the whole sequence is refused (its chroma format, bit depth or
    /// size), every later packet of it reports this again. If only single
    /// pictures are, only their packets do. What follows depends on the codec:
    /// - H.264: later pictures that are predicted from a refused one are
    ///   decoded, without an error and with wrong samples, until the next key
    ///   frame.
    /// - VP9: they are refused too, as [`Error::InvalidStream`].
    UnsupportedStream {
        /// The stream's codec.
        codec: Codec,
        /// Its chroma format.
        chroma: ChromaFormat,
        /// Bits per luma sample.
        bit_depth: u8,
        /// Coded width in pixels.
        width: u32,
        /// Coded height in pixels.
        height: u32,
        /// What is not supported.
        reason: &'static str,
    },
    /// The driver's parser made something of the stream that cannot be
    /// decoded: the data is damaged, or is not of the configured codec.
    InvalidStream {
        /// What is wrong.
        reason: &'static str,
    },
    /// A call that is not allowed in the decoder's current state.
    InvalidCall {
        /// What is wrong.
        reason: &'static str,
    },
    /// Too many decoded frames are waiting: receive some before sending
    /// another packet. The packet was not consumed; send it again.
    QueueFull,
    /// The code that handles the driver's callbacks panicked. The panic was
    /// caught before it could reach the driver. This is a bug in this crate.
    CallbackPanic,
}

impl Error {
    /// Whether the decoder is gone for good: the GPU was removed or reset, or
    /// its driver restarted. Drop the decoder and the CUDA context and build
    /// new ones, or fall back to software.
    #[must_use]
    pub fn is_device_lost(&self) -> bool {
        match self {
            // Deinitialized, device unavailable, invalid context, destroyed
            // context.
            Self::Cuda { code, .. } | Self::Nvdec { code, .. } => {
                matches!(code, 4 | 46 | 201 | 709)
            }
            _ => false,
        }
    }
}

/// The CUDA header's name for the `CUresult` codes a decoder meets.
fn cu_result_name(code: i32) -> &'static str {
    match code {
        1 => "CUDA_ERROR_INVALID_VALUE",
        2 => "CUDA_ERROR_OUT_OF_MEMORY",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        4 => "CUDA_ERROR_DEINITIALIZED",
        46 => "CUDA_ERROR_DEVICE_UNAVAILABLE",
        100 => "CUDA_ERROR_NO_DEVICE",
        101 => "CUDA_ERROR_INVALID_DEVICE",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        205 => "CUDA_ERROR_MAP_FAILED",
        206 => "CUDA_ERROR_UNMAP_FAILED",
        400 => "CUDA_ERROR_INVALID_HANDLE",
        709 => "CUDA_ERROR_CONTEXT_IS_DESTROYED",
        801 => "CUDA_ERROR_NOT_SUPPORTED",
        999 => "CUDA_ERROR_UNKNOWN",
        _ => "CUresult",
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { reason } => write!(f, "NVDEC is not supported here: {reason}"),
            Self::NoDriver { library, detail } => {
                write!(
                    f,
                    "no NVIDIA decode driver: cannot open {library}: {detail}"
                )
            }
            Self::NoCuda { library, detail } => {
                write!(f, "no CUDA driver: cannot open {library}: {detail}")
            }
            Self::MissingSymbol { library, symbol } => {
                write!(f, "{library} does not export {symbol}")
            }
            Self::DriverTooOld { have, need } => write!(
                f,
                "NVIDIA driver too old: it supports CUDA {}.{}, this needs {}.{} \
                 (recommended: driver 531.61 or newer on Windows, 530.41.03 or newer on Linux)",
                have / 1000,
                have % 1000 / 10,
                need / 1000,
                need % 1000 / 10
            ),
            Self::Cuda { call, code } | Self::Nvdec { call, code } => {
                write!(f, "{call} failed: {} ({code})", cu_result_name(*code))
            }
            Self::InvalidConfig { reason } => write!(f, "invalid decoder configuration: {reason}"),
            Self::UnsupportedStream {
                codec,
                chroma,
                bit_depth,
                width,
                height,
                reason,
            } => write!(
                f,
                "cannot decode this stream ({codec:?}, {chroma:?}, {bit_depth} bits, \
                 {width}x{height}): {reason}"
            ),
            Self::InvalidStream { reason } => write!(f, "invalid stream: {reason}"),
            Self::InvalidCall { reason } => write!(f, "invalid call: {reason}"),
            Self::QueueFull => f.write_str(
                "too many decoded frames are waiting: receive frames before sending another packet",
            ),
            Self::CallbackPanic => f.write_str("a decoder callback panicked"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_name_the_cause() {
        let e = Error::DriverTooOld {
            have: 11080,
            need: 12010,
        };
        let text = e.to_string();
        assert!(
            text.contains("CUDA 11.8") && text.contains("12.1"),
            "{text}"
        );
        let e = Error::Nvdec {
            call: "cuvidCreateDecoder",
            code: 801,
        };
        assert_eq!(
            e.to_string(),
            "cuvidCreateDecoder failed: CUDA_ERROR_NOT_SUPPORTED (801)"
        );
    }

    #[test]
    fn device_loss_is_told_from_bad_data() {
        let nvdec = |code| Error::Nvdec {
            call: "cuvidDecodePicture",
            code,
        };
        assert!(nvdec(709).is_device_lost());
        assert!(!nvdec(1).is_device_lost());
        assert!(!Error::QueueFull.is_device_lost());
    }
}
