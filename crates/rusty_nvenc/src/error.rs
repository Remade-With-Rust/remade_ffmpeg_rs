//! The crate's error type.

use core::fmt;

use crate::abi::{self, NVENCSTATUS};
use crate::ApiVersion;

/// A status code returned by the NVENC driver (`NVENCSTATUS`).
///
/// It keeps the raw code, so a value newer drivers add stays reportable.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Status(pub NVENCSTATUS);

impl Status {
    /// The raw `NVENCSTATUS` number.
    #[must_use]
    pub const fn code(self) -> u32 {
        self.0 .0
    }

    /// Whether this is `NV_ENC_SUCCESS`.
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.code() == abi::NV_ENC_SUCCESS.0
    }

    /// The header's name for the code, or `None` for a code this API version
    /// does not define.
    #[must_use]
    pub const fn name(self) -> Option<&'static str> {
        // In the header's order; the code is the index. `status_names_follow_the_header`
        // checks every entry against the constants.
        const NAMES: [&str; 27] = [
            "NV_ENC_SUCCESS",
            "NV_ENC_ERR_NO_ENCODE_DEVICE",
            "NV_ENC_ERR_UNSUPPORTED_DEVICE",
            "NV_ENC_ERR_INVALID_ENCODERDEVICE",
            "NV_ENC_ERR_INVALID_DEVICE",
            "NV_ENC_ERR_DEVICE_NOT_EXIST",
            "NV_ENC_ERR_INVALID_PTR",
            "NV_ENC_ERR_INVALID_EVENT",
            "NV_ENC_ERR_INVALID_PARAM",
            "NV_ENC_ERR_INVALID_CALL",
            "NV_ENC_ERR_OUT_OF_MEMORY",
            "NV_ENC_ERR_ENCODER_NOT_INITIALIZED",
            "NV_ENC_ERR_UNSUPPORTED_PARAM",
            "NV_ENC_ERR_LOCK_BUSY",
            "NV_ENC_ERR_NOT_ENOUGH_BUFFER",
            "NV_ENC_ERR_INVALID_VERSION",
            "NV_ENC_ERR_MAP_FAILED",
            "NV_ENC_ERR_NEED_MORE_INPUT",
            "NV_ENC_ERR_ENCODER_BUSY",
            "NV_ENC_ERR_EVENT_NOT_REGISTERD",
            "NV_ENC_ERR_GENERIC",
            "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY",
            "NV_ENC_ERR_UNIMPLEMENTED",
            "NV_ENC_ERR_RESOURCE_REGISTER_FAILED",
            "NV_ENC_ERR_RESOURCE_NOT_REGISTERED",
            "NV_ENC_ERR_RESOURCE_NOT_MAPPED",
            "NV_ENC_ERR_NEED_MORE_OUTPUT",
        ];
        let code = self.code() as usize;
        if code < NAMES.len() {
            Some(NAMES[code])
        } else {
            None
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.name() {
            Some(name) => write!(f, "{name} ({})", self.code()),
            None => write!(f, "unknown NVENCSTATUS {}", self.code()),
        }
    }
}

impl fmt::Debug for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Status({self})")
    }
}

/// Why NVENC could not be used.
///
/// Every failure is one of these; nothing in this crate panics on a driver or
/// platform problem, and nothing falls back to a software encoder.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Error {
    /// This build target cannot use NVENC (or not yet).
    Unsupported {
        /// Why not.
        reason: &'static str,
    },
    /// The NVIDIA driver library could not be opened: no NVIDIA driver is
    /// installed, or it is not on the library search path.
    NoDriver {
        /// The library name that was tried.
        library: String,
        /// What the dynamic loader said.
        detail: String,
    },
    /// The library opened but does not export a function NVENC needs, so it
    /// is not a usable NVENC driver.
    MissingSymbol {
        /// The library that was opened.
        library: String,
        /// The missing export.
        symbol: &'static str,
    },
    /// The installed driver's newest NVENC API is older than 12.1, or than
    /// the version an option asks for ([`crate::Config::required_api`]).
    /// Updating the NVIDIA driver fixes it.
    DriverTooOld {
        /// Newest API version the installed driver supports.
        have: ApiVersion,
        /// API version that is needed.
        need: ApiVersion,
    },
    /// The driver returned a function table without an entry this crate
    /// needs.
    IncompleteFunctionTable {
        /// The entry that was null.
        function: &'static str,
    },
    /// A call into the NVENC driver returned a failure status.
    Driver {
        /// The driver function that failed.
        call: &'static str,
        /// What it returned.
        status: Status,
        /// The driver's own description of the failure
        /// (`nvEncGetLastErrorString`), or empty if it gave none. Many
        /// failures have none.
        detail: String,
    },
    /// The CUDA driver library could not be opened.
    NoCuda {
        /// The library name that was tried.
        library: String,
        /// What the dynamic loader said.
        detail: String,
    },
    /// A call into the CUDA driver returned a failure code (`CUresult`).
    Cuda {
        /// The CUDA function that failed.
        call: &'static str,
        /// The `CUresult` it returned.
        code: i32,
    },
    /// The Direct3D 11 device is on a GPU that is not NVIDIA's, so NVENC cannot
    /// read its textures. On a laptop with two GPUs each screen is captured on
    /// the GPU it is wired to: send those frames from CPU memory instead
    /// (`Encoder::new`).
    NotNvidia {
        /// The PCI vendor of the device's GPU (0x8086 is Intel, 0x1002 AMD).
        vendor: u32,
    },
    /// A Direct3D 11 or DXGI call failed (Windows).
    D3d11 {
        /// The function or method that failed.
        call: &'static str,
        /// The `HRESULT` it returned.
        code: i32,
    },
    /// Windows refused to read or change the process's GPU scheduling
    /// priority (`GpuProcessPriority`), or to say how the GPU is scheduled
    /// (`D3d11Device::hardware_scheduling`). Nothing was changed, and
    /// encoding is not affected.
    GpuPriority {
        /// The function that failed.
        call: &'static str,
        /// The `NTSTATUS` it returned: 0xC0000022 (access denied) and
        /// 0xC0000061 (privilege not held) mean the process may not raise
        /// its class.
        status: i32,
    },
    /// A call on a `WatchedEncoder` did not return within its time limit. The
    /// encoder is only good for dropping.
    Timeout,
    /// The configuration is wrong in itself: no GPU would take it.
    InvalidConfig {
        /// What is wrong.
        reason: &'static str,
    },
    /// The configuration is valid but this GPU's encoder cannot do it.
    UnsupportedConfig {
        /// What is not supported.
        reason: &'static str,
    },
    /// A frame does not fit the encoder it was given to. Nothing was sent
    /// to the GPU.
    InvalidFrame {
        /// What is wrong.
        reason: &'static str,
    },
    /// A call that is not allowed in the encoder's current state.
    InvalidCall {
        /// What is wrong.
        reason: &'static str,
    },
    /// Every input surface is in use: collect packets before sending
    /// another frame.
    QueueFull,
}

impl Error {
    /// Whether the encoder is gone for good: the GPU was removed, reset or its
    /// driver restarted. Drop the encoder (and a Direct3D device, which is
    /// lost with it) and build a new one, or fall back to software.
    ///
    /// `false` for everything that concerns one call, and for failures the
    /// driver does not explain.
    #[must_use]
    pub fn is_session_lost(&self) -> bool {
        match self {
            Self::Driver { status, .. } => matches!(
                status.0,
                abi::NV_ENC_ERR_INVALID_ENCODERDEVICE
                    | abi::NV_ENC_ERR_INVALID_DEVICE
                    | abi::NV_ENC_ERR_DEVICE_NOT_EXIST
            ),
            // Deinitialized, device unavailable, device lost its context.
            Self::Cuda { code, .. } => matches!(code, 4 | 46 | 201 | 709),
            // DXGI_ERROR_DEVICE_REMOVED, _HUNG, _RESET, _DRIVER_INTERNAL_ERROR.
            Self::D3d11 { code, .. } => {
                matches!(
                    *code as u32,
                    0x887A_0005 | 0x887A_0006 | 0x887A_0007 | 0x887A_0020
                )
            }
            _ => false,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { reason } => write!(f, "NVENC is not supported here: {reason}"),
            Self::NoDriver { library, detail } => {
                write!(
                    f,
                    "no NVIDIA encode driver: cannot open {library}: {detail}"
                )
            }
            Self::MissingSymbol { library, symbol } => {
                write!(f, "{library} does not export {symbol}")
            }
            Self::DriverTooOld { have, need } => {
                write!(
                    f,
                    "NVIDIA driver too old: it supports NVENC API {have}, this needs {need} "
                )?;
                f.write_str(if *need <= ApiVersion::REQUIRED {
                    "(driver 531.61 or newer on Windows, 530.41.03 or newer on Linux)"
                } else if *need <= ApiVersion::V12_2 {
                    "(driver 551.76 or newer on Windows, 550.54.14 or newer on Linux)"
                } else {
                    "(driver 570 or newer)"
                })
            }
            Self::IncompleteFunctionTable { function } => {
                write!(f, "the NVENC driver did not provide {function}")
            }
            Self::Driver {
                call,
                status,
                detail,
            } => {
                write!(f, "{call} failed: {status}")?;
                if !detail.is_empty() {
                    write!(f, ": {detail}")?;
                }
                Ok(())
            }
            Self::NoCuda { library, detail } => {
                write!(f, "no CUDA driver: cannot open {library}: {detail}")
            }
            Self::Cuda { call, code } => write!(f, "{call} failed: CUresult {code}"),
            Self::Timeout => f.write_str("the encoder did not answer within the time limit"),
            Self::NotNvidia { vendor } => write!(
                f,
                "the Direct3D 11 device is not on an NVIDIA GPU (PCI vendor {vendor:#06x})"
            ),
            Self::D3d11 { call, code } => write!(f, "{call} failed: HRESULT {code:#010x}"),
            Self::GpuPriority { call, status } => {
                write!(f, "{call} failed: NTSTATUS {status:#010x}")
            }
            Self::InvalidConfig { reason } => write!(f, "invalid encoder configuration: {reason}"),
            Self::UnsupportedConfig { reason } => {
                write!(f, "this GPU cannot encode that configuration: {reason}")
            }
            Self::InvalidFrame { reason } => write!(f, "invalid frame: {reason}"),
            Self::InvalidCall { reason } => write!(f, "invalid call: {reason}"),
            Self::QueueFull => f.write_str(
                "every input surface is in use: receive packets before sending another frame",
            ),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_names_follow_the_header() {
        let all = [
            (abi::NV_ENC_SUCCESS, "NV_ENC_SUCCESS"),
            (
                abi::NV_ENC_ERR_NO_ENCODE_DEVICE,
                "NV_ENC_ERR_NO_ENCODE_DEVICE",
            ),
            (
                abi::NV_ENC_ERR_UNSUPPORTED_DEVICE,
                "NV_ENC_ERR_UNSUPPORTED_DEVICE",
            ),
            (
                abi::NV_ENC_ERR_INVALID_ENCODERDEVICE,
                "NV_ENC_ERR_INVALID_ENCODERDEVICE",
            ),
            (abi::NV_ENC_ERR_INVALID_DEVICE, "NV_ENC_ERR_INVALID_DEVICE"),
            (
                abi::NV_ENC_ERR_DEVICE_NOT_EXIST,
                "NV_ENC_ERR_DEVICE_NOT_EXIST",
            ),
            (abi::NV_ENC_ERR_INVALID_PTR, "NV_ENC_ERR_INVALID_PTR"),
            (abi::NV_ENC_ERR_INVALID_EVENT, "NV_ENC_ERR_INVALID_EVENT"),
            (abi::NV_ENC_ERR_INVALID_PARAM, "NV_ENC_ERR_INVALID_PARAM"),
            (abi::NV_ENC_ERR_INVALID_CALL, "NV_ENC_ERR_INVALID_CALL"),
            (abi::NV_ENC_ERR_OUT_OF_MEMORY, "NV_ENC_ERR_OUT_OF_MEMORY"),
            (
                abi::NV_ENC_ERR_ENCODER_NOT_INITIALIZED,
                "NV_ENC_ERR_ENCODER_NOT_INITIALIZED",
            ),
            (
                abi::NV_ENC_ERR_UNSUPPORTED_PARAM,
                "NV_ENC_ERR_UNSUPPORTED_PARAM",
            ),
            (abi::NV_ENC_ERR_LOCK_BUSY, "NV_ENC_ERR_LOCK_BUSY"),
            (
                abi::NV_ENC_ERR_NOT_ENOUGH_BUFFER,
                "NV_ENC_ERR_NOT_ENOUGH_BUFFER",
            ),
            (
                abi::NV_ENC_ERR_INVALID_VERSION,
                "NV_ENC_ERR_INVALID_VERSION",
            ),
            (abi::NV_ENC_ERR_MAP_FAILED, "NV_ENC_ERR_MAP_FAILED"),
            (
                abi::NV_ENC_ERR_NEED_MORE_INPUT,
                "NV_ENC_ERR_NEED_MORE_INPUT",
            ),
            (abi::NV_ENC_ERR_ENCODER_BUSY, "NV_ENC_ERR_ENCODER_BUSY"),
            (
                abi::NV_ENC_ERR_EVENT_NOT_REGISTERD,
                "NV_ENC_ERR_EVENT_NOT_REGISTERD",
            ),
            (abi::NV_ENC_ERR_GENERIC, "NV_ENC_ERR_GENERIC"),
            (
                abi::NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY,
                "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY",
            ),
            (abi::NV_ENC_ERR_UNIMPLEMENTED, "NV_ENC_ERR_UNIMPLEMENTED"),
            (
                abi::NV_ENC_ERR_RESOURCE_REGISTER_FAILED,
                "NV_ENC_ERR_RESOURCE_REGISTER_FAILED",
            ),
            (
                abi::NV_ENC_ERR_RESOURCE_NOT_REGISTERED,
                "NV_ENC_ERR_RESOURCE_NOT_REGISTERED",
            ),
            (
                abi::NV_ENC_ERR_RESOURCE_NOT_MAPPED,
                "NV_ENC_ERR_RESOURCE_NOT_MAPPED",
            ),
            (
                abi::NV_ENC_ERR_NEED_MORE_OUTPUT,
                "NV_ENC_ERR_NEED_MORE_OUTPUT",
            ),
        ];
        for (i, (status, name)) in all.into_iter().enumerate() {
            assert_eq!(status.0 as usize, i, "{name} is out of order");
            assert_eq!(Status(status).name(), Some(name));
        }
        // One past the last code this header defines.
        let past = Status(NVENCSTATUS(abi::NV_ENC_ERR_NEED_MORE_OUTPUT.0 + 1));
        assert_eq!(past.name(), None);
        assert_eq!(past.to_string(), "unknown NVENCSTATUS 27");
        assert!(Status(abi::NV_ENC_SUCCESS).is_success());
        assert!(!Status(abi::NV_ENC_ERR_GENERIC).is_success());
        assert_eq!(
            Status(abi::NV_ENC_ERR_GENERIC).to_string(),
            "NV_ENC_ERR_GENERIC (20)"
        );
    }

    #[test]
    fn driver_errors_carry_the_drivers_own_words() {
        let mut e = Error::Driver {
            call: "nvEncInitializeEncoder",
            status: Status(abi::NV_ENC_ERR_INVALID_PARAM),
            detail: String::new(),
        };
        assert_eq!(
            e.to_string(),
            "nvEncInitializeEncoder failed: NV_ENC_ERR_INVALID_PARAM (8)"
        );
        if let Error::Driver { detail, .. } = &mut e {
            *detail = String::from("Gop Length should be greater than number of B frames + 1");
        }
        assert!(e
            .to_string()
            .ends_with("(8): Gop Length should be greater than number of B frames + 1"));
    }

    #[test]
    fn errors_say_what_to_do() {
        let e = Error::DriverTooOld {
            have: ApiVersion {
                major: 11,
                minor: 1,
            },
            need: ApiVersion::REQUIRED,
        };
        let text = e.to_string();
        assert!(text.contains("11.1") && text.contains("12.1"), "{text}");
        assert!(
            text.contains("530.41.03") && text.contains("531.61"),
            "{text}"
        );
        // A newer option needs a newer driver than the crate itself does.
        let have = ApiVersion::REQUIRED;
        for (need, driver) in [
            (ApiVersion::V12_2, ["551.76", "550.54.14"]),
            (ApiVersion::V13_0, ["13.0", "570"]),
        ] {
            let text = Error::DriverTooOld { have, need }.to_string();
            assert!(driver.iter().all(|d| text.contains(d)), "{text}");
            assert!(!text.contains("531.61"), "{text}");
        }
    }
}
