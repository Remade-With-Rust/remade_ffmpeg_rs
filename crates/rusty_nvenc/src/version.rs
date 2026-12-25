//! NVENC API versions, and the two different ways they are encoded.

use core::fmt;

use crate::{abi, Error};

/// An NVENC API version, such as 12.1.
///
/// Two encodings of a version cross the driver boundary, and they are not
/// interchangeable:
///
/// | Who writes it | Encoding | 12.1 is |
/// |---|---|---|
/// | the driver, from `NvEncodeAPIGetMaxSupportedVersion` | `(major << 4) \| minor` | `0xC1` |
/// | the client, in `apiVersion` and struct versions (`NVENCAPI_VERSION`) | `major \| (minor << 24)` | `0x0100_000C` |
///
/// [`ApiVersion::from_driver`] reads the first; [`ApiVersion::to_client`]
/// writes the second.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ApiVersion {
    /// Major version.
    pub major: u32,
    /// Minor version.
    pub minor: u32,
}

impl ApiVersion {
    /// The API version this crate is written against, and so the oldest
    /// driver API it agrees to talk to: 12.1.
    ///
    /// NVIDIA's Video Codec SDK 12.1 needs driver 531.61 or newer on Windows
    /// and 530.41.03 or newer on Linux.
    pub const REQUIRED: Self = Self {
        major: abi::NVENCAPI_MAJOR_VERSION,
        minor: abi::NVENCAPI_MINOR_VERSION,
    };

    /// API 12.2 (Video Codec SDK 12.2): the HEVC temporal filter and
    /// ultra-high-quality tuning, lookahead levels.
    pub const V12_2: Self = Self {
        major: 12,
        minor: 2,
    };

    /// API 13.0 (Video Codec SDK 13.0): the temporal filter for H.264 and
    /// AV1, ultra-high-quality tuning for AV1.
    pub const V13_0: Self = Self {
        major: 13,
        minor: 0,
    };

    /// The version words of this version's structs, if the crate speaks it.
    pub(crate) const fn struct_versions(self) -> Result<abi::StructVersions, Error> {
        match (self.major, self.minor) {
            (12, 1) => Ok(abi::StructVersions::V12_1),
            (12, 2) => Ok(abi::StructVersions::V12_2),
            (13, 0) => Ok(abi::StructVersions::V13_0),
            _ => Err(Error::InvalidCall {
                reason: "the API versions spoken are 12.1, 12.2 and 13.0",
            }),
        }
    }

    /// Decodes the value `NvEncodeAPIGetMaxSupportedVersion` writes.
    #[must_use]
    pub const fn from_driver(raw: u32) -> Self {
        Self {
            major: raw >> 4,
            minor: raw & 0xf,
        }
    }

    /// The header's `NVENCAPI_VERSION` word for this version.
    #[must_use]
    pub const fn to_client(self) -> u32 {
        abi::api_version(self.major, self.minor)
    }
}

impl fmt::Display for ApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_the_driver_encoding() {
        assert_eq!(
            ApiVersion::from_driver(0xC1),
            ApiVersion {
                major: 12,
                minor: 1
            }
        );
        assert_eq!(
            ApiVersion::from_driver(0xC0),
            ApiVersion {
                major: 12,
                minor: 0
            }
        );
        assert_eq!(
            ApiVersion::from_driver(0xD0),
            ApiVersion {
                major: 13,
                minor: 0
            }
        );
        assert_eq!(
            ApiVersion::from_driver(0x92),
            ApiVersion { major: 9, minor: 2 }
        );
        // A major above 15 does not fit one nibble; it must not be truncated.
        assert_eq!(
            ApiVersion::from_driver(0x100),
            ApiVersion {
                major: 16,
                minor: 0
            }
        );
    }

    /// The two encodings differ. Reading the driver's value as a client word,
    /// or the reverse, gives a different version, so mixing them cannot pass.
    #[test]
    fn the_two_encodings_are_not_interchangeable() {
        let v = ApiVersion {
            major: 12,
            minor: 1,
        };
        assert_eq!(v.to_client(), 0x0100_000c);
        assert_eq!(v.to_client(), abi::NVENCAPI_VERSION);
        assert_ne!(ApiVersion::from_driver(v.to_client()), v);
        assert_ne!(v.to_client(), 0xC1);
    }

    #[test]
    fn required_is_the_abi_version() {
        assert_eq!(ApiVersion::REQUIRED.to_string(), "12.1");
        assert_eq!(ApiVersion::REQUIRED.to_client(), abi::NVENCAPI_VERSION);
    }

    /// Ordering is by major, then minor: 12.2 is older than 13.0 although its
    /// minor is larger.
    #[test]
    fn ordering() {
        let v = |major, minor| ApiVersion { major, minor };
        assert!(v(12, 0) < v(12, 1));
        assert!(v(12, 2) < v(13, 0));
        assert!(v(11, 15) < v(12, 0));
        assert!(v(12, 1) >= ApiVersion::REQUIRED);
    }
}
