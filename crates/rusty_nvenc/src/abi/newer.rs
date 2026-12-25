//! What API 12.2 and 13.0 add to the 12.1 definitions, and how a session
//! speaks them.
//!
//! In the newer headers almost every field keeps its 12.1 place, and new fields
//! are cut out of reserved words. So there is one set of structs, and on top of
//! it:
//!
//! - [`StructVersions`]: the version words of each API version. A session uses
//!   one set for its whole life; 12.1 unless it asks for something newer.
//! - [`Added`]: a new field, as a word of a 12.1 `reserved` array.
//! - The new enums and enumerators.
//! - [`NV_ENC_RECONFIGURE_PARAMS_R2`], the one struct the crate sends whose
//!   fields did move: `NV_ENC_INITIALIZE_PARAMS`, which it holds in the middle,
//!   became eight bytes shorter.
//!
//! What else moved is per-picture data the crate never sets: time codes and
//! external motion hints. Those fields are the `x!` lines of the dumps; use one
//! with a newer version only after defining its newer struct.
//!
//! None of that is assumed. `layout/v12_2.in` and `layout/v13_0.in` are what a
//! C compiler says about the real headers (`tools/nvenc/layout_newer.c`): the
//! place of every field 12.1 names, then of the fields added. `layout.rs`
//! turns each line into a `const` assertion against the same structs. The two
//! files hold for both targets: MSVC printed them, and clang agrees with every
//! line for Linux x86-64 (`tools/nvenc/linux_layout.py`).
//!
//! Three 12.1 bitfields are gone from 12.2 on: the bit depths of the HEVC and
//! AV1 configurations, which became the words `inputBitDepth` and
//! `outputBitDepth`. Their old bits must be zero in a newer session.

use core::ffi::c_void;
use core::mem::offset_of;

use super::{
    api_version, bits, c_enum, c_struct, struct_version_for, GUID,
    NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE, NV_ENC_BUFFER_FORMAT, NV_ENC_CAPS, NV_ENC_CONFIG,
    NV_ENC_CONFIG_AV1, NV_ENC_CONFIG_H264, NV_ENC_CONFIG_HEVC, NV_ENC_INITIALIZE_PARAMS,
    NV_ENC_OUTPUT_STATS_LEVEL, NV_ENC_RC_PARAMS, NV_ENC_TUNING_INFO, VERSION_HIGH_BIT,
};

c_enum! {
    /// `NV_ENC_TEMPORAL_FILTER_LEVEL` (API 12.2).
    NV_ENC_TEMPORAL_FILTER_LEVEL {
        NV_ENC_TEMPORAL_FILTER_LEVEL_0 = 0,
        NV_ENC_TEMPORAL_FILTER_LEVEL_4 = 4,
    }
}
c_enum! {
    /// `NV_ENC_LOOKAHEAD_LEVEL` (API 12.2).
    NV_ENC_LOOKAHEAD_LEVEL {
        NV_ENC_LOOKAHEAD_LEVEL_0 = 0,
        NV_ENC_LOOKAHEAD_LEVEL_1 = 1,
        NV_ENC_LOOKAHEAD_LEVEL_2 = 2,
        NV_ENC_LOOKAHEAD_LEVEL_3 = 3,
        NV_ENC_LOOKAHEAD_LEVEL_AUTOSELECT = 15,
    }
}
c_enum! {
    /// `NV_ENC_BIT_DEPTH` (API 12.2).
    NV_ENC_BIT_DEPTH {
        NV_ENC_BIT_DEPTH_8 = 8,
        NV_ENC_BIT_DEPTH_10 = 10,
    }
}
/// `NV_ENC_TUNING_INFO_ULTRA_HIGH_QUALITY`: HEVC from API 12.2, AV1 from 13.0.
pub const NV_ENC_TUNING_INFO_ULTRA_HIGH_QUALITY: NV_ENC_TUNING_INFO = NV_ENC_TUNING_INFO(5);
/// `NV_ENC_CAPS_SUPPORT_TEMPORAL_FILTER` (API 12.2).
pub const NV_ENC_CAPS_SUPPORT_TEMPORAL_FILTER: NV_ENC_CAPS = NV_ENC_CAPS(55);
/// `NV_ENC_CAPS_SUPPORT_LOOKAHEAD_LEVEL` (API 12.2): the highest level.
pub const NV_ENC_CAPS_SUPPORT_LOOKAHEAD_LEVEL: NV_ENC_CAPS = NV_ENC_CAPS(56);
/// `NV_ENC_CAPS_SUPPORT_UNIDIRECTIONAL_B` (API 12.2).
pub const NV_ENC_CAPS_SUPPORT_UNIDIRECTIONAL_B: NV_ENC_CAPS = NV_ENC_CAPS(57);

/// A 32-bit field that a newer API version cut out of a 12.1 `reserved` array.
///
/// ```
/// use rusty_nvenc::abi::{Zeroed, NV_ENC_RC_PARAMS};
///
/// let mut rc = NV_ENC_RC_PARAMS::ZERO;
/// NV_ENC_RC_PARAMS::lookaheadLevel.set(&mut rc.reserved, 2);
/// assert_eq!(NV_ENC_RC_PARAMS::lookaheadLevel.get(&rc.reserved), 2);
/// ```
///
/// A session of an older API version must leave it zero: there it is still a
/// reserved word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Added {
    array: usize,
    index: usize,
}

impl Added {
    const fn new(array: usize, index: usize) -> Self {
        Self { array, index }
    }

    /// The field's byte offset from the start of its struct.
    #[must_use]
    pub const fn offset(self) -> usize {
        self.array + 4 * self.index
    }

    /// Reads the field out of its struct's reserved words.
    #[must_use]
    pub const fn get(self, reserved: &[u32]) -> u32 {
        reserved[self.index]
    }

    /// Writes the field into its struct's reserved words.
    pub const fn set(self, reserved: &mut [u32], value: u32) {
        reserved[self.index] = value;
    }
}

macro_rules! added {
    ($S:ident . $array:ident { $($(#[$m:meta])* $name:ident: $index:literal,)* }) => {
        impl $S {
            $($(#[$m])*
            #[doc = concat!("A word of `", stringify!($array), "`.")]
            pub const $name: Added = Added::new(offset_of!($S, $array), $index);)*
        }
    };
}
added! { NV_ENC_RC_PARAMS.reserved {
    /// `lookaheadLevel`, an [`NV_ENC_LOOKAHEAD_LEVEL`] (API 12.2).
    lookaheadLevel: 0,
} }
added! { NV_ENC_CONFIG_H264.reserved1 {
    /// `outputBitDepth`, an [`NV_ENC_BIT_DEPTH`] (API 12.2).
    outputBitDepth: 0,
    /// `inputBitDepth`, an [`NV_ENC_BIT_DEPTH`] (API 12.2).
    inputBitDepth: 1,
    /// `tfLevel`, an [`NV_ENC_TEMPORAL_FILTER_LEVEL`] (API 13.0).
    tfLevel: 2,
} }
added! { NV_ENC_CONFIG_HEVC.reserved1 {
    /// `tfLevel`, an [`NV_ENC_TEMPORAL_FILTER_LEVEL`] (API 12.2).
    tfLevel: 0,
    /// `outputBitDepth`, an [`NV_ENC_BIT_DEPTH`] (API 12.2).
    outputBitDepth: 2,
    /// `inputBitDepth`, an [`NV_ENC_BIT_DEPTH`] (API 12.2).
    inputBitDepth: 3,
} }
added! { NV_ENC_CONFIG_AV1.reserved1 {
    /// `outputBitDepth`, an [`NV_ENC_BIT_DEPTH`] (API 12.2).
    outputBitDepth: 0,
    /// `inputBitDepth`, an [`NV_ENC_BIT_DEPTH`] (API 12.2).
    inputBitDepth: 1,
    /// `tfLevel`, an [`NV_ENC_TEMPORAL_FILTER_LEVEL`] (API 13.0).
    tfLevel: 4,
} }

c_struct! {
    /// `NV_ENC_INITIALIZE_PARAMS` as API 12.2 and 13.0 have it (revision 7).
    ///
    /// Eight bytes shorter than [`NV_ENC_INITIALIZE_PARAMS`], every named field
    /// in the same place: a newer session is initialised with the 12.1 struct
    /// under the newer version word. This one is needed where it sits inside
    /// another struct.
    pub struct NV_ENC_INITIALIZE_PARAMS_R7 {
        pub version: u32,
        pub encodeGUID: GUID,
        pub presetGUID: GUID,
        pub encodeWidth: u32,
        pub encodeHeight: u32,
        pub darWidth: u32,
        pub darHeight: u32,
        pub frameRateNum: u32,
        pub frameRateDen: u32,
        pub enableEncodeAsync: u32,
        pub enablePTD: u32,
        pub bitfields: u32,
        pub privDataSize: u32,
        pub reserved: u32,
        pub privData: *mut c_void,
        pub encodeConfig: *mut NV_ENC_CONFIG,
        pub maxEncodeWidth: u32,
        pub maxEncodeHeight: u32,
        pub maxMEHintCountsPerBlock: [NVENC_EXTERNAL_ME_HINT_COUNTS_PER_BLOCKTYPE; 2],
        pub tuningInfo: NV_ENC_TUNING_INFO,
        pub bufferFormat: NV_ENC_BUFFER_FORMAT,
        pub numStateBuffers: u32,
        pub outputStatsLevel: NV_ENC_OUTPUT_STATS_LEVEL,
        pub reserved1: [u32; 284],
        pub reserved2: [*mut c_void; 64],
    }
}
bits! { NV_ENC_INITIALIZE_PARAMS_R7.bitfields {
    reportSliceOffsets: 1,
    enableSubFrameWrite: 1,
    enableExternalMEHints: 1,
    enableMEOnlyMode: 1,
    enableWeightedPrediction: 1,
    splitEncodeMode: 4,
    enableOutputInVidmem: 1,
    enableReconFrameOutput: 1,
    enableOutputStats: 1,
    enableUniDirectionalB: 1,
    reservedBitFields: 19,
} }

impl NV_ENC_INITIALIZE_PARAMS_R7 {
    /// The same parameters in the newer layout. The version word is copied too.
    #[must_use]
    pub const fn from_base(p: &NV_ENC_INITIALIZE_PARAMS) -> Self {
        Self {
            version: p.version,
            encodeGUID: p.encodeGUID,
            presetGUID: p.presetGUID,
            encodeWidth: p.encodeWidth,
            encodeHeight: p.encodeHeight,
            darWidth: p.darWidth,
            darHeight: p.darHeight,
            frameRateNum: p.frameRateNum,
            frameRateDen: p.frameRateDen,
            enableEncodeAsync: p.enableEncodeAsync,
            enablePTD: p.enablePTD,
            bitfields: p.bitfields,
            privDataSize: p.privDataSize,
            reserved: 0,
            privData: p.privData,
            encodeConfig: p.encodeConfig,
            maxEncodeWidth: p.maxEncodeWidth,
            maxEncodeHeight: p.maxEncodeHeight,
            maxMEHintCountsPerBlock: p.maxMEHintCountsPerBlock,
            tuningInfo: p.tuningInfo,
            bufferFormat: p.bufferFormat,
            numStateBuffers: p.numStateBuffers,
            outputStatsLevel: p.outputStatsLevel,
            reserved1: [0; 284],
            reserved2: [core::ptr::null_mut(); 64],
        }
    }
}

c_struct! {
    /// `NV_ENC_RECONFIGURE_PARAMS` as API 12.2 and 13.0 have it (revision 2):
    /// the reset and IDR flags sit eight bytes earlier than in
    /// [`NV_ENC_RECONFIGURE_PARAMS`](super::NV_ENC_RECONFIGURE_PARAMS).
    pub struct NV_ENC_RECONFIGURE_PARAMS_R2 {
        pub version: u32,
        pub reserved: u32,
        pub reInitEncodeParams: NV_ENC_INITIALIZE_PARAMS_R7,
        pub bitfields: u32,
        pub reserved2: u32,
    }
}
bits! { NV_ENC_RECONFIGURE_PARAMS_R2.bitfields {
    resetEncoder: 1,
    forceIDR: 1,
    reserved1: 30,
} }

macro_rules! versions {
    ($($field:ident = $name:ident: $base:literal, $newer:literal $(| $high:ident)?;)*) => {
        /// The version words of one API version: `apiVersion` for the session,
        /// and one per struct handed to the driver.
        ///
        /// The struct revisions of 12.2 and 13.0 are the same; only the API
        /// version in the words differs.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub struct StructVersions {
            /// `NVENCAPI_VERSION`.
            pub api: u32,
            $(#[doc = concat!("`", stringify!($name), "`.")]
            pub $field: u32,)*
        }

        impl StructVersions {
            /// API 12.1, the version the constants of this module carry.
            pub const V12_1: Self = {
                let api = api_version(12, 1);
                Self { api, $($field: struct_version_for(api, $base) $(| $high)?,)* }
            };
            const fn newer(api: u32) -> Self {
                Self { api, $($field: struct_version_for(api, $newer) $(| $high)?,)* }
            }
            /// API 12.2: the HEVC temporal filter, lookahead levels, HEVC
            /// ultra-high-quality tuning.
            pub const V12_2: Self = Self::newer(api_version(12, 2));
            /// API 13.0: the temporal filter for H.264 and AV1,
            /// ultra-high-quality tuning for AV1.
            pub const V13_0: Self = Self::newer(api_version(13, 0));
        }

        // The header's names, for the `v!` lines of a dump: `layout.rs` opens
        // the version's module over the 12.1 constants.
        macro_rules! names {
            ($versions:expr) => {
                $(const $name: u32 = $versions.$field;)*
            };
        }
        pub(super) use names;
    };
}
versions! {
    caps_param = NV_ENC_CAPS_PARAM_VER: 1, 1;
    create_input_buffer = NV_ENC_CREATE_INPUT_BUFFER_VER: 1, 2;
    create_bitstream_buffer = NV_ENC_CREATE_BITSTREAM_BUFFER_VER: 1, 1;
    rc_params = NV_ENC_RC_PARAMS_VER: 1, 1;
    config = NV_ENC_CONFIG_VER: 8, 9 | VERSION_HIGH_BIT;
    initialize_params = NV_ENC_INITIALIZE_PARAMS_VER: 6, 7 | VERSION_HIGH_BIT;
    reconfigure_params = NV_ENC_RECONFIGURE_PARAMS_VER: 1, 2 | VERSION_HIGH_BIT;
    preset_config = NV_ENC_PRESET_CONFIG_VER: 4, 5 | VERSION_HIGH_BIT;
    pic_params_mvc = NV_ENC_PIC_PARAMS_MVC_VER: 1, 1;
    pic_params = NV_ENC_PIC_PARAMS_VER: 6, 7 | VERSION_HIGH_BIT;
    lock_bitstream = NV_ENC_LOCK_BITSTREAM_VER: 1, 2 | VERSION_HIGH_BIT;
    lock_input_buffer = NV_ENC_LOCK_INPUT_BUFFER_VER: 1, 1;
    event_params = NV_ENC_EVENT_PARAMS_VER: 1, 2;
    map_input_resource = NV_ENC_MAP_INPUT_RESOURCE_VER: 4, 4;
    register_resource = NV_ENC_REGISTER_RESOURCE_VER: 4, 5;
    sequence_param_payload = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER: 1, 1;
    open_encode_session_ex_params = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: 1, 1;
    function_list = NV_ENCODE_API_FUNCTION_LIST_VER: 2, 2;
}

#[cfg(test)]
mod tests {
    use super::super::*;

    /// The dumps of the newer headers name every field and enumerator the 12.1
    /// dump names, except reserved space, the three bit-depth bitfields that
    /// became words, the counts, and what stands in or behind a struct that
    /// changed size (its own assertions are in the newer dump): a field a header dropped or moved cannot
    /// go unnoticed, because the assertions run over what the dump lists.
    #[test]
    fn newer_dumps_cover_the_12_1_dump() {
        let base = include_str!("layout/windows_x86_64.in");
        for newer in [
            include_str!("layout/v12_2.in"),
            include_str!("layout/v13_0.in"),
        ] {
            let lines: std::collections::HashSet<&str> = newer.lines().collect();
            let missing: Vec<&str> = base
                .lines()
                .filter(|l| ["s!", "f!", "m!", "b!", "e!", "g!"].contains(&&l[..2]))
                .filter(|l| !l.contains(", reserved") && !l.contains("(CUDA_"))
                .filter(|l| !lines.contains(l))
                .collect();
            let gone: Vec<&str> = missing
                .iter()
                .map(|l| l.split(['(', ')']).nth(1).unwrap())
                .collect();
            assert_eq!(
                gone,
                [
                    "NV_ENC_TIME_CODE, 28, 4",
                    "NV_ENC_CONFIG_HEVC, pixelBitDepthMinus8, 139, 3",
                    "NV_ENC_CONFIG_AV1, inputPixelBitDepthMinus8, 140, 3",
                    "NV_ENC_CONFIG_AV1, pixelBitDepthMinus8, 143, 3",
                    "NV_ENC_INITIALIZE_PARAMS, 1808, 8",
                    "NV_ENC_RECONFIGURE_PARAMS, 1824, 8",
                    "NV_ENC_RECONFIGURE_PARAMS, reInitEncodeParams, 8, 1808",
                    "NV_ENC_RECONFIGURE_PARAMS, resetEncoder, 14528, 1",
                    "NV_ENC_RECONFIGURE_PARAMS, forceIDR, 14529, 1",
                    "NV_ENC_PIC_PARAMS_H264, timeCode, 208, 28",
                    "NV_ENC_PIC_PARAMS_HEVC, timeCode, 72, 28",
                    "NV_ENC_PIC_PARAMS_AV1, 1552, 8",
                    "NV_ENC_CODEC_PIC_PARAMS, 1552, 8",
                    "NV_ENC_CODEC_PIC_PARAMS, av1PicParams, 0, 1552",
                    "NV_ENC_PIC_PARAMS, codecPicParams, 80, 1552",
                    "NV_ENC_PIC_PARAMS, meHintCountsPerBlock, 1632, 32",
                    "NV_ENC_PIC_PARAMS, meExternalHints, 1664, 8",
                    "NV_ENC_LOCK_BITSTREAM, 1552, 8",
                    "NV_ENC_CAPS_EXPOSED_COUNT, 55",
                    "NV_ENC_TUNING_INFO_COUNT, 5",
                ]
            );
        }
    }

    #[test]
    fn the_base_versions_are_the_12_1_constants() {
        let v = StructVersions::V12_1;
        assert_eq!(v.api, NVENCAPI_VERSION);
        assert_eq!(v.config, NV_ENC_CONFIG_VER);
        assert_eq!(v.initialize_params, NV_ENC_INITIALIZE_PARAMS_VER);
        assert_eq!(v.reconfigure_params, NV_ENC_RECONFIGURE_PARAMS_VER);
        assert_eq!(v.preset_config, NV_ENC_PRESET_CONFIG_VER);
        assert_eq!(v.pic_params, NV_ENC_PIC_PARAMS_VER);
        assert_eq!(v.lock_bitstream, NV_ENC_LOCK_BITSTREAM_VER);
        assert_eq!(v.event_params, NV_ENC_EVENT_PARAMS_VER);
        assert_eq!(v.register_resource, NV_ENC_REGISTER_RESOURCE_VER);
        assert_eq!(v.function_list, NV_ENCODE_API_FUNCTION_LIST_VER);
    }
}
