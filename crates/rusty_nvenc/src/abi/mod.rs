//! The NVENC C ABI, written by hand in Rust: API version 12.1.
//!
//! This module replaces `nvEncodeAPI.h`, `bindgen` and a `-sys` crate. It is
//! data only (`#[repr(C)]` types and constants) and contains no `unsafe`.
//!
//! Names follow the header exactly (`NV_ENC_CONFIG`, `encodeWidth`), so a
//! definition here can be read side by side with the header and with NVIDIA's
//! documentation, and so the layout proof can refer to every type and field by
//! the name the C compiler knows.
//!
//! # How it is kept honest
//!
//! Nothing here is trusted because it was typed carefully. `tools/nvenc/`
//! holds a C program that includes the real header and prints the size,
//! alignment, field offsets, bitfield positions, version constants, enum
//! values and GUIDs the C compiler sees. Its output is committed under
//! `layout/`, and [`layout`](self) turns each line into a `const` assertion
//! against the definitions in this module. A wrong field type, a missing
//! field or a mistyped constant fails the build.
//!
//! # Bitfields
//!
//! A run of C bitfields is one integer field here (named `bitfields`), plus
//! one [`Bits`] constant per C bitfield, named as in the header:
//!
//! ```
//! use rusty_nvenc::abi::{Zeroed, NV_ENC_RC_PARAMS};
//!
//! let mut rc = NV_ENC_RC_PARAMS::ZERO;
//! rc.bitfields = NV_ENC_RC_PARAMS::aqStrength.insert(rc.bitfields, 8);
//! assert_eq!(NV_ENC_RC_PARAMS::aqStrength.extract(rc.bitfields), 8);
//! ```

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]
#![allow(clippy::identity_op)]

mod cuda;
mod enums;
mod functions;
mod guids;
mod layout;
mod newer;
mod structs;

pub use cuda::*;
pub use enums::*;
pub use functions::*;
pub use guids::*;
pub use newer::*;
pub use structs::*;

/// Major version of the NVENC API these definitions describe.
///
/// This and [`NVENCAPI_MINOR_VERSION`] are the only two numbers the struct
/// version constants are built from. Moving either one means re-running the
/// layout proof against that version's header: the committed dump pins 12.1
/// and the build fails until it is regenerated.
pub const NVENCAPI_MAJOR_VERSION: u32 = 12;
/// Minor version of the NVENC API these definitions describe.
pub const NVENCAPI_MINOR_VERSION: u32 = 1;

/// The header's `NVENCAPI_VERSION` for a given API version: major in the low
/// byte, minor in bits 24 and up.
///
/// This is the encoding the client sends (`apiVersion`, and the low bits of
/// every struct version). It is NOT the encoding the driver reports from
/// `NvEncodeAPIGetMaxSupportedVersion`, which is `(major << 4) | minor`; see
/// [`crate::ApiVersion`].
#[must_use]
pub const fn api_version(major: u32, minor: u32) -> u32 {
    major | (minor << 24)
}

/// The header's `NVENCAPI_STRUCT_VERSION(ver)` for a given API version word.
#[must_use]
pub const fn struct_version_for(api_version: u32, revision: u32) -> u32 {
    api_version | (revision << 16) | (0x7 << 28)
}

/// `NVENCAPI_VERSION`: the API version word this crate speaks.
pub const NVENCAPI_VERSION: u32 = api_version(NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION);

/// `NVENCAPI_STRUCT_VERSION(ver)` at this crate's API version.
#[must_use]
pub const fn struct_version(revision: u32) -> u32 {
    struct_version_for(NVENCAPI_VERSION, revision)
}

/// Bit 31, which the header sets on the version of some structs.
const VERSION_HIGH_BIT: u32 = 1 << 31;

/// `NVENC_INFINITE_GOPLENGTH`.
pub const NVENC_INFINITE_GOPLENGTH: u32 = 0xffff_ffff;
/// `NV_MAX_SEQ_HDR_LEN`.
pub const NV_MAX_SEQ_HDR_LEN: u32 = 512;
/// `MAX_NUM_CLOCK_TS`.
pub const MAX_NUM_CLOCK_TS: usize = 3;
/// `NV_MAX_TILE_COLS_AV1`.
pub const NV_MAX_TILE_COLS_AV1: u32 = 64;
/// `NV_MAX_TILE_ROWS_AV1`.
pub const NV_MAX_TILE_ROWS_AV1: u32 = 64;

/// A value whose every field is zero: what C's `= { 0 }` gives.
///
/// The NVENC structs are large (reserved arrays of hundreds of words) and
/// hold raw pointers, so `Default` cannot be derived for them. `ZERO` is the
/// starting point for every parameter struct; the driver requires reserved
/// fields to be zero.
pub trait Zeroed: Sized {
    /// The all-zero value.
    const ZERO: Self;
}

macro_rules! zeroed_int {
    ($($t:ty),*) => { $(impl Zeroed for $t { const ZERO: Self = 0; })* };
}
zeroed_int!(u8, u16, u32, u64, usize, i8, i16, i32, i64);

impl<T> Zeroed for *mut T {
    const ZERO: Self = core::ptr::null_mut();
}
impl<T> Zeroed for *const T {
    const ZERO: Self = core::ptr::null();
}
impl<T: Zeroed, const N: usize> Zeroed for [T; N] {
    const ZERO: Self = [T::ZERO; N];
}
/// Function pointers in the function table are `Option<fn>`; zero is `None`.
impl<T> Zeroed for Option<T> {
    const ZERO: Self = None;
}

/// One C bitfield inside an integer storage unit.
///
/// `unit_offset` is the byte offset of the storage unit in its struct, so
/// [`Bits::bit_offset`] is the field's position from the start of the struct:
/// the number the layout proof checks against the C compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bits {
    unit_offset: usize,
    shift: u32,
    width: u32,
}

impl Bits {
    const fn new(unit_offset: usize, shift: u32, width: u32) -> Self {
        assert!(width >= 1 && shift + width <= 32);
        Self {
            unit_offset,
            shift,
            width,
        }
    }

    /// Position of the field's lowest bit, counted from the struct's first byte.
    #[must_use]
    pub const fn bit_offset(self) -> usize {
        self.unit_offset * 8 + self.shift as usize
    }

    /// Width of the field in bits.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// Largest value the field can hold.
    #[must_use]
    pub const fn max(self) -> u32 {
        u32::MAX >> (32 - self.width)
    }

    /// Reads the field out of its storage unit.
    #[must_use]
    pub const fn extract(self, unit: u32) -> u32 {
        (unit >> self.shift) & self.max()
    }

    /// Returns `unit` with the field set to `value`. Bits of `value` above
    /// the field's width are dropped, as a C bitfield assignment drops them.
    #[must_use]
    pub const fn insert(self, unit: u32, value: u32) -> u32 {
        let mask = self.max() << self.shift;
        (unit & !mask) | ((value << self.shift) & mask)
    }
}

/// Declares the bitfields stored in one integer field, in C declaration
/// order. Each entry is `name: width`; the shift is the sum of the widths
/// before it, which is how both GCC/clang and MSVC allocate bitfields on
/// little-endian x86-64 (the layout proof checks every one).
macro_rules! bits {
    ($S:ident . $unit:ident { $($rest:tt)* }) => {
        impl $S {
            bits!(@go $S, $unit, 0; $($rest)*);
        }
    };
    (@go $S:ident, $unit:ident, $shift:expr; $name:ident : $w:literal, $($rest:tt)*) => {
        #[doc = concat!("Bitfield `", stringify!($name), "` (", stringify!($w), " bit wide), stored in `", stringify!($unit), "`.")]
        pub const $name: $crate::abi::Bits =
            $crate::abi::Bits::new(core::mem::offset_of!($S, $unit), $shift, $w);
        bits!(@go $S, $unit, $shift + $w; $($rest)*);
    };
    (@go $S:ident, $unit:ident, $shift:expr;) => {};
}

/// A C enum as a transparent `u32` with one constant per enumerator.
macro_rules! c_enum {
    ($(#[$m:meta])* $name:ident { $($variant:ident = $value:expr,)* }) => {
        $(#[$m])*
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub struct $name(pub u32);
        impl $crate::abi::Zeroed for $name {
            const ZERO: Self = Self(0);
        }
        $(
            #[doc = concat!("`", stringify!($variant), "`.")]
            pub const $variant: $name = $name($value);
        )*
    };
}

/// A `#[repr(C)]` struct with its [`Zeroed`] value.
macro_rules! c_struct {
    ($(#[$m:meta])* pub struct $name:ident { $($(#[$fm:meta])* pub $f:ident : $t:ty,)* }) => {
        $(#[$m])*
        #[repr(C)]
        #[derive(Clone, Copy)]
        // Fields are named and documented by the header.
        #[allow(missing_docs)]
        pub struct $name {
            $($(#[$fm])* pub $f: $t,)*
        }
        impl $crate::abi::Zeroed for $name {
            const ZERO: Self = Self { $($f: <$t as $crate::abi::Zeroed>::ZERO,)* };
        }
    };
}

/// A `#[repr(C)]` union.
///
/// Its [`Zeroed`] value must leave no byte unwritten, so it is written
/// through a member that is as large as the whole union. Which member that is
/// depends on the pointer width (on 64-bit targets the structs with pointer
/// arrays are the largest, on 32-bit targets the plain `reserved` word array
/// can be), so it is chosen at compile time by size, in declaration order. If
/// no member spans the union, the build fails.
macro_rules! c_union {
    ($(#[$m:meta])* pub union $name:ident {
        $(#[$m0:meta])* pub $f0:ident : $t0:ty,
        $($(#[$fm:meta])* pub $f:ident : $t:ty,)*
    }) => {
        $(#[$m])*
        #[repr(C)]
        #[derive(Clone, Copy)]
        // Members are named and documented by the header.
        #[allow(missing_docs)]
        pub union $name {
            $(#[$m0])* pub $f0: $t0,
            $($(#[$fm])* pub $f: $t,)*
        }
        impl $crate::abi::Zeroed for $name {
            const ZERO: Self = {
                let whole = core::mem::size_of::<Self>();
                if core::mem::size_of::<$t0>() == whole {
                    Self { $f0: <$t0 as $crate::abi::Zeroed>::ZERO }
                }
                $(else if core::mem::size_of::<$t>() == whole {
                    Self { $f: <$t as $crate::abi::Zeroed>::ZERO }
                })*
                else {
                    panic!(concat!("no member of ", stringify!($name), " spans the union"))
                }
            };
        }
    };
}

pub(crate) use {bits, c_enum, c_struct, c_union};

#[cfg(test)]
mod tests {
    use super::*;

    /// The pin: moving the API version is a deliberate act with its own diff.
    /// 12.1 is the floor because it is the first API with AV1 plus the
    /// `NV_ENC_INITIALIZE_PARAMS` and `NV_ENC_PIC_PARAMS` revisions (6) that
    /// this module's layouts describe; 12.0 has different struct revisions.
    #[test]
    fn api_version_pin() {
        assert_eq!((NVENCAPI_MAJOR_VERSION, NVENCAPI_MINOR_VERSION), (12, 1));
        assert_eq!(NVENCAPI_VERSION, 0x0100_000c);
    }

    /// Every struct version is built from the one API version constant: the
    /// low byte carries the major, bits 24..28 the minor, bits 28..31 the
    /// marker 7, and bits 16..24 the struct's own revision.
    #[test]
    fn struct_versions_derive_from_the_api_version() {
        let all: [(&str, u32, u32, bool); 17] = [
            ("CAPS_PARAM", NV_ENC_CAPS_PARAM_VER, 1, false),
            (
                "CREATE_INPUT_BUFFER",
                NV_ENC_CREATE_INPUT_BUFFER_VER,
                1,
                false,
            ),
            (
                "CREATE_BITSTREAM_BUFFER",
                NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
                1,
                false,
            ),
            ("RC_PARAMS", NV_ENC_RC_PARAMS_VER, 1, false),
            ("CONFIG", NV_ENC_CONFIG_VER, 8, true),
            ("INITIALIZE_PARAMS", NV_ENC_INITIALIZE_PARAMS_VER, 6, true),
            ("RECONFIGURE_PARAMS", NV_ENC_RECONFIGURE_PARAMS_VER, 1, true),
            ("PRESET_CONFIG", NV_ENC_PRESET_CONFIG_VER, 4, true),
            ("PIC_PARAMS_MVC", NV_ENC_PIC_PARAMS_MVC_VER, 1, false),
            ("PIC_PARAMS", NV_ENC_PIC_PARAMS_VER, 6, true),
            ("LOCK_BITSTREAM", NV_ENC_LOCK_BITSTREAM_VER, 1, true),
            ("LOCK_INPUT_BUFFER", NV_ENC_LOCK_INPUT_BUFFER_VER, 1, false),
            (
                "MAP_INPUT_RESOURCE",
                NV_ENC_MAP_INPUT_RESOURCE_VER,
                4,
                false,
            ),
            ("REGISTER_RESOURCE", NV_ENC_REGISTER_RESOURCE_VER, 4, false),
            (
                "SEQUENCE_PARAM_PAYLOAD",
                NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER,
                1,
                false,
            ),
            (
                "OPEN_ENCODE_SESSION_EX_PARAMS",
                NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
                1,
                false,
            ),
            ("FUNCTION_LIST", NV_ENCODE_API_FUNCTION_LIST_VER, 2, false),
        ];
        for (name, ver, revision, high) in all {
            assert_eq!(ver & 0xff, NVENCAPI_MAJOR_VERSION, "{name}: major");
            assert_eq!((ver >> 24) & 0xf, NVENCAPI_MINOR_VERSION, "{name}: minor");
            assert_eq!((ver >> 16) & 0xff, revision, "{name}: revision");
            assert_eq!((ver >> 28) & 0x7, 0x7, "{name}: marker");
            assert_eq!(ver >> 31 == 1, high, "{name}: high bit");
        }
    }

    /// The formula at API versions other than the pinned one, against the
    /// values those headers define (`NV_ENC_CAPS_PARAM_VER` is revision 1 in
    /// all of them). A formula that only worked at 12.1 would pass every
    /// other test here.
    #[test]
    fn struct_version_formula_at_other_api_versions() {
        assert_eq!(struct_version_for(api_version(12, 0), 1), 0x7001_000c);
        assert_eq!(struct_version_for(api_version(12, 1), 1), 0x7101_000c);
        assert_eq!(struct_version_for(api_version(12, 2), 1), 0x7201_000c);
        assert_eq!(struct_version_for(api_version(13, 0), 1), 0x7001_000d);
        // One step past: a minor of 15 fills its nibble without touching the marker.
        assert_eq!(struct_version_for(api_version(12, 15), 1), 0x7f01_000c);
    }

    #[test]
    fn bits_insert_and_extract() {
        let f = NV_ENC_RC_PARAMS::aqStrength;
        assert_eq!((f.width(), f.max()), (4, 15));
        let unit = f.insert(u32::MAX, 0);
        assert_eq!(f.extract(unit), 0);
        assert_eq!(unit, !(0xf << 12), "only the field's own bits change");
        assert_eq!(f.extract(f.insert(0, 0x1f)), 0xf, "excess bits are dropped");
        assert_eq!(
            f.insert(0, 0x1f),
            0xf << 12,
            "and do not leak into the next field"
        );
        // A 1-bit field at the top of the unit, and a full-width neighbour.
        let top = NV_ENC_RECONFIGURE_PARAMS::reserved;
        assert_eq!((top.width(), top.max()), (30, (1 << 30) - 1));
        assert_eq!(top.insert(0, u32::MAX), !0b11);
    }

    /// Every bitfield run fills its storage unit exactly, with no overlap:
    /// OR-ing each field's mask gives all ones, and the widths sum to 32.
    #[test]
    fn bitfield_runs_tile_their_unit() {
        fn tile(name: &str, fields: &[Bits]) {
            let (mut seen, mut width) = (0u32, 0);
            for f in fields {
                let mask = f.insert(0, u32::MAX);
                assert_eq!(seen & mask, 0, "{name}: overlapping bitfields");
                seen |= mask;
                width += f.width();
            }
            assert_eq!((seen, width), (u32::MAX, 32), "{name}: unit not filled");
        }
        type Rc = NV_ENC_RC_PARAMS;
        tile(
            "NV_ENC_RC_PARAMS",
            &[
                Rc::enableMinQP,
                Rc::enableMaxQP,
                Rc::enableInitialRCQP,
                Rc::enableAQ,
                Rc::reservedBitField1,
                Rc::enableLookahead,
                Rc::disableIadapt,
                Rc::disableBadapt,
                Rc::enableTemporalAQ,
                Rc::zeroReorderDelay,
                Rc::enableNonRefP,
                Rc::strictGOPTarget,
                Rc::aqStrength,
                Rc::enableExtLookahead,
                Rc::reservedBitFields,
            ],
        );
        type Lock = NV_ENC_LOCK_BITSTREAM;
        tile(
            "NV_ENC_LOCK_BITSTREAM",
            &[
                Lock::doNotWait,
                Lock::ltrFrame,
                Lock::getRCStats,
                Lock::reservedBitFields,
            ],
        );
    }

    #[test]
    fn zero_values_are_zero() {
        let open = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS::ZERO;
        assert_eq!(open.version, 0);
        assert!(open.device.is_null());
        assert!(open.reserved1.iter().all(|&w| w == 0));
        assert!(open.reserved2.iter().all(|p| p.is_null()));
        let list = NV_ENCODE_API_FUNCTION_LIST::ZERO;
        assert!(list.nvEncOpenEncodeSessionEx.is_none());
        assert!(list.nvEncDestroyEncoder.is_none());
        assert_eq!(
            NV_ENC_CONFIG::ZERO.rcParams.rateControlMode,
            NV_ENC_PARAMS_RC_CONSTQP
        );
    }

    /// The two committed dumps, from two compilers on two operating systems,
    /// agree on every line except the one naming the compiler. If a future
    /// header makes them differ, this fails and `layout.rs` (which already
    /// includes each dump only on its own platform) shows where.
    #[test]
    fn linux_and_windows_layouts_are_identical() {
        fn body(dump: &str) -> Vec<&str> {
            dump.lines()
                .filter(|l| !l.starts_with("// compiler:"))
                .collect()
        }
        let linux = body(include_str!("layout/linux_x86_64.in"));
        let windows = body(include_str!("layout/windows_x86_64.in"));
        assert!(
            linux.len() > 1000,
            "dump looks truncated: {} lines",
            linux.len()
        );
        assert_eq!(linux, windows);
    }

    /// The dump must cover what this module defines: one `s!` line per struct
    /// and union, one `v!` per version constant, one `g!` per GUID.
    #[test]
    fn dump_covers_the_census() {
        let dump = include_str!("layout/linux_x86_64.in");
        let count = |prefix: &str| dump.lines().filter(|l| l.starts_with(prefix)).count();
        assert_eq!(count("s!("), 37, "structs and unions (36 NVENC, 1 CUDA)");
        assert_eq!(count("v!("), 17, "struct version constants");
        assert_eq!(count("g!("), 22, "GUIDs");
        assert_eq!(count("e!("), 330, "enum constants");
        assert_eq!(count("// deferred "), 19, "structs left for later bricks");
    }
}
