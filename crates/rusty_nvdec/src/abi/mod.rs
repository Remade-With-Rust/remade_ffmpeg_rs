//! The NVDEC C ABI, written by hand in Rust: `cuviddec.h` and `nvcuvid.h` of
//! API version 12.1.
//!
//! This module replaces the C headers, `bindgen` and a `-sys` crate. It is
//! data only (`#[repr(C)]` types and constants) and contains no `unsafe`.
//!
//! Names follow the headers exactly (`CUVIDPICPARAMS`, `CurrPicIdx`), so a
//! definition here can be read side by side with them and with NVIDIA's
//! documentation, and so the layout proof can refer to every type and field
//! by the name the C compiler knows.
//!
//! # How it is kept honest
//!
//! `tools/nvdec/` holds a C program that includes the real headers and prints
//! the size, alignment, field offsets, bitfield positions and constants the C
//! compiler sees. Its output is committed under `layout/`, and
//! `layout.rs` turns each line into a `const` assertion against the
//! definitions in this module, on Linux and on Windows. The two differ:
//! `unsigned long` ([`core::ffi::c_ulong`] here) is 8 bytes on Linux and 4 on
//! Windows, and `CUVIDDECODECREATEINFO` and `CUVIDSOURCEDATAPACKET` use it.
//!
//! # Bitfields
//!
//! A run of C bitfields is one integer field here (`bitfields1`,
//! `bitfields2`, ...), plus one [`Bits`] constant per C bitfield, named as in
//! the header:
//!
//! ```
//! use rusty_nvdec::abi::{Zeroed, CUVIDPARSERPARAMS};
//!
//! let mut params = CUVIDPARSERPARAMS::ZERO;
//! params.bitfields1 = CUVIDPARSERPARAMS::bAnnexb.insert(params.bitfields1, 1);
//! assert_eq!(CUVIDPARSERPARAMS::bAnnexb.extract(params.bitfields1), 1);
//! ```

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals)]

mod cuda;
mod enums;
mod functions;
mod layout;
mod structs;

pub use cuda::*;
pub use enums::*;
pub use functions::*;
pub use structs::*;

/// Major version of the NVDEC API these definitions describe.
pub const NVDECAPI_MAJOR_VERSION: u32 = 12;
/// Minor version of the NVDEC API these definitions describe.
pub const NVDECAPI_MINOR_VERSION: u32 = 1;
/// `NVDECAPI_VERSION`: major in the low byte, minor in bits 24 and up. The
/// driver is never asked for it: the NVDEC API has no version negotiation.
pub const NVDECAPI_VERSION: u32 = NVDECAPI_MAJOR_VERSION | (NVDECAPI_MINOR_VERSION << 24);
/// `MAX_CLOCK_TS`.
pub const MAX_CLOCK_TS: usize = 3;

/// A value whose every field is zero: what C's `= { 0 }` gives.
///
/// The NVDEC structs are large (reserved arrays of hundreds of words) and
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

    #[test]
    fn api_version_pin() {
        assert_eq!(NVDECAPI_VERSION, 0x0100_000c);
    }

    #[test]
    fn bits_insert_and_extract() {
        type P = CUVIDAV1PICPARAMS;
        let unit = P::bit_depth_minus8.insert(u32::MAX, 0);
        assert_eq!(P::bit_depth_minus8.extract(unit), 0);
        assert_eq!(P::mono_chrome.extract(unit), 1, "the neighbours stay");
        assert_eq!(P::enable_filter_intra.extract(unit), 1);
        // A value wider than the field loses its high bits, as in C.
        assert_eq!(
            P::bit_depth_minus8.extract(P::bit_depth_minus8.insert(0, 0x12)),
            2
        );
    }

    /// The picture parameters pass from the parser to the decoder by pointer;
    /// their size is the codec union's 1024 words plus the common part.
    #[test]
    fn codec_union_spans_every_codec() {
        let union = core::mem::size_of::<CUVIDCODECSPECIFIC>();
        assert_eq!(union, 4096);
        for codec in [
            core::mem::size_of::<CUVIDH264PICPARAMS>(),
            core::mem::size_of::<CUVIDHEVCPICPARAMS>(),
            core::mem::size_of::<CUVIDVP9PICPARAMS>(),
            core::mem::size_of::<CUVIDAV1PICPARAMS>(),
        ] {
            assert!(codec <= union);
        }
    }
}
