//! The layout proof: `const` assertions against the C compiler's own answers.
//!
//! `layout/linux_x86_64.in` and `layout/windows_x86_64.in` are the verbatim
//! output of `tools/nvenc/layout_dump.c`, a C program that includes the real
//! `nvEncodeAPI.h` and prints one macro invocation per fact:
//!
//! | line | asserts |
//! |---|---|
//! | `s!(T, size, align)` | `size_of::<T>()`, `align_of::<T>()` |
//! | `f!(T, field, offset, size)` | `offset_of!(T, field)` and the field's size |
//! | `m!(T, member, offset, size)` | a union member's offset |
//! | `b!(T, field, bit, width)` | a bitfield's bit position and width |
//! | `v!(NAME, value)` | a struct version constant |
//! | `k!(NAME, value)` | another integer constant |
//! | `e!(NAME, value)` | an enum constant |
//! | `g!(NAME, ...)` | a GUID |
//! | `n!(T, field, offset, size)` | a field a newer API version added (`newer.rs`) |
//! | `z!(T, size, align)` | a struct a newer API version shortened |
//! | `x!(T, ...)` | nothing: a place that moved and that the crate leaves zero |
//!
//! Each dump is included only on the target it was produced for. On any other
//! target the layout lines expand to nothing (no proof exists there, and the
//! loader reports `Unsupported`), while the constants, which do not depend on
//! the target, are still checked.
//!
//! Everything here is evaluated at compile time; the module has no run-time
//! content.

use super::*;

const fn guid_eq(a: &GUID, b: &GUID) -> bool {
    let mut i = 0;
    while i < 8 {
        if a.Data4[i] != b.Data4[i] {
            return false;
        }
        i += 1;
    }
    a.Data1 == b.Data1 && a.Data2 == b.Data2 && a.Data3 == b.Data3
}

macro_rules! v {
    ($name:ident, $value:expr) => {
        const _: () = assert!($name == $value);
    };
}
macro_rules! k {
    ($name:ident, $value:expr) => {
        const _: () = assert!($name as u64 == $value);
    };
}
macro_rules! e {
    ($name:ident, $value:expr) => {
        const _: () = assert!($name.0 as i64 == $value);
    };
}
macro_rules! g {
    ($name:ident, $d1:expr, $d2:expr, $d3:expr, $d4:expr) => {
        const _: () = assert!(guid_eq(
            &$name,
            &GUID {
                Data1: $d1,
                Data2: $d2,
                Data3: $d3,
                Data4: $d4,
            }
        ));
    };
}

macro_rules! x {
    ($($t:tt)*) => {};
}

// The layout macros come in two forms, chosen by target: real assertions where
// a dump exists for the target, and nothing elsewhere.

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
mod proven {
    macro_rules! s {
        ($T:ident, $size:expr, $align:expr) => {
            const _: () = assert!(core::mem::size_of::<$T>() == $size);
            const _: () = assert!(core::mem::align_of::<$T>() == $align);
        };
    }
    macro_rules! f {
        ($T:ident, $f:ident, $offset:expr, $size:expr) => {
            const _: () = assert!(core::mem::offset_of!($T, $f) == $offset);
            const _: () = {
                let zero = <$T as Zeroed>::ZERO;
                assert!(core::mem::size_of_val(&zero.$f) == $size);
            };
        };
    }
    macro_rules! m {
        ($T:ident, $f:ident, $offset:expr, $size:expr) => {
            const _: () = assert!(core::mem::offset_of!($T, $f) == $offset);
        };
    }
    macro_rules! b {
        ($T:ident, $f:ident, $bit:expr, $width:expr) => {
            const _: () = assert!($T::$f.bit_offset() == $bit);
            const _: () = assert!($T::$f.width() == $width);
        };
    }
    macro_rules! n {
        ($T:ident, $f:ident, $offset:expr, $size:expr) => {
            const _: () = assert!($T::$f.offset() == $offset && $size == 4);
        };
    }
    macro_rules! z {
        ($T:ident, $size:expr, $align:expr) => {
            const _: () = assert!($size <= core::mem::size_of::<$T>());
            const _: () = assert!(core::mem::align_of::<$T>() == $align);
        };
    }
    pub(super) use {b, f, m, n, s, z};
}
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
use proven::{b, f, m, n, s, z};

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
)))]
mod unproven {
    macro_rules! skip {
        ($($t:tt)*) => {};
    }
    pub(super) use {skip as b, skip as f, skip as m, skip as n, skip as s, skip as z};
}
#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
)))]
use unproven::{b, f, m, n, s, z};

// Windows has its own dump. Linux, and every target with no dump of its own
// (constants only), reads the Linux one.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
include!("layout/windows_x86_64.in");
#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
include!("layout/linux_x86_64.in");

/// The same structs, as API 12.2 lays them out (see `newer.rs`).
mod v12_2 {
    use super::*;
    super::super::newer::names!(StructVersions::V12_2);
    // Unused where there is no layout proof.
    #[allow(unused_imports)]
    use {
        NV_ENC_INITIALIZE_PARAMS_R7 as NV_ENC_INITIALIZE_PARAMS,
        NV_ENC_RECONFIGURE_PARAMS_R2 as NV_ENC_RECONFIGURE_PARAMS,
    };
    include!("layout/v12_2.in");
    // Not in the dump, read from the header: revision 2.
    v!(NV_ENC_EVENT_PARAMS_VER, 0x7202000c);
}

/// The same structs, as API 13.0 lays them out.
mod v13_0 {
    use super::*;
    super::super::newer::names!(StructVersions::V13_0);
    // Unused where there is no layout proof.
    #[allow(unused_imports)]
    use {
        NV_ENC_INITIALIZE_PARAMS_R7 as NV_ENC_INITIALIZE_PARAMS,
        NV_ENC_RECONFIGURE_PARAMS_R2 as NV_ENC_RECONFIGURE_PARAMS,
    };
    include!("layout/v13_0.in");
    // Not in the dump, read from the header: revision 2.
    v!(NV_ENC_EVENT_PARAMS_VER, 0x7002000d);
}
