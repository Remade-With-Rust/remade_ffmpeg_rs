//! The layout proof: `const` assertions against the C compiler's own answers.
//!
//! `layout/linux_x86_64.in` and `layout/windows_x86_64.in` are the verbatim
//! output of `tools/nvdec/layout_dump.c`, a C program that includes the real
//! `cuviddec.h` and `nvcuvid.h` and prints one macro invocation per fact:
//!
//! | line | asserts |
//! |---|---|
//! | `s!(T, size, align)` | `size_of::<T>()`, `align_of::<T>()` |
//! | `f!(T, field, offset, size)` | `offset_of!(T, field)` and the field's size |
//! | `n!(T, size)` | the size of a member type that has no name in C |
//! | `m!(T, path, offset, size)` | a union member's offset |
//! | `b!(T, field, bit, width)` | a bitfield's bit position and width |
//! | `k!(NAME, value)` | an integer constant |
//! | `e!(NAME, value)` | an enum constant |
//!
//! Each dump is included only on the target it was produced for. On any other
//! target the layout lines expand to nothing (no proof exists there, and the
//! loader reports `Unsupported`), while the constants, which do not depend on
//! the target, are still checked.
//!
//! Everything here is evaluated at compile time; the module has no run-time
//! content.

use super::*;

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
// The layout macros come in two forms, chosen by target: real assertions where
// a dump exists for the target, and nothing elsewhere.

#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
mod proven {
    /// The size of what a function takes. Writing a member of a union is safe
    /// where reading one is not, so a function that writes it names its type.
    // Rust 1.85 does not see that the `const` assertions use it.
    #[allow(dead_code)]
    pub(super) const fn size_taken<M, T>(_: fn(M) -> T) -> usize {
        core::mem::size_of::<M>()
    }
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
    macro_rules! n {
        ($T:ident, $size:expr) => {
            const _: () = assert!(core::mem::size_of::<$T>() == $size);
        };
    }
    macro_rules! m {
        ($T:ident, $($f:ident).+, $offset:expr, $size:expr) => {
            const _: () = assert!(core::mem::offset_of!($T, $($f).+) == $offset);
            const _: () = assert!(
                size_taken(|member| {
                    let mut whole = <$T as Zeroed>::ZERO;
                    whole.$($f).+ = member;
                    whole
                }) == $size
            );
        };
    }
    macro_rules! b {
        ($T:ident, $f:ident, $bit:expr, $width:expr) => {
            const _: () = assert!($T::$f.bit_offset() == $bit);
            const _: () = assert!($T::$f.width() == $width);
        };
    }
    pub(super) use {b, f, m, n, s};
}
#[cfg(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
))]
use proven::{b, f, m, n, s, size_taken};

#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
)))]
mod unproven {
    macro_rules! skip {
        ($($t:tt)*) => {};
    }
    pub(super) use {skip as b, skip as f, skip as m, skip as n, skip as s};
}
#[cfg(not(any(
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "windows", target_arch = "x86_64")
)))]
use unproven::{b, f, m, n, s};

// Windows has its own dump. Linux, and every target with no dump of its own
// (constants only), reads the Linux one.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
include!("layout/windows_x86_64.in");
#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
include!("layout/linux_x86_64.in");
