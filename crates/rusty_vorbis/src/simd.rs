//! Runtime-dispatched AVX builds of portable loops.

/// Give `$name` the body `$body`, in a build for AVX where the CPU has it. The
/// operations are the same, so the results are too.
macro_rules! with_avx {
    ($(#[$doc:meta])* $vis:vis fn $name:ident = $body:ident($($arg:ident: $ty:ty),*)) => {
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            {
                #[target_feature(enable = "avx")]
                unsafe fn avx($($arg: $ty),*) {
                    $body($($arg),*);
                }
                if std::is_x86_feature_detected!("avx") {
                    // SAFETY: AVX was just detected.
                    unsafe { avx($($arg),*) };
                    return;
                }
            }
            $body($($arg),*);
        }
    };
}
pub(crate) use with_avx;

/// `s` as arrays of `N`, without the remainder.
#[inline(always)]
pub(crate) fn as_blocks<T: Copy, const N: usize>(s: &[T]) -> &[[T; N]] {
    // SAFETY: `[T; N]` has the layout of `N` consecutive `T`, and the blocks
    // cover at most `s.len()` of them.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), s.len() / N) }
}

/// Mutable [`as_blocks`].
#[inline(always)]
pub(crate) fn as_blocks_mut<T: Copy, const N: usize>(s: &mut [T]) -> &mut [[T; N]] {
    // SAFETY: as in `as_blocks`; the borrow is exclusive.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), s.len() / N) }
}
