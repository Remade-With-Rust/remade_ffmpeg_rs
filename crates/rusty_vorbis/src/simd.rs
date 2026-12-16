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
