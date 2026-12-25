//! What identifies and counts the pictures an encoder takes from GPU memory.

/// Which memory of the caller's a registration is for: a texture and its
/// slice. Two registrations with the same first number are of one object.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SourceKey(pub(crate) u64, pub(crate) u64);

/// How frames have reached an encoder so far, from
/// [`Encoder::input_stats`](crate::Encoder::input_stats).
///
/// For programs that feed the encoder from GPU memory, to check that they do:
/// `host_bytes` stays where it is, and `registrations` stops growing once
/// every texture of the rotation has been seen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct InputStats {
    /// Registrations of the caller's (or the encoder's own) textures and CUDA
    /// pictures with the driver. A texture that is registered again and again
    /// has been pushed out between its frames: see
    /// [`Encoder::set_registration_limit`](crate::Encoder::set_registration_limit).
    pub registrations: u64,
    /// Bytes of frames copied from CPU memory to the GPU.
    pub host_bytes: u64,
    /// Bytes of frames copied from CUDA device memory into the encoder's own.
    pub device_bytes: u64,
}

/// The index of the surface to let go of so that at most `limit` objects stay
/// registered: one of the object whose last use is the longest ago. `None`
/// when there are few enough. `keys` is in order of use, latest last.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub(crate) fn evict(keys: &[SourceKey], limit: usize) -> Option<usize> {
    if keys.len() <= limit {
        return None;
    }
    let mut seen: Vec<u64> = Vec::with_capacity(limit + 1);
    for key in keys.iter().rev() {
        if seen.contains(&key.0) {
            continue;
        }
        if seen.len() == limit {
            return keys.iter().position(|k| k.0 == key.0);
        }
        seen.push(key.0);
    }
    None
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod tests {
    use super::*;

    #[test]
    fn slices_of_one_array_count_as_one_object() {
        let k = SourceKey;
        // Separate textures: the oldest goes, as soon as there is one too many.
        assert_eq!(evict(&[k(1, 0), k(2, 0)], 2), None);
        assert_eq!(evict(&[k(1, 0), k(2, 0), k(3, 0)], 2), Some(0));
        // 24 slices of one array are one texture.
        let array: Vec<_> = (0..24).map(|s| k(9, s)).collect();
        assert_eq!(evict(&array, 1), None);
        // The array was used last, so the texture between its slices goes.
        assert_eq!(evict(&[k(9, 0), k(1, 0), k(9, 1)], 1), Some(1));
        // The other way round every slice goes, one call each.
        assert_eq!(evict(&[k(9, 0), k(9, 1), k(1, 0)], 1), Some(0));
        assert_eq!(evict(&[k(9, 1), k(1, 0)], 1), Some(0));
        assert_eq!(evict(&[k(1, 0)], 1), None);
    }
}
