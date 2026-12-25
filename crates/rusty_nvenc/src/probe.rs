//! Stage timer for the per-frame driver calls.
//!
//! With the `stage-timing` feature every per-frame call into the driver is
//! timed and counted, per stage, in process-wide counters that a bench reads
//! with [`snapshot`]. Without the feature [`time`] is the call itself and
//! nothing else is compiled.
//!
//! A stage is one kind of driver call, so its count per frame is small
//! (one to six) and the timer's own cost (two clock reads, about 50 ns) is
//! far below any stage. What a stage's time means is "how long the calling
//! thread was inside that call": for `nvEncLockBitstream` that includes
//! waiting for the GPU to finish the picture.

/// One kind of per-frame work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // without the feature the variants are named, never read
pub enum Stage {
    /// `cuCtxPushCurrent`.
    ContextPush,
    /// `cuCtxPopCurrent`.
    ContextPop,
    /// Copying a frame's planes into the input surface.
    Upload,
    /// `nvEncMapInputResource`.
    Map,
    /// `nvEncEncodePicture`.
    Encode,
    /// `nvEncLockBitstream`, which waits for the picture.
    Lock,
    /// Copying the locked bitstream into the packet.
    PacketCopy,
    /// `nvEncUnlockBitstream`.
    Unlock,
    /// `nvEncUnmapInputResource`.
    Unmap,
    /// `cuStreamSynchronize`: waiting for a queued upload.
    UploadWait,
    /// A driver call made once while an encoder starts: capability and list
    /// queries, the preset's configuration, `nvEncInitializeEncoder`.
    Start,
}

#[cfg(feature = "stage-timing")]
mod on {
    use super::Stage;
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    const STAGES: [(Stage, &str); 11] = [
        (Stage::ContextPush, "context push"),
        (Stage::ContextPop, "context pop"),
        (Stage::Upload, "upload"),
        (Stage::Map, "map"),
        (Stage::Encode, "encode"),
        (Stage::Lock, "lock"),
        (Stage::PacketCopy, "packet copy"),
        (Stage::Unlock, "unlock"),
        (Stage::Unmap, "unmap"),
        (Stage::UploadWait, "upload wait"),
        (Stage::Start, "start"),
    ];

    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: AtomicU64 = AtomicU64::new(0);
    static NANOS: [AtomicU64; 11] = [ZERO; 11];
    static CALLS: [AtomicU64; 11] = [ZERO; 11];

    /// Runs `f`, adding its duration and one call to `stage`.
    #[inline]
    pub fn time<T>(stage: Stage, f: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let value = f();
        let nanos = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        NANOS[stage as usize].fetch_add(nanos, Relaxed);
        CALLS[stage as usize].fetch_add(1, Relaxed);
        value
    }

    /// Every stage's name, call count and total nanoseconds since the last
    /// [`reset`].
    #[must_use]
    pub fn snapshot() -> Vec<(&'static str, u64, u64)> {
        STAGES
            .iter()
            .map(|&(stage, name)| {
                let i = stage as usize;
                (name, CALLS[i].load(Relaxed), NANOS[i].load(Relaxed))
            })
            .collect()
    }

    /// Zeroes the counters.
    pub fn reset() {
        for i in 0..STAGES.len() {
            NANOS[i].store(0, Relaxed);
            CALLS[i].store(0, Relaxed);
        }
    }
}

#[cfg(feature = "stage-timing")]
pub use on::{reset, snapshot, time};

/// Runs `f`. (The `stage-timing` feature is off: nothing is measured.)
#[cfg(not(feature = "stage-timing"))]
#[inline(always)]
pub(crate) fn time<T>(_stage: Stage, f: impl FnOnce() -> T) -> T {
    f()
}
