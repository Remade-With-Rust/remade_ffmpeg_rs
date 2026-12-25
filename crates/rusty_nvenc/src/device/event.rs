//! A Windows event object, which the driver signals when a picture is done.
//!
//! The driver signals events on Windows only. Elsewhere [`Event::new`] fails
//! and no value of the type exists, so the code that uses one is the same
//! everywhere.

#[cfg(not(target_os = "windows"))]
pub(crate) use none::Event;
#[cfg(target_os = "windows")]
pub(crate) use windows::Event;

#[cfg(target_os = "windows")]
mod windows {
    use crate::Error;
    use core::ffi::c_void;
    use core::ptr::{null, NonNull};
    use std::time::{Duration, Instant};

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(
            attributes: *const c_void,
            manual_reset: i32,
            initial_state: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, milliseconds: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    /// An auto-reset event: a wait that succeeds takes the signal. Closed on
    /// drop.
    pub(crate) struct Event(NonNull<c_void>);

    // SAFETY: an event handle belongs to the process, not to a thread: any
    // thread may wait on it or close it, and only the owner closes it.
    unsafe impl Send for Event {}

    impl Event {
        pub(crate) fn new() -> Result<Self, Error> {
            // SAFETY: no attributes and no name; the other arguments are by
            // value.
            let handle = unsafe { CreateEventW(null(), 0, 0, null()) };
            NonNull::new(handle).map(Self).ok_or(Error::Unsupported {
                reason: "Windows could not create an event",
            })
        }

        pub(crate) fn as_ptr(&self) -> *mut c_void {
            self.0.as_ptr()
        }

        /// Gives the event up without closing it, for when the driver may
        /// still signal it: a closed handle's number can come back as another
        /// object's, which the driver would then signal.
        pub(crate) fn leak(self) {
            #[cfg(feature = "fault-injection")]
            crate::config::LEAKED_EVENTS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            core::mem::forget(self);
        }

        /// Waits until the event is signalled, for at most `limit`, and takes
        /// the signal. Whether it came.
        pub(crate) fn wait(&self, limit: Duration) -> bool {
            let end = Instant::now().checked_add(limit);
            loop {
                let left = end.map_or(Duration::MAX, |e| {
                    e.saturating_duration_since(Instant::now())
                });
                // Rounded up, so that a short wait is not a busy loop, and
                // below INFINITE (0xffff_ffff).
                let ms = left.as_nanos().div_ceil(1_000_000).min(0x7fff_ffff) as u32;
                // SAFETY: a live event handle of this process.
                if unsafe { WaitForSingleObject(self.0.as_ptr(), ms) } == 0 {
                    return true;
                }
                if left.is_zero() || end.is_some_and(|e| e <= Instant::now()) {
                    return false;
                }
            }
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: the handle came from `CreateEventW` and is closed only
            // here.
            unsafe {
                CloseHandle(self.0.as_ptr());
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_wait_takes_the_signal_or_gives_up() {
            #[link(name = "kernel32")]
            extern "system" {
                fn SetEvent(handle: *mut c_void) -> i32;
            }
            let event = Event::new().unwrap();
            assert!(!event.wait(Duration::ZERO));
            // SAFETY: a live event handle.
            unsafe { SetEvent(event.as_ptr()) };
            assert!(event.wait(Duration::MAX), "signalled before the wait");
            assert!(!event.wait(Duration::ZERO), "the signal was taken");
            let start = Instant::now();
            assert!(!event.wait(Duration::from_millis(20)));
            assert!(start.elapsed() >= Duration::from_millis(20));
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod none {
    use crate::Error;
    use core::ffi::c_void;
    use std::time::Duration;

    /// Not on this system.
    pub(crate) enum Event {}

    impl Event {
        pub(crate) fn new() -> Result<Self, Error> {
            Err(Error::Unsupported {
                reason: "completion events are a Windows feature of the driver",
            })
        }

        pub(crate) fn as_ptr(&self) -> *mut c_void {
            match *self {}
        }

        pub(crate) fn leak(self) {
            match self {}
        }

        pub(crate) fn wait(&self, _limit: Duration) -> bool {
            match *self {}
        }
    }
}
