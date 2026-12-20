//! Keeps an NVIDIA GPU at full clocks while your program runs.
//!
//! At a light, steady load (a video encoder at 30 or 60 frames a second, say)
//! the NVIDIA driver drops the GPU to its low-power states within seconds.
//! Measured on an RTX 4060 Laptop (driver 616.64), 2560x1600 H.264 at 30 fps:
//! 2.8 ms per frame at full clocks, 11.8 ms once they had dropped, which is
//! about 10 ms more from capture to display in a remote desktop.
//!
//! [`prefer_max_performance`] sets the driver's per-application power mode
//! ("Power management mode: prefer maximum performance" in the NVIDIA control
//! panel) for the running executable, which keeps the clocks up: 2.8 ms again,
//! for about 15 W more (19.7 W against 4.9 W in that test).
//!
//! - **It persists.** The setting is stored in the driver's profiles for this
//!   executable's file name (so for every program of that name), as the
//!   control panel would store it, and stays after the
//!   program exits. [`remove`] takes it out again; call it from an uninstaller.
//! - **It takes effect at launch.** Call it before the first encoder or
//!   decoder session; a session already running may not see it.
//! - **Only on mains power.** On battery it does nothing (and removes nothing).
//! - **The user's own choice wins.** If the user has set a power mode for this
//!   program in the NVIDIA control panel, it is left alone.
//! - **Never fatal.** Everything is a `Result` meant for a log line. No NVIDIA
//!   driver, Linux, macOS: [`Outcome::Unsupported`].
//! - **Support switch:** `RUSTY_NVPOWER=off` in the environment makes it do
//!   nothing ([`Outcome::OptedOut`]).
//!
//! ```no_run
//! match rusty_nvpower::prefer_max_performance() {
//!     Ok(outcome) => println!("GPU power mode: {outcome:?}"),
//!     Err(e) => println!("GPU power mode not set: {e}"),
//! }
//! ```
//!
//! No administrator rights are needed: an ordinary user may write their own
//! application profiles.

#![deny(unsafe_code)]

use std::fmt;
use std::path::{Path, PathBuf};

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod drs;

/// What [`prefer_max_performance`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Outcome {
    /// The setting was written: the next launch runs at full clocks.
    Applied,
    /// It was already "prefer maximum performance", set by the user (or another
    /// program): left alone, and [`remove`] leaves it too.
    AlreadySet,
    /// This crate set it in an earlier run that did not remove it (a crash, a
    /// power cut). It is this crate's, so [`remove`] takes it out.
    Resumed,
    /// The machine runs on battery: nothing was written.
    OnBattery,
    /// `RUSTY_NVPOWER=off`: nothing was done.
    OptedOut,
    /// The user chose another power mode for this program: left alone.
    UserChoice,
    /// No NVIDIA driver here, or not Windows x86-64.
    Unsupported,
}

/// Why the setting could not be read or written.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Error {
    /// An NVAPI call failed with this status (`NvAPI_Status`).
    Nvapi {
        /// The function.
        call: &'static str,
        /// Its status: -1 is a generic error, -137 a refused write.
        status: i32,
    },
    /// The path of the running program is not known.
    NoExecutable,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvapi { call, status } => write!(f, "{call} failed: NvAPI status {status}"),
            Self::NoExecutable => f.write_str("the path of the running program is not known"),
        }
    }
}

impl std::error::Error for Error {}

/// The NVIDIA power modes (`PREFERRED_PSTATE`, `NvApiDriverSettings.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum PowerMode {
    /// "Adaptive".
    Adaptive,
    /// "Prefer maximum performance": what this crate sets.
    PreferMaximum,
    /// "Driver controlled".
    DriverControlled,
    /// "Prefer consistent performance". Did not help in the test above.
    PreferConsistent,
    /// "Prefer minimum power".
    PreferMinimum,
    /// "Optimal power", the driver's default.
    OptimalPower,
    /// A value this crate does not name.
    Other(u32),
}

impl PowerMode {
    #[cfg_attr(
        not(all(target_os = "windows", target_arch = "x86_64")),
        allow(dead_code)
    )]
    fn from_raw(value: u32) -> Self {
        match value {
            0 => Self::Adaptive,
            1 => Self::PreferMaximum,
            2 => Self::DriverControlled,
            3 => Self::PreferConsistent,
            4 => Self::PreferMinimum,
            5 => Self::OptimalPower,
            v => Self::Other(v),
        }
    }
}

/// Sets "prefer maximum performance" for the running program, on mains power,
/// unless the user chose otherwise or set `RUSTY_NVPOWER=off`. Safe to call on
/// every start: it writes only when something changes.
///
/// # Errors
///
/// [`Error`] if the driver's settings could not be read or written. Log it
/// and carry on: the program works, at the driver's default clocks.
pub fn prefer_max_performance() -> Result<Outcome, Error> {
    if std::env::var("RUSTY_NVPOWER").is_ok_and(|v| v.eq_ignore_ascii_case("off")) {
        return Ok(Outcome::OptedOut);
    }
    if !supported() {
        return Ok(Outcome::Unsupported);
    }
    if on_battery() {
        return Ok(Outcome::OnBattery);
    }
    apply_for(&current_exe()?)
}

/// [`prefer_max_performance`] for another executable, without the battery and
/// environment checks: for an installer setting up the program it installs.
///
/// # Errors
///
/// As [`prefer_max_performance`].
pub fn apply_for(executable: &Path) -> Result<Outcome, Error> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        drs::apply(executable)
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = executable;
        Ok(Outcome::Unsupported)
    }
}

/// The power mode set for the running program, if any.
///
/// # Errors
///
/// As [`prefer_max_performance`].
pub fn status() -> Result<Option<PowerMode>, Error> {
    status_for(&current_exe()?)
}

/// [`status`] for another executable.
///
/// # Errors
///
/// As [`prefer_max_performance`].
pub fn status_for(executable: &Path) -> Result<Option<PowerMode>, Error> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        Ok(drs::status(executable)?.map(PowerMode::from_raw))
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = executable;
        Ok(None)
    }
}

/// Removes "prefer maximum performance" for the running program. Returns
/// whether there was anything.
///
/// Only what this crate wrote goes: its own profile, or the setting it added
/// to a profile that already named the program (it leaves a marker profile in
/// the driver when it does that, so this holds after a crash too). A power mode
/// the user chose stays, whatever it is. Safe to call at any time.
///
/// # Errors
///
/// As [`prefer_max_performance`].
pub fn remove() -> Result<bool, Error> {
    remove_for(&current_exe()?)
}

/// [`remove`] for another executable: for an uninstaller.
///
/// # Errors
///
/// As [`prefer_max_performance`].
pub fn remove_for(executable: &Path) -> Result<bool, Error> {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        drs::remove(executable)
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = executable;
        Ok(false)
    }
}

fn current_exe() -> Result<PathBuf, Error> {
    std::env::current_exe().map_err(|_| Error::NoExecutable)
}

fn supported() -> bool {
    cfg!(all(target_os = "windows", target_arch = "x86_64"))
}

/// Whether the machine runs on its battery. Unknown counts as mains: a desktop
/// without a battery says "unknown" on some systems.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn on_battery() -> bool {
    drs::on_battery()
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
fn on_battery() -> bool {
    false
}
