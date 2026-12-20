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
//! - **Set it before the program creates its first GPU device.** The driver
//!   reads the power mode when a Direct3D 11 device (or a CUDA context) is
//!   created: measured, a profile written after the device existed was not
//!   held, even for an encoder opened later on that device. So call it at
//!   startup, before any Direct3D device, capture devices included. Removing
//!   it takes effect within seconds. Per session works too, if every device
//!   on the NVIDIA GPU is closed before applying and new ones made after: a
//!   new device while an old one stayed open did not pick it up.
//! - **Only on mains power.** On battery it does nothing (and removes nothing).
//! - **The user's own choice wins.** If the user has set a power mode for this
//!   program in the NVIDIA control panel, it is left alone.
//! - **Never fatal.** Everything is a `Result` meant for a log line. No NVIDIA
//!   driver, Linux, macOS: [`Outcome::Unsupported`].
//! - **Support switch:** `RUSTY_NVPOWER=off` in the environment makes it do
//!   nothing ([`Outcome::OptedOut`]).
//!
//! ```no_run
//! fn main() {
//!     // First thing: a copy of this program started by the crate does its
//!     // work here and exits.
//!     rusty_nvpower::run_helper_if_asked();
//!
//!     match rusty_nvpower::prefer_max_performance() {
//!         Ok(outcome) => println!("GPU power mode: {outcome:?}"),
//!         Err(e) => println!("GPU power mode not set: {e}"),
//!     }
//!     // ... open the encoder ...
//! }
//! ```
//!
//! **Why a second process.** Loading NVAPI into a process makes the NVIDIA
//! driver route that process to the NVIDIA GPU. On a laptop with two GPUs
//! that changes which adapter the program gets by default, and a desktop
//! capture of a screen wired to the other GPU then fails
//! (`DXGI_ERROR_UNSUPPORTED`). Measured: a process that only read the setting
//! got the NVIDIA GPU as its default adapter; the same program without NVAPI
//! got the Intel one, with or without the profile in place. So
//! [`prefer_max_performance`], [`status`] and [`remove`] start a copy of the
//! running executable for the NVAPI work, which never touches the program's
//! own process. That copy stops in [`run_helper_if_asked`], before anything
//! else in `main` runs. A program that never called it gets
//! [`Error::NoHelper`], and no copy of it is started.
//!
//! [`apply_for`], [`status_for`] and [`remove_for`] do the work in the calling
//! process: for installers and tools, not for the program being configured.
//!
//! No administrator rights are needed: an ordinary user may write their own
//! application profiles.

#![deny(unsafe_code)]
// The example shows `main` on purpose: `run_helper_if_asked` must come first in it.
#![allow(clippy::needless_doctest_main)]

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
    /// [`run_helper_if_asked`] was not called at the start of `main`, so no
    /// copy of this program can be trusted to do the work.
    NoHelper,
    /// The helper process failed or did not finish in time.
    Helper(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvapi { call, status } => write!(f, "{call} failed: NvAPI status {status}"),
            Self::NoExecutable => f.write_str("the path of the running program is not known"),
            Self::NoHelper => f.write_str(
                "rusty_nvpower::run_helper_if_asked() is not called at the start of main",
            ),
            Self::Helper(why) => write!(f, "the rusty_nvpower helper process failed: {why}"),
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
    fn to_raw(self) -> u32 {
        match self {
            Self::Adaptive => 0,
            Self::PreferMaximum => 1,
            Self::DriverControlled => 2,
            Self::PreferConsistent => 3,
            Self::PreferMinimum => 4,
            Self::OptimalPower => 5,
            Self::Other(v) => v,
        }
    }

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
    helper("apply")?.parse_outcome()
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
    helper("status")?.parse_status()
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
    helper("remove")?.parse_removed()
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

const HELPER_ENV: &str = "RUSTY_NVPOWER_HELPER";

static HELPER_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Call this first in `main`. In a copy of the program started by this crate
/// it does the NVAPI work, prints the result and exits the process; otherwise
/// it returns at once, and marks the program as one that may be started so.
pub fn run_helper_if_asked() {
    let Ok(job) = std::env::var(HELPER_ENV) else {
        HELPER_READY.store(true, std::sync::atomic::Ordering::Relaxed);
        return;
    };
    let line = match current_exe() {
        Err(e) => format!("err {e}"),
        Ok(exe) => match job.as_str() {
            "apply" => match apply_for(&exe) {
                Ok(o) => format!("ok {o:?}"),
                Err(e) => format!("err {e}"),
            },
            "status" => match status_for(&exe) {
                Ok(Some(m)) => format!("ok {}", m.to_raw()),
                Ok(None) => String::from("ok None"),
                Err(e) => format!("err {e}"),
            },
            "remove" => match remove_for(&exe) {
                Ok(b) => format!("ok {b}"),
                Err(e) => format!("err {e}"),
            },
            other => format!("err unknown job {other}"),
        },
    };
    println!("rusty_nvpower {line}");
    std::process::exit(0);
}

/// What a helper printed.
struct Answer(String);

impl Answer {
    fn value(&self) -> Result<&str, Error> {
        match self.0.split_once(' ') {
            Some(("ok", v)) => Ok(v),
            Some(("err", why)) => Err(Error::Helper(why.to_owned())),
            _ => Err(Error::Helper(format!("unexpected answer {:?}", self.0))),
        }
    }

    fn parse_outcome(&self) -> Result<Outcome, Error> {
        Ok(match self.value()? {
            "Applied" => Outcome::Applied,
            "AlreadySet" => Outcome::AlreadySet,
            "Resumed" => Outcome::Resumed,
            "UserChoice" => Outcome::UserChoice,
            "Unsupported" => Outcome::Unsupported,
            other => return Err(Error::Helper(format!("unexpected outcome {other}"))),
        })
    }

    fn parse_status(&self) -> Result<Option<PowerMode>, Error> {
        match self.value()? {
            "None" => Ok(None),
            v => v
                .parse()
                .map(|v| Some(PowerMode::from_raw(v)))
                .map_err(|_| Error::Helper(format!("unexpected status {v}"))),
        }
    }

    fn parse_removed(&self) -> Result<bool, Error> {
        Ok(self.value()? == "true")
    }
}

/// Runs `job` in a copy of this program and returns what it printed.
fn helper(job: &str) -> Result<Answer, Error> {
    if !supported() {
        let answer = match job {
            "apply" => "ok Unsupported",
            "status" => "ok None",
            _ => "ok false",
        };
        return Ok(Answer(answer.to_owned()));
    }
    if !HELPER_READY.load(std::sync::atomic::Ordering::Relaxed) {
        return Err(Error::NoHelper);
    }
    let mut child = std::process::Command::new(current_exe()?)
        .env(HELPER_ENV, job)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| Error::Helper(e.to_string()))?;
    let start = std::time::Instant::now();
    while child
        .try_wait()
        .map_err(|e| Error::Helper(e.to_string()))?
        .is_none()
    {
        if start.elapsed() > std::time::Duration::from_secs(20) {
            let _ = child.kill();
            return Err(Error::Helper(String::from("timed out")));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let mut out = String::new();
    if let Some(mut stdout) = child.stdout.take() {
        use std::io::Read;
        let _ = stdout.read_to_string(&mut out);
    }
    out.lines()
        .find_map(|l| l.strip_prefix("rusty_nvpower "))
        .map(|l| Answer(l.to_owned()))
        .ok_or_else(|| Error::Helper(String::from("no answer")))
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
