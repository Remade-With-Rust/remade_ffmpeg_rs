//! Where this process stands in the queue for the GPU (Windows).
//!
//! A program that streams a game shares the GPU with it, and the game keeps
//! the GPU busy: a host's own GPU work (the copy or conversion in front of
//! the encoder) waits its turn. Windows has two settings for who goes first,
//! one per Direct3D device and one per process. Neither is ever touched
//! unless the caller asks here.

use core::ffi::c_void;
use std::sync::{Mutex, PoisonError};

use super::{check, export, slot, system_library, D3d11Device, Hresult};
use crate::Error;

type NtStatus = i32;

impl D3d11Device {
    /// The GPU thread priority of the device: 0 unless somebody changed it.
    ///
    /// # Errors
    ///
    /// [`Error::D3d11`] if DXGI does not say.
    pub fn gpu_thread_priority(&self) -> Result<i32, Error> {
        let dxgi = self.dxgi()?;
        let mut priority = 0;
        // SAFETY: a live `IDXGIDevice`; writes one `INT` to a live local.
        let code = unsafe {
            com!(
                dxgi,
                slot::DXGI_DEVICE_GET_GPU_THREAD_PRIORITY,
                fn(*mut i32) -> Hresult,
                &mut priority
            )
        };
        check("IDXGIDevice::GetGPUThreadPriority", code)?;
        Ok(priority)
    }

    /// Asks Windows to run this device's GPU work before (above 0) or after
    /// (below 0) that of other devices: `IDXGIDevice::SetGPUThreadPriority`,
    /// -7 to 7. Returns the priority it had, to put back later.
    ///
    /// The setting belongs to the device, not to an encoder. On a device
    /// wrapped with [`D3d11Device::from_raw`] it covers everything the
    /// application draws with it, so the encoder never changes it: only the
    /// device's owner can know whether that is right. A host whose device
    /// only captures and encodes can raise it; a game that encodes its own
    /// back buffer gains nothing by outranking itself.
    ///
    /// It says who goes first when both wait. It does not interrupt work the
    /// GPU has begun, does not make the encoder engine faster, and takes GPU
    /// time from the game. `examples/nvenc_contention.rs` measures whether it
    /// helps on a given machine.
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, D3d11Device, Encoder};
    /// # fn main() -> Result<(), rusty_nvenc::Error> {
    /// let device = D3d11Device::create()?; // for capture and encoding only
    /// device.set_gpu_thread_priority(7)?;
    /// let encoder = Encoder::with_d3d11(&Config::hevc(1920, 1080), &device)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] outside -7 to 7; [`Error::D3d11`] if Windows
    /// refuses. The priority is then what it was.
    pub fn set_gpu_thread_priority(&self, priority: i32) -> Result<i32, Error> {
        if !(-7..=7).contains(&priority) {
            return Err(Error::InvalidConfig {
                reason: "the GPU thread priority is -7 to 7",
            });
        }
        let before = self.gpu_thread_priority()?;
        let dxgi = self.dxgi()?;
        // SAFETY: a live `IDXGIDevice`; the priority is passed by value.
        let code = unsafe {
            com!(
                dxgi,
                slot::DXGI_DEVICE_SET_GPU_THREAD_PRIORITY,
                fn(i32) -> Hresult,
                priority
            )
        };
        check("IDXGIDevice::SetGPUThreadPriority", code)?;
        Ok(before)
    }

    /// Whether hardware-accelerated GPU scheduling is on for this device's
    /// GPU (Windows Settings, Display, Graphics). The GPU then does part of
    /// the scheduling Windows does otherwise, so the two priority settings can
    /// have another effect: a measurement should say which it was made with.
    ///
    /// # Errors
    ///
    /// [`Error::D3d11`] or [`Error::GpuPriority`] if Windows does not say;
    /// [`Error::MissingSymbol`] or [`Error::Unsupported`] if this Windows
    /// does not have the functions to ask with.
    pub fn hardware_scheduling(&self) -> Result<bool, Error> {
        /// `D3DKMT_OPENADAPTERFROMLUID`.
        #[repr(C)]
        struct Open {
            luid: [u32; 2],
            adapter: u32,
        }
        /// `D3DKMT_QUERYADAPTERINFO`.
        #[repr(C)]
        struct Query {
            adapter: u32,
            kind: u32,
            data: *mut c_void,
            size: u32,
        }
        /// `KMTQAITYPE_WDDM_2_7_CAPS`; its data is one word of bits.
        const WDDM_2_7_CAPS: u32 = 70;
        const HW_SCH_ENABLED: u32 = 0x2;
        /// Windows before 2004 does not know the question, nor the feature.
        const STATUS_INVALID_PARAMETER: u32 = 0xC000_000D;

        let gdi = system_library(c"gdi32.dll")?;
        let find = |symbol, name| export(&gdi, symbol, name, "gdi32.dll");
        let open = find(c"D3DKMTOpenAdapterFromLuid", "D3DKMTOpenAdapterFromLuid")?;
        let query = find(c"D3DKMTQueryAdapterInfo", "D3DKMTQueryAdapterInfo")?;
        let close = find(c"D3DKMTCloseAdapter", "D3DKMTCloseAdapter")?;
        // SAFETY: gdi32 exports functions of these names that take one
        // pointer to their own struct each and return an `NTSTATUS`
        // (`d3dkmthk.h`); it stays loaded (`system_library`).
        let (open, query, close) = unsafe {
            (
                core::mem::transmute::<*mut c_void, unsafe extern "system" fn(*mut Open) -> NtStatus>(
                    open.as_ptr(),
                ),
                core::mem::transmute::<
                    *mut c_void,
                    unsafe extern "system" fn(*const Query) -> NtStatus,
                >(query.as_ptr()),
                core::mem::transmute::<
                    *mut c_void,
                    unsafe extern "system" fn(*const u32) -> NtStatus,
                >(close.as_ptr()),
            )
        };
        let mut opened = Open {
            luid: self.adapter()?.luid,
            adapter: 0,
        };
        // SAFETY: a live struct of the right layout, whose last field the
        // call fills in.
        nt("D3DKMTOpenAdapterFromLuid", unsafe { open(&mut opened) })?;
        let mut bits = 0u32;
        let asked = Query {
            adapter: opened.adapter,
            kind: WDDM_2_7_CAPS,
            data: (&raw mut bits).cast(),
            size: 4,
        };
        // SAFETY: an adapter handle just opened; the answer is written to
        // the four live bytes named, which is the size of this question's.
        let answered = unsafe { query(&asked) };
        // SAFETY: closes the handle opened above, once.
        unsafe { close(&opened.adapter) };
        if answered as u32 == STATUS_INVALID_PARAMETER {
            return Ok(false);
        }
        nt("D3DKMTQueryAdapterInfo", answered)?;
        Ok(bits & HW_SCH_ENABLED != 0)
    }
}

/// A process's GPU scheduling priority class
/// (`D3DKMT_SCHEDULINGPRIORITYCLASS`), lowest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[non_exhaustive]
pub enum GpuPriorityClass {
    /// Only when nothing else wants the GPU.
    Idle,
    /// After normal processes.
    BelowNormal,
    /// Every process's class unless it asks for another.
    Normal,
    /// Before normal processes.
    AboveNormal,
    /// Before all but the desktop's own work.
    High,
    /// Before the desktop itself. Only ever reported:
    /// [`GpuProcessPriority::raise`] refuses it, because a process that keeps
    /// the GPU busy at this class freezes the whole screen.
    Realtime,
}

impl GpuPriorityClass {
    /// In the header's order: the index is the value.
    const ALL: [Self; 6] = [
        Self::Idle,
        Self::BelowNormal,
        Self::Normal,
        Self::AboveNormal,
        Self::High,
        Self::Realtime,
    ];
}

/// Keeps this process's GPU scheduling class raised while it lives, and puts
/// the old class back when dropped.
///
/// The class covers all GPU work of the process on every GPU: its Direct3D
/// devices, and on Windows its CUDA contexts too, which have no priority of
/// their own for uploads. It is therefore an application's decision: nothing
/// else in this crate makes one of these, and a library built on it should
/// leave the choice to its user as well.
///
/// What it takes: Windows 10 or later. Measured on Windows 11 (build 26300),
/// a normal, non-elevated process is given [`GpuPriorityClass::High`]. A
/// Windows that wants the "increase scheduling priority" right answers with
/// [`Error::GpuPriority`]; run elevated or go on without. Whether it helps is
/// a question for `examples/nvenc_contention.rs` on the machine itself.
///
/// Several may live at once: the class is the highest any of them asks for,
/// and the first class comes back when the last one goes. A class that was
/// already as high is left alone, and so is one that somebody else has
/// changed in the meantime: that class is the one to go back to if another
/// guard is made after the change.
///
/// ```no_run
/// # use rusty_nvenc::{GpuPriorityClass, GpuProcessPriority};
/// let raised = GpuProcessPriority::raise(GpuPriorityClass::High)
///     .map_err(|e| eprintln!("streaming at normal GPU priority: {e}"))
///     .ok();
/// // ... stream ...
/// drop(raised); // back to what it was
/// ```
#[derive(Debug)]
#[must_use = "dropping it puts the old class back"]
pub struct GpuProcessPriority {
    class: GpuPriorityClass,
}

/// The guards alive in this process.
struct Held {
    above_normal: usize,
    high: usize,
    /// The class before the first guard, or what somebody else has made it
    /// since.
    original: GpuPriorityClass,
    /// The class the guards last set, if they changed it.
    set: Option<GpuPriorityClass>,
}

static HELD: Mutex<Held> = Mutex::new(Held {
    above_normal: 0,
    high: 0,
    original: GpuPriorityClass::Normal,
    set: None,
});

impl Held {
    fn count(&mut self, class: GpuPriorityClass) -> &mut usize {
        match class {
            GpuPriorityClass::High => &mut self.high,
            _ => &mut self.above_normal,
        }
    }

    /// The class the guards alive ask for.
    fn wanted(&self) -> GpuPriorityClass {
        let asked = if self.high > 0 {
            GpuPriorityClass::High
        } else if self.above_normal > 0 {
            GpuPriorityClass::AboveNormal
        } else {
            self.original
        };
        asked.max(self.original)
    }
}

impl GpuProcessPriority {
    /// Raises the class of this process to `class`, which is
    /// [`GpuPriorityClass::AboveNormal`] or [`GpuPriorityClass::High`]. A
    /// class that is higher already stays.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidConfig`]: another class was asked for.
    /// - [`Error::GpuPriority`]: Windows refused; nothing has changed.
    /// - [`Error::MissingSymbol`] or [`Error::Unsupported`]: this Windows
    ///   does not have the setting.
    pub fn raise(class: GpuPriorityClass) -> Result<Self, Error> {
        if !matches!(
            class,
            GpuPriorityClass::AboveNormal | GpuPriorityClass::High
        ) {
            return Err(Error::InvalidConfig {
                reason: "the GPU priority class can be raised to AboveNormal or High only",
            });
        }
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        let now = class_of(current_process())?;
        // The first guard, or somebody else has changed the class since the
        // last one: what it is now is what to go back to.
        if held.above_normal + held.high == 0 || now != held.set.unwrap_or(held.original) {
            held.original = now;
            held.set = None;
        }
        // Not below what the guards already alive were promised.
        let wanted = class.max(held.wanted());
        if now < wanted {
            set_class_of(current_process(), wanted)?;
            held.set = Some(wanted);
        }
        *held.count(class) += 1;
        Ok(Self { class })
    }

    /// The class this process has now.
    ///
    /// # Errors
    ///
    /// [`Error::GpuPriority`], [`Error::MissingSymbol`] or
    /// [`Error::Unsupported`] if Windows does not say.
    pub fn current() -> Result<GpuPriorityClass, Error> {
        class_of(current_process())
    }
}

impl Drop for GpuProcessPriority {
    fn drop(&mut self) {
        let mut held = HELD.lock().unwrap_or_else(PoisonError::into_inner);
        *held.count(self.class) -= 1;
        let wanted = held.wanted();
        // Only what the guards set themselves is theirs to undo. Lowering a
        // class needs no right, and `drop` could not report a failure.
        if held.set.is_some_and(|set| set > wanted)
            && Self::current().ok() == held.set
            && set_class_of(current_process(), wanted).is_ok()
        {
            held.set = Some(wanted);
        }
    }
}

/// The pseudo-handle `GetCurrentProcess` returns: always -1, never closed.
fn current_process() -> *mut c_void {
    core::ptr::without_provenance_mut(usize::MAX)
}

fn class_of(process: *mut c_void) -> Result<GpuPriorityClass, Error> {
    const NAME: &str = "D3DKMTGetProcessSchedulingPriorityClass";
    let gdi = system_library(c"gdi32.dll")?;
    let get = export(
        &gdi,
        c"D3DKMTGetProcessSchedulingPriorityClass",
        NAME,
        "gdi32.dll",
    )?;
    // SAFETY: gdi32 exports a function of this name with this signature
    // (`d3dkmthk.h`) and stays loaded (`system_library`).
    let get = unsafe {
        core::mem::transmute::<
            *mut c_void,
            unsafe extern "system" fn(*mut c_void, *mut u32) -> NtStatus,
        >(get.as_ptr())
    };
    let mut class = 0u32;
    // SAFETY: Windows checks the handle; writes one enum value, 4 bytes, to a
    // live local.
    nt(NAME, unsafe { get(process, &mut class) })?;
    // A class Windows adds later would come after the last known one.
    let known = GpuPriorityClass::ALL.get(class as usize);
    Ok(known.copied().unwrap_or(GpuPriorityClass::Realtime))
}

fn set_class_of(process: *mut c_void, class: GpuPriorityClass) -> Result<(), Error> {
    const NAME: &str = "D3DKMTSetProcessSchedulingPriorityClass";
    let gdi = system_library(c"gdi32.dll")?;
    let set = export(
        &gdi,
        c"D3DKMTSetProcessSchedulingPriorityClass",
        NAME,
        "gdi32.dll",
    )?;
    // SAFETY: as in `class_of`.
    let set = unsafe {
        core::mem::transmute::<*mut c_void, unsafe extern "system" fn(*mut c_void, u32) -> NtStatus>(
            set.as_ptr(),
        )
    };
    // SAFETY: Windows checks the handle; both arguments are by value.
    nt(NAME, unsafe { set(process, class as u32) })
}

fn nt(call: &'static str, status: NtStatus) -> Result<(), Error> {
    if status < 0 {
        Err(Error::GpuPriority { call, status })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GpuPriorityClass::{AboveNormal, High, Normal, Realtime};

    /// One test, because the class belongs to the whole process.
    #[test]
    fn the_class_is_raised_shared_and_put_back() {
        let class = || GpuProcessPriority::current().expect("class");
        let first = class();
        if first != Normal {
            println!("skipped: this process starts at {first:?}");
            return;
        }
        for refused in [GpuPriorityClass::Idle, Normal, Realtime] {
            let r = GpuProcessPriority::raise(refused);
            assert!(matches!(r, Err(Error::InvalidConfig { .. })), "{refused:?}");
        }
        assert_eq!(class(), Normal);

        let high = match GpuProcessPriority::raise(High) {
            Ok(guard) => guard,
            Err(Error::GpuPriority { status, .. }) => {
                println!("refused on this machine: {status:#010x}");
                assert_eq!(class(), Normal, "a refusal changes nothing");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        assert_eq!(class(), High);
        // Guards end in any order.
        let above = GpuProcessPriority::raise(AboveNormal).expect("second");
        assert_eq!(class(), High, "the highest wins");
        drop(high);
        assert_eq!(class(), AboveNormal);
        drop(above);
        assert_eq!(class(), Normal);

        // Somebody else's change is not undone.
        let guard = GpuProcessPriority::raise(High).expect("raise");
        set_class_of(current_process(), GpuPriorityClass::BelowNormal).expect("lower");
        drop(guard);
        assert_eq!(class(), GpuPriorityClass::BelowNormal);
        // A guard over a class of the caller's own goes back to that.
        let guard = GpuProcessPriority::raise(AboveNormal).expect("raise");
        assert_eq!(class(), AboveNormal);
        drop(guard);
        assert_eq!(class(), GpuPriorityClass::BelowNormal);
        set_class_of(current_process(), Normal).expect("normal");
        // Somebody else's change between two guards: the second guard must
        // not lower what the first was promised, and the changed class is
        // what comes back, whichever guard goes first.
        for first_goes_first in [true, false] {
            let high = GpuProcessPriority::raise(High).expect("first");
            set_class_of(current_process(), GpuPriorityClass::BelowNormal).expect("change");
            let above = GpuProcessPriority::raise(AboveNormal).expect("second");
            assert_eq!(class(), High, "the first guard still counts");
            if first_goes_first {
                drop(high);
                assert_eq!(class(), AboveNormal);
                drop(above);
            } else {
                drop(above);
                assert_eq!(class(), High);
                drop(high);
            }
            assert_eq!(class(), GpuPriorityClass::BelowNormal);
            set_class_of(current_process(), Normal).expect("normal");
        }
        // The same with a change upwards: it stays.
        let above = GpuProcessPriority::raise(AboveNormal).expect("first");
        set_class_of(current_process(), High).expect("change");
        let second = GpuProcessPriority::raise(AboveNormal).expect("second");
        drop(above);
        drop(second);
        assert_eq!(class(), High);
        set_class_of(current_process(), Normal).expect("normal");
        // A class that is high enough already is not touched.
        set_class_of(current_process(), High).expect("high");
        drop(GpuProcessPriority::raise(AboveNormal).expect("raise"));
        assert_eq!(class(), High);
        set_class_of(current_process(), Normal).expect("normal");
    }

    /// What Windows says is passed on as it is, with the call that said it.
    #[test]
    fn a_refusal_is_a_typed_error() {
        // No process: STATUS_INVALID_HANDLE or STATUS_INVALID_PARAMETER.
        let none = core::ptr::null_mut();
        for result in [set_class_of(none, Normal), class_of(none).map(|_| ())] {
            match result {
                Err(e @ Error::GpuPriority { status, .. }) => {
                    assert_eq!(status as u32 >> 28, 0xC, "{status:#x}");
                    assert!(e.to_string().contains("NTSTATUS 0xc"), "{e}");
                    assert!(!e.is_session_lost());
                }
                other => panic!("{other:?}"),
            }
        }
    }

    /// On any GPU but NVIDIA's, or Windows' software renderer.
    #[test]
    fn the_device_priority_is_checked_set_and_reported() {
        let Ok(device) = D3d11Device::create_on(|v| v != super::super::VENDOR_NVIDIA) else {
            println!("skipped: no Direct3D 11 here");
            return;
        };
        assert_eq!(device.gpu_thread_priority(), Ok(0));
        for wrong in [-8, 8, i32::MIN, i32::MAX, 0x4000_001E] {
            let r = device.set_gpu_thread_priority(wrong);
            assert!(matches!(r, Err(Error::InvalidConfig { .. })), "{wrong}");
        }
        assert_eq!(device.set_gpu_thread_priority(5), Ok(0));
        assert_eq!(device.gpu_thread_priority(), Ok(5));
        // Another device of the process has its own.
        let other = D3d11Device::create_on(|v| v != super::super::VENDOR_NVIDIA).expect("second");
        assert_eq!(other.gpu_thread_priority(), Ok(0));
        assert_eq!(device.set_gpu_thread_priority(0), Ok(5));
        println!("hardware scheduling: {:?}", device.hardware_scheduling());
        device.hardware_scheduling().expect("an answer");
    }
}
