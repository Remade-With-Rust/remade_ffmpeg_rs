//! NVAPI's driver settings ("DRS"), as far as one power-mode setting needs.
//!
//! Function IDs, constants and layouts are from NVIDIA's public headers
//! (`nvapi_interface.h`, `nvapi.h`, `nvapi_lite_common.h`,
//! `NvApiDriverSettings.h`; github.com/NVIDIA/nvapi, MIT licence). The layouts
//! are checked against those headers' sizes at compile time, below.

use core::ffi::{c_void, CStr};
use std::path::Path;

use crate::{Error, Outcome};

/// `PREFERRED_PSTATE_ID`, "Power management mode".
const PREFERRED_PSTATE: u32 = 0x1057_EB71;
/// `PREFERRED_PSTATE_PREFER_MAX`.
const PREFER_MAX: u32 = 1;
/// Profiles this crate made start with this, and name the one executable.
const OURS: &str = "rusty_nvpower: ";
/// An empty profile of this name records that this crate wrote the setting
/// into a profile it did not make (one that already named the executable).
/// The driver itself keeps the record, so it survives a crash.
const MARKER: &str = "rusty_nvpower wrote the power mode of: ";

const NVAPI_OK: i32 = 0;
const NVAPI_SETTING_NOT_FOUND: i32 = -160;
const NVAPI_EXECUTABLE_NOT_FOUND: i32 = -166;
const NVAPI_PROFILE_NOT_FOUND: i32 = -163;

/// `NVDRS_CURRENT_PROFILE_LOCATION`: the value is set in this very profile.
const CURRENT_PROFILE: u32 = 0;

type Wide = [u16; 2048];

/// `NVDRS_PROFILE_V1`.
#[repr(C)]
struct Profile {
    version: u32,
    name: Wide,
    gpu_support: u32,
    is_predefined: u32,
    applications: u32,
    settings: u32,
}

/// `NVDRS_APPLICATION_V1`.
#[repr(C)]
struct Application {
    version: u32,
    is_predefined: u32,
    name: Wide,
    friendly_name: Wide,
    launcher: Wide,
}

/// `NVDRS_SETTING_V1`, under the header's `#pragma pack(push, 4)`. The two
/// unions are 4,100 bytes each (the largest member is a binary value of a
/// length and 4,096 bytes); only their first `u32` is used here.
#[repr(C, packed(4))]
struct Setting {
    version: u32,
    name: Wide,
    id: u32,
    kind: u32,
    location: u32,
    is_current_predefined: u32,
    is_predefined_valid: u32,
    predefined: [u32; 1025],
    current: [u32; 1025],
}

const _: () = {
    assert!(size_of::<Profile>() == 4116);
    assert!(size_of::<Application>() == 12296);
    assert!(size_of::<Setting>() == 12320);
};

/// `MAKE_NVAPI_VERSION(type, 1)`.
const fn version_of<T>() -> u32 {
    size_of::<T>() as u32 | (1 << 16)
}

fn wide(text: &str) -> Wide {
    let mut out = [0u16; 2048];
    for (o, u) in out.iter_mut().zip(text.encode_utf16().take(2047)) {
        *o = u;
    }
    out
}

fn narrow(text: &Wide) -> String {
    let end = text.iter().position(|&u| u == 0).unwrap_or(text.len());
    String::from_utf16_lossy(&text[..end])
}

/// Zeroed: every field is an integer or an array of them.
fn zeroed<T>() -> Box<T> {
    // SAFETY: only used for the three structs above, all plain integers, for
    // which all-zero bytes are a value; `Box::new_zeroed` would need 1.92.
    unsafe { Box::new(core::mem::zeroed()) }
}

mod sys {
    use core::ffi::{c_char, c_void};
    #[repr(C)]
    pub struct PowerStatus {
        pub ac_line: u8,
        pub battery_flag: u8,
        pub battery_percent: u8,
        pub system_status: u8,
        pub life_time: u32,
        pub full_life_time: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn GetSystemPowerStatus(status: *mut PowerStatus) -> i32;
    }
}

pub(crate) fn on_battery() -> bool {
    let mut s = sys::PowerStatus {
        ac_line: 255,
        battery_flag: 255,
        battery_percent: 255,
        system_status: 0,
        life_time: 0,
        full_life_time: 0,
    };
    // SAFETY: fills in the live struct, which has the API's layout.
    let ok = unsafe { sys::GetSystemPowerStatus(&mut s) } != 0;
    // 0 = offline (on battery), 1 = online, 255 = unknown. Battery flag 128 =
    // no battery at all.
    ok && s.ac_line == 0 && s.battery_flag != 128
}

type Handle = *mut c_void;

/// The NVAPI functions used here.
struct Nvapi {
    session: Handle,
    destroy: unsafe extern "C" fn(Handle) -> i32,
    save: unsafe extern "C" fn(Handle) -> i32,
    create_profile: unsafe extern "C" fn(Handle, *mut Profile, *mut Handle) -> i32,
    delete_profile: unsafe extern "C" fn(Handle, Handle) -> i32,
    profile_info: unsafe extern "C" fn(Handle, Handle, *mut Profile) -> i32,
    create_application: unsafe extern "C" fn(Handle, Handle, *mut Application) -> i32,
    find_application:
        unsafe extern "C" fn(Handle, *const Wide, *mut Handle, *mut Application) -> i32,
    find_profile: unsafe extern "C" fn(Handle, *const Wide, *mut Handle) -> i32,
    set: unsafe extern "C" fn(Handle, Handle, *mut Setting) -> i32,
    get: unsafe extern "C" fn(Handle, Handle, u32, *mut Setting) -> i32,
    delete_setting: unsafe extern "C" fn(Handle, Handle, u32) -> i32,
}

fn check(call: &'static str, status: i32) -> Result<(), Error> {
    if status == NVAPI_OK {
        Ok(())
    } else {
        Err(Error::Nvapi { call, status })
    }
}

impl Nvapi {
    /// Loads NVAPI, starts a settings session and loads the settings.
    /// `None` without an NVIDIA driver.
    // Each transmute's target is the type of the field or binding it is
    // assigned to: annotating them would repeat every signature.
    #[allow(clippy::missing_transmute_annotations)]
    fn open() -> Result<Option<Self>, Error> {
        let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
        // SAFETY: a NUL-terminated name; LOAD_LIBRARY_SEARCH_SYSTEM32 (0x800):
        // the driver's copy in System32 only, never one planted elsewhere.
        // The library is never freed: NVAPI keeps state for the process.
        let module = unsafe { sys::LoadLibraryExW(name.as_ptr(), core::ptr::null_mut(), 0x800) };
        if module.is_null() {
            return Ok(None);
        }
        let symbol: &CStr = c"nvapi_QueryInterface";
        // SAFETY: a live module and a NUL-terminated name.
        let query = unsafe { sys::GetProcAddress(module, symbol.as_ptr()) };
        if query.is_null() {
            return Ok(None);
        }
        // SAFETY: NVAPI's one export, `void* nvapi_QueryInterface(unsigned)`.
        let query: unsafe extern "C" fn(u32) -> *mut c_void =
            unsafe { core::mem::transmute(query) };
        macro_rules! f {
            ($id:expr, $name:literal) => {{
                // SAFETY: the ID is the function's in `nvapi_interface.h`.
                let p = unsafe { query($id) };
                if p.is_null() {
                    return Err(Error::Nvapi {
                        call: $name,
                        status: -3,
                    });
                }
                // SAFETY: the function with that ID has the signature of the
                // field it is assigned to (`nvapi.h`, `NVAPI_INTERFACE` is
                // `__cdecl`, the one C convention on x86-64).
                unsafe { core::mem::transmute(p) }
            }};
        }
        let initialize: unsafe extern "C" fn() -> i32 = f!(0x0150_E828, "NvAPI_Initialize");
        // SAFETY: takes nothing; may be called more than once per process.
        match unsafe { initialize() } {
            NVAPI_OK => {}
            // No NVIDIA GPU, or no driver: nothing to do here.
            -6 | -2 | -3 => return Ok(None),
            status => {
                return Err(Error::Nvapi {
                    call: "NvAPI_Initialize",
                    status,
                })
            }
        }
        let create: unsafe extern "C" fn(*mut Handle) -> i32 =
            f!(0x0694_D52E, "NvAPI_DRS_CreateSession");
        let load: unsafe extern "C" fn(Handle) -> i32 = f!(0x375D_BD6B, "NvAPI_DRS_LoadSettings");
        let mut session: Handle = core::ptr::null_mut();
        // SAFETY: writes one handle to a live local.
        check("NvAPI_DRS_CreateSession", unsafe { create(&mut session) })?;
        let this = Self {
            session,
            destroy: f!(0xDAD9_CFF8, "NvAPI_DRS_DestroySession"),
            save: f!(0xFCBC_7E14, "NvAPI_DRS_SaveSettings"),
            create_profile: f!(0xCC17_6068, "NvAPI_DRS_CreateProfile"),
            delete_profile: f!(0x1709_3206, "NvAPI_DRS_DeleteProfile"),
            profile_info: f!(0x61CD_6FD6, "NvAPI_DRS_GetProfileInfo"),
            create_application: f!(0x4347_A9DE, "NvAPI_DRS_CreateApplication"),
            find_application: f!(0xEEE5_66B2, "NvAPI_DRS_FindApplicationByName"),
            find_profile: f!(0x7E4A_9A0B, "NvAPI_DRS_FindProfileByName"),
            set: f!(0x577D_D202, "NvAPI_DRS_SetSetting"),
            get: f!(0x73BF_8338, "NvAPI_DRS_GetSetting"),
            delete_setting: f!(0xE4A2_6362, "NvAPI_DRS_DeleteProfileSetting"),
        };
        // SAFETY: a live session.
        check("NvAPI_DRS_LoadSettings", unsafe { load(this.session) })?;
        Ok(Some(this))
    }

    /// The profile of this name, if there is one.
    fn profile_named(&self, name: &str) -> Result<Option<Handle>, Error> {
        let name = wide(name);
        let mut profile: Handle = core::ptr::null_mut();
        // SAFETY: a live session; a live name and handle.
        match unsafe { (self.find_profile)(self.session, &name, &mut profile) } {
            NVAPI_PROFILE_NOT_FOUND => Ok(None),
            s => check("NvAPI_DRS_FindProfileByName", s).map(|()| Some(profile)),
        }
    }

    /// Creates an empty profile.
    fn create(&self, name: &str) -> Result<Handle, Error> {
        let mut info = zeroed::<Profile>();
        info.version = version_of::<Profile>();
        info.name = wide(name);
        let mut profile: Handle = core::ptr::null_mut();
        // SAFETY: a live session; a live struct and handle.
        check("NvAPI_DRS_CreateProfile", unsafe {
            (self.create_profile)(self.session, &mut *info, &mut profile)
        })?;
        Ok(profile)
    }

    fn delete(&self, profile: Handle) -> Result<(), Error> {
        // SAFETY: a live session and profile.
        check("NvAPI_DRS_DeleteProfile", unsafe {
            (self.delete_profile)(self.session, profile)
        })
    }

    /// The profile naming the executable, and whether this crate wrote its
    /// power mode: a profile it made, or one with its marker.
    fn owned(&self, name: &str) -> Result<Option<(Handle, bool)>, Error> {
        Ok(match self.find(name)? {
            Some((profile, true)) => Some((profile, true)),
            Some((profile, false)) => {
                let marked = self.profile_named(&format!("{MARKER}{name}"))?.is_some();
                Some((profile, marked))
            }
            None => None,
        })
    }

    fn save(&self) -> Result<(), Error> {
        // SAFETY: a live session.
        check("NvAPI_DRS_SaveSettings", unsafe {
            (self.save)(self.session)
        })
    }

    /// The profile whose application entry is exactly this name, and whether
    /// this crate made it.
    fn find(&self, path: &str) -> Result<Option<(Handle, bool)>, Error> {
        let name = wide(path);
        let mut profile: Handle = core::ptr::null_mut();
        let mut app = zeroed::<Application>();
        app.version = version_of::<Application>();
        // SAFETY: a live session; the name, the handle and the struct are
        // live and of the header's types and sizes.
        let status =
            unsafe { (self.find_application)(self.session, &name, &mut profile, &mut *app) };
        match status {
            NVAPI_EXECUTABLE_NOT_FOUND | NVAPI_PROFILE_NOT_FOUND => return Ok(None),
            s => check("NvAPI_DRS_FindApplicationByName", s)?,
        }
        // The driver stores names in its own form: lower case, `/` in paths.
        let same = |p: &str| p.replace('\\', "/").to_lowercase();
        if same(&narrow(&app.name)) != same(path) {
            return Ok(None);
        }
        let mut info = zeroed::<Profile>();
        info.version = version_of::<Profile>();
        // SAFETY: a live session and profile; a live struct.
        check("NvAPI_DRS_GetProfileInfo", unsafe {
            (self.profile_info)(self.session, profile, &mut *info)
        })?;
        Ok(Some((profile, narrow(&info.name).starts_with(OURS))))
    }

    /// The power mode set in this very profile, if any.
    fn mode(&self, profile: Handle) -> Result<Option<u32>, Error> {
        let mut s = zeroed::<Setting>();
        s.version = version_of::<Setting>();
        // SAFETY: a live session and profile; a live struct.
        let status = unsafe { (self.get)(self.session, profile, PREFERRED_PSTATE, &mut *s) };
        if status == NVAPI_SETTING_NOT_FOUND {
            return Ok(None);
        }
        check("NvAPI_DRS_GetSetting", status)?;
        let (location, current) = (s.location, { s.current }[0]);
        Ok((location == CURRENT_PROFILE).then_some(current))
    }

    fn set_max(&self, profile: Handle) -> Result<(), Error> {
        let mut s = zeroed::<Setting>();
        s.version = version_of::<Setting>();
        s.id = PREFERRED_PSTATE;
        // NVDRS_DWORD_TYPE.
        s.kind = 0;
        s.current[0] = PREFER_MAX;
        // SAFETY: a live session and profile; a live struct.
        check("NvAPI_DRS_SetSetting", unsafe {
            (self.set)(self.session, profile, &mut *s)
        })
    }
}

impl Drop for Nvapi {
    fn drop(&mut self) {
        // SAFETY: a live session, destroyed once.
        unsafe { (self.destroy)(self.session) };
    }
}

/// The name the profile is keyed by: the executable's file name.
///
/// NVIDIA recommends the full path, and the driver accepts and stores one,
/// but measured on driver 616.64 a profile keyed by the full path did not
/// change the power state (starfire's test, 2026-12-20), while one keyed by
/// the file name did. Every program with this file name gets the setting.
fn key(executable: &Path) -> Result<String, Error> {
    let name = executable.file_name().ok_or(Error::NoExecutable)?;
    name.to_str().map(str::to_owned).ok_or(Error::NoExecutable)
}

pub(crate) fn apply(executable: &Path) -> Result<Outcome, Error> {
    let path = key(executable)?;
    let Some(api) = Nvapi::open()? else {
        return Ok(Outcome::Unsupported);
    };
    let profile = match api.owned(&path)? {
        Some((profile, true)) => {
            if api.mode(profile)? == Some(PREFER_MAX) {
                // Written by an earlier run that did not take it out again.
                return Ok(Outcome::Resumed);
            }
            profile
        }
        Some((profile, false)) => match api.mode(profile)? {
            Some(PREFER_MAX) => return Ok(Outcome::AlreadySet),
            Some(_) => return Ok(Outcome::UserChoice),
            None => {
                // Someone else's profile: record in the driver that this
                // crate wrote it, before writing it.
                api.create(&format!("{MARKER}{path}"))?;
                profile
            }
        },
        None => {
            let profile = api.create(&format!("{OURS}{path}"))?;
            let mut app = zeroed::<Application>();
            app.version = version_of::<Application>();
            app.name = wide(&path);
            // SAFETY: a live session and the profile just made; a live struct.
            check("NvAPI_DRS_CreateApplication", unsafe {
                (api.create_application)(api.session, profile, &mut *app)
            })?;
            profile
        }
    };
    api.set_max(profile)?;
    api.save()?;
    Ok(Outcome::Applied)
}

pub(crate) fn status(executable: &Path) -> Result<Option<u32>, Error> {
    let path = key(executable)?;
    let Some(api) = Nvapi::open()? else {
        return Ok(None);
    };
    match api.find(&path)? {
        Some((profile, _)) => api.mode(profile),
        None => Ok(None),
    }
}

pub(crate) fn remove(executable: &Path) -> Result<bool, Error> {
    let path = key(executable)?;
    let Some(api) = Nvapi::open()? else {
        return Ok(false);
    };
    let Some((profile, true)) = api.owned(&path)? else {
        // Not written by this crate: the user's, whatever it is.
        return Ok(false);
    };
    match api.profile_named(&format!("{MARKER}{path}"))? {
        Some(marker) => {
            if api.mode(profile)?.is_some() {
                // SAFETY: a live session and profile.
                check("NvAPI_DRS_DeleteProfileSetting", unsafe {
                    (api.delete_setting)(api.session, profile, PREFERRED_PSTATE)
                })?;
            }
            api.delete(marker)?;
        }
        None => api.delete(profile)?,
    }
    api.save()?;
    Ok(true)
}

/// Makes a profile naming `executable` as if someone else had: for the tests.
#[cfg(test)]
fn foreign_profile(executable: &Path, mode: Option<u32>) -> Result<(), Error> {
    let path = key(executable)?;
    let api = Nvapi::open()?.ok_or(Error::NoExecutable)?;
    let profile = api.create(&format!("someone else's profile for {path}"))?;
    let mut app = zeroed::<Application>();
    app.version = version_of::<Application>();
    app.name = wide(&path);
    // SAFETY: a live session and the profile just made; a live struct.
    check("NvAPI_DRS_CreateApplication", unsafe {
        (api.create_application)(api.session, profile, &mut *app)
    })?;
    if let Some(mode) = mode {
        let mut s = zeroed::<Setting>();
        s.version = version_of::<Setting>();
        s.id = PREFERRED_PSTATE;
        s.current[0] = mode;
        // SAFETY: a live session and profile; a live struct.
        check("NvAPI_DRS_SetSetting", unsafe {
            (api.set)(api.session, profile, &mut *s)
        })?;
    }
    api.save()
}

/// Deletes what [`foreign_profile`] made.
#[cfg(test)]
fn drop_foreign_profile(executable: &Path) -> Result<(), Error> {
    let path = key(executable)?;
    let api = Nvapi::open()?.ok_or(Error::NoExecutable)?;
    if let Some(p) = api.profile_named(&format!("someone else's profile for {path}"))? {
        api.delete(p)?;
        api.save()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{remove_for, status_for, PowerMode};

    /// A program someone else had a profile for: the user's own choice is
    /// never removed, and what this crate wrote is, also after a "crash" (a
    /// second apply with nothing removed in between). Writes driver settings,
    /// so ignored by default.
    #[test]
    #[ignore = "writes NVIDIA driver settings"]
    fn only_what_this_crate_wrote_is_removed() {
        let name = format!("rusty_nvpower_foreign_{}.exe", std::process::id());
        let exe = std::env::temp_dir().join(name);
        for (mode, outcome) in [
            (Some(PREFER_MAX), Outcome::AlreadySet),
            (Some(5), Outcome::UserChoice),
        ] {
            foreign_profile(&exe, mode).expect("profile");
            assert_eq!(apply(&exe), Ok(outcome));
            assert_eq!(remove_for(&exe), Ok(false), "the user's choice stays");
            assert!(matches!(status_for(&exe), Ok(Some(_))));
            drop_foreign_profile(&exe).expect("clean");
        }
        // No mode set there: this crate writes it, with a marker.
        foreign_profile(&exe, None).expect("profile");
        assert_eq!(apply(&exe), Ok(Outcome::Applied));
        assert_eq!(status_for(&exe), Ok(Some(PowerMode::PreferMaximum)));
        assert_eq!(apply(&exe), Ok(Outcome::Resumed), "after a crash");
        assert_eq!(remove_for(&exe), Ok(true));
        assert_eq!(status_for(&exe), Ok(None));
        assert_eq!(remove_for(&exe), Ok(false));
        drop_foreign_profile(&exe).expect("clean");
        // A profile of its own, left behind by a crash.
        assert_eq!(apply(&exe), Ok(Outcome::Applied));
        assert_eq!(apply(&exe), Ok(Outcome::Resumed));
        assert_eq!(remove_for(&exe), Ok(true));
        assert_eq!(status_for(&exe), Ok(None));
    }
}
