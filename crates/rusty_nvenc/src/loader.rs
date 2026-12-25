//! Loading the NVIDIA driver library at run time and fetching its function
//! table.
//!
//! All `unsafe` in this module is here for one of three reasons: calling the
//! dynamic loader (`dlopen`, `dlsym`, `dlclose`, `dlerror` on Linux;
//! `LoadLibraryExW`, `GetProcAddress`, `FreeLibrary`, `GetLastError` on
//! Windows), turning a symbol
//! address into a typed function pointer, or calling one of the two functions
//! the driver exports. Public functions uphold the invariants themselves, so
//! callers never write `unsafe`; the one exception is [`Driver::load_from`],
//! which is `unsafe` because the caller chooses which library to trust.

use core::ffi::{c_void, CStr};
use core::ptr::NonNull;
use std::ffi::CString;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::abi::{
    NvEncodeAPICreateInstanceFn, NvEncodeAPIGetMaxSupportedVersionFn, StructVersions, Zeroed,
    NV_ENCODE_API_FUNCTION_LIST,
};
use crate::{ApiVersion, Error, Status};

/// Why a library could not be opened. Each target builds only one of the two.
#[allow(dead_code)]
pub(crate) enum OpenError {
    /// This target has no loader.
    Unsupported(&'static str),
    /// The dynamic loader refused; the string is its message.
    Failed(String),
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod sys {
    //! The four dynamic-loader functions, declared by hand (no `libc` crate).
    //! They live in the C library `std` already links on Linux.

    use core::ffi::{c_char, c_int, c_void};

    /// Resolve every symbol at load time (`RTLD_NOW`, Linux value), so a
    /// broken driver install fails in `dlopen` and not in the middle of an
    /// encode. `RTLD_LOCAL` is 0 and is the default.
    pub const RTLD_NOW: c_int = 2;

    #[link(name = "dl")]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *mut c_char;
    }
}

/// An open shared library. Closed on drop. Only ever built on a target with
/// a loader.
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) struct Library {
    handle: NonNull<c_void>,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Library {
    /// Opens `name` through the system's library search path.
    pub(crate) fn open(name: &CStr) -> Result<Self, OpenError> {
        // SAFETY: `name` is a valid NUL-terminated string for the whole call,
        // and `RTLD_NOW` is a valid flag. `dlopen` runs the library's
        // initialisers; the callers of `open` are responsible for which
        // library that is (see `Driver::load_from`).
        let handle = unsafe { sys::dlopen(name.as_ptr(), sys::RTLD_NOW) };
        match NonNull::new(handle) {
            Some(handle) => Ok(Self { handle }),
            None => Err(OpenError::Failed(last_dl_error())),
        }
    }

    /// The address of an exported symbol, or `None` if the library has none
    /// by that name.
    pub(crate) fn symbol(&self, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `self.handle` came from a successful `dlopen` and is not
        // closed before `self` drops; `name` is a valid NUL-terminated string.
        NonNull::new(unsafe { sys::dlsym(self.handle.as_ptr(), name.as_ptr()) })
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from a successful `dlopen` and this is
        // the only place it is closed. Everything that holds a pointer into
        // the library (`Driver`, `CudaContext`) owns the `Library` and so
        // cannot outlive this call.
        unsafe {
            sys::dlclose(self.handle.as_ptr());
        }
    }
}

/// The dynamic loader's message for the failure that just happened.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn last_dl_error() -> String {
    // SAFETY: `dlerror` takes no arguments and returns either null or a
    // pointer to a NUL-terminated string that stays valid until the next
    // loader call on this thread.
    let message = unsafe { sys::dlerror() };
    if message.is_null() {
        return String::from("unknown dynamic loader error");
    }
    // SAFETY: non-null, NUL-terminated (see above), and copied out before any
    // other loader call can invalidate it.
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
mod sys {
    //! The four library-loading functions of `kernel32.dll`, declared by hand
    //! (no `windows-sys` crate). `std` already links `kernel32` on Windows.

    use core::ffi::{c_char, c_void};

    /// Search only `%windir%\System32`, where the NVIDIA driver installs
    /// `nvEncodeAPI64.dll` and `nvcuda.dll`. Not the program's directory,
    /// not the current directory, not `PATH`: a DLL of the same name planted
    /// in any of those is never loaded.
    pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
    /// For an absolute path: resolve the DLL's own dependencies from its
    /// directory, as `dlopen` of a path does.
    pub const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(module: *mut c_void) -> i32;
        pub fn GetLastError() -> u32;
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl Library {
    /// Opens `name`. A bare name (no `\` or `/`) is searched for in
    /// `System32` only; a path is opened as given (made absolute first).
    pub(crate) fn open(name: &CStr) -> Result<Self, OpenError> {
        let text = name
            .to_str()
            .map_err(|_| OpenError::Failed(String::from("the library name is not UTF-8")))?;
        let is_path = text.contains(['\\', '/']);
        let (target, flags) = if is_path {
            let absolute = std::path::absolute(text)
                .map_err(|e| OpenError::Failed(format!("cannot resolve the path: {e}")))?;
            (
                absolute.into_os_string(),
                sys::LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        } else {
            (
                std::ffi::OsString::from(text),
                sys::LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        let wide: Vec<u16> = {
            use std::os::windows::ffi::OsStrExt;
            target.encode_wide().chain(core::iter::once(0)).collect()
        };
        // SAFETY: `wide` is a NUL-terminated UTF-16 string that lives for the
        // whole call; the reserved `hFile` argument is null as required; the
        // flags are documented values. Loading runs the DLL's initialisers;
        // the callers of `open` are responsible for which library that is
        // (see `Driver::load_from`).
        let handle = unsafe { sys::LoadLibraryExW(wide.as_ptr(), core::ptr::null_mut(), flags) };
        match NonNull::new(handle) {
            Some(handle) => Ok(Self { handle }),
            None => Err(OpenError::Failed(last_os_error())),
        }
    }

    /// The address of an exported symbol, or `None` if the library has none
    /// by that name.
    pub(crate) fn symbol(&self, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `self.handle` came from a successful `LoadLibraryExW` and is
        // not freed before `self` drops; `name` is a valid NUL-terminated
        // ANSI string (export names are ASCII).
        NonNull::new(unsafe { sys::GetProcAddress(self.handle.as_ptr(), name.as_ptr()) })
    }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: `self.handle` came from a successful `LoadLibraryExW` and
        // this is the only place it is freed. Everything that holds a
        // pointer into the library (`Driver`, `CudaContext`) owns the
        // `Library` and so cannot outlive this call.
        unsafe {
            sys::FreeLibrary(self.handle.as_ptr());
        }
    }
}

/// The system's message for the loader failure that just happened, with its
/// error code.
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
fn last_os_error() -> String {
    // SAFETY: `GetLastError` takes no arguments and reads this thread's
    // last-error value, which `LoadLibraryExW` has just set.
    let code = unsafe { sys::GetLastError() };
    // `std` turns the code into the system's text (`FormatMessageW`).
    // Codes are DWORDs; `std` takes them as `i32` bit for bit.
    std::io::Error::from_raw_os_error(code as i32).to_string()
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
impl Library {
    /// There is no loader for this target.
    pub(crate) fn open(_name: &CStr) -> Result<Self, OpenError> {
        const REASON: &str = "NVENC needs an NVIDIA driver on Linux x86-64 or Windows x86-64";
        Err(OpenError::Unsupported(REASON))
    }

    /// Never reached: no `Library` can be built on this target.
    pub(crate) fn symbol(&self, _name: &CStr) -> Option<NonNull<c_void>> {
        None
    }
}

/// The NVIDIA encode driver, loaded, with its function table.
///
/// This is the entry point of the crate. Loading does not touch the GPU: it
/// opens the driver's user-mode library, checks that the driver is new enough
/// and fetches the table of functions every later call goes through.
///
/// `Driver` is `Send` and `Sync`: it is the library handle and a table of
/// function pointers that never changes after loading. One `Driver` can serve
/// sessions on several threads; what must not be shared is a session.
///
/// A session of a newer API version ([`crate::Config::required_api`]) has a
/// `Driver` of its own, the same library with a function table of that
/// version, which `Session::driver` returns.
pub struct Driver {
    library_name: String,
    max_supported: ApiVersion,
    api: ApiVersion,
    create: NvEncodeAPICreateInstanceFn,
    functions: Box<NV_ENCODE_API_FUNCTION_LIST>,
    /// Keeps the driver mapped. Declared last so it drops last: `functions`
    /// points into it.
    _library: Library,
}

// SAFETY: a `Driver` is strings, a version, a boxed function table and the
// library handle. The table is filled in once by `NvEncodeAPICreateInstance`
// and only read afterwards; its raw-pointer fields are reserved words the
// driver set and nobody dereferences. Nothing in it belongs to the loading
// thread: the driver's entry points may be called from any thread, and
// `dlclose` (on drop) is thread-safe.
unsafe impl Send for Driver {}
// SAFETY: every `&self` method only reads the fields above. Calling the
// driver through the shared table from several threads at once is the
// driver's documented use: sessions are independent, and the per-session
// rule (one call at a time) is enforced by `Session` not being `Sync`.
unsafe impl Sync for Driver {}

impl Driver {
    /// The driver library's name on Linux.
    pub const LIBRARY_LINUX: &'static str = "libnvidia-encode.so.1";
    /// The driver library's name on 64-bit Windows.
    pub const LIBRARY_WINDOWS: &'static str = "nvEncodeAPI64.dll";

    /// The driver library's name on the target this was built for.
    #[must_use]
    pub const fn default_library() -> &'static str {
        if cfg!(target_os = "windows") {
            Self::LIBRARY_WINDOWS
        } else {
            Self::LIBRARY_LINUX
        }
    }

    /// Loads the NVIDIA encode driver from the system's library search path.
    ///
    /// # Errors
    ///
    /// - [`Error::Unsupported`]: this build target cannot use NVENC.
    /// - [`Error::NoDriver`]: no NVIDIA driver library was found.
    /// - [`Error::MissingSymbol`]: the library is not an NVENC driver.
    /// - [`Error::DriverTooOld`]: the driver's newest NVENC API is older than
    ///   [`ApiVersion::REQUIRED`].
    /// - [`Error::Driver`]: the driver refused to report its version or to
    ///   hand over its function table.
    /// - [`Error::IncompleteFunctionTable`]: the table lacks a needed entry.
    pub fn load() -> Result<Self, Error> {
        // SAFETY: the library opened is the one NVIDIA's driver installs
        // under this name, found through the system's own search path; that
        // is the trust the whole crate rests on, and the same trust any
        // program linking the driver places in it.
        unsafe { Self::load_from(Self::default_library()) }
    }

    /// Loads an NVENC driver library by name or path.
    ///
    /// A name without a slash is searched for as the dynamic loader always
    /// does on Linux, and only in `System32` on Windows (so a DLL of the same
    /// name in the program's or the current directory is never picked up); a
    /// path is opened as given. A library that cannot be opened is reported
    /// as [`Error::NoDriver`], as in [`Driver::load`].
    ///
    /// # Safety
    ///
    /// If the library opens, its initialisers run and its
    /// `NvEncodeAPIGetMaxSupportedVersion` and `NvEncodeAPICreateInstance`
    /// exports are called with the NVENC signatures. The caller must make
    /// sure `library` names a genuine NVIDIA NVENC driver library (or does
    /// not exist).
    ///
    /// # Errors
    ///
    /// The same as [`Driver::load`].
    pub unsafe fn load_from(library: &str) -> Result<Self, Error> {
        // SAFETY: the caller's.
        unsafe { Self::load_at(library, ApiVersion::REQUIRED) }
    }

    /// This driver with a function table of version `api`: itself, or the same
    /// library loaded again.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn at(self: &Arc<Self>, api: ApiVersion) -> Result<Arc<Self>, Error> {
        if self.api == api {
            return Ok(Arc::clone(self));
        }
        check_version(self.max_supported, api)?;
        // SAFETY: the name is the one this driver was loaded from, so by the
        // contract of `load_from` (or of `load`) it is an NVENC driver; the
        // library is still open, so the loader hands out the same one.
        unsafe { Self::load_at(&self.library_name, api) }.map(Arc::new)
    }

    /// [`Driver::load_from`], for one API version.
    ///
    /// # Safety
    ///
    /// As [`Driver::load_from`].
    unsafe fn load_at(library: &str, api: ApiVersion) -> Result<Self, Error> {
        let versions = api.struct_versions()?;
        let no_driver = |detail: String| Error::NoDriver {
            library: library.to_owned(),
            detail,
        };
        let c_name = CString::new(library)
            .map_err(|_| no_driver(String::from("the library name contains a NUL byte")))?;
        let lib = Library::open(&c_name).map_err(|e| match e {
            OpenError::Unsupported(reason) => Error::Unsupported { reason },
            OpenError::Failed(detail) => no_driver(detail),
        })?;
        let export = |symbol: &'static CStr, name: &'static str| {
            lib.symbol(symbol).ok_or_else(|| Error::MissingSymbol {
                library: library.to_owned(),
                symbol: name,
            })
        };

        let get_max = export(
            c"NvEncodeAPIGetMaxSupportedVersion",
            "NvEncodeAPIGetMaxSupportedVersion",
        )?;
        let create = export(c"NvEncodeAPICreateInstance", "NvEncodeAPICreateInstance")?;
        // SAFETY: by this function's contract the library is an NVENC driver,
        // so the symbol is a function with this exact signature and calling
        // convention (`NVENCAPI`, i.e. `extern "system"`). A data pointer and
        // a function pointer have the same size and representation on every
        // target `Library::open` can succeed on.
        let get_max: NvEncodeAPIGetMaxSupportedVersionFn =
            unsafe { core::mem::transmute(get_max.as_ptr()) };
        // SAFETY: as above, for `NvEncodeAPICreateInstance`.
        let create: NvEncodeAPICreateInstanceFn = unsafe { core::mem::transmute(create.as_ptr()) };

        let mut raw_version = 0u32;
        // SAFETY: the function writes one `uint32_t` through the pointer,
        // which points at a live, writable `u32`. `lib` is still open.
        let status = Status(unsafe { get_max(&mut raw_version) });
        if !status.is_success() {
            return Err(Error::Driver {
                call: "NvEncodeAPIGetMaxSupportedVersion",
                status,
                detail: String::new(),
            });
        }
        let max_supported = ApiVersion::from_driver(raw_version);
        check_version(max_supported, api)?;

        let functions = {
            let _turn = version_turn();
            // SAFETY: `create` is the library's, and `lib` is still open.
            unsafe { function_table(create, &versions) }?
        };
        check_function_table(&functions)?;

        Ok(Self {
            library_name: library.to_owned(),
            max_supported,
            api,
            create,
            functions,
            _library: lib,
        })
    }

    /// The newest NVENC API version the installed driver supports. It is at
    /// least [`ApiVersion::REQUIRED`], or loading would have failed.
    #[must_use]
    pub fn max_supported_version(&self) -> ApiVersion {
        self.max_supported
    }

    /// The NVENC API version this crate speaks to the driver through this
    /// value: [`ApiVersion::REQUIRED`], or a newer one if it came from a
    /// session of a newer one.
    #[must_use]
    pub fn api_version(&self) -> ApiVersion {
        self.api
    }

    /// The library this driver was loaded from.
    #[must_use]
    pub fn library_name(&self) -> &str {
        &self.library_name
    }

    /// The driver's function table. Every entry `check_function_table` names
    /// is non-null.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn functions(&self) -> &NV_ENCODE_API_FUNCTION_LIST {
        &self.functions
    }

    /// Asks the driver for sessions of this value's API version again. It
    /// opens only sessions of the version that anyone in the process last
    /// asked a function table for. Hold [`version_turn`] from here until the
    /// session is open.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn select_version(&self) -> Result<(), Error> {
        // SAFETY: the library `create` came from is open as long as `self` is.
        unsafe { function_table(self.create, &self.api.struct_versions()?) }.map(drop)
    }
}

/// Held while the driver is asked for a function table, and while a session is
/// opened that needs the version just asked for: the version of the last table
/// asked for is one setting for the whole process.
pub(crate) fn version_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Asks the driver for its function table, in the API version of `versions`.
///
/// # Safety
///
/// `create` is the `NvEncodeAPICreateInstance` of a library that is open.
unsafe fn function_table(
    create: NvEncodeAPICreateInstanceFn,
    versions: &StructVersions,
) -> Result<Box<NV_ENCODE_API_FUNCTION_LIST>, Error> {
    let mut functions = Box::new(NV_ENCODE_API_FUNCTION_LIST::ZERO);
    functions.version = versions.function_list;
    // SAFETY: the function fills in the table it is handed. `functions`
    // is a live, writable `NV_ENCODE_API_FUNCTION_LIST` whose size and
    // field offsets are proven equal to the C struct's (`abi::layout`),
    // with the version field set as the driver requires and everything
    // else zero. The library is open (the caller's contract).
    let status = Status(unsafe { create(&mut *functions) });
    if !status.is_success() {
        return Err(Error::Driver {
            call: "NvEncodeAPICreateInstance",
            status,
            detail: String::new(),
        });
    }
    Ok(functions)
}

impl core::fmt::Debug for Driver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Driver")
            .field("library_name", &self.library_name)
            .field("max_supported", &self.max_supported)
            .finish_non_exhaustive()
    }
}

/// The driver must support at least the API version the client speaks.
fn check_version(have: ApiVersion, need: ApiVersion) -> Result<(), Error> {
    if have < need {
        Err(Error::DriverTooOld { have, need })
    } else {
        Ok(())
    }
}

/// Every table entry the first release calls must be present, so that later
/// code can rely on them without re-checking at each call.
fn check_function_table(list: &NV_ENCODE_API_FUNCTION_LIST) -> Result<(), Error> {
    macro_rules! require {
        ($($f:ident),* $(,)?) => {
            $(if list.$f.is_none() {
                return Err(Error::IncompleteFunctionTable { function: stringify!($f) });
            })*
        };
    }
    require!(
        nvEncOpenEncodeSessionEx,
        nvEncGetEncodeGUIDCount,
        nvEncGetEncodeGUIDs,
        nvEncGetEncodeProfileGUIDCount,
        nvEncGetEncodeProfileGUIDs,
        nvEncGetInputFormatCount,
        nvEncGetInputFormats,
        nvEncGetEncodeCaps,
        nvEncGetEncodePresetCount,
        nvEncGetEncodePresetGUIDs,
        nvEncGetEncodePresetConfigEx,
        nvEncInitializeEncoder,
        nvEncCreateBitstreamBuffer,
        nvEncDestroyBitstreamBuffer,
        nvEncEncodePicture,
        nvEncLockBitstream,
        nvEncUnlockBitstream,
        nvEncGetSequenceParams,
        nvEncRegisterResource,
        nvEncUnregisterResource,
        nvEncMapInputResource,
        nvEncUnmapInputResource,
        nvEncReconfigureEncoder,
        nvEncGetLastErrorString,
        nvEncDestroyEncoder,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi;

    const V12_1: ApiVersion = ApiVersion {
        major: 12,
        minor: 1,
    };

    #[test]
    fn version_check_boundaries() {
        let v = |major, minor| ApiVersion { major, minor };
        assert_eq!(check_version(v(12, 1), V12_1), Ok(()));
        assert_eq!(check_version(v(12, 2), V12_1), Ok(()));
        assert_eq!(
            check_version(v(13, 0), V12_1),
            Ok(()),
            "newer major, lower minor"
        );
        assert_eq!(
            check_version(v(12, 0), V12_1),
            Err(Error::DriverTooOld {
                have: v(12, 0),
                need: V12_1
            })
        );
        assert_eq!(
            check_version(v(11, 15), V12_1),
            Err(Error::DriverTooOld {
                have: v(11, 15),
                need: V12_1
            }),
            "older major, higher minor"
        );
    }

    /// The check works on what the driver actually reports, in the driver's
    /// own encoding: 0xC0 is 12.0 (too old), 0xC1 is 12.1 (the floor).
    #[test]
    fn version_check_in_the_drivers_unit() {
        let need = ApiVersion::REQUIRED;
        assert!(check_version(ApiVersion::from_driver(0xC0), need).is_err());
        assert!(check_version(ApiVersion::from_driver(0xC1), need).is_ok());
        assert!(check_version(ApiVersion::from_driver(0xD0), need).is_ok());
    }

    /// `NvEncOpenEncodeSessionEx` stand-in, to make one table entry non-null.
    unsafe extern "system" fn fake_open(
        _params: *mut abi::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
        _encoder: *mut *mut c_void,
    ) -> abi::NVENCSTATUS {
        abi::NV_ENC_ERR_GENERIC
    }

    #[test]
    fn an_empty_function_table_is_refused() {
        let mut list = NV_ENCODE_API_FUNCTION_LIST::ZERO;
        assert_eq!(
            check_function_table(&list),
            Err(Error::IncompleteFunctionTable {
                function: "nvEncOpenEncodeSessionEx"
            })
        );
        // Filling the first required entry moves the report to the next one,
        // so the check reads each entry and not just the first.
        list.nvEncOpenEncodeSessionEx = Some(fake_open);
        assert_eq!(
            check_function_table(&list),
            Err(Error::IncompleteFunctionTable {
                function: "nvEncGetEncodeGUIDCount"
            })
        );
    }

    #[test]
    fn a_missing_library_is_no_driver_or_unsupported() {
        let name = "librusty-nvenc-no-such-driver.so.1";
        // SAFETY: no library of this name exists, so nothing is loaded or run.
        let err = unsafe { Driver::load_from(name) }.expect_err("the library does not exist");
        if cfg!(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )) {
            match err {
                Error::NoDriver { library, detail } => {
                    assert_eq!(library, name);
                    assert!(!detail.is_empty());
                }
                other => panic!("expected NoDriver, got {other:?}"),
            }
        } else {
            assert!(matches!(err, Error::Unsupported { .. }), "{err:?}");
        }
    }

    #[test]
    fn a_nul_in_the_library_name_is_no_driver() {
        // SAFETY: a name with an interior NUL is rejected before the loader
        // is called, so nothing is loaded or run.
        let err = unsafe { Driver::load_from("lib\0nvidia") }.expect_err("invalid name");
        assert!(matches!(err, Error::NoDriver { .. }), "{err:?}");
    }

    /// A real library that is not an NVENC driver: it opens, and is refused
    /// for lacking the NVENC exports, before anything in it is called.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_library_that_is_not_nvenc_is_refused() {
        // SAFETY: the C math library is already safe to load into any
        // process, and it exports neither NVENC entry point, so `load_from`
        // stops at the symbol lookup and calls nothing in it.
        let err = unsafe { Driver::load_from("libm.so.6") }.expect_err("libm is not NVENC");
        assert_eq!(
            err,
            Error::MissingSymbol {
                library: String::from("libm.so.6"),
                symbol: "NvEncodeAPIGetMaxSupportedVersion"
            }
        );
    }

    /// The Windows twin: `kernel32.dll` is in every process already and
    /// exports neither NVENC entry point.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn a_library_that_is_not_nvenc_is_refused() {
        // SAFETY: kernel32 is already loaded into every Windows process, so
        // loading it again runs nothing; it lacks the NVENC exports, so
        // `load_from` stops at the symbol lookup and calls nothing in it.
        let err = unsafe { Driver::load_from("kernel32.dll") }.expect_err("kernel32 is not NVENC");
        assert_eq!(
            err,
            Error::MissingSymbol {
                library: String::from("kernel32.dll"),
                symbol: "NvEncodeAPIGetMaxSupportedVersion"
            }
        );
    }

    /// A bare name is looked for in `System32` only: a DLL that exists in the
    /// current directory under that name is not picked up.
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    #[test]
    fn a_bare_name_is_not_searched_for_in_the_current_directory() {
        let dir = std::env::current_dir().expect("current directory");
        let name = "rusty-nvenc-planted-test.dll";
        let planted = dir.join(name);
        // Any file will do: if the search reached the current directory the
        // load would fail with "not a valid Win32 application" (193), not
        // with "not found" (126).
        std::fs::write(&planted, b"MZ not really a DLL").expect("write the planted file");
        // The name is looked for in System32 only, where nothing has it, so
        // nothing is loaded or run.
        let result = Library::open(&CString::new(name).expect("no NUL"));
        let _ = std::fs::remove_file(&planted);
        match result {
            Err(OpenError::Failed(detail)) => {
                assert!(detail.contains("126"), "expected 'not found': {detail}");
            }
            Err(OpenError::Unsupported(r)) => panic!("unsupported: {r}"),
            Ok(_) => panic!("a file in the current directory was loaded"),
        }
        // And a path to it is opened as given (and refused as not a DLL).
        let path = planted.to_string_lossy().into_owned();
        std::fs::write(&planted, b"MZ not really a DLL").expect("write the planted file");
        // The file is not a valid image, so the loader refuses it before any
        // code in it could run.
        let result = Library::open(&CString::new(path).expect("no NUL"));
        let _ = std::fs::remove_file(&planted);
        match result {
            Err(OpenError::Failed(detail)) => {
                assert!(!detail.contains("126"), "the path was not used: {detail}");
            }
            Err(OpenError::Unsupported(r)) => panic!("unsupported: {r}"),
            Ok(_) => panic!("a file that is not a DLL was loaded"),
        }
    }
}
