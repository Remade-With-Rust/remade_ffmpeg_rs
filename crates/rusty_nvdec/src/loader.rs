//! Loading the NVIDIA driver library at run time and resolving its functions.
//!
//! All `unsafe` in this module is here for one of three reasons: calling the
//! dynamic loader (`dlopen`, `dlsym`, `dlclose`, `dlerror` on Linux;
//! `LoadLibraryExW`, `GetProcAddress`, `FreeLibrary`, `GetLastError` on
//! Windows), turning a symbol address into a typed function pointer, or
//! declaring that the result may cross threads. Callers never write `unsafe`.
//!
//! `Library` is the same code as in `rusty_nvenc`.

use core::ffi::{c_void, CStr};
use core::ptr::NonNull;

use crate::abi;
use crate::Error;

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
    /// decode. `RTLD_LOCAL` is 0 and is the default.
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
        // library that is (only the two NVIDIA driver libraries are ever named).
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
    /// `nvcuvid.dll` and `nvcuda.dll`. Not the program's directory,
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
        // (only the two NVIDIA driver libraries are ever named).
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
        const REASON: &str = "NVDEC needs an NVIDIA driver on Linux x86-64 or Windows x86-64";
        Err(OpenError::Unsupported(REASON))
    }

    /// Never reached: no `Library` can be built on this target.
    pub(crate) fn symbol(&self, _name: &CStr) -> Option<NonNull<c_void>> {
        None
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
impl Library {
    /// A library that is on every system and is not NVIDIA's.
    pub(crate) fn of_the_system() -> Self {
        let name = if cfg!(target_os = "windows") {
            c"kernel32.dll"
        } else {
            c"libc.so.6"
        };
        Self::open(name).unwrap_or_else(|_| panic!("no {name:?}"))
    }
}

/// The `nvcuvid` exports the decoder uses.
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) struct Functions {
    pub get_decoder_caps: abi::cuvidGetDecoderCapsFn,
    pub create_decoder: abi::cuvidCreateDecoderFn,
    pub destroy_decoder: abi::cuvidDestroyDecoderFn,
    pub decode_picture: abi::cuvidDecodePictureFn,
    pub get_decode_status: abi::cuvidGetDecodeStatusFn,
    pub reconfigure_decoder: abi::cuvidReconfigureDecoderFn,
    pub map_video_frame: abi::cuvidMapVideoFrame64Fn,
    pub unmap_video_frame: abi::cuvidUnmapVideoFrame64Fn,
    pub create_video_parser: abi::cuvidCreateVideoParserFn,
    pub parse_video_data: abi::cuvidParseVideoDataFn,
    pub destroy_video_parser: abi::cuvidDestroyVideoParserFn,
}

/// The NVIDIA decode driver (`nvcuvid`), loaded, with its functions.
///
/// Loading does not touch the GPU: it opens the driver's user-mode library
/// and looks up the functions every later call goes through.
///
/// `Driver` is `Send` and `Sync`: it is the library handle and function
/// pointers that never change after loading. One `Driver` can serve decoders
/// on several threads.
pub struct Driver {
    functions: Functions,
    /// Keeps the driver mapped. Declared last so it drops last: `functions`
    /// points into it.
    _library: Library,
}

// SAFETY: a `Driver` is function pointers and the library handle. The
// driver's entry points may be called from any thread, and closing the
// library (on drop) is thread-safe.
unsafe impl Send for Driver {}
// SAFETY: every `&self` method only reads the fields above. Decoders and
// parsers made through one driver are independent of each other; the rule of
// one call at a time per decoder is enforced by `Decoder` not being `Sync`.
unsafe impl Sync for Driver {}

/// Resolves one `nvcuvid` export to a typed function pointer.
macro_rules! cuvid_fn {
    ($lib:expr, $symbol:expr, $plain:expr, $ty:ty) => {{
        let address = $lib.symbol($symbol).ok_or(Error::MissingSymbol {
            library: Driver::default_library(),
            symbol: $plain,
        })?;
        // SAFETY: the library is NVIDIA's decode driver, opened under the
        // name the driver installs it as (on Windows from `System32` only).
        // The symbol is therefore the function of that name in `nvcuvid.h` or
        // `cuviddec.h`, whose signature and calling convention are the
        // function-pointer type given here. Data and function pointers have
        // the same size and representation on Linux and Windows x86-64, the
        // only targets where `Library::open` succeeds.
        unsafe { core::mem::transmute::<*mut c_void, $ty>(address.as_ptr()) }
    }};
}

impl Driver {
    /// The driver library's name on Linux.
    pub const LIBRARY_LINUX: &'static str = "libnvcuvid.so.1";
    /// The driver library's name on 64-bit Windows.
    pub const LIBRARY_WINDOWS: &'static str = "nvcuvid.dll";

    /// The driver library's name on the target this was built for.
    #[must_use]
    pub const fn default_library() -> &'static str {
        if cfg!(target_os = "windows") {
            Self::LIBRARY_WINDOWS
        } else {
            Self::LIBRARY_LINUX
        }
    }

    /// Loads the NVIDIA decode driver: through the system's library search
    /// path on Linux, from `System32` only on Windows (a DLL of the same name
    /// in the program's or the current directory is never picked up).
    ///
    /// # Errors
    ///
    /// - [`Error::Unsupported`]: this build target cannot use NVDEC.
    /// - [`Error::NoDriver`]: no NVIDIA driver library was found.
    /// - [`Error::MissingSymbol`]: the library lacks a function this crate
    ///   needs: the driver is far too old, or the library is not NVIDIA's.
    pub fn load() -> Result<Self, Error> {
        let name = if cfg!(target_os = "windows") {
            c"nvcuvid.dll"
        } else {
            c"libnvcuvid.so.1"
        };
        Self::open(name)
    }

    fn open(name: &CStr) -> Result<Self, Error> {
        let lib = Library::open(name).map_err(|e| match e {
            OpenError::Unsupported(reason) => Error::Unsupported { reason },
            OpenError::Failed(detail) => Error::NoDriver {
                library: Self::default_library(),
                detail,
            },
        })?;
        let functions = Functions {
            get_decoder_caps: cuvid_fn!(
                lib,
                c"cuvidGetDecoderCaps",
                "cuvidGetDecoderCaps",
                abi::cuvidGetDecoderCapsFn
            ),
            create_decoder: cuvid_fn!(
                lib,
                c"cuvidCreateDecoder",
                "cuvidCreateDecoder",
                abi::cuvidCreateDecoderFn
            ),
            destroy_decoder: cuvid_fn!(
                lib,
                c"cuvidDestroyDecoder",
                "cuvidDestroyDecoder",
                abi::cuvidDestroyDecoderFn
            ),
            decode_picture: cuvid_fn!(
                lib,
                c"cuvidDecodePicture",
                "cuvidDecodePicture",
                abi::cuvidDecodePictureFn
            ),
            get_decode_status: cuvid_fn!(
                lib,
                c"cuvidGetDecodeStatus",
                "cuvidGetDecodeStatus",
                abi::cuvidGetDecodeStatusFn
            ),
            reconfigure_decoder: cuvid_fn!(
                lib,
                c"cuvidReconfigureDecoder",
                "cuvidReconfigureDecoder",
                abi::cuvidReconfigureDecoderFn
            ),
            map_video_frame: cuvid_fn!(
                lib,
                c"cuvidMapVideoFrame64",
                "cuvidMapVideoFrame64",
                abi::cuvidMapVideoFrame64Fn
            ),
            unmap_video_frame: cuvid_fn!(
                lib,
                c"cuvidUnmapVideoFrame64",
                "cuvidUnmapVideoFrame64",
                abi::cuvidUnmapVideoFrame64Fn
            ),
            create_video_parser: cuvid_fn!(
                lib,
                c"cuvidCreateVideoParser",
                "cuvidCreateVideoParser",
                abi::cuvidCreateVideoParserFn
            ),
            parse_video_data: cuvid_fn!(
                lib,
                c"cuvidParseVideoData",
                "cuvidParseVideoData",
                abi::cuvidParseVideoDataFn
            ),
            destroy_video_parser: cuvid_fn!(
                lib,
                c"cuvidDestroyVideoParser",
                "cuvidDestroyVideoParser",
                abi::cuvidDestroyVideoParserFn
            ),
        };
        Ok(Self {
            functions,
            _library: lib,
        })
    }

    /// A driver made of these functions, for tests. The library it keeps open
    /// is one every system has; nothing in it is called.
    #[cfg(all(
        test,
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    pub(crate) fn fake(functions: Functions) -> Self {
        Self {
            functions,
            _library: Library::of_the_system(),
        }
    }

    /// The driver's functions.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn functions(&self) -> &Functions {
        &self.functions
    }
}

impl core::fmt::Debug for Driver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Driver").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On any machine: a library, or a typed reason why not. CI runs it where
    /// there is no NVIDIA driver.
    #[test]
    #[ignore = "opens the NVIDIA driver if there is one"]
    fn load_never_panics() {
        match Driver::load() {
            Ok(_)
            | Err(
                Error::Unsupported { .. } | Error::NoDriver { .. } | Error::MissingSymbol { .. },
            ) => {}
            Err(e) => panic!("unexpected error: {e}"),
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    #[test]
    fn a_missing_library_is_no_driver() {
        let e = Driver::open(c"rusty-nvdec-no-such-library.so").unwrap_err();
        assert!(matches!(e, Error::NoDriver { .. }), "{e}");
    }

    /// A real library that is not `nvcuvid`.
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    #[test]
    fn a_foreign_library_is_a_missing_symbol() {
        let name = if cfg!(target_os = "windows") {
            c"kernel32.dll"
        } else {
            c"libc.so.6"
        };
        let e = Driver::open(name).unwrap_err();
        assert!(matches!(e, Error::MissingSymbol { .. }), "{e}");
    }
}
