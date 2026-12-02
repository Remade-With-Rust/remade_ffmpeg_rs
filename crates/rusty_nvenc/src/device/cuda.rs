//! A CUDA context, created through the CUDA driver library loaded at run
//! time (`libcuda.so.1`). No CUDA toolkit and no header is needed to build.
//!
//! This is the smallest slice of the CUDA driver API that lets an NVENC
//! session open: initialise, pick a device, create a context, make it current
//! around a call, destroy it. Device memory for frame upload is brick B3.
//!
//! All `unsafe` here is calls into `libcuda` through function pointers
//! resolved by name. The signatures are the CUDA driver API's (`cuda.h`):
//! `CUresult` and `CUdevice` are `int`, `CUcontext` is an opaque pointer.

use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use core::ptr::NonNull;

use crate::loader::{Library, OpenError};
use crate::Error;

/// `CUresult`: 0 is `CUDA_SUCCESS`.
type CuResult = c_int;
/// `CUdevice`.
type CuDevice = c_int;
/// `CUcontext`.
type CuContext = *mut c_void;

/// The CUDA driver library's name on Linux.
const LIBRARY: &CStr = c"libcuda.so.1";

/// The CUDA driver entry points this module calls.
struct Api {
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    ctx_push: unsafe extern "C" fn(CuContext) -> CuResult,
    ctx_pop: unsafe extern "C" fn(*mut CuContext) -> CuResult,
}

/// A CUDA context on one GPU. Destroyed on drop.
///
/// The context is not left current on the creating thread: it is pushed
/// around each use and popped afterwards, so it does not matter which thread
/// later drops it or opens a session on it.
pub struct CudaContext {
    context: NonNull<c_void>,
    device: CuDevice,
    api: Api,
    /// Keeps `libcuda` mapped. Declared last so it drops last: `api` points
    /// into it, and `Drop for CudaContext` runs before any field drops.
    _library: Library,
}

/// Looks up `name` in `lib`, or reports it missing.
fn export(lib: &Library, name: &'static CStr, plain: &'static str) -> Result<*mut c_void, Error> {
    lib.symbol(name)
        .map(NonNull::as_ptr)
        .ok_or_else(|| Error::MissingSymbol {
            library: LIBRARY.to_string_lossy().into_owned(),
            symbol: plain,
        })
}

/// Resolves one CUDA driver API function to a typed function pointer.
macro_rules! cuda_fn {
    ($lib:expr, $symbol:expr, $plain:expr, $ty:ty) => {{
        let address = export($lib, $symbol, $plain)?;
        // SAFETY: the library is the NVIDIA CUDA driver, found on the system
        // search path under its well-known name: the same trust
        // `Driver::load` places in the encode driver. The symbol is therefore
        // the CUDA driver API function of that name, whose C signature
        // (`cuda.h`) is the function-pointer type given here. Data and
        // function pointers have the same size and representation on this
        // target (Linux x86-64), and `address` is non-null.
        unsafe { core::mem::transmute::<*mut c_void, $ty>(address) }
    }};
}

/// Turns a `CUresult` into a `Result`.
fn check(call: &'static str, code: CuResult) -> Result<(), Error> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::Cuda { call, code })
    }
}

impl CudaContext {
    /// Creates a context on the GPU with the given CUDA ordinal (0 is the
    /// first GPU).
    ///
    /// # Errors
    ///
    /// - [`Error::NoCuda`]: `libcuda.so.1` could not be opened.
    /// - [`Error::MissingSymbol`]: it lacks a CUDA driver API function.
    /// - [`Error::Cuda`]: a CUDA call failed; `code` is the `CUresult`.
    pub fn create(ordinal: u32) -> Result<Self, Error> {
        let lib = Library::open(LIBRARY).map_err(|e| match e {
            OpenError::Unsupported(reason) => Error::Unsupported { reason },
            OpenError::Failed(detail) => Error::NoCuda {
                library: LIBRARY.to_string_lossy().into_owned(),
                detail,
            },
        })?;

        let init = cuda_fn!(
            &lib,
            c"cuInit",
            "cuInit",
            unsafe extern "C" fn(c_uint) -> CuResult
        );
        let device_get = cuda_fn!(
            &lib,
            c"cuDeviceGet",
            "cuDeviceGet",
            unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult
        );
        let ctx_create = cuda_fn!(
            &lib,
            c"cuCtxCreate_v2",
            "cuCtxCreate_v2",
            unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult
        );
        let api = Api {
            device_get_name: cuda_fn!(
                &lib,
                c"cuDeviceGetName",
                "cuDeviceGetName",
                unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult
            ),
            ctx_destroy: cuda_fn!(
                &lib,
                c"cuCtxDestroy_v2",
                "cuCtxDestroy_v2",
                unsafe extern "C" fn(CuContext) -> CuResult
            ),
            ctx_push: cuda_fn!(
                &lib,
                c"cuCtxPushCurrent_v2",
                "cuCtxPushCurrent_v2",
                unsafe extern "C" fn(CuContext) -> CuResult
            ),
            ctx_pop: cuda_fn!(
                &lib,
                c"cuCtxPopCurrent_v2",
                "cuCtxPopCurrent_v2",
                unsafe extern "C" fn(*mut CuContext) -> CuResult
            ),
        };

        // SAFETY: `cuInit(0)` takes the flags by value (0 is the only valid
        // value) and may be called more than once per process.
        check("cuInit", unsafe { init(0) })?;

        let ordinal = c_int::try_from(ordinal).map_err(|_| Error::Cuda {
            call: "cuDeviceGet",
            // CUDA_ERROR_INVALID_DEVICE: no device has an ordinal that large.
            code: 101,
        })?;
        let mut device: CuDevice = 0;
        // SAFETY: writes one `CUdevice` through a pointer to a live local.
        check("cuDeviceGet", unsafe { device_get(&mut device, ordinal) })?;

        let mut context: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local;
        // flags 0 is the default scheduling policy; `device` came from
        // `cuDeviceGet`.
        check("cuCtxCreate_v2", unsafe {
            ctx_create(&mut context, 0, device)
        })?;
        let context = NonNull::new(context).ok_or(Error::Cuda {
            call: "cuCtxCreate_v2",
            // CUDA_ERROR_INVALID_CONTEXT: success was reported with no context.
            code: 201,
        })?;
        let this = Self {
            context,
            device,
            api,
            _library: lib,
        };

        // `cuCtxCreate` leaves the new context current on this thread. Pop
        // it, so that it is only ever current inside `with_current`. If the
        // pop fails, `this` drops and destroys the context.
        let mut popped: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local;
        // the context stack of this thread is non-empty (created just above).
        check("cuCtxPopCurrent_v2", unsafe {
            (this.api.ctx_pop)(&mut popped)
        })?;
        Ok(this)
    }

    /// The GPU's name as CUDA reports it, such as
    /// `NVIDIA GeForce RTX 4060 Laptop GPU`.
    ///
    /// # Errors
    ///
    /// [`Error::Cuda`] if the driver call fails.
    pub fn device_name(&self) -> Result<String, Error> {
        let mut name = [0 as c_char; 256];
        // SAFETY: the function writes at most `len` bytes, NUL included, into
        // the buffer; `len` is the buffer's real length minus one, so the
        // last byte stays the zero it was initialised with.
        let code = unsafe {
            (self.api.device_get_name)(name.as_mut_ptr(), (name.len() - 1) as c_int, self.device)
        };
        check("cuDeviceGetName", code)?;
        // SAFETY: the buffer is NUL-terminated within its length (see above)
        // and lives for the whole borrow.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) };
        Ok(name.to_string_lossy().into_owned())
    }

    /// The raw `CUcontext`, as NVENC wants it in `device`.
    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.context.as_ptr()
    }

    /// Runs `f` with this context current on the calling thread, and restores
    /// the thread's previous context afterwards.
    pub(crate) fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T, Error> {
        // SAFETY: `self.context` is a live context (destroyed only in `drop`).
        check("cuCtxPushCurrent_v2", unsafe {
            (self.api.ctx_push)(self.context.as_ptr())
        })?;
        let value = f();
        let mut popped: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local;
        // this thread's context stack has the context pushed above on top.
        check("cuCtxPopCurrent_v2", unsafe {
            (self.api.ctx_pop)(&mut popped)
        })?;
        Ok(value)
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: `self.context` came from `cuCtxCreate_v2`, is destroyed
        // only here, and `libcuda` is still mapped (`_library` drops after
        // this body). A failure cannot be reported from `drop` and leaves
        // nothing to clean up on our side.
        unsafe {
            (self.api.ctx_destroy)(self.context.as_ptr());
        }
    }
}

impl core::fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaContext")
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}
