//! A CUDA context and device memory, through the CUDA driver library loaded
//! at run time (`libcuda.so.1` on Linux, `nvcuda.dll` from `System32` on
//! Windows). No CUDA toolkit and no header is needed to build.
//!
//! This is the slice of the CUDA driver API that NVDEC output needs:
//! initialise, pick a device, create a context, make it current around a
//! call, allocate pitched device memory, copy rows out of it, free it,
//! destroy the context. It follows `rusty_nvenc`'s module of the same name.
//!
//! All `unsafe` here is calls into `libcuda` through function pointers
//! resolved by name. The signatures are the CUDA driver API's (`cuda.h`). The
//! one struct that crosses (`CUDA_MEMCPY2D`) is proven against the C header
//! in `abi::layout`.
//!
//! # Threads
//!
//! A CUDA context is not owned by a thread. Each thread has a stack of
//! current contexts; a context may be current on several threads at once, and
//! the driver API is thread-safe. This module never leaves a context current:
//! every public call that needs it pushes it once
//! ([`CudaContext::make_current`]) and pops it again when the guard drops, also
//! on unwind. What it calls takes the proof of that, a [`Current`].

use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;
use std::sync::Arc;

use crate::abi::{self, CUdeviceptr, CUresult, Zeroed, CUDA_MEMCPY2D};
use crate::loader::{Library, OpenError};
use crate::{Error, Wait};

/// `CUdevice`.
type CuDevice = c_int;
/// `CUcontext`.
type CuContext = *mut c_void;

/// The CUDA driver library's name.
const LIBRARY: &CStr = if cfg!(target_os = "windows") {
    c"nvcuda.dll"
} else {
    c"libcuda.so.1"
};
/// [`LIBRARY`], for messages.
const LIBRARY_NAME: &str = if cfg!(target_os = "windows") {
    "nvcuda.dll"
} else {
    "libcuda.so.1"
};

/// CUDA 12.1, the version of the drivers that NVDEC API 12.1 asks for
/// (530.41.03 on Linux, 531.61 on Windows). A few releases just before those
/// have it too and are let through.
const MIN_CUDA_VERSION: c_int = 12010;

/// `CUDA_ERROR_INVALID_VALUE`.
const INVALID_VALUE: c_int = 1;
/// `CUDA_ERROR_UNKNOWN`: success was reported with no usable result.
const UNKNOWN: c_int = 999;

/// The CUDA driver entry points that make a context.
struct Start {
    init: unsafe extern "system" fn(c_uint) -> CUresult,
    driver_get_version: unsafe extern "system" fn(*mut c_int) -> CUresult,
    device_get: unsafe extern "system" fn(*mut CuDevice, c_int) -> CUresult,
    ctx_create: unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CUresult,
}

/// The CUDA driver entry points this module calls after creation.
struct Api {
    device_get_name: unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CUresult,
    ctx_destroy: unsafe extern "system" fn(CuContext) -> CUresult,
    ctx_push: unsafe extern "system" fn(CuContext) -> CUresult,
    ctx_pop: unsafe extern "system" fn(*mut CuContext) -> CUresult,
    #[cfg(feature = "fault-injection")]
    ctx_get_current: unsafe extern "system" fn(*mut CuContext) -> CUresult,
    ctx_synchronize: unsafe extern "system" fn() -> CUresult,
    mem_alloc_pitch:
        unsafe extern "system" fn(*mut CUdeviceptr, *mut usize, usize, usize, c_uint) -> CUresult,
    mem_free: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    memcpy_2d: unsafe extern "system" fn(*const CUDA_MEMCPY2D) -> CUresult,
    mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
}

/// A CUDA context on one GPU. Destroyed on drop.
///
/// The context is never left current on a thread: it is pushed around each
/// use and popped afterwards. It is `Send` and `Sync`, so one context can be
/// shared by decoders on several threads.
///
/// On Windows, creating one makes the whole process use the NVIDIA GPU from
/// then on, also for Direct3D; see the crate's README.
pub struct CudaContext {
    context: NonNull<c_void>,
    device: CuDevice,
    driver_version: i32,
    api: Api,
    /// Keeps `libcuda` mapped. Declared last so it drops last: `api` points
    /// into it, and `Drop for CudaContext` runs before any field drops.
    _library: Library,
}

// SAFETY: the fields are a context handle, a device ordinal, function
// pointers into `libcuda` and the library handle. None is tied to the thread
// that made it: the CUDA driver API may be called from any thread, a context
// is made current per thread by push/pop (which every use here does, balanced,
// through `CurrentGuard`), and `cuCtxDestroy` may run on any thread. Closing
// the library is thread-safe.
unsafe impl Send for CudaContext {}
// SAFETY: every `&self` method either reads immutable fields or calls a CUDA
// driver function, and the CUDA driver API is thread-safe: a context may be
// current on, and used from, several threads at once. No `&self` method
// mutates Rust-side state.
unsafe impl Sync for CudaContext {}

/// Resolves one CUDA driver API function to a typed function pointer.
macro_rules! cuda_fn {
    ($lib:expr, $symbol:expr, $plain:expr, $ty:ty) => {{
        let address = $lib.symbol($symbol).ok_or(Error::MissingSymbol {
            library: LIBRARY_NAME,
            symbol: $plain,
        })?;
        // SAFETY: the library is the NVIDIA CUDA driver, found under its
        // well-known name (in `System32` only on Windows): the trust the
        // whole crate rests on. The symbol is therefore the CUDA driver API
        // function of that name, whose C signature (`cuda.h`) is the
        // function-pointer type given here. Data and function pointers have
        // the same size and representation on these targets (Linux and
        // Windows x86-64). `CUDAAPI` is `__stdcall` on Windows, which on
        // x86-64 is the one C convention, as on Linux: `extern "system"`.
        unsafe { core::mem::transmute::<*mut c_void, $ty>(address.as_ptr()) }
    }};
}

/// Turns a `CUresult` into a `Result`.
fn check(call: &'static str, code: CUresult) -> Result<(), Error> {
    if code == abi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Cuda { call, code })
    }
}

impl Start {
    /// Initialises CUDA, checks the driver's version and creates a context,
    /// which is then current on this thread. Returns it with its device and
    /// the version.
    fn run(&self, ordinal: u32, wait: Wait) -> Result<(NonNull<c_void>, CuDevice, c_int), Error> {
        // SAFETY: `cuInit(0)` takes the flags by value (0 is the only valid
        // value) and may be called more than once per process.
        check("cuInit", unsafe { (self.init)(0) })?;
        let mut driver_version = 0;
        // SAFETY: writes one `int` through a pointer to a live local.
        check("cuDriverGetVersion", unsafe {
            (self.driver_get_version)(&mut driver_version)
        })?;

        // Before the context: on Windows that moves the whole process to the
        // NVIDIA GPU.
        if driver_version < MIN_CUDA_VERSION {
            return Err(Error::DriverTooOld {
                have: driver_version,
                need: MIN_CUDA_VERSION,
            });
        }

        let ordinal = c_int::try_from(ordinal).map_err(|_| Error::Cuda {
            call: "cuDeviceGet",
            // CUDA_ERROR_INVALID_DEVICE: no device has an ordinal that large.
            code: 101,
        })?;
        let mut device: CuDevice = 0;
        // SAFETY: writes one `CUdevice` through a pointer to a live local.
        check("cuDeviceGet", unsafe {
            (self.device_get)(&mut device, ordinal)
        })?;

        // `CU_CTX_SCHED_AUTO`, `_SPIN`, `_YIELD` and `_BLOCKING_SYNC`.
        let flags: c_uint = match wait {
            Wait::Auto => 0,
            Wait::Spin => 1,
            Wait::Yield => 2,
            Wait::Block => 4,
        };
        let mut context: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local;
        // `flags` is one of the scheduling policies above; `device` came from
        // `cuDeviceGet`.
        check("cuCtxCreate_v2", unsafe {
            (self.ctx_create)(&mut context, flags, device)
        })?;
        let context = NonNull::new(context).ok_or(Error::Cuda {
            call: "cuCtxCreate_v2",
            code: UNKNOWN,
        })?;
        Ok((context, device, driver_version))
    }
}

impl CudaContext {
    /// Creates a context on the GPU with the given CUDA ordinal (0 is the
    /// first GPU).
    ///
    /// # Errors
    ///
    /// - [`Error::NoCuda`]: the CUDA driver library could not be opened.
    /// - [`Error::MissingSymbol`]: it lacks a CUDA driver API function.
    /// - [`Error::DriverTooOld`]: the driver does not support CUDA 12.1. No
    ///   context has been created then.
    /// - [`Error::Cuda`]: a CUDA call failed; `code` is the `CUresult` (101
    ///   when there is no GPU with that ordinal).
    pub fn create(ordinal: u32) -> Result<Self, Error> {
        Self::create_waiting(ordinal, Wait::Auto)
    }

    /// As [`CudaContext::create`], with a choice of how threads wait for the
    /// GPU in this context.
    ///
    /// # Errors
    ///
    /// As [`CudaContext::create`].
    pub fn create_waiting(ordinal: u32, wait: Wait) -> Result<Self, Error> {
        let lib = Library::open(LIBRARY).map_err(|e| match e {
            OpenError::Unsupported(reason) => Error::Unsupported { reason },
            OpenError::Failed(detail) => Error::NoCuda {
                library: LIBRARY_NAME,
                detail,
            },
        })?;

        let start = Start {
            init: cuda_fn!(
                lib,
                c"cuInit",
                "cuInit",
                unsafe extern "system" fn(c_uint) -> CUresult
            ),
            driver_get_version: cuda_fn!(
                lib,
                c"cuDriverGetVersion",
                "cuDriverGetVersion",
                unsafe extern "system" fn(*mut c_int) -> CUresult
            ),
            device_get: cuda_fn!(
                lib,
                c"cuDeviceGet",
                "cuDeviceGet",
                unsafe extern "system" fn(*mut CuDevice, c_int) -> CUresult
            ),
            ctx_create: cuda_fn!(
                lib,
                c"cuCtxCreate_v2",
                "cuCtxCreate_v2",
                unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CUresult
            ),
        };
        let api = Api {
            device_get_name: cuda_fn!(
                lib,
                c"cuDeviceGetName",
                "cuDeviceGetName",
                unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CUresult
            ),
            ctx_destroy: cuda_fn!(
                lib,
                c"cuCtxDestroy_v2",
                "cuCtxDestroy_v2",
                unsafe extern "system" fn(CuContext) -> CUresult
            ),
            ctx_push: cuda_fn!(
                lib,
                c"cuCtxPushCurrent_v2",
                "cuCtxPushCurrent_v2",
                unsafe extern "system" fn(CuContext) -> CUresult
            ),
            ctx_pop: cuda_fn!(
                lib,
                c"cuCtxPopCurrent_v2",
                "cuCtxPopCurrent_v2",
                unsafe extern "system" fn(*mut CuContext) -> CUresult
            ),
            #[cfg(feature = "fault-injection")]
            ctx_get_current: cuda_fn!(
                lib,
                c"cuCtxGetCurrent",
                "cuCtxGetCurrent",
                unsafe extern "system" fn(*mut CuContext) -> CUresult
            ),
            ctx_synchronize: cuda_fn!(
                lib,
                c"cuCtxSynchronize",
                "cuCtxSynchronize",
                unsafe extern "system" fn() -> CUresult
            ),
            mem_alloc_pitch: cuda_fn!(
                lib,
                c"cuMemAllocPitch_v2",
                "cuMemAllocPitch_v2",
                unsafe extern "system" fn(
                    *mut CUdeviceptr,
                    *mut usize,
                    usize,
                    usize,
                    c_uint,
                ) -> CUresult
            ),
            mem_free: cuda_fn!(
                lib,
                c"cuMemFree_v2",
                "cuMemFree_v2",
                unsafe extern "system" fn(CUdeviceptr) -> CUresult
            ),
            memcpy_2d: cuda_fn!(
                lib,
                c"cuMemcpy2D_v2",
                "cuMemcpy2D_v2",
                unsafe extern "system" fn(*const CUDA_MEMCPY2D) -> CUresult
            ),
            mem_get_info: cuda_fn!(
                lib,
                c"cuMemGetInfo_v2",
                "cuMemGetInfo_v2",
                unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult
            ),
        };

        let (context, device, driver_version) = start.run(ordinal, wait)?;
        let this = Self {
            context,
            device,
            driver_version,
            api,
            _library: lib,
        };

        // `cuCtxCreate` leaves the new context current on this thread. Pop
        // it, so that it is only ever current inside a `CurrentGuard`. If the
        // pop fails, `this` drops and destroys the context.
        let mut popped: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local;
        // the context stack of this thread is non-empty (created just above).
        check("cuCtxPopCurrent_v2", unsafe {
            (this.api.ctx_pop)(&mut popped)
        })?;
        Ok(this)
    }

    /// The GPU's name as CUDA reports it.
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

    /// The newest CUDA version the installed driver supports, as
    /// `major * 1000 + minor * 10` (12010 is CUDA 12.1).
    #[must_use]
    pub fn driver_version(&self) -> i32 {
        self.driver_version
    }

    /// Free and total memory on the GPU, in bytes (`cuMemGetInfo`). The
    /// numbers cover the whole device, other processes included.
    ///
    /// # Errors
    ///
    /// [`Error::Cuda`] if the driver call fails.
    pub fn memory_info(&self) -> Result<(usize, usize), Error> {
        let _current = self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: writes one `size_t` through each pointer, both to live
        // locals; the context is current (guard above).
        check("cuMemGetInfo_v2", unsafe {
            (self.api.mem_get_info)(&mut free, &mut total)
        })?;
        Ok((free, total))
    }

    /// The raw `CUcontext`, for handing to another CUDA user in this process.
    /// It is valid for as long as this `CudaContext` lives; do not destroy it.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.context.as_ptr()
    }

    /// Makes this context current on the calling thread until the guard
    /// drops, which restores the thread's previous context.
    pub(crate) fn make_current(&self) -> Result<CurrentGuard<'_>, Error> {
        // SAFETY: `self.context` is a live context (destroyed only in `drop`).
        check("cuCtxPushCurrent_v2", unsafe {
            (self.api.ctx_push)(self.context.as_ptr())
        })?;
        Ok(CurrentGuard {
            cuda: self,
            _not_send: PhantomData,
        })
    }

    /// Whether it is current on this thread. For the tests.
    #[cfg(feature = "fault-injection")]
    pub(crate) fn is_current(&self) -> bool {
        let mut current: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local.
        let code = unsafe { (self.api.ctx_get_current)(&mut current) };
        code == abi::CUDA_SUCCESS && current == self.context.as_ptr()
    }

    /// Allocates device memory for `rows` rows of `width_bytes` bytes. The
    /// driver chooses the row pitch (at least `width_bytes`).
    pub(crate) fn alloc_pitched(
        self: &Arc<Self>,
        _now: Current<'_>,
        width_bytes: usize,
        rows: usize,
    ) -> Result<DeviceBuffer, Error> {
        if width_bytes == 0 || rows == 0 {
            return Err(Error::Cuda {
                call: "cuMemAllocPitch_v2",
                code: INVALID_VALUE,
            });
        }
        let (mut ptr, mut pitch): (CUdeviceptr, usize) = (0, 0);
        // SAFETY: writes one `CUdeviceptr` and one `size_t` through pointers
        // to live locals; the sizes are by value; 16 is a valid element size;
        // the context is current (`_now`).
        check("cuMemAllocPitch_v2", unsafe {
            (self.api.mem_alloc_pitch)(&mut ptr, &mut pitch, width_bytes, rows, 16)
        })?;
        let buffer = DeviceBuffer {
            cuda: Arc::clone(self),
            ptr,
            pitch,
            width_bytes,
            rows,
        };
        if ptr == 0 || pitch < width_bytes {
            // Dropping `buffer` frees whatever was handed out.
            return Err(Error::Cuda {
                call: "cuMemAllocPitch_v2",
                code: UNKNOWN,
            });
        }
        Ok(buffer)
    }

    /// Copies `rows` rows of `width_bytes` bytes from device memory into
    /// `dst`, whose rows are `dst_pitch` bytes apart. Returns when the copy
    /// is complete; if it succeeds, those bytes are initialised.
    ///
    /// # Safety
    ///
    /// `src` must be the address of live device memory of this context, with
    /// `rows` rows of at least `width_bytes` readable bytes `src_pitch`
    /// apart.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn copy_to_host(
        &self,
        _now: Current<'_>,
        src: CUdeviceptr,
        src_pitch: usize,
        dst: &mut [MaybeUninit<u8>],
        dst_pitch: usize,
        width_bytes: usize,
        rows: usize,
    ) -> Result<(), Error> {
        match bytes_spanned(dst_pitch, width_bytes, rows) {
            Some(needed) if dst.len() >= needed => {}
            _ => {
                return Err(Error::InvalidCall {
                    reason: "the destination is too small for the frame",
                })
            }
        }
        let mut copy = CUDA_MEMCPY2D::ZERO;
        copy.srcMemoryType = abi::CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = src;
        copy.srcPitch = src_pitch;
        copy.dstMemoryType = abi::CU_MEMORYTYPE_HOST;
        copy.dstHost = dst.as_mut_ptr().cast();
        copy.dstPitch = dst_pitch;
        copy.WidthInBytes = width_bytes;
        copy.Height = rows;
        // SAFETY: `copy` has the layout `cuMemcpy2D` expects (proven in
        // `abi::layout`). The source is readable by this function's contract.
        // The driver writes `rows` rows of `width_bytes` bytes, `dst_pitch`
        // apart, into `dst`: the last byte is inside the slice (checked
        // above), which stays mutably borrowed for the whole synchronous
        // call. The context is current (`_now`).
        check("cuMemcpy2D_v2", unsafe { (self.api.memcpy_2d)(&copy) })
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // SAFETY: `self.context` came from `cuCtxCreate`, is destroyed only
        // here, and `libcuda` is still mapped (`_library` drops after this
        // body). Nothing can still be using the context: every user borrows
        // it or holds it in an `Arc`. A failure cannot be reported from
        // `drop` and leaves nothing to clean up on our side.
        unsafe {
            (self.api.ctx_destroy)(self.context.as_ptr());
        }
    }
}

impl core::fmt::Debug for CudaContext {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaContext")
            .field("device", &self.device)
            .field("driver_version", &self.driver_version)
            .finish_non_exhaustive()
    }
}

/// Proof that a decoder's context is current on this thread, for the calls
/// that need that. A decoder has one context, and so has everything it owns.
///
/// It is not `Send`: another thread has its own current context.
#[derive(Clone, Copy)]
pub(crate) struct Current<'a>(PhantomData<(&'a (), *mut ())>);

impl Current<'_> {
    /// # Safety
    ///
    /// The decoder's context must be current on this thread for as long as
    /// the proof is used.
    pub(crate) unsafe fn assume() -> Self {
        Self(PhantomData)
    }
}

/// Keeps a [`CudaContext`] current on the thread that made the guard; pops
/// it on drop.
///
/// It is not `Send`: the pop must happen on the thread that pushed.
pub(crate) struct CurrentGuard<'a> {
    cuda: &'a CudaContext,
    _not_send: PhantomData<*mut ()>,
}

impl CurrentGuard<'_> {
    pub(crate) fn proof(&self) -> Current<'_> {
        Current(PhantomData)
    }
}

impl Drop for CurrentGuard<'_> {
    fn drop(&mut self) {
        let mut popped: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local.
        // This runs on the thread that pushed (the guard is not `Send`), and
        // guards nest as scopes do. A failure cannot be reported from `drop`;
        // the next push or driver call reports the broken state.
        unsafe {
            (self.cuda.api.ctx_pop)(&mut popped);
        }
    }
}

/// Pitched device memory: `rows` rows of `width_bytes` usable bytes, `pitch`
/// bytes apart. Freed on drop; it keeps its context alive until then.
pub(crate) struct DeviceBuffer {
    cuda: Arc<CudaContext>,
    ptr: CUdeviceptr,
    pitch: usize,
    width_bytes: usize,
    rows: usize,
}

impl DeviceBuffer {
    /// The device address of the first row.
    pub(crate) fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Bytes from one row to the next.
    pub(crate) fn pitch(&self) -> usize {
        self.pitch
    }

    /// Fills the whole buffer from other device memory of the same context.
    /// Returns when the copy is complete, so the source may be reused.
    ///
    /// # Safety
    ///
    /// `src` must be the address of live device memory of this buffer's
    /// context, with as many rows as the buffer has, each with at least the
    /// buffer's row width of readable bytes, `src_pitch` apart.
    pub(crate) unsafe fn fill_from_device(
        &mut self,
        _now: Current<'_>,
        src: CUdeviceptr,
        src_pitch: usize,
    ) -> Result<(), Error> {
        let mut copy = CUDA_MEMCPY2D::ZERO;
        copy.srcMemoryType = abi::CU_MEMORYTYPE_DEVICE;
        copy.srcDevice = src;
        copy.srcPitch = src_pitch;
        copy.dstMemoryType = abi::CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = self.ptr;
        copy.dstPitch = self.pitch;
        copy.WidthInBytes = self.width_bytes;
        copy.Height = self.rows;
        // SAFETY: `copy` has the layout `cuMemcpy2D` expects (proven in
        // `abi::layout`). The source is readable by this function's contract;
        // the destination is exactly this buffer's rows. The context is
        // current (`_now`).
        check("cuMemcpy2D_v2", unsafe { (self.cuda.api.memcpy_2d)(&copy) })?;
        // SAFETY: no arguments; waits for all work of the current context,
        // which is ours. The driver does not wait for a device-to-device
        // copy by itself.
        check("cuCtxSynchronize", unsafe {
            (self.cuda.api.ctx_synchronize)()
        })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        // If the context cannot be made current the free below fails too;
        // neither can be reported from `drop`, and destroying the context
        // releases its memory anyway.
        let _current = self.cuda.make_current();
        // SAFETY: `self.ptr` came from `cuMemAllocPitch_v2` on this context,
        // which `self.cuda` keeps alive, and is freed only here.
        unsafe {
            (self.cuda.api.mem_free)(self.ptr);
        }
    }
}

/// The number of bytes a 2D copy spans: `rows - 1` full pitches plus one
/// row's width. `None` if there is nothing to copy, the pitch is smaller than
/// the width, or the size overflows.
fn bytes_spanned(pitch: usize, width_bytes: usize, rows: usize) -> Option<usize> {
    if pitch < width_bytes || rows == 0 || width_bytes == 0 {
        return None;
    }
    (rows - 1).checked_mul(pitch)?.checked_add(width_bytes)
}

/// A context whose driver is a few functions in this file, for tests without
/// a GPU. Device memory is an address that nothing reads: a copy to the host
/// writes [`fake::FILL`] or [`fake::sample`] into every byte it covers.
#[cfg(test)]
pub(crate) mod fake {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        /// How often the context is current on this thread.
        pub(crate) static DEPTH: Cell<i32> = const { Cell::new(0) };
        /// How often this thread has made it current.
        pub(crate) static PUSHES: Cell<usize> = const { Cell::new(0) };
        /// What the device memory holds, for copies made on this thread:
        /// this everywhere, or [`sample`].
        pub(crate) static FILL: Cell<Option<u8>> = const { Cell::new(None) };
        /// How many copies this thread has made.
        pub(crate) static COPIES: Cell<usize> = const { Cell::new(0) };
        /// The copy that fails: the first is 0.
        pub(crate) static FAIL: Cell<Option<usize>> = const { Cell::new(None) };
    }

    /// What the device memory holds at an address. Never 0.
    pub(crate) fn sample(at: CUdeviceptr) -> u8 {
        (at % 251) as u8 + 1
    }

    unsafe extern "system" fn name(_: *mut c_char, _: c_int, _: CuDevice) -> CUresult {
        0
    }
    unsafe extern "system" fn destroy(_: CuContext) -> CUresult {
        0
    }
    unsafe extern "system" fn push(_: CuContext) -> CUresult {
        DEPTH.set(DEPTH.get() + 1);
        PUSHES.set(PUSHES.get() + 1);
        0
    }
    unsafe extern "system" fn pop(_: *mut CuContext) -> CUresult {
        DEPTH.set(DEPTH.get() - 1);
        0
    }
    #[cfg(feature = "fault-injection")]
    unsafe extern "system" fn get_current(context: *mut CuContext) -> CUresult {
        let current = match DEPTH.get() {
            0 => core::ptr::null_mut(),
            _ => NonNull::dangling().as_ptr(),
        };
        // SAFETY: called by `is_current`, with a pointer to a live local.
        unsafe { *context = current };
        0
    }
    unsafe extern "system" fn synchronize() -> CUresult {
        0
    }
    unsafe extern "system" fn alloc(
        ptr: *mut CUdeviceptr,
        pitch: *mut usize,
        width: usize,
        _: usize,
        _: c_uint,
    ) -> CUresult {
        // SAFETY: called by `alloc_pitched`, with pointers to live locals.
        unsafe { (*ptr, *pitch) = (4096, width) };
        0
    }
    unsafe extern "system" fn free(_: CUdeviceptr) -> CUresult {
        0
    }
    unsafe extern "system" fn copy(copy: *const CUDA_MEMCPY2D) -> CUresult {
        if DEPTH.get() == 0 {
            return 201; // CUDA_ERROR_INVALID_CONTEXT
        }
        let number = COPIES.replace(COPIES.get() + 1);
        if FAIL.get() == Some(number) {
            return UNKNOWN;
        }
        // SAFETY: called by this module, with a pointer to a live local.
        let copy = unsafe { &*copy };
        if copy.dstMemoryType == abi::CU_MEMORYTYPE_HOST {
            for row in 0..copy.Height {
                let from = copy.srcDevice + (row * copy.srcPitch) as u64;
                for x in 0..copy.WidthInBytes {
                    let value = FILL.get().unwrap_or(sample(from + x as u64));
                    // SAFETY: `copy_to_host` has checked that the destination
                    // has `Height` rows of `WidthInBytes`, `dstPitch` apart.
                    unsafe {
                        let to = copy.dstHost.cast::<u8>().add(row * copy.dstPitch + x);
                        to.write(value);
                    }
                }
            }
        }
        0
    }
    unsafe extern "system" fn info(_: *mut usize, _: *mut usize) -> CUresult {
        0
    }

    pub(crate) fn context() -> CudaContext {
        CudaContext {
            context: NonNull::dangling(),
            device: 0,
            driver_version: 13040,
            api: Api {
                device_get_name: name,
                ctx_destroy: destroy,
                ctx_push: push,
                ctx_pop: pop,
                #[cfg(feature = "fault-injection")]
                ctx_get_current: get_current,
                ctx_synchronize: synchronize,
                mem_alloc_pitch: alloc,
                mem_free: free,
                memcpy_2d: copy,
                mem_get_info: info,
            },
            _library: Library::of_the_system(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    thread_local! {
        static VERSION: Cell<c_int> = const { Cell::new(0) };
        static CREATED: Cell<u32> = const { Cell::new(0) };
        static FLAGS: Cell<c_uint> = const { Cell::new(0) };
    }

    /// The version is checked before there is a context, which is made to wait
    /// as was asked.
    #[test]
    fn an_old_driver_is_refused_before_a_context_is_created() {
        unsafe extern "system" fn init(_: c_uint) -> CUresult {
            0
        }
        unsafe extern "system" fn version(version: *mut c_int) -> CUresult {
            // SAFETY: called by `Start::run`, with a pointer to a live local.
            unsafe { *version = VERSION.get() };
            0
        }
        unsafe extern "system" fn device(_: *mut CuDevice, _: c_int) -> CUresult {
            0
        }
        unsafe extern "system" fn create(
            context: *mut CuContext,
            flags: c_uint,
            _: CuDevice,
        ) -> CUresult {
            FLAGS.set(flags);
            CREATED.set(CREATED.get() + 1);
            // SAFETY: called by `Start::run`, with a pointer to a live local.
            unsafe { *context = NonNull::dangling().as_ptr() };
            0
        }
        let start = Start {
            init,
            driver_get_version: version,
            device_get: device,
            ctx_create: create,
        };
        for have in [11080, 12000] {
            VERSION.set(have);
            let need = MIN_CUDA_VERSION;
            assert_eq!(
                start.run(0, Wait::Auto),
                Err(Error::DriverTooOld { have, need })
            );
        }
        assert_eq!(CREATED.get(), 0);
        for version in [12010, 13040] {
            VERSION.set(version);
            let started = start.run(0, Wait::Auto);
            assert_eq!(started.map(|(_, _, v)| v), Ok(version));
        }
        assert_eq!(CREATED.get(), 2);
        let waits = [Wait::Auto, Wait::Spin, Wait::Yield, Wait::Block];
        // The values of `CUctx_flags` in `cuda.h`.
        for (wait, flags) in waits.into_iter().zip([0, 1, 2, 4]) {
            assert!(start.run(0, wait).is_ok());
            assert_eq!(FLAGS.get(), flags, "{wait:?}");
        }
    }

    #[test]
    fn bytes_spanned_counts_the_last_row_unpadded() {
        assert_eq!(bytes_spanned(80, 64, 4), Some(3 * 80 + 64));
        assert_eq!(bytes_spanned(80, 64, 1), Some(64));
        assert_eq!(bytes_spanned(63, 64, 4), None, "pitch below width");
        assert_eq!(bytes_spanned(64, 64, 0), None);
        assert_eq!(bytes_spanned(64, 0, 4), None);
        assert_eq!(bytes_spanned(usize::MAX, 1, 3), None, "overflow");
    }
}
