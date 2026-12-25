//! A CUDA context and device memory, through the CUDA driver library loaded
//! at run time (`libcuda.so.1` on Linux, `nvcuda.dll` from `System32` on
//! Windows). No CUDA toolkit and no header is needed to build.
//!
//! This is the slice of the CUDA driver API that NVENC input needs:
//! initialise, pick a device, create a context, make it current around a
//! call, allocate pitched device memory, copy host rows into it, free it,
//! destroy the context.
//!
//! All `unsafe` here is calls into `libcuda` through function pointers
//! resolved by name. The signatures are the CUDA driver API's (`cuda.h`):
//! `CUresult` and `CUdevice` are `int`, `CUcontext` is an opaque pointer,
//! `CUdeviceptr` is a 64-bit integer. The one struct that crosses
//! (`CUDA_MEMCPY2D`) is proven against the C header in `abi::layout`.
//!
//! # Threads
//!
//! A CUDA context is not owned by a thread. Each thread has a stack of
//! current contexts; a context may be current on several threads at once, and
//! the driver API is thread-safe. This module never leaves a context current:
//! every use pushes it ([`CudaContext::make_current`]) and pops it again when
//! the guard drops, also on unwind. So [`CudaContext`] is `Send` and `Sync`,
//! and it does not matter which thread created it, uses it or drops it.

use core::cell::Cell;
use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use core::marker::PhantomData;
use core::panic::{RefUnwindSafe, UnwindSafe};
use core::ptr::NonNull;
use std::sync::Arc;

use crate::abi::{self, CUdeviceptr, Zeroed, CUDA_MEMCPY2D};
use crate::config::{CudaWait, Sample};
use crate::device::cuda_picture::CudaPicture;
use crate::loader::{Library, OpenError};
use crate::probe::{time, Stage};
use crate::Error;

/// `CUresult`: 0 is `CUDA_SUCCESS`.
type CuResult = c_int;
/// `CUdevice`.
type CuDevice = c_int;
/// `CUcontext`.
type CuContext = *mut c_void;
/// `CUstream`.
pub(crate) type CuStream = *mut c_void;
/// `CUevent`.
type CuEvent = *mut c_void;

/// The CUDA driver library's name on Linux.
#[cfg(not(target_os = "windows"))]
const LIBRARY: &CStr = c"libcuda.so.1";
/// The CUDA driver library's name on Windows (installed by the display
/// driver into `System32`, the only place the loader looks for it).
#[cfg(target_os = "windows")]
const LIBRARY: &CStr = c"nvcuda.dll";

/// The CUDA driver entry points this module calls after creation.
struct Api {
    device_get_name: unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    ctx_get_flags: unsafe extern "system" fn(*mut c_uint) -> CuResult,
    ctx_destroy: unsafe extern "system" fn(CuContext) -> CuResult,
    ctx_push: unsafe extern "system" fn(CuContext) -> CuResult,
    ctx_pop: unsafe extern "system" fn(*mut CuContext) -> CuResult,
    mem_alloc_pitch:
        unsafe extern "system" fn(*mut CUdeviceptr, *mut usize, usize, usize, c_uint) -> CuResult,
    mem_free: unsafe extern "system" fn(CUdeviceptr) -> CuResult,
    memcpy_2d: unsafe extern "system" fn(*const CUDA_MEMCPY2D) -> CuResult,
    mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult,
    mem_host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    mem_free_host: unsafe extern "system" fn(*mut c_void) -> CuResult,
    stream_create: unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult,
    stream_destroy: unsafe extern "system" fn(CuStream) -> CuResult,
    stream_synchronize: unsafe extern "system" fn(CuStream) -> CuResult,
    stream_query: unsafe extern "system" fn(CuStream) -> CuResult,
    memcpy_2d_async: unsafe extern "system" fn(*const CUDA_MEMCPY2D, CuStream) -> CuResult,
}

/// The entry points that order one stream after another. Looked up when they
/// are first needed: only frames in CUDA memory use them.
struct EventApi {
    create: unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult,
    destroy: unsafe extern "system" fn(CuEvent) -> CuResult,
    record: unsafe extern "system" fn(CuEvent, CuStream) -> CuResult,
    synchronize: unsafe extern "system" fn(CuEvent) -> CuResult,
    stream_wait: unsafe extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult,
}

/// A CUDA context on one GPU: one of its own, destroyed on drop
/// ([`create`](Self::create)), or the caller's, which it never destroys
/// ([`from_raw`](Self::from_raw)).
///
/// The context is never left current on a thread: it is pushed around each
/// use and popped afterwards. It is `Send` and `Sync` (a CUDA context may be
/// current on several threads at once and the CUDA driver API is
/// thread-safe), so one context can be shared by encoders on several threads.
pub struct CudaContext {
    context: NonNull<c_void>,
    device: CuDevice,
    /// What keeps a borrowed context alive; `None` for one that is ours to
    /// destroy.
    borrowed: Option<Box<dyn Send + Sync>>,
    api: Api,
    /// Keeps `libcuda` mapped. Declared last so it drops last: `api` points
    /// into it, and `Drop for CudaContext` runs before any field drops.
    library: Library,
}

// SAFETY: the fields are a context handle, a device ordinal, function
// pointers into `libcuda`, the library handle and an owner that is `Send +
// Sync` itself. None is tied to the thread
// that made it: the CUDA driver API may be called from any thread, a context
// is made current per thread by push/pop (which every use here does, balanced,
// through `CurrentGuard`), and `cuCtxDestroy` may run on any thread. `dlclose`
// is thread-safe.
unsafe impl Send for CudaContext {}
// SAFETY: every `&self` method either reads immutable fields or calls a CUDA
// driver function, and the CUDA driver API is thread-safe: a context may be
// current on, and used from, several threads at once. No `&self` method
// mutates Rust-side state.
unsafe impl Sync for CudaContext {}
// A panic cannot leave a context half changed: it is handles that never
// change, and an owner that is kept and dropped, never used.
impl UnwindSafe for CudaContext {}
impl RefUnwindSafe for CudaContext {}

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
        // function pointers have the same size and representation on these
        // targets (Linux and Windows x86-64), and `address` is non-null. The
        // pointer type is `extern "system"`: `CUDAAPI` is `__stdcall` on
        // Windows, which on x86-64 is the one C convention, as on Linux.
        unsafe { core::mem::transmute::<*mut c_void, $ty>(address) }
    }};
}

/// Turns a `CUresult` into a `Result`.
fn check(call: &'static str, code: CuResult) -> Result<(), Error> {
    if code == abi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Cuda { call, code })
    }
}

fn open_library() -> Result<Library, Error> {
    Library::open(LIBRARY).map_err(|e| match e {
        OpenError::Unsupported(reason) => Error::Unsupported { reason },
        OpenError::Failed(detail) => Error::NoCuda {
            library: LIBRARY.to_string_lossy().into_owned(),
            detail,
        },
    })
}

/// Looks up the entry points of [`Api`].
fn load_api(lib: &Library) -> Result<Api, Error> {
    Ok(Api {
        device_get_name: cuda_fn!(
            lib,
            c"cuDeviceGetName",
            "cuDeviceGetName",
            unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult
        ),
        ctx_get_flags: cuda_fn!(
            lib,
            c"cuCtxGetFlags",
            "cuCtxGetFlags",
            unsafe extern "system" fn(*mut c_uint) -> CuResult
        ),
        ctx_destroy: cuda_fn!(
            lib,
            c"cuCtxDestroy_v2",
            "cuCtxDestroy_v2",
            unsafe extern "system" fn(CuContext) -> CuResult
        ),
        ctx_push: cuda_fn!(
            lib,
            c"cuCtxPushCurrent_v2",
            "cuCtxPushCurrent_v2",
            unsafe extern "system" fn(CuContext) -> CuResult
        ),
        ctx_pop: cuda_fn!(
            lib,
            c"cuCtxPopCurrent_v2",
            "cuCtxPopCurrent_v2",
            unsafe extern "system" fn(*mut CuContext) -> CuResult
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
            ) -> CuResult
        ),
        mem_free: cuda_fn!(
            lib,
            c"cuMemFree_v2",
            "cuMemFree_v2",
            unsafe extern "system" fn(CUdeviceptr) -> CuResult
        ),
        memcpy_2d: cuda_fn!(
            lib,
            c"cuMemcpy2D_v2",
            "cuMemcpy2D_v2",
            unsafe extern "system" fn(*const CUDA_MEMCPY2D) -> CuResult
        ),
        mem_get_info: cuda_fn!(
            lib,
            c"cuMemGetInfo_v2",
            "cuMemGetInfo_v2",
            unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult
        ),
        mem_host_alloc: cuda_fn!(
            lib,
            c"cuMemHostAlloc",
            "cuMemHostAlloc",
            unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult
        ),
        mem_free_host: cuda_fn!(
            lib,
            c"cuMemFreeHost",
            "cuMemFreeHost",
            unsafe extern "system" fn(*mut c_void) -> CuResult
        ),
        stream_create: cuda_fn!(
            lib,
            c"cuStreamCreate",
            "cuStreamCreate",
            unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult
        ),
        stream_destroy: cuda_fn!(
            lib,
            c"cuStreamDestroy_v2",
            "cuStreamDestroy_v2",
            unsafe extern "system" fn(CuStream) -> CuResult
        ),
        stream_synchronize: cuda_fn!(
            lib,
            c"cuStreamSynchronize",
            "cuStreamSynchronize",
            unsafe extern "system" fn(CuStream) -> CuResult
        ),
        stream_query: cuda_fn!(
            lib,
            c"cuStreamQuery",
            "cuStreamQuery",
            unsafe extern "system" fn(CuStream) -> CuResult
        ),
        memcpy_2d_async: cuda_fn!(
            lib,
            c"cuMemcpy2DAsync_v2",
            "cuMemcpy2DAsync_v2",
            unsafe extern "system" fn(*const CUDA_MEMCPY2D, CuStream) -> CuResult
        ),
    })
}

/// Looks up the entry points of [`EventApi`].
fn load_events(lib: &Library) -> Result<EventApi, Error> {
    Ok(EventApi {
        create: cuda_fn!(
            lib,
            c"cuEventCreate",
            "cuEventCreate",
            unsafe extern "system" fn(*mut CuEvent, c_uint) -> CuResult
        ),
        destroy: cuda_fn!(
            lib,
            c"cuEventDestroy_v2",
            "cuEventDestroy_v2",
            unsafe extern "system" fn(CuEvent) -> CuResult
        ),
        record: cuda_fn!(
            lib,
            c"cuEventRecord",
            "cuEventRecord",
            unsafe extern "system" fn(CuEvent, CuStream) -> CuResult
        ),
        synchronize: cuda_fn!(
            lib,
            c"cuEventSynchronize",
            "cuEventSynchronize",
            unsafe extern "system" fn(CuEvent) -> CuResult
        ),
        stream_wait: cuda_fn!(
            lib,
            c"cuStreamWaitEvent",
            "cuStreamWaitEvent",
            unsafe extern "system" fn(CuStream, CuEvent, c_uint) -> CuResult
        ),
    })
}

impl CudaContext {
    /// Creates a context on the GPU with the given CUDA ordinal (0 is the
    /// first GPU).
    ///
    /// # Errors
    ///
    /// - [`Error::NoCuda`]: the CUDA driver library (`libcuda.so.1`,
    ///   `nvcuda.dll`) could not be opened.
    /// - [`Error::MissingSymbol`]: it lacks a CUDA driver API function.
    /// - [`Error::Cuda`]: a CUDA call failed; `code` is the `CUresult`.
    pub fn create(ordinal: u32) -> Result<Self, Error> {
        Self::create_with(ordinal, CudaWait::Auto)
    }

    /// [`CudaContext::create`] with a choice of what threads do while CUDA
    /// makes them wait for the GPU. It holds for every session opened on the
    /// context.
    ///
    /// # Errors
    ///
    /// As [`CudaContext::create`].
    pub fn create_with(ordinal: u32, wait: CudaWait) -> Result<Self, Error> {
        let lib = open_library()?;

        let init = cuda_fn!(
            &lib,
            c"cuInit",
            "cuInit",
            unsafe extern "system" fn(c_uint) -> CuResult
        );
        let device_get = cuda_fn!(
            &lib,
            c"cuDeviceGet",
            "cuDeviceGet",
            unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult
        );
        let ctx_create = cuda_fn!(
            &lib,
            c"cuCtxCreate_v2",
            "cuCtxCreate_v2",
            unsafe extern "system" fn(*mut CuContext, c_uint, CuDevice) -> CuResult
        );
        let api = load_api(&lib)?;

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
        // the flags are one of `cuda.h`'s scheduling policies (0 is the
        // default one); `device` came from `cuDeviceGet`.
        check("cuCtxCreate_v2", unsafe {
            ctx_create(&mut context, wait.to_flag(), device)
        })?;
        let context = NonNull::new(context).ok_or(Error::Cuda {
            call: "cuCtxCreate_v2",
            // CUDA_ERROR_INVALID_CONTEXT: success was reported with no context.
            code: 201,
        })?;
        let this = Self {
            context,
            device,
            borrowed: None,
            api,
            library: lib,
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

    /// Wraps a context that exists already: a decoder's, or the one a CUDA
    /// program works in. Encoders on it
    /// ([`Encoder::with_cuda`](crate::Encoder::with_cuda)) can take pictures in
    /// its memory without a trip through the CPU.
    ///
    /// The context is never destroyed here, and never left current on a
    /// thread. `owner` is anything that keeps it alive for as long as it lives,
    /// such as an `Arc` of the decoder; it is dropped with this object, after
    /// the last use of the context. Pass `()` to see to it yourself.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidCall`]: `context` is null.
    /// - Those of [`create`](Self::create); [`Error::Cuda`] also if the driver
    ///   does not take the context.
    ///
    /// # Safety
    ///
    /// `context` must be null or a live `CUcontext`, and stay live until this
    /// object is dropped. Encoders, pinned buffers and sessions made from it
    /// hold it in an `Arc`, so that is when the last of them is gone.
    pub unsafe fn from_raw(
        context: *mut c_void,
        owner: impl Send + Sync + 'static,
    ) -> Result<Self, Error> {
        let context = NonNull::new(context).ok_or(Error::InvalidCall {
            reason: "the CUDA context is null",
        })?;
        let lib = open_library()?;
        let ctx_get_device = cuda_fn!(
            &lib,
            c"cuCtxGetDevice",
            "cuCtxGetDevice",
            unsafe extern "system" fn(*mut CuDevice) -> CuResult
        );
        let mut this = Self {
            context,
            device: 0,
            borrowed: Some(Box::new(owner)),
            api: load_api(&lib)?,
            library: lib,
        };
        let mut device: CuDevice = 0;
        {
            let _current = this.make_current()?;
            // SAFETY: writes one `CUdevice` through a pointer to a live local;
            // a context is current (guard above).
            check("cuCtxGetDevice", unsafe { ctx_get_device(&mut device) })?;
        }
        this.device = device;
        Ok(this)
    }

    /// The `CUcontext`, valid while `self` lives. To make pictures the encoder
    /// can take in it ([`CudaPicture`](crate::CudaPicture)), or to give it to a
    /// decoder.
    #[must_use]
    pub fn as_raw(&self) -> *mut c_void {
        self.as_ptr()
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

    /// What threads do while CUDA makes them wait on this context, as the
    /// driver reports it (`cuCtxGetFlags`).
    ///
    /// # Errors
    ///
    /// [`Error::Cuda`] if the driver call fails.
    pub fn wait_policy(&self) -> Result<CudaWait, Error> {
        let _current = self.make_current()?;
        let mut flags: c_uint = 0;
        // SAFETY: writes one `unsigned int` through a pointer to a live
        // local; the context it asks about is current (guard above).
        check("cuCtxGetFlags", unsafe {
            (self.api.ctx_get_flags)(&mut flags)
        })?;
        CudaWait::from_flags(flags).ok_or(Error::Cuda {
            call: "cuCtxGetFlags",
            // CUDA_ERROR_UNKNOWN: a policy this crate does not know.
            code: 999,
        })
    }

    /// An error if the driver says that the context is broken. It asks for the
    /// state of the default stream, which waits for nothing and fails on a
    /// context that is gone or has had a fatal error. Whether it notices a GPU
    /// that was removed or reset has not been tried.
    pub(crate) fn check_alive(&self) -> Result<(), Error> {
        /// `CUDA_ERROR_NOT_READY`: work is queued, nothing is wrong.
        const NOT_READY: CuResult = 600;
        let _current = self.make_current()?;
        // SAFETY: the null handle is the default stream of the context that is
        // current (guard above); the call only reads its state.
        let code = unsafe { (self.api.stream_query)(core::ptr::null_mut()) };
        if code == NOT_READY {
            return Ok(());
        }
        check("cuStreamQuery", code)
    }

    /// Free and total memory on the GPU, in bytes, as the driver reports
    /// them (`cuMemGetInfo`). The numbers cover the whole device, other
    /// processes included.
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

    /// The raw `CUcontext`, as NVENC wants it in `device`.
    pub(crate) fn as_ptr(&self) -> *mut c_void {
        self.context.as_ptr()
    }

    /// Makes this context current on the calling thread until the guard
    /// drops, which restores the thread's previous context.
    ///
    /// Inside another guard of the same context on the same thread it is
    /// free: the context is already on top of the thread's stack (guards
    /// nest as scopes do), so nothing is pushed and the inner guard pops
    /// nothing. That lets one guard around a whole frame stand for the
    /// guards of every call made inside it.
    pub(crate) fn make_current(&self) -> Result<CurrentGuard<'_>, Error> {
        let context = self.context.as_ptr();
        if PUSHED.with(Cell::get) == context {
            return Ok(CurrentGuard {
                cuda: self,
                previous: None,
                _not_send: PhantomData,
            });
        }
        // SAFETY: `self.context` is a live context: destroyed only in `drop`,
        // or the caller's, who promised it (`from_raw`).
        let code = time(Stage::ContextPush, || unsafe {
            (self.api.ctx_push)(context)
        });
        check("cuCtxPushCurrent_v2", code)?;
        Ok(CurrentGuard {
            cuda: self,
            previous: Some(PUSHED.with(|pushed| pushed.replace(context))),
            _not_send: PhantomData,
        })
    }

    /// Allocates device memory for `rows` rows of `width_bytes` bytes. The
    /// driver chooses the row pitch (at least `width_bytes`).
    pub(crate) fn alloc_pitched(
        &self,
        width_bytes: usize,
        rows: usize,
    ) -> Result<DeviceBuffer<'_>, Error> {
        if width_bytes == 0 || rows == 0 {
            // CUDA_ERROR_INVALID_VALUE: the driver would say the same.
            return Err(Error::Cuda {
                call: "cuMemAllocPitch_v2",
                code: 1,
            });
        }
        let _current = self.make_current()?;
        let (mut ptr, mut pitch): (CUdeviceptr, usize) = (0, 0);
        // SAFETY: writes one `CUdeviceptr` and one `size_t` through pointers
        // to live locals; the sizes are by value; 16 is a valid element size
        // (the largest the API accepts, giving the strictest alignment); the
        // context is current (guard above).
        check("cuMemAllocPitch_v2", unsafe {
            (self.api.mem_alloc_pitch)(&mut ptr, &mut pitch, width_bytes, rows, 16)
        })?;
        let buffer = DeviceBuffer {
            cuda: self,
            ptr,
            pitch,
            width_bytes,
            rows,
        };
        if ptr == 0 || pitch < width_bytes {
            // Success with no usable buffer. Dropping `buffer` frees
            // whatever was handed out.
            return Err(Error::Cuda {
                call: "cuMemAllocPitch_v2",
                // CUDA_ERROR_UNKNOWN
                code: 999,
            });
        }
        Ok(buffer)
    }
}

impl CudaContext {
    /// Allocates `len` samples of page-locked ("pinned") host memory, zeroed.
    /// The GPU copies from it by DMA, without the staging copy the driver
    /// makes for ordinary (pageable) memory.
    pub(crate) fn alloc_pinned<S: Sample>(
        self: &Arc<Self>,
        len: usize,
    ) -> Result<PinnedBuffer<S>, Error> {
        let bytes = len
            .checked_mul(core::mem::size_of::<S>())
            .filter(|&b| b > 0 && isize::try_from(b).is_ok())
            .ok_or(Error::Cuda {
                call: "cuMemHostAlloc",
                // CUDA_ERROR_INVALID_VALUE
                code: 1,
            })?;
        let _current = self.make_current()?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: writes one pointer through a pointer to a live local; the
        // size is by value and non-zero; flag 1 is CU_MEMHOSTALLOC_PORTABLE
        // (pinned for every context, so any encoder's upload takes the DMA
        // path); the context is current (guard above).
        check("cuMemHostAlloc", unsafe {
            (self.api.mem_host_alloc)(&mut ptr, bytes, 1)
        })?;
        let Some(ptr) = NonNull::new(ptr.cast::<S>()) else {
            return Err(Error::Cuda {
                call: "cuMemHostAlloc",
                // CUDA_ERROR_OUT_OF_MEMORY: success with no memory.
                code: 2,
            });
        };
        // Owned from here: dropping `buffer` frees the memory.
        let buffer = PinnedBuffer {
            ptr,
            len,
            cuda: Arc::clone(self),
        };
        // SAFETY: `ptr` points at `bytes` writable bytes just allocated and
        // owned by nobody else; page-locked host memory is ordinary CPU
        // memory, aligned to a page (so to any `Sample`). Zeroing it makes
        // every sample initialised before a slice is ever made of it.
        unsafe { core::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, bytes) };
        Ok(buffer)
    }
}

impl CudaContext {
    /// Creates a non-blocking stream on this context (it does not wait on
    /// the legacy default stream).
    pub(crate) fn create_stream(self: &Arc<Self>) -> Result<Stream, Error> {
        let _current = self.make_current()?;
        let mut handle: CuStream = core::ptr::null_mut();
        // SAFETY: writes one handle through a pointer to a live local; flag 1
        // is CU_STREAM_NON_BLOCKING; the context is current (guard above).
        check("cuStreamCreate", unsafe {
            (self.api.stream_create)(&mut handle, 1)
        })?;
        Ok(Stream {
            handle: Box::new(handle),
            cuda: Arc::clone(self),
        })
    }
}

impl CudaContext {
    /// Creates an event, to order one stream after another.
    pub(crate) fn create_event(self: &Arc<Self>) -> Result<StreamEvent, Error> {
        let api = load_events(&self.library)?;
        let _current = self.make_current()?;
        let mut handle: CuEvent = core::ptr::null_mut();
        // SAFETY: writes one handle through a pointer to a live local; flag 2
        // is CU_EVENT_DISABLE_TIMING; the context is current (guard above).
        check("cuEventCreate", unsafe { (api.create)(&mut handle, 2) })?;
        Ok(StreamEvent {
            handle,
            api,
            cuda: Arc::clone(self),
        })
    }
}

/// A CUDA event of a [`CudaContext`]: a point in a stream. Destroyed on drop.
/// (Not a Windows event, which the driver signals: that is `device::event`.)
pub(crate) struct StreamEvent {
    handle: CuEvent,
    /// Valid while `cuda`, which holds the library, is.
    api: EventApi,
    cuda: Arc<CudaContext>,
}

impl StreamEvent {
    /// Orders what comes next after the work queued so far on `producer`, a
    /// stream of the caller's: what is queued on `next` from now on, or with
    /// `None` whatever the calling thread does after this returns.
    ///
    /// `producer` is null (the default stream) or live, by the contract of
    /// [`CudaFrame::after_stream`](crate::CudaFrame::after_stream), the only
    /// place it can come from.
    pub(crate) fn order(&self, producer: CuStream, next: Option<&Stream>) -> Result<(), Error> {
        let _current = self.cuda.make_current()?;
        // SAFETY: a live event, and a stream that is null or live (above),
        // both of the context that is current. Recording again is allowed: a
        // wait already queued keeps the point it was queued with.
        check("cuEventRecord", unsafe {
            (self.api.record)(self.handle, producer)
        })?;
        match next {
            // SAFETY: a live stream and a live, recorded event of the current
            // context; 0 is the only flag there is.
            Some(stream) => check("cuStreamWaitEvent", unsafe {
                (self.api.stream_wait)(stream.handle(), self.handle, 0)
            }),
            // SAFETY: a live, recorded event of the current context.
            None => check("cuEventSynchronize", unsafe {
                (self.api.synchronize)(self.handle)
            }),
        }
    }
}

impl Drop for StreamEvent {
    fn drop(&mut self) {
        let _current = self.cuda.make_current();
        // SAFETY: the handle came from `cuEventCreate` on this context, which
        // `self.cuda` keeps alive, and is destroyed only here. CUDA frees an
        // event still in use once it has completed.
        unsafe {
            (self.api.destroy)(self.handle);
        }
    }
}

/// A CUDA stream of a [`CudaContext`]. Destroyed on drop.
pub(crate) struct Stream {
    /// Boxed so its address is stable: NVENC takes a pointer to the handle.
    handle: Box<CuStream>,
    cuda: Arc<CudaContext>,
}

impl Stream {
    /// The stream handle.
    pub(crate) fn handle(&self) -> CuStream {
        *self.handle
    }

    /// A pointer to the handle, as `nvEncSetIOCudaStreams` takes it; valid
    /// for as long as the stream lives.
    pub(crate) fn handle_ptr(&self) -> *mut c_void {
        let ptr: *const CuStream = &*self.handle;
        ptr.cast_mut().cast()
    }

    /// Waits until everything queued on the stream has finished.
    pub(crate) fn synchronize(&self) -> Result<(), Error> {
        let _current = self.cuda.make_current()?;
        // SAFETY: a live stream of a live context, which is current.
        let code = time(Stage::UploadWait, || unsafe {
            (self.cuda.api.stream_synchronize)(*self.handle)
        });
        check("cuStreamSynchronize", code)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let _current = self.cuda.make_current();
        // SAFETY: the handle came from `cuStreamCreate` on this context,
        // which `self.cuda` keeps alive, and is destroyed only here. Work
        // still queued on it completes first (the API's documented
        // behaviour for `cuStreamDestroy`).
        unsafe {
            (self.cuda.api.stream_destroy)(*self.handle);
        }
    }
}

impl core::fmt::Debug for Stream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Stream").finish_non_exhaustive()
    }
}

/// Page-locked ("pinned") host memory for frames: a slice of samples (`u8`
/// for NV12, `u16` for P010) that the GPU reads by DMA, without the staging
/// copy the driver makes from ordinary memory. It lowers per-frame latency
/// with an output delay of 0; see
/// [`Encoder::alloc_pinned_frame`](crate::Encoder::alloc_pinned_frame).
///
/// Made by [`Encoder::alloc_pinned_frame`](crate::Encoder::alloc_pinned_frame);
/// it dereferences to `[S]`, so `Frame::from_nv12(&buffer, ...)` takes it as
/// is. Page-locked memory is a limited system resource: allocate a few
/// buffers and reuse them, not one per frame. Freed (`cuMemFreeHost`) on
/// drop; it keeps the CUDA context alive until then, so it may outlive the
/// encoder that made it.
pub struct PinnedBuffer<S: Sample = u8> {
    ptr: NonNull<S>,
    len: usize,
    cuda: Arc<CudaContext>,
}

// SAFETY: the buffer owns its memory outright (nothing else holds the
// pointer), like a `Box<[S]>`; `S` is `u8` or `u16`; the context handle is
// `Send + Sync`, and `cuMemFreeHost` may be called from any thread.
unsafe impl<S: Sample> Send for PinnedBuffer<S> {}
// SAFETY: `&PinnedBuffer` gives only `&[S]`, as `&Box<[S]>` does.
unsafe impl<S: Sample> Sync for PinnedBuffer<S> {}

impl<S: Sample> core::ops::Deref for PinnedBuffer<S> {
    type Target = [S];
    fn deref(&self) -> &[S] {
        // SAFETY: `ptr` points at `len` initialised samples (zeroed at
        // allocation), owned by `self` and alive until `drop`; the borrow
        // cannot outlive `self`.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<S: Sample> core::ops::DerefMut for PinnedBuffer<S> {
    fn deref_mut(&mut self) -> &mut [S] {
        // SAFETY: as in `deref`, and `&mut self` makes the borrow unique.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<S: Sample> Drop for PinnedBuffer<S> {
    fn drop(&mut self) {
        // If the context cannot be made current the free may fail; nothing
        // can be reported from `drop`, and the context frees its pinned
        // memory when it is destroyed.
        let _current = self.cuda.make_current();
        // SAFETY: `ptr` came from `cuMemHostAlloc` on this context, which
        // `self.cuda` keeps alive, and is freed only here; no slice of it
        // outlives `self`.
        unsafe {
            (self.cuda.api.mem_free_host)(self.ptr.as_ptr().cast());
        }
    }
}

impl<S: Sample> core::fmt::Debug for PinnedBuffer<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PinnedBuffer")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        // The caller's context is the caller's to destroy.
        if self.borrowed.is_some() {
            return;
        }
        // SAFETY: `self.context` came from `cuCtxCreate_v2`, is destroyed
        // only here, and `libcuda` is still mapped (`library` drops after
        // this body). Nothing can still be using the context: every user
        // borrows it or holds it in an `Arc`. A failure cannot be reported
        // from `drop` and leaves nothing to clean up on our side.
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

thread_local! {
    /// The context the innermost live [`CurrentGuard`] of this thread pushed
    /// (null when none is live). While it is set, that context is on top of
    /// the thread's context stack: guards nest as scopes do, and every push
    /// a guard makes is popped, and this restored, when it drops.
    static PUSHED: Cell<CuContext> = const { Cell::new(core::ptr::null_mut()) };
}

/// Keeps a [`CudaContext`] current on the thread that made the guard; pops
/// it on drop.
///
/// It is not `Send`: the pop must happen on the thread that pushed.
pub(crate) struct CurrentGuard<'a> {
    cuda: &'a CudaContext,
    /// What [`PUSHED`] held before this guard pushed; `None` when an outer
    /// guard had already made the context current and this one pushed
    /// nothing.
    previous: Option<CuContext>,
    _not_send: PhantomData<*mut ()>,
}

impl Drop for CurrentGuard<'_> {
    fn drop(&mut self) {
        let Some(previous) = self.previous else {
            return;
        };
        PUSHED.with(|pushed| pushed.set(previous));
        let mut popped: CuContext = core::ptr::null_mut();
        // SAFETY: writes one `CUcontext` through a pointer to a live local.
        // This runs on the thread that pushed (the guard is not `Send`), and
        // guards nest as scopes do, so the top of this thread's stack is the
        // context this guard pushed. A failure cannot be reported from
        // `drop`; the next push or driver call reports the broken state.
        time(Stage::ContextPop, || unsafe {
            (self.cuda.api.ctx_pop)(&mut popped);
        });
    }
}

/// Pitched device memory owned by a [`CudaContext`]: `rows` rows of
/// `width_bytes` usable bytes, `pitch` bytes apart. Freed on drop.
///
/// The borrow of the context means the memory cannot outlive it.
pub(crate) struct DeviceBuffer<'c> {
    cuda: &'c CudaContext,
    ptr: CUdeviceptr,
    pitch: usize,
    width_bytes: usize,
    rows: usize,
}

impl DeviceBuffer<'_> {
    /// The device address of the first row.
    pub(crate) fn device_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Bytes from one row to the next.
    pub(crate) fn pitch(&self) -> usize {
        self.pitch
    }

    /// Copies `rows` rows of `width_bytes` bytes from host memory into the
    /// buffer, starting at buffer row `dst_row`. Source rows are `src_pitch`
    /// bytes apart (not samples: a 16-bit row of `w` samples is `2 * w`
    /// bytes). One driver call; no intermediate host copy.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if the source slice is too short for the rows
    /// asked for or the rows do not fit the buffer; [`Error::Cuda`] if the
    /// copy fails.
    pub(crate) fn copy_rows_from_host<T: Sample>(
        &mut self,
        src: &[T],
        src_pitch: usize,
        dst_row: usize,
        width_bytes: usize,
        rows: usize,
        stream: Option<&Stream>,
    ) -> Result<(), Error> {
        // SAFETY: a `Sample` is `u8` or `u16` (the trait is sealed): plain
        // integers with no padding and no invalid bit patterns, so their
        // memory read as bytes is `size_of_val(src)` initialised bytes. The
        // view borrows `src` and lives no longer than this call.
        let src: &[u8] = unsafe {
            core::slice::from_raw_parts(src.as_ptr().cast(), core::mem::size_of_val(src))
        };
        let fits = width_bytes <= self.width_bytes
            && dst_row
                .checked_add(rows)
                .is_some_and(|end| end <= self.rows);
        match host_bytes_needed(src_pitch, width_bytes, rows) {
            Some(needed) if fits && src.len() >= needed => {}
            _ => {
                return Err(Error::InvalidFrame {
                    reason: "a plane is shorter than its stride, width and height need",
                })
            }
        }
        let mut copy = CUDA_MEMCPY2D::ZERO;
        copy.srcMemoryType = abi::CU_MEMORYTYPE_HOST;
        copy.srcHost = src.as_ptr().cast();
        copy.srcPitch = src_pitch;
        copy.dstMemoryType = abi::CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = self.ptr;
        copy.dstPitch = self.pitch;
        copy.dstY = dst_row;
        copy.WidthInBytes = width_bytes;
        copy.Height = rows;
        let _current = self.cuda.make_current()?;
        // SAFETY: `copy` has the layout `cuMemcpy2D` expects (proven in
        // `abi::layout`). The driver reads `rows` rows of `width_bytes`
        // bytes, `src_pitch` apart, from `src`: the last byte read is at
        // `(rows - 1) * src_pitch + width_bytes - 1`, inside the slice
        // (checked above), which stays borrowed for the whole synchronous
        // call. It writes rows `dst_row..dst_row + rows` of this buffer,
        // which exist and are at least `width_bytes` wide (checked above).
        // The context that owns the buffer is current (guard above). With a
        // stream the copy is queued; the caller synchronizes the stream
        // before `src` stops being borrowed.
        let code = time(Stage::Upload, || unsafe {
            match stream {
                Some(s) => (self.cuda.api.memcpy_2d_async)(&copy, s.handle()),
                None => (self.cuda.api.memcpy_2d)(&copy),
            }
        });
        check("cuMemcpy2D_v2", code)
    }

    /// Copies one plane from host memory to the place in the buffer that
    /// `plane` names, whose rows there need not be the buffer's own pitch
    /// apart (planar chroma is at half of it).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`] if the plane is too short or does not fit the
    /// buffer; [`Error::Cuda`] if the copy fails.
    pub(crate) fn copy_plane_from_host(
        &mut self,
        plane: &crate::host_frame::PlaneCopy<'_>,
        stream: Option<&Stream>,
    ) -> Result<(), Error> {
        let (width, rows) = (plane.row_bytes, plane.rows);
        let fits = host_bytes_needed(plane.stride, width, rows)
            .is_some_and(|needed| plane.data.len() >= needed)
            && host_bytes_needed(plane.to_pitch, width, rows)
                .and_then(|n| n.checked_add(plane.to_offset))
                .is_some_and(|end| end <= self.pitch * self.rows);
        if !fits {
            return Err(Error::InvalidFrame {
                reason: "a plane does not fit the encoder's input surface",
            });
        }
        let mut copy = CUDA_MEMCPY2D::ZERO;
        copy.srcMemoryType = abi::CU_MEMORYTYPE_HOST;
        copy.srcHost = plane.data.as_ptr().cast();
        copy.srcPitch = plane.stride;
        copy.dstMemoryType = abi::CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = self.ptr + plane.to_offset as CUdeviceptr;
        copy.dstPitch = plane.to_pitch;
        copy.WidthInBytes = width;
        copy.Height = rows;
        let _current = self.cuda.make_current()?;
        // SAFETY: `copy` has the layout `cuMemcpy2D` expects (proven in
        // `abi::layout`). The driver reads `rows` rows of `width` bytes,
        // `stride` apart, all inside `plane.data` (checked above), which
        // stays borrowed for the call. It writes as many rows, `to_pitch`
        // apart, from `to_offset`: the last byte is inside the
        // `pitch * rows` bytes this buffer owns (checked above). The context
        // that owns the buffer is current (guard above). With a stream the
        // copy is queued; the caller synchronizes the stream before the
        // plane stops being borrowed.
        let code = time(Stage::Upload, || unsafe {
            match stream {
                Some(s) => (self.cuda.api.memcpy_2d_async)(&copy, s.handle()),
                None => (self.cuda.api.memcpy_2d)(&copy),
            }
        });
        check("cuMemcpy2D_v2", code)
    }

    /// Copies a 4:2:0 picture whose two planes sit one after the other in
    /// host memory at one pitch (`uv` starts exactly `luma_rows` pitches
    /// after `y`) with ONE driver call: `luma_rows` rows from `y`, then
    /// `luma_rows / 2` rows from `uv`, into buffer rows from 0.
    ///
    /// `None` when the planes are not laid out that way or anything does
    /// not fit; the caller then copies each plane with
    /// [`DeviceBuffer::copy_rows_from_host`], which reports any error.
    pub(crate) fn copy_adjacent_planes_from_host<T: Sample>(
        &mut self,
        y: &[T],
        uv: &[T],
        pitch: usize,
        width_bytes: usize,
        luma_rows: usize,
        stream: Option<&Stream>,
    ) -> Option<Result<(), Error>> {
        let chroma_rows = luma_rows / 2;
        let rows = luma_rows.checked_add(chroma_rows)?;
        let fits = width_bytes <= self.width_bytes && rows <= self.rows;
        let y_needed = host_bytes_needed(pitch, width_bytes, luma_rows)?;
        let uv_needed = host_bytes_needed(pitch, width_bytes, chroma_rows)?;
        let adjacent = (y.as_ptr() as usize)
            .checked_add(luma_rows.checked_mul(pitch)?)
            .is_some_and(|end| end == uv.as_ptr() as usize);
        if !fits
            || !adjacent
            || core::mem::size_of_val(y) < y_needed
            || core::mem::size_of_val(uv) < uv_needed
        {
            return None;
        }
        let mut copy = CUDA_MEMCPY2D::ZERO;
        copy.srcMemoryType = abi::CU_MEMORYTYPE_HOST;
        copy.srcHost = y.as_ptr().cast();
        copy.srcPitch = pitch;
        copy.dstMemoryType = abi::CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = self.ptr;
        copy.dstPitch = self.pitch;
        copy.WidthInBytes = width_bytes;
        copy.Height = rows;
        let _current = match self.cuda.make_current() {
            Ok(current) => current,
            Err(e) => return Some(Err(e)),
        };
        // SAFETY: `copy` has the layout `cuMemcpy2D` expects (proven in
        // `abi::layout`). The driver reads `width_bytes` bytes at
        // `y + r * pitch` for each row `r < rows`, and nothing else. For
        // `r < luma_rows` those bytes lie inside `y` (its length covers
        // `(luma_rows - 1) * pitch + width_bytes`, checked above). For the
        // rest, `y + r * pitch` is `uv + (r - luma_rows) * pitch` (`uv`
        // starts exactly `luma_rows * pitch` bytes after `y`, checked
        // above), so they lie inside `uv` (its length covers
        // `(chroma_rows - 1) * pitch + width_bytes`). Both slices stay
        // borrowed for the whole synchronous call; the bytes between the
        // end of a luma row and the next row are never read. Rows
        // `0..rows` of this buffer exist and are at least `width_bytes`
        // wide (checked above). The context is current (guard above). With
        // a stream the copy is queued; the caller synchronizes the stream
        // before the slices stop being borrowed.
        let code = time(Stage::Upload, || unsafe {
            match stream {
                Some(s) => (self.cuda.api.memcpy_2d_async)(&copy, s.handle()),
                None => (self.cuda.api.memcpy_2d)(&copy),
            }
        });
        Some(check("cuMemcpy2D_v2", code))
    }
}

impl DeviceBuffer<'_> {
    /// Queues a copy of a picture in the caller's device memory into the
    /// buffer, luma rows from row 0 and chroma rows right below them, on
    /// `stream`: one driver call if the source is laid out like that too, two
    /// if not. The caller synchronizes the stream before the picture may go,
    /// also after an error (the first copy may be under way).
    pub(crate) fn copy_picture(
        &mut self,
        picture: &CudaPicture,
        stream: &Stream,
    ) -> Result<(), Error> {
        let row = picture.width() as usize * picture.format().bytes_per_sample();
        let height = picture.height() as usize;
        let rows = height + height / 2;
        if picture.context() != self.cuda.as_ptr() || row > self.width_bytes || rows > self.rows {
            return Err(Error::InvalidFrame {
                reason: "the picture does not fit the encoder's input surface",
            });
        }
        let one_piece = picture.rows_in_place() == Some(picture.height());
        let planes: &[(CUdeviceptr, usize, usize)] = if one_piece {
            &[(picture.luma(), 0, rows)]
        } else {
            &[
                (picture.luma(), 0, height),
                (picture.chroma(), height, height / 2),
            ]
        };
        let _current = self.cuda.make_current()?;
        for &(from, to_row, rows) in planes {
            let mut copy = CUDA_MEMCPY2D::ZERO;
            copy.srcMemoryType = abi::CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = from;
            copy.srcPitch = picture.pitch() as usize;
            copy.dstMemoryType = abi::CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = self.ptr;
            copy.dstPitch = self.pitch;
            copy.dstY = to_row;
            copy.WidthInBytes = row;
            copy.Height = rows;
            // SAFETY: `copy` has the layout `cuMemcpy2DAsync` expects (proven
            // in `abi::layout`). The source rows are allocated memory of this
            // context for as long as `picture` exists (the contract of
            // `CudaPicture::from_raw`; with `one_piece` the chroma rows follow
            // the luma rows at the same pitch), each at least `row` bytes wide
            // (checked there); the caller keeps the picture until the stream
            // is synchronized. The destination rows exist and are wide enough
            // (checked above). The context is current (guard above) and the
            // stream is one of its own.
            let code = time(Stage::Upload, || unsafe {
                (self.cuda.api.memcpy_2d_async)(&copy, stream.handle())
            });
            check("cuMemcpy2DAsync_v2", code)?;
        }
        Ok(())
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        // If the context cannot be made current the free below fails too;
        // neither can be reported from `drop`, and destroying the context
        // releases its memory anyway.
        let _current = self.cuda.make_current();
        // SAFETY: `self.ptr` came from `cuMemAllocPitch_v2` on this context
        // and is freed only here.
        unsafe {
            (self.cuda.api.mem_free)(self.ptr);
        }
    }
}

/// The number of host bytes a 2D copy reads: `rows - 1` full pitches plus one
/// row's width. `None` if there is nothing to copy, the pitch is smaller than
/// the width, or the size overflows.
fn host_bytes_needed(pitch: usize, width_bytes: usize, rows: usize) -> Option<usize> {
    if pitch < width_bytes || rows == 0 || width_bytes == 0 {
        return None;
    }
    (rows - 1).checked_mul(pitch)?.checked_add(width_bytes)
}

#[cfg(test)]
mod tests {
    use super::host_bytes_needed;

    /// The bound is in the unit the driver reads: bytes, with the last row
    /// not padded to the pitch.
    #[test]
    fn host_bytes_needed_counts_the_last_row_unpadded() {
        assert_eq!(host_bytes_needed(64, 64, 4), Some(256));
        assert_eq!(host_bytes_needed(80, 64, 4), Some(3 * 80 + 64));
        assert_eq!(host_bytes_needed(80, 64, 1), Some(64));
        assert_eq!(host_bytes_needed(63, 64, 4), None, "pitch below width");
        assert_eq!(host_bytes_needed(64, 64, 0), None);
        assert_eq!(host_bytes_needed(64, 0, 4), None);
        assert_eq!(host_bytes_needed(usize::MAX, 1, 3), None, "overflow");
    }
}
