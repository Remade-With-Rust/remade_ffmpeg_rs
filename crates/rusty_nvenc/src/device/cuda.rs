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
use core::ptr::NonNull;
use std::sync::Arc;

use crate::abi::{self, CUdeviceptr, Zeroed, CUDA_MEMCPY2D};
use crate::config::Sample;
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
    memcpy_2d_async: unsafe extern "system" fn(*const CUDA_MEMCPY2D, CuStream) -> CuResult,
}

/// A CUDA context on one GPU. Destroyed on drop.
///
/// The context is never left current on a thread: it is pushed around each
/// use and popped afterwards. It is `Send` and `Sync` (a CUDA context may be
/// current on several threads at once and the CUDA driver API is
/// thread-safe), so one context can be shared by encoders on several threads.
pub struct CudaContext {
    context: NonNull<c_void>,
    device: CuDevice,
    api: Api,
    /// Keeps `libcuda` mapped. Declared last so it drops last: `api` points
    /// into it, and `Drop for CudaContext` runs before any field drops.
    _library: Library,
}

// SAFETY: the fields are a context handle, a device ordinal, function
// pointers into `libcuda` and the library handle. None is tied to the thread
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
        let api = Api {
            device_get_name: cuda_fn!(
                &lib,
                c"cuDeviceGetName",
                "cuDeviceGetName",
                unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult
            ),
            ctx_destroy: cuda_fn!(
                &lib,
                c"cuCtxDestroy_v2",
                "cuCtxDestroy_v2",
                unsafe extern "system" fn(CuContext) -> CuResult
            ),
            ctx_push: cuda_fn!(
                &lib,
                c"cuCtxPushCurrent_v2",
                "cuCtxPushCurrent_v2",
                unsafe extern "system" fn(CuContext) -> CuResult
            ),
            ctx_pop: cuda_fn!(
                &lib,
                c"cuCtxPopCurrent_v2",
                "cuCtxPopCurrent_v2",
                unsafe extern "system" fn(*mut CuContext) -> CuResult
            ),
            mem_alloc_pitch: cuda_fn!(
                &lib,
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
                &lib,
                c"cuMemFree_v2",
                "cuMemFree_v2",
                unsafe extern "system" fn(CUdeviceptr) -> CuResult
            ),
            memcpy_2d: cuda_fn!(
                &lib,
                c"cuMemcpy2D_v2",
                "cuMemcpy2D_v2",
                unsafe extern "system" fn(*const CUDA_MEMCPY2D) -> CuResult
            ),
            mem_get_info: cuda_fn!(
                &lib,
                c"cuMemGetInfo_v2",
                "cuMemGetInfo_v2",
                unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult
            ),
            mem_host_alloc: cuda_fn!(
                &lib,
                c"cuMemHostAlloc",
                "cuMemHostAlloc",
                unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult
            ),
            mem_free_host: cuda_fn!(
                &lib,
                c"cuMemFreeHost",
                "cuMemFreeHost",
                unsafe extern "system" fn(*mut c_void) -> CuResult
            ),
            stream_create: cuda_fn!(
                &lib,
                c"cuStreamCreate",
                "cuStreamCreate",
                unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult
            ),
            stream_destroy: cuda_fn!(
                &lib,
                c"cuStreamDestroy_v2",
                "cuStreamDestroy_v2",
                unsafe extern "system" fn(CuStream) -> CuResult
            ),
            stream_synchronize: cuda_fn!(
                &lib,
                c"cuStreamSynchronize",
                "cuStreamSynchronize",
                unsafe extern "system" fn(CuStream) -> CuResult
            ),
            memcpy_2d_async: cuda_fn!(
                &lib,
                c"cuMemcpy2DAsync_v2",
                "cuMemcpy2DAsync_v2",
                unsafe extern "system" fn(*const CUDA_MEMCPY2D, CuStream) -> CuResult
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
        // SAFETY: `self.context` is a live context (destroyed only in `drop`).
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
        // SAFETY: `self.context` came from `cuCtxCreate_v2`, is destroyed
        // only here, and `libcuda` is still mapped (`_library` drops after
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
