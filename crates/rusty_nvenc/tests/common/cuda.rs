//! A producer of pictures in CUDA memory: this file's own use of the CUDA
//! driver, which shares nothing with the crate but a context handle, as a
//! decoder would be. For the hardware tests, as `mod producer`.

#![allow(dead_code)]

use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Duration;

use rusty_nvenc::abi::{
    Zeroed, CUDA_MEMCPY2D, CU_MEMORYTYPE_DEVICE as DEVICE, CU_MEMORYTYPE_HOST as HOST,
};
use rusty_nvenc::{CudaContext, CudaPicture, CudaPlanes, PixelFormat};

#[cfg(target_os = "windows")]
pub fn symbol(name: &CStr) -> *mut c_void {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    // SAFETY: two NUL-terminated names; the library stays loaded.
    unsafe { GetProcAddress(LoadLibraryA(c"nvcuda.dll".as_ptr()), name.as_ptr()) }
}

#[cfg(target_os = "linux")]
pub fn symbol(name: &CStr) -> *mut c_void {
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    // SAFETY: two NUL-terminated names; the library stays loaded.
    unsafe { dlsym(dlopen(c"libcuda.so.1".as_ptr(), 2), name.as_ptr()) }
}

/// Calls a CUDA driver function by name and panics unless it succeeds.
macro_rules! cu {
    ($name:ident($($arg:expr => $ty:ty),*)) => {{
        const NAME: &str = concat!(stringify!($name), "\0");
        let f = $crate::producer::symbol(core::ffi::CStr::from_bytes_until_nul(NAME.as_bytes()).unwrap());
        assert!(!f.is_null(), "{NAME}");
        // SAFETY: the export of this name has these parameters (`cuda.h`),
        // and the arguments are live objects of the caller's.
        let code = unsafe {
            let f: unsafe extern "system" fn($($ty),*) -> core::ffi::c_int = core::mem::transmute(f);
            f($($arg),*)
        };
        assert_eq!(code, 0, "{NAME}");
    }};
}

/// The producer: a context of its own, current on this thread, and a
/// stream.
pub struct Producer {
    pub context: *mut c_void,
    pub stream: *mut c_void,
}

impl Producer {
    pub fn new() -> Self {
        let (mut context, mut stream) = (core::ptr::null_mut(), core::ptr::null_mut());
        cu!(cuInit(0 => c_uint));
        cu!(cuCtxCreate_v2(&mut context => *mut *mut c_void, 0 => c_uint, 0 => c_int));
        cu!(cuStreamCreate(&mut stream => *mut *mut c_void, 1 => c_uint));
        Self { context, stream }
    }

    /// The crate's handle on the same context.
    pub fn borrowed(&self) -> Arc<CudaContext> {
        // SAFETY: a live context, which every test drops last.
        Arc::new(unsafe { CudaContext::from_raw(self.context, ()) }.expect("borrow"))
    }

    pub fn current() -> *mut c_void {
        let mut now = core::ptr::null_mut();
        cu!(cuCtxGetCurrent(&mut now => *mut *mut c_void));
        now
    }

    pub fn wait(&self) {
        cu!(cuStreamSynchronize(self.stream => *mut c_void));
    }

    /// Queues a 2D copy on the stream.
    pub fn copy(&self, c: &CUDA_MEMCPY2D) {
        cu!(cuMemcpy2DAsync_v2(c => *const CUDA_MEMCPY2D, self.stream => *mut c_void));
    }

    /// Queues a pause of the stream.
    pub fn pause(&self) {
        extern "system" fn nap(_: *mut c_void) {
            std::thread::sleep(Duration::from_millis(40));
        }
        cu!(cuLaunchHostFunc(
            self.stream => *mut c_void,
            nap => extern "system" fn(*mut c_void),
            core::ptr::null_mut() => *mut c_void
        ));
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            cu!(cuCtxDestroy_v2(self.context => *mut c_void));
        }
    }
}

/// How a picture lies in memory.
#[derive(Clone, Copy, Debug)]
pub enum Layout {
    /// Chroma right below the picture.
    Tight,
    /// Chroma below this many more rows, as decoders have it.
    Padded(u32),
    /// Two allocations.
    Apart,
    /// One allocation with exactly this pitch.
    Pitch(usize),
}

/// Device memory for one picture.
#[derive(Clone, Copy)]
pub struct Surface {
    pub planes: CudaPlanes,
    /// Rows of luma allocated.
    rows: u32,
    bytes: usize,
}

impl Surface {
    pub fn new(p: &Producer, format: PixelFormat, w: u32, h: u32, layout: Layout) -> Self {
        let row = w as usize * format.bytes_per_sample();
        let alloc = |rows: u32| {
            let (mut at, mut pitch) = (0u64, 0usize);
            cu!(cuMemAllocPitch_v2(
                &mut at => *mut u64, &mut pitch => *mut usize,
                row => usize, rows as usize => usize, 16 => c_uint
            ));
            (at, pitch)
        };
        let rows = match layout {
            Layout::Padded(more) => h + more,
            _ => h,
        };
        let (luma, chroma, pitch) = match layout {
            Layout::Apart => {
                let (chroma, _) = alloc(h / 2);
                let (luma, pitch) = alloc(h);
                (luma, chroma, pitch)
            }
            Layout::Pitch(pitch) => {
                let mut at = 0u64;
                let bytes = pitch * (h + h / 2) as usize;
                cu!(cuMemAlloc_v2(&mut at => *mut u64, bytes => usize));
                (at, at + pitch as u64 * u64::from(h), pitch)
            }
            _ => {
                let (at, pitch) = alloc(rows + rows / 2);
                (at, at + pitch as u64 * u64::from(rows), pitch)
            }
        };
        let planes = CudaPlanes {
            context: p.context,
            luma,
            chroma,
            pitch,
            width: w,
            height: h,
            format,
        };
        let s = Self {
            planes,
            rows,
            bytes: row,
        };
        s.garbage(p, 0x5a);
        s
    }

    /// Overwrites everything, padding included, and waits for it.
    pub fn garbage(&self, p: &Producer, value: u8) {
        let c = &self.planes;
        for (at, rows) in [(c.luma, self.rows), (c.chroma, self.rows / 2)] {
            cu!(cuMemsetD2D8Async(
                at => u64, c.pitch => usize, value => u8,
                c.pitch.min(self.bytes + 64) => usize, rows as usize => usize,
                p.stream => *mut c_void
            ));
        }
        p.wait();
    }

    /// The two plane copies of a picture from host memory.
    pub fn write(&self, p: &Producer, f: &[u8]) {
        let luma = self.bytes * self.planes.height as usize;
        for (at, rows, from) in [
            (self.planes.luma, self.planes.height, &f[..luma]),
            (self.planes.chroma, self.planes.height / 2, &f[luma..]),
        ] {
            let mut c = CUDA_MEMCPY2D::ZERO;
            c.srcMemoryType = HOST;
            c.srcHost = from.as_ptr().cast();
            c.srcPitch = self.bytes;
            c.dstMemoryType = DEVICE;
            c.dstDevice = at;
            c.dstPitch = self.planes.pitch;
            c.WidthInBytes = self.bytes;
            c.Height = rows as usize;
            p.copy(&c);
        }
        p.wait();
    }

    /// Queues a copy from another surface, and does not wait.
    pub fn write_from(&self, p: &Producer, from: &Self) {
        for (to, at, rows) in [
            (self.planes.luma, from.planes.luma, self.planes.height),
            (
                self.planes.chroma,
                from.planes.chroma,
                self.planes.height / 2,
            ),
        ] {
            let mut c = CUDA_MEMCPY2D::ZERO;
            c.srcMemoryType = DEVICE;
            c.srcDevice = at;
            c.srcPitch = from.planes.pitch;
            c.dstMemoryType = DEVICE;
            c.dstDevice = to;
            c.dstPitch = self.planes.pitch;
            c.WidthInBytes = self.bytes;
            c.Height = rows as usize;
            p.copy(&c);
        }
    }

    pub fn picture(&self) -> CudaPicture {
        // SAFETY: live memory, allocated until the producer's context is
        // destroyed, which every test does last.
        unsafe { CudaPicture::from_raw(self.planes, ()) }.expect("picture")
    }
}

/// A surface of a pool, given back through the channel when dropped.
pub struct Lease(pub usize, pub Sender<usize>);

impl Drop for Lease {
    fn drop(&mut self) {
        let _ = self.1.send(self.0);
    }
}
