//! The one piece of the CUDA driver API (`cuda.h`) that crosses to `libcuda`
//! as a struct: the 2D copy descriptor used to upload frames.
//!
//! Like the NVENC structs, it is asserted in `layout.rs` against what the C
//! compiler printed for the pinned header (`dynlink_cuda.h` of the same
//! nv-codec-headers checkout). Everything else this crate passes to `libcuda`
//! is a scalar or a pointer to a scalar.

use core::ffi::c_void;

use super::c_struct;

/// `CUdeviceptr`: an address in GPU memory. 64 bits on every 64-bit target.
pub type CUdeviceptr = u64;

/// The size of [`CUdeviceptr`], as the layout proof checks it.
pub const CUDEVICEPTR_SIZE: usize = core::mem::size_of::<CUdeviceptr>();

/// `CUDA_SUCCESS`.
pub const CUDA_SUCCESS: i32 = 0;

/// `CU_MEMORYTYPE_HOST`: the pointer is in host memory.
pub const CU_MEMORYTYPE_HOST: u32 = 1;
/// `CU_MEMORYTYPE_DEVICE`: the pointer is in device memory.
pub const CU_MEMORYTYPE_DEVICE: u32 = 2;
/// `CU_MEMORYTYPE_ARRAY`: the source or destination is a CUDA array.
pub const CU_MEMORYTYPE_ARRAY: u32 = 3;

c_struct! {
    /// `CUDA_MEMCPY2D`: input to `cuMemcpy2D_v2`.
    pub struct CUDA_MEMCPY2D {
        pub srcXInBytes: usize,
        pub srcY: usize,
        pub srcMemoryType: u32,
        pub srcHost: *const c_void,
        pub srcDevice: CUdeviceptr,
        pub srcArray: *mut c_void,
        pub srcPitch: usize,
        pub dstXInBytes: usize,
        pub dstY: usize,
        pub dstMemoryType: u32,
        pub dstHost: *mut c_void,
        pub dstDevice: CUdeviceptr,
        pub dstArray: *mut c_void,
        pub dstPitch: usize,
        pub WidthInBytes: usize,
        pub Height: usize,
    }
}
