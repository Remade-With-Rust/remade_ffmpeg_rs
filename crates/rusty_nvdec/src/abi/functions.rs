//! The signatures of the `nvcuvid` exports this crate calls, and of the
//! callbacks the driver's parser calls.
//!
//! `CUDAAPI` is `__stdcall` on Windows, which on x86-64 is the one C calling
//! convention, as on Linux: `extern "system"` on both.

use core::ffi::{c_int, c_uint, c_void};

use super::*;

/// `CUresult`: 0 is `CUDA_SUCCESS`.
pub type CUresult = c_int;
/// `CUvideodecoder`: an opaque handle.
pub type CUvideodecoder = *mut c_void;
/// `CUvideoparser`: an opaque handle.
pub type CUvideoparser = *mut c_void;

/// `PFNVIDSEQUENCECALLBACK`: 0 fails, 1 succeeds, more sets the number of
/// decode surfaces the parser cycles through.
pub type PFNVIDSEQUENCECALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int;
/// `PFNVIDDECODECALLBACK`: 0 fails, 1 or more succeeds.
pub type PFNVIDDECODECALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDPICPARAMS) -> c_int;
/// `PFNVIDDISPLAYCALLBACK`: 0 fails, 1 or more succeeds.
pub type PFNVIDDISPLAYCALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int;
/// `PFNVIDOPPOINTCALLBACK`.
pub type PFNVIDOPPOINTCALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDOPERATINGPOINTINFO) -> c_int;
/// `PFNVIDSEIMSGCALLBACK`.
pub type PFNVIDSEIMSGCALLBACK =
    unsafe extern "system" fn(*mut c_void, *mut CUVIDSEIMESSAGEINFO) -> c_int;

/// `cuvidGetDecoderCaps`.
pub type cuvidGetDecoderCapsFn = unsafe extern "system" fn(*mut CUVIDDECODECAPS) -> CUresult;
/// `cuvidCreateDecoder`.
pub type cuvidCreateDecoderFn =
    unsafe extern "system" fn(*mut CUvideodecoder, *mut CUVIDDECODECREATEINFO) -> CUresult;
/// `cuvidDestroyDecoder`.
pub type cuvidDestroyDecoderFn = unsafe extern "system" fn(CUvideodecoder) -> CUresult;
/// `cuvidDecodePicture`.
pub type cuvidDecodePictureFn =
    unsafe extern "system" fn(CUvideodecoder, *mut CUVIDPICPARAMS) -> CUresult;
/// `cuvidGetDecodeStatus`.
pub type cuvidGetDecodeStatusFn =
    unsafe extern "system" fn(CUvideodecoder, c_int, *mut CUVIDGETDECODESTATUS) -> CUresult;
/// `cuvidReconfigureDecoder`.
pub type cuvidReconfigureDecoderFn =
    unsafe extern "system" fn(CUvideodecoder, *mut CUVIDRECONFIGUREDECODERINFO) -> CUresult;
/// `cuvidMapVideoFrame64`: writes the device address and the pitch.
pub type cuvidMapVideoFrame64Fn = unsafe extern "system" fn(
    CUvideodecoder,
    c_int,
    *mut u64,
    *mut c_uint,
    *mut CUVIDPROCPARAMS,
) -> CUresult;
/// `cuvidUnmapVideoFrame64`.
pub type cuvidUnmapVideoFrame64Fn = unsafe extern "system" fn(CUvideodecoder, u64) -> CUresult;
/// `cuvidCreateVideoParser`.
pub type cuvidCreateVideoParserFn =
    unsafe extern "system" fn(*mut CUvideoparser, *mut CUVIDPARSERPARAMS) -> CUresult;
/// `cuvidParseVideoData`.
pub type cuvidParseVideoDataFn =
    unsafe extern "system" fn(CUvideoparser, *mut CUVIDSOURCEDATAPACKET) -> CUresult;
/// `cuvidDestroyVideoParser`.
pub type cuvidDestroyVideoParserFn = unsafe extern "system" fn(CUvideoparser) -> CUresult;
