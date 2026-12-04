//! A stand-in for NVIDIA's `libnvidia-encode.so.1` and `libcuda.so.1`.
//!
//! Developer instrument for `rusty_nvenc`'s host-side speed work. It
//! implements the NVENC and CUDA entry points the crate calls with trivial,
//! deterministic, in-process behaviour, so that callgrind can count the
//! crate's own instructions exactly: the real driver spins, waits on the GPU
//! and runs threads, and its instruction count changes run to run.
//!
//! Build it, then copy the library under both names into one directory and
//! put that directory first on the loader's path:
//!
//! ```sh
//! cargo build --release --manifest-path tools/nvenc/fakedrv/Cargo.toml
//! mkdir -p fake && cp target/release/libnvenc_fakedrv.so fake/libnvidia-encode.so.1 \
//!   && cp target/release/libnvenc_fakedrv.so fake/libcuda.so.1
//! LD_LIBRARY_PATH=$PWD/fake FAKEDRV_REPORT=1 target/release/examples/nvenc_census ...
//! ```
//!
//! What it models:
//! - every capability query answers generously (sizes 16..8192, four
//!   B-frames, 10-bit), so any configuration the crate accepts starts;
//! - B-frames: with `frameIntervalP = b + 1` it answers
//!   `NV_ENC_ERR_NEED_MORE_INPUT` until the next reference frame arrives,
//!   then hands the pictures out in coding order (the reference first) into
//!   the output buffers in submission order, with the frames' timestamps,
//!   as the real driver does; end of stream releases the rest;
//! - the bitstream is a fixed byte pattern whose length follows the frame
//!   number (20,000..43,000 bytes, near a 1080p P1 picture at QP 27);
//! - device memory is never touched: `cuMemcpy2D` counts its call and bytes.
//!
//! With `FAKEDRV_REPORT=1` it prints every entry point's call count, and the
//! bytes `cuMemcpy2D` was asked to move, to stderr at exit.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use core::ffi::{c_char, c_int, c_uint, c_void};
use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use rusty_nvenc::abi::{self, *};

macro_rules! counters {
    ($($name:ident),* $(,)?) => {
        #[allow(non_camel_case_types, dead_code)]
        #[derive(Clone, Copy)]
        enum C { $($name,)* N }
        const NAMES: &[&str] = &[$(stringify!($name),)*];
    };
}
counters!(
    cuInit,
    cuDeviceGet,
    cuCtxCreate_v2,
    cuDeviceGetName,
    cuCtxDestroy_v2,
    cuCtxPushCurrent_v2,
    cuCtxPopCurrent_v2,
    cuMemAllocPitch_v2,
    cuMemFree_v2,
    cuMemcpy2D_v2,
    cuMemGetInfo_v2,
    NvEncodeAPIGetMaxSupportedVersion,
    NvEncodeAPICreateInstance,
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

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static CALLS: [AtomicU64; C::N as usize] = [ZERO; C::N as usize];
static MEMCPY_BYTES: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn hit(c: C) {
    CALLS[c as usize].fetch_add(1, Relaxed);
}

extern "C" fn report() {
    if std::env::var_os("FAKEDRV_REPORT").is_none() {
        return;
    }
    let mut total = 0;
    for (i, name) in NAMES.iter().enumerate() {
        let n = CALLS[i].load(Relaxed);
        total += n;
        if n != 0 {
            eprintln!("fakedrv: {name} {n}");
        }
    }
    eprintln!("fakedrv: total {total}");
    eprintln!("fakedrv: memcpy_bytes {}", MEMCPY_BYTES.load(Relaxed));
}

#[used]
#[link_section = ".fini_array"]
static FINI: extern "C" fn() = report;

const OK: NVENCSTATUS = NV_ENC_SUCCESS;

// ---------------------------------------------------------------- CUDA

#[no_mangle]
pub extern "C" fn cuInit(_flags: c_uint) -> c_int {
    hit(C::cuInit);
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int {
    hit(C::cuDeviceGet);
    unsafe { *device = ordinal };
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuCtxCreate_v2(ctx: *mut *mut c_void, _f: c_uint, _d: c_int) -> c_int {
    hit(C::cuCtxCreate_v2);
    unsafe { *ctx = 0x10 as *mut c_void };
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuDeviceGetName(name: *mut c_char, len: c_int, _d: c_int) -> c_int {
    hit(C::cuDeviceGetName);
    let text = b"fake\0";
    if len as usize >= text.len() {
        unsafe { core::ptr::copy_nonoverlapping(text.as_ptr().cast(), name, text.len()) };
    }
    0
}
#[no_mangle]
pub extern "C" fn cuCtxDestroy_v2(_ctx: *mut c_void) -> c_int {
    hit(C::cuCtxDestroy_v2);
    0
}
#[no_mangle]
pub extern "C" fn cuCtxPushCurrent_v2(_ctx: *mut c_void) -> c_int {
    hit(C::cuCtxPushCurrent_v2);
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuCtxPopCurrent_v2(ctx: *mut *mut c_void) -> c_int {
    hit(C::cuCtxPopCurrent_v2);
    if !ctx.is_null() {
        unsafe { *ctx = 0x10 as *mut c_void };
    }
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuMemAllocPitch_v2(
    ptr: *mut u64,
    pitch: *mut usize,
    width: usize,
    _rows: usize,
    _elem: c_uint,
) -> c_int {
    hit(C::cuMemAllocPitch_v2);
    static NEXT: AtomicU64 = AtomicU64::new(0x1000_0000);
    unsafe {
        *ptr = NEXT.fetch_add(0x1000_0000, Relaxed);
        *pitch = width.div_ceil(512) * 512;
    }
    0
}
#[no_mangle]
pub extern "C" fn cuMemFree_v2(_ptr: u64) -> c_int {
    hit(C::cuMemFree_v2);
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuMemcpy2D_v2(copy: *const CUDA_MEMCPY2D) -> c_int {
    hit(C::cuMemcpy2D_v2);
    let c = unsafe { &*copy };
    MEMCPY_BYTES.fetch_add((c.WidthInBytes * c.Height) as u64, Relaxed);
    0
}
#[no_mangle]
pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int {
    hit(C::cuMemGetInfo_v2);
    unsafe {
        *free = 1 << 32;
        *total = 1 << 33;
    }
    0
}

// ---------------------------------------------------------------- NVENC

struct Out {
    ts: u64,
    pic: NV_ENC_PIC_TYPE,
}

struct Enc {
    b: u64,
    n: u64,
    /// Output buffers submitted and not yet given a picture, with their
    /// frame's timestamp, in submission order.
    waiting: Vec<(*mut Out, u64)>,
}

struct Reg {
    fmt: NV_ENC_BUFFER_FORMAT,
}

static ENC: Mutex<Option<usize>> = Mutex::new(None);

const PATTERN_LEN: usize = 65536;
static PATTERN: [u8; PATTERN_LEN] = {
    let mut p = [0u8; PATTERN_LEN];
    let mut i = 0;
    let mut x: u32 = 0x1234_5678;
    while i < PATTERN_LEN {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        p[i] = x as u8;
        i += 1;
    }
    p
};

fn picture_len(ts: u64) -> u32 {
    20_000 + (ts.wrapping_mul(7919) % 23_000) as u32
}

#[no_mangle]
pub unsafe extern "C" fn NvEncodeAPIGetMaxSupportedVersion(version: *mut u32) -> NVENCSTATUS {
    hit(C::NvEncodeAPIGetMaxSupportedVersion);
    unsafe { *version = (abi::NVENCAPI_MAJOR_VERSION << 4) | abi::NVENCAPI_MINOR_VERSION };
    OK
}

macro_rules! fake {
    ($c:ident ( $($a:ident : $t:ty),* ) $body:block) => {
        unsafe extern "system" fn $c($($a: $t),*) -> NVENCSTATUS {
            hit(C::$c);
            #[allow(unused_unsafe)]
            unsafe { $body }
        }
    };
}

fake!(nvEncOpenEncodeSessionEx(_p: *mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, enc: *mut *mut c_void) {
    let e = Box::into_raw(Box::new(Enc { b: 0, n: 0, waiting: Vec::new() }));
    *ENC.lock().unwrap() = Some(e as usize);
    *enc = e.cast();
    OK
});
fake!(nvEncGetEncodeGUIDCount(_e: *mut c_void, n: *mut u32) { *n = 2; OK });
fake!(nvEncGetEncodeGUIDs(_e: *mut c_void, g: *mut GUID, size: u32, n: *mut u32) {
    let all = [NV_ENC_CODEC_H264_GUID, NV_ENC_CODEC_HEVC_GUID];
    let k = all.len().min(size as usize);
    core::ptr::copy_nonoverlapping(all.as_ptr(), g, k);
    *n = k as u32;
    OK
});
const PROFILES: [GUID; 5] = [
    NV_ENC_H264_PROFILE_BASELINE_GUID,
    NV_ENC_H264_PROFILE_MAIN_GUID,
    NV_ENC_H264_PROFILE_HIGH_GUID,
    NV_ENC_HEVC_PROFILE_MAIN_GUID,
    NV_ENC_HEVC_PROFILE_MAIN10_GUID,
];
fake!(nvEncGetEncodeProfileGUIDCount(_e: *mut c_void, _c: GUID, n: *mut u32) { *n = PROFILES.len() as u32; OK });
fake!(nvEncGetEncodeProfileGUIDs(_e: *mut c_void, _c: GUID, g: *mut GUID, size: u32, n: *mut u32) {
    let k = PROFILES.len().min(size as usize);
    core::ptr::copy_nonoverlapping(PROFILES.as_ptr(), g, k);
    *n = k as u32;
    OK
});
fake!(nvEncGetInputFormatCount(_e: *mut c_void, _c: GUID, n: *mut u32) { *n = 2; OK });
fake!(nvEncGetInputFormats(_e: *mut c_void, _c: GUID, f: *mut NV_ENC_BUFFER_FORMAT, size: u32, n: *mut u32) {
    let all = [NV_ENC_BUFFER_FORMAT_NV12, NV_ENC_BUFFER_FORMAT_YUV420_10BIT];
    let k = all.len().min(size as usize);
    core::ptr::copy_nonoverlapping(all.as_ptr(), f, k);
    *n = k as u32;
    OK
});
fake!(nvEncGetEncodeCaps(_e: *mut c_void, _c: GUID, p: *mut NV_ENC_CAPS_PARAM, v: *mut c_int) {
    let cap = (*p).capsToQuery;
    *v = if cap == NV_ENC_CAPS_WIDTH_MIN || cap == NV_ENC_CAPS_HEIGHT_MIN {
        16
    } else if cap == NV_ENC_CAPS_NUM_MAX_BFRAMES {
        4
    } else if cap == NV_ENC_CAPS_WIDTH_MAX || cap == NV_ENC_CAPS_HEIGHT_MAX {
        8192
    } else {
        1
    };
    OK
});
fake!(nvEncGetEncodePresetCount(_e: *mut c_void, _c: GUID, n: *mut u32) { *n = 0; OK });
fake!(nvEncGetEncodePresetGUIDs(_e: *mut c_void, _c: GUID, _g: *mut GUID, _s: u32, n: *mut u32) { *n = 0; OK });
fake!(nvEncGetEncodePresetConfigEx(_e: *mut c_void, _c: GUID, _p: GUID, _t: NV_ENC_TUNING_INFO, _cfg: *mut NV_ENC_PRESET_CONFIG) { OK });
fake!(nvEncInitializeEncoder(e: *mut c_void, p: *mut NV_ENC_INITIALIZE_PARAMS) {
    let interval = (*(*p).encodeConfig).frameIntervalP.max(1) as u64;
    (*e.cast::<Enc>()).b = interval - 1;
    OK
});
fake!(nvEncCreateBitstreamBuffer(_e: *mut c_void, p: *mut NV_ENC_CREATE_BITSTREAM_BUFFER) {
    (*p).bitstreamBuffer = Box::into_raw(Box::new(Out { ts: 0, pic: NV_ENC_PIC_TYPE_P })).cast();
    OK
});
fake!(nvEncDestroyBitstreamBuffer(_e: *mut c_void, b: *mut c_void) {
    drop(Box::from_raw(b.cast::<Out>()));
    OK
});
fake!(nvEncEncodePicture(e: *mut c_void, p: *mut NV_ENC_PIC_PARAMS) {
    let enc = &mut *e.cast::<Enc>();
    let p = &*p;
    let assign = |enc: &mut Enc, reference_last: bool| {
        let mut ts: Vec<u64> = enc.waiting.iter().map(|w| w.1).collect();
        if reference_last {
            ts.rotate_right(1);
        }
        for (i, (out, _)) in enc.waiting.drain(..).enumerate() {
            let t = ts[i];
            (*out).ts = t;
            (*out).pic = if t == 0 {
                NV_ENC_PIC_TYPE_IDR
            } else if reference_last && i > 0 {
                NV_ENC_PIC_TYPE_B
            } else {
                NV_ENC_PIC_TYPE_P
            };
        }
    };
    if p.encodePicFlags & NV_ENC_PIC_FLAG_EOS.0 != 0 {
        assign(enc, false);
        return OK;
    }
    enc.waiting.push((p.outputBitstream.cast(), p.inputTimeStamp));
    let n = enc.n;
    enc.n += 1;
    if n % (enc.b + 1) == 0 {
        assign(enc, true);
        OK
    } else {
        NV_ENC_ERR_NEED_MORE_INPUT
    }
});
fake!(nvEncLockBitstream(_e: *mut c_void, p: *mut NV_ENC_LOCK_BITSTREAM) {
    let p = &mut *p;
    let out = &*p.outputBitstream.cast::<Out>();
    p.bitstreamBufferPtr = PATTERN.as_ptr() as *mut c_void;
    p.bitstreamSizeInBytes = picture_len(out.ts);
    p.outputTimeStamp = out.ts;
    p.pictureType = out.pic;
    p.frameAvgQP = 27;
    OK
});
fake!(nvEncUnlockBitstream(_e: *mut c_void, _b: *mut c_void) { OK });
fake!(nvEncGetSequenceParams(_e: *mut c_void, p: *mut NV_ENC_SEQUENCE_PARAM_PAYLOAD) {
    let p = &mut *p;
    let k = 16.min(p.inBufferSize as usize);
    core::ptr::copy_nonoverlapping(PATTERN.as_ptr(), p.spsppsBuffer.cast::<u8>(), k);
    *p.outSPSPPSPayloadSize = k as u32;
    OK
});
fake!(nvEncRegisterResource(_e: *mut c_void, p: *mut NV_ENC_REGISTER_RESOURCE) {
    (*p).registeredResource = Box::into_raw(Box::new(Reg { fmt: (*p).bufferFormat })).cast();
    OK
});
fake!(nvEncUnregisterResource(_e: *mut c_void, r: *mut c_void) {
    drop(Box::from_raw(r.cast::<Reg>()));
    OK
});
fake!(nvEncMapInputResource(_e: *mut c_void, p: *mut NV_ENC_MAP_INPUT_RESOURCE) {
    let p = &mut *p;
    p.mappedResource = p.registeredResource;
    p.mappedBufferFmt = (*p.registeredResource.cast::<Reg>()).fmt;
    OK
});
fake!(nvEncUnmapInputResource(_e: *mut c_void, _m: *mut c_void) { OK });
fake!(nvEncReconfigureEncoder(_e: *mut c_void, _p: *mut NV_ENC_RECONFIGURE_PARAMS) { OK });
fake!(nvEncDestroyEncoder(e: *mut c_void) {
    *ENC.lock().unwrap() = None;
    drop(Box::from_raw(e.cast::<Enc>()));
    OK
});
unsafe extern "system" fn nvEncGetLastErrorString(_e: *mut c_void) -> *const c_char {
    hit(C::nvEncGetLastErrorString);
    c"".as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn NvEncodeAPICreateInstance(
    t: *mut NV_ENCODE_API_FUNCTION_LIST,
) -> NVENCSTATUS {
    hit(C::NvEncodeAPICreateInstance);
    let t = unsafe { &mut *t };
    t.nvEncOpenEncodeSessionEx = Some(nvEncOpenEncodeSessionEx);
    t.nvEncGetEncodeGUIDCount = Some(nvEncGetEncodeGUIDCount);
    t.nvEncGetEncodeGUIDs = Some(nvEncGetEncodeGUIDs);
    t.nvEncGetEncodeProfileGUIDCount = Some(nvEncGetEncodeProfileGUIDCount);
    t.nvEncGetEncodeProfileGUIDs = Some(nvEncGetEncodeProfileGUIDs);
    t.nvEncGetInputFormatCount = Some(nvEncGetInputFormatCount);
    t.nvEncGetInputFormats = Some(nvEncGetInputFormats);
    t.nvEncGetEncodeCaps = Some(nvEncGetEncodeCaps);
    t.nvEncGetEncodePresetCount = Some(nvEncGetEncodePresetCount);
    t.nvEncGetEncodePresetGUIDs = Some(nvEncGetEncodePresetGUIDs);
    t.nvEncGetEncodePresetConfigEx = Some(nvEncGetEncodePresetConfigEx);
    t.nvEncInitializeEncoder = Some(nvEncInitializeEncoder);
    t.nvEncCreateBitstreamBuffer = Some(nvEncCreateBitstreamBuffer);
    t.nvEncDestroyBitstreamBuffer = Some(nvEncDestroyBitstreamBuffer);
    t.nvEncEncodePicture = Some(nvEncEncodePicture);
    t.nvEncLockBitstream = Some(nvEncLockBitstream);
    t.nvEncUnlockBitstream = Some(nvEncUnlockBitstream);
    t.nvEncGetSequenceParams = Some(nvEncGetSequenceParams);
    t.nvEncRegisterResource = Some(nvEncRegisterResource);
    t.nvEncUnregisterResource = Some(nvEncUnregisterResource);
    t.nvEncMapInputResource = Some(nvEncMapInputResource);
    t.nvEncUnmapInputResource = Some(nvEncUnmapInputResource);
    t.nvEncReconfigureEncoder = Some(nvEncReconfigureEncoder);
    t.nvEncGetLastErrorString = Some(nvEncGetLastErrorString);
    t.nvEncDestroyEncoder = Some(nvEncDestroyEncoder);
    OK
}
