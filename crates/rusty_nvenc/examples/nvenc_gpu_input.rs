//! Frames that are already on the GPU: every way in, side by side.
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_gpu_input -- cuda
//! cargo run --release -p rusty_nvenc --example nvenc_gpu_input -- d3d11
//! # width height, frames per block, rounds:
//! cargo run --release -p rusty_nvenc --example nvenc_gpu_input -- cuda 3840 2160 60 20
//! ```
//!
//! `cuda` compares a frame in CPU memory with the same frame in CUDA device
//! memory, copied on the GPU (`send_cuda`) and read where it is
//! (`send_cuda_in_place`). The picture is laid out as a decoder leaves it,
//! chroma below eight more rows than the picture has.
//!
//! `d3d11` (Windows) compares separate textures with the slices of one array
//! that are larger than the picture, both from a pool of 24, and with a copy of
//! each slice into a texture of the encoder's own. Two arms show what a pool
//! larger than the registration limit costs.
//!
//! The configuration is the low-latency one (P1, ultra low latency, CBR, no
//! output delay), so each call returns its own packet, and what is timed is
//! that call. The arms take turns in blocks, in an order that rotates every
//! round. The first arm is there twice ("again"): the difference between the
//! two is the noise floor, and a smaller one between other arms says nothing.
//! Each arm's line ends with its work: a hash of its stream, which must be the
//! same for all, registrations, and the bytes copied per frame, from CPU
//! memory and on the GPU. Exit status 1 if a stream differs.
//!
//! Times need `--release`: a debug build prints the work only.

use std::process::ExitCode;
use std::time::Instant;

use rusty_nvenc::{Bitrate, Config, Encoder, Error, Packet, Preset, RateControl, Tuning};

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

/// Pictures in the rotation.
const POOL: usize = 24;

type Send = Box<dyn FnMut(&mut Encoder, usize) -> Result<Option<Packet>, Error>>;

struct Arm {
    name: &'static str,
    encoder: Encoder,
    send: Send,
    /// Bytes the arm copies on the GPU by itself for each frame.
    copies: usize,
    ms: Vec<f64>,
    hash: u64,
    frames: usize,
}

impl Arm {
    // Used where there is an input to compare: Windows and Linux on x86-64.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "windows", target_os = "linux")
        )),
        allow(dead_code)
    )]
    fn new(name: &'static str, encoder: Encoder, send: Send) -> Self {
        Self {
            name,
            encoder,
            send,
            copies: 0,
            ms: Vec::new(),
            hash: 0xcbf2_9ce4_8422_2325,
            frames: 0,
        }
    }
}

fn config(w: u32, h: u32) -> Config {
    let mut c = Config::hevc(w, h);
    c.frame_rate = (60, 1);
    c.preset = Preset::P1;
    c.tuning = Tuning::UltraLowLatency;
    let mut b = Bitrate::new(20_000_000);
    b.vbv_buffer_size = b.one_frame_vbv(c.frame_rate);
    c.rate_control = RateControl::Cbr(b);
    c.gop_length = Some(Config::INFINITE_GOP);
    c.b_frames = Some(0);
    c.output_delay = Some(0);
    c
}

/// NV12 pictures with motion and noise, rows without padding.
fn pictures(w: usize, h: usize) -> Vec<Vec<u8>> {
    let mut seed = 0x9e37_79b9u32;
    (0..POOL)
        .map(|t| {
            (0..w * h * 3 / 2)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let (x, y) = (i % w, i / w);
                    (((x + 7 * t) / 3 + (y + 3 * t) / 5) as u8).wrapping_add((seed >> 28) as u8)
                })
                .collect()
        })
        .collect()
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod cuda {
    use super::*;
    use core::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use rusty_nvenc::abi::{
        Zeroed, CUDA_MEMCPY2D, CU_MEMORYTYPE_DEVICE as DEVICE, CU_MEMORYTYPE_HOST as HOST,
    };
    use rusty_nvenc::{CudaContext, CudaFrame, CudaPicture, CudaPlanes, Frame, PixelFormat};
    use std::sync::Arc;

    #[cfg(target_os = "windows")]
    fn symbol(name: &CStr) -> *mut c_void {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const c_char) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        // SAFETY: two NUL-terminated names; the library stays loaded.
        unsafe { GetProcAddress(LoadLibraryA(c"nvcuda.dll".as_ptr()), name.as_ptr()) }
    }

    #[cfg(target_os = "linux")]
    fn symbol(name: &CStr) -> *mut c_void {
        extern "C" {
            fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        // SAFETY: two NUL-terminated names; the library stays loaded.
        unsafe { dlsym(dlopen(c"libcuda.so.1".as_ptr(), 2), name.as_ptr()) }
    }

    /// Calls a CUDA driver function by name.
    macro_rules! cu {
        ($name:ident($($arg:expr => $ty:ty),*)) => {{
            const NAME: &str = concat!(stringify!($name), "\0");
            let f = CStr::from_bytes_until_nul(NAME.as_bytes()).map_or(core::ptr::null_mut(), symbol);
            let code = if f.is_null() {
                -1
            } else {
                // SAFETY: the export of this name has these parameters
                // (`cuda.h`), and the arguments are live.
                unsafe {
                    let f: unsafe extern "system" fn($($ty),*) -> c_int = core::mem::transmute(f);
                    f($($arg),*)
                }
            };
            if code == 0 { Ok(()) } else { Err(Error::Cuda { call: stringify!($name), code }) }
        }};
    }

    /// A picture in device memory, made as a decoder would.
    fn upload(context: *mut c_void, f: &[u8], w: u32, h: u32) -> Result<CudaPicture, Error> {
        let (mut luma, mut pitch, rows) = (0u64, 0usize, h + 8);
        cu!(cuMemAllocPitch_v2(
            &mut luma => *mut u64, &mut pitch => *mut usize, w as usize => usize,
            (rows + rows / 2) as usize => usize, 16 => c_uint
        ))?;
        let chroma = luma + pitch as u64 * u64::from(rows);
        let (y, uv) = f.split_at((w * h) as usize);
        for (to, from, rows) in [(luma, y, h), (chroma, uv, h / 2)] {
            let mut c = CUDA_MEMCPY2D::ZERO;
            c.srcMemoryType = HOST;
            c.srcHost = from.as_ptr().cast();
            c.srcPitch = w as usize;
            c.dstMemoryType = DEVICE;
            c.dstDevice = to;
            c.dstPitch = pitch;
            c.WidthInBytes = w as usize;
            c.Height = rows as usize;
            cu!(cuMemcpy2D_v2(&c => *const CUDA_MEMCPY2D))?;
        }
        let planes = CudaPlanes {
            context,
            luma,
            chroma,
            pitch,
            width: w,
            height: h,
            format: PixelFormat::Nv12,
        };
        // SAFETY: the memory is never freed; it goes with the process.
        unsafe { CudaPicture::from_raw(planes, ()) }
    }

    pub fn arms(w: u32, h: u32) -> Result<Vec<Arm>, Error> {
        let c = config(w, h);
        let source = Arc::new(pictures(w as usize, h as usize));
        // This context stays current on this thread, as a CUDA program's is.
        let mut context = core::ptr::null_mut();
        cu!(cuInit(0 => c_uint))?;
        cu!(cuCtxCreate_v2(&mut context => *mut *mut c_void, 0 => c_uint, 0 => c_int))?;
        // SAFETY: never destroyed; it goes with the process.
        let cuda = Arc::new(unsafe { CudaContext::from_raw(context, ()) }?);
        let device: Vec<_> = source
            .iter()
            .map(|f| upload(context, f, w, h))
            .collect::<Result<_, _>>()?;
        let device = Arc::new(device);
        let host = || -> Send {
            let source = Arc::clone(&source);
            Box::new(move |e, i| e.encode(&Frame::from_nv12(&source[i % POOL], w, h, i as u64)?))
        };
        let new = || Encoder::with_cuda(&c, &cuda);
        let mut in_place = new()?;
        in_place.set_registration_limit(POOL)?;
        let (a, b) = (Arc::clone(&device), device);
        Ok(vec![
            Arm::new("CPU memory", new()?, host()),
            Arm::new("CPU memory again", new()?, host()),
            Arm::new(
                "device, copied",
                new()?,
                Box::new(move |e, i| e.encode_cuda(&CudaFrame::new(&a[i % POOL], i as u64))),
            ),
            Arm::new(
                "device, in place",
                in_place,
                Box::new(move |e, i| {
                    e.encode_cuda_in_place(&CudaFrame::new(&b[i % POOL], i as u64), ())
                }),
            ),
        ])
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
mod d3d11 {
    use super::*;
    use rusty_nvenc::{D3d11Device, D3d11Texture, PixelFormat, TextureFrame};

    fn in_turn(pool: Vec<D3d11Texture>) -> Send {
        Box::new(move |e, i| e.encode_texture(&TextureFrame::new(&pool[i % POOL], i as u64)))
    }

    pub fn arms(w: u32, h: u32) -> Result<Vec<Arm>, Error> {
        let c = config(w, h);
        let source = pictures(w as usize, h as usize);
        let device = D3d11Device::create()?;
        let fill = |pool: Vec<D3d11Texture>| -> Result<Vec<D3d11Texture>, Error> {
            pool.iter()
                .zip(&source)
                .map(|(t, f)| {
                    let t = t.cropped(w, h)?;
                    t.write(f, w as usize)?;
                    Ok(t)
                })
                .collect()
        };
        let separate = (0..POOL)
            .map(|_| device.create_texture(PixelFormat::Nv12, w, h))
            .collect::<Result<_, _>>()?;
        let separate = fill(separate)?;
        let slices = device.create_texture_array(PixelFormat::Nv12, w, h + 8, POOL as u32)?;
        let slices = fill(slices)?;
        let own = device.create_texture(PixelFormat::Nv12, w, h)?;
        let new = |limit| {
            let mut e = Encoder::with_d3d11(&c, &device)?;
            e.set_registration_limit(limit)?;
            Ok::<_, Error>(e)
        };
        let lent = slices.clone();
        let mut arms = vec![
            Arm::new("textures", new(POOL)?, in_turn(separate.clone())),
            Arm::new("textures again", new(POOL)?, in_turn(separate.clone())),
            Arm::new("textures, limit 16", new(16)?, in_turn(separate)),
            Arm::new("larger slices, limit 16", new(16)?, in_turn(slices)),
            Arm::new(
                "slices, copied out",
                new(16)?,
                Box::new(move |e, i| {
                    own.copy_from(&lent[i % POOL])?;
                    e.encode_texture(&TextureFrame::new(&own, i as u64))
                }),
            ),
        ];
        if let Some(copying) = arms.last_mut() {
            copying.copies = (w * h * 3 / 2) as usize;
        }
        Ok(arms)
    }
}

fn arms(kind: &str, w: u32, h: u32) -> Result<Vec<Arm>, Error> {
    match kind {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        ))]
        "cuda" => cuda::arms(w, h),
        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        "d3d11" => d3d11::arms(w, h),
        _ => {
            let _ = (w, h, config(w, h), pictures(2, 2));
            Err(Error::Unsupported {
                reason: "say `cuda` (Linux or Windows x86-64) or `d3d11` (Windows)",
            })
        }
    }
}

fn run() -> Result<bool, Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize, default: u32| {
        args.get(i)
            .and_then(|a| a.parse::<u32>().ok())
            .unwrap_or(default)
    };
    let (w, h) = (number(1, 1920), number(2, 1080));
    let (block, rounds) = (number(3, 60) as usize, number(4, 30) as usize);
    let mut arms = arms(args.first().map_or("", String::as_str), w, h)?;
    let count = arms.len();
    println!("{w}x{h}, {rounds} rounds of {block} frames per arm, pool of {POOL}");
    for round in 0..=rounds {
        for k in 0..count {
            // Forwards, then backwards, starting one further on each time.
            let turn = if round % 2 == 0 { k } else { count - 1 - k };
            let arm = &mut arms[(turn + round / 2) % count];
            for _ in 0..block {
                let start = Instant::now();
                let packet = (arm.send)(&mut arm.encoder, arm.frames)?;
                let ms = start.elapsed().as_secs_f64() * 1e3;
                let packet = packet.ok_or(Error::InvalidCall {
                    reason: "no packet came back for a frame with output delay 0",
                })?;
                for &b in &packet.data {
                    arm.hash = (arm.hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
                }
                arm.encoder.recycle_packet(packet);
                arm.frames += 1;
                // The first round warms up.
                if round > 0 {
                    arm.ms.push(ms);
                }
            }
        }
    }
    let timed = !cfg!(debug_assertions);
    if timed {
        println!("milliseconds per call: p50 / p99 / mean; the work of each arm");
    } else {
        println!("no times from a debug build, run it with --release; the work of each arm");
    }
    let want = arms[0].hash;
    let mut good = true;
    for arm in &mut arms {
        arm.ms.sort_by(f64::total_cmp);
        let n = arm.ms.len().max(1);
        let at = |p: usize| arm.ms.get((n - 1) * p / 100).copied().unwrap_or(0.0);
        let stats = arm.encoder.input_stats();
        let times = if timed {
            let mean = arm.ms.iter().sum::<f64>() / n as f64;
            format!("{:.3} / {:.3} / {mean:.3}", at(50), at(99))
        } else {
            String::from("not timed")
        };
        println!(
            "{:<24} {times}   stream {:016x}, {} frames, {} registrations, \
             copied per frame: {} bytes from CPU memory, {} on the GPU",
            arm.name,
            arm.hash,
            arm.frames,
            stats.registrations,
            stats.host_bytes / arm.frames as u64,
            stats.device_bytes / arm.frames as u64 + arm.copies as u64,
        );
        good &= arm.hash == want;
    }
    println!("streams {}", if good { "identical" } else { "DIFFER" });
    Ok(good)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}
