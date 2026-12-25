//! `rusty_nvdec`: a pure-Rust front end to NVIDIA's NVDEC hardware video
//! decoder.
//!
//! NVDEC is hardware. It is reached through NVIDIA's own driver library
//! (`libnvcuvid.so.1` on Linux, `nvcuvid.dll` on Windows), which this crate
//! does not replace. What it replaces is the C layer above the driver: the
//! headers, the bindings generator and the loader. Nothing here needs a C
//! toolchain, `bindgen`, a `-sys` crate or a build script; the driver is
//! opened at run time. It is the decoding twin of `rusty_nvenc`.
//!
//! - [`Decoder`]: H.264, HEVC, VP9, AV1, VP8, MPEG-1, MPEG-2, MPEG-4 part 2
//!   and VC-1 in; NV12, P010 and P012 frames out, or three planes for HEVC
//!   4:4:4, in display order and cropped, in host memory or as CUDA device
//!   memory.
//! - [`Metadata`]: HDR10, captions and time codes that come with a picture.
//! - `Driver::capabilities`: what the GPU can decode.
//! - [`abi`]: the NVDEC API 12.1 structs, enums and constants, each checked
//!   at compile time against the real headers' layout.
//!
//! # Example
//!
//! ```no_run
//! use rusty_nvdec::{Codec, Config, Decoder};
//!
//! # fn main() -> Result<(), rusty_nvdec::Error> {
//! # let packets: Vec<Vec<u8>> = Vec::new();
//! let mut decoder = Decoder::new(&Config::new(Codec::H264))?;
//! let mut show = |decoder: &mut Decoder| -> Result<(), rusty_nvdec::Error> {
//!     while let Some(frame) = decoder.receive_frame()? {
//!         let info = frame.info();
//!         println!("{} x {} at {}", info.width, info.height, info.timestamp);
//!     }
//!     Ok(())
//! };
//! for (i, packet) in packets.iter().enumerate() {
//!     decoder.send_packet(packet, Some(i as i64))?; // Annex B
//!     show(&mut decoder)?;
//! }
//! decoder.finish()?;
//! show(&mut decoder)?;
//! # Ok(())
//! # }
//! ```
//!
//! On a machine without an NVIDIA GPU, [`Decoder::new`] returns a typed
//! [`Error`] ([`Error::NoDriver`], [`Error::NoCuda`], [`Error::Unsupported`]);
//! nothing panics and nothing falls back to software.
//!
//! # Platforms
//!
//! Linux x86-64 and Windows x86-64. The crate builds everywhere else too,
//! WebAssembly included; there [`Decoder::new`] returns
//! [`Error::Unsupported`], and what has CUDA types in it (`CudaContext`,
//! `GpuFrame` and the methods with them, `Driver::capabilities`) is missing.
//!
//! # Threads
//!
//! `Driver` and `CudaContext` are `Send` and `Sync` and can be shared by many
//! decoders. A `Decoder` is `Send`: any thread may use it, one at a time. No
//! CUDA context is ever left current on a thread.
//!
//! # `unsafe`
//!
//! The crate root denies `unsafe_code`. It is allowed in four modules, all
//! private, each behind a safe public API: the driver loader, the CUDA
//! context, the hardware decoder, and the decoder with its callbacks. Every
//! block carries a `// SAFETY:` comment.

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod abi;
mod caps;
mod config;
mod error;
mod frame;
mod metadata;

#[allow(unsafe_code)]
mod loader;

#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )
))]
mod av1;
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
mod bitstream;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(unsafe_code)]
mod cuda;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(unsafe_code)]
mod decoder;
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
mod decoder_stub;
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )
))]
mod geometry;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(unsafe_code)]
mod hardware;

pub use caps::Capabilities;
#[cfg(feature = "fault-injection")]
#[doc(hidden)]
pub use config::Fault;
pub use config::{ChromaFormat, Codec, Config, Wait};
pub use error::Error;
pub use frame::{DecodeStatus, Frame, FrameInfo, FrameRef, PictureType, PixelFormat, VideoFormat};
pub use loader::Driver;
pub use metadata::{MasteringDisplay, Metadata, TimeCode};

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use cuda::CudaContext;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use decoder::{Decoder, GpuFrame};
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
pub use decoder_stub::Decoder;

/// Compiles the README's Rust examples as doctests, so that the page shown
/// on crates.io cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
