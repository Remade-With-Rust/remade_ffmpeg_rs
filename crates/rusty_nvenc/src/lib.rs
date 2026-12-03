//! `rusty_nvenc`: a pure-Rust front end to NVIDIA's NVENC hardware encoder.
//!
//! NVENC is hardware. It is reached through NVIDIA's own driver library
//! (`libnvidia-encode.so.1` on Linux, `nvEncodeAPI64.dll` on Windows), which
//! this crate does not replace. What it replaces is the C layer above the
//! driver: the header, the bindings generator and the loader. Nothing here
//! needs a C toolchain, `bindgen`, a `-sys` crate or a build script; the
//! driver is opened at run time.
//!
//! # Status
//!
//! Early: 0.1 is a Linux-only H.264 encode path, validated at constant QP.
//! The API is unstable.
//!
//! - [`abi`]: the NVENC API 12.1 structs, enums, GUIDs and version constants,
//!   each checked at compile time against the real header's layout.
//! - [`Driver`]: loads the driver, reads the newest API version it supports,
//!   and fetches its function table.
//! - `CudaContext`: a CUDA context on one GPU, for the device memory
//!   frames are uploaded to.
//! - `Session`: an encode session, and what the GPU's encoder can do
//!   ([`CodecCapabilities`]).
//! - [`Encoder`]: H.264 at constant QP from NV12 frames, in synchronous
//!   mode.
//!
//! Not here yet: HEVC and AV1 encoding (their definitions and capability
//! queries are present), bitrate rate control, decode timestamps for B-frame
//! streams, and Windows (the loader is a stub there). Nothing is tuned for
//! speed yet.
//!
//! # Platforms
//!
//! | Target | ABI layout proof | [`Driver::load`] |
//! |---|---|---|
//! | Linux x86-64 | yes | loads `libnvidia-encode.so.1`; [`Encoder`] encodes |
//! | Windows x86-64 | yes | [`Error::Unsupported`] for now (planned) |
//! | anything else, wasm included | constants only | [`Error::Unsupported`] |
//!
//! The crate builds everywhere. Where NVENC cannot work, loading reports
//! [`Error::Unsupported`]; it never panics and never falls back to software.
//!
//! # Example
//!
//! ```no_run
//! use rusty_nvenc::{Config, Encoder, Frame, RateControl};
//!
//! # fn main() -> Result<(), rusty_nvenc::Error> {
//! let (width, height) = (1280, 720);
//! let mut config = Config::h264(width, height);
//! config.rate_control = RateControl::const_qp(23);
//! let mut encoder = Encoder::new(&config)?;
//!
//! let nv12 = vec![128u8; (width * height * 3 / 2) as usize];
//! let mut stream = Vec::new();
//! for i in 0..60 {
//!     let frame = Frame::from_nv12(&nv12, width, height, i)?;
//!     if let Some(packet) = encoder.encode(&frame)? {
//!         stream.extend_from_slice(&packet.data);
//!     }
//! }
//! encoder.finish()?;
//! while let Some(packet) = encoder.receive_packet()? {
//!     stream.extend_from_slice(&packet.data);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! On a machine without an NVIDIA GPU, [`Encoder::new`] returns a typed
//! [`Error`] ([`Error::NoDriver`], [`Error::NoCuda`], [`Error::Unsupported`]).
//!
//! # Threads
//!
//! | Type | `Send` | `Sync` | Why |
//! |---|---|---|---|
//! | [`Driver`] | yes | yes | a library handle and a function table that never changes |
//! | `CudaContext` | yes | yes | CUDA contexts are made current per thread, around each call |
//! | `Session` | yes | no | the driver allows one call at a time per session, from any thread |
//! | [`Encoder`] | yes | no | it owns a session and everything made from it |
//!
//! No CUDA context is ever left current on a thread: each driver call pushes
//! the context and pops it again, so it does not matter which thread
//! creates, uses or drops any of these.
//!
//! # `unsafe`
//!
//! The crate root denies `unsafe_code`. It is allowed in four modules, all
//! private, each behind a safe public API: the driver loader, the CUDA
//! device, the session, and the encoder (one self-borrow and its `Send`
//! implementation). Every block carries a `// SAFETY:` comment.

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod abi;
mod caps;
mod config;
mod error;
mod version;

#[cfg(feature = "stage-timing")]
#[doc(hidden)]
pub mod probe;
#[cfg(all(
    not(feature = "stage-timing"),
    target_os = "linux",
    target_arch = "x86_64"
))]
mod probe;

#[allow(unsafe_code)]
mod loader;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod device;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod encoder;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
mod encoder_stub;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod session;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod timestamps;

pub use caps::{BufferFormat, Codec, CodecCapabilities, Preset, Profile, Tuning};
#[cfg(feature = "fault-injection")]
pub use config::Fault;
pub use config::{Config, EntropyCoding, Frame, H264Options, Packet, PictureType, RateControl};
pub use error::{Error, Status};
pub use loader::Driver;
pub use version::ApiVersion;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use device::cuda::CudaContext;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use encoder::Encoder;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
pub use encoder_stub::Encoder;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use session::{probe_session, Session};

/// Compiles the README's Rust examples as doctests, so that the page shown
/// on crates.io cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
