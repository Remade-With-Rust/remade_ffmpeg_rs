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
//! H.264, HEVC and AV1 encoding on Linux and Windows x86-64, at constant QP
//! or under rate control ([`RateControl::Cbr`], [`RateControl::Vbr`],
//! [`RateControl::ConstantQuality`]), each byte-identical to FFmpeg's NVENC
//! encoders at matched settings. The API is unstable.
//!
//! - [`abi`]: the NVENC API 12.1 structs, enums, GUIDs and version constants,
//!   each checked at compile time against the real header's layout. The
//!   encoder speaks API 12.2 or 13.0 where a configuration needs it
//!   ([`Config::required_api`]).
//! - [`Driver`]: loads the driver, reads the newest API version it supports,
//!   and fetches its function table.
//! - `CudaContext`: a CUDA context on one GPU, for the device memory
//!   frames are uploaded to, or a borrowed one of yours.
//! - `Session`: an encode session, and what the GPU's encoder can do
//!   ([`CodecCapabilities`]).
//! - [`Encoder`]: H.264, HEVC and AV1, from 8-bit NV12
//!   frames, or for HEVC Main 10 and 10-bit AV1 from 10-bit P010 frames
//!   ([`P010Frame`]), also from planar 4:2:0 and BGRA ([`HostFrame`]). AV1
//!   needs an RTX 40 series GPU or later. Frames on the GPU are taken as they
//!   are: `CudaPicture`, and `D3d11Texture` on Windows.
//! - [`WatchedEncoder`]: the encoder with a time limit on every call.
//!
//! For low-latency streaming: [`Tuning::UltraLowLatency`], an infinite GOP
//! ([`Config::INFINITE_GOP`]) with an IDR on request ([`Frame::force_keyframe`]),
//! [`Config::zero_reorder_delay`], and bitrate changes in place
//! (`Encoder::reconfigure`). After a lost frame, `Encoder::invalidate_from` or
//! [`Config::intra_refresh`] go on without a keyframe.
//!
//! Not here yet: Direct3D 12 and Vulkan input, 4:4:4 and lossless.
//!
//! # Platforms
//!
//! | Target | ABI layout proof | [`Driver::load`] |
//! |---|---|---|
//! | Linux x86-64 | yes | loads `libnvidia-encode.so.1`; [`Encoder`] encodes |
//! | Windows x86-64 | yes | loads `nvEncodeAPI64.dll` from `System32`; [`Encoder`] encodes |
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
//! HEVC is the same with [`Config::hevc`]; for 10-bit input set
//! [`Config::pixel_format`] to [`PixelFormat::P010`] and send
//! [`P010Frame`]s (16-bit samples, the ten bits in the high bits):
//!
//! ```no_run
//! use rusty_nvenc::{Config, Encoder, Frame, PixelFormat};
//!
//! # fn main() -> Result<(), rusty_nvenc::Error> {
//! let (width, height) = (1920, 1080);
//! let mut config = Config::hevc(width, height);
//! config.pixel_format = PixelFormat::P010; // Main 10
//! let mut encoder = Encoder::new(&config)?;
//! let p010 = vec![512u16 << 6; (width * height * 3 / 2) as usize];
//! let frame = Frame::from_p010(&p010, width, height, 0)?;
//! let _ = encoder.encode(&frame)?;
//! # Ok(())
//! # }
//! ```
//!
//! AV1 is [`Config::av1`], with [`Av1Options`] on `config.av1`. Its QP is
//! AV1's quantizer index (0 to 255), and each packet is one temporal unit of
//! low-overhead OBUs, the sequence header in front of every key frame:
//!
//! ```no_run
//! use rusty_nvenc::{Config, Encoder, Frame, RateControl};
//!
//! # fn main() -> Result<(), rusty_nvenc::Error> {
//! let (width, height) = (1280, 720);
//! let mut config = Config::av1(width, height);
//! config.rate_control = RateControl::const_qp(120);
//! // Error::UnsupportedConfig on a GPU older than the RTX 40 series.
//! let mut encoder = Encoder::new(&config)?;
//! let nv12 = vec![128u8; (width * height * 3 / 2) as usize];
//! let frame = Frame::from_nv12(&nv12, width, height, 0)?;
//! let _ = encoder.encode(&frame)?;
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
//! | `CudaPicture` | yes | yes | a description of the caller's memory that never changes, and its owner |
//! | `PinnedBuffer` | yes | yes | owned page-locked memory, like a `Box<[S]>` |
//!
//! No CUDA context is ever left current on a thread: each driver call pushes
//! the context and pops it again, so it does not matter which thread
//! creates, uses or drops any of these.
//!
//! # `unsafe`
//!
//! The crate root denies `unsafe_code`. It is allowed in four private
//! modules: the driver loader, the devices (CUDA, Direct3D 11, and the pictures,
//! events and priorities that go with them), the session, and the encoder (one
//! self-borrow and its `Send` implementation). Their public API is safe, except
//! for the functions that take the caller's raw handles, which are `unsafe fn`s
//! with a `# Safety` section. Every block carries a `// SAFETY:` comment.

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod abi;
mod caps;
mod config;
mod error;
mod host_frame;
mod input;
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
mod newer_api;
mod rate;
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
mod recovery;
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
mod signalling;
mod version;
mod watched;

#[cfg(feature = "stage-timing")]
#[doc(hidden)]
pub mod probe;
#[cfg(all(
    not(feature = "stage-timing"),
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod probe;

#[allow(unsafe_code)]
mod loader;

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(unsafe_code)]
mod device;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(unsafe_code)]
mod encoder;
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
mod encoder_stub;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
#[allow(unsafe_code)]
mod session;
#[cfg(any(
    test,
    all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )
))]
mod timestamps;

pub use caps::{BufferFormat, Codec, CodecCapabilities, Preset, Profile, Tuning};
#[cfg(feature = "fault-injection")]
pub use config::Fault;
pub use config::{
    Av1Color, Av1Options, Bitrate, Config, CudaWait, EntropyCoding, Frame, H264Options,
    HevcOptions, P010Frame, Packet, PacketRef, PictureType, PixelFormat, RateControl, Sample,
};
pub use error::{Error, Status};
pub use host_frame::HostFrame;
pub use input::InputStats;
pub use loader::Driver;
pub use newer_api::LookaheadLevel;
pub use rate::{Lookahead, MultiPass, TargetQuality};
pub use recovery::IntraRefresh;
pub use signalling::{ColorDescription, ContentLight, HdrMetadata, MasteringDisplay};
pub use version::ApiVersion;
pub use watched::WatchedEncoder;

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use device::cuda::{CudaContext, PinnedBuffer};
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use device::cuda_picture::{CudaFrame, CudaPicture, CudaPlanes};
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
pub use device::d3d11::priority::{GpuPriorityClass, GpuProcessPriority};
#[cfg(all(target_arch = "x86_64", target_os = "windows"))]
pub use device::d3d11::{D3d11Device, D3d11Texture, TextureFrame};
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use encoder::Encoder;
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
pub use encoder_stub::Encoder;
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
pub use session::{probe_session, Session};

/// Compiles the README's Rust examples as doctests, so that the page shown
/// on crates.io cannot drift from the API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
