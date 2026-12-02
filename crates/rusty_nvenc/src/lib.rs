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
//! Early. This is bricks B0 to B2 of `docs/plans/nvenc-enc.md`:
//!
//! - [`abi`]: the NVENC API 12.1 structs, enums, GUIDs and version constants,
//!   each checked at compile time against the real header's layout.
//! - [`Driver`]: loads the driver, reads the newest API version it supports,
//!   and fetches its function table.
//! - [`probe_session`]: opens and closes one encode session on a CUDA
//!   context, to answer whether the machine can encode at all.
//!
//! It cannot encode a frame yet.
//!
//! # Platforms
//!
//! | Target | ABI layout proof | [`Driver::load`] |
//! |---|---|---|
//! | Linux x86-64 | yes | loads `libnvidia-encode.so.1` |
//! | Windows x86-64 | yes | [`Error::Unsupported`] for now (planned) |
//! | anything else, wasm included | constants only | [`Error::Unsupported`] |
//!
//! The crate builds everywhere. Where NVENC cannot work, loading reports
//! [`Error::Unsupported`]; it never panics and never falls back to software.
//!
//! # Example
//!
//! ```no_run
//! match rusty_nvenc::Driver::load() {
//!     Ok(driver) => println!("NVENC API up to {}", driver.max_supported_version()),
//!     Err(e) => println!("no NVENC here: {e}"),
//! }
//! ```
//!
//! # `unsafe`
//!
//! The crate root denies `unsafe_code`. It is allowed in three modules, all
//! private, each behind a safe public API: the driver loader, the CUDA device
//! and the session probe. Every block carries a `// SAFETY:` comment.

#![deny(unsafe_code)]
#![warn(missing_docs)]

pub mod abi;
mod error;
mod version;

#[allow(unsafe_code)]
mod loader;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod device;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(unsafe_code)]
mod session;

pub use error::{Error, Status};
pub use loader::Driver;
pub use version::ApiVersion;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use device::cuda::CudaContext;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use session::probe_session;
