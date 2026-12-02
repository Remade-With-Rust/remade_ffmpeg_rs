//! GPU devices an encode session can run on.
//!
//! Only CUDA so far, and only as much of it as opening a session needs. The
//! Direct3D 11 device arrives with the Windows release.

pub(crate) mod cuda;
