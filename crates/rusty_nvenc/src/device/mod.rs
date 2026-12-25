//! GPU devices an encode session can run on: a CUDA context, or on Windows a
//! Direct3D 11 device.

use core::ffi::c_void;
use std::sync::Arc;

use crate::{abi, CudaContext, Error};

pub(crate) mod cuda;
pub(crate) mod cuda_picture;
#[cfg(target_os = "windows")]
pub(crate) mod d3d11;
pub(crate) mod event;

/// What a session runs on.
#[derive(Clone, Debug)]
pub(crate) enum Device {
    Cuda(Arc<CudaContext>),
    #[cfg(target_os = "windows")]
    D3d11(d3d11::D3d11Device),
}

impl Device {
    /// Makes the device ready for driver calls on this thread. A CUDA context
    /// must be current; a Direct3D 11 device needs nothing.
    #[inline]
    pub(crate) fn make_current(&self) -> Result<Option<cuda::CurrentGuard<'_>>, Error> {
        match self {
            Self::Cuda(cuda) => cuda.make_current().map(Some),
            #[cfg(target_os = "windows")]
            Self::D3d11(_) => Ok(None),
        }
    }

    /// An error if the device is known to be lost or broken. Asks the driver,
    /// waits for nothing.
    pub(crate) fn check_alive(&self) -> Result<(), Error> {
        match self {
            Self::Cuda(cuda) => cuda.check_alive(),
            #[cfg(target_os = "windows")]
            Self::D3d11(device) => device.lost().map_or(Ok(()), Err),
        }
    }

    /// The context, if this is one.
    pub(crate) fn cuda(&self) -> Option<&Arc<CudaContext>> {
        match self {
            Self::Cuda(cuda) => Some(cuda),
            #[cfg(target_os = "windows")]
            Self::D3d11(_) => None,
        }
    }

    /// The device type and pointer `nvEncOpenEncodeSessionEx` takes.
    pub(crate) fn to_abi(&self) -> (abi::NV_ENC_DEVICE_TYPE, *mut c_void) {
        match self {
            Self::Cuda(cuda) => (abi::NV_ENC_DEVICE_TYPE_CUDA, cuda.as_ptr()),
            #[cfg(target_os = "windows")]
            Self::D3d11(device) => (abi::NV_ENC_DEVICE_TYPE_DIRECTX, device.as_raw()),
        }
    }
}
