//! Opening an encode session.
//!
//! For now this module holds one probe: open a session on a CUDA context and
//! destroy it again. It answers whether NVENC is usable on this machine at
//! all (GPU present, driver willing, session limit not hit). The real
//! `Session` type, with capability queries and encoding, is bricks B3 on.

use core::ffi::c_void;

use crate::abi::{self, Zeroed, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS};
use crate::{CudaContext, Driver, Error, Status};

/// Opens an NVENC encode session on `cuda` and closes it again.
///
/// # Errors
///
/// - [`Error::Driver`] with call `nvEncOpenEncodeSessionEx`: the driver
///   refused the session. The status says why, for example
///   `NV_ENC_ERR_NO_ENCODE_DEVICE`, `NV_ENC_ERR_UNSUPPORTED_DEVICE`,
///   `NV_ENC_ERR_INVALID_VERSION` or `NV_ENC_ERR_OUT_OF_MEMORY` (session
///   limit).
/// - [`Error::Driver`] with call `nvEncDestroyEncoder`: it opened but did not
///   close cleanly.
/// - [`Error::Cuda`]: the context could not be made current.
pub fn probe_session(driver: &Driver, cuda: &CudaContext) -> Result<(), Error> {
    let table = driver.functions();
    let (Some(open), Some(destroy)) = (table.nvEncOpenEncodeSessionEx, table.nvEncDestroyEncoder)
    else {
        // `Driver::load` already refused a table without these two.
        return Err(Error::IncompleteFunctionTable {
            function: "nvEncOpenEncodeSessionEx",
        });
    };

    let mut params = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS::ZERO;
    params.version = abi::NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    params.deviceType = abi::NV_ENC_DEVICE_TYPE_CUDA;
    params.device = cuda.as_ptr();
    params.apiVersion = abi::NVENCAPI_VERSION;

    cuda.with_current(|| {
        let mut encoder: *mut c_void = core::ptr::null_mut();
        // SAFETY: `open` is the driver's `NvEncOpenEncodeSessionEx`, from a
        // table the driver filled in and that `driver` keeps alive. `params`
        // is a live struct with the layout the driver expects (proven in
        // `abi::layout`), its version set, its device a live CUDA context
        // that is current on this thread, and its reserved fields zero.
        // `encoder` is a live local the driver writes one pointer to.
        let opened = Status(unsafe { open(&mut params, &mut encoder) });

        // The API requires `NvEncDestroyEncoder` on whatever handle came
        // back, even when opening failed.
        let destroyed = if encoder.is_null() {
            Status(abi::NV_ENC_SUCCESS)
        } else {
            // SAFETY: `encoder` is the handle `open` just wrote, not yet
            // destroyed and not used again after this call.
            Status(unsafe { destroy(encoder) })
        };

        if !opened.is_success() {
            return Err(Error::Driver {
                call: "nvEncOpenEncodeSessionEx",
                status: opened,
            });
        }
        if !destroyed.is_success() {
            return Err(Error::Driver {
                call: "nvEncDestroyEncoder",
                status: destroyed,
            });
        }
        Ok(())
    })?
}
