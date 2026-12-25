//! An encode session and the driver-side objects that belong to it.
//!
//! [`Session`] is the public part: open a session on a GPU and ask what the
//! encoder can do. The rest is crate-private and is what [`crate::Encoder`]
//! is built from:
//!
//! | Type | Owns | Released on drop by |
//! |---|---|---|
//! | [`Session`] | the encoder handle | `nvEncDestroyEncoder` |
//! | [`InputSurface`] | CUDA memory and its registration | `nvEncUnregisterResource`, `cuMemFree` |
//! | [`MappedInput`] | a mapping of an input surface | `nvEncUnmapInputResource` |
//! | [`BitstreamBuffer`] | an output buffer | `nvEncDestroyBitstreamBuffer` |
//! | [`LockedBitstream`] | a lock on an output buffer | `nvEncUnlockBitstream` |
//!
//! Lifetimes do the tying. Every object below `Session` borrows the session
//! it was made from, so it cannot outlive the encoder handle; a
//! `MappedInput` owns its `InputSurface`, so a surface cannot be unregistered
//! or freed while mapped; a `LockedBitstream` borrows its buffer mutably, so
//! the buffer cannot be locked twice or destroyed while locked.
//!
//! # What the driver holds
//!
//! Submitting a picture hands the driver two things until that picture's
//! output has been read: the mapped input and the output buffer. With
//! B-frames or lookahead the driver keeps them across calls. Releasing
//! either one while the driver still holds it is a use-after-free inside
//! the driver: it writes the held pictures out when it is flushed or
//! destroyed, into buffers that are gone. (Measured: the process dies with
//! SIGSEGV in `nvEncDestroyEncoder`. Destroying the encoder without
//! releasing them first does not crash; neither does flushing first.)
//!
//! So the rule is: **flush before releasing anything the driver holds**,
//! and it is enforced here, not left to callers:
//!
//! - a submitted input moves into its [`BitstreamBuffer`] and can only be
//!   taken back after the output has been locked;
//! - dropping a `BitstreamBuffer` whose output has not been read first tells
//!   the driver the stream has ended (`Session::flush_before_release`),
//!   which makes it let go of everything, and only then unmaps and destroys;
//! - if that flush fails, the objects are leaked instead of released. The
//!   driver frees its side with the encoder, and the CUDA context frees the
//!   device memory.
//!
//! No order of drops in safe code can release a held buffer unflushed.
//!
//! # Threads
//!
//! The NVENC API allows one call at a time per session and does not care
//! which thread makes it, provided the session's CUDA context is current.
//! Every call here makes it current for the duration of the call. So:
//!
//! - `Session` is `Send`: it may move to another thread.
//! - `Session` is not `Sync`: two threads may not call into it at once.
//! - Everything that borrows a session is therefore neither `Send` nor
//!   `Sync` (a `&Session` cannot cross threads), which keeps all the
//!   objects of one session on the thread that currently has the session.
//!
//! # `unsafe`
//!
//! All `unsafe` here is calls through the driver's function table, plus two
//! reads: a union member the driver filled in, and the bytes of a locked
//! bitstream.

use core::cell::{Cell, OnceCell, RefCell};
use core::ffi::{c_int, c_void, CStr};
use core::mem::ManuallyDrop;
use core::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

use crate::abi::{
    self, StructVersions, Zeroed, GUID, NVENCSTATUS, NV_ENC_BUFFER_FORMAT, NV_ENC_CAPS_PARAM,
    NV_ENC_CREATE_BITSTREAM_BUFFER, NV_ENC_INITIALIZE_PARAMS, NV_ENC_INITIALIZE_PARAMS_R7,
    NV_ENC_LOCK_BITSTREAM, NV_ENC_MAP_INPUT_RESOURCE, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
    NV_ENC_PIC_PARAMS, NV_ENC_PRESET_CONFIG, NV_ENC_RECONFIGURE_PARAMS,
    NV_ENC_RECONFIGURE_PARAMS_R2, NV_ENC_REGISTER_RESOURCE, NV_ENC_SEQUENCE_PARAM_PAYLOAD,
};
use crate::caps::{BufferFormat, Codec, CodecCapabilities, Preset, Profile, CAP_NAMES};
use crate::config::{Config, Frame, PictureType, PixelFormat, RateControl, Sample};
use crate::device::cuda::{DeviceBuffer, Stream, StreamEvent};
use crate::device::event::Event;
use crate::device::Device;
use crate::input::SourceKey;
use crate::loader::version_turn;

use crate::probe::{time, Stage};
use crate::{ApiVersion, CudaContext, CudaFrame, CudaPicture, Driver, Error, Status};

/// How long dropping an encoder waits, with completion events, for the driver
/// to let go of what it holds. After that the buffers are leaked.
const FLUSH_LIMIT: Duration = Duration::from_secs(10);

/// Fetches one entry of the driver's function table, or reports it missing.
/// `Driver::load` already refused a table without the entries used here, so
/// the error path is unreachable in practice; it exists so that no call
/// site needs an `unwrap`.
macro_rules! entry {
    ($session:expr, $f:ident) => {
        $session
            .driver
            .functions()
            .$f
            // Lazily: an `Error` built eagerly is dropped on every call
            // that succeeds, three times a frame.
            .ok_or_else(|| Error::IncompleteFunctionTable {
                function: stringify!($f),
            })
    };
}

/// Turns an `NVENCSTATUS` into a `Result`, where there is no session to ask
/// for more detail.
fn check(call: &'static str, status: NVENCSTATUS) -> Result<(), Error> {
    let status = Status(status);
    if status.is_success() {
        Ok(())
    } else {
        Err(Error::Driver {
            call,
            status,
            detail: String::new(),
        })
    }
}

/// What is worth keeping of the driver's last-error string: nothing if it
/// is empty, is not plain text, or is the "Success." the driver leaves there
/// when the failing call did not set a message.
fn usable_error_text(text: &str) -> Option<&str> {
    let text = text.trim();
    let plain = text.chars().all(|c| c == ' ' || c.is_ascii_graphic());
    let says_something = text.len() >= 4 && !text.eq_ignore_ascii_case("success.");
    (plain && says_something).then_some(text)
}

/// Opens an encode session on `device` and returns the raw encoder handle.
/// The caller passes a live device of the stated kind (a live CUDA context,
/// current on this thread, or a live Direct3D 11 device).
fn open_raw(
    driver: &Driver,
    (kind, device): (abi::NV_ENC_DEVICE_TYPE, *mut c_void),
    versions: &StructVersions,
) -> Result<NonNull<c_void>, Error> {
    let table = driver.functions();
    let (Some(open), Some(destroy)) = (table.nvEncOpenEncodeSessionEx, table.nvEncDestroyEncoder)
    else {
        // `Driver::load` already refused a table without these two.
        return Err(Error::IncompleteFunctionTable {
            function: "nvEncOpenEncodeSessionEx",
        });
    };

    let mut params = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS::ZERO;
    params.version = versions.open_encode_session_ex_params;
    params.deviceType = kind;
    params.device = device;
    params.apiVersion = versions.api;

    // The driver opens only sessions of the API version the process last asked a
    // function table for. After another version was used, here or by other code
    // in the process, it says so; then ask again and repeat. Only that takes
    // the lock: an open that never returns must not stop every later one.
    let first = open_once(open, destroy, &mut params);
    match first {
        Err(status) if status.0 == abi::NV_ENC_ERR_INVALID_VERSION => {
            let _turn = version_turn();
            driver.select_version()?;
            open_once(open, destroy, &mut params)
        }
        first => first,
    }
    .map_err(|status| Error::Driver {
        call: "nvEncOpenEncodeSessionEx",
        status,
        detail: String::new(),
    })
}

/// One `nvEncOpenEncodeSessionEx` call, with the functions of one table.
/// `params` is complete, and its device is live.
fn open_once(
    open: unsafe extern "system" fn(
        *mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
        *mut *mut c_void,
    ) -> abi::NVENCSTATUS,
    destroy: unsafe extern "system" fn(*mut c_void) -> abi::NVENCSTATUS,
    params: &mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
) -> Result<NonNull<c_void>, Status> {
    let mut encoder: *mut c_void = core::ptr::null_mut();
    // SAFETY: `open` is the driver's `NvEncOpenEncodeSessionEx`, from a table
    // the driver filled in and that the caller keeps alive. `params` is a live
    // struct with the layout the driver expects (proven in `abi::layout`),
    // its version set, its device a live CUDA context that is current on
    // this thread or a live Direct3D 11 device, and its reserved fields zero.
    // `encoder` is a live local the driver writes one pointer to.
    let opened = Status(unsafe { open(params, &mut encoder) });
    match (opened.is_success(), NonNull::new(encoder)) {
        (true, Some(encoder)) => Ok(encoder),
        (_, handle) => {
            // The API requires `NvEncDestroyEncoder` on whatever handle came
            // back, even when opening failed.
            if let Some(handle) = handle {
                // SAFETY: `handle` is what `open` just wrote, not yet
                // destroyed and not used again after this call.
                unsafe {
                    destroy(handle.as_ptr());
                }
            }
            // Success with a null handle is still a failure to open.
            Err(if opened.is_success() {
                Status(abi::NV_ENC_ERR_GENERIC)
            } else {
                opened
            })
        }
    }
}

/// Opens an NVENC encode session on `cuda` and closes it again.
///
/// It answers whether NVENC is usable on this machine at all (GPU present,
/// driver willing, session limit not hit).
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
    let _current = cuda.make_current()?;
    let device = (abi::NV_ENC_DEVICE_TYPE_CUDA, cuda.as_ptr());
    let encoder = open_raw(driver, device, &driver.api_version().struct_versions()?)?;
    let destroy = driver
        .functions()
        .nvEncDestroyEncoder
        .ok_or(Error::IncompleteFunctionTable {
            function: "nvEncDestroyEncoder",
        })?;
    // SAFETY: `encoder` is the handle `open_raw` just returned, not yet
    // destroyed and not used again; its context is current.
    check("nvEncDestroyEncoder", unsafe { destroy(encoder.as_ptr()) })
}

/// What `Session::initialize` settled: the picture size and the parts of the
/// driver's final configuration that later calls depend on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Initialized {
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Distance between keyframes the encoder was started with.
    pub(crate) gop_length: u32,
    /// Consecutive B-frames the encoder was started with.
    pub(crate) b_frames: u32,
    /// Frames the encoder may hold for lookahead and the temporal filter.
    pub(crate) lookahead: u32,
    /// The layout of the input frames.
    pub(crate) pixel_format: PixelFormat,
    /// Whether the driver signals an event per picture.
    pub(crate) events: bool,
    #[cfg(feature = "fault-injection")]
    fault: Option<crate::config::Fault>,
}

/// The initialisation parameters and the configuration they point at, kept
/// together so the pointer stays valid: both are boxed, and
/// `params.encodeConfig` points into `config`.
struct Current {
    params: Box<NV_ENC_INITIALIZE_PARAMS>,
    config: Box<abi::NV_ENC_CONFIG>,
    /// The preset's rate control, before the configuration was written over
    /// it, and the number of passes the configuration asks for.
    preset_rc: abi::NV_ENC_RC_PARAMS,
    multi_pass: Option<crate::MultiPass>,
    /// The codec's largest QP.
    max_qp: u8,
}

/// An open NVENC encode session on one GPU. Closed on drop.
///
/// A session answers capability queries as soon as it is open. To encode,
/// hand it to [`crate::Encoder::with_session`].
///
/// It keeps the driver and the CUDA context it was opened with alive. It is
/// `Send` but not `Sync`: the driver allows one call at a time per session,
/// from any thread.
pub struct Session {
    encoder: NonNull<c_void>,
    /// The API version the session was opened with, and its struct versions:
    /// every struct handed to the driver carries one of these.
    api: ApiVersion,
    versions: StructVersions,
    /// What `initialize` settled; a resize changes the size in it.
    initialized: Cell<Option<Initialized>>,
    /// The parameters the encoder runs with, as last handed to
    /// `nvEncInitializeEncoder` or `nvEncReconfigureEncoder`: what a
    /// reconfiguration starts from.
    current: RefCell<Option<Current>>,
    /// Whether a picture has been submitted since the last end-of-stream:
    /// the driver may be holding inputs and output buffers.
    unflushed: Cell<bool>,
    /// With completion events, the one the driver signals when it has let go
    /// of everything after an end-of-stream. Registered.
    flushed: Option<Event>,
    /// The driver was told of an end of stream and that signal has not been
    /// seen: it may still hold pictures, and it will signal the event once. No
    /// picture and no second end of stream is sent until then.
    flush_owed: Cell<bool>,
    /// How many of the calls `Fault::FlushSignalLost` or
    /// `Fault::OutputNotRead` spoils are over.
    #[cfg(feature = "fault-injection")]
    spoiled: Cell<u32>,
    /// The per-picture parameters (3,360 bytes), built once when the encoder
    /// is initialised with every field that stays the same for the session;
    /// each picture writes only its own fields over it, instead of zeroing
    /// and rebuilding the whole block per frame.
    picture: RefCell<Box<NV_ENC_PIC_PARAMS>>,
    /// The lock parameters (1,552 bytes), kept for the same reason: each lock
    /// sets the buffer, and the driver overwrites every output field.
    lock: RefCell<Box<NV_ENC_LOCK_BITSTREAM>>,
    /// The CUDA stream uploads are queued on, also handed to the encoder as
    /// its input and output stream (`nvEncSetIOCudaStreams`), so that its
    /// reading of the input is ordered after the copy. `None`: synchronous
    /// uploads. Dropped after the encoder is destroyed (fields drop after
    /// `Drop for Session` runs).
    stream: Option<Stream>,
    /// A private non-blocking stream for the synchronous uploads of an
    /// encoder with B-frames or lookahead (when `stream` is `None`): each
    /// copy is queued on it and waited for at once. A plain `cuMemcpy2D` from ordinary memory first synchronizes
    /// with the context's legacy default stream, so it waited behind the
    /// encoder's queued work (measured: 0.6 to 1.45 ms per 1080p frame with
    /// B-frames, against 0.3 ms without). `None`: plain synchronous copies.
    copy_stream: Option<Stream>,
    /// A private stream for copies from the caller's device memory, when
    /// `stream` is `None`, and the event that orders them, or a read in
    /// place, after the caller's own work. Made when first needed.
    device_stream: OnceCell<Stream>,
    stream_event: OnceCell<StreamEvent>,
    device: Device,
    driver: Arc<Driver>,
}

// SAFETY: the encoder handle is not tied to the thread that opened it. NVENC
// requires only that calls on one session do not overlap and that the
// session's CUDA context is current on the calling thread; every method
// makes the context current around its driver call, and overlap is ruled out
// because `Session` is not `Sync` (it holds a raw pointer and a `Cell`, and no
// `Sync` impl is given), so moving it moves the only way to call into the
// session. The other fields are plain data, `Arc`s of `Send + Sync` types,
// the CUDA streams and the event, whose handles are not tied to a thread
// either and are only used here, and `current`: boxed copies of the
// initialisation parameters whose one
// raw pointer points into the other box, owned by the same field, which
// moves with the session and is never shared.
unsafe impl Send for Session {}

impl Session {
    /// Opens an encode session on the GPU `cuda` belongs to.
    ///
    /// # Errors
    ///
    /// - [`Error::Driver`] with call `nvEncOpenEncodeSessionEx`: the driver
    ///   refused the session (no encoder on this GPU, session limit reached,
    ///   and so on; the status says which).
    /// - [`Error::Cuda`]: the context could not be made current.
    pub fn open(driver: Arc<Driver>, cuda: Arc<CudaContext>) -> Result<Self, Error> {
        Self::open_on(driver, Device::Cuda(cuda), ApiVersion::REQUIRED)
    }

    /// [`Session::open`] at an API version of the caller's choice, one of
    /// [`ApiVersion::REQUIRED`], [`ApiVersion::V12_2`] and [`ApiVersion::V13_0`].
    ///
    /// Capabilities a newer version added are only answered by a session of
    /// that version. To encode it is not needed: `Encoder` opens (or, given a
    /// session of an older version, reopens) one at
    /// [`Config::required_api`].
    ///
    /// # Errors
    ///
    /// Those of [`Session::open`]; [`Error::DriverTooOld`] if the driver does
    /// not have the version; [`Error::InvalidCall`] for any other version.
    pub fn open_with_api(
        driver: Arc<Driver>,
        cuda: Arc<CudaContext>,
        api: ApiVersion,
    ) -> Result<Self, Error> {
        Self::open_on(driver, Device::Cuda(cuda), api)
    }

    /// The API version this session was opened with.
    #[must_use]
    pub fn api_version(&self) -> ApiVersion {
        self.api
    }

    /// This session, or if it is of an older API version than `need` a new one
    /// in its place, on the same driver and device.
    pub(crate) fn at_least(self, need: ApiVersion) -> Result<Self, Error> {
        if self.api >= need {
            return Ok(self);
        }
        let (driver, device) = (Arc::clone(&self.driver), self.device.clone());
        // Closed first: the number of open sessions is limited.
        drop(self);
        Self::open_on(driver, device, need)
    }

    /// Opens an encode session on a Direct3D 11 device, for frames that are
    /// textures of that device. It needs no CUDA.
    ///
    /// # Errors
    ///
    /// [`Error::NotNvidia`] if the device is on another vendor's GPU;
    /// [`Error::Driver`] with call `nvEncOpenEncodeSessionEx` if the driver
    /// refuses the session.
    #[cfg(target_os = "windows")]
    pub fn open_d3d11(driver: Arc<Driver>, device: &crate::D3d11Device) -> Result<Self, Error> {
        device.require_nvidia()?;
        Self::open_on(driver, Device::D3d11(device.clone()), ApiVersion::REQUIRED)
    }

    pub(crate) fn open_on(
        driver: Arc<Driver>,
        device: Device,
        api: ApiVersion,
    ) -> Result<Self, Error> {
        let versions = api.struct_versions()?;
        let driver = driver.at(api)?;
        let encoder = {
            let _current = device.make_current()?;
            open_raw(&driver, device.to_abi(), &versions)?
        };
        Ok(Self {
            encoder,
            api,
            versions,
            initialized: Cell::new(None),
            current: RefCell::new(None),
            unflushed: Cell::new(false),
            flushed: None,
            flush_owed: Cell::new(false),
            #[cfg(feature = "fault-injection")]
            spoiled: Cell::new(0),
            picture: RefCell::new(Box::new(NV_ENC_PIC_PARAMS::ZERO)),
            lock: RefCell::new(Box::new(NV_ENC_LOCK_BITSTREAM::ZERO)),
            stream: None,
            copy_stream: None,
            device_stream: OnceCell::new(),
            stream_event: OnceCell::new(),
            device,
            driver,
        })
    }

    /// The driver this session runs on.
    #[must_use]
    pub fn driver(&self) -> &Arc<Driver> {
        &self.driver
    }

    /// The CUDA context this session runs on, or `None` on a Direct3D 11
    /// device.
    #[must_use]
    pub fn cuda(&self) -> Option<&Arc<CudaContext>> {
        self.device.cuda()
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// The driver's description of the last error on this session, if it has
    /// one. Useful next to an [`Error::Driver`].
    ///
    /// The driver does not always have one. After some failures it still
    /// says "Success." and after others its buffer holds bytes that are not
    /// text (both measured); those read as `None`.
    #[must_use]
    pub fn last_error_string(&self) -> Option<String> {
        let get = self.driver.functions().nvEncGetLastErrorString?;
        let _current = self.device.make_current().ok()?;
        // SAFETY: `self.encoder` is a live session handle with its context
        // current; the function takes nothing else.
        let text = unsafe { get(self.encoder.as_ptr()) };
        if text.is_null() {
            return None;
        }
        // SAFETY: non-null, and the API documents a NUL-terminated string
        // owned by the driver that stays valid until the next call on the
        // session; it is copied out before this method returns, and the
        // session cannot be called meanwhile (`&self`, not `Sync`).
        let text = unsafe { CStr::from_ptr(text) }.to_string_lossy();
        usable_error_text(&text).map(str::to_owned)
    }

    /// Turns an `NVENCSTATUS` into a `Result`, attaching the driver's own
    /// description of the failure when it gives one.
    fn check(&self, call: &'static str, status: NVENCSTATUS) -> Result<(), Error> {
        let status = Status(status);
        if status.is_success() {
            return Ok(());
        }
        // A lost device is the cause, whatever the driver calls it.
        #[cfg(target_os = "windows")]
        if let Device::D3d11(device) = &self.device {
            if let Some(lost) = device.lost() {
                return Err(lost);
            }
        }
        Err(Error::Driver {
            call,
            status,
            detail: self.last_error_string().unwrap_or_default(),
        })
    }

    /// Runs one of the driver's "count, then fill an array" query pairs.
    fn list<T: Copy>(
        &self,
        zero: T,
        count: impl FnOnce(&mut u32) -> Result<(), Error>,
        fill: impl FnOnce(*mut T, u32, &mut u32) -> Result<(), Error>,
    ) -> Result<Vec<T>, Error> {
        let mut n = 0u32;
        count(&mut n)?;
        let mut items = vec![zero; n as usize];
        let mut written = 0u32;
        if n > 0 {
            fill(items.as_mut_ptr(), n, &mut written)?;
        }
        // The driver says how many it wrote; never trust it past the array.
        items.truncate(written.min(n) as usize);
        Ok(items)
    }

    /// The codecs this GPU can encode.
    ///
    /// A codec GUID this API version does not name is skipped.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] or [`Error::Cuda`] if a query fails.
    pub fn codecs(&self) -> Result<Vec<Codec>, Error> {
        let get_count = entry!(self, nvEncGetEncodeGUIDCount)?;
        let get = entry!(self, nvEncGetEncodeGUIDs)?;
        let enc = self.encoder.as_ptr();
        let _current = self.device.make_current()?;
        let guids = self.list(
            GUID::ZERO,
            |n| {
                // SAFETY: live session handle, context current; the driver
                // writes one `uint32_t` through a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe { get_count(enc, n) });
                self.check("nvEncGetEncodeGUIDCount", status)
            },
            |items, n, written| {
                // SAFETY: live session handle, context current; `items`
                // points at `n` writable `GUID`s (the vector `list` allocated),
                // the driver writes at most `n` of them and the number it
                // wrote through `written`, a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe { get(enc, items, n, written) });
                self.check("nvEncGetEncodeGUIDs", status)
            },
        )?;
        Ok(guids.iter().filter_map(Codec::from_guid).collect())
    }

    /// One capability value for a codec, by its header constant.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the driver refuses the query (for example, a
    /// codec this GPU does not have); [`Error::Cuda`] if the context cannot
    /// be made current.
    pub fn capability(&self, codec: Codec, cap: abi::NV_ENC_CAPS) -> Result<i32, Error> {
        let get = entry!(self, nvEncGetEncodeCaps)?;
        let mut param = NV_ENC_CAPS_PARAM::ZERO;
        param.version = self.versions.caps_param;
        param.capsToQuery = cap;
        let mut value: c_int = 0;
        let _current = self.device.make_current()?;
        // SAFETY: live session handle, context current. `param` is a live
        // struct with the driver's layout (proven in `abi::layout`), version
        // set, reserved fields zero. `value` is a live `int` the driver
        // writes once. The GUID is passed by value.
        let status = time(Stage::Start, || unsafe {
            get(self.encoder.as_ptr(), codec.guid(), &mut param, &mut value)
        });
        self.check("nvEncGetEncodeCaps", status)?;
        Ok(value)
    }

    /// The capability values in `caps`, one driver call each, and nothing
    /// else: every other value reads as `None` and the lists are empty. For
    /// the start of an encoder, which needs a handful of the 55.
    pub(crate) fn some_capabilities(
        &self,
        codec: Codec,
        caps: &[abi::NV_ENC_CAPS],
    ) -> CodecCapabilities {
        let mut values = vec![None; CAP_NAMES.len()];
        for &cap in caps {
            values[cap.0 as usize] = self.capability(codec, cap).ok();
        }
        CodecCapabilities {
            codec,
            profiles: Vec::new(),
            presets: Vec::new(),
            input_formats: Vec::new(),
            unknown_guids: Vec::new(),
            values,
        }
    }

    /// Everything the GPU's encoder supports for one codec: profiles,
    /// presets, input formats and every capability value.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] if the codec is not available on this GPU or a list
    /// query fails; [`Error::Cuda`] if the context cannot be made current.
    /// A single capability the driver refuses to answer is not an error: it
    /// reads as `None`.
    pub fn capabilities(&self, codec: Codec) -> Result<CodecCapabilities, Error> {
        let enc = self.encoder.as_ptr();
        let guid = codec.guid();
        let _current = self.device.make_current()?;

        let profile_guids = self.profile_guids(codec)?;

        let preset_count = entry!(self, nvEncGetEncodePresetCount)?;
        let preset_get = entry!(self, nvEncGetEncodePresetGUIDs)?;
        let preset_guids = self.list(
            GUID::ZERO,
            |n| {
                // SAFETY: live session handle, context current; the driver
                // writes one `uint32_t` through a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe { preset_count(enc, guid, n) });
                self.check("nvEncGetEncodePresetCount", status)
            },
            |items, n, written| {
                // SAFETY: live session handle, context current; `items`
                // points at `n` writable `GUID`s (the vector `list` allocated),
                // the driver writes at most `n` of them and the number it
                // wrote through `written`, a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe {
                    preset_get(enc, guid, items, n, written)
                });
                self.check("nvEncGetEncodePresetGUIDs", status)
            },
        )?;

        let input_formats = self.input_formats(codec)?;

        let mut unknown_guids = Vec::new();
        let mut profiles = Vec::new();
        for g in &profile_guids {
            match Profile::from_guid(g) {
                Some(p) => profiles.push(p),
                None => unknown_guids.push(*g),
            }
        }
        let mut presets = Vec::new();
        for g in &preset_guids {
            match Preset::from_guid(g) {
                Some(p) => presets.push(p),
                None => unknown_guids.push(*g),
            }
        }
        let values = CAP_NAMES
            .iter()
            // A 12.1 session is only asked what API 12.1 has.
            .filter(|(cap, _)| {
                self.api > ApiVersion::REQUIRED || cap.0 < abi::NV_ENC_CAPS_EXPOSED_COUNT.0
            })
            .map(|(cap, _)| self.capability(codec, *cap).ok())
            .collect();
        Ok(CodecCapabilities {
            codec,
            profiles,
            presets,
            input_formats,
            unknown_guids,
            values,
        })
    }

    fn profile_guids(&self, codec: Codec) -> Result<Vec<GUID>, Error> {
        let enc = self.encoder.as_ptr();
        let guid = codec.guid();
        let _current = self.device.make_current()?;
        let profile_count = entry!(self, nvEncGetEncodeProfileGUIDCount)?;
        let profile_get = entry!(self, nvEncGetEncodeProfileGUIDs)?;
        self.list(
            GUID::ZERO,
            |n| {
                // SAFETY: live session handle, context current; the driver
                // writes one `uint32_t` through a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe { profile_count(enc, guid, n) });
                self.check("nvEncGetEncodeProfileGUIDCount", status)
            },
            |items, n, written| {
                // SAFETY: live session handle, context current; `items`
                // points at `n` writable `GUID`s (the vector `list` allocated),
                // the driver writes at most `n` of them and the number it
                // wrote through `written`, a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe {
                    profile_get(enc, guid, items, n, written)
                });
                self.check("nvEncGetEncodeProfileGUIDs", status)
            },
        )
    }

    /// The profiles the driver offers for one codec (two driver calls).
    pub(crate) fn profiles(&self, codec: Codec) -> Result<Vec<Profile>, Error> {
        let guids = self.profile_guids(codec)?;
        Ok(guids.iter().filter_map(Profile::from_guid).collect())
    }

    /// The input layouts the driver takes for one codec (two driver calls).
    pub(crate) fn input_formats(&self, codec: Codec) -> Result<Vec<BufferFormat>, Error> {
        let enc = self.encoder.as_ptr();
        let guid = codec.guid();
        let _current = self.device.make_current()?;
        let format_count = entry!(self, nvEncGetInputFormatCount)?;
        let format_get = entry!(self, nvEncGetInputFormats)?;
        let formats = self.list(
            NV_ENC_BUFFER_FORMAT::ZERO,
            |n| {
                // SAFETY: live session handle, context current; the driver
                // writes one `uint32_t` through a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe { format_count(enc, guid, n) });
                self.check("nvEncGetInputFormatCount", status)
            },
            |items, n, written| {
                // SAFETY: live session handle, context current; `items`
                // points at `n` writable `NV_ENC_BUFFER_FORMAT`s (a transparent `u32`, valid for any value) (the vector `list` allocated),
                // the driver writes at most `n` of them and the number it
                // wrote through `written`, a pointer to a live `u32`.
                let status = time(Stage::Start, || unsafe {
                    format_get(enc, guid, items, n, written)
                });
                self.check("nvEncGetInputFormats", status)
            },
        )?;
        Ok(formats.into_iter().map(BufferFormat).collect())
    }

    /// What `initialize` settled, or an error if it has not run.
    // Lazily on purpose: `Error` owns a `String` in other variants, so an
    // eager value is a drop (`drop_in_place<Error>`) on every success, once
    // per frame; clippy cannot see that cost.
    #[allow(clippy::unnecessary_lazy_evaluations)]
    pub(crate) fn initialized(&self) -> Result<Initialized, Error> {
        self.initialized.get().ok_or_else(|| Error::InvalidCall {
            reason: "the session has no encoder initialised yet",
        })
    }

    /// Starts the encoder: asks the driver for the preset's configuration,
    /// writes `config` over it and initialises the session with the result.
    ///
    /// It takes `&mut self`, so nothing borrowing the session (no surface,
    /// no bitstream buffer) can exist yet.
    ///
    /// `limits` has the codec's largest width and height.
    pub(crate) fn initialize(
        &mut self,
        config: &Config,
        limits: &CodecCapabilities,
    ) -> Result<(), Error> {
        config.validate()?;
        if self.initialized.get().is_some() {
            return Err(Error::InvalidCall {
                reason: "the session already has an encoder initialised",
            });
        }
        let get_preset = entry!(self, nvEncGetEncodePresetConfigEx)?;
        let init = entry!(self, nvEncInitializeEncoder)?;
        let codec = config.codec.guid();
        let preset = config.preset.guid();
        let tuning = config.tuning.to_abi();
        let enc = self.encoder.as_ptr();
        let _current = self.device.make_current()?;

        let mut preset_config = Box::new(NV_ENC_PRESET_CONFIG::ZERO);
        preset_config.version = self.versions.preset_config;
        preset_config.presetCfg.version = self.versions.config;
        // SAFETY: live session handle, context current. `preset_config` is a
        // live, writable struct with the driver's layout (proven in
        // `abi::layout`), both version fields set, everything else zero. The
        // GUIDs and the tuning are passed by value.
        let status = time(Stage::Start, || unsafe {
            get_preset(enc, codec, preset, tuning, &mut *preset_config)
        });
        self.check("nvEncGetEncodePresetConfigEx", status)?;

        let mut encode_config = Box::new(preset_config.presetCfg);
        match config.codec {
            Codec::Hevc => {
                // SAFETY: the union was fully initialised (`ZERO` writes a
                // member that spans it) before the driver wrote the HEVC
                // member for the HEVC codec GUID. Every field of
                // `NV_ENC_CONFIG_HEVC` is an integer, a transparent `u32` or
                // a raw pointer, so any bytes are a valid value.
                let mut hevc = unsafe { encode_config.encodeCodecConfig.hevcConfig };
                config.apply_hevc(&mut encode_config, &mut hevc);
                config.newer_hevc(self.api, &encode_config, &mut hevc);
                encode_config.encodeCodecConfig.hevcConfig = hevc;
            }
            Codec::Av1 => {
                // SAFETY: as above, for the AV1 member and the AV1 codec
                // GUID. Every field of `NV_ENC_CONFIG_AV1` is an integer, a
                // transparent `u32` or a raw pointer, so any bytes are a
                // valid value.
                let mut av1 = unsafe { encode_config.encodeCodecConfig.av1Config };
                config.apply_av1(&mut encode_config, &mut av1);
                config.newer_av1(self.api, &encode_config, &mut av1);
                encode_config.encodeCodecConfig.av1Config = av1;
            }
            Codec::H264 => {
                // SAFETY: as above, for the H.264 member and the H.264 codec
                // GUID. Every field of `NV_ENC_CONFIG_H264` is an integer, a
                // transparent `u32` or a raw pointer, so any bytes are a
                // valid value.
                let mut h264 = unsafe { encode_config.encodeCodecConfig.h264Config };
                config.apply(&mut encode_config, &mut h264);
                config.newer_h264(self.api, &encode_config, &mut h264);
                encode_config.encodeCodecConfig.h264Config = h264;
            }
        }
        Config::check_merged(&encode_config)?;
        if let Some(lookahead) = &config.lookahead {
            // Now with the preset's B-frames, if the configuration has none.
            let interval = u32::try_from(encode_config.frameIntervalP).unwrap_or(0);
            lookahead.validate(interval.saturating_sub(1))?;
        }
        encode_config.version = self.versions.config;
        config.check_newer(&encode_config)?;
        let mut params = Box::new(NV_ENC_INITIALIZE_PARAMS::ZERO);
        params.version = self.versions.initialize_params;
        params.encodeGUID = codec;
        params.presetGUID = preset;
        params.tuningInfo = tuning;
        params.encodeWidth = config.width;
        params.encodeHeight = config.height;
        params.darWidth = config.width;
        params.darHeight = config.height;
        // H.264 output buffers hold pictures larger than a raw frame. HEVC
        // and AV1 keep the encode size, because the maximum enters their
        // encoding.
        let (mut max_width, mut max_height) =
            config.max_size.unwrap_or((config.width, config.height));
        if config.codec == Codec::H264 && config.max_size.is_none() {
            max_width = config
                .width
                .saturating_mul(2)
                .min(limits.max_width())
                .max(config.width);
            max_height = config
                .height
                .saturating_mul(2)
                .min(limits.max_height())
                .max(config.height);
        }
        params.maxEncodeWidth = max_width;
        params.maxEncodeHeight = max_height;
        params.frameRateNum = config.frame_rate.0;
        params.frameRateDen = config.frame_rate.1;
        // The driver decides picture types and reorders for B-frames.
        params.enablePTD = 1;
        params.enableEncodeAsync = u32::from(config.completion_events);
        params.encodeConfig = &mut *encode_config;

        #[cfg(feature = "fault-injection")]
        match config.fault {
            Some(crate::config::Fault::InitializeParamsVersion(v)) => params.version = v,
            Some(crate::config::Fault::ConfigVersion(v)) => encode_config.version = v,
            _ => {}
        }

        // SAFETY: live session handle, context current. `params` is a live
        // struct with the driver's layout, version set, reserved fields
        // zero; its `encodeConfig` points at `encode_config`, a live
        // `NV_ENC_CONFIG` that outlives the call; `privData` is null with
        // size 0. The driver copies what it needs before returning.
        let status = time(Stage::Start, || unsafe { init(enc, &mut *params) });
        self.check("nvEncInitializeEncoder", status)?;
        // The driver may have written its own choices back into the
        // configuration; that is what it now runs with.
        let kept = Current {
            params: params.clone(),
            config: encode_config.clone(),
            preset_rc: preset_config.presetCfg.rcParams,
            multi_pass: config.multi_pass,
            max_qp: config.max_qp(),
        };

        // AV1 pictures restate the tile layout. FFmpeg passes the two numbers
        // of its configuration with every picture, read after
        // `nvEncInitializeEncoder`, which may write its own choice back into
        // the configuration it was handed; so are these.
        let av1_tiles = (config.codec == Codec::Av1).then(|| {
            // SAFETY: the union was fully initialised before the driver and
            // `apply_av1` wrote the AV1 member for the AV1 codec; every field
            // of `NV_ENC_CONFIG_AV1` is an integer, a transparent `u32` or a
            // raw pointer, so any bytes are a valid value.
            let av1 = unsafe { encode_config.encodeCodecConfig.av1Config };
            (av1.numTileColumns, av1.numTileRows)
        });

        let interval = u32::try_from(encode_config.frameIntervalP).unwrap_or(0);
        let rc = &encode_config.rcParams;
        let lookahead = if abi::NV_ENC_RC_PARAMS::enableLookahead.extract(rc.bitfields) != 0 {
            u32::from(rc.lookaheadDepth)
        } else {
            0
        };
        let mut kept = kept;
        kept.params.encodeConfig = &mut *kept.config;
        *self.current.borrow_mut() = Some(kept);
        {
            // The fields every picture of the session shares.
            let mut p = self.picture.borrow_mut();
            **p = NV_ENC_PIC_PARAMS::ZERO;
            p.version = self.versions.pic_params;
            p.inputWidth = config.width;
            p.inputHeight = config.height;
            p.pictureStruct = abi::NV_ENC_PIC_STRUCT_FRAME;
            if let Some((columns, rows)) = av1_tiles {
                let mut av1 = abi::NV_ENC_PIC_PARAMS_AV1::ZERO;
                av1.numTileColumns = columns;
                av1.numTileRows = rows;
                p.codecPicParams.av1PicParams = av1;
            }
            let mut l = self.lock.borrow_mut();
            **l = NV_ENC_LOCK_BITSTREAM::ZERO;
            l.version = self.versions.lock_bitstream;
        }
        self.initialized.set(Some(Initialized {
            width: config.width,
            height: config.height,
            gop_length: encode_config.gopLength,
            b_frames: interval.saturating_sub(1),
            lookahead: lookahead + config.filter_frames(&encode_config),
            pixel_format: config.pixel_format,
            events: config.completion_events,
            #[cfg(feature = "fault-injection")]
            fault: config.fault,
        }));
        if config.completion_events {
            self.flushed = Some(self.register_event()?);
        }
        Ok(())
    }

    /// Makes an event the driver can signal. It must be handed to
    /// [`Session::unregister_event`] before it is closed.
    fn register_event(&self) -> Result<Event, Error> {
        let register = entry!(self, nvEncRegisterAsyncEvent)?;
        let event = Event::new()?;
        let mut params = abi::NV_ENC_EVENT_PARAMS::ZERO;
        params.version = self.versions.event_params;
        params.completionEvent = event.as_ptr();
        let params: *mut abi::NV_ENC_EVENT_PARAMS = &mut params;
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current. `params`
        // points at a live struct with the driver's layout, version set,
        // reserved fields zero, naming a live event of this process.
        let status = unsafe { register(self.encoder.as_ptr(), params.cast()) };
        self.check("nvEncRegisterAsyncEvent", status)?;
        Ok(event)
    }

    /// Takes the event back from the driver, then closes it. The driver must
    /// not hold a picture it would signal the event for.
    fn unregister_event(&self, event: Event) {
        let Some(unregister) = self.driver.functions().nvEncUnregisterAsyncEvent else {
            return;
        };
        let mut params = abi::NV_ENC_EVENT_PARAMS::ZERO;
        params.version = self.versions.event_params;
        params.completionEvent = event.as_ptr();
        let params: *mut abi::NV_ENC_EVENT_PARAMS = &mut params;
        let _current = self.device.make_current();
        // SAFETY: as in `register_event`; the event was registered there and
        // is unregistered once, while it is still open.
        unsafe {
            unregister(self.encoder.as_ptr(), params.cast());
        }
    }

    /// Queues uploads on a CUDA stream of the session's own, which is also
    /// made the encoder's input and output stream, so that the copy overlaps
    /// the map and submit calls. Only worth it when the encoder holds no
    /// other picture: the encoder's own work goes on the same stream, so with
    /// pictures in flight (B-frames, lookahead, an output delay) a copy
    /// would queue behind their encoding. Uploads stay synchronous, which is
    /// always correct, if either step fails.
    pub(crate) fn use_upload_stream(&mut self) {
        self.stream = self.open_io_stream();
        if self.stream.is_none() {
            self.use_copy_stream();
        }
    }

    fn open_io_stream(&self) -> Option<Stream> {
        let set = self.driver.functions().nvEncSetIOCudaStreams?;
        let stream = self.device.cuda()?.create_stream().ok()?;
        let _current = self.device.make_current().ok()?;
        let handle = stream.handle_ptr();
        // SAFETY: live, initialised session handle, context current. Both
        // arguments point at the stream's handle, which stays at that
        // address (boxed) and alive for as long as the session: the stream
        // is a field of the session and drops only after the encoder is
        // destroyed.
        let status = unsafe { set(self.encoder.as_ptr(), handle, handle) };
        Status(status).is_success().then_some(stream)
    }

    /// The stream uploads are queued on, if any.
    pub(crate) fn upload_stream(&self) -> Option<&Stream> {
        self.stream.as_ref()
    }

    /// Makes the private stream synchronous uploads are queued on (see
    /// `copy_stream`). Without it they use plain synchronous copies.
    pub(crate) fn use_copy_stream(&mut self) {
        self.copy_stream = self.device.cuda().and_then(|c| c.create_stream().ok());
    }

    /// The CUDA context, for work on the caller's device memory.
    fn require_cuda(&self) -> Result<&Arc<CudaContext>, Error> {
        self.device.cuda().ok_or(Error::InvalidCall {
            reason: "this encoder runs on a Direct3D 11 device: send it textures",
        })
    }

    /// Orders what `next` does (or, with `None`, this thread) after the work
    /// that makes the frame's picture, if the caller named a stream for it.
    fn order(&self, frame: &CudaFrame<'_>, next: Option<&Stream>) -> Result<(), Error> {
        let Some(producer) = frame.after() else {
            return Ok(());
        };
        made(&self.stream_event, || self.require_cuda()?.create_event())?.order(producer, next)
    }

    /// Makes sure the encoder reads the caller's memory after the work that
    /// writes it: on the GPU if the encoder has an input stream, by waiting
    /// here if not (mapping CUDA memory waits for nothing).
    pub(crate) fn order_after(&self, frame: &CudaFrame<'_>) -> Result<(), Error> {
        self.order(frame, self.stream.as_ref())
    }

    /// Waits for a queued upload to finish reading the caller's frame.
    /// Nothing to do with synchronous uploads.
    pub(crate) fn finish_upload(&self) -> Result<(), Error> {
        match &self.stream {
            Some(stream) => stream.synchronize(),
            None => Ok(()),
        }
    }

    /// Changes the rate control of the running encoder in place
    /// (`nvEncReconfigureEncoder`, no reset, no forced IDR): everything else
    /// stays as it was initialised. Takes `&self`, so it can be called while
    /// surfaces and buffers borrow the session.
    pub(crate) fn reconfigure_rate_control(&self, rate_control: &RateControl) -> Result<(), Error> {
        self.initialized()?;
        self.refuse_while_emptying()?;
        let reconfigure = entry!(self, nvEncReconfigureEncoder)?;
        let mut current = self.current.borrow_mut();
        let current = current.as_mut().ok_or(Error::InvalidCall {
            reason: "the session has no encoder initialised yet",
        })?;
        let mut config = current.config.clone();
        crate::rate::change(
            &mut config.rcParams,
            rate_control,
            &current.preset_rc,
            current.multi_pass,
            current.max_qp,
        )?;
        let kept = config.rcParams;
        crate::rate::open_limits_at_const_qp(&mut config.rcParams, current.max_qp);
        let mut request = Box::new(NV_ENC_RECONFIGURE_PARAMS::ZERO);
        request.version = self.versions.reconfigure_params;
        request.reInitEncodeParams = *current.params;
        request.reInitEncodeParams.encodeConfig = &mut *config;
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current.
        // `request` is a live struct with the driver's layout (proven in
        // `abi::layout`), version set, `resetEncoder` and `forceIDR` zero,
        // reserved fields zero. Its `reInitEncodeParams` is a copy of the
        // parameters the encoder was initialised with, whose `encodeConfig`
        // now points at `config`, a live boxed `NV_ENC_CONFIG` that outlives
        // the call; `privData` is null with size 0 as at initialisation. The
        // driver copies what it needs before returning.
        self.check("nvEncReconfigureEncoder", unsafe {
            self.send_reconfiguration(reconfigure, &mut request)
        })?;
        config.rcParams = kept;
        current.config = config;
        current.params.encodeConfig = &mut *current.config;
        Ok(())
    }

    /// Hands a reconfiguration to the driver, in the layout of the session's
    /// API version: from 12.2 on the flags after the parameters sit elsewhere.
    ///
    /// # Safety
    ///
    /// As for calling `reconfigure`, the driver's `nvEncReconfigureEncoder`,
    /// on this session with `request`.
    unsafe fn send_reconfiguration(
        &self,
        reconfigure: unsafe extern "system" fn(
            *mut c_void,
            *mut NV_ENC_RECONFIGURE_PARAMS,
        ) -> NVENCSTATUS,
        request: &mut NV_ENC_RECONFIGURE_PARAMS,
    ) -> NVENCSTATUS {
        let encoder = self.encoder.as_ptr();
        if self.api == ApiVersion::REQUIRED {
            // SAFETY: the caller's.
            return unsafe { reconfigure(encoder, request) };
        }
        let mut newer = Box::new(NV_ENC_RECONFIGURE_PARAMS_R2::ZERO);
        newer.version = request.version;
        newer.reInitEncodeParams =
            NV_ENC_INITIALIZE_PARAMS_R7::from_base(&request.reInitEncodeParams);
        // The same two flags, in the same bits of their word.
        newer.bitfields = request.bitfields;
        // SAFETY: the caller's, for the same request in the layout that its
        // version word (the session's own) names, proven in `abi::layout`. The
        // driver reads the struct through the pointer by that version, so the
        // pointer's type does not matter to it; `newer` is a live, writable
        // allocation of the whole newer struct.
        unsafe { reconfigure(encoder, (&raw mut *newer).cast()) }
    }

    /// Whether [`Session::reconfigure_size`] may change to this size: the
    /// maximum the session was initialised with.
    pub(crate) fn check_new_size(&self, width: u32, height: u32) -> Result<(), Error> {
        let current = self.current.borrow();
        let current = current.as_ref().ok_or(Error::InvalidCall {
            reason: "the session has no encoder initialised yet",
        })?;
        if width > current.params.maxEncodeWidth || height > current.params.maxEncodeHeight {
            return Err(Error::InvalidConfig {
                reason: "the new size is larger than the encoder's maximum size (Config::max_size)",
            });
        }
        Ok(())
    }

    /// Changes the picture size of the running encoder in place
    /// (`nvEncReconfigureEncoder` with a reset and an IDR). Within the maximum
    /// size the session was initialised with. The driver must hold no picture.
    pub(crate) fn reconfigure_size(&self, width: u32, height: u32) -> Result<(), Error> {
        self.check_new_size(width, height)?;
        let mut init = self.initialized()?;
        #[cfg(feature = "fault-injection")]
        if init.fault == Some(crate::config::Fault::ResizeRefused) {
            return Err(Error::Driver {
                call: "nvEncReconfigureEncoder",
                status: Status(abi::NV_ENC_ERR_GENERIC),
                detail: String::new(),
            });
        }
        let reconfigure = entry!(self, nvEncReconfigureEncoder)?;
        let mut current = self.current.borrow_mut();
        let current = current.as_mut().ok_or(Error::InvalidCall {
            reason: "the session has no encoder initialised yet",
        })?;
        let mut config = current.config.clone();
        let kept = config.rcParams;
        crate::rate::open_limits_at_const_qp(&mut config.rcParams, current.max_qp);
        let mut request = Box::new(NV_ENC_RECONFIGURE_PARAMS::ZERO);
        request.version = self.versions.reconfigure_params;
        request.reInitEncodeParams = *current.params;
        request.reInitEncodeParams.encodeConfig = &mut *config;
        request.reInitEncodeParams.encodeWidth = width;
        request.reInitEncodeParams.encodeHeight = height;
        request.reInitEncodeParams.darWidth = width;
        request.reInitEncodeParams.darHeight = height;
        let mut bits = NV_ENC_RECONFIGURE_PARAMS::resetEncoder.insert(request.bitfields, 1);
        bits = NV_ENC_RECONFIGURE_PARAMS::forceIDR.insert(bits, 1);
        request.bitfields = bits;
        let _current = self.device.make_current()?;
        // SAFETY: as in `reconfigure_rate_control`, with the size fields
        // changed within the maximum the session was initialised with, and
        // the reset and IDR flags set. No picture is held: the one caller,
        // `Encoder::resize`, drains the session first, a picture whose
        // output could not be read included.
        self.check("nvEncReconfigureEncoder", unsafe {
            self.send_reconfiguration(reconfigure, &mut request)
        })?;
        current.params.encodeWidth = width;
        current.params.encodeHeight = height;
        current.params.darWidth = width;
        current.params.darHeight = height;
        config.rcParams = kept;
        current.config = config;
        current.params.encodeConfig = &mut *current.config;
        let mut p = self.picture.borrow_mut();
        p.inputWidth = width;
        p.inputHeight = height;
        (init.width, init.height) = (width, height);
        self.initialized.set(Some(init));
        Ok(())
    }

    /// Tells the driver not to predict from the frame submitted with this
    /// index, nor from any made from it.
    pub(crate) fn invalidate_frame(&self, frame_index: u32) -> Result<(), Error> {
        self.initialized()?;
        self.refuse_while_emptying()?;
        let invalidate = entry!(self, nvEncInvalidateRefFrames)?;
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current. The
        // other argument is a number by value: the `inputTimeStamp` a frame
        // of this session was submitted with (`encode_raw`).
        let status = unsafe { invalidate(self.encoder.as_ptr(), u64::from(frame_index)) };
        self.check("nvEncInvalidateRefFrames", status)
    }

    /// The stream's parameter sets (SPS and PPS for H.264; VPS, SPS and PPS
    /// for HEVC), in Annex B form; for AV1, the sequence header OBU.
    pub(crate) fn parameter_sets(&self) -> Result<Vec<u8>, Error> {
        self.initialized()?;
        let get = entry!(self, nvEncGetSequenceParams)?;
        let mut buffer = vec![0u8; abi::NV_MAX_SEQ_HDR_LEN as usize];
        let mut written = 0u32;
        let mut payload = NV_ENC_SEQUENCE_PARAM_PAYLOAD::ZERO;
        payload.version = self.versions.sequence_param_payload;
        payload.inBufferSize = abi::NV_MAX_SEQ_HDR_LEN;
        payload.spsppsBuffer = buffer.as_mut_ptr().cast();
        payload.outSPSPPSPayloadSize = &mut written;
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current.
        // `payload` is a live struct with the driver's layout, version set;
        // `spsppsBuffer` points at `inBufferSize` writable bytes and
        // `outSPSPPSPayloadSize` at a live `u32`, both outliving the call.
        self.check("nvEncGetSequenceParams", unsafe {
            get(self.encoder.as_ptr(), &mut payload)
        })?;
        buffer.truncate((written as usize).min(buffer.len()));
        Ok(buffer)
    }

    /// Allocates CUDA memory for one NV12 or P010 picture of the session's
    /// size and registers it as an encoder input.
    pub(crate) fn create_input_surface(&self) -> Result<InputSurface<'_>, Error> {
        let init = self.initialized()?;
        let register = entry!(self, nvEncRegisterResource)?;
        let (width, height) = (init.width as usize, init.height as usize);
        // A row is `width` samples of one or two bytes.
        let row_bytes = width * init.pixel_format.bytes_per_sample();
        // NV12 and P010: `height` luma rows, then `height / 2` rows of
        // chroma pairs. Planar 4:2:0 takes as much: two chroma planes of
        // `height / 2` rows at half the pitch. BGRA has one plane.
        let rows = match init.pixel_format {
            PixelFormat::Bgra8 => height,
            _ => height + height / 2,
        };
        let cuda = self.device.cuda().ok_or(Error::InvalidCall {
            reason: "this encoder runs on a Direct3D 11 device: send it textures",
        })?;
        let buffer = cuda.alloc_pitched(row_bytes, rows)?;
        let pitch = u32::try_from(buffer.pitch()).map_err(|_| Error::Cuda {
            call: "cuMemAllocPitch_v2",
            // CUDA_ERROR_UNKNOWN: no real pitch is this large.
            code: 999,
        })?;

        let mut params = NV_ENC_REGISTER_RESOURCE::ZERO;
        params.version = self.versions.register_resource;
        params.resourceType = abi::NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        params.width = init.width;
        params.height = init.height;
        params.pitch = pitch;
        // A `CUdeviceptr` travels in the pointer-typed field by value.
        params.resourceToRegister = buffer.device_ptr() as *mut c_void;
        params.bufferFormat = init.pixel_format.to_abi();
        params.bufferUsage = abi::NV_ENC_INPUT_IMAGE;

        #[cfg(feature = "fault-injection")]
        match init.fault {
            Some(crate::config::Fault::RegisterPitch(p)) => params.pitch = p,
            Some(crate::config::Fault::RegisterAsIyuv) => {
                params.bufferFormat = abi::NV_ENC_BUFFER_FORMAT_IYUV;
            }
            _ => {}
        }

        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current.
        // `params` is a live struct with the driver's layout, version set,
        // reserved fields zero. `resourceToRegister` is device memory of the
        // session's own CUDA context holding `rows` rows of `pitch` bytes,
        // which is what a picture of this format, size and pitch occupies
        // (`height * 3 / 2` for 4:2:0, `height` for BGRA), the pitch at
        // least one row of samples; `buffer` keeps it allocated for as
        // long as the registration exists (it moves into the surface
        // below).
        self.check("nvEncRegisterResource", unsafe {
            register(self.encoder.as_ptr(), &mut params)
        })?;
        let registered = NonNull::new(params.registeredResource).ok_or(Error::Driver {
            call: "nvEncRegisterResource",
            status: Status(abi::NV_ENC_ERR_RESOURCE_REGISTER_FAILED),
            detail: String::new(),
        })?;
        Ok(InputSurface {
            session: self,
            registered,
            memory: Memory::Cuda(buffer),
            width: init.width,
            height: init.height,
            pitch,
            pixel_format: init.pixel_format,
            lease: None,
        })
    }

    /// Registers a picture in the caller's device memory as an encoder input:
    /// the driver reads it where it is. `rows` is
    /// [`CudaPicture::rows_in_place`].
    pub(crate) fn register_picture(
        &self,
        picture: &CudaPicture,
        rows: u32,
    ) -> Result<InputSurface<'_>, Error> {
        let init = self.initialized()?;
        let register = entry!(self, nvEncRegisterResource)?;
        if picture.context() != self.require_cuda()?.as_ptr()
            || picture.format() != init.pixel_format
            || (picture.width(), picture.height()) != (init.width, init.height)
        {
            return Err(Error::InvalidFrame {
                reason: "the picture is not the encoder's size, pixel format and context",
            });
        }
        let picture = picture.clone();
        let mut params = NV_ENC_REGISTER_RESOURCE::ZERO;
        params.version = self.versions.register_resource;
        params.resourceType = abi::NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        params.width = init.width;
        // The surface's height, not the picture's: it is how the driver finds
        // the chroma plane.
        params.height = rows;
        params.pitch = picture.pitch();
        // A `CUdeviceptr` travels in the pointer-typed field by value.
        params.resourceToRegister = picture.luma() as *mut c_void;
        params.bufferFormat = init.pixel_format.to_abi();
        params.bufferUsage = abi::NV_ENC_INPUT_IMAGE;
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current. `params`
        // is a live struct with the driver's layout, version set, reserved
        // fields zero. `resourceToRegister` is device memory of the session's
        // own context (checked above) in which `rows * 3 / 2` rows of `pitch`
        // bytes are allocated for as long as `picture` exists (the contract of
        // `CudaPicture::from_raw`), and the clone made above exists for as
        // long as the registration (it moves into the surface below).
        self.check("nvEncRegisterResource", unsafe {
            register(self.encoder.as_ptr(), &mut params)
        })?;
        let registered = NonNull::new(params.registeredResource).ok_or(Error::Driver {
            call: "nvEncRegisterResource",
            status: Status(abi::NV_ENC_ERR_RESOURCE_REGISTER_FAILED),
            detail: String::new(),
        })?;
        Ok(InputSurface {
            session: self,
            registered,
            width: init.width,
            height: init.height,
            pitch: picture.pitch(),
            memory: Memory::Picture(picture),
            pixel_format: init.pixel_format,
            lease: None,
        })
    }

    /// Registers the caller's texture as an encoder input: the driver reads
    /// it where it is.
    #[cfg(target_os = "windows")]
    pub(crate) fn register_texture(
        &self,
        texture: &crate::D3d11Texture,
    ) -> Result<InputSurface<'_>, Error> {
        let init = self.initialized()?;
        let register = entry!(self, nvEncRegisterResource)?;
        let Device::D3d11(device) = &self.device else {
            return Err(Error::InvalidCall {
                reason: "textures need an encoder made with `Encoder::with_d3d11`",
            });
        };
        let invalid = |reason| Err(Error::InvalidFrame { reason });
        if texture.device().as_raw() != device.as_raw() {
            return invalid("the texture belongs to another Direct3D 11 device");
        }
        if texture.format() != init.pixel_format {
            return invalid("the texture's format is not the encoder's pixel format");
        }
        if (texture.width(), texture.height()) != (init.width, init.height) {
            return invalid("the texture's size is not the encoder's frame size");
        }
        let texture = texture.clone();
        let mut params = NV_ENC_REGISTER_RESOURCE::ZERO;
        params.version = self.versions.register_resource;
        params.resourceType = abi::NV_ENC_INPUT_RESOURCE_TYPE_DIRECTX;
        // The texture's own size. The picture's size is the encoder's, so of a
        // larger texture the top left corner is encoded.
        (params.width, params.height) = texture.texture_size();
        params.subResourceIndex = texture.slice();
        // `pitch` stays 0: the API's rule for Direct3D resources.
        params.resourceToRegister = texture.as_raw();
        params.bufferFormat = init.pixel_format.to_abi();
        params.bufferUsage = abi::NV_ENC_INPUT_IMAGE;
        // SAFETY: live, initialised session handle on a Direct3D 11 device.
        // `params` is a live struct with the driver's layout, version set,
        // reserved fields zero. `resourceToRegister` is a live texture of
        // that device of the declared size and format, at least as large as
        // the picture, with one mip level, so `subResourceIndex` is its slice
        // (checked above and by `D3d11Texture`); `texture`, a counted reference, keeps it alive for
        // as long as the registration exists (it moves into the surface
        // below).
        self.check("nvEncRegisterResource", unsafe {
            register(self.encoder.as_ptr(), &mut params)
        })?;
        let registered = NonNull::new(params.registeredResource).ok_or(Error::Driver {
            call: "nvEncRegisterResource",
            status: Status(abi::NV_ENC_ERR_RESOURCE_REGISTER_FAILED),
            detail: String::new(),
        })?;
        Ok(InputSurface {
            session: self,
            registered,
            memory: Memory::Texture(texture),
            width: init.width,
            height: init.height,
            // The picture's `inputPitch` for Direct3D input is its width.
            pitch: init.width,
            pixel_format: init.pixel_format,
            lease: None,
        })
    }

    /// Creates one output buffer.
    pub(crate) fn create_bitstream_buffer(&self) -> Result<BitstreamBuffer<'_>, Error> {
        let events = self.initialized()?.events;
        let create = entry!(self, nvEncCreateBitstreamBuffer)?;
        let mut params = NV_ENC_CREATE_BITSTREAM_BUFFER::ZERO;
        params.version = self.versions.create_bitstream_buffer;
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current.
        // `params` is a live struct with the driver's layout, version set,
        // everything else zero (size and heap are chosen by the driver).
        self.check("nvEncCreateBitstreamBuffer", unsafe {
            create(self.encoder.as_ptr(), &mut params)
        })?;
        let buffer = NonNull::new(params.bitstreamBuffer).ok_or(Error::Driver {
            call: "nvEncCreateBitstreamBuffer",
            status: Status(abi::NV_ENC_ERR_OUT_OF_MEMORY),
            detail: String::new(),
        })?;
        // Owned from here: dropping it destroys the buffer.
        let mut buffer = BitstreamBuffer {
            session: self,
            buffer,
            held: None,
            read: false,
            event: None,
            signalled: false,
            frame: 0,
        };
        if events {
            buffer.event = Some(self.register_event()?);
        }
        Ok(buffer)
    }

    /// Submits one mapped picture for encoding into an output buffer.
    ///
    /// Returns `true` when the driver has output ready, `false` when it
    /// needs more input first. Either way the driver now holds both.
    /// Private: [`BitstreamBuffer::submit`] is the only caller, and it is
    /// what keeps the two alive and unreleased.
    fn encode_raw(
        &self,
        input: &MappedInput<'_>,
        output: NonNull<c_void>,
        event: Option<&Event>,
        picture: &Picture,
    ) -> Result<bool, Error> {
        // Also the check that `initialize` has built the block.
        #[cfg_attr(not(feature = "fault-injection"), allow(unused_variables))]
        let init = self.initialized()?;
        self.refuse_while_emptying()?;
        let encode = entry!(self, nvEncEncodePicture)?;
        // The session's prebuilt block (`initialize` filled in what every
        // picture shares); only this picture's fields are written here.
        let mut params = self.picture.borrow_mut();
        params.inputPitch = input.pitch;
        params.encodePicFlags = if picture.force_keyframe {
            abi::NV_ENC_PIC_FLAG_FORCEIDR.0 | abi::NV_ENC_PIC_FLAG_OUTPUT_SPSPPS.0
        } else {
            0
        };
        params.frameIdx = picture.frame_index;
        // The timestamp is the one field the driver carries from a frame to
        // the picture encoded from it, through any reordering. It is given
        // the frame index; the caller's own timestamp stays on our side.
        params.inputTimeStamp = u64::from(picture.frame_index);
        params.inputBuffer = input.mapped.as_ptr();
        params.outputBitstream = output.as_ptr();
        params.completionEvent = event.map_or(core::ptr::null_mut(), Event::as_ptr);
        params.bufferFmt = input.format;

        #[cfg(feature = "fault-injection")]
        match init.fault {
            Some(crate::config::Fault::PicParamsVersion(v)) => params.version = v,
            Some(crate::config::Fault::PicParamsPitch(p)) => params.inputPitch = p,
            _ => {}
        }

        let _current = self.device.make_current()?;
        // From here the driver may hold the picture, whatever it returns.
        self.unflushed.set(true);
        // SAFETY: live, initialised session handle, context current.
        // `params` is a live struct with the driver's layout, version set,
        // reserved fields zero and every optional pointer null, except with
        // completion events, where `completionEvent` is the output buffer's
        // own registered event, as alive as the buffer. `inputBuffer`
        // is a mapping of this session and `outputBitstream` a bitstream
        // buffer of this session, alive and not locked. The driver may keep
        // using both after this call returns; the one caller,
        // `BitstreamBuffer::submit`, moves the mapping into the buffer. The
        // buffer is not released before its output is read, nor the mapping
        // before the picture made from it is read
        // (`Encoder::release_input`), unless the session is flushed first.
        let status = time(Stage::Encode, || unsafe {
            encode(self.encoder.as_ptr(), &mut **params)
        });
        if status == abi::NV_ENC_ERR_NEED_MORE_INPUT {
            return Ok(false);
        }
        self.check("nvEncEncodePicture", status)?;
        Ok(true)
    }

    /// Tells the driver the stream has ended. It lets go of every picture
    /// it was holding: each submission still waiting for output may be
    /// locked afterwards, in submission order, or released unread.
    ///
    /// It takes as long as the driver takes. With completion events an error
    /// may leave the signal owed ([`Session::flush_owed`]); the next call then
    /// waits for that one.
    pub(crate) fn end_of_stream(&self) -> Result<(), Error> {
        self.flush(Duration::MAX)
    }

    /// Nothing about a next picture is said to the driver between an end of
    /// stream and its signal.
    fn refuse_while_emptying(&self) -> Result<(), Error> {
        if self.flush_owed.get() {
            return Err(Error::InvalidCall {
                reason: "the encoder is still being emptied: call `finish` or `resize` again first",
            });
        }
        Ok(())
    }

    /// Whether a picture has been submitted since the last end of stream.
    pub(crate) fn unflushed(&self) -> bool {
        self.unflushed.get()
    }

    /// Whether an end of stream has been sent and not been seen to finish.
    pub(crate) fn flush_owed(&self) -> bool {
        self.flush_owed.get()
    }

    /// [`Session::end_of_stream`], waiting for at most `limit` for the signal:
    /// [`Error::Timeout`] if it has not come. Without completion events the
    /// driver call itself waits, and `limit` means nothing.
    fn flush(&self, limit: Duration) -> Result<(), Error> {
        self.initialized()?;
        if !self.flush_owed.get() {
            self.send_end_of_stream()?;
            self.flush_owed.set(self.flushed.is_some());
        }
        if let Some(event) = &self.flushed {
            // With events the call only announces the end; the driver has let
            // go of its pictures when it signals.
            #[cfg(feature = "fault-injection")]
            self.spoil_wait()?;
            if !self.wait_for(event, limit)? {
                return Err(Error::Timeout);
            }
            self.flush_owed.set(false);
        }
        self.unflushed.set(false);
        Ok(())
    }

    /// Fails as on a lost device, as often as the fault asks for.
    #[cfg(feature = "fault-injection")]
    fn spoil_wait(&self) -> Result<(), Error> {
        let done = self.spoiled.get();
        match self.initialized()?.fault {
            Some(crate::config::Fault::FlushSignalLost(n)) if done < n => {
                self.spoiled.set(done + 1);
                Err(Error::Driver {
                    call: "nvEncEncodePicture",
                    status: Status(abi::NV_ENC_ERR_DEVICE_NOT_EXIST),
                    detail: String::new(),
                })
            }
            _ => Ok(()),
        }
    }

    /// Fails instead of reading an output, as often as the fault asks for.
    #[cfg(feature = "fault-injection")]
    fn spoil_lock(&self) -> Result<(), Error> {
        let done = self.spoiled.get();
        match self.initialized()?.fault {
            Some(crate::config::Fault::OutputNotRead(n)) if done < n => {
                self.spoiled.set(done + 1);
                Err(Error::Driver {
                    call: "nvEncLockBitstream",
                    status: Status(abi::NV_ENC_ERR_GENERIC),
                    detail: String::new(),
                })
            }
            _ => Ok(()),
        }
    }

    /// Waits for an event the driver signals, for at most `limit`, and takes
    /// the signal. Whether it came. In steps, because a lost device signals
    /// nothing any more: that is an error, also when the limit is short.
    fn wait_for(&self, event: &Event, limit: Duration) -> Result<bool, Error> {
        let mut left = limit;
        loop {
            let step = left.min(Duration::from_secs(1));
            if event.wait(step) {
                return Ok(true);
            }
            self.device.check_alive()?;
            left -= step;
            if left.is_zero() {
                return Ok(false);
            }
        }
    }

    /// The driver call of [`Session::flush`].
    fn send_end_of_stream(&self) -> Result<(), Error> {
        let encode = entry!(self, nvEncEncodePicture)?;
        let mut params = Box::new(NV_ENC_PIC_PARAMS::ZERO);
        params.version = self.versions.pic_params;
        params.encodePicFlags = abi::NV_ENC_PIC_FLAG_EOS.0;
        if let Some(event) = &self.flushed {
            // Nothing is owed on it, so a signal left on it is not this one's.
            event.wait(Duration::ZERO);
            params.completionEvent = event.as_ptr();
        }
        let _current = self.device.make_current()?;
        // SAFETY: live, initialised session handle, context current.
        // `params` is a live struct with the driver's layout, version set
        // and only the end-of-stream flag besides (and with completion events
        // a registered event of the session's): the API takes no input and no
        // output buffer for this call. Every buffer the driver holds
        // is still alive: a held buffer is never released unflushed.
        let status = unsafe { encode(self.encoder.as_ptr(), &mut *params) };
        self.check("nvEncEncodePicture", status)
    }

    /// Makes sure the driver holds no picture, flushing it if it might.
    /// Returns whether that is now certain. Called before anything the
    /// driver may be holding is released; on `false` the caller must leak
    /// instead of releasing.
    ///
    /// The first call waits for up to [`FLUSH_LIMIT`]; while the signal is
    /// owed, further ones only look whether it has come.
    pub(crate) fn flush_before_release(&self) -> bool {
        let limit = if self.flush_owed.get() {
            Duration::ZERO
        } else {
            FLUSH_LIMIT
        };
        !(self.unflushed.get() || self.flush_owed.get()) || self.flush(limit).is_ok()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let Some(destroy) = self.driver.functions().nvEncDestroyEncoder else {
            return;
        };
        // The API wants an encoder flushed before it is closed. Nothing
        // that borrows the session is left by now, so this only matters for
        // the driver's own state; a failure changes nothing below.
        let flushed = self.flush_before_release();
        match self.flushed.take() {
            Some(event) if flushed => self.unregister_event(event),
            // The driver may still signal it: never closed.
            Some(event) => event.leak(),
            None => {}
        }
        // If the context cannot be made current the destroy below fails
        // too; neither can be reported from `drop`.
        let _current = self.device.make_current();
        // SAFETY: `self.encoder` came from `nvEncOpenEncodeSessionEx` and is
        // destroyed only here. Nothing made from the session is left:
        // surfaces and buffers borrow it, so they are gone before it drops,
        // and none of them was released while the driver held it (module
        // docs). The driver and the context are still alive (fields drop
        // after this body).
        unsafe {
            destroy(self.encoder.as_ptr());
        }
    }
}

impl core::fmt::Debug for Session {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Session")
            .field("initialized", &self.initialized.get())
            .finish_non_exhaustive()
    }
}

/// The value in `cell`, made by `make` the first time.
fn made<T>(cell: &OnceCell<T>, make: impl FnOnce() -> Result<T, Error>) -> Result<&T, Error> {
    if let Some(value) = cell.get() {
        return Ok(value);
    }
    let value = make()?;
    Ok(cell.get_or_init(|| value))
}

/// What accompanies one picture into the encoder.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Picture {
    /// The frame's position in input order; it travels through the driver
    /// as the picture's timestamp.
    pub(crate) frame_index: u32,
    pub(crate) force_keyframe: bool,
}

/// Where a surface's picture is.
enum Memory<'s> {
    /// The session's own CUDA memory, which frames are uploaded to.
    Cuda(DeviceBuffer<'s>),
    /// A picture in the caller's device memory, read in place. The clone keeps
    /// it allocated.
    Picture(CudaPicture),
    /// The caller's texture, read in place. The counted reference keeps it
    /// alive.
    #[cfg(target_os = "windows")]
    Texture(crate::D3d11Texture),
}

/// GPU memory holding one picture, registered with a session as an encoder
/// input. Unregistered, then freed (or let go of), on drop.
pub(crate) struct InputSurface<'s> {
    session: &'s Session,
    registered: NonNull<c_void>,
    /// Declared after `registered` is released in `drop`: the memory is
    /// freed only once the driver no longer knows it.
    memory: Memory<'s>,
    width: u32,
    height: u32,
    pitch: u32,
    pixel_format: PixelFormat,
    /// While a picture in the caller's memory is being encoded, the caller's
    /// stand-in for the right to leave it unchanged. Not dropped before the
    /// driver has let go of the picture: this is inside the mapping then.
    lease: Option<Box<dyn Send>>,
}

impl<'s> InputSurface<'s> {
    /// Takes the caller's lease on the picture for the next submission.
    pub(crate) fn hold(&mut self, lease: Box<dyn Send>) {
        self.lease = Some(lease);
    }

    /// Gives the lease back: nothing is being encoded from this memory.
    pub(crate) fn end_lease(&mut self) {
        self.lease = None;
    }

    /// The session the surface belongs to.
    pub(crate) fn session(&self) -> &'s Session {
        self.session
    }

    /// Which memory of the caller's this surface is; `None` for the session's
    /// own.
    pub(crate) fn source(&self) -> Option<SourceKey> {
        match &self.memory {
            #[cfg(target_os = "windows")]
            Memory::Texture(t) => Some(t.key()),
            Memory::Picture(p) => Some(p.key()),
            Memory::Cuda(_) => None,
        }
    }

    /// Copies a picture in the caller's device memory into the surface, on the
    /// GPU, after the work that makes it. When the caller of this has called
    /// [`Session::finish_upload`] too, nothing reads the picture any more.
    pub(crate) fn copy_picture(&mut self, frame: &CudaFrame<'_>) -> Result<(), Error> {
        let session = self.session;
        let (stream, own) = match session.upload_stream() {
            Some(s) => (s, false),
            None => {
                let make = || session.require_cuda()?.create_stream();
                (made(&session.device_stream, make)?, true)
            }
        };
        session.order(frame, Some(stream))?;
        let buffer = self.own_memory()?;
        let copied = buffer.copy_picture(frame.picture, stream);
        if own {
            let done = stream.synchronize();
            copied.and(done)
        } else {
            copied
        }
    }

    /// The session's own device memory, the only kind anything is copied into:
    /// what is the caller's is read in place and never written.
    fn own_memory(&mut self) -> Result<&mut DeviceBuffer<'s>, Error> {
        match &mut self.memory {
            Memory::Cuda(buffer) => Ok(buffer),
            _ => Err(Error::InvalidCall {
                reason: "a frame cannot be copied into the caller's memory",
            }),
        }
    }

    /// The row pitch of the device memory, in bytes.
    pub(crate) fn pitch(&self) -> u32 {
        self.pitch
    }

    /// Copies a frame's two planes into the device memory: two driver
    /// calls, each straight from the caller's slice.
    pub(crate) fn upload<S: Sample>(&mut self, frame: &Frame<'_, S>) -> Result<(), Error> {
        if S::FORMAT != self.pixel_format {
            return Err(Error::InvalidFrame {
                reason: "the frame's sample type is not the encoder's pixel format",
            });
        }
        let (width, height) = (self.width as usize, self.height as usize);
        // The copies count bytes: rows and strides of two-byte samples are
        // twice as many bytes as samples.
        let bytes = self.pixel_format.bytes_per_sample();
        let (y_pitch, uv_pitch) = match (
            frame.y_stride.checked_mul(bytes),
            frame.uv_stride.checked_mul(bytes),
        ) {
            (Some(y), Some(uv)) => (y, uv),
            _ => {
                return Err(Error::InvalidFrame {
                    reason: "a stride is too large",
                })
            }
        };
        let row = width * bytes;
        // Queued on the encoder's stream when it has one: the caller
        // (`Encoder::submit`) waits for it before the frame's borrow ends.
        // Otherwise on the private copy stream, waited for right here.
        let session = self.session;
        let (stream, wait_here) = match (session.upload_stream(), session.copy_stream.as_ref()) {
            (Some(s), _) => (Some(s), None),
            (None, Some(c)) => (Some(c), Some(c)),
            (None, None) => (None, None),
        };
        let copied = self.copy_planes(frame, y_pitch, uv_pitch, row, height, stream);
        // Also after a failure: the luma copy queued before a chroma copy
        // that failed still reads the caller's frame.
        match wait_here {
            Some(c) => copied.and(c.synchronize()),
            None => copied,
        }
    }

    /// Copies the planes of a planar or BGRA frame into the device memory,
    /// one driver call each: like [`InputSurface::upload`], queued on the
    /// encoder's stream when it has one.
    pub(crate) fn upload_host(&mut self, frame: &crate::HostFrame<'_>) -> Result<(), Error> {
        let session = self.session;
        let copies = frame.copies(self.width, self.height, self.pitch as usize)?;
        let buffer = self.own_memory()?;
        let wait_here = match session.upload_stream() {
            Some(_) => None,
            None => session.copy_stream.as_ref(),
        };
        let mut result = Ok(());
        for plane in copies {
            result = buffer.copy_plane_from_host(&plane, session.upload_stream().or(wait_here));
            if result.is_err() {
                break;
            }
        }
        // Also after a failure: the planes queued before it are still read.
        match wait_here {
            Some(c) => result.and(c.synchronize()),
            None => result,
        }
    }

    fn copy_planes<S: Sample>(
        &mut self,
        frame: &Frame<'_, S>,
        y_pitch: usize,
        uv_pitch: usize,
        row: usize,
        height: usize,
        stream: Option<&Stream>,
    ) -> Result<(), Error> {
        let buffer = self.own_memory()?;
        if y_pitch == uv_pitch {
            // One buffer holding the luma rows and then the chroma rows at
            // one pitch (what `Frame::from_nv12` and `from_p010` make):
            // one driver call for both planes instead of two.
            if let Some(result) = buffer
                .copy_adjacent_planes_from_host(frame.y, frame.uv, y_pitch, row, height, stream)
            {
                return result;
            }
        }
        buffer.copy_rows_from_host(frame.y, y_pitch, 0, row, height, stream)?;
        buffer.copy_rows_from_host(frame.uv, uv_pitch, height, row, height / 2, stream)
    }

    /// Maps the surface for encoding. The mapping owns the surface until it
    /// is unmapped. On failure the surface comes back with the error.
    #[allow(clippy::result_large_err)]
    pub(crate) fn map(self) -> Result<MappedInput<'s>, (Error, Self)> {
        let map = match entry!(self.session, nvEncMapInputResource) {
            Ok(map) => map,
            Err(e) => return Err((e, self)),
        };
        let mut params = NV_ENC_MAP_INPUT_RESOURCE::ZERO;
        params.version = self.session.versions.map_input_resource;
        params.registeredResource = self.registered.as_ptr();
        let current = match self.session.device.make_current() {
            Ok(current) => current,
            Err(e) => return Err((e, self)),
        };
        // SAFETY: live session handle, context current. `params` is a live
        // struct with the driver's layout, version set, reserved fields
        // zero; `registeredResource` is a registration of this session that
        // `self` keeps registered.
        let status = time(Stage::Map, || unsafe {
            map(self.session.encoder.as_ptr(), &mut params)
        });
        drop(current);
        if let Err(e) = self.session.check("nvEncMapInputResource", status) {
            return Err((e, self));
        }
        match NonNull::new(params.mappedResource) {
            Some(mapped) => Ok(MappedInput {
                mapped,
                format: params.mappedBufferFmt,
                pitch: self.pitch,
                surface: Some(self),
            }),
            None => Err((
                Error::Driver {
                    call: "nvEncMapInputResource",
                    status: Status(abi::NV_ENC_ERR_MAP_FAILED),
                    detail: String::new(),
                },
                self,
            )),
        }
    }
}

impl Drop for InputSurface<'_> {
    fn drop(&mut self) {
        let Some(unregister) = self.session.driver.functions().nvEncUnregisterResource else {
            return;
        };
        let _current = self.session.device.make_current();
        // SAFETY: `self.registered` came from `nvEncRegisterResource` on
        // this session, which is still open (`self.session` is a live
        // borrow), is not mapped (a mapping owns the surface, so this drop
        // cannot run while one exists), and is unregistered only here. The
        // memory is freed after this, when `self.memory` drops.
        unsafe {
            unregister(self.session.encoder.as_ptr(), self.registered.as_ptr());
        }
    }
}

/// An input surface mapped for encoding. Unmapped on drop, after which the
/// surface it owns is released too; [`MappedInput::unmap`] gives the surface
/// back instead.
///
/// A mapping on its own is never held by the driver: submitting it moves it
/// into a [`BitstreamBuffer`], which decides when it may be released.
pub(crate) struct MappedInput<'s> {
    mapped: NonNull<c_void>,
    format: NV_ENC_BUFFER_FORMAT,
    pitch: u32,
    /// `Some` until `unmap` takes it.
    surface: Option<InputSurface<'s>>,
}

impl<'s> MappedInput<'s> {
    /// Unmaps the surface and returns it for the next frame. `None` only if
    /// the mapping was already taken apart, which no caller can observe.
    pub(crate) fn unmap(mut self) -> Option<InputSurface<'s>> {
        let surface = self.surface.take()?;
        Self::release(&surface, self.mapped);
        Some(surface)
    }

    /// Gives up on the mapping without telling the driver: nothing is
    /// unmapped, unregistered or freed. For the one case where the driver
    /// may still be using the surface and could not be flushed.
    fn leak(mut self) {
        if let Some(surface) = self.surface.take() {
            // Neither `Drop for InputSurface` nor `Drop for DeviceBuffer`
            // runs: the registration and the device memory stay as the
            // driver last saw them.
            let _ = ManuallyDrop::new(surface);
        }
    }

    fn release(surface: &InputSurface<'_>, mapped: NonNull<c_void>) {
        let Some(unmap) = surface.session.driver.functions().nvEncUnmapInputResource else {
            return;
        };
        let _current = surface.session.device.make_current();
        // SAFETY: `mapped` came from `nvEncMapInputResource` on this
        // session, which is still open, and is unmapped exactly once: the
        // two callers (`unmap` and `drop`) are told apart by `surface`
        // being taken. A failure cannot be acted on: the surface is
        // unregistered or reused either way.
        time(Stage::Unmap, || unsafe {
            unmap(surface.session.encoder.as_ptr(), mapped.as_ptr());
        });
    }
}

impl Drop for MappedInput<'_> {
    fn drop(&mut self) {
        if let Some(surface) = &self.surface {
            Self::release(surface, self.mapped);
        }
        // `self.surface` drops next: unregister, then free.
    }
}

/// An output buffer of a session, and the input of the picture being
/// encoded into it, if any. Destroyed on drop, after a flush if the driver
/// may still hold it.
pub(crate) struct BitstreamBuffer<'s> {
    session: &'s Session,
    buffer: NonNull<c_void>,
    /// The mapped input submitted with this buffer. The driver may hold it
    /// until the picture made from it has been read. With B-frames that is not
    /// always the picture in this buffer: buffers are filled in decode order.
    held: Option<MappedInput<'s>>,
    /// The frame `held` is the picture of (`Picture::frame_index`).
    frame: u32,
    /// Whether the output of the current submission has been locked. Until
    /// then the driver may hold the buffer.
    read: bool,
    /// With completion events, the one the driver signals when this buffer's
    /// picture is done. Registered.
    event: Option<Event>,
    /// Whether the signal for the current submission has been taken.
    signalled: bool,
}

impl<'s> BitstreamBuffer<'s> {
    /// The session the buffer belongs to.
    pub(crate) fn session(&self) -> &'s Session {
        self.session
    }

    /// Submits one mapped picture for encoding into this buffer. The
    /// mapping moves in and stays until [`BitstreamBuffer::take_input`].
    ///
    /// Returns `true` when the driver has output ready: this buffer, and
    /// every buffer submitted before it that was still waiting, may now be
    /// locked, in submission order. Returns `false` when the driver needs
    /// more input first (B-frames, lookahead).
    ///
    /// On failure the driver holds nothing and the mapping comes back.
    #[allow(clippy::result_large_err)]
    pub(crate) fn submit(
        &mut self,
        input: MappedInput<'s>,
        picture: &Picture,
    ) -> Result<bool, (Error, MappedInput<'s>)> {
        if self.held.is_some() {
            return Err((
                Error::InvalidCall {
                    reason: "an output buffer was submitted again before its picture was read",
                },
                input,
            ));
        }
        match self
            .session
            .encode_raw(&input, self.buffer, self.event.as_ref(), picture)
        {
            Ok(ready) => {
                self.held = Some(input);
                self.frame = picture.frame_index;
                self.read = false;
                self.signalled = false;
                Ok(ready)
            }
            Err(e) => Err((e, input)),
        }
    }

    /// Locks the buffer and waits for its picture to finish encoding. The
    /// buffer must hold a submission, and the driver must have reported
    /// output ready for it.
    ///
    /// With completion events it waits for the picture's event first, for at
    /// most `limit`: `None` if it did not come. Nothing has changed then, and
    /// the driver still holds the buffer and its input. Without them it
    /// ignores `limit` and waits in the driver.
    pub(crate) fn lock(
        &mut self,
        limit: Duration,
    ) -> Result<Option<LockedBitstream<'_, 's>>, Error> {
        if self.held.is_none() {
            return Err(Error::InvalidCall {
                reason: "an output buffer was locked with no picture submitted to it",
            });
        }
        if !self.wait_for_event(limit)? {
            return Ok(None);
        }
        #[cfg(feature = "fault-injection")]
        self.session.spoil_lock()?;
        let lock = entry!(self.session, nvEncLockBitstream)?;
        // The session's prebuilt block (version set, `doNotWait` and the
        // other inputs zero); the driver overwrites every output field.
        //
        // `doNotWait` stays zero: a picture's completion event is the way to
        // ask whether it is done.
        let mut params = self.session.lock.borrow_mut();
        params.outputBitstream = self.buffer.as_ptr();
        let _current = self.session.device.make_current()?;
        // SAFETY: live session handle, context current. `params` is a live
        // struct with the driver's layout, version set, reserved fields
        // zero (so `doNotWait` is 0: the call blocks until the picture is
        // done). `outputBitstream` is a buffer of this session, alive and
        // not locked (`&mut self`, and a lock borrows the buffer mutably).
        let status = time(Stage::Lock, || unsafe {
            lock(self.session.encoder.as_ptr(), &mut **params)
        });
        self.session.check("nvEncLockBitstream", status)?;
        // The picture is out: the driver is done with this buffer.
        self.read = true;
        let guard = LockedBitstream {
            data: params.bitstreamBufferPtr.cast::<u8>(),
            len: params.bitstreamSizeInBytes as usize,
            timestamp: params.outputTimeStamp,
            picture_type: PictureType::from_abi(params.pictureType),
            average_qp: params.frameAvgQP,
            buffer: self,
        };
        if guard.data.is_null() && guard.len != 0 {
            // Dropping `guard` unlocks.
            return Err(Error::Driver {
                call: "nvEncLockBitstream",
                status: Status(abi::NV_ENC_ERR_INVALID_PTR),
                detail: String::new(),
            });
        }
        Ok(Some(guard))
    }

    /// Whether the picture's event has come, waiting for it for at most
    /// `limit`; `true` without completion events.
    fn wait_for_event(&mut self, limit: Duration) -> Result<bool, Error> {
        let Some(event) = self.event.as_ref().filter(|_| !self.signalled) else {
            return Ok(true);
        };
        self.signalled = time(Stage::Lock, || self.session.wait_for(event, limit))?;
        Ok(self.signalled)
    }

    /// Whether it holds a submission whose output has not been read.
    pub(crate) fn is_unread(&self) -> bool {
        self.held.is_some() && !self.read
    }

    /// The caller's memory of the submission it holds.
    pub(crate) fn source(&self) -> Option<SourceKey> {
        self.held.as_ref()?.surface.as_ref()?.source()
    }

    /// The frame whose picture the input is, if the output has been read and
    /// the input is still here.
    pub(crate) fn waits_for(&self) -> Option<u32> {
        (self.read && self.held.is_some()).then_some(self.frame)
    }

    /// Takes back the input of a submission whose output has been read,
    /// unmapped and ready for the next frame. `None` if there is none, or
    /// if the output has not been read yet. Only for a caller that has also
    /// read the picture made from the input ([`BitstreamBuffer::waits_for`]):
    /// before that the GPU may be reading it.
    pub(crate) fn take_input(&mut self) -> Option<InputSurface<'s>> {
        if !self.read {
            return None;
        }
        self.read = false;
        self.held.take()?.unmap()
    }
}

impl Drop for BitstreamBuffer<'_> {
    fn drop(&mut self) {
        if self.held.is_some() && !self.session.flush_before_release() {
            // The driver may still hold this buffer and its input, and it
            // could not be flushed. Releasing them now would be a
            // use-after-free inside the driver, so they are leaked: the
            // driver frees its side with the encoder, and the CUDA context
            // frees the device memory. A picture of the caller's keeps its
            // owner and its lease for good.
            if let Some(held) = self.held.take() {
                held.leak();
            }
            // And it may still signal the event: never closed.
            if let Some(event) = self.event.take() {
                event.leak();
            }
            return;
        }
        if let Some(event) = self.event.take() {
            self.session.unregister_event(event);
        }
        // Unmap, unregister and free the input first, then the buffer: the
        // order the driver's own samples use.
        drop(self.held.take());
        let Some(destroy) = self.session.driver.functions().nvEncDestroyBitstreamBuffer else {
            return;
        };
        let _current = self.session.device.make_current();
        // SAFETY: `self.buffer` came from `nvEncCreateBitstreamBuffer` on
        // this session, which is still open, is not locked (a lock borrows
        // the buffer, so this drop cannot run while one exists), and is
        // destroyed only here. The driver does not hold it: either no
        // picture was submitted to it, or its output was read and the input
        // taken back, or the session was flushed just above.
        unsafe {
            destroy(self.session.encoder.as_ptr(), self.buffer.as_ptr());
        }
    }
}

/// A locked output buffer: the encoded picture's bytes and what the driver
/// says about it. Unlocked on drop.
pub(crate) struct LockedBitstream<'a, 's> {
    buffer: &'a mut BitstreamBuffer<'s>,
    data: *const u8,
    len: usize,
    /// The `inputTimeStamp` of the frame this picture was encoded from.
    pub(crate) timestamp: u64,
    pub(crate) picture_type: PictureType,
    pub(crate) average_qp: u32,
}

impl LockedBitstream<'_, '_> {
    /// The encoded bytes, readable until the lock is dropped.
    pub(crate) fn data(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        // SAFETY: `data` is non-null (checked in `lock` when `len != 0`) and
        // the driver guarantees `len` readable bytes there until
        // `nvEncUnlockBitstream`, which runs only when `self` drops; the
        // returned borrow cannot outlive `self`. Nothing writes the bytes
        // meanwhile: the session cannot be called from another thread and
        // the buffer cannot be resubmitted while it is mutably borrowed.
        unsafe { core::slice::from_raw_parts(self.data, self.len) }
    }
}

impl Drop for LockedBitstream<'_, '_> {
    fn drop(&mut self) {
        let session = self.buffer.session;
        let Some(unlock) = session.driver.functions().nvEncUnlockBitstream else {
            return;
        };
        let _current = session.device.make_current();
        // SAFETY: the buffer was locked by the `nvEncLockBitstream` call
        // that made this guard, on this session, which is still open; it is
        // unlocked only here.
        time(Stage::Unlock, || unsafe {
            unlock(session.encoder.as_ptr(), self.buffer.buffer.as_ptr());
        });
    }
}

#[cfg(test)]
mod preset_table;

#[cfg(test)]
mod tests {
    use super::usable_error_text;

    /// As in 0.7.1: they can go into `catch_unwind` as they are.
    #[test]
    fn contexts_sessions_and_buffers_are_unwind_safe() {
        fn both<T: std::panic::UnwindSafe + std::panic::RefUnwindSafe>() {}
        fn one<T: std::panic::UnwindSafe>() {}
        both::<crate::CudaContext>();
        both::<crate::PinnedBuffer<u8>>();
        one::<super::Session>();
    }

    /// The three kinds of last-error string this driver has been seen to
    /// return, and what is kept of each.
    #[test]
    fn only_real_messages_are_kept() {
        let real = "Gop Length should be greater than number of B frames + 1";
        assert_eq!(usable_error_text(real), Some(real));
        assert_eq!(usable_error_text("  trimmed text \n"), Some("trimmed text"));
        // Left over from a call that set no message.
        assert_eq!(usable_error_text("Success."), None);
        assert_eq!(usable_error_text("success."), None);
        // Bytes that are not text.
        assert_eq!(usable_error_text("z\u{4}"), None);
        assert_eq!(usable_error_text("bad\u{0}text"), None);
        assert_eq!(usable_error_text(""), None);
        assert_eq!(usable_error_text("   "), None);
        // Too short to be a message; 4 characters is the first length kept.
        assert_eq!(usable_error_text("abc"), None);
        assert_eq!(usable_error_text("abcd"), Some("abcd"));
    }
}
