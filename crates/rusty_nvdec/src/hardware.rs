//! One hardware decoder (`CUvideodecoder`): create, reconfigure, decode a
//! picture, map a finished frame, destroy.
//!
//! All `unsafe` here is calls into the driver through the function pointers
//! [`Driver`] resolved, plus the unsafe functions they need.

use core::ffi::{c_int, c_ulong, c_void};
use core::mem::ManuallyDrop;
use core::ptr::NonNull;
use std::sync::Arc;

use crate::abi::{
    self, CUresult, Zeroed, CUVIDDECODECAPS, CUVIDDECODECREATEINFO, CUVIDGETDECODESTATUS,
    CUVIDPICPARAMS, CUVIDPROCPARAMS, CUVIDRECONFIGUREDECODERINFO, CUVIDRECT16,
};
use crate::config::MAX_SURFACES;
use crate::cuda::{CudaContext, Current};
use crate::geometry::Geometry;
use crate::{Capabilities, ChromaFormat, Codec, DecodeStatus, Driver, Error};

/// Frames that may be mapped at the same time. One is mapped at most; whether
/// the second helps was not measured.
const OUTPUT_SURFACES: c_ulong = 2;

/// Turns the `CUresult` of an `nvcuvid` function into a `Result`.
pub(crate) fn check(call: &'static str, code: CUresult) -> Result<(), Error> {
    if code == abi::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Nvdec { call, code })
    }
}

/// Asks what the GPU of the current context can decode.
pub(crate) fn capabilities(
    driver: &Driver,
    _now: Current<'_>,
    codec: Codec,
    chroma: ChromaFormat,
    bit_depth: u8,
) -> Result<Capabilities, Error> {
    let mut caps = CUVIDDECODECAPS::ZERO;
    caps.eCodecType = codec.to_abi();
    caps.eChromaFormat = chroma.to_abi();
    caps.nBitDepthMinus8 = bit_depth
        .checked_sub(8)
        .ok_or(Error::InvalidCall {
            reason: "the bit depth is below 8",
        })?
        .into();
    // SAFETY: `caps` is a live, writable struct with the C layout (proven in
    // `abi::layout`) whose input fields are set and whose reserved fields are
    // zero. The function fills in its output fields and keeps no pointer. A
    // context is current, as it requires (`_now`).
    check("cuvidGetDecoderCaps", unsafe {
        (driver.functions().get_decoder_caps)(&mut caps)
    })?;
    Ok(Capabilities::from_abi(&caps))
}

/// How a picture is to be read back, from the parser's display callback.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Picture {
    pub index: c_int,
    pub progressive: bool,
    pub top_field_first: bool,
    /// `repeat_first_field`: -1 is an unpaired field.
    pub repeat: c_int,
}

/// A live hardware decoder. Destroyed on drop.
pub(crate) struct Hardware {
    handle: NonNull<c_void>,
    geometry: Geometry,
    /// Decode surfaces it was made (or reconfigured) with.
    surfaces: u32,
    /// The largest coded size it can be reconfigured to.
    max: (u32, u32),
    cuda: Arc<CudaContext>,
    driver: Arc<Driver>,
}

fn rect([left, top, right, bottom]: [i16; 4]) -> CUVIDRECT16 {
    CUVIDRECT16 {
        left,
        top,
        right,
        bottom,
    }
}

impl Hardware {
    /// Makes a decoder in `cuda`, which is current. `max` is the largest coded
    /// size to leave room for.
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        _now: Current<'_>,
        driver: &Arc<Driver>,
        cuda: &Arc<CudaContext>,
        codec: Codec,
        geometry: Geometry,
        surfaces: u32,
        max: (u32, u32),
    ) -> Result<Self, Error> {
        let (width, height) = geometry.coded;
        let target = geometry.target();
        let mut info = CUVIDDECODECREATEINFO::ZERO;
        info.ulWidth = width as c_ulong;
        info.ulHeight = height as c_ulong;
        info.ulNumDecodeSurfaces = surfaces as c_ulong;
        info.CodecType = codec.to_abi();
        info.ChromaFormat = geometry.chroma.to_abi();
        info.ulCreationFlags = abi::cudaVideoCreate_PreferCUVID as c_ulong;
        info.bitDepthMinus8 = c_ulong::from(geometry.format.bit_depth() - 8);
        info.ulMaxWidth = max.0.max(width) as c_ulong;
        info.ulMaxHeight = max.1.max(height) as c_ulong;
        info.display_area = rect(geometry.source_area());
        info.OutputFormat = geometry.format.to_abi();
        // Both fields of an interlaced frame come out woven together, as
        // software decoders return them.
        info.DeinterlaceMode = abi::cudaVideoDeinterlaceMode_Weave;
        info.ulTargetWidth = target.0 as c_ulong;
        info.ulTargetHeight = target.1 as c_ulong;
        info.ulNumOutputSurfaces = OUTPUT_SURFACES;

        let mut handle = core::ptr::null_mut();
        // SAFETY: `info` is a live struct with the C layout (proven in
        // `abi::layout`), every field set or zero, and `vidLock` null: this
        // crate sees to it that the context is current in every call. The
        // function writes one handle through a pointer to a live local and
        // keeps neither pointer. The context is current (`_now`).
        check("cuvidCreateDecoder", unsafe {
            (driver.functions().create_decoder)(&mut handle, &mut info)
        })?;
        let handle = NonNull::new(handle).ok_or(Error::Nvdec {
            call: "cuvidCreateDecoder",
            // CUDA_ERROR_UNKNOWN: success with no decoder.
            code: 999,
        })?;
        Ok(Self {
            handle,
            geometry,
            surfaces,
            max: (max.0.max(width), max.1.max(height)),
            cuda: Arc::clone(cuda),
            driver: Arc::clone(driver),
        })
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    pub fn surfaces(&self) -> u32 {
        self.surfaces
    }

    /// Whether [`Hardware::reconfigure`] may be asked for this.
    pub fn can_become(&self, geometry: &Geometry) -> bool {
        self.geometry.format == geometry.format
            && self.geometry.chroma == geometry.chroma
            && geometry.coded.0 <= self.max.0
            && geometry.coded.1 <= self.max.1
    }

    /// Changes size in place. Every frame not yet read is lost.
    ///
    /// Only allowed inside the parser's sequence callback, where
    /// `State::prepare`, the one caller, runs.
    pub fn reconfigure(
        &mut self,
        _now: Current<'_>,
        geometry: Geometry,
        surfaces: u32,
    ) -> Result<(), Error> {
        let target = geometry.target();
        let mut info = CUVIDRECONFIGUREDECODERINFO::ZERO;
        (info.ulWidth, info.ulHeight) = geometry.coded;
        (info.ulTargetWidth, info.ulTargetHeight) = target;
        info.ulNumDecodeSurfaces = surfaces;
        info.display_area = rect(geometry.source_area());
        // SAFETY: a live decoder handle, and a live struct with the C layout
        // (proven in `abi::layout`), every field set or zero, which the
        // driver only reads. The caller runs in the sequence callback. No
        // frame is mapped: `Mapped` borrows `self`. The context is current
        // (`_now`).
        check("cuvidReconfigureDecoder", unsafe {
            (self.driver.functions().reconfigure_decoder)(self.handle.as_ptr(), &mut info)
        })?;
        self.geometry = geometry;
        self.surfaces = surfaces;
        Ok(())
    }

    /// Whether `index` is one of this decoder's surfaces.
    pub fn has_surface(&self, index: c_int) -> bool {
        u32::try_from(index).is_ok_and(|i| i < self.surfaces && i < MAX_SURFACES)
    }

    /// Starts decoding one picture.
    ///
    /// # Safety
    ///
    /// `picture` must be the pointer the parser passed to its decode
    /// callback, and that callback must still be running.
    pub unsafe fn decode(
        &mut self,
        _now: Current<'_>,
        picture: *mut CUVIDPICPARAMS,
    ) -> Result<(), Error> {
        // SAFETY: a live decoder handle. By this function's contract
        // `picture` is the driver's own struct, valid until the callback
        // returns, with everything it points to; the driver reads it before
        // this call returns. The context is current (`_now`).
        check("cuvidDecodePicture", unsafe {
            (self.driver.functions().decode_picture)(self.handle.as_ptr(), picture)
        })
    }

    /// Maps a decoded picture, which the caller takes to have this geometry,
    /// as device memory. Waits until the hardware has finished it.
    pub fn map(
        &mut self,
        _now: Current<'_>,
        picture: Picture,
        expected: &Geometry,
    ) -> Result<Mapped<'_>, Error> {
        // The driver gives every surface the decoder's present size. Whoever
        // expects another would read beyond it.
        if self.geometry != *expected {
            return Err(Error::InvalidCall {
                reason: "the decoder has changed its size since it decoded this frame",
            });
        }
        if !self.has_surface(picture.index) {
            return Err(Error::InvalidStream {
                reason: "a picture to show is outside the decoder's surfaces",
            });
        }
        let mut params = CUVIDPROCPARAMS::ZERO;
        params.progressive_frame = c_int::from(picture.progressive);
        params.top_field_first = c_int::from(picture.top_field_first);
        params.unpaired_field = c_int::from(picture.repeat < 0);
        params.second_field = picture.repeat.saturating_add(1);
        let (mut ptr, mut pitch) = (0u64, 0u32);
        // SAFETY: a live decoder handle and one of its surface numbers. The
        // driver writes one 64-bit address and one `unsigned int` through
        // pointers to live locals, and reads `params`, a live struct with the
        // C layout (proven in `abi::layout`) with its unused fields zero. The
        // context is current (`_now`).
        check("cuvidMapVideoFrame64", unsafe {
            (self.driver.functions().map_video_frame)(
                self.handle.as_ptr(),
                picture.index,
                &mut ptr,
                &mut pitch,
                &mut params,
            )
        })?;
        let mapped = Mapped {
            ptr,
            pitch: pitch as usize,
            hardware: self,
        };
        if ptr == 0 || mapped.pitch < mapped.hardware.geometry.row_bytes() {
            // Dropping `mapped` unmaps it.
            return Err(Error::Nvdec {
                call: "cuvidMapVideoFrame64",
                code: 999,
            });
        }
        Ok(mapped)
    }

    /// What the hardware says about a picture it has finished.
    fn status(&self, _now: Current<'_>, index: c_int) -> DecodeStatus {
        let mut status = CUVIDGETDECODESTATUS::ZERO;
        // SAFETY: a live decoder handle, a surface number checked by `map`,
        // and a live, writable struct with the C layout (proven in
        // `abi::layout`). The context is current (`_now`).
        let code = unsafe {
            (self.driver.functions().get_decode_status)(self.handle.as_ptr(), index, &mut status)
        };
        if code != abi::CUDA_SUCCESS {
            return DecodeStatus::Unknown;
        }
        match status.decodeStatus {
            abi::cuvidDecodeStatus_Success => DecodeStatus::Ok,
            abi::cuvidDecodeStatus_Error => DecodeStatus::Damaged,
            abi::cuvidDecodeStatus_Error_Concealed => DecodeStatus::Concealed,
            _ => DecodeStatus::Unknown,
        }
    }
}

impl Drop for Hardware {
    fn drop(&mut self) {
        // If the context cannot be made current the call fails too; neither
        // can be reported from `drop`.
        let _current = self.cuda.make_current();
        // SAFETY: the handle came from `cuvidCreateDecoder` and is destroyed
        // only here. No frame is mapped (`Mapped` borrows `self`), and the
        // context and the library are still alive (fields drop after this).
        unsafe {
            (self.driver.functions().destroy_decoder)(self.handle.as_ptr());
        }
    }
}

/// A decoded picture mapped as device memory: a surface of
/// `geometry.surface_rows()` rows. Unmapped on drop.
pub(crate) struct Mapped<'a> {
    pub ptr: u64,
    pub pitch: usize,
    hardware: &'a mut Hardware,
}

impl Mapped<'_> {
    pub fn status(&self, now: Current<'_>, index: c_int) -> DecodeStatus {
        self.hardware.status(now, index)
    }

    /// Unmaps the frame where the context is known to be current; dropping it
    /// makes it current first.
    pub fn unmap(self, _now: Current<'_>) {
        let this = ManuallyDrop::new(self);
        // SAFETY: as in `drop`, which does not run now. `map` hands out no
        // null address. The context is current (`_now`).
        unsafe {
            (this.hardware.driver.functions().unmap_video_frame)(
                this.hardware.handle.as_ptr(),
                this.ptr,
            );
        }
    }
}

impl Drop for Mapped<'_> {
    fn drop(&mut self) {
        if self.ptr == 0 {
            return;
        }
        let _current = self.hardware.cuda.make_current();
        // SAFETY: `self.ptr` came from `cuvidMapVideoFrame64` on this decoder
        // and is unmapped only here. A failure cannot be reported from
        // `drop`; the next map would report it.
        unsafe {
            (self.hardware.driver.functions().unmap_video_frame)(
                self.hardware.handle.as_ptr(),
                self.ptr,
            );
        }
    }
}
