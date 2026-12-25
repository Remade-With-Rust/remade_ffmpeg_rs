//! Pictures in CUDA device memory that is not the encoder's: what a decoder,
//! a CUDA kernel or a capture API leaves on the GPU.

use core::ffi::c_void;
use core::ptr::NonNull;
use std::sync::Arc;

use crate::abi::CUdeviceptr;
use crate::config::PixelFormat;
use crate::input::SourceKey;
use crate::Error;

/// Where a picture lies in CUDA device memory, for [`CudaPicture::from_raw`].
///
/// The two planes have one pitch and may be anywhere: a decoder's chroma plane
/// usually starts below its aligned luma rows, not right below the picture.
#[derive(Clone, Copy, Debug)]
pub struct CudaPlanes {
    /// The `CUcontext` the memory belongs to.
    pub context: *mut c_void,
    /// The `CUdeviceptr` of the first luma row.
    pub luma: u64,
    /// The `CUdeviceptr` of the first row of chroma pairs.
    pub chroma: u64,
    /// Bytes from one row to the next, in both planes.
    pub pitch: usize,
    /// The picture's width in pixels.
    pub width: u32,
    /// The picture's height in pixels.
    pub height: u32,
    /// [`PixelFormat::Nv12`] or [`PixelFormat::P010`].
    pub format: PixelFormat,
}

/// How far below the picture the chroma plane may start for the driver to
/// read the picture in place: the largest block a decoder aligns to.
const MAX_PADDING_ROWS: u64 = 64;

struct Inner {
    context: NonNull<c_void>,
    luma: CUdeviceptr,
    chroma: CUdeviceptr,
    pitch: u32,
    width: u32,
    height: u32,
    format: PixelFormat,
    /// Whatever keeps the memory allocated.
    _owner: Box<dyn Send + Sync>,
}

// SAFETY: `context` is a `CUcontext`, a handle that is not tied to a thread,
// kept only to be compared; everything else is plain data or `Send` itself.
unsafe impl Send for Inner {}
// SAFETY: nothing changes after construction, and the owner is `Sync`.
unsafe impl Sync for Inner {}

/// One NV12 or P010 picture in CUDA device memory of the caller's.
///
/// Cloning it clones a reference, not the picture. The encoder keeps a clone
/// for as long as it, or the driver, needs the memory to exist.
#[derive(Clone)]
pub struct CudaPicture(Arc<Inner>);

impl CudaPicture {
    /// Describes a picture in the caller's device memory. Nothing is copied
    /// and the driver is not called.
    ///
    /// `owner` is anything that keeps the memory allocated for as long as it
    /// lives, such as an `Arc` of the buffer or of the decoder: it is dropped
    /// with the last clone of the picture, the encoder's own included, so the
    /// contract below is kept without further thought. Pass `()` to see to it
    /// yourself.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFrame`]: a null pointer, a size that is zero or odd, a
    /// pitch smaller than a row, or a format other than NV12 and P010.
    ///
    /// # Safety
    ///
    /// For as long as this picture or any clone of it exists (the encoder
    /// holds one until [`Encoder::send_cuda`](crate::Encoder::send_cuda)
    /// returns; one sent with
    /// [`Encoder::send_cuda_in_place`](crate::Encoder::send_cuda_in_place) for
    /// as long as it stays registered, see
    /// [`Encoder::release_inputs`](crate::Encoder::release_inputs); a
    /// [`WatchedEncoder`](crate::WatchedEncoder) whose driver call never
    /// returned, for good, so give those pictures an `owner`):
    ///
    /// - `context` is a live `CUcontext` and both planes are memory of it;
    /// - `height` rows from `luma` and `height / 2` rows from `chroma`, `pitch`
    ///   bytes apart, stay allocated;
    /// - if `chroma` is a whole number N of rows below `luma`, with N at least
    ///   `height` and at most 64 more, then `N + N / 2` rows from `luma` are
    ///   one allocation (true of every decoder surface and of every NV12 or
    ///   P010 buffer allocated as one piece).
    pub unsafe fn from_raw(
        planes: CudaPlanes,
        owner: impl Send + Sync + 'static,
    ) -> Result<Self, Error> {
        let invalid = |reason| Err(Error::InvalidFrame { reason });
        let Some(context) = NonNull::new(planes.context) else {
            return invalid("the picture's CUDA context is null");
        };
        if !matches!(planes.format, PixelFormat::Nv12 | PixelFormat::P010) {
            return invalid("pictures in CUDA memory are NV12 or P010");
        }
        let (width, height) = (planes.width, planes.height);
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return invalid("width and height must be even and non-zero");
        }
        if planes.luma == 0 || planes.chroma == 0 {
            return invalid("a plane of the picture is null");
        }
        let row = width as usize * planes.format.bytes_per_sample();
        let Some(pitch) = u32::try_from(planes.pitch)
            .ok()
            .filter(|_| planes.pitch >= row)
        else {
            return invalid("the pitch is smaller than a row, or too large");
        };
        let end = |start: u64, rows: u32| start.checked_add(u64::from(pitch) * u64::from(rows));
        if end(planes.luma, height).is_none() || end(planes.chroma, height / 2).is_none() {
            return invalid("a plane reaches past the end of memory");
        }
        Ok(Self(Arc::new(Inner {
            context,
            luma: planes.luma,
            chroma: planes.chroma,
            pitch,
            width,
            height,
            format: planes.format,
            _owner: Box::new(owner),
        })))
    }

    /// The picture's width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.0.width
    }

    /// The picture's height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.0.height
    }

    /// The layout of its samples.
    #[must_use]
    pub fn format(&self) -> PixelFormat {
        self.0.format
    }

    pub(crate) fn context(&self) -> *mut c_void {
        self.0.context.as_ptr()
    }

    pub(crate) fn luma(&self) -> CUdeviceptr {
        self.0.luma
    }

    pub(crate) fn chroma(&self) -> CUdeviceptr {
        self.0.chroma
    }

    pub(crate) fn pitch(&self) -> u32 {
        self.0.pitch
    }

    /// What the encoder tells registered pictures apart by.
    pub(crate) fn key(&self) -> SourceKey {
        // The height the driver is told depends on where chroma starts.
        let layout = u64::from(self.0.pitch) << 32 | u64::from(self.rows_in_place().unwrap_or(0));
        SourceKey(self.0.luma, layout)
    }

    /// The luma rows of the surface the picture is in, if it is laid out as
    /// the driver reads it in place: one pitch, chroma right below those rows.
    pub(crate) fn rows_in_place(&self) -> Option<u32> {
        rows_in_place(self.0.luma, self.0.chroma, self.0.pitch, self.0.height)
    }
}

fn rows_in_place(luma: u64, chroma: u64, pitch: u32, height: u32) -> Option<u32> {
    let (distance, pitch, height) = (
        chroma.checked_sub(luma)?,
        u64::from(pitch),
        u64::from(height),
    );
    let rows = distance / pitch;
    (distance % pitch == 0 && rows % 2 == 0 && (height..=height + MAX_PADDING_ROWS).contains(&rows))
        .then(|| u32::try_from(rows).ok())
        .flatten()
}

impl core::fmt::Debug for CudaPicture {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CudaPicture")
            .field("width", &self.0.width)
            .field("height", &self.0.height)
            .field("pitch", &self.0.pitch)
            .field("format", &self.0.format)
            .finish_non_exhaustive()
    }
}

/// One frame in CUDA device memory, for `Encoder::send_cuda` and
/// `Encoder::send_cuda_in_place`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct CudaFrame<'a> {
    /// The picture.
    pub picture: &'a CudaPicture,
    /// The caller's timestamp, handed back with the packet.
    pub pts: u64,
    /// The caller's duration, handed back with the packet.
    pub duration: u64,
    /// Encode this frame as a keyframe, with its parameter sets.
    pub force_keyframe: bool,
    /// The producer's stream, private because it must be a live one, and the
    /// context it is of: `picture` may be replaced afterwards.
    after: Option<(*mut c_void, *mut c_void)>,
}

impl<'a> CudaFrame<'a> {
    /// A frame with a timestamp, no duration, and no forced keyframe, whose
    /// picture is complete: the GPU work that made it has finished. If it may
    /// still be running, say on which stream with
    /// [`after_stream`](Self::after_stream).
    #[must_use]
    pub fn new(picture: &'a CudaPicture, pts: u64) -> Self {
        Self {
            picture,
            pts,
            duration: 0,
            force_keyframe: false,
            after: None,
        }
    }

    /// Has the GPU read the picture only after the work queued on `stream` so
    /// far, which makes it. The calling thread waits no longer than it must.
    /// Null is CUDA's default stream.
    ///
    /// Without this, a picture that is still being made is encoded as it is at
    /// that moment.
    ///
    /// # Safety
    ///
    /// `stream` must be null or a live `CUstream` of the picture's context, and
    /// stay so until this frame, and every copy of it, is sent for the last
    /// time.
    ///
    /// If [`picture`](Self::picture) is replaced afterwards by one of another
    /// context, sending the frame is an error.
    #[must_use]
    pub unsafe fn after_stream(mut self, stream: *mut c_void) -> Self {
        self.after = Some((stream, self.picture.context()));
        self
    }

    /// The producer's stream.
    pub(crate) fn after(&self) -> Option<*mut c_void> {
        self.after.map(|(stream, _)| stream)
    }

    /// Whether the producer's stream, if any, is of the picture's context.
    pub(crate) fn stream_fits(&self) -> bool {
        self.after
            .is_none_or(|(_, context)| context == self.picture.context())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planes() -> CudaPlanes {
        CudaPlanes {
            context: core::ptr::without_provenance_mut(8),
            luma: 0x1000,
            chroma: 0x1000 + 2048 * 1088,
            pitch: 2048,
            width: 1920,
            height: 1080,
            format: PixelFormat::Nv12,
        }
    }

    fn make(p: CudaPlanes) -> Result<CudaPicture, Error> {
        // SAFETY: these pictures are only described and dropped; no address in
        // them is ever used.
        unsafe { CudaPicture::from_raw(p, ()) }
    }

    #[test]
    fn a_picture_that_cannot_be_is_refused() {
        let good = planes();
        assert!(make(good).is_ok());
        let null = core::ptr::null_mut();
        for (what, bad) in [
            (
                "context",
                CudaPlanes {
                    context: null,
                    ..good
                },
            ),
            ("luma", CudaPlanes { luma: 0, ..good }),
            ("chroma", CudaPlanes { chroma: 0, ..good }),
            ("no width", CudaPlanes { width: 0, ..good }),
            (
                "odd width",
                CudaPlanes {
                    width: 1919,
                    ..good
                },
            ),
            (
                "odd height",
                CudaPlanes {
                    height: 1079,
                    ..good
                },
            ),
            (
                "pitch",
                CudaPlanes {
                    pitch: 1919,
                    ..good
                },
            ),
            (
                "huge pitch",
                CudaPlanes {
                    pitch: 1 << 32,
                    ..good
                },
            ),
            (
                "P010 pitch",
                CudaPlanes {
                    format: PixelFormat::P010,
                    ..good
                },
            ),
            (
                "BGRA",
                CudaPlanes {
                    format: PixelFormat::Bgra8,
                    pitch: 8192,
                    ..good
                },
            ),
            (
                "end",
                CudaPlanes {
                    chroma: u64::MAX - 5,
                    ..good
                },
            ),
        ] {
            assert!(
                matches!(make(bad), Err(Error::InvalidFrame { .. })),
                "{what}"
            );
        }
    }

    #[test]
    fn only_chroma_below_the_luma_rows_can_be_read_in_place() {
        let rows = |chroma| rows_in_place(0x1000, chroma, 2048, 1080);
        let at = |n: u64| 0x1000 + 2048 * n;
        assert_eq!(rows(at(1080)), Some(1080));
        assert_eq!(rows(at(1088)), Some(1088));
        assert_eq!(rows(at(1144)), Some(1144));
        assert_eq!(rows(at(1146)), None, "too far to be padding");
        assert_eq!(rows(at(1078)), None, "inside the picture");
        assert_eq!(rows(at(1081)), None, "an odd number of rows");
        assert_eq!(rows(at(1088) + 16), None, "between two rows");
        assert_eq!(rows(0x800), None, "above");
        // The same memory with another layout is another registration.
        let a = make(planes()).expect("picture");
        let b = make(CudaPlanes {
            chroma: at(1080),
            ..planes()
        })
        .expect("picture");
        assert_ne!(a.key(), b.key());
    }

    #[test]
    fn a_stream_is_tied_to_the_context_it_was_given_for() {
        let here = make(planes()).expect("picture");
        let too = make(planes()).expect("picture");
        let elsewhere = make(CudaPlanes {
            context: core::ptr::without_provenance_mut(16),
            ..planes()
        })
        .expect("picture");
        let mut frame = CudaFrame::new(&here, 0);
        frame.picture = &elsewhere;
        assert!(frame.stream_fits(), "no stream, nothing to check");
        frame.picture = &here;
        // SAFETY: null is allowed, and the frame is never sent.
        let mut frame = unsafe { frame.after_stream(core::ptr::null_mut()) };
        assert!(frame.stream_fits());
        frame.picture = &too;
        assert!(frame.stream_fits());
        frame.picture = &elsewhere;
        assert!(!frame.stream_fits());
    }

    #[test]
    fn the_owner_lives_as_long_as_the_last_clone() {
        let owner = Arc::new(());
        // SAFETY: as in `make`.
        let a = unsafe { CudaPicture::from_raw(planes(), Arc::clone(&owner)) }.expect("picture");
        let b = a.clone();
        drop(a);
        assert_eq!(Arc::strong_count(&owner), 2);
        drop(b);
        assert_eq!(Arc::strong_count(&owner), 1);
    }
}
