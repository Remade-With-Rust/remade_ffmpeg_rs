//! Frames in CUDA device memory: copied on the GPU, or read where they are.

use std::sync::Arc;

use super::{load_driver, Encoder};
use crate::config::{Config, Packet};
use crate::session::{Picture, Session};
use crate::{CudaContext, CudaFrame, Error};

impl Encoder {
    /// Loads the driver and starts an encoder on a CUDA context that exists
    /// already: the caller's own ([`CudaContext::from_raw`]), so that pictures
    /// in its memory can be sent with [`send_cuda`](Encoder::send_cuda) and
    /// [`send_cuda_in_place`](Encoder::send_cuda_in_place), or another
    /// encoder's. `config.device` is not used, and the context keeps its own
    /// wait policy ([`Config::cuda_wait`]). Frames in CPU memory work as with
    /// [`Encoder::new`].
    ///
    /// Frames in CUDA memory have been tested on Windows; on Linux the same
    /// code has been compiled but not yet run.
    ///
    /// # Errors
    ///
    /// As [`Encoder::with_session`], and the loading errors of
    /// [`Encoder::new`].
    pub fn with_cuda(config: &Config, context: &Arc<CudaContext>) -> Result<Self, Error> {
        config.validate()?;
        let driver = load_driver(config)?;
        Self::with_session(Session::open(driver, Arc::clone(context))?, config)
    }

    /// Hands one frame in CUDA device memory to the encoder. It is copied on
    /// the GPU into memory of the encoder's own; nothing passes through the
    /// CPU. When this returns, the copy has been made and the picture may be
    /// changed, unmapped or freed.
    ///
    /// ```no_run
    /// use std::sync::Arc;
    /// use rusty_nvenc::{Config, CudaContext, CudaFrame, CudaPicture, CudaPlanes, Encoder, PixelFormat};
    /// # use core::ffi::c_void;
    /// # fn f(context: *mut c_void, stream: *mut c_void, luma: u64, chroma: u64, pitch: usize)
    /// # -> Result<(), rusty_nvenc::Error> {
    /// // SAFETY: the decoder's context, which outlives the encoder.
    /// let cuda = Arc::new(unsafe { CudaContext::from_raw(context, ()) }?);
    /// let mut encoder = Encoder::with_cuda(&Config::hevc(1920, 1080), &cuda)?;
    /// let planes = CudaPlanes {
    ///     context, luma, chroma, pitch, width: 1920, height: 1080, format: PixelFormat::Nv12,
    /// };
    /// // SAFETY: the planes stay allocated until `send_cuda` has returned and
    /// // `picture` is gone; `stream` is live.
    /// let picture = unsafe { CudaPicture::from_raw(planes, ()) }?;
    /// let frame = unsafe { CudaFrame::new(&picture, 0).after_stream(stream) };
    /// encoder.send_cuda(&frame)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFrame`]: the picture is not the encoder's size, pixel
    ///   format and context. Nothing was sent.
    /// - [`Error::QueueFull`]: as [`send_frame`](Encoder::send_frame).
    /// - [`Error::InvalidCall`]: the encoder was finished, or runs on a
    ///   Direct3D 11 device.
    /// - [`Error::Driver`] or [`Error::Cuda`]: the copy or the encode failed.
    pub fn send_cuda(&mut self, frame: &CudaFrame<'_>) -> Result<(), Error> {
        self.check_cuda(frame)?;
        let index = self.take_slot()?;
        let picture = Picture {
            frame_index: self.frames_sent,
            force_keyframe: frame.force_keyframe,
        };
        let submitted = self.submit(index, |surface| surface.copy_picture(frame), &picture);
        if submitted.is_ok() {
            self.stats.device_bytes += self.frame_bytes();
        }
        let usable = self.slots[index].idle.is_some();
        self.book(
            index,
            submitted,
            usable,
            &picture,
            frame.pts,
            frame.duration,
        )
    }

    /// Hands one frame in CUDA device memory to the encoder, which reads it
    /// where it is: no copy at all.
    ///
    /// Two things must hold until the encoder is done with the memory, and it
    /// holds on to a value for each:
    ///
    /// - **The picture must not change until its packet has been received.**
    ///   `lease` is whatever stands for that right, such as the decoder's
    ///   frame, which gives its surface back when dropped. The encoder drops
    ///   it as soon as the driver has let go of the picture: when its packet
    ///   is received, or when the encoder is dropped. With B-frames a frame coded
    ///   before earlier ones is held longer, by as many packets as there are
    ///   B-frames at most. If this call fails the lease is
    ///   dropped at once: to send the frame again after
    ///   [`Error::QueueFull`], pass a clone of an `Arc` of it. Pass `()` to see
    ///   to it yourself.
    /// - **The memory must stay allocated while it is registered with the
    ///   driver.** The encoder remembers the pictures it has seen, as
    ///   [`set_registration_limit`](Encoder::set_registration_limit) says, and
    ///   keeps a clone of the [`CudaPicture`](crate::CudaPicture), with its
    ///   owner, until then. [`release_inputs`](Encoder::release_inputs) lets go
    ///   of those not being encoded; dropping the encoder, of all.
    ///
    /// With B-frames, lookahead or an output delay several pictures are held
    /// at a time. If a decoder has no surfaces to spare, use
    /// [`send_cuda`](Encoder::send_cuda): the copy is made on the GPU.
    ///
    /// # Errors
    ///
    /// Those of [`send_cuda`](Encoder::send_cuda), and
    ///
    /// - [`Error::InvalidFrame`]: the chroma plane does not start a whole, even
    ///   number of rows below the luma plane, at most 64 below the picture:
    ///   only [`send_cuda`](Encoder::send_cuda) can take such a picture.
    /// - [`Error::InvalidCall`]: an earlier frame in the same memory is still
    ///   being encoded.
    /// - [`Error::Driver`]: the driver cannot read memory of this pitch: it must
    ///   be a multiple of 4 (measured, driver 616.64).
    pub fn send_cuda_in_place(
        &mut self,
        frame: &CudaFrame<'_>,
        lease: impl Send + 'static,
    ) -> Result<(), Error> {
        self.check_cuda(frame)?;
        let rows = frame.picture.rows_in_place().ok_or(Error::InvalidFrame {
            reason: "the chroma plane is not right below the luma plane: use `send_cuda`",
        })?;
        self.session().order_after(frame)?;
        let picture = (frame.pts, frame.duration, frame.force_keyframe);
        self.send_in_place(frame.picture.key(), picture, Box::new(lease), |session| {
            session.register_picture(frame.picture, rows)
        })
    }

    /// Sends one frame as [`send_cuda`](Encoder::send_cuda) does and takes one
    /// packet if one is ready.
    ///
    /// # Errors
    ///
    /// Those of [`send_cuda`](Encoder::send_cuda) and
    /// [`receive_packet`](Encoder::receive_packet).
    pub fn encode_cuda(&mut self, frame: &CudaFrame<'_>) -> Result<Option<Packet>, Error> {
        self.send_cuda(frame)?;
        self.receive_packet()
    }

    /// Sends one frame as [`send_cuda_in_place`](Encoder::send_cuda_in_place)
    /// does and takes one packet if one is ready. With an output delay of 0,
    /// no B-frames and no lookahead it is this frame's, so the picture is free
    /// again when this returns.
    ///
    /// # Errors
    ///
    /// Those of [`send_cuda_in_place`](Encoder::send_cuda_in_place) and
    /// [`receive_packet`](Encoder::receive_packet).
    pub fn encode_cuda_in_place(
        &mut self,
        frame: &CudaFrame<'_>,
        lease: impl Send + 'static,
    ) -> Result<Option<Packet>, Error> {
        self.send_cuda_in_place(frame, lease)?;
        self.receive_packet()
    }

    fn check_cuda(&self, frame: &CudaFrame<'_>) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder was finished; it takes no more frames",
            });
        }
        let Some(cuda) = self.session().cuda() else {
            return Err(Error::InvalidCall {
                reason: "this encoder runs on a Direct3D 11 device: send it textures",
            });
        };
        let picture = frame.picture;
        let invalid = |reason| Err(Error::InvalidFrame { reason });
        if picture.context() != cuda.as_raw() {
            return invalid("the picture belongs to another CUDA context");
        }
        if !frame.stream_fits() {
            return invalid("the frame's stream belongs to another CUDA context");
        }
        if picture.format() != self.pixel_format {
            return invalid("the picture's format is not the encoder's pixel format");
        }
        if (picture.width(), picture.height()) != (self.width, self.height) {
            return invalid("the picture's size is not the encoder's frame size");
        }
        Ok(())
    }
}
