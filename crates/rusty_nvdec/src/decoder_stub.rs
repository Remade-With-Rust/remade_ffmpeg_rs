//! [`Decoder`] on a target where NVDEC cannot run.
//!
//! The type and its methods exist so that code using the decoder compiles
//! everywhere; [`Decoder::new`] always fails, so no value of the type can
//! exist and the other methods cannot be reached.
//!
//! What has CUDA types in it is not here: `CudaContext`, `GpuFrame`,
//! `Decoder::with_device`, `Decoder::receive_gpu_frame_with`, `Decoder::cuda`
//! and `Driver::capabilities`. Portable code needs a `cfg` around those.

use core::convert::Infallible;

use crate::{Config, Driver, Error, Frame, FrameRef, VideoFormat};

/// A hardware video decoder. Not available on this target: [`Decoder::new`]
/// returns [`Error::Unsupported`].
#[derive(Debug)]
pub struct Decoder {
    never: Infallible,
}

impl Decoder {
    /// Always fails on this target.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] for a configuration that is wrong anywhere,
    /// otherwise [`Error::Unsupported`].
    pub fn new(config: &Config) -> Result<Self, Error> {
        config.validate()?;
        Err(match Driver::load() {
            Err(e) => e,
            Ok(_) => Error::Unsupported {
                reason: "decoding is built for Linux x86-64 and Windows x86-64 only",
            },
        })
    }

    /// Sends one packet of the stream.
    ///
    /// # Errors
    ///
    /// Never called on this target.
    pub fn send_packet(&mut self, _data: &[u8], _timestamp: Option<i64>) -> Result<(), Error> {
        match self.never {}
    }

    /// Marks the end of the stream.
    ///
    /// # Errors
    ///
    /// Never called on this target.
    pub fn finish(&mut self) -> Result<(), Error> {
        match self.never {}
    }

    /// Takes the next frame, as a copy in host memory.
    ///
    /// # Errors
    ///
    /// Never called on this target.
    pub fn receive_frame(&mut self) -> Result<Option<Frame>, Error> {
        match self.never {}
    }

    /// Takes the next frame and lends it to `f`.
    ///
    /// # Errors
    ///
    /// Never called on this target.
    pub fn receive_frame_with<R>(
        &mut self,
        _f: impl FnOnce(FrameRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        match self.never {}
    }

    /// What the stream's headers say.
    #[must_use]
    pub fn format(&self) -> Option<&VideoFormat> {
        match self.never {}
    }

    /// Finished frames waiting to be received.
    #[must_use]
    pub fn queued_frames(&self) -> usize {
        match self.never {}
    }

    /// How many frames had to be copied within the GPU.
    #[must_use]
    pub fn moved_frames(&self) -> u64 {
        match self.never {}
    }

    /// How many pictures were found and not decoded.
    #[must_use]
    pub fn failed_pictures(&self) -> u64 {
        match self.never {}
    }
}
