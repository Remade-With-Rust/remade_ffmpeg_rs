//! [`Encoder`] on a target where NVENC cannot run.
//!
//! The type and its methods exist so that code using the encoder compiles
//! everywhere; [`Encoder::new`] always fails with [`Error::Unsupported`], so
//! no value of the type can exist and the other methods cannot be reached.
//!
//! Left out are only the methods whose parameters or results are types that
//! exist nowhere else than on the driver's platforms (sessions, CUDA contexts
//! and pictures, page-locked memory, textures). `tests/stub.rs` keeps the rest
//! the same as the real encoder's.

use core::convert::Infallible;

use crate::config::{Config, Frame, Packet, PixelFormat, RateControl, Sample};
use crate::{Driver, Error};

/// A hardware H.264 or HEVC encoder. Not available on this target:
/// [`Encoder::new`] returns [`Error::Unsupported`].
#[derive(Debug)]
pub struct Encoder {
    never: Infallible,
}

impl Encoder {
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
                reason: "encoding is built for Linux x86-64 and Windows x86-64 only",
            },
        })
    }

    /// Frame width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        match self.never {}
    }

    /// Frame height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        match self.never {}
    }

    /// The distance between keyframes the encoder runs with.
    #[must_use]
    pub fn gop_length(&self) -> u32 {
        match self.never {}
    }

    /// The number of consecutive B-frames the encoder runs with.
    #[must_use]
    pub fn b_frames(&self) -> u32 {
        match self.never {}
    }

    /// The number of frames the encoder looks ahead.
    #[must_use]
    pub fn lookahead(&self) -> u32 {
        match self.never {}
    }

    /// Bytes between rows of the GPU surfaces frames are uploaded to.
    #[must_use]
    pub fn input_pitch(&self) -> u32 {
        match self.never {}
    }

    /// How many frames can be sent before packets must be received.
    #[must_use]
    pub fn free_slots(&self) -> usize {
        match self.never {}
    }

    /// The layout of the frames the encoder takes.
    #[must_use]
    pub fn pixel_format(&self) -> PixelFormat {
        match self.never {}
    }

    /// The number of pictures kept back while the GPU works on them.
    #[must_use]
    pub fn output_delay(&self) -> usize {
        match self.never {}
    }

    /// The stream's parameter sets.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn parameter_sets(&self) -> Result<Vec<u8>, Error> {
        match self.never {}
    }

    /// Hands one frame to the encoder.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn send_frame<S: Sample>(&mut self, _frame: &Frame<'_, S>) -> Result<(), Error> {
        match self.never {}
    }

    /// Hands one planar 4:2:0 or BGRA frame to the encoder.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn send_host_frame(&mut self, _frame: &crate::HostFrame<'_>) -> Result<(), Error> {
        match self.never {}
    }

    /// Sends one planar 4:2:0 or BGRA frame and takes one packet if one is
    /// ready.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn encode_host_frame(
        &mut self,
        _frame: &crate::HostFrame<'_>,
    ) -> Result<Option<Packet>, Error> {
        match self.never {}
    }

    /// Takes the next encoded picture.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn receive_packet(&mut self) -> Result<Option<Packet>, Error> {
        match self.never {}
    }

    /// Takes the next encoded picture, lent to `f` without a copy.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn receive_packet_with<R>(
        &mut self,
        _f: impl FnOnce(crate::PacketRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        match self.never {}
    }

    /// Takes the oldest picture started, waiting for it. `None` if there is
    /// none, and with B-frames while only one frame has been sent.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn receive_packet_now(&mut self) -> Result<Option<Packet>, Error> {
        match self.never {}
    }

    /// Takes the oldest picture started, waiting for it, lent to `f` without a copy.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn receive_packet_now_with<R>(
        &mut self,
        _f: impl FnOnce(crate::PacketRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        match self.never {}
    }

    /// Takes the oldest picture started, waiting for at most `limit`. `None`
    /// if it is not done by then, if there is none, and with B-frames while
    /// only one frame has been sent.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn receive_packet_within(
        &mut self,
        _limit: core::time::Duration,
    ) -> Result<Option<Packet>, Error> {
        match self.never {}
    }

    /// Takes the oldest picture started, waiting for at most `limit`, lent to
    /// `f` without a copy.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn receive_packet_within_with<R>(
        &mut self,
        _limit: core::time::Duration,
        _f: impl FnOnce(crate::PacketRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        match self.never {}
    }

    /// Hands a packet's buffer back for reuse.
    pub fn recycle_packet(&mut self, _packet: Packet) {
        match self.never {}
    }

    /// Sends one frame and takes one packet if one is ready.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn encode<S: Sample>(&mut self, _frame: &Frame<'_, S>) -> Result<Option<Packet>, Error> {
        match self.never {}
    }

    /// Changes the rate control in place.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn reconfigure(&mut self, _rate_control: RateControl) -> Result<(), Error> {
        match self.never {}
    }

    /// Gives up a lost frame, and those made from it, as references.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn invalidate_from(&mut self, _frame_index: u32) -> Result<(), Error> {
        match self.never {}
    }

    /// Changes the picture size.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn resize(&mut self, _width: u32, _height: u32) -> Result<Vec<Packet>, Error> {
        match self.never {}
    }

    /// Ends the stream.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn finish(&mut self) -> Result<(), Error> {
        match self.never {}
    }

    /// Frames sent so far.
    #[must_use]
    pub fn frames_sent(&self) -> u32 {
        match self.never {}
    }

    /// Sets how many textures or CUDA pictures stay registered between frames.
    ///
    /// # Errors
    ///
    /// None on this target: the method cannot be reached.
    pub fn set_registration_limit(&mut self, _limit: usize) -> Result<(), Error> {
        match self.never {}
    }

    /// Lets go of every registered input that is not being encoded.
    pub fn release_inputs(&mut self) {
        match self.never {}
    }

    /// How the frames sent so far reached the GPU.
    #[must_use]
    pub fn input_stats(&self) -> crate::InputStats {
        match self.never {}
    }

    /// Packets received so far.
    #[must_use]
    pub fn packets_received(&self) -> u32 {
        match self.never {}
    }
}
