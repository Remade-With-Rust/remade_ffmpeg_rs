//! The encoder: frames in, packets out.
//!
//! [`Encoder`] owns a [`Session`] and a small pool of input surfaces and
//! output buffers made from it. The pool's objects borrow the session, and
//! the session lives in the same struct, so the borrow is one the compiler
//! cannot express. This module holds the one `unsafe` step that states it
//! (see [`Encoder::with_session`]) and the `Send` implementation that
//! follows from owning the whole session. Everything else here is safe code
//! over the guard types of `session`.
//!
//! # Copies
//!
//! A frame is copied once: from the caller's two planes into GPU memory,
//! two driver calls, no staging buffer on the host. A packet is copied
//! once: out of the driver's locked buffer into the `Vec` the caller
//! receives.

use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::abi;
use crate::caps::{BufferFormat, Profile};
use crate::config::{Config, Frame, Packet, PictureType, PixelFormat, RateControl, Sample};
use crate::probe::{time, Stage};
use crate::session::{BitstreamBuffer, InputSurface, Picture, Session};
use crate::timestamps::DecodeTimestamps;
use crate::{CudaContext, Driver, Error, PinnedBuffer};

/// Input surfaces kept beyond what the driver can hold at once, so that a
/// caller who collects packets a little late does not stall.
const SPARE_SLOTS: usize = 3;

/// One input surface and the output buffer its frames are encoded into.
struct Slot<'s> {
    /// The surface, while it is free for the next frame. While a frame is
    /// being encoded the surface lives inside `output`, mapped, until the
    /// picture has been read. `None` with nothing in `output` means a driver
    /// failure lost the surface; the slot is then never used again.
    idle: Option<InputSurface<'s>>,
    output: BitstreamBuffer<'s>,
}

/// A hardware H.264, HEVC or AV1 encoder.
///
/// ```no_run
/// use rusty_nvenc::{Config, Encoder, Frame};
///
/// # fn main() -> Result<(), rusty_nvenc::Error> {
/// let (width, height) = (1280, 720);
/// let mut encoder = Encoder::new(&Config::h264(width, height))?;
/// let nv12 = vec![128u8; (width * height * 3 / 2) as usize];
/// let mut stream = Vec::new();
/// for i in 0..60 {
///     let frame = Frame::from_nv12(&nv12, width, height, i)?;
///     if let Some(packet) = encoder.encode(&frame)? {
///         stream.extend_from_slice(&packet.data);
///     }
/// }
/// encoder.finish()?;
/// while let Some(packet) = encoder.receive_packet()? {
///     stream.extend_from_slice(&packet.data);
/// }
/// # Ok(())
/// # }
/// ```
///
/// The shape is the one `rff-codec`'s encoder trait has:
/// [`send_frame`](Encoder::send_frame),
/// [`receive_packet`](Encoder::receive_packet) and
/// [`finish`](Encoder::finish) (its `flush`). [`encode`](Encoder::encode) is
/// the two halves in one call.
///
/// # Threads
///
/// `Encoder` is `Send`: it may be built on one thread and used on another.
/// It is not `Sync`, and its methods take `&mut self`: one call at a time.
/// Dropping it releases the pool, then closes the session.
pub struct Encoder {
    /// Slots whose output the driver has announced, oldest first.
    ready: VecDeque<usize>,
    /// Slots submitted and still held by the driver, oldest first, each with
    /// the number of the frame it was submitted with (counted from 0 and
    /// never wrapping, unlike `frames_sent`).
    pending: VecDeque<(usize, u64)>,
    /// Frames submitted so far.
    submitted: u64,
    /// Frames the driver's lookahead holds back before it encodes any.
    lookahead: u64,
    /// Slots free for the next frame.
    free: Vec<usize>,
    /// Announced pictures kept back before one is handed out
    /// (`Config::output_delay`).
    output_delay: usize,
    /// What the caller said about each frame the driver still holds: (frame
    /// index, timestamp, duration). The driver is given the frame index as
    /// its timestamp and hands it back with the encoded picture, which is
    /// how a packet finds its frame again after B-frame reordering.
    in_flight: Vec<(u32, u64, u64)>,
    /// The decode timestamps of the packets still to come out.
    timestamps: DecodeTimestamps,
    /// Packet buffers handed back with [`Encoder::recycle_packet`], reused
    /// (cleared) for the next packets instead of allocating.
    spare: Vec<Vec<u8>>,
    /// The pool. The `'static` is not real: every slot borrows `*session`.
    /// Declared before `session` and emptied first in `drop`.
    slots: Vec<Slot<'static>>,
    /// How many slots there may be. The last [`SPARE_SLOTS`] are only made
    /// when a caller turns out to need them.
    max_slots: usize,
    /// Registered textures that are not being encoded, least recently used
    /// first (Direct3D 11 only).
    textures: Vec<InputSurface<'static>>,
    /// Textures of the encoder's own, for frames in CPU memory on a Direct3D
    /// 11 device, and the buffer a frame is gathered in for its upload.
    #[cfg(target_os = "windows")]
    own: (Vec<crate::D3d11Texture>, Vec<u8>),
    /// The session, on the heap at a fixed address, owned by this struct
    /// (`Box::into_raw` in `with_session`, `Box::from_raw` in `drop`).
    session: NonNull<Session>,
    width: u32,
    height: u32,
    gop_length: u32,
    b_frames: u32,
    input_pitch: u32,
    pixel_format: PixelFormat,
    max_qp: u8,
    frames_sent: u32,
    packets_out: u32,
    finished: bool,
}

// SAFETY: an `Encoder` is a `Session` (which is `Send`) plus objects that
// borrow that session. Those objects are not `Send` on their own because a
// `&Session` must not be used from two threads at once; here every one of
// them lives inside this struct next to the session itself, none is ever
// handed out, and all methods take `&mut self`. Moving the `Encoder`
// therefore moves the session together with everything that can call into
// it, which is exactly what `Session: Send` allows.
unsafe impl Send for Encoder {}

impl Encoder {
    /// Loads the driver, creates a CUDA context on GPU `config.device`,
    /// opens a session and starts the encoder.
    ///
    /// On Windows, a program that captures the screen on a laptop with two
    /// GPUs should use [`Encoder::with_d3d11`] instead: a CUDA context moves
    /// the whole process to the NVIDIA GPU, after which a screen wired to the
    /// other GPU can no longer be captured. See there.
    ///
    /// # Errors
    ///
    /// Any [`Error`]: no driver or GPU ([`Error::NoDriver`],
    /// [`Error::NoCuda`], [`Error::Unsupported`]), a configuration that is
    /// invalid ([`Error::InvalidConfig`]) or that this GPU cannot encode
    /// ([`Error::UnsupportedConfig`]), or a driver refusal
    /// ([`Error::Driver`], [`Error::Cuda`]).
    pub fn new(config: &Config) -> Result<Self, Error> {
        config.validate()?;
        let driver = Arc::new(Driver::load()?);
        let cuda = Arc::new(CudaContext::create(config.device)?);
        Self::with_session(Session::open(driver, cuda)?, config)
    }

    /// Loads the driver, opens a session on the caller's Direct3D 11 device
    /// and starts the encoder, for frames that are textures of that device
    /// ([`send_texture`](Encoder::send_texture)): nothing passes through the
    /// CPU. Frames in CPU memory work too ([`send_frame`](Encoder::send_frame),
    /// [`encode`](Encoder::encode)): they are written into textures of the
    /// encoder's own. CUDA is not used, and `config.device` is not either.
    ///
    /// **On a laptop with two GPUs, use this rather than [`Encoder::new`] in a
    /// program that captures the screen.** Creating a CUDA context, as
    /// `Encoder::new` does, moves the whole process to the NVIDIA GPU for the
    /// rest of its life: measured on an RTX 4060 laptop, the Intel GPU then
    /// listed no outputs at all, so its screen could no longer be captured
    /// (Desktop Duplication), even with a device made on the Intel adapter.
    /// This constructor left the process where it was. Make the device on the
    /// NVIDIA adapter with [`D3d11Device::create`](crate::D3d11Device::create),
    /// which picks it by vendor and never uses the default adapter.
    ///
    /// # Errors
    ///
    /// As [`Encoder::new`], and [`Error::NotNvidia`] if the device is on
    /// another vendor's GPU (a laptop's default device usually is): use
    /// [`Encoder::new`] and frames in CPU memory for that screen.
    #[cfg(target_os = "windows")]
    pub fn with_d3d11(config: &Config, device: &crate::D3d11Device) -> Result<Self, Error> {
        config.validate()?;
        // Before loading the driver: the answer is the same without one.
        device.require_nvidia()?;
        let driver = Arc::new(Driver::load()?);
        Self::with_session(Session::open_d3d11(driver, device)?, config)
    }

    /// Starts the encoder on a session the caller opened, for example to
    /// share one driver and one CUDA context between several encoders.
    /// `config.device` is not used.
    ///
    /// # Errors
    ///
    /// As [`Encoder::new`], minus the loading errors.
    pub fn with_session(mut session: Session, config: &Config) -> Result<Self, Error> {
        config.validate()?;
        // AV1 is RTX 40 series and later: an older GPU does not list it, and
        // asking for its capabilities would only end in a driver error.
        check_codec_listed(&session.codecs()?, config.codec)?;
        let caps = session.capabilities(config.codec)?;
        if !caps.supports_size(config.width, config.height) {
            return Err(Error::UnsupportedConfig {
                reason: "the frame size is outside what this GPU encodes for the codec",
            });
        }
        if config
            .b_frames
            .is_some_and(|b| b > caps.max_b_frames_flat_gop())
        {
            return Err(Error::UnsupportedConfig {
                reason: "more B-frames than this GPU supports for the codec",
            });
        }
        let profile = config.effective_profile();
        if profile != Profile::Auto && !caps.profiles.contains(&profile) {
            return Err(Error::UnsupportedConfig {
                reason: "this GPU does not offer the profile for the codec",
            });
        }
        if config.pixel_format == PixelFormat::Bgra8 && session.cuda().is_some() {
            return Err(Error::UnsupportedConfig {
                reason: "BGRA frames are taken as Direct3D 11 textures only",
            });
        }
        if config.stream_bit_depth() == 10 {
            let format = BufferFormat(abi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT);
            let format_ok =
                config.pixel_format != PixelFormat::P010 || caps.input_formats.contains(&format);
            if !caps.supports_10bit() || !format_ok {
                return Err(Error::UnsupportedConfig {
                    reason: "this GPU does not encode 10-bit for the codec",
                });
            }
        }
        session.initialize(config)?;
        let init = session.initialized()?;
        let output_delay = config.effective_output_delay() as usize;
        // One picture at a time (the low-latency shape): the upload can go
        // on the encoder's stream without queueing behind other pictures.
        if output_delay == 0 && init.b_frames == 0 && init.lookahead == 0 {
            session.use_upload_stream();
        } else if init.b_frames > 0 || init.lookahead > 0 {
            // With pictures held back for reordering, a plain copy from
            // ordinary memory waits behind their queued encoding; the
            // private stream does not. Without them the plain copy is
            // faster (it returns once the driver has staged the frame),
            // measured both ways at 1080p.
            session.use_copy_stream();
        }

        // The driver can hold one frame per B-frame and per lookahead frame
        // before it must emit; plus the frame being submitted, plus spares.
        // The output delay keeps that many announced pictures on top.
        let slot_count =
            init.b_frames as usize + init.lookahead as usize + 1 + output_delay + SPARE_SLOTS;

        let session = NonNull::from(Box::leak(Box::new(session)));
        let mut encoder = Self {
            ready: VecDeque::with_capacity(slot_count),
            pending: VecDeque::with_capacity(slot_count),
            free: Vec::with_capacity(slot_count),
            output_delay,
            submitted: 0,
            lookahead: u64::from(init.lookahead),
            in_flight: Vec::with_capacity(slot_count),
            // AV1 packets stay in input order (a future frame travels hidden
            // in an earlier temporal unit), so their decode timestamps are
            // their presentation timestamps, as FFmpeg's `av1_nvenc` gives.
            timestamps: DecodeTimestamps::new(if config.codec == crate::Codec::Av1 {
                0
            } else {
                init.b_frames
            }),
            spare: Vec::new(),
            slots: Vec::with_capacity(slot_count),
            max_slots: slot_count,
            textures: Vec::new(),
            #[cfg(target_os = "windows")]
            own: (Vec::new(), Vec::new()),
            session,
            width: init.width,
            height: init.height,
            gop_length: init.gop_length,
            b_frames: init.b_frames,
            input_pitch: 0,
            pixel_format: init.pixel_format,
            max_qp: config.max_qp(),
            frames_sent: 0,
            packets_out: 0,
            finished: false,
        };
        // From here on, `encoder` owns the session: if a slot fails to
        // build, dropping `encoder` releases the slots made so far and then
        // the session.
        for _ in 0..slot_count - SPARE_SLOTS {
            let index = encoder.make_slot()?;
            encoder.free.push(index);
        }
        Ok(encoder)
    }

    /// The session, for objects that are stored in this struct.
    fn pool_session(&self) -> &'static Session {
        // SAFETY: the pointer is to a `Session` in its own heap allocation,
        // which nothing moves or frees before `Encoder::drop` does, and `drop`
        // first drops every slot and texture (and so every borrow made from
        // this reference). The `'static` lifetime never leaves this struct:
        // those fields are private, and no method returns anything that
        // borrows from them for longer than `&self`. Only shared references to
        // the session are made after `with_session` leaked it.
        unsafe { self.session.as_ref() }
    }

    /// Makes one more slot and returns its index, not yet on the free list.
    fn make_slot(&mut self) -> Result<usize, Error> {
        let session = self.pool_session();
        // On a Direct3D 11 device the pictures are the caller's textures.
        let idle = if session.cuda().is_some() {
            let surface = session.create_input_surface()?;
            self.input_pitch = surface.pitch();
            Some(surface)
        } else {
            None
        };
        let output = session.create_bitstream_buffer()?;
        self.slots.push(Slot { idle, output });
        Ok(self.slots.len() - 1)
    }

    /// A slot for the next frame: a free one, or a new one while there may be
    /// more.
    fn take_slot(&mut self) -> Result<usize, Error> {
        match self.free.pop() {
            Some(index) => Ok(index),
            None if self.slots.len() < self.max_slots => self.make_slot(),
            None => Err(Error::QueueFull),
        }
    }

    /// Frame width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// The distance between keyframes the encoder runs with: the
    /// configuration's, or the preset's where the configuration left it open.
    #[must_use]
    pub fn gop_length(&self) -> u32 {
        self.gop_length
    }

    /// The number of consecutive B-frames the encoder runs with.
    #[must_use]
    pub fn b_frames(&self) -> u32 {
        self.b_frames
    }

    /// Bytes between rows of the GPU surfaces frames are uploaded to. The
    /// driver chooses it; it is at least one row of samples (the width, or
    /// twice the width for 10-bit input).
    #[must_use]
    pub fn input_pitch(&self) -> u32 {
        self.input_pitch
    }

    /// Allocates page-locked ("pinned") host memory for one frame of this
    /// encoder: `width * height * 3 / 2` samples, zeroed, tightly packed
    /// (the luma rows then the chroma rows, `width` samples apart), which is
    /// the layout [`Frame::from_nv12`] and [`Frame::from_p010`] take.
    ///
    /// Frames in pinned memory go to the GPU by DMA, without the staging copy
    /// the driver makes from ordinary memory. It is a latency feature: with
    /// an output delay of 0 (the low-latency tunings) the copy overlaps the
    /// submit and each packet comes back sooner. With frames kept in flight
    /// it does not raise throughput: a copy from ordinary memory returns once
    /// the driver has staged it, a copy from pinned memory once it has
    /// arrived. Write (or capture) each frame into one of a few such buffers
    /// and reuse them; page-locked memory is a limited system resource, so do
    /// not allocate one per frame.
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, Encoder, Frame};
    /// # fn main() -> Result<(), rusty_nvenc::Error> {
    /// let mut encoder = Encoder::new(&Config::hevc(1920, 1080))?;
    /// let mut buffer = encoder.alloc_pinned_frame::<u8>()?;
    /// for i in 0..60 {
    ///     buffer.fill(128); // the frame's NV12 samples go here
    ///     let frame = Frame::from_nv12(&buffer, 1920, 1080, i)?;
    ///     if let Some(packet) = encoder.encode(&frame)? {
    ///         encoder.recycle_packet(packet);
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFrame`]: `S` is not the encoder's sample type
    ///   (`u8` for NV12, `u16` for P010).
    /// - [`Error::Cuda`]: the allocation failed.
    pub fn alloc_pinned_frame<S: Sample>(&self) -> Result<PinnedBuffer<S>, Error> {
        if S::FORMAT != self.pixel_format {
            return Err(Error::InvalidFrame {
                reason: "the buffer's sample type is not the encoder's pixel format",
            });
        }
        let samples = self.width as usize * self.height as usize * 3 / 2;
        self.session()
            .cuda()
            .ok_or(Error::InvalidCall {
                reason: "this encoder runs on a Direct3D 11 device: send it textures",
            })?
            .alloc_pinned(samples)
    }

    /// How many frames [`send_frame`](Encoder::send_frame) can take before
    /// [`receive_packet`](Encoder::receive_packet) must make room.
    #[must_use]
    pub fn free_slots(&self) -> usize {
        self.free.len() + (self.max_slots - self.slots.len())
    }

    /// The layout of the frames the encoder takes.
    #[must_use]
    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    /// The number of pictures kept back while the GPU works on them: the
    /// configuration's [`Config::output_delay`], or its tuning's default.
    #[must_use]
    pub fn output_delay(&self) -> usize {
        self.output_delay
    }

    /// Changes the rate control of the running encoder without a new
    /// session (`nvEncReconfigureEncoder`): a new bitrate, maximum bitrate,
    /// VBV buffer size or constant QP takes effect from the next frame sent, with no
    /// keyframe forced and nothing else changed. Typical use is live
    /// adaptation in a streaming host.
    ///
    /// Frames already sent are encoded under the old settings.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidConfig`]: the new rate control fails the checks of
    ///   [`Config::validate`](crate::Config::validate).
    /// - [`Error::InvalidCall`]: after [`finish`](Encoder::finish).
    /// - [`Error::Driver`]: the driver refused it (for example a switch the
    ///   driver cannot make without a reset); the encoder keeps its old
    ///   settings and stays usable.
    pub fn reconfigure(&mut self, rate_control: RateControl) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder has been finished",
            });
        }
        rate_control.validate()?;
        if let RateControl::ConstQp {
            intra,
            inter_p,
            inter_b,
        } = rate_control
        {
            if intra.max(inter_p).max(inter_b) > self.max_qp {
                return Err(Error::InvalidConfig {
                    reason: "a QP is above the codec's largest",
                });
            }
        }
        self.session().reconfigure_rate_control(&rate_control)
    }

    /// Changes the picture size without a new session: for a screen that
    /// changes resolution, or a stream that must get smaller when the network
    /// does. The next frame is an IDR with new parameter sets.
    ///
    /// The frames still inside the encoder are encoded at the old size first:
    /// their packets are returned, in order. Then frames of the new size (and
    /// textures of it) are taken. Up to [`Config::max_size`](crate::Config::max_size).
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidConfig`]: zero, odd, or above the maximum size.
    /// - [`Error::InvalidCall`]: after [`finish`](Encoder::finish).
    /// - [`Error::Driver`]: the driver refused it. Frames sent before were
    ///   returned already; the encoder then still has its old size.
    pub fn resize(&mut self, width: u32, height: u32) -> Result<Vec<Packet>, Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder has been finished",
            });
        }
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(Error::InvalidConfig {
                reason: "width and height must be even and non-zero",
            });
        }
        // Everything the driver holds comes out first.
        let mut packets = Vec::new();
        if !self.pending.is_empty() || !self.ready.is_empty() {
            self.session().end_of_stream()?;
            self.ready
                .extend(self.pending.drain(..).map(|(slot, _)| slot));
            self.finished = true;
            let drained = (|| {
                while let Some(p) = self.receive_packet()? {
                    packets.push(p);
                }
                Ok::<_, Error>(())
            })();
            self.finished = false;
            drained?;
        }
        self.session().reconfigure_size(width, height)?;
        (self.width, self.height) = (width, height);
        // Surfaces of the old size go; new ones are made as frames come.
        #[cfg(target_os = "windows")]
        self.textures.clear();
        self.free.clear();
        self.slots.clear();
        for _ in 0..self.max_slots - SPARE_SLOTS {
            let index = self.make_slot()?;
            self.free.push(index);
        }
        Ok(packets)
    }

    fn session(&self) -> &Session {
        // SAFETY: the pointer is valid and the session unmoved from
        // `with_session` until `drop` (see there); only shared references
        // are ever made from it.
        unsafe { self.session.as_ref() }
    }

    /// The stream's parameter sets (SPS and PPS for H.264; VPS, SPS and PPS
    /// for HEVC; in Annex B form), or for AV1 the sequence header OBU, as a
    /// container's codec configuration needs them.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] or [`Error::Cuda`] if the driver call fails.
    pub fn parameter_sets(&self) -> Result<Vec<u8>, Error> {
        self.session().parameter_sets()
    }

    /// Checks a frame against the encoder's size and pixel format before
    /// anything is sent to the GPU.
    fn check_frame<S: Sample>(&self, frame: &Frame<'_, S>) -> Result<(), Error> {
        if S::FORMAT != self.pixel_format {
            return Err(Error::InvalidFrame {
                reason: match self.pixel_format {
                    PixelFormat::P010 => "this encoder takes 10-bit (P010, u16) frames",
                    _ => "this encoder takes 8-bit (NV12, u8) frames",
                },
            });
        }
        let (width, height) = (self.width as usize, self.height as usize);
        if frame.y_stride < width || frame.uv_stride < width {
            return Err(Error::InvalidFrame {
                reason: "a stride is smaller than the frame width",
            });
        }
        let needed = |stride: usize, rows: usize| {
            (rows - 1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(width))
        };
        match (
            needed(frame.y_stride, height),
            needed(frame.uv_stride, height / 2),
        ) {
            (Some(y), Some(uv)) if frame.y.len() >= y && frame.uv.len() >= uv => Ok(()),
            _ => Err(Error::InvalidFrame {
                reason: "a plane is shorter than its stride, width and height need",
            }),
        }
    }

    /// Hands one frame to the encoder. The frame's planes are uploaded
    /// before this returns; nothing borrows them afterwards.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFrame`]: a plane is too small for the encoder's
    ///   frame size, or the frame's sample type is not the encoder's
    ///   [`Config::pixel_format`] (`u8` for NV12, `u16` for P010). Nothing
    ///   was sent.
    /// - [`Error::QueueFull`]: every surface is in use. Call
    ///   [`receive_packet`](Encoder::receive_packet) and send the frame
    ///   again.
    /// - [`Error::InvalidCall`]: [`finish`](Encoder::finish) was already
    ///   called.
    /// - [`Error::Driver`] or [`Error::Cuda`]: the upload or the encode
    ///   failed.
    pub fn send_frame<S: Sample>(&mut self, frame: &Frame<'_, S>) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder was finished; it takes no more frames",
            });
        }
        self.check_frame(frame)?;
        // On a Direct3D 11 device the frame goes into a texture of the
        // encoder's own, and from there in as a texture.
        #[cfg(target_os = "windows")]
        if self.session().cuda().is_none() {
            return self.send_through_texture(frame);
        }
        let index = self.take_slot()?;
        let picture = Picture {
            frame_index: self.frames_sent,
            force_keyframe: frame.force_keyframe,
        };
        let submitted = self.submit(index, frame, &picture);
        // A surface that did not come back is one the driver may still use.
        let usable = self.slots[index].idle.is_some();
        self.book(index, submitted, usable, frame.pts, frame.duration)
    }

    /// Hands one frame in a Direct3D 11 texture to the encoder, which reads
    /// it in place: no copy is made.
    ///
    /// The first frame in a texture registers it with the driver, and the
    /// encoder remembers the last [`Encoder::MAX_TEXTURES`] it has seen, so
    /// rotate through a few textures rather than making a new one per frame.
    /// [`release_textures`](Encoder::release_textures) lets go of them.
    ///
    /// GPU work queued on the texture before this call is finished before the
    /// encoder reads it. Do not change the texture until its packet has been
    /// received: that is not unsafe, but the picture may show the change. With
    /// an output delay of 0 the packet comes from the same
    /// [`encode_texture`](Encoder::encode_texture) call.
    ///
    /// # Errors
    ///
    /// - [`Error::QueueFull`]: as [`send_frame`](Encoder::send_frame).
    /// - [`Error::InvalidFrame`]: the texture is not the encoder's size, pixel
    ///   format and device.
    /// - [`Error::InvalidCall`]: the encoder was not made with
    ///   [`Encoder::with_d3d11`], was finished, or is still encoding an earlier
    ///   frame in the same texture.
    /// - [`Error::Driver`]: the driver refused the frame.
    #[cfg(target_os = "windows")]
    pub fn send_texture(&mut self, frame: &crate::TextureFrame<'_>) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder was finished; it takes no more frames",
            });
        }
        let key = frame.texture.as_raw();
        if self.slots.iter().any(|s| s.output.texture() == Some(key)) {
            return Err(Error::InvalidCall {
                reason: "the texture is still being encoded: receive its packet first",
            });
        }
        let known = self.textures.iter().position(|t| t.texture() == Some(key));
        // A registered texture was checked when it was registered, and a
        // texture's size and format never change.
        let surface = match known {
            Some(at) => self.textures.remove(at),
            None => self.pool_session().register_texture(frame.texture)?,
        };
        let index = match self.take_slot() {
            Ok(index) => index,
            Err(e) => {
                self.keep_texture(surface);
                return Err(e);
            }
        };
        let picture = Picture {
            frame_index: self.frames_sent,
            force_keyframe: frame.force_keyframe,
        };
        let submitted = match surface.map() {
            Err((e, surface)) => {
                self.keep_texture(surface);
                Err(e)
            }
            Ok(mapped) => match self.slots[index].output.submit(mapped, &picture) {
                Ok(output_ready) => Ok(output_ready),
                Err((e, mapped)) => {
                    // The driver refused the picture, so it holds nothing.
                    if let Some(surface) = mapped.unmap() {
                        self.keep_texture(surface);
                    }
                    Err(e)
                }
            },
        };
        self.book(index, submitted, true, frame.pts, frame.duration)
    }

    /// A frame in CPU memory, on a Direct3D 11 device: copied into one of the
    /// encoder's own textures, which is then sent as any texture is.
    #[cfg(target_os = "windows")]
    fn send_through_texture<S: Sample>(&mut self, frame: &Frame<'_, S>) -> Result<(), Error> {
        let crate::device::Device::D3d11(device) = self.pool_session().device() else {
            return Err(Error::InvalidCall {
                reason: "this encoder has no Direct3D 11 device",
            });
        };
        // A texture not being encoded, or a new one while the queue may grow.
        let busy = |t: &crate::D3d11Texture, slots: &[Slot<'_>]| {
            slots.iter().any(|s| s.output.texture() == Some(t.as_raw()))
        };
        let (width, height) = (self.width, self.height);
        let free = self
            .own
            .0
            .iter()
            .position(|t| !busy(t, &self.slots) && (t.width(), t.height()) == (width, height));
        let at = match free {
            Some(at) => at,
            None => {
                self.own
                    .0
                    .retain(|t| (t.width(), t.height()) == (width, height));
                self.own
                    .0
                    .push(device.create_texture(self.pixel_format, width, height)?);
                self.own.0.len() - 1
            }
        };
        let (w, h) = (width as usize, height as usize);
        let bytes = self.pixel_format.bytes_per_sample();
        // Most frames are one buffer already, luma rows then chroma rows at
        // one pitch (what `Frame::from_nv12` and `from_p010` make): the
        // texture is written straight from it, with no copy.
        if let Some(whole) = adjacent_planes(frame, h) {
            let texture = self.own.0[at].clone();
            texture.write(whole, frame.y_stride * bytes)?;
            let mut tf = crate::TextureFrame::new(&texture, frame.pts);
            tf.duration = frame.duration;
            tf.force_keyframe = frame.force_keyframe;
            return self.send_texture(&tf);
        }
        // Otherwise the rows are gathered into one buffer first.
        let gathered = &mut self.own.1;
        gathered.clear();
        for (plane, stride, rows) in [
            (frame.y, frame.y_stride, h),
            (frame.uv, frame.uv_stride, h / 2),
        ] {
            for row in plane.chunks(stride).take(rows) {
                let row = &row[..w];
                // SAFETY: a `Sample` is `u8` or `u16` (sealed): plain integers
                // with no padding, so their memory read as bytes is
                // `size_of_val(row)` initialised bytes, borrowed for this line.
                let row = unsafe {
                    core::slice::from_raw_parts(
                        row.as_ptr().cast::<u8>(),
                        core::mem::size_of_val(row),
                    )
                };
                gathered.extend_from_slice(row);
            }
        }
        let texture = self.own.0[at].clone();
        texture.write(&self.own.1, w * bytes)?;
        let mut tf = crate::TextureFrame::new(&texture, frame.pts);
        tf.duration = frame.duration;
        tf.force_keyframe = frame.force_keyframe;
        self.send_texture(&tf)
    }

    /// How many textures an encoder remembers between frames.
    #[cfg(target_os = "windows")]
    pub const MAX_TEXTURES: usize = 16;

    /// Keeps a registered texture for its next frame.
    #[cfg(target_os = "windows")]
    fn keep_texture(&mut self, surface: InputSurface<'static>) {
        if self.textures.len() == Self::MAX_TEXTURES {
            self.textures.remove(0);
        }
        self.textures.push(surface);
    }

    /// Lets go of every texture that is not being encoded. Until then the
    /// encoder holds a reference to each, which keeps its memory allocated.
    #[cfg(target_os = "windows")]
    pub fn release_textures(&mut self) {
        self.textures.clear();
    }

    /// Sends one texture and takes one packet if one is ready:
    /// [`send_texture`](Encoder::send_texture), then
    /// [`receive_packet`](Encoder::receive_packet).
    ///
    /// # Errors
    ///
    /// Those of the two calls.
    #[cfg(target_os = "windows")]
    pub fn encode_texture(
        &mut self,
        frame: &crate::TextureFrame<'_>,
    ) -> Result<Option<Packet>, Error> {
        self.send_texture(frame)?;
        self.receive_packet()
    }

    /// Records the outcome of a submission to slot `index`. After a failure
    /// the slot is used again if it is `usable`.
    fn book(
        &mut self,
        index: usize,
        submitted: Result<bool, Error>,
        usable: bool,
        pts: u64,
        duration: u64,
    ) -> Result<(), Error> {
        match submitted {
            Ok(output_ready) => {
                self.in_flight.push((self.frames_sent, pts, duration));
                self.timestamps.push(pts, duration);
                self.frames_sent = self.frames_sent.wrapping_add(1);
                let number = self.submitted;
                self.submitted += 1;
                self.pending.push_back((index, number));
                if output_ready {
                    // "Ready" covers the pictures the encoder has finished,
                    // in submission order. With lookahead (presets P6 and
                    // P7 turn it on) the newest `lookahead` frames have not
                    // reached the encoder yet, so their outputs cannot be
                    // locked: the driver answers NV_ENC_ERR_INVALID_PARAM.
                    while let Some(&(slot, sent_as)) = self.pending.front() {
                        if sent_as + self.lookahead > number {
                            break;
                        }
                        self.pending.pop_front();
                        self.ready.push_back(slot);
                    }
                }
                Ok(())
            }
            Err(e) => {
                if usable {
                    self.free.push(index);
                }
                Err(e)
            }
        }
    }

    /// Uploads, maps and submits one frame through slot `index`. On failure
    /// the slot's surface is back to idle unless the driver lost it.
    fn submit<S: Sample>(
        &mut self,
        index: usize,
        frame: &Frame<'_, S>,
        picture: &Picture,
    ) -> Result<bool, Error> {
        let slot = &mut self.slots[index];
        let Some(mut surface) = slot.idle.take() else {
            return Err(Error::InvalidCall {
                reason: "an input surface on the free list was not idle",
            });
        };
        // One context push for the upload, the map and the encode, instead
        // of one each. If it fails, each call pushes (and reports) on its
        // own, as without it.
        let _current = surface.session().device().make_current().ok();
        let session = surface.session();
        let uploaded = surface.upload(frame);
        let submitted = match uploaded {
            Err(e) => {
                slot.idle = Some(surface);
                Err(e)
            }
            // The map and the submit are made while a queued upload is
            // still copying: the encoder reads the input on the same stream,
            // after the copy.
            Ok(()) => match surface.map() {
                Err((e, surface)) => {
                    slot.idle = Some(surface);
                    Err(e)
                }
                Ok(mapped) => match slot.output.submit(mapped, picture) {
                    Ok(output_ready) => Ok(output_ready),
                    Err((e, mapped)) => {
                        // The driver refused the picture, so it holds nothing.
                        slot.idle = mapped.unmap();
                        Err(e)
                    }
                },
            },
        };
        // The frame is borrowed only until this returns: whatever happened
        // above, a queued copy must have finished reading it by then.
        // A failed wait means a broken CUDA context, which copies nothing
        // more; after a successful submit the picture is the driver's and
        // must be booked as sent, so the next call reports the failure.
        let _ = session.finish_upload();
        submitted
    }

    /// Takes the next encoded picture, if one is due. Blocks only for as
    /// long as that picture still needs to finish encoding.
    ///
    /// Packets come in decode order. `Ok(None)` means nothing is due yet:
    /// the driver has announced no more than [`Config::output_delay`]
    /// pictures that have not been handed out (or, with B-frames, only one
    /// frame has been sent: the first decode timestamp needs the second).
    /// Send more frames, or call [`finish`](Encoder::finish) to drain.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] or [`Error::Cuda`] if reading the output fails.
    pub fn receive_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.next_packet(|p, spare| Packet {
            data: time(Stage::PacketCopy, || match spare.pop() {
                Some(mut data) => {
                    data.clear();
                    data.extend_from_slice(p.data);
                    data
                }
                None => p.data.to_vec(),
            }),
            pts: p.pts,
            dts: p.dts,
            duration: p.duration,
            keyframe: p.keyframe,
            picture_type: p.picture_type,
            frame_index: p.frame_index,
            average_qp: p.average_qp,
        })
    }

    /// Takes the next encoded picture, as
    /// [`receive_packet`](Encoder::receive_packet) does, but lends it to `f`
    /// straight from the driver's output buffer instead of copying it into
    /// a new [`Packet`]: no copy and no allocation. Returns what `f`
    /// returns, or `Ok(None)` (without calling `f`) when nothing is due.
    ///
    /// Use it when the bytes go straight somewhere else (a file, a socket,
    /// a muxer's buffer): the caller's own write is then the only copy. The
    /// driver's buffer stays locked while `f` runs, and the input surface
    /// of that picture comes back for the next frame only when `f` returns,
    /// so keep `f` short.
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, Encoder, Frame};
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// # let mut encoder = Encoder::new(&Config::h264(1280, 720))?;
    /// # let nv12 = vec![128u8; 1280 * 720 * 3 / 2];
    /// use std::io::Write;
    /// let mut out = std::fs::File::create("out.h264")?;
    /// for i in 0..60 {
    ///     encoder.send_frame(&Frame::from_nv12(&nv12, 1280, 720, i)?)?;
    ///     if let Some(written) = encoder.receive_packet_with(|p| out.write_all(p.data))? {
    ///         written?;
    ///     }
    /// }
    /// encoder.finish()?;
    /// while let Some(written) = encoder.receive_packet_with(|p| out.write_all(p.data))? {
    ///     written?;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`receive_packet`](Encoder::receive_packet).
    pub fn receive_packet_with<R>(
        &mut self,
        f: impl FnOnce(crate::PacketRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        self.next_packet(|p, _| f(p))
    }

    fn next_packet<R>(
        &mut self,
        f: impl FnOnce(crate::PacketRef<'_>, &mut Vec<Vec<u8>>) -> R,
    ) -> Result<Option<R>, Error> {
        // The newest announced pictures are the ones the GPU is still
        // encoding. Locking one of those blocks until it is done, and the
        // GPU then idles while the caller uploads the next frame; holding
        // `output_delay` of them back lets the two overlap. At the end of
        // the stream nothing newer is coming, so everything goes out.
        if !self.finished && self.ready.len() <= self.output_delay {
            return Ok(None);
        }
        // With B-frames the first decode timestamps count back from the
        // first frame by the distance to the second.
        if !self.timestamps.ready(self.finished) {
            return Ok(None);
        }
        let Some(index) = self.ready.pop_front() else {
            return Ok(None);
        };
        let slot = &mut self.slots[index];
        // One context push for the lock, the unlock and the unmap, instead
        // of one each. If it fails, each call pushes (and reports) on its
        // own, as without it.
        let _current = slot.output.session().device().make_current().ok();
        let in_flight = &mut self.in_flight;
        let spare = &mut self.spare;
        let timestamps = &mut self.timestamps;
        let packet = slot.output.lock().and_then(|locked| {
            // The driver echoes the frame index it was given as a timestamp.
            let position = in_flight
                .iter()
                .position(|&(index, _, _)| u64::from(index) == locked.timestamp);
            let Some(position) = position else {
                return Err(Error::Driver {
                    call: "nvEncLockBitstream",
                    // The picture belongs to no frame that was sent.
                    status: crate::Status(crate::abi::NV_ENC_ERR_GENERIC),
                    detail: String::from("the picture's timestamp matches no frame that was sent"),
                });
            };
            let (frame_index, pts, duration) = in_flight.swap_remove(position);
            let p = crate::PacketRef {
                data: locked.data(),
                pts,
                dts: timestamps.next(),
                duration,
                keyframe: locked.picture_type == PictureType::Idr,
                picture_type: locked.picture_type,
                frame_index,
                average_qp: locked.average_qp,
            };
            Ok(f(p, spare))
        });
        // With the picture read, the surface comes back for the next frame.
        // If the lock failed the driver may still hold it: it stays where
        // it is, the slot stays out of use, and dropping the encoder
        // flushes before releasing it.
        match slot.output.take_input() {
            #[cfg(target_os = "windows")]
            Some(surface) if surface.texture().is_some() => {
                self.keep_texture(surface);
                self.free.push(index);
            }
            Some(surface) => {
                slot.idle = Some(surface);
                self.free.push(index);
            }
            None => {}
        }
        let packet = packet?;
        self.packets_out = self.packets_out.wrapping_add(1);
        Ok(Some(packet))
    }

    /// Hands a packet back once its bytes have been used, so that its buffer
    /// holds the next packet [`receive_packet`](Encoder::receive_packet)
    /// returns instead of a new allocation. Optional: a packet that is
    /// simply dropped costs one allocation per packet, nothing else.
    ///
    /// At most one buffer per input surface is kept; any more are dropped.
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, Encoder, Frame};
    /// # fn main() -> Result<(), rusty_nvenc::Error> {
    /// # let mut encoder = Encoder::new(&Config::h264(1280, 720))?;
    /// # let nv12 = vec![128u8; 1280 * 720 * 3 / 2];
    /// let mut out = std::io::sink();
    /// for i in 0..60 {
    ///     let frame = Frame::from_nv12(&nv12, 1280, 720, i)?;
    ///     if let Some(packet) = encoder.encode(&frame)? {
    ///         std::io::Write::write_all(&mut out, &packet.data).unwrap();
    ///         encoder.recycle_packet(packet);
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn recycle_packet(&mut self, packet: Packet) {
        if self.spare.len() < self.slots.len() {
            self.spare.push(packet.data);
        }
    }

    /// Sends one frame and takes one packet if one is ready:
    /// [`send_frame`](Encoder::send_frame) then
    /// [`receive_packet`](Encoder::receive_packet).
    ///
    /// The first calls return `None` and later calls return earlier frames'
    /// packets: the encoder keeps [`Config::output_delay`] pictures back,
    /// and B-frames and lookahead hold more. Only with an output delay of 0
    /// and neither of those does this return the packet of the frame just
    /// sent.
    ///
    /// # Errors
    ///
    /// The errors of the two calls it makes.
    pub fn encode<S: Sample>(&mut self, frame: &Frame<'_, S>) -> Result<Option<Packet>, Error> {
        // One context push for the whole frame, send and receive, instead of
        // one for each half: the guards inside nest and push nothing.
        //
        // SAFETY: the session lives, unmoved, until `Encoder::drop` (see
        // `with_session`); the guard borrowing it drops at the end of this
        // call, long before.
        let session: &Session = unsafe { self.session.as_ref() };
        let _current = session.device().make_current().ok();
        self.send_frame(frame)?;
        self.receive_packet()
    }

    /// Ends the stream. Afterwards, call
    /// [`receive_packet`](Encoder::receive_packet) until it returns `None`
    /// to collect the frames the driver was still holding. Calling `finish`
    /// again does nothing.
    ///
    /// # Errors
    ///
    /// [`Error::Driver`] or [`Error::Cuda`] if the driver refuses the
    /// end-of-stream notice.
    pub fn finish(&mut self) -> Result<(), Error> {
        if self.finished {
            return Ok(());
        }
        // With nothing sent there is nothing to flush.
        if self.frames_sent != 0 {
            self.session().end_of_stream()?;
        }
        self.finished = true;
        // End of stream empties the lookahead: everything is ready.
        self.ready
            .extend(self.pending.drain(..).map(|(slot, _)| slot));
        Ok(())
    }

    /// Frames taken by [`send_frame`](Encoder::send_frame) so far.
    #[must_use]
    pub fn frames_sent(&self) -> u32 {
        self.frames_sent
    }

    /// Packets handed out by [`receive_packet`](Encoder::receive_packet) so
    /// far.
    #[must_use]
    pub fn packets_received(&self) -> u32 {
        self.packets_out
    }
}

/// [`Error::UnsupportedConfig`] unless `codec` is among the codecs the GPU
/// lists.
/// The bytes of a frame whose chroma plane starts right where its luma rows
/// end, at the same stride: the whole frame as one slice, or `None`.
#[cfg(target_os = "windows")]
fn adjacent_planes<'a, S: Sample>(frame: &Frame<'a, S>, height: usize) -> Option<&'a [u8]> {
    if frame.y_stride != frame.uv_stride {
        return None;
    }
    let luma = height.checked_mul(frame.y_stride)?;
    let chroma = (height / 2).checked_mul(frame.uv_stride)?;
    let start = frame.y.as_ptr();
    // `wrapping_add` only computes an address to compare; nothing is read.
    if start.wrapping_add(luma) != frame.uv.as_ptr()
        || frame.y.len() < luma
        || frame.uv.len() < chroma
    {
        return None;
    }
    let total = (luma + chroma).checked_mul(core::mem::size_of::<S>())?;
    // SAFETY: the luma slice covers `luma` samples from `start` and the chroma
    // slice, which begins exactly there, covers `chroma` more (both checked
    // above), so `luma + chroma` samples from `start` lie inside the two
    // borrowed slices, which are one allocation (they touch). A `Sample` is
    // `u8` or `u16` (sealed): no padding, every byte initialised. The result
    // borrows for `'a`, as the two slices do.
    Some(unsafe { core::slice::from_raw_parts(start.cast::<u8>(), total) })
}

fn check_codec_listed(listed: &[crate::Codec], codec: crate::Codec) -> Result<(), Error> {
    if listed.contains(&codec) {
        Ok(())
    } else {
        Err(Error::UnsupportedConfig {
            reason: match codec {
                crate::Codec::Av1 => {
                    "this GPU does not encode AV1 (NVENC AV1 needs an RTX 40 series GPU or later)"
                }
                _ => "this GPU does not encode the codec",
            },
        })
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // Order matters. First tell the driver the stream is over, so that
        // it lets go of every frame it holds: releasing a buffer the driver
        // still holds crashes inside the driver. (The buffers check this
        // themselves; doing it here keeps the whole teardown in the order
        // the API documents.) Then mappings, registrations and buffers, each
        // of which calls into the session; then the session itself.
        self.session().flush_before_release();
        self.slots.clear();
        self.textures.clear();
        // SAFETY: the pointer came from `Box::leak` in `with_session` and
        // is turned back into a `Box` only here; every borrow of the
        // session was held by a slot, and the slots are gone.
        drop(unsafe { Box::from_raw(self.session.as_ptr()) });
    }
}

impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("gop_length", &self.gop_length)
            .field("b_frames", &self.b_frames)
            .field("frames_sent", &self.frames_sent)
            .field("packets_received", &self.packets_out)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Codec;

    /// A GPU without AV1 (anything before the RTX 40 series) gets a typed
    /// refusal that says why, before any capability query.
    #[test]
    fn a_codec_the_gpu_does_not_list_is_unsupported() {
        let pre_ada = [Codec::H264, Codec::Hevc];
        assert_eq!(check_codec_listed(&pre_ada, Codec::Hevc), Ok(()));
        match check_codec_listed(&pre_ada, Codec::Av1) {
            Err(Error::UnsupportedConfig { reason }) => assert!(reason.contains("RTX 40")),
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            check_codec_listed(&[Codec::H264], Codec::Hevc),
            Err(Error::UnsupportedConfig { .. })
        ));
        assert_eq!(
            check_codec_listed(&[Codec::H264, Codec::Hevc, Codec::Av1], Codec::Av1),
            Ok(())
        );
    }
}
