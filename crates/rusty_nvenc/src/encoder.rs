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
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Duration;

use crate::abi;
use crate::caps::{BufferFormat, Profile};
use crate::config::{Config, Frame, Packet, PictureType, PixelFormat, RateControl, Sample};
use crate::input::{evict, InputStats, SourceKey};
use crate::probe::{time, Stage};
use crate::recovery::Losses;
use crate::session::{BitstreamBuffer, InputSurface, Picture, Session};
use crate::signalling::HdrUnits;
use crate::timestamps::DecodeTimestamps;
use crate::{CudaContext, CudaWait, Driver, Error, PinnedBuffer};

mod cuda_input;

/// Input surfaces kept beyond what the driver can hold at once, so that a
/// caller who collects packets a little late does not stall.
const SPARE_SLOTS: usize = 3;

/// Which picture [`Encoder::next_packet`] may take.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Take {
    /// One that is due: `Config::output_delay` newer ones have been started.
    Due,
    /// The oldest one started, waiting this long for it to be finished.
    Oldest(Duration),
}

/// One input surface and the output buffer its frames are encoded into.
struct Slot<'s> {
    /// The surface, while it is free for the next frame. While a frame is
    /// being encoded the surface lives inside `output`, mapped, until the
    /// picture made from it has been read. `None` with nothing in `output` means a driver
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
    /// Packets a resize collected and could not return, because it failed:
    /// the next packets to be handed out.
    kept: VecDeque<Packet>,
    /// HDR metadata (`Config::hdr`) as it goes into each keyframe, and the
    /// buffer the keyframe is put together in.
    hdr: Option<(HdrUnits, Vec<u8>)>,
    /// Whether the GPU can invalidate reference pictures; asked when it first
    /// matters.
    can_invalidate: Option<bool>,
    codec: crate::Codec,
    /// What has been invalidated since the last IDR.
    losses: Losses,
    /// The pool. The `'static` is not real: every slot borrows `*session`.
    /// Declared before `session` and emptied first in `drop`.
    slots: Vec<Slot<'static>>,
    /// How many slots may hold a picture whose packet is not out. The last
    /// [`SPARE_SLOTS`] are only made when a caller turns out to need them.
    max_slots: usize,
    /// Registered memory of the caller's (textures, CUDA pictures) that is not being
    /// encoded, least recently used first.
    registered: Vec<InputSurface<'static>>,
    /// How many of the caller's objects stay registered between frames.
    registration_limit: usize,
    stats: InputStats,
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
        let driver = load_driver(config)?;
        let cuda = Arc::new(CudaContext::create_with(config.device, config.cuda_wait)?);
        let device = crate::device::Device::Cuda(cuda);
        Self::with_session(
            Session::open_on(driver, device, config.required_api())?,
            config,
        )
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
        let driver = load_driver(config)?;
        Self::with_session(Session::open_d3d11(driver, device)?, config)
    }

    /// Starts the encoder on a session the caller opened, for example to
    /// share one driver and one CUDA context between several encoders.
    /// `config.device` is not used, and the context keeps its own wait policy
    /// ([`Config::cuda_wait`]). If the configuration needs a newer API
    /// version than the session has ([`Config::required_api`]), the session is
    /// closed and one of that version opened in its place.
    ///
    /// # Errors
    ///
    /// As [`Encoder::new`], minus the loading errors; and
    /// [`Error::InvalidConfig`] if `config.cuda_wait` asks for a policy the
    /// session's context does not have.
    pub fn with_session(mut session: Session, config: &Config) -> Result<Self, Error> {
        config.validate()?;
        check_wait(config.cuda_wait, session.cuda())?;
        session = session.at_least(config.required_api())?;
        // AV1 is RTX 40 series and later: an older GPU does not list it, and
        // asking for its capabilities would only be refused.
        check_codec_listed(&session.codecs()?, config.codec)?;
        // Only what this configuration needs is asked for: each value and
        // each half of a list is a driver call, and
        // `Session::capabilities` makes 61.
        let codec = config.codec;
        let limits = session.some_capabilities(
            codec,
            &[
                abi::NV_ENC_CAPS_WIDTH_MIN,
                abi::NV_ENC_CAPS_HEIGHT_MIN,
                abi::NV_ENC_CAPS_WIDTH_MAX,
                abi::NV_ENC_CAPS_HEIGHT_MAX,
            ],
        );
        if !limits.supports_size(config.width, config.height) {
            return Err(Error::UnsupportedConfig {
                reason: "the frame size is outside what this GPU encodes for the codec",
            });
        }
        if let Some(b) = config.b_frames.filter(|&b| b > 0) {
            let caps = session.some_capabilities(codec, &[abi::NV_ENC_CAPS_NUM_MAX_BFRAMES]);
            if b > caps.max_b_frames_flat_gop() {
                return Err(Error::UnsupportedConfig {
                    reason: "more B-frames than this GPU supports for the codec",
                });
            }
        }
        let profile = config.effective_profile();
        if profile != Profile::Auto && !session.profiles(codec)?.contains(&profile) {
            return Err(Error::UnsupportedConfig {
                reason: "this GPU does not offer the profile for the codec",
            });
        }
        if config.pixel_format == PixelFormat::Yuv420p && session.cuda().is_none() {
            return Err(Error::UnsupportedConfig {
                reason: "Direct3D 11 has no planar 4:2:0 texture: use NV12, or `Encoder::new`",
            });
        }
        if matches!(
            config.pixel_format,
            PixelFormat::Yuv420p | PixelFormat::Bgra8
        ) && !session
            .input_formats(codec)?
            .contains(&BufferFormat(config.pixel_format.to_abi()))
        {
            return Err(Error::UnsupportedConfig {
                reason: "this GPU does not take the pixel format for the codec",
            });
        }
        if config.stream_bit_depth() == 10 {
            let format = BufferFormat(abi::NV_ENC_BUFFER_FORMAT_YUV420_10BIT);
            let caps = session.some_capabilities(codec, &[abi::NV_ENC_CAPS_SUPPORT_10BIT_ENCODE]);
            let format_ok = config.pixel_format != PixelFormat::P010
                || session.input_formats(codec)?.contains(&format);
            if !caps.supports_10bit() || !format_ok {
                return Err(Error::UnsupportedConfig {
                    reason: "this GPU does not encode 10-bit for the codec",
                });
            }
        }
        if config.intra_refresh.is_some() {
            let caps = session.some_capabilities(codec, &[abi::NV_ENC_CAPS_SUPPORT_INTRA_REFRESH]);
            crate::recovery::check_capabilities(config, &caps)?;
        }
        if config.completion_events {
            let caps = session.some_capabilities(codec, &[abi::NV_ENC_CAPS_ASYNC_ENCODE_SUPPORT]);
            if caps.get(abi::NV_ENC_CAPS_ASYNC_ENCODE_SUPPORT).unwrap_or(0) == 0 {
                return Err(Error::UnsupportedConfig {
                    reason: "this driver does not signal finished pictures (Windows only)",
                });
            }
        }
        if config.lookahead.is_some_and(|l| l.depth > 0) {
            let caps = session.some_capabilities(codec, &[abi::NV_ENC_CAPS_SUPPORT_LOOKAHEAD]);
            if !caps.supports_lookahead() {
                return Err(Error::UnsupportedConfig {
                    reason: "this GPU has no lookahead for the codec",
                });
            }
        }
        let newer = config.newer_capabilities();
        if !newer.is_empty() {
            config.supported_newer(&session.some_capabilities(codec, &newer))?;
        }
        session.initialize(config, &limits)?;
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
            kept: VecDeque::new(),
            hdr: config
                .hdr
                .map(|hdr| (HdrUnits::new(config.codec, &hdr), Vec::new())),
            can_invalidate: None,
            codec,
            losses: Losses::default(),
            slots: Vec::with_capacity(slot_count),
            max_slots: slot_count,
            registered: Vec::new(),
            registration_limit: 16,
            stats: InputStats::default(),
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
        if self.free_slots() == 0 {
            return Err(Error::QueueFull);
        }
        match self.free.pop() {
            Some(index) => Ok(index),
            None => self.make_slot(),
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

    /// The number of frames the encoder looks ahead: the configuration's
    /// ([`Config::lookahead`]), or the preset's, and two more for the temporal
    /// filter. So many frames go in before the first packet can come out, on
    /// top of the B-frames and the [`output_delay`](Encoder::output_delay).
    #[must_use]
    pub fn lookahead(&self) -> u32 {
        // Set from a `u32` and never changed.
        self.lookahead as u32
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
    /// For [`PixelFormat::Yuv420p`] and [`PixelFormat::Bgra8`] it is `u8`s
    /// for one frame as [`HostFrame::from_packed`](crate::HostFrame::from_packed)
    /// takes it.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFrame`]: `S` is not the encoder's sample type
    ///   (`u16` for P010, `u8` for the others).
    /// - [`Error::Cuda`]: the allocation failed.
    pub fn alloc_pinned_frame<S: Sample>(&self) -> Result<PinnedBuffer<S>, Error> {
        if (S::FORMAT == PixelFormat::P010) != (self.pixel_format == PixelFormat::P010) {
            return Err(Error::InvalidFrame {
                reason: "the buffer's sample type is not the encoder's pixel format",
            });
        }
        let samples = self.frame_bytes() as usize / size_of::<S>();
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
        // A slot whose packet is out and that only keeps its surface for a
        // B-frame still to come does not count: one more is made if need be.
        let waiting = |s: &&Slot<'_>| s.output.waits_for().is_some();
        let kept = self.slots.iter().filter(waiting).count();
        let busy = self.slots.len() - self.free.len() - kept;
        self.max_slots.saturating_sub(busy)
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
    /// VBV buffer size, QP limit, target quality or constant QP takes effect
    /// from the next frame sent, with no keyframe forced and nothing else
    /// changed. Typical use is live adaptation in a streaming host.
    ///
    /// Fields left `None` keep the values the encoder runs with. To lift a QP
    /// limit, set it to 0 or to the codec's largest QP. Only a change between
    /// a constant quality and a bitrate, in either direction, starts from the
    /// preset, as a new encoder does. [`Config::multi_pass`](crate::Config::multi_pass)
    /// stays; it pauses while a constant QP runs. Adaptive quantization
    /// ([`Config::spatial_aq`](crate::Config::spatial_aq),
    /// [`Config::temporal_aq`](crate::Config::temporal_aq)) stays set at a
    /// constant QP too, where a new encoder refuses it.
    ///
    /// Raising a variable bitrate's average above the maximum the encoder runs
    /// with, set the new maximum with it: this crate does not check the one
    /// against the other here, and the driver decides.
    ///
    /// Frames already sent are encoded under the old settings.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidConfig`]: the new rate control fails the checks of
    ///   [`Config::validate`](crate::Config::validate).
    /// - [`Error::InvalidCall`]: after [`finish`](Encoder::finish), or while
    ///   the encoder is still being emptied after one of its errors or
    ///   [`resize`](Encoder::resize)'s.
    /// - [`Error::Driver`]: the driver refused it (for example a switch the
    ///   driver cannot make without a reset); the encoder keeps its old
    ///   settings and stays usable.
    pub fn reconfigure(&mut self, rate_control: RateControl) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder has been finished",
            });
        }
        rate_control.validate_for(self.max_qp)?;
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

    /// Tells the encoder that the receiver lost the frame with this
    /// [`Packet::frame_index`]. The next frame is predicted from pictures
    /// before it only, so the receiver can go on from there without a
    /// keyframe. At a constant QP that frame is smaller than a keyframe; at a
    /// constant bitrate it is about as large, but better in quality.
    ///
    /// The receiver throws away what it gets from the lost frame until the
    /// next frame sent after this call. So the frames between the loss and
    /// the news of it are gone too, and the encoder must still have a picture
    /// from before: set [`Config::reference_frames`](crate::Config::reference_frames)
    /// to more than the number of frames sent from the lost one up to this
    /// call. For AV1 that is at most 3 frames, because the GPU keeps 4 AV1
    /// pictures however many are asked for. If the encoder has none left, the
    /// next frame is a keyframe, as if [`Frame::force_keyframe`] had been set.
    ///
    /// The same loss may be reported again and again, and late: a frame that
    /// an earlier call covered, or that is older than the last keyframe,
    /// changes nothing. So if the first frame after a call, or a keyframe, is
    /// lost as well, report that frame by its own index. The encoder then goes
    /// back to the same picture from before the first loss, which is further
    /// away by now: count from the first lost frame.
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, Encoder, Frame, Tuning};
    /// # fn main() -> Result<(), rusty_nvenc::Error> {
    /// # let nv12 = vec![128u8; 1280 * 720 * 3 / 2];
    /// # fn lost() -> Option<u32> { None }
    /// # fn send(_: Option<rusty_nvenc::Packet>) {}
    /// let mut config = Config::hevc(1280, 720);
    /// config.tuning = Tuning::UltraLowLatency;
    /// config.gop_length = Some(Config::INFINITE_GOP);
    /// config.b_frames = Some(0);
    /// config.reference_frames = Some(8);
    /// let mut encoder = Encoder::new(&config)?;
    /// for i in 0..600 {
    ///     // What the receiver reported since the last frame.
    ///     if let Some(frame_index) = lost() {
    ///         encoder.invalidate_from(frame_index)?;
    ///     }
    ///     send(encoder.encode(&Frame::from_nv12(&nv12, 1280, 720, i)?)?);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidCall`]: no such frame has been sent, the stream has
    ///   B-frames or lookahead, [`finish`](Encoder::finish) was called, or it
    ///   or [`resize`](Encoder::resize) failed before the encoder was empty.
    /// - [`Error::UnsupportedConfig`]: the GPU cannot do it for the codec.
    /// - [`Error::Driver`]: the driver refused it.
    ///
    /// After an error, force a keyframe instead.
    pub fn invalidate_from(&mut self, frame_index: u32) -> Result<(), Error> {
        let invalid = |reason| Err(Error::InvalidCall { reason });
        if self.finished {
            return invalid("the encoder has been finished");
        }
        if self.b_frames > 0 || self.lookahead > 0 {
            return invalid("references cannot be invalidated with B-frames or lookahead");
        }
        // Counted from the newest frame, because the index can wrap.
        let age = self.frames_sent.wrapping_sub(frame_index);
        if age == 0 || age > u32::MAX / 2 || u64::from(age) > self.submitted {
            return invalid("no frame with this index has been sent");
        }
        let supported = match self.can_invalidate {
            Some(known) => known,
            None => {
                let cap = abi::NV_ENC_CAPS_SUPPORT_REF_PIC_INVALIDATION;
                let caps = self.session().some_capabilities(self.codec, &[cap]);
                *self
                    .can_invalidate
                    .insert(caps.supports_reference_invalidation())
            }
        };
        if !supported {
            return Err(Error::UnsupportedConfig {
                reason: "this GPU cannot invalidate reference frames for the codec",
            });
        }
        let lost = self.submitted - u64::from(age);
        for frame in self.losses.to_invalidate(lost, self.submitted) {
            // 1 to 16.
            let back = (self.submitted - frame) as u32;
            self.session()
                .invalidate_frame(self.frames_sent.wrapping_sub(back))?;
        }
        self.losses.invalidated(lost, self.submitted);
        Ok(())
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
    /// - [`Error::Driver`]: the driver refused it.
    ///
    /// After an error the encoder still has its old size and no packet is
    /// lost: [`receive_packet`](Encoder::receive_packet) returns those of the
    /// frames sent before. With [`Config::completion_events`] an error while
    /// the encoder is being emptied (the device was lost) also means that it
    /// takes no more frames until this call or [`finish`](Encoder::finish) has
    /// succeeded: [`Error::InvalidCall`].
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
        // Refused before anything is disturbed: the pictures in flight go on.
        self.session().check_new_size(width, height)?;
        let mut packets = Vec::new();
        if let Err(e) = self.drain_and_reconfigure(width, height, &mut packets) {
            // They are not returned now, so they come out next.
            let count = u32::try_from(packets.len()).unwrap_or(u32::MAX);
            self.packets_out = self.packets_out.wrapping_sub(count);
            self.kept.extend(packets);
            return Err(e);
        }
        (self.width, self.height) = (width, height);
        self.losses.keyframe(self.submitted);
        // Surfaces of the old size go; new ones are made as frames come.
        self.registered.clear();
        self.free.clear();
        self.slots.clear();
        for _ in 0..self.max_slots - SPARE_SLOTS {
            // The size has changed and the packets are out, so this call has
            // succeeded. `take_slot` makes what is missing, and reports it if
            // it still cannot.
            let Ok(index) = self.make_slot() else { break };
            self.free.push(index);
        }
        Ok(packets)
    }

    /// Takes out everything the driver holds, then changes the size. On an
    /// error `packets` has what came out until then.
    fn drain_and_reconfigure(
        &mut self,
        width: u32,
        height: u32,
        packets: &mut Vec<Packet>,
    ) -> Result<(), Error> {
        if self.driver_holds_pictures() {
            self.session().end_of_stream()?;
            self.ready
                .extend(self.pending.drain(..).map(|(slot, _)| slot));
        }
        self.finished = true;
        let drained = (|| {
            while let Some(p) = self.receive_packet()? {
                packets.push(p);
            }
            Ok(())
        })();
        self.finished = false;
        drained?;
        debug_assert!(!self.driver_holds_pictures());
        self.session().reconfigure_size(width, height)
    }

    /// Whether the driver may still hold a picture: one whose output has not
    /// been read, with no end of stream since. That counts an output that
    /// could not be read, which is in neither queue any more.
    fn driver_holds_pictures(&self) -> bool {
        let session = self.session();
        session.flush_owed()
            || session.unflushed() && self.slots.iter().any(|s| s.output.is_unread())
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
                    PixelFormat::Yuv420p => "this encoder takes planar 4:2:0 `HostFrame`s",
                    PixelFormat::Bgra8 => "this encoder takes BGRA textures or `HostFrame`s",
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
        let submitted = self.submit(index, |surface| surface.upload(frame), &picture);
        if submitted.is_ok() {
            self.stats.host_bytes += self.frame_bytes();
        }
        // A surface that did not come back is one the driver may still use.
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

    /// Hands one planar 4:2:0 or BGRA frame in CPU memory to the encoder.
    /// As [`send_frame`](Encoder::send_frame) in every other way: the planes
    /// are uploaded before this returns, and nothing borrows them afterwards.
    ///
    /// [`Config::pixel_format`] says which of the two the encoder takes. On
    /// a Direct3D 11 device a BGRA frame goes through a texture of the
    /// encoder's own.
    ///
    /// # Errors
    ///
    /// As [`send_frame`](Encoder::send_frame); [`Error::InvalidFrame`] also
    /// for a frame whose format is not the encoder's.
    pub fn send_host_frame(&mut self, frame: &crate::HostFrame<'_>) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "the encoder was finished; it takes no more frames",
            });
        }
        if frame.format() != self.pixel_format {
            return Err(Error::InvalidFrame {
                reason: "the frame's format is not the encoder's pixel format",
            });
        }
        // Everything about the planes that can be wrong, before a surface is
        // taken.
        frame.copies(self.width, self.height, 0).map(drop)?;
        #[cfg(target_os = "windows")]
        if self.session().cuda().is_none() {
            let texture = self.own_texture()?;
            let gathered = &mut self.own.1;
            gathered.clear();
            frame.pack(self.width, self.height, gathered)?;
            let row = self.width as usize * self.pixel_format.bytes_per_sample();
            texture.write(gathered, row)?;
            let mut tf = crate::TextureFrame::new(&texture, frame.pts);
            tf.duration = frame.duration;
            tf.force_keyframe = frame.force_keyframe;
            self.send_texture(&tf)?;
            self.stats.host_bytes += self.frame_bytes();
            return Ok(());
        }
        let index = self.take_slot()?;
        let picture = Picture {
            frame_index: self.frames_sent,
            force_keyframe: frame.force_keyframe,
        };
        let submitted = self.submit(index, |surface| surface.upload_host(frame), &picture);
        if submitted.is_ok() {
            self.stats.host_bytes += self.frame_bytes();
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

    /// Sends one frame and takes one packet if one is ready:
    /// [`send_host_frame`](Encoder::send_host_frame), then
    /// [`receive_packet`](Encoder::receive_packet).
    ///
    /// # Errors
    ///
    /// Those of the two calls.
    pub fn encode_host_frame(
        &mut self,
        frame: &crate::HostFrame<'_>,
    ) -> Result<Option<Packet>, Error> {
        self.send_host_frame(frame)?;
        self.receive_packet()
    }

    /// Hands one frame in a Direct3D 11 texture to the encoder, which reads
    /// it in place: no copy is made.
    ///
    /// The first frame in a texture registers it with the driver, and the
    /// encoder remembers the last [`Encoder::MAX_TEXTURES`] it has seen, so
    /// rotate through a few textures rather than making a new one per frame.
    /// The slices of a texture array count as one texture.
    /// [`set_registration_limit`](Encoder::set_registration_limit) changes the
    /// number, and [`release_textures`](Encoder::release_textures) lets go of
    /// them.
    ///
    /// GPU work queued on the texture before this call is finished before the
    /// encoder reads it. Do not change the texture until its packet has been
    /// received: that is not unsafe, but the picture may show the change. With
    /// an output delay of 0 the packet comes from the same
    /// [`encode_texture`](Encoder::encode_texture) call, if there are neither
    /// B-frames nor lookahead.
    ///
    /// Reuse the texture that has been free the longest, and have at least one
    /// more than [`lookahead`](Encoder::lookahead),
    /// [`output_delay`](Encoder::output_delay) and twice
    /// [`b_frames`](Encoder::b_frames) together: a frame coded before earlier
    /// ones keeps its texture after its own packet, for as many packets as
    /// there are B-frames at most.
    /// With fewer, all of them wait for a packet that cannot come before the
    /// next frame, and the stream stops for good.
    ///
    /// # Errors
    ///
    /// - [`Error::QueueFull`]: as [`send_frame`](Encoder::send_frame).
    /// - [`Error::InvalidFrame`]: the frame in the texture is not the encoder's
    ///   size, pixel format and device. Of a larger texture, name the part to
    ///   encode with [`D3d11Texture::cropped`](crate::D3d11Texture::cropped).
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
        // Checked for every frame: a registered texture's own size and format
        // never change, but what it is cropped to may.
        if (frame.texture.width(), frame.texture.height()) != (self.width, self.height) {
            return Err(Error::InvalidFrame {
                reason: "the texture's size is not the encoder's frame size",
            });
        }
        let picture = (frame.pts, frame.duration, frame.force_keyframe);
        self.send_in_place(frame.texture.key(), picture, Box::new(()), |session| {
            session.register_texture(frame.texture)
        })
    }

    /// Submits a picture in memory of the caller's, registered already or by
    /// `register` now. `picture` is its timestamp, duration and whether it must
    /// be a keyframe.
    fn send_in_place(
        &mut self,
        key: SourceKey,
        (pts, duration, force_keyframe): (u64, u64, bool),
        lease: Box<dyn Send>,
        register: impl FnOnce(&'static Session) -> Result<InputSurface<'static>, Error>,
    ) -> Result<(), Error> {
        if self.slots.iter().any(|s| s.output.source() == Some(key)) {
            return Err(Error::InvalidCall {
                reason: "the texture or picture is still being encoded: receive its packet first",
            });
        }
        let known = self.registered.iter().position(|t| t.source() == Some(key));
        let mut surface = match known {
            Some(at) => self.registered.remove(at),
            None => {
                let surface = register(self.pool_session())?;
                self.stats.registrations += 1;
                surface
            }
        };
        let index = match self.take_slot() {
            Ok(index) => index,
            Err(e) => {
                self.keep_registered(surface);
                return Err(e);
            }
        };
        let picture = Picture {
            frame_index: self.frames_sent,
            force_keyframe,
        };
        surface.hold(lease);
        let submitted = match surface.map() {
            Err((e, surface)) => {
                self.keep_registered(surface);
                Err(e)
            }
            Ok(mapped) => match self.slots[index].output.submit(mapped, &picture) {
                Ok(output_ready) => Ok(output_ready),
                Err((e, mapped)) => {
                    // The driver refused the picture, so it holds nothing.
                    if let Some(surface) = mapped.unmap() {
                        self.keep_registered(surface);
                    }
                    Err(e)
                }
            },
        };
        self.book(index, submitted, true, &picture, pts, duration)
    }

    /// One of the encoder's own textures that is not being encoded.
    #[cfg(target_os = "windows")]
    fn own_texture(&mut self) -> Result<crate::D3d11Texture, Error> {
        let crate::device::Device::D3d11(device) = self.pool_session().device() else {
            return Err(Error::InvalidCall {
                reason: "this encoder has no Direct3D 11 device",
            });
        };
        // A texture not being encoded, or a new one while the queue may grow.
        let busy = |t: &crate::D3d11Texture, slots: &[Slot<'_>]| {
            slots.iter().any(|s| s.output.source() == Some(t.key()))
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
        Ok(self.own.0[at].clone())
    }

    /// A frame in CPU memory, on a Direct3D 11 device: copied into one of the
    /// encoder's own textures, which is then sent as any texture is.
    #[cfg(target_os = "windows")]
    fn send_through_texture<S: Sample>(&mut self, frame: &Frame<'_, S>) -> Result<(), Error> {
        let texture = self.own_texture()?;
        let (w, h) = (self.width as usize, self.height as usize);
        let bytes = self.pixel_format.bytes_per_sample();
        // Most frames are one buffer already, luma rows then chroma rows at
        // one pitch (what `Frame::from_nv12` and `from_p010` make): the
        // texture is written straight from it, with no copy.
        if let Some(whole) = adjacent_planes(frame, h) {
            texture.write(whole, frame.y_stride * bytes)?;
            let mut tf = crate::TextureFrame::new(&texture, frame.pts);
            tf.duration = frame.duration;
            tf.force_keyframe = frame.force_keyframe;
            self.send_texture(&tf)?;
            self.stats.host_bytes += self.frame_bytes();
            return Ok(());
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
        texture.write(&self.own.1, w * bytes)?;
        let mut tf = crate::TextureFrame::new(&texture, frame.pts);
        tf.duration = frame.duration;
        tf.force_keyframe = frame.force_keyframe;
        self.send_texture(&tf)?;
        self.stats.host_bytes += self.frame_bytes();
        Ok(())
    }

    /// How many textures an encoder remembers between frames, unless
    /// [`set_registration_limit`](Encoder::set_registration_limit) changes it.
    #[cfg(target_os = "windows")]
    pub const MAX_TEXTURES: usize = 16;

    /// The bytes of one frame in CPU memory.
    fn frame_bytes(&self) -> u64 {
        self.pixel_format.frame_bytes(self.width, self.height)
    }

    /// Keeps a registered surface for its next frame.
    fn keep_registered(&mut self, mut surface: InputSurface<'static>) {
        surface.end_lease();
        self.registered.push(surface);
        self.trim_registered();
    }

    fn trim_registered(&mut self) {
        while self.registered.len() > self.registration_limit {
            let keys: Vec<_> = self.registered.iter().filter_map(|s| s.source()).collect();
            let Some(at) = evict(&keys, self.registration_limit) else {
                break;
            };
            self.registered.remove(at);
        }
    }

    /// Sets how many textures (or pictures in CUDA memory, sent in place) the
    /// encoder keeps registered between frames, not counting those being
    /// encoded: 16 until this is called. The slices of a texture array count
    /// as one.
    ///
    /// If your rotation has more separate textures than the limit, every
    /// frame registers one again ([`InputStats::registrations`] tells): set
    /// the size of the rotation here. It saves little, about 0.5% of the time
    /// per frame where it was measured. Each registered texture stays
    /// allocated.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCall`] for 0.
    pub fn set_registration_limit(&mut self, limit: usize) -> Result<(), Error> {
        if limit == 0 {
            return Err(Error::InvalidCall {
                reason: "the registration limit must be at least 1",
            });
        }
        self.registration_limit = limit;
        self.trim_registered();
        Ok(())
    }

    /// How the frames sent so far reached the GPU.
    #[must_use]
    pub fn input_stats(&self) -> InputStats {
        self.stats
    }

    /// Lets go of every texture and CUDA picture that is not being encoded:
    /// the driver forgets it, and the encoder drops its clone (and with the
    /// last clone, the owner). Call it before memory without an owner is
    /// freed.
    pub fn release_inputs(&mut self) {
        self.registered.clear();
    }

    /// Lets go of every texture that is not being encoded. Until then the
    /// encoder holds a reference to each, which keeps its memory allocated.
    #[cfg(target_os = "windows")]
    pub fn release_textures(&mut self) {
        self.registered.clear();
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
        picture: &Picture,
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
                if picture.force_keyframe {
                    self.losses.keyframe(number);
                }
                self.pending.push_back((index, number));
                if output_ready {
                    // "Ready" covers the pictures the encoder has finished,
                    // in submission order. With lookahead (presets P6 and
                    // P7 turn it on) the newest `lookahead` frames have not
                    // reached the encoder yet, so their outputs are not there
                    // to be read.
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

    /// Maps and submits one frame through slot `index`, once `upload` has put
    /// it in the slot's surface. Whatever `upload` queues on the encoder's
    /// stream has finished when this returns. On failure the slot's surface is
    /// back to idle unless the driver lost it.
    fn submit(
        &mut self,
        index: usize,
        upload: impl FnOnce(&mut InputSurface<'static>) -> Result<(), Error>,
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
        let uploaded = upload(&mut surface);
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
        self.next_packet(Take::Due, own_packet)
    }

    /// Takes the oldest picture the encoder has started, without holding it
    /// back for [`Config::output_delay`], and waits for it if the GPU has not
    /// finished it.
    ///
    /// The output delay is there to keep a caller who sends frames as fast as
    /// it can from waiting for the GPU. A caller paced by a camera or a screen
    /// gains nothing from it: the GPU is done long before the next frame, and
    /// the packet lies there for as many frames as the delay. Call this once a
    /// frame has had time to encode and it hardly waits. To never wait longer
    /// than you want to, see
    /// [`receive_packet_within`](Encoder::receive_packet_within).
    ///
    /// The packets are the ones [`receive_packet`](Encoder::receive_packet)
    /// returns, with the same bytes, order and timestamps, and the calls can
    /// be mixed. `Ok(None)` means the driver has announced no picture: with
    /// B-frames or lookahead it needs more frames first. With B-frames it is
    /// also the answer while only one frame has been sent, because the first
    /// decode timestamp depends on the second frame.
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, Encoder, Frame, Packet};
    /// # fn wait_until_just_before_the_next_frame() {}
    /// # fn send(_: Packet) {}
    /// # fn main() -> Result<(), rusty_nvenc::Error> {
    /// # let mut encoder = Encoder::new(&Config::h264(1280, 720))?;
    /// # let nv12 = vec![128u8; 1280 * 720 * 3 / 2];
    /// # for i in 0..60 {
    /// encoder.send_frame(&Frame::from_nv12(&nv12, 1280, 720, i)?)?;
    /// wait_until_just_before_the_next_frame();
    /// while let Some(packet) = encoder.receive_packet_now()? {
    ///     send(packet);
    /// }
    /// # }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// As [`receive_packet`](Encoder::receive_packet).
    pub fn receive_packet_now(&mut self) -> Result<Option<Packet>, Error> {
        self.next_packet(Take::Oldest(Duration::MAX), own_packet)
    }

    /// [`receive_packet_now`](Encoder::receive_packet_now), lending the packet
    /// to `f` as [`receive_packet_with`](Encoder::receive_packet_with) does.
    ///
    /// # Errors
    ///
    /// As [`receive_packet`](Encoder::receive_packet).
    pub fn receive_packet_now_with<R>(
        &mut self,
        f: impl FnOnce(crate::PacketRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        self.next_packet(Take::Oldest(Duration::MAX), |p, _| f(p))
    }

    /// [`receive_packet_now`](Encoder::receive_packet_now) that waits for the
    /// GPU for at most `limit`: `Ok(None)` if the picture is not finished by
    /// then. `Duration::ZERO` only looks.
    ///
    /// It needs [`Config::completion_events`] (Windows): the driver wakes the
    /// caller when the picture is done, so the packet goes out at that moment,
    /// and a caller who waits until its next frame is due needs no polling
    /// and is never late:
    ///
    /// ```no_run
    /// # use rusty_nvenc::{Config, Encoder, Frame, Packet};
    /// # use std::time::Duration;
    /// # fn until_the_next_frame() -> Duration { Duration::ZERO }
    /// # fn send(_: Packet) {}
    /// # fn main() -> Result<(), rusty_nvenc::Error> {
    /// # let nv12 = vec![128u8; 1280 * 720 * 3 / 2];
    /// let mut config = Config::h264(1280, 720);
    /// config.completion_events = true;
    /// let mut encoder = Encoder::new(&config)?;
    /// for i in 0..60 {
    ///     encoder.send_frame(&Frame::from_nv12(&nv12, 1280, 720, i)?)?;
    ///     while let Some(packet) = encoder.receive_packet_within(until_the_next_frame())? {
    ///         send(packet);
    ///     }
    /// }
    /// encoder.finish()?;
    /// while let Some(packet) = encoder.receive_packet()? {
    ///     send(packet);
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// `Ok(None)` comes at once, whatever `limit` is, when no picture is
    /// announced (all are out, or with B-frames the driver needs more frames),
    /// and with B-frames also while only one frame has been sent.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCall`] without [`Config::completion_events`], and those
    /// of [`receive_packet`](Encoder::receive_packet).
    pub fn receive_packet_within(&mut self, limit: Duration) -> Result<Option<Packet>, Error> {
        self.need_events()?;
        self.next_packet(Take::Oldest(limit), own_packet)
    }

    /// [`receive_packet_within`](Encoder::receive_packet_within), lending the
    /// packet to `f` as [`receive_packet_with`](Encoder::receive_packet_with)
    /// does.
    ///
    /// # Errors
    ///
    /// As [`receive_packet_within`](Encoder::receive_packet_within).
    pub fn receive_packet_within_with<R>(
        &mut self,
        limit: Duration,
        f: impl FnOnce(crate::PacketRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        self.need_events()?;
        self.next_packet(Take::Oldest(limit), |p, _| f(p))
    }

    fn need_events(&self) -> Result<(), Error> {
        if self.session().initialized()?.events {
            return Ok(());
        }
        Err(Error::InvalidCall {
            reason: "waiting with a limit needs `Config::completion_events`",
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
    /// so keep `f` short. If `f` panics the packet counts as taken: the
    /// surface comes back, and the encoder can be used further.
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
        self.next_packet(Take::Due, |p, _| f(p))
    }

    fn next_packet<R>(
        &mut self,
        take: Take,
        f: impl FnOnce(crate::PacketRef<'_>, &mut Vec<Vec<u8>>) -> R,
    ) -> Result<Option<R>, Error> {
        if let Some(kept) = self.kept.pop_front() {
            self.packets_out = self.packets_out.wrapping_add(1);
            let p = crate::PacketRef {
                data: &kept.data,
                pts: kept.pts,
                dts: kept.dts,
                duration: kept.duration,
                keyframe: kept.keyframe,
                picture_type: kept.picture_type,
                frame_index: kept.frame_index,
                average_qp: kept.average_qp,
            };
            return Ok(Some(f(p, &mut self.spare)));
        }
        // The newest announced pictures are the ones the GPU is still
        // encoding. Locking one of those blocks until it is done, and the
        // GPU then idles while the caller uploads the next frame; holding
        // `output_delay` of them back lets the two overlap. At the end of
        // the stream nothing newer is coming, so everything goes out.
        if take == Take::Due && !self.finished && self.ready.len() <= self.output_delay {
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
        let hdr = &mut self.hdr;
        let losses = &mut self.losses;
        let (sent, submitted) = (self.frames_sent, self.submitted);
        let mut out = None;
        let limit = match take {
            Take::Due => Duration::MAX,
            Take::Oldest(limit) => limit,
        };
        let packet = slot.output.lock(limit).and_then(|locked| {
            let Some(locked) = locked else {
                return Ok(None);
            };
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
            out = Some(frame_index);
            let keyframe = locked.picture_type == PictureType::Idr;
            if keyframe {
                losses.keyframe(submitted - u64::from(sent.wrapping_sub(frame_index)));
            }
            let data = match hdr {
                Some((units, with_hdr)) if keyframe => {
                    units.insert(locked.data(), with_hdr);
                    &with_hdr[..]
                }
                _ => locked.data(),
            };
            let p = crate::PacketRef {
                data,
                pts,
                dts: timestamps.next(),
                duration,
                keyframe,
                picture_type: locked.picture_type,
                frame_index,
                average_qp: locked.average_qp,
            };
            // A panic of the caller's goes on below, once the picture's input
            // has been given back.
            Ok(Some(catch_unwind(AssertUnwindSafe(|| f(p, spare)))))
        });
        if let Ok(None) = packet {
            // Still being encoded: it stays the oldest, and the driver's.
            self.ready.push_front(index);
            return Ok(None);
        }
        // If the lock failed the driver may still hold the surface: it stays
        // where it is, the slot stays out of use, and dropping the encoder
        // flushes before releasing it.
        self.release_input(index);
        if let Some(frame) = out {
            let waits = |s: &Slot<'_>| s.output.waits_for() == Some(frame);
            if let Some(earlier) = self.slots.iter().position(waits) {
                self.release_input(earlier);
            }
        }
        let packet = packet?;
        self.packets_out = self.packets_out.wrapping_add(1);
        match packet {
            Some(Err(panic)) => resume_unwind(panic),
            Some(Ok(returned)) => Ok(Some(returned)),
            None => Ok(None),
        }
    }

    /// Takes the surface of a slot whose output has been read back for the
    /// next frame, if the picture made from that surface is out too. With
    /// B-frames it may not be: the output of the second frame's slot is the
    /// P-frame after it, and the second frame is encoded after that. The slot
    /// then keeps the surface, and the caller's lease on it, until it is.
    fn release_input(&mut self, index: usize) {
        let slot = &mut self.slots[index];
        let Some(frame) = slot.output.waits_for() else {
            return;
        };
        if self.in_flight.iter().any(|f| f.0 == frame) {
            return;
        }
        match slot.output.take_input() {
            Some(surface) if surface.source().is_some() => {
                self.keep_registered(surface);
                self.free.push(index);
            }
            Some(surface) => {
                slot.idle = Some(surface);
                self.free.push(index);
            }
            None => {}
        }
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
    ///
    /// The call takes as long as the driver takes for the frames it holds.
    /// With [`Config::completion_events`] it also ends, with the device's
    /// error, when the device turns out to be lost ([`Error::D3d11`] on a
    /// Direct3D 11 device). Calling it again then goes on waiting; until it
    /// succeeds the encoder takes no more frames.
    pub fn finish(&mut self) -> Result<(), Error> {
        if self.finished {
            return Ok(());
        }
        // With nothing sent, or nothing since a `resize` emptied the encoder,
        // there is nothing to flush.
        let session = self.session();
        if self.frames_sent != 0 && (session.unflushed() || session.flush_owed()) {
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

/// The packet a caller owns: a copy of what the driver lends, in a buffer
/// that was handed back if there is one.
fn own_packet(p: crate::PacketRef<'_>, spare: &mut Vec<Vec<u8>>) -> Packet {
    Packet {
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
    }
}

/// Loads the driver. One that is too old is told which API version `config`
/// needs.
fn load_driver(config: &Config) -> Result<Arc<Driver>, Error> {
    match Driver::load() {
        Ok(driver) => Ok(Arc::new(driver)),
        Err(e) => Err(config.name_needed_api(e)),
    }
}

/// A wait policy other than the default must be the one the session's context
/// has: the context may be shared, so it is not changed.
fn check_wait(wanted: CudaWait, cuda: Option<&Arc<CudaContext>>) -> Result<(), Error> {
    if wanted == CudaWait::Auto {
        return Ok(());
    }
    let Some(cuda) = cuda else {
        return Err(Error::InvalidConfig {
            reason: "the CUDA wait policy is set, and the encoder does not run on CUDA",
        });
    };
    if cuda.wait_policy()? != wanted {
        return Err(Error::InvalidConfig {
            reason: "the session's CUDA context waits in another way: create it with that policy (CudaContext::create_with)",
        });
    }
    Ok(())
}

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

/// [`Error::UnsupportedConfig`] unless `codec` is among the codecs the GPU
/// lists.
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
        self.registered.clear();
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
