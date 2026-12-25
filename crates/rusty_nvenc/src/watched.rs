//! An encoder that cannot freeze its caller.
//!
//! Every driver call can block for as long as the driver likes: opening a
//! session, uploading, mapping, submitting, waiting for a picture, closing.
//! None of them can be interrupted. [`WatchedEncoder`] makes them all on a
//! thread of its own and gives each request a time limit, so the caller gets
//! [`Error::Timeout`] instead.

use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use crate::config::{sealed::Stored, Config, Frame, Packet, RateControl, Sample};
use crate::{Encoder, Error};

/// What the caller says about a frame besides its picture.
#[derive(Clone, Copy)]
struct Meta {
    pts: u64,
    duration: u64,
    force_keyframe: bool,
}

enum Job {
    /// A frame the worker owns, rows without padding: the caller's borrow
    /// ends when the call does, even if the driver has not answered by then.
    Frame(Stored, Meta),
    /// The same for a planar or BGRA frame.
    Host(Vec<u8>, crate::PixelFormat, Meta),
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    Texture(crate::D3d11Texture, Meta),
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    Cuda(OwnedCuda, Meta),
    Reconfigure(RateControl),
    Resize(u32, u32),
    InvalidateFrom(u32),
    RegistrationLimit(usize),
    ReleaseInputs,
    Finish,
    /// One of the encoder's receive calls.
    Receive(fn(&mut Encoder) -> Result<Option<Packet>, Error>),
    ReceiveWithin(Duration),
}

/// A [`CudaFrame`](crate::CudaFrame) the worker owns.
#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
struct OwnedCuda {
    picture: crate::CudaPicture,
    /// Read in place, with the caller's lease; `None` to copy.
    in_place: Option<Box<dyn Send>>,
}

struct Reply {
    result: Result<Option<Packet>, Error>,
    /// A resize's packets.
    drained: Vec<Packet>,
    /// The job's frame buffer, to be filled again.
    buffer: Option<Stored>,
}

/// An [`Encoder`] on a thread of its own, with a time limit on every call:
/// for programs that must go on when a driver does not, for example by
/// switching to a software encoder.
///
/// ```no_run
/// use std::time::Duration;
/// use rusty_nvenc::{Config, Error, Frame, WatchedEncoder};
///
/// # fn main() -> Result<(), Error> {
/// let (width, height) = (1280, 720);
/// let mut config = Config::h264(width, height);
/// config.b_frames = Some(0);
/// config.output_delay = Some(0);
/// let mut encoder = WatchedEncoder::new(&config, Duration::from_millis(500))?;
/// let nv12 = vec![128u8; (width * height * 3 / 2) as usize];
/// match encoder.encode(&Frame::from_nv12(&nv12, width, height, 0)?) {
///     Ok(packet) => drop(packet),
///     Err(e) if e.is_session_lost() => { /* drop it, try a new one later */ }
///     Err(_) => { /* Error::Timeout and the rest: go on in software */ }
/// }
/// # Ok(())
/// # }
/// ```
///
/// After a timeout the encoder is only good for dropping: every further call
/// returns [`Error::Timeout`] at once, and so does dropping it: the thread and
/// its session are left behind, and end by themselves if the driver ever
/// returns. Dropping a healthy encoder waits for its session to close, at most
/// for the limit.
///
/// What it costs: two thread switches per call, and a copy of each frame in
/// CPU memory, because the driver may still be reading when the call has
/// given up. Pictures already on the GPU, textures and CUDA memory, are not
/// copied by the CPU: give a CUDA picture an owner, which is then kept for as
/// long as the driver may read it.
pub struct WatchedEncoder {
    /// `None` once dropping has begun: the worker's loop ends with it.
    jobs: Option<Sender<Job>>,
    replies: Receiver<Reply>,
    limit: Duration,
    /// Set once: the worker owes a reply that nobody waits for any more.
    timed_out: bool,
    width: usize,
    height: usize,
    buffer: Option<Stored>,
    /// The packets the last resize returned.
    drained: Vec<Packet>,
}

impl WatchedEncoder {
    /// [`Encoder::new`] with a time limit, which then holds for every call.
    ///
    /// Leave room for a slow start: opening a session takes far longer than
    /// encoding a frame. [`set_limit`](Self::set_limit) can lower it after.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::new`].
    pub fn new(config: &Config, limit: Duration) -> Result<Self, Error> {
        config.validate()?;
        let config = config.clone();
        Self::spawn(config, limit, Encoder::new)
    }

    /// [`Encoder::with_d3d11`] with a time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::with_d3d11`].
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    pub fn with_d3d11(
        config: &Config,
        device: &crate::D3d11Device,
        limit: Duration,
    ) -> Result<Self, Error> {
        config.validate()?;
        let (config, device) = (config.clone(), device.clone());
        Self::spawn(config, limit, move |c| Encoder::with_d3d11(c, &device))
    }

    /// [`Encoder::with_cuda`] with a time limit.
    ///
    /// After a timeout the driver may still be using the context, and keeps
    /// its `Arc`. Do not destroy a context of your own then; giving it an
    /// owner in [`CudaContext::from_raw`](crate::CudaContext::from_raw) sees to
    /// that.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::with_cuda`].
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    pub fn with_cuda(
        config: &Config,
        context: &std::sync::Arc<crate::CudaContext>,
        limit: Duration,
    ) -> Result<Self, Error> {
        config.validate()?;
        let (config, context) = (config.clone(), std::sync::Arc::clone(context));
        Self::spawn(config, limit, move |c| Encoder::with_cuda(c, &context))
    }

    fn spawn(
        config: Config,
        limit: Duration,
        open: impl FnOnce(&Config) -> Result<Encoder, Error> + Send + 'static,
    ) -> Result<Self, Error> {
        let size = (config.width, config.height);
        let (jobs, inbox) = channel();
        let (outbox, replies) = channel();
        std::thread::Builder::new()
            .name(String::from("rusty_nvenc"))
            .spawn(move || work(&config, open, &inbox, outbox))
            .map_err(|_| Error::InvalidCall {
                reason: "the encoder's thread could not be started",
            })?;
        let mut this = Self {
            jobs: Some(jobs),
            replies,
            limit,
            timed_out: false,
            width: size.0 as usize,
            height: size.1 as usize,
            buffer: None,
            drained: Vec::new(),
        };
        // The first reply is the outcome of opening the session.
        this.wait()?;
        Ok(this)
    }

    /// Changes the time limit of the calls that follow.
    pub fn set_limit(&mut self, limit: Duration) {
        self.limit = limit;
    }

    fn wait(&mut self) -> Result<Option<Packet>, Error> {
        match self.replies.recv_timeout(self.limit) {
            Ok(reply) => {
                self.buffer = reply.buffer.or(self.buffer.take());
                self.drained = reply.drained;
                reply.result
            }
            Err(RecvTimeoutError::Timeout) => {
                self.timed_out = true;
                Err(Error::Timeout)
            }
            Err(RecvTimeoutError::Disconnected) => Err(Error::InvalidCall {
                reason: "the encoder's thread has ended",
            }),
        }
    }

    fn ask(&mut self, job: Job) -> Result<Option<Packet>, Error> {
        if self.timed_out {
            return Err(Error::Timeout);
        }
        // A send only fails if the worker is gone, which `wait` reports.
        let _ = self.jobs.as_ref().map(|jobs| jobs.send(job));
        self.wait()
    }

    /// [`Encoder::encode`] with the time limit. The frame is copied.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::encode`].
    pub fn encode<S: Sample>(&mut self, frame: &Frame<'_, S>) -> Result<Option<Packet>, Error> {
        if self.timed_out {
            return Err(Error::Timeout);
        }
        let mut samples = self.buffer.take().map(S::reuse).unwrap_or_default();
        samples.clear();
        samples.reserve(self.width * self.height * 3 / 2);
        for (plane, stride, rows) in [
            (frame.y, frame.y_stride, self.height),
            (frame.uv, frame.uv_stride, self.height / 2),
        ] {
            for row in 0..rows {
                let row = row
                    .checked_mul(stride)
                    .and_then(|at| plane.get(at..)?.get(..self.width))
                    .filter(|_| stride >= self.width);
                samples.extend_from_slice(row.ok_or(Error::InvalidFrame {
                    reason: "a plane is shorter than its stride, width and height need",
                })?);
            }
        }
        let meta = Meta {
            pts: frame.pts,
            duration: frame.duration,
            force_keyframe: frame.force_keyframe,
        };
        self.ask(Job::Frame(S::store(samples), meta))
    }

    /// [`Encoder::encode_host_frame`] with the time limit. The frame is
    /// copied.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::encode_host_frame`].
    pub fn encode_host_frame(
        &mut self,
        frame: &crate::HostFrame<'_>,
    ) -> Result<Option<Packet>, Error> {
        if self.timed_out {
            return Err(Error::Timeout);
        }
        let mut bytes: Vec<u8> = self
            .buffer
            .take()
            .map(crate::config::sealed::Sealed::reuse)
            .unwrap_or_default();
        bytes.clear();
        frame.pack(self.width as u32, self.height as u32, &mut bytes)?;
        let meta = Meta {
            pts: frame.pts,
            duration: frame.duration,
            force_keyframe: frame.force_keyframe,
        };
        self.ask(Job::Host(bytes, frame.format(), meta))
    }

    /// [`Encoder::encode_texture`] with the time limit. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::encode_texture`].
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    pub fn encode_texture(
        &mut self,
        frame: &crate::TextureFrame<'_>,
    ) -> Result<Option<Packet>, Error> {
        let meta = Meta {
            pts: frame.pts,
            duration: frame.duration,
            force_keyframe: frame.force_keyframe,
        };
        self.ask(Job::Texture(frame.texture.clone(), meta))
    }

    /// [`Encoder::encode_cuda`] with the time limit. The picture is copied on
    /// the GPU, not in CPU memory.
    ///
    /// After a timeout the driver may still be reading the picture. The worker
    /// keeps a clone of it until it is done: give the picture an owner.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], [`Error::InvalidCall`] for a frame with
    /// [`CudaFrame::after_stream`](crate::CudaFrame::after_stream) (the stream
    /// could be gone before the worker gets to it: wait for it first), and
    /// those of [`Encoder::encode_cuda`].
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    pub fn encode_cuda(&mut self, frame: &crate::CudaFrame<'_>) -> Result<Option<Packet>, Error> {
        self.ask_cuda(frame, None)
    }

    /// [`Encoder::encode_cuda_in_place`] with the time limit. After a timeout
    /// `lease` is kept until the driver has let go of the picture.
    ///
    /// # Errors
    ///
    /// As [`encode_cuda`](Self::encode_cuda), and those of
    /// [`Encoder::encode_cuda_in_place`].
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    pub fn encode_cuda_in_place(
        &mut self,
        frame: &crate::CudaFrame<'_>,
        lease: impl Send + 'static,
    ) -> Result<Option<Packet>, Error> {
        self.ask_cuda(frame, Some(Box::new(lease)))
    }

    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    ))]
    fn ask_cuda(
        &mut self,
        frame: &crate::CudaFrame<'_>,
        in_place: Option<Box<dyn Send>>,
    ) -> Result<Option<Packet>, Error> {
        if frame.after().is_some() {
            return Err(Error::InvalidCall {
                reason: "a watched encoder cannot wait for the caller's stream: synchronize it",
            });
        }
        let meta = Meta {
            pts: frame.pts,
            duration: frame.duration,
            force_keyframe: frame.force_keyframe,
        };
        let picture = frame.picture.clone();
        self.ask(Job::Cuda(OwnedCuda { picture, in_place }, meta))
    }

    /// [`Encoder::set_registration_limit`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::set_registration_limit`].
    pub fn set_registration_limit(&mut self, limit: usize) -> Result<(), Error> {
        self.ask(Job::RegistrationLimit(limit)).map(|_| ())
    }

    /// [`Encoder::release_inputs`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`].
    pub fn release_inputs(&mut self) -> Result<(), Error> {
        self.ask(Job::ReleaseInputs).map(|_| ())
    }

    /// [`Encoder::receive_packet`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::receive_packet`].
    pub fn receive_packet(&mut self) -> Result<Option<Packet>, Error> {
        self.ask(Job::Receive(Encoder::receive_packet))
    }

    /// [`Encoder::receive_packet_now`] with the time limit: waits for the
    /// oldest picture started, at most for the limit, instead of holding it
    /// back for [`Config::output_delay`].
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::receive_packet_now`].
    pub fn receive_packet_now(&mut self) -> Result<Option<Packet>, Error> {
        self.ask(Job::Receive(Encoder::receive_packet_now))
    }

    /// [`Encoder::receive_packet_within`]: waits for the picture for at most
    /// `wait`, then returns `Ok(None)`, and the encoder goes on. The time limit
    /// comes on top, for a driver that does not answer.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::receive_packet_within`].
    pub fn receive_packet_within(&mut self, wait: Duration) -> Result<Option<Packet>, Error> {
        let limit = self.limit;
        self.limit = limit.saturating_add(wait);
        let result = self.ask(Job::ReceiveWithin(wait));
        self.limit = limit;
        result
    }

    /// [`Encoder::finish`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::finish`].
    pub fn finish(&mut self) -> Result<(), Error> {
        self.ask(Job::Finish).map(|_| ())
    }

    /// [`Encoder::resize`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::resize`].
    pub fn resize(&mut self, width: u32, height: u32) -> Result<Vec<Packet>, Error> {
        self.ask(Job::Resize(width, height))?;
        self.width = width as usize;
        self.height = height as usize;
        Ok(core::mem::take(&mut self.drained))
    }

    /// [`Encoder::invalidate_from`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::invalidate_from`].
    pub fn invalidate_from(&mut self, frame_index: u32) -> Result<(), Error> {
        self.ask(Job::InvalidateFrom(frame_index)).map(|_| ())
    }

    /// [`Encoder::reconfigure`] with the time limit.
    ///
    /// # Errors
    ///
    /// [`Error::Timeout`], and those of [`Encoder::reconfigure`].
    pub fn reconfigure(&mut self, rate_control: RateControl) -> Result<(), Error> {
        self.ask(Job::Reconfigure(rate_control)).map(|_| ())
    }
}

impl Drop for WatchedEncoder {
    fn drop(&mut self) {
        // The worker leaves its loop, closes the session, and only then lets
        // go of its end of `replies`.
        self.jobs = None;
        if !self.timed_out {
            // Closing normally takes moments, and a caller may exit or open
            // the next session right after: wait for it, within the limit.
            while self.replies.recv_timeout(self.limit).is_ok() {}
        }
    }
}

impl core::fmt::Debug for WatchedEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WatchedEncoder")
            .field("limit", &self.limit)
            .field("timed_out", &self.timed_out)
            .finish_non_exhaustive()
    }
}

/// The worker thread: opens the encoder, answers one reply per job, closes.
fn work(
    config: &Config,
    open: impl FnOnce(&Config) -> Result<Encoder, Error>,
    inbox: &Receiver<Job>,
    outbox: Sender<Reply>,
) {
    let reply = |result, buffer| {
        let drained = Vec::new();
        drop(outbox.send(Reply {
            result,
            drained,
            buffer,
        }));
    };
    #[cfg(feature = "fault-injection")]
    if config.fault == Some(crate::config::Fault::StuckOpen) {
        stuck();
    }
    let mut encoder = match open(config) {
        Ok(encoder) => encoder,
        Err(e) => return reply(Err(e), None),
    };
    reply(Ok(None), None);
    #[cfg(feature = "fault-injection")]
    let mut frames = 0;
    for job in inbox {
        #[cfg(feature = "fault-injection")]
        if !matches!(
            job,
            Job::Reconfigure(_)
                | Job::Resize(..)
                | Job::InvalidateFrom(_)
                | Job::RegistrationLimit(_)
                | Job::ReleaseInputs
                | Job::Finish
                | Job::Receive(_)
                | Job::ReceiveWithin(_)
        ) {
            if config.fault == Some(crate::config::Fault::StuckEncode(frames)) {
                stuck();
            }
            frames += 1;
        }
        let (result, buffer) = match job {
            Job::Frame(stored, meta) => (encode_stored(&mut encoder, &stored, meta), Some(stored)),
            Job::Host(bytes, format, meta) => (
                encode_packed(&mut encoder, &bytes, format, meta),
                Some(Stored::Eight(bytes)),
            ),
            #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
            Job::Texture(texture, meta) => {
                let mut frame = crate::TextureFrame::new(&texture, meta.pts);
                frame.duration = meta.duration;
                frame.force_keyframe = meta.force_keyframe;
                (encoder.encode_texture(&frame), None)
            }
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "windows")
            ))]
            Job::Cuda(OwnedCuda { picture, in_place }, meta) => {
                let mut frame = crate::CudaFrame::new(&picture, meta.pts);
                frame.duration = meta.duration;
                frame.force_keyframe = meta.force_keyframe;
                let result = match in_place {
                    Some(lease) => encoder.encode_cuda_in_place(&frame, lease),
                    None => encoder.encode_cuda(&frame),
                };
                (result, None)
            }
            Job::RegistrationLimit(n) => (encoder.set_registration_limit(n).map(|()| None), None),
            Job::ReleaseInputs => {
                encoder.release_inputs();
                (Ok(None), None)
            }
            Job::Reconfigure(rc) => (encoder.reconfigure(rc).map(|()| None), None),
            Job::InvalidateFrom(index) => (encoder.invalidate_from(index).map(|()| None), None),
            Job::Resize(width, height) => {
                let (result, drained) = match encoder.resize(width, height) {
                    Ok(packets) => (Ok(None), packets),
                    Err(e) => (Err(e), Vec::new()),
                };
                drop(outbox.send(Reply {
                    result,
                    drained,
                    buffer: None,
                }));
                continue;
            }
            Job::Finish => (encoder.finish().map(|()| None), None),
            Job::Receive(receive) => (receive(&mut encoder), None),
            Job::ReceiveWithin(wait) => (encoder.receive_packet_within(wait), None),
        };
        reply(result, buffer);
    }
    // Before `outbox`, whose end tells `WatchedEncoder::drop` it is done.
    // (On targets without NVENC the encoder is a stand-in with nothing to
    // close.)
    #[allow(clippy::drop_non_drop)]
    drop(encoder);
    drop(outbox);
}

fn encode_stored(
    encoder: &mut Encoder,
    stored: &Stored,
    meta: Meta,
) -> Result<Option<Packet>, Error> {
    fn go<S: Sample>(
        encoder: &mut Encoder,
        samples: &[S],
        (width, height): (usize, usize),
        meta: Meta,
    ) -> Result<Option<Packet>, Error> {
        // `WatchedEncoder::encode` filled it: rows without padding.
        let (y, uv) = samples.split_at(width * height);
        encoder.encode(&Frame {
            y,
            y_stride: width,
            uv,
            uv_stride: width,
            pts: meta.pts,
            duration: meta.duration,
            force_keyframe: meta.force_keyframe,
        })
    }
    // The encoder's size, not the configuration's: a resize changes it, and
    // `WatchedEncoder::encode` packs frames of the new one.
    let size = (encoder.width() as usize, encoder.height() as usize);
    match stored {
        Stored::Eight(samples) => go(encoder, samples, size, meta),
        Stored::Ten(samples) => go(encoder, samples, size, meta),
    }
}

/// `WatchedEncoder::encode_host_frame` filled `bytes`.
fn encode_packed(
    encoder: &mut Encoder,
    bytes: &[u8],
    format: crate::PixelFormat,
    meta: Meta,
) -> Result<Option<Packet>, Error> {
    let (width, height) = (encoder.width(), encoder.height());
    let mut frame = crate::HostFrame::from_packed(format, bytes, width, height, meta.pts)?;
    frame.duration = meta.duration;
    frame.force_keyframe = meta.force_keyframe;
    encoder.encode_host_frame(&frame)
}

/// A driver call that never returns.
#[cfg(feature = "fault-injection")]
fn stuck() -> ! {
    loop {
        std::thread::park();
    }
}

#[cfg(all(test, feature = "fault-injection"))]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Needs no GPU: the open never gets as far as the driver.
    #[test]
    fn an_open_that_never_returns_times_out() {
        let mut config = Config::h264(1280, 720);
        config.fault = Some(crate::config::Fault::StuckOpen);
        let limit = Duration::from_millis(50);
        let start = Instant::now();
        let result = WatchedEncoder::new(&config, limit);
        assert!(matches!(result, Err(Error::Timeout)));
        drop(result);
        assert!(start.elapsed() >= limit);
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "dropping it waited"
        );
    }
}
