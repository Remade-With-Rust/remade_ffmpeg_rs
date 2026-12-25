//! The decoder: the driver's parser, the hardware decoder it drives, and the
//! queue of finished frames between them and the caller.
//!
//! # How a packet is decoded
//!
//! `cuvidParseVideoData` splits the packet into pictures and calls back,
//! synchronously and on the same thread: once per sequence
//! ([`State::sequence`]: make or reconfigure the hardware decoder), once per
//! picture in decode order ([`State::decode`]: start the hardware), and once
//! per picture in display order ([`State::display`]: put it in the queue).
//! The caller takes frames out of the queue afterwards.
//!
//! # Surfaces
//!
//! The parser numbers the hardware's surfaces and reuses a number as soon as
//! the picture in it is neither a reference nor waiting for its display
//! callback. It does not know about our queue. So before a picture is
//! decoded into a surface that still holds a queued frame, the frame is
//! copied to device memory of its own ([`State::vacate`]). A callback thus
//! never waits for the caller, and no queued frame is ever overwritten.
//!
//! A frame in a surface can only be read by the decoder that wrote it, at the
//! size that decoder had. So all of them are moved out before the decoder is
//! replaced or changes size; one that cannot be moved is lost, and says so
//! when it is received. As a backstop [`Hardware::map`] is told the geometry
//! a frame is expected to have and refuses any other.

use core::ffi::{c_int, c_ulong, c_void};
use core::mem::MaybeUninit;
use core::ptr::NonNull;
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::abi::{
    self, Zeroed, CUVIDAV1PICPARAMS, CUVIDEOFORMAT, CUVIDEOFORMATEX, CUVIDOPERATINGPOINTINFO,
    CUVIDPARSERDISPINFO, CUVIDPARSERPARAMS, CUVIDPICPARAMS, CUVIDSEIMESSAGEINFO,
    CUVIDSOURCEDATAPACKET, CUVIDVP8PICPARAMS, CUVIDVP9PICPARAMS,
};
use crate::av1::{from_annex_b, Av1Slots};
use crate::bitstream::{
    h264_is_idr, h264_slice_refusal, hevc_too_deep, vp8_key_size, vp9_frames, HevcTools, Vp9Frame,
};
use crate::config::MAX_SURFACES;
use crate::cuda::{CudaContext, Current, DeviceBuffer};
use crate::frame::Messages;
use crate::geometry::{restore_odd_size, video_format, Geometry};
use crate::hardware::{self, check, Hardware, Picture};
use crate::metadata::MOST_MESSAGES;
use crate::{
    Capabilities, ChromaFormat, Codec, Config, DecodeStatus, Driver, Error, Frame, FrameInfo,
    FrameRef, Metadata, PictureType, VideoFormat,
};

const OUTSIDE: Error = Error::InvalidStream {
    reason: "a picture to decode is outside the decoder's surfaces",
};

const DECODER_GONE: Error = Error::InvalidCall {
    reason: "the decoder this frame was in is gone",
};

impl Driver {
    /// What the GPU of `cuda` can decode.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCall`] for a bit depth below 8, [`Error::Nvdec`] or
    /// [`Error::Cuda`] if the driver call fails. A combination the GPU cannot
    /// decode is not an error: see [`Capabilities::supported`].
    pub fn capabilities(
        &self,
        cuda: &CudaContext,
        codec: Codec,
        chroma: ChromaFormat,
        bit_depth: u8,
    ) -> Result<Capabilities, Error> {
        let current = cuda.make_current()?;
        hardware::capabilities(self, current.proof(), codec, chroma, bit_depth)
    }
}

/// Where a finished frame waits.
enum Place {
    /// In the surface of [`State::hardware`] it was decoded into.
    Surface,
    /// In memory of its own, because the surface was needed again.
    Moved(Arc<Copied>),
    /// Nowhere: it could not be moved in time.
    Lost(Error),
}

/// A picture in device memory of its own.
struct Copied {
    buffer: DeviceBuffer,
    status: DecodeStatus,
}

/// What is known of a picture beside its samples.
#[derive(Clone)]
struct Carried {
    kind: PictureType,
    messages: Messages,
}

impl Default for Carried {
    fn default() -> Self {
        Self {
            kind: PictureType::Inter,
            messages: None,
        }
    }
}

/// [`Carried`] for every surface of a decoder.
type Surfaces = [Carried; MAX_SURFACES as usize];

/// A finished frame, in display order.
struct Queued {
    picture: Picture,
    carried: Carried,
    timestamp: i64,
    geometry: Geometry,
    place: Place,
}

impl Queued {
    fn info(&self, status: DecodeStatus) -> FrameInfo {
        FrameInfo {
            width: self.geometry.width,
            height: self.geometry.height,
            format: self.geometry.format,
            timestamp: self.timestamp,
            interlaced: !self.picture.progressive,
            top_field_first: self.picture.top_field_first,
            unpaired_field: self.picture.repeat < 0,
            repeat_fields: u8::try_from(self.picture.repeat).unwrap_or(0),
            picture_type: self.carried.kind,
            status,
        }
    }
}

/// Copies a finished picture, which has this geometry, to device memory of
/// its own.
fn copy_out(
    cuda: &Arc<CudaContext>,
    now: Current<'_>,
    hardware: &mut Hardware,
    picture: Picture,
    geometry: &Geometry,
    #[cfg(feature = "fault-injection")] fault: Option<crate::Fault>,
) -> Result<Arc<Copied>, Error> {
    #[cfg(feature = "fault-injection")]
    let other = geometry.resized((geometry.coded.0 + 2, geometry.coded.1));
    #[cfg(feature = "fault-injection")]
    let geometry = match fault {
        Some(crate::Fault::CopyFails) => &other,
        _ => geometry,
    };
    let mut buffer = cuda.alloc_pitched(now, geometry.row_bytes(), geometry.surface_rows())?;
    let mapped = hardware.map(now, picture, geometry)?;
    // SAFETY: a mapped frame is device memory of this context with
    // `surface_rows()` rows of at least `row_bytes()` bytes, `pitch` apart, by
    // the geometry of the decoder it is mapped from. `map` has checked that
    // this is `geometry`, and the pitch; the rows are what the decoder was
    // made or reconfigured with. The buffer has exactly that many rows of
    // that width.
    unsafe { buffer.fill_from_device(now, mapped.ptr, mapped.pitch) }?;
    let status = mapped.status(now, picture.index);
    mapped.unmap(now);
    Ok(Arc::new(Copied { buffer, status }))
}

/// Empties a list of messages into one of the right size. The list keeps its
/// buffer.
fn listed(messages: &mut Vec<Metadata>) -> Messages {
    (!messages.is_empty()).then(|| messages.drain(..).collect())
}

/// Puts the messages of a second field behind those of the first, and empties
/// their list.
fn join(first: &mut Messages, second: &mut Vec<Metadata>) {
    if second.is_empty() {
        return;
    }
    const TAKEN: Metadata = Metadata::ContentLight {
        max: 0,
        max_average: 0,
    };
    let mut list = first.take();
    let count = list.as_ref().map_or(0, |list| list.len());
    match list.as_mut().and_then(Arc::get_mut) {
        Some(own) => second.extend(own.iter_mut().map(|m| core::mem::replace(m, TAKEN))),
        // None, or a frame that is already queued has them too.
        None => second.extend(list.iter().flat_map(|m| m.iter().cloned())),
    }
    second.rotate_right(count);
    *first = listed(second);
}

/// The rows of a frame in device memory, all planes, if they are exactly those
/// of its packed copy: no plane has a row or a sample that is not shown.
fn rows_as_packed(info: &FrameInfo, luma_rows: usize, chroma_rows: usize) -> Option<usize> {
    let row = info.width as usize * info.format.bytes_per_sample();
    let same = row == info.stride()
        && luma_rows == info.height as usize
        && chroma_rows == info.chroma_rows();
    same.then(|| luma_rows + (info.format.planes() - 1) * chroma_rows)
}

/// The largest coded size to make a decoder for: `wanted`, but no side
/// smaller than the present size or larger than the GPU takes. That is the
/// present size alone if both sides together are more macroblocks than it
/// takes. A stream that grows beyond it gets a new decoder.
fn room(wanted: Option<(u32, u32)>, coded: (u32, u32), caps: &Capabilities) -> (u32, u32) {
    let Some((width, height)) = wanted else {
        return coded;
    };
    let room = (
        width.min(caps.max_size.0).max(coded.0),
        height.min(caps.max_size.1).max(coded.1),
    );
    match caps.refusal(room.0, room.1) {
        Some(_) => coded,
        None => room,
    }
}

/// The bit of a surface in a set of them; none if there is no such surface.
fn surface_bit(index: c_int) -> u32 {
    let index = u32::try_from(index).unwrap_or(u32::MAX);
    1u32.checked_shl(index).unwrap_or(0)
}

/// How a VP9 picture is read back: VP9 has no fields.
fn vp9_picture(index: c_int) -> Picture {
    Picture {
        index,
        progressive: true,
        top_field_first: false,
        repeat: 0,
    }
}

/// What this crate tracks of a VP9 stream, because the driver's parser drops
/// frames that only show an earlier picture again, and does not report every
/// change of size.
#[derive(Default)]
struct Vp9 {
    /// The picture in each reference slot.
    slots: [Option<Vp9Slot>; 8],
    /// The frame being parsed.
    current: Option<Vp9Current>,
    /// Why the frames since the last key frame cannot be decoded.
    refused: Option<Error>,
}

/// A picture in a VP9 reference slot. It can still be shown after the decoder
/// has changed size or been replaced, for which it needs the copy.
#[derive(Clone)]
struct Vp9Slot {
    /// The surface of the current decoder it is in, where later pictures can
    /// refer to it.
    surface: Option<c_int>,
    /// The decoder has not changed size since it wrote the picture. After
    /// that only the copy is shown, even if the size is the same again.
    unchanged: bool,
    geometry: Geometry,
    kind: PictureType,
    copy: Option<Arc<Copied>>,
}

impl Vp9 {
    /// Puts the picture just decoded into the slots `refresh` names. What was
    /// in its surface before is gone from the others: the parser no longer
    /// counts on it.
    fn store(&mut self, refresh: u8, surface: c_int, geometry: Geometry, kind: PictureType) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if refresh >> i & 1 == 1 {
                *slot = Some(Vp9Slot {
                    surface: Some(surface),
                    unchanged: true,
                    geometry,
                    kind,
                    copy: None,
                });
            } else if slot.as_ref().is_some_and(|s| s.surface == Some(surface)) {
                *slot = None;
            }
        }
    }

    /// Empties the slots `refresh` names.
    fn lose(&mut self, refresh: u8) {
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if refresh >> i & 1 == 1 {
                *slot = None;
            }
        }
    }
}

/// Timestamps of a codec for which this crate assigns them.
struct Clock {
    /// The packet's timestamp, until a frame has taken it.
    timestamp: Option<i64>,
    /// The timestamp of the next frame if its packet has none.
    next_timestamp: i64,
    /// From one frame to the next: see [`Clock::set_rate`].
    step: i64,
}

impl Default for Clock {
    fn default() -> Self {
        let mut clock = Self {
            timestamp: None,
            next_timestamp: 0,
            step: 0,
        };
        clock.set_rate(None);
        clock
    }
}

impl Clock {
    /// The timestamp of a frame that is shown now: the packet's for the first
    /// frame in it. Any other counts on from the last, as the driver's parser
    /// does for the other codecs. The parser cannot do it here: it does not
    /// see every frame of VP9, and carries something else for AV1.
    fn stamp(&mut self) -> i64 {
        let time = self.timestamp.take().unwrap_or(self.next_timestamp);
        self.next_timestamp = time.saturating_add(self.step);
        time
    }

    /// The frames that follow come at this rate.
    fn set_rate(&mut self, frame_rate: Option<(u32, u32)>) {
        // The parser's defaults: units of 100 ns, 30 frames per second.
        let (numerator, denominator) = frame_rate.unwrap_or((30, 1));
        self.step = 10_000_000 * i64::from(denominator) / i64::from(numerator).max(1);
    }
}

/// What came with an AV1 temporal unit. The parser is given `tag` for its
/// timestamp, and gives it back with the picture the unit shows, which may
/// have been decoded long before.
struct Av1Unit {
    tag: i64,
    timestamp: Option<i64>,
    messages: Messages,
}

/// Between the tags of two units: more than a frame's time in the parser's
/// units, which it adds for a second frame.
const TAG_STEP: i64 = 1 << 32;

/// The VP9 frame being parsed: see [`Vp9Frame::Coded`].
#[derive(Clone, Copy)]
struct Vp9Current {
    /// The slots it is written to, one bit each.
    refresh: u8,
    refs: Option<[usize; 3]>,
    size_from: Option<usize>,
    /// The parser has reported it and the hardware has taken it.
    decoded: bool,
}

/// The decoder of the sequence before.
struct Previous {
    hardware: Hardware,
    /// As [`State::decoded`].
    decoded: u32,
    carried: Surfaces,
}

/// Everything the callbacks touch. It lives in its own allocation, whose
/// address the driver's parser holds.
struct State {
    config: Config,
    /// The current sequence's decoder.
    hardware: Option<Hardware>,
    /// The surfaces it has decoded a picture into, one bit each.
    decoded: u32,
    /// The surfaces of pictures it should have decoded and did not.
    undecoded: u32,
    /// What is known of the pictures in the surfaces.
    carried: Surfaces,
    /// The messages of the picture the parser is about to report, and its
    /// surface.
    messages: (c_int, Vec<Metadata>),
    /// The stream does not have the operating point that was asked for.
    no_such_point: bool,
    /// What the GPU can do with the chroma format and bit depth it was last
    /// asked about.
    caps: Option<(ChromaFormat, u8, Capabilities)>,
    /// After some changes of format the parser reports the last pictures of
    /// the old sequence only once the new one has begun. There is none after a
    /// decoder has changed size in place: it no longer has those pictures.
    /// So a codec for which the parser does this must not change in place.
    previous: Option<Previous>,
    queue: VecDeque<Queued>,
    format: Option<VideoFormat>,
    /// Why the current sequence has no decoder.
    refused: Option<Error>,
    /// The parser has recognised something.
    recognised: bool,
    vp9: Vp9,
    /// The size of the last VP8 key frame.
    vp8_size: Option<(u32, u32)>,
    /// The AV1 units whose frames have not been shown.
    av1_units: VecDeque<Av1Unit>,
    /// VP9 and AV1.
    clock: Clock,
    /// The first error of the callbacks since the last packet.
    error: Option<Error>,
    /// Frames that had to be moved out of their surface.
    moved: u64,
    /// Pictures that were not decoded.
    failed: u64,
    #[cfg(feature = "fault-injection")]
    displayed: u32,
    #[cfg(feature = "fault-injection")]
    pictures: u32,
    cuda: Arc<CudaContext>,
    driver: Arc<Driver>,
}

impl State {
    /// A new sequence, or a change of format. Returns the number of decode
    /// surfaces the parser may use.
    fn sequence(
        &mut self,
        now: Current<'_>,
        raw: &CUVIDEOFORMAT,
        max: Option<(u32, u32)>,
    ) -> Result<c_int, Error> {
        self.recognised = true;
        let mut raw = *raw;
        if let Some(size) = self.vp8_size {
            restore_odd_size(&mut raw, size);
        }
        match self.prepare(now, &raw, max) {
            Ok(surfaces) => {
                self.refused = None;
                Ok(surfaces as c_int)
            }
            Err(e) => {
                // Nothing of this sequence can be decoded. The waiting frames
                // no longer need the decoder: `prepare` cannot fail before it
                // has moved them.
                self.retire();
                (self.decoded, self.undecoded) = (0, 0);
                self.set_format(None);
                self.refused = Some(e.clone());
                Err(e)
            }
        }
    }

    fn set_format(&mut self, format: Option<VideoFormat>) {
        self.format = format;
        self.clock.set_rate(format.and_then(|f| f.frame_rate));
    }

    fn prepare(
        &mut self,
        now: Current<'_>,
        raw: &CUVIDEOFORMAT,
        max: Option<(u32, u32)>,
    ) -> Result<u32, Error> {
        let codec = self.config.codec;
        if self.no_such_point {
            self.vacate(now, None);
            self.keep_slots(now);
            return Err(Error::InvalidConfig {
                reason: "the AV1 stream does not have `av1_operating_point`",
            });
        }
        let needed = u32::from(raw.min_num_decode_surfaces).max(1);
        let surfaces = (needed + self.config.extra_surfaces)
            .min(MAX_SURFACES)
            .max(needed);
        let parsed = Geometry::new(codec, raw);
        if let (Ok(geometry), Some(hardware)) = (&parsed, &self.hardware) {
            // More surfaces than the sequence asks for do no harm.
            if hardware.geometry() == geometry && hardware.surfaces() >= surfaces {
                let surfaces = hardware.surfaces();
                self.set_format(Some(video_format(codec, raw, geometry)));
                return Ok(surfaces);
            }
        }
        // From here on the surfaces go away or change size.
        self.vacate(now, None);
        self.keep_slots(now);
        let geometry = parsed?;
        let (width, height) = geometry.coded;
        let bit_depth = geometry.format.bit_depth();
        let caps = self.capabilities(now, geometry.chroma, bit_depth)?;
        let output = (!caps.outputs(geometry.format))
            .then_some("this GPU's decoder cannot write frames in the stream's format");
        if let Some(reason) = caps.refusal(width, height).or(output) {
            return Err(Error::UnsupportedStream {
                codec,
                chroma: geometry.chroma,
                bit_depth,
                width,
                height,
                reason,
            });
        }
        let in_place = matches!(codec, Codec::H264 | Codec::Hevc | Codec::Vp9 | Codec::Av1);
        let reused = match &mut self.hardware {
            // A refusal is not final: a new decoder may still do.
            Some(hardware) if in_place && hardware.can_become(&geometry) => {
                hardware.reconfigure(now, geometry, surfaces).is_ok()
            }
            _ => false,
        };
        if !reused {
            self.retire();
            // Only a decoder that changes in place ever uses more.
            let wanted = self.config.max_size.or(max).filter(|_| in_place);
            let room = room(wanted, geometry.coded, &caps);
            let create = || {
                let (driver, cuda) = (&self.driver, &self.cuda);
                Hardware::create(now, driver, cuda, codec, geometry, surfaces, room)
            };
            let created = create().or_else(|e| {
                // Perhaps there is no memory for both decoders.
                self.previous.take().map_or(Err(e), |_| create())
            });
            self.hardware = Some(created?);
        } else {
            self.previous = None;
            for slot in self.vp9.slots.iter_mut().flatten() {
                slot.unchanged = false;
            }
        }
        (self.decoded, self.undecoded) = (0, 0);
        self.set_format(Some(video_format(codec, raw, &geometry)));
        Ok(surfaces)
    }

    /// What the GPU can do with this codec. Asked once for a format, not at
    /// every change of size.
    fn capabilities(
        &mut self,
        now: Current<'_>,
        chroma: ChromaFormat,
        bit_depth: u8,
    ) -> Result<Capabilities, Error> {
        match self.caps {
            Some((c, b, caps)) if (c, b) == (chroma, bit_depth) => Ok(caps),
            _ => {
                let codec = self.config.codec;
                let caps = hardware::capabilities(&self.driver, now, codec, chroma, bit_depth)?;
                self.caps = Some((chroma, bit_depth, caps));
                Ok(caps)
            }
        }
    }

    /// Moves queued frames out of the decode surfaces: those in `index`, or
    /// all of them. Afterwards none is left there. A frame that cannot be
    /// moved is lost, rather than the picture that needs the surface, which
    /// others may refer to.
    #[inline]
    fn vacate(&mut self, now: Current<'_>, index: Option<c_int>) {
        if !self.queue.is_empty() {
            self.vacate_queue(now, index);
        }
    }

    fn vacate_queue(&mut self, now: Current<'_>, index: Option<c_int>) {
        for queued in &mut self.queue {
            if !matches!(queued.place, Place::Surface)
                || index.is_some_and(|i| i != queued.picture.index)
            {
                continue;
            }
            let copied = match &mut self.hardware {
                Some(hardware) => copy_out(
                    &self.cuda,
                    now,
                    hardware,
                    queued.picture,
                    &queued.geometry,
                    #[cfg(feature = "fault-injection")]
                    self.config.fault,
                ),
                None => Err(DECODER_GONE),
            };
            queued.place = match copied {
                Ok(copy) => {
                    self.moved += 1;
                    #[cfg(feature = "fault-injection")]
                    if self.config.fault == Some(crate::Fault::LeakMoved) && self.moved == 1 {
                        core::mem::forget(Arc::clone(&copy));
                    }
                    Place::Moved(copy)
                }
                Err(e) => Place::Lost(e),
            };
        }
    }

    /// Copies the pictures in the VP9 reference slots, before the decoder
    /// changes size or goes: they may still be shown. Those the current frame
    /// replaces are not needed again.
    fn keep_slots(&mut self, now: Current<'_>) {
        let Some(hardware) = &mut self.hardware else {
            return;
        };
        let replaced = self.vp9.current.map_or(0, |frame| frame.refresh);
        for i in 0..8 {
            let (before, rest) = self.vp9.slots.split_at_mut(i);
            let Some(slot) = &mut rest[0] else { continue };
            let (Some(surface), None) = (slot.surface, &slot.copy) else {
                continue;
            };
            if replaced >> i & 1 == 1 {
                continue;
            }
            // One picture is usually in several slots.
            let same = before.iter().flatten().find(|s| s.surface == slot.surface);
            slot.copy = match same.and_then(|s| s.copy.clone()) {
                Some(copy) => Some(copy),
                // Without a copy it can still be referred to, and `show_vp9`
                // says what is missing if it is ever to be shown.
                None if slot.unchanged => copy_out(
                    &self.cuda,
                    now,
                    hardware,
                    vp9_picture(surface),
                    &slot.geometry,
                    #[cfg(feature = "fault-injection")]
                    self.config.fault,
                )
                .ok(),
                None => None,
            };
        }
    }

    /// Puts the current decoder aside. Its surfaces are out of reach from
    /// here on.
    fn retire(&mut self) {
        if let Some(hardware) = self.hardware.take() {
            self.previous = Some(Previous {
                hardware,
                decoded: self.decoded,
                carried: core::mem::take(&mut self.carried),
            });
        }
        for slot in self.vp9.slots.iter_mut().flatten() {
            slot.surface = None;
        }
    }

    /// A picture to decode.
    ///
    /// # Safety
    ///
    /// `picture` must be the pointer the parser passed to its decode
    /// callback, and that callback must still be running.
    unsafe fn decode(
        &mut self,
        now: Current<'_>,
        picture: *mut CUVIDPICPARAMS,
    ) -> Result<c_int, Error> {
        if self.hardware.is_none() {
            return Err(self.refused.clone().unwrap_or(Error::InvalidStream {
                reason: "a picture came before any sequence header",
            }));
        }
        // SAFETY: by this function's contract the pointer is valid and
        // nothing writes the struct during the callback. Only plain integers
        // are read, for which every bit pattern is a value; `av1` is a
        // member of the union, which is as large as its largest member.
        let (index, without_grain) = unsafe {
            let index = (*picture).CurrPicIdx;
            let av1 = matches!(self.config.codec, Codec::Av1);
            // AV1 film grain: the decoder writes two surfaces, the picture
            // to show and the picture without grain, for reference.
            let without_grain = av1.then(|| (*picture).CodecSpecific.av1.decodePicIdx);
            (index, without_grain)
        };
        // SAFETY: passed on from this function's contract.
        let (kind, second_field) = unsafe { self.picture_type(picture) };
        // Whatever happens, the list is empty after this: it is this picture's
        // or nobody's.
        let new = &mut self.messages.1;
        if self.messages.0 != index {
            new.clear();
        }
        let i = usize::try_from(index).unwrap_or(usize::MAX);
        match self.carried.get_mut(i) {
            None => new.clear(),
            Some(carried) if second_field => join(&mut carried.messages, new),
            Some(carried) => {
                *carried = Carried {
                    kind,
                    messages: listed(new),
                }
            }
        }
        // Until it is decoded, no older picture may be shown in its place.
        let bit = surface_bit(index);
        self.decoded &= !bit;
        self.undecoded |= bit;
        match self.config.codec {
            // SAFETY: passed on from this function's contract.
            Codec::H264 => unsafe { self.check_h264(picture) }?,
            // SAFETY: passed on from this function's contract.
            Codec::Hevc => unsafe { self.check_hevc(picture) }?,
            Codec::Vp9 => {
                // SAFETY: as for `index` above.
                let size = unsafe {
                    let vp9 = &(*picture).CodecSpecific.vp9;
                    (vp9.width, vp9.height)
                };
                self.check_vp9(size)?;
            }
            _ => {}
        }
        if !self.hardware.as_ref().is_some_and(|h| h.has_surface(index)) {
            return Err(OUTSIDE);
        }
        #[cfg(feature = "fault-injection")]
        {
            self.pictures += 1;
            if self.config.fault == Some(crate::Fault::DecodeFails(self.pictures)) {
                return Err(Error::Nvdec {
                    call: "cuvidDecodePicture",
                    code: 999,
                });
            }
        }
        self.vacate(now, Some(index));
        if let Some(other) = without_grain.filter(|&i| i != index) {
            self.vacate(now, Some(other));
        }
        let hardware = self.hardware.as_mut().ok_or(OUTSIDE)?;
        if matches!(self.config.codec, Codec::Mpeg1 | Codec::Mpeg2) {
            // The parser rounds the width down, and the hardware would leave
            // out the last blocks of each row.
            let whole = |size: u32| size.div_ceil(16) as c_int;
            let (width, height) = hardware.geometry().coded;
            // SAFETY: by this function's contract the pointer is valid and
            // nothing else uses the struct during the callback, which passes
            // it on as `*mut`. Only plain integers are written.
            unsafe {
                (*picture).PicWidthInMbs = (*picture).PicWidthInMbs.max(whole(width));
                (*picture).FrameHeightInMbs = (*picture).FrameHeightInMbs.max(whole(height));
            }
        }
        // SAFETY: passed on from this function's contract.
        unsafe { hardware.decode(now, picture) }?;
        self.decoded |= bit;
        self.undecoded &= !bit;
        if let Some(current) = &mut self.vp9.current {
            current.decoded = true;
            let refresh = current.refresh;
            let geometry = *hardware.geometry();
            self.vp9.store(refresh, index, geometry, kind);
        }
        Ok(1)
    }

    fn carried_in(&self, index: c_int) -> Carried {
        let i = usize::try_from(index).unwrap_or(usize::MAX);
        self.carried.get(i).cloned().unwrap_or_default()
    }

    /// How a picture was coded, and whether it is the second field of one.
    ///
    /// # Safety
    ///
    /// As [`State::decode`].
    unsafe fn picture_type(&self, picture: *mut CUVIDPICPARAMS) -> (PictureType, bool) {
        // SAFETY: by this function's contract the pointer is valid and nothing
        // writes the struct during the callback. Only plain integers and
        // pointers are read, for which every bit pattern is a value, and of
        // the union the member of this codec.
        let (key, intra, second_field) = unsafe {
            let p = &(*picture);
            let specific = &p.CodecSpecific;
            let key = match self.config.codec {
                Codec::H264 => {
                    let slice = p.nNumSlices > 0
                        && !p.pSliceDataOffsets.is_null()
                        && !p.pBitstreamData.is_null();
                    // SAFETY: the parser gives `nBitstreamDataLen` bytes and
                    // `nNumSlices` offsets, at least one here, behind these
                    // non-null pointers, valid until its callback returns.
                    slice && {
                        let len = p.nBitstreamDataLen as usize;
                        let data = core::slice::from_raw_parts(p.pBitstreamData, len);
                        data.get(*p.pSliceDataOffsets as usize..)
                            .is_some_and(h264_is_idr)
                    }
                }
                Codec::Hevc => specific.hevc.IrapPicFlag != 0,
                Codec::Vp8 => {
                    CUVIDVP8PICPARAMS::frame_type.extract(specific.vp8.wFrameTagFlags.into()) == 0
                }
                Codec::Vp9 => {
                    CUVIDVP9PICPARAMS::frameType.extract(specific.vp9.bitfields1.into()) == 0
                }
                Codec::Av1 => CUVIDAV1PICPARAMS::frame_type.extract(specific.av1.bitfields2) == 0,
                _ => false,
            };
            (key, p.intra_pic_flag != 0, p.second_field != 0)
        };
        let kind = match (key, intra) {
            (true, _) => PictureType::Key,
            (_, true) => PictureType::Intra,
            _ => PictureType::Inter,
        };
        (kind, second_field)
    }

    /// Refuses what the hardware would decode as something else.
    ///
    /// # Safety
    ///
    /// As [`State::decode`], for an H.264 stream.
    unsafe fn check_h264(&self, picture: *mut CUVIDPICPARAMS) -> Result<(), Error> {
        // SAFETY: by this function's contract the pointer is valid during the
        // callback and `h264` is the union's member in use; only plain
        // integers and pointers are read.
        let (groups, data, len, offsets, slices) = unsafe {
            (
                (*picture).CodecSpecific.h264.num_slice_groups_minus1,
                (*picture).pBitstreamData,
                (*picture).nBitstreamDataLen as usize,
                (*picture).pSliceDataOffsets,
                (*picture).nNumSlices as usize,
            )
        };
        let mut reason =
            (groups > 0).then_some("H.264 slice groups (Baseline FMO) are not supported");
        if reason.is_none() && !data.is_null() && !offsets.is_null() {
            // SAFETY: the parser gives `nBitstreamDataLen` bytes and
            // `nNumSlices` offsets into them behind these non-null pointers,
            // valid and unwritten until its callback returns.
            let (data, offsets) = unsafe {
                (
                    core::slice::from_raw_parts(data, len),
                    core::slice::from_raw_parts(offsets, slices),
                )
            };
            reason = offsets
                .iter()
                .find_map(|&at| h264_slice_refusal(data.get(at as usize..)?));
        }
        let (Some(reason), Some(hardware)) = (reason, &self.hardware) else {
            return Ok(());
        };
        Err(self.unsupported(hardware.geometry(), reason))
    }

    /// Refuses the tools of the highest profiles that the driver accepts and
    /// the hardware does not decode: see [`HevcTools::refusal`].
    ///
    /// # Safety
    ///
    /// As [`State::decode`], for an HEVC stream.
    unsafe fn check_hevc(&self, picture: *mut CUVIDPICPARAMS) -> Result<(), Error> {
        // SAFETY: by this function's contract the pointer is valid during the
        // callback and `hevc` is the union's member in use; only plain
        // integers are read.
        let tools = unsafe {
            let hevc = &(*picture).CodecSpecific.hevc;
            HevcTools {
                bypass_alignment: hevc.cabac_bypass_alignment_enabled_flag != 0,
                extended_precision: hevc.extended_precision_processing_flag != 0,
                tiles_and_wavefronts: hevc.tiles_enabled_flag != 0
                    && hevc.entropy_coding_sync_enabled_flag != 0,
                bit_depth: 8 + hevc.bit_depth_luma_minus8.max(hevc.bit_depth_chroma_minus8),
            }
        };
        match (tools.refusal(), &self.hardware) {
            (Some(reason), Some(hardware)) => Err(self.unsupported(hardware.geometry(), reason)),
            _ => Ok(()),
        }
    }

    fn unsupported(&self, geometry: &Geometry, reason: &'static str) -> Error {
        Error::UnsupportedStream {
            codec: self.config.codec,
            chroma: geometry.chroma,
            bit_depth: geometry.format.bit_depth(),
            width: geometry.coded.0,
            height: geometry.coded.1,
            reason,
        }
    }

    /// Refuses a VP9 picture whose references are not all in the decoder, or
    /// whose size is not the decoder's.
    fn check_vp9(&self, size: (u32, u32)) -> Result<(), Error> {
        let Some(hardware) = &self.hardware else {
            return Ok(());
        };
        let Some(current) = self.vp9.current else {
            return Ok(());
        };
        const GREW: &str = "the stream grew without a key frame: set `Config::max_size`";
        let now = *hardware.geometry();
        let slots = &self.vp9.slots;
        for i in current.refs.into_iter().flatten() {
            match &slots[i] {
                None => {
                    return Err(Error::InvalidStream {
                        reason: "a VP9 picture refers to pictures that are gone: they were lost \
                                 or could not be decoded",
                    })
                }
                Some(slot) if slot.surface.is_none() => {
                    return Err(self.unsupported(&now.resized(size), GREW))
                }
                Some(_) => {}
            }
        }
        let source = current.size_from.and_then(|i| slots[i].as_ref());
        if let Some(slot) = source.filter(|slot| slot.geometry.coded != size) {
            return Err(self.unsupported(
                &slot.geometry,
                "VP9 spatial layers that take their size from a reference of another size are not \
                 supported",
            ));
        }
        if size != now.coded {
            // Never seen: the parser announces every other change of size.
            return Err(self.unsupported(
                &now.resized(size),
                "the driver did not announce the size of a VP9 picture",
            ));
        }
        Ok(())
    }

    /// Queues the picture in a VP9 reference slot once more.
    fn show_vp9(&mut self, slot: usize) -> Result<(), Error> {
        let Some(shown) = self.vp9.slots.get(slot).cloned().flatten() else {
            return Err(self.refused.clone().unwrap_or(Error::InvalidStream {
                reason: "a VP9 frame shows a picture that is not there",
            }));
        };
        let current = self.hardware.as_ref().map(Hardware::geometry);
        let (index, place) = match (shown.copy, shown.surface) {
            (Some(copy), _) => (0, Place::Moved(copy)),
            // Still in the decoder that wrote it, as it was written.
            (None, Some(index)) if shown.unchanged && current == Some(&shown.geometry) => {
                (index, Place::Surface)
            }
            _ => {
                return Err(Error::InvalidStream {
                    reason: "a VP9 frame shows a picture from before a change of size, of which \
                             no copy could be made",
                })
            }
        };
        let timestamp = self.clock.stamp();
        self.queue.push_back(Queued {
            picture: vp9_picture(index),
            // The parser reports no messages for VP9.
            carried: Carried {
                kind: shown.kind,
                messages: None,
            },
            timestamp,
            geometry: shown.geometry,
            place,
        });
        Ok(())
    }

    /// A picture is due for display.
    fn display(&mut self, now: Current<'_>, info: &CUVIDPARSERDISPINFO) -> Result<c_int, Error> {
        #[cfg(feature = "fault-injection")]
        {
            self.displayed += 1;
            match self.config.fault {
                Some(crate::Fault::DropFrame) if self.displayed == 3 => return Ok(1),
                Some(crate::Fault::Panic) if self.displayed == 3 => panic!("injected fault"),
                _ => {}
            }
        }
        let picture = Picture {
            index: info.picture_index,
            progressive: info.progressive_frame != 0,
            top_field_first: info.top_field_first != 0,
            repeat: info.repeat_first_field,
        };
        let mut messages = None;
        let timestamp = match self.config.codec {
            Codec::Vp9 => self.clock.stamp(),
            Codec::Av1 => {
                let tag = info.timestamp - info.timestamp.rem_euclid(TAG_STEP);
                while self.av1_units.front().is_some_and(|unit| unit.tag < tag) {
                    self.av1_units.pop_front();
                }
                self.clock.timestamp = None;
                if let Some(unit) = self.av1_units.front_mut().filter(|unit| unit.tag == tag) {
                    self.clock.timestamp = unit.timestamp.take();
                    messages.clone_from(&unit.messages);
                }
                self.clock.stamp()
            }
            _ => info.timestamp,
        };
        let bit = surface_bit(info.picture_index);
        let i = info.picture_index;
        let (geometry, place, mut carried) = if self.undecoded & bit != 0 {
            return Err(Error::InvalidStream {
                reason: "a picture to show could not be decoded",
            });
        } else if self.decoded & bit != 0 {
            let hardware = self.hardware.as_ref().ok_or(Error::InvalidStream {
                reason: "a picture to show came before any sequence header",
            })?;
            // The old sequence is over.
            self.previous = None;
            (*hardware.geometry(), Place::Surface, self.carried_in(i))
        } else if let Some(old) = &mut self.previous {
            if old.decoded & bit == 0 {
                return Err(Error::InvalidStream {
                    reason: "a picture to show could not be decoded",
                });
            }
            let geometry = *old.hardware.geometry();
            // One of 32: `old.decoded` has its bit.
            let carried = old.carried[i as usize].clone();
            let copied = copy_out(
                &self.cuda,
                now,
                &mut old.hardware,
                picture,
                &geometry,
                #[cfg(feature = "fault-injection")]
                self.config.fault,
            );
            (
                geometry,
                copied.map_or_else(Place::Lost, Place::Moved),
                carried,
            )
        } else {
            return Err(self.refused.clone().unwrap_or(Error::InvalidStream {
                reason: "a picture to show was never decoded",
            }));
        };
        if messages.is_some() {
            carried.messages = messages;
        }
        self.queue.push_back(Queued {
            picture,
            carried,
            timestamp,
            geometry,
            place,
        });
        Ok(1)
    }
}

/// Runs a callback's work on the [`State`] behind `user`: catches a panic
/// before it can unwind into the driver, and records the first error. Returns
/// 0, the parser's word for failure, on either.
///
/// # Safety
///
/// `user` must be the `pUserData` of the running parser, and nothing else may
/// hold a reference to the `State` it points to. The decoder's context must be
/// current on this thread.
unsafe fn callback(
    user: *mut c_void,
    work: impl FnOnce(&mut State, Current<'_>) -> Result<c_int, Error>,
) -> c_int {
    // SAFETY: `pUserData` is the `State` allocation of a live `Decoder`. The
    // parser calls back only from inside `cuvidParseVideoData`, during which
    // `Decoder::parse` holds no reference to the state, and one callback at
    // a time; so this is the only reference.
    let state = unsafe { &mut *user.cast::<State>() };
    // SAFETY: by this function's contract it is current, and stays so: a guard
    // made meanwhile pops what it pushed.
    let now = unsafe { Current::assume() };
    #[cfg(feature = "fault-injection")]
    if !state.cuda.is_current() {
        state.error.get_or_insert(Error::InvalidCall {
            reason: "the CUDA context is not current in a callback",
        });
        return 0;
    }
    let error = match catch_unwind(AssertUnwindSafe(|| work(state, now))) {
        Ok(Ok(value)) => return value,
        Ok(Err(e)) => e,
        Err(payload) => {
            // Dropping a panic's payload can run foreign code that panics
            // again, with nothing left to catch it.
            core::mem::forget(payload);
            Error::CallbackPanic
        }
    };
    state.error.get_or_insert(error);
    0
}

/// `PFNVIDSEQUENCECALLBACK`.
unsafe extern "system" fn on_sequence(user: *mut c_void, format: *mut CUVIDEOFORMAT) -> c_int {
    let work = |state: &mut State, now: Current<'_>| {
        // SAFETY: the parser passes a pointer to a format that is valid for
        // the whole callback, or null (checked by `as_ref`).
        let raw = unsafe { format.as_ref() }.ok_or(Error::InvalidStream {
            reason: "the parser reported no format",
        })?;
        let extended = core::mem::size_of::<abi::CUVIDAV1SEQHDR>() as u32;
        let max = if state.config.codec == Codec::Av1 && raw.seqhdr_data_length >= extended {
            // SAFETY: for AV1 the parser's struct is a `CUVIDEOFORMATEX`,
            // whose first member is the `CUVIDEOFORMAT` seen here; the
            // driver says so by the length of the data after it. `av1` is
            // plain integers.
            let header = unsafe { &(*format.cast::<CUVIDEOFORMATEX>()).seqhdr.av1 };
            Some((header.max_width, header.max_height))
        } else {
            None
        };
        state.sequence(now, raw, max)
    };
    // SAFETY: called by the parser with its `pUserData`, inside `Decoder::parse`,
    // which has made the context current on this thread.
    unsafe { callback(user, work) }
}

/// `PFNVIDDECODECALLBACK`.
unsafe extern "system" fn on_decode(user: *mut c_void, picture: *mut CUVIDPICPARAMS) -> c_int {
    let work = |state: &mut State, now: Current<'_>| {
        if picture.is_null() {
            return Err(Error::InvalidStream {
                reason: "the parser reported no picture",
            });
        }
        // Until it is decoded. A panic counts too.
        state.failed += 1;
        // SAFETY: the parser's own non-null pointer, inside its callback.
        let answer = unsafe { state.decode(now, picture) }?;
        state.failed -= 1;
        Ok(answer)
    };
    // SAFETY: called by the parser with its `pUserData`, inside `Decoder::parse`,
    // which has made the context current on this thread.
    unsafe { callback(user, work) }
}

/// `PFNVIDDISPLAYCALLBACK`.
unsafe extern "system" fn on_display(user: *mut c_void, info: *mut CUVIDPARSERDISPINFO) -> c_int {
    let work = |state: &mut State, now: Current<'_>| {
        // SAFETY: the parser passes a pointer that is valid for the whole
        // callback, or null at the end of the stream.
        match unsafe { info.as_ref() } {
            Some(info) => state.display(now, info),
            None => Ok(1),
        }
    };
    // SAFETY: called by the parser with its `pUserData`, inside `Decoder::parse`,
    // which has made the context current on this thread.
    unsafe { callback(user, work) }
}

/// `PFNVIDOPPOINTCALLBACK`: which layers of an AV1 stream to decode.
unsafe extern "system" fn on_operating_point(
    user: *mut c_void,
    info: *mut CUVIDOPERATINGPOINTINFO,
) -> c_int {
    let work = |state: &mut State, _now: Current<'_>| {
        // SAFETY: the parser passes a pointer that is valid for the whole
        // callback, or null. `av1` is plain integers and the member in use:
        // the callback is set for AV1 only.
        let count = unsafe { info.as_ref().map(|info| info.info.av1.operating_points_cnt) };
        let point = state.config.av1_operating_point;
        // A stream without scalability has one point, however it is counted.
        state.no_such_point = point > 0 && point >= count.unwrap_or(0);
        let all_layers = c_int::from(state.config.av1_all_layers) << 10;
        Ok(c_int::from(point) | all_layers)
    };
    // SAFETY: called by the parser with its `pUserData`, inside `Decoder::parse`,
    // which has made the context current on this thread. If this panics, 0
    // stands for the first operating point, and the packet is an error.
    unsafe { callback(user, work) }
}

/// `PFNVIDSEIMSGCALLBACK`.
unsafe extern "system" fn on_messages(user: *mut c_void, info: *mut CUVIDSEIMESSAGEINFO) -> c_int {
    let work = |state: &mut State, _now: Current<'_>| {
        // SAFETY: the parser passes a pointer that is valid for the whole
        // callback, or null.
        let Some(info) = (unsafe { info.as_ref() }) else {
            return Ok(1);
        };
        // NVIDIA's header: "Called when all SEI messages are parsed for
        // particular frame". So this call has all of them, and what is left
        // here belongs to a picture that was never decoded. (`decode` takes
        // the messages of a first field before those of the second come.)
        let index = info.picIdx as c_int;
        state.messages.0 = index;
        state.messages.1.clear();
        if state.refused.is_some() {
            // Its pictures are not decoded.
            return Ok(1);
        }
        if info.pSEIData.is_null() || info.pSEIMessage.is_null() {
            return Ok(1);
        }
        // SAFETY: the parser gives `sei_message_count` descriptions behind
        // this non-null pointer, valid and unwritten during the callback.
        let messages = unsafe {
            core::slice::from_raw_parts(info.pSEIMessage, info.sei_message_count as usize)
        };
        let mut at = 0usize;
        for message in messages {
            let size = message.sei_message_size as usize;
            // SAFETY: the payloads lie one after the other behind this
            // non-null pointer, each as long as its description says.
            let payload =
                unsafe { core::slice::from_raw_parts(info.pSEIData.cast::<u8>().add(at), size) };
            let kind = message.sei_message_type;
            if state.messages.1.len() < MOST_MESSAGES {
                Metadata::read(state.config.codec, kind, payload, &mut state.messages.1);
            }
            at += size;
        }
        Ok(1)
    };
    // SAFETY: called by the parser with its `pUserData`, inside `Decoder::parse`,
    // which has made the context current on this thread.
    unsafe { callback(user, work) }
}

/// A hardware video decoder.
///
/// Send packets with [`Decoder::send_packet`]; after each, take the finished
/// frames with [`Decoder::receive_frame`] until it returns `None`. At the end
/// of the stream call [`Decoder::finish`] and take the rest. Frames come out
/// in display order, cropped to the stream's display area.
///
/// It is `Send` but not `Sync`: any thread may use it, one at a time.
pub struct Decoder {
    /// The driver's `CUvideoparser`.
    parser: NonNull<c_void>,
    /// Owned; made by `Box::into_raw`, freed in `drop`. It is a raw pointer
    /// because the parser holds the same address: a `Box` would claim to be
    /// the only one.
    state: NonNull<State>,
    /// The reused buffer of [`Decoder::receive_frame_with`]: as large as the
    /// largest frame so far.
    host: Vec<u8>,
    /// The reference slots of an AV1 stream.
    av1: Av1Slots,
    /// The reused buffer for a rewritten Annex B packet.
    obus: Vec<u8>,
    /// The parser has been given something.
    sent: bool,
    finished: bool,
    driver: Arc<Driver>,
    cuda: Arc<CudaContext>,
}

// SAFETY: a `Decoder` owns its parser, its state and the hardware decoder in
// it. The driver lets a decoder and a parser be used from any thread, one
// call at a time, with the context current: every method takes `&mut self` to
// reach them and makes the context current itself. The rest of the state is
// ordinary owned data and `Arc`s of `Send + Sync` types.
unsafe impl Send for Decoder {}

impl Decoder {
    /// Loads the driver, creates a CUDA context on [`Config::device`] and
    /// opens a decoder. The hardware decoder itself is made when the stream's
    /// first sequence header arrives.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`]; [`Error::NoDriver`], [`Error::NoCuda`],
    /// [`Error::MissingSymbol`], [`Error::DriverTooOld`] when the driver is
    /// missing or too old; [`Error::Cuda`], [`Error::Nvdec`] when it fails.
    pub fn new(config: &Config) -> Result<Self, Error> {
        config.validate()?;
        let driver = Arc::new(Driver::load()?);
        let cuda = Arc::new(CudaContext::create_waiting(config.device, config.wait)?);
        Self::with_device(driver, cuda, config)
    }

    /// Opens a decoder on a driver and a context that are already there, and
    /// may be shared with other decoders.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`]; [`Error::Cuda`], [`Error::Nvdec`] when the
    /// driver fails. [`CudaContext::create`] has checked its version.
    pub fn with_device(
        driver: Arc<Driver>,
        cuda: Arc<CudaContext>,
        config: &Config,
    ) -> Result<Self, Error> {
        config.validate()?;
        let state = Box::new(State {
            config: config.clone(),
            hardware: None,
            decoded: 0,
            undecoded: 0,
            carried: Surfaces::default(),
            messages: (0, Vec::new()),
            no_such_point: false,
            caps: None,
            previous: None,
            queue: VecDeque::new(),
            format: None,
            refused: None,
            recognised: false,
            vp9: Vp9::default(),
            vp8_size: None,
            av1_units: VecDeque::new(),
            clock: Clock::default(),
            error: None,
            moved: 0,
            failed: 0,
            #[cfg(feature = "fault-injection")]
            displayed: 0,
            #[cfg(feature = "fault-injection")]
            pictures: 0,
            cuda: Arc::clone(&cuda),
            driver: Arc::clone(&driver),
        });
        let state = NonNull::from(Box::leak(state));

        let mut params = CUVIDPARSERPARAMS::ZERO;
        params.CodecType = config.codec.to_abi();
        // The sequence callback's answer replaces this.
        params.ulMaxNumDecodeSurfaces = 1;
        // VP9 is never out of order, and `send_vp9` relies on every picture
        // being shown at once.
        params.ulMaxDisplayDelay = u32::from(!config.low_delay && config.codec != Codec::Vp9);
        params.pUserData = state.as_ptr().cast();
        params.pfnSequenceCallback = Some(on_sequence);
        params.pfnDecodePicture = Some(on_decode);
        params.pfnDisplayPicture = Some(on_display);
        if config.codec == Codec::Av1 {
            params.pfnGetOperatingPoint = Some(on_operating_point);
        }
        if matches!(config.codec, Codec::H264 | Codec::Hevc | Codec::Mpeg2) {
            params.pfnGetSEIMsg = Some(on_messages);
        }
        let mut parser = core::ptr::null_mut();
        // SAFETY: `params` is a live struct with the C layout (proven in
        // `abi::layout`), every field set or zero, which the driver copies.
        // `pUserData` points to the state, which lives until after the parser
        // is destroyed (`drop`). The callbacks have the header's signatures
        // and never unwind. The function writes one handle through a pointer
        // to a live local.
        let created = check("cuvidCreateVideoParser", unsafe {
            (driver.functions().create_video_parser)(&mut parser, &mut params)
        });
        let parser = created.and_then(|()| {
            NonNull::new(parser).ok_or(Error::Nvdec {
                call: "cuvidCreateVideoParser",
                // CUDA_ERROR_UNKNOWN: success with no parser.
                code: 999,
            })
        });
        match parser {
            Ok(parser) => Ok(Self {
                parser,
                state,
                host: Vec::new(),
                av1: Av1Slots::new(config.av1_operating_point),
                obus: Vec::new(),
                sent: false,
                finished: false,
                driver,
                cuda,
            }),
            Err(e) => {
                // SAFETY: from `Box::leak` above, and no parser holds it.
                drop(unsafe { Box::from_raw(state.as_ptr()) });
                Err(e)
            }
        }
    }

    fn state(&self) -> &State {
        // SAFETY: the state is live until `drop`, and only written through
        // `&mut self` (the callbacks run inside `parse`, which takes it).
        unsafe { self.state.as_ref() }
    }

    fn state_mut(&mut self) -> &mut State {
        // SAFETY: the state is live until `drop`. `&mut self` rules out any
        // other reference from this type, and the parser uses its pointer
        // only inside `parse`, which holds no reference meanwhile.
        unsafe { self.state.as_mut() }
    }

    /// Hands one packet to the driver's parser.
    fn parse(&mut self, packet: &mut CUVIDSOURCEDATAPACKET) -> Result<(), Error> {
        self.state_mut().error = None;
        let current = self.cuda.make_current()?;
        // SAFETY: a live parser, and a live struct with the C layout (proven
        // in `abi::layout`) whose payload the caller keeps borrowed for the
        // whole call; the driver keeps neither. The callbacks it runs
        // meanwhile, on this thread and with the context current, reach the
        // state through the pointer the parser was given; no reference to the
        // state exists here (the one above has ended).
        let code =
            unsafe { (self.driver.functions().parse_video_data)(self.parser.as_ptr(), packet) };
        drop(current);
        // A callback's own error says more than the parser's code for it.
        match self.state_mut().error.take() {
            Some(e) => Err(e),
            None => check("cuvidParseVideoData", code),
        }
    }

    /// Sends one packet of the stream.
    ///
    /// H.264 and HEVC are Annex B byte streams; a packet may be cut anywhere
    /// unless [`Config::low_delay`] is on. A VP9 packet is one frame or
    /// superframe, an AV1 packet one temporal unit. `timestamp` is carried to
    /// the frame that starts in the packet, in any unit; without one the
    /// driver counts on from the last frame, in units of 100 ns.
    ///
    /// # Errors
    ///
    /// - [`Error::QueueFull`]: receive frames first, then send the same
    ///   packet again; it was not consumed.
    /// - [`Error::UnsupportedStream`]: this GPU or crate cannot decode it.
    /// - [`Error::InvalidStream`], [`Error::Nvdec`]: the packet is damaged.
    ///   Not all damage is noticed: see [`DecodeStatus`].
    ///   The rest of the packet is lost; later packets may be sent.
    /// - [`Error::InvalidCall`]: after [`Decoder::finish`].
    pub fn send_packet(&mut self, data: &[u8], timestamp: Option<i64>) -> Result<(), Error> {
        if self.finished {
            return Err(Error::InvalidCall {
                reason: "a packet was sent after the end of the stream",
            });
        }
        let state = self.state();
        if state.queue.len() >= state.config.queue_limit {
            return Err(Error::QueueFull);
        }
        if data.is_empty() {
            return Ok(());
        }
        let (codec, low_delay) = (state.config.codec, state.config.low_delay);
        match codec {
            Codec::Vp9 => self.send_vp9(data, timestamp),
            Codec::Av1 if state.config.av1_annex_b => {
                let mut obus = core::mem::take(&mut self.obus);
                let sent = match from_annex_b(data, &mut obus) {
                    Some(()) => self.send_av1(&obus, timestamp, low_delay),
                    None => Err(Error::InvalidStream {
                        reason: "a packet is not one AV1 temporal unit in the format of Annex B",
                    }),
                };
                self.obus = obus;
                sent
            }
            Codec::Av1 => self.send_av1(data, timestamp, low_delay),
            // Nothing in the data says where a frame ends, and a packet is one.
            Codec::Vp8 => self.send_vp8(data, timestamp),
            _ => self.send(data, timestamp, low_delay),
        }
    }

    fn send_vp8(&mut self, data: &[u8], timestamp: Option<i64>) -> Result<(), Error> {
        if let Some(size) = vp8_key_size(data) {
            let even = |(width, height): (u32, u32)| (width & !1, height & !1);
            // To the parser, which rounds sizes, this is no change: it would
            // not report it. After the end of a stream it does.
            let hidden = |old| old != size && even(old) == even(size);
            if self.state().vp8_size.is_some_and(hidden) {
                self.end()?;
            }
            self.state_mut().vp8_size = Some(size);
        }
        self.send(data, timestamp, true)
    }

    fn send_av1(&mut self, data: &[u8], timestamp: Option<i64>, whole: bool) -> Result<(), Error> {
        let messages = match self.av1.accept(data) {
            Ok(true) => self.av1.messages(data),
            Ok(false) => Vec::new(),
            Err((reason, pictures)) => {
                let state = self.state_mut();
                state.failed += pictures;
                let refused = state.refused.clone();
                return Err(refused.unwrap_or(Error::InvalidStream { reason }));
            }
        };
        let units = &mut self.state_mut().av1_units;
        let tag = units.back().map_or(TAG_STEP, |unit| unit.tag + TAG_STEP);
        units.push_back(Av1Unit {
            tag,
            timestamp,
            messages: (!messages.is_empty()).then(|| messages.into()),
        });
        // Units that show nothing, being damaged, leave theirs behind.
        if units.len() > 256 {
            units.pop_front();
        }
        let sent = self.send(data, Some(tag), whole);
        if sent.is_err() {
            self.av1.forget();
        }
        sent
    }

    /// Takes a VP9 packet apart. The parser drops frames that show an earlier
    /// picture again, and everything that shares a superframe with one.
    fn send_vp9(&mut self, data: &[u8], timestamp: Option<i64>) -> Result<(), Error> {
        let mut failed = Ok(());
        self.state_mut().clock.timestamp = timestamp;
        for frame in vp9_frames(data) {
            let parsed = Vp9Frame::parse(frame);
            let counted = self.state().failed;
            if failed.is_ok() {
                failed = self.send_vp9_frame(frame, parsed, timestamp);
                if failed.is_ok() {
                    continue;
                }
            }
            // It was not decoded, nor is anything after it in the packet: the
            // pictures they should have replaced must not be used for them.
            let missed = match parsed {
                Some(Vp9Frame::ShowExisting(_)) => 0,
                Some(Vp9Frame::Coded { refresh, .. }) => refresh,
                // Any slot may have been meant.
                Some(Vp9Frame::NotYuv420 { .. }) | None => 0xff,
            };
            let state = self.state_mut();
            state.vp9.lose(missed);
            // The callback has counted those it was called for.
            if !matches!(parsed, Some(Vp9Frame::ShowExisting(_)) | None) && state.failed == counted
            {
                state.failed += 1;
            }
        }
        failed
    }

    fn send_vp9_frame(
        &mut self,
        frame: &[u8],
        parsed: Option<Vp9Frame>,
        timestamp: Option<i64>,
    ) -> Result<(), Error> {
        let state = self.state_mut();
        if let Some(Vp9Frame::Coded { key: true, .. }) = parsed {
            state.vp9.refused = None;
        } else if let (Some(_), Some(e)) = (&parsed, &state.vp9.refused) {
            return Err(e.clone());
        }
        match parsed {
            None => Err(Error::InvalidStream {
                reason: "a packet is not a VP9 frame",
            }),
            Some(Vp9Frame::ShowExisting(slot)) => state.show_vp9(slot),
            Some(Vp9Frame::Coded {
                refresh,
                refs,
                size_from,
                ..
            }) => {
                state.vp9.current = Some(Vp9Current {
                    refresh,
                    refs,
                    size_from,
                    decoded: false,
                });
                let sent = self.send(frame, timestamp, true);
                let current = self.state_mut().vp9.current.take();
                sent?;
                match current {
                    Some(Vp9Current { decoded: false, .. }) => Err(Error::InvalidStream {
                        reason: "the driver's parser found no picture in a VP9 frame",
                    }),
                    _ => Ok(()),
                }
            }
            Some(Vp9Frame::NotYuv420 {
                bit_depth,
                subsampling,
                width,
                height,
            }) => {
                // The parser would ignore it without a word.
                state.recognised = true;
                let refused = Error::UnsupportedStream {
                    codec: Codec::Vp9,
                    chroma: match subsampling {
                        (false, false) => ChromaFormat::Yuv444,
                        // 4:4:0 has as much chroma as 4:2:2.
                        _ => ChromaFormat::Yuv422,
                    },
                    bit_depth,
                    width,
                    height,
                    reason: "VP9 is supported in 4:2:0 only",
                };
                state.vp9.refused = Some(refused.clone());
                Err(refused)
            }
        }
    }

    /// Sends bytes to the parser. `whole`: they are exactly one picture.
    fn send(&mut self, data: &[u8], timestamp: Option<i64>, whole: bool) -> Result<(), Error> {
        self.sent = true;
        let mut flags = 0;
        if whole {
            flags |= abi::CUVID_PKT_ENDOFPICTURE;
        }
        if timestamp.is_some() {
            flags |= abi::CUVID_PKT_TIMESTAMP;
        }
        let mut packet = CUVIDSOURCEDATAPACKET::ZERO;
        packet.flags = c_ulong::from(flags as u8);
        packet.payload_size = c_ulong::try_from(data.len()).map_err(|_| Error::InvalidCall {
            reason: "a packet is 4 GiB or larger",
        })?;
        packet.payload = data.as_ptr();
        packet.timestamp = timestamp.unwrap_or(0);
        self.parse(&mut packet)?;
        if self.state().config.codec == Codec::Hevc && !self.state().recognised {
            self.name_deep_hevc(data);
        }
        // After a refused sequence the parser skips pictures silently.
        match &self.state().refused {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// The driver's parser passes over HEVC of more than 12 bits without a
    /// word: refuses it in its place.
    fn name_deep_hevc(&mut self, data: &[u8]) {
        let Some((chroma, bit_depth, width, height)) = hevc_too_deep(data) else {
            return;
        };
        let state = self.state_mut();
        state.recognised = true;
        state.refused = Some(Error::UnsupportedStream {
            codec: Codec::Hevc,
            chroma: match chroma {
                0 => ChromaFormat::Monochrome,
                1 => ChromaFormat::Yuv420,
                2 => ChromaFormat::Yuv422,
                _ => ChromaFormat::Yuv444,
            },
            bit_depth,
            width,
            height,
            reason: "HEVC of more than 12 bits is not supported",
        });
    }

    /// Marks the end of the stream: every remaining frame becomes available.
    /// Calling it again does nothing.
    ///
    /// # Errors
    ///
    /// As [`Decoder::send_packet`], except that it never answers
    /// [`Error::QueueFull`]. The remaining frames can be received either way.
    pub fn finish(&mut self) -> Result<(), Error> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        self.end()?;
        if self.sent && !self.state().recognised {
            return Err(Error::InvalidStream {
                reason: "the driver's parser recognised nothing in the stream: it is damaged, of \
                         another codec, or of a profile the driver does not know",
            });
        }
        Ok(())
    }

    /// Has the parser hand over all it holds, as at the end of a stream.
    fn end(&mut self) -> Result<(), Error> {
        let mut packet = CUVIDSOURCEDATAPACKET::ZERO;
        packet.flags = c_ulong::from(abi::CUVID_PKT_ENDOFSTREAM as u8);
        self.parse(&mut packet)
    }

    /// Takes the next frame in display order, as a copy in host memory.
    ///
    /// `None` means that more packets are needed, or, after
    /// [`Decoder::finish`], that the stream is done.
    ///
    /// # Errors
    ///
    /// [`Error::Nvdec`] or [`Error::Cuda`] if reading the frame back fails.
    /// That frame is lost.
    pub fn receive_frame(&mut self) -> Result<Option<Frame>, Error> {
        self.receive(true, |frame, now| frame.owned(now))?
            .transpose()
    }

    /// Takes the next frame in display order and lends it to `f`, in a host
    /// buffer the decoder reuses. No memory is allocated per frame.
    ///
    /// # Errors
    ///
    /// As [`Decoder::receive_frame`].
    pub fn receive_frame_with<R>(
        &mut self,
        f: impl FnOnce(FrameRef<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        let mut host = core::mem::take(&mut self.host);
        let info = self.receive(true, |frame, now| {
            let len = frame.info.byte_len();
            if host.len() < len {
                // Free the old one first: nothing in it is needed.
                drop(core::mem::take(&mut host));
                host = vec![0; len];
            }
            let messages = frame.messages.clone();
            // The padding of an odd width is written too: the frame before
            // may have had samples there.
            frame
                .copy_into(now, &mut host[..len], true)
                .map(|()| (frame.info, messages))
        });
        // Put the buffer back before `f` runs, which may panic.
        self.host = host;
        match info?.transpose()? {
            Some((info, messages)) => {
                let messages = messages.as_deref().unwrap_or(&[]);
                let data = &self.host[..info.byte_len()];
                Ok(Some(f(FrameRef::new(info, data, messages))))
            }
            None => Ok(None),
        }
    }

    /// Takes the next frame in display order and lends it to `f` where it is,
    /// in GPU memory, without copying it.
    ///
    /// While `f` runs the CUDA context is current on this thread, and on no
    /// other. `f` may lend the frame to other threads: its methods work there,
    /// but a CUDA call of the caller's own must make the context current
    /// first.
    ///
    /// The memory is the driver's and is taken back when `f` returns: work
    /// queued on it (a copy on a CUDA stream, an encode) must be finished by
    /// then.
    ///
    /// This crate's own copies run on the context's default stream. Use that
    /// stream first, or synchronise the context, before reading the frame on a
    /// stream of your own: the order is not proven otherwise.
    ///
    /// # Errors
    ///
    /// As [`Decoder::receive_frame`].
    pub fn receive_gpu_frame_with<R>(
        &mut self,
        f: impl FnOnce(&GpuFrame<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        self.receive(false, |frame, _| f(frame))
    }

    /// Takes the next frame and lends it to `f`. `own`: `f` is this crate's
    /// and leaves the context current. A caller's might not.
    #[inline(always)]
    fn receive<R>(
        &mut self,
        own: bool,
        f: impl FnOnce(&GpuFrame<'_>, Current<'_>) -> R,
    ) -> Result<Option<R>, Error> {
        let cuda = &self.cuda;
        // SAFETY: as in `state_mut`; `&mut self` is held for as long.
        let state = unsafe { self.state.as_mut() };
        let Some(queued) = state.queue.pop_front() else {
            return Ok(None);
        };
        let current = cuda.make_current()?;
        let now = current.proof();
        let frame = |ptr, pitch, status| GpuFrame {
            info: queued.info(status),
            messages: &queued.carried.messages,
            ptr,
            pitch,
            luma_rows: queued.geometry.target().1 as usize,
            chroma_rows: queued.geometry.chroma_rows(),
            #[cfg(feature = "fault-injection")]
            fault: None,
            cuda,
        };
        match &queued.place {
            Place::Lost(e) => Err(e.clone()),
            Place::Moved(copy) => {
                let (ptr, pitch) = (copy.buffer.device_ptr(), copy.buffer.pitch());
                Ok(Some(f(&frame(ptr, pitch, copy.status), now)))
            }
            Place::Surface => {
                #[cfg(feature = "fault-injection")]
                let fault = state.config.fault;
                let hardware = state.hardware.as_mut().ok_or(DECODER_GONE)?;
                let mapped = hardware.map(now, queued.picture, &queued.geometry)?;
                let status = mapped.status(now, queued.picture.index);
                #[cfg_attr(not(feature = "fault-injection"), allow(unused_mut))]
                let mut frame = frame(mapped.ptr, mapped.pitch, status);
                #[cfg(feature = "fault-injection")]
                {
                    frame.fault = fault;
                }
                // `mapped` unmaps the frame when it drops, after `f`, also
                // if `f` panics.
                let result = f(&frame, now);
                if own {
                    mapped.unmap(now);
                }
                Ok(Some(result))
            }
        }
    }

    /// What the stream's headers say, once the first have been parsed. It
    /// changes with the stream; frames still waiting may be of the format
    /// before.
    #[must_use]
    pub fn format(&self) -> Option<&VideoFormat> {
        self.state().format.as_ref()
    }

    /// Finished frames waiting to be received.
    #[must_use]
    pub fn queued_frames(&self) -> usize {
        self.state().queue.len()
    }

    /// How many frames had to be copied within the GPU because their decode
    /// surface was needed again before they were received. If it keeps
    /// growing, send smaller packets, receive more often, or raise
    /// [`Config::extra_surfaces`].
    #[must_use]
    pub fn moved_frames(&self) -> u64 {
        self.state().moved
    }

    /// How many pictures were found and then not decoded. One packet can
    /// complete several, and [`Decoder::send_packet`] reports only the first
    /// error. Pictures the driver's parser skips are not in here: those too
    /// damaged for it, and, except in VP9, those of a sequence that is refused
    /// as a whole.
    #[must_use]
    pub fn failed_pictures(&self) -> u64 {
        self.state().failed
    }

    /// The CUDA context the decoder runs in.
    #[must_use]
    pub fn cuda(&self) -> &Arc<CudaContext> {
        &self.cuda
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        {
            let _current = self.cuda.make_current();
            // SAFETY: the parser came from `cuvidCreateVideoParser` and is
            // destroyed only here. The state its callbacks use is still
            // there, and no reference to it is live.
            unsafe {
                (self.driver.functions().destroy_video_parser)(self.parser.as_ptr());
            }
        }
        // SAFETY: from `Box::leak` in `with_device`, freed only here, and the
        // parser that held a copy of the pointer is gone. This also destroys
        // the hardware decoder and frees the queued frames, while the context
        // and the library (fields of `self` and of the state) are alive.
        drop(unsafe { Box::from_raw(self.state.as_ptr()) });
    }
}

impl core::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decoder")
            .field("config", &self.state().config)
            .field("queued_frames", &self.queued_frames())
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

/// A decoded frame in GPU memory, lent by
/// [`Decoder::receive_gpu_frame_with`].
///
/// Its planes are those of [`FrameInfo::format`]. [`GpuFrame::plane_ptr`]
/// gives their CUDA device addresses (`CUdeviceptr`) in [`GpuFrame::cuda`]'s
/// context; all have rows [`GpuFrame::pitch`] bytes apart.
pub struct GpuFrame<'a> {
    info: FrameInfo,
    messages: &'a Messages,
    ptr: u64,
    pitch: usize,
    luma_rows: usize,
    /// Of each chroma plane, as in the surface.
    chroma_rows: usize,
    #[cfg(feature = "fault-injection")]
    fault: Option<crate::Fault>,
    cuda: &'a Arc<CudaContext>,
}

impl GpuFrame<'_> {
    /// Size, format and timing.
    #[must_use]
    pub fn info(&self) -> &FrameInfo {
        &self.info
    }

    /// The messages the stream carries with this picture (HDR, captions, time
    /// codes), in its order.
    #[must_use]
    pub fn metadata(&self) -> &[Metadata] {
        self.messages.as_deref().unwrap_or(&[])
    }

    /// The device address of the luma plane, which is the start of the
    /// surface.
    #[must_use]
    pub fn luma_ptr(&self) -> u64 {
        self.ptr
    }

    /// The device address of the first chroma plane: the interleaved one, or
    /// the U plane.
    #[must_use]
    pub fn chroma_ptr(&self) -> u64 {
        self.ptr + (self.pitch * self.luma_rows) as u64
    }

    /// The device address of a plane, luma being 0. `None` from
    /// [`PixelFormat::planes`](crate::PixelFormat::planes) on. The planes
    /// follow each other directly, an odd height being rounded up.
    #[must_use]
    pub fn plane_ptr(&self, index: usize) -> Option<u64> {
        let rows = match index {
            0 => 0,
            _ if index < self.info.format.planes() => {
                self.luma_rows + (index - 1) * self.chroma_rows
            }
            _ => return None,
        };
        Some(self.ptr + (self.pitch * rows) as u64)
    }

    /// Bytes between rows, in every plane.
    #[must_use]
    pub fn pitch(&self) -> usize {
        self.pitch
    }

    /// The CUDA context the memory belongs to. While the frame is lent it is
    /// current on the thread that runs the closure, and on no other.
    #[must_use]
    pub fn cuda(&self) -> &Arc<CudaContext> {
        self.cuda
    }

    /// An owned copy in host memory.
    ///
    /// # Errors
    ///
    /// [`Error::Cuda`] if the copy fails.
    pub fn to_host(&self) -> Result<Frame, Error> {
        let current = self.cuda.make_current()?;
        self.owned(current.proof())
    }

    fn owned(&self, now: Current<'_>) -> Result<Frame, Error> {
        let len = self.info.byte_len();
        let mut data = Vec::with_capacity(len);
        self.copy_packed(now, &mut data.spare_capacity_mut()[..len], true)?;
        // SAFETY: the capacity is at least `len`, and `copy_packed` has
        // written that many bytes, the padding included.
        unsafe { data.set_len(len) };
        Ok(Frame {
            info: self.info,
            data,
            metadata: self.messages.clone(),
        })
    }

    /// Copies the frame into `data`, tightly packed: [`FrameInfo::stride`]
    /// bytes per row, the planes directly after each other. `data` must hold
    /// [`FrameInfo::byte_len`] bytes. With interleaved chroma and an odd width
    /// the last sample of each luma row is padding and is not written.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidCall`] if `data` is too short, [`Error::Cuda`] if the
    /// copy fails.
    pub fn copy_to_host(&self, data: &mut [u8]) -> Result<(), Error> {
        let data = data
            .get_mut(..self.info.byte_len())
            .ok_or(Error::InvalidCall {
                reason: "the destination is too small for the frame",
            })?;
        let current = self.cuda.make_current()?;
        self.copy_into(current.proof(), data, false)
    }

    /// [`GpuFrame::copy_packed`] into memory that is initialised.
    fn copy_into(&self, now: Current<'_>, data: &mut [u8], pad: bool) -> Result<(), Error> {
        let data: *mut [u8] = data;
        // SAFETY: the same bytes, still borrowed, as a type of the same layout.
        // `copy_packed` only ever writes initialised bytes into them.
        self.copy_packed(now, unsafe { &mut *(data as *mut [MaybeUninit<u8>]) }, pad)
    }

    /// Copies the frame into `data`, which has [`FrameInfo::byte_len`] bytes,
    /// and with `pad` writes zeros into the padding of an odd width. If it
    /// succeeds every byte is initialised, except, without `pad`, the padding.
    fn copy_packed(
        &self,
        now: Current<'_>,
        data: &mut [MaybeUninit<u8>],
        pad: bool,
    ) -> Result<(), Error> {
        let info = &self.info;
        let (stride, height) = (info.stride(), info.height as usize);
        #[cfg_attr(not(feature = "fault-injection"), allow(unused_mut))]
        let (mut luma_ptr, mut pitch) = (self.ptr, self.pitch);
        #[cfg(feature = "fault-injection")]
        match self.fault {
            Some(crate::Fault::WrongPitch) => pitch = stride,
            Some(crate::Fault::WrongCrop) => luma_ptr += self.pitch as u64,
            _ => {}
        }
        #[cfg(feature = "fault-injection")]
        let sound = self.fault.is_none();
        #[cfg(not(feature = "fault-injection"))]
        let sound = true;
        // The planes follow each other in both places: one copy does.
        if let Some(rows) = rows_as_packed(info, self.luma_rows, self.chroma_rows) {
            if sound {
                // SAFETY: as below, for all rows of the surface at once.
                return unsafe {
                    self.cuda
                        .copy_to_host(now, luma_ptr, pitch, data, stride, stride, rows)
                };
            }
        }
        let luma_bytes = info.width as usize * info.format.bytes_per_sample();
        let (luma, mut chroma) = data.split_at_mut(stride * height);
        // SAFETY: the surface is live device memory of `self.cuda` while the
        // frame is lent: `luma_rows` (at least `height`) luma rows and then
        // `chroma_rows` (at least `info.chroma_rows()`) for each chroma plane,
        // `self.pitch` bytes apart, each at least `stride` bytes wide. For a mapped frame `Hardware::map` has checked
        // that the decoder has this frame's geometry now, and the pitch
        // against its width; a moved frame's buffer was allocated by it. The
        // injected faults stay inside it: a smaller pitch reads less, and one
        // row further down the last luma row read is the first chroma row.
        unsafe {
            self.cuda
                .copy_to_host(now, luma_ptr, pitch, luma, stride, luma_bytes, height)?;
        }
        if pad && luma_bytes < stride {
            for row in luma.chunks_exact_mut(stride) {
                row[luma_bytes..].fill(MaybeUninit::new(0));
            }
        }
        let rows = info.chroma_rows();
        for plane in (1..info.format.planes()).filter_map(|i| self.plane_ptr(i)) {
            let (this, rest) = chroma.split_at_mut(stride * rows);
            // SAFETY: as above.
            unsafe {
                self.cuda
                    .copy_to_host(now, plane, pitch, this, stride, stride, rows)?;
            }
            chroma = rest;
        }
        Ok(())
    }
}

impl core::fmt::Debug for GpuFrame<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GpuFrame")
            .field("info", &self.info)
            .field("pitch", &self.pitch)
            .finish_non_exhaustive()
    }
}

/// The callbacks, called as the parser calls them, over a driver that is a few
/// functions in this file. No GPU and no NVIDIA library.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{
        cudaVideoChromaFormat, cudaVideoChromaFormat_420, cudaVideoChromaFormat_422,
        cudaVideoChromaFormat_444, CUresult, CUSEIMESSAGE, CUVIDDECODECAPS, CUVIDDECODECREATEINFO,
        CUVIDGETDECODESTATUS, CUVIDPROCPARAMS, CUVIDRECONFIGUREDECODERINFO,
    };
    use crate::cuda::fake;
    use crate::loader::Functions;
    use crate::PixelFormat;
    use core::ffi::c_uint;
    use std::cell::{Cell, RefCell};

    thread_local! {
        /// The largest size the last decoder on this thread was made for.
        static ROOM: Cell<(c_ulong, c_ulong)> = const { Cell::new((0, 0)) };
        /// How often the driver was asked for capabilities.
        static ASKED: Cell<u32> = const { Cell::new(0) };
        /// How often a decoder was reconfigured.
        static CHANGED: Cell<u32> = const { Cell::new(0) };
        /// The frames that are mapped.
        static MAPPED: Cell<i32> = const { Cell::new(0) };
        /// For each packet the parser was given, whether it ends the stream.
        static SENT: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
    }

    /// As an RTX 4060 answers for MPEG-4, but half as wide in 4:4:4.
    unsafe extern "system" fn caps(caps: *mut CUVIDDECODECAPS) -> CUresult {
        ASKED.set(ASKED.get() + 1);
        // SAFETY: called by `capabilities`, with a pointer to a live local.
        let caps = unsafe { &mut *caps };
        if caps.nBitDepthMinus8 == 4 {
            return 999;
        }
        (caps.bIsSupported, caps.nNumNVDECs, caps.nOutputFormatMask) = (1, 1, 15);
        (caps.nMinWidth, caps.nMinHeight) = (48, 16);
        (caps.nMaxWidth, caps.nMaxHeight, caps.nMaxMBCount) = (2048, 2048, 8192);
        if caps.eChromaFormat == cudaVideoChromaFormat_444 {
            caps.nMaxWidth = 1024;
        }
        0
    }
    unsafe extern "system" fn create(
        handle: *mut *mut c_void,
        info: *mut CUVIDDECODECREATEINFO,
    ) -> CUresult {
        // SAFETY: called by `Hardware::create`, with pointers to live locals.
        let info = unsafe {
            *handle = NonNull::dangling().as_ptr();
            &*info
        };
        ROOM.set((info.ulMaxWidth, info.ulMaxHeight));
        0
    }
    unsafe extern "system" fn destroy(_: *mut c_void) -> CUresult {
        0
    }
    unsafe extern "system" fn decode(_: *mut c_void, _: *mut CUVIDPICPARAMS) -> CUresult {
        0
    }
    unsafe extern "system" fn status(
        _: *mut c_void,
        _: c_int,
        _: *mut CUVIDGETDECODESTATUS,
    ) -> CUresult {
        0
    }
    unsafe extern "system" fn reconfigure(
        _: *mut c_void,
        _: *mut CUVIDRECONFIGUREDECODERINFO,
    ) -> CUresult {
        CHANGED.set(CHANGED.get() + 1);
        0
    }
    unsafe extern "system" fn map(
        _: *mut c_void,
        _: c_int,
        ptr: *mut u64,
        pitch: *mut c_uint,
        _: *mut CUVIDPROCPARAMS,
    ) -> CUresult {
        // SAFETY: called by `Hardware::map`, with pointers to live locals.
        unsafe { (*ptr, *pitch) = (4096, 16384) };
        MAPPED.set(MAPPED.get() + 1);
        0
    }
    unsafe extern "system" fn unmap(_: *mut c_void, _: u64) -> CUresult {
        if fake::DEPTH.get() == 0 {
            return 201; // CUDA_ERROR_INVALID_CONTEXT
        }
        MAPPED.set(MAPPED.get() - 1);
        0
    }
    unsafe extern "system" fn create_parser(
        parser: *mut *mut c_void,
        _: *mut CUVIDPARSERPARAMS,
    ) -> CUresult {
        // SAFETY: called by `with_device`, with a pointer to a live local.
        unsafe { *parser = NonNull::dangling().as_ptr() };
        0
    }
    unsafe extern "system" fn parse(
        _: *mut c_void,
        packet: *mut CUVIDSOURCEDATAPACKET,
    ) -> CUresult {
        // SAFETY: called by `Decoder::parse`, with a pointer to a live packet.
        let flags = unsafe { (*packet).flags };
        let end = flags & c_ulong::from(abi::CUVID_PKT_ENDOFSTREAM as u8) != 0;
        SENT.with_borrow_mut(|sent| sent.push(end));
        0
    }
    unsafe extern "system" fn destroy_parser(_: *mut c_void) -> CUresult {
        0
    }

    fn decoder(config: &Config) -> Decoder {
        // Another test may have run on this thread.
        fake::FILL.set(None);
        let driver = Driver::fake(Functions {
            get_decoder_caps: caps,
            create_decoder: create,
            destroy_decoder: destroy,
            decode_picture: decode,
            get_decode_status: status,
            reconfigure_decoder: reconfigure,
            map_video_frame: map,
            unmap_video_frame: unmap,
            create_video_parser: create_parser,
            parse_video_data: parse,
            destroy_video_parser: destroy_parser,
        });
        Decoder::with_device(Arc::new(driver), Arc::new(fake::context()), config).unwrap()
    }

    /// The parser's calls. Each returns the callback's answer.
    impl Decoder {
        /// Calls back with the context current, as `parse` has it.
        fn called(&mut self, back: impl FnOnce(*mut c_void) -> c_int) -> c_int {
            let _current = self.cuda.make_current().unwrap();
            back(self.state.as_ptr().cast())
        }

        /// A sequence of this coded size, of which this much is shown.
        fn on_sequence(
            &mut self,
            coded: (u32, u32),
            shown: (i32, i32),
            chroma: cudaVideoChromaFormat,
        ) -> c_int {
            self.on_format(coded, shown, chroma, |_| ())
        }

        /// The same with something changed.
        fn on_format(
            &mut self,
            coded: (u32, u32),
            shown: (i32, i32),
            chroma: cudaVideoChromaFormat,
            change: impl FnOnce(&mut CUVIDEOFORMAT),
        ) -> c_int {
            let mut format = CUVIDEOFORMAT::ZERO;
            format.chroma_format = chroma;
            format.min_num_decode_surfaces = 4;
            (format.coded_width, format.coded_height) = coded;
            (format.display_area.right, format.display_area.bottom) = shown;
            change(&mut format);
            // SAFETY: the decoder's own state, to which `&mut self` rules out
            // any other reference, and a pointer to a live local.
            self.called(|user| unsafe { on_sequence(user, &mut format) })
        }

        /// The messages of a picture: each one byte, of type 1.
        fn on_messages(&mut self, index: c_int, bytes: &[u8]) -> c_int {
            let mut data = bytes.to_vec();
            let mut list: Vec<CUSEIMESSAGE> = bytes
                .iter()
                .map(|_| CUSEIMESSAGE {
                    sei_message_type: 1,
                    reserved: [0; 3],
                    sei_message_size: 1,
                })
                .collect();
            let mut info = CUVIDSEIMESSAGEINFO::ZERO;
            if !bytes.is_empty() {
                info.pSEIData = data.as_mut_ptr().cast();
                info.pSEIMessage = list.as_mut_ptr();
            }
            info.sei_message_count = list.len() as u32;
            info.picIdx = index as u32;
            // SAFETY: as in `on_sequence`; behind the pointers in `info` are
            // as many messages and bytes as it says.
            self.called(|user| unsafe { on_messages(user, &mut info) })
        }

        fn on_picture(&mut self, index: c_int, second_field: bool) -> c_int {
            self.on_decode(index, |picture| {
                picture.second_field = c_int::from(second_field);
            })
        }

        /// A picture of which `fill` sets more than the surface. What its
        /// pointers point to must live as long as the call.
        fn on_decode(&mut self, index: c_int, fill: impl FnOnce(&mut CUVIDPICPARAMS)) -> c_int {
            let mut picture = CUVIDPICPARAMS::ZERO;
            picture.CurrPicIdx = index;
            fill(&mut picture);
            // SAFETY: as in `on_sequence`. The tests below set pointers only to
            // vectors that outlive this call, with as many bytes and offsets
            // as they say.
            self.called(|user| unsafe { on_decode(user, &mut picture) })
        }

        fn on_display(&mut self, index: c_int) -> c_int {
            self.on_display_at(index, 0)
        }

        /// With the parser's timestamp.
        fn on_display_at(&mut self, index: c_int, timestamp: i64) -> c_int {
            let mut info = CUVIDPARSERDISPINFO::ZERO;
            info.picture_index = index;
            info.timestamp = timestamp;
            info.progressive_frame = 1;
            // SAFETY: as in `on_sequence`.
            self.called(|user| unsafe { on_display(user, &mut info) })
        }

        /// An H.264 picture of these slices.
        fn on_slices(&mut self, groups: u8, slices: &[&[u8]]) -> c_int {
            let data = slices.concat();
            let mut offsets = Vec::new();
            let mut at = 0;
            for slice in slices {
                offsets.push(at);
                at += slice.len() as u32;
            }
            self.on_decode(0, |picture| {
                picture.CodecSpecific.h264.num_slice_groups_minus1 = groups;
                picture.pBitstreamData = data.as_ptr();
                picture.nBitstreamDataLen = at;
                picture.pSliceDataOffsets = offsets.as_ptr();
                picture.nNumSlices = offsets.len() as u32;
            })
        }

        /// The error the callbacks have left, which `parse` would return.
        fn left(&mut self) -> Option<Error> {
            self.state_mut().error.take()
        }

        /// The bytes given to `on_messages` that are on the next frame.
        fn messages_of_next(&mut self) -> Vec<u8> {
            let frame = self.receive_frame().unwrap().unwrap();
            let byte = |m: &Metadata| match m {
                Metadata::Other { kind: 1, payload } => payload[0],
                other => panic!("{other:?}"),
            };
            frame.metadata().iter().map(byte).collect()
        }
    }

    const SIZE: (u32, u32) = (176, 144);
    const SHOWN: (i32, i32) = (176, 144);

    /// The slots before and after a picture that is written to some of them.
    #[test]
    fn vp9_slots_follow_the_surfaces() {
        let (_, geometry) = info(64, 36, PixelFormat::Nv12);
        let surfaces = |v: &Vp9| -> Vec<_> {
            v.slots
                .iter()
                .map(|s| s.as_ref().and_then(|s| s.surface))
                .collect()
        };
        let mut v = Vp9::default();
        v.store(0xff, 3, geometry, PictureType::Key);
        assert_eq!(surfaces(&v), [Some(3); 8]);
        v.store(0b0110_0001, 1, geometry, PictureType::Inter);
        let (a, b) = (Some(3), Some(1));
        assert_eq!(surfaces(&v), [b, a, a, a, a, b, b, a]);
        assert_eq!(
            v.slots[0].as_ref().map(|s| s.kind),
            Some(PictureType::Inter)
        );
        assert_eq!(v.slots[1].as_ref().map(|s| s.kind), Some(PictureType::Key));
        // Surface 3 is used again: its picture is gone from the other slots.
        v.store(0b0000_0010, 3, geometry, PictureType::Inter);
        assert_eq!(surfaces(&v), [b, a, None, None, None, b, b, None]);
        // Into no slot, in a surface that is in some.
        v.store(0, 1, geometry, PictureType::Inter);
        assert_eq!(surfaces(&v), [None, a, None, None, None, None, None, None]);
        v.lose(0b0000_0001);
        assert_eq!(surfaces(&v)[1], a);
        v.lose(0xff);
        assert_eq!(surfaces(&v), [None; 8]);
    }

    /// The parser may report the messages of a picture and then not the
    /// picture. The next one in the same surface has its own alone.
    #[test]
    fn messages_of_a_picture_that_never_came_are_dropped() {
        let mut d = decoder(&Config::new(Codec::H264));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        for (own, expected) in [(&[2u8, 3][..], &[2u8, 3][..]), (&[], &[])] {
            d.on_messages(0, &[1]);
            d.on_messages(0, own);
            assert_eq!((d.on_picture(0, false), d.on_display(0)), (1, 1));
            assert_eq!(d.messages_of_next(), expected);
        }
    }

    /// Nor do those of a sequence that is refused reach the next sequence.
    #[test]
    fn messages_of_a_refused_sequence_are_dropped() {
        let mut d = decoder(&Config::new(Codec::H264));
        assert_eq!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_422), 0);
        assert_eq!((d.on_messages(0, &[1]), d.on_picture(0, false)), (1, 0));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        assert_eq!((d.on_picture(0, false), d.on_display(0)), (1, 1));
        assert_eq!(d.messages_of_next(), []);
    }

    /// Two fields are one picture to show, with the messages of both.
    #[test]
    fn messages_of_two_fields_are_joined() {
        let mut d = decoder(&Config::new(Codec::H264));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        d.on_messages(0, &[1]);
        d.on_picture(0, false);
        d.on_messages(0, &[2, 3]);
        d.on_picture(0, true);
        assert_eq!(d.on_display(0), 1);
        assert_eq!(d.messages_of_next(), [1, 2, 3]);
    }

    /// The first field may already be queued: its frame keeps its own list.
    #[test]
    fn messages_of_a_queued_field_stay_as_they_are() {
        let mut d = decoder(&Config::new(Codec::H264));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        d.on_messages(0, &[1]);
        assert_eq!((d.on_picture(0, false), d.on_display(0)), (1, 1));
        d.on_messages(0, &[2, 3]);
        assert_eq!((d.on_picture(0, true), d.on_display(0)), (1, 1));
        // A second field without any changes nothing.
        d.on_messages(0, &[]);
        assert_eq!((d.on_picture(0, true), d.on_display(0)), (1, 1));
        assert_eq!(d.messages_of_next(), [1]);
        assert_eq!(d.messages_of_next(), [1, 2, 3]);
        assert_eq!(d.messages_of_next(), [1, 2, 3]);
    }

    /// Messages are for the next picture alone, and only if it is in the
    /// surface they name.
    #[test]
    fn messages_do_not_wait_for_a_later_picture() {
        let mut d = decoder(&Config::new(Codec::H264));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        d.on_messages(1, &[1]);
        for index in [0, 1] {
            assert_eq!((d.on_picture(index, false), d.on_display(index)), (1, 1));
            assert_eq!(d.messages_of_next(), []);
        }
        d.on_messages(0, &[2]);
        for expected in [&[2u8][..], &[]] {
            assert_eq!((d.on_picture(0, false), d.on_display(0)), (1, 1));
            assert_eq!(d.messages_of_next(), expected);
        }
        // A surface the decoder does not have.
        d.on_messages(40, &[3]);
        assert_eq!(d.on_picture(40, false), 0);
        assert!(d.state().messages.1.is_empty());
    }

    /// Frames 176 and 175 pixels wide have the same number of bytes. The last
    /// byte of a luma row is a sample in one and padding in the other.
    #[test]
    fn padding_is_zero_in_owned_and_lent_frames() {
        let mut d = decoder(&Config::new(Codec::H264));
        fake::FILL.set(Some(0xaa));
        for (width, height, last) in [
            // The buffer grows by less than its size.
            (160, 144, 0xaa),
            (176, 144, 0xaa),
            (175, 144, 0),
            (176, 144, 0xaa),
            (175, 143, 0),
            // Shorter rows in the same buffer, then larger frames again.
            (33, 32, 0xaa),
            (175, 144, 0),
        ] {
            assert!(d.on_sequence(SIZE, (width, height), cudaVideoChromaFormat_420) > 0);
            for index in [0, 1] {
                assert_eq!((d.on_picture(index, false), d.on_display(index)), (1, 1));
            }
            let lent = d.receive_frame_with(|f| f.data().to_vec()).unwrap();
            let owned = d.receive_frame().unwrap().map(Frame::into_data);
            assert!(lent == owned, "{width}");
            let lent = lent.unwrap();
            assert_eq!((lent[174], lent[175]), (0xaa, last), "{width}");
        }
    }

    /// Every call makes the context current once, and takes back every frame it
    /// maps. After a closure of the caller's the context is made current again.
    #[test]
    fn a_call_makes_the_context_current_once() {
        let mut d = decoder(&Config::new(Codec::H264));
        let pushes = |d: &mut Decoder, call: &mut dyn FnMut(&mut Decoder)| {
            let before = fake::PUSHES.get();
            call(d);
            assert_eq!((fake::DEPTH.get(), MAPPED.get()), (0, 0));
            fake::PUSHES.get() - before
        };
        let fill = |d: &mut Decoder| {
            assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
            assert_eq!((d.on_picture(0, false), d.on_display(0)), (1, 1));
        };
        assert_eq!(
            pushes(&mut d, &mut |d| d.send_packet(&[0], None).unwrap()),
            1
        );
        // The last frame is still in the surface of the next: it is moved.
        assert_eq!(pushes(&mut d, &mut |d| fill(d)), 3);
        assert_eq!(
            pushes(&mut d, &mut |d| assert_eq!(d.on_picture(0, false), 1)),
            1
        );
        assert_eq!(d.moved_frames(), 1);
        // One more to free its memory.
        assert_eq!(
            pushes(&mut d, &mut |d| assert!(d
                .receive_frame()
                .unwrap()
                .is_some())),
            2
        );
        fill(&mut d);
        assert_eq!(
            pushes(&mut d, &mut |d| assert!(d
                .receive_frame()
                .unwrap()
                .is_some())),
            1
        );
        fill(&mut d);
        let lend = &mut |d: &mut Decoder| assert_eq!(d.receive_frame_with(|_| ()), Ok(Some(())));
        assert_eq!(pushes(&mut d, lend), 1);
        fill(&mut d);
        let lend =
            &mut |d: &mut Decoder| assert_eq!(d.receive_gpu_frame_with(|_| ()), Ok(Some(())));
        assert_eq!(pushes(&mut d, lend), 2);
        fill(&mut d);
        let panics = &mut |d: &mut Decoder| {
            let call = AssertUnwindSafe(|| d.receive_gpu_frame_with(|_| panic!("a test's")));
            assert!(catch_unwind(call).is_err());
        };
        assert_eq!(pushes(&mut d, panics), 2);
        assert_eq!(
            pushes(&mut d, &mut |d| assert_eq!(d.receive_frame(), Ok(None))),
            0
        );
    }

    /// A frame of this size as it lies in the surface.
    fn info(width: u32, height: u32, format: PixelFormat) -> (FrameInfo, Geometry) {
        let geometry = Geometry {
            coded: (width.next_multiple_of(16), height.next_multiple_of(16)),
            origin: (0, 0),
            width,
            height,
            format,
            chroma: match format.planes() {
                2 => ChromaFormat::Yuv420,
                _ => ChromaFormat::Yuv444,
            },
        };
        let queued = Queued {
            picture: vp9_picture(0),
            carried: Carried::default(),
            timestamp: 0,
            geometry,
            place: Place::Surface,
        };
        (queued.info(DecodeStatus::Ok), geometry)
    }

    /// Every sample goes where the packed layout has it, with one copy if the
    /// surface has the same rows and one for each plane if not.
    #[test]
    fn host_copies_are_packed() {
        let cuda = Arc::new(fake::context());
        fake::FILL.set(None);
        for format in [
            PixelFormat::Nv12,
            PixelFormat::P010,
            PixelFormat::P012,
            PixelFormat::Yuv444,
            PixelFormat::Yuv444P10,
            PixelFormat::Yuv444P12,
        ] {
            for (width, height) in [(64, 36), (63, 36), (64, 35), (63, 35), (2, 2), (1, 1)] {
                let (info, geometry) = info(width, height, format);
                let (luma_rows, chroma_rows) =
                    (geometry.target().1 as usize, geometry.chroma_rows());
                let (ptr, pitch) = (4096, 256);
                let mut expected = Vec::new();
                for plane in 0..format.planes() {
                    let (rows, before, row) = match plane {
                        0 => (
                            height as usize,
                            0,
                            width as usize * format.bytes_per_sample(),
                        ),
                        _ => {
                            let before = luma_rows + (plane - 1) * chroma_rows;
                            (info.chroma_rows(), before, info.stride())
                        }
                    };
                    for y in 0..rows {
                        let start = ptr + (pitch * (before + y)) as u64;
                        expected.extend((0..row as u64).map(|x| fake::sample(start + x)));
                        // The padding of an odd width.
                        expected.extend((row..info.stride()).map(|_| 0));
                    }
                }
                let rows = rows_as_packed(&info, luma_rows, chroma_rows);
                let even = width % 2 == 0 && height % 2 == 0;
                let odd_width_alone = format.planes() == 3 && height % 2 == 0;
                assert_eq!(rows.is_some(), even || odd_width_alone);
                assert!(rows.is_none_or(|rows| rows == geometry.surface_rows()));
                let frame = GpuFrame {
                    info,
                    messages: &None,
                    ptr,
                    pitch,
                    luma_rows,
                    chroma_rows,
                    #[cfg(feature = "fault-injection")]
                    fault: None,
                    cuda: &cuda,
                };
                let case = format!("{format:?} {width}x{height}");
                fake::COPIES.set(0);
                assert!(frame.to_host().unwrap().data() == expected, "{case}");
                let copies = if rows.is_some() { 1 } else { format.planes() };
                assert_eq!(fake::COPIES.get(), copies, "{case}");
                // Into the caller's memory all but the padding, and nothing
                // behind it.
                let mut data = vec![0; expected.len() + 3];
                frame.copy_to_host(&mut data).unwrap();
                assert!(data == [&expected[..], &[0; 3]].concat(), "{case}");
                data.fill(0xff);
                frame.copy_to_host(&mut data).unwrap();
                let padding = |b: &u8| if *b == 0 { 0xff } else { *b };
                let expected: Vec<u8> = expected.iter().map(padding).collect();
                assert!(data == [&expected[..], &[0xff; 3]].concat(), "{case}");
                assert!(frame.copy_to_host(&mut data[..expected.len() - 1]).is_err());
                // A copy that fails gives no frame.
                for good in 0..copies {
                    fake::COPIES.set(0);
                    fake::FAIL.set(Some(good));
                    let failed = frame.to_host();
                    fake::FAIL.set(None);
                    assert!(matches!(failed, Err(Error::Cuda { .. })), "{case}");
                }
            }
        }
    }

    /// Every slice of an H.264 picture is looked at, and a refused picture is
    /// not shown.
    #[test]
    fn h264_of_other_profiles_is_refused() {
        const P: &[u8] = &[0, 0, 1, 0x61, 0b1001_1000, 0];
        const SP: &[u8] = &[0, 0, 0, 1, 0x61, 0b1001_0000, 0];
        const PARTITION: &[u8] = &[0, 0, 1, 0x62, 0b1001_1000, 0];
        let switching = "H.264 SP and SI slices (Extended profile) are not supported";
        let partitions = "H.264 data partitioning (Extended profile) is not supported";
        let flexible = "H.264 slice groups (Baseline FMO) are not supported";
        let mut d = decoder(&Config::new(Codec::H264));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        for (groups, slices, reason) in [
            (0, &[P, P][..], None),
            (0, &[SP], Some(switching)),
            (0, &[P, P, SP], Some(switching)),
            (0, &[PARTITION], Some(partitions)),
            (0, &[P, PARTITION], Some(partitions)),
            (1, &[P, P], Some(flexible)),
            (0, &[P], None),
        ] {
            let case = format!("{groups} {slices:?}");
            let failed = d.failed_pictures();
            let answer = c_int::from(reason.is_none());
            assert_eq!(d.on_slices(groups, slices), answer, "{case}");
            let expected = reason.map(|reason| Error::UnsupportedStream {
                codec: Codec::H264,
                chroma: ChromaFormat::Yuv420,
                bit_depth: 8,
                width: SIZE.0,
                height: SIZE.1,
                reason,
            });
            assert_eq!(d.left(), expected, "{case}");
            assert_eq!(d.failed_pictures() - failed, u64::from(reason.is_some()));
            assert_eq!(d.on_display(0), answer, "{case}");
            assert_eq!(d.left().is_some(), reason.is_some(), "{case}");
            assert_eq!(d.receive_frame().unwrap().is_some(), reason.is_none());
        }
    }

    /// The tools an HEVC picture says it uses are looked at before it is decoded.
    #[test]
    fn hevc_tools_are_refused() {
        let mut d = decoder(&Config::new(Codec::Hevc));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        // Bypass alignment, extended precision, the depth of luma and of
        // chroma, tiles, wavefronts.
        for (tools, word) in [
            ([0, 0, 2, 2, 0, 0], None),
            ([1, 0, 0, 0, 0, 0], Some("bypass alignment")),
            ([0, 1, 1, 1, 0, 0], None),
            ([0, 1, 2, 0, 0, 0], Some("extended precision")),
            ([0, 1, 0, 2, 0, 0], Some("extended precision")),
            ([0, 0, 0, 0, 1, 0], None),
            ([0, 0, 0, 0, 0, 1], None),
            ([0, 0, 0, 0, 1, 1], Some("tiles and wavefronts")),
        ] {
            let answer = d.on_decode(0, |picture| {
                let hevc = &mut picture.CodecSpecific;
                hevc.hevc.cabac_bypass_alignment_enabled_flag = tools[0];
                hevc.hevc.extended_precision_processing_flag = tools[1];
                hevc.hevc.bit_depth_luma_minus8 = tools[2];
                hevc.hevc.bit_depth_chroma_minus8 = tools[3];
                hevc.hevc.tiles_enabled_flag = tools[4];
                hevc.hevc.entropy_coding_sync_enabled_flag = tools[5];
            });
            assert_eq!(answer, c_int::from(word.is_none()), "{tools:?}");
            match (d.left(), word) {
                (None, None) => {}
                (Some(Error::UnsupportedStream { reason, .. }), Some(word)) => {
                    assert!(reason.contains(word), "{tools:?}: {reason}");
                }
                (error, _) => panic!("{tools:?}: {error:?}"),
            }
        }
    }

    /// A VP9 picture needs its references in the decoder, and the decoder's
    /// size.
    #[test]
    fn vp9_references_and_sizes_are_checked() {
        let mut d = decoder(&Config::new(Codec::Vp9));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        let picture = |d: &mut Decoder, refs, size_from, size: (u32, u32)| {
            d.state_mut().vp9.current = Some(Vp9Current {
                refresh: 0,
                refs,
                size_from,
                decoded: false,
            });
            let answer = d.on_decode(1, |picture| {
                picture.CodecSpecific.vp9.width = size.0;
                picture.CodecSpecific.vp9.height = size.1;
            });
            let decoded = d.state_mut().vp9.current.take().unwrap().decoded;
            assert_eq!(decoded, answer == 1);
            match d.left() {
                None => "",
                Some(Error::UnsupportedStream { reason, .. }) => reason,
                Some(Error::InvalidStream { reason }) => reason,
                Some(error) => panic!("{error:?}"),
            }
        };
        let geometry = *d.state().hardware.as_ref().unwrap().geometry();
        let slots = &mut d.state_mut().vp9;
        slots.store(0b0000_0111, 3, geometry, PictureType::Key);
        // Slot 1 is from the decoder before, slot 2 of another size.
        slots.slots[1].as_mut().unwrap().surface = None;
        slots.slots[2].as_mut().unwrap().geometry = geometry.resized((352, 288));
        for (refs, size_from, size, word) in [
            (None, None, SIZE, ""),
            (Some([0, 0, 0]), Some(0), SIZE, ""),
            (Some([0, 0, 2]), None, SIZE, ""),
            (Some([0, 0, 3]), None, SIZE, "pictures that are gone"),
            (Some([0, 1, 0]), None, SIZE, "grew without a key frame"),
            (Some([0, 0, 2]), Some(2), SIZE, "spatial layers"),
            (None, None, (176, 160), "did not announce"),
        ] {
            let reason = picture(&mut d, refs, size_from, size);
            assert_eq!(reason.is_empty(), word.is_empty(), "{refs:?}: {reason}");
            assert!(reason.contains(word), "{refs:?}: {reason}");
        }
    }

    /// The parser's timestamp is a frame's own, except in VP9, whose frames take
    /// the packet's.
    #[test]
    fn vp9_frames_have_the_time_of_their_packet() {
        for (codec, expected) in [(Codec::H264, [70, 80]), (Codec::Vp9, [5, 333_338])] {
            let mut d = decoder(&Config::new(codec));
            assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
            d.state_mut().clock.timestamp = Some(5);
            for (index, time) in [(0, 70), (1, 80)] {
                assert_eq!(d.on_picture(index, false), 1);
                assert_eq!(d.on_display_at(index, time), 1);
            }
            let mut time = || d.receive_frame().unwrap().unwrap().info().timestamp;
            assert_eq!([time(), time()], expected, "{codec:?}");
        }
    }

    /// The messages of an AV1 packet are read from it and wait for the frame
    /// that is shown with its tag.
    #[test]
    fn av1_messages_wait_for_their_frame() {
        let clip = include_bytes!("../tests/data/av1.ivf");
        let size = u32::from_le_bytes(*clip[32..].first_chunk().unwrap());
        let packet = &clip[44..][..size as usize];
        // A metadata OBU with its size: the light level.
        let light = [5 << 3 | 2, 6, 1, 3, 232, 1, 144, 0x80];
        let expected = Metadata::ContentLight {
            max: 1000,
            max_average: 400,
        };
        let mut d = decoder(&Config::new(Codec::Av1));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        d.send_packet(packet, Some(7)).unwrap();
        d.send_packet(&[packet, &light].concat(), Some(8)).unwrap();
        for (unit, time, messages) in [(1, 7, &[][..]), (2, 8, &[expected])] {
            assert_eq!(d.on_picture(0, false), 1);
            assert_eq!(d.on_display_at(0, unit * TAG_STEP), 1);
            let frame = d.receive_frame().unwrap().unwrap();
            assert_eq!(frame.metadata(), messages);
            assert_eq!(frame.info().timestamp, time);
        }
    }

    /// The GPU of these tests takes 2048 pixels a side, and 8192 macroblocks,
    /// which is half of 2048x2048.
    #[test]
    fn room_for_later_sizes_fits_the_gpu() {
        for (wanted, coded, expected) in [
            (None, SIZE, SIZE),
            (Some((1024, 2048)), SIZE, (1024, 2048)),
            (Some((4096, 1024)), SIZE, (2048, 1024)),
            (Some((64, 64)), SIZE, SIZE),
            (Some((2048, 2048)), SIZE, SIZE),
            // Either size alone would do, but not the larger of each side.
            (Some((2048, 1024)), (1024, 2048), (1024, 2048)),
        ] {
            let mut config = Config::new(Codec::H264);
            config.max_size = wanted;
            let mut d = decoder(&config);
            let shown = (coded.0 as i32, coded.1 as i32);
            assert!(d.on_sequence(coded, shown, cudaVideoChromaFormat_420) > 0);
            let expected = (expected.0 as c_ulong, expected.1 as c_ulong);
            assert_eq!(ROOM.get(), expected, "{wanted:?} for {coded:?}");
        }
    }

    #[test]
    fn no_room_is_made_that_a_codec_cannot_use() {
        for codec in Codec::ALL {
            let mut config = Config::new(codec);
            config.max_size = Some((1024, 1024));
            let mut d = decoder(&config);
            let answer = d.on_format(SIZE, SHOWN, cudaVideoChromaFormat_420, |format| {
                format.progressive_sequence = 1; // or MPEG-2 rounds the size up
            });
            assert!(answer > 0);
            let expected = match codec {
                Codec::H264 | Codec::Hevc | Codec::Vp9 | Codec::Av1 => (1024, 1024),
                _ => (SIZE.0 as c_ulong, SIZE.1 as c_ulong),
            };
            assert_eq!(ROOM.get(), expected, "{codec:?}");
        }
    }

    /// The GPU is asked once for each chroma format and bit depth, and again
    /// after an error.
    #[test]
    fn capabilities_are_asked_for_once() {
        let mut d = decoder(&Config::new(Codec::Hevc));
        let mut asked_in = |chroma, width: u32, depth: u8| {
            let before = ASKED.get();
            let shown = (width as i32, 144);
            let answer = d.on_format((width, 144), shown, chroma, |format| {
                format.bit_depth_luma_minus8 = depth - 8;
                format.bit_depth_chroma_minus8 = depth - 8;
            });
            (answer > 0, ASKED.get() - before)
        };
        // The answer for one chroma format does not stand for another.
        let full = cudaVideoChromaFormat_444;
        assert_eq!(asked_in(cudaVideoChromaFormat_420, 2048, 8), (true, 1));
        assert_eq!(asked_in(full, 2048, 8), (false, 1));
        assert_eq!(asked_in(full, 1024, 8), (true, 0));
        assert_eq!(asked_in(cudaVideoChromaFormat_420, 2048, 8), (true, 1));
        assert_eq!(asked_in(full, 1024, 8), (true, 1));
        let mut asked = |width, depth| asked_in(cudaVideoChromaFormat_420, width, depth);
        assert_eq!(asked(176, 8), (true, 1));
        assert_eq!(asked(160, 8), (true, 0));
        // Too wide: the answer kept is still held against it.
        assert_eq!(asked(4096, 8), (false, 0));
        assert_eq!(asked(160, 10), (true, 1));
        assert_eq!(asked(176, 10), (true, 0));
        assert_eq!(asked(176, 8), (true, 1));
        // The driver of these tests fails for 12 bits.
        assert_eq!(asked(176, 12), (false, 1));
        assert_eq!(asked(176, 12), (false, 1));
        assert_eq!(asked(176, 8), (true, 0));
    }

    /// A sequence that needs fewer surfaces keeps the decoder and the frames
    /// in it. The parser is told how many there are.
    #[test]
    fn fewer_surfaces_need_no_change() {
        let mut config = Config::new(Codec::H264);
        config.extra_surfaces = 0;
        let mut d = decoder(&config);
        CHANGED.set(0);
        let sequence = |d: &mut Decoder, surfaces: u8, rate: u32| {
            d.on_format(SIZE, SHOWN, cudaVideoChromaFormat_420, |format| {
                format.min_num_decode_surfaces = surfaces;
                (format.frame_rate.numerator, format.frame_rate.denominator) = (rate, 1);
            })
        };
        assert_eq!(sequence(&mut d, 6, 25), 6);
        assert_eq!((d.on_picture(5, false), d.on_display(5)), (1, 1));
        // The format is the new sequence's all the same.
        for (surfaces, answer, changed, moved) in [(4, 6, 0, 0), (6, 6, 0, 0), (7, 7, 1, 1)] {
            assert_eq!(sequence(&mut d, surfaces, 50 + u32::from(surfaces)), answer);
            assert_eq!((CHANGED.get(), d.moved_frames()), (changed, moved));
            let rate = d.format().unwrap().frame_rate;
            assert_eq!(rate, Some((50 + u32::from(surfaces), 1)));
        }
        assert!(d.receive_frame().unwrap().is_some());
        assert_eq!(d.on_picture(5, false), 1);
    }

    /// So a picture decoded before such a sequence can be shown after it. More
    /// surfaces change the decoder, which then no longer has the picture.
    #[test]
    fn a_picture_is_shown_after_a_sequence_of_fewer_surfaces() {
        let mut config = Config::new(Codec::H264);
        config.extra_surfaces = 0;
        for (surfaces, shown) in [(4, true), (6, true), (7, false)] {
            let mut d = decoder(&config);
            for min in [6, surfaces] {
                let answer = d.on_format(SIZE, SHOWN, cudaVideoChromaFormat_420, |format| {
                    format.min_num_decode_surfaces = min;
                });
                assert_eq!(answer, c_int::from(min.max(6)));
                if min == 6 && d.state().decoded == 0 {
                    assert_eq!(d.on_picture(2, false), 1);
                }
            }
            assert_eq!(d.on_display(2), c_int::from(shown), "{surfaces}");
            let lost = Error::InvalidStream {
                reason: "a picture to show was never decoded",
            };
            assert_eq!(d.left(), (!shown).then_some(lost), "{surfaces}");
            assert_eq!(d.receive_frame().unwrap().is_some(), shown, "{surfaces}");
        }
    }

    /// The parser reports the last picture of VP8, MPEG and VC-1 only after the
    /// new sequence has begun. The decoder stays where nothing changes, also
    /// for fewer surfaces, and otherwise a new one is made beside it.
    #[test]
    fn a_change_of_sequence_keeps_the_last_picture_of_old_codecs() {
        let old = [Codec::Vp8, Codec::Mpeg1, Codec::Mpeg2, Codec::Mpeg4];
        for codec in old.into_iter().chain([Codec::Vc1]) {
            let mut config = Config::new(codec);
            config.extra_surfaces = 0;
            config.max_size = Some((352, 288));
            // Another size and more surfaces take a new decoder.
            for (size, surfaces, answer) in
                [(SIZE, 6, 6), (SIZE, 4, 6), ((160, 128), 6, 6), (SIZE, 7, 7)]
            {
                let case = format!("{codec:?}, {size:?}, {surfaces} surfaces");
                let mut d = decoder(&config);
                CHANGED.set(0);
                let sequence = |d: &mut Decoder, size: (u32, u32), surfaces: u8| {
                    let shown = (size.0 as i32, size.1 as i32);
                    d.on_format(size, shown, cudaVideoChromaFormat_420, |format| {
                        format.min_num_decode_surfaces = surfaces;
                    })
                };
                assert_eq!(sequence(&mut d, SIZE, 6), 6);
                assert_eq!(d.on_picture(2, false), 1);
                assert_eq!(sequence(&mut d, size, surfaces), answer, "{case}");
                assert_eq!(CHANGED.get(), 0, "{case}");
                assert_eq!(d.on_display(2), 1, "{case}: {:?}", d.left());
                let frame = d.receive_frame().unwrap().unwrap();
                assert_eq!((frame.info().width, frame.info().height), SIZE, "{case}");
                let format = d.format().unwrap();
                let (_, _, right, bottom) = format.display_area;
                assert_eq!((right, bottom), size, "{case}");
            }
        }
    }

    /// An odd size of VP8 that is repeated is the same size: it is compared as
    /// it is in the key frame, not as the parser rounds it.
    #[test]
    fn an_odd_vp8_size_that_is_repeated_changes_nothing() {
        let mut config = Config::new(Codec::Vp8);
        config.extra_surfaces = 0;
        let mut d = decoder(&config);
        CHANGED.set(0);
        ROOM.set((0, 0));
        d.state_mut().vp8_size = Some((175, 143));
        let sequence = |d: &mut Decoder| {
            d.on_sequence((174, 142), (174, 142), cudaVideoChromaFormat_420);
            let format = d.format().unwrap();
            assert_eq!(format.coded_size, (175, 143));
        };
        sequence(&mut d);
        assert_eq!(ROOM.replace((0, 0)), (175, 143));
        assert_eq!((d.on_picture(1, false), d.on_display(1)), (1, 1));
        sequence(&mut d);
        // No other decoder was made, and the frame is where it was.
        assert_eq!(
            (ROOM.get(), CHANGED.get(), d.moved_frames()),
            ((0, 0), 0, 0)
        );
        let frame = d.receive_frame().unwrap().unwrap();
        assert_eq!((frame.info().width, frame.info().height), (175, 143));
        // Its even neighbour is another size.
        d.state_mut().vp8_size = Some((174, 142));
        d.on_sequence((174, 142), (174, 142), cudaVideoChromaFormat_420);
        assert_eq!((ROOM.get(), CHANGED.get()), ((174, 142), 0));
    }

    /// The parser is told that the stream ends where it would not see that the
    /// size changes, and only there. Sizes come from key frames alone.
    #[test]
    fn a_vp8_size_the_parser_would_miss_ends_the_stream() {
        let mut d = decoder(&Config::new(Codec::Vp8));
        SENT.take();
        let frame = |tag: u8, width: u16, height: u16| {
            let ([a, b], [c, e]) = (width.to_le_bytes(), height.to_le_bytes());
            [tag, 0, 0, 0x9d, 1, 0x2a, a, b, c, e, 0]
        };
        for (tag, width, height, sent, size) in [
            (0, 175, 143, &[false][..], (175, 143)),
            (0, 175, 143, &[false], (175, 143)),
            // Not a key frame.
            (1, 99, 99, &[false], (175, 143)),
            // The two upper bits are how to scale it.
            (0, 174 | 0x4000, 143, &[true, false], (174, 143)),
            (0, 200, 143, &[false], (200, 143)),
        ] {
            d.send_packet(&frame(tag, width, height), None).unwrap();
            assert_eq!(SENT.take(), sent, "{width}x{height}");
            assert_eq!(d.state().vp8_size, Some(size));
        }
        // The driver of these tests recognises nothing.
        d.finish().unwrap_err();
        assert_eq!(SENT.take(), [true]);
    }

    #[test]
    fn four_codecs_change_size_in_place() {
        for codec in [Codec::H264, Codec::Hevc, Codec::Vp9, Codec::Av1] {
            let mut config = Config::new(codec);
            config.max_size = Some((352, 288));
            let mut d = decoder(&config);
            CHANGED.set(0);
            for (width, height) in [SIZE, (160, 128), (352, 288)] {
                let shown = (width as i32, height as i32);
                assert!(d.on_sequence((width, height), shown, cudaVideoChromaFormat_420) > 0);
            }
            assert_eq!(CHANGED.get(), 2, "{codec:?}");
        }
    }

    #[test]
    fn the_clock_counts_on_at_the_frame_rate() {
        let mut clock = Clock::default();
        assert_eq!((clock.stamp(), clock.stamp()), (0, 333_333));
        clock.set_rate(Some((30_000, 1001)));
        clock.timestamp = Some(5);
        let times = [clock.stamp(), clock.stamp(), clock.stamp()];
        assert_eq!(times, [5, 333_671, 667_337]);
        clock.set_rate(Some((u32::MAX, 1)));
        clock.stamp();
        assert_eq!(clock.stamp() - clock.stamp(), 0);
        clock.set_rate(Some((1, u32::MAX)));
        clock.timestamp = Some(i64::MAX - 1);
        assert_eq!((clock.stamp(), clock.stamp()), (i64::MAX - 1, i64::MAX));
    }

    /// The rate is that of the sequence in force, and the default again after
    /// one that is refused.
    #[test]
    fn the_clock_follows_the_sequences() {
        let mut d = decoder(&Config::new(Codec::Vp9));
        let sequence = |d: &mut Decoder, coded, rate, chroma| {
            let answer = d.on_format(coded, SHOWN, chroma, |format| {
                (format.frame_rate.numerator, format.frame_rate.denominator) = (rate, 1);
            });
            (answer > 0, d.state().clock.step)
        };
        let known = cudaVideoChromaFormat_420;
        // A new decoder, the same again, another size.
        assert_eq!(sequence(&mut d, SIZE, 25, known), (true, 400_000));
        assert_eq!(sequence(&mut d, SIZE, 50, known), (true, 200_000));
        assert_eq!(sequence(&mut d, (176, 160), 100, known), (true, 100_000));
        // Without a rate, and refused.
        assert_eq!(sequence(&mut d, SIZE, 0, known), (true, 333_333));
        assert_eq!(sequence(&mut d, SIZE, 25, known), (true, 400_000));
        let refused = sequence(&mut d, SIZE, 25, cudaVideoChromaFormat_422);
        assert_eq!(refused, (false, 333_333));
    }

    /// The context is current only where the closure runs, and a copy brings
    /// its own.
    #[test]
    fn a_lent_frame_can_be_copied_on_another_thread() {
        let mut d = decoder(&Config::new(Codec::H264));
        assert!(d.on_sequence(SIZE, SHOWN, cudaVideoChromaFormat_420) > 0);
        assert_eq!((d.on_picture(0, false), d.on_display(0)), (1, 1));
        let copied = d.receive_gpu_frame_with(|frame| {
            assert_eq!(fake::DEPTH.get(), 1);
            let copy = || {
                assert_eq!(fake::DEPTH.get(), 0);
                frame.to_host().map(|_| ())
            };
            std::thread::scope(|scope| scope.spawn(copy).join().unwrap())
        });
        assert_eq!(copied, Ok(Some(Ok(()))));
        assert_eq!(fake::DEPTH.get(), 0);
    }
}
