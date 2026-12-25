//! What the caller chooses: the codec and how the decoder runs.

use crate::Error;

/// The most decode surfaces the driver allows per decoder.
#[cfg_attr(
    not(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) const MAX_SURFACES: u32 = 32;

/// A video codec this crate decodes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Codec {
    /// H.264 / AVC, as an Annex B byte stream (start codes).
    H264,
    /// H.265 / HEVC, as an Annex B byte stream.
    Hevc,
    /// VP9. One frame, or one superframe, per packet.
    Vp9,
    /// AV1. One temporal unit per packet, as low-overhead OBUs or, with
    /// [`Config::av1_annex_b`], in the length-delimited format.
    Av1,
    /// VP8. One frame per packet.
    Vp8,
    /// MPEG-1 video, as an elementary stream (start codes).
    Mpeg1,
    /// MPEG-2 video (H.262), as an elementary stream.
    Mpeg2,
    /// MPEG-4 part 2 (Simple and Advanced Simple profile), as an elementary
    /// stream. A container may keep the headers in front of the first picture
    /// apart: send them first.
    Mpeg4,
    /// VC-1 Advanced profile, as an elementary stream (start codes). The same
    /// goes for its headers.
    Vc1,
}

impl Codec {
    /// Every codec this crate has a decoder for. What the GPU supports is
    /// another matter: see `Driver::capabilities`.
    pub const ALL: [Self; 9] = [
        Self::H264,
        Self::Hevc,
        Self::Vp9,
        Self::Av1,
        Self::Vp8,
        Self::Mpeg1,
        Self::Mpeg2,
        Self::Mpeg4,
        Self::Vc1,
    ];
}

/// How chroma is sampled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum ChromaFormat {
    /// Luma only.
    Monochrome,
    /// 4:2:0.
    Yuv420,
    /// 4:2:2.
    Yuv422,
    /// 4:4:4.
    Yuv444,
}

/// How a thread waits for the GPU inside a CUDA call (`CU_CTX_SCHED_*`). It is
/// a property of the CUDA context, so of all decoders in it.
///
/// The frames are the same with each. What it changes is processor time and
/// delay, by how much depends on the use: the README's section on many streams
/// has what we measured.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Wait {
    /// The driver chooses: it keeps asking, unless the process has more CUDA
    /// contexts than the PC has logical processors, and then lets other
    /// threads run in between.
    #[default]
    Auto,
    /// Keep asking, which keeps a processor busy.
    Spin,
    /// Keep asking, and let other threads run in between.
    Yield,
    /// Sleep until the GPU is done. It can save processor time when many streams
    /// are copied to host memory.
    Block,
}

/// How a decoder is set up. Start from [`Config::new`].
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Config {
    /// The stream's codec.
    pub codec: Codec,
    /// The GPU, by CUDA ordinal. Default 0. Ignored by
    /// `Decoder::with_device`, which is given a context.
    pub device: u32,
    /// Hand out each frame as early as the stream allows. Default off.
    ///
    /// It tells the driver's parser two things: not to hold frames back for
    /// pipelining (a display delay of 0), and that every packet holds
    /// exactly one picture, so it need not wait for the next packet to know
    /// that this one is complete. **Each packet must then really be one
    /// access unit** (all slices of one picture), or the stream is decoded
    /// wrongly. Without B-frames a frame comes back from the packet that
    /// carried it; frames still come out in display order.
    pub low_delay: bool,
    /// Decode surfaces beyond the number the stream itself needs. Default 4,
    /// at most 24.
    ///
    /// Decoded frames wait in them until they are received. When they run
    /// out within one packet, waiting frames are moved to separate GPU
    /// memory, which costs a copy and is otherwise invisible.
    pub extra_surfaces: u32,
    /// How many decoded frames may wait before `send_packet` answers
    /// [`Error::QueueFull`]. Default 8, at least 1. One packet may still
    /// add several frames beyond it.
    pub queue_limit: usize,
    /// The largest coded size the stream will change to, if known. A change
    /// of size up to this one reuses the hardware decoder instead of making
    /// a new one; it costs the GPU memory of the larger size from the start.
    /// Default: the size the stream starts with (an AV1 stream states its
    /// own maximum). It has no effect if the larger of each side, of this and
    /// of the stream's size, is more macroblocks than the GPU takes, which
    /// `Driver::capabilities` tells. VP8, MPEG and VC-1 get a new decoder at
    /// every change of size, and for them it has no effect either.
    ///
    /// A VP9 stream may grow without a key frame. The pictures it still refers
    /// to are then in the old decoder, so growing beyond this size gives
    /// [`Error::UnsupportedStream`], and [`Error::InvalidStream`] for pictures
    /// that refer to one lost that way, until the next key frame.
    pub max_size: Option<(u32, u32)>,
    /// AV1 packets are in the length-delimited format of the specification's
    /// Annex B: each is one `temporal_unit()`, its size in front. Default off.
    pub av1_annex_b: bool,
    /// Which operating point of a scalable AV1 stream to decode, 0 to 31. The
    /// default 0 is the best quality. A stream without this point is refused
    /// with [`Error::InvalidConfig`].
    pub av1_operating_point: u8,
    /// Give every spatial layer of an AV1 picture as a frame of its own,
    /// rather than the highest alone. Default off.
    pub av1_all_layers: bool,
    /// How threads wait for the GPU, in the context [`Decoder::new`] makes.
    /// Default [`Wait::Auto`]. `Decoder::with_device` ignores it, as its context
    /// is already there: see `CudaContext::create_waiting`.
    ///
    /// [`Decoder::new`]: crate::Decoder::new
    pub wait: Wait,
    /// One deliberate mistake, for the negative controls.
    #[cfg(feature = "fault-injection")]
    #[doc(hidden)]
    pub fault: Option<Fault>,
}

/// A deliberate mistake.
#[cfg(feature = "fault-injection")]
#[doc(hidden)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fault {
    /// No picture can be copied out of its surface: the decoder is taken to
    /// have changed its size.
    CopyFails,
    /// The picture with this number, from 1 in decoding order, is not decoded.
    DecodeFails(u32),
    /// Lose the memory of the first frame that is moved.
    LeakMoved,
    /// Read the surface with its width as its pitch.
    WrongPitch,
    /// Start the luma plane one row too low.
    WrongCrop,
    /// Lose the third frame.
    DropFrame,
    /// Panic inside the third display callback.
    Panic,
}

impl Config {
    /// The defaults for a codec.
    #[must_use]
    pub fn new(codec: Codec) -> Self {
        Self {
            codec,
            device: 0,
            low_delay: false,
            extra_surfaces: 4,
            queue_limit: 8,
            max_size: None,
            av1_annex_b: false,
            av1_operating_point: 0,
            av1_all_layers: false,
            wait: Wait::Auto,
            #[cfg(feature = "fault-injection")]
            fault: None,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        let bad = |reason| Err(Error::InvalidConfig { reason });
        if self.extra_surfaces > 24 {
            return bad("extra_surfaces is above 24");
        }
        if self.queue_limit == 0 {
            return bad("queue_limit is 0: no frame could ever be received");
        }
        if self.av1_operating_point > 31 {
            return bad("av1_operating_point is above 31");
        }
        if let Some((w, h)) = self.max_size {
            if w == 0 || h == 0 || w > 16384 || h > 16384 {
                return bad("max_size is empty or above 16384x16384");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid_for_every_codec() {
        for codec in Codec::ALL {
            Config::new(codec).validate().unwrap();
        }
    }

    #[test]
    fn nonsense_is_refused() {
        let base = Config::new(Codec::Hevc);
        for config in [
            Config {
                extra_surfaces: 25,
                ..base.clone()
            },
            Config {
                queue_limit: 0,
                ..base.clone()
            },
            Config {
                av1_operating_point: 32,
                ..base.clone()
            },
            Config {
                max_size: Some((0, 64)),
                ..base.clone()
            },
            Config {
                max_size: Some((64, 16385)),
                ..base.clone()
            },
        ] {
            assert!(matches!(
                config.validate(),
                Err(Error::InvalidConfig { .. })
            ));
        }
    }
}
