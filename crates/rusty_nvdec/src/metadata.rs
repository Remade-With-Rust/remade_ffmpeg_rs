//! What a stream says about a picture beside the picture itself: SEI messages
//! in H.264 and HEVC, metadata OBUs in AV1.

use crate::bitstream::Bits;
use crate::Codec;

/// How many messages of one picture are kept. The smallest take three bytes
/// of the stream and many times that in memory.
#[cfg_attr(
    not(any(
        test,
        all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )
    )),
    allow(dead_code)
)]
pub(crate) const MOST_MESSAGES: usize = 256;

/// One message the stream carries with a picture.
///
/// HDR10 streams usually send [`Metadata::MasteringDisplay`] and
/// [`Metadata::ContentLight`] with key pictures only; they then hold until the
/// next ones.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Metadata {
    /// The display the picture was mastered on (SMPTE ST 2086).
    MasteringDisplay(MasteringDisplay),
    /// Content light level (CTA-861.3), in cd/m2; 0 is unknown.
    ContentLight {
        /// The brightest pixel (MaxCLL).
        max: u16,
        /// The highest average of a picture (MaxFALL).
        max_average: u16,
    },
    /// A message registered with ITU-T T.35, from its country code on. HDR10+
    /// (SMPTE ST 2094-40) and closed captions (CTA-608 and CTA-708) are such
    /// messages; this crate does not take them apart.
    ItuT35(Vec<u8>),
    /// User data of an MPEG-2 picture, without its start code. Closed captions
    /// are in here, after the letters `GA94`.
    UserData(Vec<u8>),
    /// A time code: of an HEVC or AV1 stream. HEVC may give several.
    TimeCode(TimeCode),
    /// Any other message, as the driver's parser hands it over.
    Other {
        /// The SEI payload type, or the AV1 metadata type.
        kind: u8,
        /// The message without its type and size.
        payload: Vec<u8>,
    },
}

/// The display a picture was mastered on, in the units of the HEVC message.
/// AV1's, which are finer or coarser, are rounded to them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct MasteringDisplay {
    /// CIE 1931 x and y of the red primary, in steps of 0.00002.
    pub red: (u16, u16),
    /// Of the green primary.
    pub green: (u16, u16),
    /// Of the blue primary.
    pub blue: (u16, u16),
    /// Of the white point.
    pub white: (u16, u16),
    /// The highest luminance, in steps of 0.0001 cd/m2.
    pub max_luminance: u32,
    /// The lowest luminance, in steps of 0.0001 cd/m2.
    pub min_luminance: u32,
}

/// A time code (SMPTE ST 12-1). A part the stream leaves out is as in the
/// picture before.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct TimeCode {
    /// Hours.
    pub hours: Option<u8>,
    /// Minutes.
    pub minutes: Option<u8>,
    /// Seconds.
    pub seconds: Option<u8>,
    /// Frames, or fields if the stream counts those.
    pub frames: u16,
    /// Frame numbers were left out before this one (drop-frame counting).
    pub dropped: bool,
    /// The time does not follow on from the one before.
    pub discontinuity: bool,
}

impl Metadata {
    /// Reads one message and appends what it says to `out`.
    #[cfg_attr(
        not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn read(codec: Codec, kind: u8, payload: &[u8], out: &mut Vec<Self>) {
        let read = match (codec, kind) {
            (Codec::H264 | Codec::Hevc, 137) => native_mastering(payload),
            (Codec::Av1, 2) => av1_mastering(payload),
            (Codec::H264 | Codec::Hevc, 144) => native_light(payload),
            (Codec::Av1, 1) => content_light(payload),
            (Codec::H264 | Codec::Hevc | Codec::Av1, 4) => Some(Self::ItuT35(payload.to_vec())),
            (Codec::Mpeg2, 5) => Some(Self::UserData(payload.to_vec())),
            (Codec::Hevc, 136) => {
                let before = out.len();
                hevc_time_codes(payload, out);
                if out.len() > before {
                    return;
                }
                None
            }
            (Codec::Av1, 5) => clock(&mut Bits::new(payload)).map(Self::TimeCode),
            _ => None,
        };
        out.push(read.unwrap_or_else(|| Self::Other {
            kind,
            payload: payload.to_vec(),
        }));
    }
}

/// The mastering display of AV1. Its units are not those of
/// [`MasteringDisplay`].
fn av1_mastering(payload: &[u8]) -> Option<Metadata> {
    let mut b = Bits::new(payload);
    let mut points = [(0, 0); 4];
    for (x, y) in &mut points {
        for v in [x, y] {
            // 0.16 fixed point; the result fits, being at most 50000.
            *v = ((b.bits(16)? * 50_000 + 0x8000) >> 16) as u16;
        }
    }
    let (max, min) = (b.bits(32)?, b.bits(32)?);
    // 24.8 and 18.14 fixed point.
    let scale = |v: u32, bits: u32| {
        let v = (u64::from(v) * 10_000 + (1 << (bits - 1))) >> bits;
        u32::try_from(v).unwrap_or(u32::MAX)
    };
    let [red, green, blue, white] = points;
    Some(Metadata::MasteringDisplay(MasteringDisplay {
        red,
        green,
        blue,
        white,
        max_luminance: scale(max, 8),
        min_luminance: scale(min, 14),
    }))
}

fn content_light(payload: &[u8]) -> Option<Metadata> {
    let mut b = Bits::new(payload);
    Some(Metadata::ContentLight {
        max: b.bits(16)? as u16,
        max_average: b.bits(16)? as u16,
    })
}

/// The driver reads the two HDR10 messages of H.264 and HEVC and hands over
/// native numbers. Of the mastering display: the x of green, blue and red,
/// their y, the white point, and the two luminances.
fn native_mastering(payload: &[u8]) -> Option<Metadata> {
    let p: &[u8; 24] = payload.first_chunk()?;
    let short = |i: usize| u16::from_le_bytes([p[2 * i], p[2 * i + 1]]);
    let long = |at: usize| u32::from_le_bytes([p[at], p[at + 1], p[at + 2], p[at + 3]]);
    Some(Metadata::MasteringDisplay(MasteringDisplay {
        green: (short(0), short(3)),
        blue: (short(1), short(4)),
        red: (short(2), short(5)),
        white: (short(6), short(7)),
        max_luminance: long(16),
        min_luminance: long(20),
    }))
}

/// See [`native_mastering`].
fn native_light(payload: &[u8]) -> Option<Metadata> {
    let &[a, b, c, d] = payload.first_chunk()?;
    Some(Metadata::ContentLight {
        max: u16::from_le_bytes([a, b]),
        max_average: u16::from_le_bytes([c, d]),
    })
}

/// The driver reads this message itself and hands over a `HEVCSEITIMECODE`:
/// up to three `HEVCTIMECODESET`s, and how many. Appends nothing if there is
/// none in it.
fn hevc_time_codes(payload: &[u8], out: &mut Vec<Metadata>) {
    use crate::abi::{HEVCSEITIMECODE, HEVCTIMECODESET as Set};
    use core::mem::{offset_of, size_of};
    if payload.len() != size_of::<HEVCSEITIMECODE>() {
        return;
    }
    let count = payload[offset_of!(HEVCSEITIMECODE, num_clock_ts)];
    let sets = payload.chunks_exact(size_of::<Set>());
    let codes = sets
        .take(count.min(3).into())
        .filter(|set| set[offset_of!(Set, clock_timestamp_flag)] != 0)
        .map(|set| {
            let full = set[offset_of!(Set, full_timestamp_flag)] != 0;
            let part = |flag: usize, value: usize| (full || set[flag] != 0).then_some(set[value]);
            let frames = offset_of!(Set, n_frames);
            Metadata::TimeCode(TimeCode {
                hours: part(offset_of!(Set, hours_flag), offset_of!(Set, hours_value)),
                minutes: part(
                    offset_of!(Set, minutes_flag),
                    offset_of!(Set, minutes_value),
                ),
                seconds: part(
                    offset_of!(Set, seconds_flag),
                    offset_of!(Set, seconds_value),
                ),
                frames: u16::from_le_bytes([set[frames], set[frames + 1]]),
                dropped: set[offset_of!(Set, cnt_dropped_flag)] != 0,
                discontinuity: set[offset_of!(Set, discontinuity_flag)] != 0,
            })
        });
    out.extend(codes);
}

/// The time of an AV1 message.
fn clock(b: &mut Bits<'_>) -> Option<TimeCode> {
    b.bits(5)?; // counting_type
    let full = b.bit()?;
    let discontinuity = b.bit()?;
    let dropped = b.bit()?;
    let frames = b.bits(9)? as u16;
    let (mut hours, mut minutes, mut seconds) = (None, None, None);
    if full || b.bit()? {
        seconds = Some(b.bits(6)? as u8);
        if full || b.bit()? {
            minutes = Some(b.bits(6)? as u8);
            if full || b.bit()? {
                hours = Some(b.bits(5)? as u8);
            }
        }
    }
    Some(TimeCode {
        hours,
        minutes,
        seconds,
        frames,
        dropped,
        discontinuity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(codec: Codec, kind: u8, payload: &[u8]) -> Vec<Metadata> {
        let mut out = Vec::new();
        Metadata::read(codec, kind, payload, &mut out);
        out
    }

    /// `(value, bits)` fields as bytes.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        for &(value, n) in fields {
            bits.extend((0..n).rev().map(|i| value >> i & 1 == 1));
        }
        let byte = |c: &[bool]| (0..8).fold(0, |v, i| v << 1 | u8::from(c.get(i) == Some(&true)));
        bits.chunks(8).map(byte).collect()
    }

    /// The display P3 at 1000 cd/m2, as both codecs write it.
    #[test]
    fn mastering_display_is_the_same_in_hevc_and_av1() {
        let expected = MasteringDisplay {
            red: (34000, 16000),
            green: (13250, 34500),
            blue: (7500, 3000),
            white: (15635, 16450),
            max_luminance: 10_000_000,
            min_luminance: 50,
        };
        let point = |(x, y): (u16, u16)| [(u32::from(x), 16), (u32::from(y), 16)];
        let e = &expected;
        let hevc = [point(e.green), point(e.blue), point(e.red), point(e.white)].concat();
        let hevc = pack(&[&hevc[..], &[(e.max_luminance, 32), (e.min_luminance, 32)]].concat());
        // 0.68, 0.32 and so on times 65536; 1000 times 256; 0.005 times 16384.
        let av1 = pack(&[
            (44564, 16),
            (20972, 16),
            (17367, 16),
            (45220, 16),
            (9830, 16),
            (3932, 16),
            (20493, 16),
            (21561, 16),
            (256_000, 32),
            (82, 32),
        ]);
        let expected = [Metadata::MasteringDisplay(expected)];
        // What the driver was seen to make of it.
        let driver = [
            0xc2, 0x33, 0x4c, 0x1d, 0xd0, 0x84, 0xc4, 0x86, 0xb8, 0x0b, 0x80, 0x3e, 0x13, 0x3d,
            0x42, 0x40, 0x80, 0x96, 0x98, 0, 0x32, 0, 0, 0,
        ];
        assert_eq!(native_display(&driver), hevc);
        let hevc = driver;
        assert_eq!(read(Codec::Hevc, 137, &hevc), expected);
        assert_eq!(read(Codec::H264, 137, &hevc), expected);
        assert_eq!(read(Codec::Av1, 2, &av1), expected);
        // The same type number means something else, or nothing, elsewhere.
        assert!(matches!(
            read(Codec::Av1, 137, &hevc)[..],
            [Metadata::Other { kind: 137, .. }]
        ));
    }

    /// The mastering display of both codecs as it was read before.
    fn mastering(payload: &[u8], av1: bool) -> Option<Metadata> {
        let mut b = Bits::new(payload);
        let mut points = [(0, 0); 4];
        for (x, y) in &mut points {
            for v in [x, y] {
                let raw = b.bits(16)?;
                // 0.16 fixed point; the result fits, being at most 50000.
                *v = if av1 {
                    (raw * 50_000 + 0x8000) >> 16
                } else {
                    raw
                } as u16;
            }
        }
        let (max, min) = (b.bits(32)?, b.bits(32)?);
        // 24.8 and 18.14 fixed point.
        let scale = |v: u32, bits: u32| {
            let v = (u64::from(v) * 10_000 + (1 << (bits - 1))) >> bits;
            u32::try_from(v).unwrap_or(u32::MAX)
        };
        let (max_luminance, min_luminance) = if av1 {
            (scale(max, 8), scale(min, 14))
        } else {
            (max, min)
        };
        let [red, green, blue] = if av1 {
            [points[0], points[1], points[2]]
        } else {
            [points[2], points[0], points[1]]
        };
        Some(Metadata::MasteringDisplay(MasteringDisplay {
            red,
            green,
            blue,
            white: points[3],
            max_luminance,
            min_luminance,
        }))
    }

    /// Native numbers of so many bytes, turned back into those of the stream.
    fn turned(numbers: &[u8], size: usize) -> Vec<u8> {
        let turn = |c: &[u8]| c.iter().rev().copied().collect::<Vec<u8>>();
        numbers.chunks(size).flat_map(turn).collect()
    }

    /// The driver's mastering display as the message has it: the driver puts the
    /// three x in front of the three y.
    fn native_display(payload: &[u8]) -> Vec<u8> {
        let Some((points, luminance)) = payload.split_at_checked(16) else {
            return Vec::new();
        };
        let points = turned(points, 2);
        let point = |x: usize, y: usize| [&points[2 * x..][..2], &points[2 * y..][..2]].concat();
        let order = [point(0, 3), point(1, 4), point(2, 5), point(6, 7)];
        [order.concat(), turned(luminance, 4)].concat()
    }

    /// Payloads of any length and content are read as they were through the
    /// stream's own form.
    #[test]
    fn hdr10_messages_are_read_as_before() {
        use crate::bitstream::tests::random_bytes;
        let mut seed = 4;
        for _ in 0..50_000 {
            let payload = random_bytes(&mut seed, 30);
            let whole = |kind| Metadata::Other {
                kind,
                payload: payload.clone(),
            };
            for (codec, kind, old) in [
                (
                    Codec::H264,
                    137,
                    mastering(&native_display(&payload), false),
                ),
                (Codec::Hevc, 144, content_light(&turned(&payload, 2))),
                (Codec::Av1, 2, mastering(&payload, true)),
            ] {
                let old = old.unwrap_or_else(|| whole(kind));
                assert_eq!(read(codec, kind, &payload), [old], "{payload:02x?}");
            }
        }
    }

    /// Which types mean something, in which codec. Every other message is handed
    /// over as it is.
    #[test]
    fn a_type_is_read_only_in_its_codecs() {
        let known = |codec, kind| match (codec, kind) {
            (Codec::H264, 4) => "ItuT35",
            (Codec::H264, 137) => "MasteringDisplay",
            (Codec::H264, 144) => "ContentLight",
            (Codec::Hevc, 4) => "ItuT35",
            (Codec::Hevc, 136) => "TimeCode",
            (Codec::Hevc, 137) => "MasteringDisplay",
            (Codec::Hevc, 144) => "ContentLight",
            (Codec::Av1, 1) => "ContentLight",
            (Codec::Av1, 2) => "MasteringDisplay",
            (Codec::Av1, 4) => "ItuT35",
            (Codec::Av1, 5) => "TimeCode",
            (Codec::Mpeg2, 5) => "UserData",
            _ => "Other",
        };
        // Long enough for every message, and with one time code in it.
        let payload = [1; 64];
        for codec in Codec::ALL {
            for kind in 0..=255 {
                let [message] = &read(codec, kind, &payload)[..] else {
                    panic!("not one message: {codec:?} {kind}");
                };
                let name = match message {
                    Metadata::MasteringDisplay(_) => "MasteringDisplay",
                    Metadata::ContentLight { .. } => "ContentLight",
                    Metadata::TimeCode(_) => "TimeCode",
                    Metadata::ItuT35(bytes) if bytes[..] == payload => "ItuT35",
                    Metadata::UserData(bytes) if bytes[..] == payload => "UserData",
                    Metadata::Other {
                        kind: k,
                        payload: p,
                    } if *k == kind && p[..] == payload => "Other",
                    _ => "changed",
                };
                assert_eq!(name, known(codec, kind), "{codec:?} {kind}");
            }
        }
    }

    #[test]
    fn light_level_and_t35() {
        let light = [Metadata::ContentLight {
            max: 1000,
            max_average: 400,
        }];
        assert_eq!(read(Codec::Hevc, 144, &[232, 3, 144, 1]), light);
        assert_eq!(read(Codec::Av1, 1, &[3, 232, 1, 144]), light);
        let caption = b"\xb5\x00\x31GA94\x03".to_vec();
        let expected = [Metadata::ItuT35(caption.clone())];
        assert_eq!(read(Codec::H264, 4, &caption), expected);
    }

    #[test]
    fn time_codes() {
        let time = |hours, minutes, seconds, frames, dropped| {
            Metadata::TimeCode(TimeCode {
                hours,
                minutes,
                seconds,
                frames,
                dropped,
                discontinuity: false,
            })
        };
        // Two clocks: a full one, as the driver was seen to give it, and one
        // with seconds alone.
        let full = [
            0, 0, 0, 0, 17, 0, 1, 0, 0, 1, 0, 1, 33, 44, 12, 0, 0, 0, 0, 0,
        ];
        let part = [0, 0, 0, 0, 18, 0, 1, 0, 0, 0, 0, 0, 34, 0, 0, 1, 0, 0, 0, 0];
        let hevc = [full, part, [0; 20]].concat();
        let hevc = [&hevc[..], &[2, 0, 0, 0]].concat();
        let expected = [
            time(Some(12), Some(44), Some(33), 17, true),
            time(None, None, Some(34), 18, false),
        ];
        assert_eq!(read(Codec::Hevc, 136, &hevc), expected);
        let av1 = [
            (4, 5),
            (1, 1),
            (0, 1),
            (1, 1),
            (17, 9),
            (33, 6),
            (44, 6),
            (12, 5),
            (0, 5),
        ];
        let av1 = pack(&av1);
        assert_eq!(read(Codec::Av1, 5, &av1), expected[..1]);
    }

    /// Too short: handed over as it is.
    #[test]
    fn damage_is_passed_on_unread() {
        for (codec, kind) in [
            (Codec::Hevc, 136),
            (Codec::Hevc, 137),
            (Codec::Hevc, 144),
            (Codec::Av1, 1),
            (Codec::Av1, 2),
            (Codec::Av1, 5),
        ] {
            for payload in [&[][..], &[0xff, 0xff]] {
                let whole = Metadata::Other {
                    kind,
                    payload: payload.to_vec(),
                };
                assert_eq!(read(codec, kind, payload), [whole], "{codec:?} {kind}");
            }
        }
    }
}
