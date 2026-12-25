//! The little of the bitstreams this crate reads itself, because the driver's
//! parser does not say it: VP9 frame headers and superframes, and H.264 slice
//! types (AV1 is in `av1`). All of it is safe code over borrowed bytes, and damaged input only
//! ever gives `None`.

/// Reads bits, most significant first.
pub(crate) struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    pub fn bit(&mut self) -> Option<bool> {
        let byte = self.data.get(self.at / 8)?;
        let bit = byte >> (7 - self.at % 8) & 1;
        self.at += 1;
        Some(bit == 1)
    }

    /// At most 32 bits.
    pub fn bits(&mut self, n: u32) -> Option<u32> {
        let end = self.at + n as usize;
        if n == 0 {
            return Some(0);
        }
        if end > self.data.len() * 8 {
            return None;
        }
        let value = self.window() >> (64 - n);
        self.at = end;
        Some(value as u32)
    }

    /// The next bits, 57 at least, from the top down. After the end of the
    /// data come zeros.
    fn window(&self) -> u64 {
        let rest = self.data.get(self.at / 8..).unwrap_or(&[]);
        let word = match rest.first_chunk::<8>() {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => {
                let mut bytes = [0; 8];
                for (to, from) in bytes.iter_mut().zip(rest) {
                    *to = *from;
                }
                u64::from_be_bytes(bytes)
            }
        };
        word << (self.at % 8)
    }

    /// Skips an AV1 `uvlc()`.
    pub fn uvlc(&mut self) -> Option<()> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
        }
        if zeros < 32 {
            self.bits(zeros)?;
        }
        Some(())
    }

    /// An H.264 `ue(v)` below 2^16.
    fn ue(&mut self) -> Option<u32> {
        let zeros = self.window().leading_zeros();
        if zeros > 16 {
            return None;
        }
        self.at += zeros as usize;
        Some(self.bits(zeros + 1)? - 1)
    }
}

/// What the start of a VP9 frame says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Vp9Frame {
    /// Nothing is coded: the picture in this reference slot is shown again.
    ShowExisting(usize),
    /// A coded picture.
    Coded {
        /// A key frame: nothing before it matters any more.
        key: bool,
        /// The reference slots it is written to, one bit each.
        refresh: u8,
        /// The reference slots it is predicted from.
        refs: Option<[usize; 3]>,
        /// The reference slot whose picture size it takes, if it does not
        /// state its own.
        size_from: Option<usize>,
    },
    /// A key frame or intra-only frame that is not 4:2:0.
    NotYuv420 {
        bit_depth: u8,
        /// Horizontal and vertical subsampling.
        subsampling: (bool, bool),
        width: u32,
        height: u32,
    },
}

impl Vp9Frame {
    /// Reads the first bytes of the uncompressed header (section 6.2 of the
    /// VP9 bitstream specification).
    pub fn parse(data: &[u8]) -> Option<Self> {
        const SYNC: u32 = 0x49_83_42;
        let mut b = Bits::new(data);
        if b.bits(2)? != 2 {
            return None;
        }
        let profile = b.bits(1)? | b.bits(1)? << 1;
        if profile == 3 && b.bit()? {
            return None;
        }
        if b.bit()? {
            return Some(Self::ShowExisting(b.bits(3)? as usize));
        }
        let key = !b.bit()?;
        let shown = b.bit()?;
        let resilient = b.bit()?;
        if !key {
            let intra = !shown && b.bit()?;
            if !resilient {
                b.bits(2)?;
            }
            if intra {
                if b.bits(24)? != SYNC {
                    return None;
                }
                // Without one it is 8-bit 4:2:0.
                if profile > 0 {
                    let (bit_depth, subsampling) = color_config(&mut b, profile)?;
                    if profile % 2 == 1 {
                        b.bits(8)?; // refresh_frame_flags
                        return Some(Self::NotYuv420 {
                            bit_depth,
                            subsampling,
                            width: b.bits(16)? + 1,
                            height: b.bits(16)? + 1,
                        });
                    }
                }
            }
            let refresh = b.bits(8)? as u8;
            let (mut refs, mut size_from) = (None, None);
            if !intra {
                let mut slots = [0; 3];
                for slot in &mut slots {
                    *slot = b.bits(3)? as usize;
                    b.bit()?; // sign bias
                }
                refs = Some(slots);
                for slot in slots {
                    if b.bit()? {
                        size_from = Some(slot);
                        break;
                    }
                }
            }
            return Some(Self::Coded {
                key: false,
                refresh,
                refs,
                size_from,
            });
        }
        if b.bits(24)? != SYNC {
            return None;
        }
        if profile % 2 == 1 {
            let (bit_depth, subsampling) = color_config(&mut b, profile)?;
            return Some(Self::NotYuv420 {
                bit_depth,
                subsampling,
                width: b.bits(16)? + 1,
                height: b.bits(16)? + 1,
            });
        }
        Some(Self::Coded {
            key: true,
            refresh: 0xff,
            refs: None,
            size_from: None,
        })
    }
}

/// `color_config()` of a VP9 header: bits per sample, and whether chroma is
/// halved in width and in height.
fn color_config(b: &mut Bits, profile: u32) -> Option<(u8, (bool, bool))> {
    const SRGB: u32 = 7;
    let bit_depth = match profile > 1 {
        false => 8,
        true if b.bit()? => 12,
        true => 10,
    };
    let odd = profile % 2 == 1;
    let srgb = b.bits(3)? == SRGB;
    if !srgb {
        b.bit()?; // color_range
    }
    let mut subsampling = (!odd, !odd);
    if odd {
        if !srgb {
            subsampling = (b.bit()?, b.bit()?);
        }
        b.bit()?; // reserved
    }
    Some((bit_depth, subsampling))
}

/// The frames of a VP9 packet: one, or those of a superframe (annex B of the
/// VP9 specification).
pub(crate) fn vp9_frames(packet: &[u8]) -> impl Iterator<Item = &[u8]> {
    let index = superframe_index(packet);
    let (sizes, width) = index.unwrap_or((&[], 1));
    let mut rest = packet;
    let parts = sizes.chunks(width).filter_map(move |size| {
        let size = size.iter().rev().fold(0, |n, &b| n << 8 | usize::from(b));
        let (frame, after) = rest.split_at(size.min(rest.len()));
        rest = after;
        (!frame.is_empty()).then_some(frame)
    });
    let whole = index.is_none().then_some(packet);
    whole.into_iter().chain(parts)
}

/// The sizes in a superframe's index, and the bytes each takes.
fn superframe_index(packet: &[u8]) -> Option<(&[u8], usize)> {
    let marker = *packet.last()?;
    if marker & 0xe0 != 0xc0 {
        return None;
    }
    let count = usize::from(marker & 7) + 1;
    let width = usize::from(marker >> 3 & 3) + 1;
    let start = packet.len().checked_sub(2 + count * width)?;
    if packet[start] != marker {
        return None;
    }
    let sizes = &packet[start + 1..packet.len() - 1];
    let total: usize = sizes
        .chunks(width)
        .map(|size| size.iter().rev().fold(0, |n, &b| n << 8 | usize::from(b)))
        .sum();
    (total <= start).then_some((sizes, width))
}

/// What follows a start code, with the NAL unit's header.
fn after_start_code(slice: &[u8]) -> Option<&[u8]> {
    match slice {
        [0, 0, 1, nal @ ..] | [0, 0, 0, 1, nal @ ..] => Some(nal),
        _ => {
            let one = slice.iter().position(|&b| b != 0)?;
            Some(&slice[one + 1..])
        }
    }
}

/// Why no NVDEC can decode an H.264 picture, if its slices are of a kind
/// only the Extended profile has. The hardware does not refuse them: it
/// decodes them as something else. `slice` starts with a start code.
pub(crate) fn h264_slice_refusal(slice: &[u8]) -> Option<&'static str> {
    let (&header, data) = after_start_code(slice)?.split_first()?;
    match header & 31 {
        2..=4 => return Some("H.264 data partitioning (Extended profile) is not supported"),
        1 | 5 => {}
        _ => return None,
    }
    // `first_mb_in_slice` and `slice_type`, both `ue(v)`. The first takes at
    // most 33 bits, which leaves 31; a legal type takes 7 at most.
    let kind = match data.first_chunk::<8>() {
        Some(bytes) => {
            let word = u64::from_be_bytes(*bytes);
            let zeros = word.leading_zeros();
            if zeros > 16 {
                return None;
            }
            let rest = word << (2 * zeros + 1);
            match rest.leading_zeros() {
                zeros @ 0..=7 => (rest >> (63 - 2 * zeros)) as u32 - 1,
                _ => slice_type(data)?,
            }
        }
        None => slice_type(data)?,
    };
    // 3 and 4 are SP and SI; 5 to 9 are the same types, for the whole picture.
    matches!(kind % 5, 3 | 4)
        .then_some("H.264 SP and SI slices (Extended profile) are not supported")
}

/// The type of a slice that is too short for one load, or has no legal type.
#[cold]
#[inline(never)]
fn slice_type(data: &[u8]) -> Option<u32> {
    let mut b = Bits::new(data);
    b.ue()?;
    b.ue()
}

/// Tools an HEVC picture uses that only the 16-bit and high throughput
/// profiles have.
#[derive(Clone, Copy, Default)]
pub(crate) struct HevcTools {
    pub bypass_alignment: bool,
    pub extended_precision: bool,
    /// Tiles and wavefronts in the same picture.
    pub tiles_and_wavefronts: bool,
    pub bit_depth: u8,
}

impl HevcTools {
    /// Why NVDEC cannot decode the picture. The driver does not refuse these
    /// tools in pictures of up to 12 bits, so it is done here. Extended
    /// precision changes nothing up to 9 bits: the range of a coefficient is
    /// the larger of 15 bits and the depth plus 6.
    pub fn refusal(self) -> Option<&'static str> {
        if self.bypass_alignment {
            Some("HEVC CABAC bypass alignment (high throughput profile) is not supported")
        } else if self.extended_precision && self.bit_depth > 9 {
            Some("HEVC extended precision above 9 bits (16-bit profiles) is not supported")
        } else if self.tiles_and_wavefronts {
            Some("HEVC tiles and wavefronts in one picture (high throughput profile) are not supported")
        } else {
            None
        }
    }
}

/// Chroma format (`chroma_format_idc`), bit depth, width and height from the
/// first HEVC sequence header in `data` if that is deeper than the 12 bits
/// NVIDIA's parser knows. It says nothing about such a stream.
pub(crate) fn hevc_too_deep(data: &[u8]) -> Option<(u32, u8, u32, u32)> {
    let start = data.windows(5).position(|w| {
        w[..3] == [0, 0, 1] && w[3] & 0x7e == 33 << 1 && w[3] & 1 == 0 && w[4] >> 3 == 0
    })?;
    // More than the fields that are read here can take.
    let raw = &data[start + 5..data.len().min(start + 5 + 256)];
    let mut sps = Vec::with_capacity(raw.len());
    for &b in raw {
        if !(b == 3 && sps.ends_with(&[0, 0])) {
            sps.push(b);
        }
    }
    let mut b = Bits::new(&sps);
    b.bits(4)?;
    let layers = b.bits(3)?;
    b.bit()?;
    // The profile and level, then those of the lower temporal layers.
    let mut skip = 96;
    if layers > 0 {
        let mut ahead = Bits::new(sps.get(1 + 12..)?);
        for _ in 0..layers {
            skip += u32::from(ahead.bit()?) * 88 + u32::from(ahead.bit()?) * 8;
        }
        skip += 16;
    }
    for _ in 0..skip {
        b.bit()?;
    }
    b.ue()?;
    let chroma = b.ue()?;
    if chroma == 3 {
        b.bit()?;
    }
    let (width, height) = (b.ue()?, b.ue()?);
    if b.bit()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    let depth = 8 + b.ue()?.max(b.ue()?);
    (13..=16)
        .contains(&depth)
        .then_some((chroma, depth as u8, width, height))
}

/// Whether an H.264 slice, start code included, is of an IDR picture.
pub(crate) fn h264_is_idr(slice: &[u8]) -> bool {
    let header = after_start_code(slice).and_then(<[u8]>::first);
    header.is_some_and(|b| b & 31 == 5)
}

/// The size in the header of a VP8 key frame; `None` for other frames.
pub(crate) fn vp8_key_size(frame: &[u8]) -> Option<(u32, u32)> {
    // The lowest bit of the tag is clear in a key frame. The start code and
    // two sizes of 14 bits, each below two bits of scaling, follow the tag.
    let &[tag, _, _, 0x9d, 0x01, 0x2a, w0, w1, h0, h1, ..] = frame else {
        return None;
    };
    let size = |low, high| u32::from(u16::from_le_bytes([low, high]) & 0x3fff);
    (tag & 1 == 0).then(|| (size(w0, w1), size(h0, h1)))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The reader as it was: one bit at a time.
    struct Slow<'a>(Bits<'a>);

    impl Slow<'_> {
        fn bits(&mut self, n: u32) -> Option<u32> {
            let mut value = 0;
            for _ in 0..n {
                value = value << 1 | u32::from(self.0.bit()?);
            }
            Some(value)
        }

        fn ue(&mut self) -> Option<u32> {
            let mut zeros = 0;
            while !self.0.bit()? {
                zeros += 1;
                if zeros > 16 {
                    return None;
                }
            }
            Some((1 << zeros) - 1 + self.bits(zeros)?)
        }
    }

    /// Numbers for tests: xorshift.
    pub(crate) fn random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Up to `most` random bytes, in some of which few bits are set.
    pub(crate) fn random_bytes(seed: &mut u64, most: u64) -> Vec<u8> {
        let (len, few) = (random(seed) % (most + 1), random(seed) % 3 == 0);
        let mut byte = || (random(seed) & if few { random(seed) & random(seed) } else { !0 }) as u8;
        (0..len).map(|_| byte()).collect()
    }

    #[test]
    fn bits_are_read_as_one_at_a_time() {
        let mut seed = 1;
        let (mut reads, mut ends) = (0, 0);
        while reads < 200_000 {
            let data = random_bytes(&mut seed, 24);
            let (mut new, mut old) = (Bits::new(&data), Slow(Bits::new(&data)));
            loop {
                let call = random(&mut seed) % 48;
                let (a, b) = match call {
                    0..=32 => (new.bits(call as u32), old.bits(call as u32)),
                    33..=40 => (new.ue(), old.ue()),
                    _ => (new.bit().map(u32::from), old.0.bit().map(u32::from)),
                };
                assert_eq!(a, b, "{call} in {data:02x?}");
                reads += 1;
                if a.is_none() {
                    ends += 1;
                    break;
                }
                assert_eq!(new.at, old.0.at, "{call} in {data:02x?}");
            }
        }
        assert!(ends > 1000);
    }

    #[test]
    fn hevc_tools_the_hardware_ignores() {
        let tools = |bypass_alignment, extended_precision, tiles_and_wavefronts, bit_depth| {
            HevcTools {
                bypass_alignment,
                extended_precision,
                tiles_and_wavefronts,
                bit_depth,
            }
            .refusal()
        };
        assert!(tools(true, false, false, 8).is_some());
        assert!(tools(false, true, false, 10).is_some());
        assert!(tools(false, true, false, 9).is_none());
        assert!(tools(false, false, true, 8).is_some());
        assert!(tools(false, false, false, 12).is_none());
    }

    /// A sequence header of 400x384 pixels, monochrome, 16 bits, and the same
    /// with other depths.
    #[test]
    fn hevc_deeper_than_the_parser_knows() {
        const START: &[u8] = &[
            0, 0, 1, 0x42, 1, 1, 4, 8, 0, 0, 3, 0, 1, 0xc8, 0, 0, 3, 0, 0, 0x5a,
        ];
        // sps id 0, chroma format 0, 400, 384, no cropping, then the depths.
        let size = "1 1 00000000110010001 00000000110000001 0";
        let with = |depths: &str| {
            let bits = format!("{size}{depths}").replace(' ', "") + "1000000000000000";
            let mut sps = START.to_vec();
            sps.extend(
                bits.as_bytes()
                    .chunks_exact(8)
                    .map(|byte| byte.iter().fold(0, |v, b| v << 1 | (b - b'0'))),
            );
            hevc_too_deep(&[&[0; 9], &sps[..]].concat())
        };
        assert_eq!(with("0001001 0001001"), Some((0, 16, 400, 384)));
        assert_eq!(with("00101 1"), None); // 12 bits
        assert_eq!(with("1 00110"), Some((0, 13, 400, 384)));
        assert_eq!(hevc_too_deep(&START[..18]), None);
        for n in 0..START.len() {
            assert_eq!(hevc_too_deep(&START[..n]), None);
        }
        for clip in [
            &include_bytes!("../tests/data/main.265")[..],
            include_bytes!("../tests/data/yuv444p12.265"),
        ] {
            assert_eq!(hevc_too_deep(clip), None);
        }
    }

    #[test]
    fn vp9_headers() {
        // From the start of real streams.
        let key = [0x82, 0x49, 0x83, 0x42, 0x00];
        let coded = |refresh, refs, size_from| {
            Some(Vp9Frame::Coded {
                key: refresh == 0xff,
                refresh,
                refs,
                size_from,
            })
        };
        assert_eq!(Vp9Frame::parse(&key), coded(0xff, None, None));
        assert_eq!(Vp9Frame::parse(&[0x88]), Some(Vp9Frame::ShowExisting(0)));
        assert_eq!(Vp9Frame::parse(&[0x8d]), Some(Vp9Frame::ShowExisting(5)));
        // Inter, shown, no error resilience: two bits of reset, the refresh
        // flags, references 1, 2 and 5, the size of the second.
        assert_eq!(
            Vp9Frame::parse(&[0b1000_0110, 0b0000_0001, 0b0100_1001, 0b0010_1001]),
            coded(0b0000_0101, Some([1, 2, 5]), Some(2))
        );
        // Hidden, intra only, error resilient.
        let hidden = [0b1000_0101, 0xa4, 0xc1, 0xa1, 0x01, 0x80];
        assert_eq!(Vp9Frame::parse(&hidden), coded(0b0000_0011, None, None));
        // Damaged: a wrong marker, a wrong sync code, too short.
        assert_eq!(Vp9Frame::parse(&[0x42, 0x49, 0x83, 0x42]), None);
        assert_eq!(Vp9Frame::parse(&[0x82, 0x49, 0x83, 0x43]), None);
        assert_eq!(Vp9Frame::parse(&[0x82, 0x49]), None);
        assert_eq!(Vp9Frame::parse(&[]), None);
    }

    fn bytes(bits: &str) -> Vec<u8> {
        let bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').collect();
        let byte = |c: &[u8]| (0..8).fold(0, |v, i| v << 1 | u8::from(c.get(i) == Some(&b'1')));
        bits.chunks(8).map(byte).collect()
    }

    #[test]
    fn vp9_other_than_420_is_recognised() {
        let sync = "01001001 10000011 01000010";
        let size = format!("{:016b}{:016b}", 351, 287);
        let not_420 = |bit_depth, subsampling| {
            Some(Vp9Frame::NotYuv420 {
                bit_depth,
                subsampling,
                width: 352,
                height: 288,
            })
        };
        // Marker, profile, new frame, type, shown, resilient, and then
        // intra-only; the color space, range, subsampling and a zero.
        for (header, expected) in [
            // Key frames: profile 1 in 4:4:4, 4:2:2 and sRGB, profile 3.
            (
                format!("10 10 0 0 1 0 {sync} 001 0 0 0 0"),
                not_420(8, (false, false)),
            ),
            (
                format!("10 10 0 0 1 0 {sync} 001 0 1 0 0"),
                not_420(8, (true, false)),
            ),
            (
                format!("10 10 0 0 1 0 {sync} 111 0"),
                not_420(8, (false, false)),
            ),
            (
                format!("10 11 0 0 0 1 0 {sync} 1 001 0 0 0 0"),
                not_420(12, (false, false)),
            ),
            // Intra-only frames have the slots they go to in front of the
            // size; those that are not resilient say what to reset.
            (
                format!("10 10 0 1 0 1 1 {sync} 001 0 0 0 0 00000001"),
                not_420(8, (false, false)),
            ),
            (
                format!("10 10 0 1 0 0 1 11 {sync} 001 0 0 1 0 00000001"),
                not_420(8, (false, true)),
            ),
            // Profile 2 is 4:2:0.
            (
                format!("10 01 0 1 0 1 1 {sync} 0 001 0 00000001"),
                Some(Vp9Frame::Coded {
                    key: false,
                    refresh: 1,
                    refs: None,
                    size_from: None,
                }),
            ),
        ] {
            let data = bytes(&(header.clone() + &size));
            assert_eq!(Vp9Frame::parse(&data), expected, "{header}");
        }
    }

    #[test]
    fn superframes_are_taken_apart() {
        let split = |p: &[u8]| vp9_frames(p).map(<[u8]>::to_vec).collect::<Vec<_>>();
        assert_eq!(split(&[1, 2, 3]), [vec![1, 2, 3]]);
        // Two frames of 3 and 1 bytes, sizes in one byte each.
        let two = [1, 2, 3, 4, 0xc1, 3, 1, 0xc1];
        assert_eq!(split(&two), [vec![1, 2, 3], vec![4]]);
        // Sizes of two bytes; an empty frame is skipped.
        let wide = [1, 2, 0xc9, 2, 0, 0, 0, 0xc9];
        assert_eq!(split(&wide), [vec![1, 2]]);
        // An index that promises too much, or is not there: one frame.
        let greedy = [1, 2, 3, 4, 0xc1, 3, 9, 0xc1];
        assert_eq!(split(&greedy), [greedy.to_vec()]);
        assert_eq!(split(&[0xc1]), [vec![0xc1]]);
        assert_eq!(split(&[]), [vec![]]);
    }

    const PARTITIONS: &str = "H.264 data partitioning (Extended profile) is not supported";
    const SWITCHING: &str = "H.264 SP and SI slices (Extended profile) are not supported";

    /// [`h264_slice_refusal`] and [`h264_is_idr`] as they were.
    fn old(slice: &[u8]) -> (Option<&'static str>, bool) {
        fn refused(slice: &[u8]) -> Option<&'static str> {
            let nal = &slice[slice.iter().position(|&b| b != 0)? + 1..];
            let (&header, data) = nal.split_first()?;
            match header & 31 {
                2..=4 => return Some(PARTITIONS),
                1 | 5 => {}
                _ => return None,
            }
            let mut b = Slow(Bits::new(data));
            b.ue()?;
            matches!(b.ue()? % 5, 3 | 4).then_some(SWITCHING)
        }
        let header = slice
            .iter()
            .position(|&b| b != 0)
            .and_then(|i| slice.get(i + 1));
        let idr = header.is_some_and(|b| b & 31 == 5);
        (refused(slice), idr)
    }

    #[test]
    fn slices_are_judged_as_bit_by_bit() {
        let mut seed = 2;
        let mut refused = [0; 2];
        for i in 0..200_000 {
            let start: &[u8] = match random(&mut seed) % 8 {
                0 => &[],
                1 => &[0, 1],
                2 => &[0, 0, 0, 0, 1],
                3..=5 => &[0, 0, 0, 1],
                _ => &[0, 0, 1],
            };
            let mut slice = start.to_vec();
            if i % 4 > 0 {
                slice.push([0x61, 0x65, 0x62][i % 3]);
            }
            slice.extend(random_bytes(&mut seed, 14));
            let new = (h264_slice_refusal(&slice), h264_is_idr(&slice));
            assert_eq!(new, old(&slice), "{slice:02x?}");
            refused[0] += u32::from(new.0 == Some(PARTITIONS));
            refused[1] += u32::from(new.0 == Some(SWITCHING));
        }
        assert!(refused[0] > 1000 && refused[1] > 1000, "{refused:?}");
    }

    #[test]
    fn extended_profile_slices_are_recognised() {
        // `first_mb` 0, then the slice type: P is 5 (00110), SP is 3 (00100),
        // I is 7 (0001000), SI is 9 (0001010).
        let slice = |kind: u8, bits: u8| h264_slice_refusal(&[0, 0, 1, 0x60 | kind, bits, 0]);
        assert_eq!(slice(1, 0b1001_1000), None);
        assert_eq!(slice(5, 0b1000_1000), None);
        assert_eq!(slice(1, 0b1001_0000), Some(SWITCHING));
        assert_eq!(slice(5, 0b1000_1010), Some(SWITCHING));
        for kind in 2..=4 {
            assert_eq!(slice(kind, 0b1001_1000), Some(PARTITIONS));
        }
        let long_start = [0, 0, 0, 1, 0x61, 0b1001_0000];
        assert_eq!(h264_slice_refusal(&long_start), Some(SWITCHING));
        for short in [&[][..], &[0, 0, 0], &[0, 0, 1], &[0, 0, 1, 0x61], &[0; 9]] {
            assert_eq!(h264_slice_refusal(short), None);
        }
    }
}
