//! Which AV1 pictures may be shown again.
//!
//! An AV1 frame header may show a picture decoded earlier
//! (`show_existing_frame`). The specification allows that only for pictures
//! that were hidden and marked `showable_frame`. When packets are lost, such
//! a header finds another picture in the reference slot, usually one that was
//! already shown. This module follows the reference slots through the
//! headers so that such a packet is reported as an error, since the picture
//! it asks for is not there.
//!
//! Section numbers are those of the AV1 bitstream specification.

use crate::bitstream::Bits;
use crate::metadata::MOST_MESSAGES;
use crate::{Codec, Metadata};

const KEY: u32 = 0;
const INTER: u32 = 1;
const SWITCH: u32 = 3;
/// `SELECT_SCREEN_CONTENT_TOOLS`, `SELECT_INTEGER_MV`: each frame says.
const SELECT: u32 = 2;

/// The part of the sequence header (5.5) that decides how a frame header is
/// laid out up to `refresh_frame_flags`.
#[derive(Clone, Debug, Default)]
struct Sequence {
    reduced_still_picture: bool,
    equal_picture_interval: bool,
    /// Lengths of `buffer_removal_time` and `frame_presentation_time`.
    decoder_model: Option<(u32, u32)>,
    points: Points,
    /// Those with a decoder model.
    modelled_points: Points,
    /// 0 when frames carry no id.
    frame_id_bits: u32,
    screen_content_tools: u32,
    integer_mv: u32,
    order_hint_bits: u32,
}

/// `operating_point_idc` of operating points, the layers each has: up to 32 of
/// 12 bits.
#[derive(Clone, Copy, Debug, Default)]
struct Points {
    count: u8,
    layers: [u16; 32],
}

impl Points {
    fn push(&mut self, idc: u32) {
        // A header cannot have more than there is room for.
        if let Some(to) = self.layers.get_mut(usize::from(self.count)) {
            *to = idc as u16;
            self.count += 1;
        }
    }

    fn all(&self) -> &[u16] {
        self.layers.get(..usize::from(self.count)).unwrap_or(&[])
    }
}

/// Whether an operating point has an OBU's layer.
fn has(idc: u16, layer: (u32, u32)) -> bool {
    idc == 0 || (idc >> layer.0 & 1 == 1 && idc >> (layer.1 + 8) & 1 == 1)
}

impl Sequence {
    fn parse(data: &[u8]) -> Option<Self> {
        let mut b = Bits::new(data);
        let mut s = Self {
            screen_content_tools: SELECT,
            integer_mv: SELECT,
            ..Self::default()
        };
        b.bits(3)?; // seq_profile
        b.bit()?; // still_picture
        s.reduced_still_picture = b.bit()?;
        if s.reduced_still_picture {
            b.bits(5)?; // seq_level_idx
        } else {
            let mut delay_bits = 0;
            // timing_info_present_flag
            if b.bit()? {
                b.bits(32)?;
                b.bits(32)?;
                s.equal_picture_interval = b.bit()?;
                if s.equal_picture_interval {
                    b.uvlc()?;
                }
                if b.bit()? {
                    delay_bits = b.bits(5)? + 1;
                    b.bits(32)?;
                    s.decoder_model = Some((b.bits(5)? + 1, b.bits(5)? + 1));
                }
            }
            let display_delay = b.bit()?;
            for _ in 0..=b.bits(5)? {
                let idc = b.bits(12)?;
                s.points.push(idc);
                if b.bits(5)? > 7 {
                    b.bit()?; // seq_tier
                }
                if s.decoder_model.is_some() && b.bit()? {
                    s.modelled_points.push(idc);
                    b.bits(delay_bits)?;
                    b.bits(delay_bits)?;
                    b.bit()?;
                }
                if display_delay && b.bit()? {
                    b.bits(4)?;
                }
            }
        }
        let (width_bits, height_bits) = (b.bits(4)? + 1, b.bits(4)? + 1);
        b.bits(width_bits)?;
        b.bits(height_bits)?;
        if !s.reduced_still_picture && b.bit()? {
            // delta_frame_id_length_minus_2, additional_frame_id_length_minus_1
            s.frame_id_bits = b.bits(4)? + 2 + b.bits(3)? + 1;
        }
        b.bits(3)?; // superblock size, filter intra, intra edge filter
        if !s.reduced_still_picture {
            b.bits(4)?; // compound and motion tools
            let order_hint = b.bit()?;
            if order_hint {
                b.bits(2)?;
            }
            if !b.bit()? {
                s.screen_content_tools = b.bits(1)?;
            }
            if s.screen_content_tools > 0 && !b.bit()? {
                s.integer_mv = b.bits(1)?;
            }
            if order_hint {
                s.order_hint_bits = b.bits(3)? + 1;
            }
        }
        Some(s)
    }

    /// Whether an operating point has an OBU's layer (5.3.1: `drop_obu`).
    fn has_layer(&self, point: u8, layer: (u32, u32)) -> bool {
        let idc = self.points.all().get(usize::from(point));
        layer == (0, 0) || idc.is_none_or(|&idc| has(idc, layer))
    }
}

/// The start of a frame header (5.9.2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Header {
    ShowExisting(usize),
    Coded {
        key: bool,
        showable: bool,
        refresh: u8,
    },
}

impl Header {
    /// `layer`: the OBU's temporal and spatial ids.
    fn parse(s: &Sequence, data: &[u8], layer: (u32, u32)) -> Option<Self> {
        let mut b = Bits::new(data);
        let (mut kind, mut shown, mut showable, mut resilient) = (KEY, true, false, true);
        if !s.reduced_still_picture {
            if b.bit()? {
                return Some(Self::ShowExisting(b.bits(3)? as usize));
            }
            kind = b.bits(2)?;
            shown = b.bit()?;
            if shown {
                if let (Some((_, bits)), false) = (s.decoder_model, s.equal_picture_interval) {
                    b.bits(bits)?;
                }
                showable = kind != KEY;
            } else {
                showable = b.bit()?;
            }
            resilient = kind == SWITCH || (kind == KEY && shown) || b.bit()?;
        }
        b.bit()?; // disable_cdf_update
        let tools = match s.screen_content_tools {
            SELECT => b.bits(1)?,
            fixed => fixed,
        };
        if tools > 0 && s.integer_mv == SELECT {
            b.bit()?;
        }
        b.bits(s.frame_id_bits)?;
        if kind != SWITCH && !s.reduced_still_picture {
            b.bit()?; // frame_size_override_flag
        }
        b.bits(s.order_hint_bits)?;
        if matches!(kind, INTER | SWITCH) && !resilient {
            b.bits(3)?; // primary_ref_frame
        }
        if let Some((bits, _)) = s.decoder_model {
            if b.bit()? {
                for &idc in s.modelled_points.all() {
                    if has(idc, layer) {
                        b.bits(bits)?;
                    }
                }
            }
        }
        let refresh = if kind == SWITCH || (kind == KEY && shown) {
            0xff
        } else {
            b.bits(8)? as u8
        };
        Some(Self::Coded {
            key: kind == KEY,
            showable,
            refresh,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    key: bool,
    showable: bool,
}

/// What is followed of a stream, unit by unit.
#[derive(Clone, Debug, Default)]
pub(crate) struct Av1Slots {
    sequence: Option<Sequence>,
    /// The operating point that is decoded.
    point: u8,
    slots: Slots,
}

/// The reference slots, as far as showing them again goes.
#[derive(Clone, Copy, Debug, Default)]
struct Slots {
    slots: [Option<Slot>; 8],
    /// A key frame has been decoded: the stream has begun.
    started: bool,
    /// The last unit had a key frame.
    restarted: bool,
}

impl Av1Slots {
    pub fn new(point: u8) -> Self {
        Self {
            point,
            ..Self::default()
        }
    }

    /// Follows one temporal unit. If it cannot be decoded after what came
    /// before, says why, and how many pictures it holds; then nothing has
    /// changed. If it can, says whether it has any metadata, in a layer that is
    /// decoded or not: whether [`Av1Slots::messages`] is worth a call.
    pub fn accept(&mut self, unit: &[u8]) -> Result<bool, (&'static str, u64)> {
        self.follow(unit).map_err(|reason| {
            // The first bit of a frame header is `show_existing_frame`.
            let coded = |&(kind, _, data): &(u8, (u32, u32), &[u8])| {
                matches!(kind, 3 | 6) && data.first().is_some_and(|b| b & 0x80 == 0)
            };
            (reason, obus(unit).filter(coded).count() as u64)
        })
    }

    fn follow(&mut self, unit: &[u8]) -> Result<bool, &'static str> {
        const EARLY: &str = "an AV1 picture came before the first key frame";
        let mut next = self.slots;
        next.restarted = false;
        // A sequence header in this unit. It counts only if the unit does.
        let mut new = None;
        let (mut frames, mut metadata) = (false, false);
        for (kind, layer, data) in obus(unit) {
            match (kind, new.as_ref().or(self.sequence.as_ref())) {
                (1, _) => {
                    if let Some(sequence) = Sequence::parse(data) {
                        new = Some(sequence);
                    }
                }
                (5, _) => metadata = true,
                (3 | 6, Some(sequence)) if !sequence.has_layer(self.point, layer) => {}
                (3 | 6, Some(sequence)) => {
                    frames = true;
                    // A header that cannot be read is the driver's to judge.
                    if let Some(header) = Header::parse(sequence, data, layer) {
                        next.frame(header)?;
                    }
                }
                (3 | 6, None) => return Err(EARLY),
                _ => {}
            }
        }
        if frames && !next.started {
            return Err(EARLY);
        }
        self.slots = next;
        if new.is_some() {
            self.sequence = new;
        }
        Ok(metadata)
    }

    /// The messages in a temporal unit, of the layers that are decoded: the
    /// first [`MOST_MESSAGES`]. The driver's parser reports none for AV1.
    pub fn messages(&self, unit: &[u8]) -> Vec<Metadata> {
        let mut out = Vec::new();
        for (kind, layer, mut data) in obus(unit) {
            let sequence = self.sequence.as_ref();
            if kind != 5 || sequence.is_some_and(|s| !s.has_layer(self.point, layer)) {
                continue;
            }
            if out.len() >= MOST_MESSAGES {
                break;
            }
            let Some(kind) = leb128(&mut data).and_then(|kind| u8::try_from(kind).ok()) else {
                continue;
            };
            // `trailing_bits()`: a one, and zeros up to the end.
            while let [rest @ .., 0] = data {
                data = rest;
            }
            if let [rest @ .., 0x80] = data {
                data = rest;
            }
            Metadata::read(Codec::Av1, kind, data, &mut out);
        }
        out
    }

    /// The driver refused a unit: what it kept of it is not known.
    pub fn forget(&mut self) {
        self.slots.slots = [None; 8];
        self.slots.started &= !self.slots.restarted;
    }
}

impl Slots {
    fn frame(&mut self, header: Header) -> Result<(), &'static str> {
        match header {
            Header::ShowExisting(i) => {
                let slot = self.slots[i].filter(|slot| slot.showable).ok_or(
                    "an AV1 packet shows a picture that must not be shown again: packets before \
                     it were lost",
                )?;
                if slot.key {
                    // 7.21: a key frame shown this way restarts the stream.
                    self.slots = [Some(Slot {
                        key: true,
                        showable: false,
                    }); 8];
                }
            }
            Header::Coded {
                key,
                showable,
                refresh,
            } => {
                self.started |= key;
                self.restarted |= key;
                for (i, slot) in self.slots.iter_mut().enumerate() {
                    if refresh >> i & 1 == 1 {
                        *slot = Some(Slot { key, showable });
                    }
                }
            }
        }
        Ok(())
    }
}

/// The OBUs of a temporal unit (5.3): type, temporal and spatial id, payload.
/// Ends at the first that is damaged.
fn obus(mut unit: &[u8]) -> impl Iterator<Item = (u8, (u32, u32), &[u8])> {
    core::iter::from_fn(move || {
        let (&header, mut rest) = unit.split_first()?;
        let mut layer = (0, 0);
        if header & 4 != 0 {
            let (&extension, after) = rest.split_first()?;
            layer = (u32::from(extension >> 5), u32::from(extension >> 3 & 3));
            rest = after;
        }
        let size = if header & 2 != 0 {
            leb128(&mut rest)?
        } else {
            rest.len()
        };
        let payload = rest.get(..size)?;
        unit = &rest[size..];
        Some((header >> 3 & 15, layer, payload))
    })
}

/// Reads a `leb128()` (4.10.5): up to 8 bytes, a value of 32 bits.
fn leb128(data: &mut &[u8]) -> Option<usize> {
    let mut value = 0u64;
    for i in 0..8 {
        let (&byte, rest) = data.split_first()?;
        *data = rest;
        value |= u64::from(byte & 0x7f) << (7 * i);
        if byte & 0x80 == 0 {
            return Some(u32::try_from(value).ok()? as usize);
        }
    }
    None
}

/// Takes a size and as many bytes off the front.
fn sized<'a>(data: &mut &'a [u8]) -> Option<&'a [u8]> {
    let size = leb128(data)?;
    let part = data.get(..size)?;
    *data = &data[size..];
    Some(part)
}

/// Rewrites one `temporal_unit()` of the length-delimited format (Annex B) as
/// low-overhead OBUs, each with its own size. `None` if it is damaged or has
/// bytes after it; `out` is then of no use.
pub(crate) fn from_annex_b(mut packet: &[u8], out: &mut Vec<u8>) -> Option<()> {
    out.clear();
    let mut unit = sized(&mut packet)?;
    if !packet.is_empty() {
        return None;
    }
    while !unit.is_empty() {
        let mut frame = sized(&mut unit)?;
        while !frame.is_empty() {
            let obu = sized(&mut frame)?;
            let (&header, mut payload) = obu.split_first()?;
            out.push(header | 2);
            if header & 4 != 0 {
                let (&extension, rest) = payload.split_first()?;
                out.push(extension);
                payload = rest;
            }
            if header & 2 != 0 {
                payload = sized(&mut payload)?;
            }
            let mut size = payload.len();
            while size > 0x7f {
                out.push(size as u8 | 0x80);
                size >>= 7;
            }
            out.push(size as u8);
            out.extend_from_slice(payload);
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `(value, bits)` fields into bytes.
    fn pack(fields: &[(u32, u32)]) -> Vec<u8> {
        let bits: Vec<u8> = fields
            .iter()
            .flat_map(|&(v, n)| (0..n).rev().map(move |i| (v >> i & 1) as u8))
            .collect();
        bits.chunks(8)
            .map(|c| c.iter().enumerate().fold(0, |b, (i, &x)| b | x << (7 - i)))
            .collect()
    }

    fn obu(kind: u8, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![kind << 3 | 2, payload.len() as u8];
        out.extend(payload);
        out
    }

    /// 352x288, seven bits of order hint, everything else off or per frame.
    fn sequence() -> Vec<u8> {
        sequence_with(7)
    }

    fn sequence_with(order_hint_bits: u32) -> Vec<u8> {
        obu(
            1,
            &pack(&[
                (0, 3 + 1 + 1 + 1 + 1), // profile, still, reduced, timing, delay
                (0, 5 + 12 + 5),        // one operating point, level 0
                (8, 4),
                (8, 4),
                (351, 9),
                (287, 9),
                (0, 1 + 3 + 4), // frame ids, tools, tools
                (1, 1),
                (0, 2),
                (1, 1), // screen content: per frame
                (1, 1), // integer mv: per frame
                (order_hint_bits - 1, 3),
            ]),
        )
    }

    const KEY_SHOWN: &[(u32, u32)] = &[(0, 1), (0, 2), (1, 1), (0, 1), (0, 1), (0, 1), (0, 7)];

    /// A hidden inter frame.
    fn hidden(showable: u32, refresh: u32) -> Vec<u8> {
        obu(
            6,
            &pack(&[
                (0, 1),
                (1, 2),
                (0, 1),
                (showable, 1),
                (0, 1), // not error resilient
                (0, 1),
                (0, 1),
                (0, 1),
                (4, 7),
                (7, 3),
                (refresh, 8),
            ]),
        )
    }

    fn show(slot: u32) -> Vec<u8> {
        obu(3, &pack(&[(1, 1), (slot, 3)]))
    }

    fn start() -> Av1Slots {
        let mut slots = Av1Slots::default();
        slots
            .accept(&[sequence(), obu(6, &pack(KEY_SHOWN))].concat())
            .unwrap();
        slots
    }

    #[test]
    fn a_size_may_take_eight_bytes() {
        let payloads = |unit: &[u8]| obus(unit).map(|(_, _, p)| p.to_vec()).collect::<Vec<_>>();
        for padding in 0..=7 {
            // A size of 2, then zeros that only say that more follows.
            let mut unit = vec![0x32];
            unit.push(if padding == 0 { 2 } else { 0x82 });
            unit.extend((1..=padding).map(|i| if i == padding { 0 } else { 0x80 }));
            unit.extend([7, 8, 0x32, 1, 9]);
            assert_eq!(payloads(&unit), [vec![7, 8], vec![9]], "{padding}");
        }
        // Nine bytes; a value above 32 bits, which must not wrap to 2.
        assert!(
            payloads(&[0x32, 0x82, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0, 7, 8]).is_empty()
        );
        assert!(payloads(&[0x32, 0x82, 0x80, 0x80, 0x80, 0x10, 7, 8]).is_empty());
        assert!(payloads(&[0x32, 0x82]).is_empty());
    }

    #[test]
    fn a_hidden_picture_may_be_shown() {
        let mut slots = start();
        slots.accept(&hidden(1, 0b0100_0000)).unwrap();
        slots.accept(&show(6)).unwrap();
        // All in one temporal unit.
        slots.accept(&[hidden(1, 1), show(0)].concat()).unwrap();
    }

    #[test]
    fn without_the_hidden_picture_the_slot_holds_the_key_frame() {
        let mut slots = start();
        assert!(slots.accept(&show(6)).is_err());
        slots.accept(&hidden(1, 0b0000_0001)).unwrap();
        assert!(slots.accept(&show(6)).is_err());
        slots.accept(&hidden(0, 0b0100_0000)).unwrap();
        assert!(slots.accept(&show(6)).is_err(), "not showable");
        // A refused unit leaves no trace, also of what came before in it.
        assert!(slots.accept(&[hidden(1, 0x80), show(6)].concat()).is_err());
        assert!(slots.accept(&show(7)).is_err());
        assert!(
            Av1Slots::default().accept(&show(0)).is_err(),
            "no headers yet"
        );
        slots.accept(&hidden(1, 0b0000_0001)).unwrap();
        slots.forget();
        assert!(slots.accept(&show(0)).is_err());
        slots.accept(&hidden(1, 0b0000_0001)).unwrap();
        slots.accept(&show(0)).unwrap();
        // The key frame itself was refused: nothing after it counts.
        let mut slots = start();
        slots.forget();
        assert!(slots.accept(&hidden(1, 0b0000_0001)).is_err());
    }

    /// A sequence header of a refused unit does not count: the frames after
    /// it are read by the one before.
    #[test]
    fn a_refused_unit_leaves_no_sequence_header() {
        let mut slots = start();
        let refused = [sequence_with(3), show(6)].concat();
        assert!(slots.accept(&refused).is_err());
        assert_eq!(slots.sequence.as_ref().unwrap().order_hint_bits, 7);
        slots.accept(&hidden(1, 0b0100_0000)).unwrap();
        slots.accept(&show(6)).unwrap();
        // Accepted, it does.
        slots.accept(&sequence_with(3)).unwrap();
        assert_eq!(slots.sequence.as_ref().unwrap().order_hint_bits, 3);
    }

    /// Nor does a key frame of a refused unit start the stream.
    #[test]
    fn a_refused_unit_does_not_start_the_stream() {
        let mut slots = Av1Slots::default();
        let refused = [sequence(), obu(6, &pack(KEY_SHOWN)), show(6)].concat();
        assert!(slots.accept(&refused).is_err());
        assert!(slots.sequence.is_none() && !slots.slots.started && !slots.slots.restarted);
        assert!(slots.accept(&[sequence(), hidden(1, 1)].concat()).is_err());
    }

    #[test]
    fn a_forward_key_frame_restarts_when_shown() {
        let mut slots = start();
        // Key, hidden, showable, not error resilient; no primary_ref_frame.
        let key = pack(&[(0, 3), (0, 1), (1, 1), (0, 4), (0, 7), (2, 8)]);
        slots.accept(&hidden(1, 0x80)).unwrap();
        slots.accept(&obu(6, &key)).unwrap();
        slots.accept(&show(1)).unwrap();
        assert!(slots.accept(&show(7)).is_err());
    }

    #[test]
    fn layers_outside_the_operating_point_are_not_followed() {
        // Point 0 has both temporal layers, point 1 the first alone.
        let mut s = Sequence::default();
        s.points.push(0x103);
        s.points.push(0x101);
        assert!(s.has_layer(0, (1, 0)) && s.has_layer(1, (0, 0)));
        assert!(!s.has_layer(1, (1, 0)) && !s.has_layer(0, (0, 1)));
        // No such point, and a stream without layers.
        assert!(s.has_layer(2, (1, 0)));
        assert!(Sequence::default().has_layer(0, (3, 1)));
    }

    /// With a decoder model a frame header has two more fields before
    /// `refresh_frame_flags`: the time it is shown, and the time its buffer is
    /// removed, for every modelled operating point that has its layer.
    #[test]
    fn a_decoder_model_moves_the_refresh_flags() {
        let data = pack(&[
            (0, 3 + 1 + 1), // profile, still, reduced
            (1, 1),         // timing info
            (1, 32),
            (30, 32),
            (0, 1), // pictures are not at equal intervals
            (1, 1), // decoder model info
            (4, 5), // delays of 5 bits
            (1, 32),
            (9, 5), // removal times of 10 bits
            (6, 5), // presentation times of 7 bits
            (0, 1), // no display delay
            (1, 5), // two operating points
            // Both temporal layers, level 0, not modelled.
            (0x103, 12),
            (0, 5),
            (0, 1),
            // The first layer alone, level 8 with a tier, modelled.
            (0x101, 12),
            (8, 5),
            (1, 1),
            (1, 1),
            (21, 5),
            (10, 5),
            (1, 1),
            (8, 4),
            (8, 4),
            (351, 9),
            (287, 9),
            (0, 1 + 3 + 4), // frame ids, tools, tools
            (1, 1),
            (0, 2),
            (1, 1),
            (1, 1),
            (6, 3),
        ]);
        let s = Sequence::parse(&data).unwrap();
        assert_eq!(
            (s.points.all(), s.modelled_points.all()),
            (&[0x103, 0x101][..], &[0x101][..])
        );
        assert_eq!(
            (s.decoder_model, s.equal_picture_interval),
            (Some((10, 7)), false)
        );
        assert_eq!((s.order_hint_bits, s.frame_id_bits), (7, 0));

        // An inter frame, from `refresh_frame_flags` on nothing is read.
        let frame = |shown: bool, removal: Option<u32>| {
            let start = [(0, 1), (1, 2), (u32::from(shown), 1)];
            // The presentation time if it is shown, `showable_frame` if not.
            let time = if shown { (0x55, 7) } else { (1, 1) };
            let middle = [(0, 1), (0, 1), (0, 1), (0, 1), (4, 7), (7, 3)];
            let removal = [
                (1, 1),
                (removal.unwrap_or(0), 10 * u32::from(removal.is_some())),
            ];
            let end = [(0xa6, 8), (0, 16)];
            pack(&[&start[..], &[time], &middle, &removal, &end].concat())
        };
        let read = Header::Coded {
            key: false,
            showable: true,
            refresh: 0xa6,
        };
        for shown in [false, true] {
            // In the modelled point, and not: the second temporal layer.
            let inside = frame(shown, Some(0x155));
            assert_eq!(Header::parse(&s, &inside, (0, 0)), Some(read), "{shown}");
            let outside = frame(shown, None);
            assert_eq!(Header::parse(&s, &outside, (1, 0)), Some(read), "{shown}");
            assert_ne!(Header::parse(&s, &inside, (1, 0)), Some(read), "{shown}");
        }
        // At equal intervals no presentation time is sent.
        let mut equal = s.clone();
        equal.equal_picture_interval = true;
        assert_eq!(
            Header::parse(&equal, &frame(false, None), (1, 0)),
            Some(read)
        );
        assert_ne!(
            Header::parse(&equal, &frame(true, None), (1, 0)),
            Some(read)
        );
    }

    #[test]
    fn messages_are_read() {
        let light = obu(5, &[1, 3, 232, 1, 144, 0x80]);
        let caption = obu(5, &[4, 0xb5, 0, 0x31, 0x80, 0x80, 0, 0]);
        let unit = [obu(2, &[]), sequence(), light, caption, hidden(1, 1)].concat();
        let expected = [
            Metadata::ContentLight {
                max: 1000,
                max_average: 400,
            },
            Metadata::ItuT35(vec![0xb5, 0, 0x31, 0x80]),
        ];
        assert_eq!(start().messages(&unit), expected);
        assert_eq!(start().messages(&hidden(1, 1)), []);
    }

    /// Whether a unit has metadata is known once it is accepted, wherever the
    /// metadata stands.
    #[test]
    fn a_unit_says_whether_it_has_metadata() {
        let light = obu(5, &[1, 3, 232, 1, 144, 0x80]);
        for (unit, expected) in [
            (hidden(1, 1), false),
            ([&light[..], &hidden(1, 1)].concat(), true),
            ([&hidden(1, 1)[..], &light].concat(), true),
        ] {
            let mut slots = start();
            assert_eq!(slots.accept(&unit), Ok(expected));
            assert_eq!(slots.messages(&unit).len(), usize::from(expected));
        }
    }

    /// The state as it was followed before: cloned for every unit.
    #[derive(Clone, Default)]
    struct Old {
        sequence: Option<Sequence>,
        point: u8,
        slots: Slots,
    }

    impl Old {
        fn accept(&mut self, unit: &[u8]) -> Result<(), (&'static str, u64)> {
            const EARLY: &str = "an AV1 picture came before the first key frame";
            let mut next = self.clone();
            next.slots.restarted = false;
            let mut frames = false;
            let mut follow = || {
                for (kind, layer, data) in obus(unit) {
                    match (kind, &next.sequence) {
                        (1, _) => next.sequence = Sequence::parse(data).or(next.sequence.take()),
                        (3 | 6, Some(sequence)) if !sequence.has_layer(next.point, layer) => {}
                        (3 | 6, Some(sequence)) => {
                            frames = true;
                            if let Some(header) = Header::parse(sequence, data, layer) {
                                next.slots.frame(header)?;
                            }
                        }
                        (3 | 6, None) => return Err(EARLY),
                        _ => {}
                    }
                }
                if frames && !next.slots.started {
                    return Err(EARLY);
                }
                Ok(())
            };
            if let Err(reason) = follow() {
                let coded = |&(kind, _, data): &(u8, (u32, u32), &[u8])| {
                    matches!(kind, 3 | 6) && data.first().is_some_and(|b| b & 0x80 == 0)
                };
                return Err((reason, obus(unit).filter(coded).count() as u64));
            }
            *self = next;
            Ok(())
        }
    }

    /// Streams of random units, some with a byte changed, are followed as before.
    #[test]
    fn units_are_followed_as_with_a_clone() {
        use crate::bitstream::tests::random;
        let mut seed = 3;
        let (mut accepted, mut refused) = (0, 0);
        for i in 0..4000u32 {
            let mut new = Av1Slots::new((i % 2) as u8);
            let mut old = Old {
                point: (i % 2) as u8,
                ..Old::default()
            };
            for _ in 0..12 {
                let mut unit = Vec::new();
                for _ in 0..1 + random(&mut seed) % 4 {
                    let bits = random(&mut seed) as u32;
                    let mut part = match random(&mut seed) % 10 {
                        0 | 1 => sequence_with(1 + bits % 8),
                        2 | 3 => obu(6, &pack(KEY_SHOWN)),
                        4 => obu(5, &[1, 3, 232, 1, 144, 0x80]),
                        5..=7 => hidden(bits & 1, bits >> 8 & 255),
                        _ => show(bits % 8),
                    };
                    if bits >> 16 & 7 == 0 {
                        // Another layer: an extension in front of the size.
                        part[0] |= 4;
                        part.insert(1, (bits >> 24) as u8 & 0xf8);
                    }
                    unit.extend(part);
                }
                if random(&mut seed) % 4 == 0 {
                    let at = random(&mut seed) as usize % unit.len();
                    unit[at] = random(&mut seed) as u8;
                }
                let result = new.accept(&unit);
                let metadata = obus(&unit).any(|(kind, ..)| kind == 5);
                assert_eq!(result, old.accept(&unit).map(|()| metadata));
                match result {
                    Ok(_) => accepted += 1,
                    Err(_) => refused += 1,
                }
                let state =
                    |sequence: &Option<Sequence>, slots: &Slots| format!("{sequence:?} {slots:?}");
                assert_eq!(
                    state(&new.sequence, &new.slots),
                    state(&old.sequence, &old.slots)
                );
                assert!(metadata || new.messages(&unit).is_empty());
            }
        }
        assert!(accepted > 1000 && refused > 1000, "{accepted} {refused}");
    }

    #[test]
    fn messages_are_limited() {
        // Empty ones, of types that tell them apart.
        let of = |kinds: core::ops::Range<usize>| -> Vec<u8> {
            kinds.flat_map(|i| obu(5, &[100 + (i % 7) as u8])).collect()
        };
        let messages = start().messages(&of(0..300));
        assert_eq!(messages.len(), MOST_MESSAGES);
        assert_eq!(messages, start().messages(&of(0..256)));
    }

    /// `size` in front of `data`.
    fn with_size(data: &[u8]) -> Vec<u8> {
        let size = data.len();
        let mut out = vec![size as u8 | 0x80, (size >> 7) as u8];
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn annex_b_becomes_low_overhead_obus() {
        let long = vec![7; 300];
        // A temporal delimiter, an OBU with an extension, one that has a size
        // of its own; in two frame units.
        let first = [with_size(&[0x10]), with_size(&[0x34, 0x20, 1, 2])].concat();
        let own = obu(5, &[9, 9]);
        let second = [with_size(&own), with_size(&[&[0x30], &long[..]].concat())].concat();
        let units = [with_size(&first), with_size(&second)].concat();
        let packet = with_size(&units);
        let mut out = Vec::new();
        from_annex_b(&packet, &mut out).unwrap();
        let expected = [
            &[0x12, 0, 0x36, 0x20, 2, 1, 2][..],
            &own,
            &[0x32, 0xac, 2],
            &long,
        ]
        .concat();
        assert_eq!(out, expected);
        // Cut short, or with something behind it.
        assert!(from_annex_b(&packet[..packet.len() - 1], &mut out).is_none());
        assert!(from_annex_b(&[&packet[..], &[0]].concat(), &mut out).is_none());
        assert!(from_annex_b(&[], &mut out).is_none());
    }

    /// Any bytes at all: no panic, no endless loop.
    #[test]
    fn noise_is_survived() {
        let clean = [
            sequence(),
            obu(6, &pack(KEY_SHOWN)),
            hidden(1, 0x40),
            show(6),
        ]
        .concat();
        let mut seed = 1u32;
        for _ in 0..20_000 {
            let mut data = clean.clone();
            let mut slots = start();
            for _ in 0..3 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = (seed >> 8) as usize % data.len();
                data[at] = (seed >> 24) as u8;
            }
            data.truncate(1 + (seed >> 4) as usize % data.len());
            let _ = slots.accept(&data);
            let _ = from_annex_b(&data, &mut Vec::new());
            let _ = slots.messages(&data);
        }
    }
}
