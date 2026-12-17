//! What a stream is coded with: a setup header, the sizes of its blocks, and how far up the
//! spectrum it goes, chosen by the number of channels and the sample rate.

use crate::setup::{self, SetupTables};
use crate::Result;

/// The two block sizes of a stream; where they are the same there is no switching.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSizes {
    pub short: usize,
    pub long: usize,
}

impl BlockSizes {
    /// For 20 kHz and up.
    pub const HIGH: BlockSizes = BlockSizes {
        short: 256,
        long: 2048,
    };
    /// Between the two others.
    pub const MIDDLE: BlockSizes = BlockSizes {
        short: 512,
        long: 1024,
    };
    /// For less than 15 kHz.
    pub const LOW: BlockSizes = BlockSizes {
        short: 512,
        long: 512,
    };

    /// For a sample rate. libvorbis has the same sizes, but the middle ones up to 26 kHz: at 24 kHz
    /// the long blocks take this encoder 2 to 5% fewer bits on music. At 16 kHz they still would, but
    /// speech takes up to 15% more with them.
    pub fn for_rate(rate: u32) -> BlockSizes {
        match rate {
            0..15_000 => BlockSizes::LOW,
            15_000..20_000 => BlockSizes::MIDDLE,
            _ => BlockSizes::HIGH,
        }
    }
}

/// The highest frequency coded, where the sample rate has room for more than that.
const HIGHEST: f64 = 20_000.0;

/// How the channels of a stream are coded: mono and stereo by a setup of their own, and more channels
/// one by one, each like mono. Coding left and right of surround sound as pairs, like stereo, takes
/// 10 to 30% more for the same PEAQ scores from about ODG -1 up.
pub(crate) struct Layout {
    /// What a channel is coded by, or the two of stereo.
    pub tables: SetupTables,
    pub one_by_one: bool,
    /// The setup header.
    pub header: Vec<u8>,
}

impl Layout {
    pub fn new(channels: u8, rate: u32) -> Result<Layout> {
        let one_by_one = channels > 2;
        let of_group = if one_by_one { 1 } else { channels };
        let tables = tables(of_group, rate)?;
        let mut header = setup_header(of_group, rate);
        if one_by_one {
            header = setup::one_by_one(&header, &tables, channels);
        }
        Ok(Layout {
            tables,
            one_by_one,
            header,
        })
    }
}

/// The setup header for `channels` (one or two) at `rate`.
pub(crate) fn setup_header(channels: u8, rate: u32) -> Vec<u8> {
    let mono = channels == 1;
    let sizes = BlockSizes::for_rate(rate);
    let base = match (sizes, mono) {
        (BlockSizes::LOW, true) => setup::SETUP_LOW_MONO,
        (BlockSizes::LOW, false) => setup::SETUP_LOW_STEREO,
        (BlockSizes::MIDDLE, true) => setup::SETUP_MIDDLE_MONO,
        (BlockSizes::MIDDLE, false) => setup::SETUP_MIDDLE_STEREO,
        (_, true) => setup::SETUP_MONO,
        (_, false) => setup::SETUP_Q4_STEREO,
    };
    // The setups of that size are made for 44.1 kHz; the others go all the way up.
    if sizes != BlockSizes::HIGH || rate == 44_100 {
        return base.to_vec();
    }
    let share = (HIGHEST / (f64::from(rate) / 2.0)).min(1.0);
    setup::with_coded_share(base, channels, share)
}

/// How much lower on the scale of [`VorbisEncoderConfig::quality`](crate::VorbisEncoderConfig) a
/// stream is coded than stereo at 44.1 kHz, so that a `-q` gives about the size it does in
/// libvorbis. At the same value mono scores better than stereo, and takes more bits than libvorbis
/// for it; the same goes for low sample rates, and for those far above what is heard.
pub(crate) fn coarser(channels: usize, rate: u32) -> f32 {
    let mono = if channels == 1 { 0.5 } else { 0.0 };
    let far = match rate {
        20_000..=64_000 => 0.0,
        _ => 1.0,
    };
    (mono + far) / 11.0
}

/// [`setup_header`], parsed.
pub(crate) fn tables(channels: u8, rate: u32) -> Result<SetupTables> {
    let mut tables = setup::parse_setup(&setup_header(channels, rate), channels)?;
    tables.sizes = BlockSizes::for_rate(rate);
    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every setup parses, has modes for its blocks, and ends where it is to; at 44.1 kHz it is the
    /// embedded one.
    #[test]
    fn setups_fit_their_rates() {
        for channels in [1u8, 2] {
            for rate in [
                1, 8000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000, 192_000,
                700_000,
            ] {
                let tables = tables(channels, rate).unwrap();
                let sizes = tables.sizes;
                let switching = sizes.short != sizes.long;
                assert_eq!(tables.modes.len(), 1 + usize::from(switching));
                for mode in &tables.modes {
                    let mapping = &tables.mappings[usize::from(mode.mapping)];
                    let residue = &tables.residues[usize::from(mapping.submap_residues[0])];
                    let size = if mode.blockflag {
                        sizes.long
                    } else {
                        sizes.short
                    };
                    let whole = (size / 2 * usize::from(channels)) as f64;
                    let highest = f64::from(residue.end) / whole * f64::from(rate) / 2.0;
                    assert!(residue.end > 0 && f64::from(residue.end) <= whole);
                    // All of what is below 15 kHz is coded.
                    assert!(
                        highest >= f64::from(rate / 2).min(15_000.0),
                        "{rate}: {highest}"
                    );
                }
            }
        }
        assert_eq!(setup_header(2, 44_100), setup::SETUP_Q4_STEREO);
        assert_eq!(setup_header(1, 44_100), setup::SETUP_MONO);
    }
}
