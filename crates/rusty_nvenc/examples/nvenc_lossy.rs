//! A link that loses packets, and three ways to go on: reference
//! invalidation, a forced keyframe, and intra refresh.
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_lossy -- \
//!     clip.nv12 1280 720 out/clip --codec hevc --recover invalidate --lose 20 --news 3
//! ```
//!
//! It encodes a raw NV12 file at an ultra-low-latency constant bitrate. The
//! packet of frame `--lose` never arrives, and the encoder hears of it
//! `--news` frames later. `--recover` says what it does then: `invalidate`
//! (`Encoder::invalidate_from`), `keyframe` (`Frame::force_keyframe`) or
//! `nothing`. `--intra-refresh PERIOD,COUNT` runs a refresh wave, which needs
//! no news.
//!
//! It writes `<prefix>.full.<ext>`, the whole stream, and
//! `<prefix>.lossy.<ext>`, what the receiver decodes: without the lost
//! packet, and after a recovery also without those between the loss and the
//! first frame encoded after the news, which it throws away. With
//! `--join N` it starts at frame N instead, after the parameter sets. A
//! decoder must make the same pictures from both, from the recovery on:
//!
//! ```sh
//! ffmpeg -i out/clip.full.hevc -f framemd5 -
//! ```
//!
//! The lines it prints: `frame INDEX TYPE BYTES QP STATUS` for each frame.

use std::process::ExitCode;

use rusty_nvenc::{
    Bitrate, Codec, Config, Encoder, Error, Frame, IntraRefresh, RateControl, Tuning,
};

#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

const USAGE: &str = "usage: nvenc_lossy <in.nv12> <width> <height> <out-prefix> \
[--codec h264|hevc|av1] [--recover invalidate|keyframe|nothing] [--lose N] [--news N] \
[--refs N] [--intra-refresh PERIOD,COUNT] [--inexact] [--join N] [--bitrate BPS | --qp N] [--frames N]";

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, w, h, prefix, rest @ ..] = &args[..] else {
        return Err(USAGE.into());
    };
    let value = |name: &str| {
        let at = rest.iter().position(|a| a == name)?;
        rest.get(at + 1).map(String::as_str)
    };
    let number = |name: &str, default: u32| value(name).map_or(Ok(default), str::parse::<u32>);
    let (width, height): (u32, u32) = (w.parse()?, h.parse()?);
    let mut config = match value("--codec").unwrap_or("h264") {
        "h264" => Config::h264(width, height),
        "hevc" => Config::hevc(width, height),
        "av1" => Config::av1(width, height),
        _ => return Err(USAGE.into()),
    };
    config.tuning = Tuning::UltraLowLatency;
    config.gop_length = Some(Config::INFINITE_GOP);
    config.b_frames = Some(0);
    config.frame_rate = (60, 1);
    let mut bitrate = Bitrate::new(number("--bitrate", 10_000_000)?);
    bitrate.vbv_buffer_size = bitrate.one_frame_vbv(config.frame_rate);
    config.rate_control = RateControl::Cbr(bitrate);
    if let Some(qp) = value("--qp") {
        config.rate_control = RateControl::const_qp(qp.parse()?);
    }
    let recover = value("--recover").unwrap_or("nothing");
    if let Some(refs) = value("--refs") {
        config.reference_frames = Some(refs.parse()?);
    }
    if let Some((period, count)) = value("--intra-refresh").and_then(|v| v.split_once(',')) {
        let mut refresh = IntraRefresh::new(period.parse()?, count.parse()?);
        refresh.exact = !rest.iter().any(|a| a == "--inexact");
        config.intra_refresh = Some(refresh);
    }
    let lose = value("--lose").map(str::parse::<u32>).transpose()?;
    let join = number("--join", 0)?;
    // The first frame encoded after the news.
    let news = lose.map(|n| n + 1 + number("--news", 0).unwrap_or(0));

    let clip = std::fs::read(input)?;
    let size = (width * height * 3 / 2) as usize;
    let frames = number("--frames", u32::MAX)?.min((clip.len() / size) as u32);
    let mut encoder = Encoder::new(&config)?;
    let (mut full, mut lossy) = (Vec::new(), Vec::new());
    if join > 0 {
        lossy = encoder.parameter_sets()?;
    }
    for (i, nv12) in (0..frames).zip(clip.chunks_exact(size)) {
        let mut frame = Frame::from_nv12(nv12, width, height, u64::from(i))?;
        if news == Some(i) {
            match recover {
                "invalidate" => encoder.invalidate_from(lose.unwrap_or(0))?,
                "keyframe" => frame.force_keyframe = true,
                _ => {}
            }
        }
        let packet = encoder.encode(&frame)?.ok_or(Error::InvalidCall {
            reason: "a low-latency encoder returns each frame's packet at once",
        })?;
        let status = match (lose, news) {
            _ if i < join => "not-joined",
            (Some(lost), _) if i == lost => "lost",
            (Some(lost), Some(news)) if recover != "nothing" && i > lost && i < news => {
                "thrown-away"
            }
            _ => {
                lossy.extend_from_slice(&packet.data);
                "ok"
            }
        };
        println!(
            "frame {i} {:?} {} {} {status}",
            packet.picture_type,
            packet.data.len(),
            packet.average_qp
        );
        full.extend_from_slice(&packet.data);
        encoder.recycle_packet(packet);
    }
    let ext = match config.codec {
        Codec::Hevc => "hevc",
        Codec::Av1 => "obu",
        _ => "h264",
    };
    std::fs::write(format!("{prefix}.full.{ext}"), &full)?;
    std::fs::write(format!("{prefix}.lossy.{ext}"), &lossy)?;
    Ok(())
}
