//! [`rusty_nvenc`] as an rff [`Encoder`].

use std::collections::VecDeque;

use rff_codec::Encoder;
use rff_core::{
    CodecId, ColorRange, Dictionary, Error, Frame, Packet, PixelFormat, Result, VideoFrame,
};
use rusty_nvenc::{
    Bitrate, Codec, ColorDescription, Config, HostFrame, Lookahead, MultiPass, P010Frame, Preset,
    Profile, RateControl, TargetQuality, Tuning,
};

use super::{HardwareCodec, FRAME_RATE, TIME_BASE};

/// Added to every timestamp on the way in and taken off on the way out: the
/// crate's are unsigned, and a trimmed stream may start below 0.
const PTS_OFFSET: i64 = 1 << 48;
/// The rate assumed for a stream that tells nothing about its own.
const DEFAULT_RATE: (u32, u32) = (25, 1);

pub(super) struct NvencEncoder {
    name: &'static str,
    codec: CodecId,
    settings: Settings,
    full_range: bool,
    /// The first frame, while the second is awaited to learn the frame rate.
    held: Option<VideoFrame>,
    open: Option<Open>,
    packets: VecDeque<Packet>,
    ended: bool,
    /// What went wrong while flushing, which cannot report it.
    failed: Option<Error>,
}

/// The running encoder.
struct Open {
    inner: rusty_nvenc::Encoder,
    size: (u32, u32),
    format: PixelFormat,
    /// Whether the stream has timestamps. If not, packets get none either.
    timed: bool,
    last_pts: Option<i64>,
    /// The chroma and luma of a 10-bit frame, as the GPU wants them.
    scratch: Vec<u16>,
}

/// What the options ask for.
#[derive(Debug, Clone, PartialEq)]
struct Settings {
    preset: Preset,
    tuning: Tuning,
    profile: Option<String>,
    rate_control: RateControl,
    gop: Option<u32>,
    b_frames: Option<u32>,
    lookahead: Option<u16>,
    temporal_filter: Option<bool>,
    multi_pass: Option<MultiPass>,
    spatial_aq: Option<u8>,
    temporal_aq: Option<bool>,
    device: u32,
    frame_rate: Option<(u32, u32)>,
    time_base: Option<(u32, u32)>,
}

fn explain(name: &str, e: &rusty_nvenc::Error) -> Error {
    Error::Unsupported(format!("{name}: {e}"))
}

/// The value of an option, or an error that says what it should have been.
fn value<T>(
    options: &Dictionary,
    key: &str,
    wants: &str,
    read: impl FnOnce(&str) -> Option<T>,
) -> Result<Option<T>> {
    let Some(text) = options.get(key) else {
        return Ok(None);
    };
    match read(text.trim()) {
        Some(v) => Ok(Some(v)),
        None => Err(Error::Option(format!("-{key} wants {wants}, got `{text}`"))),
    }
}

fn ratio(text: &str) -> Option<(u32, u32)> {
    let (num, den) = text.split_once('/')?;
    let (num, den) = (num.parse().ok()?, den.parse().ok()?);
    (num > 0 && den > 0).then_some((num, den))
}

fn on_off(text: &str) -> Option<bool> {
    match text {
        "0" | "false" => Some(false),
        "1" | "true" => Some(true),
        _ => None,
    }
}

fn bits(options: &Dictionary, key: &str) -> Result<Option<u32>> {
    value(options, key, "a bitrate such as 5M", |_| {
        u32::try_from(options.get_bitrate(key)?).ok()
    })
}

impl Settings {
    fn parse(codec: CodecId, options: &Dictionary) -> Result<Self> {
        let av1 = codec == CodecId::Avif;
        let preset = value(options, "preset", "p1 (fastest) to p7 (best)", |v| {
            Some(match v {
                "p1" | "fast" => Preset::P1,
                "p2" => Preset::P2,
                "p3" => Preset::P3,
                "p4" | "medium" | "default" => Preset::P4,
                "p5" => Preset::P5,
                "p6" => Preset::P6,
                "p7" | "slow" => Preset::P7,
                _ => return None,
            })
        })?;
        let tunings = if codec == CodecId::H264 {
            "hq, ll or ull"
        } else {
            "hq, uhq, ll or ull"
        };
        let tuning = value(options, "tune", tunings, |v| match v {
            "hq" => Some(Tuning::HighQuality),
            "uhq" if codec != CodecId::H264 => Some(Tuning::UltraHighQuality),
            "ll" => Some(Tuning::LowLatency),
            "ull" => Some(Tuning::UltraLowLatency),
            _ => None,
        })?;
        let number = |v: &str| v.parse::<u32>().ok();
        Ok(Self {
            preset: preset.unwrap_or(Preset::P4),
            tuning: tuning.unwrap_or(Tuning::HighQuality),
            profile: options.get("profile").map(|p| p.trim().to_owned()),
            rate_control: rate_control(av1, options)?,
            gop: value(options, "g", "a positive frame count", |v| {
                number(v).filter(|g| *g > 0)
            })?,
            b_frames: value(options, "bf", "a frame count", number)?,
            lookahead: value(options, "rc-lookahead", "a frame count", |v| v.parse().ok())?,
            temporal_filter: value(options, "tf_level", "0 or 4", |v| match v {
                "0" => Some(false),
                "4" => Some(true),
                _ => None,
            })?,
            multi_pass: value(options, "multipass", "disabled, qres or fullres", |v| {
                Some(match v {
                    "disabled" | "0" => MultiPass::Disabled,
                    "qres" | "1" => MultiPass::QuarterResolution,
                    "fullres" | "2" => MultiPass::FullResolution,
                    _ => return None,
                })
            })?,
            spatial_aq: match value(options, "spatial-aq", "0 or 1", on_off)? {
                Some(true) => Some(
                    value(options, "aq-strength", "1 to 15", |v| {
                        v.parse().ok().filter(|s| (1..=15).contains(s))
                    })?
                    .unwrap_or(8),
                ),
                Some(false) => Some(0),
                None => None,
            },
            temporal_aq: value(options, "temporal-aq", "0 or 1", on_off)?,
            device: value(options, "gpu", "the number of a GPU", number)?.unwrap_or(0),
            frame_rate: value(options, FRAME_RATE, "num/den", ratio)?,
            time_base: value(options, TIME_BASE, "num/den", ratio)?,
        })
    }

    fn config(&self, codec: CodecId, frame: &VideoFrame, rate: (u32, u32)) -> Result<Config> {
        let make = match codec {
            CodecId::H264 => Config::h264,
            CodecId::Hevc => Config::hevc,
            _ => Config::av1,
        };
        let mut c = make(frame.width, frame.height);
        c.pixel_format = match frame.format {
            PixelFormat::Yuv420p10 => rusty_nvenc::PixelFormat::P010,
            _ => rusty_nvenc::PixelFormat::Yuv420p,
        };
        c.frame_rate = rate;
        c.preset = self.preset;
        c.tuning = self.tuning;
        if let Some(name) = self.profile.as_deref() {
            c.profile = profile(c.codec, name)?;
        }
        c.rate_control = self.rate_control;
        c.gop_length = self.gop;
        c.b_frames = self.b_frames;
        c.lookahead = self.lookahead.map(Lookahead::new);
        c.temporal_filter = self.temporal_filter;
        c.multi_pass = self.multi_pass;
        c.spatial_aq = self.spatial_aq;
        c.temporal_aq = self.temporal_aq;
        c.device = self.device;
        if codec == CodecId::H264 {
            // Says how far pictures are reordered, as FFmpeg's encoder does. A
            // player cannot tell from Matroska and would have to guess.
            c.h264.bitstream_restriction = Some(true);
        }
        Ok(c)
    }
}

/// `-qp` is a fixed quantizer, `-cq` or `-crf` a quality target (with
/// `-maxrate` a ceiling), `-b:v` a bitrate. With none of them the encoder aims
/// at a quality, as rff's software encoders do; FFmpeg's would take 2 Mbit/s.
fn rate_control(av1: bool, options: &Dictionary) -> Result<RateControl> {
    let (max_qp, max_quality, quality) = if av1 { (255, 63, 30) } else { (51, 51, 24) };
    let mode = value(options, "rc", "constqp, vbr or cbr", |v| {
        matches!(v, "constqp" | "vbr" | "cbr").then(|| v.to_owned())
    })?;
    let mode = mode.as_deref();
    let qp = value(options, "qp", &format!("0 to {max_qp}"), |v| {
        v.parse::<u8>().ok().filter(|q| *q <= max_qp)
    })?;
    let target = |key| {
        value(options, key, &format!("0 to {max_quality}"), |v| {
            let q = v.parse::<f64>().ok()?;
            (0.0..=f64::from(max_quality)).contains(&q).then_some(q)
        })
    };
    // 0 is FFmpeg's "not set".
    let target = target("cq")?.or(target("crf")?).filter(|q| *q > 0.0);
    let average = bits(options, "b")?.filter(|b| *b > 0);
    let ceiling = bits(options, "maxrate")?.filter(|b| *b > 0);
    let buffer = bits(options, "bufsize")?.filter(|b| *b > 0);

    if mode == Some("constqp") || (mode.is_none() && qp.is_some()) {
        let qp = qp.ok_or_else(|| Error::Option("-rc constqp needs -qp".into()))?;
        return Ok(RateControl::const_qp(qp));
    }
    if mode == Some("cbr") && average.is_none() {
        return Err(Error::Option("-rc cbr needs -b:v".into()));
    }
    match average {
        Some(average) if target.is_none() || mode == Some("cbr") => {
            let mut b = Bitrate::new(average);
            b.vbv_buffer_size = buffer;
            if mode == Some("cbr") {
                return Ok(RateControl::Cbr(b));
            }
            b.max = ceiling;
            Ok(RateControl::Vbr(b))
        }
        _ => {
            let steps = (target.unwrap_or(f64::from(quality)) * 256.0).round();
            let mut q = TargetQuality::from_256ths((steps as u16).max(1));
            q.max_bitrate = ceiling;
            Ok(RateControl::ConstantQuality(q))
        }
    }
}

fn profile(codec: Codec, name: &str) -> Result<Profile> {
    Ok(match (codec, name) {
        (Codec::H264, "baseline") => Profile::H264Baseline,
        (Codec::H264, "main") => Profile::H264Main,
        (Codec::H264, "high") => Profile::H264High,
        (Codec::Hevc, "main") => Profile::HevcMain,
        (Codec::Hevc, "main10") => Profile::HevcMain10,
        (Codec::Av1, "main") => Profile::Av1Main,
        _ => {
            return Err(Error::Option(format!(
                "-profile: {}_nvenc has no profile `{name}`",
                codec.name()
            )))
        }
    })
}

/// The rate of frames `ticks` apart, the nearest common one if it is within
/// 5%: Matroska rounds its timestamps to milliseconds.
fn rate_from_ticks(ticks: i64, (num, den): (u32, u32)) -> Option<(u32, u32)> {
    const COMMON: [(u32, u32); 10] = [
        (24000, 1001),
        (24, 1),
        (25, 1),
        (30000, 1001),
        (30, 1),
        (48, 1),
        (50, 1),
        (60000, 1001),
        (60, 1),
        (120, 1),
    ];
    if ticks <= 0 {
        return None;
    }
    let rate = f64::from(den) / (f64::from(num) * ticks as f64);
    let off = |c: &(u32, u32)| (f64::from(c.0) / f64::from(c.1) / rate - 1.0).abs();
    let near = COMMON
        .into_iter()
        .min_by(|a, b| off(a).total_cmp(&off(b)))
        .filter(|c| off(c) < 0.05);
    near.or_else(|| {
        (0.5..=1000.0)
            .contains(&rate)
            .then_some(((rate * 1000.0).round() as u32, 1000))
    })
}

impl NvencEncoder {
    pub(super) fn new(known: HardwareCodec) -> Self {
        Self {
            name: known.name,
            codec: known.codec,
            settings: Settings::parse(known.codec, &Dictionary::new())
                .expect("no options, so none is wrong"),
            full_range: false,
            held: None,
            open: None,
            packets: VecDeque::new(),
            ended: false,
            failed: None,
        }
    }

    fn start(&mut self, frame: &VideoFrame, rate: (u32, u32)) -> Result<()> {
        let mut config = self.settings.config(self.codec, frame, rate)?;
        if self.full_range {
            // 2 is "not said" in each of these.
            config.color = Some(ColorDescription::new(2, 2, 2, true));
        }
        let timed = frame.pts.is_some();
        if !timed && self.codec != CodecId::Avif {
            // Without timestamps nothing would tell a reordered stream's
            // picture order.
            config.b_frames = Some(0);
        }
        let inner = rusty_nvenc::Encoder::new(&config).map_err(|e| explain(self.name, &e))?;
        self.open = Some(Open {
            inner,
            size: (frame.width, frame.height),
            format: frame.format,
            timed,
            last_pts: None,
            scratch: Vec::new(),
        });
        Ok(())
    }

    fn encode(&mut self, frame: &VideoFrame) -> Result<()> {
        let name = self.name;
        let strip = self.codec == CodecId::Avif;
        let Some(open) = &mut self.open else {
            return Err(Error::unsupported("the encoder was not started"));
        };
        if (frame.width, frame.height) != open.size || frame.format != open.format {
            return Err(Error::Unsupported(format!(
                "{name}: the frame size or format changes within the stream"
            )));
        }
        let pts = match (frame.pts, open.last_pts) {
            (Some(pts), _) if open.timed => pts,
            (_, last) => last.map_or(0, |p| p + 1),
        };
        open.last_pts = Some(pts);
        let shifted = pts
            .checked_add(PTS_OFFSET)
            .and_then(|p| u64::try_from(p).ok())
            .ok_or_else(|| Error::Unsupported(format!("{name}: timestamp {pts} is too large")))?;
        loop {
            match open.send(frame, shifted) {
                Err(rusty_nvenc::Error::QueueFull) => {
                    let packet = open.inner.receive_packet().map_err(|e| explain(name, &e))?;
                    let packet =
                        packet.ok_or_else(|| explain(name, &rusty_nvenc::Error::QueueFull))?;
                    self.packets.push_back(to_rff(packet, open.timed, strip));
                }
                other => break other.map_err(|e| explain(name, &e))?,
            }
        }
        self.collect()
    }

    /// Takes the packets that are ready.
    fn collect(&mut self) -> Result<()> {
        if let Some(open) = &mut self.open {
            while let Some(packet) = open
                .inner
                .receive_packet()
                .map_err(|e| explain(self.name, &e))?
            {
                let strip = self.codec == CodecId::Avif;
                self.packets.push_back(to_rff(packet, open.timed, strip));
            }
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if let Some(only) = self.held.take() {
            self.start(&only, DEFAULT_RATE)?;
            self.encode(&only)?;
        }
        if let Some(open) = &mut self.open {
            open.inner.finish().map_err(|e| explain(self.name, &e))?;
        }
        self.collect()
    }
}

impl Open {
    fn send(
        &mut self,
        frame: &VideoFrame,
        pts: u64,
    ) -> std::result::Result<(), rusty_nvenc::Error> {
        let plane = |i: usize| (&frame.planes[i][..], frame.strides[i]);
        if frame.format != PixelFormat::Yuv420p10 {
            return self.inner.send_host_frame(&HostFrame::yuv420p(
                plane(0),
                plane(1),
                plane(2),
                pts,
            ));
        }
        p010(frame, &mut self.scratch);
        let packed = P010Frame::from_p010(&self.scratch, frame.width, frame.height, pts)?;
        self.inner.send_frame(&packed)
    }
}

/// Packs planar 10-bit samples as the GPU takes them: interleaved chroma, the
/// value in the high bits.
fn p010(frame: &VideoFrame, out: &mut Vec<u16>) {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let high = |s: &[u8]| u16::from_le_bytes([s[0], s[1]]) << 6;
    let rows = |i: usize, width: usize| {
        frame.planes[i]
            .chunks(frame.strides[i].max(1))
            .map(move |row| row[..width * 2].chunks_exact(2).map(high))
    };
    out.clear();
    out.reserve(w * h * 3 / 2);
    for row in rows(0, w).take(h) {
        out.extend(row);
    }
    for (u, v) in rows(1, w / 2).zip(rows(2, w / 2)).take(h / 2) {
        out.extend(u.zip(v).flat_map(|(u, v)| [u, v]));
    }
}

fn to_rff(packet: rusty_nvenc::Packet, timed: bool, av1: bool) -> Packet {
    let mut data = packet.data;
    // MP4 and Matroska store AV1 without the temporal delimiter.
    if av1 && data.starts_with(&[0x12, 0]) {
        data.drain(..2);
    }
    let mut out = Packet {
        data,
        ..Packet::default()
    };
    if timed {
        out.pts = Some(packet.pts as i64 - PTS_OFFSET);
        out.dts = Some(packet.dts - PTS_OFFSET);
    }
    out.flags.keyframe = packet.keyframe;
    out
}

impl Encoder for NvencEncoder {
    /// Reads the options and loads the driver, so that a machine without one
    /// says so before the output file is touched.
    fn configure(&mut self, options: &Dictionary) -> Result<()> {
        self.settings = Settings::parse(self.codec, options)?;
        if let Some(name) = self.settings.profile.as_deref() {
            let codec = match self.codec {
                CodecId::H264 => Codec::H264,
                CodecId::Hevc => Codec::Hevc,
                _ => Codec::Av1,
            };
            profile(codec, name)?;
        }
        rusty_nvenc::Driver::load()
            .map(drop)
            .map_err(|e| explain(self.name, &e))
    }

    fn accepted_pixel_formats(&self) -> Option<Vec<PixelFormat>> {
        let mut formats = vec![PixelFormat::Yuv420p];
        if self.codec != CodecId::H264 {
            formats.push(PixelFormat::Yuv420p10);
        }
        Some(formats)
    }

    fn set_color_range(&mut self, range: ColorRange) -> bool {
        self.full_range = range == ColorRange::Full;
        true
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(frame) = frame else {
            return Err(Error::Unsupported(format!(
                "{}: an audio frame on a video encoder",
                self.name
            )));
        };
        if self.open.is_none() {
            let rate = match (self.settings.frame_rate, self.held.take()) {
                (Some(rate), _) => rate,
                (None, None) => {
                    self.held = Some(frame.clone());
                    return Ok(());
                }
                (None, Some(first)) => {
                    let ticks = first.pts.zip(frame.pts).map(|(a, b)| b.saturating_sub(a));
                    let rate = ticks
                        .zip(self.settings.time_base)
                        .and_then(|(ticks, base)| rate_from_ticks(ticks, base))
                        .unwrap_or(DEFAULT_RATE);
                    self.start(&first, rate)?;
                    self.encode(&first)?;
                    rate
                }
            };
            if self.open.is_none() {
                self.start(frame, rate)?;
            }
        }
        self.encode(frame)
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(packet) = self.packets.pop_front() {
            return Ok(packet);
        }
        match self.failed.take() {
            Some(e) => Err(e),
            None if self.ended => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) {
        if !self.ended {
            self.ended = true;
            self.failed = self.finish().err();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(codec: CodecId, options: &[(&str, &str)]) -> Result<Settings> {
        let mut d = Dictionary::new();
        for (k, v) in options {
            d.set(*k, *v);
        }
        Settings::parse(codec, &d)
    }

    fn rate(codec: CodecId, options: &[(&str, &str)]) -> RateControl {
        parse(codec, options).expect("valid").rate_control
    }

    #[test]
    fn rate_control_follows_the_options() {
        let hevc = CodecId::Hevc;
        let quality = |q: u8| RateControl::ConstantQuality(TargetQuality::new(q));
        assert_eq!(rate(hevc, &[]), quality(24));
        assert_eq!(rate(CodecId::Avif, &[]), quality(30));
        assert_eq!(rate(hevc, &[("crf", "20")]), quality(20));
        assert_eq!(rate(hevc, &[("qp", "20")]), RateControl::const_qp(20));
        // FFmpeg's usual spelling of constant quality.
        let usual = [("rc", "vbr"), ("cq", "19"), ("b", "0")];
        assert_eq!(rate(hevc, &usual), quality(19));
        let RateControl::Vbr(b) = rate(hevc, &[("b", "5M"), ("maxrate", "8M")]) else {
            panic!("a bitrate means VBR");
        };
        assert_eq!((b.average, b.max), (5_000_000, Some(8_000_000)));
        let cbr = [("rc", "cbr"), ("b", "5M"), ("bufsize", "10M")];
        let RateControl::Cbr(b) = rate(hevc, &cbr) else {
            panic!("CBR was asked for");
        };
        assert_eq!(b.vbv_buffer_size, Some(10_000_000));
    }

    #[test]
    fn a_wrong_option_is_an_error_that_names_it() {
        for (codec, key, text) in [
            (CodecId::H264, "preset", "p8"),
            (CodecId::H264, "tune", "uhq"),
            (CodecId::Hevc, "qp", "52"),
            (CodecId::Hevc, "cq", "x"),
            (CodecId::Hevc, "g", "0"),
            (CodecId::Hevc, "rc", "cbr"),
            (CodecId::Hevc, "rc", "constqp"),
            (CodecId::Avif, "b", "fast"),
        ] {
            let e = parse(codec, &[(key, text)]).expect_err(text).to_string();
            assert!(e.contains(&format!("-{key}")), "{e}");
        }
        assert!(parse(CodecId::Avif, &[("qp", "200")]).is_ok());
        assert!(profile(Codec::H264, "main10").is_err());
    }

    #[test]
    fn the_frame_rate_comes_from_the_timestamps() {
        // Matroska: 33 ms for 30 fps, 42 ms for 24, 16 ms for 60.
        assert_eq!(rate_from_ticks(33, (1, 1000)), Some((30, 1)));
        assert_eq!(rate_from_ticks(16, (1, 1000)), Some((60, 1)));
        assert_eq!(rate_from_ticks(42, (1, 1000)), Some((24000, 1001)));
        assert_eq!(rate_from_ticks(3003, (1, 90000)), Some((30000, 1001)));
        assert_eq!(rate_from_ticks(1, (1, 10)), Some((10000, 1000)));
        assert_eq!(rate_from_ticks(0, (1, 1000)), None);
    }

    #[test]
    fn ten_bit_frames_are_packed_for_the_gpu() {
        let le = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|s| s.to_le_bytes()).collect() };
        // 2x2 with one sample of padding on every row.
        let frame = VideoFrame {
            width: 2,
            height: 2,
            format: PixelFormat::Yuv420p10,
            planes: vec![le(&[1, 2, 9, 3, 1023, 9]), le(&[4, 9]), le(&[5, 9])],
            strides: vec![6, 4, 4],
            pts: None,
        };
        let mut out = vec![7; 3];
        p010(&frame, &mut out);
        assert_eq!(out, [1, 2, 3, 1023, 4, 5].map(|v: u16| v << 6));
    }
}
