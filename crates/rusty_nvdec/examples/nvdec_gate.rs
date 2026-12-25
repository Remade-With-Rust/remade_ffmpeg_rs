//! The correctness gate: is what the GPU decodes byte-identical to FFmpeg?
//!
//! Decoding is exact by specification, so there is no tolerance, except for
//! MPEG-1, MPEG-2 and MPEG-4 part 2: they leave the rounding of the inverse
//! transform to the decoder. Those are compared exactly with FFmpeg's cuvid
//! decoders, the same hardware, and with `--psnr` with its software ones.
//!
//! The gate
//! decodes a file with this crate and with an FFmpeg decoder at the same
//! time, and compares frame count, order, size and every sample.
//!
//! ```sh
//! nvdec_gate FILE [--decoder NAME] [options]
//! ```
//!
//! `--decoder` is FFmpeg's decoder: by default its software one (`h264`,
//! `hevc`, `vp9`, `libdav1d`); `h264_cuvid` and its siblings are the same
//! hardware through FFmpeg. `FFMPEG` names the program (default `ffmpeg`).
//!
//! | option | |
//! |---|---|
//! | `--low-delay` | [`Config::low_delay`]; also prints how long frames were held |
//! | `--chunk N` | cut an Annex B file every N bytes instead of at pictures |
//! | `--extra N` | [`Config::extra_surfaces`] |
//! | `--max W H` | [`Config::max_size`] |
//! | `--hold` | receive nothing until the decoder answers `QueueFull` |
//! | `--gpu` | read frames through the GPU-frame API |
//! | `--psnr DB` | every frame may differ from the reference, but by no more than this |
//! | `--annex-b` | send an AV1 file in the length-delimited format instead ([`Config::av1_annex_b`]) |
//! | `--point N` | [`Config::av1_operating_point`], also for libdav1d |
//! | `--all-layers` | [`Config::av1_all_layers`], also for libdav1d |
//! | `--pts FILE` | one presentation time per packet, one per line |
//! | `--fault pitch\|crop\|drop\|panic` | one deliberate mistake: the gate must fail (feature `fault-injection`) |
//!
//! Exit status: 0 identical (or, with `--psnr`, close), 1 different, 2 the gate itself failed, 3 our
//! decoder refused the stream with a typed error and gave no frame, 4
//! identical to a reference that is itself in doubt: FFmpeg failed or logged
//! an error, so its output proves nothing and needs another witness (for a
//! conformance stream, the suite's own checksum).
//!
//! "Identical" means equal to what FFmpeg wrote. Both may leave out the same
//! picture (a leading picture without its reference, for one): compare
//! `packets=` with `frames=`.

mod support;

use std::io::{BufRead, BufReader, Read};
use std::process::{Child, ChildStdout, Command, ExitCode, Stdio};
use std::sync::mpsc::{channel, Receiver};

use rusty_nvdec::{Codec, Config, Decoder, Error, Frame, PixelFormat};
use support::{hash, Stream, HASH_START};

// Project convention: every binary that runs a codec runs under rusty_alloc.
// The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

struct Args {
    file: String,
    decoder: Option<String>,
    chunk: Option<usize>,
    hold: bool,
    gpu: bool,
    pts: Option<String>,
    psnr: Option<f64>,
    low_delay: bool,
    extra: Option<u32>,
    max: Option<(u32, u32)>,
    annex_b: bool,
    point: Option<u32>,
    all_layers: bool,
    fault: Option<String>,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args).and_then(|a| compare(&a)) {
        Ok(code) => code,
        Err(e) => {
            println!("GATE ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        file: String::new(),
        decoder: None,
        chunk: None,
        hold: false,
        gpu: false,
        pts: None,
        psnr: None,
        low_delay: false,
        extra: None,
        max: None,
        annex_b: false,
        point: None,
        all_layers: false,
        fault: None,
    };
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let mut value = || it.next().cloned().ok_or(format!("{arg} needs a value"));
        let number = |s: String| s.parse::<u32>().map_err(|e| format!("{arg} {s}: {e}"));
        match arg.as_str() {
            "--decoder" => out.decoder = Some(value()?),
            "--chunk" => out.chunk = Some(number(value()?)? as usize),
            "--hold" => out.hold = true,
            "--gpu" => out.gpu = true,
            "--psnr" => out.psnr = Some(value()?.parse().map_err(|e| format!("{arg}: {e}"))?),
            "--pts" => out.pts = Some(value()?),
            "--low-delay" => out.low_delay = true,
            "--extra" => out.extra = Some(number(value()?)?),
            "--max" => out.max = Some((number(value()?)?, number(value()?)?)),
            "--annex-b" => out.annex_b = true,
            "--point" => out.point = Some(number(value()?)?),
            "--all-layers" => out.all_layers = true,
            "--fault" => out.fault = Some(value()?),
            _ if arg.starts_with("--") => return Err(format!("unknown option {arg}")),
            _ => out.file = arg.clone(),
        }
    }
    if out.file.is_empty() {
        return Err("usage: nvdec_gate FILE [--decoder NAME] [options]".into());
    }
    Ok(out)
}

#[cfg(feature = "fault-injection")]
fn set_fault(config: &mut Config, name: &str) -> Result<(), String> {
    use rusty_nvdec::Fault;
    config.fault = Some(match name {
        "pitch" => Fault::WrongPitch,
        "crop" => Fault::WrongCrop,
        "drop" => Fault::DropFrame,
        "panic" => Fault::Panic,
        _ => return Err(format!("no fault called {name}")),
    });
    Ok(())
}

#[cfg(not(feature = "fault-injection"))]
fn set_fault(_: &mut Config, _: &str) -> Result<(), String> {
    Err("--fault needs the feature fault-injection".into())
}

/// FFmpeg decoding the same file to raw frames on a pipe.
struct Reference {
    child: Child,
    frames: BufReader<ChildStdout>,
    log: Receiver<String>,
    name: String,
    /// Bytes of each frame come as separate U and V planes.
    planar: bool,
    /// Samples of 10 and 12 bits are in the high bits.
    high_bits: bool,
    gray: bool,
    what: String,
    /// The errors it has logged so far.
    complaints: Vec<String>,
}

/// Whether a line of FFmpeg's log, printed with its level, is an error. What
/// its raw video writer says is about timestamps, which it does not write.
fn is_error(line: &str) -> bool {
    !line.contains("[rawvideo @")
        && ["[error]", "[fatal]", "[panic]"]
            .iter()
            .any(|level| line.contains(level))
}

impl Reference {
    /// `options` are the decoder's.
    fn start(file: &str, decoder: &str, options: &[String]) -> Result<Self, String> {
        let program = std::env::var("FFMPEG").unwrap_or_else(|_| "ffmpeg".into());
        let mut child = Command::new(&program)
            .args([
                "-hide_banner",
                "-nostdin",
                "-nostats",
                "-v",
                "repeat+level+info",
            ])
            .args(["-hwaccel", "none", "-c:v", decoder])
            .args(options)
            .args(["-i", file])
            .args(["-map", "0:v:0", "-fps_mode", "passthrough"])
            .args(["-noautoscale", "-c:v", "rawvideo", "-f", "rawvideo", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {program}: {e}"))?;
        let stdout = child.stdout.take().ok_or("no stdout")?;
        let stderr = child.stderr.take().ok_or("no stderr")?;
        let (send, log) = channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                let line = String::from_utf8_lossy(&line).trim().to_owned();
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        Ok(Self {
            child,
            frames: BufReader::with_capacity(1 << 20, stdout),
            log,
            name: decoder.to_owned(),
            planar: true,
            high_bits: false,
            gray: false,
            what: String::new(),
            complaints: Vec::new(),
        })
    }

    /// Waits for FFmpeg to say what it writes. False if it wrote nothing.
    fn identify(&mut self) -> bool {
        let mut output = false;
        while let Ok(line) = self.log.recv() {
            if is_error(&line) {
                self.complaints.push(line);
                continue;
            }
            if line.contains("->") && line.contains("rawvideo") {
                // `Stream #0:0 -> #0:0 (h264 (native) -> rawvideo (native))`
                self.what = line;
            } else if line.contains("Output #0") {
                output = true;
            } else if output && line.contains("Video: rawvideo") {
                self.gray = line.contains(", gray");
                self.planar = !(line.contains(", nv12") || line.contains(", p01"));
                self.high_bits = !self.planar || line.contains("msble") || line.contains("p16le");
                return true;
            }
        }
        false
    }

    /// The next frame, in our layout, given its size. `None` at the end.
    fn next(&mut self, like: &Frame) -> Result<Option<Vec<u8>>, String> {
        let info = like.info();
        let bytes = info.format.bytes_per_sample();
        let (width, height) = (info.width as usize, info.height as usize);
        let full = info.format.planes() == 3;
        let cw = if full { width } else { width.div_ceil(2) };
        let ch = info.chroma_rows();
        let luma = width * height * bytes;
        let chroma = if self.gray { 0 } else { cw * ch * bytes };
        let mut raw = vec![0; luma + 2 * chroma];
        let mut got = 0;
        while got < raw.len() {
            match self.frames.read(&mut raw[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => return Err(format!("reading from FFmpeg: {e}")),
            }
        }
        if got == 0 {
            return Ok(None);
        }
        if got < raw.len() {
            return Err(format!("FFmpeg's output ends inside a frame ({got} bytes)"));
        }
        // Most of FFmpeg's planar formats keep deep samples in the low bits.
        let shift = if self.high_bits {
            0
        } else {
            16 - u32::from(info.format.bit_depth())
        };
        let sample = |at: usize| -> [u8; 2] {
            if bytes == 1 {
                [raw[at], 0]
            } else {
                (u16::from_le_bytes([raw[at], raw[at + 1]]) << shift).to_le_bytes()
            }
        };
        let stride = info.stride();
        let mut out = vec![0; info.byte_len()];
        for y in 0..height {
            for x in 0..width {
                let s = sample((y * width + x) * bytes);
                let at = y * stride + x * bytes;
                out[at..at + bytes].copy_from_slice(&s[..bytes]);
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                for plane in 0..2 {
                    let s = if self.gray {
                        // Monochrome: the middle value.
                        if bytes == 1 {
                            [128, 0]
                        } else {
                            0x8000u16.to_le_bytes()
                        }
                    } else if self.planar {
                        sample(luma + plane * chroma + (y * cw + x) * bytes)
                    } else {
                        sample(luma + (y * cw * 2 + x * 2 + plane) * bytes)
                    };
                    let at = if full {
                        (height + plane * ch + y) * stride + x * bytes
                    } else {
                        (height + y) * stride + (x * 2 + plane) * bytes
                    };
                    out[at..at + bytes].copy_from_slice(&s[..bytes]);
                }
            }
        }
        Ok(Some(out))
    }

    /// Bytes FFmpeg still had to give, its exit status, and the errors it
    /// logged.
    fn finish(&mut self) -> Result<(u64, bool, Vec<String>), String> {
        let left = std::io::copy(&mut self.frames, &mut std::io::sink());
        let left = left.map_err(|e| format!("reading from FFmpeg: {e}"))?;
        let status = self.child.wait().map_err(|e| e.to_string())?;
        // The log ends when FFmpeg does.
        self.complaints
            .extend(self.log.iter().filter(|l| is_error(l)));
        let complaints = core::mem::take(&mut self.complaints);
        Ok((left, status.success(), complaints))
    }
}

impl Drop for Reference {
    fn drop(&mut self) {
        // It may still be writing if the gate gave up early.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// What the comparison has seen.
#[derive(Default)]
struct Tally {
    frames: u64,
    bytes: u64,
    different: u64,
    /// The worst frame's PSNR over all samples, and which frame it is.
    worst: Option<(f64, u64)>,
    missing: u64,
    first: Option<String>,
    hash: u64,
    sizes: Vec<(u32, u32, PixelFormat)>,
    status: Vec<(String, u64)>,
    timestamps: Vec<i64>,
}

impl Tally {
    fn frame(&mut self, reference: &mut Reference, frame: &Frame) -> Result<(), String> {
        let info = frame.info();
        let size = (info.width, info.height, info.format);
        if self.sizes.last() != Some(&size) {
            self.sizes.push(size);
        }
        let status = format!("{:?}", info.status);
        match self.status.iter_mut().find(|(s, _)| *s == status) {
            Some((_, n)) => *n += 1,
            None => self.status.push((status, 1)),
        }
        self.timestamps.push(info.timestamp);
        self.hash = hash(self.hash, frame.data());
        self.bytes += frame.data().len() as u64;
        let index = self.frames;
        self.frames += 1;
        let Some(want) = reference.next(frame)? else {
            self.missing += 1;
            return Ok(());
        };
        if want != frame.data() {
            self.different += 1;
            let db = psnr(&want, frame);
            if self.worst.is_none_or(|(least, _)| db < least) {
                self.worst = Some((db, index));
            }
            if self.first.is_none() {
                let count = want
                    .iter()
                    .zip(frame.data())
                    .filter(|(a, b)| a != b)
                    .count();
                let at = want
                    .iter()
                    .zip(frame.data())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                self.first = Some(format!(
                    "frame {index}, row {}, byte {} of the row: {} for {}; {count} bytes differ",
                    at / info.stride(),
                    at % info.stride(),
                    frame.data()[at],
                    want[at]
                ));
            }
        }
        Ok(())
    }
}

/// Peak signal-to-noise ratio in dB of a frame, over all samples of all planes.
fn psnr(want: &[u8], frame: &Frame) -> f64 {
    let format = frame.info().format;
    let (sum, count) = if format.bytes_per_sample() == 1 {
        let square = |(&a, &b): (&u8, &u8)| f64::from(a.abs_diff(b)).powi(2);
        let sum: f64 = want.iter().zip(frame.data()).map(square).sum();
        (sum / 255f64.powi(2), want.len())
    } else {
        let sample = |b: &[u8]| f64::from(u16::from_le_bytes([b[0], b[1]]));
        let pairs = want.chunks_exact(2).zip(frame.data().chunks_exact(2));
        let sum: f64 = pairs.map(|(a, b)| (sample(a) - sample(b)).powi(2)).sum();
        (sum / 65535f64.powi(2), want.len() / 2)
    };
    -10.0 * (sum / count as f64).log10()
}

fn receive(decoder: &mut Decoder, gpu: bool) -> Result<Option<Frame>, Error> {
    if gpu {
        receive_gpu(decoder)
    } else if decoder.queued_frames() % 2 == 0 {
        // Both host paths take turns, so that both are compared.
        decoder.receive_frame()
    } else {
        decoder.receive_frame_with(|frame| frame.to_owned())
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn receive_gpu(decoder: &mut Decoder) -> Result<Option<Frame>, Error> {
    decoder
        .receive_gpu_frame_with(|frame| {
            let rows = u64::from(frame.info().height.next_multiple_of(2));
            assert_eq!(
                frame.chroma_ptr(),
                frame.luma_ptr() + rows * frame.pitch() as u64
            );
            assert_eq!(frame.plane_ptr(0), Some(frame.luma_ptr()));
            assert_eq!(frame.plane_ptr(1), Some(frame.chroma_ptr()));
            let last = (frame.info().format.planes() == 3)
                .then(|| frame.luma_ptr() + 2 * rows * frame.pitch() as u64);
            assert_eq!(frame.plane_ptr(2), last);
            assert!(!frame.cuda().as_raw().is_null());
            frame.to_host()
        })?
        .transpose()
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn receive_gpu(decoder: &mut Decoder) -> Result<Option<Frame>, Error> {
    decoder.receive_frame()
}

fn compare(args: &Args) -> Result<ExitCode, String> {
    let mut stream = Stream::open(&args.file)?;
    if let Some(size) = args.chunk {
        stream.rechunk(size);
    }
    if let Some(path) = &args.pts {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let times: Vec<i64> = text.lines().filter_map(|l| l.trim().parse().ok()).collect();
        if times.len() != stream.packets.len() {
            return Err(format!(
                "{} timestamps for {} packets",
                times.len(),
                stream.packets.len()
            ));
        }
        for (packet, time) in stream.packets.iter_mut().zip(times) {
            packet.1 = Some(time);
        }
    }
    let name = args.decoder.clone().unwrap_or_else(|| {
        match stream.codec {
            Codec::H264 => "h264",
            Codec::Hevc => "hevc",
            Codec::Vp9 => "vp9",
            Codec::Vp8 => "vp8",
            Codec::Mpeg1 => "mpeg1video",
            Codec::Mpeg2 => "mpeg2video",
            Codec::Mpeg4 => "mpeg4",
            Codec::Vc1 => "vc1",
            _ => "libdav1d",
        }
        .to_owned()
    });
    let mut config = Config::new(stream.codec);
    config.low_delay = args.low_delay;
    config.extra_surfaces = args.extra.unwrap_or(config.extra_surfaces);
    config.max_size = args.max;
    if let Some(fault) = &args.fault {
        set_fault(&mut config, fault)?;
    }

    let mut options = Vec::new();
    if let Some(point) = args.point {
        config.av1_operating_point = point.try_into().map_err(|_| "--point is too large")?;
        options.extend(["-oppoint".to_owned(), point.to_string()]);
    }
    if args.all_layers {
        config.av1_all_layers = true;
        options.extend(["-alllayers".to_owned(), "1".to_owned()]);
    }
    if args.annex_b {
        config.av1_annex_b = true;
        stream.rewrite_as_annex_b()?;
    }

    let mut reference = Reference::start(&args.file, &name, &options)?;
    let reference_works = reference.identify();
    let mut tally = Tally {
        hash: HASH_START,
        ..Tally::default()
    };
    let mut errors: Vec<String> = Vec::new();
    let mut decoder = match Decoder::new(&config) {
        Ok(d) => d,
        Err(e) => return Err(format!("no decoder: {e}")),
    };
    let mut full = 0u64;
    let mut held_most = 0usize;
    let mut drain = |decoder: &mut Decoder, tally: &mut Tally| -> Result<(), String> {
        loop {
            match receive(decoder, args.gpu) {
                Ok(Some(frame)) if reference_works => tally.frame(&mut reference, &frame)?,
                Ok(Some(_)) => tally.frames += 1,
                Ok(None) => return Ok(()),
                Err(e) => return Err(format!("receiving a frame: {e}")),
            }
        }
    };
    for (sent, (range, timestamp)) in stream.packets.iter().enumerate() {
        let data = &stream.data[range.clone()];
        let mut result = decoder.send_packet(data, *timestamp);
        if result == Err(Error::QueueFull) {
            full += 1;
            drain(&mut decoder, &mut tally)?;
            result = decoder.send_packet(data, *timestamp);
        }
        if let Err(e) = result {
            errors.push(e.to_string());
        }
        if !args.hold {
            drain(&mut decoder, &mut tally)?;
            held_most = held_most.max((sent + 1).saturating_sub(tally.frames as usize));
        }
    }
    if let Err(e) = decoder.finish() {
        errors.push(e.to_string());
    }
    drain(&mut decoder, &mut tally)?;
    let moved = decoder.moved_frames();
    let failed = decoder.failed_pictures();
    let (left, clean_exit, complaints) = reference.finish()?;

    let mut known: Vec<i64> = stream.packets.iter().filter_map(|p| p.1).collect();
    known.sort_unstable();
    let carried = tally
        .timestamps
        .iter()
        .filter(|t| known.binary_search(t).is_ok())
        .count();
    let rising = tally.timestamps.windows(2).all(|w| w[0] < w[1]);

    println!("file={}", args.file);
    println!(
        "reference={} [{}]",
        reference.name,
        if reference_works {
            &reference.what
        } else {
            "gave no output"
        }
    );
    println!(
        "reference_exit={} reference_errors={}",
        if clean_exit { "ok" } else { "FAILED" },
        complaints.len()
    );
    for line in complaints.iter().take(3) {
        println!("  {line}");
    }
    println!("sizes={:?}", tally.sizes);
    println!(
        "packets={} frames={} bytes={} hash={:016x}",
        stream.packets.len(),
        tally.frames,
        tally.bytes,
        tally.hash
    );
    println!(
        "different={} beyond_reference={} reference_bytes_left={left}",
        tally.different, tally.missing
    );
    println!("status={:?}", tally.status);
    println!("timestamps carried={carried} rising={rising}");
    println!("held_most={held_most} queue_full={full} moved={moved}");
    println!("errors={} failed_pictures={failed}", errors.len());
    for e in errors.iter().take(3) {
        println!("  {e}");
    }
    if let Some(first) = &tally.first {
        println!("first difference: {first}");
    }
    if tally.frames == 0 && !errors.is_empty() {
        println!("RESULT refused");
        return Ok(ExitCode::from(3));
    }
    if let Some((db, index)) = tally.worst {
        println!("worst frame: {index}, {db:.2} dB");
    }
    let close = match (args.psnr, tally.worst) {
        (Some(floor), Some((worst, _))) => worst >= floor,
        _ => tally.different == 0,
    };
    let same = reference_works
        && tally.frames > 0
        && close
        && tally.missing == 0
        && left == 0
        && errors.is_empty();
    let verdict = if tally.different == 0 {
        "identical"
    } else {
        "close"
    };
    if same && !(clean_exit && complaints.is_empty()) {
        println!("RESULT {verdict}, but the reference reported errors");
        return Ok(ExitCode::from(4));
    }
    println!("RESULT {}", if same { verdict } else { "DIFFERENT" });
    Ok(ExitCode::from(u8::from(!same)))
}
