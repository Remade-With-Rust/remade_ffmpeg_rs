//! Decodes a file on the GPU and writes the raw frames, or a hash of each.
//!
//! ```sh
//! cargo run --release -p rusty_nvdec --example nvdec_dump -- in.264 out.nv12
//! cargo run --release -p rusty_nvdec --example nvdec_dump -- in.ivf --hash
//! cargo run --release -p rusty_nvdec --example nvdec_dump -- --caps
//! ```
//!
//! The output is NV12, or P010/P012 for deeper streams, or the three planes of
//! a 4:4:4 stream, one frame after the other. View it with
//! `ffplay -f rawvideo -pixel_format nv12 -video_size WxH out.nv12`.
//! The output `-` is standard output. Each change of size or format goes to
//! standard error, before the first frame that has it.
//! `--hash` prints one line per frame instead: number, size, format, a 64-bit
//! hash of the pixels. `--caps` prints what the GPU can decode.

mod support;

use std::io::Write;
use std::process::ExitCode;

use rusty_nvdec::{Config, Decoder};
use support::{hash, Stream, HASH_START};

// Project convention: every binary that runs a codec runs under rusty_alloc.
// The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["--caps"] => caps(),
        [input, "--hash"] => dump(input, None),
        [input, output] => dump(input, Some(output)),
        _ => {
            eprintln!("usage: nvdec_dump INPUT OUTPUT | INPUT --hash | --caps");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("nvdec_dump: {e}");
            ExitCode::FAILURE
        }
    }
}

fn dump(input: &str, output: Option<&str>) -> Result<(), String> {
    let stream = Stream::open(input)?;
    let mut decoder = Decoder::new(&Config::new(stream.codec)).map_err(|e| e.to_string())?;
    let mut file = output
        .map(
            |path| -> std::io::Result<std::io::BufWriter<Box<dyn Write>>> {
                Ok(std::io::BufWriter::new(match path {
                    "-" => Box::new(std::io::stdout()),
                    path => Box::new(std::fs::File::create(path)?),
                }))
            },
        )
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut count = 0u64;
    let mut last = None;
    let mut drain = |decoder: &mut Decoder| -> Result<(), String> {
        while let Some(written) = decoder
            .receive_frame_with(|frame| {
                let info = frame.info();
                match &mut file {
                    Some(file) => {
                        let now = (info.width, info.height, info.format);
                        if last.replace(now) != Some(now) {
                            eprintln!("frame {count}: {}x{} {:?}", now.0, now.1, now.2);
                        }
                        file.write_all(frame.data())
                    }
                    None => {
                        println!(
                            "{count} {}x{} {:?} {:016x}",
                            info.width,
                            info.height,
                            info.format,
                            hash(HASH_START, frame.data())
                        );
                        Ok(())
                    }
                }
            })
            .map_err(|e| e.to_string())?
        {
            written.map_err(|e| e.to_string())?;
            count += 1;
        }
        Ok(())
    };
    let mut errors = 0;
    for (range, timestamp) in &stream.packets {
        // A damaged packet costs its own pictures, not the stream.
        if let Err(e) = decoder.send_packet(&stream.data[range.clone()], *timestamp) {
            errors += 1;
            eprintln!("packet at byte {}: {e}", range.start);
        }
        drain(&mut decoder)?;
    }
    decoder.finish().map_err(|e| e.to_string())?;
    drain(&mut decoder)?;
    if let Some(file) = &mut file {
        file.flush().map_err(|e| e.to_string())?;
    }
    eprintln!("{count} frames, {errors} errors");
    match (count, errors) {
        (0, 1..) => Err("nothing could be decoded".into()),
        _ => Ok(()),
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn caps() -> Result<(), String> {
    Err("NVDEC needs Linux x86-64 or Windows x86-64".into())
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn caps() -> Result<(), String> {
    use rusty_nvdec::{ChromaFormat, Codec, CudaContext, Driver, PixelFormat};
    let error = |e: rusty_nvdec::Error| e.to_string();
    let driver = Driver::load().map_err(error)?;
    let cuda = CudaContext::create(0).map_err(error)?;
    println!(
        "{}, CUDA driver {}",
        cuda.device_name().map_err(error)?,
        cuda.driver_version()
    );
    for codec in Codec::ALL {
        for chroma in [
            ChromaFormat::Monochrome,
            ChromaFormat::Yuv420,
            ChromaFormat::Yuv422,
            ChromaFormat::Yuv444,
        ] {
            for depth in [8, 10, 12] {
                let c = driver
                    .capabilities(&cuda, codec, chroma, depth)
                    .map_err(error)?;
                if c.supported {
                    println!(
                        "{codec:?} {chroma:?} {depth} bits: {}x{} to {}x{}, \
                         {} macroblocks, engines {}, outputs {}",
                        c.min_size.0,
                        c.min_size.1,
                        c.max_size.0,
                        c.max_size.1,
                        c.max_macroblocks,
                        c.engines,
                        [
                            PixelFormat::Nv12,
                            PixelFormat::P010,
                            PixelFormat::Yuv444,
                            PixelFormat::Yuv444P10
                        ]
                        .into_iter()
                        .filter(|&f| c.outputs(f))
                        .map(|f| format!("{f:?}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                    );
                } else {
                    println!("{codec:?} {chroma:?} {depth} bits: not supported");
                }
            }
        }
    }
    Ok(())
}
