# rusty_nvdec

A pure-Rust front end to NVIDIA's NVDEC hardware video decoder: no C headers, no `bindgen`, no
`-sys` crate, no C toolchain in the build. The decoding twin of `rusty_nvenc`.

**An early release: the API may still change.** Checked on Windows with one GPU, an RTX 4060 Laptop.
The Linux code compiles but has not been run with a GPU yet.

## What it is

- **H.264, HEVC, VP9, AV1, VP8, MPEG-1, MPEG-2, MPEG-4 part 2 and VC-1 decoding on Linux x86-64
  and Windows x86-64**, 4:2:0, and 4:4:4 in HEVC, at the bit depths the GPU supports (8 bits; 10 and
  12 where the codec and GPU have them). Frames come out as NV12, P010 or P012, or as three planes
  for 4:4:4, in display order, cropped to the stream's display area, with timestamps.
- **What the stream says about a picture** comes with it: whether decoding can start there, HDR10
  mastering display and light level, HDR10+ and captions (as T.35 messages), time codes.
- **Host memory or GPU memory.** An owned copy, a borrowed host frame without an allocation per
  frame, or the mapped CUDA device memory itself.
- **Streaming**: send a packet, take the frames that are ready. A full queue is a typed answer,
  never a blocked callback. The stream may change size or format on the way.
- **It needs an NVIDIA GPU and NVIDIA's driver**, new enough for NVDEC API 12.1: driver
  **530.41.03 or newer on Linux, 531.61 or newer on Windows**. Without them every entry point
  returns a typed error; nothing falls back to software. What is checked is that the driver supports
  CUDA 12.1, as a few releases just before those do too.
- **The driver is NVIDIA's and is not replaced.** NVDEC is silicon, reached through NVIDIA's
  closed driver library, which also parses the bitstream. This crate replaces the C layer above
  the driver, not the driver.
- Not here: JPEG (NVDEC has a decoder for it), 4:2:2 output, deinterlacing, scaling, Direct3D and
  Vulkan surfaces, AV1 large scale tile streams, containers (packets must already be demuxed).

## Decoding

```rust,no_run
use rusty_nvdec::{Codec, Config, Decoder, Error};

fn drain(decoder: &mut Decoder) -> Result<(), Error> {
    while let Some(frame) = decoder.receive_frame()? {
        let info = frame.info();
        println!("{}x{} {:?} at {}", info.width, info.height, info.format, info.timestamp);
        let view = frame.as_ref();
        let (_y, _uv, _stride) = (view.luma(), view.chroma(), info.stride());
    }
    Ok(())
}

fn decode(packets: &[(Vec<u8>, i64)]) -> Result<(), Error> {
    let mut decoder = Decoder::new(&Config::new(Codec::Hevc))?;
    for (packet, timestamp) in packets {
        // An error is not the end: the next packet may be sent.
        if let Err(e) = decoder.send_packet(packet, Some(*timestamp)) {
            eprintln!("{e}");
        }
        drain(&mut decoder)?;
    }
    decoder.finish()?; // the last frames
    drain(&mut decoder)
}
```

What a packet holds:

| Codec | Packet |
|---|---|
| H.264, HEVC | Annex B byte stream (start codes), cut anywhere; one whole access unit with `low_delay` |
| MPEG-1, MPEG-2, MPEG-4, VC-1 | elementary stream (start codes), cut anywhere; the headers a container keeps apart go first |
| VP8 | one frame |
| VP9 | one frame or superframe |
| AV1 | one temporal unit, of low-overhead OBUs or with `av1_annex_b` in the length-delimited format |

`receive_frame_with` lends the frame in a buffer the decoder reuses, so nothing is allocated per
frame:

```rust,no_run
use rusty_nvdec::{Decoder, Error};

fn next_brightness(decoder: &mut Decoder) -> Result<Option<u64>, Error> {
    decoder.receive_frame_with(|frame| frame.luma().iter().map(|&y| u64::from(y)).sum())
}
```

## When the caller is slow

Finished frames wait in a queue. When it holds `Config::queue_limit` frames, `send_packet` answers
`Error::QueueFull` without consuming the packet: receive, then send it again. The driver's
callbacks never wait for the caller. If the parser needs a surface again whose frame has not been
received yet, the frame is copied to GPU memory of its own first; `Decoder::moved_frames` counts
those copies and `Config::extra_surfaces` makes them rarer.

## Low latency

`Config::low_delay` sets the display delay to zero and tells the parser that each packet is
exactly one picture, so that the frame comes back from the `send_packet` that carried it (for
streams without B-frames). Without it the parser waits for the start of the next picture.

## Frames in GPU memory

```rust,no_run
# #[cfg(all(target_arch = "x86_64", any(target_os = "linux", target_os = "windows")))]
# mod only_there {
use rusty_nvdec::{Decoder, Error};

fn next(decoder: &mut Decoder) -> Result<(), Error> {
    decoder.receive_gpu_frame_with(|frame| {
        // CUdeviceptr addresses in frame.cuda()'s context, which is current here.
        let (_luma, _chroma, _pitch) = (frame.luma_ptr(), frame.chroma_ptr(), frame.pitch());
        // Finish all GPU work that reads them before returning.
    })?;
    Ok(())
}
# }
```

The surface belongs to the driver and is unmapped when the closure returns, also if it panics.
`Decoder::with_device` runs several decoders in one shared CUDA context.

The crate's own copies run on the context's default stream. To read the frame on a CUDA stream of
your own, use the default stream first or synchronise the context: without that the order is not
proven.

## Many streams

One decoder for each stream, each on a thread of its own, in one shared context
(`Decoder::with_device`). The decoder engine is what they share out, so more streams do not make the
sum faster. Measured with `examples/nvdec_many` on an RTX 4060 Laptop, driver 616.64, on Windows,
with 1080p H.264, on a PC that had other work too; the medians of only two rounds, or a single one,
so all of these are "about":

- **As fast as possible**, with B-frames, frames left on the GPU: 983 frames a second in total with
  1, 2, 4 and 8 streams. When the first of eight streams was done, the slowest had done 97 % as much
  as the fastest. 115 to 130 microseconds of processor time a frame, with one stream as with eight.
  GPU memory: 131 MiB for one decoder with its context, 57 MiB each for eight.
- **Live, 60 frames a second, `Config::low_delay`**: from packet to frame 1.6 ms in the median and
  1.8 ms at the 99th percentile with eight streams, 1.2 and 1.8 ms with sixteen, and no frame later
  than its 16.7 ms. The packets of the streams were spread over the time of a frame. When those of
  eight streams came at the same moment it was 5.6 and 11 ms.
- **Sixteen decoders** over H.264, HEVC, VP9 and AV1 mixed: 1515 frames a second in total.

`Config::wait` (`CudaContext::create_waiting` for a shared context) chooses how threads wait for the
GPU. `Wait::Block` can save processor time when many streams are copied to host memory. It saved
nothing when the frames stayed on the GPU.

## Creating a CUDA context picks the GPU for the whole process (Windows laptops)

`Decoder::new` creates a CUDA context, and on Windows that moves the whole process to the NVIDIA
GPU for the rest of its life. On a laptop whose built-in screen is wired to the Intel or AMD GPU,
that screen can no longer be captured from the process afterwards (measured with `rusty_nvenc` on
an RTX 4060 laptop: the Intel GPU then listed no outputs). A program that decodes and also
captures the screen should do the two in separate processes.

## Metadata

`metadata()` on every kind of frame gives the SEI messages of H.264 and HEVC and the metadata OBUs of
AV1 that came with the picture:

```rust,no_run
use rusty_nvdec::{Frame, Metadata};

fn light(frame: &Frame) {
    for message in frame.metadata() {
        match message {
            Metadata::MasteringDisplay(d) => println!("up to {} cd/m2", d.max_luminance / 10_000),
            Metadata::ContentLight { max, .. } => println!("brightest pixel {max} cd/m2"),
            Metadata::ItuT35(bytes) => println!("captions or HDR10+: {} bytes", bytes.len()),
            _ => {}
        }
    }
}
```

They are on the frame whose picture carried them, usually a key picture for HDR10, and are not
repeated on later ones. For a scalable AV1 stream `Config::av1_operating_point` chooses the layers.

## Capabilities

`Driver::capabilities` answers for a codec, chroma format and bit depth: supported or not, the
smallest and largest size, the number of macroblocks, the number of decoder engines, and the
output formats. `nvdec_dump --caps` prints the whole table.

## Errors

Failures that the driver or this crate detects come back as `Error`. NVIDIA's driver parses the
bitstream inside the caller's process, and this crate cannot isolate that. Decode streams you do
not trust in a separate process.

- `UnsupportedStream` says what the GPU or the crate cannot decode; `InvalidStream` and `Nvdec`
  report damage. All three leave the decoder usable.
- `is_device_lost` tells a removed or reset GPU, after which the decoder must be rebuilt, from a
  bad packet.
- `send_packet` returns the first error of a packet. `Decoder::failed_pictures` counts the pictures
  that were found and not decoded; those the driver's parser skips are not among them.
- **Much damage gives no error**, in H.264 and HEVC above all: the driver decodes what it can, and
  the frame is wrong. `FrameInfo::status` is what the hardware says about each picture (never
  anything for VP9). `Ok` does not mean the pixels are right: a picture predicted from a wrong or
  missing one is `Ok` too.

## Known limits

- H.264 with flexible macroblock ordering, SP or SI slices or data partitioning, 4:2:2 in any codec,
  and 4:4:4 in any but HEVC: `UnsupportedStream`. The hardware we have does not decode them. Newer
  GPUs decode some, which `Driver::capabilities` tells, but there is no output format for them here
  yet.
- H.264 of 10 bits in 4:2:0 is decoded to P010 if `Driver::capabilities` says that the GPU can.
  Ours cannot and answers `UnsupportedStream`, so this was never tested.
- HEVC streams coded field by field are untested. So are H.264 SVC and MVC and HEVC with several
  layers, of which only the base layer is expected to come out.
- HEVC at more than 12 bits: `UnsupportedStream`. So are three tools of the same family of
  profiles: extended precision above 9 bits, CABAC bypass alignment, and tiles and wavefronts in
  one picture.
- MPEG-1, MPEG-2 and MPEG-4 leave the inverse transform some freedom, so two correct decoders differ
  a little. See "How it was checked".
- **MPEG-4 with B-frames can differ visibly from FFmpeg's software decoder, without an error, where
  the picture stands still across its whole width**, as in the black bars above and below a film. In
  40 clips it happened exactly when a P picture skipped a whole row of macroblocks, from the left
  edge to the right one, and the stream had B-frames; shorter runs and streams without B-frames were
  right. They are the frames that FFmpeg's `mpeg4_cuvid` gives. There is no `FrameInfo::status` for
  MPEG-4. Decode such streams in software if this matters.
- Monochrome AV1 decodes. Monochrome H.264 and HEVC are refused by the RTX 4060:
  `Driver::capabilities` tells.
- The hardware has a smallest and a largest size, which `Driver::capabilities` tells. On an
  RTX 4060:

  | | Smallest | Largest |
  |---|---|---|
  | HEVC | 144x144 | 8192x8192 |
  | VP9, AV1 | 128x128 | 8192x8192 |
  | H.264, VP8 | 48x16 | 4096x4096 |
  | MPEG-1, MPEG-2 | 48x16 | 4080x4080 |
  | MPEG-4, VC-1 | 48x16 | 2048x2048, 8192 macroblocks |
- A VP9 stream that grows without a key frame needs `Config::max_size`. VP9 spatial layers that
  take their size from a reference of another size are refused.
- HEVC pictures that the stream asks to discard at a new sequence (`no_output_of_prior_pics_flag`)
  are still output.

## How it was checked

Decoding is exact by specification, so the output is compared with FFmpeg 9.1's software decoders
in frame count, order, size and every byte (Windows 11, driver 616.64, RTX 4060 Laptop). Nothing
here was run on Linux yet.

| Streams | Identical | Errors | Other |
|---|---|---|---|
| 135 JVT H.264 conformance streams, 8-bit 4:2:0, interlaced ones included | 130 | 5 | |
| 147 HEVC conformance streams | 138 | 7 | 2 |
| 52 libvpx and libaom test vectors, VP9 and AV1 | 42 | 10 | |
| 49 streams made with FFmpeg: odd sizes, 8 and 10 bits, B-frames, cropping, size changes | 39 | 9 | 1 |
| 5 VP9 streams that show pictures again after a change of size | 5 | | |
| 23 VP8 streams, the 17 test vectors among them | 23 | | |
| 6 VC-1 Advanced profile streams, two of them interlaced | 6 | | |
| 11 HEVC 4:4:4 streams made with FFmpeg, 8, 10 and 12 bits | 11 | | |

The 49 streams of the HEVC range extensions are compared with the picture hashes they carry, or the
suite's MD5: 23 are right and 26 are refused (4:2:2, 4:0:0 and what "Known limits" lists).

MPEG-1, MPEG-2 and MPEG-4 allow a decoder small differences, so there "right" is 45 dB or more
against FFmpeg's software decoder (40 dB for MPEG-4). These were small clips only. Of 19 MPEG-1 and
MPEG-2 streams 15 are right, two of them ones that change size (FFmpeg drops a picture at each
change, so they were compared in parts), 3 are 4:2:2 and refused, and one ends in a picture
that is damaged in the file. Of 23 MPEG-4 streams 14 are
right, 3 are refused, and the 6 with B-frames over a still background differ as "Known limits" says.

139 of the 147 HEVC streams also have the MD5 the conformance suite gives. "Identical" alone means
equal to FFmpeg: a picture both leave out is not noticed.

**Errors** means that packets were refused with `UnsupportedStream` or `InvalidStream`. In most of
these streams no frame comes out. In four H.264 streams some do:

- In the two SP slice streams (`SP1_BT_A`, `sp2_bt_b`) 39 of 400 pictures are refused, and 351 of
  the 361 others are wrong, because they are predicted from the refused ones.
- `FM1_FT_E` gives its first 119 pictures, which are right, and refuses the other 181.
- `FM1_BT_B` has 350 refused pictures of 400, in 274 packets: a packet that completes two reports
  one error (`Decoder::failed_pictures` has them all). FFmpeg does not decode this stream, so the
  50 frames that came out were compared with nothing.

Three VP9 streams that change size stop where the new size is one the decoder cannot take, and
the frames before that are right.

The other three: `VPSSPSPPS_A`, of which FFmpeg's software decoder gives two of six pictures (ours
has the MD5 of the suite); `NoOutPrior_A`, see above; and a stream that changes its bit depth,
which FFmpeg's command line converts to one format (each part is identical by itself).

## Platforms

| Target | |
|---|---|
| Windows x86-64 | `nvcuvid.dll` and `nvcuda.dll`, loaded from `System32` only |
| Linux x86-64, WSL 2 | `libnvcuvid.so.1` and `libcuda.so.1`; not yet tested with a GPU |
| everything else, WebAssembly included | builds; `Decoder::new` returns `Error::Unsupported` |

`CudaContext`, `GpuFrame`, `Decoder::with_device`, `Decoder::receive_gpu_frame_with`,
`Decoder::cuda` and `Driver::capabilities` exist on the first two only. Code for other targets too
needs a `cfg` around them, as in the example above.

## How the ABI is kept correct

The structs in `src/abi/` are written by hand from the MIT-licensed headers of Video Codec SDK
12.1. A C program compiled against those headers prints the size, alignment and offset of
everything; its output is included as `const` assertions, one file for Linux and one for Windows
(`unsigned long` differs), so a field with the wrong name, place or size does not compile. Types
and function signatures were compared with the headers by hand. See `tools/nvdec/` in the
repository, and `NOTICE.md`.

## `unsafe`

The crate denies `unsafe_code` outside four private modules: the loader, the CUDA context, the
hardware decoder, and the decoder with its callbacks. Every block has a `// SAFETY:` comment. The
callbacks catch panics before they can reach the driver, and report `Error::CallbackPanic`.

## Tests

```sh
cargo test -p rusty_nvdec --features fault-injection
# With an NVIDIA GPU:
cargo test --release -p rusty_nvdec --features fault-injection --test hardware -- --ignored --test-threads 1
# Any stream (.264, .265, .ivf, .m1v, .m2v, .m4v, .vc1) against FFmpeg's software decoder, or its cuvid one:
cargo run --release -p rusty_nvdec --example nvdec_gate -- clip.265
cargo run --release -p rusty_nvdec --example nvdec_gate -- clip.265 --decoder hevc_cuvid
cargo run --release -p rusty_nvdec --example nvdec_leak -- clip.265 1000
# Its control, which must report a leak: one frame's memory is lost each time.
cargo run --release -p rusty_nvdec --features fault-injection --example nvdec_leak -- clip.265 300 leak-one
# Many streams at once: speed, delays, processor time, GPU memory.
cargo run --release -p rusty_nvdec --example nvdec_many -- --clips clip.264 n=1 n=2 n=4 n=8
```

## Licence

Apache-2.0. NVIDIA's headers are MIT-licensed; their notice is in `NOTICE.md`.
