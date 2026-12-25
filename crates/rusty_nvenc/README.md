# rusty_nvenc

A pure-Rust front end to NVIDIA's NVENC hardware video encoder: no C headers, no `bindgen`,
no `-sys` crate, no C toolchain in the build.

## What it is

- **H.264, HEVC and AV1 encoding on Linux x86-64 and Windows x86-64**, at constant QP or
  under rate control (CBR, VBR, constant quality, with a VBV buffer size and QP limits,
  changeable on the fly), with lookahead and two passes on every preset if asked for. NV12
  frames in (or, for HEVC Main 10 and 10-bit AV1, 10-bit P010 frames); an Annex B stream out
  for H.264 and HEVC, low-overhead OBUs (one temporal unit per packet) for AV1. Each is
  byte-identical to FFmpeg's `h264_nvenc`, `hevc_nvenc` and `av1_nvenc` at matched settings.
- **Low-latency streaming**: ultra-low-latency tuning, presets P1 to P7, an infinite GOP with
  an IDR on exactly the frame asked for, zero reorder delay, one packet back per `encode`
  call, bitrate changes without a new session (`Encoder::reconfigure`), and recovery from a lost
  frame without a keyframe.
- **Frames from where they are**: CPU memory (NV12, P010, planar 4:2:0, BGRA), Direct3D 11 textures
  and CUDA device memory.
- **It needs an NVIDIA GPU and NVIDIA's driver**, new enough for NVENC API 12.1: driver
  **530.41.03 or newer on Linux, 531.61 or newer on Windows**. Without them every entry point
  returns a typed error; nothing falls back to software. The temporal filter, lookahead levels and
  the ultra-high-quality tuning need a newer driver, and only a configuration that asks for them does.
- **The driver is NVIDIA's and is not replaced.** NVENC is silicon, reached through NVIDIA's
  closed driver library. This crate replaces the C layer above the driver, not the driver.
- **AV1 needs an RTX 40 series GPU or later.** On an older GPU the encoder refuses an AV1
  configuration with `Error::UnsupportedConfig`.
- **The API is unstable.** Expect breaking changes in 0.x.
- Not here yet: Direct3D 12 and Vulkan input, 4:4:4 input, lossless, AV1 hierarchical GOPs and
  film grain. Input from CUDA memory is compiled for Linux but has been run on Windows only.

## What "pure Rust" means for a hardware encoder

| | The usual way | Here |
|---|---|---|
| Interface definitions | `nvEncodeAPI.h`, `bindgen`, a `-sys` crate | `#[repr(C)]` types written in Rust (`src/abi/`) |
| Loading the driver | C loader, link-time dependency | `libnvidia-encode.so.1` or `nvEncodeAPI64.dll` opened at run time |
| GPU memory for frames | CUDA toolkit headers and libraries | `libcuda.so.1` or `nvcuda.dll` opened at run time |
| Build requirements | C compiler, libclang | none: no build script, no dependencies |

A machine without an NVIDIA GPU builds and runs it; loading reports a typed error.

## Encoding

```rust,no_run
use rusty_nvenc::{Config, Encoder, Frame, RateControl};

fn encode(frames: &[Vec<u8>], width: u32, height: u32) -> Result<Vec<u8>, rusty_nvenc::Error> {
    let mut config = Config::h264(width, height); // preset P4, high-quality tuning
    config.rate_control = RateControl::const_qp(23);
    config.gop_length = Some(60);
    config.b_frames = Some(0);
    let mut encoder = Encoder::new(&config)?;

    let mut stream = Vec::new();
    for (i, nv12) in frames.iter().enumerate() {
        let frame = Frame::from_nv12(nv12, width, height, i as u64)?;
        if let Some(packet) = encoder.encode(&frame)? {
            stream.extend_from_slice(&packet.data); // Annex B; packet.keyframe marks IDRs
        }
    }
    encoder.finish()?;
    while let Some(packet) = encoder.receive_packet()? {
        stream.extend_from_slice(&packet.data);
    }
    Ok(stream)
}
```

HEVC is `Config::hevc(width, height)` with the same fields, plus `config.hevc`
(`HevcOptions`). For 10-bit input, set `config.pixel_format = PixelFormat::P010` and send
`P010Frame`s (`Frame<u16>`: 16-bit samples, NV12 layout, the ten bits in the high bits,
FFmpeg's `p010le`); the stream is Main 10:

```rust,no_run
use rusty_nvenc::{Config, Encoder, Frame, PixelFormat};

fn encode_10bit(p010: &[u16], width: u32, height: u32) -> Result<(), rusty_nvenc::Error> {
    let mut config = Config::hevc(width, height);
    config.pixel_format = PixelFormat::P010;
    let mut encoder = Encoder::new(&config)?;
    let frame = Frame::from_p010(p010, width, height, 0)?;
    let _ = encoder.encode(&frame)?;
    encoder.finish()?;
    while let Some(_packet) = encoder.receive_packet()? {}
    Ok(())
}
```

AV1 is `Config::av1(width, height)`, plus `config.av1` (`Av1Options`: timing information,
a 10-bit stream from 8-bit input, the colour description). Its QP is AV1's
quantizer index, 0 to 255; `Config::av1` starts at 100, about the PSNR of H.264 at QP 23. P010
frames give a 10-bit Main stream. Each packet is one temporal unit of low-overhead OBUs (a
temporal delimiter first, the sequence header in front of every key frame), what an `.obu`
file, MP4 and Matroska carry; `parameter_sets()` returns the sequence header OBU:

```rust,no_run
use rusty_nvenc::{Config, Encoder, Frame, RateControl};

fn encode_av1(frames: &[Vec<u8>], width: u32, height: u32) -> Result<Vec<u8>, rusty_nvenc::Error> {
    let mut config = Config::av1(width, height);
    config.rate_control = RateControl::const_qp(120); // quantizer index, 0 to 255
    config.b_frames = Some(2);
    let mut encoder = Encoder::new(&config)?; // UnsupportedConfig before RTX 40
    let mut obu = Vec::new();
    for (i, nv12) in frames.iter().enumerate() {
        let frame = Frame::from_nv12(nv12, width, height, i as u64)?;
        if let Some(packet) = encoder.encode(&frame)? {
            obu.extend_from_slice(&packet.data); // one temporal unit
        }
    }
    encoder.finish()?;
    while let Some(packet) = encoder.receive_packet()? {
        obu.extend_from_slice(&packet.data);
    }
    Ok(obu)
}
```

- `Encoder::new(&Config)` loads the driver, creates a CUDA context and opens a session.
  `Encoder::with_session(session, &config)` starts one on a session the caller opened, so
  several encoders can share one driver and one context.
- `send_frame`, `receive_packet` and `finish` are the three calls underneath; `encode` is
  `send_frame` then `receive_packet`.
- Packets come out a little behind the frames. The encoder keeps `Config::output_delay`
  pictures back (by default 4 when B-frames or lookahead may be on, 2 when they are off, 0 for the low-latency tunings) so that the GPU encodes one
  frame while the next is uploaded; B-frames and lookahead hold more. So the first calls to
  `encode` return `None`, and `finish` then `receive_packet` hands out the rest. The delay
  changes when a packet arrives and no byte of the stream. Set it to `Some(0)` to get each
  packet as early as possible, at the price of throughput (see Speed below).
- A caller that sends frames at a fixed rate can have both. `receive_packet_now`, called just before the
  next frame is due, hands out what the driver has announced and keeps nothing back: packets then came
  out before the next frame was sent instead of 2 frames later (no B-frames), and 1 frame later instead of
  5 (2 B-frames). On Windows, `Config::completion_events` lets the driver say when a picture is done, and
  `receive_packet_within(limit)` waits for that no longer than `limit`. See
  [Packet delay](#packet-delay-at-a-fixed-frame-rate-windows).
- A `Frame` borrows its two planes with their strides (in samples). It is uploaded during
  the call; nothing is kept. For low latency, `Encoder::alloc_pinned_frame()` gives a
  frame-sized `PinnedBuffer` of page-locked host memory: frames written into it go to the
  GPU by DMA, and with an output delay of 0 the copy overlaps the submit, so each packet
  comes back sooner (see Speed). It is not a throughput feature: with frames kept in flight
  an ordinary `Vec` is as fast or faster, because a copy from ordinary memory returns once
  the driver has staged it. Allocate a few and reuse them. A frame whose sample type is not the encoder's pixel format is
  refused with `Error::InvalidFrame`.
- Planar 4:2:0 (`yuv420p`) and BGRA pictures in CPU memory go in as they are: set
  `config.pixel_format` to `PixelFormat::Yuv420p` or `Bgra8` and send a `HostFrame` with
  `encode_host_frame`. Planar frames give the same bytes as NV12. They need an encoder on CUDA, not on a
  Direct3D 11 device.
- `Config::cuda_wait` says how threads wait for the GPU inside CUDA. `CudaWait::Blocking` gives the
  processor to others meanwhile. The saving is small: 3% fewer processor cycles per frame flat out and 7 to
  11% fewer beside two other encoders, at the same delay (HEVC 1080p, RTX 4060 Laptop, driver 616.64). Measure it on
  your machine with `examples/nvenc_delay.rs`.
- A `Packet` owns its bytes and carries the frame's own timestamp, duration and index, the
  picture type and a keyframe flag. Packets come out in decode order, which differs from
  input order only with B-frames, and then only for H.264 and HEVC: AV1 codes the future
  frame hidden inside an earlier temporal unit and shows it later, so its packets stay in
  input order.
- `receive_packet_with(|p| ...)` lends the packet instead of copying it: a `PacketRef` has
  the same fields, with `data` borrowed from the driver's output buffer, so a caller that
  writes straight to a file or a muxer skips the copy and the allocation. The buffer stays
  locked, and its input surface in use, until the closure returns. `recycle_packet(packet)`
  hands an owned packet's buffer back for the next one to reuse.
- `Packet::dts` is the decode timestamp a container needs: equal to `pts` without B-frames
  and always for AV1 (as FFmpeg's `av1_nvenc`); with B-frames in H.264 and HEVC, the frames' timestamps in input order shifted back by the B-frame count (so
  negative at the start of a stream that begins at 0), rising and never after `pts`.
- When every input surface is in use, `send_frame` returns `Error::QueueFull` and takes
  nothing: collect packets and send the frame again.
- Dropping an encoder at any point is safe, including with frames still inside the driver.

## Frames already on the GPU

Frames that are already on the GPU stay there: no pixel passes through the CPU.
`examples/nvenc_gpu_input.rs` compares every way in. Its result for HEVC at 1920x1080 on 2026-12-24 (RTX 4060
Laptop, driver 616.64, Windows 11, release build, 7,260 frames per arm, the arms alternating, the same stream from
each), in milliseconds from call to packet:

| Frames from | p50 / p99 |
|---|---|
| CPU memory | 1.38 / 1.72 |
| the same again (noise) | 1.38 / 1.77 |
| CUDA memory, copied on the GPU | 1.05 / 1.34 |
| CUDA memory, in place | **1.03 / 1.29** |
| Direct3D 11 textures | **0.95 / 1.07** |
| slices of a texture array | **0.95 / 1.08** |
| slices the caller first copies into a texture | 1.03 / 1.24 |

### CUDA device memory

`Encoder::with_cuda` encodes on a CUDA context of yours (`CudaContext::from_raw`). NV12 and P010 pictures in
its memory are described by a `CudaPicture`, and there are two ways to send one:

- `send_cuda` copies it on the GPU. When the call returns the picture is yours again.
- `send_cuda_in_place` makes no copy. The encoder reads your memory, and drops the lease you hand it when
  the frame's packet is out. With B-frames it can hold a picture longer, by as many packets as there are
  B-frames at most.

`CudaFrame::after_stream` makes either wait for the work on your own CUDA stream, without blocking the CPU.
Tested on Windows; on Linux the same code is compiled but not yet run.

### Direct3D 11 textures (Windows)

A captured desktop or a game's picture is a Direct3D 11 texture. The encoder can read it where
it is: no copy through CPU memory, and no CUDA. The stream is the same, byte for byte, as from
the same picture uploaded.

```rust,ignore
use rusty_nvenc::{Config, D3d11Device, D3d11Texture, Encoder, PixelFormat, TextureFrame};

// SAFETY: both pointers are live, from the `windows` crate's `as_raw()`.
let device = unsafe { D3d11Device::from_raw(id3d11_device) }?;
let texture = unsafe { D3d11Texture::from_raw(id3d11_texture2d) }?;

let mut config = Config::hevc(texture.width(), texture.height());
config.pixel_format = texture.format(); // Nv12, P010 or Bgra8
config.output_delay = Some(0); // a packet from every call
let mut encoder = Encoder::with_d3d11(&config, &device)?;
let packet = encoder.encode_texture(&TextureFrame::new(&texture, 0))?;
```

- **Formats:** NV12, P010 and BGRA (`B8G8R8A8_UNORM`). The GPU converts BGRA to 4:2:0 as it
  encodes, with the matrix and to the range `Config::color` names: set
  `ColorDescription::BGRA_DESKTOP`. Without a label the picture size decides (BT.601 at 640x360,
  BT.709 at 1024x576 and above; measured, driver 616.64) and the stream does not say which. A
  picture smaller than its texture is named with `D3d11Texture::cropped`; slices of a texture array
  are inputs too. No mip levels, no multisampling.
- **The device must be on the NVIDIA GPU.** A laptop with two GPUs captures each screen on the GPU
  it is wired to. `with_d3d11` answers `Error::NotNvidia` for the other one: encode that screen from
  CPU memory with `Encoder::new`.
- **Reuse textures.** The first frame in a texture registers it with the driver, and the encoder
  remembers the last 16; the slices of one array count as one. For a longer rotation raise the limit with
  `set_registration_limit`; `input_stats` tells how often it registers. That is worth little: a registration
  for every frame cost about 0.5% per frame here. `release_textures` lets go of them.
- **Leave a texture alone until its packet is out.** Changing it earlier is not unsafe, but the
  change may show. If your capture API only lends its texture, copy it on the GPU into one from
  `D3d11Device::create_texture` with `D3d11Texture::copy_from`. Call `D3d11Device::flush` after it
  if there is time before the encode; otherwise the copy may only start then.
- Wrapping a device turns on the multithread protection of its immediate context, which the
  encoder shares with you. A device created single-threaded is refused.

### Laptops with two GPUs: use the Direct3D 11 encoder to capture screens

`Encoder::new` creates a CUDA context, and on Windows that moves the whole process to the NVIDIA GPU
for the rest of its life. On a laptop whose built-in screen is wired to the Intel GPU, that screen
then disappears from the process: measured on an RTX 4060 laptop, the Intel GPU listed no outputs
at all after a CUDA context was created, so Desktop Duplication had nothing to capture, even with
a device made on the Intel adapter. Loading the encode driver alone did not do it, and neither did
`Encoder::with_d3d11`, which uses no CUDA.

So a program that captures the screen should use `Encoder::with_d3d11`. It takes frames in CPU
memory as well as textures (`send_frame` and `encode` write them into textures of its own), and
gives the same bytes as `Encoder::new`:

```rust,ignore
let device = D3d11Device::create()?; // the NVIDIA adapter, by vendor; never the default one
let mut encoder = Encoder::with_d3d11(&config, &device)?;
let packet = encoder.encode(&Frame::from_nv12(&nv12, width, height, pts)?)?;
```

## Low latency and rate control

A game-streaming host's configuration: HEVC at a target bitrate under CBR, a VBV buffer of
one frame's worth of bits, preset P1, ultra-low-latency tuning, an infinite GOP, no
B-frames, and keyframes only when the client asks for one:

```rust,no_run
use rusty_nvenc::{Bitrate, Config, Encoder, Frame, Preset, RateControl, Tuning};

fn stream(frames: &[Vec<u8>], asks: &[bool]) -> Result<(), rusty_nvenc::Error> {
    let mut config = Config::hevc(1920, 1080);
    config.frame_rate = (60, 1);
    config.preset = Preset::P1;
    config.tuning = Tuning::UltraLowLatency; // output delay 0: a packet per call
    let mut bitrate = Bitrate::new(20_000_000);
    bitrate.vbv_buffer_size = bitrate.one_frame_vbv(config.frame_rate);
    config.rate_control = RateControl::Cbr(bitrate);
    config.gop_length = Some(Config::INFINITE_GOP);
    config.b_frames = Some(0);
    config.zero_reorder_delay = Some(true);
    let mut encoder = Encoder::new(&config)?;
    for (i, nv12) in frames.iter().enumerate() {
        let mut frame = Frame::from_nv12(nv12, 1920, 1080, i as u64)?;
        frame.force_keyframe = asks[i]; // an IDR, with VPS/SPS/PPS, on this frame
        if let Some(packet) = encoder.encode(&frame)? {
            let _ = packet.data; // send it
        }
        if i == 600 {
            // Live adaptation: no new session, no keyframe.
            let mut lower = Bitrate::new(12_000_000);
            lower.vbv_buffer_size = lower.one_frame_vbv(config.frame_rate);
            encoder.reconfigure(RateControl::Cbr(lower))?;
        }
    }
    Ok(())
}
```

- `RateControl::Cbr(Bitrate)` and `RateControl::Vbr(Bitrate)`; `Bitrate` holds the average,
  the maximum, the VBV buffer size and its initial fullness, in bits. Fields left `None` keep
  the driver's preset values (FFmpeg instead puts twice the bitrate in the VBV buffer when
  `-bufsize` is not given).
- A one-frame VBV is the driver's target, not a hard ceiling: keyframes overshoot it by
  design (NVENC's `lowDelayKeyFrameScale`; 1.16 to 1.31 times measured), and P pictures can
  run a few per cent over once the rate controller has reached the target (up to 1.08 times
  measured at 640x360, 2 Mbit/s). FFmpeg's stream is the same bytes.
- `Bitrate::initial_qp` sets the QPs the rate controller starts from. FFmpeg's VBR always
  sets (21, 26, 34), which changes the stream under the low-latency tunings; set the same to
  match its bytes.
- `Frame::force_keyframe` makes that frame an IDR. `Config::INFINITE_GOP` with a low-latency
  tuning means there are no others (lookahead presets under high-quality tuning add
  keyframes at scene cuts).
- `Encoder::reconfigure` takes any `RateControl` and applies it from the next frame. Fields
  left `None` keep the values the encoder runs with; to lift a QP limit, set 0 or the codec's
  largest QP. Only a change between constant quality and a bitrate, in either direction,
  starts from the preset, as a new encoder does.

### Constant quality, QP limits, lookahead and two passes

```rust
use rusty_nvenc::{Config, Lookahead, MultiPass, RateControl, TargetQuality};

let mut quality = TargetQuality::new(26); // lower is better and larger
quality.max_bitrate = Some(20_000_000); // hard scenes stop here
quality.max_qp = Some((40, 40, 40)); // and never look worse than this
let mut config = Config::hevc(1920, 1080);
config.rate_control = RateControl::ConstantQuality(quality);
config.lookahead = Some(Lookahead::new(16));
config.multi_pass = Some(MultiPass::QuarterResolution);
assert!(config.validate().is_ok());
```

- All of them are off unless set, and with the same setting the stream is byte-identical to
  FFmpeg's `-cq`, `-qmin`, `-qmax`, `-rc-lookahead`, `-no-scenecut`, `-b_adapt` and
  `-multipass`. One difference: with `-cq` FFmpeg ignores `-bufsize`, and this crate keeps to
  `TargetQuality::vbv_buffer_size`.
- What lookahead and two passes save depends on the clip: see
  [Quality per bit](#quality-per-bit).
- Lookahead holds back `depth` more frames. With Direct3D 11 textures of your own, or CUDA memory
  read in place, have at least lookahead + output delay + 2 × B-frames + 1 of them, and reuse the one
  that has been free the longest. With too few the stream can stop for good.
- `Bitrate::min_qp` and `max_qp` do the same for CBR and VBR. AV1's QPs go to 255.
- AV1 at a target quality of 22 or lower: the driver writes level 7.3, which AV1 does not
  define, and libaom refuses the stream. Above 22 it picks a level by picture size, whose
  bitrate limit can stop the target: at 1080p, targets 23 and 24 gave the same bytes. In both
  cases set `config.av1.level`, for example `Some(13)` for level 5.1.

### Ultra high quality, the temporal filter and lookahead levels

```rust
use rusty_nvenc::{Config, Lookahead, LookaheadLevel, Tuning};

// The driver's own set for quality, HEVC and AV1:
let mut best = Config::hevc(1920, 1080);
best.tuning = Tuning::UltraHighQuality;
assert_eq!(best.required_api().to_string(), "12.2");

// Or one by one, for H.264 too:
let mut config = Config::h264(1920, 1080);
config.b_frames = Some(4); // the filter needs at least 4
config.temporal_filter = Some(true);
config.lookahead = Some(Lookahead::new(16));
config.lookahead_level = Some(LookaheadLevel::Level1);
assert_eq!(config.required_api().to_string(), "13.0");
```

- They are newer than NVENC API 12.1: HEVC needs 12.2 (driver 551.76 on Windows, 550.54.14 on Linux) for all
  of them, H.264 and AV1 need 13.0 (driver 570) for the filter, and AV1 for the tuning. The encoder opens
  its session at the version its configuration needs; an older driver ends in `Error::DriverTooOld`.
- What you set yourself wins over the tuning. Its filter goes off with fewer than 4 B-frames, zero reorder
  delay, intra refresh or intra-only.
- They are for recording and transcoding: the tuning holds back tens of frames, and the encode is about half as fast:
  210 frames a second in 1080p instead of 390 to 490, see [Against software encoders](#against-software-encoders).

### Quality per bit

How much bitrate each option saves at the same PSNR, against preset P4 with the high-quality tuning and
VBR at 3, 6, 12 and 24 Mbit/s (BD-rate; negative is fewer bits). Four 1080p camera clips of 120 frames,
RTX 4060 Laptop, driver 616.64, December 2026:

| | crowd | pedestrians | town | trees | mean |
|---|---|---|---|---|---|
| HEVC, ultra high quality | -9% | -10% | -47% | -34% | **-25%** |
| HEVC, temporal filter and 4 B-frames | -2% | -10% | -41% | -28% | **-20%** |
| AV1, ultra high quality | -11% | -9% | -36% | -31% | **-22%** |
| AV1, temporal filter and 4 B-frames | -1% | -1% | -33% | -20% | **-13%** |
| H.264, temporal filter and 4 B-frames | -3% | -11% | -35% | -30% | **-20%** |
| H.264, lookahead | -10% | -4% | -10% | -4% | **-7%** |
| HEVC, lookahead | -9% | -4% | -8% | -4% | **-6%** |
| AV1, lookahead | -9% | -3% | -2% | -1% | **-4%** |
| H.264, two full passes | -6% | +2% | -6% | -3% | **-4%** |
| HEVC, two full passes | -12% | -1% | -6% | -5% | **-6%** |
| AV1, two full passes | -6% | +1% | -3% | +5% | -1%, no gain |

Read the clips, not the mean: most of the filter's gain is on town and trees, which are noisy and move
slowly, and on the crowd it is small. By VMAF the first five rows save more, 26 to 39% on average without
the pedestrians, whose VMAF is near its limit at every rate. Lookahead and two passes save less by VMAF than the
table shows, and on AV1 neither saves anything on average.

The first five rows are this crate's streams. Those for lookahead and two passes were measured with FFmpeg's
encoder. Its lookahead was set to 32, which is more than this crate takes (31 together with the B-frames); that both
write the same bytes with lookahead was checked at depths 8, 16 and 28.

### Against software encoders

How this crate's best settings compare with FFmpeg's software encoders: bitrate at the same quality (BD-rate;
negative means this crate needs fewer bits) by VMAF for each clip, and the means by VMAF and PSNR.

| This crate | Against | crowd | town | trees | mean, VMAF | mean, PSNR |
|---|---|---|---|---|---|---|
| H.264, temporal filter and 4 B-frames | x264 medium | +15% | -16% | -24% | **-8%** | -18% |
| H.264, temporal filter and 4 B-frames | x264 slow | +17% | -13% | -20% | **-5%** | -20% |
| H.264, temporal filter and 4 B-frames | x264 veryslow | +23% | -8% | -16% | **0%** | -20% |
| HEVC, ultra high quality | x265 medium | +5% | -36% | -35% | **-22%** | -16% |
| HEVC, ultra high quality | x265 slow | +32% | -5% | -1% | **+9%** | -2% |
| HEVC, ultra high quality | x265 veryslow | +36% | -11% | -4% | **+7%** | -4% |
| AV1, ultra high quality | SVT-AV1 preset 8 | +10% | +47% | +49% | **+35%** | +16% |
| AV1, ultra high quality | SVT-AV1 preset 6 | +23% | +114% | +95% | **+78%** | +40% |
| AV1, ultra high quality | SVT-AV1 preset 4 | +35% | +149% | +113% | **+99%** | +56% |

And how fast they are, in frames a second for 1080p, on the crowd clip:

| | this crate, default | this crate, best setting | software, by preset |
|---|---|---|---|
| H.264 | 454 | 206 | x264 medium 62, slow 33, veryslow 10 |
| HEVC | 486 | 207 | x265 medium 21, slow 9, veryslow 1 |
| AV1 | 388 | 210 | SVT-AV1 preset 8 78, 6 40, 4 17 |

What to take from it:

- **H.264 and HEVC:** about the bitrate of x264 and x265 at their usual presets, at many times the speed. It depends
  on the clip: noisy, slow pictures (town, trees) need as many bits here or fewer, the busy crowd needs more.
- **AV1:** SVT-AV1 makes smaller files on every clip by VMAF, even at its fast preset 8. Take it when size matters
  most, and this crate for live video, capture and bulk work.
- **Between the codecs here,** AV1 is still the smallest: at ultra high quality it needs 7% fewer bits than HEVC, and 35%
  fewer than H.264 with the temporal filter (means by VMAF).
- **PSNR flatters this crate** against x264 and x265, which by default aim at how a picture looks and not at PSNR. Against
  x264 slow and x265 slow with `-tune psnr`, it needs 5% and 12% more bits by PSNR.
- **None of this is an advantage over FFmpeg's `*_nvenc` encoders.** They reach the same NVIDIA settings and write
  the same bytes.

How it was measured: the four clips of the table above, 120 frames each, with a keyframe every 150. This crate at preset
P4, VBR at 0.75, 1.5, 3, 6, 12 and 24 Mbit/s. The software at five CRF values: 18 to 34 for x264 and x265, 27 to 62
for SVT-AV1. Rates are those of the files. The VMAF mean leaves out the pedestrians, whose VMAF is near its limit at
most rates; the PSNR mean has all four clips. FFmpeg 9.1 with x264 core 165, x265 4.3 and SVT-AV1 4.3, all at 8
bits and otherwise at their defaults.

Speed: medians of 5 rounds in alternating order (2 rounds for the slowest preset of each software encoder), Core
i7-14650HX and RTX 4060 Laptop on mains power; this crate at CBR 12 Mbit/s with frames from CPU memory, the software at
one CRF each (26, 28 and 45). The same arm run twice differed by up to 12%, and the software by up to about 40% between
rounds, so read these as sizes and not as exact ratios. Four short clips are few: measure your own material before you
decide by a few percent.

### Lost frames without keyframes

A receiver that lost a frame can go on without the bitrate spike of a keyframe, in two ways:

- **Reference invalidation:** `Encoder::invalidate_from(frame_index)`, with the first frame that is gone. The next
  frame is then predicted from a picture before the loss. `Config::reference_frames` says how many the encoder
  keeps: with N it can go back N frames, with AV1 at most 4. If none is left, the next frame is a
  keyframe. The same loss may be reported again and again.
- **Intra refresh:** `Config::intra_refresh = Some(IntraRefresh::new(60, 30))` refreshes the picture a band at a time,
  here over 30 of every 60 frames, and needs no message from the receiver. H.264 and HEVC.

`examples/nvenc_lossy.rs` drops a frame on purpose and writes what the receiver would see.

### Colour and HDR10

`Config::color` writes the colour description into the stream (`ColorDescription`: primaries, transfer, matrix
and range), and `Config::hdr` HDR10's mastering display and content light with every keyframe (HEVC
and AV1). Without them the stream says nothing about its colours, as FFmpeg's for input that does not either.

### Sharing the GPU with a game (Windows)

`GpuProcessPriority::raise(GpuPriorityClass::High)` and `D3d11Device::set_gpu_thread_priority` ask Windows to schedule
the encoder's GPU work before that of others. Both are off unless you call them. **On our machine neither changed
the latency** (RTX 4060 Laptop, driver 616.64, a game-like load at 101 to 107 fps, 840 frames per arm, median
milliseconds per frame): 3.24 and 3.26 without them, 3.29 with the thread priority, 3.26 with the process class, 3.24
with both. Measure with `examples/nvenc_contention.rs` on yours before you use them.

## Capabilities

Linux and Windows x86-64 (`Session` and `CudaContext` do not exist on other targets):

```rust,ignore
use std::sync::Arc;
use rusty_nvenc::{CudaContext, Driver, Session};

fn main() -> Result<(), rusty_nvenc::Error> {
    let session = Session::open(Arc::new(Driver::load()?), Arc::new(CudaContext::create(0)?))?;
    for codec in session.codecs()? {
        let caps = session.capabilities(codec)?;
        println!("{codec}: up to {}x{}, {} B-frames, 10-bit: {}",
            caps.max_width(), caps.max_height(), caps.max_b_frames(), caps.supports_10bit());
    }
    Ok(())
}
```

`cargo run --release --example nvenc_probe -- --all` prints everything the driver reports.
On the development machine (RTX 4060 Laptop, driver 616.64, under WSL 2):

| | H.264 | HEVC | AV1 |
|---|---|---|---|
| Profiles | baseline, main, high, high 4:4:4, stereo | main, main10, rext | main |
| Presets | P1 to P7 | P1 to P7 | P1 to P7 |
| Frame size, as reported | 145x49 to 4096x4096 | 129x33 to 8192x8192 | 192x128 to 8192x8192 |
| Frame size, as the driver takes it | 146x50 to 4096x4096 | 130x34 to 8192x8192 | 130x66 to 8192x8192 |
| B-frames, at most | 7 | 5 | 31 (7 without a hierarchical GOP) |
| 10-bit | no | yes | yes |
| 4:4:4 | yes | yes | no |
| Lossless | yes | yes | no |
| Lookahead, temporal AQ | yes | yes | yes |
| Weighted prediction | yes | yes | no |
| Interlaced | no | no | no |

These are what the driver reports, not what this crate encodes, which is H.264 8-bit 4:2:0
and HEVC and AV1 8-bit and 10-bit 4:2:0. For H.264 and HEVC the reported minimum size is
exclusive: the driver refuses 145x49 (H.264) and 129x33 (HEVC) themselves and takes one pixel
more on each axis. For AV1 the reported minimum is too high: the driver refuses 129 wide and
65 high and encodes 130x66, with every preset, tuning, B-frame count and bit depth tried.
`CodecCapabilities::supports_size` and the encoder apply both. AV1's 31 B-frames need a
hierarchical GOP; with the flat GOP this crate configures the driver stops at 7, and so does
`CodecCapabilities::max_b_frames_flat_gop`.

## The same bytes as FFmpeg

At the same settings this crate and FFmpeg's `*_nvenc` encoders write identical streams, but both
sides need telling. What our tests use, with FFmpeg 9.1 and constant QP:

| | Set |
|---|---|
| FFmpeg, all codecs | `-rc constqp -qp N -i_qfactor 1 -i_qoffset 0 -b_qfactor 1 -b_qoffset 0 -b:v 0`, and the same `-preset`, `-tune`, `-profile:v`, `-g` and `-bf` as here |
| FFmpeg, H.264 on Windows | also `-s12m_tc 0`, or a time code is written |
| This crate, H.264 | `h264.picture_timing_sei`, `h264.bitstream_restriction` = `Some(true)`, `h264.slices` = `Some(1)` |
| This crate, HEVC | `hevc.picture_timing_sei` = `Some(true)`, `hevc.slices` = `Some(1)` |

Without the `-i_qfactor` and `-i_qoffset` pair FFmpeg gives keyframes a lower QP than `-qp` says, so
sizes and quality do not compare. For latency, add `-delay 0`: FFmpeg otherwise keeps several frames
in flight. Checked for H.264 Main and High, HEVC Main and Main 10, and AV1; not for H.264 Baseline.

## Evidence

All of it on one machine: RTX 4060 Laptop, driver 616.64 (NVENC API 13.1), WSL 2, with
FFmpeg 8.0.1 from Ubuntu as the independent decoder and as the other NVENC client. Clips:
two FFmpeg generators (`testsrc2`, `mandelbrot`, 60 frames, 1280x720), a screen recording
(120 frames, 1280x720) and two short camera clips (CIF, 20 frames; 720p, 8 frames).
Settings: QP 23, GOP 30, preset P4 and Main profile, then one variation at a time.

| Check | Result |
|---|---|
| Our own decoder (`rusty_h264`) decodes every picture | 19 of 19 streams |
| FFmpeg decodes each stream to the same frames, byte for byte | 19 of 19 |
| PSNR against the source, per plane, above the floor (35 dB at QP 23) | 19 of 19; 39.5 to 53.5 dB luma |
| One packet per frame, each frame once, keyframe flags match the slice types | 19 of 19 |
| The same encode twice gives the same bytes | 19 of 19 |
| **Byte-identical to `ffmpeg -c:v h264_nvenc` at matched settings** | **18 of 18** where FFmpeg has the setting |
| Open, configure and close 1,000 times: process memory, GPU memory, file descriptors | flat in three modes (below) |
| Drop the encoder at random points mid-stream | 400 random rounds and 500 runs of the worst case, no crash |
| Wrong pitch or plane layout sent on purpose | typed error, or 5 to 10 dB and the PSNR check fails |

The variations: High and Baseline profiles, CAVLC, 2, 3 and 4 B-frames, QP 10 and 35,
intra-only, presets P1 and P7, a stride wider than the frame, packets collected late. One
more stream (High profile with the 8x8 transform off) passes every check but has no FFmpeg
equivalent to compare bytes with.

Matching FFmpeg's bytes takes settings that `ffmpeg -h` does not show: its `-qp` is the
P-frame QP only (I and B follow `i_qfactor` and `b_qfactor`), its default profile is Main,
and it always asks for the picture timing SEI, one slice per picture and the VUI bitstream
restriction, which changes the pictures and not only the header. `tools/nvenc/gate.sh` in
the repository sets all of that on both sides.

HEVC, on the same machine, FFmpeg's `hevc_nvenc` as the reference and our own `rusty_h265`
as the decoder (46 streams: presets P1, P4, P6 and P7 with 0 to 3 B-frames, Main and Main 10,
four clips from 322x242 to 1920x1080, QP 18 to 35, GOP 1 to 250, output delays 0, 2 and 5 and
late collection, 4 and 5 B-frames, a padded stride, access unit delimiters):

| Check | Result |
|---|---|
| `rusty_h265` decodes every picture, at 10 bits for every Main 10 stream | 46 of 46 |
| FFmpeg decodes each stream to the same frames, byte for byte | 46 of 46 |
| PSNR against the source at the stream's bit depth, above the floor | 46 of 46 |
| Frame accounting, keyframes on IDR pictures with VPS/SPS/PPS, decode timestamps | 46 of 46 |
| **Byte-identical to `ffmpeg -c:v hevc_nvenc` at matched settings** | **46 of 46** |

For HEVC FFmpeg's hidden settings are fewer: the same `-qp` and `-b:v 0` caveats, the
picture timing SEI (which changes only the SPS), and no VUI bitstream restriction. A
mismatched bit depth sent on purpose ends in a typed error from the driver.

AV1, on the same machine, FFmpeg's `av1_nvenc` as the reference, our own `rusty_av1d` as
the decoder and FFmpeg's libaom decoder (independent of `rusty_av1d`'s dav1d lineage) as the
second one. 53 streams: presets P1, P4, P6 and P7 with 0 to 3 B-frames, 8-bit and 10-bit,
four clips from 322x242 to 1920x1080, QP (quantizer index) 60 to 255, GOP 1 to 250, output
delays 0, 2 and 5 and late collection; then 5 and 7 B-frames (the flat-GOP limit), a padded
stride, the smallest size the driver takes (130x66), timing information, GOP 250, 1080p at
P1 and P4, and a 10-bit stream from 8-bit input:

| Check | Result |
|---|---|
| `rusty_av1d` decodes every picture, at 10 bits for every 10-bit stream | 53 of 53 |
| FFmpeg (libaom) decodes each stream to the same frames, byte for byte | 53 of 53 |
| PSNR against the source at the stream's bit depth, above the floor | 53 of 53 |
| Frame accounting, one shown frame per packet, key frames with the sequence header, decode timestamps | 53 of 53 |
| **Byte-identical to `ffmpeg -c:v av1_nvenc -f obu` at matched settings** | **53 of 53** |

AV1 needs no hidden setting beyond the `-qp` and `-b:v 0` caveats: the driver's preset already
carries what FFmpeg writes (colour description unspecified, level and tiles automatic), and
the one field FFmpeg changes that matters, repeating the sequence header on every key frame,
is what this crate sets too. Without it only the sequence headers differ, never a picture.
Tiles are not offered yet: with more than one tile FFmpeg's `-tile-columns`/`-tile-rows` and
the same fields set here give different tile data (same headers), for a reason not found yet.

### Windows (native)

The same RTX 4060 Laptop and driver 616.64, on Windows 11 with no WSL, against the gyan.dev
FFmpeg 9.1 build (its `h264_nvenc`, `hevc_nvenc` and `av1_nvenc` are the reference, and its
decoders are the second decoder). In every cell our decoder decoded every picture, FFmpeg's
decode was byte-identical to ours, the PSNR floor held, and frame accounting, keyframes and
timestamps passed.

| Matrix | Byte-identical to FFmpeg |
|---|---|
| HEVC, constant QP: P1, P4, P6 and P7 with 0 to 3 B-frames, Main and Main 10, 322x242 to 1080p, QP 18 to 35, GOP 1 to 250, delays 0/2/5/late, 4 and 5 B-frames, padded stride, AUD, 130x34 and 132x36 | **46 of 46** |
| HEVC, rate control: CBR (ULL and LL, P1/P3/P4/P7, one-frame VBV, infinite GOP, zero reorder delay, forced IDRs), VBR (LL, HQ), CBR with 3 B-frames, CBR at 132x36; NV12 and P010 | **24 of 24** |
| H.264: P1, P4, P6 and P7 with 0, 2 and 3 B-frames, Main and High, CBR/ULL with forced IDRs, VBR/HQ | **14 of 14** |
| AV1: P1, P4 and P7 with 0 and 2 B-frames, 8-bit and 10-bit, CBR/ULL with forced IDRs | **14 of 14** |

Every forced IDR landed on the frame asked for, with no keyframes that were not asked for,
and the stream cut at each one decoded on its own. The recipes are those above. VBR also
needs FFmpeg's starting QPs (`Bitrate::initial_qp = Some((21, 26, 34))`). H.264 needs
`-s12m_tc 0` on FFmpeg's side: the Windows builds turn on a time code by default, through a
field newer than API 12.1. The hardware tests of that release (45), the driver tests and the leak check pass
natively as well.

The leak check (`nvenc_leak`, 1,000 iterations each at 1280x720):

| Each iteration | Resident memory | GPU memory in use | File descriptors |
|---|---|---|---|
| opens a session on a shared driver and context, starts an encoder, drops it | 111,712 → 111,712 KiB | unchanged | 22 → 22 |
| the same, and encodes 3 frames | 115,936 → 116,320 KiB, all of it in the first half | unchanged | 22 → 22 |
| also loads the driver and creates the CUDA context each time | 124,996 → 124,292 KiB, no trend | unchanged | 22 → 22 |

As a control, forgetting each encoder instead of dropping it moves every one of those
numbers: about 2.2 MB of process memory and 37.6 MiB of GPU memory per encoder.

On Windows (2,000 iterations, working set, handle count, private commit): GPU memory
unchanged in every mode, handles 379 → 374, commit flat after the first few hundred
iterations, and working set +280 KiB over the second half in both the encode and the
reload-everything modes. The control (forgetting each encoder) adds about 53 MB of working
set, 90 MiB of GPU memory and 8 handles per encoder.

What this evidence does not cover: other GPUs and drivers, native Linux (only WSL 2 and
native Windows were run), and anything in the "not here yet" list. Run `cargo test --release --features fault-injection -- --ignored --test-threads 1`
on your own machine before relying on it.

## Speed

Measured on the same machine (WSL 2, so every driver call crosses into the Windows host;
native Linux has not been measured). Whole process, pinned to one core, the arms in rotating
order for 10 rounds, with an FFmpeg-against-FFmpeg pair in every round as the noise floor.
Output discarded; the bytes were identical to FFmpeg's in every cell first. All cells
1920x1080, constant QP (quantizer index 100 for AV1):

| Cell | Frames per second, this crate / FFmpeg | Wall, this crate / FFmpeg | CPU, this crate / FFmpeg | FFmpeg / FFmpeg (noise) |
|---|---|---|---|---|
| H.264, P1, Main, no B-frames | 479 / 365 | **0.79** (faster in 10 of 10) | 0.66 (10 of 10) | 0.96 |
| H.264, P4, High, 2 B-frames | 422 / 320 | **0.77** (10 of 10) | 0.62 (10 of 10) | 1.04 |
| HEVC, P1, Main, no B-frames | 553 / 404 | **0.74** (10 of 10) | 0.61 (10 of 10) | 1.04 |
| HEVC, P4, Main 10, 2 B-frames | 372 / 274 | **0.71** (10 of 10) | 0.55 (10 of 10) | 1.00 |
| AV1, P1, 8-bit, no B-frames | 521 / 405 | **0.77** (10 of 10) | 0.61 (10 of 10) | 1.00 |
| AV1, P4, 10-bit, 2 B-frames | 267 / 198 | **0.77** (10 of 10) | 0.62 (10 of 10) | 0.98 |

Frames per second are for the whole process, start-up and reading the clip included. In
the same run 0.3.0 measured within noise of this release (wall 0.94 to 1.01 of 0.3.0's):
0.4.0 makes one allocation per packet instead of three (none with `recycle_packet` or
`receive_packet_with`) and 10 driver calls per frame instead of 21, but at these packet sizes
the GPU sets the pace. Measured earlier, on 0.1.0: P7 with 2 B-frames 0.96 of FFmpeg's wall
(8 of 8), and 640x360 no different from FFmpeg.

Single pairs swung by 20% and more on this machine, so read the win counts with the
medians. With `output_delay = Some(0)` (how 0.1.0 always ran) the 1080p cells are 1.08 to 1.40
times FFmpeg's wall time: the thread then waits for each picture before it uploads the next
frame, and the GPU waits in turn. Per frame at 1080p P1 the encoder's own time is the upload
(about 0.4 ms), the submit (0.4 ms) and reading the output (0.4 ms), all of it inside driver
calls.

### Speed on Windows (native)

New numbers, not a comparison with the WSL table above: WSL paid a host crossing on every
driver call. RTX 4060 Laptop, driver 616.64, Windows 11, FFmpeg 9.1 (gyan.dev), measured on a
quiet GPU on 2026-12-06. Whole process pinned to one logical CPU (affinity mask 0x4); each round
runs this crate, FFmpeg twice (the FFmpeg/FFmpeg pair is the null arm) and 0.5.0, in rotating
order. FFmpeg reads the raw 30-frame `testsrc2` clip with `-stream_loop` and `-f null`. Ours is
`nvenc_bench` under rusty_alloc, which reads the same file frame by frame into an ordinary `Vec`
and discards the packets. Our bytes were checked against FFmpeg's in every cell first (an FNV-1a
hash of our stream against FFmpeg's file).

| Cell (1920x1080, 1,800 frames) | Wall, ours / FFmpeg (ours faster in) | CPU, ours / FFmpeg | Null FFmpeg / FFmpeg, median (min..max) | Whole-process fps, ours / FFmpeg |
|---|---|---|---|---|
| H.264 P1 Main, no B-frames, QP 27 | **0.69** (6 of 6) | 0.63 | 1.06 (1.00..1.13) | 800 / 564 |
| HEVC P1 Main, no B-frames, QP 27 | **0.65** (6 of 6) | 0.59 | 1.01 (0.96..1.06) | 817 / 532 |
| AV1 P1 8-bit, no B-frames, QP 100 | **0.59** (6 of 6) | 0.58 | 1.04 (0.96..1.14) | 822 / 503 |
| H.264 P4 High, 2 B-frames | 1.01 (1 of 10) | **0.65** | 1.00 (0.99..1.03) | 507 / 510 |
| HEVC P4 Main 10 (P010), 2 B-frames | **0.70** (6 of 6) | 0.63 | 1.01 (0.98..1.06) | 472 / 328 |
| AV1 P4 10-bit (P010), 2 B-frames | **0.71** (6 of 6) | 0.62 | 1.00 (0.94..1.10) | 458 / 330 |
| HEVC P1 ULL CBR 20 Mbit/s, one-frame VBV, output delay 0, against FFmpeg `-delay 0` | **0.76** (6 of 6) | 0.69 | 0.98 (0.93..1.03) | 427 / 326 |

Output delays of that release (2 without B-frames, 8 with them; the latter is 4 now), unless the row says
otherwise. H.264 P4 with B-frames is at parity on the clock: there the encoder engine itself is
the limit (this crate, 0.5.0 and FFmpeg all run at 506 to 510 fps), so the only thing left to win
was host time, which 0.6.0 cuts from 1.19 to 0.65 times FFmpeg's CPU. In every other cell this
crate takes 0.59 to 0.76 of FFmpeg's wall time.

The ULL row compares the same delay on both sides. 0.5.0's README compared our delay 0 against
FFmpeg's default, which pipelines several frames and so trades latency for throughput (1.59 then;
2.08 now, ours 269 against FFmpeg's 537 fps): not like for like. With `output_delay = Some(2)` this
crate pipelines too.

### Latency on Windows (native)

The configuration of issue #304 (Comet/Starfire): HEVC 1080p60, CBR 20 Mbit/s, one-frame VBV, ULL,
P1, infinite GOP, an IDR every 120 frames, output delay 0, measured by `nvenc_lowlat` from the
call to `encode` to the packet (upload, submit, encode and read-back). 1,200 frames flat out or 600
at a real 60 fps (`--pace 60`), after 60 frames of warm-up, the median of 5 runs per arm, run in
alternating order, same machine and day as the speed table. Milliseconds:

| Arm | Flat out: p50 / p99 / max | Non-key pictures, flat out: p99 | Paced at 60 fps: p50 / p99 / max |
|---|---|---|---|
| 0.5.0 | 1.48 / 1.91 / 2.26 | | |
| 0.6.0, frames in a `Vec` | 1.48 / 1.82 / 2.11 | 1.70 | 1.99 / 7.69 / 8.92 |
| 0.6.0, frames in a `PinnedBuffer` | **1.40 / 1.70** / 2.19 | 1.59 | 1.87 / 6.32 / 9.17 |
| ... and the example's thread in MMCSS "Games" | **1.40 / 1.68 / 2.08** | 1.59 | 1.73 / 6.84 / 9.12 |

Pinned frames take 0.08 ms off the median and 0.2 ms off the p99 flat out: the copy goes by DMA
and, with output delay 0, overlaps the map and submit on the encoder's own CUDA stream. MMCSS
changes little flat out. Paced at 60 fps every arm's p99 rises to 6 to 8 ms; the GPU idles between
frames (it drops to 210 MHz), which an encoder cannot change. A streaming host that needs a flat
tail should measure with `--pace` on its own machine, and may want to try the driver's "prefer maximum
performance" power setting. Pinned frames are a latency feature, not a throughput one: with frames
in flight a copy from ordinary memory returns once the driver has staged it, and pinned frames
measured 1.05 to 1.09 times slower at P1 with delay 2.

### Packet delay at a fixed frame rate (Windows)

A caller that sends 60 frames a second at the default output delay, and collects its packets in three ways.
Milliseconds from sending a frame to having its packet, p50 / p99; 1920x1080, RTX 4060 Laptop, driver 616.64, Windows
11, release build, 2026-12-24, the ways alternating (`examples/nvenc_delay.rs`). The bytes are the same in all three:

| | `receive_packet` | `receive_packet_now` | `receive_packet_within` |
|---|---|---|---|
| HEVC, no B-frames | 33.9 / 34.4 | 10.7 / 11.2 | **2.7 / 3.5** |
| H.264, 2 B-frames | 67.4 / 134.4 | 27.4 / 44.4 | **21.2 / 40.3** |
| AV1, 2 B-frames | 84.0 / 107.3 | 27.4 / 44.5 | **23.3 / 38.2** |

An output delay of 0 gives the delay of the last column too. There the sending call waits for the picture (2.7 ms
without B-frames); with `receive_packet_within` it returns after 0.6 ms, and the wait is in the receiving call.

### Textures against uploads (Windows)

The same configuration at output delay 0 (HEVC 1080p60, CBR 20 Mbit/s, one-frame VBV, ULL, infinite
GOP, an IDR every 120 frames), flat out, 900 frames, medians of 5 runs per arm at P1 and 2 at P4 in
alternating order, 2026-12-20, RTX 4060 Laptop, driver 616.64, memory clock steady. The texture arms
start with the picture on the GPU, as a capture leaves it; "GPU copy" adds, on the clock, the copy a
host makes when its capture API only lends the texture. Milliseconds from call to packet:

| Frames from | P1: p50 / p99 | CPU per frame | P4: p50 / p99 |
|---|---|---|---|
| a `Vec` | 1.57 / 2.37 | 0.57 | 2.83 / 3.59 |
| the same again (noise) | 1.59 / 2.42 | 0.56 | 2.86 / 3.59 |
| a `PinnedBuffer` | 1.48 / 2.21 | 0.66 | 2.73 / 3.48 |
| **an NV12 texture** | **1.04 / 1.26** | **0.12** | **2.32 / 2.52** |
| an NV12 texture, GPU copy first | 1.14 / 1.73 | 0.26 | 2.49 / 3.06 |
| a BGRA texture | 1.09 / 1.64 | 0.10 | 2.41 / 2.91 |
| a BGRA texture, GPU copy first | 1.28 / 1.82 | 0.19 | 2.60 / 3.25 |

With several frames in flight the encoder engine is the limit and textures gain nothing in speed.

**A light, steady load is slower.** At 30 frames a second the GPU drops to its low clocks after 2 to 8
seconds (2,340 to 200-500 MHz here) and a 2560x1600 picture then takes 10 to 21 ms instead of 3 to 4.
That is the driver's power management, for any encoder on a GPU with nothing else to do.
What it costs a remote desktop, measured by mydesk in one 45-second run (RTX 4060 Laptop, driver
616.64, H.264 Baseline P1 at 2560x1600 and 30 fps, PC to a MacBook over the LAN): capture to decoded
picture rose from about 20 ms to 28-32 ms once the clocks dropped, and the GPU drew about 8 W instead
of 20.

## Errors

Every failure is a variant of `Error`; nothing panics on a driver or platform problem.

| Variant | Meaning |
|---|---|
| `Unsupported` | this build target cannot use NVENC |
| `NoDriver`, `NoCuda` | the NVIDIA driver library is not installed |
| `DriverTooOld { have, need }` | the driver's newest NVENC API is older than 12.1, or than an option of the configuration needs |
| `MissingSymbol`, `IncompleteFunctionTable` | the library is not a usable NVENC driver |
| `Driver { call, status, detail }` | a driver call failed; `detail` is the driver's own description |
| `Cuda { call, code }` | a CUDA call failed |
| `D3d11 { call, code }` | a Direct3D 11 or DXGI call failed |
| `GpuPriority { call, status }` | Windows refused to read or change the GPU scheduling priority; encoding goes on as before |
| `NotNvidia { vendor }` | the Direct3D 11 device is on another vendor's GPU |
| `InvalidConfig`, `UnsupportedConfig` | the configuration is wrong anywhere, or beyond this GPU |
| `InvalidFrame` | a plane is too small for the frame size, or its sample type is not the encoder's pixel format; nothing was sent |
| `InvalidCall`, `QueueFull` | the call does not fit the encoder's state |

## Threads

| Type | `Send` | `Sync` | Why |
|---|---|---|---|
| `Driver` | yes | yes | a library handle and a function table that never changes after loading |
| `CudaContext` | yes | yes | a CUDA context is made current per thread, and the CUDA driver API is thread-safe |
| `CudaPicture` | yes | yes | a description of your memory that never changes, and its owner |
| `D3d11Device`, `D3d11Texture` | yes | yes | counted references to free-threaded Direct3D objects |
| `Session` | yes | no | the driver allows one call at a time per session, from any thread |
| `Encoder` | yes | no | it owns a session and everything made from it |

No CUDA context is ever left current on a thread: every driver call pushes the context and
pops it again through a guard. An `Encoder` can be built on one thread, fed on another and
dropped on a third; several encoders on several threads can share one `Driver` and one
`CudaContext`. Both are tested on hardware.

## Platforms

| Target | ABI layout proof | What runs |
|---|---|---|
| Linux x86-64 | yes | everything above; the driver from the loader's search path |
| Windows x86-64 | yes | everything above; `nvEncodeAPI64.dll` and `nvcuda.dll` from `System32` only |
| anything else, wasm32 included | constants only | `Error::Unsupported` |

The crate builds everywhere. `Encoder`, `Config`, `Frame`, `Packet` and the capability types
exist on every target, so code that uses them compiles everywhere; `Session` and
`CudaContext` exist only on Linux and Windows x86-64.

On Windows a bare library name is looked for in `System32` only
(`LOAD_LIBRARY_SEARCH_SYSTEM32`): a DLL of the same name planted next to the program or in the
working directory is never loaded. `Driver::load_from` with a path loads that file.

## How the ABI is kept correct

A wrong struct layout does not fail loudly: the driver reads garbage and may still return
success. So the definitions are not trusted, they are checked.

A small C program (a developer tool in the repository; cargo never runs it) includes the
real header and prints what the C compiler sees: every struct's size and alignment, every
field's offset and size, every bitfield's position, every version constant, enum value and
GUID. Its output for Linux (clang) and Windows (MSVC) ships in `src/abi/layout/`, in the form
of Rust macro calls, and `src/abi/layout.rs` turns each line into a `const` assertion. A wrong
field type, a missing field or a mistyped GUID byte is a compile error.

The same is done for the structs that changed in API 12.2 and 13.0, with the headers of those versions.

This proof is the only layout check there is. The driver's own version check is not one: on
the development machine it accepts a struct revision one higher or lower than the right one
and encodes normally.

The full list is in
[`nvenc-abi-census.md`](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/docs/plans/nvenc-abi-census.md),
the plan and its findings in
[`nvenc-enc.md`](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/docs/plans/nvenc-enc.md).

## `unsafe`

Talking to a driver is FFI, so this crate has `unsafe`. The crate root is
`#![deny(unsafe_code)]`; four private modules allow it (the table has two rows for `device`), each block
with a `// SAFETY:` comment:

| Module | Why |
|---|---|
| `loader` | `dlopen`/`dlsym` (Linux) or `LoadLibraryExW`/`GetProcAddress` (Windows), the two calls the driver exports, `Send`/`Sync` for `Driver` |
| `device::cuda` | calls into the CUDA driver library, `Send`/`Sync` for `CudaContext` and `CudaPicture` |
| `device::d3d11` and the rest of `device` | calls through Direct3D 11 and DXGI interfaces, the system functions that create a device and set GPU priorities, completion events, `Send`/`Sync` for the counted references (Windows) |
| `session` | calls through the driver's function table, reading a locked bitstream, `Send` for `Session` |
| `encoder` | the encoder's borrow of its own session, and `Send` for `Encoder` |

Inside, ownership ties every driver object to what it depends on: surfaces and output buffers
borrow their session, a mapping owns its surface, a submitted input lives in its output
buffer until the picture has been read, and a buffer the driver may still hold is released
only after the driver has been flushed. `abi` is data only and has no `unsafe`.

Seven public functions are `unsafe`. `Driver::load_from` loads a library the caller names and so
asks the caller to vouch for it; `Driver::load` is the safe form. The others take a raw handle or address
that nothing can check: `D3d11Device::from_raw`, `D3d11Texture::from_raw` and `from_raw_slice`,
`CudaContext::from_raw`, `CudaPicture::from_raw` and `CudaFrame::after_stream`.

The library never sets a global allocator.

## Tests

```sh
cargo test                       # no GPU needed

# With an NVIDIA GPU, on Linux or Windows:
cargo test --release --features fault-injection -- --ignored --test-threads 1
cargo run --release --example nvenc_probe -- --all
cargo run --release --example nvenc_leak -- 1000
```

The whole set needs an RTX 40 GPU (AV1), an FFmpeg with libaom (`hw_a`) and a driver with NVENC API 13.0 (570 or newer): the tests of the temporal
filter and the ultra-high-quality tuning (`hw_e`, some of `hw_merged`) and the preset table (`--lib`) fail on an older one. The
other hardware tests need no newer driver than the crate does.

## Licence

Apache-2.0. The interface definitions are derived from NVIDIA's MIT-licensed
`nvEncodeAPI.h`; see [`NOTICE.md`](NOTICE.md). NVIDIA, NVENC and CUDA are trademarks of
NVIDIA Corporation; this project is not affiliated with or endorsed by NVIDIA.
