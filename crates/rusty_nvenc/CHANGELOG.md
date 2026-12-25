# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.7.1...rusty_nvenc-v0.8.0) - 2026-12-25

### Added

- *(rusty_nvenc)* [**breaking**] GPU-memory input, lower packet delay, quality modes, loss recovery, HDR10

### Other

- *(rusty_nvenc)* compare the best settings with x264, x265 and SVT-AV1

This release has breaking changes: see Changed. Everything new is off unless you set it. With a
configuration of 0.7.1 the stream is the same, byte for byte, with one exception: zero reorder delay
where the preset has B-frames.

Times below: RTX 4060 Laptop, driver 616.64, Windows 11, release builds, 1920x1080, 2026-12-24, on a quiet
machine with the arms alternating and one of them repeated as the noise.

### Added

Compression:

- **Newer driver features.** `Tuning::UltraHighQuality` (HEVC, AV1), `Config::temporal_filter` (all three
  codecs) and `Config::lookahead_level`. They need NVENC API 12.2 or 13.0; `Config::required_api` says which,
  and an older driver ends in `Error::DriverTooOld`. A configuration without them still speaks API 12.1
  and runs on the same drivers as before.
- The README compares the best settings with x264, x265 and SVT-AV1, in bitrate and in speed. AV1 in software makes
  smaller files.
- **`Config::lookahead`** (`Lookahead`) and **`Config::multi_pass`** (`MultiPass`), on every preset.
- **Constant quality:** `RateControl::ConstantQuality` with a `TargetQuality`, and an optional ceiling on the
  bitrate.
- **QP limits:** `min_qp` and `max_qp` in `Bitrate` and `TargetQuality`.
- `Av1Options::level`, the level in AV1's sequence header.

Input:

- **Frames in CUDA device memory.** `Encoder::send_cuda` copies them on the GPU, `send_cuda_in_place` reads them
  where they are. `CudaContext::from_raw` borrows your context and `Encoder::with_cuda` encodes on it.
  Counted for a 1080p NV12 frame: 0 bytes through the CPU instead of 3,110,400. From call to packet, the
  median of 7,260 HEVC frames took 1.38 ms from CPU memory, 1.05 ms copied on the GPU and 1.03 ms in place.
  Tested on Windows; compiled but not yet run on Linux.
- **Direct3D 11:** slices of texture arrays (`D3d11Texture::from_raw_slice`), frames in larger textures
  (`cropped`, for example 1080 rows of 1088) and `D3d11Device::create_texture_array`. A slice encoded where
  it is took 0.95 ms from call to packet, and 1.03 ms copied into a texture first (medians, 7,260 frames).
- `Encoder::set_registration_limit`, `release_inputs` and `input_stats`. A rotation of 17 or 24 textures no
  longer has to register one for every frame: 17 or 24 registrations for 96 frames instead of 96, with
  the limit raised or with the textures as slices of one array. That saves about 0.5% of the time per frame.
- **Other layouts in CPU memory.** `HostFrame` with `send_host_frame` and `encode_host_frame` takes planar
  4:2:0 (`PixelFormat::Yuv420p`, not on a Direct3D 11 device) and BGRA as they are. Planar frames give the
  same bytes as NV12. This saves the caller an interleaving pass in its code and no time: 1.36 ms per frame
  either way.

Low latency and waiting:

- **`Encoder::receive_packet_now`** hands out what the driver has announced, without keeping `output_delay`
  pictures back. For a paced caller the packet came out before the next frame was sent instead of 2 frames
  later (no B-frames), and 1 frame later instead of 5 (2 B-frames). At 60 fps the median time from sending a
  frame to its packet fell from 33.9 to 10.7 ms (HEVC, no B-frames), from 67.4 to 27.4 ms (H.264, 2 B-frames)
  and from 84.0 to 27.4 ms (AV1, 2 B-frames), with the same bytes.
- **`Config::completion_events`** and `receive_packet_within(limit)`: the driver signals each picture, and a
  wait has a time limit (Windows). The same three medians with it: 2.7, 21.2 and 23.3 ms.
- `Config::cuda_wait` (`CudaWait`): how threads wait for the GPU inside CUDA. `Blocking` took 3% fewer
  processor cycles per frame flat out, and 7 to 11% fewer beside two other encoders. The delay was the same.
- `D3d11Device::set_gpu_thread_priority`, `hardware_scheduling` and `GpuProcessPriority` (Windows), for a host
  that shares the GPU with a game. **No gain on our machine:** 3.24 ms per frame beside a game-like load
  without them, 3.24 to 3.29 ms with them. Measure with `examples/nvenc_contention.rs` before you use them.

Lossy links and colour:

- **`Encoder::invalidate_from`** recovers from a lost frame without a keyframe, as far back as
  `Config::reference_frames` reaches (at most 4 pictures for AV1).
- **`Config::intra_refresh`** (H.264, HEVC): the picture is refreshed a piece at a time, without keyframes.
- **`Config::color`**: the colour description for all three codecs. For BGRA it is also the matrix and the
  range the GPU converts with; `ColorDescription::BGRA_DESKTOP` is the one for a desktop.
- **`Config::hdr`**: HDR10's static metadata with every keyframe (HEVC, AV1).

For sessions of your own: `Session::open_with_api` and `api_version`, `ApiVersion::V12_2` and `V13_0`,
`CudaContext::create_with`, `wait_policy` and `as_raw`, `Encoder::lookahead`, and `supports_temporal_filter`,
`max_lookahead_level`, `supports_intra_refresh` and `supports_reference_invalidation` in `CodecCapabilities`.
`receive_packet_now_with` and `receive_packet_within_with` lend the packet, as `receive_packet_with` does.
`Error` has a new variant, `GpuPriority`.

`WatchedEncoder` has the new encode, receive and recovery calls, but not `input_stats`, `lookahead` or the calls
that lend a packet. New examples: `nvenc_gpu_input`, `nvenc_host_frame`, `nvenc_lossy`,
`nvenc_delay`, `nvenc_start` and `nvenc_contention`.

### Changed

- **Breaking:** zero reorder delay now means no B-frames, as NVIDIA's header describes it: with `b_frames`
  unset they are left out, and a number above 0 is refused, also where the tuning's preset turns zero reorder
  delay on. At presets P1 to P5 with the high-quality tuning the default output delay is then 2 pictures
  instead of 4.
- **Breaking:** `Bitrate::initial_qp` above the codec's largest QP (51 for H.264 and HEVC) is refused with
  `Error::InvalidConfig`.
- `Config::temporal_aq` set to `Some(true)` on a GPU that does not have it for the codec ends in
  `Error::UnsupportedConfig`.
- Starting an encoder asks the driver only for the capabilities its configuration needs: at most 19
  calls, where 0.7.1 made 65 (HEVC, AV1) or 126 (H.264). The start takes the same time as before.
- `Error::DriverTooOld` names the driver version for the API that the configuration needs.
- `Av1Color` is now another name for `ColorDescription`. Code that uses it compiles as before.

### Fixed

- With B-frames, a frame's surface or texture is held until the packet of that frame is out. It was given
  back with an earlier packet, which left it free for a new picture too soon when the output delay was small.
- If the chroma copy of a frame failed, the call could return while the luma copy was still reading the
  caller's memory.
- `Encoder::resize` flushes a picture whose packet could not be read, before it changes the size.
- `Encoder::finish` right after `resize` sends nothing to the encoder, which is empty.
- If the closure given to `receive_packet_with` panics, the picture's surface, texture or lease is given back.
- `Encoder::reconfigure` is refused while the encoder is still being emptied after an error, as sending is.
- The documentation said that BGRA is always converted with BT.601. Without a colour label the matrix depends
  on the picture size: see the README.

## [0.7.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.7.0...rusty_nvenc-v0.7.1) - 2026-12-24

### Other

- rusty_h264 1.0.0 for H.264 decoding and encoding

## [0.7.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.6.1...rusty_nvenc-v0.7.0) - 2026-12-21


### Not done yet

- A 10-minute session on battery power. On mains, a 10-minute 1080p60 stream held full clocks
  with rusty_nvpower (comet to starfire, 0 decode errors).
- Colour and text checked by eye on the receiving side; BT.601 limited-range conversion of BGRA
  textures is measured, not yet judged by eye.
- The cause of occasional 6-8 ms frames while the clocks are held at full speed.
### Other

- rusty_nvenc 0.7.0: Direct3D 11 input, watched encoder, live resize; new rusty_nvpower 0.1.0 ([#346](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/346))

### Added

- **Direct3D 11 texture input (Windows).** `Encoder::with_d3d11` runs on the caller's device, and
  `send_texture` / `encode_texture` encode NV12, P010 and BGRA textures in place: nothing passes
  through CPU memory, and CUDA is not used. New types: `D3d11Device`, `D3d11Texture`,
  `TextureFrame`; new `PixelFormat::Bgra8`. `Session::open_d3d11` is the session underneath.
- **`WatchedEncoder`**: an encoder on a thread of its own with a time limit on every call, opening and
  closing included. A stuck driver ends in `Error::Timeout` instead of a frozen caller.
- `Error::is_session_lost()`: the GPU was removed or reset, or its driver restarted. Not tested against a
  real reset.
- `Encoder::reconfigure` takes a constant QP too.
- `D3d11Device::flush()`. Found by mydesk: without it a texture copy may only start when the encoder
  asks for the result.
- `Error::NotNvidia { vendor }` for a Direct3D 11 device on another vendor's GPU, and
  `Error::D3d11 { call, code }`.
- `nvenc_lowlat --texture nv12|bgra [--texture-copy 1]`, and `nvenc_bench --preload --nohash`, which
  time the encoder without reading the clip and hashing the stream.

### Changed

- **Breaking:** `Session::cuda()` returns an `Option`: a session on a Direct3D 11 device has no CUDA
  context.
- With B-frames or lookahead the default `output_delay` is 4 pictures, not 8. Since 0.6.0 uploads no
  longer wait behind queued pictures, so the extra four bought nothing: at 1080p P4 with two B-frames,
  4 took 0.98 (H.264), 0.995 (HEVC) and 1.00 (AV1) of the time of 8. Packets arrive four pictures
  earlier, and the encoder holds four input surfaces fewer.
- The encoder makes its three spare input surfaces and output buffers only when a caller needs them.
  Callers that collect packets as they come never did: at 1080p that is about 10 MB of GPU memory less for
  NV12 and 20 MB for P010. `free_slots` counts them as before.

No byte of any existing stream changes: 8-bit and 10-bit clips give identical streams from CPU
memory and from textures in 10 configurations (H.264, HEVC, AV1).

## [0.6.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.6.0...rusty_nvenc-v0.6.1) - 2026-12-17

### Other

- take FLAC, HEVC, PNG and GIF from crates.io

## [0.6.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.5.0...rusty_nvenc-v0.6.0) - 2026-12-06

### Highlights

- **Faster than FFmpeg's NVENC encoders in 6 of 7 measured 1080p cells on native Windows, at parity in the seventh.** Quiet GPU, RTX 4060 Laptop, driver 616.64, FFmpeg 9.1, whole process pinned to one CPU, with an FFmpeg/FFmpeg null arm. Wall time against FFmpeg's: H.264/HEVC/AV1 at P1 0.69/0.65/0.59, HEVC and AV1 at P4 with B-frames 0.70/0.71, HEVC ULL CBR at output delay 0 against FFmpeg `-delay 0` 0.76. Each of those won every round. H.264 P4 with B-frames came out at 1.01 (null arm 0.99 to 1.03): the encoder engine is the limit there for every arm (506 to 510 fps), and this release cuts our CPU in that cell from 1.19 to 0.65 of FFmpeg's.
- **Lower low-latency tail.** The #304 configuration (HEVC 1080p60, CBR, one-frame VBV, ULL, P1, output delay 0), flat out, p50/p99: 1.48/1.91 ms in 0.5.0, 1.48/1.82 ms with frames in a `Vec`, and 1.40/1.70 ms with frames in a `PinnedBuffer`.
- 0.5.0's README compared our output delay 0 against FFmpeg's default pipelining (1.59 times). That was not like for like and has been replaced by the same-delay cell.

### Added

- **New API: `Encoder::alloc_pinned_frame::<S>()` and `PinnedBuffer<S>`**: page-locked ("pinned") host memory (`cuMemHostAlloc`) for one frame, zeroed, in the layout `Frame::from_nv12` and `Frame::from_p010` take. The GPU reads frames written there by DMA, without the staging copy the driver makes from ordinary memory, which lowers per-frame latency with an output delay of 0 (the copy also overlaps the submit, below). It is not a throughput feature: with frames in flight a copy from ordinary memory returns once the driver has staged it, so an ordinary `Vec` is as fast (measured 1.05 to 1.09 times slower with pinned frames at P1, delay 2). It dereferences to `[S]`, is `Send + Sync`, and keeps the CUDA context alive, so it may outlive its encoder. Allocate a few and reuse them.
- `nvenc_lowlat`: `--pace FPS` (send at a real frame rate instead of flat out), `--priority none|high|mmcss` (raises the example's own thread; the library never changes thread priority), `--pinned 0|1`, latency of the non-key pictures on their own (an IDR alone can set the p99), and with `--features stage-timing` the p50/p99/max of every driver stage per frame.
- `nvenc_bench`: `--pinned`, and the per-stage calls and time per frame with `--features stage-timing`.

### Changed

- **Low-latency uploads overlap the submit.** With one picture in flight at a time (output delay 0, no B-frames, no lookahead: the ultra-low-latency shape), the frame is copied on a CUDA stream of the session's own, which is also the encoder's input stream (`nvEncSetIOCudaStreams`), so the copy runs while the picture is mapped and submitted; `send_frame` waits for the copy before it returns, so the frame is still free to reuse afterwards. Other configurations copy synchronously as before: there the encoder's queued work would hold the copy back. Falls back to synchronous copies if the stream cannot be set.
- **With B-frames or lookahead, uploads go through a private non-blocking CUDA stream.** A plain `cuMemcpy2D` from ordinary memory first synchronizes with the context's legacy stream, so it waited behind the encoder's queued pictures: 0.6 to 1.45 ms per 1080p frame at H.264 P4 with two B-frames. On a private `CU_STREAM_NON_BLOCKING` stream, waited for at once, it is 0.19 ms plus 0.13 ms of waiting. Without B-frames the plain copy stays, because it is faster there (it returns once the driver has staged the frame); both ways were measured.
- `encode` makes one CUDA context push for the whole call instead of one for `send_frame` and one for `receive_packet` (two driver calls fewer per frame).
- The per-picture parameters (`NV_ENC_PIC_PARAMS`, 3,360 bytes) and the lock parameters (`NV_ENC_LOCK_BITSTREAM`, 1,552 bytes) are built once per session; each frame writes only its own fields instead of zeroing and refilling both blocks.

No byte of any stream changes: byte-identical to FFmpeg 9.1 (Windows, driver 616.64) in 13 cells, H.264/HEVC/AV1, P1/P4/P6/P7, NV12 and P010, constant QP and ultra-low-latency CBR, from ordinary and from pinned memory. Hardware suite 45 of 45 on Windows.

## [0.5.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.4.0...rusty_nvenc-v0.5.0) - 2026-12-05

### Highlights

- **Windows x86-64.** `Encoder`, `Session` and `CudaContext` now work natively on Windows. `nvEncodeAPI64.dll` and `nvcuda.dll` are loaded from System32 only, so a DLL planted beside the program or in the working directory is never picked up. On an RTX 4060 Laptop (driver 616.64) the output is byte-identical to FFmpeg 9.1's encoders: HEVC 46 of 46 at constant QP and 24 of 24 with rate control, H.264 14 of 14, AV1 14 of 14.
- **Bitrate rate control.** `RateControl::Cbr` and `RateControl::Vbr` with a VBV buffer size, `Bitrate::one_frame_vbv` for low-latency streaming, and `Bitrate::initial_qp`.
- **Keyframes on request.** `Frame::force_keyframe` makes exactly that frame an IDR, carrying its parameter sets. `Config::INFINITE_GOP` turns off scheduled keyframes.
- **Low-latency controls.** `Config::zero_reorder_delay`, with the ultra-low-latency tuning. HEVC 1080p60 at P1 with CBR and a one-frame VBV measured 1.51 / 2.08 / 2.75 ms per frame (p50 / p99 / max), upload included.
- **`Encoder::reconfigure`** changes bitrate and VBV size in place, with no new session and no keyframe. It accepts CBR and VBR.

### Changed

- **The default output delay is 8 when B-frames or lookahead may be on.** That covers `b_frames` left to the preset, any B-frames, and P6/P7. It stays 2 when `b_frames = Some(0)` on P1-P5, and 0 for the low-latency tunings. On native Windows the old default of 2 left the GPU waiting: at 1080p with two B-frames it took 1.20-1.28 times FFmpeg's wall time, against 0.63-1.03 with 8. No byte of any stream changes. New constant: `Config::REORDER_OUTPUT_DELAY`.

### Added

- Examples `nvenc_lowlat` (per-frame latency of a low-latency configuration) and `nvenc_bench`, plus `TESTING-WINDOWS.md` for testers.
- A Windows CI job: build, clippy `-D warnings` and tests, without a GPU.

### Notes

- The driver lets IDRs exceed a one-frame VBV by 1.16-1.31 times. FFmpeg's stream is the same bytes.
- The Windows speed table in the README is provisional: another process was timing GPU decode on the same card during part of the runs.
- Not yet: D3D11 texture input.

## [0.4.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.3.0...rusty_nvenc-v0.4.0) - 2026-12-04

### Highlights

- **AV1 encode** (RTX 40 series or later), 8-bit and 10-bit from P010, byte-identical to FFmpeg's `av1_nvenc` on 53 of 53 streams.
- **`Encoder::receive_packet_with`** lends each packet straight from the driver's output buffer (`PacketRef`), so a caller writing to a file or muxer skips the copy and the allocation.
- **Fewer allocations and driver calls:** one allocation per frame instead of three (none with `recycle_packet` or `receive_packet_with`), 10 driver calls per frame instead of 21. Every stream is unchanged.
- **H.264 output buffers hold pictures larger than a raw frame.** No byte of any stream changes.
- At 1080p, against FFmpeg's `*_nvenc` encoders: 0.71 to 0.79 of the wall time and 0.55 to 0.66 of the CPU time across H.264, HEVC and AV1, faster in 10 of 10 rounds in every cell.

### Added

- *(rusty_nvenc)* borrowed packets, fewer copies and driver calls, larger H.264 output buffers ([#280](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/280))
- *(rusty_nvenc)* AV1 encode, 8-bit and 10-bit from P010 ([#281](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/281))

## [0.3.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.2.0...rusty_nvenc-v0.3.0) - 2026-12-03

### Added

- *(rusty_nvenc)* [**breaking**] HEVC encode, Main and Main 10 from P010 ([#276](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/276))
- `Config::hevc(width, height)` and `HevcOptions` (picture timing SEI, slices, access unit delimiters). Output is byte-identical to FFmpeg's `hevc_nvenc` with the recipe in the README.
- 10-bit input: `PixelFormat::{Nv12, P010}`, `Config::pixel_format`, `Encoder::pixel_format()`, `P010Frame` and `Frame::from_p010`. P010 with `Profile::Auto` encodes HEVC Main 10.
- Capability checks for the requested profile and for 10-bit encode, each reported as `UnsupportedConfig`.

### Changed

- `CodecCapabilities::supports_size` treats the driver's reported minimum size as exclusive for H.264 and HEVC; the driver refuses exactly that size. AV1 is unchanged.

### Migrating from 0.2

- `Frame` is now `Frame<'a, S = u8>`, generic over a sealed sample type. Code that writes `Frame` or calls `Frame::from_nv12` compiles unchanged.
- `Encoder::send_frame` and `Encoder::encode` take a type parameter. Calls infer it; only code that names these methods as function pointers, or that turbofishes them, needs `::<u8>`.
- For 10-bit input, set `pixel_format: PixelFormat::P010` on a `Config::hevc` and pass `P010Frame`s. Strides count samples, not bytes.

## [0.2.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_nvenc-v0.1.0...rusty_nvenc-v0.2.0) - 2026-12-03

### Added

- *(rusty_nvenc)* [**breaking**] overlap upload and encode (output delay), decode timestamps ([#274](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/274))
- `Packet::dts`: decode timestamps, the input-order timestamps shifted back by the B-frame count (B6, first part).
- `Config::output_delay` and `Encoder::output_delay()`: how many finished pictures are kept back so the next upload overlaps the GPU's encode.

### Performance

- 1080p p1 whole process: 1.40x of `ffmpeg -c:v h264_nvenc`'s wall time down to 0.80x, at byte-identical output (p4 with 2 B-frames 0.89x, p7 0.96x; CPU 0.62-0.67x). Measured under WSL 2 on an RTX 4060.

### Migrating from 0.1

- `encode()` now returns `None` for the first two frames under the high-quality tuning, even without B-frames. Set `config.output_delay = Some(0)` for the 0.1.0 timing; the low-latency tunings already default to 0.
- `Packet` and `H264Options` are `#[non_exhaustive]`: `Packet` is only made by the encoder, and `H264Options` is changed field by field on `config.h264`.

## [0.1.0] - 2026-12-02

First release. A Linux-only H.264 encode path through NVIDIA's NVENC, validated at constant
QP. The API is unstable and will change before 1.0.

### Added

- `abi`: the NVENC API 12.1 structs, enums, GUIDs and struct version constants for H.264,
  HEVC and AV1, written by hand in Rust and asserted at compile time against the layout the
  C compiler gives the real header, on Linux and Windows x86-64. The one CUDA struct the
  crate passes to `libcuda` is covered the same way.
- `Driver`: loads `libnvidia-encode.so.1` at run time, checks that the driver speaks API 12.1
  or newer (driver 530.41.03 on Linux), and fetches its function table.
- `CudaContext`: a CUDA context through `libcuda.so.1`, loaded at run time, and the device
  memory frames are uploaded to.
- `Session`: an encode session, and `CodecCapabilities` for H.264, HEVC and AV1: profiles,
  presets, input formats and every capability value the API defines.
- `Encoder`: H.264 from NV12 frames at constant QP, presets P1 to P7, the high-quality and
  the two low-latency tunings, Baseline, Main and High profiles, CABAC or CAVLC, B-frames, forced keyframes.
  `send_frame`, `receive_packet`, `finish`, and `encode` for the simple case.
- Typed errors for every failure, with the driver's own description of a refused call.
- `Driver` and `CudaContext` are `Send + Sync`; `Session` and `Encoder` are `Send`.
- Examples: `nvenc_probe` (what this GPU can encode), `nvenc_gate` (the stream checks for
  one clip) and `nvenc_leak` (open and close an encoder many times).

### Not in this release

- HEVC and AV1 encoding. Their definitions and capability queries are present; nothing has
  encoded with them yet.
- Bitrate rate control (VBR, CBR), 10-bit and 4:4:4 input, lookahead settings, reconfiguration.
- Windows. The crate builds there and the ABI is proven for it, but the driver loader is a
  stub: every entry point returns `Error::Unsupported`.
- Decode timestamps for B-frame streams. A packet carries its frame's presentation timestamp
  and its position in decode order.
