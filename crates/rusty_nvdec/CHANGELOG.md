# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/releases/tag/rusty_nvdec-v0.1.0) - 2026-12-25

### Added

- The NVDEC API 12.1 types, written by hand and checked at compile time against the C headers'
  layout on Linux and Windows x86-64.
- Run-time loading of the driver libraries, with typed errors when they are missing or too old.
- `Driver::capabilities`.
- `Decoder`: H.264, HEVC, VP9, AV1, VP8, MPEG-1, MPEG-2, MPEG-4 part 2 and VC-1 to NV12, P010 or
  P012, and HEVC 4:4:4 to three planes, in display order and cropped, in host memory or as mapped
  CUDA device memory.
- `metadata()` on frames: HDR10 mastering display and light level, T.35 messages, time codes, and
  every other SEI message or AV1 metadata OBU as bytes. `FrameInfo::picture_type`.
- AV1 in the length-delimited format of Annex B, and the choice of an operating point.
- `Decoder::failed_pictures`: how many pictures were found and not decoded.
- VP9 pictures can be shown again after the stream has changed size. VP8, MPEG and VC-1 keep the last
  picture before a change of size, and VP8 its odd sizes.
- A repeated sequence that needs no more decode surfaces than there are keeps the decoder and the
  pictures in it.
- `UnsupportedStream` for what the hardware does not decode, HEVC pictures with both tiles and
  wavefronts among it.
- `CudaContext`, to run several decoders in one context, and `Config::wait` with
  `CudaContext::create_waiting`: how threads wait for the GPU.
- `receive_frame_with`, which lends a frame in a buffer that is reused, without an allocation for
  each frame. An even-sized host frame is one copy, not one for each plane, and buffers are not
  filled with zeros first.
- Examples: `nvdec_dump`, `nvdec_gate` (against FFmpeg), `nvdec_leak`, and `nvdec_many` (many
  streams at once).
