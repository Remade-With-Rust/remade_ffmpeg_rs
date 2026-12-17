# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.12](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-vorbis-v0.9.11...rff-codec-vorbis-v0.9.12) - 2026-12-17

### Added

- Mono, and surround up to 8 channels.
- Every sample rate, with blocks and tables to suit it.
- An average bitrate, and fractional qualities.

### Fixed

- The first 1,024 samples of the input are coded, and the stream ends where the input does.

### Changed

- `rusty_vorbis`, which this crate re-exports, goes from 0.2 to 0.6. Its own changelog lists
  the API changes.

## [0.9.11](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-vorbis-v0.9.10...rff-codec-vorbis-v0.9.11) - 2026-12-17

### Changed

- **Vorbis `-q:a` now means about what it does in libvorbis, and 3 is the default.** Files
  from the same setting are larger and sound much better: `-q:a 3` gives about 110 kbps
  where it gave about 30. `-q:a -1` is the smallest.

### Other

- *(rusty_vorbis)* 0.2.0, with the new results against libvorbis

## [0.9.10](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-vorbis-v0.9.9...rff-codec-vorbis-v0.9.10) - 2026-12-17

### Other

- *(rusty_vorbis)* new corpus results and shorter READMEs

## [0.7.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-vorbis-v0.6.3...rff-codec-vorbis-v0.7.0) - 2026-11-21

### Fixed

- *(packaging)* ship the Apache-2.0 LICENSE text in every published crate

## [0.4.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-vorbis-v0.3.1...rff-codec-vorbis-v0.4.0) - 2026-10-24

### Fixed

- *(mkv,vorbis,opus)* trim the stream end by Matroska DiscardPadding

## [0.3.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-vorbis-v0.2.4...rff-codec-vorbis-v0.3.0) - 2026-10-22

### Added

- *(vorbis)* decode with the in-house rusty_vorbis decoder, not lewton

### Fixed

- *(ogg,vorbis)* trim the stream end to the final granule position
- *(vorbis)* emit 3-8 channel audio in FFmpeg/WAV channel order
- *(vorbis)* decode to f32 instead of quantising to s16

### Other

- *(rff-codec-vorbis)* state the measured end-to-end speed
- *(clippy)* clear the warnings in the crates this fix touches

### Changed

- Decode with the in-house `rusty_vorbis` decoder instead of `lewton`
  (`lewton` is now only a dev-dependency, the decode oracle for the encoder
  tests). Output is unchanged in kind — `f32`, FFmpeg channel order, end
  trimmed to the final granule — and matches FFmpeg 8.1 to ~2e-7.

### Fixed

- The end trim counts packets in granule terms (`prev_blocksize/4 +
  blocksize/4`), so it no longer misses the final granule when a page ends on
  a long block that a short one follows (the decoder outputs that block's
  `(long - short)/4` tail a packet early): such streams decoded 32 samples
  long at 48 kHz.
- Zero-length audio packets are skipped instead of failing the decode.
