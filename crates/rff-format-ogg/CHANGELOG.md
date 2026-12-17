# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.12](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.9.11...rff-format-ogg-v0.9.12) - 2026-12-17

### Added

- Tags are read from Ogg Vorbis, Opus and FLAC, and written to Ogg.

### Fixed

- Vorbis copied into an Ogg file can be read. The wrong packets were written as its headers.
- Vorbis packets read from an Ogg file carry their times. They were all 0 before.
- The last page gives the true length of the stream.

## [0.9.11](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.9.10...rff-format-ogg-v0.9.11) - 2026-12-17

### Improved

- Ogg files are smaller, 12% for Vorbis at `-q:a 3` and 14% for Opus on the clip tested,
  with the same decoded samples.
- Packets of 65 KB or more continue on the next page instead of making a damaged one.

## [0.9.10](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.9.9...rff-format-ogg-v0.9.10) - 2026-12-17

### Fixed

- *(rff-format-ogg)* page Vorbis packets at their own durations

## [0.7.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.6.3...rff-format-ogg-v0.7.0) - 2026-11-21

### Fixed

- *(packaging)* ship the Apache-2.0 LICENSE text in every published crate

## [0.6.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.6.1...rff-format-ogg-v0.6.2) - 2026-11-19

### Added

- *(audio)* G.711 and ADPCM decoders, extended WAV, FLAC in Ogg (#125 phase A)

### Other

- rustfmt the phase A/B audio crates

## [0.6.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.5.0...rff-format-ogg-v0.6.0) - 2026-11-18

### Fixed

- *(ogg)* drop a final page cut short by end of input ([#118](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/118))

### Other

- rustfmt the Ogg and VP9 changes

## [0.4.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.3.1...rff-format-ogg-v0.4.0) - 2026-10-24

### Fixed

- *(ogg)* verify page CRCs; drop bad pages and resync like FFmpeg

## [0.3.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-ogg-v0.2.4...rff-format-ogg-v0.3.0) - 2026-10-22

### Fixed

- *(opus)* honour OpusHead pre-skip/gain and trim to the final granule
- *(ogg,vorbis)* trim the stream end to the final granule position
- *(vorbis)* decode to f32 instead of quantising to s16

### Other

- *(clippy)* clear the warnings in the crates this fix touches
