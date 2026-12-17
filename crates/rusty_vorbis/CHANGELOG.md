# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.7...rusty_vorbis-v0.2.0) - 2026-12-17

### Changed

- **Files from the same `-q` are larger and sound much better.** `-q` now means about what it
  does in libvorbis. `-q 3` used to give about 30 kbps and audible damage; it gives about
  110 kbps now. For files as small as before, use a lower `-q`; `-q -1` is the smallest.
- The default is `-q 3`, as in `oggenc` and FFmpeg. It used to give about 60 kbps.
- `VorbisEncoderConfig::quality` goes up to 1.36 (`-q 10`). Take it from
  `quality01_from_vorbis_q`.
- `psy::point_stereo_bin` is deprecated; the encoder no longer uses it.

### Improved

- The encoder needs about 1.04-1.2x the bitrate of libvorbis for the same PEAQ score. It
  used to need about 1.4-1.5x.
- Encoding to the same quality is 1.15-1.50x faster than 0.1.7 on one core.
- Silent blocks take one byte.

### Fixed

- A sample that is NaN or infinite no longer makes the encoder panic. It counts as silence.

## [0.1.7](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.6...rusty_vorbis-v0.1.7) - 2026-12-17

### Other

- update Cargo.toml dependencies

## [0.1.6](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.5...rusty_vorbis-v0.1.6) - 2026-12-16

### Performance

- Decoding is 1.55-1.89x faster on stereo and 2.07x on 5.1, with the same output.
- Encoding is 2.8-4.9x faster on one core, with the same output.

### Fixed

- Uncoded lines of a corrupt floor-0 stream whose gain overflows decode to
  silence instead of NaN.

### Other

- New corpus results and a shorter README.

## [0.1.5](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.4...rusty_vorbis-v0.1.5) - 2026-11-23

### Other

- update Cargo.toml dependencies

## [0.1.4](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.3...rusty_vorbis-v0.1.4) - 2026-11-22

### Other

- update Cargo.toml dependencies

## [0.1.3](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.2...rusty_vorbis-v0.1.3) - 2026-11-13

### Other

- update Cargo.toml dependencies

## [0.1.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rusty_vorbis-v0.1.1...rusty_vorbis-v0.1.2) - 2026-10-22

### Added

- *(rusty_vorbis)* Decoder::packet_blocksize; correct the output-split docs
- *(rusty_vorbis)* pure-Rust Vorbis I decoder (packet level)

### Other

- *(rusty_vorbis)* document the decoder; it is no longer encoder-only
- *(rusty_vorbis)* vectorisable stereo residue-2 de-interleave
- *(rusty_vorbis)* frame-major (de)interleave for 3+ channels
- *(rusty_vorbis)* keep the bit reader in registers through residue partitions
- *(rusty_vorbis)* render floor-1 lines as constant-gain runs
- *(rusty_vorbis)* decoder stage profiler + vorbisdec example
- *(rusty_vorbis)* spec-coverage gate vs lewton, robustness fuzz, oracle twins
