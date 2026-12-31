# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.52](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.51...rff-cli-v0.4.52) - 2026-12-31

### Other

- update Cargo.lock dependencies

## [0.4.51](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.50...rff-cli-v0.4.51) - 2026-12-30

### Other

- update Cargo.lock dependencies

## [0.4.50](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.49...rff-cli-v0.4.50) - 2026-12-26

### Added

- *(rff)* encode and decode on NVIDIA GPUs, by name

## [0.4.49](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.48...rff-cli-v0.4.49) - 2026-12-24

### Other

- updated the following local packages: remade-ffmpeg

## [0.4.48](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.47...rff-cli-v0.4.48) - 2026-12-24

### Other

- updated the following local packages: remade-ffmpeg

## [0.4.47](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.46...rff-cli-v0.4.47) - 2026-12-24

### Other

- update Cargo.lock dependencies

## [0.4.46](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.45...rff-cli-v0.4.46) - 2026-12-23

### Other

- update Cargo.lock dependencies

## [0.4.45](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.44...rff-cli-v0.4.45) - 2026-12-22

### Other

- updated the following local packages: remade-ffmpeg

## [0.4.44](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.43...rff-cli-v0.4.44) - 2026-12-21

### Other

- update Cargo.lock dependencies

## [0.4.43](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.42...rff-cli-v0.4.43) - 2026-12-21

### Other

- update Cargo.lock dependencies

## [0.4.42](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.41...rff-cli-v0.4.42) - 2026-12-17

### Added

- **Vorbis takes mono, stereo and surround up to 8 channels, at every sample rate.**
- `-b:a` and fractional `-q:a` (such as `-q:a 4.5`) for Vorbis. `-c:a libvorbis` names the
  same encoder.
- The output's extension picks the audio codec for WAV, FLAC, MP3 and Ogg files.
- Tags of the first input go into Ogg output. `-map_metadata -1` leaves them out, and
  `-metadata key=` takes one away.
- 24-bit, 32-bit and 64-bit PCM goes into every audio encoder.

### Fixed

- Vorbis files have the length of their input, and its first 1,024 samples.
- Vorbis copied into an Ogg file with `-c:a copy` can be read. It could not be before.
- Vorbis copied from Ogg to Matroska keeps its timestamps. They were all 0 before.

## [0.4.41](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.40...rff-cli-v0.4.41) - 2026-12-17

### Changed

- **Vorbis `-q:a` now means about what it does in libvorbis, and 3 is the default.** Files
  from the same setting are larger and sound much better: `-q:a 3` gives about 110 kbps
  where it gave about 30. `-q:a -1` is the smallest.

### Improved

- Ogg files are smaller, 12% for Vorbis at `-q:a 3` and 14% for Opus on the clip tested,
  with the same decoded samples.

### Other

- update Cargo.lock dependencies

## [0.4.40](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.39...rff-cli-v0.4.40) - 2026-12-17

### Other

- update Cargo.toml dependencies

## [0.4.39](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.38...rff-cli-v0.4.39) - 2026-12-05

### Other

- update Cargo.lock dependencies

## [0.4.38](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.37...rff-cli-v0.4.38) - 2026-12-05

### Other

- update Cargo.lock dependencies

## [0.4.37](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.36...rff-cli-v0.4.37) - 2026-12-05

### Other

- update Cargo.lock dependencies

## [0.4.36](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.35...rff-cli-v0.4.36) - 2026-12-04

### Other

- update Cargo.lock dependencies

## [0.4.35](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.34...rff-cli-v0.4.35) - 2026-12-04

### Other

- update Cargo.lock dependencies

## [0.4.34](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.33...rff-cli-v0.4.34) - 2026-12-04

### Other

- update Cargo.lock dependencies

## [0.4.33](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.32...rff-cli-v0.4.33) - 2026-12-04

### Other

- update Cargo.lock dependencies

## [0.4.32](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.31...rff-cli-v0.4.32) - 2026-12-03

### Other

- update Cargo.lock dependencies

## [0.4.31](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.30...rff-cli-v0.4.31) - 2026-12-03

### Other

- update Cargo.lock dependencies

## [0.4.30](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.29...rff-cli-v0.4.30) - 2026-12-03

### Other

- update Cargo.lock dependencies

## [0.4.29](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.28...rff-cli-v0.4.29) - 2026-11-29

### Other

- update Cargo.lock dependencies

## [0.4.28](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.27...rff-cli-v0.4.28) - 2026-11-28

### Other

- update Cargo.lock dependencies

## [0.4.27](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.26...rff-cli-v0.4.27) - 2026-11-28

### Other

- update Cargo.lock dependencies

## [0.4.26](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.25...rff-cli-v0.4.26) - 2026-11-28

### Other

- update Cargo.lock dependencies

## [0.4.25](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.24...rff-cli-v0.4.25) - 2026-11-28

### Other

- update Cargo.lock dependencies

## [0.4.24](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.23...rff-cli-v0.4.24) - 2026-11-28

### Other

- update Cargo.lock dependencies

## [0.4.23](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.22...rff-cli-v0.4.23) - 2026-11-27

### Other

- update Cargo.lock dependencies

## [0.4.22](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.21...rff-cli-v0.4.22) - 2026-11-27

### Other

- update Cargo.lock dependencies

## [0.4.21](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.20...rff-cli-v0.4.21) - 2026-11-27

### Other

- update Cargo.lock dependencies

## [0.4.20](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.19...rff-cli-v0.4.20) - 2026-11-26

### Added

- *(exr)* rusty_exr — complete OpenEXR decoder + lossless scanline encoder, rff-codec-exr / rff-format-exr ([#236](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/236))

## [0.4.19](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.18...rff-cli-v0.4.19) - 2026-11-26

### Other

- update Cargo.lock dependencies

## [0.4.18](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.17...rff-cli-v0.4.18) - 2026-11-26

### Other

- update Cargo.lock dependencies

## [0.4.17](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.16...rff-cli-v0.4.17) - 2026-11-25

### Added

- *(rff-cli)* -show_chapters, -map_chapters, -map N:d ([#114](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/114))

## [0.4.16](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.15...rff-cli-v0.4.16) - 2026-11-24

### Fixed

- signal full colour range in AVIF/VP9/H.264; setrange at every bit depth (#213, #214)
- *(cli)* convert RGB to the encoder's pixel format automatically; honour -pix_fmt ([#179](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/179))

## [0.4.15](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.14...rff-cli-v0.4.15) - 2026-11-23

### Other

- update Cargo.toml dependencies

## [0.4.14](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.13...rff-cli-v0.4.14) - 2026-11-22

### Other

- update Cargo.lock dependencies

## [0.4.13](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.12...rff-cli-v0.4.13) - 2026-11-22

### Other

- update Cargo.toml dependencies

## [0.4.12](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.11...rff-cli-v0.4.12) - 2026-11-22

### Other

- update Cargo.lock dependencies

## [0.4.11](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.10...rff-cli-v0.4.11) - 2026-11-22

### Other

- update Cargo.lock dependencies

## [0.4.10](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.9...rff-cli-v0.4.10) - 2026-11-22

### Added

- *(jpeg)* JPEG Multi-Picture Format (MPF) demux and mux

### Other

- Merge pull request #184 from Remade-With-Rust/feat/jpeg-mpf

## [0.4.9](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.8...rff-cli-v0.4.9) - 2026-11-21

### Other

- update Cargo.lock dependencies

## [0.4.8](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.7...rff-cli-v0.4.8) - 2026-11-21

### Other

- update Cargo.lock dependencies

## [0.4.7](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.6...rff-cli-v0.4.7) - 2026-11-21

### Added

- *(avif)* default-on `av1-asm` feature so rff-cli builds without NASM ([#172](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/172))

## [0.4.6](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.5...rff-cli-v0.4.6) - 2026-11-21

### Fixed

- *(packaging)* ship the Apache-2.0 LICENSE text in every published crate

### Other

- Merge pull request #157 from Remade-With-Rust/fix/licenses-alac

## [0.4.5](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.4...rff-cli-v0.4.5) - 2026-11-20

### Other

- update Cargo.lock dependencies

## [0.4.4](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.3...rff-cli-v0.4.4) - 2026-11-19

### Other

- update Cargo.lock dependencies

## [0.4.3](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.2...rff-cli-v0.4.3) - 2026-11-19

### Other

- update Cargo.lock dependencies

## [0.4.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.1...rff-cli-v0.4.2) - 2026-11-19

### Other

- update Cargo.lock dependencies

## [0.4.1](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.4.0...rff-cli-v0.4.1) - 2026-11-18

### Added

- *(mp4)* faststart and caller edit lists ([#114](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/114))

## [0.4.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.16...rff-cli-v0.4.0) - 2026-11-18

### Fixed

- *(cli)* [**breaking**] -vn/-an/-sn/-dn drop streams; unknown -c names are an error (#116, #117)

## [0.3.16](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.15...rff-cli-v0.3.16) - 2026-11-14

### Other

- update Cargo.lock dependencies

## [0.3.15](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.14...rff-cli-v0.3.15) - 2026-11-14

### Other

- update Cargo.lock dependencies

## [0.3.14](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.13...rff-cli-v0.3.14) - 2026-11-13

### Other

- update Cargo.toml dependencies

## [0.3.13](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.12...rff-cli-v0.3.13) - 2026-11-08

### Other

- update Cargo.lock dependencies

## [0.3.12](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.11...rff-cli-v0.3.12) - 2026-11-07

### Other

- update Cargo.lock dependencies

## [0.3.11](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.10...rff-cli-v0.3.11) - 2026-10-29

### Other

- update Cargo.lock dependencies

## [0.3.10](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.9...rff-cli-v0.3.10) - 2026-10-28

### Other

- update Cargo.lock dependencies

## [0.3.9](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.8...rff-cli-v0.3.9) - 2026-10-24

### Other

- update Cargo.lock dependencies

## [0.3.8](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.7...rff-cli-v0.3.8) - 2026-10-24

### Other

- update Cargo.lock dependencies

## [0.3.7](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.6...rff-cli-v0.3.7) - 2026-10-24

### Other

- update Cargo.lock dependencies

## [0.3.6](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.5...rff-cli-v0.3.6) - 2026-10-24

### Other

- update Cargo.lock dependencies

## [0.3.5](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.4...rff-cli-v0.3.5) - 2026-10-24

### Other

- update Cargo.lock dependencies

## [0.3.4](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.3...rff-cli-v0.3.4) - 2026-10-23

### Other

- update Cargo.lock dependencies

## [0.3.3](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.2...rff-cli-v0.3.3) - 2026-10-22

### Other

- update Cargo.lock dependencies

## [0.3.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-cli-v0.3.1...rff-cli-v0.3.2) - 2026-10-17

### Other

- update Cargo.toml dependencies
