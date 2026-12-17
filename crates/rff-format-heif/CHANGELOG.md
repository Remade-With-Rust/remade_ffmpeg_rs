# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.10](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-heif-v0.9.9...rff-format-heif-v0.9.10) - 2026-12-17

### Other

- update Cargo.toml dependencies

## [0.9.8](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-heif-v0.9.7...rff-format-heif-v0.9.8) - 2026-11-28

### Added

- *(heif)* decode 4:2:2 and 4:4:4 HEIC/HEIF (sync rusty_h265 range extensions) ([#262](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/262))

## [0.9.5](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-heif-v0.9.4...rff-format-heif-v0.9.5) - 2026-11-27

### Added

- *(rff-format-heif)* decode monochrome-coded alpha (sync rusty_h265 4:0:0) ([#246](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/246))

## [0.9.3](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-heif-v0.9.2...rff-format-heif-v0.9.3) - 2026-11-26

### Other

- *(heif)* passes 1-4 — SIMD twins, kernel tuning, copy removal, findings ([#237](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/237))
- *(h265)* track rusty_h265 0.7.3; drop the HEIF profile-4 test skip ([#234](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/234))

## [0.9.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-format-heif-v0.9.1...rff-format-heif-v0.9.2) - 2026-11-26

### Added

- *(heif)* HEIF/HEIC still-image decode (rff-format-heif) ([#233](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/pull/233))

### Added

- HEIF/HEIC still-image decoding: `hvc1` primary images, `grid` (tiles decoded
  in parallel, cropped to the output size), `iden`, `pred`-coded items;
  `clap`/`irot`/`imir` in `ipma` order; alpha (`auxl` + `prem`); `colr` nclx
  (VUI fallback) and ICC; Exif and XMP; depth maps and thumbnails; an rff
  demuxer (`heic`, `heif`, `hif`). (#137)
