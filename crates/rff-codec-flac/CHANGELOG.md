# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.17](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-flac-v0.9.16...rff-codec-flac-v0.9.17) - 2026-12-30

### Other

- update Cargo.toml dependencies

## [0.9.10](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-flac-v0.9.9...rff-codec-flac-v0.9.10) - 2026-12-17

### Other

- FLAC 0.6 in the READMEs

## [0.7.0](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-flac-v0.6.3...rff-codec-flac-v0.7.0) - 2026-11-21

### Fixed

- *(packaging)* ship the Apache-2.0 LICENSE text in every published crate

## [0.6.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-flac-v0.6.1...rff-codec-flac-v0.6.2) - 2026-11-19

### Fixed

- *(flac)* a damaged frame no longer takes the frames after it with it (#125 phase E)

### Other

- keep each file's line endings as on main

## [0.4.2](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/compare/rff-codec-flac-v0.4.1...rff-codec-flac-v0.4.2) - 2026-10-24

### Other

- rusty_flac `FrameDecoder` + rff-codec-flac decodes frame packets through it
