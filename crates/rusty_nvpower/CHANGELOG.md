# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-20

First release. Keeps an NVIDIA GPU at full clocks while a program runs, through the
driver's per-application "prefer maximum performance" power mode.

- `prefer_max_performance()`, `status()`, `remove()` for the running program, done in a
  copy of it (`run_helper_if_asked()` first in `main`), because loading NVAPI moves a
  process to the NVIDIA GPU and breaks screen capture on laptops with two GPUs.
- `apply_for`, `status_for`, `remove_for` for installers.
- Keyed by the executable's file name; mains power only; the user's own choice is never
  changed or removed; ownership is recorded in the driver, so a crash is cleaned up
  (`Outcome::Resumed`).
- Measured (RTX 4060 Laptop, driver 616.64, 2560x1600 H.264 at 30 fps with NVENC):
  11.8 ms per frame at the driver's default, 2.8 ms with the setting, for about 15 W more.
