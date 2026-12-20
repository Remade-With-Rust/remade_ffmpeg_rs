# rusty_nvpower

Keeps an NVIDIA GPU at full clocks while your program runs.

At a light, steady load, such as a video encoder at 30 or 60 frames a second, the NVIDIA driver drops
the GPU to its low-power states within seconds, and every frame takes several times longer.
`prefer_max_performance()` sets the driver's "prefer maximum performance" power mode for the
running executable, as the NVIDIA control panel would:

```rust,no_run
match rusty_nvpower::prefer_max_performance() {
    Ok(outcome) => println!("GPU power mode: {outcome:?}"),
    Err(e) => println!("GPU power mode not set: {e}"),
}
```

Measured on an RTX 4060 Laptop, driver 616.64, encoding 2560x1600 H.264 with NVENC at 30 fps:

| Power mode | Per frame, after the first seconds | GPU clock | GPU power |
|---|---|---|---|
| Driver default | 11.8 ms | 210 MHz | 4.9 W |
| Prefer maximum performance | 2.8 ms | 2,340 MHz | 19.7 W |

What to know:

- **Remove only what you applied.** Call `remove()` only when `prefer_max_performance()` returned
  `Outcome::Applied`: the driver does not record who set a value, so `remove()` would also take out
  a "prefer maximum performance" the user chose (which apply reports as `AlreadySet`).
- **It persists** in the driver's profiles for this executable's file name, after the program
  exits; every program of that name gets it. (NVIDIA recommends keying by full path, but on driver
  616.64 a full-path profile did not change the power state; the file name did.) `remove()` takes it out; call it from your uninstaller.
- **It takes effect at launch.** Call it at startup, before the first encoder or decoder session.
- **Mains power only.** On battery it does nothing and removes nothing (`Outcome::OnBattery`).
- **The user's choice wins.** A power mode set for this program in the NVIDIA control panel stays.
- **Never fatal**: everything returns a `Result` for a log line, and no NVIDIA driver is
  `Outcome::Unsupported`. Windows x86-64 only; elsewhere it does nothing.
- **Support switch:** `RUSTY_NVPOWER=off` in the environment.
- **No administrator rights** are needed.

No dependencies: NVAPI (`nvapi64.dll`, from System32) is loaded at run time. The function IDs and
layouts come from NVIDIA's MIT-licensed headers (github.com/NVIDIA/nvapi), and the layouts are
checked against them at compile time.
