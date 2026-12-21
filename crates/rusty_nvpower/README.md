# rusty_nvpower

Keeps an NVIDIA GPU at full clocks while your program runs.

At a light, steady load, such as a video encoder at 30 or 60 frames a second, the NVIDIA driver drops
the GPU to its low-power states within seconds, and every frame takes several times longer.
`prefer_max_performance()` sets the driver's "prefer maximum performance" power mode for the
running executable, as the NVIDIA control panel would:

```rust,no_run
fn main() {
    // First thing in main: the crate runs a copy of this program to do the
    // driver work, and that copy stops here.
    rusty_nvpower::run_helper_if_asked();

    match rusty_nvpower::prefer_max_performance() {
        Ok(outcome) => println!("GPU power mode: {outcome:?}"),
        Err(e) => println!("GPU power mode not set: {e}"),
    }
    // ... open the encoder after this ...
}
```

**Why a copy of the program does the work.** Loading NVIDIA's NVAPI library into a process makes
the driver move that process to the NVIDIA GPU. On a laptop with two GPUs that changes the
program's default graphics adapter, and a desktop capture of a screen wired to the other GPU then
fails with `DXGI_ERROR_UNSUPPORTED`. Measured on an RTX 4060 laptop with an Intel GPU: a process
that only read the setting got the NVIDIA GPU as its default adapter; the same program without
NVAPI got the Intel one, with or without the profile in place. So the work happens in a short-lived
copy of the program, which stops in `run_helper_if_asked()` before anything else runs. Without
that call the crate refuses (`Error::NoHelper`) rather than start a copy of your program.

Measured on an RTX 4060 Laptop, driver 616.64, encoding 2560x1600 H.264 with NVENC at 30 fps:

| Power mode | Per frame, after the first seconds | GPU clock | GPU power |
|---|---|---|---|
| Driver default | 11.8 ms | 210 MHz | 4.9 W |
| Prefer maximum performance | 2.8 ms | 2,340 MHz | 19.7 W |

What to know:

- **`remove()` takes out only what this crate wrote**, also after a crash: the next start reports
  `Outcome::Resumed`, and `remove()` cleans up. A power mode the user chose stays.
- **It persists** in the driver's profiles for this executable's file name, after the program
  exits; every program of that name gets it. (NVIDIA recommends keying by full path, but on driver
  616.64 a full-path profile did not change the power state; the file name did.) `remove()` takes it out; call it from your uninstaller.
- **Set it before the program creates its first GPU device.** The driver reads the power mode when a
  Direct3D 11 device (or a CUDA context) is created: a profile written after the device existed was
  not held, even for an encoder opened later on that device (11.7-17 ms against 4.5 ms per frame,
  2560x1600 H.264 at 30 fps). Call it at startup, before any Direct3D device, capture devices
  included. Removing it takes effect within seconds. Per session works too, if every device on the
  NVIDIA GPU is closed first and new ones are made after applying (measured: 5.0-5.7 ms held; with an
  old device left open, 10-18 ms).
- **Mains power only.** On battery it does nothing and removes nothing (`Outcome::OnBattery`).
- **The user's choice wins.** A power mode set for this program in the NVIDIA control panel stays.
- **Never fatal**: everything returns a `Result` for a log line, and no NVIDIA driver is
  `Outcome::Unsupported`. Windows x86-64 only; elsewhere it does nothing.
- **Support switch:** `RUSTY_NVPOWER=off` in the environment.
- **No administrator rights** are needed.

No dependencies: NVAPI (`nvapi64.dll`, from System32) is loaded at run time. The function IDs and
layouts come from NVIDIA's MIT-licensed headers (github.com/NVIDIA/nvapi), and the layouts are
checked against them at compile time.
