//! Probe the NVIDIA encode driver on this machine.
//!
//! ```sh
//! cargo run -p rusty_nvenc --example nvenc_probe
//! ```
//!
//! Prints the newest NVENC API version the installed driver supports, then
//! (on Linux) opens and closes one encode session on a CUDA context. Exits 0
//! when the driver loads, 1 when it does not; a session that fails to open is
//! reported but is not an error of the probe itself.

use std::process::ExitCode;

use rusty_nvenc::{ApiVersion, Driver};

// Project convention: every binary that will carry an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;

fn main() -> ExitCode {
    println!("rusty_nvenc speaks NVENC API {}", ApiVersion::REQUIRED);
    println!("driver library: {}", Driver::default_library());

    let driver = match Driver::load() {
        Ok(driver) => driver,
        Err(e) => {
            println!("driver: not usable: {e}");
            return ExitCode::from(1);
        }
    };
    println!(
        "driver: loaded, maximum supported NVENC API version {}",
        driver.max_supported_version()
    );

    session(&driver);
    ExitCode::SUCCESS
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn session(driver: &Driver) {
    let cuda = match rusty_nvenc::CudaContext::create(0) {
        Ok(cuda) => cuda,
        Err(e) => {
            println!("cuda: no context: {e}");
            return;
        }
    };
    match cuda.device_name() {
        Ok(name) => println!("cuda: context on device 0: {name}"),
        Err(e) => println!("cuda: context on device 0 (name unavailable: {e})"),
    }
    match rusty_nvenc::probe_session(driver, &cuda) {
        Ok(()) => println!("session: opened and closed"),
        Err(e) => println!("session: {e}"),
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn session(_driver: &Driver) {
    println!("session: not probed on this target");
}
