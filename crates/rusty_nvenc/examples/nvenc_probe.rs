//! Probe the NVIDIA encode driver on this machine.
//!
//! ```sh
//! cargo run -p rusty_nvenc --example nvenc_probe            # summary
//! cargo run -p rusty_nvenc --example nvenc_probe -- --all   # every capability value
//! ```
//!
//! Prints the newest NVENC API version the installed driver supports, then
//! (on Linux) opens an encode session on a CUDA context and prints what the
//! GPU's encoder can do, per codec. Exits 0 when the driver loads, 1 when it
//! does not; a session that fails to open is reported but is not an error of
//! the probe itself.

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

    session(driver, std::env::args().any(|a| a == "--all"));
    ExitCode::SUCCESS
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn session(driver: Driver, all: bool) {
    use std::sync::Arc;

    use rusty_nvenc::{Codec, CudaContext, Session};

    let cuda = match CudaContext::create(0) {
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
    // The newest version the crate speaks that the driver has: only then does
    // the driver answer for the capabilities the newer versions added.
    let api = [ApiVersion::V13_0, ApiVersion::V12_2]
        .into_iter()
        .find(|v| *v <= driver.max_supported_version())
        .unwrap_or(ApiVersion::REQUIRED);
    let session = match Session::open_with_api(Arc::new(driver), Arc::new(cuda), api) {
        Ok(session) => session,
        Err(e) => {
            println!("session: {e}");
            return;
        }
    };
    println!("session: opened at API {}", session.api_version());

    let codecs = match session.codecs() {
        Ok(codecs) => codecs,
        Err(e) => {
            println!("codecs: {e}");
            return;
        }
    };
    let names: Vec<_> = codecs.iter().map(|c| c.name()).collect();
    println!("codecs: {}", names.join(" "));

    for &codec in Codec::ALL {
        if !codecs.contains(&codec) {
            println!("\n[{codec}] not supported by this GPU");
            continue;
        }
        let caps = match session.capabilities(codec) {
            Ok(caps) => caps,
            Err(e) => {
                println!("\n[{codec}] {e}");
                continue;
            }
        };
        let list = |items: Vec<String>| items.join(" ");
        println!("\n[{codec}]");
        println!(
            "  profiles:      {}",
            list(caps.profiles.iter().map(|p| format!("{p:?}")).collect())
        );
        println!(
            "  presets:       {}",
            list(caps.presets.iter().map(ToString::to_string).collect())
        );
        println!(
            "  input formats: {}",
            list(caps.input_formats.iter().map(ToString::to_string).collect())
        );
        if !caps.unknown_guids.is_empty() {
            println!("  GUIDs newer than API 12.1: {}", caps.unknown_guids.len());
        }
        println!(
            "  size:          {}x{} to {}x{}",
            caps.min_width(),
            caps.min_height(),
            caps.max_width(),
            caps.max_height()
        );
        println!("  max B-frames:  {}", caps.max_b_frames());
        let yes = |b: bool| if b { "yes" } else { "no" };
        println!("  10-bit:        {}", yes(caps.supports_10bit()));
        println!("  4:4:4:         {}", yes(caps.supports_yuv444()));
        println!("  lossless:      {}", yes(caps.supports_lossless()));
        println!("  lookahead:     {}", yes(caps.supports_lookahead()));
        println!("    max level:   {}", caps.max_lookahead_level());
        println!(
            "  temporal filter: {}",
            yes(caps.supports_temporal_filter())
        );
        println!("  temporal AQ:   {}", yes(caps.supports_temporal_aq()));
        println!(
            "  weighted pred: {}",
            yes(caps.supports_weighted_prediction())
        );
        println!(
            "  B as ref:      {}",
            yes(caps.supports_b_frames_as_reference())
        );
        println!("  interlaced:    {}", yes(caps.supports_field_encoding()));
        println!("  engines:       {}", caps.encoder_engines());
        if all {
            for (name, value) in caps.iter() {
                println!("  cap {name} = {value}");
            }
        }
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn session(_driver: Driver, _all: bool) {
    println!("session: not probed on this target");
}
