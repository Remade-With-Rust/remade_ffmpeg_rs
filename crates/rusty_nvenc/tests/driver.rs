//! The loader through the public API only.
//!
//! The first tests need no GPU and run everywhere, CI included. The hardware
//! tests are `#[ignore]`d: run them on a machine with an NVIDIA GPU with
//!
//! ```sh
//! cargo test -p rusty_nvenc --test driver -- --ignored --nocapture
//! ```

use rusty_nvenc::{Driver, Error};

/// Pointing the loader at a library that does not exist returns a typed
/// error and does not panic: `NoDriver` where a loader exists, `Unsupported`
/// where NVENC cannot work at all.
#[test]
fn missing_driver_is_a_typed_error() {
    let name = "librusty-nvenc-absent.so.1";
    // SAFETY: no library of this name exists, so nothing is loaded or run.
    let result = unsafe { Driver::load_from(name) };
    let err = result.expect_err("a library that does not exist cannot load");
    if cfg!(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )) {
        assert!(
            matches!(&err, Error::NoDriver { library, .. } if library == name),
            "expected NoDriver, got {err:?}"
        );
        assert!(err.to_string().contains(name), "{err}");
    } else {
        assert!(
            matches!(err, Error::Unsupported { .. }),
            "expected Unsupported, got {err:?}"
        );
    }
}

/// Where NVENC cannot work, `Driver::load` says so instead of failing in
/// some other way.
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
#[test]
fn load_is_unsupported_on_this_target() {
    let err = Driver::load().expect_err("no loader on this target");
    assert!(matches!(err, Error::Unsupported { .. }), "{err:?}");
}

/// The encoder type exists on every target. Where NVENC cannot work, a
/// valid configuration is refused as unsupported and an invalid one as
/// invalid: the configuration is checked first, as on a real machine.
#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
#[test]
fn encoder_is_unsupported_on_this_target() {
    use rusty_nvenc::{Config, Encoder};
    let err = Encoder::new(&Config::h264(1280, 720)).expect_err("no encoder on this target");
    assert!(matches!(err, Error::Unsupported { .. }), "{err:?}");
    let err = Encoder::new(&Config::h264(1281, 720)).expect_err("odd width");
    assert!(matches!(err, Error::InvalidConfig { .. }), "{err:?}");
}

/// An invalid configuration is refused before any driver or GPU is touched,
/// so this runs everywhere.
#[test]
fn an_invalid_config_is_refused_without_a_gpu() {
    use rusty_nvenc::{Config, Encoder, RateControl};
    let mut config = Config::h264(1280, 720);
    config.rate_control = RateControl::const_qp(52);
    let err = Encoder::new(&config).expect_err("QP 52 does not exist");
    assert!(matches!(err, Error::InvalidConfig { .. }), "{err:?}");
}

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
mod hardware {
    use rusty_nvenc::{probe_session, ApiVersion, CudaContext, Driver};

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn driver_loads_and_reports_its_version() {
        let driver = Driver::load().expect("NVIDIA encode driver");
        let max = driver.max_supported_version();
        println!("maximum supported NVENC API version: {max}");
        assert!(max >= ApiVersion::REQUIRED);
        assert_eq!(driver.library_name(), Driver::default_library());
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn session_opens_and_closes() {
        let driver = Driver::load().expect("NVIDIA encode driver");
        let cuda = CudaContext::create(0).expect("CUDA context on GPU 0");
        println!("device: {}", cuda.device_name().expect("device name"));
        probe_session(&driver, &cuda).expect("encode session");
    }

    /// Loading and unloading the driver repeatedly must keep working: the
    /// library is closed on drop and reopened cleanly.
    #[test]
    #[ignore = "needs an NVIDIA GPU and driver"]
    fn driver_reloads() {
        for _ in 0..20 {
            let driver = Driver::load().expect("NVIDIA encode driver");
            assert!(driver.max_supported_version() >= ApiVersion::REQUIRED);
        }
    }
}
