//! Writes and removes a profile for a made-up executable: it changes the
//! driver's settings, so it is ignored by default.
//!
//! `cargo test -p rusty_nvpower --test profile -- --ignored`

#[test]
#[ignore = "writes NVIDIA driver settings"]
fn a_profile_for_one_name_is_written_once_and_removed() {
    let exe = std::env::temp_dir().join(format!("rusty_nvpower_test_{}.exe", std::process::id()));
    let other = exe.with_file_name("rusty_nvpower_test_other.exe");
    let same_name_elsewhere = std::path::Path::new("D:/elsewhere").join(exe.file_name().unwrap());
    assert_eq!(rusty_nvpower::status_for(&exe), Ok(None));
    assert_eq!(
        rusty_nvpower::apply_for(&exe),
        Ok(rusty_nvpower::Outcome::Applied)
    );
    assert_eq!(
        rusty_nvpower::status_for(&exe),
        Ok(Some(rusty_nvpower::PowerMode::PreferMaximum))
    );
    assert_eq!(
        rusty_nvpower::apply_for(&exe),
        Ok(rusty_nvpower::Outcome::AlreadySet)
    );
    assert_eq!(
        rusty_nvpower::status_for(&other),
        Ok(None),
        "another name is not touched"
    );
    assert_eq!(
        rusty_nvpower::status_for(&same_name_elsewhere),
        Ok(Some(rusty_nvpower::PowerMode::PreferMaximum)),
        "keyed by the file name"
    );
    assert_eq!(rusty_nvpower::remove_for(&exe), Ok(true));
    assert_eq!(rusty_nvpower::status_for(&exe), Ok(None));
    assert_eq!(rusty_nvpower::remove_for(&exe), Ok(false));
}

#[test]
fn the_environment_switch_turns_it_off() {
    std::env::set_var("RUSTY_NVPOWER", "off");
    assert_eq!(
        rusty_nvpower::prefer_max_performance(),
        Ok(rusty_nvpower::Outcome::OptedOut)
    );
}
