//! What a start costs: opens a session on a shared driver and context, starts
//! the encoder and closes it again, over and over, and times the start.
//!
//! ```sh
//! cargo run --release -p rusty_nvenc --example nvenc_start -- [starts per codec, default 40]
//! ```
//!
//! It uses nothing newer than rusty_nvenc 0.7.1, so the same file built in two
//! checkouts compares them: run the two binaries in turn (A B B A), more than
//! once. The codecs alternate inside a run. With `--features stage-timing`
//! (newer checkouts) the driver calls of the start are counted too.

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
))]
fn main() -> Result<(), rusty_nvenc::Error> {
    use rusty_nvenc::{Codec, Config, CudaContext, Driver, Encoder, Session};
    use std::sync::Arc;
    use std::time::Instant;

    let starts: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(40);
    let driver = Arc::new(Driver::load()?);
    let cuda = Arc::new(CudaContext::create(0)?);
    let mut ms = vec![Vec::new(); Codec::ALL.len()];
    for round in 0..=starts {
        for (codec, ms) in Codec::ALL.iter().zip(&mut ms) {
            let mut c = match codec {
                Codec::H264 => Config::h264(1920, 1080),
                Codec::Hevc => Config::hevc(1920, 1080),
                _ => Config::av1(1920, 1080),
            };
            c.b_frames = Some(0);
            c.output_delay = Some(0);
            let session = Session::open(driver.clone(), cuda.clone())?;
            #[cfg(feature = "stage-timing")]
            rusty_nvenc::probe::reset();
            let start = Instant::now();
            let encoder = Encoder::with_session(session, &c)?;
            let took = start.elapsed().as_secs_f64() * 1e3;
            #[cfg(feature = "stage-timing")]
            if round == 0 {
                for (name, calls, nanos) in rusty_nvenc::probe::snapshot() {
                    if name == "start" {
                        println!("{codec}: {calls} start calls, {} us", nanos / 1000);
                    }
                }
            }
            drop(encoder);
            // The first round warms the driver up.
            if round > 0 {
                ms.push(took);
            }
        }
    }
    for (codec, ms) in Codec::ALL.iter().zip(&mut ms) {
        ms.sort_by(f64::total_cmp);
        println!(
            "{codec}: {} starts, with_session ms: min {:.3} p50 {:.3} p90 {:.3}",
            ms.len(),
            ms[0],
            ms[ms.len() / 2],
            ms[ms.len() * 9 / 10]
        );
    }
    Ok(())
}

#[cfg(not(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "windows")
)))]
fn main() {
    println!("NVENC runs on Linux and Windows x86-64 only");
}

// Project convention: every binary that carries an encoder runs under
// rusty_alloc. The library never sets an allocator.
#[global_allocator]
static GLOBAL_ALLOC: rusty_alloc_api::RustyAlloc = rusty_alloc_api::RustyAlloc;
