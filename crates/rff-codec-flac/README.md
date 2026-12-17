# rff-codec-flac

[![crates.io](https://img.shields.io/crates/v/rff-codec-flac.svg)](https://crates.io/crates/rff-codec-flac)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

FLAC for [remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs):
registers the [`rusty_flac`](https://crates.io/crates/rusty_flac) decoder and
encoder with the codec registry. Pure Rust, no C.

- **Decode:** one FLAC frame per packet, so a long file is never held whole.
  2.6–3.5× the speed of FFmpeg's decoder on CD stereo.
- **Encode:** 1.7–3.6× the speed of FFmpeg's encoder on CD stereo, with files
  within 2% of the size `flac` makes at the same level.

```rust
use rff_codec::CodecRegistry;
use rff_core::{CodecId, Error};

fn main() -> Result<(), Error> {
    let mut codecs = CodecRegistry::new();
    rff_codec_flac::register(&mut codecs);
    let _decoder = codecs.find_decoder(CodecId::Flac)?;
    Ok(())
}
```

To use the codec without the registry, depend on
[`rusty_flac`](https://crates.io/crates/rusty_flac). For command line tools, see
[`rff-cli`](https://crates.io/crates/rff-cli).

## License

Apache-2.0.
