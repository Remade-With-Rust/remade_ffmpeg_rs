# rff-codec-vp9

[![crates.io](https://img.shields.io/crates/v/rff-codec-vp9.svg)](https://crates.io/crates/rff-codec-vp9)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

VP9 for [remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs):
registers the [`rusty_vp9`](https://crates.io/crates/rusty_vp9) decoder and
encoder with the codec registry. Pure Rust, no C.

- **Decode:** profiles 0–3 at 8, 10 and 12 bits, bit-exact on all 314 test
  vectors in libvpx's list.
- **Encode:** constant quality, target bitrate and two-pass, with alt-ref
  lookahead and speed presets.

```rust
use rff_codec::CodecRegistry;
use rff_core::{CodecId, Error};

fn main() -> Result<(), Error> {
    let mut codecs = CodecRegistry::new();
    rff_codec_vp9::register(&mut codecs);
    let _decoder = codecs.find_decoder(CodecId::Vp9)?;
    Ok(())
}
```

To use the codec without the registry, depend on
[`rusty_vp9`](https://crates.io/crates/rusty_vp9). For command line tools, see
[`rff-cli`](https://crates.io/crates/rff-cli).

## License

Apache-2.0.
