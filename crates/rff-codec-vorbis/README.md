# rff-codec-vorbis

[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

**Vorbis for [remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs).**
This crate connects the pure-Rust [`rusty_vorbis`](https://crates.io/crates/rusty_vorbis)
engine to the rff codec registry. No C, no FFI, royalty-free.

- **Decode:** at about 2,600× real time on one core, with FFmpeg's channel
  order, frame counts and end trimming.
- **Encode:** mono and stereo, `-q:a -1` to `-q:a 10` on libvorbis's scale or `-b:a 96k`, 1.9–3.5× as fast as
  libvorbis per core at about the same size and quality.

[`rusty_vorbis`](https://crates.io/crates/rusty_vorbis) has the benchmarks and how they
were made.

## Which crate do I need?

| You want | Use |
|---|---|
| The command line | [`rff-cli`](https://crates.io/crates/rff-cli) |
| The whole media engine as a library | [`remade-ffmpeg`](https://crates.io/crates/remade-ffmpeg) |
| Only Vorbis | [`rusty_vorbis`](https://crates.io/crates/rusty_vorbis) |
| Vorbis in your own rff registry | this crate |

## Usage

```rust
use rff_codec::CodecRegistry;
use rff_core::{CodecId, Error};

fn main() -> Result<(), Error> {
    let mut codecs = CodecRegistry::new();
    rff_codec_vorbis::register(&mut codecs);

    // Now reachable by id or by FFmpeg-style name.
    let _decoder = codecs.find_decoder(CodecId::Vorbis)?;
    let codec = codecs.by_id(CodecId::Vorbis).expect("just registered");
    println!("{} — decode: {}, encode: {}", codec.long_name, codec.can_decode(), codec.can_encode());
    Ok(())
}
```

## About Mata Network

<!-- ORG BOILERPLATE — keep identical across repos -->

[Mata Network](https://www.mata.network) builds sovereign, self-hostable
infrastructure. **Remade With Rust** is our open-source home for the
permissively-licensed building blocks that work depends on.

<!-- /ORG BOILERPLATE -->

## License

Apache-2.0. See the workspace
[LICENSE](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE).
