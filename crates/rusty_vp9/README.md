# rusty_vp9

[![crates.io](https://img.shields.io/crates/v/rusty_vp9.svg)](https://crates.io/crates/rusty_vp9)
[![docs.rs](https://img.shields.io/docsrs/rusty_vp9)](https://docs.rs/rusty_vp9)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

VP9 video decoding and encoding in pure Rust. No C, no build script, no
dependencies.

- **Conformant decoder.** Bit-exact on all 314 vectors in libvpx's test list:
  profiles 0–3, 8, 10 and 12 bits, every chroma subsampling.
- **Full encoder.** Constant quality or target bitrate, two-pass, alt-ref
  lookahead, keyframe interval, tile threads and seven speed presets.
- **Safe on untrusted input.** CI decodes 50,000 malformed streams on every
  run; a damaged one returns an error.
- **AVX2 kernels, chosen at run time**, with NEON motion compensation on ARM
  and portable code everywhere else.

```toml
[dependencies]
rusty_vp9 = "0.4"
```

## Decode

Push packets, pull frames. `Error::Again` asks for more input.

```rust
use rusty_vp9::{Error, Vp9Decoder};

fn decode(packets: &[Vec<u8>]) -> Result<(), Error> {
    let mut dec = Vp9Decoder::new();
    for (i, packet) in packets.iter().enumerate() {
        dec.push(packet, Some(i as i64))?;
        loop {
            match dec.next_frame() {
                // `planes` are Y, U, V; `strides` are in bytes.
                Ok(f) => println!("{}x{}, {} bit", f.width, f.height, f.bit_depth),
                Err(Error::Again) => break,
                Err(e) => return Err(e),
            }
        }
    }
    Ok(())
}
```

## Encode

8-bit 4:2:0 in, packets for an IVF, WebM or MP4 muxer out.

```rust
use rusty_vp9::{Error, Vp9Encoder, Vp9EncoderConfig};

fn encode(frames: &[[Vec<u8>; 3]], w: u32, h: u32) -> Result<Vec<Vec<u8>>, Error> {
    let mut enc = Vp9Encoder::default();
    enc.configure(&Vp9EncoderConfig {
        crf: Some(32),                // or `bitrate_bps`
        speed: Some(3),               // 0 is best quality, 6 is fastest
        keyframe_interval: Some(120),
        ..Default::default()
    })?;
    let chroma = w.div_ceil(2) as usize;
    let mut packets = Vec::new();
    for [y, u, v] in frames {
        enc.push_frame([y, u, v], [w as usize, chroma, chroma], w, h)?;
        while let Ok(packet) = enc.next_packet() {
            packets.push(packet.data);
        }
    }
    enc.flush();
    while let Ok(packet) = enc.next_packet() {
        packets.push(packet.data);
    }
    Ok(packets)
}
```

## Performance

One thread, pinned, on an i7-14650HX, against FFmpeg 8.0.1 (best of 7
interleaved runs).

**Decode**, in milliseconds per frame, against FFmpeg's native VP9 decoder and
its hand-written assembly:

| Stream | rusty_vp9 | FFmpeg | Relative speed |
|---|---:|---:|---:|
| CIF, high bitrate | 2.53 | 2.81 | 1.11× |
| CIF | 0.48 | 0.49 | 1.02× |
| 4CIF | 1.63 | 1.45 | 0.89× |
| 720p | 4.62 | 3.95 | 0.86× |
| 1080p | 18.0 | 15.1 | 0.84× |
| 1080p, 10-bit | 23.7 | 19.3 | 0.82× |
| 1080p, low bitrate | 6.47 | 3.49 | 0.54× |

**Encode**, against libvpx over eight clips from CIF to 720p, with the same
16-frame lookahead:

| Preset | libvpx preset | Relative speed | Bitrate at equal PSNR |
|---|---|---:|---:|
| `speed: 3` | `-cpu-used 2` | 0.73× | +41% |
| `speed: 6` | `-cpu-used 4` | 1.05× | +68% |

libvpx remains the better choice where bitrate matters most. Choose this
encoder for a pure-Rust build with no dependencies.

Version 0.4 decodes 1.14–1.40× and encodes 1.11–1.27× as fast as 0.3.
[Benchmarks](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/docs/benchmarks.md#vp9)
has every clip.

## Features

`env-tuning` reads the `VP9_*` experiment switches from the environment. It is
off by default, so a stray variable cannot change what your application writes.

## Related

`rusty_vp9` is the VP9 engine of
[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs), an
Apache-2.0 media toolkit with `ffmpeg`- and `ffprobe`-compatible command line
tools. It is part of [Remade With Rust](https://github.com/remade-with-rust) by
[Mata Network](https://www.mata.network).

## License

Apache-2.0.
