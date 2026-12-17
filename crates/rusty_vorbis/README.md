# rusty_vorbis

[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

**Ogg Vorbis encoding and decoding in pure Rust.** No C, no FFI, no dependencies, and a
permissive license.

- **Fast.** On one core it decodes at about 2,600× real time, twice as fast as symphonia, and
  encodes 1.9–3.5× as fast as libvorbis.
- **Good quality per bit.** Files are about the size of libvorbis's for the same quality, from mono
  speech at 8 kHz to 7.1 surround.
- **Safe on untrusted input.** Damaged packets return an error, never a panic, and headers cannot
  claim unbounded memory.
- **Free to ship.** Vorbis is royalty-free.

```sh
cargo add rusty_vorbis
```

## Encode

```rust
use rusty_vorbis::{quality01_from_vorbis_q, Error, VorbisEncoder, VorbisEncoderConfig};

fn main() -> Result<(), Error> {
    // One second of a 440 Hz tone: stereo, interleaved, in [-1, 1].
    let tone = |i: u32| 0.5 * (std::f32::consts::TAU * 440.0 * (i / 2) as f32 / 44_100.0).sin();
    let pcm: Vec<f32> = (0..2 * 44_100).map(tone).collect();

    let mut enc = VorbisEncoder::new(VorbisEncoderConfig {
        quality: quality01_from_vorbis_q(3.0), // `-q`, from -1 to 10
        ..Default::default()
    });
    enc.push_pcm_f32(&pcm, 2, 44_100)?; // or push_pcm_s16, as often as you like
    enc.finish();

    // Three header packets, then audio, for an Ogg, Matroska or WebM muxer.
    loop {
        match enc.next_packet() {
            Ok(packet) => println!("{} bytes, up to sample {}", packet.data.len(), packet.pts),
            Err(Error::Eof) => return Ok(()),
            Err(e) => return Err(e),
        }
    }
}
```

`-q` means about what it does in libvorbis; `bitrate_bps` aims for an average bitrate instead. Files
decode to exactly the samples that went in.
Up to 8 channels are encoded, in Vorbis order.

## Decode

```rust
use rusty_vorbis::decode::Decoder;

fn decode(headers: [&[u8]; 3], packets: &[Vec<u8>]) -> rusty_vorbis::Result<Vec<f32>> {
    let mut dec = Decoder::new(headers[0], headers[1], headers[2])?;
    let mut buf = vec![0.0f32; dec.max_frames_per_packet() * dec.channels()];
    let mut pcm = Vec::new();
    for p in packets {
        let frames = dec.decode_interleaved(p, &mut buf)?;
        pcm.extend_from_slice(&buf[..frames * dec.channels()]);
    }
    Ok(pcm) // trim the end to the last granule position
}
```

All of Vorbis I, up to 255 channels, within 3e-8 of FFmpeg, with no allocation per packet. Channels
come in Vorbis order: 5.1 is FL C FR RL RR LFE.

## Performance

Speed on one core:

| | Against | Faster by |
|---|---|---:|
| Decode | symphonia 0.5.5 | 1.8–2.5× |
| Decode | lewton 0.10.2 | 4.5–5.1× |
| Decode | FFmpeg 8.0.1 | 2.8–6.2× |
| Encode, `-q 3` | libvorbis | 1.9–3.5× |

Bitrate for the PEAQ score libvorbis has at `-q 3`, as a multiple of its own:

| | 8 kHz | 16 kHz | 32 kHz | 44.1 kHz | 48 kHz | 96 kHz |
|---|---:|---:|---:|---:|---:|---:|
| Mono | 0.98× | 1.03× | 1.00× | 0.95× | 0.96× | 0.98× |
| Stereo | 0.97× | 1.05× | 1.11× | 1.08× | 1.07× | 1.17× |

Surround at 48 kHz takes 0.96–1.08×, depending on the layout. Choose libvorbis where every bit
counts in stereo: nearer to transparent, at its `-q 4`, we need 22% more. Clips and method are in the
[benchmarks](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/docs/benchmarks.md#vorbis).

## Reliability

Every change is compared with lewton and FFmpeg. AVX, AVX2 and NEON are used where the CPU has them;
`default-features = false` selects portable code everywhere. The minimum Rust version is 1.85.

## About Mata Network

<!-- ORG BOILERPLATE — keep identical across repos -->

[Mata Network](https://www.mata.network) builds sovereign, self-hostable
infrastructure. **Remade With Rust** is our open-source home for the
permissively-licensed building blocks that work depends on.

<!-- /ORG BOILERPLATE -->

## License

Apache-2.0, with codebooks from libvorbis under its BSD licence (see
[NOTICE](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_vorbis/NOTICE)).
This is the Vorbis engine of
**[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)**, a pure-Rust rebuild of
FFmpeg.
