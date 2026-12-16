# rusty_vorbis

[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

**Ogg Vorbis encoding and decoding in pure Rust.** No C, no FFI, no
dependencies, and a permissive license.

- **Decodes at about 2,600× real time on one core**, about twice as fast as
  symphonia and nearly five times as fast as lewton.
- **The first permissively licensed Vorbis encoder in Rust.** At matched quality
  on music it encodes about twice as fast as libvorbis.
- **Safe on untrusted input.** Damaged packets return an error, never a panic,
  and headers cannot claim unbounded memory.
- **Free to ship.** Apache-2.0, and Vorbis itself is royalty-free.

```sh
cargo add rusty_vorbis
```

## Performance

The corpus is four 60-second stereo clips at 44.1 kHz: guitar, piano, vocals and
applause.

### Decode

One core, files made by libvorbis:

| Speed against | `-q 3` | `-q 5` | `-q 8` |
|---|---:|---:|---:|
| symphonia 0.5.5 | 2.0–2.5× | 1.8–2.4× | 1.8–2.4× |
| lewton 0.10.2 | 4.7–5.1× | 4.7–5.0× | 4.5–4.9× |
| FFmpeg 8.0.1 | 3.1–6.2× | 2.8–5.2× | 2.9–4.9× |
| **Times real time** | **2,400–3,800×** | **2,000–3,400×** | **1,400–3,200×** |

### Encode

One core against libvorbis at `-q 3`, with our `-q` set so that the PEAQ score is
about equal or better:

| Clip | Speed against libvorbis | Times real time | Bitrate, ours / libvorbis |
|---|---:|---:|---:|
| Guitar | **2.1×** | 127× | 202 / 117 kbps |
| Piano | **2.2×** | 168× | 159 / 96 kbps |
| Vocals | **2.2×** | 143× | 113 / 88 kbps |

With more cores the encoder works on many blocks at once; libvorbis uses one core
per stream.

**When to choose libvorbis instead:** it still gives better quality per bit. We
need 1.3–1.7× its bitrate for the same score on music. Dense noise is harder:
on applause our highest setting does not reach libvorbis at `-q 3`. Our `-q` values
also produce much smaller files than libvorbis's, so choose them by ear or by
bitrate. For music at PEAQ scores near transparent, use `-q 8` to `-q 10`.

<details>
<summary>How this was measured</summary>

All runs were pinned to the same core, with the programs interleaved. Decoding was
timed in-process on packets read beforehand, over 24 rounds; ours was faster than
symphonia and lewton in all 24 of every cell, and two runs of our own decoder
agreed within 4%. FFmpeg was timed as a process, less its time to copy the stream
without decoding, over 9 rounds. Encoding was timed over 15 rounds, with
libvorbis run through FFmpeg and FFmpeg's own input and output subtracted.
Quality is PEAQ, averaged over both channels of a 10-second excerpt. System: WSL 2,
December 2026.

</details>

## Encode

```rust
use rusty_vorbis::{Error, VorbisEncoder, VorbisEncoderConfig, quality01_from_vorbis_q};

fn main() -> Result<(), Error> {
    // 2 s of a 440 Hz sine, stereo 44.1 kHz, interleaved f32 in [-1, 1].
    let sr = 44_100u32;
    let pcm: Vec<f32> = (0..2 * sr)
        .flat_map(|i| {
            let s = 0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin();
            [s, s] // L, R
        })
        .collect();

    let mut enc = VorbisEncoder::new(VorbisEncoderConfig {
        quality: quality01_from_vorbis_q(4.0), // the Vorbis `-q:a` scale, −1..=10
        ..VorbisEncoderConfig::default()
    });
    enc.push_pcm_f32(&pcm, 2, sr)?; // also: push_pcm_s16 for i16 input
    enc.finish(); // all blocks encode in parallel across cores on the next pull

    // The first three packets are the ident/comment/setup headers; the rest are
    // audio packets with granule pts — hand them to an Ogg muxer in this order.
    let mut packets = Vec::new();
    loop {
        match enc.next_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break, // flushed and fully drained
            Err(e) => return Err(e),
        }
    }
    println!("{} packets ({} headers + audio)", packets.len(), 3);
    Ok(())
}
```

Feed samples with `push_pcm_f32` or `push_pcm_s16`, then pull packets.
`Err(Error::Again)` asks for more input, and `Err(Error::Eof)` means everything has
been delivered.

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
    Ok(pcm) // trim the end to the final granule position (the container's job)
}
```

The decoder works on packets, so it fits any container. It allocates nothing per
packet.

- **Coverage:** all of Vorbis I, up to 255 channels: both floor types, all three
  residue formats, channel coupling and block switching.
- **Accuracy:** within 3e-8 of FFmpeg on a libvorbis corpus from `-q 0` to `-q 10`,
  1 to 8 channels and 8 to 96 kHz.
- **Channel order:** Vorbis order, so 5.1 is FL C FR RL RR LFE.
- **First packet:** it yields no samples; it only primes the overlap.
- **End of stream:** trim to the final granule position, counting packets with
  `packet_blocksize`.

## Reliability

- **Checked against two other decoders.** Every change is compared with lewton and
  FFmpeg, on real files and on 300 generated streams that use features libvorbis
  never emits.
- **Optimised without changing output.** Each speed-up has to reproduce the bits of
  the code it replaces, on valid, truncated and corrupted packets.
- **Portable.** AVX and AVX2 are picked at run time on x86-64, and aarch64 has a NEON
  transform. Every other target runs the portable code; `default-features = false`
  selects it everywhere. The minimum Rust version is 1.85.

## Part of Remade With Rust

`rusty_vorbis` is the Vorbis engine of
**[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)**, a
pure-Rust rebuild of FFmpeg with the same command line. More codecs and tools are at
**[github.com/remade-with-rust](https://github.com/remade-with-rust)**.

## About Mata Network

<!-- ORG BOILERPLATE — keep identical across repos -->

[Mata Network](https://www.mata.network) builds sovereign, self-hostable
infrastructure. **Remade With Rust** is our open-source home for the
permissively-licensed building blocks that work depends on.

<!-- /ORG BOILERPLATE -->

## License

Apache-2.0. See the workspace
[LICENSE](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE).
