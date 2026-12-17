# rusty_vorbis

[![Remade With Rust](https://img.shields.io/badge/Remade%20With-Rust-000?logo=rust&logoColor=fff)](https://github.com/remade-with-rust)
[![By Mata Network](https://img.shields.io/badge/by-Mata%20Network-5b2be0)](https://www.mata.network)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE)

**Ogg Vorbis encoding and decoding in pure Rust.** No C, no FFI, no
dependencies, and a permissive license.

- **Decodes at about 2,600× real time on one core**, about twice as fast as
  symphonia and nearly five times as fast as lewton.
- **The first permissively licensed Vorbis encoder in Rust.** It encodes 1.9–3.5× as
  fast as libvorbis on one core, at about the same size and quality.
- **Safe on untrusted input.** Damaged packets return an error, never a panic,
  and headers cannot claim unbounded memory.
- **Free to ship.** Apache-2.0, and Vorbis itself is royalty-free.

```sh
cargo add rusty_vorbis
```

## Performance

### Decode

One core, on four 60-second stereo files made by libvorbis:

| Speed against | `-q 3` | `-q 5` | `-q 8` |
|---|---:|---:|---:|
| symphonia 0.5.5 | 2.0–2.5× | 1.8–2.4× | 1.8–2.4× |
| lewton 0.10.2 | 4.7–5.1× | 4.7–5.0× | 4.5–4.9× |
| FFmpeg 8.0.1 | 3.1–6.2× | 2.8–5.2× | 2.9–4.9× |
| **Times real time** | **2,400–3,800×** | **2,000–3,400×** | **1,400–3,200×** |

### Encode

Mono and stereo, from phone speech at 8 kHz to 192 kHz. `-q` means about what it does in libvorbis. Averages
over 14 clips of music, speech and applause at 44.1 kHz, ours / libvorbis:

| `-q` | Stereo, kbps | Stereo, PEAQ score | Mono, kbps | Mono, PEAQ score |
|---:|---:|---:|---:|---:|
| 1 | 83 / 74 | **−0.73** / −1.03 | 59 / 56 | **−0.40** / −0.62 |
| 3 (default) | 110 / 103 | **−0.20** / −0.34 | 74 / 68 | **−0.08** / −0.26 |
| 5 | 145 / 147 | −0.08 / −0.05 | 91 / 82 | **0.04** / −0.10 |

PEAQ scores run from about 0, no audible difference, down to −4.

On one core at `-q 3`, stereo encoding is **1.9–3.5× as fast as libvorbis**, or 140–310× real time.
With more cores the encoder works on many blocks at once; libvorbis uses one core per
stream.

Bitrate for the score libvorbis has at `-q 3`, as a multiple of its own:

| | 8 kHz | 16 kHz | 32 kHz | 44.1 kHz | 48 kHz | 96 kHz |
|---|---:|---:|---:|---:|---:|---:|
| Mono | 0.98× | 1.03× | 1.00× | 0.95× | 0.96× | 0.98× |
| Stereo | 0.97× | 1.05× | 1.11× | 1.08× | 1.07× | 1.17× |

**When to choose libvorbis instead:** for surround, which we do not encode yet, and for stereo
when every bit counts. At 44.1 kHz we need about 4% more than libvorbis for its stereo score
at `-q 2`, 8% more at `-q 3` and 22% more at `-q 4`, where both are close to transparent. In
mono we need 4–7% less. At `-q 3`, speech and singing take fewer bits than
libvorbis, applause and solo piano more.

<details>
<summary>How this was measured</summary>

All runs were pinned to the same core, with the programs interleaved. Decoding was
timed in-process on packets read beforehand, over 24 rounds; ours was faster than
symphonia and lewton in all 24 of every cell, and two runs of our own decoder
agreed within 4%. FFmpeg was timed as a process, less its time to copy the stream
without decoding, over 9 rounds. Encoding was timed over 15 rounds, with
libvorbis run through FFmpeg and FFmpeg's own input and output subtracted.
Quality is PEAQ on 10-second clips, averaged over both channels; four of the 14 clips
were kept aside while the encoder was tuned. System: WSL 2, December 2026.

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
        quality: quality01_from_vorbis_q(3.0), // the Vorbis `-q:a` scale, −1..=10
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

The encoder takes mono and stereo, with tables and block sizes to suit the sample rate. Feed samples with
`push_pcm_f32` or `push_pcm_s16`, then pull packets.
`Err(Error::Again)` asks for more input, and `Err(Error::Eof)` means everything has
been delivered. A file decodes to exactly the samples that went in: the last packet's `pts` is
their number, and its `padding` is what a decoder has to drop.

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

Apache-2.0, with codebooks from libvorbis under its BSD licence (see
[NOTICE](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/crates/rusty_vorbis/NOTICE)).
See the workspace
[LICENSE](https://github.com/Remade-With-Rust/remade_ffmpeg_rs/blob/main/LICENSE).
