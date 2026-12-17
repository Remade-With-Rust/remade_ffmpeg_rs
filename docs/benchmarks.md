# Benchmarks

Reproducible numbers, reported honestly — including when they aren't flattering.
The README's headline table states *targets*; this page is the *measurements*.

## VP9

Measured December 2026 under WSL 2 on an Intel Core i7-14650HX: `rusty_vp9` 0.4
against FFmpeg 8.0.1, one pinned core, the programs interleaved, minimum of 7
rounds.

### Decode

Milliseconds per frame. The streams were made by libvpx; FFmpeg's times are its own
CPU time over a looped stream, so its start-up does not count.

| Stream | rusty_vp9 0.4 | 0.3 | FFmpeg native | libvpx | vs FFmpeg |
|---|---:|---:|---:|---:|---:|
| foreman, CIF | 0.479 | 0.661 | 0.487 | 0.462 | 1.02× |
| akiyo, CIF | 0.180 | 0.221 | 0.151 | 0.141 | 0.84× |
| mobile, CIF, CRF 8 | 2.53 | 2.89 | 2.81 | 2.81 | 1.11× |
| crew, 4CIF | 1.63 | 2.29 | 1.45 | 1.31 | 0.89× |
| city, 4CIF, keyframes only | 9.57 | 11.0 | 9.80 | 9.58 | 1.02× |
| shields, 720p | 4.62 | 6.32 | 3.95 | 3.61 | 0.86× |
| this repository's 720p test clip | 0.898 | 1.22 | 0.492 | 0.447 | 0.55× |
| park_joy, 1080p | 18.0 | 22.8 | 15.1 | 14.5 | 0.84× |
| park_joy, 1080p, four tiles | 18.9 | 23.4 | 15.9 | 15.5 | 0.84× |
| park_joy, 1080p, 10-bit | 23.7 | 28.1 | 19.3 | 20.6 | 0.82× |
| blue_sky, 1080p, CRF 45 | 6.47 | 8.58 | 3.49 | 3.20 | 0.54× |

Where most blocks are predicted whole and little is coded, the work is moving samples.
Our decoder holds 8-bit video in 16-bit samples and pays twice for each move, which is
the gap in the two slowest rows.

### Encode

Both encoders ran single-threaded at constant quality with a 16-frame lookahead, at four
quality points. Bitrate is BD-rate on luma PSNR: how much more ours needs for the same
PSNR.

| Clip | Speed 3 vs `-cpu-used 2` | Bitrate | Speed 6 vs `-cpu-used 4` | Bitrate |
|---|---:|---:|---:|---:|
| foreman, CIF | 0.93× | +73% | 1.70× | +79% |
| mobile, CIF | 0.56× | +28% | 0.76× | +62% |
| bus, CIF | 0.61× | +43% | 0.71× | +57% |
| football, CIF | 0.72× | +32% | 0.89× | +40% |
| akiyo, CIF | 1.23× | +80% | 2.82× | +55% |
| crew, 4CIF | 1.28× | +45% | 2.13× | +89% |
| city, 4CIF | 0.55× | +15% | 0.58× | +63% |
| shields, 720p | 0.40× | +13% | 0.53× | +99% |
| **mean** | **0.73×** | **+41%** | **1.05×** | **+68%** |

libvpx is tuned for how video looks rather than for PSNR, so this measure does not
flatter it. On these clips 0.4 encodes 1.11–1.27× as fast as 0.3.

### Reproduce

```sh
cargo bench -p rff-codec-vp9
ffmpeg -threads 1 -benchmark -stream_loop 49 \
       -i crates/rff-codec-vp9/benches/data/vp9_720p.ivf -f null -
```

## Vorbis

Measured December 2026 under WSL 2. The corpus is four 60-second stereo clips at
44.1 kHz: guitar, piano, vocals and applause. Everything ran on one pinned core with
the programs interleaved.

### Decode

Files made by libvorbis. Times are in milliseconds per 60-second clip. Our decoder
won 24 of 24 rounds against symphonia 0.5.5 and lewton 0.10.2 in every row, and two
runs of it agreed within 4%. FFmpeg 8.0.1 was timed as a process, less its time to copy
the stream without decoding, over 9 rounds.

| Clip | `-q` | rusty_vorbis | Times real time | vs symphonia | vs lewton | vs FFmpeg |
|---|---:|---:|---:|---:|---:|---:|
| guitar | 3 | 24.6 | 2,436× | 2.22× | 4.73× | 3.78× |
| guitar | 5 | 23.8 | 2,521× | 2.20× | 4.71× | 4.24× |
| guitar | 8 | 31.6 | 1,898× | 1.94× | 4.49× | 4.14× |
| piano | 3 | 19.3 | 3,111× | 2.41× | 5.03× | 3.73× |
| piano | 5 | 23.0 | 2,613× | 2.30× | 4.65× | 2.83× |
| piano | 8 | 22.7 | 2,644× | 2.19× | 4.78× | 2.86× |
| vocals | 3 | 15.8 | 3,800× | 2.54× | 5.13× | 3.10× |
| vocals | 5 | 17.8 | 3,362× | 2.42× | 4.95× | 3.03× |
| vocals | 8 | 19.0 | 3,158× | 2.41× | 4.89× | 3.05× |
| applause | 3 | 21.8 | 2,747× | 2.02× | 4.73× | 6.18× |
| applause | 5 | 30.3 | 1,982× | 1.80× | 4.86× | 5.22× |
| applause | 8 | 41.5 | 1,446× | 1.76× | 4.76× | 4.87× |

### Encode

The same `-q` means different things to the two encoders: ours writes 27 to 64 kbps at
`-q 3`, libvorbis 88 to 155. So the comparison holds quality, not `-q`. libvorbis ran at
`-q 3` through FFmpeg, with FFmpeg's input and output subtracted; 15 rounds, and ours was
faster in all 15 of each row.

| Clip | Our `-q` | Ours, ms | libvorbis, ms | Speed | kbps, ours / libvorbis | ODG, ours / libvorbis |
|---|---:|---:|---:|---:|---:|---:|
| guitar | 10 | 473 | 963 | 2.06× | 202 / 117 | −0.16 / −0.24 |
| piano | 10 | 357 | 790 | 2.21× | 159 / 96 | −0.18 / −0.22 |
| vocals | 8 | 419 | 906 | 2.19× | 113 / 88 | −0.29 / −0.30 |
| applause | 10 | 635 | 1,163 | 1.82× | 297 / 155 | −0.96 / −0.20 (not matched) |

ODG is PEAQ's score, from 0 (no audible difference) down to −4, averaged over both
channels of a 10-second excerpt.

**libvorbis gives better quality per bit.** At about the same bitrate:

| Clip | Ours | libvorbis |
|---|---|---|
| guitar | −0.86 at 107 kbps | −0.38 at 99 kbps |
| piano | −0.77 at 111 kbps | −0.04 at 114 kbps |
| vocals | −0.91 at 81 kbps | −0.30 at 87 kbps |
| applause | −2.06 at 146 kbps | −0.20 at 153 kbps |

On several cores our encoder works on many blocks at once, which libvorbis does not do
for one stream. An earlier run measured 5.2× at about 140 kbps on 24 cores; it has not
been repeated since the encoder became faster.

The PEAQ tools are in `tools/quality/` (`setup_peaq.py`, `peaq_align.py`).

## Caveats

- One machine. Absolute times are specific to it; the ratios travel better.
- Separate runs of one program drift by 5–10% with temperature and load, so every
  comparison here alternates the programs and takes the minimum.
- Re-captured per release and as the decoder is optimized.

## Not yet benchmarked

MP3 / AAC / AVIF decode, and the remaining encode paths — same methodology, added as
they are tuned. (VP9 and Vorbis are measured above.)
