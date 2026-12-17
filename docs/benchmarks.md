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
44.1 kHz: guitar, piano, vocals and applause (encoding has its own, below). Everything ran on one pinned core with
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

Version 0.2, December 2026, on 14 stereo clips of 10 seconds at 44.1 kHz. Ten were used to
tune the encoder; guitar 2, vocals 2, piano 2 and live were not. Each cell is the bitrate in
kbps and the ODG: PEAQ's score, from about 0 (no audible difference) down to −4, averaged over both
channels.

| Clip | `-q 1` ours | libvorbis | `-q 3` ours | libvorbis | `-q 5` ours | libvorbis |
|---|---:|---:|---:|---:|---:|---:|
| guitar | 91 / −0.45 | 81 / −0.62 | 122 / −0.26 | 113 / −0.24 | 164 / −0.14 | 156 / −0.05 |
| guitar 2 | 83 / −1.32 | 68 / −2.21 | 106 / −0.47 | 103 / −0.48 | 136 / −0.18 | 147 / −0.05 |
| guitar 3 | 91 / −0.38 | 81 / −0.55 | 122 / −0.21 | 116 / −0.19 | 162 / −0.10 | 159 / −0.03 |
| piano | 78 / −0.92 | 63 / −1.22 | 109 / −0.22 | 97 / −0.22 | 140 / −0.07 | 140 / 0.08 |
| piano 2 | 78 / −0.95 | 63 / −1.16 | 111 / −0.21 | 96 / −0.20 | 144 / −0.09 | 139 / 0.07 |
| piano 3 | 77 / −1.03 | 63 / −1.34 | 110 / −0.24 | 96 / −0.22 | 144 / −0.07 | 138 / 0.07 |
| vocals | 78 / −0.33 | 65 / −0.81 | 103 / −0.11 | 87 / −0.30 | 135 / −0.03 | 122 / −0.10 |
| vocals 2 | 79 / −0.31 | 65 / −0.78 | 103 / −0.10 | 87 / −0.29 | 134 / −0.03 | 122 / −0.09 |
| vocals 3 | 77 / −0.45 | 65 / −1.49 | 101 / −0.10 | 89 / −0.32 | 130 / −0.02 | 126 / −0.05 |
| rock | 105 / −0.37 | 73 / −1.40 | 139 / −0.20 | 108 / −0.28 | 194 / −0.07 | 164 / −0.05 |
| loud | 87 / 0.02 | 65 / −0.28 | 109 / 0.10 | 78 / −0.12 | 132 / 0.07 | 101 / −0.01 |
| live | 99 / −0.51 | 124 / −0.28 | 128 / −0.27 | 170 / −0.12 | 169 / −0.15 | 249 / −0.02 |
| applause | 92 / −1.13 | 114 / −0.36 | 119 / −0.48 | 155 / −0.20 | 161 / −0.31 | 234 / −0.10 |
| speech | 51 / −2.08 | 44 / −1.90 | 61 / −0.09 | 54 / −1.59 | 74 / 0.09 | 68 / −0.30 |
| **mean** | 83 / −0.73 | 74 / −1.03 | 110 / −0.20 | 103 / −0.34 | 144 / −0.08 | 147 / −0.05 |

Bitrate needed for the score libvorbis has at a given `-q`, as a multiple of its own:

| libvorbis `-q` | Its mean ODG | Version 0.2 | Range over clips | Version 0.1 |
|---:|---:|---:|---:|---:|
| 2 | −0.58 | **1.04×** | 0.94–1.33 | 1.46× |
| 3 | −0.34 | **1.08×** | 0.92–1.42 | 1.41× |
| 4 | −0.21 | **1.22×** | 0.89–1.89 | 1.37× |

These are geometric means. The clip "loud" is left out, since every setting of ours scores
better on it than libvorbis at `-q 4`. Version 0.1 is averaged over the clips where it
reached the score at all: 12, 10 and 7 of 14. Above about −0.2 the differences are too small
to hear, and a small change in score is a large one in bitrate.

**Mono**, version 0.3, on the same clips mixed down:

| Clip | `-q 1` ours | libvorbis | `-q 3` ours | libvorbis | `-q 5` ours | libvorbis |
|---|---:|---:|---:|---:|---:|---:|
| guitar | 63 / −0.29 | 62 / −0.34 | 78 / −0.12 | 73 / −0.15 | 93 / −0.04 | 84 / −0.05 |
| guitar 2 | 58 / −0.92 | 52 / −1.47 | 71 / −0.29 | 69 / −0.32 | 84 / −0.05 | 84 / −0.04 |
| guitar 3 | 63 / −0.27 | 62 / −0.27 | 78 / −0.10 | 74 / −0.11 | 92 / −0.01 | 86 / −0.04 |
| piano | 45 / −0.20 | 43 / −0.53 | 59 / 0.05 | 55 / −0.09 | 78 / 0.11 | 69 / 0.09 |
| piano 2 | 45 / −0.22 | 43 / −0.48 | 61 / 0.06 | 55 / −0.06 | 81 / 0.09 | 69 / 0.07 |
| piano 3 | 45 / −0.22 | 43 / −0.62 | 60 / 0.05 | 55 / −0.10 | 80 / 0.14 | 68 / 0.08 |
| vocals | 61 / −0.30 | 56 / −0.54 | 79 / −0.04 | 65 / −0.25 | 96 / 0.04 | 74 / −0.08 |
| vocals 2 | 61 / −0.27 | 56 / −0.55 | 79 / −0.05 | 65 / −0.22 | 95 / 0.01 | 75 / −0.08 |
| vocals 3 | 60 / −0.47 | 55 / −0.94 | 77 / −0.05 | 67 / −0.26 | 93 / 0.03 | 78 / −0.04 |
| rock | 73 / −0.08 | 55 / −0.68 | 92 / 0.04 | 71 / −0.20 | 112 / 0.09 | 93 / −0.02 |
| loud | 74 / −0.04 | 60 / −0.27 | 93 / 0.06 | 69 / −0.12 | 113 / 0.07 | 84 / −0.01 |
| live | 68 / −0.11 | 81 / −0.19 | 84 / −0.05 | 97 / −0.04 | 101 / −0.04 | 118 / −0.30 |
| applause | 68 / −0.08 | 75 / −0.17 | 83 / −0.04 | 92 / −0.06 | 98 / −0.00 | 117 / −0.62 |
| speech | 40 / −2.18 | 36 / −1.70 | 48 / −0.66 | 42 / −1.59 | 57 / 0.08 | 49 / −0.30 |
| **mean** | 59 / −0.40 | 56 / −0.62 | 74 / −0.08 | 68 / −0.26 | 91 / 0.04 | 82 / −0.10 |

For the score libvorbis has, mono needs 0.93× its bitrate at `-q 2` (0.76–1.15 over the clips),
0.95× at `-q 3` (0.78–1.07) and 0.96× at `-q 4` (0.76–1.04).

**Other sample rates**, version 0.4: bitrate for the score libvorbis has at its `-q 3`, as a
multiple of its own. The music clips are the same ones, resampled. At 8 and 16 kHz there are
eight speech clips more, of 16 speakers from LibriSpeech (CC BY 4.0). The figures in brackets
are the clips on which our range of settings reaches the score; version 0.3 reached it on fewer.

| Rate | Channels | Version 0.4 | Range over clips | Version 0.3 | `-q 3` ours, kbps / ODG | libvorbis |
|---|---|---:|---:|---:|---:|---:|
| 8 kHz | mono | **0.98×** (22/22) | 0.91–1.03 | 1.17× (17) | 22 / −1.84 | 22 / −2.01 |
| 8 kHz | stereo | **0.97×** (22/22) | 0.81–1.20 | 0.99× (20) | 33 / −2.07 | 28 / −2.42 |
| 16 kHz | mono | **1.03×** (22/22) | 0.86–1.16 | 1.31× (18) | 36 / −1.10 | 34 / −1.27 |
| 16 kHz | stereo | **1.05×** (22/22) | 0.80–1.46 | 1.48× (19) | 49 / −1.35 | 47 / −1.53 |
| 24 kHz | mono | **0.85×** (13/14) | 0.57–1.10 | 0.85× (11) | 50 / −1.73 | 44 / −2.52 |
| 24 kHz | stereo | **1.03×** (13/14) | 0.61–1.27 | 0.91× (8) | 73 / −2.51 | 63 / −2.84 |
| 32 kHz | mono | **1.00×** (14/14) | 0.82–1.23 | 1.13× (14) | 63 / −0.61 | 62 / −0.62 |
| 32 kHz | stereo | **1.11×** (14/14) | 0.91–1.34 | 1.27× (14) | 92 / −1.06 | 96 / −0.79 |
| 48 kHz | mono | **0.96×** (14/14) | 0.86–1.18 | 0.97× (14) | 78 / −0.26 | 66 / −0.64 |
| 48 kHz | stereo | **1.07×** (14/14) | 0.82–1.54 | 1.08× (14) | 116 / −0.55 | 101 / −0.83 |
| 96 kHz | mono | **0.98×** (6/6) | 0.94–1.07 | 1.29× (6) | 93 / −0.22 | 80 / −0.46 |
| 96 kHz | stereo | **1.17×** (6/6) | 0.95–1.77 | 1.71× (6) | 135 / −0.64 | 129 / −0.60 |

To score low rates, both signals are brought to 48 kHz, so these ODGs do not compare with
those at 44.1 kHz. PEAQ was not made for phone speech: take 8 kHz as a guide. At 24 kHz and low
quality, version 0.3 did better on stereo music because it cut everything over 10.3 kHz; from
about `-q 4` up that costs more than it saves.

**Surround**, version 0.6, at 48 kHz: bitrate for the score libvorbis has, as a multiple of its
own. There are four scenes of 10 seconds, put together from the clips above (music, speech,
applause, a concert), not real surround recordings. Scores are averaged over the channels
without the LFE. libvorbis codes channels together in 5.1 only.

| Layout | At its `-q 2` | At its `-q 3` | At its `-q 4` | Range at `-q 3` |
|---|---:|---:|---:|---:|
| 3.0 | 0.97× | 1.01× | 1.02× | 0.88–1.16 |
| Quad | 1.04× | 1.06× | 0.95× | 0.89–1.50 |
| 5.0 | 1.05× | 1.08× | 0.97× | 0.91–1.47 |
| 5.1 | 0.96× | 0.96× | 0.94× | 0.85–1.12 |
| 7.1 | 1.00× | 1.02× | 0.91× | 0.88–1.36 |

The worst scene is the concert, whose rear channels hold quiet applause; the other three take
0.88–1.03× outside 3.0.

Speed on one core with stereo, both at `-q 3` and 44.1 kHz. libvorbis ran through FFmpeg, with FFmpeg's input and
output subtracted; the fastest of 15 interleaved rounds each. Ours was faster in
all 15 on every clip.

| Clip | Ours, ms | libvorbis, ms | Speed | Times real time |
|---|---:|---:|---:|---:|
| guitar | 60 | 127 | 2.13× | 167× |
| guitar 2 | 48 | 124 | 2.59× | 209× |
| piano | 43 | 122 | 2.83× | 233× |
| piano 2 | 46 | 123 | 2.68× | 217× |
| vocals | 55 | 119 | 2.17× | 183× |
| vocals 2 | 54 | 121 | 2.25× | 185× |
| rock | 67 | 128 | 1.91× | 150× |
| live | 71 | 170 | 2.41× | 141× |
| applause | 64 | 159 | 2.48× | 156× |
| speech | 32 | 111 | 3.45× | 311× |

On several cores our encoder works on many blocks at once, which libvorbis does not do
for one stream.

The PEAQ tools are in `tools/quality/` (`setup_peaq.py`, `peaq_align.py`).

## Caveats

- One machine. Absolute times are specific to it; the ratios travel better.
- Separate runs of one program drift by 5–10% with temperature and load, so every
  comparison here alternates the programs and takes the minimum.
- Re-captured per release and as the decoder is optimized.

## Not yet benchmarked

MP3 / AAC / AVIF decode, and the remaining encode paths — same methodology, added as
they are tuned. (VP9 and Vorbis are measured above.)
