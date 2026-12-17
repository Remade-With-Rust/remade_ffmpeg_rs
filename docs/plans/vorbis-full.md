# rusty_vorbis: full coverage plan

*Written 2026-12-17 against `rusty_vorbis` 0.2.0 and `rff-cli` 0.4.41.*

**Status, 2026-12-17:** phase 1 is done, in `rusty_vorbis` 0.3.0. Mono needs 0.95× libvorbis's
bitrate at its `-q 3`, and files in Ogg, MKV and WebM decode to exactly the samples that went in,
in our decoder and in FFmpeg. Phase 2 is done, in 0.4.0: for libvorbis's score at `-q 3` we need
0.96× its bitrate at 48 kHz in mono and 1.07× in stereo, and 0.85–1.11× at 8 to 32 kHz. The tables
below are as they stood before both. Phase 3 is done too, in 0.5.0 and the family release after it,
and phase 4 in 0.6.0: 0.96× in 5.1 and 1.02× in 7.1.

**Goal:** anyone can give our Vorbis encoder any ordinary audio and get a complete, correctly
tagged file, within about 10% of libvorbis's bitrate at the same quality.

The decoder already reads all of Vorbis I, up to 255 channels. Every gap in the codec itself is
in the encoder; a few more are in the command line and the Ogg container code.

## What we cannot handle yet

Everything here was found by running 0.2.0, except where the last column says *from the code*.

### Refused

| # | Audio | What happens today | Phase |
|---|---|---|---|
| A1 | Mono | Error: `bad coupling channels` | 1 |
| A2 | 3, 4, 6 and 8 channels (5.1 and 7.1 included); 5 and 7 fail the same way, *from the code* | Error: `bad mapping type` | 4 |
| A3 | 32-bit integer PCM, such as a 32-bit WAV | CLI error: only s16 and f32 convert | 3 |

### Damaged without a warning

| # | Audio | What happens today | Phase |
|---|---|---|---|
| B1 | Every file | The first 1,024 samples are missing (23 ms at 44.1 kHz, 128 ms at 8 kHz) | 1 |
| B2 | Clips of 1,024 samples or fewer | The file decodes to nothing | 1 |
| B3 | Every file | The length is not exact: 5,000 samples in, 4,096 out | 1 |
| B4 | 32 kHz and below | Everything above 86% of the range is cut: 13.8 kHz at a 32 kHz rate, 6.9 kHz at 16 kHz, 3.4 kHz at 8 kHz, *from the built-in tables* | 2 |

### Works, but not tuned or not scored

| # | Audio | What we know | Phase |
|---|---|---|---|
| C1 | 48 kHz stereo (all video) | Encodes; quality never scored | 2 |
| C2 | 8 to 24 kHz (speech, phone, games) | We use 2,048-sample blocks, 256 ms at 8 kHz. libvorbis uses 512 there, so expect smeared speech | 2 |
| C3 | 88.2, 96 and 192 kHz | Bits are spent on sound nobody can hear, *from the code* | 2 |
| C4 | Applause and dense noise | 1.42× libvorbis's bitrate at its `-q 3` | 5 |
| C5 | Solo piano | 1.12–1.18× at `-q 3` | 5 |
| C6 | Speech at `-q 1` and below | ODG −2.1, where the mean of all clips is −0.7 | 5 |
| C7 | Long recordings | The whole stream is held in memory: about 1.3 GB for an hour of stereo, *from the code* | 6 |
| C8 | Live input | No packet comes out until the input ends, *from the code* | 6 |

### Settings and files

| # | What | What happens today | Phase |
|---|---|---|---|
| D1 | `-b:a` | Ignored: 64k and 320k give files of the same size | 3 |
| D2 | `-q:a 3.5` | Treated as 3 (the library takes fractions) | 3 |
| D3 | `-metadata title=…` | Not written to the file | 3 |
| D4 | `rff -i in.wav out.ogg` | Error, because no codec is chosen from the extension | 3 |
| D5 | `-c:a libvorbis` | Unknown encoder | 3 |
| D6 | Ogg output with more than one stream | Refused by the muxer | 6 |

**Left out on purpose:** Vorbis in MP4, which has no standard mapping, and encoding more than 8
channels, for which Vorbis defines no channel order.

## Why most of this has one cause

The encoder writes one fixed set of tables, taken from a libvorbis file: stereo, 44.1 kHz,
`-q 4`. Those tables fix the channel pairing, the block sizes, where the floor curve has its
points, and how far up the spectrum is coded. Mono, surround and the other sample rates each
need tables of their own.

So phase 1 turns the single table set into a choice by channel count and rate. Phases 2 and 4
then add sets. `examples/fit_setup.rs` already refits codeword lengths to what our encoder
writes; it has to learn mono and surround.

## Phases

Dates are targets, one phase a week. Each phase is released on its own.

| Phase | Week of | Version | Covers |
|---|---|---|---|
| 1. Complete files, and mono | 21 Dec | 0.3.0 | A1, B1, B2, B3 |
| 2. Every sample rate | 28 Dec | 0.4.0 | B4, C1, C2, C3 |
| 3. Settings people expect | 4 Jan | 0.5.0, CLI | A3, D1–D5 |
| 4. Surround | 11 Jan | 0.6.0 | A2 |
| 5. Hard content | 18 Jan | 0.7.0 | C4, C5, C6 |
| 6. Long and live audio | 25 Jan | 0.8.0 | C7, C8, D6 |

### Phase 1: complete files, and mono (done)

1. Start the first block 1,024 samples before the sound, over silence, so the first sample is
   coded. Set the last granule position to the true length, so decoders trim the end.
2. Make the Ogg muxer take its positions from packet timestamps. It adds up durations now and
   reads a duration of 0 as 1,024 samples. Check MKV and WebM timing as well.
3. Choose the table set by channel count. Add a mono set with no channel pairing.
4. Score mono against libvorbis and refit the codeword lengths.

**Done when:**
- Inputs of 0, 1, 100, 1,000, 1,024, 1,025 and 5,000 samples decode to exactly that many, in our
  decoder, lewton and FFmpeg.
- The first 1,024 samples match the source as well as any others do.
- Mono needs at most 1.10× libvorbis's bitrate at its `-q 3`.

### Phase 2: every sample rate (done)

What turned out differently: 32 kHz and up need no tables of their own, only another end to the
coded range; 24 kHz does better with long blocks than with the ones libvorbis uses there; and the
largest gain for speech was in the masking model, which took 8 kHz for the edge of hearing in
16 kHz files. Left over: stereo at 96 kHz (1.17×), and real recordings at 48 kHz, since ours are
resampled.

1. Build a 48 kHz clip set and score it. Change the tables only if the score says so.
2. Add table sets for 32 kHz, for 16 to 24 kHz and for 8 to 12 kHz, with block sizes to suit. Read
   libvorbis's choices off its own files first.
3. Let the block planner and the masking model take the block size from the table set. Both have
   2,048 and 256 built in.
4. Above 48 kHz, stop coding at about 20 kHz unless the quality is very high.

**Done when:**
- 48 kHz needs at most 1.10× libvorbis at `-q 3`, and the lower rates at most 1.15×.
- Nothing audible is cut that libvorbis keeps at the same `-q`.

PEAQ works at 48 kHz, so clips at low rates have to be resampled to score them. It was not made
for phone speech; listen to those as well.

### Phase 3: settings people expect (done)

`-b:a` files come 1 to 5% over the target: the audio is within 1.5%, the rest is Ogg's framing.
Two faults turned up on the way and are fixed: Vorbis copied into an Ogg file could not be read, and
packets copied out of one had no times. Left over: Opus packets copied out of an Ogg file still have
none, and tags are not written to FLAC, MP3 or WAV files.

1. `-b:a`: aim for an average bitrate by searching for the `-q` that gives it. Until that works,
   print a warning instead of ignoring the option.
2. Fractional `-q:a`.
3. Tags: carry the input's and `-metadata` into the comment header.
4. Choose a codec from the output extension: `.ogg`, `.oga`, `.wav`, `.flac`, `.opus`.
5. Accept `libvorbis` as a name for our encoder.
6. Convert 32-bit integer PCM.

**Done when:** each has a CLI test, `-b:a` lands within 5% on 60-second clips, and FFmpeg reads
our tags back.

Items 2 to 6 also help other codecs, so they ship in the family release.

### Phase 4: surround (done)

What turned out differently: coding left and right as pairs was to be the gain, and it is a loss.
Channels coded one by one take 10 to 30% less for the same score from about ODG −1 up. So each is
coded like mono, with no tables of their own, and the LFE like the rest. Left over: real surround
recordings, since ours are put together from stereo clips.

1. Reorder input channels to Vorbis order (5.1 is FL C FR RL RR LFE). The decoder has the reverse.
2. Add table sets for 3 to 8 channels: pair left with right, front and rear, and code the centre
   and the LFE by themselves.
3. Support several channel groups in one packet. The encoder uses only the first group now.
4. Give the LFE a cheap setting of its own.

**Done when:**
- 3 to 8 channels decode with every channel in its place, in all three decoders.
- 5.1 needs at most 1.15× libvorbis's bitrate at `-q 3`.

PEAQ compares one or two channels, so score surround by channel pair, and on a stereo downmix.

### Phase 5: hard content

**Found during phase 4, and to be tried first:** left and right of *stereo* coded one by one, for the
same score from ODG −0.5 to −0.05, take 17 to 42% less on applause and 7 to 36% less on piano, our two
weakest, and 36 to 70% more on voices. A packet can say which it is by its mode, so the encoder can
choose block by block. The experiment is on the branch `exp/vorbis-pair-or-solo`. Surround would gain
from the same choice where its channels are alike.


1. Find where the bits go on applause and piano before changing anything, by stage, against
   libvorbis.
2. Ideas to test: 4,096-sample blocks for steady tones such as piano; a floor for dense noise;
   separate tables for low, middle and high `-q`.
3. Find out why speech drops off at `-q 1`, and why it does not improve until `-q 2`.

**Done when:** no clip type needs more than 1.15× libvorbis at `-q 3`, and none that does well now
gets more than 1% worse.

This is the least certain phase. If applause does not close in a week, ship what helped.

### Phase 6: long and live audio

1. Send packets as soon as a block and the one after it are known.
2. Keep encoding on all cores, over a window of blocks instead of the whole stream.
3. Write Ogg pages as they fill. The muxer also holds the whole file now.
4. Allow several streams in one Ogg file.

**Done when:** an hour of stereo stays under 100 MB of memory, output is byte-identical to a
whole-stream encode, and a live pipe gives its first packet within half a second.

## Checks for every phase

- Old and new output stay byte-identical for everything the phase does not mean to change.
- Every new kind of file decodes alike in our decoder, lewton and FFmpeg. FFmpeg 8.0.1 needs
  `-cpuflags 0`: its SIMD Vorbis decoder garbles the right channel of our streams.
- Some clips are kept aside during tuning and scored once, at the end.
- Results against libvorbis are given per `-q`, with the range over clips, not as one average.
- Tests cover non-finite samples, silence, very short input and every `-q`, for each new layout.
- README, changelog and `docs/benchmarks.md` change in the same pull request. The README drops a
  limit when the release that removes it ships.

## Open questions

- **Licence.** The built-in tables come from libvorbis files, and phases 2 and 4 will take more.
  `NOTICE` carries libvorbis's BSD licence since 0.3.0. Whether the crate's `license` field should
  name it too is still to be decided.
- **Clips.** Phases 2 and 4 need 48 kHz, phone-speech and 5.1 recordings we may use and publish
  scores for.
- **1.0.** After phase 4 the encoder covers what most people need. Decide then whether 1.0 waits
  for phases 5 and 6.
