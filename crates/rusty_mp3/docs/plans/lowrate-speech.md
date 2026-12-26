# Low-rate speech quality

Follow-up to #344 (VBR that sizes each frame). That PR let `-q` give each kind of
material its own size. It also showed that the encoder loses quality per bit on
speech at low rates, a weakness that was in 1.6.0 already.

## What was measured (2026-12-20)

Speech clip: 44.1 kHz stereo, 10 s. VBR, PEAQ ODG, against LAME through FFmpeg
8.0.1's `libmp3lame` (`-q:a`, i.e. `-V`) at the same levels.

| `-q` | #344 | LAME | 1.6.0 |
|---|---|---|---|
| 0 | +0.11 @ 108 kbps | +0.08 @ 115 | +0.16 @ 170 |
| 2 | −0.12 @ 78 | −0.03 @ 92 | +0.15 @ 170 |
| 4 | −0.59 @ 64 | −0.24 @ 69 | +0.15 @ 160 |
| 6 | −1.79 @ 46 | −1.21 @ 44 | −0.10 @ 113 |

Against LAME at the same bitrate (LAME's score interpolated between its points):
+0.06 at 108 kbps, +0.04 at 78, −0.15 at 64, −0.69 at 46. 1.6.0 at 113 kbps
trails LAME by 0.17, so the cause is under the VBR rate control.

The contributor of #344 found the same at 32 kHz on female speech: 1.6.0 at `-q 4`
spends 160 kbps and scores −0.97, with less noise than LAME in every band. So
something PEAQ penalises in speech is not plain noise level.

Other clips behind LAME at matched bitrate with #344 (small): applause at 260 kbps
(−0.07), loud at 88 (−0.06), vocal2 at 149 (−0.03). The other 30 of 36 points
are ahead.

## Leads, none tested yet

1. Pre-echo and short-block decisions on speech onsets. Speech is transient-dense,
   and the short-block thresholds are an open item from the encoder notes.
2. Joint stereo on near-mono speech: whether mid/side is chosen and how the side
   channel is spent at low rates.
3. Low-pass choice at low rates: LAME drops bandwidth more aggressively on low
   `-V`. Check what we keep at 46 to 64 kbps.
4. The 32 kHz case, which shows the problem even at 160 kbps, is the clearest
   probe: if noise is lower in every band, look at what differs (tonality,
   band edges, scalefactor band layout at 32 kHz).

## Gates

- PEAQ on the speech clips (44.1 stereo, the 32 kHz clip, mono) at `-q` 0/2/4/6,
  compared with LAME at the same bitrate.
- The full music set must not lose: no clip worse at matched bitrate.
- Speed: no slowdown against 1.7.0.
- Output byte-identical across platforms, as since 1.6.0.
