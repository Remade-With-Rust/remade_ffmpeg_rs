# Testing rusty_nvenc on Windows

This is the guide for testing the native Windows x86-64 port (branch `feat/nvenc-windows`).
HEVC comes first: it is what we use internally, and it is the codec that has been gated on
Windows most heavily. H.264 and AV1 work too, gated against FFmpeg the same way (14 of 14
cells each byte-identical); try them with `--codec h264|av1` on any example.

What you are testing: the crate loads NVIDIA's own `nvEncodeAPI64.dll` and `nvcuda.dll` at
run time (only from `System32`), uploads each frame through CUDA and encodes it on the GPU's
NVENC engine. No C toolchain, SDK or CUDA toolkit is needed to build.

## What you need

- Windows 10 or 11, x86-64, an NVIDIA GPU with NVENC (GTX 10 series or later for HEVC; RTX
  40 series or later for AV1).
- NVIDIA driver **531.61 or newer** (NVENC API 12.1). Check with `nvidia-smi`.
- Rust stable with the MSVC toolchain (`rustup default stable-x86_64-pc-windows-msvc`), 1.85
  or newer.
- Optional: an FFmpeg build with `hevc_nvenc` for the byte-identity check
  (`ffmpeg -hide_banner -encoders | findstr nvenc`). The gyan.dev and BtbN Windows builds
  have it.

## Build

```powershell
git clone https://github.com/Remade-With-Rust/remade_ffmpeg_rs
cd remade_ffmpeg_rs
git checkout feat/nvenc-windows
cargo build -p rusty_nvenc --release --examples
```

The binaries land in `target\release\examples\`. Every example runs under rusty_alloc, our
allocator, as everything we ship does. The library itself never sets an allocator.

## Smoke test (one minute)

```powershell
# Driver, GPU, codecs and limits:
cargo run -p rusty_nvenc --release --example nvenc_probe
# The acceptance configuration of issue #304 (below), 1080p60, 1200 frames:
cargo run -p rusty_nvenc --release --example nvenc_lowlat
```

`nvenc_probe` must print `driver: loaded`, your GPU's name and an `[hevc]` section. If it
prints `NoDriver`, the driver DLL is not in `System32` (see Known limits).

## The test suite

```powershell
# No GPU needed:
cargo test -p rusty_nvenc --release
# With the GPU. --test-threads 1 is required: run in parallel, the tests open more
# sessions at once than a GeForce allows and fail with NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY.
cargo test -p rusty_nvenc --release --features fault-injection -- --include-ignored --test-threads 1
```

Every test should pass. `fault-injection` builds the negative controls: each sends one
deliberate mistake to the driver and checks that it ends in a typed error or in a stream that
fails the quality gate.

## Comet's acceptance configuration (issue #304)

HEVC with a target bitrate under CBR, a one-frame VBV, preset P1, ultra-low-latency tuning,
an infinite GOP, no B-frames, zero reorder delay, and an IDR on demand:

```rust,ignore
use rusty_nvenc::{Bitrate, Config, Encoder, Frame, Preset, RateControl, Tuning};

let mut config = Config::hevc(1920, 1080);
config.frame_rate = (60, 1);
config.preset = Preset::P1;
config.tuning = Tuning::UltraLowLatency;
let mut bitrate = Bitrate::new(20_000_000);                     // bits per second
bitrate.vbv_buffer_size = bitrate.one_frame_vbv(config.frame_rate); // 333,333 bits
config.rate_control = RateControl::Cbr(bitrate);
config.gop_length = Some(Config::INFINITE_GOP);                  // keyframes only on request
config.b_frames = Some(0);
config.zero_reorder_delay = Some(true);
config.output_delay = Some(0); // the low-latency tunings default to 0 already
let mut encoder = Encoder::new(&config)?;

// Per frame: one call in, that frame's packet out.
let mut frame = Frame::from_nv12(&nv12, 1920, 1080, pts)?;
frame.force_keyframe = client_asked_for_a_keyframe;          // IDR on exactly this frame
let packet = encoder.encode(&frame)?.expect("one packet per frame at output delay 0");
send(&packet.data); // Annex B access unit; packet.keyframe marks the IDR (with VPS/SPS/PPS)

// Live adaptation, no new session, no keyframe:
let mut lower = Bitrate::new(12_000_000);
lower.vbv_buffer_size = lower.one_frame_vbv(config.frame_rate);
encoder.reconfigure(RateControl::Cbr(lower))?;
```

The FFmpeg equivalent, byte-identical to it on this machine (see "Byte identity" below):

```powershell
ffmpeg -f rawvideo -pix_fmt nv12 -s 1920x1080 -r 60 -i in.nv12 -c:v hevc_nvenc `
  -preset p1 -tune ull -profile:v main -rc cbr -b:v 20000000 -bufsize 333333 `
  -g -1 -bf 0 -zerolatency 1 -forced-idr 1 -force_key_frames "expr:eq(n,120)" -f hevc out.hevc
```

### The latency measurement

`nvenc_lowlat` runs exactly that configuration and prints per-frame encode latency: from the
call to `Encoder::encode` with a host-memory NV12 frame (so the CUDA upload is included) to
its return with that frame's packet. Frame generation is outside the timed window; the first
30 frames are warm-up and not counted.

```powershell
$ex = "target\release\examples"
# Defaults: HEVC 1920x1080 @ 60, CBR 20 Mbit/s, one-frame VBV, P1, ULL, IDR every 120 frames.
& $ex\nvenc_lowlat.exe
# Your own content (raw NV12, tightly packed, looped if short) and the stream written out
# for Starfire's decoder:
& $ex\nvenc_lowlat.exe --input capture.nv12 --size 1920x1080 --fps 60 --frames 3600 --out stream.hevc
# Presets 1, 3, 4 and 7 as Comet uses them:
foreach ($p in "p1","p3","p4","p7") { & $ex\nvenc_lowlat.exe --preset $p --frames 1200 | Select-String "latency|loop" }
```

It prints p50, p90, p99, p99.9 and max in milliseconds, the mean, the sustained frame rate,
process CPU time per frame, output size and bitrate, the largest picture against the VBV
buffer, and whether every requested IDR landed on its frame. The last lines are
`key=value` pairs (`latency_p50_ms=`, `latency_p99_ms=`, `latency_max_ms=`, ...) for
scripts. Other flags: `--codec hevc|h264|av1`, `--bitrate`, `--vbv BITS`, `--tune ull|ll|hq`,
`--idr-every N` (0 never), `--warmup N`.

For a fair side-by-side with your in-tree backend: same machine, same content, same settings,
nothing else on the GPU (close games, browsers with video, OBS), several runs, and compare
medians. Note that this path uploads from host memory; your backend maps a D3D11 texture
already on the GPU, which this release cannot do yet (Known limits), so expect our number to
include roughly one 1080p NV12 upload more than yours.

Reference numbers from the development machine (RTX 4060 Laptop, driver 616.64, defaults
above, synthetic content, 1,800 frames, one unpinned run each; milliseconds per frame,
upload included):

| Preset | p50 | p99 | max | CPU per frame |
|---|---:|---:|---:|---:|
| P1 | 1.51 | 2.08 | 2.75 | 0.54 |
| P3 | 2.56 | 3.19 | 3.85 | 0.62 |
| P4 | 3.12 | 3.75 | 4.21 | 0.70 |
| P7 | 3.47 | 4.11 | 4.89 | 0.63 |

## What to try

Please try to break it. The most useful areas:

1. **Presets P1 to P7**, each with `Tuning::HighQuality`, `LowLatency` and `UltraLowLatency`.
   P6 and P7 turn on lookahead under high quality: packets come out later, and with
   B-frames out of order. Every frame must still come out exactly once.
2. **B-frames** 0 to 5 (5 is the HEVC limit on an RTX 4060; `nvenc_probe` shows yours), with
   `gop_length` values that do and do not hold them (`Config::validate` must refuse a GOP not
   greater than B-frames + 1 with `InvalidConfig`).
3. **Sizes**: tiny (HEVC's real minimum is 130x34; 128x34 and 130x32 must be refused with
   `UnsupportedConfig`), odd-but-even ones (322x242, 1366x768), 4K and 8K, and sizes that
   are not multiples of 16. Width and height must be even (4:2:0); odd ones are refused.
4. **P010 / Main 10**: `config.pixel_format = PixelFormat::P010` and `Frame::from_p010`
   (16-bit samples, ten bits in the high bits). Send an 8-bit `Frame` to a P010 encoder: it
   must be refused with `InvalidFrame`, nothing sent.
5. **Rate control**: `RateControl::Cbr` and `RateControl::Vbr` with and without a VBV size,
   tiny and huge bitrates, `max` below `average` (must be `InvalidConfig`), and
   `reconfigure` mid-stream (bitrate up and down, many times, every frame).
6. **Forced keyframes**: on frame 0, on consecutive frames, on every frame, with and without
   B-frames. The packet of a forced frame must have `keyframe == true` and
   `picture_type == PictureType::Idr`, and the stream cut at that packet must decode alone.
7. **Many sessions**: several encoders at once, on one thread and on several, until the
   driver says no. The error must be `Error::Driver { .. }` and not a crash; encoders opened
   afterwards must work.
8. **Early drop**: drop the encoder at any point, including with frames still inside the
   driver (B-frames, lookahead, `output_delay`), without calling `finish`. Nothing may crash
   or leak (`nvenc_leak` measures the leak side).
9. **Malformed configurations and frames**: zero sizes, QP 52, a stride smaller than the
   width, planes too short for their stride, frame rate 0/1. Each must be a typed `Error`,
   never a panic or a crash.
10. **Threads**: build an encoder on one thread, feed it on another, drop it on a third.

And the examples, each with `--help`-style usage on a bad argument:

```powershell
& $ex\nvenc_leak.exe 1000            # open/close 1,000 encoders: memory, GPU memory, handles flat
                                     # (use 1,000 or more: 300 iterations can still show warm-up growth)
& $ex\nvenc_leak.exe 1000 encode     # the same, encoding 3 frames each time
& $ex\nvenc_leak.exe 6 poison        # the control: leaks on purpose, numbers must move
# Borrowed packets; compare against --mode owned and --mode recycle (sinks: discard|mux|file):
& $ex\nvenc_borrow.exe clip.nv12 1920 1080 600 --mode borrowed --sink mux
# Encode a raw clip and run every stream gate (accounting, our decoder, PSNR):
& $ex\nvenc_gate.exe clip.nv12 1920 1080 out\clip --codec hevc --preset p1 --tune ull `
    --rc cbr --bitrate 20000000 --bufsize 1frame --gop inf --bf 0 --zerolatency on --force-idr 30,90
```

### Byte identity against FFmpeg

At matched settings our HEVC stream is byte for byte FFmpeg's `hevc_nvenc` stream (the
hardware is deterministic, so any difference means a setting differs). The recipe, constant
QP:

```powershell
& $ex\nvenc_gate.exe clip.nv12 640 360 out\a --codec hevc --preset p4 --tune hq --profile main `
    --qp 23 --gop 30 --bf 2 --pic-timing on --slices 1
ffmpeg -f rawvideo -pix_fmt nv12 -s 640x360 -r 30 -i clip.nv12 -c:v hevc_nvenc -preset p4 -tune hq `
    -profile:v main -rc constqp -qp 23 -i_qfactor 1 -i_qoffset 0 -b_qfactor 1 -b_qoffset 0 -b:v 0 `
    -g 30 -bf 2 -f hevc out\a.ff.hevc
fc.exe /b out\a.hevc out\a.ff.hevc
```

Rate control (CBR/VBR) is matched the same way with `--rc`, `--bitrate`, `--maxrate` and
`--bufsize` on our side and `-rc`, `-b:v`, `-maxrate` and `-bufsize` on FFmpeg's (no
`-b:v 0`, no qfactor flags). A difference found this way is worth a report on its own.

VBR matches FFmpeg's bytes only with FFmpeg's starting QPs: its `-rc vbr` always sets
`-init_qpI 21 -init_qpP 26 -init_qpB 34` unless told otherwise, and under the low-latency
tunings they change the stream. Set `Bitrate::initial_qp = Some((21, 26, 34))` (or pass
`--init-qp 21,26,34` to `nvenc_gate`) to compare.

H.264 adds `--bitstream-restriction on` on our side. The Windows FFmpeg builds also need
`-s12m_tc 0`: their default time code changes the SPS and every picture timing SEI through an
NVENC API 13 field that this crate (API 12.1) does not have. AV1 needs only `-f obu` and the
constant-QP flags.

## Reporting a bug

Open an issue on Remade-With-Rust/remade_ffmpeg_rs titled `rusty_nvenc (Windows): ...`, or
comment on the draft PR, with:

- the output of `nvenc_probe` (GPU, driver API version) and of `nvidia-smi` (driver version);
- the exact `Config` (or the example command line) and the frame size and format;
- what happened: the full `Error` (`{e:?}`, which carries the driver's own text in
  `Error::Driver { detail }`), a panic message with `RUST_BACKTRACE=1`, or for a crash the
  exit code (`$LASTEXITCODE`, e.g. `-1073741819` is an access violation);
- if a stream is wrong: the stream file and, if you have it, FFmpeg's stream at the same
  settings;
- whether it repeats, and in how many runs.

A crash inside the driver (an access violation in `nvEncodeAPI64.dll` or `nvcuda.dll`)
is always our bug or a driver bug worth isolating: please send the smallest program that
does it.

## Known limits of this release

- **Input is host memory only** (NV12 or P010 byte slices, uploaded through CUDA). D3D11
  texture input (register, map, encode, no GPU-to-CPU-to-GPU round trip) is the next
  release's main item; Comet needs it.
- **The driver must be in `System32`.** A bare library name is looked for there only, so a
  DLL planted next to the program or in the working directory is never loaded. A driver
  elsewhere can be loaded by path with the `unsafe` `Driver::load_from`.
- **A one-frame VBV is not a hard ceiling.** Under CBR with a single-frame buffer the driver
  lets an IDR overshoot it on purpose (NVENC's `lowDelayKeyFrameScale`): 1.16 to 1.31 times
  the buffer on the dev machine. P pictures can run a few per cent over too, once the rate
  controller has caught up with a target the content did not need: up to 1.08 times at
  640x360 and 2 Mbit/s, none over at 1080p and 12 Mbit/s. FFmpeg's `hevc_nvenc` stream is the
  same bytes, so this is the driver's rate control, not this crate. `nvenc_gate` reports it
  (and fails on it only with `--vbv-strict`); `nvenc_lowlat` prints the largest picture
  against the buffer.
- **The first IDR after `reconfigure` is not forced**; ask for one with `force_keyframe` if
  the client needs it. `reconfigure` takes CBR and VBR only, not constant QP, and the driver
  may refuse a switch between modes.
- Not here: 4:4:4, lossless, H.264 10-bit (the hardware has none), AV1 tiles above one,
  hierarchical B-frames, adaptive quantization and lookahead knobs, HDR metadata, multi-GPU
  selection beyond `Config::device` (a CUDA ordinal).
- Width and height must be even.
- **With B-frames or lookahead the default output delay is 8** (2 when `b_frames = Some(0)`
  on P1-P5). 0.4's default of 2 left the GPU waiting on native Windows: at 1080p, 1.2 to 1.3
  times FFmpeg's wall time, against 0.63 to 1.03 with 8. Bytes do not change.
  The low-latency tunings default to 0, which is right for per-frame latency, but it halves
  throughput.
