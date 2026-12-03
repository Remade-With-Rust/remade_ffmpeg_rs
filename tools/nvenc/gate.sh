#!/usr/bin/env bash
# The stream gates of docs/plans/nvenc-enc.md section 5.2 for one clip, on a
# machine with an NVIDIA GPU. Developer tool, never part of the build.
#
#   QP=23 GOP=30 BF=0 PRESET=p4 PROFILE=main bash tools/nvenc/gate.sh <clip.nv12> <width> <height> <name> [extra nvenc_gate args]
#
# Environment:
#   GATE   path to the nvenc_gate example binary (default: target/release/examples/nvenc_gate)
#   OUT    output directory (default: ./nvenc-gate-out)
#   FFMPEG an ffmpeg with h264_nvenc (default: ffmpeg)
#   FF_EXTRA extra ffmpeg encoder options, for extra nvenc_gate args that have
#          an FFmpeg equivalent (for example --entropy cavlc and -coder cavlc)
#
# Both encoders are given the same settings. Three of them are not obvious and
# were found by diffing the two streams (docs/plans/nvenc-enc.md, section 11.1):
#   - FFmpeg's -qp sets the P QP only; the I and B QPs follow i_qfactor and
#     b_qfactor (defaults 0.8 and 1.25). They are set to 1 here.
#   - FFmpeg always asks for the picture timing SEI and one slice per picture,
#     and for the VUI bitstream restriction, which narrows the encoder's
#     motion search. nvenc_gate is told to do the same.
#   - FFmpeg passes its default bitrate (2 Mbit/s) even at constant QP and the
#     driver writes it into the HRD parameters; -b:v 0 leaves it out.
#
# What it does, and which gate each step is:
#   1. nvenc_gate encodes the clip, decodes it with rusty_h264, checks frame
#      accounting and PSNR.                                  gates 1, 3, 4
#   2. FFmpeg decodes the same stream; the frames must be byte-identical to
#      rusty_h264's.                                               gate 2
#   3. The same encode again; are the two bitstreams identical?    gate 5a
#   4. ffmpeg -c:v h264_nvenc with matching settings; compare bytes, size
#      and PSNR (computed by nvenc_gate, not by FFmpeg).           gate 5b
#
# Exit status: 0 if gates 1 to 4 pass. Gate 5 is a finding, not a pass/fail.
set -uo pipefail

clip="$1" w="$2" h="$3" name="$4"
shift 4
QP="${QP:-23}" GOP="${GOP:-30}" BF="${BF:-0}" PRESET="${PRESET:-p4}" PROFILE="${PROFILE:-main}"
ours=(--qp "$QP" --gop "$GOP" --bf "$BF" --preset "$PRESET" --profile "$PROFILE"
      --slices 1 --pic-timing on --bitstream-restriction on)
GATE="${GATE:-target/release/examples/nvenc_gate}"
OUT="${OUT:-nvenc-gate-out}"
FFMPEG="${FFMPEG:-ffmpeg}"
mkdir -p "$OUT"
a="$OUT/$name.a" b="$OUT/$name.b" ff="$OUT/$name.ff"
rm -f "$a".* "$b".* "$ff".*
fail=0
kv() { grep -m1 "^$2=" "$1" | cut -d= -f2-; }

echo "== $name: ${w}x${h}, qp $QP, gop $GOP, bf $BF, preset $PRESET, profile $PROFILE $*"

# 1. Our encode, our decode, accounting, PSNR.
"$GATE" "$clip" "$w" "$h" "$a" "${ours[@]}" "$@" > "$a.log" 2>&1
status=$?
grep -E "^(encoder:|stream:|psnr:|GATE FAIL|ENCODE ERROR)" "$a.log"
if [ $status -ne 0 ]; then
    echo "gates 1/3/4: FAIL (nvenc_gate exit $status)"
    fail=1
else
    echo "gates 1/3/4: PASS (rusty_h264 decoded $(kv "$a.log" decoded) of $(kv "$a.log" frames) frames)"
fi
[ -s "$a.h264" ] || { echo "no stream written; stopping"; exit 1; }

# 2. FFmpeg decodes the same stream to the same frames.
"$FFMPEG" -hide_banner -loglevel error -y -i "$a.h264" -fps_mode passthrough \
    -pix_fmt yuv420p -f rawvideo "$a.ffdec.yuv"
if [ -s "$a.dec.yuv" ] && cmp -s "$a.dec.yuv" "$a.ffdec.yuv"; then
    echo "gate 2: PASS (FFmpeg's decode is byte-identical to rusty_h264's, $(stat -c %s "$a.ffdec.yuv") bytes)"
else
    echo "gate 2: FAIL (rusty_h264 $(stat -c %s "$a.dec.yuv" 2>/dev/null) bytes, FFmpeg $(stat -c %s "$a.ffdec.yuv" 2>/dev/null) bytes)"
    cmp "$a.dec.yuv" "$a.ffdec.yuv" 2>&1 | head -1
    fail=1
fi

# 3. Determinism: the same encode twice.
"$GATE" "$clip" "$w" "$h" "$b" "${ours[@]}" "$@" > "$b.log" 2>&1
if cmp -s "$a.h264" "$b.h264"; then
    echo "gate 5a: two runs of ours are byte-identical ($(stat -c %s "$a.h264") bytes, sha256 $(sha256sum "$a.h264" | cut -c1-16))"
else
    echo "gate 5a: two runs of ours DIFFER ($(stat -c %s "$a.h264") vs $(stat -c %s "$b.h264") bytes)"
fi

# 4. FFmpeg's NVENC path at matching settings. FFmpeg's way to ask for
# intra-only is -g 0; its -g 1 leaves the preset's B-frames in place and the
# driver refuses the combination.
ff_gop="$GOP"
[ "$GOP" = 1 ] && ff_gop=0
"$FFMPEG" -hide_banner -loglevel error -y -f rawvideo -pix_fmt nv12 -s "${w}x${h}" -r 30 -i "$clip" \
    -c:v h264_nvenc -preset "$PRESET" -tune hq -profile:v "$PROFILE" -rc constqp -qp "$QP" \
    -i_qfactor 1 -i_qoffset 0 -b_qfactor 1 -b_qoffset 0 -b:v 0 -g "$ff_gop" -bf "$BF" \
    ${FF_EXTRA:-} -f h264 "$ff.h264"
if [ -s "$ff.h264" ]; then
    "$FFMPEG" -hide_banner -loglevel error -y -i "$ff.h264" -fps_mode passthrough \
        -pix_fmt yuv420p -f rawvideo "$ff.ffdec.yuv"
    "$GATE" psnr "$clip" "$w" "$h" "$ff.ffdec.yuv" > "$ff.psnr"
    "$GATE" decode "$ff.h264" "$ff.dec.yuv" > "$ff.ours" 2>&1
    ours_bytes=$(stat -c %s "$a.h264") ff_bytes=$(stat -c %s "$ff.h264")
    if cmp -s "$a.h264" "$ff.h264"; then
        echo "gate 5b: ours and ffmpeg h264_nvenc are BYTE-IDENTICAL ($ours_bytes bytes)"
    else
        first=$(cmp "$a.h264" "$ff.h264" 2>/dev/null | head -1 | sed 's/.*differ: //')
        echo "gate 5b: ours $ours_bytes bytes, ffmpeg h264_nvenc $ff_bytes bytes; first difference: ${first:-length only}"
    fi
    echo "         PSNR Y/U/V ours $(kv "$a.log" psnr_y)/$(kv "$a.log" psnr_u)/$(kv "$a.log" psnr_v), ffmpeg $(kv "$ff.psnr" psnr_y)/$(kv "$ff.psnr" psnr_u)/$(kv "$ff.psnr" psnr_v)"
    if cmp -s "$ff.dec.yuv" "$ff.ffdec.yuv"; then
        echo "         rusty_h264 decodes ffmpeg's stream to the same frames as FFmpeg does"
    else
        echo "         rusty_h264 on ffmpeg's stream: $(cat "$ff.ours" | tr '\n' ' ') (differs from FFmpeg's decode)"
    fi
else
    echo "gate 5b: ffmpeg h264_nvenc produced no stream"
fi
exit $fail
