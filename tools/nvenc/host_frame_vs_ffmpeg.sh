#!/usr/bin/env bash
# Planar 4:2:0 and BGRA from CPU memory against FFmpeg, which is given the
# same raw pictures. Developer tool, needs an NVIDIA GPU.
#
#   bash tools/nvenc/host_frame_vs_ffmpeg.sh <clip any ffmpeg reads> <WxH> <frames> [out dir]
#
# HOST_FRAME is the nvenc_host_frame example (default: target/debug/examples).
# yuv420p must be identical. For BGRA the picture data must be: FFmpeg also
# may write colour labels into its headers, so every NAL unit but the parameter
# sets is compared. For AV1 the labels are in the sequence header, and
# obucmp.py must find the pictures identical.
#
# BGRA is compared up to 640x360 only. FFmpeg labels the colours in its stream
# and ours has no label: at 1920x1080 the driver then converts the two with
# different matrices, so the pictures cannot match.
set -uo pipefail
clip="$1" size="$2" frames="$3" out="${4:-nvenc-host-frame-out}"
HOST_FRAME="${HOST_FRAME:-target/debug/examples/nvenc_host_frame}"
FFMPEG="${FFMPEG:-ffmpeg}"
# Linux has `python3`, Windows often only `python`.
PYTHON="${PYTHON:-$(python3 -c '' 2>/dev/null && echo python3 || echo python)}"
here="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$out"
ff() { "$FFMPEG" -hide_banner -loglevel error -nostdin -y "$@"; }
failed=0
bad() { echo "FAILED: $*"; failed=$((failed + 1)); }
formats=(yuv420p bgra)
[ "${size#*x}" -gt 360 ] && { formats=(yuv420p); echo "bgra: skipped above 640x360, see the top of this script"; }
for fmt in "${formats[@]}"; do
    raw="$out/clip.$fmt"
    ff -i "$clip" -frames:v "$frames" -pix_fmt "$fmt" -f rawvideo "$raw" || { bad "$fmt: reading the clip"; continue; }
    pix=$fmt; [ "$fmt" = bgra ] && pix=bgr0
    for codec in h264 hevc av1; do
        qp=27 f=$codec
        profile=(-profile:v main) # and no clock timestamps, which newer FFmpegs add
        [ "$codec" = h264 ] && profile+=(-s12m_tc 0)
        [ "$codec" = av1 ] && qp=100 f=obu profile=()
        # Never compare what an earlier run left behind.
        rm -f "$out/ours.$fmt.$codec" "$out/ffmpeg.$fmt.$codec"
        "$HOST_FRAME" $fmt $codec "$raw" "$size" "$out/ours.$fmt.$codec" >/dev/null || { bad "$fmt $codec: nvenc_host_frame"; continue; }
        ff -f rawvideo -pix_fmt $pix -s "$size" -r 30 -i "$raw" -c:v ${codec}_nvenc -preset p4 -tune hq "${profile[@]}" \
            -rc constqp -qp $qp -i_qfactor 1 -b_qfactor 1 -b:v 0 -g 30 -bf 0 -f $f "$out/ffmpeg.$fmt.$codec" || { bad "$fmt $codec: ffmpeg"; continue; }
        if [ "$fmt $codec" = "bgra av1" ]; then
            # The line about the pictures counts, not obucmp.py's exit code;
            # e3b0c442... is the hash of no picture at all.
            pictures=$("$PYTHON" "$here/obucmp.py" "$out/ours.$fmt.$codec" "$out/ffmpeg.$fmt.$codec" | grep '^pictures ')
            echo "$fmt $codec: ${pictures:-obucmp.py found no pictures line}"
            case "$pictures" in
                *e3b0c44298fc1c14*) bad "$fmt $codec: a stream without pictures" ;;
                *": IDENTICAL "*) ;;
                *) bad "$fmt $codec: comparison" ;;
            esac
            continue
        fi
        "$PYTHON" - "$fmt" "$codec" "$out/ours.$fmt.$codec" "$out/ffmpeg.$fmt.$codec" <<'PY' || bad "$fmt $codec: comparison"
import re, sys
fmt, codec, a, b = sys.argv[1:]
a, b = open(a, "rb").read(), open(b, "rb").read()
if not a or not b:
    sys.exit(f"{fmt} {codec}: an empty stream, {len(a)} and {len(b)} bytes")
if a == b:
    print(f"{fmt} {codec}: {len(a)} bytes, identical")
    sys.exit(0)
if codec == "av1":
    print(f"{fmt} {codec}: {len(a)} and {len(b)} bytes, DIFFER")
    sys.exit(1)
skip = {7, 8} if codec == "h264" else {32, 33, 34}
def nals(s):
    parts = [p.rstrip(b"\0") for p in re.split(b"\0\0\1", s) if p.rstrip(b"\0")]
    kind = (lambda p: p[0] & 31) if codec == "h264" else (lambda p: p[0] >> 1 & 63)
    return [p for p in parts if kind(p) not in skip]
same = nals(a) == nals(b)
print(f"{fmt} {codec}: {len(a)} and {len(b)} bytes, {len(nals(a))} NAL units besides the headers",
      "identical" if same else "DIFFER")
sys.exit(not (same and fmt == "bgra"))
PY
    done
done
echo "$failed failed"
[ "$failed" -eq 0 ]
