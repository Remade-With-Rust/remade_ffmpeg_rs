#!/usr/bin/env bash
# Hardware: the features of API 12.2 and 13.0 (temporal filter, lookahead level,
# ultra-high-quality tuning) against FFmpeg's *_nvenc, byte for byte. Developer
# tool, never part of the build.
#
#   GATE=target/debug/examples/nvenc_gate bash tools/nvenc/gate_newer.sh <clip.nv12> <width> <height> [name filter]
#
# Each cell encodes the first FRAMES (60) frames with nvenc_gate --encode-only and
# with FFmpeg at the same settings, and compares the two files. It also checks that
# the feature did something: the bytes must differ from the same cell without it.
# FFmpeg's H.264 runs with -s12m_tc 0: its timecode option, on by default, changes one
# HRD field of the sequence header (time_offset_length), with or without the features.
# FFmpeg must be built against headers of API 13.0 or newer (9.1 is).
set -uo pipefail
clip="$1" w="$2" h="$3" only="${4:-}"
GATE="${GATE:-target/release/examples/nvenc_gate}" FFMPEG="${FFMPEG:-ffmpeg}"
OUT="${OUT:-nvenc-gate-out}" FRAMES="${FRAMES:-60}" FPS="${FPS:-50}"
mkdir -p "$OUT"
failed=0 ran=0
command -v "$GATE" > /dev/null || { echo "FAILED: no program at GATE=$GATE" >&2; exit 2; }

ours() { # out codec args...
    local out="$1" codec="$2"; shift 2
    local extra=()
    case $codec in
        h264) extra=(--profile high --slices 1 --pic-timing on --bitstream-restriction on) ;;
        hevc) extra=(--profile main --slices 1 --pic-timing on) ;;
    esac
    "$GATE" "$clip" "$w" "$h" "$out" --codec "$codec" --fps "$FPS" --frames "$FRAMES" --gop 150 \
        --encode-only "${extra[@]}" "$@" > "$out.log" 2>&1 && return
    echo "FAILED (exit $?): nvenc_gate for $out"; tail -5 "$out.log"
    return 1
}

cell() { # name codec qp|vbr "our feature args" "ffmpeg's" "our plain args"
    local name="$1" codec="$2" rc="$3" feature="$4" ff="$5" plain="${6:-}"
    [[ "$name" == *"$only"* ]] || return 0
    local ext=$codec fmt=$codec base ffbase
    [ "$codec" = av1 ] && ext=obu fmt=obu
    if [ "$rc" = vbr ]; then
        base="--rc vbr --bitrate 6000000 --maxrate 12000000 --bufsize 12000000"
        # The rate controller's first QPs are named on both sides: FFmpeg's own ones for
        # AV1's B-frames are others.
        local i=21 q=26 b=34; [ "$codec" = av1 ] && i=85 q=106 b=140
        base+=" --init-qp $i,$q,$b"
        ffbase="-rc vbr -b:v 6000k -maxrate 12000k -bufsize 12000k"
        ffbase+=" -init_qpI $i -init_qpP $q -init_qpB $b"
    else
        local qp=28; [ "$codec" = av1 ] && qp=120
        base="--qp $qp"
        ffbase="-rc constqp -qp $qp -i_qfactor 1 -i_qoffset 0 -b_qfactor 1 -b_qoffset 0 -b:v 0"
    fi
    local a="$OUT/$name.new" p="$OUT/$name.plain" f="$OUT/$name.ff.$ext"
    rm -f "$a".* "$p".* "$f"
    ran=$((ran + 1))
    ours "$a" "$codec" $base $feature && ours "$p" "$codec" $base $plain || { failed=$((failed + 1)); return; }
    "$FFMPEG" -nostdin -hide_banner -loglevel error -y -f rawvideo -pix_fmt nv12 -s "${w}x${h}" -r "$FPS" \
        -i "$clip" -frames:v "$FRAMES" -c:v "${codec}_nvenc" -preset p4 -tune hq \
        $([ "$codec" = h264 ] && echo -profile:v high -s12m_tc 0) $ffbase -g 150 $ff -f "$fmt" "$f" \
        || { echo "FAILED (exit $?): ffmpeg for $f"; failed=$((failed + 1)); return; }
    local verdict=IDENTICAL used=yes
    cmp -s "$a.$ext" "$f" || verdict=DIFFERS
    cmp -s "$a.$ext" "$p.$ext" && used=NO
    [ "$verdict" = IDENTICAL ] && [ "$used" = yes ] || failed=$((failed + 1))
    printf '%-18s ours %9s  ffmpeg %9s  %-9s  changes the stream: %s (without: %s)\n' "$name" \
        "$(stat -c %s "$a.$ext" 2>/dev/null)" "$(stat -c %s "$f" 2>/dev/null)" "$verdict" "$used" \
        "$(stat -c %s "$p.$ext" 2>/dev/null)"
    [ -n "${KEEP:-}" ] || rm -f "$a".* "$p".* "$f"
}

for rc in qp vbr; do
    for c in hevc av1; do
        cell "$c.uhq.$rc" $c $rc "--tune uhq" "-tune uhq"
    done
    for c in h264 hevc av1; do
        cell "$c.tf.$rc" $c $rc "--bf 4 --tf on" "-bf 4 -tf_level 4" "--bf 4"
        cell "$c.la3.$rc" $c $rc "--lookahead 16 --lookahead-level 3" \
            "-rc-lookahead 16 -lookahead_level 3" "--lookahead 16"
        cell "$c.tf+la1.$rc" $c $rc "--bf 4 --tf on --lookahead 16 --lookahead-level 1" \
            "-bf 4 -tf_level 4 -rc-lookahead 16 -lookahead_level 1" "--bf 4 --lookahead 16"
    done
    cell "hevc.uhq-notf.$rc" hevc $rc "--tune uhq --tf off" "-tune uhq -tf_level 0" "--tune uhq"
done
echo "$ran cells, $failed failed"
[ "$ran" -gt 0 ] || { echo "FAILED: no cell has '$only' in its name" >&2; exit 2; }
exit $((failed > 0))
