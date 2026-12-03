#!/usr/bin/env bash
# Brick B4's gate: do the capabilities rusty_nvenc reports agree with what
# FFmpeg's NVENC encoders will and will not do on this GPU? Developer tool,
# never part of the build.
#
#   bash tools/nvenc/caps_vs_ffmpeg.sh
#
# Environment:
#   PROBE   path to the nvenc_probe example binary (default: target/release/examples/nvenc_probe)
#   FFMPEG  an ffmpeg with the *_nvenc encoders (default: ffmpeg)
#
# `ffmpeg -h encoder=h264_nvenc` lists options and pixel formats that are
# compiled in, the same on every GPU. What a GPU supports only shows when
# FFmpeg is asked to encode: it queries the same driver capabilities and
# refuses what they rule out. So each row below predicts, from our
# capability value, whether a two-frame FFmpeg encode will be accepted, and
# then runs it. Limits are tested on both sides: the largest value that
# should work and the first that should not.
#
# Exit status: 0 if every row agrees.
set -uo pipefail
PROBE="${PROBE:-target/release/examples/nvenc_probe}"
FFMPEG="${FFMPEG:-ffmpeg}"

caps="$("$PROBE" --all)" || { echo "nvenc_probe failed"; exit 2; }
cap() { # codec NAME -> value, empty if the codec or the capability is absent
    awk -v c="[$1]" -v n="$2" '$1==c {on=1; next} /^\[/ {on=0} on && $1=="cap" && $2==n {print $4}' <<<"$caps"
}
# ff codec size pix_fmt [encoder options...] -> "yes" if a 2-frame encode works
ff() {
    local codec="$1" size="$2" fmt="$3"; shift 3
    if "$FFMPEG" -hide_banner -loglevel error -f lavfi -i "color=c=gray:s=$size:r=30" \
        -frames:v 2 -pix_fmt "$fmt" -c:v "${codec}_nvenc" "$@" -f null - >/dev/null 2>&1; then
        echo yes
    else
        echo no
    fi
}
rows=0 bad=0
row() { # codec, what, ours (yes/no), ffmpeg (yes/no)
    rows=$((rows + 1))
    local verdict=agree
    [ "$3" = "$4" ] || { verdict=DISAGREE; bad=$((bad + 1)); }
    printf '%-5s %-44s %-5s %-7s %s\n' "$1" "$2" "$3" "$4" "$verdict"
}
flag() { [ "${1:-0}" != 0 ] && echo yes || echo no; }

echo "ffmpeg: $("$FFMPEG" -hide_banner -version | head -1)"
echo "gpu:    $(grep '^cuda:' <<<"$caps" | sed 's/^cuda: context on device 0: //')"
echo "driver: $(grep '^driver: loaded' <<<"$caps" | sed 's/^driver: loaded, //')"
echo
printf '%-5s %-44s %-5s %-7s %s\n' codec "what is asked of FFmpeg" ours ffmpeg ""

have="$(grep '^codecs:' <<<"$caps")"
for codec in h264 hevc av1; do
    supported=no
    grep -qw "$codec" <<<"$have" && supported=yes
    row "$codec" "encode 1280x720 nv12" "$supported" "$(ff "$codec" 1280x720 nv12)"
    [ "$supported" = yes ] || continue

    row "$codec" "10-bit input (p010le)" "$(flag "$(cap "$codec" SUPPORT_10BIT_ENCODE)")" \
        "$(ff "$codec" 1280x720 p010le)"
    row "$codec" "4:4:4 input (yuv444p)" "$(flag "$(cap "$codec" SUPPORT_YUV444_ENCODE)")" \
        "$(ff "$codec" 1280x720 yuv444p)"
    row "$codec" "lossless (-tune lossless)" "$(flag "$(cap "$codec" SUPPORT_LOSSLESS_ENCODE)")" \
        "$(ff "$codec" 1280x720 nv12 -tune lossless)"
    row "$codec" "interlaced (-flags +ildct)" "$(flag "$(cap "$codec" SUPPORT_FIELD_ENCODING)")" \
        "$(ff "$codec" 1280x720 nv12 -flags +ildct)"
    row "$codec" "lookahead (-rc-lookahead 8)" "$(flag "$(cap "$codec" SUPPORT_LOOKAHEAD)")" \
        "$(ff "$codec" 1280x720 nv12 -rc-lookahead 8)"
    row "$codec" "temporal AQ (-temporal-aq 1)" "$(flag "$(cap "$codec" SUPPORT_TEMPORAL_AQ)")" \
        "$(ff "$codec" 1280x720 nv12 -temporal-aq 1)"
    row "$codec" "weighted prediction (-weighted_pred 1)" \
        "$(flag "$(cap "$codec" SUPPORT_WEIGHTED_PREDICTION)")" \
        "$(ff "$codec" 1280x720 nv12 -weighted_pred 1 -bf 0)"

    # B-frames: the largest count that should work, and one more.
    maxb="$(cap "$codec" NUM_MAX_BFRAMES)"
    if [ "$maxb" -gt 0 ]; then
        row "$codec" "B-frames at the limit (-bf $maxb)" yes "$(ff "$codec" 1280x720 nv12 -bf "$maxb")"
    fi
    row "$codec" "B-frames past the limit (-bf $((maxb + 1)))" no \
        "$(ff "$codec" 1280x720 nv12 -bf $((maxb + 1)))"
    # B-frames as references: the capability is a mask, bit 0 "each", bit 1 "middle".
    bref="$(cap "$codec" SUPPORT_BFRAME_REF_MODE)"
    if [ "$maxb" -gt 1 ]; then
        row "$codec" "B as reference, each (-b_ref_mode each)" "$(flag $((bref & 1)))" \
            "$(ff "$codec" 1280x720 nv12 -bf 2 -b_ref_mode each)"
        row "$codec" "B as reference, middle (-b_ref_mode middle)" "$(flag $((bref & 2)))" \
            "$(ff "$codec" 1280x720 nv12 -bf 2 -b_ref_mode middle)"
    fi

    # Size limits, each axis on its own.
    maxw="$(cap "$codec" WIDTH_MAX)" maxh="$(cap "$codec" HEIGHT_MAX)"
    row "$codec" "largest width (${maxw}x720)" yes "$(ff "$codec" "${maxw}x720" nv12)"
    row "$codec" "past the largest width ($((maxw + 2))x720)" no "$(ff "$codec" "$((maxw + 2))x720" nv12)"
    row "$codec" "largest height (1280x${maxh})" yes "$(ff "$codec" "1280x${maxh}" nv12)"
    row "$codec" "past the largest height (1280x$((maxh + 2)))" no "$(ff "$codec" "1280x$((maxh + 2))" nv12)"
    minw="$(cap "$codec" WIDTH_MIN)" minh="$(cap "$codec" HEIGHT_MIN)"
    eminw=$(((minw + 1) / 2 * 2)) eminh=$(((minh + 1) / 2 * 2))
    row "$codec" "smallest even size (${eminw}x${eminh})" yes "$(ff "$codec" "${eminw}x${eminh}" nv12)"
    # "Under the minimum" is probed a whole 16-pixel block lower, so that
    # rounding inside the driver cannot bring the size back up. For H.264 and
    # HEVC the driver then refuses, as the capability says. For AV1 on the
    # RTX 4060 it does not: the capability says 192x128, and the driver takes
    # sizes down to 144x128 and 192x80 (128x128 and 192x64 are refused). That
    # is not explained; the two AV1 rows are expected to disagree until it is
    # (docs/plans/nvenc-enc.md, section 11.7).
    row "$codec" "a block under the smallest width ($((eminw - 16))x${eminh})" no \
        "$(ff "$codec" "$((eminw - 16))x${eminh}" nv12)"
    row "$codec" "a block under the smallest height (${eminw}x$((eminh - 16)))" no \
        "$(ff "$codec" "${eminw}x$((eminh - 16))" nv12)"
done

echo
echo "pixel formats FFmpeg compiles in (the same on every GPU):"
for codec in h264 hevc av1; do
    echo "  $codec: $("$FFMPEG" -hide_banner -h "encoder=${codec}_nvenc" 2>/dev/null | sed -n 's/^ *Supported pixel formats: //p')"
    echo "  $codec input formats, ours: $(awk -v c="[$codec]" '$1==c {on=1; next} /^\[/ {on=0} on && /input formats:/ {sub(/^ *input formats: */, ""); print}' <<<"$caps")"
done
echo
echo "$rows rows, $bad disagree"
[ "$bad" -eq 0 ]
