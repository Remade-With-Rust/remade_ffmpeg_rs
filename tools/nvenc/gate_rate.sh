#!/usr/bin/env bash
# Rate control options against FFmpeg's *_nvenc: runs tools/nvenc/gate.sh for
# constant quality, QP limits, lookahead and two passes, and prints one line
# per cell. Developer tool, never part of the build.
#
#   GATE=target/debug/examples/nvenc_gate bash tools/nvenc/gate_rate.sh <clip.nv12> <width> <height> [cell-name-pattern]
#
# Pass a clip with a scene cut, or the adaptive I-frames have nothing to do.
# Every cell must pass gates 1 to 4 and, but for one, be byte-identical to
# FFmpeg.
#
# Notes on FFmpeg's side, found by comparing the streams:
#   - -b:v 0 goes with -cq, or the default bitrate stays the target.
#   - Its VBR always sets starting QPs, by default (21, 26, 34), and derives
#     others from -qmin, -qmax and the I and B factors. Both sides are given
#     them here, so that a cell tests one option.
#   - -qmax does nothing without -qmin.
#   - -bufsize does nothing with -cq. Ours keeps to the buffer, so the cell
#     cq20.cap.buf is a known difference: it is counted apart, not as a match.
#   - -bufsize defaults to twice the bitrate, so it is always given here.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
clip="$1" w="$2" h="$3" only="${4:-.}"
export OUT="${OUT:-nvenc-gate-out}"
mkdir -p "$OUT"
total=0 bad=0 known=0

cell() { # name codec preset bframes "our arguments" "ffmpeg options" ["known" if the bytes must differ]
    local name="$2.$1" codec="$2" preset="$3" bf="$4" ours="$5" ff="$6"
    [[ "$name" =~ $only ]] || return 0
    total=$((total + 1))
    # The Windows builds of FFmpeg write a time code into H.264 by default.
    [ "$codec" = h264 ] && ff="$ff -s12m_tc 0"
    # shellcheck disable=SC2086
    CODEC=$codec PRESET=$preset BF=$bf GOP=50 FF_EXTRA="$ff" \
        bash "$here/gate.sh" "$clip" "$w" "$h" "$name" --min-psnr 20 $ours > "$OUT/$name.txt" 2>&1
    local status=$? same=differs
    grep -q BYTE-IDENTICAL "$OUT/$name.txt" && same=identical
    grep -q "produced no stream" "$OUT/$name.txt" && same=FAILED
    if [ $status -eq 0 ] && [ $same = differs ] && [ -n "${7:-}" ]; then
        same=differs-as-known known=$((known + 1))
    elif [ $status -ne 0 ] || [ $same != identical ] || [ -n "${7:-}" ]; then
        bad=$((bad + 1))
    fi
    printf '%-26s gates 1-4 %-6s  vs-ffmpeg %-16s  %8s B  sha256 %s  PSNR %s\n' "$name" \
        "$([ $status -eq 0 ] && echo PASS || echo FAILED)" $same \
        "$(sed -n 's/^stream: \([0-9]*\) bytes.*/\1/p' "$OUT/$name.txt")" \
        "$(sed -n 's/.*sha256 \([0-9a-f]*\)).*/\1/p' "$OUT/$name.txt")" \
        "$(sed -n 's/^psnr: mean Y \([0-9.]*\) .*/\1/p' "$OUT/$name.txt")"
    rm -f "$OUT/$name".a.* "$OUT/$name".b.* "$OUT/$name".ff.*
}

# The option between two cells has to change the stream; with "report" it is
# only said whether it does. Nothing if either cell was not asked for.
differ() { # cell cell ["report"]
    [[ "$1" =~ $only ]] && [[ "$2" =~ $only ]] || return 0
    local a b
    a="$(sed -n 's/.*sha256 \([0-9a-f]*\)).*/\1/p' "$OUT/$1.txt")"
    b="$(sed -n 's/.*sha256 \([0-9a-f]*\)).*/\1/p' "$OUT/$2.txt")"
    if [ -n "$a" ] && [ -n "$b" ] && [ "$a" != "$b" ]; then
        echo "$1 and $2 are different streams"
    elif [ -n "$a" ] && [ "$a" = "$b" ] && [ "${3:-}" = report ]; then
        echo "$1 and $2 are the same stream"
    else
        echo "$1 and $2: FAILED, no difference"
        bad=$((bad + 1)) total=$((total + 1))
    fi
}

v="--rc vbr --bitrate 1500000 --maxrate 3000000 --bufsize 3000000"
fv="-init_qpI 21 -init_qpP 26 -init_qpB 34 -rc vbr -b:v 1500000 -maxrate 3000000 -bufsize 3000000"
c="--rc cbr --bitrate 1500000 --bufsize 1500000"
fc="-rc cbr -b:v 1500000 -bufsize 1500000"
i="--init-qp 21,26,34"
fi="-init_qpI 21 -init_qpP 26 -init_qpB 34"
for codec in h264 hevc av1; do
    # Constant quality. For AV1 at 22 and lower the driver names a level that
    # libaom refuses (see Av1Options::level), so 5.1 is set on both sides.
    l="" fl=""
    [ $codec = av1 ] && l="--av1-level 13" fl="-level 5.1"
    cell cq28 $codec p4 0 "--cq 28 $i" "$fi -rc vbr -cq 28"
    cell cq28.bf2 $codec p4 2 "--cq 28 $i" "$fi -rc vbr -cq 28"
    cell cq24.5 $codec p1 0 "--cq 24.5 $i" "$fi -rc vbr -cq 24.5"
    cell cq20.cap $codec p4 0 "$l --cq 20 --maxrate 1500000 $i" "$fi $fl -rc vbr -cq 20 -maxrate 1500000"
    cell cq20.cap.bf2 $codec p4 2 "$l --cq 20 --maxrate 1500000 $i" \
        "$fi $fl -rc vbr -cq 20 -maxrate 1500000 -bufsize 750000"
    cell cq20.cap.buf $codec p4 2 "$l --cq 20 --maxrate 1500000 --bufsize 750000 $i" \
        "$fi $fl -rc vbr -cq 20 -maxrate 1500000 -bufsize 750000" known
    cell cq28.aq $codec p4 2 "--cq 28 --spatial-aq 8 --temporal-aq on $i" \
        "$fi -rc vbr -cq 28 -spatial-aq 1 -aq-strength 8 -temporal-aq 1"
    cell cq28.la.2p $codec p4 2 "--cq 28 --lookahead 16 --multipass fullres $i" \
        "$fi -rc vbr -cq 28 -rc-lookahead 16 -multipass fullres"
    # QP limits. FFmpeg derives the starting QPs: see the notes. AV1's scale
    # goes to 255, FFmpeg's -qmin to 69: with a rate high enough 60 is reached.
    m="$v" fm="$fv" q=30
    [ $codec = av1 ] && q=60 m="--rc vbr --bitrate 12000000 --maxrate 24000000 --bufsize 24000000" \
        fm="-rc vbr -b:v 12000000 -maxrate 24000000 -bufsize 24000000"
    iq="--init-qp $q" fq="-init_qpI $q -init_qpP $q -init_qpB $q"
    cell vbr.qmin $codec p4 0 "$m --qmin $q $iq" "$fm -qmin $q $fq"
    cell vbr.qmin.off $codec p4 0 "$m $iq" "$fm $fq"
    differ $codec.vbr.qmin $codec.vbr.qmin.off
    cell vbr.qmin.qmax $codec p4 2 "$v --qmin 20 --qmax 34 $i" "$fv -qmin 20 -qmax 34"
    cell cq20.qmin.qmax $codec p4 0 "$l --cq 20 --qmin 24 --qmax 36 --init-qp 27" "$fi $fl -rc vbr -cq 20 -qmin 24 -qmax 36 -init_qpI 27 -init_qpP 27 -init_qpB 27"
    # Two passes.
    for m in qres fullres; do
        cell vbr.$m $codec p4 2 "$v --multipass $m $i" "$fv -multipass $m"
        cell cbr.$m $codec p1 0 "$c --multipass $m" "$fc -multipass $m"
    done
    # Lookahead.
    cell vbr.la8 $codec p1 0 "$v --lookahead 8 $i" "$fv -rc-lookahead 8"
    cell vbr.la28.bf3 $codec p4 3 "$v --lookahead 28 $i" "$fv -rc-lookahead 28"
    cell vbr.la16.fixed $codec p5 2 "$v --lookahead 16 --scenecut off --b-adapt off $i" \
        "$fv -rc-lookahead 16 -no-scenecut 1 -b_adapt 0"
    cell vbr.la16 $codec p5 2 "$v --lookahead 16 $i" "$fv -rc-lookahead 16"
    cell vbr.la16.nobadapt $codec p5 2 "$v --lookahead 16 --b-adapt off $i" "$fv -rc-lookahead 16 -b_adapt 0"
    differ $codec.vbr.la16 $codec.vbr.la16.nobadapt report
    cell cbr.la16 $codec p3 2 "$c --lookahead 16" "$fc -rc-lookahead 16"
    cell qp.la16 $codec p4 2 "--lookahead 16" "-rc-lookahead 16"
done
echo "$total cells: $((total - bad - known)) byte-identical, $known known to differ, $bad FAILED"
[ $total -gt 0 ] && [ $bad -eq 0 ]
