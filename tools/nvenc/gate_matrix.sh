#!/usr/bin/env bash
# Runs tools/nvenc/gate.sh over a set of clips and settings and prints one
# line per cell. Developer tool, never part of the build.
#
#   CLIPS=/path/to/clips bash tools/nvenc/gate_matrix.sh
#
# CLIPS must hold raw NV12 files named <name>_<width>x<height>.nv12, for
# example made with
#   ffmpeg -f lavfi -i testsrc2=size=1280x720:rate=30 -frames:v 60 -pix_fmt nv12 -f rawvideo testsrc2_1280x720.nv12
#
# Every clip runs at the base settings (Main profile, QP 23, GOP 30, no
# B-frames, preset P4). The first clip also runs the variations: profiles,
# entropy coder, B-frames, QP, presets. Output files are deleted after each
# cell; the full log of each cell stays in $OUT.
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLIPS="${CLIPS:?set CLIPS to a directory of <name>_<w>x<h>.nv12 files}"
export OUT="${OUT:-nvenc-gate-out}"
mkdir -p "$OUT"
total=0 failed=0 identical=0

cell() { # name clip w h [VAR=value ...] [-- extra nvenc_gate args]
    local name="$1" clip="$2" w="$3" h="$4"
    shift 4
    local env=() extra=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do env+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    extra=("$@")
    total=$((total + 1))
    env "${env[@]}" bash "$here/gate.sh" "$clip" "$w" "$h" "$name" "${extra[@]}" > "$OUT/$name.txt" 2>&1
    local status=$?
    [ $status -eq 0 ] || failed=$((failed + 1))
    grep -q "BYTE-IDENTICAL" "$OUT/$name.txt" && identical=$((identical + 1))
    local g134 g2 g5a g5b psnr bytes
    g134=$(grep -o "gates 1/3/4: [A-Z]*" "$OUT/$name.txt" | cut -d' ' -f3)
    g2=$(grep -o "gate 2: [A-Z]*" "$OUT/$name.txt" | cut -d' ' -f3)
    g5a=$(grep -q "two runs of ours are byte-identical" "$OUT/$name.txt" && echo same || echo DIFFER)
    g5b=$(grep -q "BYTE-IDENTICAL" "$OUT/$name.txt" && echo identical || echo differs)
    psnr=$(sed -n 's/^psnr: mean Y \([0-9.]*\) U \([0-9.]*\) V \([0-9.]*\).*/\1\/\2\/\3/p' "$OUT/$name.txt")
    bytes=$(sed -n 's/^stream: \([0-9]*\) bytes.*/\1/p' "$OUT/$name.txt")
    printf '%-28s decode+psnr+accounting %-4s  ffmpeg-decode %-4s  rerun %-6s  vs-ffmpeg-nvenc %-9s  %9s B  PSNR %s\n' \
        "$name" "${g134:-?}" "${g2:-?}" "$g5a" "$g5b" "${bytes:-?}" "${psnr:-?}"
    rm -f "$OUT/$name".a.* "$OUT/$name".b.* "$OUT/$name".ff.*
}

first=1
for clip in "$CLIPS"/*.nv12; do
    base="$(basename "$clip" .nv12)"
    size="${base##*_}"
    w="${size%x*}" h="${size#*x}"
    cell "$base" "$clip" "$w" "$h"
    if [ $first -eq 1 ]; then
        first=0
        cell "$base.high" "$clip" "$w" "$h" PROFILE=high
        # FFmpeg has no switch for the 8x8 transform, so this cell cannot
        # match its bytes; it is here for the two decoders.
        cell "$base.high-no8x8" "$clip" "$w" "$h" PROFILE=high -- --t8x8 off
        cell "$base.baseline" "$clip" "$w" "$h" PROFILE=baseline
        cell "$base.cavlc" "$clip" "$w" "$h" "FF_EXTRA=-coder cavlc" -- --entropy cavlc
        cell "$base.bf2" "$clip" "$w" "$h" BF=2
        cell "$base.bf3-high" "$clip" "$w" "$h" BF=3 PROFILE=high
        cell "$base.bf4-high" "$clip" "$w" "$h" BF=4 PROFILE=high
        cell "$base.qp10" "$clip" "$w" "$h" QP=10
        cell "$base.qp35" "$clip" "$w" "$h" QP=35 -- --min-psnr 30
        cell "$base.gop1" "$clip" "$w" "$h" GOP=1
        cell "$base.p1" "$clip" "$w" "$h" PRESET=p1
        cell "$base.p7" "$clip" "$w" "$h" PRESET=p7
        cell "$base.late" "$clip" "$w" "$h" BF=2 -- --late
        cell "$base.stride" "$clip" "$w" "$h" -- --stride-pad 40
        cell "$base.color709" "$clip" "$w" "$h" \
            "FF_EXTRA=-vf setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv" -- --color 1,1,1,0
        cell "$base.refs5" "$clip" "$w" "$h" PROFILE=high "FF_EXTRA=-dpb_size 5" -- --refs 5
        # Intra refresh has no cell: rusty_h264 1.0.0, which gates 1 and 3
        # decode with, does not decode such a stream exactly yet. Run it by
        # hand and go by gate 2 (FFmpeg): FF_EXTRA="-intra-refresh 1" with
        # --intra-refresh 30,29,0.
    fi
done
echo "$total cells: $((total - failed)) pass gates 1 to 4, $identical byte-identical to ffmpeg h264_nvenc"
[ $failed -eq 0 ]
