#!/usr/bin/env bash
# What lookahead and two passes cost in throughput: nvenc_bench with and
# without them, in alternating order, with the plain arm twice (base, base2)
# as the noise floor. Prints frames per second per run and the work counts;
# the bytes of an arm must be the same in every round. About a minute for one
# codec. Needs a GPU nobody else is using. Developer tool.
#
#   BENCH=target/release/examples/nvenc_bench bash tools/nvenc/rate_clock.sh <1080p.nv12> [h264|hevc|av1] [rounds]
set -uo pipefail
clip="$1" codec="${2:-hevc}" rounds="${3:-5}"
bench="${BENCH:-target/release/examples/nvenc_bench}"
common=(1920 1080 600 --codec "$codec" --preset p1 --bf 0 --cbr 12000000 --vbv 12000000 --preload --nohash)
failed=0
arm() {
    local name="$1" out
    shift
    if ! out="$("$bench" "$clip" "${common[@]}" "$@" 2>&1)"; then
        failed=$((failed + 1))
        echo "$codec $name FAILED: $out"
        return
    fi
    awk -F= -v n="$name" -v c="$codec" \
        '{v[$1]=$2} END {printf "%s %-7s fps %7s  packets %s  bytes %s\n", c, n, v["fps"], v["packets"], v["bytes"]}' <<< "$out"
}
arms=(base la16 qres full base2)
for ((r = 0; r < rounds; r++)); do
    order=("${arms[@]}")
    [ $((r % 2)) -eq 1 ] && order=(base2 full qres la16 base)
    for a in "${order[@]}"; do
        case $a in
        base | base2) arm "$a" ;;
        la16) arm "$a" --lookahead 16 ;;
        qres) arm "$a" --multipass qres ;;
        full) arm "$a" --multipass fullres ;;
        esac
    done
done
echo "$failed runs FAILED"
[ $failed -eq 0 ]
