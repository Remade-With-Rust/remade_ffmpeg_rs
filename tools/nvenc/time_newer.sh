#!/usr/bin/env bash
# Hardware: what the features of API 12.2 and 13.0 cost in encode speed. Developer
# tool, never part of the build.
#
#   BENCH=target/release/examples/nvenc_bench bash tools/nvenc/time_newer.sh <clip.nv12> <width> <height> [codec]
#
# Arms, one process each: P4 high quality (base), four B-frames (bf4), the temporal
# filter (tf), the filter with a 27-frame lookahead (tf+la), ultra high quality
# (uhq, HEVC and AV1) and base again (base2). ROUNDS (5) rounds, the order reversed
# in every other one. base against base2 is the noise floor: a difference between
# two arms that is not larger than it says nothing. The hash is the work count: it
# must be the same in every run of an arm, and base's in base2. About a minute at
# 1080p with the defaults. Run it with nothing else on the card.
set -euo pipefail
clip="$1" w="$2" h="$3" codec="${4:-hevc}"
BENCH="${BENCH:-target/release/examples/nvenc_bench}" ROUNDS="${ROUNDS:-5}" FRAMES="${FRAMES:-360}"
qp=27; [ "$codec" = av1 ] && qp=110
arms=(base bf4 tf tf+la uhq base2)
[ "$codec" = h264 ] && arms=(base bf4 tf tf+la base2)
flags() {
    case $1 in
        base | base2) ;;
        bf4) echo "--bf 4" ;;
        tf) echo "--bf 4 --tf on" ;;
        tf+la) echo "--bf 4 --tf on --lookahead 27" ;;
        uhq) echo "--tune uhq" ;;
    esac
}
log="$(mktemp)"; trap 'rm -f "$log"' EXIT
for ((r = 0; r < ROUNDS; r++)); do
    for ((i = 0; i < ${#arms[@]}; i++)); do
        a=${arms[$((r % 2 ? ${#arms[@]} - 1 - i : i))]}
        out=$("$BENCH" "$clip" "$w" "$h" "$FRAMES" --codec "$codec" --qp $qp --gop 150 --preload $(flags "$a"))
        echo "$a $(echo $out)" | tee -a "$log"
    done
done
echo "--- frames per second, every run (the hash: one per arm, or the work was not the same)"
for a in "${arms[@]}"; do
    awk -v a="$a" '$1 == a {
        for (i = 2; i <= NF; i++) { split($i, kv, "="); v[kv[1]] = kv[2] }
        runs = runs " " v["fps"]; f[++n] = v["fps"] + 0; if (!seen[v["fnv"]]++) hashes = hashes " " v["fnv"]
    }
    END {
        for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (f[j] < f[i]) { t = f[i]; f[i] = f[j]; f[j] = t }
        printf "%-6s median %7.1f  best %7.1f  runs%s  bytes %s  hash%s\n", a, f[int((n + 1) / 2)], f[n], runs, v["bytes"], hashes
    }' "$log"
done
