#!/usr/bin/env bash
# Times the host side of rusty_nvenc on a quiet machine: packet delay, the CUDA
# wait policy and the start of an encoder. Developer tool, never part of the
# build. Each part takes about a minute.
#
#   cargo build --release -p rusty_nvenc --example nvenc_delay --example nvenc_start
#   bash tools/nvenc/host_timing.sh delay [clip_1920x1080.nv12]
#   bash tools/nvenc/host_timing.sh wait  [clip_1920x1080.nv12]
#   OLD=/other/checkout/nvenc_start bash tools/nvenc/host_timing.sh start
#
# `delay` and `wait` alternate their arms, run the first arm twice under two
# names (what separates those is the noise) and fail if any arm's packets
# differ. `start` runs two builds of the same example in the order A B B A.
#
# Environment: BIN, the directory of the examples (default
# target/release/examples).
set -euo pipefail
part="${1:?delay, wait or start}"
BIN="${BIN:-target/release/examples}"
input=()
[ $# -ge 2 ] && input=(--input "$2")
case "$part" in
delay) # codec, B-frames: 6 arms x 2 rounds x 2 s
    "$BIN/nvenc_delay" --compare receive --codec hevc --bf 0 --rounds 2 "${input[@]}"
    "$BIN/nvenc_delay" --compare receive --codec h264 --bf 2 --rounds 2 "${input[@]}"
    "$BIN/nvenc_delay" --compare receive --codec av1 --bf 2 --rounds 2 "${input[@]}"
    ;;
wait)
    "$BIN/nvenc_delay" --compare wait --codec hevc --bf 0 --delay 0 --rounds 2 "${input[@]}"
    "$BIN/nvenc_delay" --compare wait --codec hevc --bf 0 --delay 0 --fps 0 --frames 500 --rounds 2 "${input[@]}"
    "$BIN/nvenc_delay" --compare wait --codec hevc --bf 0 --delay 2 --fps 0 --frames 500 --rounds 2 "${input[@]}"
    "$BIN/nvenc_delay" --compare wait --codec h264 --bf 2 --fps 0 --frames 500 --rounds 2 "${input[@]}"
    ;;
start)
    old="${OLD:?set OLD to the nvenc_start of the checkout to compare with}"
    for arm in old new new old old new new old; do
        case $arm in old) x="$old" ;; new) x="$BIN/nvenc_start" ;; esac
        "$x" 30 | sed "s/^/$arm /"
    done
    ;;
*) echo "unknown part $part" >&2; exit 2 ;;
esac
