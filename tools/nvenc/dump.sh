#!/usr/bin/env bash
# Linux half of the NVENC layout proof. Developer tool, never part of the build.
#
#   bash tools/nvenc/dump.sh            # clang (default), writes the committed dump
#   CC=gcc bash tools/nvenc/dump.sh -   # another compiler, print to stdout only
#
# Fetches the pinned header if it is not there, regenerates the enum lists from
# the header text, compiles layout_dump.c against the real header, and writes
# crates/rusty_nvenc/src/abi/layout/linux_x86_64.in.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
hdr="${NVENC_HDR:-$here/.hdr}"
tag="n12.1.14.1"
commit="7c8e7fc751f803c672b42c37d9199c8a4f98b327"
sha256="ffd219487aba9f2318989eb62657aae2f7ee984dfea6d245f81ae4f29d21c153"
sha256_cuda="d8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1"
header="$hdr/include/ffnvcodec/nvEncodeAPI.h"

if [ ! -f "$header" ]; then
    git clone --quiet --depth 1 --branch "$tag" https://github.com/FFmpeg/nv-codec-headers "$hdr"
fi
if [ -d "$hdr/.git" ]; then
    got="$(git -C "$hdr" rev-parse HEAD)"
    [ "$got" = "$commit" ] || { echo "header checkout is $got, want $commit" >&2; exit 1; }
fi
echo "$sha256  $header" | sha256sum --check --quiet
echo "$sha256_cuda  $hdr/include/ffnvcodec/dynlink_cuda.h" | sha256sum --check --quiet

python3 -I "$here/gen_enums.py" "$header" "$here/enums.inc.c" \
    "$repo/crates/rusty_nvenc/src/abi/enums.rs" >&2

cc="${CC:-clang}"
exe="$(mktemp)"
trap 'rm -f "$exe"' EXIT
"$cc" -std=c11 -O0 -Wall -Wno-bitfield-constant-conversion -Wno-overflow \
    -I "$hdr/include" "$here/layout_dump.c" -o "$exe"

if [ "${1:-}" = "-" ]; then
    "$exe"
else
    out="$repo/crates/rusty_nvenc/src/abi/layout/linux_x86_64.in"
    "$exe" > "$out"
    echo "wrote $out ($(wc -l < "$out") lines)" >&2
fi
