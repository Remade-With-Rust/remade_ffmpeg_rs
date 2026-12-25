#!/usr/bin/env bash
# Linux half of the NVDEC layout proof. Developer tool, never part of the build.
#
#   NVDEC_HDR=<checkout of nv-codec-headers> bash tools/nvdec/dump.sh
#   CC=gcc bash tools/nvdec/dump.sh -   # another compiler, print to stdout only
#
# Fetches the pinned headers if they are not there, regenerates fields.inc.c
# from their text, compiles layout_dump.c against them, and writes
# crates/rusty_nvdec/src/abi/layout/linux_x86_64.in.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
hdr="${NVDEC_HDR:-$here/.hdr}"
inc="$hdr/include/ffnvcodec"

if [ ! -f "$inc/dynlink_nvcuvid.h" ]; then
    git clone --quiet --depth 1 --branch n12.1.14.1 https://github.com/FFmpeg/nv-codec-headers "$hdr"
fi
sha256sum --check --quiet <<SUMS
3a0e292708037cc5adeff656aeb42e0bda08d0ba1a39848a40ab6a48b079dc89  $inc/dynlink_cuviddec.h
12d37365b9b1860b07a5e4173e040b6a731a97e169ed883027e5123f760c3003  $inc/dynlink_nvcuvid.h
d8cfab3f51c765ef93772d37fe50c2c71d39d88c9ff878daf1a15a82f650adf1  $inc/dynlink_cuda.h
SUMS

exe="$(mktemp)"
trap 'rm -f "$exe"' EXIT
build() {
    "${CC:-clang}" -std=c11 -O0 -Wall -Wno-bitfield-constant-conversion -Wno-overflow \
        -I "$hdr/include" "$here/layout_dump.c" -o "$exe"
}
if [ "${1:-}" = "-" ]; then
    build
    "$exe"
else
    python3 -I "$here/gen_fields.py" "$inc" "$here/fields.inc.c"
    build
    out="$repo/crates/rusty_nvdec/src/abi/layout/linux_x86_64.in"
    "$exe" > "$out"
    echo "wrote $out ($(wc -l < "$out") lines)" >&2
fi
