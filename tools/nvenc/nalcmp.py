#!/usr/bin/env python3
"""Compare two H.264 or HEVC Annex B streams NAL unit by NAL unit.

Developer tool for the NVENC gates (tools/nvenc/gate.sh), never part of the
build. It answers the question a plain `cmp` cannot: when two encoders'
streams differ, is it the pictures (slice data) or only the headers and SEI
around them?

usage: python3 -I nalcmp.py [--hevc] <a.h264> <b.h264>

HEVC is assumed with --hevc, or when either file name ends in .hevc or .h265.
"""
import hashlib
import sys

H264 = {
    "names": {1: "slice", 5: "IDR slice", 6: "SEI", 7: "SPS", 8: "PPS", 9: "AUD", 12: "filler"},
    "type": lambda u: u[0] & 0x1F,
    "slice": lambda t: t in (1, 5),
    "sets": (7, 8),
}
HEVC = {
    "names": {0: "TRAIL_N", 1: "TRAIL_R", 19: "IDR_W_RADL", 20: "IDR_N_LP", 21: "CRA",
              32: "VPS", 33: "SPS", 34: "PPS", 35: "AUD", 38: "filler", 39: "prefix SEI",
              40: "suffix SEI"},
    "type": lambda u: (u[0] >> 1) & 0x3F,
    "slice": lambda t: t < 32,
    "sets": (32, 33, 34),
}
CODEC = H264
NAMES = H264["names"]


def nals(path):
    data = open(path, "rb").read()
    starts, i = [], 0
    while True:
        i = data.find(b"\x00\x00\x01", i)
        if i < 0:
            break
        starts.append(i + 3)
        i += 3
    out = []
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else len(data)
        while e > s and data[e - 1] == 0:
            e -= 1
        out.append(data[s:e])
    return out


def summary(units):
    counts = {}
    for u in units:
        t = CODEC["type"](u)
        n, size = counts.get(t, (0, 0))
        counts[t] = (n + 1, size + len(u))
    return ", ".join(
        f"{n} {NAMES.get(t, f'type {t}')} ({size} B)" for t, (n, size) in sorted(counts.items())
    )


def main():
    global CODEC, NAMES
    args = [x for x in sys.argv[1:] if x != "--hevc"]
    if "--hevc" in sys.argv or any(x.endswith((".hevc", ".h265")) for x in args):
        CODEC = HEVC
        NAMES = HEVC["names"]
    kind, is_slice = CODEC["type"], CODEC["slice"]
    a, b = nals(args[0]), nals(args[1])
    print(f"a: {summary(a)}")
    print(f"b: {summary(b)}")
    sa = [u for u in a if is_slice(kind(u))]
    sb = [u for u in b if is_slice(kind(u))]
    same = sum(1 for x, y in zip(sa, sb) if x == y)
    print(f"slices: {len(sa)} vs {len(sb)}; {same} byte-identical in order")
    for i, (x, y) in enumerate(zip(sa, sb)):
        if x != y:
            common = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            print(
                f"first differing slice: #{i}, sizes {len(x)} vs {len(y)}, "
                f"first differing byte {common}"
            )
            break
    for t in CODEC["sets"]:
        xa = [u for u in a if kind(u) == t]
        xb = [u for u in b if kind(u) == t]
        if xa and xb:
            verdict = "identical" if xa[0] == xb[0] else "different"
            print(f"{NAMES[t]}: {verdict} ({xa[0].hex()} vs {xb[0].hex()})")
    digest = lambda units: hashlib.sha256(b"".join(units)).hexdigest()[:16]
    print(f"slice data sha256: {digest(sa)} vs {digest(sb)}")


if __name__ == "__main__":
    main()
