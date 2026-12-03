#!/usr/bin/env python3
"""Compare two H.264 Annex B streams NAL unit by NAL unit.

Developer tool for the NVENC gates (tools/nvenc/gate.sh), never part of the
build. It answers the question a plain `cmp` cannot: when two encoders'
streams differ, is it the pictures (slice data) or only the headers and SEI
around them?

usage: python3 -I nalcmp.py <a.h264> <b.h264>
"""
import hashlib
import sys

NAMES = {1: "slice", 5: "IDR slice", 6: "SEI", 7: "SPS", 8: "PPS", 9: "AUD", 12: "filler"}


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
        t = u[0] & 0x1F
        n, size = counts.get(t, (0, 0))
        counts[t] = (n + 1, size + len(u))
    return ", ".join(
        f"{n} {NAMES.get(t, f'type {t}')} ({size} B)" for t, (n, size) in sorted(counts.items())
    )


def main():
    a, b = nals(sys.argv[1]), nals(sys.argv[2])
    print(f"a: {summary(a)}")
    print(f"b: {summary(b)}")
    sa = [u for u in a if u[0] & 0x1F in (1, 5)]
    sb = [u for u in b if u[0] & 0x1F in (1, 5)]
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
    for t in (7, 8):
        xa = [u for u in a if u[0] & 0x1F == t]
        xb = [u for u in b if u[0] & 0x1F == t]
        if xa and xb:
            verdict = "identical" if xa[0] == xb[0] else "different"
            print(f"{NAMES[t]}: {verdict} ({xa[0].hex()} vs {xb[0].hex()})")
    digest = lambda units: hashlib.sha256(b"".join(units)).hexdigest()[:16]
    print(f"slice data sha256: {digest(sa)} vs {digest(sb)}")


if __name__ == "__main__":
    main()
