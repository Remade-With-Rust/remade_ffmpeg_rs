#!/usr/bin/env python3
"""Compare two AV1 low-overhead OBU streams OBU by OBU.

Developer tool for the NVENC gates (tools/nvenc/gate.sh with CODEC=av1),
never part of the build; the AV1 twin of nalcmp.py. It answers the question
a plain `cmp` cannot: when two encoders' streams differ, is it the pictures
(frame and tile group OBUs) or only the sequence headers, temporal
delimiters and metadata around them?

usage: python3 -I obucmp.py <a.obu> <b.obu>

Both files are raw low-overhead OBU streams (`ffmpeg -f obu`, or the
concatenated packets of rusty_nvenc), every OBU with its size field. The
streams are cut into temporal units at temporal delimiters; units are
compared in order, and inside the first unit that differs, OBU by OBU.
"""
import hashlib
import sys

NAMES = {
    1: "sequence header",
    2: "temporal delimiter",
    3: "frame header",
    4: "tile group",
    5: "metadata",
    6: "frame",
    7: "redundant frame header",
    8: "tile list",
    15: "padding",
}
PICTURES = (3, 4, 6, 7)


def obus(path):
    """(type, whole OBU bytes, payload bytes) for every OBU of a file."""
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        start, header = i, data[i]
        i += 1
        if header & 0x80:
            sys.exit(f"{path}: forbidden bit set in the OBU at byte {start}")
        kind = (header >> 3) & 0x0F
        if header & 0x04:
            i += 1  # extension byte
        if not header & 0x02:
            sys.exit(f"{path}: OBU at byte {start} has no size field")
        size = shift = 0
        while True:
            if i >= len(data):
                sys.exit(f"{path}: size field of the OBU at byte {start} is cut short")
            b = data[i]
            i += 1
            size |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                break
        end = i + size
        if end > len(data):
            sys.exit(f"{path}: OBU at byte {start} runs past the end")
        out.append((kind, data[start:end], data[i:end]))
        i = end
    return out


def temporal_units(units):
    tus, cur = [], []
    for u in units:
        if u[0] == 2 and cur:
            tus.append(cur)
            cur = []
        cur.append(u)
    if cur:
        tus.append(cur)
    return tus


def frame_kind(payload):
    """Shown/hidden and frame type from the first bits of a frame header."""
    if not payload:
        return "empty"
    b = payload[0]
    if b & 0x80:
        return "show_existing_frame"
    ftype = ("KEY", "INTER", "INTRA_ONLY", "SWITCH")[(b >> 5) & 3]
    return f"{ftype}{'' if b & 0x10 else ' hidden'}"


def summary(units):
    counts = {}
    for kind, whole, _ in units:
        n, size = counts.get(kind, (0, 0))
        counts[kind] = (n + 1, size + len(whole))
    return ", ".join(
        f"{n} {NAMES.get(k, f'type {k}')} ({size} B)" for k, (n, size) in sorted(counts.items())
    )


def digest(units, pick):
    h = hashlib.sha256()
    for kind, whole, _ in units:
        if pick(kind):
            h.update(whole)
    return h.hexdigest()[:16]


def main():
    args = sys.argv[1:]
    if len(args) != 2:
        sys.exit(__doc__)
    a, b = obus(args[0]), obus(args[1])
    print(f"A {args[0]}: {len(a)} OBUs: {summary(a)}")
    print(f"B {args[1]}: {len(b)} OBUs: {summary(b)}")
    pictures = (digest(a, lambda k: k in PICTURES), digest(b, lambda k: k in PICTURES))
    headers = (digest(a, lambda k: k == 1), digest(b, lambda k: k == 1))
    others = (
        digest(a, lambda k: k not in PICTURES and k != 1),
        digest(b, lambda k: k not in PICTURES and k != 1),
    )
    print(f"pictures (frame, frame header, tile group OBUs): "
          f"{'IDENTICAL' if pictures[0] == pictures[1] else 'DIFFERENT'} {pictures[0]} {pictures[1]}")
    print(f"sequence headers: {'IDENTICAL' if headers[0] == headers[1] else 'DIFFERENT'} "
          f"{headers[0]} {headers[1]}")
    print(f"everything else (temporal delimiters, metadata, padding): "
          f"{'IDENTICAL' if others[0] == others[1] else 'DIFFERENT'} {others[0]} {others[1]}")
    ta, tb = temporal_units(a), temporal_units(b)
    print(f"temporal units: {len(ta)} and {len(tb)}")
    for n, (ua, ub) in enumerate(zip(ta, tb)):
        if [u[1] for u in ua] == [u[1] for u in ub]:
            continue
        print(f"first differing temporal unit: {n}")
        for k in range(max(len(ua), len(ub))):
            oa = ua[k] if k < len(ua) else None
            ob = ub[k] if k < len(ub) else None
            def show(o):
                if o is None:
                    return "(none)"
                kind, whole, payload = o
                extra = f" {frame_kind(payload)}" if kind in (3, 6) else ""
                return f"{NAMES.get(kind, f'type {kind}')}{extra}, {len(whole)} B"
            same = oa is not None and ob is not None and oa[1] == ob[1]
            print(f"  OBU {k}: {'same' if same else 'DIFF'}  A {show(oa)} | B {show(ob)}")
            if not same and oa is not None and ob is not None:
                first = next((i for i, (x, y) in enumerate(zip(oa[1], ob[1])) if x != y),
                             min(len(oa[1]), len(ob[1])))
                print(f"         first differing byte: {first} of the OBU")
        break
    else:
        if len(ta) == len(tb):
            print("streams are identical OBU for OBU")
            return 0
        print("one stream has more temporal units than the other")
    return 1


if __name__ == "__main__":
    sys.exit(main())
