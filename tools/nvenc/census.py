#!/usr/bin/env python3
"""Print the census tables of docs/plans/nvenc-abi-census.md from a layout dump.

Developer tool, never part of the cargo build. The tables in the census are
this script's output, so the document cannot drift from the dump the build
asserts against.

usage: python3 -I census.py <linux_x86_64.in> <windows_x86_64.in>
"""
import re
import sys

UNIONS = {"NV_ENC_CODEC_CONFIG", "NV_ENC_PIC_PARAMS_H264_EXT", "NV_ENC_CODEC_PIC_PARAMS"}


def load(path):
    structs, order, versions, deferred, counts = {}, [], {}, [], {"e": 0, "g": 0, "k": 0}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        m = re.match(r"(\w)!\((.*)\);$", line)
        if m:
            kind, args = m.group(1), [a.strip() for a in m.group(2).split(",")]
            if kind == "s":
                structs[args[0]] = {"size": args[1], "align": args[2], "f": 0, "b": 0, "pad": "0"}
                order.append(args[0])
            elif kind in "fm":
                structs[args[0]]["f"] += 1
            elif kind == "b":
                structs[args[0]]["b"] += 1
            elif kind == "v":
                versions[args[0]] = args[1]
            else:
                counts[kind] += 1
            continue
        m = re.match(r"// pad (\w+) (\d+)", line)
        if m:
            structs[m.group(1)]["pad"] = m.group(2)
        m = re.match(r"// deferred (\w+) (\d+) (\d+)", line)
        if m:
            deferred.append(m.groups())
    return structs, order, versions, deferred, counts


def describe(value):
    v = int(value, 16)
    rev = (v >> 16) & 0xFF
    return f"`{value}` (rev {rev}{', bit 31' if v >> 31 else ''})"


def main():
    linux, windows = load(sys.argv[1]), load(sys.argv[2])
    structs, order, versions, deferred, counts = linux
    w_structs = windows[0]

    print("| Name | Kind | Size | Align | Fields | Bitfields | Padding | Version constant |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for name in order:
        s = structs[name]
        assert (s["size"], s["align"]) == (w_structs[name]["size"], w_structs[name]["align"]), name
        ver = name + "_VER"
        version = describe(versions[ver]) if ver in versions else "none"
        kind = "union" if name in UNIONS else "struct"
        print(
            f"| `{name}` | {kind} | {s['size']} | {s['align']} | {s['f']} | {s['b']} | "
            f"{s['pad']} | {version} |"
        )
    print()
    print("| Deferred struct | Size | Align |")
    print("|---|---:|---:|")
    for name, size, align in deferred:
        print(f"| `{name}` | {size} | {align} |")
    print()
    fields = sum(s["f"] for s in structs.values())
    bitfields = sum(s["b"] for s in structs.values())
    print(
        f"totals: {len(order)} structs and unions ({len(order) - len(UNIONS)} structs, "
        f"{len(UNIONS)} unions), {fields} fields, {bitfields} bitfields, "
        f"{len(versions)} version constants, {counts['g']} GUIDs, {counts['e']} enum constants, "
        f"{counts['k']} other constants, {len(deferred)} deferred structs"
    )
    same = [l for l in open(sys.argv[1]) if not l.startswith("// compiler")] == [
        l for l in open(sys.argv[2]) if not l.startswith("// compiler")
    ]
    print(f"linux and windows dumps identical apart from the compiler line: {same}")


if __name__ == "__main__":
    main()
