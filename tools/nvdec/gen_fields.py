#!/usr/bin/env python3
"""Lists every field of every NVDEC struct, from the header text.

Developer tool for the layout proof of crates/rusty_nvdec; never part of the
build. It reads cuviddec.h and nvcuvid.h (FFmpeg nv-codec-headers, their
`dynlink_` copies) and writes fields.inc.c, a C file of macro calls that
layout_dump.c includes. The C compiler, not this script, then decides every
size and offset; a field this script missed shows up as uncovered bytes in the
`// pad` line of its struct.

    python3 -I gen_fields.py HEADER_DIR fields.inc.c
"""
import re
import sys
from pathlib import Path

# Structs of the two headers that rusty_nvdec does not define: the demuxing
# "video source" helper and its audio format.
SKIP = {"CUVIDSOURCEPARAMS", "CUAUDIOFORMAT"}

# Members whose type has no name in C, and the name it has in Rust.
NESTED = {
    ("CUVIDDECODECREATEINFO", "display_area"): "CUVIDRECT16",
    ("CUVIDDECODECREATEINFO", "target_rect"): "CUVIDRECT16",
    ("CUVIDRECONFIGUREDECODERINFO", "display_area"): "CUVIDRECT16",
    ("CUVIDRECONFIGUREDECODERINFO", "target_rect"): "CUVIDRECT16",
    ("CUVIDEOFORMAT", "frame_rate"): "CUVIDFRAMERATE",
    ("CUVIDEOFORMAT", "display_area"): "CUVIDRECT32",
    ("CUVIDEOFORMAT", "display_aspect_ratio"): "CUVIDASPECTRATIO",
    ("CUVIDEOFORMAT", "video_signal_description"): "CUVIDSIGNALDESCRIPTION",
    ("CUVIDH264PICPARAMS", "fmo"): "CUVIDH264FMO",
    ("CUVIDH264PICPARAMS", ""): "CUVIDH264EXT",
    ("CUVIDAV1PICPARAMS", "ref_frame"): "CUVIDAV1REFFRAME",
    ("CUVIDAV1PICPARAMS", "global_motion"): "CUVIDAV1GLOBALMOTION",
    ("CUVIDPICPARAMS", "CodecSpecific"): "CUVIDCODECSPECIFIC",
    ("CUVIDVP8PICPARAMS", ""): "",
    ("CUVIDOPERATINGPOINTINFO", ""): "CUVIDOPERATINGPOINTUNION",
    ("CUVIDOPERATINGPOINTINFO", "av1"): "CUVIDAV1OPERATINGPOINTS",
    ("CUVIDEOFORMATEX", ""): "CUVIDSEQHDRUNION",
}


# Where Rust keeps the members of an anonymous C union (a named field).
RUST_PATH = {
    "CUVIDH264PICPARAMS": "ext",
    "CUVIDOPERATINGPOINTINFO": "info",
    "CUVIDEOFORMATEX": "seqhdr",
}


class Field:
    """One member: `kind` is plain, bits, struct or union."""

    def __init__(self, kind, name, ctype="", dims=(), width=0, members=()):
        self.kind, self.name, self.ctype = kind, name, ctype
        self.dims, self.width, self.members = list(dims), width, list(members)


def strip(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def close(text, at):
    """Index of the brace that closes the one at `at`."""
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return i
    raise ValueError("unbalanced braces")


def parse_body(body):
    out, i = [], 0
    while True:
        while i < len(body) and body[i].isspace():
            i += 1
        if i >= len(body):
            return out
        nested = re.match(r"(struct|union)\s*\{", body[i:])
        if nested:
            start = i + nested.end() - 1
            end = close(body, start)
            semi = body.index(";", end)
            name, dims = declarator(body[end + 1 : semi])
            out.append(Field(nested[1], name, dims=dims, members=parse_body(body[start + 1 : end])))
            i = semi + 1
            continue
        semi = body.index(";", i)
        decl = " ".join(body[i:semi].split())
        i = semi + 1
        bits = re.fullmatch(r"(.+?)\s*:\s*(\d+)", decl)
        if bits:
            ctype, name = bits[1].rsplit(" ", 1)
            out.append(Field("bits", name, ctype, width=int(bits[2])))
            continue
        m = re.fullmatch(r"(.*?[\s*])(\w+(?:\s*\[\w+\])*)", decl)
        name, dims = declarator(m[2])
        out.append(Field("plain", name, m[1].strip(), dims))


def declarator(text):
    text = text.strip()
    return re.sub(r"\s*\[.*", "", text), re.findall(r"\[(\w+)\]", text)


def structs(header_dir):
    out = []
    for name in ("dynlink_cuviddec.h", "dynlink_nvcuvid.h"):
        text = strip((Path(header_dir) / name).read_text())
        for m in re.finditer(r"typedef\s+struct\s*\w*\s*\{", text):
            end = close(text, m.end() - 1)
            title = re.match(r"\s*(\w+)\s*;", text[end + 1 :])[1]
            if title not in SKIP:
                out.append((title, parse_body(text[m.end() : end])))
    return out


def emit(name, fields, out, path=""):
    for f in fields:
        full = path + f.name
        if f.kind == "plain":
            out.append(f"    F({name}, {full});")
        elif f.kind == "bits":
            out.append(f"    B({name}, {full}, {f.name});")
        elif not f.name:
            # An anonymous union: its members belong to the parent.
            rust = NESTED[(name, "")]
            for g in f.members:
                if g.kind == "struct" and not rust:
                    emit(name, g.members, out, g.name + ".")
                elif rust:
                    out.append(f"    M({name}, {g.name}, {RUST_PATH[name]}.{g.name});")
                else:
                    out.append(f"    F({name}, {g.name});")
        elif f.kind == "union":
            out.append(f"    F({name}, {full});")
        else:
            out.append(f"    F({name}, {full});")


def emit_nested(name, fields, out, seen, prefix=""):
    for f in fields:
        if f.kind in ("plain", "bits"):
            continue
        rust = NESTED[(name, f.name)]
        if f.name:
            at = prefix + f.name + ("[0]" if f.dims else "")
            if rust not in seen:
                seen.add(rust)
                out.append(f"    N({rust}, {name}, {at});")
                for g in f.members:
                    macro = "NB" if g.kind == "bits" else "NM" if f.kind == "union" else "NF"
                    out.append(f"    {macro}({rust}, {name}, {at}, {g.name});")
                out.append("    END();")
        else:
            if rust:
                emit_nested(name, f.members, out, seen)


def main():
    header_dir, target = sys.argv[1], sys.argv[2]
    out = [
        "/* Generated by gen_fields.py from the pinned headers. Do not edit. */",
        "static void structs(void)",
        "{",
    ]
    seen = set()
    for name, fields in structs(header_dir):
        out.append(f"    S({name});")
        emit(name, fields, out)
        out.append("    END();")
        emit_nested(name, fields, out, seen)
    out.append("}")
    Path(target).write_text("\n".join(out) + "\n", newline="\n")


if __name__ == "__main__":
    main()
