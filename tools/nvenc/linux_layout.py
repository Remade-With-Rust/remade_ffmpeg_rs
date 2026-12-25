#!/usr/bin/env python3
"""Ask clang whether Linux x86-64 lays out the NVENC header as a dump says.

Developer tool, never part of the cargo build. It needs no Linux and no clang
executable, only libclang (any build: a layout query needs no code generator).
Each line of a committed dump becomes a _Static_assert, compiled for
x86_64-unknown-linux-gnu; bitfield places, which C cannot assert, are read
through libclang's own record layout.

Its control is the 12.1 header: `layout/linux_x86_64.in` was printed by clang on
Linux, and this script must agree with every line of it (and must refuse it
after any one number is changed: --poison).

usage: python3 -I linux_layout.py <libclang> <nv-codec-headers checkout> <dump.in> [--poison]
"""
import ctypes as C
import os
import re
import sys
import tempfile


class Cursor(C.Structure):
    _fields_ = [("kind", C.c_int), ("xdata", C.c_int), ("data", C.c_void_p * 3)]


class Type(C.Structure):
    _fields_ = [("kind", C.c_int), ("data", C.c_void_p * 2)]


class String(C.Structure):
    _fields_ = [("data", C.c_void_p), ("flags", C.c_uint)]


VISIT = C.CFUNCTYPE(C.c_int, Cursor, Cursor, C.c_void_p)
FIELD = C.CFUNCTYPE(C.c_int, Cursor, C.c_void_p)
TYPEDEF = 20


def load(path):
    os.add_dll_directory(os.path.dirname(os.path.abspath(path))) if os.name == "nt" else None
    lib = C.CDLL(path)
    for name, res, args in [
        ("clang_createIndex", C.c_void_p, [C.c_int, C.c_int]),
        ("clang_parseTranslationUnit", C.c_void_p,
         [C.c_void_p, C.c_char_p, C.POINTER(C.c_char_p), C.c_int, C.c_void_p, C.c_uint, C.c_uint]),
        ("clang_getNumDiagnostics", C.c_uint, [C.c_void_p]),
        ("clang_getDiagnostic", C.c_void_p, [C.c_void_p, C.c_uint]),
        ("clang_getDiagnosticSeverity", C.c_int, [C.c_void_p]),
        ("clang_getDiagnosticSpelling", String, [C.c_void_p]),
        ("clang_getCString", C.c_char_p, [String]),
        ("clang_getTranslationUnitCursor", Cursor, [C.c_void_p]),
        ("clang_visitChildren", C.c_uint, [Cursor, VISIT, C.c_void_p]),
        ("clang_getCursorSpelling", String, [Cursor]),
        ("clang_getTypedefDeclUnderlyingType", Type, [Cursor]),
        ("clang_getCanonicalType", Type, [Type]),
        ("clang_Type_visitFields", C.c_uint, [Type, FIELD, C.c_void_p]),
        ("clang_Cursor_getOffsetOfField", C.c_longlong, [Cursor]),
        ("clang_getFieldDeclBitWidth", C.c_int, [Cursor]),
    ]:
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


def main():
    libpath, headers, dump = sys.argv[1:4]
    lib = load(libpath)
    text = open(dump, encoding="utf-8").read()
    if "--poison" in sys.argv:
        text = text.replace("lowDelayKeyFrameScale, 92", "lowDelayKeyFrameScale, 93", 1)
        text = re.sub(r"aqStrength, (\d+), 4", r"aqStrength, \1, 5", text, count=1)
    asserts, want_bits = [], {}
    for line in text.splitlines():
        m = re.match(r"([a-z])!\((\w+), (.*)\);", line)
        # CUDA has its own header; GUIDs are plain bytes on every target.
        if not m or m[2].startswith(("CU", "CUDA_")) or m[1] == "g":
            continue
        kind, name, rest = m[1], m[2], m[3].split(", ")
        if kind in "sz" or (kind == "x" and len(rest) == 2):
            test = f"sizeof({name}) == {rest[0]} && _Alignof({name}) == {rest[1]}"
        elif kind in "fmnx":
            test = (f"offsetof({name}, {rest[0]}) == {rest[1]} && "
                    f"sizeof((({name}*)0)->{rest[0]}) == {rest[2]}")
        elif kind == "b":
            want_bits[name, rest[0]] = (int(rest[1]), int(rest[2]))
            continue
        else:  # v, k, e
            cast = "(int)" if kind == "e" else "(unsigned)"
            test = f"{cast}({name}) == {cast}({rest[0]})"
        asserts.append(f'_Static_assert({test}, "{line.replace(chr(34), "")}");')

    with tempfile.TemporaryDirectory() as tmp:
        # The header needs only fixed-width integers and NULL from the C library.
        for name, body in {
            "stdint.h": "typedef __INT8_TYPE__ int8_t; typedef __UINT8_TYPE__ uint8_t;"
                        "typedef __INT16_TYPE__ int16_t; typedef __UINT16_TYPE__ uint16_t;"
                        "typedef __INT32_TYPE__ int32_t; typedef __UINT32_TYPE__ uint32_t;"
                        "typedef __INT64_TYPE__ int64_t; typedef __UINT64_TYPE__ uint64_t;",
            "stdlib.h": "typedef __SIZE_TYPE__ size_t;",
            "check.c": "#include <stdlib.h>\n#include <stdint.h>\n"
                       "#define offsetof(T, f) __builtin_offsetof(T, f)\n"
                       "_Static_assert(sizeof(long) == 8, \"not Linux x86-64\");\n"
                       "#ifndef __linux__\n#error not Linux\n#endif\n"
                       "#include <ffnvcodec/nvEncodeAPI.h>\n" + "\n".join(asserts) + "\n",
        }.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(body)
        args = ["-target", "x86_64-unknown-linux-gnu", "-std=c11", "-nostdinc", "-ferror-limit=0",
                "-I", tmp, "-I", os.path.join(headers, "include")]
        argv = (C.c_char_p * len(args))(*[a.encode() for a in args])
        index = lib.clang_createIndex(0, 0)
        tu = lib.clang_parseTranslationUnit(
            index, os.path.join(tmp, "check.c").encode(), argv, len(args), None, 0, 0)
        if not tu:
            sys.exit("libclang could not parse the header")
        errors = []
        for i in range(lib.clang_getNumDiagnostics(tu)):
            d = lib.clang_getDiagnostic(tu, i)
            if lib.clang_getDiagnosticSeverity(d) >= 3:
                errors.append(lib.clang_getCString(lib.clang_getDiagnosticSpelling(d)).decode())

        got, names = {}, {name for name, _ in want_bits}

        def typedef(cursor, _parent, _data):
            name = lib.clang_getCString(lib.clang_getCursorSpelling(cursor)).decode()
            if cursor.kind == TYPEDEF and name in names:
                def field(f, _data):
                    width = lib.clang_getFieldDeclBitWidth(f)
                    if width >= 0:
                        spelled = lib.clang_getCString(lib.clang_getCursorSpelling(f)).decode()
                        got[name, spelled] = (lib.clang_Cursor_getOffsetOfField(f), width)
                    return 1
                record = lib.clang_getCanonicalType(lib.clang_getTypedefDeclUnderlyingType(cursor))
                lib.clang_Type_visitFields(record, FIELD(field), None)
            return 1

        lib.clang_visitChildren(lib.clang_getTranslationUnitCursor(tu), VISIT(typedef), None)
    for key, place in want_bits.items():
        if got.get(key) != place:
            errors.append(f"bitfield {key}: dump {place}, Linux {got.get(key)}")
    for e in errors[:20]:
        print("DIFFERS:", e)
    print(f"{os.path.basename(dump)}: {len(asserts)} assertions and {len(want_bits)} bitfields, "
          f"{len(errors)} differ on x86_64-unknown-linux-gnu")
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
