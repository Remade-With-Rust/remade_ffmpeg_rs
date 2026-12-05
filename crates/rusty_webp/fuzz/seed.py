#!/usr/bin/env python3
"""Write the seed corpus for rusty_webp's fuzz targets (H-26).

Seeds are small files written by libwebp (through Pillow), so the fuzzer
starts from streams a real encoder produced rather than from our own
encoder's habits:

  decode_still     every still + every animation (first frame)
  decode_lossy     the VP8 chunk payload of each lossy still
  decode_lossless  the VP8L chunk payload of each lossless still
  decode_animated  every animation
  probe            every file (metadata-bearing ones included)
  encode_roundtrip 4 header bytes + pixels (see the target)

Deterministic: same Pillow/libwebp -> same bytes. Run from the fuzz/ dir:
    python seed.py
"""
import io
import os
import random
import struct

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
rng = random.Random(0x5EED)


def picture(w, h, mode, kind):
    img = Image.new(mode, (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if kind == "gradient":
                v = ((x * 255) // max(w - 1, 1), (y * 255) // max(h - 1, 1), ((x + y) * 7) & 255)
            elif kind == "noise":
                v = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            else:  # blocks: flat tiles with edges, palette-friendly
                c = ((x // 8) + (y // 8)) % 4
                v = [(255, 0, 0), (0, 128, 255), (250, 250, 250), (20, 20, 20)][c]
            if mode == "RGBA":
                v = v + ((x * 37 + y * 11) & 255 if kind != "blocks" else (255 if c else 0),)
            px[x, y] = v
    return img


def webp(img, **kw):
    buf = io.BytesIO()
    img.save(buf, format="WEBP", **kw)
    return buf.getvalue()


def chunk(data, fourcc):
    """Payload of the first `fourcc` chunk in a RIFF/WEBP file."""
    pos = 12
    while pos + 8 <= len(data):
        cc, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        if cc == fourcc:
            return data[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)
    return None


def put(target, name, data):
    d = os.path.join(HERE, "corpus", target)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "wb") as f:
        f.write(data)


stills, anims = {}, {}
for (w, h) in [(16, 16), (37, 23), (64, 48)]:
    for kind in ["gradient", "noise", "blocks"]:
        rgb = picture(w, h, "RGB", kind)
        rgba = picture(w, h, "RGBA", kind)
        tag = f"{kind}_{w}x{h}"
        stills[f"lossy_q75_{tag}"] = webp(rgb, quality=75, method=4)
        stills[f"lossless_{tag}"] = webp(rgb, lossless=True)
        if (w, h) == (37, 23):
            stills[f"lossy_q10_{tag}"] = webp(rgb, quality=10)
            stills[f"lossy_q98_{tag}"] = webp(rgb, quality=98)
            stills[f"lossy_alpha_{tag}"] = webp(rgba, quality=60)
            stills[f"lossless_alpha_{tag}"] = webp(rgba, lossless=True)
# Metadata-bearing (extended container with ICCP / EXIF / XMP).
meta = picture(24, 16, "RGB", "gradient")
stills["meta_lossy"] = webp(meta, quality=70, icc_profile=b"\0" * 128, exif=b"Exif\0\0MM\0*", xmp=b"<x:xmpmeta/>")
stills["meta_lossless"] = webp(meta, lossless=True, icc_profile=b"\1" * 64)

for kind, lossless in [("gradient", False), ("blocks", True), ("noise", False)]:
    frames = [picture(32, 24, "RGBA", kind).rotate(15 * i) for i in range(3)]
    anims[f"anim_{kind}_{'ll' if lossless else 'lossy'}"] = webp(
        frames[0], save_all=True, append_images=frames[1:], duration=[40, 80, 120],
        loop=0, lossless=lossless, quality=50, minimize_size=False, allow_mixed=not lossless,
    )

for name, data in stills.items():
    put("decode_still", name, data)
    put("probe", name, data)
    vp8, vp8l = chunk(data, b"VP8 "), chunk(data, b"VP8L")
    if vp8 is not None:
        put("decode_lossy", name, vp8)
    if vp8l is not None:
        put("decode_lossless", name, vp8l)
for name, data in anims.items():
    put("decode_still", name, data)
    put("decode_animated", name, data)
    put("probe", name, data)

for i, (hdr, n) in enumerate([(b"\x0f\x0f\x03\x00", 1024), (b"\x07\x03\x00\x03", 64),
                              (b"\x20\x10\x02\x02", 600), (b"\x3f\x00\x01\x01", 128)]):
    put("encode_roundtrip", f"seed{i}", hdr + bytes(rng.randrange(256) for _ in range(n)))

for t in sorted(os.listdir(os.path.join(HERE, "corpus"))):
    print(t, len(os.listdir(os.path.join(HERE, "corpus", t))))
