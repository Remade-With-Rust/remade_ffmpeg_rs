#!/usr/bin/env python3
"""libwebp oracle fixtures for rusty_webp's differential test (H-29).

Writes, into OUT (default: the directory of this script):

  <name>.webp    a small file encoded by libwebp
  <name>.rgba    libwebp's decode of it (WebPDecodeRGBA / WebPAnimDecoder:
                 fancy upsampling, RGBA, every frame of an animation
                 concatenated, canvas-composited)

`tests/libwebp_oracle.rs` decodes every .webp with rusty_webp and requires
byte equality with the .rgba. Pillow is only the vehicle for libwebp; the
version printed must be recorded with the fixtures.

    python gen_oracle.py [OUT]
"""
import io
import os
import random
import sys

from PIL import Image, ImageSequence, features

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
rng = random.Random(0x0AC1E)


def picture(w, h, mode, kind):
    img = Image.new(mode, (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            if kind == "gradient":
                v = ((x * 255) // max(w - 1, 1), (y * 255) // max(h - 1, 1), ((x + y) * 7) & 255)
            elif kind == "noise":
                v = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            else:
                c = ((x // 8) + (y // 8)) % 4
                v = [(255, 0, 0), (0, 128, 255), (250, 250, 250), (20, 20, 20)][c]
            if mode == "RGBA":
                v = v + ((x * 37 + y * 11) & 255,)
            px[x, y] = v
    return img


def save(img, **kw):
    buf = io.BytesIO()
    img.save(buf, format="WEBP", **kw)
    return buf.getvalue()


files = {}
for (w, h) in [(1, 1), (16, 16), (37, 23), (97, 61)]:
    for kind in ["gradient", "noise", "blocks"]:
        rgb = picture(w, h, "RGB", kind)
        tag = f"{kind}_{w}x{h}"
        files[f"lossy_q75_{tag}"] = save(rgb, quality=75)
        files[f"lossless_{tag}"] = save(rgb, lossless=True)
rgb = picture(97, 61, "RGB", "gradient")
for q in (5, 40, 95):
    files[f"lossy_q{q}_gradient_97x61"] = save(rgb, quality=q)
files["lossy_simplefilter_97x61"] = save(rgb, quality=60, method=0)
rgba = picture(37, 23, "RGBA", "gradient")
files["lossy_alpha_37x23"] = save(rgba, quality=60)
files["lossless_alpha_37x23"] = save(rgba, lossless=True, exact=True)
files["meta_lossy_24x16"] = save(picture(24, 16, "RGB", "noise"), quality=70,
                                 icc_profile=b"\0" * 128, exif=b"Exif\0\0MM\0*")
for kind, lossless in [("gradient", False), ("blocks", True), ("noise", False)]:
    frames = [picture(32, 24, "RGBA", kind).rotate(20 * i) for i in range(3)]
    files[f"anim_{kind}_{'ll' if lossless else 'lossy'}"] = save(
        frames[0], save_all=True, append_images=frames[1:], duration=[40, 80, 120],
        loop=0, lossless=lossless, quality=50, allow_mixed=not lossless,
    )

for name, data in sorted(files.items()):
    with open(os.path.join(OUT, name + ".webp"), "wb") as f:
        f.write(data)
    img = Image.open(io.BytesIO(data))
    raw = b"".join(fr.convert("RGBA").tobytes() for fr in ImageSequence.Iterator(img))
    with open(os.path.join(OUT, name + ".rgba"), "wb") as f:
        f.write(raw)
print(f"libwebp {features.version('webp')} via Pillow {Image.__version__}: {len(files)} fixtures -> {OUT}")
