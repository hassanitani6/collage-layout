"""Synthetic demo photos: colour gradients with simple shapes, plus a spec file, so every command can be tried
without using anyone's real photos. Each photo has one pale oval marked in the spec as a "face" box, to show how
face boxes from your own detector keep people whole."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

# (name, width, height, top colour, bottom colour, chapter, date)
PHOTOS = (
    ("lake", 2400, 1800, (40, 90, 160), (210, 230, 240), "Morning", "2025-01-12T09:00:00Z"),
    ("forest", 1800, 2400, (20, 70, 40), (150, 200, 120), "Morning", "2025-02-03T10:30:00Z"),
    ("dunes", 2400, 1600, (230, 160, 80), (250, 220, 170), "Morning", "2025-03-20T15:00:00Z"),
    ("harbour", 2000, 2000, (60, 60, 110), (200, 180, 220), "Evening", "2025-04-08T19:00:00Z"),
    ("market", 1800, 2400, (150, 40, 60), (240, 190, 150), "Evening", "2025-05-15T18:00:00Z"),
    ("ridge", 2400, 1800, (90, 60, 120), (240, 170, 120), "Evening", "2025-06-30T20:30:00Z"),
)


def _photo(w: int, h: int, top, bottom, seed: int) -> tuple[Image.Image, list[int]]:
    column = Image.new("RGB", (1, h))
    column.putdata([tuple(round(a + (b - a) * y / (h - 1)) for a, b in zip(top, bottom)) for y in range(h)])
    im = column.resize((w, h), Image.NEAREST)
    d = ImageDraw.Draw(im)
    for i in range(5):
        cx = (seed * 37 + i * 211) % w
        cy = h // 2 + ((seed * 53 + i * 97) % (h // 2))
        r = w // 10 + (i * 29 % (w // 12))
        shade = tuple(max(0, c - 40 - i * 8) for c in bottom)
        d.ellipse((cx - r, cy - r // 2, cx + r, cy + r // 2), fill=shade)
    fw = w // 9
    fx, fy = w // 3 + (seed * 71) % (w // 3), h // 4
    face = [fx, fy, fx + fw, fy + round(fw * 1.25)]
    d.ellipse(face, fill=(245, 222, 200))
    return im, face


def write_demo(folder: Path, write) -> list[Path]:
    """Write the demo photos and spec.json into folder through write(path, saver); return the paths."""
    entries, paths = [], []
    for i, (name, w, h, top, bottom, chapter, created) in enumerate(PHOTOS):
        im, face = _photo(w, h, top, bottom, i + 1)
        path = folder / f"{name}.jpg"
        write(path, lambda p, im=im: im.save(p, "JPEG", quality=90))
        paths.append(path)
        entries.append({"file": path.name, "role": "hero" if i == 0 else "support", "chapter": chapter,
                        "created": created, "faces": [face]})
    spec = folder / "spec.json"
    text = json.dumps({"photos": entries}, indent=1) + "\n"
    write(spec, lambda p: p.write_text(text, encoding="utf-8", newline="\n"))
    return [*paths, spec]
