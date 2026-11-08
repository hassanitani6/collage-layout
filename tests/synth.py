"""Deterministic synthetic photo sets (sizes, face boxes, roles, chapters, dates) for layout tests. No real photos."""
import random

SHAPES = [(4000, 3000), (3000, 4000), (4032, 3024), (3024, 4032), (3000, 3000), (6000, 2000), (2400, 3600),
          (1600, 1200)]
DATES = ["2023-01-15T10:00:00", "2023-03-02T12:00:00Z", "2023-06-20T08:30:00+02:00", "2023-09-09T18:00:00"]


def make_set(rng: random.Random, n: int, chapters: bool = False, closer: bool = False) -> list[dict]:
    photos = []
    for i in range(n):
        w, h = rng.choice(SHAPES)
        faces = []
        for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
            fw = rng.randint(int(0.03 * w), int(0.18 * w))
            fh = int(fw * 1.2)
            x0 = rng.randint(0, w - fw)
            y0 = rng.randint(0, max(0, h - fh))
            faces.append((x0, y0, x0 + fw, min(h, y0 + fh)))
        keep = tuple(j for j in range(len(faces)) if rng.random() < 0.3)
        role = "hero" if i == 0 else ("closer" if closer and i == n - 1 else "support")
        photos.append(dict(id=f"p{i:02d}", width=w, height=h, faces=faces, keep=keep, role=role, chapter=None,
                           created=rng.choice(DATES)))
    if chapters:  # 3-5 photos per chapter
        for i, p in enumerate(photos):
            p["chapter"] = f"part {i // 4 + 1}"
        if n % 4 and n % 4 < 3:
            for p in photos[-(n % 4):]:
                p["chapter"] = f"part {(n - 1) // 4}"
    return photos


def cases() -> list[tuple]:
    """(layout, size, n, text, slides, make_set keywords) for the golden comparison."""
    out = []
    for size in ("post", "story"):
        out += [("A", size, n, None, None, {}) for n in (3, 4, 5, 6, 8, 9)]
        out += [("B", size, n, None, None, {}) for n in (3, 5, 8)]
        out += [("C", size, n, None, None, {"chapters": True}) for n in (6, 8, 12)]
        for n in (4, 9, 16):
            out += [("D", size, n, None, None, {}), ("D", size, n, True, None, {})]
        out += [("P", size, n, None, None, {"closer": True}) for n in (4, 6)]
        out.append(("P", size, 5, None, 3, {}))
    return out
