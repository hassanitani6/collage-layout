"""Collage layout: templates A-D and the panorama strip P for portrait feed posts and Stories, photo-to-cell
assignment and smart crops.

Cells are integer canvas px (x, y, w, h). Crops are (x0, y0, x1, y1) in the photo's own px (after EXIF rotation),
with the cell's aspect and at least the cell's size, so rendering only ever crops then downscales. Nothing here
draws pixels."""
import itertools
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone

import numpy as np

from .sizes import SAFE, SIZES

MAX_SLIDES = 20  # the usual carousel limit
FACE_PAD = 0.15  # breathing room around a face, as a fraction of its width/height on each side
MIN_FACE = 0.02  # faces whose short side is under 2% of the photo's are background strangers (largest kept)
MIN_TITLE_BAND = 160  # px of face-free height a chapter title needs (32 px label + 84 px title line + gaps)
MIN_SINGLE_KEEP = 0.7  # a post single goes full-bleed 4:5 only if the crop keeps 70% of the photo
MIN_ZOOM = 0.6  # a crop may shrink to 60% of the largest one (linear) to keep faces whole and clear of UI
ZOOM_STEPS = 8
MIN_SIDE = 160  # no cell thinner than this (a sliver reads as a mistake, not a photo)
ASPECT_RANGE = (0.5, 2.0)  # photo aspects clamped to this when sizing justified rows/stacks
HERO_WEIGHT = 2.0
POST_HERO_COLUMN = 2 / 3
POST_HERO_TOP = 0.6
STORY_HERO_TOP = 0.55
A_MAX = 9
BIG_A_FROM = 6  # from this many photos layout A uses the hero-plus-grid templates
BIG_HERO_SHARE = 0.4  # the hero's cell is at least 40% of the canvas
# Every support cell is at least 1/30 of the canvas. A 1/12 floor can't hold beside a 40% hero once there are
# 7+ photos on a post (6 supports x 1/12 + 40% is more than the area inside the margins), nor on any Story grid.
MIN_SUPPORT_SHARE = 1 / 30
D_CAPACITY = {"post": 25, "story": 30}  # 5 x 5 tiles; a Story's taller canvas takes a sixth row
# Which text style draws each text kind, in drawing order (month: a small label; chapter: a label above a title).
FONT_ROLES = {"month": ("label",), "chapter": ("title_label", "title")}
# Layout P: one long strip, 1080 px per slide, cut into equal slides so swiping reads as one photo.
P_PHOTOS = (3, 12)
SEAM_MARGIN = 120  # no face within this many px of a seam (apps show a gap there while swiping)
BRIDGE_MIN = 360  # no column edge nearer a seam: a photo crosses a seam by this much each side, or ends this far before
P_HERO_SHARE = 0.55  # the hero fills at least 55% of slide 1, so slide 1 works alone in the feed
P_SPLITS = (0.5, 0.56, 0.62)  # the stacks' top share of the strip height: where the shared mid-baseline sits
P_ASPECT = (0.3, 2.0)  # no cell outside this aspect (a needle, or a ribbon that crops a photo to a strip)
P_RHYTHM = 1.0  # score lost for each pair of neighbouring columns of the same kind (tall-tall or stack-stack)
P_STEP = 12  # column starts are tried every 12 px
P_RETRIES = 200  # plans re-walked after an exact crop fails or is poor (a face off a seam, a person jammed in)
P_SLIDES_TRIED = 9  # crop offsets sampled when checking that a photo's faces can slide clear of a seam
P_MIN_ZOOM = 0.8  # a strip crop keeps at least 80% of the largest crop (linear): no blown-up faces
P_MIN_CELL = 380  # every strip cell at least this on its short side
P_COL_RATIO = 2.5  # the widest column at most 2.5x the narrowest, so the rhythm reads even
P_BANDS = (P_MIN_CELL, 500, 612)  # narrowest-column floors tried; each walk keeps widths in [floor, 2.5 floor]
P_HARMONY_RATIO = 1.6  # a column's faces may be up to 1.6x the set's typical face height...
P_HARMONY = 2.0  # ...and each 1x beyond that costs this much score (a giant selfie beside small neighbours)
MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


class LayoutError(ValueError):
    pass


@dataclass(frozen=True)
class Cell:
    x: int
    y: int
    w: int
    h: int
    role: str  # hero, support, tile or full


@dataclass(frozen=True)
class TextItem:
    """kind "chapter" or "month" (fonts: FONT_ROLES[kind]); (x, y, w, h) is the canvas area the text must stay
    in: its cell trimmed to the safe zone. region (x, y, w, h) is where the renderer should put it: for a chapter,
    the tallest full-width band of that area with no face in it (negative space); for a month, the tile area."""
    kind: str
    text: str
    x: int
    y: int
    w: int
    h: int
    region: tuple[int, int, int, int]


@dataclass(frozen=True)
class Placement:
    id: str
    cell: Cell
    crop: tuple[int, int, int, int]
    source: tuple[int, int]  # photo (width, height) the crop refers to
    scale: float = 1.0  # cell.w / crop width: canvas px per photo px (always <= 1)
    faces: tuple[tuple[int, int, int, int], ...] = ()  # significant faces on the canvas (x0, y0, x1, y1)


@dataclass
class Slide:
    size: str
    placements: list[Placement]
    text: list[TextItem] = field(default_factory=list)
    slices: int = 1  # layout P: the slide is a strip slices x 1080 px wide, cut into that many slides


@dataclass(frozen=True)
class Src:
    """A photo in its own px (after EXIF rotation), with its significant faces."""
    id: str
    width: int
    height: int
    faces: tuple[tuple[int, int, int, int], ...]
    role: str
    chapter: str | None
    created: str | None
    date: date | None
    index: int
    must: tuple[tuple[int, int, int, int], ...] = ()  # faces the user marked as keep: never cropped out

    @property
    def month(self) -> tuple[int, int] | None:
        return (self.date.year, self.date.month) if self.date else None

    @property
    def aspect(self) -> float:
        return self.width / self.height

    @property
    def portrait(self) -> bool:
        return self.height > self.width  # a square photo is not portrait (no full-frame Story slide)


Rect = tuple[int, int, int, int]  # x, y, w, h


# ---- smart crop ----

def _area(b) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(a, b) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]


def _crop_sizes(W: int, H: int, cell_w: int, cell_h: int, min_zoom: float = MIN_ZOOM) -> list[tuple[int, int]]:
    """Crop sizes of the cell's aspect, largest first, never smaller than the cell nor than min_zoom of the
    largest (linear)."""
    def fit(cw: int) -> tuple[int, int]:
        cw = min(cw, W)
        while cw > 0 and round(cw * cell_h / cell_w) > H:
            cw -= 1
        return cw, round(cw * cell_h / cell_w)

    cw, ch = fit(W)
    if cw < cell_w or ch < cell_h:
        raise LayoutError("photo too small for cell")
    out = [(cw, ch)]
    for i in range(1, ZOOM_STEPS + 1):
        zw, zh = fit(max(cell_w, round(cw * (1 - (1 - min_zoom) * i / ZOOM_STEPS))))
        if zw >= cell_w and zh >= cell_h and (zw, zh) != out[-1]:
            out.append((zw, zh))
    return out


def _pad(b, W: int, H: int):
    px, py = (b[2] - b[0]) * FACE_PAD, (b[3] - b[1]) * FACE_PAD
    return max(0.0, b[0] - px), max(0.0, b[1] - py), min(float(W), b[2] + px), min(float(H), b[3] + py)


def _axis(lo_keep: float, hi_keep: float, a0: float, a1: float, length: int, size: int,
          want: float) -> tuple[int, int, int] | None:
    """(lo, hi, preferred) crop offsets along one axis that put [lo_keep, hi_keep] inside [a0, a1] of the crop."""
    lo = max(0, math.ceil(hi_keep - a1 - 1e-9))
    hi = min(length - size, math.floor(lo_keep - a0 + 1e-9))
    if lo > hi:
        return None
    return lo, hi, min(max(round(want), lo), hi)


def _place(keep, avoid, W, H, cw, ch, cell_w, safe, extra=()) -> tuple[int, int] | None:
    """Crop origin putting every keep box inside the safe part of the cell and every avoid box either wholly in
    that safe part (or one of the extra safe parts) or wholly off the crop."""
    s = cell_w / cw
    a0, b0, a1, b1 = (v / s for v in safe)
    zones = [(a0, b0, a1, b1)] + [tuple(v / s for v in z) for z in extra]
    ux0, uy0 = min(b[0] for b in keep), min(b[1] for b in keep)
    ux1, uy1 = max(b[2] for b in keep), max(b[3] for b in keep)
    xs = _axis(ux0, ux1, a0, a1, W, cw, (ux0 + ux1) / 2 - (a0 + a1) / 2)
    ys = _axis(uy0, uy1, b0, b1, H, ch, (uy0 + uy1) / 2 - (b0 + (b1 - b0) / 3))
    if xs is None or ys is None:
        return None
    if not avoid:
        return xs[2], ys[2]

    def candidates(ax, key0, key1, size, c0, c1):
        lo, hi, want = ax
        vals = {want, lo, hi}
        for f in avoid:
            vals |= {f[key1], f[key0] - size}
            for z in zones:
                vals |= {math.floor(f[key0] - z[key0]), math.ceil(f[key1] - z[key1])}
        return sorted({min(max(v, lo), hi) for v in vals}, key=lambda v: (abs(v - want), v))

    for x0 in candidates(xs, 0, 2, cw, a0, a1):
        for y0 in candidates(ys, 1, 3, ch, b0, b1):
            crop = (x0, y0, x0 + cw, y0 + ch)
            here = [(x0 + z[0], y0 + z[1], x0 + z[2], y0 + z[3]) for z in zones]
            if all(not _overlaps(f, crop) or any(_inside(f, z) for z in here) for f in avoid):
                return x0, y0
    return None


def smart_crop(photo, faces, cell_w: int, cell_h: int, safe: tuple | None = None, must=(),
               min_zoom: float = MIN_ZOOM, extra: tuple = ()) -> tuple[int, int, int, int]:
    """Largest crop of the cell's aspect holding every face (+15% padding); else the faces in `must` (the ones
    marked keep; with none, the largest face), with every other face either whole inside the safe part or off the
    crop (never cut); with no faces, centred on the upper-thirds band. photo: anything with width and
    height (px); faces: boxes in those px (must: a subset of them). safe: (x0, y0, x1, y1) of the cell, in
    canvas px relative to the cell, where faces may land; extra: more such zones where the faces not kept may
    land (a strip cell's other side of a seam). The crop shrinks (down to min_zoom) only when faces need it."""
    W, H = photo.width, photo.height
    boxes = [tuple(f.box) if hasattr(f, "box") else tuple(f) for f in faces]
    sizes = _crop_sizes(W, H, cell_w, cell_h, min_zoom)
    if not boxes:
        cw, ch = sizes[0]
        x0, y0 = round((W - cw) / 2), round((H - ch) / 3)
        return x0, y0, x0 + cw, y0 + ch
    safe = safe or (0, 0, cell_w, cell_h)
    must = [tuple(b) for b in must]
    if must:
        keep, others = must, [b for b in boxes if b not in must]
    else:
        big = max(range(len(boxes)), key=lambda i: (_area(boxes[i]), -i))
        keep, others = [boxes[big]], [b for i, b in enumerate(boxes) if i != big]
    attempts = [([_pad(b, W, H) for b in boxes], []), (boxes, []),
                ([_pad(b, W, H) for b in keep], others), (keep, others)]
    for keep, avoid in attempts:
        for cw, ch in sizes:
            pos = _place(keep, avoid, W, H, cw, ch, cell_w, safe, extra)
            if pos:
                return pos[0], pos[1], pos[0] + cw, pos[1] + ch
    raise LayoutError("faces can't be kept inside the safe zone in this cell"
                      + (" with the marked people in frame" if must else ""))


# ---- geometry helpers ----

def _split(total: int, k: int, gutter: int, weights: list[float] | None = None) -> list[int]:
    """k integer lengths filling total with gutters between, proportional to weights (largest remainder)."""
    room = total - gutter * (k - 1)
    w = weights or [1.0] * k
    raw = [room * x / sum(w) for x in w]
    out = [math.floor(r) for r in raw]
    for i in sorted(range(k), key=lambda i: (-(raw[i] - out[i]), i))[:room - sum(out)]:
        out[i] += 1
    return out


def _row(x: int, y: int, w: int, h: int, k: int, g: int, weights=None) -> list[Rect]:
    out, cx = [], x
    for cw in _split(w, k, g, weights):
        out.append((cx, y, cw, h))
        cx += cw + g
    return out


def _stack(x: int, y: int, w: int, h: int, k: int, g: int, weights=None) -> list[Rect]:
    out, cy = [], y
    for ch in _split(h, k, g, weights):
        out.append((x, cy, w, ch))
        cy += ch + g
    return out


def _clamp_aspect(a: float) -> float:
    return min(max(a, ASPECT_RANGE[0]), ASPECT_RANGE[1])


Shape = Callable[[list[float]], list[Rect]]


def _line_shapes(region: Rect, k: int, g: int, horizontal: bool) -> list[Shape]:
    """Even and justified (sized to each photo's aspect) versions of one row or stack."""
    x, y, w, h = region
    if horizontal:
        return [lambda a: _row(x, y, w, h, k, g),
                lambda a: _row(x, y, w, h, k, g, [_clamp_aspect(v) for v in a])]
    return [lambda a: _stack(x, y, w, h, k, g),
            lambda a: _stack(x, y, w, h, k, g, [1 / _clamp_aspect(v) for v in a])]


def _columns_shapes(region: Rect, counts: list[int], g: int) -> list[Shape]:
    """Columns of equal width side by side, holding counts[i] photos each, stacked even or justified."""
    x, y, w, h = region
    cols = _row(x, y, w, h, len(counts), g)

    def make(justified: bool) -> Shape:
        def shape(a: list[float]) -> list[Rect]:
            out, i = [], 0
            for (cx, cy, cw, ch), n in zip(cols, counts):
                part = a[i:i + n]
                out += _stack(cx, cy, cw, ch, n, g, [1 / _clamp_aspect(v) for v in part] if justified else None)
                i += n
            return out
        return shape
    return [make(False), make(True)]


def _rows_shapes(region: Rect, counts: list[int], g: int) -> list[Shape]:
    """Rows of equal height stacked, holding counts[i] photos each, sized even or justified."""
    x, y, w, h = region
    rows = _stack(x, y, w, h, len(counts), g)

    def make(justified: bool) -> Shape:
        def shape(a: list[float]) -> list[Rect]:
            out, i = [], 0
            for (rx, ry, rw, rh), n in zip(rows, counts):
                part = a[i:i + n]
                out += _row(rx, ry, rw, rh, n, g, [_clamp_aspect(v) for v in part] if justified else None)
                i += n
            return out
        return shape
    return [make(False), make(True)]


def _big_plus_two(region: Rect, g: int) -> list[Shape]:
    """One half-width cell beside two stacked ones, the big one on either side."""
    x, y, w, h = region
    (lx, _, lw, _), (rx, _, rw, _) = _row(x, y, w, h, 2, g)
    return [lambda a: [(lx, y, lw, h), *_stack(rx, y, rw, h, 2, g, [1 / _clamp_aspect(v) for v in a[1:]])],
            lambda a: [(rx, y, rw, h), *_stack(lx, y, lw, h, 2, g, [1 / _clamp_aspect(v) for v in a[1:]])]]


def _families(size: str, hero: Src, k: int, g: int, m: int) -> list[tuple[Rect, list[Shape]]]:
    """(hero cell, support shapes) per arrangement the hero allows. k = number of supports (2..4)."""
    W, H = SIZES[size]
    iw, ih = W - 2 * m, H - 2 * m
    out = []
    if size == "story":
        hh = min(iw, round(STORY_HERO_TOP * H) - m)
        region = (m, m + hh + g, iw, ih - hh - g)
        counts = {2: [[1, 1]], 3: [[1, 2], [2, 1]], 4: [[2, 2]]}[k]
        shapes = [s for c in counts for s in _columns_shapes(region, c, g)]
        return [((m, m, iw, hh), shapes)]
    if hero.height >= hero.width:
        hw = round((iw - g) * POST_HERO_COLUMN)
        region = (m + hw + g, m, iw - hw - g, ih)
        out.append(((m, m, hw, ih), _line_shapes(region, k, g, horizontal=False)))
    if hero.width >= hero.height:
        hh = round((ih - g) * POST_HERO_TOP)
        region = (m, m + hh + g, iw, ih - hh - g)
        shapes = _line_shapes(region, k, g, horizontal=True)
        if k == 3:
            shapes += _big_plus_two(region, g)
        if k == 4:
            shapes += _rows_shapes(region, [2, 2], g)
        out.append(((m, m, iw, hh), shapes))
    return out


def _local_safe(rect: Rect, size: str) -> tuple[int, int, int, int]:
    """The safe zone as seen from inside a cell (cell-relative canvas px); may be empty."""
    x, y, w, h = rect
    sx0, sy0, sx1, sy1 = SAFE[size]
    return max(0, sx0 - x), max(0, sy0 - y), max(0, min(w, sx1 - x)), max(0, min(h, sy1 - y))


def _safe_region(cell: Cell, size: str) -> tuple[int, int, int, int]:
    sx0, sy0, sx1, sy1 = SAFE[size]
    x0, y0 = max(cell.x, sx0), max(cell.y, sy0)
    x1, y1 = min(cell.x + cell.w, sx1), min(cell.y + cell.h, sy1)
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def _fit(src: Src, rect: Rect, size: str, role: str) -> tuple[Cell, tuple[int, int, int, int]]:
    cell = Cell(*rect, role)
    return cell, smart_crop(src, src.faces, cell.w, cell.h, _local_safe(rect, size), src.must)


def _kept(src: Src, crop) -> float:
    return _area(crop) / (src.width * src.height)


# ---- templates ----

def _collage(hero: Src, supports: list[Src], size: str, g: int, m: int, what: str) -> Slide:
    """One hero plus 2-4 supports: the arrangement and assignment that keep the most of every photo (hero counts
    double), with no cell too thin, nothing upscaled and every face whole and inside the safe zone.
    A photo too small or too tightly framed for one cell is tried in the others before giving up."""
    best = None
    hero_problem, hero_ok = None, False
    fits_somewhere: set[str] = set()
    for hero_rect, shapes in _families(size, hero, len(supports), g, m):
        try:
            hcell, hcrop = _fit(hero, hero_rect, size, "hero")
        except LayoutError as e:
            # A face/safe-zone reason says more than "too small" from another arrangement, so it wins.
            if hero_problem is None or hero_problem == "photo too small for cell":
                hero_problem = str(e)
            continue
        hero_ok = True
        base = HERO_WEIGHT * _kept(hero, hcrop)
        for shape in shapes:
            for perm in itertools.permutations(supports):
                rects = shape([p.aspect for p in perm])
                if any(r[2] < MIN_SIDE or r[3] < MIN_SIDE for r in rects):
                    continue
                score, placed = base, []
                for p, rect in zip(perm, rects):
                    try:
                        cell, crop = _fit(p, rect, size, "support")
                    except LayoutError:
                        break
                    fits_somewhere.add(p.id)
                    score += _kept(p, crop)
                    placed.append((p, cell, crop))
                else:
                    if best is None or score > best[0] + 1e-9:
                        best = (score, (hero, hcell, hcrop), placed)
    if best is None:
        _no_fit(hero, supports, hero_ok, hero_problem, fits_somewhere, what)
    _, h, placed = best
    return _slide(size, supports, h, placed)


def _slide(size: str, supports: list[Src], h, placed) -> Slide:
    order = {p.id: i for i, p in enumerate(supports)}
    placed = sorted(placed, key=lambda t: order[t[0].id])
    return Slide(size, [_placement(*h)] + [_placement(*t) for t in placed])


def _no_fit(hero: Src, supports: list[Src], hero_ok: bool, hero_problem, fits_somewhere: set[str], what: str):
    if not hero_ok:
        if hero_problem == "photo too small for cell":
            raise LayoutError(f"The hero photo {hero.id} is too small for {what} "
                              f"({hero.width}×{hero.height} px).")
        raise LayoutError(f"The hero photo {hero.id} can't be cropped for {what} without cutting a face "
                          "or putting it outside the safe zone.")
    stuck = [p.id for p in supports if p.id not in fits_somewhere]
    if stuck:
        raise LayoutError(f"These photos are too small or too tightly framed for any cell of {what}: "
                          f"{', '.join(stuck)}.")
    raise LayoutError(f"The photos for {what} don't fit its cells together; try swapping one.")


# ---- layout A with 6 to 9 photos: a dominant hero and an even grid of supports ----

def _even_counts(k: int, parts: int) -> list[list[int]]:
    """Every order of k split into parts as evenly as possible (counts differ by at most one)."""
    q, r = divmod(k, parts)
    return sorted({tuple(c) for c in itertools.permutations([q + 1] * r + [q] * (parts - r))}, reverse=True)


def _even_grids(region: Rect, k: int, g: int) -> list[list[Rect]]:
    """k cells filling region in rows of equal height, the cells of a row of equal width, row counts as even as
    possible. How many rows suits depends on the supports' orientations, so the caller tries every count."""
    x, y, w, h = region
    return [[c for (rx, ry, rw, rh), n in zip(_stack(x, y, w, h, rows, g), counts)
             for c in _row(rx, ry, rw, rh, n, g)]
            for rows in range(1, k + 1) for counts in _even_counts(k, rows)]


def _wrap_grid(m: int, iw: int, ih: int, k: int, g: int) -> list[tuple[Rect, list[Rect]]]:
    """(hero, supports) for a uniform C x R grid whose top-left (C-1) x (R-1) block is the hero: supports run
    down its right-hand column, then along the bottom row (C + R - 1 = k)."""
    out = []
    for cols in range(2, k):
        rows = k + 1 - cols
        xs, ys = _row(m, m, iw, ih, cols, g), _stack(m, m, iw, ih, rows, g)
        hero = (m, m, xs[-2][0] + xs[-2][2] - m, ys[-2][1] + ys[-2][3] - m)
        right = [(xs[-1][0], ry, xs[-1][2], rh) for _, ry, _, rh in ys[:-1]]
        bottom = [(cx, ys[-1][1], cw, ys[-1][3]) for cx, _, cw, _ in xs]
        out.append((hero, right + bottom))
    return out


def _grid_families(size: str, hero: Src, k: int, g: int, m: int) -> list[tuple[Rect, list[Rect]]]:
    """(hero cell, support cells) per template for one hero and k supports (5..8). Post: a landscape hero spans
    the top, a portrait one sits top-left with the supports wrapped around it (a square hero tries both). Story:
    the whole collage sits in the safe band between the app's top and bottom bars, hero on top, grid below."""
    W, H = SIZES[size]
    iw, ih = W - 2 * m, H - 2 * m
    hh = math.ceil(BIG_HERO_SHARE * W * H / iw)
    pairs: list[tuple[Rect, list[Rect]]] = []
    if size == "story":
        top, bottom = SAFE[size][1], SAFE[size][3]
        region = (m, top + hh + g, iw, bottom - top - hh - g)
        pairs += [((m, top, iw, hh), grid) for grid in _even_grids(region, k, g)]
    else:
        if hero.width >= hero.height:
            region = (m, m + hh + g, iw, ih - hh - g)
            pairs += [((m, m, iw, hh), grid) for grid in _even_grids(region, k, g)]
        if hero.height >= hero.width:
            pairs += _wrap_grid(m, iw, ih, k, g)

    def ok(r: Rect) -> bool:
        return (min(r[2], r[3]) >= MIN_SIDE and ASPECT_RANGE[0] <= r[2] / r[3] <= ASPECT_RANGE[1]
                and r[2] * r[3] >= MIN_SUPPORT_SHARE * W * H)

    return [(hr, grid) for hr, grid in pairs
            if hr[2] * hr[3] >= BIG_HERO_SHARE * W * H and all(ok(r) for r in grid)]


def _assign(supports: list[Src], kept: list[list[float | None]]) -> tuple[float, tuple[int, ...]] | None:
    """Best one-to-one assignment of supports to cells (kept[support][cell], None where it can't go): the
    highest total, lowest support order on ties. Exact over all orders via subsets, so 8 supports stay quick."""
    k = len(supports)
    best: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for cell in range(k):
        nxt: dict[int, tuple[float, tuple[int, ...]]] = {}
        for mask, (score, order) in sorted(best.items()):
            for j in range(k):
                v = kept[j][cell]
                if mask >> j & 1 or v is None:
                    continue
                cand = (score + v, order + (j,))
                cur = nxt.get(mask | 1 << j)
                if cur is None or cand[0] > cur[0] + 1e-9 or (abs(cand[0] - cur[0]) <= 1e-9 and cand[1] < cur[1]):
                    nxt[mask | 1 << j] = cand
        best = nxt
    return best.get((1 << k) - 1)


def _grid_collage(hero: Src, supports: list[Src], size: str, g: int, m: int, what: str) -> Slide:
    """Hero plus 5-8 supports in an even grid: the template and assignment that keep the most of every photo (hero
    counts double), with the same no-upscale and face rules as the smaller collages."""
    best = None
    hero_problem, hero_ok = None, False
    fits_somewhere: set[str] = set()
    for hero_rect, grid in _grid_families(size, hero, len(supports), g, m):
        try:
            hcell, hcrop = _fit(hero, hero_rect, size, "hero")
        except LayoutError as e:
            if hero_problem is None or hero_problem == "photo too small for cell":
                hero_problem = str(e)
            continue
        hero_ok = True
        fitted: list[list] = []
        for p in supports:
            row = []
            for r in grid:
                try:
                    row.append(_fit(p, r, size, "support"))
                    fits_somewhere.add(p.id)
                except LayoutError:
                    row.append(None)
            fitted.append(row)
        found = _assign(supports, [[_kept(p, f[1]) if f else None for f in row] for p, row in zip(supports, fitted)])
        if found is None:
            continue
        score = HERO_WEIGHT * _kept(hero, hcrop) + found[0]
        if best is None or score > best[0] + 1e-9:
            placed = [(supports[j], *fitted[j][cell]) for cell, j in enumerate(found[1])]
            best = (score, (hero, hcell, hcrop), placed)
    if best is None:
        _no_fit(hero, supports, hero_ok, hero_problem, fits_somewhere, what)
    _, h, placed = best
    return _slide(size, supports, h, placed)


def _placement(src: Src, cell: Cell, crop) -> Placement:
    crop = tuple(int(v) for v in crop)
    s = cell.w / (crop[2] - crop[0])
    faces = tuple((math.floor(cell.x + (f[0] - crop[0]) * s), math.floor(cell.y + (f[1] - crop[1]) * s),
                   math.ceil(cell.x + (f[2] - crop[0]) * s), math.ceil(cell.y + (f[3] - crop[1]) * s))
                  for f in src.faces if _overlaps(f, crop))
    return Placement(src.id, cell, crop, (src.width, src.height), round(s, 6), faces)


def _free_band(area: tuple[int, int, int, int], faces) -> tuple[int, int, int, int]:
    """Tallest full-width horizontal band of area (x, y, w, h) that no face box reaches into (topmost on ties)."""
    x, y, w, h = area
    spans = sorted((max(y, f[1]), min(y + h, f[3])) for f in faces
                   if f[0] < x + w and f[2] > x and f[1] < y + h and f[3] > y)
    best, top = (y, 0), y
    for a, b in spans + [(y + h, y + h)]:
        if a - top > best[1]:
            best = (top, a - top)
        top = max(top, b)
    return x, best[0], w, best[1]


def _single(src: Src, size: str, m: int) -> Slide:
    """Full-bleed crop when the photo has the pixels for it (and, on a post, the crop keeps 70% of it); else the
    whole photo inside the margins, never upscaled (and inside the safe zone if its faces would otherwise sit
    outside it)."""
    W, H = SIZES[size]
    try:
        cell, crop = _fit(src, (0, 0, W, H), size, "full")
        if size != "post" or _kept(src, crop) >= MIN_SINGLE_KEEP:
            return Slide(size, [_placement(src, cell, crop)])
    except LayoutError:
        pass
    sx0, sy0, sx1, sy1 = SAFE[size]
    boxes = [(m, m, W - m, H - m), (max(m, sx0), max(m, sy0), min(W - m, sx1), min(H - m, sy1))]
    for bx0, by0, bx1, by1 in boxes:
        s = min((bx1 - bx0) / src.width, (by1 - by0) / src.height, 1.0)
        cw = max(1, math.floor(src.width * s))
        ch = max(1, min(math.floor(src.height * s), round(cw * src.height / src.width)))
        x, y = bx0 + (bx1 - bx0 - cw) // 2, by0 + (by1 - by0 - ch) // 2
        cell = Cell(x, y, cw, ch, "full")
        crop = smart_crop(src, [], cw, ch)
        sc = cw / (crop[2] - crop[0])
        on_canvas = [(x + (f[0] - crop[0]) * sc, y + (f[1] - crop[1]) * sc,
                      x + (f[2] - crop[0]) * sc, y + (f[3] - crop[1]) * sc)
                     for f in src.faces if _overlaps(f, crop)]
        if all(_inside(f, SAFE[size]) for f in on_canvas):
            return Slide(size, [_placement(src, cell, crop)])
    raise LayoutError(f"Photo {src.id} can't be shown full-frame with its faces inside the safe zone.")


def _hero_of(group: list[Src]) -> Src:
    return next((p for p in group if p.role == "hero"), group[0])


def _layout_a(srcs: list[Src], size: str, g: int, m: int) -> list[Slide]:
    n = len(srcs)
    if n < 3:
        raise LayoutError(f"Layout A needs at least 3 photos; there are {n}.")
    if n > A_MAX:
        raise LayoutError(f"Layout A takes 3 to {A_MAX} photos; there are {n}.")
    hero = _hero_of(srcs)
    make = _grid_collage if n >= BIG_A_FROM else _collage
    return [make(hero, [p for p in srcs if p is not hero], size, g, m, f"layout A on a {size}")]


class _NoCover(Exception):
    pass


def _layout_b(srcs: list[Src], size: str, g: int, m: int, warnings, with_cover: bool = True) -> list[Slide]:
    """Cover collage (hero + the next 3 in order), then every photo full-frame in order; with
    with_cover False it is the full-frame photos only (a photos-only carousel). On a Story, non-portrait photos
    (square included) get no full-frame slide; that's a warning, not a failure."""
    said = warnings if warnings is not None else []
    hero = _hero_of(srcs)
    cover: list[Slide] = []
    cover_problem = ""
    try:
        if not with_cover:
            raise _NoCover
        if len(srcs) < 3:
            raise LayoutError(f"Layout B's cover needs at least 3 photos; there are {len(srcs)}.")
        cover = [_collage(hero, [p for p in srcs if p is not hero][:3], size, g, m,
                          f"layout B's cover on a {size}")]
    except _NoCover:
        pass
    except LayoutError as e:
        cover_problem = str(e)
    singles, skipped = [], []
    for p in srcs:
        if size == "story" and not p.portrait:
            skipped.append(p.id)
            continue
        try:
            singles.append(_single(p, size, m))
        except LayoutError as e:
            said.append(f"{e} It has no full-frame slide.")
    if not cover and not singles:
        raise LayoutError((cover_problem or "Layout B has no photos it can show full-frame.")
                          + (f" And full-frame Story slides need portrait photos; {len(skipped)} aren't portrait."
                             if skipped else ""))
    if skipped:
        said.append(f"Full-frame Story slides need portrait photos, so these get no slide of their own: "
                    f"{', '.join(skipped)}.")
    if not cover and with_cover:
        said.append(f"There's no cover collage ({cover_problem}), so layout B is the single photos only.")
    room = MAX_SLIDES - len(cover)
    if len(singles) > room:
        left = [s.placements[0].id for s in singles[room:]]
        said.append(f"Layout B would have {len(cover) + len(singles)} slides but the limit is {MAX_SLIDES}, "
                    f"so these photos' single slides were left out: {', '.join(left)}.")
        singles = singles[:room]
    return cover + singles


def _title_spot(slide: Slide, size: str):
    """(cell area inside the safe zone, face-free band in it) for a chapter title: the hero cell's band if it's
    at least MIN_TITLE_BAND tall, else the tallest such band among the other cells; None if there's none."""
    def spot(p: Placement):
        area = _safe_region(p.cell, size)
        return area, _free_band(area, p.faces)

    hero = spot(slide.placements[0])
    if hero[1][3] >= MIN_TITLE_BAND:
        return hero
    others = [spot(p) for p in slide.placements[1:]]
    best = max(others, key=lambda t: t[1][3], default=None)  # max keeps the first on ties
    return best if best is not None and best[1][3] >= MIN_TITLE_BAND else None


def _layout_c(srcs: list[Src], size: str, g: int, m: int, text_on: bool, warnings) -> list[Slide]:
    if any(p.chapter is None for p in srcs):
        raise LayoutError("Layout C needs a chapter for every photo.")
    chapters: dict[str, list[Src]] = {}
    for p in srcs:
        chapters.setdefault(p.chapter, []).append(p)
    names = list(chapters)
    for name in names:
        n = len(chapters[name])
        if not 3 <= n <= 5:
            raise LayoutError(f"Chapter \"{name}\" has {n} photos; layout C needs 3 to 5 per chapter.")
    if len(names) > MAX_SLIDES:
        if warnings is not None:
            warnings.append(f"Layout C would have {len(names)} slides but the limit is {MAX_SLIDES}, "
                            f"so these chapters were left out: {', '.join(names[MAX_SLIDES:])}.")
        names = names[:MAX_SLIDES]
    slides = []
    for name in names:
        group = chapters[name]
        hero = _hero_of(group)
        slide = _collage(hero, [p for p in group if p is not hero], size, g, m,
                         f"chapter \"{name}\" on a {size}")
        if text_on:
            spot = _title_spot(slide, size)
            if spot is None:
                if warnings is not None:
                    warnings.append(f"Chapter '{name}': no clear space for the title, left it off")
            else:
                slide.text.append(TextItem("chapter", name, *spot[0], spot[1]))
        slides.append(slide)
    return slides


def _months_spanned(srcs: list[Src]) -> int:
    ms = [p.month[0] * 12 + p.month[1] for p in srcs if p.month]
    return max(ms) - min(ms) + 1 if ms else 0


def _layout_d(srcs: list[Src], size: str, g: int, m: int, labels: bool) -> list[Slide]:
    W, H = SIZES[size]
    n = len(srcs)
    cols = 3 if n <= 9 else 4 if n <= 16 else 5
    cap = D_CAPACITY[size]
    if n > cap:
        raise LayoutError(f"Layout D fits at most {cap} photos on a {size}; there are {n}.")
    if labels:
        srcs = sorted(srcs, key=lambda p: (p.date is None, p.date or date.min, p.created or "", p.index))
    tile = (W - 2 * m - g * (cols - 1)) // cols
    rows = math.ceil(n / cols)
    y = (H - (rows * tile + (rows - 1) * g)) // 2
    slide = Slide(size, [])
    last_month = None
    for r in range(rows):
        row = srcs[r * cols:(r + 1) * cols]
        x = (W - (len(row) * tile + (len(row) - 1) * g)) // 2
        for p in row:
            try:
                cell, crop = _fit(p, (x, y, tile, tile), size, "tile")
            except LayoutError as e:
                raise LayoutError(f"Photo {p.id} doesn't fit a {tile}-px tile of layout D: {e}.") from None
            slide.placements.append(_placement(p, cell, crop))
            if labels and p.month and p.month != last_month:
                area = _safe_region(cell, size)
                slide.text.append(TextItem("month", MONTHS[p.month[1] - 1], *area, area))
                last_month = p.month
            x += tile + g
        y += tile + g
    return [slide]


# ---- layout P: one long strip cut into 1080-px slides ----

def panorama_slides(n_photos: int, slides: int | None = None) -> int:
    """Slides in a P strip: `slides` if given, else 0.6 per photo, kept to 3-7 (the swipe sweet spot) and to
    one fewer than the photos (each seam needs its own column between the hero and the closer)."""
    return slides if slides is not None else min(max(round(n_photos * 0.6), 3), 7, n_photos - 1)


def _seam_free(x0: int, x1: int, seams: list[int]) -> list[tuple[int, int]]:
    """The parts of [x0, x1) at least SEAM_MARGIN from every seam: where a face may land."""
    out, lo = [], x0
    for s in seams:
        if s - SEAM_MARGIN > lo:
            out.append((lo, min(x1, s - SEAM_MARGIN)))
        lo = max(lo, s + SEAM_MARGIN)
    if x1 > lo:
        out.append((lo, x1))
    return [(a, b) for a, b in out if b > a]


def _strip_crop(src: Src, rect: Rect, size: str, seams: list[int], cache: dict):
    """Largest-keeping crop for a strip cell with every face inside the safe band and clear of the seams (a
    face may sit on either side of a seam the cell crosses, never on it); None if there's none."""
    key = (src.id, rect)
    if key not in cache:
        x, y, w, h = rect
        sy0, sy1 = SAFE[size][1], SAFE[size][3]
        zones = [(0, 0, w, h)] if not src.faces else \
            [(a - x, max(0, sy0 - y), b - x, max(0, min(h, sy1 - y))) for a, b in _seam_free(x, x + w, seams)]
        best = None
        zones = [z for z in zones if z[2] > z[0] and z[3] > z[1]]
        for zone in zones:
            try:
                crop = smart_crop(src, src.faces, w, h, zone, src.must, P_MIN_ZOOM,
                                  tuple(z for z in zones if z != zone))
            except LayoutError:
                continue
            if best is None or _kept(src, crop) > _kept(src, best) + 1e-9:
                best = crop
        cache[key] = best
    return cache[key]


def _fills(src: Src, h: int, widths: np.ndarray) -> np.ndarray:
    """Share of the photo a centred crop keeps in a cell of each width x h (-inf where the cell is too thin, too
    wide, or bigger than the photo's pixels allow)."""
    ac = widths / h
    ap = src.aspect
    fill = np.where(ac >= ap, ap / np.maximum(ac, 1e-9), ac / ap)
    big = np.where(ac >= ap, src.width >= widths, src.height >= h)
    ok = big & (widths >= P_MIN_CELL) & (h >= P_MIN_CELL) & (ac >= P_ASPECT[0]) & (ac <= P_ASPECT[1])
    return np.where(ok, fill, -np.inf)


def _face_clear(src: Src, h: int, widths: np.ndarray, rels: list[int], crosses: np.ndarray) -> np.ndarray:
    """Per cell width: can the photo's crop slide so every face lands at least SEAM_MARGIN from each seam the
    cell crosses? rels: the seams after the cell's left edge, relative to it; crosses: how many of them the cell
    of that width crosses. Samples crop offsets at three zooms; the exact smart_crop has the final word."""
    if not src.faces:
        return np.ones(len(widths), bool)
    ac = widths / h
    full = np.where(ac >= src.aspect, float(src.width), src.height * ac)
    fx0, fx1 = float(min(f[0] for f in src.faces)), float(max(f[2] for f in src.faces))
    out = np.zeros(len(widths), bool)
    for z in (1.0, (1 + P_MIN_ZOOM) / 2, P_MIN_ZOOM):  # smart_crop may zoom in this far to move a face
        cw = np.maximum(full * z, widths.astype(float))  # never below the cell (no upscaling)
        scale = widths / cw
        lo, hi = np.maximum(0.0, fx1 - cw), np.minimum(fx0, src.width - cw)
        x0 = lo[:, None] + np.linspace(0, 1, P_SLIDES_TRIED)[None, :] * (hi - lo)[:, None]
        ok = np.ones(x0.shape, bool)
        for f in src.faces:
            off0, off1 = (f[0] - x0) * scale[:, None], (f[2] - x0) * scale[:, None]
            for c, r in enumerate(rels, 1):
                ok &= (off1 <= r - SEAM_MARGIN) | (off0 >= r + SEAM_MARGIN) | (crosses[:, None] < c)
        out |= ok.any(axis=1) & (lo <= hi)
    return out


def _face_height(src: Src, h: int, widths: np.ndarray) -> np.ndarray:
    """On-canvas height of the photo's biggest face in a cell of each width x h, at the largest crop (nan when
    it has no faces)."""
    if not src.faces:
        return np.full(len(widths), np.nan)
    ac = widths / h
    full = np.where(ac >= src.aspect, float(src.width), src.height * ac)
    return max(f[3] - f[1] for f in src.faces) * widths / np.maximum(full, 1e-9)


def _harmony(heights: list[np.ndarray], target: float) -> np.ndarray:
    """Score lost by a column whose faces (mean of its photos' face heights) exceed P_HARMONY_RATIO x target."""
    stack = np.vstack(heights)
    known = ~np.isnan(stack)
    if not known.any() or not target:
        return np.zeros(stack.shape[1])
    mean = np.where(known.any(0), np.nansum(stack, 0) / np.maximum(known.sum(0), 1), 0.0)
    return P_HARMONY * np.maximum(0.0, mean / target - P_HARMONY_RATIO)


def _never_bridges(src: Src, heights: list[int], longest: int) -> bool:
    """True if no cell crossing a seam, at any width and seam position, lets this photo's faces clear it."""
    if not src.faces:
        return False
    widths = np.arange(2 * BRIDGE_MIN, longest + 1, P_STEP)
    for h in heights:
        for r in range(BRIDGE_MIN, longest - BRIDGE_MIN + 1, P_STEP):
            crosses = (widths >= r + BRIDGE_MIN).astype(int)
            fits = np.isfinite(_fills(src, h, widths)) & (crosses > 0)
            if (fits & _face_clear(src, h, widths, [r], crosses)).any():
                return False
    return True


@dataclass
class _Walk:
    """One mid-baseline's strip walk: the best way to lay the photos left to right, and what it may not use."""
    split: int
    h1: int
    h2: int
    tables: list  # tables[kind][i] = score of the block starting at photo i, by width
    floor: int = P_MIN_CELL  # every column (the hero too) is floor to P_COL_RATIO x floor wide
    banned: dict = field(default_factory=dict)  # (i, kind, start index) -> next start indices (-1: the last block)
    hero_banned: set = field(default_factory=set)  # start indices whose hero width failed
    result: tuple | None = None


def _walk(wk: _Walk, hero: Src, rest: list[Src], xs: np.ndarray, win: np.ndarray, end: int, g: int, m: int,
          hin: int, lo: int, n: int, W: int):
    """Best plan for one mid-baseline as (score, hero width, blocks [(i, kind, x, w, seams crossed)]) or None.
    A dynamic programme over column starts: a start may only sit in a slide's middle band (xs), so every column
    edge stays BRIDGE_MIN clear of every seam and each seam falls inside one column (its bridge photos), whose
    faces must be able to land SEAM_MARGIN clear of it. The last block is the closer alone, a tall column that
    starts in the last slide's middle band and runs to the strip's end. Kinds: 0 = tall single column, 1 = two-high
    stack on the shared baseline."""
    R, P = len(rest), len(xs)
    best = np.full((R + 1, 2, P), -np.inf)
    back = {}
    for p in range(P):
        hw = int(xs[p]) - m - g
        if win[p] == 0 and max(lo, wk.floor) <= hw <= P_COL_RATIO * wk.floor and p not in wk.hero_banned:
            f = _fills(hero, hin, np.array([hw]))[0]
            if f > -np.inf:
                best[0, 0, p] = HERO_WEIGHT * f

    def clear(i: int, kind: int, widths: np.ndarray, rels: list[int], crosses: np.ndarray) -> np.ndarray:
        if kind == 0:
            return _face_clear(rest[i], hin, widths, rels, crosses)
        return (_face_clear(rest[i], wk.h1, widths, rels, crosses)
                & _face_clear(rest[i + 1], wk.h2, widths, rels, crosses))
    final = (-np.inf, None)
    for i in range(R):
        for last in (0, 1):
            for p in np.flatnonzero(best[i, last] > -np.inf):
                base, a = best[i, last, p], int(xs[p])
                for kind in (0, 1):
                    j = i + 1 + kind
                    if j > R:
                        continue
                    tab = wk.tables[kind][i]
                    pen = P_RHYTHM if kind == last else 0.0
                    rels = [W * (int(win[p]) + c) - a for c in range(1, n - int(win[p]))]
                    if j == R:
                        if kind != 0 or win[p] != n - 1:
                            continue  # the strip ends on the closer: one tall column inside the last slide
                        w = end - a
                        v = tab[w] if w < len(tab) else -np.inf
                        crosses = np.array([n - 1 - int(win[p])])
                        if -1 in wk.banned.get((i, kind, int(p)), ()) or \
                                not clear(i, kind, np.array([w]), rels, crosses)[0]:
                            continue
                        if base + v - pen > final[0]:
                            final = (base + v - pen, (i, last, p))
                        continue
                    q = np.arange(p + 1, P)
                    widths = xs[q] - a - g
                    q, widths = q[widths < len(tab)], widths[widths < len(tab)]
                    v = tab[widths] - pen
                    live = np.isfinite(v)
                    if live.any():
                        ok = np.zeros(len(q), bool)
                        ok[live] = clear(i, kind, widths[live], rels, (win[q] - win[p])[live])
                        v = np.where(ok, v, -np.inf)
                    for qq in wk.banned.get((i, kind, int(p)), ()):
                        v[q == qq] = -np.inf
                    new = base + v
                    up = new > best[j, kind, q]
                    best[j, kind, q[up]] = new[up]
                    for qq in q[up]:
                        back[(j, kind, int(qq))] = (i, last, int(p))
    if final[1] is None:
        return None
    score, (i, last, p) = final
    kind = (len(rest) - i) - 1
    blocks = [(i, kind, int(xs[p]), end - int(xs[p]), n - 1 - int(win[p]), p, -1)]
    j, k, q = i, last, p
    while j > 0:
        i, last, p = back[(j, k, q)]
        blocks.append((i, k, int(xs[p]), int(xs[q] - xs[p]) - g, int(win[q] - win[p]), p, q))
        j, k, q = i, last, p
    return score, int(xs[q]) - m - g, q, blocks[::-1]


def _giant_faces(placements: list[Placement]) -> list[str]:
    """Photos (not the hero) whose faces read more than P_HARMONY_RATIO x the strip's typical face height."""
    rest = [p for p in placements[1:] if p.faces]
    heights = sorted(f[3] - f[1] for p in rest for f in p.faces)
    if len(heights) < 3:
        return []
    typical = heights[len(heights) // 2]
    return [p.id for p in rest if max(f[3] - f[1] for f in p.faces) > P_HARMONY_RATIO * typical]


def _warn_compromise(order, grade: dict[int, int], warnings) -> None:
    if warnings is None:
        return
    for i, v in sorted(grade.items()):
        if v == 2:
            warnings.append(f"Photo {order[i].id}: its face is cut by the strip's crop (no layout kept it whole); "
                            "swap it for a wider shot if that matters.")
        elif v == 1:
            warnings.append(f"Photo {order[i].id}: its person sits tight against the frame edge (no layout "
                            "gave them more room).")


def _strip_slide(order, rects, crops, crossing, closer, size, n, warnings) -> Slide:
    placements = []
    for idx, (p, r, crop) in enumerate(zip(order, rects, crops)):
        role = "hero" if idx == 0 else "bridge" if idx - 1 in crossing else "closer" if p is closer else "support"
        placements.append(_placement(p, Cell(*r, role), crop))
    if warnings is not None:
        warnings += [f"Photo {pid}'s face reads much bigger than its neighbours' (a close-up beside wider shots); "
                     "it would sit better as the hero (first in the list), or swapped for a wider shot."
                     for pid in _giant_faces(placements)]
    return Slide(size, placements, slices=n)


def _layout_p(srcs: list[Src], size: str, g: int, m: int, slides: int | None, warnings=None) -> list[Slide]:
    k = len(srcs)
    if not P_PHOTOS[0] <= k <= P_PHOTOS[1]:
        raise LayoutError(f"Layout P takes {P_PHOTOS[0]} to {P_PHOTOS[1]} photos; there are {k}.")
    n = panorama_slides(k, slides)
    if n > k - 1:
        raise LayoutError(f"A {n}-slide panorama needs at least {n + 1} photos (the hero, the closer and one "
                          f"photo crossing each seam between slides); there are {k}. Use {k - 1} slides.")
    hero = _hero_of(srcs)
    rest = [p for p in srcs if p is not hero]
    closer = next((p for p in rest if p.role == "closer"), rest[-1])
    rest = [p for p in rest if p is not closer] + [closer]  # it mirrors the hero: alone, full height, last slide
    what = f"a {n}-slide panorama on a {size}"
    W, H = SIZES[size]
    end, hin = W * n - m, H - 2 * m
    seams = [W * j for j in range(1, n)]
    lo = math.ceil(P_HERO_SHARE * W * H / hin)
    grid = [(x, s) for s in range(n) for x in range(W * s + BRIDGE_MIN + g, W * (s + 1) - BRIDGE_MIN + 1, P_STEP)]
    xs, win = np.array([x for x, _ in grid]), np.array([s for _, s in grid])
    widths = np.arange(end + 1)
    walks = []
    for si, share in enumerate(P_SPLITS):
        h1 = round((hin - g) * share)
        h2 = hin - g - h1
        # The set's typical face: each photo's biggest face in an ordinary stack cell, median over the set.
        typical = [_face_height(p, h1, np.array([2 * BRIDGE_MIN]))[0] for p in rest if p.faces]
        target = float(np.median(typical)) if typical else 0.0
        tall = [_fills(p, hin, widths) - _harmony([_face_height(p, hin, widths)], target) for p in rest]
        stack = [_fills(p, h1, widths) + _fills(q, h2, widths)
                 - _harmony([_face_height(p, h1, widths), _face_height(q, h2, widths)], target)
                 for p, q in zip(rest, rest[1:])]
        for floor in P_BANDS:
            inband = (widths >= floor) & (widths <= P_COL_RATIO * floor)
            tables = [[np.where(inband, t, -np.inf) for t in tall], [np.where(inband, t, -np.inf) for t in stack]]
            walks.append(_Walk(si, h1, h2, tables, floor=floor))
    if not np.isfinite(_fills(hero, hin, np.arange(lo, W))).any():
        raise LayoutError(f"The hero photo {hero.id} is too small to fill most of slide 1 of {what} "
                          f"({hero.width}×{hero.height} px).")
    stuck = [p.id for i, p in enumerate(rest) if not any(
        np.isfinite(wk.tables[0][i]).any() or any(np.isfinite(wk.tables[1][j]).any() for j in (i - 1, i)
                                                  if 0 <= j < len(rest) - 1) for wk in walks)]
    if stuck:
        raise LayoutError(f"These photos are too small for any spot in {what}: {', '.join(stuck)}.")
    cache: dict = {}
    placed: set[str] = set()
    failed: set[str] = set()
    fallback = None  # (grade, plan): the least-bad workable plan, if none keeps every face and pads every person
    order = [hero, *rest]
    for attempt in range(P_RETRIES):
        for wk in walks:
            if wk.result is None:
                wk.result = _walk(wk, hero, rest, xs, win, end, g, m, hin, lo, n, W) or ()
        live = [wk for wk in walks if wk.result]
        if not live:
            if fallback is not None:
                _, wk, blocks, rects, crossing, crops, grade = fallback
                _warn_compromise(order, grade, warnings)
                return [_strip_slide(order, rects, crops, crossing, closer, size, n, warnings)]
            break
        wk = max(live, key=lambda w: w.result[0])  # max keeps the first mid-baseline on ties
        _, hw, hp, blocks = wk.result
        rects = [(m, m, hw, hin)]
        crossing: set[int] = set()
        for i, kind, x, w, crosses, _p, _q in blocks:
            cells = [(x, m, w, hin)] if kind == 0 else [(x, m, w, wk.h1), (x, m + wk.h1 + g, w, wk.h2)]
            rects += cells
            if crosses:
                crossing |= set(range(i, i + 1 + kind))
        crops = [_strip_crop(p, r, size, seams, cache) for p, r in zip(order, rects)]
        placed |= {p.id for p, c in zip(order, crops) if c is not None}
        failed |= {p.id for p, c in zip(order, crops) if c is None}
        # 2: a face left out (its body may remain, headless); 1: a person jammed against the frame; 0: clean.
        grade = {i: 2 if any(not _inside(b, c) for b in p.faces)
                 else 1 if any(not _inside(_pad(b, p.width, p.height), c) for b in p.must) else 0
                 for i, (p, c) in enumerate(zip(order, crops)) if c is not None}
        tight = [i for i, v in grade.items() if v]
        worst = max(grade.values(), default=0)
        if all(c is not None for c in crops) and tight and (fallback is None or worst < fallback[0]):
            fallback = (worst, wk, blocks, rects, crossing, crops, grade)
        if all(c is not None for c in crops) and tight and attempt < P_RETRIES - 1:
            for i, kind, _x, _w, _crosses, p, q in blocks:  # a person jammed against the frame: try elsewhere
                if any(1 + t in tight for t in range(i, i + 1 + kind)):
                    wk.banned.setdefault((i, kind, p), set()).add(q)
            if 0 in tight:
                wk.hero_banned.add(hp)
            wk.result = None
            continue
        if all(c is not None for c in crops):
            if fallback is not None and fallback[0] < worst:  # the last try was worse than one already seen
                _, wk, blocks, rects, crossing, crops, grade = fallback
            _warn_compromise(order, grade, warnings)
            return [_strip_slide(order, rects, crops, crossing, closer, size, n, warnings)]
        if crops[0] is None:
            wk.hero_banned.add(hp)
        for i, kind, _x, _w, _crosses, p, q in blocks:
            if any(crops[1 + t] is None for t in range(i, i + 1 + kind)):
                wk.banned.setdefault((i, kind, p), set()).add(q)
        wk.result = None
    if fallback is not None:
        _, wk, blocks, rects, crossing, crops, grade = fallback
        _warn_compromise(order, grade, warnings)
        return [_strip_slide(order, rects, crops, crossing, closer, size, n, warnings)]
    heights = sorted({hin, *(h for wk in walks for h in (wk.h1, wk.h2))})
    blocked = [p.id for p in rest if _never_bridges(p, heights, end - BRIDGE_MIN)] or sorted(failed - placed)
    if blocked:
        raise LayoutError(f"These photos have a face that can't be kept {SEAM_MARGIN} px clear of the seams between "
                          f"slides anywhere in {what}: {', '.join(blocked)}. Swap them for a wider shot or one with "
                          "the face off-centre.")
    auto = panorama_slides(k)
    hint = f"use {auto} slides" if n != auto else "try fewer slides or swap a photo"
    raise LayoutError(f"The photos can't be laid along {what} with every face clear of the seams between "
                      f"slides; {hint}.")


def significant_faces(faces, w: int, h: int) -> list[tuple[int, int, int, int]]:
    """The faces layout protects, in the w x h photo's px: every face whose short side is at least MIN_FACE of
    the photo's short side, plus always the largest face (a small subject in a wide shot still counts).
    faces: boxes or objects with .box."""
    boxes = [(math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3]))
             for b in (f.box if hasattr(f, "box") else f for f in faces)]
    if not boxes:
        return []
    big = max(range(len(boxes)), key=lambda i: (_area(boxes[i]), -i))
    return [b for i, b in enumerate(boxes)
            if i == big or min(b[2] - b[0], b[3] - b[1]) >= MIN_FACE * min(w, h)]


def _round_out(b) -> tuple[int, int, int, int]:
    return math.floor(b[0]), math.floor(b[1]), math.ceil(b[2]), math.ceil(b[3])


def _local_date(created: str | None) -> date | None:
    """Calendar date of an ISO 8601 timestamp, in UTC when it has an offset (no offset is taken as UTC)."""
    if not created:
        return None
    try:
        t = datetime.fromisoformat(created.replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=timezone.utc)
        return t.astimezone(timezone.utc).date()
    except (ValueError, OverflowError):  # unreadable, or so close to year 1/9999 that UTC falls off the calendar
        return None


@dataclass(frozen=True)
class Photo:
    """One input photo, in order (the first, or the one with role "hero", is the hero). width/height: px after
    EXIF rotation. faces: (x0, y0, x1, y1) boxes in those px from any detector you like (none is bundled).
    keep: indices into faces that must never be cropped out. role: hero, support or closer (layout P's last
    column). chapter: layout C's group name. created: ISO 8601 date/time, for layout D's month labels."""
    id: str
    width: int
    height: int
    faces: tuple[tuple[float, float, float, float], ...] = ()
    keep: tuple[int, ...] = ()
    role: str = "support"
    chapter: str | None = None
    created: str | None = None


def _sources(photos: list[Photo]) -> list[Src]:
    out = []
    for i, p in enumerate(photos):
        w, h = int(p.width), int(p.height)
        if w <= 0 or h <= 0:
            raise LayoutError(f"Photo {p.id} has no size ({w}x{h}).")
        mapped = []
        for f in p.faces:
            b = (max(0, math.floor(f[0] + 1e-6)), max(0, math.floor(f[1] + 1e-6)),
                 min(w, math.ceil(f[2] - 1e-6)), min(h, math.ceil(f[3] - 1e-6)))
            mapped.append(b if b[2] > b[0] and b[3] > b[1] else None)
        boxes = significant_faces([b for b in mapped if b is not None], w, h)
        must = [_round_out(mapped[j]) for j in sorted(set(p.keep))
                if 0 <= j < len(mapped) and mapped[j] is not None]
        boxes += [b for b in must if b not in boxes]  # a marked person stays protected even when small in the frame
        out.append(Src(p.id, w, h, tuple(boxes), p.role, p.chapter, p.created, _local_date(p.created), i,
                       tuple(dict.fromkeys(must))))
    return out


LAYOUTS = ("A", "B", "C", "D", "P")


def build(photos: list[Photo], layout: str, size: str, text: bool | None = None, gutter: int = 12,
          margin: int = 24, warnings: list | None = None, cover: bool = True,
          slides: int | None = None) -> list[Slide]:
    """Slides for one layout and size. text: True on where the layout allows, None the default (C titles on; D
    month labels when the photos span 3+ months), False off. cover: False makes layout B photos only (no collage
    slide). slides: layout P's slide count (None = auto). Warnings are appended to `warnings`."""
    if size not in SIZES:
        raise LayoutError(f"Unknown size {size!r} (allowed: {', '.join(SIZES)}).")
    if layout not in LAYOUTS:
        raise LayoutError(f"Unknown layout {layout!r} (allowed: {', '.join(LAYOUTS)}).")
    srcs = _sources(photos)
    if not srcs:
        raise LayoutError("There are no photos.")
    if layout == "A":
        return _layout_a(srcs, size, gutter, margin)
    if layout == "B":
        return _layout_b(srcs, size, gutter, margin, warnings, cover)
    if layout == "C":
        return _layout_c(srcs, size, gutter, margin, text is not False, warnings)
    if layout == "D":
        labels = text is True or (text is None and _months_spanned(srcs) >= 3)
        return _layout_d(srcs, size, gutter, margin, labels)
    return _layout_p(srcs, size, gutter, margin, slides, warnings)


def slide_json(slide: Slide) -> dict:
    d = asdict(slide)
    if d["slices"] == 1:
        del d["slices"]  # only a P strip records it
    return d
