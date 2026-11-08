import hashlib
import json
import random
from pathlib import Path

import pytest

import synth
from collage_layout import layout
from collage_layout.layout import SEAM_MARGIN, LayoutError, Photo, build, slide_json, smart_crop
from collage_layout.sizes import SAFE, SIZES

GOLDEN = json.loads((Path(__file__).parent / "data" / "golden.json").read_text(encoding="utf-8"))


def _photos(ps):
    return [Photo(p["id"], p["width"], p["height"], tuple(p["faces"]), tuple(p["keep"]), p["role"], p["chapter"],
                  p["created"]) for p in ps]


def _run(ps, lay, size, text, slides):
    warn = []
    try:
        s = build(_photos(ps), lay, size, text, warnings=warn, slides=slides)
    except LayoutError:
        return {"error": "LayoutError"}
    return {"slides": [slide_json(x) for x in s], "warnings": len(warn)}


def test_layouts_match_the_reference_engine():
    """golden.json holds hashes of reference layouts for these synthetic sets."""
    rng = random.Random(20240101)
    cases = synth.cases()
    assert len(cases) == len(GOLDEN)
    for (lay, size, n, text, slides, kw), gold in zip(cases, GOLDEN, strict=True):
        res = _run(synth.make_set(rng, n, **kw), lay, size, text, slides)
        digest = hashlib.sha256(json.dumps(res, sort_keys=True).encode()).hexdigest()
        assert digest == gold["sha256"], gold["case"]


def _all_slides():
    rng = random.Random(7)
    for lay, size, n, text, slides, kw in synth.cases():
        ps = synth.make_set(rng, n, **kw)
        try:
            yield lay, size, ps, build(_photos(ps), lay, size, text, slides=slides)
        except LayoutError:
            continue


def test_every_cell_is_on_the_canvas_and_never_enlarged():
    seen = 0
    for _, size, ps, slides in _all_slides():
        dims = {p["id"]: (p["width"], p["height"]) for p in ps}
        for s in slides:
            W, H = SIZES[size]
            W *= s.slices
            for pl in s.placements:
                c, (x0, y0, x1, y1) = pl.cell, pl.crop
                assert 0 <= c.x and 0 <= c.y and c.x + c.w <= W and c.y + c.h <= H
                assert x1 - x0 >= c.w and y1 - y0 >= c.h, "a photo would be enlarged"
                assert 0 <= x0 and 0 <= y0 and x1 <= dims[pl.id][0] and y1 <= dims[pl.id][1]
                assert abs((y1 - y0) - (x1 - x0) * c.h / c.w) <= 1, "crop shape differs from the cell's"
                seen += 1
    assert seen > 100


def test_cells_never_overlap():
    for _, _, _, slides in _all_slides():
        for s in slides:
            cells = [p.cell for p in s.placements]
            for i, a in enumerate(cells):
                for b in cells[i + 1:]:
                    assert a.x + a.w <= b.x or b.x + b.w <= a.x or a.y + a.h <= b.y or b.y + b.h <= a.y


def test_kept_faces_are_never_cropped_out():
    for _, _, ps, slides in _all_slides():
        by_id = {p["id"]: p for p in ps}
        for s in slides:
            for pl in s.placements:
                p = by_id[pl.id]
                x0, y0, x1, y1 = pl.crop
                for j in p["keep"]:
                    f = p["faces"][j]
                    assert x0 <= f[0] and y0 <= f[1] and f[2] <= x1 and f[3] <= y1, (pl.id, j)


def test_panorama_faces_stay_clear_of_the_seams():
    shapes = [(2400, 1800), (1800, 2400), (2400, 1600), (2000, 2000), (1800, 2400), (2400, 1800)]
    ps = [Photo(f"p{i}", w, h, faces=((w // 3 + i * 40, h // 4, w // 3 + i * 40 + w // 9, h // 4 + w // 7),),
                role="hero" if i == 0 else "support") for i, (w, h) in enumerate(shapes)]
    s = build(ps, "P", "post")[0]
    seams = [SIZES["post"][0] * k for k in range(1, s.slices)]
    faces = [f for pl in s.placements for f in pl.faces]
    assert s.slices >= 3 and len(faces) >= len(ps)
    for f in faces:
        for seam in seams:
            assert f[2] <= seam - SEAM_MARGIN or f[0] >= seam + SEAM_MARGIN, (f, seam)


def test_smart_crop_keeps_a_face_inside_the_safe_zone():
    photo = Photo("x", 4000, 3000)
    face = (3500, 200, 3800, 560)
    crop = smart_crop(photo, [face], 1080, 1350, safe=(0, 135, 1080, 1215))
    s = 1080 / (crop[2] - crop[0])
    assert crop[0] <= face[0] and face[2] <= crop[2]
    assert (face[1] - crop[1]) * s >= 135 and (face[3] - crop[1]) * s <= 1215


def test_smart_crop_without_faces_centres_on_the_upper_third():
    crop = smart_crop(Photo("x", 4000, 3000), [], 1000, 1000)
    assert crop == (500, 0, 3500, 3000)


def test_too_small_photo_is_a_clear_error():
    tiny = [Photo("big", 4000, 3000, role="hero"), Photo("b", 4000, 3000), Photo("tiny", 120, 90)]
    with pytest.raises(LayoutError, match="tiny"):
        build(tiny, "A", "post")


def test_layout_c_needs_chapters():
    ps = [Photo(f"p{i}", 3000, 3000) for i in range(3)]
    with pytest.raises(LayoutError, match="chapter"):
        build(ps, "C", "post")


@pytest.mark.parametrize("lay,size", [("Z", "post"), ("A", "square")])
def test_unknown_layout_or_size(lay, size):
    with pytest.raises(LayoutError, match="Unknown"):
        build([Photo("a", 3000, 3000)] * 3, lay, size)


def test_zero_size_photo_is_rejected():
    with pytest.raises(LayoutError, match="no size"):
        build([Photo("a", 0, 100), Photo("b", 3000, 3000), Photo("c", 3000, 3000)], "A", "post")


def test_month_labels_follow_the_dates():
    ps = [Photo(f"p{i}", 3000, 3000, created=f"2024-{m:02d}-10T12:00:00Z") for i, m in enumerate((1, 1, 4, 9))]
    slide = build(ps, "D", "post", text=None)[0]
    assert [t.text for t in slide.text] == ["JAN", "APR", "SEP"]


def test_local_date_uses_utc():
    assert str(layout._local_date("2024-01-01T01:00:00+05:00")) == "2023-12-31"
    assert layout._local_date("not a date") is None


def test_safe_zones_fit_their_canvases():
    for size, (w, h) in SIZES.items():
        x0, y0, x1, y1 = SAFE[size]
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
