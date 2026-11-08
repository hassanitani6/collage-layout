import json
import os
from pathlib import Path

import pytest
from PIL import Image

from collage_layout import cli, render
from collage_layout.cli import main
from collage_layout.doctor import redact


def _photo(path: Path, w: int, h: int, colour=(120, 140, 160), exif_rotate: bool = False) -> Path:
    im = Image.new("RGB", (w, h), colour)
    if exif_rotate:
        ex = Image.Exif()
        ex[0x0112] = 6
        im.save(path, "JPEG", exif=ex)
    else:
        im.save(path)
    return path


@pytest.fixture
def three(tmp_path):
    d = tmp_path / "in"
    d.mkdir()
    return [_photo(d / f"{n}.jpg", 2400, 1800) for n in ("a", "b", "c")]


def test_make_writes_slides_preview_and_layout(tmp_path, three):
    out = tmp_path / "out"
    assert main(["make", *map(str, three), "-o", str(out), "-q"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["01_A_post.jpg", "layout_A_post.json", "preview_A_post.jpg"]
    with Image.open(out / "01_A_post.jpg") as im:
        assert im.size == (1080, 1350)
    body = json.loads((out / "layout_A_post.json").read_text(encoding="utf-8"))
    assert body["photos"] == {"a": "a.jpg", "b": "b.jpg", "c": "c.jpg"}
    assert str(tmp_path) not in (out / "layout_A_post.json").read_text(encoding="utf-8")


def test_existing_outputs_are_refused_without_overwrite(tmp_path, three, capsys):
    out = tmp_path / "out"
    assert main(["make", *map(str, three), "-o", str(out), "-q"]) == 0
    before = (out / "01_A_post.jpg").read_bytes()
    assert main(["make", *map(str, three), "-o", str(out), "--background", "#000000", "-q"]) == 2
    assert "already exist" in capsys.readouterr().err
    assert (out / "01_A_post.jpg").read_bytes() == before
    assert main(["make", *map(str, three), "-o", str(out), "--background", "#000000", "--overwrite", "-q"]) == 0
    assert (out / "01_A_post.jpg").read_bytes() != before


def test_an_input_is_never_replaced(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    a = _photo(out / "01_A_post.jpg", 2400, 1800)
    b, c = _photo(tmp_path / "b.jpg", 2400, 1800), _photo(tmp_path / "c.jpg", 2400, 1800)
    before = a.read_bytes()
    assert main(["make", str(a), str(b), str(c), "-o", str(out), "--overwrite", "-q"]) == 2
    assert "would replace an input" in capsys.readouterr().err
    assert a.read_bytes() == before


def test_an_input_reached_through_a_hard_link_is_never_replaced(tmp_path, three, capsys):
    out = tmp_path / "out"
    out.mkdir()
    os.link(three[0], out / "01_A_post.jpg")
    assert main(["make", *map(str, three), "-o", str(out), "--overwrite", "-q"]) == 2
    assert "would replace an input" in capsys.readouterr().err


def test_out_dir_that_is_a_file(tmp_path, three, capsys):
    f = tmp_path / "taken"
    f.write_text("x", encoding="utf-8")
    assert main(["make", *map(str, three), "-o", str(f)]) == 2
    assert "not a folder" in capsys.readouterr().err


def test_reserved_windows_folder_name(tmp_path, three, capsys):
    assert main(["make", *map(str, three), "-o", str(tmp_path / "CON .")]) == 2
    assert "reserves" in capsys.readouterr().err
    assert not (tmp_path / "CON .").exists()


def test_nothing_is_written_when_the_layout_fails(tmp_path, capsys):
    a, b = _photo(tmp_path / "a.jpg", 2400, 1800), _photo(tmp_path / "b.jpg", 2400, 1800)
    out = tmp_path / "out"
    assert main(["make", str(a), str(b), "-o", str(out)]) == 2
    assert "at least 3" in capsys.readouterr().err
    assert not out.exists()


def test_interrupted_write_leaves_no_partial_file(tmp_path, three, monkeypatch):
    out = tmp_path / "out"
    assert main(["make", *map(str, three), "-o", str(out), "-q"]) == 0
    before = (out / "01_A_post.jpg").read_bytes()

    def boom(self, fp, *a, **k):
        Path(fp).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(Image.Image, "save", boom)
    with pytest.raises(KeyboardInterrupt):
        main(["make", *map(str, three), "-o", str(out), "--overwrite", "-q"])
    assert (out / "01_A_post.jpg").read_bytes() == before
    assert not list(out.glob("*.part")) and not list(out.glob(".*"))


def test_spec_problems_are_all_listed(tmp_path, capsys):
    _photo(tmp_path / "a.jpg", 2400, 1800)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"photos": [
        {"file": "a.jpg", "role": "boss"},
        {"file": "a.jpg", "faces": [[10, 10, 5, 5]], "keep": [3]},
        {"files": "x"},
        {"file": "a.jpg", "created": "yesterday"},
    ]}), encoding="utf-8")
    assert main(["plan", "--spec", str(spec)]) == 2
    err = capsys.readouterr().err
    for bit in ("role must be", "faces must be", "keep must", "unknown key 'files'", "\"file\" must", "created"):
        assert bit in err


def test_spec_that_is_not_json_or_too_deep(tmp_path, capsys):
    spec = tmp_path / "spec.json"
    spec.write_text("[" * 100000, encoding="utf-8")
    assert main(["plan", "--spec", str(spec)]) == 2
    assert "isn't valid JSON" in capsys.readouterr().err


def test_duplicate_names_are_refused(tmp_path, capsys):
    (tmp_path / "x").mkdir()
    files = [_photo(tmp_path / "a.jpg", 2400, 1800), _photo(tmp_path / "x" / "A.png", 2400, 1800),
             _photo(tmp_path / "c.jpg", 2400, 1800)]
    assert main(["plan", *map(str, files)]) == 2
    assert "same name" in capsys.readouterr().err


def test_unreadable_photo_is_a_clean_error(tmp_path, capsys):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    good = [_photo(tmp_path / f"{n}.jpg", 2400, 1800) for n in "bc"]
    assert main(["plan", str(bad), *map(str, good)]) == 2
    assert "couldn't read bad.jpg" in capsys.readouterr().err


def test_oversized_photo_is_refused_before_decoding(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(render, "MAX_PIXELS", 1000)
    files = [_photo(tmp_path / f"{n}.jpg", 100, 100) for n in "abc"]
    assert main(["plan", *map(str, files)]) == 2
    assert "refused" in capsys.readouterr().err


def test_exif_rotation_is_respected(tmp_path):
    p = _photo(tmp_path / "r.jpg", 300, 200, exif_rotate=True)
    assert render.photo_size(p) == (200, 300)
    assert render.load_photo(p).size == (200, 300)


def test_plan_prints_json_and_writes_nothing(tmp_path, three, capsys):
    before = set(tmp_path.rglob("*"))
    assert main(["plan", *map(str, three), "--layout", "D"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["layout"] == "D" and len(body["slides"][0]["placements"]) == 3
    assert set(tmp_path.rglob("*")) == before


def test_photos_and_spec_together_are_refused(tmp_path, three, capsys):
    spec = tmp_path / "s.json"
    spec.write_text('{"photos": []}', encoding="utf-8")
    assert main(["plan", str(three[0]), "--spec", str(spec)]) == 2
    assert "not both" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--quality", "0"], ["--background", "blue"], ["--gutter", "-1"]])
def test_bad_options(tmp_path, three, flag, capsys):
    assert main(["make", *map(str, three), "-o", str(tmp_path / "o"), *flag]) == 2
    assert not (tmp_path / "o").exists()


def test_demo_then_every_layout(tmp_path):
    d = tmp_path / "demo"
    assert main(["demo", "-o", str(d), "-q"]) == 0
    assert main(["demo", "-o", str(d), "-q"]) == 2  # refuses to replace its own earlier files
    for lay in "ABCDP":
        assert main(["make", "--spec", str(d / "spec.json"), "--layout", lay, "-o", str(tmp_path / "o"), "-q"]) == 0
    strip = sorted((tmp_path / "o").glob("[0-9][0-9]_P_post.jpg"))
    assert len(strip) >= 3
    with Image.open(strip[0]) as im:
        assert im.size == (1080, 1350)


def test_reserved_names_helper():
    assert cli.reserved_on_windows("nul") and cli.reserved_on_windows("COM1.txt") and cli.reserved_on_windows("aux. ")
    assert not cli.reserved_on_windows("console") and not cli.reserved_on_windows("collage")


def test_doctor_redacts_home_and_email():
    home = str(Path.home())
    text = redact(f"{home}/x and /Users/someone/y and me@example.com api_key=abc")
    assert home not in text and "someone" not in text and "me@example.com" not in text and "abc" not in text


def test_doctor_runs(capsys):
    assert main(["doctor"]) == 0
    assert "jpeg: ok" in capsys.readouterr().out


# ---- review fixes ----

def _spec(tmp_path, entries, name="spec.json"):
    spec = tmp_path / name
    spec.write_text(json.dumps({"photos": entries}), encoding="utf-8")
    return spec


def test_huge_face_numbers_are_a_clean_error(tmp_path, capsys):
    for n in "abc":
        _photo(tmp_path / f"{n}.jpg", 2400, 1800)
    spec = _spec(tmp_path, [{"file": "a.jpg", "faces": [[0, 0, 10 ** 400, 10 ** 400]]}, {"file": "b.jpg"},
                            {"file": "c.jpg"}])
    assert main(["plan", "--spec", str(spec)]) == 2
    assert "faces must be" in capsys.readouterr().err


def test_out_of_range_date_is_treated_as_unknown(tmp_path, capsys):
    for n in "abcd":
        _photo(tmp_path / f"{n}.jpg", 2400, 1800)
    spec = _spec(tmp_path, [{"file": f"{n}.jpg", "created": "9999-12-31T23:00:00-05:00"} for n in "abcd"])
    assert main(["plan", "--spec", str(spec), "--layout", "D", "--text", "on"]) == 0
    assert json.loads(capsys.readouterr().out)["slides"][0]["text"] == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_outputs_get_normal_permissions(tmp_path, three):
    out = tmp_path / "out"
    assert main(["make", *map(str, three), "-o", str(out), "-q"]) == 0
    mask = os.umask(0o022)
    os.umask(mask)
    for f in out.iterdir():
        assert f.stat().st_mode & 0o777 == 0o666 & ~mask, f.name


def _slide_pixel(out: Path, xy=(540, 400)):
    with Image.open(out / "01_A_post.jpg") as im:
        return im.convert("RGB").getpixel(xy)


def _three_of(tmp_path, im: Image.Image, ext=".png"):
    paths = []
    for n in "abc":
        p = tmp_path / f"{n}{ext}"
        im.save(p)
        paths.append(p)
    return paths


def test_16_bit_greyscale_is_scaled_not_blown_out(tmp_path):
    im = Image.new("I;16", (2400, 1800), 32768)  # mid grey in 16-bit
    out = tmp_path / "out"
    assert main(["make", *map(str, _three_of(tmp_path, im)), "-o", str(out), "-q"]) == 0
    r, g, b = _slide_pixel(out)
    assert 110 <= r <= 145 and r == g == b


def test_16_bit_values_scale_in_to_rgb():
    from collage_layout.render import to_rgb
    for mode in ("I;16", "I;16B"):
        assert to_rgb(Image.new(mode, (4, 4), 65535)).getpixel((0, 0)) == (255, 255, 255)
    assert to_rgb(Image.new("I", (4, 4), 32768)).getpixel((0, 0))[0] in (127, 128)


def test_cmyk_photo_is_converted(tmp_path):
    im = Image.new("CMYK", (2400, 1800), (0, 255, 255, 0))  # pure red in CMYK
    out = tmp_path / "out"
    assert main(["make", *map(str, _three_of(tmp_path, im, ".jpg")), "-o", str(out), "-q"]) == 0
    r, g, b = _slide_pixel(out)
    assert r > 200 and g < 60 and b < 60


def test_transparency_is_composited_over_the_background(tmp_path):
    im = Image.new("RGBA", (2400, 1800), (255, 0, 0, 0))  # fully transparent red
    out = tmp_path / "out"
    files = _three_of(tmp_path, im)
    assert main(["make", *map(str, files), "-o", str(out), "--background", "#00ff00", "-q"]) == 0
    r, g, b = _slide_pixel(out)
    assert g > 200 and r < 60, "the transparent photo should show the green background, not black or red"


def test_total_pixel_budget(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(render, "MAX_TOTAL_PIXELS", 2400 * 1800 * 2)
    files = [_photo(tmp_path / f"{n}.jpg", 2400, 1800) for n in "abc"]
    assert main(["plan", *map(str, files)]) == 2
    assert "megapixels" in capsys.readouterr().err


def test_photos_load_one_slide_at_a_time(tmp_path, monkeypatch):
    for n in "abcde":
        _photo(tmp_path / f"{n}.jpg", 1800, 2400)
    loaded = []
    real = render.load_photo

    def counting(path, *a, **k):
        loaded.append(path.name)
        return real(path, *a, **k)

    monkeypatch.setattr(render, "load_photo", counting)
    assert main(["make", str(tmp_path), "--layout", "B", "-o", str(tmp_path / "o"), "-q"]) == 0
    # the cover's 4 photos are loaded for the cover, then each photo again for its own slide: nothing is held
    # in memory across slides
    assert len(loaded) == 4 + 5


def test_spec_paths_stay_in_the_spec_folder(tmp_path, capsys):
    inner = tmp_path / "inner"
    inner.mkdir()
    for n in "abc":
        _photo(tmp_path / f"{n}.jpg", 2400, 1800)
    spec = _spec(inner, [{"file": "../a.jpg"}, {"file": str(tmp_path / "b.jpg")}, {"file": "../c.jpg"}])
    assert main(["plan", "--spec", str(spec)]) == 2
    err = capsys.readouterr().err
    assert "outside its own folder" in err and "--allow-outside" in err
    assert main(["plan", "--spec", str(spec), "--allow-outside"]) == 0


def test_output_that_is_a_folder(tmp_path, three, capsys):
    out = tmp_path / "out"
    (out / "01_A_post.jpg").mkdir(parents=True)
    assert main(["make", *map(str, three), "-o", str(out), "--overwrite"]) == 2
    assert "is a folder" in capsys.readouterr().err


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_output_that_is_a_dangling_link(tmp_path, three, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "01_A_post.jpg").symlink_to(tmp_path / "gone.jpg")
    assert main(["make", *map(str, three), "-o", str(out), "--overwrite"]) == 2
    assert "no longer exists" in capsys.readouterr().err
    assert not (tmp_path / "gone.jpg").exists()


def test_location_and_camera_data_are_not_copied_to_outputs(tmp_path):
    ex = Image.Exif()
    ex[0x010F] = "PlantedCamera"
    ex.get_ifd(0x8825)[2] = (45.0, 25.0, 0.0)  # GPSLatitude
    files = []
    for n in "abc":
        p = tmp_path / f"{n}.jpg"
        Image.new("RGB", (2400, 1800), (90, 120, 150)).save(p, exif=ex)
        files.append(p)
    with Image.open(files[0]) as im:
        assert im.getexif().get_ifd(0x8825), "the test photo must really carry GPS data"
    out = tmp_path / "out"
    assert main(["make", *map(str, files), "-o", str(out), "-q"]) == 0
    for f in out.glob("*.jpg"):
        with Image.open(f) as im:
            assert not im.getexif().get_ifd(0x8825) and 0x010F not in im.getexif()
            assert b"PlantedCamera" not in f.read_bytes()
