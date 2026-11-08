"""collage-layout: lay photos out as portrait collages for feed posts and Stories, with smart crops.

    collage-layout demo [-o DIR]                    six synthetic photos and a spec.json to try it on
    collage-layout make PHOTOS... [--layout A]      slides as JPEGs, a preview sheet and the layout as JSON
    collage-layout make --spec spec.json            the same, with roles, chapters, dates and face boxes
    collage-layout plan PHOTOS...                   only the layout (cells and crops), as JSON
    collage-layout doctor                           environment report for bug reports

Layouts: A one collage (3-9 photos), B a cover collage then each photo full-frame, C one collage per chapter,
D an even grid of tiles, P one long strip cut into slides that swipe as one picture.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import __version__

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
MAX_PHOTOS = 30
SPEC_KEYS = {"file", "role", "chapter", "created", "faces", "keep"}
ROLES = ("hero", "support", "closer")
MAX_SPEC_BYTES = 5_000_000
RESERVED = re.compile(r"^(con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])$", re.IGNORECASE)


class CliError(Exception):
    """A problem with the user's input; printed as one clean error message."""


@dataclass
class Input:
    path: Path
    photo: object  # layout.Photo


def reserved_on_windows(name: str) -> bool:
    """Windows ignores trailing dots and spaces and everything after the first dot when matching device names."""
    return bool(RESERVED.match(name.rstrip(" .").split(".")[0].rstrip(" ")))


def _atomic(dest: Path, write) -> None:
    """Write to a new, uniquely named temporary file beside dest, then rename it over dest, so an interrupted run
    never leaves a half-written file and never touches a file it didn't create."""
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(name)
    try:
        os.chmod(tmp, 0o666 & ~_umask())  # mkstemp makes the file private (0600); outputs get normal permissions
        write(tmp)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _umask() -> int:
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))
    except OSError:
        return False


def check_outputs(outputs: list[Path], inputs: list[Path], out_dir: Path, overwrite: bool) -> None:
    """Refuse, before any work is written, outputs that would replace an input or already exist (without
    --overwrite), and an output folder that is really a file."""
    if out_dir.exists() and not out_dir.is_dir():
        raise CliError(f"{out_dir} is not a folder (a file has that name); choose another -o")
    bad = [f"{out} would replace an input file" for out in outputs if any(_same_file(out, i) for i in inputs)]
    bad += [f"{out} is a folder; move or rename it, or choose another -o" for out in outputs if out.is_dir()]
    bad += [f"{out} is a link to something that no longer exists; remove it or choose another -o"
            for out in outputs if out.is_symlink() and not out.exists()]
    if bad:
        raise CliError("nothing was written:\n  " + "\n  ".join(bad))
    existing = [out for out in outputs if out.exists()]
    if existing and not overwrite:
        shown = "\n  ".join(str(p) for p in existing[:10]) + ("\n  ..." if len(existing) > 10 else "")
        raise CliError(f"{len(existing)} output file(s) already exist, so nothing was written:\n  {shown}\n"
                       "Use --overwrite to replace them, or choose another -o.")


def _photo_files(paths: list[Path]) -> list[Path]:
    out, missing = [], []
    for p in paths:
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in PHOTO_TYPES
                          and not f.name.startswith("."))
        elif p.is_file():
            out.append(p)
        else:
            missing.append(str(p))
    if missing:
        raise CliError("not found: " + ", ".join(missing))
    odd = [p.name for p in out if p.suffix.lower() not in PHOTO_TYPES]
    if odd:
        raise CliError(f"not a supported photo: {', '.join(odd)} (looked for {', '.join(sorted(PHOTO_TYPES))})")
    return out


MAX_COORD = 1_000_000  # px; far beyond any real photo, small enough that no arithmetic overflows


def _number(v) -> bool:
    # The range check comes first: math.isfinite turns a huge JSON integer into a float, which overflows.
    return (isinstance(v, (int, float)) and not isinstance(v, bool) and -MAX_COORD <= v <= MAX_COORD
            and math.isfinite(v))


def _entry_problems(n: int, e) -> list[str]:
    if not isinstance(e, dict):
        return [f"entry {n} must be an object with at least a \"file\""]
    where = f"entry {n}" + (f" ({e['file']})" if isinstance(e.get("file"), str) else "")
    out = [f"{where}: unknown key {k!r} (allowed: {', '.join(sorted(SPEC_KEYS))})" for k in e if k not in SPEC_KEYS]
    if not isinstance(e.get("file"), str) or not e.get("file"):
        out.append(f"{where}: \"file\" must be a file name")
    if "role" in e and e["role"] not in ROLES:
        out.append(f"{where}: role must be one of {', '.join(ROLES)}")
    if "chapter" in e and not (isinstance(e["chapter"], str) and e["chapter"].strip()):
        out.append(f"{where}: chapter must be a non-empty name")
    if "created" in e:
        try:
            datetime.fromisoformat(str(e["created"]).replace("Z", "+00:00"))
            if not isinstance(e["created"], str):
                raise ValueError
        except ValueError:
            out.append(f"{where}: created must be an ISO date like 2025-06-30 or 2025-06-30T20:30:00Z")
    faces = e.get("faces", [])
    if not isinstance(faces, list) or not all(
            isinstance(f, list) and len(f) == 4 and all(_number(v) for v in f) and f[2] > f[0] and f[3] > f[1]
            for f in faces):
        out.append(f"{where}: faces must be a list of [x0, y0, x1, y1] boxes with x1 > x0 and y1 > y0")
        faces = []
    if len(faces) > 100:
        out.append(f"{where}: at most 100 faces per photo")
    keep = e.get("keep", [])
    if not isinstance(keep, list) or not all(isinstance(k, int) and not isinstance(k, bool)
                                             and 0 <= k < len(faces) for k in keep):
        out.append(f"{where}: keep must list face numbers, counting from 0, that exist in faces")
    return out


def _inside(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def _read_spec(path: Path, allow_outside: bool = False) -> list[tuple[Path, dict]]:
    if not path.is_file():
        raise CliError(f"not found: {path}")
    if path.stat().st_size > MAX_SPEC_BYTES:
        raise CliError(f"{path.name} is bigger than {MAX_SPEC_BYTES // 1_000_000} MB; is it the right file?")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as e:
        raise CliError(f"{path.name} isn't valid JSON ({type(e).__name__})") from None
    if not isinstance(body, dict) or set(body) != {"photos"} or not isinstance(body["photos"], list):
        raise CliError(f"{path.name} must be an object with one key, \"photos\", holding a list")
    problems = [p for n, e in enumerate(body["photos"], 1) for p in _entry_problems(n, e)]
    if problems:
        raise CliError(f"{path.name} has problems, so nothing was made:\n  " + "\n  ".join(problems))
    entries = [(path.parent / e["file"], e) for e in body["photos"]]
    if not allow_outside:
        # A spec someone else wrote must not quietly pull in other files from your computer (their pixels would end
        # up in slides you might share), so paths stay inside the spec's folder unless you say otherwise.
        outside = [e["file"] for f, e in entries if Path(e["file"]).is_absolute() or not _inside(f, path.parent)]
        if outside:
            raise CliError("the spec names files outside its own folder: " + ", ".join(outside)
                           + "\nMove them next to the spec, or add --allow-outside if you trust this spec.")
    missing = [str(f) for f, _ in entries if not f.is_file()]
    if missing:
        raise CliError("files named in the spec were not found: " + ", ".join(missing))
    odd = [f.name for f, _ in entries if f.suffix.lower() not in PHOTO_TYPES]
    if odd:
        raise CliError(f"not a supported photo: {', '.join(odd)} (looked for {', '.join(sorted(PHOTO_TYPES))})")
    return entries


def gather(args) -> list[Input]:
    """The photos to lay out, in order, with their sizes read from the files (not decoded)."""
    from . import render
    from .layout import Photo
    from .render import photo_size
    if args.spec and args.inputs:
        raise CliError("give photos or --spec, not both")
    if args.spec:
        entries = _read_spec(args.spec, args.allow_outside)
    elif args.inputs:
        entries = [(p, {}) for p in _photo_files(args.inputs)]
    else:
        raise CliError("give at least one photo or folder, or --spec (see --help)")
    if not entries:
        raise CliError("no photos found (looked for " + ", ".join(sorted(PHOTO_TYPES)) + ")")
    if len(entries) > MAX_PHOTOS:
        raise CliError(f"{len(entries)} photos given; at most {MAX_PHOTOS}")
    seen: dict[str, Path] = {}
    for f, _ in entries:
        key = f.stem.casefold()
        if key in seen:
            raise CliError(f"{seen[key].name} and {f.name} have the same name; photos are told apart by name, "
                           "so rename one")
        seen[key] = f
    out, total = [], 0
    for f, e in entries:
        try:
            w, h = photo_size(f)
        except Exception as err:  # Pillow raises many types for unreadable files; each becomes one clean message
            raise CliError(f"couldn't read {f.name}: {_why(err)}") from None
        total += w * h
        if total > render.MAX_TOTAL_PIXELS:
            raise CliError(f"these photos add up to more than {render.MAX_TOTAL_PIXELS // 1_000_000} megapixels; "
                           "use fewer or smaller photos")
        faces = tuple(tuple(float(v) for v in b) for b in e.get("faces", []))
        out.append(Input(f, Photo(f.stem, w, h, faces, tuple(e.get("keep", [])), e.get("role", "support"),
                                  e.get("chapter"), e.get("created"))))
    return out


def _why(err: Exception) -> str:
    from PIL import Image, UnidentifiedImageError
    if isinstance(err, UnidentifiedImageError):
        return "not an image Pillow can read"
    if isinstance(err, Image.DecompressionBombError):
        return "too many pixels (refused to protect your memory)"
    if isinstance(err, MemoryError):
        return "not enough memory"
    if isinstance(err, (OSError, ValueError, SyntaxError)):
        return str(err) or type(err).__name__
    raise err


TEXT = {"auto": None, "on": True, "off": False}


def _plan(args, inputs: list[Input]):
    from .layout import LayoutError, build
    if not 0 <= args.gutter <= 200 or not 0 <= args.margin <= 300:
        raise CliError("--gutter must be 0-200 px and --margin 0-300 px")
    if args.slides is not None and not 2 <= args.slides <= 20:
        raise CliError("--slides must be between 2 and 20")
    warnings: list[str] = []
    try:
        slides = build([i.photo for i in inputs], args.layout, args.size, TEXT[args.text], args.gutter, args.margin,
                       warnings, cover=not args.no_cover, slides=args.slides)
    except LayoutError as e:
        raise CliError(str(e)) from None
    return slides, warnings


def _layout_json(args, inputs: list[Input], slides, warnings) -> str:
    from .layout import slide_json
    body = {"tool": f"collage-layout {__version__}", "layout": args.layout, "size": args.size,
            "photos": {i.photo.id: i.path.name for i in inputs}, "slides": [slide_json(s) for s in slides],
            "warnings": warnings}
    return json.dumps(body, indent=1) + "\n"


def _cmd_plan(args) -> int:
    inputs = gather(args)
    slides, warnings = _plan(args, inputs)
    print(_layout_json(args, inputs, slides, warnings), end="")
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


def _cmd_make(args) -> int:
    from .render import RenderError, cut, load_photo, parse_colour, preview, render_slide
    if not 1 <= args.quality <= 100:
        raise CliError("--quality must be between 1 and 100")
    if args.font is not None and not args.font.is_file():
        raise CliError(f"font not found: {args.font}")
    try:
        bg = parse_colour(args.background)
    except RenderError as e:
        raise CliError(str(e)) from None
    inputs = gather(args)
    slides, warnings = _plan(args, inputs)
    tag = f"{args.layout}_{args.size}"
    count = sum(s.slices for s in slides)
    finals = [args.out_dir / f"{n:02d}_{tag}.jpg" for n in range(1, count + 1)]
    sheet, plan_file = args.out_dir / f"preview_{tag}.jpg", args.out_dir / f"layout_{tag}.json"
    sources = [i.path for i in inputs] + ([args.spec] if args.spec else []) + ([args.font] if args.font else [])
    check_outputs([*finals, sheet, plan_file], sources, args.out_dir, args.overwrite)
    paths = {i.photo.id: i.path for i in inputs}
    try:
        images, chapters, seams = [], 0, 0
        for s in slides:
            photos = {p.id: load_photo(paths[p.id], bg) for p in s.placements}  # one slide's photos at a time
            img, chapters = render_slide(s, photos, bg, TEXT[args.text] is not False, args.font, chapters)
            del photos
            if s.slices > 1:
                images += cut(img, s.slices)
                strip, seams = img, s.slices
            else:
                images.append(img)
        sheet_img = preview([strip], seams) if seams and len(slides) == 1 else preview(images)
    except RenderError as e:
        raise CliError(str(e)) from None
    except Exception as err:  # unreadable or corrupt image data: one clean message, unexpected errors re-raised
        raise CliError(f"couldn't draw the slides: {_why(err)}") from None
    text = _layout_json(args, inputs, slides, warnings)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for img, dest in zip(images, finals):
        _atomic(dest, lambda p, img=img: img.save(p, "JPEG", quality=args.quality))
    _atomic(sheet, lambda p: sheet_img.save(p, "JPEG", quality=90))
    _atomic(plan_file, lambda p: p.write_text(text, encoding="utf-8", newline="\n"))
    stale = sorted(f.name for f in args.out_dir.glob(f"[0-9][0-9]_{tag}.jpg") if f not in finals)
    if not args.quiet:
        for dest in finals:
            print(f"slide -> {dest}")
        print(f"preview -> {sheet}\nlayout -> {plan_file}")
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if stale:
        print(f"note: older slides from an earlier run are still in the folder: {', '.join(stale)}", file=sys.stderr)
    return 0


def _cmd_demo(args) -> int:
    from .demo import PHOTOS, write_demo
    outs = [args.out_dir / f"{p[0]}.jpg" for p in PHOTOS] + [args.out_dir / "spec.json"]
    check_outputs(outs, [], args.out_dir, args.overwrite)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_demo(args.out_dir, _atomic)
    if not args.quiet:
        print(f"wrote {len(PHOTOS)} synthetic photos and spec.json -> {args.out_dir}")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="collage-layout", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"collage-layout {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def layout_options(s):
        s.add_argument("inputs", nargs="*", type=Path, help="photos or folders of photos, in order (first = hero)")
        s.add_argument("--spec", type=Path, help="JSON file listing photos with roles, chapters, dates, face boxes")
        s.add_argument("--allow-outside", action="store_true",
                       help="let the spec name photos outside its own folder (only for specs you trust)")
        s.add_argument("--layout", choices=("A", "B", "C", "D", "P"), default="A", help="(default: A)")
        s.add_argument("--size", choices=("post", "story"), default="post",
                       help="post 1080x1350 or story 1080x1920 (default: post)")
        s.add_argument("--gutter", type=int, default=12, help="px between photos (default: 12)")
        s.add_argument("--margin", type=int, default=24, help="px around the edge (default: 24)")
        s.add_argument("--slides", type=int, help="layout P: number of slides (default: about 0.6 per photo)")
        s.add_argument("--no-cover", action="store_true", help="layout B: no cover collage, single photos only")
        s.add_argument("--text", choices=tuple(TEXT), default="auto",
                       help="chapter titles (C) and month labels (D): auto, on or off (default: auto)")
        s.add_argument("-q", "--quiet", action="store_true")

    s = sub.add_parser("make", help="draw the slides")
    layout_options(s)
    s.add_argument("-o", "--out-dir", type=Path, default=Path("collage"), help="output folder (default: ./collage)")
    s.add_argument("--background", default="#ffffff", help="background colour (default: #ffffff)")
    s.add_argument("--font", type=Path, help="a .ttf/.otf font for text (default: Pillow's built-in font)")
    s.add_argument("--quality", type=int, default=95, help="JPEG quality 1-100 (default: 95)")
    s.add_argument("--overwrite", action="store_true", help="replace existing output files")
    s = sub.add_parser("plan", help="print the layout as JSON without drawing anything")
    layout_options(s)
    s = sub.add_parser("demo", help="write synthetic photos and a spec.json to try the other commands on")
    s.add_argument("-o", "--out-dir", type=Path, default=Path("demo-photos"),
                   help="output folder (default: ./demo-photos)")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("-q", "--quiet", action="store_true")
    d = sub.add_parser("doctor", help="environment report to paste into bug reports")
    d.add_argument("--json", action="store_true")
    return p


COMMANDS = {"make": _cmd_make, "plan": _cmd_plan, "demo": _cmd_demo}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    args = _parser().parse_args(argv)
    if args.command == "doctor":
        from .doctor import run
        return run(as_json=args.json)
    out_dir = getattr(args, "out_dir", None)
    try:
        if out_dir is not None and any(reserved_on_windows(part) for part in out_dir.parts):
            raise CliError(f"{out_dir} uses a name Windows reserves for devices; choose another -o")
        return COMMANDS[args.command](args)
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except MemoryError:
        print("error: not enough memory for these photos; try fewer or smaller ones", file=sys.stderr)
        return 1
    except OverflowError:
        print("error: a number in the input is too large to use", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {e.strerror or e}: {e.filename or ''}".rstrip(": "), file=sys.stderr)
        return 1
