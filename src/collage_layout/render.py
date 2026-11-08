"""Draw slides from a layout: each photo cropped and downscaled (Lanczos, never enlarged) onto a plain background,
optional text on top. A layout P strip is drawn whole, then cut into equal slides; its preview marks the seams."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .layout import Slide, TextItem
from .sizes import SIZES

MAX_PIXELS = 120_000_000  # per input photo, about 120 MP; bigger files are refused before they are decoded
MAX_TOTAL_PIXELS = 1_000_000_000  # all photos together; only one slide's photos are in memory at a time
PREVIEW_HEIGHT = 900
PREVIEW_PAD = 24
PREVIEW_BG = (30, 30, 30)
SEAM_MARK = (217, 64, 64)
TEXT_FILL = (255, 255, 255)
SHADOW = (0, 0, 0, 90)
LABEL_PX, TITLE_PX, TITLE_MIN_PX = 28, 84, 40
MONTH_INSET, CHAPTER_INSET, LABEL_GAP = 14, 24, 18


class RenderError(ValueError):
    pass


def photo_size(path: Path) -> tuple[int, int]:
    """(width, height) as the photo is meant to be seen (EXIF rotation applied), without decoding the pixels."""
    with Image.open(path) as im:
        w, h = im.size
        if w * h > MAX_PIXELS:
            raise RenderError(f"{path.name} is {w}x{h} px; photos over {MAX_PIXELS // 1_000_000} MP are refused")
        orientation = im.getexif().get(0x0112, 1)
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def to_rgb(im: Image.Image, background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """8-bit RGB for any mode Pillow opens: 16/32-bit greyscale scaled down (not clipped), CMYK converted, and
    transparency composited over the background instead of dropped."""
    if im.mode in ("I;16", "I;16L", "I;16B", "I;16N", "I", "F"):
        a = np.asarray(im, dtype=np.float64)
        if im.mode == "F":
            peak = 1.0 if a.size and np.nanmax(a) <= 1.0 else 255.0
        else:
            peak = 65535.0 if im.mode.startswith("I;16") or (a.size and a.max() > 255) else 255.0
        a = np.clip(np.nan_to_num(a) * (255.0 / peak), 0, 255).round().astype(np.uint8)
        return Image.fromarray(a, "L").convert("RGB")
    if (im.mode == "P" and "transparency" in im.info) or im.mode in ("RGBA", "LA", "PA", "La", "RGBa"):
        rgba = im.convert("RGBA")
        base = Image.new("RGBA", rgba.size, (*background, 255))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return im.convert("RGB")


def load_photo(path: Path, background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    with Image.open(path) as im:
        if im.width * im.height > MAX_PIXELS:
            raise RenderError(f"{path.name} is {im.width}x{im.height} px; photos over "
                              f"{MAX_PIXELS // 1_000_000} MP are refused")
        return to_rgb(ImageOps.exif_transpose(im), background)


def parse_colour(text: str) -> tuple[int, int, int]:
    t = text.strip().lstrip("#")
    if len(t) != 6 or any(c not in "0123456789abcdefABCDEF" for c in t):
        raise RenderError(f"colour {text!r} must be a hex code like #ffffff")
    return int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)


def _font(path: Path | None, px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if path is None:
        return ImageFont.load_default(px)
    try:
        return ImageFont.truetype(str(path), px)
    except OSError as e:
        raise RenderError(f"couldn't load the font {path.name}: {e}") from None


def _shadowed(canvas: Image.Image, xy: tuple[int, int], text: str, font) -> None:
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.text((xy[0], xy[1] + 2), text, font=font, fill=SHADOW)
    canvas.paste(layer, (0, 0), layer)
    ImageDraw.Draw(canvas).text(xy, text, font=font, fill=TEXT_FILL)


def _draw_text(canvas: Image.Image, item: TextItem, number: int, font_path: Path | None) -> None:
    rx, ry, rw, rh = item.region
    if item.kind == "month":
        _shadowed(canvas, (rx + MONTH_INSET, ry + MONTH_INSET), item.text, _font(font_path, LABEL_PX))
        return
    label_font = _font(font_path, LABEL_PX)
    label = f"{number:02d}"
    room = rw - 2 * CHAPTER_INSET
    px = TITLE_PX
    title_font = _font(font_path, px)
    while px > TITLE_MIN_PX and ImageDraw.Draw(canvas).textlength(item.text, font=title_font) > room:
        px -= 4
        title_font = _font(font_path, px)
    lw = ImageDraw.Draw(canvas).textlength(label, font=label_font)
    tw = ImageDraw.Draw(canvas).textlength(item.text, font=title_font)
    block = LABEL_PX + LABEL_GAP + px
    top = ry + max(0, (rh - block) // 2)
    _shadowed(canvas, (round(rx + (rw - lw) / 2), top), label, label_font)
    _shadowed(canvas, (round(rx + (rw - min(tw, room)) / 2), top + LABEL_PX + LABEL_GAP), item.text, title_font)


def _paste(canvas: Image.Image, placement, photo: Image.Image) -> None:
    cell, crop = placement.cell, tuple(placement.crop)
    crop_w, crop_h = crop[2] - crop[0], crop[3] - crop[1]
    if cell.w > crop_w or cell.h > crop_h:
        raise RenderError(f"photo {placement.id} would be enlarged ({crop_w}x{crop_h} px into {cell.w}x{cell.h})")
    if photo.size != tuple(placement.source):
        raise RenderError(f"photo {placement.id} is {photo.width}x{photo.height} px but the layout was made for "
                          f"{placement.source[0]}x{placement.source[1]}")
    if crop[0] < 0 or crop[1] < 0 or crop[2] > photo.width or crop[3] > photo.height:
        raise RenderError(f"the crop for photo {placement.id} falls outside the photo")
    canvas.paste(photo.resize((cell.w, cell.h), Image.LANCZOS, box=crop), (cell.x, cell.y))


def render_slide(slide: Slide, photos: Mapping[str, Image.Image], background: tuple[int, int, int] = (255, 255, 255),
                 text: bool = True, font: Path | None = None, chapter_no: int = 0) -> tuple[Image.Image, int]:
    """(slide image, chapter count after this slide). A P strip comes back whole (slices x the slide width)."""
    w, h = SIZES[slide.size]
    canvas = Image.new("RGB", (w * slide.slices, h), background)
    for p in slide.placements:
        _paste(canvas, p, photos[p.id])
    for item in slide.text:
        if item.kind == "chapter":
            chapter_no += 1
        if text:
            _draw_text(canvas, item, chapter_no, font)
    return canvas, chapter_no


def cut(strip: Image.Image, slices: int) -> list[Image.Image]:
    """The strip as `slices` equal, pixel-contiguous slides."""
    w = strip.width // slices
    if w * slices != strip.width:
        raise RenderError(f"the strip is {strip.width} px wide, which doesn't cut into {slices} equal slides")
    return [strip.crop((w * k, 0, w * (k + 1), strip.height)) for k in range(slices)]


def preview(images: list[Image.Image], seams: int = 0) -> Image.Image:
    """Every slide side by side on a dark sheet; with seams > 0 the single image is a strip of that many slides
    and each seam is marked above and below it."""
    thumbs = [im.resize((round(im.width * PREVIEW_HEIGHT / im.height), PREVIEW_HEIGHT), Image.LANCZOS)
              for im in images]
    width = sum(t.width for t in thumbs) + PREVIEW_PAD * (len(thumbs) + 1)
    sheet = Image.new("RGB", (width, PREVIEW_HEIGHT + 2 * PREVIEW_PAD), PREVIEW_BG)
    x = PREVIEW_PAD
    for t in thumbs:
        sheet.paste(t, (x, PREVIEW_PAD))
        x += t.width + PREVIEW_PAD
    if seams > 1:
        d = ImageDraw.Draw(sheet)
        for k in range(1, seams):
            sx = PREVIEW_PAD + round(thumbs[0].width * k / seams)
            d.rectangle((sx - 1, 0, sx, PREVIEW_PAD - 1), fill=SEAM_MARK)
            d.rectangle((sx - 1, PREVIEW_PAD + PREVIEW_HEIGHT, sx, sheet.height - 1), fill=SEAM_MARK)
    return sheet
