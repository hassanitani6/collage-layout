# collage-layout

Lay photos out as portrait collages for social feed posts (1080×1350) and Stories (1080×1920). It picks the
arrangement that keeps the most of every photo, never enlarges a photo, keeps key content inside the safe zone that
apps cover with buttons, and keeps faces whole if you tell it where they are.

![Layout C (one collage per chapter, with titles) and layout P (one strip that swipes as a panorama)](docs/demo.png)

*Made with `collage-layout demo`: synthetic photos, not real ones. The pale ovals stand in for faces. The red ticks
on the strip mark where it is cut into separate slides.*

## Install

Needs Python 3.11 or newer. It installs about 35 MB (Pillow and NumPy).

```bash
uv tool install git+https://github.com/hassanitani6/collage-layout
# or: pipx install git+https://github.com/hassanitani6/collage-layout
```

## Try it

```bash
collage-layout demo                                     # six synthetic photos + spec.json in ./demo-photos
collage-layout make demo-photos                         # layout A: one collage -> ./collage
collage-layout make --spec demo-photos/spec.json --layout C -o chapters
collage-layout make --spec demo-photos/spec.json --layout P -o strip
collage-layout make demo-photos --size story -o story
```

`make` writes `01_A_post.jpg` (and `02_…` for more slides), `preview_A_post.jpg` (all slides side by side) and
`layout_A_post.json` (every cell and crop, if you want to draw the slides yourself). It never replaces an existing
file unless you add `--overwrite`, and refuses outright to write over one of your photos.

## Layouts

| Layout | Photos | What you get |
|---|---|---|
| A | 3–9 | One collage: a large hero photo plus the rest in a row, column or grid |
| B | 3+ | A cover collage, then each photo full-frame on its own slide (`--no-cover` for singles only) |
| C | 3–5 per chapter | One collage per chapter, with the chapter name as a title in clear space |
| D | up to 25 (post) / 30 (Story) | An even grid of square tiles, with month labels when the photos span 3+ months |
| P | 3–12 | One long strip cut into 3–7 slides that swipe as a single picture; no face sits on a cut |

The first photo is the hero, unless the spec gives one photo `"role": "hero"`. Photos are used in the order given;
a folder is read in name order.

## The spec file

For chapters, dates and faces, list the photos in a JSON file. Paths are relative to it and must stay inside its
folder, so a spec someone sends you can't pull in other files from your computer; add `--allow-outside` for a spec
you trust that names photos elsewhere.

```json
{"photos": [
  {"file": "lake.jpg", "role": "hero", "chapter": "Morning", "created": "2025-01-12T09:00:00Z",
   "faces": [[800, 450, 1066, 783]], "keep": [0]},
  {"file": "forest.jpg", "chapter": "Morning"}
]}
```

- `faces`: boxes `[x0, y0, x1, y1]` in the photo's pixels, as it is displayed (after rotation). Every crop keeps
  them whole, or leaves them out completely, never half a face. Tiny background faces (under 2% of the photo's
  short side) are ignored, except the largest face in the photo.
- `keep`: which faces (counting from 0) must stay in the picture. Without it, the largest face is kept.
- `role`: `hero`, `support` or `closer` (layout P's last column).
- `chapter`: layout C's groups. `created`: an ISO date, for layout D's month labels.

**No face detector is included.** Use any detector you like and write its boxes into the spec. Many popular
face-detection models are licensed for non-commercial use only; check the licence of whichever one you choose.
Without face boxes, crops are centred on the upper part of each photo.

## Options

`--size post|story`, `--gutter` and `--margin` (px), `--background "#ffffff"`, `--slides N` (layout P),
`--text auto|on|off` (chapter titles and month labels), `--font my-font.ttf` (text uses Pillow's built-in font
otherwise), `--quality 1-100`. `collage-layout plan …` prints the layout as JSON without drawing anything.

## Limits

- Works with JPEG, PNG, TIFF, WebP and BMP, including 16-bit greyscale, CMYK and transparent images (transparency
  shows the `--background` colour). Photos over 120 megapixels are refused, and all the photos together may have
  at most 1,000 megapixels. Only one slide's photos are held in memory at a time.
- Layout P on a Story needs a tall (portrait) hero photo: the hero fills most of the first slide at full height.
- Up to 30 photos per run. Every photo needs enough pixels to fill its cell; a photo that is too small is named in
  the error, and nothing is written.
- Photos are told apart by file name, so two photos can't share a name (even in different folders).

## Safety and privacy

Everything runs on your computer; nothing is uploaded. The slides carry no metadata from your photos (no location,
camera or date), and the JSON it writes contains file names, not folder paths.
`collage-layout doctor` prints an environment report for bug reports with your user name and home folder removed.

## Licence

MIT. Depends on [Pillow](https://python-pillow.org) (MIT-CMU) and [NumPy](https://numpy.org) (BSD-style).
