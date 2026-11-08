# Changelog

Versions follow [Semantic Versioning](https://semver.org/).

## 0.1.0 — unreleased

First public release: `make` (slides as JPEGs, a preview sheet and the layout as JSON), `plan` (the layout only),
`demo` (synthetic photos to try it on) and `doctor`. Five layouts (A collage, B cover plus singles, C chapters,
D tile grid, P panorama strip) for 1080×1350 posts and 1080×1920 Stories. Face boxes from any detector can be given
in a spec file; none is bundled. Inputs are checked before anything is written; existing files are never replaced
without `--overwrite`. Spec paths stay inside the spec's folder unless `--allow-outside` is given. Slides carry
no metadata from the source photos.
