# Contributing

Thanks for helping! Small, focused pull requests are easiest to review.

## Set up

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Ground rules

- Bug fixes come with a test that fails before the fix and passes after it.
- Test photos are generated in the tests; never commit personal photos.
- A change that alters layouts must update `tests/data/golden.json` and say why in the pull request.
- No network access or telemetry, no bundled face-detection models, and no new required dependencies without an
  issue first.

## Where things are

`layout.py` chooses cells and crops (no pixels); `render.py` draws slides; `cli.py` checks inputs and writes files;
`demo.py` makes the synthetic demo photos; `doctor.py` the environment report; `sizes.py` canvas sizes and safe zones.
