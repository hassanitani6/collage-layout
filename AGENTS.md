# Notes for coding agents

- Install: `uv sync`. Test: `uv run pytest` (about 10 seconds). Lint: `uv run ruff check .`.
- Package code is in `src/collage_layout/`. All file writing goes through `cli.check_outputs` and `cli._atomic`.
- Every change needs a test; test photos are synthetic and generated in the tests.
- Layout changes must update `tests/data/golden.json`; explain the change.
- Do not add network calls, telemetry or bundled models, and do not commit photos.
