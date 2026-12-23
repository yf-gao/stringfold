# Contributing to `stringfold`

Thanks for your interest in contributing!

## Setup

```bash
uv sync --extra dev
uv run pytest
uv run ruff check src tests
```

## Guidelines

- Keep geometry functions pure and unit-tested (verify edge lengths, angles, area conservation, hole margins, and SVG bounds).
- Add machine or paper presets under `presets/*.toml`.
- Any bundled sample meshes in `examples/` must be CC0 or procedurally generated and documented in `examples/ATTRIBUTION.md`.
