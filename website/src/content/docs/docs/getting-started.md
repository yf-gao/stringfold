---
title: Getting Started
description: Install stringfold with uv and build your first flat pull-up paper pattern.
---

**stringfold** turns 3D meshes (`OBJ`, `STL`, `PLY`) into flat paper patterns for laser & craft cutters, complete with a step-by-step threading guide and an interactive 3D folding preview.

## Requirements

- **Python 3.11+**
- [`uv`](https://docs.astral.sh/uv/)

## 1. Clone and install

```bash
git clone https://github.com/yf-gao/stringfold.git
cd stringfold
uv sync --extra dev
```

## 2. Generate starter meshes

`stringfold` includes built-in example meshes (`cube`, `icosahedron`, and `truncated_octahedron`):

```bash
uv run stringfold init-examples
```

## 3. Inspect a mesh

Check face count, convexity, and sizing before generating cut files:

```bash
uv run stringfold inspect examples/icosahedron.obj --height-mm 100
```

If `inspect` warns that the smallest face inradius is smaller than the hole edge margin (e.g. thin sliver bevels on organic or decimated meshes), add `--min-face-inradius 3.0` to prune them automatically:

```bash
uv run stringfold build model.obj --height-mm 100 --min-face-inradius 3.0 --preview --out out/
```

## 4. Build cut files, threading guide & 3D preview

```bash
uv run stringfold build examples/icosahedron.obj --height-mm 100 --preview --out out/
```

This writes five files into `out/`:

- `icosahedron_cut.dxf` — Millimeter cut file (`CUT` + dashed `ENGRAVE` layers)
- `icosahedron_threading.svg` — Color-coded hole numbering, stitch arrows, and string lengths
- `icosahedron_paint_guide.svg` — 1:1 mirrored exterior-side-up guide for tracing or hand-painting
- `icosahedron_preview.html` — Standalone interactive 3D folding preview
- `icosahedron_plan.json` — Full intermediate geometry for downstream tools

## Next Steps

- Browse all options in the [CLI Reference](/stringfold/docs/cli/).
- Tune sheet size, hole diameter, and score style in [Laser & Craft Presets](/stringfold/docs/presets/).
- See what each generated file contains in [Output Files](/stringfold/docs/outputs/).

---

*Inspired by [PullupStructs](https://arxiv.org/abs/2212.09846) (Niu, Yang, Nisser, Mueller — MIT, TEI '23).*
