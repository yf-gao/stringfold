---
title: CLI Reference
description: Complete command-line reference for stringfold inspect, build, preview, and init-examples.
---

All commands are invoked via `uv run stringfold <command>` (or `stringfold <command>` when installed in your active environment).

## `stringfold inspect`

Inspect a 3D mesh (`OBJ`, `STL`, or `PLY`) and report topology, convexity, face count, vertex angle sums, and fabrication warnings.

```bash
uv run stringfold inspect <mesh_path> [OPTIONS]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--height-mm FLOAT` | `100.0` | Target 3D sculpture height in millimeters |
| `--target-faces INT` | `40` | Approximate target polygonal face count after decimation |
| `--convex-hull / --no-convex-hull` | `--convex-hull` | Compute convex hull or preserve concave geometry |
| `--edge-margin FLOAT` | `3.0` | Hole-to-edge margin (mm) used for feasibility checks |
| `--min-face-inradius FLOAT` | `0.0` | Prune/merge sliver faces smaller than this inradius (mm); `0` disables |

---

## `stringfold build`

Run the full preprocessing, unfolding, routing, fabrication, layout, and export pipeline.

```bash
uv run stringfold build <mesh_path> [OPTIONS]
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-o, --out PATH` | `out` | Output directory |
| `--preset TEXT` | `lightburn_laser` | Built-in preset (`lightburn_laser`, `cricut_300gsm`) or path to a custom `.toml` |
| `--height-mm FLOAT` | Preset (`100.0`) | Target 3D height in mm |
| `--target-faces INT` | Preset (`40`) | Approximate face count target |
| `--convex-hull / --no-convex-hull` | `--convex-hull` | Apply convex hull or run non-convex decomposition |
| `--min-face-inradius FLOAT` | `0.0` | Prune/merge sliver faces smaller than this inradius (mm); `0` disables |
| `--mode TEXT` | `pullupstructs` | Routing mode: `pullupstructs` (Mode B) or `baseline` (Mode A) |
| `--strings TEXT` | `auto` | Parallel pull loops: `auto` or positive integer (`1`, `2`, `3`, ...) |
| `--cut-format TEXT` | `dxf` | Cut file format: `dxf`, `svg`, or `both` |
| `--score TEXT` | `engrave` | Fold crease mode: `engrave`, `layer`, or `perforate` |
| `--dashed-engrave / --solid-engrave` | `--dashed-engrave` | Emit physical dashed segments on `ENGRAVE` folds |
| `--cut-len FLOAT` | `1.0` | Fold score dash length (mm) |
| `--gap-len FLOAT` | `2.5` | Uncut bridge between fold dashes (mm) |
| `--fold-inset FLOAT` | `2.0` | Solid margin kept uncut at fold endpoints (mm) |
| `--hole-d FLOAT` | `1.2` | Threading hole diameter (mm) |
| `--edge-margin FLOAT` | `3.0` | Minimum hole distance from face edges (mm) |
| `--washer-shape TEXT` | `flower` | Standalone washer silhouette: `circle`, `flower`, or `star` |
| `--flaps / --no-flaps` | `--flaps` | Add chamfered fold-over reinforcement flaps |
| `--washers / --no-washers` | `--washers` | Generate standalone washers for internal/crowded holes |
| `--align-marks / --no-align-marks` | `--align-marks` | Include `T1`/`T2` alignment crosshairs |
| `--paint-guide / --no-paint-guide` | `--paint-guide` | Export 1:1 mirrored exterior paint/trace guide SVG |
| `--preview / --no-preview` | `--no-preview` | Run physics simulation and export interactive 3D HTML preview |
| `--page TEXT` | `a4` | Sheet size: `a4`, `letter`, `a3`, `50x70cm`, or `WxH` |

> **Tip — Removing thin sliver faces:** If `inspect` or `build` warns that the smallest face inradius is below `--edge-margin` (for example, narrow bevels left after convex-hull decimation), pass `--min-face-inradius 3.0` to prune/merge slivers cleanly while keeping faces strictly planar:
>
> ```bash
> uv run stringfold build model.obj --height-mm 100 --min-face-inradius 3.0 --preview --out out/
> ```

---

## `stringfold preview`

Simulate pull-up physics from an existing `*_plan.json` and export an interactive 3D HTML visualizer and optional JSON verification report.

```bash
uv run stringfold preview out/icosahedron_plan.json --pre-crease 0.15 --friction 0.06
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `-o, --out PATH` | `<model>_preview.html` | Output HTML path |
| `--pre-crease FLOAT` | `0.15` | Initial hand pre-crease fraction of target fold angles (`0.0`–`0.5`) |
| `--friction FLOAT` | `0.06` | Capstan friction coefficient $\mu$ along string turns |
| `--report-json PATH` | `None` | Optional path to write full simulation diagnostics JSON |

---

## `stringfold init-examples`

Generate the built-in example meshes into `examples/` (or a custom directory via `--out`).

```bash
uv run stringfold init-examples --out examples
```
