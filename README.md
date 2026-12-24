# stringfold

Generate laser- and Cricut-ready **pull-up papercraft** nets from low-poly 3D meshes.
Cut a flat sheet of cardstock, thread a single string following the generated guide, and pull—the flat net folds itself into a 3D sculpture.

Inspired by **PullupStructs** (*Niu, Yang, Nisser, Mueller — MIT, TEI '23*).

**[Live 3D Showcase & Documentation →](https://yf-gao.github.io/stringfold/)**

---

## Features

- **Mesh preprocessing (`preprocess`)**: Loads OBJ / STL / PLY (skipping external materials/textures), cleans topology, isolates the largest component, applies convexity-preserving decimation, merges coplanar triangles into clean polygonal faces, optionally prunes thin sliver faces (`--min-face-inradius`), and checks fabrication feasibility (`stringfold inspect`).
- **Non-convex decomposition & overlap-free unfolding (`decompose` + `unfold`)**: Tries steepest-edge cut trees, greatest-increase cut trees, and largest-face BFS with `shapely` overlap detection; for non-convex models (`--no-convex-hull`), segments concave regions onto a single connected sheet tracking both valley and mountain creases while preserving exact 2D↔3D vertex correspondence and target dihedral angles.
- **Pull-string routing (`route`)**: Mode B (`pullupstructs`, default) topology-aware routing using 3D vertex equivalence, 100% cut-edge coverage, kinematic hinge rigidity, on-paper visibility-graph transits, and automatic **multi-loop parallel routing** (`--strings auto|1|2|3...`) to cut capstan friction dramatically; legacy Mode A (`baseline`) remains available.
- **Cardstock-grade fabrication (`fabricate`)**:
  - Configurable score lines (`perforate` dashed cut-through or dedicated `layer` for low-power laser / Cricut scoring).
  - Chamfered fold-over **reinforcement flaps** on free cut edges (with exact mirrored holes and overlap fallback).
  - Standalone decorative **washers** (`circle`, `flower`, `star`) for internal or crowded holes so thin braided PE line doesn't tear 300 g/m² paper.
- **Ready-to-cut outputs**:
  - `<name>_cut.dxf` — millimeter DXF (R2010, `$INSUNITS = 4`) with two clean layers for LightBurn/laser cutters: **`CUT`** (red, ACI 1: outer boundaries, flaps, holes, washers) and **`ENGRAVE`** (blue, ACI 5: fold creases, part labels, optional `T1`/`T2` alignment crosshairs). Pass `--cut-format svg` (or `--preset cricut_300gsm`) to export SVG instead.
  - `<name>_threading.svg` — numbered holes, directional arrows, front/back indicators, and estimated string length.
  - `<name>_paint_guide.svg` — 1:1 horizontally mirrored **exterior-side-up** guide for plain A4 paper (with 3D `↑` UP arrows, `★ FRONT`/`BACK`/`LEFT`/`RIGHT`/`TOP`/`BASE` labels, hole keep-out halos, and a 50 mm scale check bar) so you can laser-cut 300 g cardstock first and trace or hand-paint with zero misalignment.
  - `<name>_preview.html` — standalone zero-dependency WebGL 3D pull-up physics simulator and hinge-closure verifier (pass `--preview` to `stringfold build` or run `stringfold preview <plan.json>`).
  - `<name>_plan.json` — full versioned intermediate geometry for downstream tools.

---

## Quickstart

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync --extra dev

# Generate built-in starter meshes (cube, icosahedron, truncated octahedron)
uv run stringfold init-examples

# Inspect the icosahedron model
uv run stringfold inspect examples/icosahedron.obj --height-mm 100

# Build laser-ready A4 DXF + threading guide + interactive 3D preview + plan.json
uv run stringfold build examples/icosahedron.obj --height-mm 100 --preview --out out/
```

---

## Laser Cutter & Material Notes (Default Preset)

The default preset (`presets/lightburn_laser.toml`) is tuned for:
- **Cardstock**: Folia Fotokarton 300 g/m² A4 pastel dyed-through cardstock (`297 × 210 mm`, `10 mm` margin).
- **String**: Berkley Sick Braid X8 (`0.19 mm` 8-strand PE braid) — slick low-friction line that pulls smoothly, paired with `1.2 mm` holes + reinforcement flaps/washers to prevent slicing through paper edges.
- **LightBurn / Generic Laser DXF Layers (`*_cut.dxf`)**:
  - `CUT` (Red, ACI 1): full-power cut — outer net boundary, flaps, threading holes, washers (and dashed fold perforations if `--score perforate`).
  - `ENGRAVE` (Blue, ACI 5): low-power score/engrave — physical dashed fold segments (`1.0 mm` dash / `2.5 mm` uncut bridge, inset `2.0 mm` away from every vertex/boundary so even high-power CO₂ lasers won't sever small panels or flap hinges), plus part labels (`P1`) and optional `T1`/`T2` alignment crosshairs (`--no-align-marks` to omit; `--solid-engrave` for continuous lines).
- **Pastel charring tip**: Use strong air-assist and high-speed / minimum-power cuts (or low-tack transfer tape on light pastel sheets) to keep cut edges spotless for photography.
- **Cricut users**: Pass `--preset cricut_300gsm` for `1.8 mm` holes and a separate score layer.

---

## Known Defaults & Open Assumptions

1. **Laser default, Cricut supported**: Default hole diameter is `1.2 mm` (laser). Use `--preset cricut_300gsm` or `--hole-d 1.8` for drag-blade cutters on 300 g cardstock.
2. **String side**: Defaults to the concave (interior) side so pulling creates closing torque and hides the thread inside the finished sculpture.
3. **Paper thickness compensation**: Stored as `paper_thickness_mm` in config/plan (`0.38 mm` default) and reserved for future crease-offset compensation.
4. **Routing mode & simulation preview**: Mode B (`pullupstructs`, default) uses 3D vertex equivalence, kinematic hinge rigidity, and on-paper visibility-graph transits; legacy Mode A (`--mode baseline`) remains available. Standalone WebGL folding simulation and verification are built in via `--preview` or `stringfold preview <plan.json>`.

---

## Development

```bash
uv run ruff check src tests scripts
uv run pytest
```

## License

- Code: [MIT License](LICENSE)
- Bundled example meshes (`examples/`): CC0 1.0 Universal (see [examples/ATTRIBUTION.md](examples/ATTRIBUTION.md))
