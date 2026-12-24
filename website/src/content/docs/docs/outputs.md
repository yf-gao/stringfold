---
title: Output Files
description: Detailed breakdown of every artifact produced by stringfold build.
---

Running `stringfold build` produces a self-contained fabrication bundle for your model:

## 1. `<name>_cut.dxf` (or `<name>_cut.svg`)

Millimeter-accurate (`$INSUNITS = 4`, DXF R2010) cutting file ready to import directly into **LightBurn**, RDWorks, or Cricut Design Space:

- **`CUT` layer (Red, ACI 1)**: Outer net perimeter, chamfered fold-over reinforcement flaps, threading holes, and standalone decorative washers packed cleanly into unused page space.
- **`ENGRAVE` layer (Blue, ACI 5)**: Physical dashed fold creases inset from every corner, panel identifiers, and optional `T1`/`T2` alignment crosshairs.

## 2. `<name>_threading.svg`

Your printable assembly blueprint:

- Color-coded paths for each parallel string loop (`A`, `B`, `C`, ...).
- Numbered holes with directional stitch arrows and **front/back** (`concave` vs. `convex`) entry indicators.
- Estimated total and per-loop cut lengths in millimeters (including tie-off slack).

## 3. `<name>_paint_guide.svg`

A **1:1 horizontally mirrored exterior-side-up** guide printed on plain A4 paper:

- Because pull-strings run on the interior (concave) face, flipping your cut cardstock face-up mirrors the net.
- The paint guide pre-mirrors the layout and labels faces with 3D `↑` UP arrows, orientation tags (`★ FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `BASE`), hole keep-out halos, and a `50 mm` scale verification bar.

## 4. `<name>_preview.html`

A standalone, zero-dependency WebGL 3D pull-up simulator generated when `--preview` is passed (or via `stringfold preview`):

- Scrub smoothly from `0%` (flat sheet) to `100%` (folded 3D sculpture).
- Compare **Physics** (capstan friction + pre-crease) vs. **Ideal** kinematics.
- Inspect per-hinge closure angles, max/mean seam gaps, self-intersection counts, and per-loop pull-in bars.

## 5. `<name>_plan.json`

The complete versioned intermediate geometry (3D mesh, unfolded 2D net, vertex correspondences, routing loops, flaps, washers, and layout transforms) for downstream scripting or re-simulation.
