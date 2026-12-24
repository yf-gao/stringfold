---
title: How Stringfold Works
description: Overview of the unfolding, PullupStructs routing, non-convex decomposition, and physics verification pipeline.
---

`stringfold` runs a deterministic six-stage computational fabrication pipeline:

## 1. Mesh Preprocessing (`preprocess`)

- Loads `OBJ`, `STL`, or `PLY` meshes via `trimesh`.
- Cleans topology, isolates the largest connected component, and scales the mesh to `--height-mm`.
- Applies convexity-preserving simplification and merges coplanar triangles into clean polygonal faces.
- Optionally prunes razor-thin sliver faces below `--min-face-inradius` (e.g., `--min-face-inradius 3.0`) via half-space / vertex pruning on convex hulls or topology-preserving edge collapse & diagonal flips on non-convex meshes, keeping every panel strictly planar and large enough for clean hole margins.

## 2. Non-Convex Decomposition & Overlap-Free Unfolding (`decompose` + `unfold`)

- For **convex** shapes, tries steepest-edge cut trees, greatest-increase cut trees, and largest-face BFS with `shapely` polygon overlap detection.
- For **non-convex** models (`--no-convex-hull`), segments the mesh into convex sub-regions connected on a **single flat sheet** while tracking both **valley** and **mountain** dihedral fold angles.

## 3. Topology-Aware Pull-String Routing (`route`)

Inspired by **PullupStructs** (*MIT, TEI '23*), Mode B (`pullupstructs`, default):

- Groups split 2D net vertices back to their shared 3D vertices to ensure 100% cut-edge closure and kinematic hinge rigidity.
- Routes on-paper transits via a visibility graph so string never snags across empty cutouts.
- Automatically splits long paths into **parallel string loops** (`--strings auto`) to dramatically reduce exponential capstan friction.

## 4. Cardstock-Grade Fabrication (`fabricate`)

- Adds chamfered **fold-over reinforcement flaps** along free cut edges with exact mirrored hole positions (automatically falling back if a flap would overlap a neighbor).
- Generates standalone **washers** (`flower`, `circle`, or `star`) for internal or crowded holes so thin `0.19 mm` braided PE line doesn't slice through 300 g/m² cardstock.

## 5. Pull-Up Physics Simulation (`simulate`)

- Solves forward kinematics along the spanning fold tree with configurable hand pre-crease (`--pre-crease`) and capstan friction (`--friction`).
- Reports closed/partial/stalled/inverted hinges, final seam closure gaps, FK isometry error, and triangle self-intersections before you send a single sheet to the laser cutter.

## 6. Sheet Layout & Export (`layout` + `export`)

- Packs net pieces and standalone washers onto your target sheet (`a4`, `letter`, `a3`, `50x70cm`, or custom `WxH`), automatically scaling down with a warning if a single piece exceeds the printable area.
- Exports millimeter-accurate `CUT` / dashed `ENGRAVE` DXF or SVG cut files, color-coded threading diagrams, 1:1 mirrored exterior paint guides, standalone WebGL 3D previews, and versioned `*_plan.json` geometry.
