---
title: Laser & Cricut Presets
description: Built-in hardware presets, material tips, and custom TOML configuration.
---

`stringfold` ships with two tuned hardware presets in `presets/`. You can select them by name (`--preset lightburn_laser` or `--preset cricut_300gsm`) or pass a path to your own `.toml` file.

## Default: `lightburn_laser`

Tuned for **Folia Fotokarton 300 g/m²** dyed-through A4 cardstock (`297 × 210 mm`, `10 mm` margin) and **Berkley Sick Braid X8 (`0.19 mm` 8-strand PE braid)**:

- **DXF Layers (`*_cut.dxf`)**:
  - `CUT` (**Red, ACI 1**): Full-power cut — outer net boundary, reinforcement flaps, `1.2 mm` threading holes, and flower washers.
  - `ENGRAVE` (**Blue, ACI 5**): Low-power dashed score lines (`1.0 mm` dash / `2.5 mm` uncut paper bridge, inset `2.0 mm` from every corner so high-power CO₂ lasers never sever small panels or flap hinges), plus part labels (`P1`) and `T1`/`T2` alignment marks.
- **Pastel charring tip**: Use strong air-assist and high-speed / minimum-power cuts (or low-tack transfer tape on light pastel sheets) to keep cut edges spotless.

```toml
[machine]
name = "lightburn_laser"
cut_format = "dxf"

[material]
paper_name = "Folia Fotokarton 300 g/m²"
paper_thickness_mm = 0.38
score_mode = "engrave"
engrave_dashed = true
cut_len_mm = 1.0
gap_len_mm = 2.5
fold_inset_mm = 2.0

[fabrication]
hole_d_mm = 1.2
edge_margin_mm = 3.0
flap_extra_mm = 3.0
washer_outer_d_mm = 5.5
washer_shape = "flower"
```

## Cricut: `cricut_300gsm`

Tuned for drag-blade cutters (Cricut Maker / Explore, Silhouette) on 300 g/m² cardstock:

- Exports **SVG** (`cut_format = "svg"`) with a dedicated continuous `layer` score group (`engrave_dashed = false`).
- Increases hole diameter to **`1.8 mm`** and edge margin to **`3.5 mm`** to prevent drag blades from lifting or tearing tight hole circles.

```bash
uv run stringfold build examples/cube.obj --preset cricut_300gsm --preview
```

## Custom Presets

Copy either file from `presets/`, tweak your sheet size (`a4`, `letter`, `a3`, `50x70cm`, or custom `width_mm` / `height_mm`), hole diameter, or washer shape (`circle`, `flower`, `star`), and pass `--preset path/to/my_machine.toml`.
