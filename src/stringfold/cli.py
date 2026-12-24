"""Typer CLI entrypoint for stringfold."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from stringfold import __version__
from stringfold.config import BuildConfig, apply_page_size, load_preset
from stringfold.export.svg_guide import loop_label

app = typer.Typer(
    name="stringfold",
    help="Generate laser- and Cricut-ready pull-up papercraft nets from 3D meshes.",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"stringfold {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool | None,
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True),
    ] = None,
) -> None:
    """stringfold CLI."""


@app.command()
def inspect(
    mesh_path: Annotated[
        Path, typer.Argument(exists=True, readable=True, help="Input OBJ/STL/PLY")
    ],
    height_mm: Annotated[float, typer.Option("--height-mm", help="Target 3D height in mm")] = 100.0,
    target_faces: Annotated[
        int, typer.Option("--target-faces", help="Approximate target face count")
    ] = 40,
    convex_hull: Annotated[
        bool, typer.Option("--convex-hull/--no-convex-hull", help="Apply convex hull")
    ] = True,
    edge_margin: Annotated[
        float, typer.Option("--edge-margin", help="Hole edge margin for feasibility check (mm)")
    ] = 3.0,
    min_face_inradius: Annotated[
        float,
        typer.Option(
            "--min-face-inradius",
            help="Prune/merge sliver faces smaller than this inradius (mm); 0 disables",
        ),
    ] = 0.0,
) -> None:
    """Inspect a 3D mesh and report convexity, face count, and fabrication readiness."""
    from stringfold.preprocess import inspect_mesh

    if min_face_inradius < 0.0:
        raise typer.BadParameter("min-face-inradius must be >= 0")

    diag = inspect_mesh(
        mesh_path,
        height_mm=height_mm,
        target_faces=target_faces,
        convex_hull=convex_hull,
        edge_margin_mm=edge_margin,
        min_face_inradius_mm=min_face_inradius,
    )
    typer.echo(f"Mesh: {diag.source_path}")
    typer.echo(f"  Raw geometry      : {diag.raw_vertices} vertices, {diag.raw_faces} triangles")
    typer.echo(f"  Components        : {diag.components}")
    typer.echo(f"  Watertight        : {diag.is_watertight}")
    typer.echo(f"  Winding consistent: {diag.is_winding_consistent}")
    typer.echo(f"  Convex            : {diag.is_convex}")
    typer.echo(
        f"  Processed mesh    : {diag.vertices_count} vertices, {diag.polygon_faces} polygon faces"
    )
    typer.echo(f"  Scaled height     : {diag.height_mm:.1f} mm")
    typer.echo(f"  Surface area      : {diag.surface_area_mm2:.1f} mm^2")
    typer.echo(f"  Max angle sum     : {diag.max_vertex_angle_sum_rad:.3f} rad (limit 6.283)")
    typer.echo(f"  Min face inradius : {diag.min_face_inradius_mm:.2f} mm")
    if diag.warnings:
        typer.echo("  Warnings:")
        for w in diag.warnings:
            typer.echo(f"    - {w}")


@app.command()
def build(
    mesh_path: Annotated[
        Path, typer.Argument(exists=True, readable=True, help="Input OBJ/STL/PLY")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output directory")] = Path("out"),
    preset: Annotated[
        str | None,
        typer.Option("--preset", help="Preset name (lightburn_laser, cricut_300gsm) or TOML path"),
    ] = None,
    height_mm: Annotated[
        float | None, typer.Option("--height-mm", help="Target height (mm)")
    ] = None,
    target_faces: Annotated[
        int | None, typer.Option("--target-faces", help="Approximate target face count")
    ] = None,
    convex_hull: Annotated[
        bool | None, typer.Option("--convex-hull/--no-convex-hull", help="Apply convex hull")
    ] = None,
    min_face_inradius: Annotated[
        float | None,
        typer.Option(
            "--min-face-inradius",
            help="Prune/merge sliver faces smaller than this inradius (mm); 0 disables",
        ),
    ] = None,
    mode: Annotated[
        str | None, typer.Option("--mode", help="Routing mode: baseline or pullupstructs")
    ] = None,
    strings: Annotated[
        str | None,
        typer.Option(
            "--strings",
            help="Parallel string loops: 'auto' (default) or positive integer (1, 2, 3, ...)",
        ),
    ] = None,
    hole_d: Annotated[float | None, typer.Option("--hole-d", help="Hole diameter (mm)")] = None,
    edge_margin: Annotated[
        float | None, typer.Option("--edge-margin", help="Min distance from edges (mm)")
    ] = None,
    score: Annotated[
        str | None,
        typer.Option("--score", help="Fold crease mode: engrave (default), layer, or perforate"),
    ] = None,
    dashed_engrave: Annotated[
        bool | None,
        typer.Option(
            "--dashed-engrave/--solid-engrave",
            help="Emit physical dashes on ENGRAVE folds (recommended for high-power lasers)",
        ),
    ] = None,
    cut_len: Annotated[
        float | None, typer.Option("--cut-len", help="Fold dash length (mm)")
    ] = None,
    gap_len: Annotated[
        float | None, typer.Option("--gap-len", help="Uncut bridge between fold dashes (mm)")
    ] = None,
    fold_inset: Annotated[
        float | None,
        typer.Option("--fold-inset", help="Solid margin kept uncut at fold endpoints (mm)"),
    ] = None,
    cut_format: Annotated[
        str | None,
        typer.Option("--cut-format", help="Cut file format: dxf (default), svg, or both"),
    ] = None,
    align_marks: Annotated[
        bool | None,
        typer.Option("--align-marks/--no-align-marks", help="Embed T1/T2 alignment crosshairs"),
    ] = None,
    washer_shape: Annotated[
        str | None, typer.Option("--washer-shape", help="Washer shape: circle, flower, or star")
    ] = None,
    flaps: Annotated[
        bool | None, typer.Option("--flaps/--no-flaps", help="Add reinforcement flaps")
    ] = None,
    washers: Annotated[
        bool | None, typer.Option("--washers/--no-washers", help="Generate standalone washers")
    ] = None,
    paint_guide: Annotated[
        bool | None,
        typer.Option(
            "--paint-guide/--no-paint-guide",
            help="Export 1:1 mirrored exterior paint/trace guide SVG for plain A4 paper",
        ),
    ] = None,
    preview_html: Annotated[
        bool | None,
        typer.Option(
            "--preview/--no-preview",
            help="Also run pull-up physics simulation and export interactive 3D HTML preview",
        ),
    ] = None,
    page: Annotated[
        str | None, typer.Option("--page", help="Page size: a4, letter, a3, 50x70cm, or WxH")
    ] = None,
) -> None:
    """Build cut DXF/SVG, threading & paint guides, optional 3D preview, and plan.json."""
    from stringfold.pipeline import run_build

    cfg = load_preset(preset) if preset else BuildConfig()
    if height_mm is not None:
        cfg.height_mm = height_mm
    if target_faces is not None:
        cfg.target_faces = target_faces
    if convex_hull is not None:
        cfg.convex_hull = convex_hull
    if min_face_inradius is not None:
        if min_face_inradius < 0.0:
            raise typer.BadParameter("min-face-inradius must be >= 0")
        cfg.min_face_inradius_mm = min_face_inradius
    if mode is not None:
        if mode not in ("baseline", "pullupstructs"):
            raise typer.BadParameter("mode must be 'baseline' or 'pullupstructs'")
        cfg.mode = mode  # type: ignore[assignment]
    if strings is not None:
        s_val = strings.strip().lower()
        if s_val == "auto":
            cfg.num_strings = 0
        else:
            try:
                parsed = int(s_val)
            except ValueError as exc:
                raise typer.BadParameter("strings must be 'auto' or a positive integer") from exc
            if parsed < 1:
                raise typer.BadParameter("strings must be >= 1 or 'auto'")
            cfg.num_strings = parsed
    if hole_d is not None:
        cfg.hole_d_mm = hole_d
    if edge_margin is not None:
        cfg.edge_margin_mm = edge_margin
    if score is not None:
        if score not in ("engrave", "layer", "perforate"):
            raise typer.BadParameter("score must be 'engrave', 'layer', or 'perforate'")
        cfg.score_mode = score  # type: ignore[assignment]
    if dashed_engrave is not None:
        cfg.engrave_dashed = dashed_engrave
    if cut_len is not None:
        cfg.cut_len_mm = cut_len
    if gap_len is not None:
        cfg.gap_len_mm = gap_len
    if fold_inset is not None:
        cfg.fold_inset_mm = fold_inset
    if cut_format is not None:
        if cut_format not in ("dxf", "svg", "both"):
            raise typer.BadParameter("cut-format must be 'dxf', 'svg', or 'both'")
        cfg.cut_format = cut_format  # type: ignore[assignment]
    if align_marks is not None:
        cfg.align_marks = align_marks
    if washer_shape is not None:
        if washer_shape not in ("circle", "flower", "star"):
            raise typer.BadParameter("washer-shape must be 'circle', 'flower', or 'star'")
        cfg.washer_shape = washer_shape  # type: ignore[assignment]
    if flaps is not None:
        cfg.enable_flaps = flaps
    if washers is not None:
        cfg.enable_washers = washers
    if paint_guide is not None:
        cfg.paint_guide = paint_guide
    if preview_html is not None:
        cfg.preview_html = preview_html
    if page is not None:
        apply_page_size(cfg, page)

    outputs = run_build(mesh_path=mesh_path, out_dir=out, cfg=cfg)
    typer.echo(f"Built '{outputs.plan.model_name}' ({len(outputs.plan.mesh.faces)} faces):")
    if outputs.cut_dxf_path is not None:
        typer.echo(f"  Cut DXF       : {outputs.cut_dxf_path}")
    if outputs.cut_svg_path is not None:
        typer.echo(f"  Cut SVG       : {outputs.cut_svg_path}")
    typer.echo(f"  Threading SVG : {outputs.threading_svg_path}")
    if outputs.paint_guide_svg_path is not None:
        typer.echo(f"  Paint Guide   : {outputs.paint_guide_svg_path}")
    if outputs.preview_html_path is not None:
        typer.echo(f"  3D Preview    : {outputs.preview_html_path}")
    typer.echo(f"  Plan JSON     : {outputs.plan_json_path}")
    if not outputs.plan.mesh.is_convex and outputs.plan.pieces:
        p0 = outputs.plan.pieces[0]
        n_val = sum(
            1 for e in p0.edges if e.edge_type == "fold" and e.fold_direction == "valley"
        )
        n_mnt = sum(
            1 for e in p0.edges if e.edge_type == "fold" and e.fold_direction == "mountain"
        )
        typer.echo(
            f"  Convex regions: {p0.region_count} on 1 connected sheet "
            f"({n_val} valley / {n_mnt} mountain folds)"
        )
    typer.echo(
        f"  Holes / Flaps / Washers: {len(outputs.plan.routing.holes)} / "
        f"{len(outputs.plan.fabrication.flaps)} / {len(outputs.plan.fabrication.washers)}"
    )
    if outputs.plan.routing.string_count > 1:
        parts = ", ".join(
            f"{loop_label(idx)}:{ln:.0f} mm"
            for idx, ln in enumerate(outputs.plan.routing.per_string_lengths_mm)
        )
        typer.echo(
            f"  Est. string   : {outputs.plan.routing.estimated_string_length_mm:.0f} mm "
            f"({outputs.plan.routing.string_count} parallel loops: {parts})"
        )
    else:
        typer.echo(f"  Est. string   : {outputs.plan.routing.estimated_string_length_mm:.0f} mm")
    if outputs.plan.layout.warnings or outputs.plan.mesh.warnings:
        typer.echo("  Warnings:")
        for w in [*outputs.plan.mesh.warnings, *outputs.plan.layout.warnings]:
            typer.echo(f"    - {w}")


@app.command()
def preview(
    plan_json: Annotated[Path, typer.Argument(exists=True, readable=True, help="Plan JSON file")],
    out: Annotated[
        Path | None,
        typer.Option("--out", "-o", help="Output HTML path (default: <model>_preview.html)"),
    ] = None,
    pre_crease: Annotated[
        float,
        typer.Option(
            "--pre-crease",
            help="Initial hand pre-crease fraction of target fold angles (0.0 to 0.5)",
        ),
    ] = 0.15,
    friction: Annotated[
        float,
        typer.Option(
            "--friction",
            help="Capstan friction coefficient mu along string turns (0.0 = frictionless)",
        ),
    ] = 0.06,
    report_json: Annotated[
        Path | None,
        typer.Option("--report-json", help="Optional path to write full simulation JSON report"),
    ] = None,
) -> None:
    """Simulate pull-up physics and write an interactive 3D HTML preview & verification report."""
    import json

    from stringfold.export.html_preview import export_preview_html

    if out is None:
        stem = plan_json.stem.removesuffix("_plan")
        out = plan_json.parent / f"{stem}_preview.html"

    html_path, sim = export_preview_html(
        plan_json,
        out,
        pre_crease_frac=pre_crease,
        friction_mu=friction,
    )
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(sim.to_dict(), indent=2), encoding="utf-8")

    verdict = "PASS" if sim.passed_verification else "PARTIAL / INSPECT"
    typer.echo(f"Simulated '{sim.model_name}' [{verdict}]:")
    typer.echo(f"  3D Preview HTML : {html_path}")
    if report_json is not None:
        typer.echo(f"  Report JSON     : {report_json}")
    typer.echo(
        f"  Hinges closed   : {sim.closed_hinges} / {sim.total_hinges} "
        f"(inverted: {sim.inverted_hinges})"
    )
    typer.echo(
        f"  Seam closure    : mean {sim.final_mean_seam_gap_mm:.2f} mm, "
        f"max {sim.final_max_seam_gap_mm:.2f} mm "
        f"(FK isometry err: {sim.fk_target_closure_err_mm:.4f} mm)"
    )
    typer.echo(f"  Self-intersections: {sim.self_intersecting_pairs_final}")
    for s in sim.string_reports:
        typer.echo(
            f"  String {s.label} ({s.hole_count:2d}h)  : "
            f"flat {s.flat_length_mm:.0f} mm -> sim {s.simulated_length_mm:.0f} mm "
            f"(pull-in {s.pull_in_mm:.0f} mm)"
        )
    for note in sim.summary_notes:
        typer.echo(f"  Note: {note}")


@app.command("init-examples")
def init_examples(
    out_dir: Annotated[Path, typer.Option("--out", "-o", help="Directory for example OBJs")] = Path(
        "examples"
    ),
) -> None:
    """Generate built-in starter 3D meshes (cube, icosahedron, truncated octahedron)."""
    from stringfold.primitives import write_example_meshes

    paths = write_example_meshes(out_dir)
    for name, path in paths.items():
        typer.echo(f"  {name}: {path}")
