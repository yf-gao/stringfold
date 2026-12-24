"""End-to-end pipeline: preprocess -> unfold -> route -> fabricate -> layout -> export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stringfold.config import BuildConfig
from stringfold.export.dxf_cut import export_cut_dxf
from stringfold.export.html_preview import export_preview_html
from stringfold.export.svg_cut import export_cut_svg
from stringfold.export.svg_guide import export_threading_svg
from stringfold.export.svg_paint_guide import export_paint_guide_svg
from stringfold.fabricate import build_fabrication
from stringfold.layout import layout_sheet
from stringfold.preprocess import preprocess_mesh
from stringfold.route import plan_routing
from stringfold.schema import SCHEMA_VERSION, BuildPlan, Edge2D, Face2D, UnfoldedPiece
from stringfold.unfold import unfold_mesh


def _scale_pieces(pieces: list[UnfoldedPiece], factor: float) -> list[UnfoldedPiece]:
    scaled: list[UnfoldedPiece] = []
    for p in pieces:
        scaled.append(
            UnfoldedPiece(
                piece_id=p.piece_id,
                root_face_id=p.root_face_id,
                heuristic=p.heuristic,
                faces=[
                    Face2D(
                        face_id=f.face_id,
                        vertices_2d=[(x * factor, y * factor) for x, y in f.vertices_2d],
                        vertex_3d_ids=list(f.vertex_3d_ids),
                        parent_face_id=f.parent_face_id,
                        hinge_edge_local=f.hinge_edge_local,
                        depth=f.depth,
                        region_id=f.region_id,
                    )
                    for f in p.faces
                ],
                edges=[
                    Edge2D(
                        edge_id=e.edge_id,
                        v3d_pair=e.v3d_pair,
                        p0=(e.p0[0] * factor, e.p0[1] * factor),
                        p1=(e.p1[0] * factor, e.p1[1] * factor),
                        face_ids=list(e.face_ids),
                        edge_type=e.edge_type,
                        fold_direction=e.fold_direction,
                        dihedral_angle_rad=e.dihedral_angle_rad,
                    )
                    for e in p.edges
                ],
                total_area_mm2=p.total_area_mm2 * (factor**2),
                region_count=p.region_count,
            )
        )
    return scaled


@dataclass
class BuildOutputs:
    """Paths and plan produced by `run_build`."""

    plan: BuildPlan
    cut_dxf_path: Path | None
    cut_svg_path: Path | None
    threading_svg_path: Path
    paint_guide_svg_path: Path | None
    plan_json_path: Path
    preview_html_path: Path | None = None


def run_build(
    mesh_path: Path,
    out_dir: Path,
    cfg: BuildConfig,
) -> BuildOutputs:
    """Run the full stringfold pipeline and write cut SVG, threading SVG, and plan.json."""
    poly_mesh, _ = preprocess_mesh(
        mesh_path,
        height_mm=cfg.height_mm,
        target_faces=cfg.target_faces,
        convex_hull=cfg.convex_hull,
        edge_margin_mm=cfg.edge_margin_mm,
        min_face_inradius_mm=cfg.min_face_inradius_mm,
    )

    pieces = unfold_mesh(poly_mesh)
    # Converge layout scaling (up to 4 passes) so that after any downscaling to fit the page,
    # routing and fabrication are computed at exact final physical size (preserving >= edge_margin).
    cumulative_scale = 1.0
    working_pieces = pieces
    for _ in range(4):
        routing = plan_routing(working_pieces, cfg, mesh=poly_mesh)
        fabrication = build_fabrication(working_pieces, routing, cfg)
        placed_pieces, placed_routing, placed_fab, layout_res = layout_sheet(
            pieces=working_pieces,
            routing=routing,
            fabrication=fabrication,
            cfg=cfg,
            mesh_height_mm=poly_mesh.height_mm * cumulative_scale,
        )
        if layout_res.layout_scale >= 0.9999:
            break
        cumulative_scale *= layout_res.layout_scale
        working_pieces = _scale_pieces(pieces, cumulative_scale)

    if cumulative_scale < 0.999:
        final_h = poly_mesh.height_mm * cumulative_scale
        avail_w = cfg.page_width_mm - 2.0 * cfg.page_margin_mm
        avail_h = cfg.page_height_mm - 2.0 * cfg.page_margin_mm
        layout_res.layout_scale = cumulative_scale
        layout_res.final_height_mm = final_h
        layout_res.warnings = [
            f"Net exceeds {cfg.page} printable area ({avail_w:.0f}x{avail_h:.0f} mm); "
            f"auto-scaled by {cumulative_scale:.3f}x to height {final_h:.1f} mm. "
            f"Use --page a3 or --page 50x70cm to keep {poly_mesh.height_mm:.0f} mm."
        ]

    model_name = mesh_path.stem
    plan = BuildPlan(
        schema_version=SCHEMA_VERSION,
        model_name=model_name,
        source_path=str(mesh_path),
        config=cfg.to_dict(),
        mesh=poly_mesh,
        pieces=placed_pieces,
        routing=placed_routing,
        fabrication=placed_fab,
        layout=layout_res,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cut_dxf_path: Path | None = None
    cut_svg_path: Path | None = None
    threading_svg_path = out_dir / f"{model_name}_threading.svg"
    paint_guide_svg_path: Path | None = None
    plan_json_path = out_dir / f"{model_name}_plan.json"

    if cfg.cut_format in ("dxf", "both"):
        cut_dxf_path = out_dir / f"{model_name}_cut.dxf"
        export_cut_dxf(plan, cfg, cut_dxf_path)
    if cfg.cut_format in ("svg", "both"):
        cut_svg_path = out_dir / f"{model_name}_cut.svg"
        export_cut_svg(plan, cfg, cut_svg_path)
    export_threading_svg(plan, cfg, threading_svg_path)
    if cfg.paint_guide:
        paint_guide_svg_path = out_dir / f"{model_name}_paint_guide.svg"
        export_paint_guide_svg(plan, cfg, paint_guide_svg_path)
    plan.write_json(plan_json_path)

    preview_html_path: Path | None = None
    if cfg.preview_html:
        preview_html_path = out_dir / f"{model_name}_preview.html"
        export_preview_html(plan, preview_html_path)

    return BuildOutputs(
        plan=plan,
        cut_dxf_path=cut_dxf_path,
        cut_svg_path=cut_svg_path,
        threading_svg_path=threading_svg_path,
        paint_guide_svg_path=paint_guide_svg_path,
        plan_json_path=plan_json_path,
        preview_html_path=preview_html_path,
    )
