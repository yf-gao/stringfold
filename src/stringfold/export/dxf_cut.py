"""Export LightBurn / CAD-ready millimeter DXF files with two clean layers: CUT and ENGRAVE."""

from __future__ import annotations

import math
from pathlib import Path

import ezdxf
from ezdxf import units

from stringfold.config import BuildConfig
from stringfold.export.svg_cut import (
    dashed_fold_segments,
    inset_fold_segment,
    mountain_fold_segments,
)
from stringfold.export.svg_paint_guide import registration_targets_cut
from stringfold.schema import BuildPlan, Point2D

LAYER_CUT = "CUT"
LAYER_ENGRAVE = "ENGRAVE"

# AutoCAD Color Index (ACI): LightBurn maps ACI 1 -> Red (Cut) and ACI 5 -> Blue (Engrave/Score)
ACI_RED = 1
ACI_BLUE = 5


def _to_dxf(pt: Point2D, page_height_mm: float) -> Point2D:
    """Convert top-left Y-down layout coordinates to standard bottom-left Y-up DXF coordinates."""
    return (pt[0], page_height_mm - pt[1])


def _emit_cut_edge_with_flaps_dxf(
    p0: Point2D,
    p1: Point2D,
    flaps: list,
    add_cut_line,
    add_fold_line,
) -> None:
    """Split a cut edge into uncovered cut segments and flap-hinge fold segments."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return
    ux, uy = dx / length, dy / length

    intervals: list[tuple[float, float]] = []
    for fl in flaps:
        t0 = ((fl.hinge_p0[0] - p0[0]) * ux + (fl.hinge_p0[1] - p0[1]) * uy) / length
        t1 = ((fl.hinge_p1[0] - p0[0]) * ux + (fl.hinge_p1[1] - p0[1]) * uy) / length
        a, b = max(0.0, min(t0, t1)), min(1.0, max(t0, t1))
        if b - a > 1e-5:
            intervals.append((a, b))

    intervals.sort()
    merged: list[tuple[float, float]] = []
    for a, b in intervals:
        if merged and a <= merged[-1][1] + 1e-5:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    def pt_at(t: float) -> Point2D:
        return (p0[0] + dx * t, p0[1] + dy * t)

    curr = 0.0
    for a, b in merged:
        if a - curr > 1e-4:
            add_cut_line(pt_at(curr), pt_at(a))
        add_fold_line(pt_at(a), pt_at(b))
        curr = b
    if 1.0 - curr > 1e-4:
        add_cut_line(pt_at(curr), pt_at(1.0))


def export_cut_dxf(plan: BuildPlan, cfg: BuildConfig, out_path: Path) -> Path:
    """Write a millimeter DXF (R2010) with two layers: CUT (red) and ENGRAVE (blue)."""
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.MM
    doc.header["$INSUNITS"] = 4  # Millimeters
    doc.header["$MEASUREMENT"] = 1  # Metric

    doc.layers.add(LAYER_CUT, color=ACI_RED, linetype="CONTINUOUS")
    doc.layers.add(LAYER_ENGRAVE, color=ACI_BLUE, linetype="CONTINUOUS")

    msp = doc.modelspace()
    w = plan.layout.page_width_mm
    h = plan.layout.page_height_mm

    cut_attribs = {"layer": LAYER_CUT, "color": ACI_RED}
    engrave_attribs = {"layer": LAYER_ENGRAVE, "color": ACI_BLUE}

    def add_cut_line(p0: Point2D, p1: Point2D) -> None:
        msp.add_line(_to_dxf(p0, h), _to_dxf(p1, h), dxfattribs=cut_attribs)

    def add_engrave_line(p0: Point2D, p1: Point2D) -> None:
        msp.add_line(_to_dxf(p0, h), _to_dxf(p1, h), dxfattribs=engrave_attribs)

    def add_fold_line(p0: Point2D, p1: Point2D, direction: str = "valley") -> None:
        fab = plan.fabrication
        seg_fn = mountain_fold_segments if direction == "mountain" else dashed_fold_segments
        if fab.score_mode == "perforate":
            for d0, d1 in seg_fn(
                p0, p1, fab.cut_len_mm, fab.gap_len_mm, fab.fold_inset_mm
            ):
                add_cut_line(d0, d1)
        elif fab.engrave_dashed:
            # Physical vector dash segments inset from vertices: safe even on high-power lasers
            for d0, d1 in seg_fn(
                p0, p1, fab.cut_len_mm, fab.gap_len_mm, fab.fold_inset_mm
            ):
                add_engrave_line(d0, d1)
        else:
            for d0, d1 in inset_fold_segment(p0, p1, fab.fold_inset_mm):
                add_engrave_line(d0, d1)

    flaps_by_edge: dict[tuple[int, int], list] = {}
    for fl in plan.fabrication.flaps:
        flaps_by_edge.setdefault((fl.piece_id, fl.edge_id), []).append(fl)

    # 1. Net cut boundaries and fold creases
    for piece in plan.pieces:
        for edge in piece.edges:
            if edge.edge_type == "fold":
                add_fold_line(edge.p0, edge.p1, edge.fold_direction)
            else:
                edge_flaps = flaps_by_edge.get((piece.piece_id, edge.edge_id), [])
                if not edge_flaps:
                    add_cut_line(edge.p0, edge.p1)
                else:
                    _emit_cut_edge_with_flaps_dxf(
                        edge.p0, edge.p1, edge_flaps, add_cut_line, add_fold_line
                    )

        # Optional engraved part label on root face
        if cfg.engrave_labels:
            root = next(
                (f for f in piece.faces if f.face_id == piece.root_face_id),
                piece.faces[0],
            )
            cx = sum(p[0] for p in root.vertices_2d) / len(root.vertices_2d)
            cy = sum(p[1] for p in root.vertices_2d) / len(root.vertices_2d)
            txt = msp.add_text(
                f"P{piece.piece_id + 1}",
                height=3.5,
                dxfattribs=engrave_attribs,
            )
            txt.set_placement(_to_dxf((cx, cy), h))

    # 2. Flap outer cut boundaries and mirrored holes
    for fl in plan.fabrication.flaps:
        pts_dxf = [_to_dxf(p, h) for p in fl.polygon]
        msp.add_lwpolyline(pts_dxf, close=False, dxfattribs=cut_attribs)
        msp.add_circle(
            _to_dxf(fl.mirror_hole, h),
            radius=fl.hole_diameter_mm / 2.0,
            dxfattribs=cut_attribs,
        )

    # 3. Main threading holes
    for hole in plan.routing.holes:
        msp.add_circle(
            _to_dxf((hole.x, hole.y), h),
            radius=hole.diameter_mm / 2.0,
            dxfattribs=cut_attribs,
        )

    # 4. Standalone washers
    for washer in plan.fabrication.washers:
        center_dxf = _to_dxf(washer.center, h)
        if washer.shape == "circle":
            msp.add_circle(
                center_dxf,
                radius=washer.outer_diameter_mm / 2.0,
                dxfattribs=cut_attribs,
            )
        else:
            pts_dxf = [_to_dxf(p, h) for p in washer.outer_polygon]
            msp.add_lwpolyline(pts_dxf, close=True, dxfattribs=cut_attribs)
        msp.add_circle(
            center_dxf,
            radius=washer.inner_diameter_mm / 2.0,
            dxfattribs=cut_attribs,
        )

    # 5. Optional corner alignment crosshairs on ENGRAVE layer
    if cfg.align_marks:
        for _, (cx, cy) in registration_targets_cut(w, h, plan.layout.margin_mm):
            msp.add_circle(_to_dxf((cx, cy), h), radius=2.0, dxfattribs=engrave_attribs)
            add_engrave_line((cx - 3.0, cy), (cx + 3.0, cy))
            add_engrave_line((cx, cy - 3.0), (cx, cy + 3.0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(out_path)
    return out_path
