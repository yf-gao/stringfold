"""Export LightBurn / Cricut-ready cut SVGs in exact millimeter coordinates."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

from stringfold.config import BuildConfig
from stringfold.export.svg_paint_guide import registration_targets_cut
from stringfold.schema import BuildPlan, Point2D

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def _fmt(v: float) -> str:
    return f"{v:.3f}"


def dashed_fold_segments(
    p0: Point2D,
    p1: Point2D,
    cut_len: float,
    gap_len: float,
    fold_inset: float = 2.0,
) -> list[tuple[Point2D, Point2D]]:
    """Subdivide fold edge p0->p1 into symmetric dashes, keeping solid bridges at both ends.

    Keeping at least `fold_inset` uncut at both endpoints prevents high-power lasers from
    burning through outer boundaries/vertices where the gantry decelerates, and leaves
    uncut cardstock fibers anchoring small panels and reinforcement flaps.
    """
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 3.5:
        # Very tiny edge: skip scoring so a high-power beam cannot sever it
        return []
    ux, uy = dx / length, dy / length

    inset = max(0.0, fold_inset)
    usable = length - 2.0 * inset

    if usable < 0.4:
        # Short edge (e.g., narrow flap hinge): single centered micro-dash with >=37.5% uncut ends
        dash = min(cut_len, length * 0.25)
        s0 = 0.5 * (length - dash)
        s1 = s0 + dash
        return [
            (
                (p0[0] + ux * s0, p0[1] + uy * s0),
                (p0[0] + ux * s1, p0[1] + uy * s1),
            )
        ]

    if usable <= cut_len:
        s0 = 0.5 * (length - usable)
        s1 = s0 + usable
        return [
            (
                (p0[0] + ux * s0, p0[1] + uy * s0),
                (p0[0] + ux * s1, p0[1] + uy * s1),
            )
        ]

    pitch = cut_len + gap_len
    n_dashes = max(1, int(math.floor((usable + gap_len) / pitch)))
    span = n_dashes * cut_len + (n_dashes - 1) * gap_len
    offset = 0.5 * (length - span)

    dashes: list[tuple[Point2D, Point2D]] = []
    for i in range(n_dashes):
        s0 = offset + i * pitch
        s1 = s0 + cut_len
        dashes.append(
            (
                (p0[0] + ux * s0, p0[1] + uy * s0),
                (p0[0] + ux * s1, p0[1] + uy * s1),
            )
        )
    return dashes


def mountain_fold_segments(
    p0: Point2D,
    p1: Point2D,
    cut_len: float,
    gap_len: float,
    fold_inset: float = 2.0,
) -> list[tuple[Point2D, Point2D]]:
    """Subdivide a mountain fold into dash-dot segments (visually distinct from valley dashes)."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 3.5:
        return []
    ux, uy = dx / length, dy / length

    inset = max(0.0, fold_inset)
    usable = length - 2.0 * inset
    long_dash = max(cut_len * 1.4, 1.2)
    dot_len = max(cut_len * 0.45, 0.45)
    gap = max(gap_len * 0.85, 1.2)

    if usable < long_dash + gap + dot_len:
        return dashed_fold_segments(p0, p1, cut_len, gap_len, fold_inset)

    # Pattern: long_dash, gap, dot_len, gap, ... ending on long_dash
    segs_1d: list[tuple[float, float]] = []
    pos = 0.0
    is_dot = False
    while True:
        seg_l = dot_len if is_dot else long_dash
        if pos + seg_l > usable + 1e-6:
            break
        segs_1d.append((pos, pos + seg_l))
        pos += seg_l + gap
        is_dot = not is_dot

    if not segs_1d:
        return dashed_fold_segments(p0, p1, cut_len, gap_len, fold_inset)

    span = segs_1d[-1][1]
    offset = 0.5 * (length - span)
    return [
        (
            (p0[0] + ux * (offset + s0), p0[1] + uy * (offset + s0)),
            (p0[0] + ux * (offset + s1), p0[1] + uy * (offset + s1)),
        )
        for s0, s1 in segs_1d
    ]


def inset_fold_segment(
    p0: Point2D,
    p1: Point2D,
    fold_inset: float = 2.0,
) -> list[tuple[Point2D, Point2D]]:
    """Return a single continuous fold segment inset from both endpoints to protect corners."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 3.5:
        return []
    ux, uy = dx / length, dy / length
    inset = min(max(0.0, fold_inset), length * 0.3)
    s0 = inset
    s1 = length - inset
    return [
        (
            (p0[0] + ux * s0, p0[1] + uy * s0),
            (p0[0] + ux * s1, p0[1] + uy * s1),
        )
    ]


def _add_line(
    parent: ET.Element,
    p0: Point2D,
    p1: Point2D,
    *,
    extra: dict[str, str] | None = None,
) -> None:
    attrs = {
        "x1": _fmt(p0[0]),
        "y1": _fmt(p0[1]),
        "x2": _fmt(p1[0]),
        "y2": _fmt(p1[1]),
    }
    if extra:
        attrs.update(extra)
    ET.SubElement(parent, f"{{{SVG_NS}}}line", attrs)


def _add_circle(parent: ET.Element, cx: float, cy: float, r: float) -> None:
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}circle",
        {"cx": _fmt(cx), "cy": _fmt(cy), "r": _fmt(r)},
    )


def _add_polyline(parent: ET.Element, pts: list[Point2D], *, closed: bool = False) -> None:
    if len(pts) < 2:
        return
    points_str = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in pts)
    tag = "polygon" if closed else "polyline"
    ET.SubElement(parent, f"{{{SVG_NS}}}{tag}", {"points": points_str})


def export_cut_svg(plan: BuildPlan, cfg: BuildConfig, out_path: Path) -> Path:
    """Write machine-ready millimeter SVG with cut, score, and engrave layers."""
    w = plan.layout.page_width_mm
    h = plan.layout.page_height_mm

    svg = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "version": "1.1",
            "width": f"{_fmt(w)}mm",
            "height": f"{_fmt(h)}mm",
            "viewBox": f"0 0 {_fmt(w)} {_fmt(h)}",
        },
    )

    cut_layer = ET.SubElement(
        svg,
        f"{{{SVG_NS}}}g",
        {
            "id": "cut",
            "fill": "none",
            "stroke": cfg.cut_color,
            "stroke-width": _fmt(cfg.stroke_width_mm),
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        },
    )
    score_layer = ET.SubElement(
        svg,
        f"{{{SVG_NS}}}g",
        {
            "id": "score",
            "fill": "none",
            "stroke": cfg.score_color,
            "stroke-width": _fmt(cfg.stroke_width_mm),
            "stroke-linecap": "round",
        },
    )
    engrave_layer = ET.SubElement(
        svg,
        f"{{{SVG_NS}}}g",
        {
            "id": "engrave",
            "fill": "none",
            "stroke": cfg.engrave_color,
            "stroke-width": _fmt(max(cfg.stroke_width_mm, 0.1)),
        },
    )
    align_layer = ET.SubElement(
        svg,
        f"{{{SVG_NS}}}g",
        {
            "id": "align",
            "fill": "none",
            "stroke": "#00AA00",
            "stroke-width": _fmt(cfg.stroke_width_mm),
        },
    )

    # Index flaps by (piece_id, edge_id) so flap hinge edges become folds instead of cuts
    flaps_by_edge: dict[tuple[int, int], list] = {}
    for fl in plan.fabrication.flaps:
        flaps_by_edge.setdefault((fl.piece_id, fl.edge_id), []).append(fl)

    def emit_fold(p0: Point2D, p1: Point2D, direction: str) -> None:
        fab = plan.fabrication
        seg_fn = mountain_fold_segments if direction == "mountain" else dashed_fold_segments
        if fab.score_mode == "perforate":
            for d0, d1 in seg_fn(
                p0, p1, fab.cut_len_mm, fab.gap_len_mm, fab.fold_inset_mm
            ):
                _add_line(cut_layer, d0, d1, extra={"data-fold": direction})
        elif fab.engrave_dashed:
            for d0, d1 in seg_fn(
                p0, p1, fab.cut_len_mm, fab.gap_len_mm, fab.fold_inset_mm
            ):
                _add_line(score_layer, d0, d1, extra={"data-fold": direction})
        else:
            for d0, d1 in inset_fold_segment(p0, p1, fab.fold_inset_mm):
                _add_line(score_layer, d0, d1, extra={"data-fold": direction})

    # 1. Net cut & fold edges
    for piece in plan.pieces:
        for edge in piece.edges:
            if edge.edge_type == "fold":
                emit_fold(edge.p0, edge.p1, edge.fold_direction)
            else:
                edge_flaps = flaps_by_edge.get((piece.piece_id, edge.edge_id), [])
                if not edge_flaps:
                    _add_line(cut_layer, edge.p0, edge.p1)
                else:
                    # Cut edge is partially/fully replaced by one or more flap hinges
                    _emit_cut_edge_with_flaps(
                        edge.p0, edge.p1, edge_flaps, cut_layer, emit_fold
                    )

        # Optional part label on root face
        if cfg.engrave_labels:
            root = next(
                (f for f in piece.faces if f.face_id == piece.root_face_id),
                piece.faces[0],
            )
            cx = sum(p[0] for p in root.vertices_2d) / len(root.vertices_2d)
            cy = sum(p[1] for p in root.vertices_2d) / len(root.vertices_2d)
            txt = ET.SubElement(
                engrave_layer,
                f"{{{SVG_NS}}}text",
                {
                    "x": _fmt(cx),
                    "y": _fmt(cy),
                    "font-size": "3.5",
                    "font-family": "sans-serif",
                    "text-anchor": "middle",
                    "dominant-baseline": "central",
                    "fill": cfg.engrave_color,
                    "stroke": "none",
                },
            )
            txt.text = f"P{piece.piece_id + 1}"

    # 2. Flap outer cut boundaries and mirrored holes
    for fl in plan.fabrication.flaps:
        # Flap polygon starts at hinge_p0, goes around outer perimeter, ends at hinge_p1
        _add_polyline(cut_layer, fl.polygon, closed=False)
        _add_circle(cut_layer, fl.mirror_hole[0], fl.mirror_hole[1], fl.hole_diameter_mm / 2.0)

    # 3. Main threading holes
    for hole in plan.routing.holes:
        _add_circle(cut_layer, hole.x, hole.y, hole.diameter_mm / 2.0)

    # 4. Standalone washers
    for washer in plan.fabrication.washers:
        if washer.shape == "circle":
            _add_circle(
                cut_layer,
                washer.center[0],
                washer.center[1],
                washer.outer_diameter_mm / 2.0,
            )
        else:
            _add_polyline(cut_layer, washer.outer_polygon, closed=True)
        _add_circle(
            cut_layer,
            washer.center[0],
            washer.center[1],
            washer.inner_diameter_mm / 2.0,
        )

    # 5. Optional registration crosshairs on dedicated non-cut `align` layer (LightBurn Print & Cut)
    if cfg.align_marks:
        for _, (cx, cy) in registration_targets_cut(w, h, plan.layout.margin_mm):
            _add_circle(align_layer, cx, cy, 2.0)
            _add_line(align_layer, (cx - 3.0, cy), (cx + 3.0, cy))
            _add_line(align_layer, (cx, cy - 3.0), (cx, cy + 3.0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path


def _emit_cut_edge_with_flaps(
    p0: Point2D,
    p1: Point2D,
    flaps: list,
    cut_layer: ET.Element,
    emit_fold,
) -> None:
    """Split a cut edge into uncovered cut sub-segments and covered flap-hinge fold sub-segments."""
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
    # Merge overlapping intervals if any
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
            _add_line(cut_layer, pt_at(curr), pt_at(a))
        emit_fold(pt_at(a), pt_at(b), "valley")
        curr = b
    if 1.0 - curr > 1e-4:
        _add_line(cut_layer, pt_at(curr), pt_at(1.0))
