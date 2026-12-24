"""Export human-readable threading instruction diagram SVG (`<name>_threading.svg`)."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

from stringfold.config import BuildConfig
from stringfold.schema import BuildPlan, Point2D

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

# Distinct color-blind-friendly loop palette for multi-string parallel routing
MULTI_LOOP_COLORS = ("#00897B", "#E65100", "#1E88E5", "#8E24AA", "#6D4C41")
MULTI_LOOP_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def loop_label(sid: int) -> str:
    """Return spreadsheet-style loop label: 0..25 -> A..Z, 26..51 -> AA..AZ, ..."""
    n = len(MULTI_LOOP_LETTERS)
    if sid < n:
        return MULTI_LOOP_LETTERS[sid]
    out: list[str] = []
    cur = sid
    while True:
        out.append(MULTI_LOOP_LETTERS[cur % n])
        cur = cur // n - 1
        if cur < 0:
            break
    return "".join(reversed(out))
# Gentle pastel tints for convex sub-shells on hinged non-convex nets
REGION_FILL_PALETTE = (
    "#FFF8EE",
    "#EBF5FB",
    "#F0FAF2",
    "#FEF3E7",
    "#F5EEF8",
    "#FDF2F2",
    "#EEF7F6",
    "#F9FBE7",
)


def _fmt(v: float) -> str:
    return f"{v:.2f}"


def _draw_arrow_segment(
    parent: ET.Element,
    p0: Point2D,
    p1: Point2D,
    *,
    color: str,
    dashed: bool,
) -> None:
    attrs = {
        "x1": _fmt(p0[0]),
        "y1": _fmt(p0[1]),
        "x2": _fmt(p1[0]),
        "y2": _fmt(p1[1]),
        "stroke": color,
        "stroke-width": "0.75",
        "stroke-linecap": "round",
    }
    if dashed:
        attrs["stroke-dasharray"] = "2.2,1.6"
    ET.SubElement(parent, f"{{{SVG_NS}}}line", attrs)

    # Midpoint directional chevron
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 4.0:
        return
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    mx = 0.5 * (p0[0] + p1[0])
    my = 0.5 * (p0[1] + p1[1])
    tip = (mx + ux * 1.4, my + uy * 1.4)
    left = (mx - ux * 1.2 + nx * 1.1, my - uy * 1.2 + ny * 1.1)
    right = (mx - ux * 1.2 - nx * 1.1, my - uy * 1.2 - ny * 1.1)
    pts = (
        f"{_fmt(left[0])},{_fmt(left[1])} "
        f"{_fmt(tip[0])},{_fmt(tip[1])} "
        f"{_fmt(right[0])},{_fmt(right[1])}"
    )
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}polyline",
        {
            "points": pts,
            "fill": "none",
            "stroke": color,
            "stroke-width": "0.65",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        },
    )


def export_threading_svg(plan: BuildPlan, cfg: BuildConfig, out_path: Path) -> Path:
    """Write a visual threading instruction guide with numbered holes and directional arrows."""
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

    # Background sheet
    ET.SubElement(
        svg,
        f"{{{SVG_NS}}}rect",
        {"x": "0", "y": "0", "width": _fmt(w), "height": _fmt(h), "fill": "#FAF9F6"},
    )
    # Printable margin guide
    m = plan.layout.margin_mm
    ET.SubElement(
        svg,
        f"{{{SVG_NS}}}rect",
        {
            "x": _fmt(m),
            "y": _fmt(m),
            "width": _fmt(w - 2 * m),
            "height": _fmt(h - 2 * m),
            "fill": "none",
            "stroke": "#E2DED5",
            "stroke-width": "0.4",
            "stroke-dasharray": "3,2",
        },
    )

    # 1. Shaded net faces + fold/cut edges
    faces_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "faces"})
    has_mountain_folds = False
    for piece in plan.pieces:
        show_regions = piece.region_count > 1
        for face in piece.faces:
            pts = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in face.vertices_2d)
            if face.face_id == piece.root_face_id:
                fill = "#EDE7F6"
            elif show_regions and face.region_id is not None:
                fill = REGION_FILL_PALETTE[face.region_id % len(REGION_FILL_PALETTE)]
            else:
                fill = "#FFF8EE"
            ET.SubElement(
                faces_g,
                f"{{{SVG_NS}}}polygon",
                {"points": pts, "fill": fill, "stroke": "none"},
            )
        for edge in piece.edges:
            if edge.edge_type == "fold":
                if edge.fold_direction == "mountain":
                    has_mountain_folds = True
                    fold_attrs = {
                        "x1": _fmt(edge.p0[0]),
                        "y1": _fmt(edge.p0[1]),
                        "x2": _fmt(edge.p1[0]),
                        "y2": _fmt(edge.p1[1]),
                        "stroke": "#C2185B",
                        "stroke-width": "0.65",
                        "stroke-dasharray": "4.0,1.4,0.9,1.4",
                    }
                else:
                    fold_attrs = {
                        "x1": _fmt(edge.p0[0]),
                        "y1": _fmt(edge.p0[1]),
                        "x2": _fmt(edge.p1[0]),
                        "y2": _fmt(edge.p1[1]),
                        "stroke": "#8B9BB4",
                        "stroke-width": "0.35",
                        "stroke-dasharray": "2,1.5",
                    }
                ET.SubElement(faces_g, f"{{{SVG_NS}}}line", fold_attrs)
            else:
                ET.SubElement(
                    faces_g,
                    f"{{{SVG_NS}}}line",
                    {
                        "x1": _fmt(edge.p0[0]),
                        "y1": _fmt(edge.p0[1]),
                        "x2": _fmt(edge.p1[0]),
                        "y2": _fmt(edge.p1[1]),
                        "stroke": "#333333",
                        "stroke-width": "0.45",
                    },
                )

    # 2. Reinforcement flaps (soft mint outline)
    flaps_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "flaps"})
    for fl in plan.fabrication.flaps:
        pts = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in fl.polygon)
        ET.SubElement(
            flaps_g,
            f"{{{SVG_NS}}}polygon",
            {
                "points": pts,
                "fill": "#E8F5E9",
                "fill-opacity": "0.7",
                "stroke": "#43A047",
                "stroke-width": "0.35",
            },
        )

    # 3. Washers (soft blush fill)
    washers_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "washers"})
    for washer in plan.fabrication.washers:
        if washer.shape == "circle":
            ET.SubElement(
                washers_g,
                f"{{{SVG_NS}}}circle",
                {
                    "cx": _fmt(washer.center[0]),
                    "cy": _fmt(washer.center[1]),
                    "r": _fmt(washer.outer_diameter_mm / 2.0),
                    "fill": "#FCE4EC",
                    "stroke": "#D81B60",
                    "stroke-width": "0.3",
                },
            )
        else:
            pts = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in washer.outer_polygon)
            ET.SubElement(
                washers_g,
                f"{{{SVG_NS}}}polygon",
                {
                    "points": pts,
                    "fill": "#FCE4EC",
                    "stroke": "#D81B60",
                    "stroke-width": "0.3",
                },
            )

    # 4. String path arrows between consecutive steps (grouped per parallel string loop)
    path_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "string-path"})
    hole_by_id = {hole.hole_id: hole for hole in plan.routing.holes}
    steps_by_string: dict[int, list] = {}
    for st in plan.routing.steps:
        steps_by_string.setdefault(st.string_id, []).append(st)

    is_multi = len(steps_by_string) > 1
    loop_summaries: list[str] = []

    for sid in sorted(steps_by_string):
        grp = steps_by_string[sid]
        loop_color = MULTI_LOOP_COLORS[sid % len(MULTI_LOOP_COLORS)]
        letter = loop_label(sid)
        loop_len = 0.0
        if len(grp) >= 2:
            for i in range(len(grp)):
                curr_step = grp[i]
                next_step = grp[(i + 1) % len(grp)]
                ha = hole_by_id[curr_step.hole_id]
                hb = hole_by_id[next_step.hole_id]
                loop_len += math.hypot(hb.x - ha.x, hb.y - ha.y)
                # If entering from concave (top) at curr_step, thread exits to convex (back) side
                on_back = curr_step.entry_side == "concave"
                seg_color = loop_color if is_multi else ("#7E57C2" if on_back else "#00897B")
                _draw_arrow_segment(
                    path_g,
                    (ha.x, ha.y),
                    (hb.x, hb.y),
                    color=seg_color,
                    dashed=on_back,
                )
        loop_summaries.append(f"{letter}:{len(grp)}h/{loop_len + 150.0:.0f}mm")

    # 5. Numbered hole markers
    holes_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "holes"})
    for sid in sorted(steps_by_string):
        grp = steps_by_string[sid]
        loop_color = MULTI_LOOP_COLORS[sid % len(MULTI_LOOP_COLORS)]
        letter = loop_label(sid)
        for local_idx, step in enumerate(grp):
            hole = hole_by_id[step.hole_id]
            is_start = local_idx == 0
            if is_multi:
                fill = loop_color
                radius = 2.75 if is_start else 2.2
                stroke = "#E53935" if is_start else "#FFFFFF"
                stroke_w = "0.85" if is_start else "0.4"
                text_str = f"{letter}{local_idx + 1}"
                font_sz = "2.05"
            else:
                fill = (
                    "#E53935"
                    if is_start
                    else ("#00897B" if step.entry_side == "concave" else "#7E57C2")
                )
                radius = 2.6 if is_start else 2.1
                stroke = "#FFFFFF"
                stroke_w = "0.4"
                text_str = str(local_idx + 1)
                font_sz = "2.4"

            ET.SubElement(
                holes_g,
                f"{{{SVG_NS}}}circle",
                {
                    "cx": _fmt(hole.x),
                    "cy": _fmt(hole.y),
                    "r": _fmt(radius),
                    "fill": fill,
                    "stroke": stroke,
                    "stroke-width": stroke_w,
                },
            )
            lbl = ET.SubElement(
                holes_g,
                f"{{{SVG_NS}}}text",
                {
                    "x": _fmt(hole.x),
                    "y": _fmt(hole.y),
                    "font-size": font_sz,
                    "font-family": "sans-serif",
                    "font-weight": "bold",
                    "text-anchor": "middle",
                    "dominant-baseline": "central",
                    "fill": "#FFFFFF",
                },
            )
            lbl.text = text_str

    # 6. Legend & Build Info header strip (inside top margin)
    header = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "legend"})
    title_el = ET.SubElement(
        header,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(m),
            "y": "6.5",
            "font-size": "3.9" if is_multi else "4.2",
            "font-family": "sans-serif",
            "font-weight": "bold",
            "fill": "#222222",
        },
    )
    if is_multi:
        if len(loop_summaries) <= 8:
            summary_str = ", ".join(loop_summaries)
        else:
            n_main = sum(1 for grp in steps_by_string.values() if len(grp) >= 3)
            n_pinch = len(steps_by_string) - n_main
            summary_str = f"{n_main} sub-shell loops + {n_pinch} crease stitches"
        title_el.text = (
            f"stringfold Threading Guide: {plan.model_name}  |  "
            f"{len(plan.mesh.faces)} faces  |  {len(plan.routing.holes)} holes  |  "
            f"{len(steps_by_string)} strings ({summary_str})"
        )
    else:
        title_el.text = (
            f"stringfold Threading Guide: {plan.model_name}  |  "
            f"{len(plan.mesh.faces)} faces  |  {len(plan.routing.holes)} holes  |  "
            f"{len(plan.fabrication.flaps)} flaps / {len(plan.fabrication.washers)} washers  |  "
            f"Est. string: {plan.routing.estimated_string_length_mm:.0f} mm"
        )

    legend_el = ET.SubElement(
        header,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(m),
            "y": _fmt(h - 3.5),
            "font-size": "3.0" if is_multi else "3.1",
            "font-family": "sans-serif",
            "fill": "#555555",
        },
    )
    mnt_note = (
        "  |  Magenta dash-dot = mountain hinge (pre-fold outward)"
        if has_mountain_folds
        else ""
    )
    if is_multi:
        sids_sorted = sorted(steps_by_string)
        if len(sids_sorted) <= 8:
            starts_lbl = "/".join(f"{loop_label(sid)}1" for sid in sids_sorted)
        else:
            starts_lbl = f"{loop_label(sids_sorted[0])}1..{loop_label(sids_sorted[-1])}1"
        legend_el.text = (
            f"Red-ring {starts_lbl} = START/END of each loop "
            "(tie tails under lilac base)  |  "
            f"Solid = front (inside)  |  Dashed = back (outside){mnt_note}"
        )
    else:
        legend_el.text = (
            "Red #1 = START/END (pull here, base face shaded lilac)  |  "
            "Solid teal = front (concave/inside)  |  "
            f"Dashed purple = back (convex/outside){mnt_note}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
