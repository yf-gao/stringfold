"""Export human-readable threading instruction diagram SVG (`<name>_threading.svg`)."""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

from stringfold.config import BuildConfig
from stringfold.schema import BuildPlan, Point2D

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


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
    for piece in plan.pieces:
        for face in piece.faces:
            pts = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in face.vertices_2d)
            fill = "#EDE7F6" if face.face_id == piece.root_face_id else "#FFF8EE"
            ET.SubElement(
                faces_g,
                f"{{{SVG_NS}}}polygon",
                {"points": pts, "fill": fill, "stroke": "none"},
            )
        for edge in piece.edges:
            if edge.edge_type == "fold":
                ET.SubElement(
                    faces_g,
                    f"{{{SVG_NS}}}line",
                    {
                        "x1": _fmt(edge.p0[0]),
                        "y1": _fmt(edge.p0[1]),
                        "x2": _fmt(edge.p1[0]),
                        "y2": _fmt(edge.p1[1]),
                        "stroke": "#8B9BB4",
                        "stroke-width": "0.35",
                        "stroke-dasharray": "2,1.5",
                    },
                )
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

    # 4. String path arrows between consecutive steps
    path_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "string-path"})
    hole_by_id = {hole.hole_id: hole for hole in plan.routing.holes}
    steps = plan.routing.steps
    if len(steps) >= 2:
        for i in range(len(steps)):
            curr_step = steps[i]
            next_step = steps[(i + 1) % len(steps)]
            ha = hole_by_id[curr_step.hole_id]
            hb = hole_by_id[next_step.hole_id]
            # If entering from concave (top) at curr_step, thread exits to convex (back) side
            on_back = curr_step.entry_side == "concave"
            _draw_arrow_segment(
                path_g,
                (ha.x, ha.y),
                (hb.x, hb.y),
                color="#7E57C2" if on_back else "#00897B",
                dashed=on_back,
            )

    # 5. Numbered hole markers
    holes_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "holes"})
    for step in steps:
        hole = hole_by_id[step.hole_id]
        is_start = step.step_index == 0
        fill = "#E53935" if is_start else ("#00897B" if step.entry_side == "concave" else "#7E57C2")
        radius = 2.6 if is_start else 2.1
        ET.SubElement(
            holes_g,
            f"{{{SVG_NS}}}circle",
            {
                "cx": _fmt(hole.x),
                "cy": _fmt(hole.y),
                "r": _fmt(radius),
                "fill": fill,
                "stroke": "#FFFFFF",
                "stroke-width": "0.4",
            },
        )
        lbl = ET.SubElement(
            holes_g,
            f"{{{SVG_NS}}}text",
            {
                "x": _fmt(hole.x),
                "y": _fmt(hole.y),
                "font-size": "2.4",
                "font-family": "sans-serif",
                "font-weight": "bold",
                "text-anchor": "middle",
                "dominant-baseline": "central",
                "fill": "#FFFFFF",
            },
        )
        lbl.text = str(step.step_index + 1)

    # 6. Legend & Build Info header strip (inside top margin)
    header = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "legend"})
    title_el = ET.SubElement(
        header,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(m),
            "y": "6.5",
            "font-size": "4.2",
            "font-family": "sans-serif",
            "font-weight": "bold",
            "fill": "#222222",
        },
    )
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
            "font-size": "3.1",
            "font-family": "sans-serif",
            "fill": "#555555",
        },
    )
    legend_el.text = (
        "Red #1 = START/END (pull here, base face shaded lilac)  |  "
        "Solid teal = front (concave/inside)  |  "
        "Dashed purple = back (convex/outside)  |  "
        "Green tabs = fold-over flaps (glue before threading)"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
