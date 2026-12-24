"""Export 1:1 printable exterior painting/tracing guide SVG (`<name>_paint_guide.svg`).

Designed for the "cut first on 300g cardstock, then trace/paint using plain A4 paper" workflow:
- Horizontally mirrored (`x' = page_width - x`) so it matches the laser-cut net when flipped
  EXTERIOR-SIDE-UP on your desk.
- Projects each face's 3D vertical UP (+Z) direction onto 2D so artwork never ends up upside-down.
- Labels 3D face regions (★ FRONT, FRONT, LEFT, RIGHT, BACK, TOP, BASE).
- Marks hole avoidance zones, fold creases, reinforcement flaps, matching T1/T2 registration
  crosshairs, and a 50 mm printer scale verification bar.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import polylabel

from stringfold.config import BuildConfig
from stringfold.schema import BuildPlan, Face2D, Point2D

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)


def _fmt(v: float) -> str:
    return f"{v:.3f}"


def mirror_x(pt: Point2D, page_width_mm: float) -> Point2D:
    """Mirror a point horizontally across the A4 sheet centerline (inside-up -> exterior-up)."""
    return (page_width_mm - pt[0], pt[1])


def registration_targets_cut(
    page_width_mm: float,
    page_height_mm: float,
    margin_mm: float,
) -> list[tuple[str, Point2D]]:
    """Return canonical (label, (x, y)) registration crosshairs inside margins on cut.svg."""
    inset = margin_mm + 4.0
    return [
        ("T1", (inset, inset)),
        ("T2", (page_width_mm - inset, page_height_mm - inset)),
    ]


def compute_face_up_vector_2d(
    plan: BuildPlan,
    face: Face2D,
    *,
    mirrored: bool = True,
) -> Point2D | None:
    """Project 3D world-up (+Z) onto `face`'s 2D plane; return unit 2D vector or None if flat."""
    verts_3d = np.asarray(plan.mesh.vertices, dtype=float)
    normal = np.asarray(plan.mesh.face_normals[face.face_id], dtype=float)
    up_3d = np.array([0.0, 0.0, 1.0], dtype=float)

    # Tangent projection of +Z onto the face plane
    proj = up_3d - float(np.dot(up_3d, normal)) * normal
    proj_len = float(np.linalg.norm(proj))
    if proj_len < 0.18:
        # Nearly horizontal face (BASE or TOP): no vertical "up"
        return None
    u_hat = proj / proj_len

    # 3D local basis along edge v0 -> v1 of this face
    v0 = verts_3d[face.vertex_3d_ids[0]]
    v1 = verts_3d[face.vertex_3d_ids[1]]
    e3_1 = v1 - v0
    e3_1_len = float(np.linalg.norm(e3_1))
    if e3_1_len < 1e-9:
        return None
    e3_1 = e3_1 / e3_1_len
    # Inward perpendicular in 3D for outward-CCW face loop
    e3_2 = np.cross(normal, e3_1)
    e3_2_len = float(np.linalg.norm(e3_2))
    if e3_2_len < 1e-9:
        return None
    e3_2 = e3_2 / e3_2_len

    alpha = float(np.dot(u_hat, e3_1))
    beta = float(np.dot(u_hat, e3_2))

    # Matching 2D local basis on placed cut.svg face
    p0 = np.array(face.vertices_2d[0], dtype=float)
    p1 = np.array(face.vertices_2d[1], dtype=float)
    e2_1 = p1 - p0
    e2_1_len = float(np.linalg.norm(e2_1))
    if e2_1_len < 1e-9:
        return None
    e2_1 = e2_1 / e2_1_len

    # Pick perpendicular pointing toward the interior centroid of the 2D face
    centroid = np.mean(np.asarray(face.vertices_2d, dtype=float), axis=0)
    cand_perp = np.array([-e2_1[1], e2_1[0]], dtype=float)
    if float(np.dot(centroid - p0, cand_perp)) < 0.0:
        cand_perp = -cand_perp
    e2_2 = cand_perp

    d_cut = alpha * e2_1 + beta * e2_2
    d_len = float(np.linalg.norm(d_cut))
    if d_len < 1e-9:
        return None
    dx, dy = float(d_cut[0] / d_len), float(d_cut[1] / d_len)
    if mirrored:
        dx = -dx
    return (dx, dy)


def _classify_face_regions(plan: BuildPlan) -> dict[int, str]:
    """Assign human-friendly 3D region labels (★ FRONT, FRONT, LEFT, RIGHT, BACK, TOP, BASE)."""
    verts = np.asarray(plan.mesh.vertices, dtype=float)
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    z_span = max(z_max - z_min, 1e-6)

    labels: dict[int, str] = {}
    front_candidates: list[tuple[float, int]] = []

    for fi, loop in enumerate(plan.mesh.faces):
        nx, ny, nz = plan.mesh.face_normals[fi]
        cz_norm = float((verts[loop, 2].mean() - z_min) / z_span)

        if nz < -0.7:
            labels[fi] = "BASE"
        elif nz > 0.7:
            labels[fi] = "TOP"
        elif ny >= abs(nx) and ny > 0.35:
            labels[fi] = "FRONT"
            # Score primary hero front face (facing +Y, comfortable mid-upper height)
            height_score = 1.0 - abs(cz_norm - 0.55)
            front_candidates.append((ny + 0.4 * height_score, fi))
        elif -ny >= abs(nx) and ny < -0.35:
            labels[fi] = "BACK"
        elif nx > 0.0:
            labels[fi] = "RIGHT"
        else:
            labels[fi] = "LEFT"

    if front_candidates:
        _, hero_fi = max(front_candidates, key=lambda item: item[0])
        labels[hero_fi] = "★ FRONT"

    return labels


def _draw_crosshair(
    parent: ET.Element,
    label: str,
    pt: Point2D,
    *,
    color: str = "#2E7D32",
    radius: float = 2.6,
) -> None:
    cx, cy = pt
    arm = radius + 1.4
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}circle",
        {
            "cx": _fmt(cx),
            "cy": _fmt(cy),
            "r": _fmt(radius),
            "fill": "none",
            "stroke": color,
            "stroke-width": "0.3",
        },
    )
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}line",
        {
            "x1": _fmt(cx - arm),
            "y1": _fmt(cy),
            "x2": _fmt(cx + arm),
            "y2": _fmt(cy),
            "stroke": color,
            "stroke-width": "0.3",
        },
    )
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}line",
        {
            "x1": _fmt(cx),
            "y1": _fmt(cy - arm),
            "x2": _fmt(cx),
            "y2": _fmt(cy + arm),
            "stroke": color,
            "stroke-width": "0.3",
        },
    )
    txt = ET.SubElement(
        parent,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(cx + arm + 1.0),
            "y": _fmt(cy + 1.0),
            "font-size": "2.8",
            "font-family": "sans-serif",
            "font-weight": "bold",
            "fill": color,
        },
    )
    txt.text = label


def _draw_up_arrow(
    parent: ET.Element,
    origin: Point2D,
    direction: Point2D,
    length: float,
    *,
    color: str,
) -> None:
    ux, uy = direction
    nx, ny = -uy, ux
    x0 = origin[0] - ux * (length * 0.45)
    y0 = origin[1] - uy * (length * 0.45)
    x1 = origin[0] + ux * (length * 0.55)
    y1 = origin[1] + uy * (length * 0.55)

    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}line",
        {
            "x1": _fmt(x0),
            "y1": _fmt(y0),
            "x2": _fmt(x1),
            "y2": _fmt(y1),
            "stroke": color,
            "stroke-width": "0.5",
            "stroke-linecap": "round",
        },
    )
    head = min(1.8, length * 0.35)
    left = (x1 - ux * head + nx * head * 0.65, y1 - uy * head + ny * head * 0.65)
    right = (x1 - ux * head - nx * head * 0.65, y1 - uy * head - ny * head * 0.65)
    pts = (
        f"{_fmt(left[0])},{_fmt(left[1])} "
        f"{_fmt(x1)},{_fmt(y1)} "
        f"{_fmt(right[0])},{_fmt(right[1])}"
    )
    ET.SubElement(
        parent,
        f"{{{SVG_NS}}}polyline",
        {
            "points": pts,
            "fill": "none",
            "stroke": color,
            "stroke-width": "0.5",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
        },
    )


def export_paint_guide_svg(plan: BuildPlan, cfg: BuildConfig, out_path: Path) -> Path:
    """Write 1:1 exterior-side-up A4 painting/tracing guide SVG."""
    w = plan.layout.page_width_mm
    h = plan.layout.page_height_mm
    m = plan.layout.margin_mm

    svg = ET.Element(
        f"{{{SVG_NS}}}svg",
        {
            "version": "1.1",
            "width": f"{_fmt(w)}mm",
            "height": f"{_fmt(h)}mm",
            "viewBox": f"0 0 {_fmt(w)} {_fmt(h)}",
        },
    )

    # White printable page background + faint margin frame
    ET.SubElement(
        svg,
        f"{{{SVG_NS}}}rect",
        {"x": "0", "y": "0", "width": _fmt(w), "height": _fmt(h), "fill": "#FFFFFF"},
    )
    ET.SubElement(
        svg,
        f"{{{SVG_NS}}}rect",
        {
            "x": _fmt(m),
            "y": _fmt(m),
            "width": _fmt(w - 2.0 * m),
            "height": _fmt(h - 2.0 * m),
            "fill": "none",
            "stroke": "#E5E7EB",
            "stroke-width": "0.35",
            "stroke-dasharray": "3,2",
        },
    )

    region_labels = _classify_face_regions(plan)

    # 1. Faces fill + cut & fold outlines (horizontally mirrored for exterior-side-up)
    faces_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "exterior-faces"})
    for piece in plan.pieces:
        for face in piece.faces:
            m_verts = [mirror_x(p, w) for p in face.vertices_2d]
            pts_str = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in m_verts)
            label = region_labels.get(face.face_id, "")
            if label == "★ FRONT":
                fill = "#FFF3E0"  # soft peach highlight for primary face
            elif label == "BASE":
                fill = "#F3E5F5"
            else:
                fill = "#FAFAFA"
            ET.SubElement(
                faces_g,
                f"{{{SVG_NS}}}polygon",
                {"points": pts_str, "fill": fill, "stroke": "none"},
            )

        for edge in piece.edges:
            mp0 = mirror_x(edge.p0, w)
            mp1 = mirror_x(edge.p1, w)
            if edge.edge_type == "fold":
                if edge.fold_direction == "mountain":
                    fold_attrs = {
                        "x1": _fmt(mp0[0]),
                        "y1": _fmt(mp0[1]),
                        "x2": _fmt(mp1[0]),
                        "y2": _fmt(mp1[1]),
                        "stroke": "#C2185B",
                        "stroke-width": "0.5",
                        "stroke-dasharray": "3.5,1.3,0.8,1.3",
                    }
                else:
                    fold_attrs = {
                        "x1": _fmt(mp0[0]),
                        "y1": _fmt(mp0[1]),
                        "x2": _fmt(mp1[0]),
                        "y2": _fmt(mp1[1]),
                        "stroke": "#9CA3AF",
                        "stroke-width": "0.3",
                        "stroke-dasharray": "1.8,1.5",
                    }
                ET.SubElement(faces_g, f"{{{SVG_NS}}}line", fold_attrs)
            else:
                ET.SubElement(
                    faces_g,
                    f"{{{SVG_NS}}}line",
                    {
                        "x1": _fmt(mp0[0]),
                        "y1": _fmt(mp0[1]),
                        "x2": _fmt(mp1[0]),
                        "y2": _fmt(mp1[1]),
                        "stroke": "#1F2937",
                        "stroke-width": "0.45",
                    },
                )

    # 2. Reinforcement flaps (faint dashed tabs — reminder: these fold inside, don't paint!)
    flaps_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "flaps-no-paint"})
    for fl in plan.fabrication.flaps:
        m_poly = [mirror_x(p, w) for p in fl.polygon]
        pts_str = " ".join(f"{_fmt(p[0])},{_fmt(p[1])}" for p in m_poly)
        ET.SubElement(
            flaps_g,
            f"{{{SVG_NS}}}polyline",
            {
                "points": pts_str,
                "fill": "none",
                "stroke": "#D1D5DB",
                "stroke-width": "0.3",
                "stroke-dasharray": "1.2,1.2",
            },
        )

    # 3. Hole avoidance halos (exact hole + soft keep-out ring so artwork avoids holes)
    holes_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "hole-avoidance"})
    for hole in plan.routing.holes:
        hx, hy = mirror_x((hole.x, hole.y), w)
        # Keep-out halo
        ET.SubElement(
            holes_g,
            f"{{{SVG_NS}}}circle",
            {
                "cx": _fmt(hx),
                "cy": _fmt(hy),
                "r": _fmt(hole.diameter_mm / 2.0 + 1.1),
                "fill": "#FEE2E2",
                "fill-opacity": "0.55",
                "stroke": "#EF4444",
                "stroke-width": "0.22",
                "stroke-dasharray": "0.9,0.7",
            },
        )
        # Exact laser hole
        ET.SubElement(
            holes_g,
            f"{{{SVG_NS}}}circle",
            {
                "cx": _fmt(hx),
                "cy": _fmt(hy),
                "r": _fmt(hole.diameter_mm / 2.0),
                "fill": "#FFFFFF",
                "stroke": "#DC2626",
                "stroke-width": "0.3",
            },
        )

    # 4. Per-face 3D UP arrows and semantic region labels
    ann_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "orientation-guides"})
    for piece in plan.pieces:
        for face in piece.faces:
            m_verts = [mirror_x(p, w) for p in face.vertices_2d]
            poly = ShapelyPolygon(m_verts)
            if not poly.is_valid or poly.area < 1.0:
                continue
            center = polylabel(poly, tolerance=0.2)
            inradius = float(poly.boundary.distance(center))
            cx, cy = float(center.x), float(center.y)
            label = region_labels.get(face.face_id, "")
            is_hero = label == "★ FRONT"
            accent = "#D97706" if is_hero else "#6B7280"

            font_sz = min(3.2 if is_hero else 2.4, max(1.8, inradius * 0.28))
            up_vec = compute_face_up_vector_2d(plan, face, mirrored=True)
            if up_vec is not None and inradius >= 4.0:
                arrow_len = min(6.0, max(3.2, inradius * 0.48))
                sep = min(3.4, max(2.2, inradius * 0.28))
                # Place arrow slightly above label in page-Y so horizontal arrows never cross text
                _draw_up_arrow(ann_g, (cx, cy - sep * 0.75), up_vec, arrow_len, color=accent)
                label_x, label_y = cx, cy + sep * 0.85
            else:
                label_x, label_y = cx, cy
            lbl = ET.SubElement(
                ann_g,
                f"{{{SVG_NS}}}text",
                {
                    "x": _fmt(label_x),
                    "y": _fmt(label_y),
                    "font-size": _fmt(font_sz),
                    "font-family": "sans-serif",
                    "font-weight": "bold" if is_hero else "normal",
                    "text-anchor": "middle",
                    "dominant-baseline": "central",
                    "fill": accent,
                },
            )
            lbl.text = f"{label} #{face.face_id}" if label else f"#{face.face_id}"

    # 5. Registration crosshairs (mirrored to match cut.svg when sheet is flipped exterior-up)
    reg_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "align"})
    for t_label, pt_cut in registration_targets_cut(w, h, m):
        _draw_crosshair(reg_g, t_label, mirror_x(pt_cut, w))

    # 6. Header & 50 mm printer scale check bar
    meta_g = ET.SubElement(svg, f"{{{SVG_NS}}}g", {"id": "header-and-scale"})
    title = ET.SubElement(
        meta_g,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(m),
            "y": "6.5",
            "font-size": "4.0",
            "font-family": "sans-serif",
            "font-weight": "bold",
            "fill": "#111827",
        },
    )
    title.text = (
        f"stringfold Paint & Trace Guide (EXTERIOR UP — Mirrored 1:1): {plan.model_name}  |  "
        f"Print on plain A4 at 100% scale"
    )

    note = ET.SubElement(
        meta_g,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(m),
            "y": _fmt(h - 3.5),
            "font-size": "2.9",
            "font-family": "sans-serif",
            "fill": "#4B5563",
        },
    )
    note.text = (
        "Flip laser-cut cardstock EXTERIOR-UP and align edges & red holes to trace/paint  |  "
        "Arrows point 3D UP (+Z)  |  ★ FRONT = primary face  |  Faint tabs fold inside"
    )

    # 50 mm ruler verification bar at bottom-right margin
    bar_x1 = w - m
    bar_x0 = bar_x1 - 50.0
    bar_y = h - 4.2
    ET.SubElement(
        meta_g,
        f"{{{SVG_NS}}}line",
        {
            "x1": _fmt(bar_x0),
            "y1": _fmt(bar_y),
            "x2": _fmt(bar_x1),
            "y2": _fmt(bar_y),
            "stroke": "#111827",
            "stroke-width": "0.4",
        },
    )
    for tick_x in (bar_x0, bar_x0 + 25.0, bar_x1):
        ET.SubElement(
            meta_g,
            f"{{{SVG_NS}}}line",
            {
                "x1": _fmt(tick_x),
                "y1": _fmt(bar_y - 1.5),
                "x2": _fmt(tick_x),
                "y2": _fmt(bar_y + 1.5),
                "stroke": "#111827",
                "stroke-width": "0.4",
            },
        )
    scale_lbl = ET.SubElement(
        meta_g,
        f"{{{SVG_NS}}}text",
        {
            "x": _fmt(bar_x0 + 25.0),
            "y": _fmt(bar_y - 2.2),
            "font-size": "2.4",
            "font-family": "sans-serif",
            "text-anchor": "middle",
            "fill": "#111827",
        },
    )
    scale_lbl.text = "50 mm scale check (print at 100%)"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return out_path
