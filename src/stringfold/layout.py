"""M2/M4: Sheet layout, rotation optimization, bin packing, and auto-scaling onto A4/custom."""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import MultiPoint

from stringfold.config import BuildConfig
from stringfold.schema import (
    Edge2D,
    FabricationData,
    Face2D,
    Hole,
    LayoutResult,
    PieceTransform,
    Point2D,
    ReinforcementFlap,
    RoutingPlan,
    UnfoldedPiece,
    Washer,
)


def _rotate_pt(pt: Point2D, rad: float) -> Point2D:
    c, s = math.cos(rad), math.sin(rad)
    return (pt[0] * c - pt[1] * s, pt[0] * s + pt[1] * c)


def _transform_pt(pt: Point2D, rad: float, scale: float, tx: float, ty: float) -> Point2D:
    rx, ry = _rotate_pt(pt, rad)
    return (rx * scale + tx, ry * scale + ty)


def _piece_points(
    piece: UnfoldedPiece,
    flaps: list[ReinforcementFlap],
) -> list[Point2D]:
    pts: list[Point2D] = [pt for f in piece.faces for pt in f.vertices_2d]
    for fl in flaps:
        if fl.piece_id == piece.piece_id:
            pts.extend(fl.polygon)
    return pts


def _best_rotation_for_box(
    pts: list[Point2D],
    avail_w: float,
    avail_h: float,
) -> tuple[float, float, float, float, float]:
    """Return (angle_deg, minx, miny, width, height) maximizing fit inside (avail_w, avail_h)."""
    candidate_angles: list[float] = [float(a) for a in range(0, 180, 10)]

    # Include exact minimum-area rotated rectangle orientation
    if len(pts) >= 3:
        mrr = MultiPoint(pts).minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 2:
            dx = coords[1][0] - coords[0][0]
            dy = coords[1][1] - coords[0][1]
            base_deg = -math.degrees(math.atan2(dy, dx))
            candidate_angles.extend([base_deg, base_deg + 90.0])

    best_choice: tuple[float, float, float, float, float] | None = None
    best_key: tuple[float, float] = (-1.0, float("inf"))

    for deg in candidate_angles:
        rad = math.radians(deg)
        rpts = [_rotate_pt(p, rad) for p in pts]
        xs = [p[0] for p in rpts]
        ys = [p[1] for p in rpts]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        w = max(maxx - minx, 1e-6)
        h = max(maxy - miny, 1e-6)

        # Max uniform scale that fits inside available sheet box (capped at 1.0)
        fit_scale = min(1.0, avail_w / w, avail_h / h)
        area = w * h
        key = (round(fit_scale, 5), -area)
        if key > best_key:
            best_key = key
            best_choice = (deg, minx, miny, w, h)

    assert best_choice is not None
    return best_choice


def _apply_transform_to_piece(
    piece: UnfoldedPiece,
    rad: float,
    scale: float,
    tx: float,
    ty: float,
) -> UnfoldedPiece:
    new_faces = [
        Face2D(
            face_id=f.face_id,
            vertices_2d=[_transform_pt(p, rad, scale, tx, ty) for p in f.vertices_2d],
            vertex_3d_ids=list(f.vertex_3d_ids),
            parent_face_id=f.parent_face_id,
            hinge_edge_local=f.hinge_edge_local,
            depth=f.depth,
            region_id=f.region_id,
        )
        for f in piece.faces
    ]
    new_edges = [
        Edge2D(
            edge_id=e.edge_id,
            v3d_pair=e.v3d_pair,
            p0=_transform_pt(e.p0, rad, scale, tx, ty),
            p1=_transform_pt(e.p1, rad, scale, tx, ty),
            face_ids=list(e.face_ids),
            edge_type=e.edge_type,
            fold_direction=e.fold_direction,
            dihedral_angle_rad=e.dihedral_angle_rad,
        )
        for e in piece.edges
    ]
    return UnfoldedPiece(
        piece_id=piece.piece_id,
        root_face_id=piece.root_face_id,
        heuristic=piece.heuristic,
        faces=new_faces,
        edges=new_edges,
        total_area_mm2=piece.total_area_mm2 * (scale**2),
        region_count=piece.region_count,
    )


def _translate_washer(washer: Washer, new_cx: float, new_cy: float) -> Washer:
    dx = new_cx - washer.center[0]
    dy = new_cy - washer.center[1]
    return Washer(
        washer_id=washer.washer_id,
        hole_id=washer.hole_id,
        shape=washer.shape,
        center=(new_cx, new_cy),
        outer_diameter_mm=washer.outer_diameter_mm,
        inner_diameter_mm=washer.inner_diameter_mm,
        outer_polygon=[(p[0] + dx, p[1] + dy) for p in washer.outer_polygon],
    )


def layout_sheet(
    pieces: list[UnfoldedPiece],
    routing: RoutingPlan,
    fabrication: FabricationData,
    cfg: BuildConfig,
    mesh_height_mm: float,
) -> tuple[list[UnfoldedPiece], RoutingPlan, FabricationData, LayoutResult]:
    """Rotate, pack, and (if required) uniformly scale all nets & washers inside page margins."""
    margin = cfg.page_margin_mm
    avail_w = cfg.page_width_mm - 2.0 * margin
    avail_h = cfg.page_height_mm - 2.0 * margin
    if avail_w <= 10.0 or avail_h <= 10.0:
        raise ValueError("Page printable area is too small for the configured margin.")

    # Step 1: Find best orientation per piece and check if uniform downscaling is required
    orientations: dict[int, tuple[float, float, float, float, float]] = {}
    required_scale = 1.0
    for piece in pieces:
        pts = _piece_points(piece, fabrication.flaps)
        deg, minx, miny, w, h = _best_rotation_for_box(pts, avail_w, avail_h)
        orientations[piece.piece_id] = (deg, minx, miny, w, h)
        piece_fit = min(1.0, avail_w / w, avail_h / h)
        required_scale = min(required_scale, piece_fit)

    warnings: list[str] = []
    if required_scale < 0.999:
        # Leave a tiny 0.5% safety buffer for floating-point precision
        required_scale *= 0.995
        new_height = mesh_height_mm * required_scale
        warnings.append(
            f"Net exceeds {cfg.page} printable area ({avail_w:.0f}x{avail_h:.0f} mm); "
            f"auto-scaled by {required_scale:.3f}x to height {new_height:.1f} mm. "
            f"Use --page a3 or --page 50x70cm to keep {mesh_height_mm:.0f} mm."
        )
    else:
        required_scale = 1.0
        new_height = mesh_height_mm

    # Step 2: Shelf-pack pieces onto sheet(s)
    gap = 3.0
    sheet_idx = 0
    cursor_x = margin
    cursor_y = margin
    row_h = 0.0

    placed_pieces: list[UnfoldedPiece] = []
    transforms: list[PieceTransform] = []
    transform_map: dict[int, tuple[float, float, float]] = {}  # piece_id -> (rad, tx, ty)

    for piece in pieces:
        deg, minx, miny, w, h = orientations[piece.piece_id]
        sw = w * required_scale
        sh = h * required_scale

        if cursor_x + sw > cfg.page_width_mm - margin + 1e-6:
            cursor_x = margin
            cursor_y += row_h + gap
            row_h = 0.0
        if cursor_y + sh > cfg.page_height_mm - margin + 1e-6:
            sheet_idx += 1
            cursor_x = margin
            cursor_y = margin
            row_h = 0.0

        rad = math.radians(deg)
        tx = cursor_x - minx * required_scale
        ty = cursor_y - miny * required_scale

        placed_pieces.append(_apply_transform_to_piece(piece, rad, required_scale, tx, ty))
        transforms.append(
            PieceTransform(
                piece_id=piece.piece_id,
                sheet_index=sheet_idx,
                rotation_deg=deg,
                translate_x=tx,
                translate_y=ty,
            )
        )
        transform_map[piece.piece_id] = (rad, tx, ty)

        cursor_x += sw + gap
        row_h = max(row_h, sh)

    # Step 3: Transform holes and flaps identically to their parent piece
    new_holes: list[Hole] = []
    for h in routing.holes:
        rad, tx, ty = transform_map[h.piece_id]
        nx_, ny_ = _transform_pt((h.x, h.y), rad, required_scale, tx, ty)
        new_holes.append(
            Hole(
                hole_id=h.hole_id,
                piece_id=h.piece_id,
                face_id=h.face_id,
                x=nx_,
                y=ny_,
                diameter_mm=h.diameter_mm,  # keep physical hole diameter for string!
                vertex_3d_id=h.vertex_3d_id,
                min_edge_distance_mm=h.min_edge_distance_mm * required_scale,
                nearest_edge_id=h.nearest_edge_id,
                reinforcement=h.reinforcement,
            )
        )

    new_flaps: list[ReinforcementFlap] = []
    for fl in fabrication.flaps:
        rad, tx, ty = transform_map[fl.piece_id]
        new_flaps.append(
            ReinforcementFlap(
                flap_id=fl.flap_id,
                hole_id=fl.hole_id,
                piece_id=fl.piece_id,
                hinge_p0=_transform_pt(fl.hinge_p0, rad, required_scale, tx, ty),
                hinge_p1=_transform_pt(fl.hinge_p1, rad, required_scale, tx, ty),
                polygon=[_transform_pt(p, rad, required_scale, tx, ty) for p in fl.polygon],
                mirror_hole=_transform_pt(fl.mirror_hole, rad, required_scale, tx, ty),
                hole_diameter_mm=fl.hole_diameter_mm,
                edge_id=fl.edge_id,
            )
        )

    # Step 4: Pack standalone washers into remaining free space on the sheet(s)
    placed_washers: list[Washer] = []
    if fabrication.washers:
        w_gap = 2.0
        w_start_x = margin
        wx = w_start_x
        wy = cursor_y + row_h + gap
        w_row_h = 0.0

        # If starting below exceeds sheet height, try right side of the first row
        first_d = fabrication.washers[0].outer_diameter_mm
        if wy + first_d > cfg.page_height_mm - margin:
            if cursor_x + first_d <= cfg.page_width_mm - margin:
                w_start_x = cursor_x
                wx = w_start_x
                wy = margin
            else:
                sheet_idx += 1
                w_start_x = margin
                wx = w_start_x
                wy = margin

        for w in fabrication.washers:
            d = w.outer_diameter_mm
            if wx + d > cfg.page_width_mm - margin + 1e-6:
                wx = w_start_x
                wy += w_row_h + w_gap
                w_row_h = 0.0
            if wy + d > cfg.page_height_mm - margin + 1e-6:
                sheet_idx += 1
                w_start_x = margin
                wx = w_start_x
                wy = margin
                w_row_h = 0.0

            placed_washers.append(_translate_washer(w, wx + d / 2.0, wy + d / 2.0))
            wx += d + w_gap
            w_row_h = max(w_row_h, d)

    # Recompute per-string closed-loop lengths after layout_scale
    hole_by_id = {h.hole_id: h for h in new_holes}
    steps_by_string: dict[int, list] = {}
    for st in routing.steps:
        steps_by_string.setdefault(st.string_id, []).append(st)

    per_string_lengths: list[float] = []
    for sid in sorted(steps_by_string):
        grp = steps_by_string[sid]
        n_grp = len(grp)
        loop_len = 0.0
        if n_grp >= 2:
            for i in range(n_grp):
                ha = hole_by_id[grp[i].hole_id]
                hb = hole_by_id[grp[(i + 1) % n_grp].hole_id]
                loop_len += float(np.hypot(hb.x - ha.x, hb.y - ha.y))
        if n_grp >= 1:
            loop_len += 150.0  # grip tail allowance per string
        per_string_lengths.append(loop_len)

    est_len = float(sum(per_string_lengths))
    string_count = max(1, len(per_string_lengths))

    new_routing = RoutingPlan(
        mode=routing.mode,
        holes=new_holes,
        steps=list(routing.steps),
        estimated_string_length_mm=est_len,
        total_turn_angle_rad=routing.total_turn_angle_rad,
        exit_face_id=routing.exit_face_id,
        string_count=string_count,
        per_string_lengths_mm=per_string_lengths,
    )
    new_fab = FabricationData(
        flaps=new_flaps,
        washers=placed_washers,
        score_mode=fabrication.score_mode,
        cut_len_mm=fabrication.cut_len_mm,
        gap_len_mm=fabrication.gap_len_mm,
        paper_thickness_mm=fabrication.paper_thickness_mm,
        fold_inset_mm=fabrication.fold_inset_mm,
        engrave_dashed=fabrication.engrave_dashed,
    )
    layout_res = LayoutResult(
        page_name=cfg.page,
        page_width_mm=cfg.page_width_mm,
        page_height_mm=cfg.page_height_mm,
        margin_mm=margin,
        sheet_count=sheet_idx + 1,
        layout_scale=required_scale,
        final_height_mm=new_height,
        piece_transforms=transforms,
        warnings=warnings,
    )
    return placed_pieces, new_routing, new_fab, layout_res
