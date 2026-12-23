"""M4: Reinforcement flaps (with exact mirrored holes) and decorative standalone washers."""

from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon

from stringfold.config import BuildConfig
from stringfold.schema import (
    Edge2D,
    FabricationData,
    Point2D,
    ReinforcementFlap,
    RoutingPlan,
    UnfoldedPiece,
    Washer,
)


def _make_washer_polygon(
    shape: str,
    outer_d_mm: float,
    inner_d_mm: float,
) -> list[Point2D]:
    """Generate a centered 2D outer contour polygon for a washer ('circle', 'flower', 'star')."""
    r_out = outer_d_mm / 2.0
    # Guarantee solid ring wall around inner hole even in valleys
    r_min_safe = inner_d_mm / 2.0 + 0.9

    if shape == "circle":
        n = 32
        return [
            (r_out * math.cos(2.0 * math.pi * i / n), r_out * math.sin(2.0 * math.pi * i / n))
            for i in range(n)
        ]

    if shape == "flower":
        petals = 6
        samples = 48
        amp = min(0.16 * r_out, max(0.0, (r_out - r_min_safe) * 0.5))
        r_mid = r_out - amp
        return [
            (
                (r_mid + amp * math.cos(petals * 2.0 * math.pi * i / samples))
                * math.cos(2.0 * math.pi * i / samples),
                (r_mid + amp * math.cos(petals * 2.0 * math.pi * i / samples))
                * math.sin(2.0 * math.pi * i / samples),
            )
            for i in range(samples)
        ]

    if shape == "star":
        points = 5
        r_inner = max(r_min_safe, r_out * 0.62)
        verts: list[Point2D] = []
        for i in range(points * 2):
            ang = math.pi * i / points - math.pi / 2.0
            rad = r_out if i % 2 == 0 else r_inner
            verts.append((rad * math.cos(ang), rad * math.sin(ang)))
        return verts

    raise ValueError(f"Unsupported washer shape: {shape}")


def _try_build_flap(
    hole_x: float,
    hole_y: float,
    hole_d: float,
    edge: Edge2D,
    face_poly: ShapelyPolygon,
    all_face_polys: list[ShapelyPolygon],
    existing_flap_polys: list[ShapelyPolygon],
    flap_extra_mm: float,
    flap_id: int,
    hole_id: int,
    piece_id: int,
) -> tuple[ReinforcementFlap, ShapelyPolygon] | None:
    """Attempt to construct a non-overlapping chamfered fold-over flap on free cut edge `edge`."""
    if edge.edge_type != "cut":
        return None

    p0 = np.array(edge.p0, dtype=float)
    p1 = np.array(edge.p1, dtype=float)
    vec = p1 - p0
    edge_len = float(np.linalg.norm(vec))
    if edge_len < hole_d + 4.0:
        return None
    u = vec / edge_len

    h_pt = np.array([hole_x, hole_y], dtype=float)
    t = float(np.dot(h_pt - p0, u))
    foot = p0 + t * u
    diff = foot - h_pt
    d = float(np.linalg.norm(diff))
    if d < 0.5:
        return None

    # Outward unit normal across cut edge (from hole toward foot and outside face)
    n_out = diff / d
    probe_out = foot + 0.25 * n_out
    if face_poly.contains(Point(float(probe_out[0]), float(probe_out[1]))):
        return None

    # Exact mirrored hole across the hinge line
    mirror = foot + d * n_out

    # Hinge span along edge: centered on foot, leaving at least 0.4 mm from edge corners
    min_half_span = max(hole_d / 2.0 + 2.2, d * 0.75 + 1.5)
    t_start = max(0.4, t - min_half_span)
    t_end = min(edge_len - 0.4, t + min_half_span)
    if t_end - t_start < hole_d + 3.0:
        return None
    # Foot must sit well inside the hinge span so the mirrored hole has side paper margin
    if t < t_start + hole_d / 2.0 + 1.2 or t > t_end - hole_d / 2.0 - 1.2:
        return None

    # Spec formula: outward flap width = 2*d + flap_extra_mm (default 3.0 mm)
    flap_depth = 2.0 * d + flap_extra_mm
    chamfer = min(1.5, 0.18 * (t_end - t_start))

    a_pt = p0 + t_start * u
    b_pt = p0 + t_end * u
    c_pt = p0 + (t_end - chamfer) * u + flap_depth * n_out
    d_pt = p0 + (t_start + chamfer) * u + flap_depth * n_out

    poly_pts: list[Point2D] = [
        (float(a_pt[0]), float(a_pt[1])),
        (float(d_pt[0]), float(d_pt[1])),
        (float(c_pt[0]), float(c_pt[1])),
        (float(b_pt[0]), float(b_pt[1])),
    ]
    flap_poly = ShapelyPolygon(poly_pts)
    if not flap_poly.is_valid or flap_poly.area <= 1e-3:
        return None

    # Verify mirrored hole lies strictly inside flap with solid paper margin
    m_pt = Point(float(mirror[0]), float(mirror[1]))
    if not flap_poly.contains(m_pt) or flap_poly.boundary.distance(m_pt) < hole_d / 2.0 + 0.8:
        return None

    # Overlap check against all faces of the net
    for fp in all_face_polys:
        if flap_poly.intersects(fp) and flap_poly.intersection(fp).area > 1e-3:
            return None

    # Overlap check against already-placed flaps (include 0.3 mm kerf clearance)
    for efp in existing_flap_polys:
        if flap_poly.distance(efp) < 0.3:
            return None

    flap = ReinforcementFlap(
        flap_id=flap_id,
        hole_id=hole_id,
        piece_id=piece_id,
        hinge_p0=poly_pts[0],
        hinge_p1=poly_pts[3],
        polygon=poly_pts,
        mirror_hole=(float(mirror[0]), float(mirror[1])),
        hole_diameter_mm=hole_d,
        edge_id=edge.edge_id,
    )
    return flap, flap_poly


def build_fabrication(
    pieces: list[UnfoldedPiece],
    routing: RoutingPlan,
    cfg: BuildConfig,
) -> FabricationData:
    """Attach reinforcement flaps on free cut edges and generate washers for remaining holes."""
    piece_by_id = {p.piece_id: p for p in pieces}
    face_polys_by_piece: dict[int, dict[int, ShapelyPolygon]] = {}
    cut_edges_by_face: dict[tuple[int, int], list[Edge2D]] = {}
    for p in pieces:
        face_polys_by_piece[p.piece_id] = {
            f.face_id: ShapelyPolygon(f.vertices_2d) for f in p.faces
        }
        for e in p.edges:
            if e.edge_type == "cut":
                for fid in e.face_ids:
                    cut_edges_by_face.setdefault((p.piece_id, fid), []).append(e)

    flaps: list[ReinforcementFlap] = []
    washers: list[Washer] = []
    flap_polys_by_piece: dict[int, list[ShapelyPolygon]] = {p.piece_id: [] for p in pieces}

    for hole in routing.holes:
        hole.reinforcement = "none"
        piece = piece_by_id[hole.piece_id]
        all_face_polys = list(face_polys_by_piece[piece.piece_id].values())

        placed_flap = False
        if cfg.enable_flaps:
            # Try free cut edges of this face ordered by distance from the hole
            h_pt = Point(hole.x, hole.y)
            max_cut_dist = max(hole.min_edge_distance_mm * 1.4, cfg.edge_margin_mm + 2.5)
            candidate_edges = sorted(
                (
                    (float(LineString([e.p0, e.p1]).distance(h_pt)), e)
                    for e in cut_edges_by_face.get((piece.piece_id, hole.face_id), [])
                ),
                key=lambda item: item[0],
            )
            for dist_to_edge, cand_edge in candidate_edges:
                if dist_to_edge > max_cut_dist:
                    break
                res = _try_build_flap(
                    hole_x=hole.x,
                    hole_y=hole.y,
                    hole_d=hole.diameter_mm,
                    edge=cand_edge,
                    face_poly=face_polys_by_piece[piece.piece_id][hole.face_id],
                    all_face_polys=all_face_polys,
                    existing_flap_polys=flap_polys_by_piece[piece.piece_id],
                    flap_extra_mm=cfg.flap_extra_mm,
                    flap_id=len(flaps),
                    hole_id=hole.hole_id,
                    piece_id=piece.piece_id,
                )
                if res is not None:
                    flap, flap_poly = res
                    flaps.append(flap)
                    flap_polys_by_piece[piece.piece_id].append(flap_poly)
                    hole.reinforcement = "flap"
                    placed_flap = True
                    break

        if not placed_flap and cfg.enable_washers:
            outer_poly = _make_washer_polygon(
                shape=cfg.washer_shape,
                outer_d_mm=cfg.washer_outer_d_mm,
                inner_d_mm=hole.diameter_mm,
            )
            washers.append(
                Washer(
                    washer_id=len(washers),
                    hole_id=hole.hole_id,
                    shape=cfg.washer_shape,
                    center=(0.0, 0.0),
                    outer_diameter_mm=cfg.washer_outer_d_mm,
                    inner_diameter_mm=hole.diameter_mm,
                    outer_polygon=outer_poly,
                )
            )
            hole.reinforcement = "washer"

    return FabricationData(
        flaps=flaps,
        washers=washers,
        score_mode=cfg.score_mode,
        cut_len_mm=cfg.cut_len_mm,
        gap_len_mm=cfg.gap_len_mm,
        paper_thickness_mm=cfg.paper_thickness_mm,
        fold_inset_mm=cfg.fold_inset_mm,
        engrave_dashed=cfg.engrave_dashed,
    )
