"""M3: Pull-string hole placement and threading path planning (Mode A baseline)."""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import nearest_points

from stringfold.config import BuildConfig
from stringfold.schema import (
    Edge2D,
    Hole,
    Point2D,
    RoutingPlan,
    ThreadingStep,
    UnfoldedPiece,
)


def _trace_topological_boundary(
    piece: UnfoldedPiece,
) -> list[tuple[Point2D, int, int]]:
    """Trace the exact CW outer boundary of a connected unfolded net via half-edge traversal.

    Returns a cyclic list of `(point_2d, face_id, vertex_3d_id)` around the entire outer
    perimeter, immune to floating-point gaps or vertex pinch points.

    Convention from `unfold.py`: each Face2D lists vertices with interior on the RIGHT
    of directed edge `li -> (li + 1) % n`. Therefore walking cut edges keeps interior
    on the RIGHT (CW), so convex corners turn RIGHT (`cross(u_in, u_out) < 0`).
    """
    face_by_id = {f.face_id: f for f in piece.faces}
    fold_keys = {e.v3d_pair for e in piece.edges if e.edge_type == "fold"}

    # Map directed 3D edge (u, v) -> (face_id, local_edge_idx)
    directed_map: dict[tuple[int, int], tuple[int, int]] = {}
    cut_half_edges: list[tuple[int, int]] = []
    for f in piece.faces:
        n = len(f.vertex_3d_ids)
        for li in range(n):
            u = f.vertex_3d_ids[li]
            v = f.vertex_3d_ids[(li + 1) % n]
            directed_map[(u, v)] = (f.face_id, li)
            key = (min(u, v), max(u, v))
            if key not in fold_keys:
                cut_half_edges.append((f.face_id, li))

    if not cut_half_edges:
        return []

    cut_set = set(cut_half_edges)

    def next_cut_edge(fi: int, li: int) -> tuple[int, int]:
        """From the end vertex of cut edge (fi, li), step across any incident fold edges."""
        curr_fi = fi
        curr_face = face_by_id[curr_fi]
        curr_li = (li + 1) % len(curr_face.vertex_3d_ids)
        for _ in range(len(piece.faces) + 4):
            if (curr_fi, curr_li) in cut_set:
                return (curr_fi, curr_li)
            u = curr_face.vertex_3d_ids[curr_li]
            v = curr_face.vertex_3d_ids[(curr_li + 1) % len(curr_face.vertex_3d_ids)]
            # Step across the fold edge into the twin face
            twin = directed_map.get((v, u))
            if twin is None:
                break
            curr_fi, twin_li = twin
            curr_face = face_by_id[curr_fi]
            curr_li = (twin_li + 1) % len(curr_face.vertex_3d_ids)
        raise RuntimeError(f"Failed to advance topological boundary from face {fi}, edge {li}")

    # Trace all cycles (for a tree-unfolded topological disk there is exactly 1 full cycle)
    visited: set[tuple[int, int]] = set()
    best_loop: list[tuple[Point2D, int, int]] = []

    for start in cut_half_edges:
        if start in visited:
            continue
        loop: list[tuple[Point2D, int, int]] = []
        curr = start
        while curr not in visited:
            visited.add(curr)
            fi, li = curr
            f = face_by_id[fi]
            loop.append((f.vertices_2d[li], fi, f.vertex_3d_ids[li]))
            curr = next_cut_edge(fi, li)
        if len(loop) > len(best_loop):
            best_loop = loop

    return best_loop


def _nearest_edge_info(
    pt: Point2D,
    face_id: int,
    edges_by_face: dict[int, list[Edge2D]],
) -> tuple[float, int | None]:
    """Return (min_distance_mm, nearest_edge_id) among all edges of `face_id`."""
    p = Point(pt)
    best_dist = float("inf")
    best_eid: int | None = None
    for edge in edges_by_face.get(face_id, []):
        d = float(LineString([edge.p0, edge.p1]).distance(p))
        if d < best_dist:
            best_dist = d
            best_eid = edge.edge_id
    return best_dist, best_eid


def _place_hole_in_face(
    corner: Point2D,
    face_poly: ShapelyPolygon,
    edge_margin_mm: float,
) -> Point2D | None:
    """Place a hole as close to `corner` as possible while keeping >= edge_margin_mm to all edges.

    Inward buffering (`face_poly.buffer(-margin)`) solves acute-corner bisector offsets
    (`margin / sin(theta/2)`) AND respects nearby fold creases simultaneously.
    """
    safe = face_poly.buffer(-(edge_margin_mm + 0.02))
    if not safe.is_empty:
        _, target = nearest_points(Point(corner), safe)
        return (float(target.x), float(target.y))

    if face_poly.area > 1e-6:
        center = shapely.ops.polylabel(face_poly, tolerance=0.05)
        return (float(center.x), float(center.y))
    return None


def _compute_path_metrics(
    ordered_holes: list[Hole],
) -> tuple[float, float]:
    """Compute closed-loop perimeter string length (mm, incl. 150 mm tails) and total turn angle."""
    n = len(ordered_holes)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 150.0, 0.0

    length = 0.0
    for i in range(n):
        a = ordered_holes[i]
        b = ordered_holes[(i + 1) % n]
        length += math.hypot(b.x - a.x, b.y - a.y)

    turn_sum = 0.0
    if n >= 3:
        for i in range(n):
            p_prev = ordered_holes[(i - 1) % n]
            p_curr = ordered_holes[i]
            p_next = ordered_holes[(i + 1) % n]
            v1 = np.array([p_curr.x - p_prev.x, p_curr.y - p_prev.y], dtype=float)
            v2 = np.array([p_next.x - p_curr.x, p_next.y - p_curr.y], dtype=float)
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 1e-9 and n2 > 1e-9:
                cos_t = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                turn_sum += float(np.arccos(cos_t))

    return length + 150.0, turn_sum


def route_baseline(
    pieces: list[UnfoldedPiece],
    cfg: BuildConfig,
) -> RoutingPlan:
    """Mode A (baseline): perimeter convex-corner threading around each unfolded net."""
    all_holes: list[Hole] = []
    all_steps: list[ThreadingStep] = []
    next_hole_id = 0
    exit_face_id: int | None = pieces[0].root_face_id if pieces else None

    min_hole_spacing = max(cfg.hole_d_mm * 2.2, cfg.edge_margin_mm * 0.9)

    for piece in pieces:
        face_polys = {f.face_id: ShapelyPolygon(f.vertices_2d) for f in piece.faces}
        face_by_id = {f.face_id: f for f in piece.faces}
        edges_by_face: dict[int, list[Edge2D]] = {}
        for edge in piece.edges:
            for fid in edge.face_ids:
                edges_by_face.setdefault(fid, []).append(edge)

        boundary = _trace_topological_boundary(piece)
        m = len(boundary)
        piece_holes: list[Hole] = []

        for i in range(m):
            p_prev = boundary[(i - 1) % m][0]
            p_curr, face_id, v3d_id = boundary[i]
            p_next = boundary[(i + 1) % m][0]

            e_in = np.array([p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]], dtype=float)
            e_out = np.array([p_next[0] - p_curr[0], p_next[1] - p_curr[1]], dtype=float)
            l_in = float(np.linalg.norm(e_in))
            l_out = float(np.linalg.norm(e_out))
            if l_in < 1e-6 or l_out < 1e-6:
                continue
            u_in = e_in / l_in
            u_out = e_out / l_out

            # In CW boundary (interior on RIGHT), convex corners turn RIGHT (cross < 0)
            cross = float(u_in[0] * u_out[1] - u_in[1] * u_out[0])
            if cross >= -0.08:  # skip reflex corners and nearly-collinear ~180 deg points
                continue

            pos = _place_hole_in_face(p_curr, face_polys[face_id], cfg.edge_margin_mm)
            if pos is None:
                continue

            if any(math.hypot(pos[0] - h.x, pos[1] - h.y) < min_hole_spacing for h in piece_holes):
                continue

            min_dist, nearest_eid = _nearest_edge_info(pos, face_id, edges_by_face)
            piece_holes.append(
                Hole(
                    hole_id=next_hole_id,
                    piece_id=piece.piece_id,
                    face_id=face_id,
                    x=pos[0],
                    y=pos[1],
                    diameter_mm=cfg.hole_d_mm,
                    vertex_3d_id=v3d_id,
                    min_edge_distance_mm=min_dist,
                    nearest_edge_id=nearest_eid,
                )
            )
            next_hole_id += 1

        # Rotate cyclic order so threading starts & ends closest to the base (root) face
        if piece_holes:
            root_face = face_by_id[piece.root_face_id]
            root_cx = sum(p[0] for p in root_face.vertices_2d) / len(root_face.vertices_2d)
            root_cy = sum(p[1] for p in root_face.vertices_2d) / len(root_face.vertices_2d)

            start_idx = min(
                range(len(piece_holes)),
                key=lambda k: (
                    face_by_id[piece_holes[k].face_id].depth,
                    math.hypot(piece_holes[k].x - root_cx, piece_holes[k].y - root_cy),
                ),
            )
            piece_holes = piece_holes[start_idx:] + piece_holes[:start_idx]

            base_id = len(all_holes)
            for idx, h in enumerate(piece_holes):
                h.hole_id = base_id + idx
                side = (
                    cfg.string_side
                    if idx % 2 == 0
                    else ("convex" if cfg.string_side == "concave" else "concave")
                )
                all_steps.append(
                    ThreadingStep(
                        step_index=len(all_steps),
                        hole_id=h.hole_id,
                        entry_side=side,  # type: ignore[arg-type]
                    )
                )
            all_holes.extend(piece_holes)

    est_length, total_turn = _compute_path_metrics(all_holes)
    return RoutingPlan(
        mode="baseline",
        holes=all_holes,
        steps=all_steps,
        estimated_string_length_mm=est_length,
        total_turn_angle_rad=total_turn,
        exit_face_id=exit_face_id,
    )


def plan_routing(
    pieces: list[UnfoldedPiece],
    cfg: BuildConfig,
) -> RoutingPlan:
    """Dispatch routing according to `cfg.mode`."""
    if cfg.mode == "baseline":
        return route_baseline(pieces, cfg)
    raise NotImplementedError(
        "Mode 'pullupstructs' is scheduled for M5; use --mode baseline for now."
    )
