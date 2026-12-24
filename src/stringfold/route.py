"""M3 & M5: Pull-string hole placement and threading path planning (baseline + PullupStructs)."""

from __future__ import annotations

import dataclasses
import itertools
import math
from typing import Any

import networkx as nx
import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep

from stringfold.config import BuildConfig
from stringfold.schema import (
    Edge2D,
    Hole,
    Point2D,
    PolyMesh,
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


def _loop_pts_metrics(pts: list[Point2D]) -> tuple[float, float]:
    """Compute closed-loop length (mm, incl. 150 mm tails) and total 2D turn angle (rad)."""
    n = len(pts)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return 150.0, 0.0

    length = sum(
        math.hypot(pts[(i + 1) % n][0] - pts[i][0], pts[(i + 1) % n][1] - pts[i][1])
        for i in range(n)
    )
    turn_sum = 0.0
    if n >= 3:
        for i in range(n):
            p_prev, p_curr, p_next = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            n1 = math.hypot(v1x, v1y)
            n2 = math.hypot(v2x, v2y)
            if n1 > 1e-9 and n2 > 1e-9:
                cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                turn_sum += math.acos(cos_t)
    return length + 150.0, turn_sum


def _compute_path_metrics(
    ordered_holes: list[Hole],
) -> tuple[float, float]:
    """Compute closed-loop perimeter string length (mm, incl. 150 mm tails) and total turn angle."""
    return _loop_pts_metrics([(h.x, h.y) for h in ordered_holes])


def _compute_multi_path_metrics(
    holes: list[Hole],
    steps: list[ThreadingStep],
) -> tuple[float, float, int, list[float]]:
    """Compute total length, total turn angle, string count, and per-string lengths."""
    if not steps:
        return 0.0, 0.0, 1, []
    hole_by_id = {h.hole_id: h for h in holes}
    by_str: dict[int, list[ThreadingStep]] = {}
    for st in steps:
        by_str.setdefault(st.string_id, []).append(st)

    per_lengths: list[float] = []
    total_turn = 0.0
    for sid in sorted(by_str):
        pts = [(hole_by_id[s.hole_id].x, hole_by_id[s.hole_id].y) for s in by_str[sid]]
        l_mm, turn = _loop_pts_metrics(pts)
        per_lengths.append(l_mm)
        total_turn += turn
    return sum(per_lengths), total_turn, len(per_lengths), per_lengths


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
        string_count=1,
        per_string_lengths_mm=[est_length] if all_holes else [],
    )


def _rank_of_rows(rows: list[np.ndarray]) -> int:
    if not rows:
        return 0
    s = np.linalg.svd(np.vstack(rows), compute_uv=False)
    return int(np.sum(s > 1e-6))


def _solve_chain_tour(
    chains: list[list[tuple[int, int]]],
    get_transit: Any,
    chain_end_pts: dict[tuple[int, int], Point2D],
) -> list[tuple[int, int]]:
    """Order and orient vertex-join chains to minimize on-paper transit cost + turn angles."""
    m = len(chains)
    if m == 0:
        return []
    if m == 1:
        return [(0, 0)]

    def turn_penalty(p_prev: Point2D, p_curr: Point2D, p_next: Point2D) -> float:
        v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
        n1 = math.hypot(v1x, v1y)
        n2 = math.hypot(v2x, v2y)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
        return 6.0 * math.acos(cos_t)

    def tour_cost(tour: list[tuple[int, int]]) -> float:
        tot = 0.0
        for idx in range(m):
            c1, d1 = tour[idx]
            c2, d2 = tour[(idx + 1) % m]
            seq1 = chains[c1] if d1 == 0 else list(reversed(chains[c1]))
            seq2 = chains[c2] if d2 == 0 else list(reversed(chains[c2]))
            u = seq1[-1]
            v = seq2[0]
            _, t_cost = get_transit(u, v)
            tot += t_cost
            if len(seq1) >= 2:
                tot += turn_penalty(
                    chain_end_pts[seq1[-2]], chain_end_pts[u], chain_end_pts[v]
                )
            if len(seq2) >= 2:
                tot += turn_penalty(
                    chain_end_pts[u], chain_end_pts[v], chain_end_pts[seq2[1]]
                )
        return tot

    best_tour: list[tuple[int, int]] = []
    best_cost = float("inf")

    # For large chain counts (non-convex nets), sample diverse starts to stay fast
    if m <= 14:
        start_candidates = [(s_idx, s_dir) for s_idx in range(m) for s_dir in (0, 1)]
    else:
        step_s = max(1, m // 6)
        start_candidates = [(s_idx, 0) for s_idx in range(0, m, step_s)]

    for s_idx, s_dir in start_candidates:
            rem = set(range(m)) - {s_idx}
            tour = [(s_idx, s_dir)]
            while rem:
                pc, pd = tour[-1]
                pu = chains[pc][-1] if pd == 0 else chains[pc][0]
                nxt = min(
                    ((k, d_o) for k in rem for d_o in (0, 1)),
                    key=lambda kd: get_transit(
                        pu, chains[kd[0]][0] if kd[1] == 0 else chains[kd[0]][-1]
                    )[1],
                )
                tour.append(nxt)
                rem.remove(nxt[0])

            improved = True
            cur_c = tour_cost(tour)
            iters = 0
            max_iters = 40 if m > 14 else 200
            while improved and iters < max_iters:
                iters += 1
                improved = False
                # 1. Single-chain orientation flip
                for i in range(m):
                    cand = list(tour)
                    cand[i] = (cand[i][0], 1 - cand[i][1])
                    cc = tour_cost(cand)
                    if cc < cur_c - 1e-6:
                        tour, cur_c, improved = cand, cc, True
                # 2. 2-opt segment reversal
                for i in range(m):
                    for j in range(i + 2, m):
                        if i == 0 and j == m - 1:
                            continue
                        seg_rev = [(c, 1 - d) for c, d in reversed(tour[i + 1 : j + 1])]
                        cand = tour[: i + 1] + seg_rev + tour[j + 1 :]
                        cc = tour_cost(cand)
                        if cc < cur_c - 1e-6:
                            tour, cur_c, improved = cand, cc, True
                # 3. Or-opt single-chain relocation
                for i in range(m):
                    item = tour[i]
                    rest = tour[:i] + tour[i + 1 :]
                    for pos in range(len(rest) + 1):
                        if pos == i:
                            continue
                        for d_o in (0, 1):
                            cand = rest[:pos] + [(item[0], d_o)] + rest[pos:]
                            cc = tour_cost(cand)
                            if cc < cur_c - 1e-6:
                                tour, cur_c, improved = cand, cc, True
                                break
                        if improved:
                            break
                    if improved:
                        break
            if cur_c < best_cost:
                best_cost = cur_c
                best_tour = tour
    return best_tour


def _rodrigues_3d(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """3x3 Rodrigues rotation matrix around unit axis `axis` by `angle_rad`."""
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    k_mat = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
    return np.eye(3, dtype=float) + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _midfold_hinge_torques(
    piece: UnfoldedPiece,
    holes: list[Hole],
    steps: list[ThreadingStep],
    *,
    fold_frac: float = 0.5,
    paper_thickness_mm: float = 0.3,
) -> dict[int, float]:
    """Compute exact analytical generalized string torque `-dL/dtheta` at `fold_frac * target`."""
    faces = {f.face_id: f for f in piece.faces}
    root = piece.root_face_id
    non_root = [f.face_id for f in piece.faces if f.face_id != root]
    torques = {fid: 0.0 for fid in non_root}
    if not steps:
        return torques

    fold_map = {frozenset(e.face_ids): e for e in piece.edges if e.edge_type == "fold"}
    order = sorted(faces.keys(), key=lambda fid: (faces[fid].depth, fid))
    rot: dict[int, np.ndarray] = {root: np.eye(3, dtype=float)}
    trn: dict[int, np.ndarray] = {root: np.zeros(3, dtype=float)}
    hinge_world: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    ancestors_map: dict[int, list[int]] = {root: []}

    for fid in order:
        if fid == root:
            continue
        f = faces[fid]
        pfid = f.parent_face_id
        assert pfid is not None
        pf = faces[pfid]
        ancestors_map[fid] = [fid] + ancestors_map[pfid]
        f_dir = {
            (f.vertex_3d_ids[k], f.vertex_3d_ids[(k + 1) % len(f.vertex_3d_ids)])
            for k in range(len(f.vertex_3d_ids))
        }
        pa0 = pb0 = np.zeros(3, dtype=float)
        for k in range(len(pf.vertex_3d_ids)):
            u_, v_ = pf.vertex_3d_ids[k], pf.vertex_3d_ids[(k + 1) % len(pf.vertex_3d_ids)]
            if (v_, u_) in f_dir:
                pa0 = np.array([pf.vertices_2d[k][0], pf.vertices_2d[k][1], 0.0])
                pb0 = np.array(
                    [
                        pf.vertices_2d[(k + 1) % len(pf.vertex_3d_ids)][0],
                        pf.vertices_2d[(k + 1) % len(pf.vertex_3d_ids)][1],
                        0.0,
                    ]
                )
                break
        pa_w = rot[pfid] @ pa0 + trn[pfid]
        pb_w = rot[pfid] @ pb0 + trn[pfid]
        ax_w = pb_w - pa_w
        ax_w = ax_w / max(float(np.linalg.norm(ax_w)), 1e-12)
        hinge_world[fid] = (pa_w, ax_w)

        e_inf = fold_map[frozenset((fid, pfid))]
        ang = fold_frac * e_inf.dihedral_angle_rad * (
            -1.0 if e_inf.fold_direction == "mountain" else 1.0
        )
        dr = _rodrigues_3d(ax_w, ang)
        rot[fid] = dr @ rot[pfid]
        trn[fid] = pa_w + dr @ (trn[pfid] - pa_w)

    hole_by_id = {h.hole_id: h for h in holes}
    half_t = 0.5 * paper_thickness_mm
    by_str: dict[int, list[ThreadingStep]] = {}
    for st in steps:
        by_str.setdefault(st.string_id, []).append(st)

    for grp in by_str.values():
        n = len(grp)
        if n < 2:
            continue
        for i in range(n):
            st_a, st_b = grp[i], grp[(i + 1) % n]
            ha, hb = hole_by_id[st_a.hole_id], hole_by_id[st_b.hole_id]
            fa, fb = ha.face_id, hb.face_id
            z_sign = 1.0 if st_a.entry_side == "convex" else -1.0
            na_in = rot[fa][:, 2]
            nb_in = rot[fb][:, 2]
            pa = rot[fa] @ np.array([ha.x, ha.y, 0.0]) + trn[fa] + (z_sign * half_t) * na_in
            pb = rot[fb] @ np.array([hb.x, hb.y, 0.0]) + trn[fb] + (z_sign * half_t) * nb_in
            diff = pb - pa
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                continue
            u = diff / dist
            for anc in ancestors_map[fb]:
                o, ax = hinge_world[anc]
                torques[anc] -= float(np.dot(u, np.cross(ax, pb - o)))
            for anc in ancestors_map[fa]:
                o, ax = hinge_world[anc]
                torques[anc] += float(np.dot(u, np.cross(ax, pa - o)))

    return torques


def _route_piece_nonconvex_islands(
    piece: UnfoldedPiece,
    mesh: PolyMesh,
    cfg: BuildConfig,
    base_hole_id: int,
    base_step_idx: int,
    base_string_id: int = 0,
) -> tuple[list[Hole], list[ThreadingStep], int]:
    """Route a non-convex single-sheet net with zero mountain-hinge cross-inversion.

    Partitions the unfolding spanning tree into pure-valley convex sub-shell islands
    (connected components with mountain fold edges removed):
      1. Routes each multi-face pure-valley island strictly within its own faces so
         interior valley loops exert identically zero torque on every mountain hinge.
      2. Adds interior (`+Z`) valley pinch stitches across any valley hinge lacking
         strong positive closing torque (e.g., leaf faces or cut-less strips).
      3. Adds exterior (`-Z`) mountain pinch stitches across every mountain hinge so
         reflex creases close cleanly outward without opposing any valley hinge.
    """
    faces_by_id = {f.face_id: f for f in piece.faces}
    face_polys = {f.face_id: ShapelyPolygon(f.vertices_2d) for f in piece.faces}
    net_poly = unary_union([fp.buffer(1e-3) for fp in face_polys.values()]).buffer(0)
    edges_by_face: dict[int, list[Edge2D]] = {}
    for edge in piece.edges:
        for fid in edge.face_ids:
            edges_by_face.setdefault(fid, []).append(edge)

    val_tree = nx.Graph()
    val_tree.add_nodes_from(faces_by_id.keys())
    mnt_edges: list[Edge2D] = []
    fold_by_pair: dict[frozenset[int], Edge2D] = {}
    for edge in piece.edges:
        if edge.edge_type != "fold" or len(edge.face_ids) != 2:
            continue
        fold_by_pair[frozenset(edge.face_ids)] = edge
        if edge.fold_direction == "mountain":
            mnt_edges.append(edge)
        else:
            val_tree.add_edge(edge.face_ids[0], edge.face_ids[1])

    islands = sorted(
        (sorted(comp) for comp in nx.connected_components(val_tree)),
        key=lambda comp: (-len(comp), comp[0]),
    )

    piece_holes: list[Hole] = []
    piece_steps: list[ThreadingStep] = []
    total_strings = 0

    for fids in islands:
        if len(fids) < 2:
            continue
        fset = set(fids)
        isl_root = min(fids, key=lambda fid: (faces_by_id[fid].depth, fid))
        root_depth = faces_by_id[isl_root].depth
        sub_faces = [
            dataclasses.replace(
                faces_by_id[fid],
                parent_face_id=(
                    faces_by_id[fid].parent_face_id
                    if faces_by_id[fid].parent_face_id in fset
                    else None
                ),
                depth=faces_by_id[fid].depth - root_depth,
            )
            for fid in fids
        ]
        sub_edges: list[Edge2D] = []
        sub_eid = 0
        for edge in piece.edges:
            in_f = [fid for fid in edge.face_ids if fid in fset]
            if not in_f:
                continue
            if len(in_f) == 2 and edge.edge_type == "fold":
                sub_edges.append(dataclasses.replace(edge, edge_id=sub_eid))
                sub_eid += 1
            else:
                for fid in in_f:
                    sub_edges.append(
                        dataclasses.replace(
                            edge,
                            edge_id=sub_eid,
                            face_ids=[fid],
                            edge_type="cut",
                            fold_direction="none",
                            dihedral_angle_rad=0.0,
                        )
                    )
                    sub_eid += 1

        sub_piece = UnfoldedPiece(
            piece_id=piece.piece_id,
            root_face_id=isl_root,
            heuristic=piece.heuristic,
            faces=sub_faces,
            edges=sub_edges,
            total_area_mm2=sum(face_polys[fid].area for fid in fids),
            region_count=1,
        )
        # Keep small/medium convex islands on one clean loop; allow auto-splitting huge ones
        sub_cfg = dataclasses.replace(cfg, num_strings=1) if len(fids) <= 24 else cfg
        p_holes, p_steps, n_strs = _route_piece_pullupstructs(
            piece=sub_piece,
            mesh=mesh,
            cfg=sub_cfg,
            base_hole_id=base_hole_id + len(piece_holes),
            base_step_idx=base_step_idx + len(piece_steps),
            base_string_id=base_string_id + total_strings,
            full_face_polys=face_polys,
        )
        piece_holes.extend(p_holes)
        piece_steps.extend(p_steps)
        total_strings += n_strs

    existing_pts: list[Point2D] = [(h.x, h.y) for h in piece_holes]

    def _pick_crease_hole(
        fid: int,
        crease_p0: Point2D,
        crease_p1: Point2D,
        other_pt: Point2D | None = None,
    ) -> Point2D:
        fp = face_polys[fid]
        crease_line = LineString([crease_p0, crease_p1])
        pl = shapely.ops.polylabel(fp, tolerance=0.15)
        pl_pt = (float(pl.x), float(pl.y))
        cmid = (0.5 * (crease_p0[0] + crease_p1[0]), 0.5 * (crease_p0[1] + crease_p1[1]))

        # Unit normal pointing from crease midpoint into face `fid`
        dx = crease_p1[0] - crease_p0[0]
        dy = crease_p1[1] - crease_p0[1]
        elen = math.hypot(dx, dy)
        nx_u, ny_u = (-dy / max(elen, 1e-9), dx / max(elen, 1e-9))
        if (pl_pt[0] - cmid[0]) * nx_u + (pl_pt[1] - cmid[1]) * ny_u < 0.0:
            nx_u, ny_u = -nx_u, -ny_u

        target_lever = min(7.0, max(3.5, cfg.edge_margin_mm * 1.8))
        cands_pt: list[Point2D] = [pl_pt]
        # Candidate grid perpendicular to the crease near its midpoint (short, tidy stitch)
        for s_frac in (0.5, 0.35, 0.65, 0.25, 0.75):
            bx = crease_p0[0] + s_frac * dx
            by = crease_p0[1] + s_frac * dy
            for off in (
                cfg.edge_margin_mm * 1.05,
                target_lever * 0.75,
                target_lever,
                target_lever * 1.35,
                cfg.hole_d_mm * 1.4,
            ):
                cands_pt.append((bx + off * nx_u, by + off * ny_u))
        for frac in (0.25, 0.5, 0.75):
            cands_pt.append(
                (pl_pt[0] + frac * (cmid[0] - pl_pt[0]), pl_pt[1] + frac * (cmid[1] - pl_pt[1]))
            )
        for vx, vy in faces_by_id[fid].vertices_2d:
            hp = _place_hole_in_face((vx, vy), fp, cfg.edge_margin_mm)
            if hp is not None:
                cands_pt.append(hp)

        for sp_mult, bd_mult in ((1.5, 0.7), (1.15, 0.5), (0.0, 0.35)):
            best_pt: tuple[float, Point2D] | None = None
            for pt in cands_pt:
                p_obj = Point(pt)
                if not fp.contains(p_obj):
                    continue
                bdist = float(fp.boundary.distance(p_obj))
                if bdist < cfg.hole_d_mm * bd_mult:
                    continue
                if sp_mult > 0.0 and any(
                    math.hypot(pt[0] - q[0], pt[1] - q[1]) < cfg.hole_d_mm * sp_mult
                    for q in existing_pts
                ):
                    continue
                if (
                    other_pt is not None
                    and LineString([other_pt, pt]).difference(net_poly).length > 0.05
                ):
                    continue
                lever = float(crease_line.distance(p_obj))
                # Prefer clean margin, compact target lever arm (~5-7 mm), and short stitch span
                span_pen = (
                    0.35 * math.hypot(pt[0] - other_pt[0], pt[1] - other_pt[1])
                    if other_pt is not None
                    else 0.25 * math.hypot(pt[0] - cmid[0], pt[1] - cmid[1])
                )
                score = (
                    min(bdist, cfg.edge_margin_mm) * 2.0
                    - abs(lever - target_lever) * 1.4
                    - span_pen
                )
                if best_pt is None or score > best_pt[0]:
                    best_pt = (score, pt)
            if best_pt is not None:
                return best_pt[1]
        return pl_pt

    def _add_crease_pinch(edge: Edge2D, entry_side: str) -> None:
        nonlocal total_strings
        if edge.dihedral_angle_rad < math.radians(1.5) or len(edge.face_ids) != 2:
            return
        fa, fb = edge.face_ids[0], edge.face_ids[1]
        pa = _pick_crease_hole(fa, edge.p0, edge.p1)
        pb = _pick_crease_hole(fb, edge.p0, edge.p1, other_pt=pa)
        existing_pts.extend([pa, pb])
        sid = base_string_id + total_strings
        for fid, pt in ((fa, pa), (fb, pb)):
            dist_e, eid = _nearest_edge_info(pt, fid, edges_by_face)
            hole = Hole(
                hole_id=base_hole_id + len(piece_holes),
                piece_id=piece.piece_id,
                face_id=fid,
                x=pt[0],
                y=pt[1],
                diameter_mm=cfg.hole_d_mm,
                vertex_3d_id=None,
                min_edge_distance_mm=dist_e,
                nearest_edge_id=eid,
            )
            piece_holes.append(hole)
            piece_steps.append(
                ThreadingStep(
                    step_index=base_step_idx + len(piece_steps),
                    hole_id=hole.hole_id,
                    entry_side=entry_side,  # type: ignore[arg-type]
                    string_id=sid,
                )
            )
        total_strings += 1

    # Add interior (+Z) valley pinch stitches for any unactuated/weak valley fold
    torques = _midfold_hinge_torques(piece, piece_holes, piece_steps)
    for fid in sorted(torques):
        pfid = faces_by_id[fid].parent_face_id
        if pfid is None:
            continue
        edge = fold_by_pair.get(frozenset((fid, pfid)))
        if edge is None or edge.fold_direction == "mountain":
            continue
        if torques[fid] < 0.8:
            _add_crease_pinch(edge, "convex")

    # Add exterior (-Z) mountain pinch stitches across every mountain hinge
    for edge in mnt_edges:
        _add_crease_pinch(edge, "concave")

    return piece_holes, piece_steps, total_strings


def _route_piece_pullupstructs(
    piece: UnfoldedPiece,
    mesh: PolyMesh,
    cfg: BuildConfig,
    base_hole_id: int,
    base_step_idx: int,
    base_string_id: int = 0,
    full_face_polys: dict[int, ShapelyPolygon] | None = None,
) -> tuple[list[Hole], list[ThreadingStep], int]:
    """Plan topology-aware, 3D-rigid pull-string routing for a single unfolded piece.

    Guarantees two core physical invariants:
      1. Every cross-gap segment (leaving the 2D paper net) connects two 2D copies of the
         EXACT SAME 3D vertex (`v3d_a == v3d_b`) so tension never pulls unrelated vertices
         together.
      2. Every transit segment between different 3D vertices stays strictly inside the
         unfolded 2D net (via on-paper visibility-graph routing and safe relay holes when
         needed), and any over-paper join runs on the concave (inside) face of the sheet.
    """
    if any(e.edge_type == "fold" and e.fold_direction == "mountain" for e in piece.edges):
        return _route_piece_nonconvex_islands(
            piece=piece,
            mesh=mesh,
            cfg=cfg,
            base_hole_id=base_hole_id,
            base_step_idx=base_step_idx,
            base_string_id=base_string_id,
        )
    verts3 = np.asarray(mesh.vertices, dtype=float)
    min_spacing = max(cfg.hole_d_mm * 2.2, cfg.edge_margin_mm * 0.9)

    faces = {f.face_id: f for f in piece.faces}
    face_polys = {f.face_id: ShapelyPolygon(f.vertices_2d) for f in piece.faces}
    # Slight per-face buffer avoids floating-point seam dropouts during GEOS union
    net_poly = unary_union([fp.buffer(1e-3) for fp in face_polys.values()])
    all_sheet_polys = full_face_polys if full_face_polys is not None else face_polys
    full_sheet_poly = (
        unary_union([fp.buffer(1e-3) for fp in all_sheet_polys.values()])
        if full_face_polys is not None
        else net_poly
    )
    net_poly_strict = full_sheet_poly.buffer(-0.2)

    valley_fold_lines = [
        LineString([e.p0, e.p1])
        for e in piece.edges
        if e.edge_type == "fold" and e.fold_direction != "mountain"
    ]
    mountain_fold_edges = [
        e for e in piece.edges if e.edge_type == "fold" and e.fold_direction == "mountain"
    ]
    mountain_fold_lines = [LineString([e.p0, e.p1]) for e in mountain_fold_edges]

    # Connected components of the fold tree with mountain hinges removed (100%-valley islands)
    valley_tree = nx.Graph()
    valley_tree.add_nodes_from(faces.keys())
    for e in piece.edges:
        if e.edge_type == "fold" and e.fold_direction != "mountain" and len(e.face_ids) == 2:
            valley_tree.add_edge(e.face_ids[0], e.face_ids[1])
    valley_island: dict[int, int] = {}
    for isl_id, comp in enumerate(nx.connected_components(valley_tree)):
        for fid in comp:
            valley_island[fid] = isl_id

    cut_faces = {fid for e in piece.edges if e.edge_type == "cut" for fid in e.face_ids}
    edges_by_face: dict[int, list[Edge2D]] = {}
    for edge in piece.edges:
        for fid in edge.face_ids:
            edges_by_face.setdefault(fid, []).append(edge)

    # 1. Group 2D face corners into coincident 2D vertex clusters per 3D vertex
    clusters_by_v: dict[int, list[dict[str, Any]]] = {}
    face_v_to_cluster: dict[tuple[int, int], tuple[int, int]] = {}
    for f in piece.faces:
        for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True):
            lst = clusters_by_v.setdefault(vid, [])
            for idx, cl in enumerate(lst):
                if math.hypot(cl["pt"][0] - pt[0], cl["pt"][1] - pt[1]) < 1e-3:
                    cl["faces"].append(f.face_id)
                    face_v_to_cluster[(f.face_id, vid)] = (vid, idx)
                    break
            else:
                idx = len(lst)
                lst.append({"pt": (float(pt[0]), float(pt[1])), "faces": [f.face_id], "v3d": vid})
                face_v_to_cluster[(f.face_id, vid)] = (vid, idx)

    all_clusters: dict[tuple[int, int], dict[str, Any]] = {}
    for vid, cls in clusters_by_v.items():
        for idx, cl in enumerate(cls):
            cid = (vid, idx)
            cl["id"] = cid
            best_choice: tuple[tuple[int, float], int, Point2D] | None = None
            for fid in cl["faces"]:
                pos = _place_hole_in_face(cl["pt"], face_polys[fid], cfg.edge_margin_mm)
                if pos is None:
                    continue
                dist = math.hypot(pos[0] - cl["pt"][0], pos[1] - cl["pt"][1])
                key = (0 if fid in cut_faces else 1, dist)
                if best_choice is None or key < best_choice[0]:
                    best_choice = (key, fid, pos)
            if best_choice is None:
                continue
            cl["face_id"] = best_choice[1]
            cl["hole_pos"] = best_choice[2]
            all_clusters[cid] = cl

    # 1b. Enumerate all 3D cut edges so every cut seam gets pinned (vertex cover of primal cut tree)
    cut_edges_map: dict[tuple[int, int], list[int]] = {}
    for edge in piece.edges:
        if edge.edge_type == "cut":
            cut_edges_map.setdefault(edge.v3d_pair, []).append(edge.face_ids[0])

    cut_reqs: list[dict[str, Any]] = []
    for (u, v), fids in sorted(cut_edges_map.items()):
        if len(fids) != 2:
            continue
        fa, fb = fids[0], fids[1]
        cu_a, cu_b = face_v_to_cluster[(fa, u)], face_v_to_cluster[(fb, u)]
        cv_a, cv_b = face_v_to_cluster[(fa, v)], face_v_to_cluster[(fb, v)]
        cut_reqs.append(
            {
                "edge": (u, v),
                "u_pair": (cu_a, cu_b),
                "v_pair": (cv_a, cv_b),
                "u_fused": cu_a == cu_b,
                "v_fused": cv_a == cv_b,
            }
        )

    def is_cut_covered(req: dict[str, Any], jg: nx.Graph) -> bool:
        if req["u_fused"] or req["v_fused"]:
            return True
        ua, ub = req["u_pair"]
        va, vb = req["v_pair"]
        if jg.has_node(ua) and jg.has_node(ub) and nx.has_path(jg, ua, ub):
            return True
        return bool(jg.has_node(va) and jg.has_node(vb) and nx.has_path(jg, va, vb))

    def uncovered_cuts(jg: nx.Graph) -> list[dict[str, Any]]:
        return [r for r in cut_reqs if not is_cut_covered(r, jg)]

    # 2. Exact 3D hinge-mechanism velocity Jacobian (1 rotational DOF per non-root face)
    root = piece.root_face_id
    non_root = sorted(fid for fid in faces if fid != root)
    dof_idx = {fid: i for i, fid in enumerate(non_root)}
    hinge_info: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fid in non_root:
        f = faces[fid]
        pf = faces[f.parent_face_id]  # type: ignore[index]
        shared = list(set(f.vertex_3d_ids) & set(pf.vertex_3d_ids))
        p0 = verts3[shared[0]]
        axis = verts3[shared[1]] - p0
        axis = axis / float(np.linalg.norm(axis))
        hinge_info[fid] = (p0, axis)

    def ancestors(fid: int) -> list[int]:
        chain: list[int] = []
        cur = fid
        while cur != root:
            chain.append(cur)
            cur = faces[cur].parent_face_id  # type: ignore[assignment]
        return chain

    def vel_row(fid: int, vid: int) -> np.ndarray:
        J = np.zeros((3, len(non_root)), dtype=float)
        pos = verts3[vid]
        for anc in ancestors(fid):
            p0, axis = hinge_info[anc]
            J[:, dof_idx[anc]] = np.cross(axis, pos - p0)
        return J

    # Precompute mountain-hinge actuation sensitivity at a lightly folded state (25% target)
    # so Phase 1/2 join selection avoids picking valley joins that invert mountain hinges.
    mnt_face_set = {
        fid
        for fid in non_root
        if any(
            e.edge_type == "fold"
            and e.fold_direction == "mountain"
            and set(e.face_ids) == {fid, faces[fid].parent_face_id}
            for e in piece.edges
        )
    }
    mnt_hinge_world: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    hole_pos_mid: dict[tuple[int, int], np.ndarray] = {}
    if mnt_face_set:
        def _rod(ax: np.ndarray, ang: float) -> np.ndarray:
            c_, s_ = math.cos(ang), math.sin(ang)
            kx, ky, kz = float(ax[0]), float(ax[1]), float(ax[2])
            km = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=float)
            return np.eye(3, dtype=float) + s_ * km + (1.0 - c_) * (km @ km)

        fold_map = {
            frozenset(e.face_ids): e for e in piece.edges if e.edge_type == "fold"
        }
        bfs_order = sorted(faces.keys(), key=lambda fid: (faces[fid].depth, fid))
        rot_m: dict[int, np.ndarray] = {root: np.eye(3, dtype=float)}
        trn_m: dict[int, np.ndarray] = {root: np.zeros(3, dtype=float)}
        for fid in bfs_order:
            if fid == root:
                continue
            f = faces[fid]
            pfid = f.parent_face_id
            assert pfid is not None
            pf = faces[pfid]
            f_dir = {
                (f.vertex_3d_ids[k], f.vertex_3d_ids[(k + 1) % len(f.vertex_3d_ids)])
                for k in range(len(f.vertex_3d_ids))
            }
            pa0 = pb0 = np.zeros(3, dtype=float)
            for k in range(len(pf.vertex_3d_ids)):
                u_, v_ = pf.vertex_3d_ids[k], pf.vertex_3d_ids[(k + 1) % len(pf.vertex_3d_ids)]
                if (v_, u_) in f_dir:
                    pa0 = np.array([pf.vertices_2d[k][0], pf.vertices_2d[k][1], 0.0])
                    pb0 = np.array(
                        [
                            pf.vertices_2d[(k + 1) % len(pf.vertex_3d_ids)][0],
                            pf.vertices_2d[(k + 1) % len(pf.vertex_3d_ids)][1],
                            0.0,
                        ]
                    )
                    break
            pa_w = rot_m[pfid] @ pa0 + trn_m[pfid]
            pb_w = rot_m[pfid] @ pb0 + trn_m[pfid]
            ax_w = pb_w - pa_w
            ax_w = ax_w / max(float(np.linalg.norm(ax_w)), 1e-12)
            if fid in mnt_face_set:
                mnt_hinge_world[fid] = (pa_w, ax_w)
            e_inf = fold_map[frozenset((fid, pfid))]
            ang_m = 0.25 * e_inf.dihedral_angle_rad * (
                -1.0 if e_inf.fold_direction == "mountain" else 1.0
            )
            dr = _rod(ax_w, ang_m)
            rot_m[fid] = dr @ rot_m[pfid]
            trn_m[fid] = pa_w + dr @ (trn_m[pfid] - pa_w)

        for cid, cl in all_clusters.items():
            fid = cl["face_id"]
            hp = cl["hole_pos"]
            p0 = np.array([hp[0], hp[1], 0.0], dtype=float)
            hole_pos_mid[cid] = rot_m[fid] @ p0 + trn_m[fid]

    # 3. Enumerate candidate same-3D-vertex join pairs
    cands: list[dict[str, Any]] = []
    for vid, cls in sorted(clusters_by_v.items()):
        valid_cls = [cl for cl in cls if cl["id"] in all_clusters]
        if len(valid_cls) < 2:
            continue
        is_hub = 1 if len(valid_cls) >= 3 else 0
        for i in range(len(valid_cls)):
            for j in range(i + 1, len(valid_cls)):
                ca, cb = valid_cls[i], valid_cls[j]
                seg_corner = LineString([ca["pt"], cb["pt"]])
                over_corner = float(seg_corner.intersection(net_poly_strict).length)

                incident_faces = set(ca["faces"]) | set(cb["faces"])
                other_fps = [
                    fp.buffer(1e-3)
                    for fid, fp in all_sheet_polys.items()
                    if fid not in incident_faces
                ]
                seg_hole = LineString([ca["hole_pos"], cb["hole_pos"]])
                if other_fps:
                    other_u = unary_union(other_fps).buffer(-0.2)
                    over_hole = float(seg_hole.intersection(other_u).length)
                else:
                    over_hole = 0.0

                d2 = math.hypot(
                    cb["hole_pos"][0] - ca["hole_pos"][0],
                    cb["hole_pos"][1] - ca["hole_pos"][1],
                )
                row = vel_row(cb["faces"][0], vid) - vel_row(ca["faces"][0], vid)
                outer_ends = (1 if len(ca["faces"]) == 1 else 0) + (
                    1 if len(cb["faces"]) == 1 else 0
                )

                bad_mnt_torque = 0.0
                if mnt_hinge_world:
                    pa_m = hole_pos_mid[ca["id"]]
                    pb_m = hole_pos_mid[cb["id"]]
                    diff_m = pb_m - pa_m
                    dist_m = float(np.linalg.norm(diff_m))
                    if dist_m > 1e-5:
                        u_m = diff_m / dist_m
                        anc_a = set(ancestors(ca["face_id"]))
                        anc_b = set(ancestors(cb["face_id"]))
                        for m_fid in (anc_a ^ anc_b) & mnt_face_set:
                            o_w, ax_w = mnt_hinge_world[m_fid]
                            if m_fid in anc_b:
                                dldth = float(np.dot(u_m, np.cross(ax_w, pb_m - o_w)))
                            else:
                                dldth = -float(np.dot(u_m, np.cross(ax_w, pa_m - o_w)))
                            tau_m = -dldth
                            if tau_m > 0.25:
                                bad_mnt_torque += tau_m

                cands.append(
                    {
                        "vid": vid,
                        "ca": ca,
                        "cb": cb,
                        "over_paper": max(over_corner, over_hole),
                        "d2": d2,
                        "row": row,
                        "is_hub": is_hub,
                        "outer_ends": outer_ends,
                        "bad_mnt": bad_mnt_torque,
                    }
                )

    # 4. Select join pairs in two phases:
    #    Phase 1: Cover EVERY non-leaf cut edge so no seam or flap is left floating open.
    #             Prefer clean (over_paper <= 0.5) perimeter joins and hub chains before any
    #             over-paper bridge.
    #    Phase 2: Add pairs if needed until full 3D kinematic rigidity (rank == num_faces - 1).
    deg_in_chosen: dict[tuple[int, int], int] = {}
    chosen: list[dict[str, Any]] = []
    cur_rows: list[np.ndarray] = []
    cur_rank = 0
    join_graph = nx.Graph()

    def can_add_cand(
        c: dict[str, Any],
        allow_over_chain: bool,
        spacing_limit: float = min_spacing,
    ) -> bool:
        if c in chosen:
            return False
        ida, idb = c["ca"]["id"], c["cb"]["id"]
        da, db = deg_in_chosen.get(ida, 0), deg_in_chosen.get(idb, 0)
        if da > 1 or db > 1:
            return False
        if (
            join_graph.has_node(ida)
            and join_graph.has_node(idb)
            and nx.has_path(join_graph, ida, idb)
        ):
            return False
        is_over = c["over_paper"] > 0.5
        # Count over-paper joins already in the connected component(s) of ida and idb
        seen_comps: set[frozenset[tuple[int, int]]] = set()
        over_in_existing = 0
        for u in (ida, idb):
            if join_graph.has_node(u):
                comp = frozenset(nx.node_connected_component(join_graph, u))
                if comp not in seen_comps:
                    seen_comps.add(comp)
                    sub = join_graph.subgraph(comp)
                    over_in_existing += sum(
                        1 for x, y in sub.edges() if sub[x][y]["pair"]["over_paper"] > 0.5
                    )
        if not allow_over_chain:
            if (is_over and (da > 0 or db > 0)) or (over_in_existing > 0):
                return False
        elif (1 if is_over else 0) + over_in_existing > 1:
            # Never allow >1 over-paper join in the same chain (even via merging two chains)
            return False
        for cid_new, cl_new in ((ida, c["ca"]), (idb, c["cb"])):
            if cid_new not in deg_in_chosen:
                p_new = cl_new["hole_pos"]
                if any(
                    math.hypot(
                        p_new[0] - all_clusters[u]["hole_pos"][0],
                        p_new[1] - all_clusters[u]["hole_pos"][1],
                    )
                    < spacing_limit
                    for u in deg_in_chosen
                ):
                    return False
        return True

    def add_cand(c: dict[str, Any], new_rank: int) -> None:
        nonlocal cur_rank
        chosen.append(c)
        ida, idb = c["ca"]["id"], c["cb"]["id"]
        deg_in_chosen[ida] = deg_in_chosen.get(ida, 0) + 1
        deg_in_chosen[idb] = deg_in_chosen.get(idb, 0) + 1
        join_graph.add_edge(ida, idb, pair=c)
        cur_rows.append(c["row"])
        cur_rank = new_rank

    # Phase 1: Full cut-edge vertex cover (clean hub chains strictly preferred over over-paper)
    while True:
        uncov = uncovered_cuts(join_graph)
        if not uncov:
            break
        uncov_vids = {v for r in uncov for v in r["edge"]}
        best_pick: tuple[tuple[Any, ...], dict[str, Any], int] | None = None
        for allow_over in (False, True):
            for allow_over_chain in (False, True):
                for c in cands:
                    is_over = c["over_paper"] > 0.5
                    if not allow_over and is_over:
                        continue
                    if not can_add_cand(c, allow_over_chain):
                        continue
                    ida, idb = c["ca"]["id"], c["cb"]["id"]
                    join_graph.add_edge(ida, idb, pair=c)
                    newly_covered = sum(1 for r in uncov if is_cut_covered(r, join_graph))
                    join_graph.remove_edge(ida, idb)
                    if join_graph.degree(ida) == 0:
                        join_graph.remove_node(ida)
                    if join_graph.degree(idb) == 0:
                        join_graph.remove_node(idb)

                    hub_progress = 1 if (not is_over and c["vid"] in uncov_vids) else 0
                    if newly_covered == 0 and hub_progress == 0:
                        continue
                    r_new = _rank_of_rows(cur_rows + [c["row"]])
                    r_gain = r_new - cur_rank
                    da, db = deg_in_chosen.get(ida, 0), deg_in_chosen.get(idb, 0)
                    key = (
                        0 if not is_over else 1,
                        0 if c["bad_mnt"] <= 0.25 else 1,
                        -newly_covered,
                        -r_gain,
                        -c["is_hub"],
                        -c["outer_ends"],
                        c["bad_mnt"] * 25.0 + c["over_paper"] * 2.5 + c["d2"] + (da + db) * 15.0,
                    )
                    if best_pick is None or key < best_pick[0]:
                        best_pick = (key, c, r_new)
                if best_pick is not None:
                    break
            if best_pick is not None:
                break
        if best_pick is None:
            break
        add_cand(best_pick[1], best_pick[2])

    # Phase 2: Complete full 3D kinematic rigidity if any hinge DOF remains unlocked
    tight_spacing = cfg.hole_d_mm * 1.65
    while cur_rank < len(non_root):
        best_pick = None
        for sp_lim in (min_spacing, tight_spacing):
            for allow_over_chain in (False, True):
                for c in cands:
                    if not can_add_cand(c, allow_over_chain, spacing_limit=sp_lim):
                        continue
                    r_new = _rank_of_rows(cur_rows + [c["row"]])
                    r_gain = r_new - cur_rank
                    if r_gain <= 0:
                        continue
                    ida, idb = c["ca"]["id"], c["cb"]["id"]
                    da, db = deg_in_chosen.get(ida, 0), deg_in_chosen.get(idb, 0)
                    clean = 0 if c["over_paper"] <= 0.5 else 1
                    key = (
                        clean,
                        0 if c["bad_mnt"] <= 0.25 else 1,
                        -r_gain,
                        -c["is_hub"],
                        -c["outer_ends"],
                        c["bad_mnt"] * 25.0 + c["over_paper"] * 2.5 + c["d2"] + (da + db) * 15.0,
                    )
                    if best_pick is None or key < best_pick[0]:
                        best_pick = (key, c, r_new)
                if best_pick is not None:
                    break
            if best_pick is not None:
                break
        if best_pick is None:
            break
        add_cand(best_pick[1], best_pick[2])

    # Prune ONLY pairs redundant for BOTH full rank AND 100% cut-edge coverage
    prune_order = sorted(
        range(len(chosen)),
        key=lambda k: (
            -chosen[k]["bad_mnt"],
            -chosen[k]["over_paper"],
            chosen[k]["is_hub"],
            chosen[k]["outer_ends"],
            -chosen[k]["d2"],
        ),
    )
    removed: set[int] = set()
    for k in prune_order:
        test_rows = [chosen[i]["row"] for i in range(len(chosen)) if i != k and i not in removed]
        if _rank_of_rows(test_rows) != cur_rank:
            continue
        test_g = nx.Graph()
        for i in range(len(chosen)):
            if i != k and i not in removed:
                test_g.add_edge(chosen[i]["ca"]["id"], chosen[i]["cb"]["id"], pair=chosen[i])
        if len(uncovered_cuts(test_g)) == 0:
            removed.add(k)
    chosen = [chosen[i] for i in range(len(chosen)) if i not in removed]

    join_graph = nx.Graph()
    for c in chosen:
        join_graph.add_edge(c["ca"]["id"], c["cb"]["id"], pair=c)

    chains: list[list[tuple[int, int]]] = []
    for comp in nx.connected_components(join_graph):
        sub = join_graph.subgraph(comp)
        ends = [n for n in sub.nodes() if sub.degree(n) == 1]
        path = nx.shortest_path(sub, ends[0], ends[-1]) if len(ends) >= 2 else list(sub.nodes())
        chains.append(path)

    # 5. Build on-paper visibility graph strictly inside `net_poly`
    used_cids = set(join_graph.nodes())
    node_pos: dict[tuple[Any, ...], Point2D] = {}
    node_meta: dict[tuple[Any, ...], tuple[int, int | None]] = {}
    for cid in used_cids:
        cl = all_clusters[cid]
        node_pos[("cl", cid)] = cl["hole_pos"]
        node_meta[("cl", cid)] = (cl["face_id"], cl["v3d"])

    relay_idx = 0

    def _try_add_relay(
        fid: int,
        vid: int | None,
        pt: Point2D,
        *,
        allow_small_face: bool = False,
    ) -> None:
        nonlocal relay_idx
        fp = face_polys[fid]
        p_obj = Point(pt)
        if not fp.contains(p_obj):
            return
        min_req = cfg.hole_d_mm * 0.75 if allow_small_face else (cfg.edge_margin_mm - 0.05)
        if fp.boundary.distance(p_obj) < min_req:
            return
        if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) >= min_spacing for q in node_pos.values()):
            key = ("r", relay_idx)
            node_pos[key] = pt
            node_meta[key] = (fid, vid)
            relay_idx += 1

    # Face polylabels guarantee interior visibility across every face (including narrow bridges)
    for f in piece.faces:
        c_pt = shapely.ops.polylabel(face_polys[f.face_id], tolerance=0.2)
        _try_add_relay(f.face_id, None, (float(c_pt.x), float(c_pt.y)), allow_small_face=True)

    # Safe inward corner relays allow hugging reflex boundary corners
    for f in piece.faces:
        fp = face_polys[f.face_id]
        for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True):
            hp = _place_hole_in_face(pt, fp, cfg.edge_margin_mm)
            if hp is not None:
                _try_add_relay(f.face_id, vid, hp)

    # Inward-offset fold-edge midpoints guarantee cross-crease connectivity on narrow strips
    for edge in piece.edges:
        if edge.edge_type != "fold":
            continue
        mx = 0.5 * (edge.p0[0] + edge.p1[0])
        my = 0.5 * (edge.p0[1] + edge.p1[1])
        for fid in edge.face_ids:
            hp = _place_hole_in_face((mx, my), face_polys[fid], cfg.edge_margin_mm)
            if hp is not None:
                _try_add_relay(fid, None, hp, allow_small_face=True)

    # Require on-paper transit segments to stay strictly inside the net (avoiding reflex notches)
    net_poly_transit = net_poly.buffer(-0.3)
    if net_poly_transit.is_empty or net_poly_transit.geom_type != "Polygon":
        net_poly_transit = net_poly.buffer(-0.08)
    if net_poly_transit.is_empty or net_poly_transit.geom_type != "Polygon":
        net_poly_transit = net_poly
    prep_net_transit = prep(net_poly_transit)
    prep_net_full = prep(net_poly)
    valley_lines_bbox = [(fl, fl.bounds) for fl in valley_fold_lines]
    mountain_lines_bbox = [(fl, fl.bounds) for fl in mountain_fold_lines]

    G_vis = nx.Graph()
    nodes = list(node_pos.keys())
    G_vis.add_nodes_from(nodes)
    for i in range(len(nodes)):
        na = nodes[i]
        pa = node_pos[na]
        fa = node_meta[na][0]
        ax, ay = pa
        for j in range(i + 1, len(nodes)):
            nb = nodes[j]
            pb = node_pos[nb]
            fb = node_meta[nb][0]
            bx, by = pb
            seg = LineString([pa, pb])
            if not prep_net_transit.covers(seg):
                # Quick midpoint reject before expensive GEOS difference
                if not prep_net_full.contains(Point(0.5 * (ax + bx), 0.5 * (ay + by))):
                    continue
                if seg.difference(net_poly_transit).length > 0.05:
                    continue
            dist = math.hypot(bx - ax, by - ay)
            if fa == fb:
                val_crossed = 0
                mnt_crossed = 0
            else:
                sx0, sx1 = (ax, bx) if ax <= bx else (bx, ax)
                sy0, sy1 = (ay, by) if ay <= by else (by, ay)
                val_crossed = sum(
                    1
                    for fl, (fx0, fy0, fx1, fy1) in valley_lines_bbox
                    if sx1 >= fx0 and fx1 >= sx0 and sy1 >= fy0 and fy1 >= sy0 and seg.crosses(fl)
                )
                mnt_crossed = sum(
                    1
                    for fl, (fx0, fy0, fx1, fy1) in mountain_lines_bbox
                    if sx1 >= fx0 and fx1 >= sx0 and sy1 >= fy0 and fy1 >= sy0 and seg.crosses(fl)
                )
            relay_pen = 50.0 if (na[0] == "r" or nb[0] == "r") else 0.0
            # Superlinear penalty on crossing multiple mountain hinges in a single hop
            # prevents straight-line shortcuts jumping across empty air (e.g., ear-to-ear)
            weight = dist + 40.0 * val_crossed + 350.0 * (mnt_crossed**2) + relay_pen
            G_vis.add_edge(
                na,
                nb,
                weight=weight,
                dist=dist,
                folds=val_crossed + mnt_crossed,
                mnt_folds=mnt_crossed,
            )

    transit_cache: dict[
        tuple[tuple[int, int], tuple[int, int]],
        tuple[list[tuple[Any, ...]], float],
    ] = {}

    def get_clean_transit(
        cid_a: tuple[int, int],
        cid_b: tuple[int, int],
        forbidden: set[tuple[Any, ...]] | None = None,
    ) -> tuple[list[tuple[Any, ...]], float]:
        if not forbidden:
            key = (cid_a, cid_b)
            if key in transit_cache:
                return transit_cache[key]
        na, nb = ("cl", cid_a), ("cl", cid_b)
        forb = forbidden or set()
        allowed = {n for n in G_vis.nodes() if n[0] == "r" and n not in forb} | {na, nb}
        sub = G_vis.subgraph(allowed)
        try:
            path = nx.shortest_path(sub, na, nb, weight="weight")
            cost = sum(sub[path[k]][path[k + 1]]["weight"] for k in range(len(path) - 1))
            res = (path[1:-1], float(cost))
        except nx.NetworkXNoPath:
            # Fallback for narrow scaled necks where min_spacing prevented a relay hole:
            # allow shortest path over full G_vis (keeping only relay nodes), else direct hop.
            try:
                path_full = nx.shortest_path(G_vis, na, nb, weight="weight")
                cost_full = sum(
                    G_vis[path_full[k]][path_full[k + 1]]["weight"]
                    for k in range(len(path_full) - 1)
                )
                relays_only = [
                    nd for nd in path_full[1:-1] if nd[0] == "r" and nd not in forb
                ]
                res = (relays_only, float(cost_full) + 150.0)
            except nx.NetworkXNoPath:
                pa, pb = node_pos[na], node_pos[nb]
                res = ([], float(math.hypot(pb[0] - pa[0], pb[1] - pa[1])) + 500.0)
        if not forbidden:
            transit_cache[(cid_a, cid_b)] = res
        return res

    chain_end_pts = {cid: all_clusters[cid]["hole_pos"] for cid in used_cids}
    master_tour = _solve_chain_tour(chains, get_clean_transit, chain_end_pts)
    ordered_chains = [chains[c_idx] for c_idx, _ in master_tour]
    m = len(ordered_chains)
    if m == 0:
        return [], [], 0

    # Decide number of parallel string loops (0 = auto based on total join holes & convex regions)
    total_join_holes = sum(len(ch) for ch in ordered_chains)
    if cfg.num_strings > 0:
        desired_k = cfg.num_strings
    elif total_join_holes <= 12:
        desired_k = 1
    elif total_join_holes <= 20:
        desired_k = 2
    elif total_join_holes <= 34:
        desired_k = 3
    elif total_join_holes <= 50:
        desired_k = 4
    else:
        desired_k = 5
    k_loops = max(1, min(desired_k, m))

    def eval_block(block_chains: list[list[tuple[int, int]]]) -> tuple[float, float, int, int]:
        sub_tour = _solve_chain_tour(block_chains, get_clean_transit, chain_end_pts)
        cost = 0.0
        pts: list[Point2D] = []
        mb = len(block_chains)
        for idx in range(mb):
            c1, d1 = sub_tour[idx]
            c2, d2 = sub_tour[(idx + 1) % mb]
            seq = block_chains[c1] if d1 == 0 else list(reversed(block_chains[c1]))
            for cid in seq:
                pts.append(all_clusters[cid]["hole_pos"])
            u = seq[-1]
            v = block_chains[c2][0] if d2 == 0 else block_chains[c2][-1]
            relays, tc = get_clean_transit(u, v)
            cost += tc
            for rn in relays:
                pts.append(node_pos[rn])
        _, turn = _loop_pts_metrics(pts)
        min_depth = min(
            faces[all_clusters[cid]["face_id"]].depth for ch in block_chains for cid in ch
        )
        islands_used = {
            valley_island[all_clusters[cid]["face_id"]] for ch in block_chains for cid in ch
        }
        island_pen = 120.0 * max(0, len(islands_used) - 1)
        return cost + island_pen, turn, len(pts), min_depth

    if k_loops == 1:
        best_blocks = [ordered_chains]
    elif m <= 24 and math.comb(m, k_loops) <= 2500:
        target_holes = total_join_holes / k_loops
        block_cache: dict[tuple[int, int], tuple[float, float, int, int]] = {}

        def cached_block(start_i: int, length_c: int) -> tuple[float, float, int, int]:
            key = (start_i, length_c)
            if key not in block_cache:
                blk = [ordered_chains[(start_i + t) % m] for t in range(length_c)]
                block_cache[key] = eval_block(blk)
            return block_cache[key]

        best_part_score = float("inf")
        best_cuts: tuple[int, ...] | None = None
        min_blk = max(1, m // k_loops - 1)
        for cuts in itertools.combinations(range(m), k_loops):
            lens = [((cuts[(i + 1) % k_loops] - cuts[i]) % m) for i in range(k_loops)]
            if any(ln < min_blk for ln in lens):
                continue
            evals = [cached_block(cuts[i], lens[i]) for i in range(k_loops)]
            max_turn = max(e[1] for e in evals)
            sum_cost = sum(e[0] for e in evals)
            imbalance = sum((e[2] - target_holes) ** 2 for e in evals)
            depth_pen = sum(e[3] * 15.0 for e in evals)
            score = sum_cost + max_turn * 60.0 + imbalance * 18.0 + depth_pen
            if score < best_part_score:
                best_part_score = score
                best_cuts = cuts
        if best_cuts is None:
            best_cuts = tuple(int(i * m / k_loops) for i in range(k_loops))
        best_blocks = [
            [
                ordered_chains[(best_cuts[i] + t) % m]
                for t in range((best_cuts[(i + 1) % k_loops] - best_cuts[i]) % m)
            ]
            for i in range(k_loops)
        ]
    else:
        cuts_even = [int(i * m / k_loops) for i in range(k_loops)]
        best_blocks = [
            [
                ordered_chains[(cuts_even[i] + t) % m]
                for t in range((cuts_even[(i + 1) % k_loops] - cuts_even[i]) % m)
            ]
            for i in range(k_loops)
        ]

    root_face = faces[piece.root_face_id]
    rcx = sum(pt[0] for pt in root_face.vertices_2d) / len(root_face.vertices_2d)
    rcy = sum(pt[1] for pt in root_face.vertices_2d) / len(root_face.vertices_2d)

    piece_holes: list[Hole] = []
    piece_steps: list[ThreadingStep] = []
    used_relays: set[tuple[Any, ...]] = set()

    for s_offset, blk in enumerate(best_blocks):
        sub_tour = _solve_chain_tour(blk, get_clean_transit, chain_end_pts)
        ordered_nodes: list[tuple[Any, ...]] = []
        mb = len(blk)
        for idx in range(mb):
            c1, d1 = sub_tour[idx]
            c2, d2 = sub_tour[(idx + 1) % mb]
            seq = blk[c1] if d1 == 0 else list(reversed(blk[c1]))
            for cid in seq:
                ordered_nodes.append(("cl", cid))
            u = seq[-1]
            v = blk[c2][0] if d2 == 0 else blk[c2][-1]
            try:
                relays, _ = get_clean_transit(u, v, forbidden=used_relays)
            except nx.NetworkXNoPath:
                relays, _ = get_clean_transit(u, v)
            for rn in relays:
                if rn not in used_relays:
                    ordered_nodes.append(rn)
                    used_relays.add(rn)

        if not ordered_nodes:
            continue

        # Rotate loop so START/END is closest to the base (root) face BEFORE parity repair
        # (rotating an odd-length loop after parity repair would flip wrapped indices' parity!)
        start_i = min(
            range(len(ordered_nodes)),
            key=lambda k: (
                faces[node_meta[ordered_nodes[k]][0]].depth,
                math.hypot(
                    node_pos[ordered_nodes[k]][0] - rcx, node_pos[ordered_nodes[k]][1] - rcy
                ),
            ),
        )
        ordered_nodes = ordered_nodes[start_i:] + ordered_nodes[:start_i]

        # Parity repair: align any conflicting over-paper joins in this loop onto FRONT (inside)
        def find_over_join_indices(seq_nodes: list[tuple[Any, ...]]) -> list[int]:
            idxs: list[int] = []
            nt = len(seq_nodes)
            for i in range(nt):
                na, nb = seq_nodes[i], seq_nodes[(i + 1) % nt]
                if (
                    na[0] == "cl"
                    and nb[0] == "cl"
                    and join_graph.has_edge(na[1], nb[1])
                    and join_graph[na[1]][nb[1]]["pair"]["over_paper"] > 0.5
                ):
                    idxs.append(i)
            return idxs

        over_idxs = find_over_join_indices(ordered_nodes)
        if over_idxs and len({i % 2 for i in over_idxs}) > 1:
            target_p = max((0, 1), key=lambda p: sum(1 for i in over_idxs if i % 2 == p))
            for _ in range(len(over_idxs)):
                over_idxs = find_over_join_indices(ordered_nodes)
                bad = [i for i in over_idxs if i % 2 != target_p]
                if not bad:
                    break
                b_idx = bad[0]
                nt = len(ordered_nodes)
                inserted = False
                for step_back in range(1, nt):
                    e_i = (b_idx - step_back) % nt
                    na, nb = ordered_nodes[e_i], ordered_nodes[(e_i + 1) % nt]
                    if na[0] == "cl" and nb[0] == "cl" and join_graph.has_edge(na[1], nb[1]):
                        continue
                    cand_relays = [
                        r
                        for r in G_vis.nodes()
                        if r[0] == "r"
                        and r not in used_relays
                        and G_vis.has_edge(na, r)
                        and G_vis.has_edge(r, nb)
                    ]
                    if cand_relays:
                        pa, pb = node_pos[na], node_pos[nb]
                        best_r = min(
                            cand_relays,
                            key=lambda r: (
                                math.hypot(node_pos[r][0] - pa[0], node_pos[r][1] - pa[1])
                                + math.hypot(node_pos[r][0] - pb[0], node_pos[r][1] - pb[1])
                            ),
                        )
                        ordered_nodes.insert(e_i + 1, best_r)
                        used_relays.add(best_r)
                        inserted = True
                        break
                    # Midpoint-relay fallback along any long on-paper transit edge
                    pa, pb = node_pos[na], node_pos[nb]
                    if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) >= min_spacing * 2.1:
                        for frac in (0.5, 0.35, 0.65):
                            mx = pa[0] + frac * (pb[0] - pa[0])
                            my = pa[1] + frac * (pb[1] - pa[1])
                            mpt = Point(mx, my)
                            host_fid = next(
                                (
                                    fid
                                    for fid, fp in face_polys.items()
                                    if fp.contains(mpt)
                                    and fp.boundary.distance(mpt) >= cfg.hole_d_mm * 0.9
                                ),
                                None,
                            )
                            if host_fid is None:
                                continue
                            if all(
                                math.hypot(mx - node_pos[nd][0], my - node_pos[nd][1])
                                >= cfg.hole_d_mm * 1.8
                                for nd in ordered_nodes
                            ):
                                new_r = ("r", relay_idx)
                                relay_idx += 1
                                node_pos[new_r] = (mx, my)
                                node_meta[new_r] = (host_fid, None)
                                ordered_nodes.insert(e_i + 1, new_r)
                                used_relays.add(new_r)
                                inserted = True
                                break
                        if inserted:
                            break
                if not inserted:
                    break

        def parity_score(
            start_side: str, seq_nodes: list[tuple[Any, ...]] = ordered_nodes
        ) -> float:
            score = 0.0
            n_tot = len(seq_nodes)
            for i in range(n_tot):
                side = (
                    start_side
                    if i % 2 == 0
                    else ("convex" if start_side == "concave" else "concave")
                )
                on_front = side == "convex"
                na, nb = seq_nodes[i], seq_nodes[(i + 1) % n_tot]
                if na[0] == "cl" and nb[0] == "cl" and join_graph.has_edge(na[1], nb[1]):
                    ov = join_graph[na[1]][nb[1]]["pair"]["over_paper"]
                    w = 1000.0 if ov > 0.5 else 10.0
                    score += w if on_front else -w
                elif mountain_lines_bbox and G_vis.has_edge(na, nb):
                    # Mild preference for exterior mountain transits (never override 1000.0
                    # over-paper back-side trap avoidance!)
                    n_m = G_vis[na][nb].get("mnt_folds", 0)
                    if n_m > 0:
                        score += (-35.0 if on_front else 35.0) * min(n_m, 2)
            return score

        best_start_side = max(("concave", "convex"), key=parity_score)

        for local_idx, nd in enumerate(ordered_nodes):
            fid, vid = node_meta[nd]
            px, py = node_pos[nd]
            min_dist, nearest_eid = _nearest_edge_info((px, py), fid, edges_by_face)
            hole = Hole(
                hole_id=base_hole_id + len(piece_holes),
                piece_id=piece.piece_id,
                face_id=fid,
                x=px,
                y=py,
                diameter_mm=cfg.hole_d_mm,
                vertex_3d_id=vid,
                min_edge_distance_mm=min_dist,
                nearest_edge_id=nearest_eid,
            )
            piece_holes.append(hole)
            side = (
                best_start_side
                if local_idx % 2 == 0
                else ("convex" if best_start_side == "concave" else "concave")
            )
            piece_steps.append(
                ThreadingStep(
                    step_index=base_step_idx + len(piece_steps),
                    hole_id=hole.hole_id,
                    entry_side=side,  # type: ignore[arg-type]
                    string_id=base_string_id + s_offset,
                )
            )

    # Add dedicated exterior mountain-closing pinch stitches across every mountain hinge
    # so reflex creases receive direct outward closing torque instead of inverting inward.
    total_strings = len(best_blocks)
    if mountain_fold_edges:
        existing_pts = [(h.x, h.y) for h in piece_holes]
        mnt_spacing = cfg.hole_d_mm * 1.65

        def _pick_mountain_hole(
            fid: int,
            crease_p0: Point2D,
            crease_p1: Point2D,
            other_pt: Point2D | None = None,
        ) -> Point2D | None:
            fp = face_polys[fid]
            crease_line = LineString([crease_p0, crease_p1])
            pl = shapely.ops.polylabel(fp, tolerance=0.15)
            pl_pt = (float(pl.x), float(pl.y))
            cmid = (0.5 * (crease_p0[0] + crease_p1[0]), 0.5 * (crease_p0[1] + crease_p1[1]))
            cands_pt: list[Point2D] = [pl_pt]
            far_verts = sorted(
                faces[fid].vertices_2d,
                key=lambda v: float(crease_line.distance(Point(v))),
                reverse=True,
            )
            for vx, vy in far_verts:
                hp = _place_hole_in_face((vx, vy), fp, cfg.edge_margin_mm)
                if hp is not None:
                    cands_pt.append(hp)
                for frac in (0.35, 0.6, 0.8):
                    cands_pt.append(
                        (
                            pl_pt[0] + frac * (vx - pl_pt[0]),
                            pl_pt[1] + frac * (vy - pl_pt[1]),
                        )
                    )
            for frac in (0.3, 0.55):
                cands_pt.append(
                    (pl_pt[0] + frac * (cmid[0] - pl_pt[0]), pl_pt[1] + frac * (cmid[1] - pl_pt[1]))
                )

            best_pt: tuple[float, Point2D] | None = None
            for pt in cands_pt:
                p_obj = Point(pt)
                if not fp.contains(p_obj):
                    continue
                bdist = float(fp.boundary.distance(p_obj))
                if bdist < cfg.hole_d_mm * 0.75:
                    continue
                if any(math.hypot(pt[0] - q[0], pt[1] - q[1]) < mnt_spacing for q in existing_pts):
                    continue
                if (
                    other_pt is not None
                    and LineString([other_pt, pt]).difference(net_poly).length > 0.05
                ):
                    continue
                lever = float(crease_line.distance(p_obj))
                score = min(bdist, cfg.edge_margin_mm) * 1.5 + lever * 2.2
                if best_pt is None or score > best_pt[0]:
                    best_pt = (score, pt)
            return best_pt[1] if best_pt is not None else None

        for edge in mountain_fold_edges:
            if edge.dihedral_angle_rad < math.radians(1.5) or len(edge.face_ids) != 2:
                continue
            fa, fb = edge.face_ids[0], edge.face_ids[1]
            pa = _pick_mountain_hole(fa, edge.p0, edge.p1)
            pb = _pick_mountain_hole(fb, edge.p0, edge.p1, other_pt=pa) if pa is not None else None
            if pa is None or pb is None:
                # Fallback: pick polylabel-near-crease pair guaranteed to cross directly over hinge
                cmid = (0.5 * (edge.p0[0] + edge.p1[0]), 0.5 * (edge.p0[1] + edge.p1[1]))
                pa = _pick_mountain_hole(fa, edge.p0, edge.p1, other_pt=cmid)
                pb = (
                    _pick_mountain_hole(fb, edge.p0, edge.p1, other_pt=pa)
                    if pa is not None
                    else None
                )
            if pa is None or pb is None:
                continue
            existing_pts.extend([pa, pb])
            da, ea = _nearest_edge_info(pa, fa, edges_by_face)
            db, eb = _nearest_edge_info(pb, fb, edges_by_face)
            ha = Hole(
                hole_id=base_hole_id + len(piece_holes),
                piece_id=piece.piece_id,
                face_id=fa,
                x=pa[0],
                y=pa[1],
                diameter_mm=cfg.hole_d_mm,
                vertex_3d_id=None,
                min_edge_distance_mm=da,
                nearest_edge_id=ea,
            )
            hb = Hole(
                hole_id=base_hole_id + len(piece_holes) + 1,
                piece_id=piece.piece_id,
                face_id=fb,
                x=pb[0],
                y=pb[1],
                diameter_mm=cfg.hole_d_mm,
                vertex_3d_id=None,
                min_edge_distance_mm=db,
                nearest_edge_id=eb,
            )
            piece_holes.extend([ha, hb])
            sid = base_string_id + total_strings
            # Both segments run on the convex/outside (-Z) side across the mountain crease
            piece_steps.append(
                ThreadingStep(
                    step_index=base_step_idx + len(piece_steps),
                    hole_id=ha.hole_id,
                    entry_side="concave",
                    string_id=sid,
                )
            )
            piece_steps.append(
                ThreadingStep(
                    step_index=base_step_idx + len(piece_steps),
                    hole_id=hb.hole_id,
                    entry_side="concave",
                    string_id=sid,
                )
            )
            total_strings += 1

    return piece_holes, piece_steps, total_strings


def route_pullupstructs(
    pieces: list[UnfoldedPiece],
    cfg: BuildConfig,
    mesh: PolyMesh | None = None,
) -> RoutingPlan:
    """Mode B (PullupStructs): 3D-vertex-equivalence rigid joins + parallel loop optimization."""
    if mesh is None:
        raise ValueError("route_pullupstructs requires the 3D PolyMesh for kinematic rigidity.")

    all_holes: list[Hole] = []
    all_steps: list[ThreadingStep] = []
    exit_face_id: int | None = pieces[0].root_face_id if pieces else None
    next_string_id = 0

    for piece in pieces:
        p_holes, p_steps, n_strs = _route_piece_pullupstructs(
            piece=piece,
            mesh=mesh,
            cfg=cfg,
            base_hole_id=len(all_holes),
            base_step_idx=len(all_steps),
            base_string_id=next_string_id,
        )
        all_holes.extend(p_holes)
        all_steps.extend(p_steps)
        next_string_id += n_strs

    est_length, total_turn, string_count, per_lengths = _compute_multi_path_metrics(
        all_holes, all_steps
    )
    return RoutingPlan(
        mode="pullupstructs",
        holes=all_holes,
        steps=all_steps,
        estimated_string_length_mm=est_length,
        total_turn_angle_rad=total_turn,
        exit_face_id=exit_face_id,
        string_count=string_count,
        per_string_lengths_mm=per_lengths,
    )


def plan_routing(
    pieces: list[UnfoldedPiece],
    cfg: BuildConfig,
    mesh: PolyMesh | None = None,
) -> RoutingPlan:
    """Dispatch routing according to `cfg.mode`."""
    if cfg.mode == "baseline":
        return route_baseline(pieces, cfg)
    if cfg.mode == "pullupstructs":
        return route_pullupstructs(pieces, cfg, mesh=mesh)
    raise ValueError(f"Unsupported routing mode: {cfg.mode}")
