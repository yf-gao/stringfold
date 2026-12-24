"""M2: Isometric unfolding of polygonal 3D meshes into overlap-free 2D nets."""

from __future__ import annotations

import random
from collections import deque

import networkx as nx
import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

from stringfold.decompose import build_dual_dihedral_graph, decompose_convex_regions
from stringfold.schema import Edge2D, Face2D, PolyMesh, UnfoldedPiece


class UnfoldError(RuntimeError):
    """Raised when no overlap-free unfolding is found."""


def _build_mesh_topology(
    mesh: PolyMesh,
) -> tuple[
    dict[tuple[int, int], tuple[int, int]],
    dict[tuple[int, int], list[int]],
    nx.Graph,
]:
    """Build half-edge -> (face_id, local_idx), undirected edge -> [f0, f1], and primal graph."""
    half_edge_to_face: dict[tuple[int, int], tuple[int, int]] = {}
    undirected_to_faces: dict[tuple[int, int], list[int]] = {}
    primal = nx.Graph()
    primal.add_nodes_from(range(len(mesh.vertices)))

    for fi, loop in enumerate(mesh.faces):
        n = len(loop)
        for li in range(n):
            u, v = loop[li], loop[(li + 1) % n]
            half_edge_to_face[(u, v)] = (fi, li)
            key = (min(u, v), max(u, v))
            undirected_to_faces.setdefault(key, []).append(fi)
            primal.add_edge(u, v)

    return half_edge_to_face, undirected_to_faces, primal


def _choose_root_face(mesh: PolyMesh, face_regions: dict[int, int] | None = None) -> int:
    """Pick a stable root face.

    For convex meshes, prefer the largest flat bottom face (n_z < -0.7).
    For non-convex meshes with convex sub-shells, prefer a large face in the primary
    central body region (region 0) — avoiding tiny peripheral paws that would force
    the entire body to hang across a leg mountain hinge.
    """
    if not mesh.is_convex and face_regions:
        reg0 = [fi for fi, r in face_regions.items() if r == 0]
        if reg0:
            # Prefer a symmetric/central large face in region 0 (flat bottom if large enough)
            max_r0_area = max(mesh.face_areas[fi] for fi in reg0)
            bottom_r0 = [
                fi
                for fi in reg0
                if mesh.face_normals[fi][2] < -0.5 and mesh.face_areas[fi] >= 0.4 * max_r0_area
            ]
            if bottom_r0:
                return max(bottom_r0, key=lambda fi: mesh.face_areas[fi])
            return max(reg0, key=lambda fi: mesh.face_areas[fi])

    bottom_candidates = [fi for fi, n in enumerate(mesh.face_normals) if n[2] < -0.7]
    if bottom_candidates:
        return max(bottom_candidates, key=lambda fi: mesh.face_areas[fi])
    return max(range(len(mesh.faces)), key=lambda fi: mesh.face_areas[fi])


def _dihedral_and_direction(
    mesh: PolyMesh,
    fi: int,
    fj: int,
    shared_v0: int,
) -> tuple[float, str]:
    """Return (fold_angle_rad, 'valley'|'mountain') for adjacent faces fi and fj."""
    verts = np.asarray(mesh.vertices, dtype=float)
    ni = np.asarray(mesh.face_normals[fi], dtype=float)
    nj = np.asarray(mesh.face_normals[fj], dtype=float)
    dot = float(np.clip(np.dot(ni, nj), -1.0, 1.0))
    angle = float(np.arccos(dot))

    # Centroid of fj relative to shared vertex: negative dot with outward normal ni
    # means fj bends inward (concave/interior side up -> valley fold).
    cj = verts[mesh.faces[fj]].mean(axis=0)
    signed = float(np.dot(cj - verts[shared_v0], ni))
    direction = "valley" if signed <= 1e-9 else "mountain"
    return angle, direction


def _unfold_from_fold_tree(
    mesh: PolyMesh,
    fold_tree: nx.Graph,
    root_face: int,
    heuristic_name: str,
    piece_id: int = 0,
    face_regions: dict[int, int] | None = None,
) -> tuple[UnfoldedPiece, bool]:
    """Isometrically unfold `mesh` along dual spanning tree `fold_tree`.

    Returns `(piece, has_overlap)`.
    Convention: concave (interior) side faces UP (+Z_2D).
    Every face's 3D outward-CCW loop maps via a proper rigid isometry (no reflection)
    so that moving along directed edge `a -> b`, the face interior lies to the RIGHT
    and exterior lies to the LEFT (`(-e_y, e_x)`).
    """
    verts = np.asarray(mesh.vertices, dtype=float)
    half_edge_to_face, undirected_to_faces, _ = _build_mesh_topology(mesh)

    # Map (fi, fj) -> directed edge (u, v) in fi's loop shared with fj
    pair_to_edge: dict[tuple[int, int], tuple[int, int]] = {}
    for (u, v), (fi, _) in half_edge_to_face.items():
        twin = half_edge_to_face.get((v, u))
        if twin is not None:
            fj, _ = twin
            pair_to_edge[(fi, fj)] = (u, v)

    placed_faces: dict[int, Face2D] = {}
    placed_polys: dict[int, ShapelyPolygon] = {}

    # Place root face using proper rigid 3D->2D frame (interior facing +Z)
    r_loop = mesh.faces[root_face]
    r_pts3 = verts[r_loop]
    n_r = np.asarray(mesh.face_normals[root_face], dtype=float)
    v0 = r_pts3[0]
    u_axis = r_pts3[1] - v0
    u_axis = u_axis / float(np.linalg.norm(u_axis))
    # Interior direction in root face (to the right of u_axis when looking from inside)
    in_axis = np.cross(n_r, u_axis)
    in_axis = in_axis / float(np.linalg.norm(in_axis))

    r_pts2: list[tuple[float, float]] = []
    for p in r_pts3:
        rel = p - v0
        x = float(np.dot(rel, u_axis))
        y = -float(np.dot(rel, in_axis))
        r_pts2.append((x, y))

    placed_faces[root_face] = Face2D(
        face_id=root_face,
        vertices_2d=r_pts2,
        vertex_3d_ids=list(r_loop),
        parent_face_id=None,
        hinge_edge_local=None,
        depth=0,
        region_id=face_regions.get(root_face) if face_regions is not None else None,
    )
    placed_polys[root_face] = ShapelyPolygon(r_pts2)

    # BFS across fold_tree
    queue: deque[int] = deque([root_face])
    fold_edge_keys: set[tuple[int, int]] = set()

    while queue:
        fi = queue.popleft()
        parent_face = placed_faces[fi]
        p_vid_to_2d = dict(zip(parent_face.vertex_3d_ids, parent_face.vertices_2d, strict=True))

        for fj in sorted(fold_tree.neighbors(fi)):
            if fj in placed_faces:
                continue
            a, b = pair_to_edge[(fi, fj)]
            fold_edge_keys.add((min(a, b), max(a, b)))

            pa = np.array(p_vid_to_2d[a], dtype=float)
            pb = np.array(p_vid_to_2d[b], dtype=float)
            e2 = pb - pa
            e2_len = float(np.linalg.norm(e2))
            e2_unit = e2 / e2_len
            # Exterior of fi (into fj) lies to the LEFT of directed edge a -> b
            e2_left = np.array([-e2_unit[1], e2_unit[0]], dtype=float)

            va = verts[a]
            vb = verts[b]
            u3 = vb - va
            u3 = u3 / float(np.linalg.norm(u3))
            nj = np.asarray(mesh.face_normals[fj], dtype=float)
            # Direction into fj from edge a -> b (fj has edge b -> a)
            w3 = np.cross(u3, nj)
            w3 = w3 / float(np.linalg.norm(w3))

            child_loop = mesh.faces[fj]
            c_pts2: list[tuple[float, float]] = []
            for vid in child_loop:
                rel = verts[vid] - va
                alpha = float(np.dot(rel, u3))
                beta = float(np.dot(rel, w3))
                pt2 = pa + alpha * e2_unit + beta * e2_left
                c_pts2.append((float(pt2[0]), float(pt2[1])))

            # Local edge index in fj corresponding to shared edge (b, a)
            _, hinge_local = half_edge_to_face[(b, a)]
            placed_faces[fj] = Face2D(
                face_id=fj,
                vertices_2d=c_pts2,
                vertex_3d_ids=list(child_loop),
                parent_face_id=fi,
                hinge_edge_local=hinge_local,
                depth=parent_face.depth + 1,
                region_id=face_regions.get(fj) if face_regions is not None else None,
            )
            placed_polys[fj] = ShapelyPolygon(c_pts2)
            queue.append(fj)

    # Overlap test across all pairs of placed faces (with fast AABB pre-filter)
    face_ids = sorted(placed_faces.keys())
    bboxes = [placed_polys[fid].bounds for fid in face_ids]
    has_overlap = False
    for idx_a in range(len(face_ids)):
        pa_poly = placed_polys[face_ids[idx_a]]
        ax0, ay0, ax1, ay1 = bboxes[idx_a]
        for idx_b in range(idx_a + 1, len(face_ids)):
            bx0, by0, bx1, by1 = bboxes[idx_b]
            if ax1 <= bx0 + 1e-4 or bx1 <= ax0 + 1e-4 or ay1 <= by0 + 1e-4 or by1 <= ay0 + 1e-4:
                continue
            pb_poly = placed_polys[face_ids[idx_b]]
            if pa_poly.intersects(pb_poly) and pa_poly.intersection(pb_poly).area > 1e-3:
                has_overlap = True
                break
        if has_overlap:
            break

    # Build Edge2D list: each fold edge appears once; each cut edge appears twice (once per side)
    edges_2d: list[Edge2D] = []
    seen_fold_keys: set[tuple[int, int]] = set()
    eid = 0

    for fi in face_ids:
        f2 = placed_faces[fi]
        n = len(f2.vertex_3d_ids)
        for li in range(n):
            u = f2.vertex_3d_ids[li]
            v = f2.vertex_3d_ids[(li + 1) % n]
            key = (min(u, v), max(u, v))
            p0 = f2.vertices_2d[li]
            p1 = f2.vertices_2d[(li + 1) % n]

            if key in fold_edge_keys:
                if key in seen_fold_keys:
                    continue
                seen_fold_keys.add(key)
                f_pair = undirected_to_faces[key]
                f_other = f_pair[1] if f_pair[0] == fi else f_pair[0]
                angle, direction = _dihedral_and_direction(mesh, fi, f_other, u)
                edges_2d.append(
                    Edge2D(
                        edge_id=eid,
                        v3d_pair=key,
                        p0=p0,
                        p1=p1,
                        face_ids=[fi, f_other],
                        edge_type="fold",
                        fold_direction=direction,  # type: ignore[arg-type]
                        dihedral_angle_rad=angle,
                    )
                )
                eid += 1
            else:
                edges_2d.append(
                    Edge2D(
                        edge_id=eid,
                        v3d_pair=key,
                        p0=p0,
                        p1=p1,
                        face_ids=[fi],
                        edge_type="cut",
                        fold_direction="none",
                        dihedral_angle_rad=0.0,
                    )
                )
                eid += 1

    total_area = float(sum(p.area for p in placed_polys.values()))
    region_count = len(set(face_regions.values())) if face_regions else 1
    piece = UnfoldedPiece(
        piece_id=piece_id,
        root_face_id=root_face,
        heuristic=heuristic_name,
        faces=[placed_faces[fi] for fi in face_ids],
        edges=edges_2d,
        total_area_mm2=total_area,
        region_count=region_count,
    )
    return piece, has_overlap


def _fibonacci_directions(count: int = 24) -> list[np.ndarray]:
    """Deterministic well-spaced unit directions on the unit sphere."""
    dirs: list[np.ndarray] = []
    golden = np.pi * (3.0 - np.sqrt(5.0))
    for i in range(count):
        y = 1.0 - (2.0 * (i + 0.5) / count)
        r = np.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        # Slight irrational perturbation avoids exact height ties on symmetric solids
        v = np.array(
            [np.cos(theta) * r + 1e-4 * (i + 1), y + 1.3e-4, np.sin(theta) * r - 0.7e-4],
            dtype=float,
        )
        dirs.append(v / float(np.linalg.norm(v)))
    return dirs


def _primal_cut_tree_to_dual_fold_tree(
    mesh: PolyMesh,
    direction: np.ndarray,
    mode: str,
) -> nx.Graph | None:
    """Construct a steepest-edge or greatest-increase primal cut tree, return dual fold tree."""
    verts = np.asarray(mesh.vertices, dtype=float)
    _, undirected_to_faces, primal = _build_mesh_topology(mesh)

    heights = verts @ direction
    v_top = int(np.argmax(heights))

    cut_edges: set[tuple[int, int]] = set()
    for v in range(len(verts)):
        if v == v_top:
            continue
        best_u: int | None = None
        best_score = -np.inf
        for u in primal.neighbors(v):
            dh = float(heights[u] - heights[v])
            if dh <= 1e-12:
                continue
            if mode == "steepest_edge":
                dist = float(np.linalg.norm(verts[u] - verts[v]))
                score = dh / max(dist, 1e-12)
            else:  # greatest_increase
                score = dh
            if score > best_score:
                best_score = score
                best_u = int(u)
        if best_u is None:
            # Local maximum (non-convex peak) — this direction doesn't yield a valid cut tree
            return None
        cut_edges.add((min(v, best_u), max(v, best_u)))

    # Dual graph minus cut_edges must be a spanning tree of all faces
    dual = nx.Graph()
    dual.add_nodes_from(range(len(mesh.faces)))
    for key, fpair in undirected_to_faces.items():
        if key not in cut_edges and len(fpair) == 2:
            dual.add_edge(fpair[0], fpair[1])

    if not nx.is_connected(dual) or dual.number_of_edges() != len(mesh.faces) - 1:
        return None
    return dual


def _piece_bbox_area(piece: UnfoldedPiece) -> float:
    pts = [pt for f in piece.faces for pt in f.vertices_2d]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def _try_largest_face_bfs(mesh: PolyMesh, root_face: int) -> UnfoldedPiece | None:
    """Try BFS spanning trees on the dual graph starting from root_face and largest faces."""
    verts = np.asarray(mesh.vertices, dtype=float)
    _, undirected_to_faces, _ = _build_mesh_topology(mesh)

    dual_full = nx.Graph()
    dual_full.add_nodes_from(range(len(mesh.faces)))
    for (u, v), fpair in undirected_to_faces.items():
        if len(fpair) == 2:
            edge_len = float(np.linalg.norm(verts[u] - verts[v]))
            dual_full.add_edge(fpair[0], fpair[1], weight=edge_len)

    # Try starting BFS from root_face first, then largest faces
    ordered_roots = [root_face] + [
        fi
        for fi in sorted(range(len(mesh.faces)), key=lambda i: mesh.face_areas[i], reverse=True)
        if fi != root_face
    ][:6]

    for start in ordered_roots:
        tree = nx.Graph()
        tree.add_nodes_from(range(len(mesh.faces)))
        visited = {start}
        q: deque[int] = deque([start])
        while q:
            u = q.popleft()
            neighbors = sorted(
                dual_full.neighbors(u),
                key=lambda nb: (dual_full[u][nb]["weight"], mesh.face_areas[nb]),
                reverse=True,
            )
            for nb in neighbors:
                if nb not in visited:
                    visited.add(nb)
                    tree.add_edge(u, nb)
                    q.append(nb)
        piece, has_overlap = _unfold_from_fold_tree(
            mesh, tree, root_face=root_face, heuristic_name="largest_face_bfs"
        )
        if not has_overlap:
            return piece

    # Also try Maximum Spanning Tree by shared edge length (classic Schlickenrieder fallback)
    mst = nx.maximum_spanning_tree(dual_full, weight="weight")
    piece, has_overlap = _unfold_from_fold_tree(
        mesh, mst, root_face=root_face, heuristic_name="max_edge_mst"
    )
    if not has_overlap:
        return piece
    return None


def _overlap_pairs_fast(piece: UnfoldedPiece) -> list[tuple[int, int]]:
    """Return all overlapping (face_id_a, face_id_b) pairs using AABB pre-filtering."""
    polys = [ShapelyPolygon(f.vertices_2d) for f in piece.faces]
    bboxes = [p.bounds for p in polys]
    fids = [f.face_id for f in piece.faces]
    ov: list[tuple[int, int]] = []
    n = len(polys)
    for i in range(n):
        ax0, ay0, ax1, ay1 = bboxes[i]
        pi = polys[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = bboxes[j]
            if ax1 <= bx0 + 1e-4 or bx1 <= ax0 + 1e-4 or ay1 <= by0 + 1e-4 or by1 <= ay0 + 1e-4:
                continue
            pj = polys[j]
            if pi.intersects(pj) and pi.intersection(pj).area > 1e-3:
                ov.append((fids[i], fids[j]))
    return ov


def _mountain_fold_count(piece: UnfoldedPiece) -> int:
    return sum(
        1 for e in piece.edges if e.edge_type == "fold" and e.fold_direction == "mountain"
    )


def _tree_bowstring_cost(tree: nx.Graph, dual: nx.Graph, piece: UnfoldedPiece) -> float:
    """Measure cut-seam stretch weighted heavily by mountain hinges crossed along tree paths."""
    mnt_edges = {
        frozenset((u, v)) for u, v in tree.edges() if dual[u][v]["direction"] == "mountain"
    }
    f_pos: dict[tuple[int, int], tuple[float, float]] = {}
    for f in piece.faces:
        for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True):
            f_pos[(f.face_id, vid)] = pt

    cost = 0.0
    for fa, fb, d in dual.edges(data=True):
        if tree.has_edge(fa, fb):
            continue
        u, _ = d["edge"]
        path = nx.shortest_path(tree, fa, fb)
        n_mnt = sum(
            1 for i in range(len(path) - 1) if frozenset((path[i], path[i + 1])) in mnt_edges
        )
        pa, pb = f_pos[(fa, u)], f_pos[(fb, u)]
        dist = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
        cost += dist * (1.0 + 12.0 * (n_mnt**2))
    return cost


def _unfold_hinged_convex_decomposition(
    mesh: PolyMesh,
    root_face: int | None = None,
) -> UnfoldedPiece | None:
    """Unfold a non-convex mesh as ONE connected sheet via hinged convex sub-shell decomposition.

    1. Decomposes the mesh surface into locally convex sub-shells (`decompose_convex_regions`).
    2. Builds candidate single-sheet spanning trees that keep intra-region valley folds intact
       and bridge adjacent convex regions along a single hinge edge (preferring valley/flat
       bridge edges first, falling back to the gentlest mountain hinge only for all-reflex seams).
    3. Eliminates any remaining 2D face overlaps via targeted spanning-tree edge swaps.
    4. Refines the overlap-free tree to minimize mountain hinges and cross-mountain bowstring
       stretch so pull-up strings stay local and self-intersection-free.
    """
    face_regions = decompose_convex_regions(mesh)
    if root_face is None:
        root_face = _choose_root_face(mesh, face_regions=face_regions)
    dual = build_dual_dihedral_graph(mesh)
    all_dual_edges = list(dual.edges())

    # Build 4 deterministic region-aware initial spanning trees
    def make_weighted_mst(mode: int) -> nx.Graph:
        gw = nx.Graph()
        gw.add_nodes_from(dual.nodes())
        for u, v, d in dual.edges(data=True):
            same_reg = face_regions[u] == face_regions[v]
            is_val = d["direction"] == "valley"
            ang = float(d["angle"])
            elen = float(d["length"])
            area_s = mesh.face_areas[u] + mesh.face_areas[v]
            if same_reg and is_val:
                if mode == 0:
                    w = 200.0 + elen - 5.0 * ang
                elif mode == 1:
                    w = 200.0 - 25.0 * ang + 0.3 * elen
                elif mode == 2:
                    w = 200.0 + 0.05 * area_s + 0.5 * elen
                else:
                    w = 200.0 + 2.0 * elen - 12.0 * ang
            elif (not same_reg) and is_val:
                # Valley/flat bridge between convex regions: ideal zero-collision single hinge!
                w = 60.0 + 0.5 * elen - 15.0 * ang
            elif (not same_reg) and (not is_val):
                # Mountain bridge between convex regions: only used if whole seam loop is reflex
                w = -50.0 - 80.0 * ang + 0.2 * elen
            else:
                # Intra-region gentle mountain crease
                w = -20.0 - 100.0 * ang + 0.1 * elen
            gw.add_edge(u, v, weight=w)
        return nx.maximum_spanning_tree(gw, weight="weight")

    best_piece: UnfoldedPiece | None = None
    best_score: tuple[int, float] | None = None

    for mode in range(4):
        cur_tree = make_weighted_mst(mode)
        piece, has_ov = _unfold_from_fold_tree(
            mesh,
            cur_tree,
            root_face=root_face,
            heuristic_name="hinged_convex_decomp",
            face_regions=face_regions,
        )
        cur_ov_pairs = _overlap_pairs_fast(piece) if has_ov else []
        cur_ov = len(cur_ov_pairs)
        rng = random.Random(101 + mode * 37)
        stagnant = 0

        for _ in range(280):
            if cur_ov == 0:
                break
            # Pick an overlapping pair biased toward faces with highest overlap involvement
            ov_deg: dict[int, int] = {}
            for a, b in cur_ov_pairs:
                ov_deg[a] = ov_deg.get(a, 0) + 1
                ov_deg[b] = ov_deg.get(b, 0) + 1
            if rng.random() < 0.7:
                fa, fb = max(cur_ov_pairs, key=lambda p: ov_deg[p[0]] + ov_deg[p[1]])
            else:
                fa, fb = rng.choice(cur_ov_pairs)

            path = nx.shortest_path(cur_tree, fa, fb)
            path_edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
            # Prefer cutting mountain or cross-region edges along the conflict path first
            path_edges.sort(
                key=lambda e: (
                    0 if dual[e[0]][e[1]]["direction"] == "mountain" else 1,
                    0 if face_regions[e[0]] != face_regions[e[1]] else 1,
                    -dual[e[0]][e[1]]["angle"],
                )
            )
            if stagnant >= 8:
                rng.shuffle(path_edges)

            best_move: (
                tuple[
                    tuple[int, int, int],
                    list[tuple[int, int]],
                    tuple[int, int],
                    tuple[int, int],
                ]
                | None
            ) = None
            for rem_u, rem_v in path_edges[:8]:
                cur_tree.remove_edge(rem_u, rem_v)
                comp_a = nx.node_connected_component(cur_tree, rem_u)
                bridges = [
                    (x, y)
                    for x, y in all_dual_edges
                    if ((x in comp_a) != (y in comp_a))
                    and not ((x == rem_u and y == rem_v) or (x == rem_v and y == rem_u))
                ]
                bridges.sort(
                    key=lambda e: (
                        0 if dual[e[0]][e[1]]["direction"] == "valley" else 1,
                        0 if face_regions[e[0]] == face_regions[e[1]] else 1,
                        dual[e[0]][e[1]]["angle"],
                        -dual[e[0]][e[1]]["length"],
                    )
                )
                for add_u, add_v in bridges[:10]:
                    cur_tree.add_edge(add_u, add_v)
                    p_cand, cand_has_ov = _unfold_from_fold_tree(
                        mesh,
                        cur_tree,
                        root_face=root_face,
                        heuristic_name="hinged_convex_decomp",
                        face_regions=face_regions,
                    )
                    ov_cand = _overlap_pairs_fast(p_cand) if cand_has_ov else []
                    n_cand = len(ov_cand)
                    add_is_mnt = 1 if dual[add_u][add_v]["direction"] == "mountain" else 0
                    add_cross = 1 if face_regions[add_u] != face_regions[add_v] else 0
                    move_key = (n_cand, add_is_mnt, add_cross)
                    cur_tree.remove_edge(add_u, add_v)
                    if best_move is None or move_key < best_move[0]:
                        best_move = (move_key, ov_cand, (rem_u, rem_v), (add_u, add_v))
                        if n_cand == 0 and add_is_mnt == 0:
                            break
                cur_tree.add_edge(rem_u, rem_v)
                if best_move is not None and best_move[0][0] == 0:
                    break

            if best_move is not None and (
                best_move[0][0] < cur_ov
                or (best_move[0][0] == cur_ov and stagnant < 12 and rng.random() < 0.35)
                or (stagnant >= 12 and best_move[0][0] <= cur_ov + 2)
            ):
                n_cand = best_move[0][0]
                _, ov_cand, (ru, rv), (au, av) = best_move
                cur_tree.remove_edge(ru, rv)
                cur_tree.add_edge(au, av)
                stagnant = 0 if n_cand < cur_ov else stagnant + 1
                cur_ov = n_cand
                cur_ov_pairs = ov_cand
            else:
                stagnant += 1

        if cur_ov > 0:
            continue

        # Post-refinement: try swapping any remaining mountain fold for an overlap-free valley fold
        mnt_edges = [
            (u, v) for u, v in cur_tree.edges() if dual[u][v]["direction"] == "mountain"
        ]
        mnt_edges.sort(key=lambda e: dual[e[0]][e[1]]["angle"], reverse=True)
        for mu, mv in mnt_edges:
            if not cur_tree.has_edge(mu, mv):
                continue
            cur_tree.remove_edge(mu, mv)
            comp_a = nx.node_connected_component(cur_tree, mu)
            val_bridges = [
                (x, y)
                for x, y in all_dual_edges
                if ((x in comp_a) != (y in comp_a)) and dual[x][y]["direction"] == "valley"
            ]
            val_bridges.sort(
                key=lambda e: (
                    0 if face_regions[e[0]] == face_regions[e[1]] else 1,
                    -dual[e[0]][e[1]]["length"],
                )
            )
            swapped = False
            for au, av in val_bridges[:12]:
                cur_tree.add_edge(au, av)
                _, cand_ov = _unfold_from_fold_tree(
                    mesh,
                    cur_tree,
                    root_face=root_face,
                    heuristic_name="hinged_convex_decomp",
                    face_regions=face_regions,
                )
                if not cand_ov:
                    swapped = True
                    break
                cur_tree.remove_edge(au, av)
            if not swapped:
                cur_tree.add_edge(mu, mv)

        final_piece, final_ov = _unfold_from_fold_tree(
            mesh,
            cur_tree,
            root_face=root_face,
            heuristic_name="hinged_convex_decomp",
            face_regions=face_regions,
        )
        if final_ov:
            continue

        # Pass 2: Reduce cross-mountain bowstring stretch while keeping overlap == 0 and
        # never increasing the mountain fold count.
        cur_mnt = _mountain_fold_count(final_piece)
        cur_bow = _tree_bowstring_cost(cur_tree, dual, final_piece)
        for _ in range(25):
            mnt_set = {
                frozenset((u, v))
                for u, v in cur_tree.edges()
                if dual[u][v]["direction"] == "mountain"
            }
            f_pos = {
                (f.face_id, vid): pt
                for f in final_piece.faces
                for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True)
            }
            worst_cuts: list[tuple[float, int, int, list[int]]] = []
            for fa, fb, d in dual.edges(data=True):
                if cur_tree.has_edge(fa, fb):
                    continue
                u, _ = d["edge"]
                path = nx.shortest_path(cur_tree, fa, fb)
                n_mnt = sum(
                    1 for i in range(len(path) - 1) if frozenset((path[i], path[i + 1])) in mnt_set
                )
                pa, pb = f_pos[(fa, u)], f_pos[(fb, u)]
                dist = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
                worst_cuts.append((dist * (1.0 + 12.0 * (n_mnt**2)), fa, fb, path))
            worst_cuts.sort(reverse=True)

            improved = False
            for _, fa, fb, path in worst_cuts[:8]:
                add_is_mnt = dual[fa][fb]["direction"] == "mountain"
                cyc_edges = [(path[i], path[i + 1]) for i in range(len(path) - 1)]
                if add_is_mnt:
                    # Only add a mountain edge if we can remove a mountain edge on the cycle
                    cyc_edges = [
                        e for e in cyc_edges if dual[e[0]][e[1]]["direction"] == "mountain"
                    ]
                if not cyc_edges:
                    continue
                cyc_edges.sort(
                    key=lambda e: (
                        0 if dual[e[0]][e[1]]["direction"] == "mountain" else 1,
                        -dual[e[0]][e[1]]["angle"],
                    )
                )
                cur_tree.add_edge(fa, fb)
                for ru, rv in cyc_edges[:6]:
                    cur_tree.remove_edge(ru, rv)
                    p_cand, cand_ov = _unfold_from_fold_tree(
                        mesh,
                        cur_tree,
                        root_face=root_face,
                        heuristic_name="hinged_convex_decomp",
                        face_regions=face_regions,
                    )
                    if not cand_ov:
                        new_mnt = _mountain_fold_count(p_cand)
                        new_bow = _tree_bowstring_cost(cur_tree, dual, p_cand)
                        if (new_mnt, new_bow) < (cur_mnt, cur_bow - 50.0):
                            cur_mnt, cur_bow, final_piece = new_mnt, new_bow, p_cand
                            improved = True
                            break
                    cur_tree.add_edge(ru, rv)
                if improved:
                    break
                cur_tree.remove_edge(fa, fb)
            if not improved:
                break

        score = (cur_mnt, cur_bow + 0.25 * _piece_bbox_area(final_piece))
        if best_score is None or score < best_score:
            best_score = score
            best_piece = final_piece

    return best_piece


def unfold_mesh(mesh: PolyMesh, *, directions_per_heuristic: int = 24) -> list[UnfoldedPiece]:
    """Unfold `mesh` into one or more overlap-free 2D pieces.

    For convex meshes, tries PullupStructs heuristics in order:
      1. steepest-edge cut tree
      2. greatest-increase cut tree
      3. largest-face BFS (and max-edge MST fallback)

    For non-convex meshes (or if convex heuristics overlap), uses single-sheet hinged
    convex sub-shell decomposition (`hinged_convex_decomp`), keeping all convex chunks
    on one connected piece of paper with minimal mountain bridge hinges.
    """
    if not mesh.is_convex:
        hinged = _unfold_hinged_convex_decomposition(mesh)
        if hinged is not None:
            return [hinged]

    root_face = _choose_root_face(mesh)

    dirs = _fibonacci_directions(directions_per_heuristic)

    for mode in ("steepest_edge", "greatest_increase"):
        valid_candidates: list[UnfoldedPiece] = []
        for d in dirs:
            fold_tree = _primal_cut_tree_to_dual_fold_tree(mesh, d, mode=mode)
            if fold_tree is None:
                continue
            piece, has_overlap = _unfold_from_fold_tree(
                mesh, fold_tree, root_face=root_face, heuristic_name=mode
            )
            if not has_overlap:
                valid_candidates.append(piece)
        if valid_candidates:
            best = min(valid_candidates, key=_piece_bbox_area)
            return [best]

    bfs_piece = _try_largest_face_bfs(mesh, root_face=root_face)
    if bfs_piece is not None:
        return [bfs_piece]

    # Final fallback even for edge-case convex meshes
    hinged_fallback = _unfold_hinged_convex_decomposition(mesh, root_face=root_face)
    if hinged_fallback is not None:
        return [hinged_fallback]

    raise UnfoldError(
        "All unfolding heuristics produced overlapping nets. "
        "Try adjusting --target-faces or enabling --convex-hull."
    )
