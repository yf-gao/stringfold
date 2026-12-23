"""M2: Isometric unfolding of polygonal 3D meshes into overlap-free 2D nets."""

from __future__ import annotations

from collections import deque

import networkx as nx
import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon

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


def _choose_root_face(mesh: PolyMesh) -> int:
    """Pick a stable root face: prefer the largest flat bottom face (n_z < -0.7), else largest."""
    bottom_candidates = [
        fi for fi, n in enumerate(mesh.face_normals) if n[2] < -0.7
    ]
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
            )
            placed_polys[fj] = ShapelyPolygon(c_pts2)
            queue.append(fj)

    # Overlap test across all pairs of placed faces
    face_ids = sorted(placed_faces.keys())
    has_overlap = False
    for idx_a in range(len(face_ids)):
        pa_poly = placed_polys[face_ids[idx_a]]
        for idx_b in range(idx_a + 1, len(face_ids)):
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
    piece = UnfoldedPiece(
        piece_id=piece_id,
        root_face_id=root_face,
        heuristic=heuristic_name,
        faces=[placed_faces[fi] for fi in face_ids],
        edges=edges_2d,
        total_area_mm2=total_area,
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


def unfold_mesh(mesh: PolyMesh, *, directions_per_heuristic: int = 24) -> list[UnfoldedPiece]:
    """Unfold `mesh` into one or more overlap-free 2D pieces.

    Tries PullupStructs heuristics in order:
      1. steepest-edge cut tree
      2. greatest-increase cut tree
      3. largest-face BFS (and max-edge MST fallback)

    Among overlap-free candidates from the first succeeding heuristic, selects the most
    compact bounding box to fit nicely onto an A4 sheet.
    """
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

    raise UnfoldError(
        "All unfolding heuristics produced overlapping nets. "
        "Try reducing --target-faces, enabling --convex-hull, or wait for M5 mesh splitting."
    )
