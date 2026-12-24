"""M1: Mesh ingestion, cleanup, convexity-preserving decimation, and coplanar facet merging."""

from __future__ import annotations

import heapq
import math
from collections import defaultdict
from pathlib import Path

import fast_simplification
import networkx as nx
import numpy as np
import shapely
import trimesh
from scipy.optimize import linprog
from scipy.spatial import HalfspaceIntersection, cKDTree
from shapely.geometry import Polygon as ShapelyPolygon

from stringfold.schema import MeshDiagnostics, PolyMesh


class MeshError(ValueError):
    """Raised when an input 3D mesh violates required manifold/watertight constraints."""


def _geometry_only_trimesh(geom: trimesh.Trimesh) -> trimesh.Trimesh:
    """Return a copy of a Trimesh stripped of textures/materials (avoids optional PIL)."""
    return trimesh.Trimesh(
        vertices=np.asarray(geom.vertices, dtype=float),
        faces=np.asarray(geom.faces, dtype=int),
        process=False,
    )


def load_trimesh(mesh_path: Path) -> trimesh.Trimesh:
    """Load an OBJ, STL, or PLY file as a single geometry-only Trimesh."""
    # Skip material/texture loading so OBJs with mtllib/usemtl never require Pillow (PIL).
    loaded = trimesh.load(mesh_path, skip_materials=True)
    if isinstance(loaded, trimesh.Scene):
        geoms: list[trimesh.Trimesh] = []
        for node_name in loaded.graph.nodes_geometry:
            transform, geom_name = loaded.graph[node_name]
            geom = loaded.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0 and len(geom.faces) > 0:
                part = _geometry_only_trimesh(geom)
                if transform is not None:
                    part.apply_transform(transform)
                geoms.append(part)
        if not geoms:
            geoms = [
                _geometry_only_trimesh(g)
                for g in loaded.geometry.values()
                if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0 and len(g.faces) > 0
            ]
        if not geoms:
            raise MeshError(f"No triangle mesh geometry found in '{mesh_path}'.")
        mesh = geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = _geometry_only_trimesh(loaded)
    else:
        raise MeshError(f"Unsupported mesh type loaded from '{mesh_path}': {type(loaded)}")

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise MeshError(f"Mesh '{mesh_path}' is empty.")
    return mesh


def _clean_mesh(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, int]:
    """Merge duplicate vertices, remove degenerate faces, and keep largest component."""
    cleaned = mesh.copy()
    cleaned.merge_vertices()
    cleaned.update_faces(cleaned.nondegenerate_faces())
    cleaned.update_faces(cleaned.unique_faces())
    cleaned.remove_unreferenced_vertices()

    components = cleaned.split(only_watertight=False, repair=False)
    num_components = len(components)
    if num_components == 0:
        raise MeshError("Mesh has no valid connected components after cleaning.")

    # Keep the largest component by surface area (ties broken by face count)
    largest = max(components, key=lambda c: (float(c.area), len(c.faces)))
    largest.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(largest)
    if largest.is_watertight:
        trimesh.repair.fix_inversion(largest)
    return largest, num_components


def _check_manifold_watertight(mesh: trimesh.Trimesh) -> None:
    """Validate that a triangulated mesh is closed, manifold, and consistently oriented."""
    reasons: list[str] = []
    if not mesh.is_watertight:
        reasons.append("mesh is not watertight (has open boundary edges or cracks)")
    if not mesh.is_winding_consistent:
        reasons.append("mesh has inconsistent face winding or non-manifold edges")

    # Verify every undirected edge is incident to exactly 2 faces
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for f in mesh.faces:
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            edge_counts[(min(a, b), max(a, b))] += 1
    non_manifold = sum(1 for c in edge_counts.values() if c != 2)
    if non_manifold > 0:
        reasons.append(f"{non_manifold} edges are not shared by exactly 2 faces")

    if reasons:
        raise MeshError("Invalid mesh topology: " + "; ".join(reasons) + ".")


def _group_coplanar_triangles(
    mesh: trimesh.Trimesh,
    angle_tol_deg: float = 0.5,
) -> list[list[int]]:
    """Group connected coplanar triangles using normal angle tolerance."""
    n_faces = len(mesh.faces)
    normals = np.asarray(mesh.face_normals, dtype=float)
    cos_tol = float(np.cos(np.radians(angle_tol_deg)))

    g = nx.Graph()
    g.add_nodes_from(range(n_faces))
    for f0, f1 in mesh.face_adjacency:
        dot = float(np.dot(normals[f0], normals[f1]))
        if dot >= cos_tol:
            g.add_edge(int(f0), int(f1))

    return [sorted(comp) for comp in nx.connected_components(g)]


def _extract_polygon_loop(
    mesh: trimesh.Trimesh,
    tri_indices: list[int],
) -> list[int]:
    """Extract the ordered CCW boundary vertex loop of a coplanar triangle group."""
    directed: set[tuple[int, int]] = set()
    for fi in tri_indices:
        tri = mesh.faces[fi]
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            if (v, u) in directed:
                directed.remove((v, u))
            else:
                directed.add((u, v))

    if not directed:
        raise MeshError("Degenerate coplanar facet with empty boundary.")

    next_map: dict[int, list[int]] = defaultdict(list)
    for u, v in directed:
        next_map[u].append(v)

    if any(len(vs) != 1 for vs in next_map.values()):
        raise MeshError(
            "Coplanar facet has non-simple boundary (hole or pinch vertex); "
            "try --convex-hull or clean the mesh."
        )

    start = min(next_map.keys())
    loop = [start]
    curr = next_map[start][0]
    while curr != start:
        loop.append(curr)
        curr = next_map[curr][0]
        if len(loop) > len(directed) + 1:
            raise MeshError("Failed to close coplanar facet boundary loop.")

    if len(loop) != len(directed):
        raise MeshError("Coplanar facet boundary has disconnected loops (holes not supported).")

    return loop


def _simplify_convex(
    mesh: trimesh.Trimesh,
    target_faces: int,
    angle_tol_deg: float = 0.5,
) -> trimesh.Trimesh:
    """Apply convex hull and, if still above target_faces, decimate while preserving convexity."""
    hull = mesh.convex_hull
    trimesh.repair.fix_normals(hull)

    groups = _group_coplanar_triangles(hull, angle_tol_deg=angle_tol_deg)
    if len(groups) <= target_faces:
        return hull

    # Decimate the hull triangulated mesh, then re-hull to guarantee strict convexity.
    # Because re-hulling can merge or drop triangles, binary-search/step reduction cleanly.
    verts = np.asarray(hull.vertices, dtype=np.float32)
    faces = np.asarray(hull.faces, dtype=np.int32)
    n_tris = len(faces)

    best_hull = hull
    best_diff = abs(len(groups) - target_faces)

    # Try a handful of target triangle counts around target_faces
    candidates = [
        target_faces,
        int(target_faces * 0.85),
        int(target_faces * 1.15),
        int(target_faces * 0.7),
        int(target_faces * 0.55),
    ]
    for desired_tris in candidates:
        desired_tris = max(4, min(desired_tris, n_tris - 1))
        reduction = max(0.05, min(0.98, 1.0 - desired_tris / n_tris))
        try:
            v_out, f_out = fast_simplification.simplify(
                verts,
                faces,
                target_reduction=reduction,
                agg=7,
            )
            if len(v_out) < 4 or len(f_out) < 4:
                continue
            cand = trimesh.convex.convex_hull(np.asarray(v_out, dtype=float))
            trimesh.repair.fix_normals(cand)
            cand_groups = _group_coplanar_triangles(cand, angle_tol_deg=angle_tol_deg)
            diff = abs(len(cand_groups) - target_faces)
            # Prefer <= target_faces * 1.15 and closest to target_faces
            if diff < best_diff or (
                len(cand_groups) <= int(target_faces * 1.15)
                and len(_group_coplanar_triangles(best_hull, angle_tol_deg=angle_tol_deg))
                > int(target_faces * 1.15)
            ):
                best_hull = cand
                best_diff = diff
        except Exception:
            continue

    return best_hull


def _simplify_manifold_qem(
    mesh: trimesh.Trimesh,
    target_faces: int,
) -> trimesh.Trimesh:
    """Topology-preserving QEM edge collapse that strictly enforces closed 2-manifoldness.

    Uses the exact link condition (|N(u) ∩ N(v)| == 2) and normal-inversion rejection so
    non-convex meshes stay watertight and genus-preserving at any target face count.
    """
    verts = np.asarray(mesh.vertices, dtype=float).copy()
    faces_arr = np.asarray(mesh.faces, dtype=int)
    n_v = len(verts)
    n_f = len(faces_arr)
    if n_f <= target_faces:
        return mesh.copy()

    active_f = [True] * n_f
    faces = [list(map(int, f)) for f in faces_arr]
    v_faces: list[set[int]] = [set() for _ in range(n_v)]
    v_adj: list[set[int]] = [set() for _ in range(n_v)]
    active_v = [True] * n_v
    v_ver = [0] * n_v

    for fi, (a, b, c) in enumerate(faces):
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)
        v_adj[a].update((b, c))
        v_adj[b].update((a, c))
        v_adj[c].update((a, b))

    # Feature-preserving quadrics: weight sharp convex tips (ears, snout, tail, paws) using
    # Gaussian angle defect (2*pi - angle_sum) so iconic silhouette features survive decimation.
    ang_sum = np.zeros(n_v, dtype=float)
    f_normals = np.zeros((n_f, 3), dtype=float)
    f_areas = np.zeros(n_f, dtype=float)
    for fi, (a, b, c) in enumerate(faces):
        p0, p1, p2 = verts[a], verts[b], verts[c]
        n = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(n))
        if nl < 1e-12:
            continue
        f_areas[fi] = 0.5 * nl
        f_normals[fi] = n / nl
        pts_tri = (p0, p1, p2)
        ids_tri = (a, b, c)
        for k in range(3):
            e1 = pts_tri[(k - 1) % 3] - pts_tri[k]
            e2 = pts_tri[(k + 1) % 3] - pts_tri[k]
            d1 = float(np.linalg.norm(e1))
            d2 = float(np.linalg.norm(e2))
            if d1 > 1e-12 and d2 > 1e-12:
                ang_sum[ids_tri[k]] += math.acos(
                    float(np.clip(np.dot(e1, e2) / (d1 * d2), -1.0, 1.0))
                )

    angle_defect = np.maximum(0.0, 2.0 * np.pi - ang_sum)
    v_feat = 1.0 + 12.0 * (angle_defect**2)

    quadrics = np.zeros((n_v, 4, 4), dtype=float)
    for fi, (a, b, c) in enumerate(faces):
        n = f_normals[fi]
        if float(np.linalg.norm(n)) < 0.5:
            continue
        d = -float(np.dot(n, verts[a]))
        plane = np.array([n[0], n[1], n[2], d], dtype=float)
        kp = np.outer(plane, plane)
        w_base = max(float(f_areas[fi]), 1e-4)
        for vid in (a, b, c):
            quadrics[vid] += (w_base + 2.0 * float(v_feat[vid])) * kp

    def eval_collapse(u: int, v: int) -> tuple[float, np.ndarray]:
        qsum = quadrics[u] + quadrics[v]
        mat_a = qsum[:3, :3]
        vec_b = -qsum[:3, 3]
        cands: list[np.ndarray] = []
        try:
            if abs(float(np.linalg.det(mat_a))) > 1e-10:
                x_opt = np.linalg.solve(mat_a, vec_b)
                mid = 0.5 * (verts[u] + verts[v])
                elen = float(np.linalg.norm(verts[v] - verts[u]))
                if float(np.linalg.norm(x_opt - mid)) <= max(elen * 1.5, 1e-6):
                    cands.append(x_opt)
        except np.linalg.LinAlgError:
            pass
        cands.extend([0.5 * (verts[u] + verts[v]), verts[u], verts[v]])
        best_cost = float("inf")
        best_pos = verts[u]
        for pos in cands:
            h = np.array([pos[0], pos[1], pos[2], 1.0], dtype=float)
            cost = max(0.0, float(h @ qsum @ h))
            if cost < best_cost:
                best_cost = cost
                best_pos = pos
        return best_cost, best_pos

    heap: list[tuple[float, int, int, int, int, float, float, float]] = []
    for u in range(n_v):
        for v in v_adj[u]:
            if u < v:
                cost, pos = eval_collapse(u, v)
                heapq.heappush(
                    heap,
                    (
                        cost,
                        u,
                        v,
                        v_ver[u],
                        v_ver[v],
                        float(pos[0]),
                        float(pos[1]),
                        float(pos[2]),
                    ),
                )

    cur_faces = n_f
    cur_verts = n_v
    while cur_faces > target_faces and cur_verts > 4 and heap:
        _, u, v, vu, vv, px, py, pz = heapq.heappop(heap)
        if not active_v[u] or not active_v[v] or v_ver[u] != vu or v_ver[v] != vv:
            continue
        if v not in v_adj[u]:
            continue
        common = v_adj[u] & v_adj[v]
        if len(common) != 2:
            continue
        if any(len(v_adj[w]) <= 3 for w in common):
            continue
        shared_fs = v_faces[u] & v_faces[v]
        if len(shared_fs) != 2:
            continue

        new_pos = np.array([px, py, pz], dtype=float)
        ok = True
        inc_fs = (v_faces[u] | v_faces[v]) - shared_fs
        for fi in inc_fs:
            a, b, c = faces[fi]
            pa = new_pos if a in (u, v) else verts[a]
            pb = new_pos if b in (u, v) else verts[b]
            pc = new_pos if c in (u, v) else verts[c]
            nn = np.cross(pb - pa, pc - pa)
            nl = float(np.linalg.norm(nn))
            if nl < 1e-10:
                ok = False
                break
            nn /= nl
            if float(np.dot(nn, f_normals[fi])) < 0.2:
                ok = False
                break
        if not ok:
            continue

        verts[u] = new_pos
        quadrics[u] = quadrics[u] + quadrics[v]
        active_v[v] = False
        cur_verts -= 1
        for fi in shared_fs:
            active_f[fi] = False
            cur_faces -= 1
            for w in faces[fi]:
                v_faces[w].discard(fi)

        for fi in list(v_faces[v]):
            if not active_f[fi]:
                continue
            f = faces[fi]
            for idx in range(3):
                if f[idx] == v:
                    f[idx] = u
            v_faces[u].add(fi)
        v_faces[v].clear()

        for fi in v_faces[u]:
            a, b, c = faces[fi]
            nn = np.cross(verts[b] - verts[a], verts[c] - verts[a])
            f_normals[fi] = nn / max(float(np.linalg.norm(nn)), 1e-12)

        for nb in list(v_adj[v]):
            v_adj[nb].discard(v)
            if nb != u:
                v_adj[nb].add(u)
                v_adj[u].add(nb)
        v_adj[u].discard(v)
        v_adj[u].discard(u)
        v_adj[v].clear()

        v_ver[u] += 1
        affected = v_adj[u] | {u}
        for w in affected:
            if w != u:
                v_ver[w] += 1
        pushed: set[tuple[int, int]] = set()
        for w in affected:
            for nb in v_adj[w]:
                ek = (min(w, nb), max(w, nb))
                if ek in pushed:
                    continue
                pushed.add(ek)
                c_new, p_new = eval_collapse(ek[0], ek[1])
                heapq.heappush(
                    heap,
                    (
                        c_new,
                        ek[0],
                        ek[1],
                        v_ver[ek[0]],
                        v_ver[ek[1]],
                        float(p_new[0]),
                        float(p_new[1]),
                        float(p_new[2]),
                    ),
                )

    kept_faces = [faces[i] for i in range(n_f) if active_f[i]]
    out = trimesh.Trimesh(vertices=verts, faces=kept_faces, process=True)
    out.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(out)
    if out.is_watertight:
        trimesh.repair.fix_inversion(out)
    return out


def _detect_symmetry_axis(mesh: trimesh.Trimesh) -> int | None:
    """Return mirror-symmetry axis (0=X, 1=Y, 2=Z) if the mesh is bilaterally symmetric."""
    verts = np.asarray(mesh.vertices, dtype=float)
    if len(verts) < 12:
        return None
    ctr = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    centered = verts - ctr
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if diag < 1e-9:
        return None

    tree = cKDTree(centered)
    best_axis: int | None = None
    best_med = float("inf")
    for axis in (0, 1, 2):
        mirrored = centered.copy()
        mirrored[:, axis] *= -1.0
        dists, _ = tree.query(mirrored)
        med = float(np.median(dists)) / diag
        p90 = float(np.percentile(dists, 90)) / diag
        if med < 0.015 and p90 < 0.08 and med < best_med:
            best_med = med
            best_axis = axis
    return best_axis


def _simplify_symmetric_qem(
    mesh: trimesh.Trimesh,
    target_faces: int,
    sym_axis: int,
) -> trimesh.Trimesh | None:
    """Slice half-mesh along symmetry plane, run feature-preserving QEM, and mirror-stitch.

    Guarantees 100% exact left-right bilateral symmetry while preserving sharp convex tips
    (ears, nose tip, tail) and concave profile creases (snout bridge, mouth/chin dip).
    """
    m = mesh.copy()
    ctr = 0.5 * (m.bounds[0] + m.bounds[1])
    x0 = float(ctr[sym_axis])
    shift = np.zeros(3, dtype=float)
    shift[sym_axis] = -x0
    m.apply_translation(shift)

    plane_n = np.zeros(3, dtype=float)
    plane_n[sym_axis] = 1.0
    half = trimesh.intersections.slice_mesh_plane(
        m, plane_normal=plane_n, plane_origin=np.zeros(3, dtype=float)
    )
    if half is None or len(half.faces) < 4:
        return None
    half.merge_vertices(merge_tex=True, merge_norm=True)
    half.update_faces(half.nondegenerate_faces())
    half.update_faces(half.unique_faces())
    half.remove_unreferenced_vertices()
    comps = half.split(only_watertight=False, repair=False)
    if not comps:
        return None
    half = max(comps, key=lambda c: (float(c.area), len(c.faces)))
    half.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(half)

    verts = np.asarray(half.vertices, dtype=float).copy()
    faces = [list(map(int, f)) for f in half.faces]
    n_v, n_f = len(verts), len(faces)
    half_target = max(6, target_faces // 2)
    if n_f <= half_target:
        return None

    edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces[(min(u, v), max(u, v))].append(fi)
    bnd_edges = {ek for ek, fl in edge_faces.items() if len(fl) == 1}
    if not bnd_edges:
        return None

    is_bnd = [False] * n_v
    for u, v in bnd_edges:
        if abs(verts[u, sym_axis]) > 0.5 or abs(verts[v, sym_axis]) > 0.5:
            return None
        is_bnd[u] = True
        is_bnd[v] = True
        verts[u, sym_axis] = 0.0
        verts[v, sym_axis] = 0.0

    active_f = [True] * n_f
    active_v = [True] * n_v
    v_faces: list[set[int]] = [set() for _ in range(n_v)]
    v_adj: list[set[int]] = [set() for _ in range(n_v)]
    v_ver = [0] * n_v
    for fi, (a, b, c) in enumerate(faces):
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)
        v_adj[a].update((b, c))
        v_adj[b].update((a, c))
        v_adj[c].update((a, b))

    f_normals = np.zeros((n_f, 3), dtype=float)
    f_areas = np.zeros(n_f, dtype=float)
    ang_sum = np.zeros(n_v, dtype=float)
    v_area = np.zeros(n_v, dtype=float)
    for fi, (a, b, c) in enumerate(faces):
        p0, p1, p2 = verts[a], verts[b], verts[c]
        nn = np.cross(p1 - p0, p2 - p0)
        nl = float(np.linalg.norm(nn))
        if nl < 1e-12:
            continue
        f_areas[fi] = 0.5 * nl
        f_normals[fi] = nn / nl
        for vid in (a, b, c):
            v_area[vid] += f_areas[fi] / 3.0
        pts_tri, ids_tri = (p0, p1, p2), (a, b, c)
        for k in range(3):
            e1 = pts_tri[(k - 1) % 3] - pts_tri[k]
            e2 = pts_tri[(k + 1) % 3] - pts_tri[k]
            d1, d2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
            if d1 > 1e-12 and d2 > 1e-12:
                ang_sum[ids_tri[k]] += math.acos(
                    float(np.clip(np.dot(e1, e2) / (d1 * d2), -1.0, 1.0))
                )

    v_dih_sum = np.zeros(n_v, dtype=float)
    v_dih_cnt = np.zeros(n_v, dtype=float)
    for (u, v), fl in edge_faces.items():
        if len(fl) == 2:
            dot = float(np.clip(np.dot(f_normals[fl[0]], f_normals[fl[1]]), -1.0, 1.0))
            ang = math.acos(dot)
            v_dih_sum[u] += ang
            v_dih_cnt[u] += 1.0
            v_dih_sum[v] += ang
            v_dih_cnt[v] += 1.0
    v_dih_mean = v_dih_sum / np.maximum(v_dih_cnt, 1.0)

    bnd_adj: dict[int, list[int]] = defaultdict(list)
    for u, v in bnd_edges:
        bnd_adj[u].append(v)
        bnd_adj[v].append(u)
    profile_turn = np.zeros(n_v, dtype=float)
    for u, nbs in bnd_adj.items():
        if len(nbs) == 2:
            e1 = verts[nbs[0]] - verts[u]
            e2 = verts[nbs[1]] - verts[u]
            d1, d2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
            if d1 > 1e-12 and d2 > 1e-12:
                profile_turn[u] = math.pi - math.acos(
                    float(np.clip(np.dot(e1, e2) / (d1 * d2), -1.0, 1.0))
                )

    expected_ang = np.array([math.pi if is_bnd[i] else 2.0 * math.pi for i in range(n_v)])
    defect = np.abs(expected_ang - ang_sum)
    median_area = float(np.median(v_area)) if n_v > 0 else 1.0
    small_boost = np.clip(median_area / np.maximum(v_area, median_area * 0.15), 0.7, 3.0)
    v_feat = (
        1.0
        + 12.0 * (defect**2)
        + 22.0 * (v_dih_mean**2)
        + 32.0 * (profile_turn**2)
    ) * (0.55 + 0.45 * small_boost)

    quadrics = np.zeros((n_v, 4, 4), dtype=float)
    mean_fa = float(np.mean(f_areas)) if n_f > 0 else 1.0
    for fi, (a, b, c) in enumerate(faces):
        n = f_normals[fi]
        if float(np.linalg.norm(n)) < 0.5:
            continue
        pl = np.array([n[0], n[1], n[2], -float(np.dot(n, verts[a]))], dtype=float)
        kp = np.outer(pl, pl)
        w_area = 0.5 + 0.5 * (float(f_areas[fi]) / max(mean_fa, 1e-6))
        for vid in (a, b, c):
            quadrics[vid] += w_area * float(v_feat[vid]) * kp

    for u, v in bnd_edges:
        ev = verts[v] - verts[u]
        el = float(np.linalg.norm(ev))
        if el < 1e-12:
            continue
        pn = np.cross(plane_n, ev / el)
        pnl = float(np.linalg.norm(pn))
        if pnl < 1e-12:
            continue
        pn /= pnl
        pl = np.array([pn[0], pn[1], pn[2], -float(np.dot(pn, verts[u]))], dtype=float)
        kp = np.outer(pl, pl)
        w_prof = 12.0 + 70.0 * (float(profile_turn[u]) ** 2 + float(profile_turn[v]) ** 2)
        quadrics[u] += w_prof * kp
        quadrics[v] += w_prof * kp

    def eval_collapse(u: int, v: int) -> tuple[float, np.ndarray]:
        qs = quadrics[u] + quadrics[v]
        bu, bv = is_bnd[u], is_bnd[v]
        cands: list[np.ndarray] = []
        if bu and bv:
            cands = [verts[u].copy(), verts[v].copy(), 0.5 * (verts[u] + verts[v])]
            for p in cands:
                p[sym_axis] = 0.0
        elif bu:
            cands = [verts[u].copy()]
        elif bv:
            cands = [verts[v].copy()]
        else:
            mat_a, vec_b = qs[:3, :3], -qs[:3, 3]
            try:
                if abs(float(np.linalg.det(mat_a))) > 1e-10:
                    xo = np.linalg.solve(mat_a, vec_b)
                    mid = 0.5 * (verts[u] + verts[v])
                    elen = float(np.linalg.norm(verts[v] - verts[u]))
                    if xo[sym_axis] > 1e-3 and float(np.linalg.norm(xo - mid)) <= max(
                        elen * 1.3, 1e-6
                    ):
                        cands.append(xo)
            except np.linalg.LinAlgError:
                pass
            cands.extend([verts[u], verts[v], 0.5 * (verts[u] + verts[v])])
        best_cost = float("inf")
        best_pos = cands[0]
        for p in cands:
            h = np.array([p[0], p[1], p[2], 1.0], dtype=float)
            cost = max(0.0, float(h @ qs @ h))
            if cost < best_cost:
                best_cost = cost
                best_pos = p
        return best_cost, best_pos

    heap: list[tuple[float, int, int, int, int, float, float, float]] = []
    for u in range(n_v):
        for v in v_adj[u]:
            if u < v:
                cost, pos = eval_collapse(u, v)
                heapq.heappush(
                    heap, (cost, u, v, 0, 0, float(pos[0]), float(pos[1]), float(pos[2]))
                )

    cur_faces = n_f
    while cur_faces > half_target and heap:
        _, u, v, vu, vv, px, py, pz = heapq.heappop(heap)
        if not active_v[u] or not active_v[v] or v_ver[u] != vu or v_ver[v] != vv:
            continue
        if v not in v_adj[u]:
            continue
        bu, bv = is_bnd[u], is_bnd[v]
        ek = (min(u, v), max(u, v))
        is_eb = ek in bnd_edges
        shared_fs = v_faces[u] & v_faces[v]
        common = v_adj[u] & v_adj[v]

        if is_eb:
            if len(shared_fs) != 1 or len(common) != 1:
                continue
            if len(v_adj[next(iter(common))]) <= 3:
                continue
        else:
            if (bu and bv) or len(shared_fs) != 2 or len(common) != 2:
                continue
            if any(len(v_adj[w]) <= 3 for w in common):
                continue
            if bu != bv:
                intr, bnd_v = (v, u) if bu else (u, v)
                if any(w not in common for w in v_adj[intr] if is_bnd[w] and w != bnd_v):
                    continue

        new_pos = np.array([px, py, pz], dtype=float)
        if bu or bv:
            new_pos[sym_axis] = 0.0
        elif new_pos[sym_axis] <= 1e-3:
            continue

        ok = True
        for fi in (v_faces[u] | v_faces[v]) - shared_fs:
            a, b, c = faces[fi]
            pa = new_pos if a in (u, v) else verts[a]
            pb = new_pos if b in (u, v) else verts[b]
            pc = new_pos if c in (u, v) else verts[c]
            nn = np.cross(pb - pa, pc - pa)
            nl = float(np.linalg.norm(nn))
            if nl < 1e-10 or float(np.dot(nn / nl, f_normals[fi])) < 0.2:
                ok = False
                break
        if not ok:
            continue

        keep, drop = (v, u) if (bv and not bu) else (u, v)
        verts[keep] = new_pos
        quadrics[keep] = quadrics[keep] + quadrics[drop]
        active_v[drop] = False
        if is_eb:
            bnd_edges.discard(ek)
        for nb in list(v_adj[drop]):
            old_ek = (min(drop, nb), max(drop, nb))
            if old_ek in bnd_edges:
                bnd_edges.discard(old_ek)
                if nb != keep:
                    bnd_edges.add((min(keep, nb), max(keep, nb)))

        for fi in shared_fs:
            active_f[fi] = False
            cur_faces -= 1
            for w in faces[fi]:
                v_faces[w].discard(fi)
        for fi in list(v_faces[drop]):
            if not active_f[fi]:
                continue
            f = faces[fi]
            for idx in range(3):
                if f[idx] == drop:
                    f[idx] = keep
            v_faces[keep].add(fi)
        v_faces[drop].clear()
        for fi in v_faces[keep]:
            a, b, c = faces[fi]
            nn = np.cross(verts[b] - verts[a], verts[c] - verts[a])
            f_normals[fi] = nn / max(float(np.linalg.norm(nn)), 1e-12)
        for nb in list(v_adj[drop]):
            v_adj[nb].discard(drop)
            if nb != keep:
                v_adj[nb].add(keep)
                v_adj[keep].add(nb)
        v_adj[keep].discard(drop)
        v_adj[keep].discard(keep)
        v_adj[drop].clear()

        v_ver[keep] += 1
        aff = v_adj[keep] | {keep}
        for w in aff:
            if w != keep:
                v_ver[w] += 1
        pushed: set[tuple[int, int]] = set()
        for w in aff:
            for nb in v_adj[w]:
                k2 = (min(w, nb), max(w, nb))
                if k2 in pushed:
                    continue
                pushed.add(k2)
                cn, pn = eval_collapse(k2[0], k2[1])
                heapq.heappush(
                    heap,
                    (
                        cn,
                        k2[0],
                        k2[1],
                        v_ver[k2[0]],
                        v_ver[k2[1]],
                        float(pn[0]),
                        float(pn[1]),
                        float(pn[2]),
                    ),
                )

    kept_f = [faces[i] for i in range(n_f) if active_f[i]]
    if len(kept_f) < 3:
        return None

    used = sorted({vid for f in kept_f for vid in f})
    remap = {old: idx for idx, old in enumerate(used)}
    v_pos = [verts[old].copy() for old in used]
    f_all = [[remap[a], remap[b], remap[c]] for a, b, c in kept_f]
    mirror_idx: dict[int, int] = {}
    for old in used:
        if is_bnd[old] or abs(verts[old, sym_axis]) < 1e-5:
            v_pos[remap[old]][sym_axis] = 0.0
            mirror_idx[old] = remap[old]
        else:
            mv = verts[old].copy()
            mv[sym_axis] *= -1.0
            mirror_idx[old] = len(v_pos)
            v_pos.append(mv)
    for a, b, c in kept_f:
        f_all.append([mirror_idx[a], mirror_idx[c], mirror_idx[b]])

    full = trimesh.Trimesh(
        vertices=np.array(v_pos, dtype=float), faces=np.array(f_all, dtype=int), process=True
    )
    full.merge_vertices()
    full.update_faces(full.nondegenerate_faces())
    full.update_faces(full.unique_faces())
    full.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(full)
    if full.is_watertight:
        trimesh.repair.fix_inversion(full)
    full.apply_translation(-shift)
    try:
        _check_manifold_watertight(full)
    except MeshError:
        return None
    return full


def _simplify_general(
    mesh: trimesh.Trimesh,
    target_faces: int,
    angle_tol_deg: float = 0.5,
) -> trimesh.Trimesh:
    """Decimate a general watertight non-convex mesh while strictly preserving manifold topology.

    If the mesh is bilaterally symmetric, automatically runs symmetry-preserving half-mesh QEM
    so left/right features (ears, muzzle, cheeks, legs) remain exact mirrors.
    """
    groups = _group_coplanar_triangles(mesh, angle_tol_deg=angle_tol_deg)
    if len(groups) <= target_faces:
        return mesh

    work = mesh
    # For very high-poly inputs (> 3000 tris), pre-decimate gently if topology stays clean
    if len(work.faces) > 3000 and target_faces < len(work.faces) // 3:
        pre_target = max(1500, target_faces * 4)
        reduction = max(0.05, min(0.95, 1.0 - pre_target / len(work.faces)))
        try:
            v_out, f_out = fast_simplification.simplify(
                np.asarray(work.vertices, dtype=np.float32),
                np.asarray(work.faces, dtype=np.int32),
                target_reduction=reduction,
                agg=5,
            )
            cand = trimesh.Trimesh(
                vertices=np.asarray(v_out, dtype=float), faces=f_out, process=True
            )
            trimesh.repair.fix_normals(cand)
            _check_manifold_watertight(cand)
            work = cand
        except Exception:
            pass

    sym_axis = _detect_symmetry_axis(work)
    if sym_axis is not None:
        sym_mesh = _simplify_symmetric_qem(work, target_faces=target_faces, sym_axis=sym_axis)
        if sym_mesh is not None:
            return sym_mesh

    simplified = _simplify_manifold_qem(work, target_faces=target_faces)
    _check_manifold_watertight(simplified)
    return simplified


def _face_2d_frame(
    verts_3d: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orthonormal 2D basis (origin, u_axis, v_axis) for a planar 3D polygon."""
    origin = verts_3d[0]
    edge = verts_3d[1] - verts_3d[0]
    edge_len = float(np.linalg.norm(edge))
    if edge_len < 1e-12:
        raise MeshError("Degenerate zero-length polygon edge.")
    u_axis = edge / edge_len
    n_unit = normal / float(np.linalg.norm(normal))
    v_axis = np.cross(n_unit, u_axis)
    v_axis = v_axis / float(np.linalg.norm(v_axis))
    return origin, u_axis, v_axis


def _polygon_area_and_inradius(
    verts_3d: np.ndarray,
    normal: np.ndarray,
) -> tuple[float, float]:
    """Project a planar 3D polygon into 2D and return (area_mm2, max_inscribed_radius_mm)."""
    origin, u_axis, v_axis = _face_2d_frame(verts_3d, normal)
    rel = verts_3d - origin
    pts_2d = np.column_stack([rel @ u_axis, rel @ v_axis])
    poly = ShapelyPolygon(pts_2d)
    if not poly.is_valid:
        poly = poly.buffer(0)
    area = float(poly.area)
    if area <= 1e-12:
        return 0.0, 0.0
    # Pole of inaccessibility gives the exact center of the largest inscribed circle
    center_pt = shapely.ops.polylabel(poly, tolerance=0.05)
    inradius = float(poly.boundary.distance(center_pt))
    return area, inradius


def _face_polygons_and_inradii(
    mesh: trimesh.Trimesh,
    angle_tol_deg: float = 0.5,
) -> list[tuple[float, float, list[int], np.ndarray]]:
    """Return (inradius_mm, area_mm2, vertex_loop, unit_normal) for each coplanar polygon face."""
    raw_groups = _group_coplanar_triangles(mesh, angle_tol_deg=angle_tol_deg)
    verts = np.asarray(mesh.vertices, dtype=float)
    tri_areas_all = np.asarray(mesh.area_faces, dtype=float)
    tri_normals_all = np.asarray(mesh.face_normals, dtype=float)

    results: list[tuple[float, float, list[int], np.ndarray]] = []
    for grp in raw_groups:
        sub_groups: list[tuple[list[int], list[int]]] = []
        try:
            loop = _extract_polygon_loop(mesh, grp)
            sub_groups.append((grp, loop))
        except MeshError:
            for fi in grp:
                sub_groups.append(([fi], [int(v) for v in mesh.faces[fi]]))

        for sub_grp, loop in sub_groups:
            avg_n = np.sum(tri_normals_all[sub_grp] * tri_areas_all[sub_grp][:, None], axis=0)
            norm_len = float(np.linalg.norm(avg_n))
            if norm_len < 1e-12:
                continue
            unit_n = avg_n / norm_len
            area, inradius = _polygon_area_and_inradius(verts[loop], unit_n)
            results.append((inradius, area, loop, unit_n))
    return results


def _find_interior_point(halfspaces: np.ndarray, guess: np.ndarray) -> np.ndarray | None:
    """Return a strictly interior point `x` with `max(A @ x + b) < -1e-6`, or None."""
    if float(np.max(halfspaces[:, :3] @ guess + halfspaces[:, 3])) < -1e-6:
        return guess
    # Chebyshev center LP: maximize r subject to n_i . x + r <= d_i
    n_hs = len(halfspaces)
    c = np.array([0.0, 0.0, 0.0, -1.0], dtype=float)
    a_ub = np.column_stack([halfspaces[:, :3], np.ones(n_hs, dtype=float)])
    b_ub = -halfspaces[:, 3]
    res = linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        bounds=[(None, None), (None, None), (None, None), (0.0, None)],
    )
    if res.success and res.x is not None and float(res.x[3]) > 1e-6:
        pt = np.asarray(res.x[:3], dtype=float)
        if float(np.max(halfspaces[:, :3] @ pt + halfspaces[:, 3])) < -1e-6:
            return pt
    return None


def _prune_slivers_convex(
    mesh: trimesh.Trimesh,
    min_inradius_mm: float,
    angle_tol_deg: float = 0.5,
    max_step_vol_err: float = 0.08,
    max_total_vol_err: float = 0.15,
) -> trimesh.Trimesh:
    """Iteratively eliminate convex-hull sliver faces with inradius < min_inradius_mm.

    For each sliver face, tries half-space deletion (extending adjacent faces to meet cleanly),
    single-vertex deletion, and shortest-edge collapse, keeping the strictly convex, planar,
    watertight candidate with minimal volume deviation.
    """
    if min_inradius_mm <= 0.0:
        return mesh

    cur = mesh.copy()
    orig_vol = abs(float(cur.volume))
    if orig_vol <= 1e-12:
        return cur
    orig_bounds = np.asarray(cur.bounds, dtype=float)
    orig_diag = float(np.linalg.norm(orig_bounds[1] - orig_bounds[0]))
    orig_max_ext = float(max(np.asarray(cur.extents, dtype=float)))

    initial_info = _face_polygons_and_inradii(cur, angle_tol_deg=angle_tol_deg)
    max_iters = max(64, len(initial_info) * 2)

    for _ in range(max_iters):
        finfo = _face_polygons_and_inradii(cur, angle_tol_deg=angle_tol_deg)
        if len(finfo) <= 4:
            break
        indexed = sorted(enumerate(finfo), key=lambda item: item[1][0])
        cur_min_inr = indexed[0][1][0]
        if cur_min_inr >= min_inradius_mm:
            break

        cur_small_count = sum(1 for _, (inr, _, _, _) in indexed if inr < min_inradius_mm)
        cur_face_count = len(finfo)
        cur_vol = abs(float(cur.volume))
        verts = np.asarray(cur.vertices, dtype=float)
        centroid = verts.mean(axis=0)

        # Build full H-rep once per step: n . x - d <= 0 -> [nx, ny, nz, -d]
        hs_all = np.array(
            [
                [n[0], n[1], n[2], -float(np.dot(n, verts[loop[0]]))]
                for _, _, loop, n in finfo
            ],
            dtype=float,
        )

        moved = False
        for target_idx, (target_inr, _, target_loop, _) in indexed:
            if target_inr >= min_inradius_mm:
                break

            candidates: list[trimesh.Trimesh] = []

            # 1. Half-space deletion (drops sliver plane; adjacent faces extend to intersect)
            if len(hs_all) > 4:
                hs_sub = np.delete(hs_all, target_idx, axis=0)
                interior_pt = _find_interior_point(hs_sub, centroid)
                if interior_pt is not None:
                    try:
                        hi = HalfspaceIntersection(hs_sub, interior_pt)
                        inter = np.asarray(hi.intersections, dtype=float)
                        if len(inter) >= 4 and np.all(np.isfinite(inter)):
                            margin = orig_diag * 0.25
                            if np.all(inter >= orig_bounds[0] - margin) and np.all(
                                inter <= orig_bounds[1] + margin
                            ):
                                cand = trimesh.convex.convex_hull(inter)
                                trimesh.repair.fix_normals(cand)
                                candidates.append(cand)
                    except Exception:
                        pass

            # 2. Drop individual vertices of the sliver face and re-hull
            unique_loop = list(dict.fromkeys(target_loop))
            for vid in unique_loop:
                if len(verts) - 1 < 4:
                    continue
                try:
                    cand = trimesh.convex.convex_hull(np.delete(verts, vid, axis=0))
                    trimesh.repair.fix_normals(cand)
                    candidates.append(cand)
                except Exception:
                    continue

            # 3. Collapse the shortest edge of the sliver face to its midpoint and re-hull
            if len(unique_loop) >= 2 and len(verts) - 1 >= 4:
                best_edge: tuple[int, int] | None = None
                best_elen = float("inf")
                n_loop = len(target_loop)
                for k in range(n_loop):
                    a, b = target_loop[k], target_loop[(k + 1) % n_loop]
                    if a == b:
                        continue
                    el = float(np.linalg.norm(verts[b] - verts[a]))
                    if el < best_elen:
                        best_elen = el
                        best_edge = (a, b)
                if best_edge is not None:
                    a, b = best_edge
                    mid = 0.5 * (verts[a] + verts[b])
                    pts = np.vstack([np.delete(verts, [a, b], axis=0), mid])
                    try:
                        cand = trimesh.convex.convex_hull(pts)
                        trimesh.repair.fix_normals(cand)
                        candidates.append(cand)
                    except Exception:
                        pass

            best_choice: tuple[tuple[float, int, int, float], trimesh.Trimesh] | None = None
            for cand in candidates:
                if not cand.is_watertight or not cand.is_volume:
                    continue
                c_vol = abs(float(cand.volume))
                if c_vol <= 1e-12:
                    continue
                if float(max(np.asarray(cand.extents, dtype=float))) > orig_max_ext * 1.15:
                    continue
                step_err = abs(c_vol - cur_vol) / max(cur_vol, 1e-6)
                total_err = abs(c_vol - orig_vol) / max(orig_vol, 1e-6)
                if step_err > max_step_vol_err or total_err > max_total_vol_err:
                    continue

                c_info = _face_polygons_and_inradii(cand, angle_tol_deg=angle_tol_deg)
                if len(c_info) < 4:
                    continue
                c_min_inr = min(x[0] for x in c_info)
                c_small_count = sum(1 for x in c_info if x[0] < min_inradius_mm)
                c_face_count = len(c_info)

                # Must make strict progress on inradius or sliver/face count without regressing
                if c_min_inr < cur_min_inr - 1e-4:
                    continue
                makes_progress = (
                    c_min_inr > cur_min_inr + 1e-4
                    or c_small_count < cur_small_count
                    or c_face_count < cur_face_count
                )
                if not makes_progress:
                    continue

                score = (round(step_err, 4), c_small_count, c_face_count, -c_min_inr)
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, cand)

            if best_choice is not None:
                cur = best_choice[1]
                moved = True
                break

        if not moved:
            break

    return cur


def _prune_slivers_general(
    mesh: trimesh.Trimesh,
    min_inradius_mm: float,
    angle_tol_deg: float = 0.5,
    max_step_vol_err: float = 0.08,
    max_total_vol_err: float = 0.15,
) -> trimesh.Trimesh:
    """Iteratively eliminate sliver faces (inradius < min_inradius_mm) on a general manifold mesh.

    Uses topology-preserving edge collapse (exact link condition + normal-inversion guard) and
    nearly-coplanar diagonal edge flips for flat obtuse cap triangles.
    """
    if min_inradius_mm <= 0.0:
        return mesh

    cur = mesh.copy()
    orig_vol = abs(float(cur.volume))
    if orig_vol <= 1e-12:
        return cur

    initial_info = _face_polygons_and_inradii(cur, angle_tol_deg=angle_tol_deg)
    best_mesh = cur.copy()
    best_min_inr = min((x[0] for x in initial_info), default=0.0)
    max_iters = max(64, len(initial_info) * 2)
    cos_flip_tol = float(np.cos(np.radians(15.0)))

    for _ in range(max_iters):
        finfo = _face_polygons_and_inradii(cur, angle_tol_deg=angle_tol_deg)
        if len(finfo) <= 4:
            break
        finfo.sort(key=lambda x: x[0])
        cur_min_inr = finfo[0][0]
        if cur_min_inr >= min_inradius_mm:
            break

        cur_small_count = sum(1 for x in finfo if x[0] < min_inradius_mm)
        cur_face_count = len(finfo)
        cur_vol = abs(float(cur.volume))

        verts = np.asarray(cur.vertices, dtype=float)
        faces = [list(map(int, f)) for f in cur.faces]
        f_normals = np.asarray(cur.face_normals, dtype=float)
        n_v = len(verts)

        v_faces: list[set[int]] = [set() for _ in range(n_v)]
        v_adj: list[set[int]] = [set() for _ in range(n_v)]
        for fi, (a, b, c) in enumerate(faces):
            v_faces[a].add(fi)
            v_faces[b].add(fi)
            v_faces[c].add(fi)
            v_adj[a].update((b, c))
            v_adj[b].update((a, c))
            v_adj[c].update((a, b))

        moved = False
        for target_inr, _, target_loop, _ in finfo:
            if target_inr >= min_inradius_mm:
                break

            # Collect unique boundary edges of this sliver polygon sorted by length
            edge_map: dict[tuple[int, int], float] = {}
            n_loop = len(target_loop)
            for k in range(n_loop):
                u = target_loop[k]
                v = target_loop[(k + 1) % n_loop]
                if u == v or v not in v_adj[u]:
                    continue
                ek = (min(u, v), max(u, v))
                if ek not in edge_map:
                    edge_map[ek] = float(np.linalg.norm(verts[v] - verts[u]))

            sorted_edges = sorted(edge_map.items(), key=lambda kv: kv[1])
            candidates: list[trimesh.Trimesh] = []

            # 1. Manifold edge collapse along the polygon's edges
            for (u, v), _ in sorted_edges:
                common = v_adj[u] & v_adj[v]
                if len(common) != 2 or any(len(v_adj[w]) <= 3 for w in common):
                    continue
                shared_fs = v_faces[u] & v_faces[v]
                if len(shared_fs) != 2:
                    continue
                inc_fs = (v_faces[u] | v_faces[v]) - shared_fs

                for pos in (0.5 * (verts[u] + verts[v]), verts[u], verts[v]):
                    ok = True
                    for fi in inc_fs:
                        a, b, c = faces[fi]
                        pa = pos if a in (u, v) else verts[a]
                        pb = pos if b in (u, v) else verts[b]
                        pc = pos if c in (u, v) else verts[c]
                        nn = np.cross(pb - pa, pc - pa)
                        nl = float(np.linalg.norm(nn))
                        if nl < 1e-10 or float(np.dot(nn / nl, f_normals[fi])) < 0.2:
                            ok = False
                            break
                    if not ok:
                        continue

                    new_v = verts.copy()
                    new_v[u] = pos
                    new_f: list[list[int]] = []
                    for fi, f in enumerate(faces):
                        if fi in shared_fs:
                            continue
                        nf = [u if x == v else x for x in f]
                        if len(set(nf)) == 3:
                            new_f.append(nf)
                    if len(new_f) < 4:
                        continue
                    cand = trimesh.Trimesh(vertices=new_v, faces=new_f, process=True)
                    cand.remove_unreferenced_vertices()
                    trimesh.repair.fix_winding(cand)
                    if cand.is_watertight:
                        trimesh.repair.fix_inversion(cand)
                    candidates.append(cand)

            # 2. Diagonal edge flip for flat obtuse triangular slivers (flip longest edge)
            if len(target_loop) == 3 and sorted_edges:
                (u, v), _ = sorted_edges[-1]
                shared_fs = list(v_faces[u] & v_faces[v])
                if len(shared_fs) == 2:
                    f0_idx, f1_idx = shared_fs
                    if float(np.dot(f_normals[f0_idx], f_normals[f1_idx])) >= cos_flip_tol:
                        f0 = faces[f0_idx]
                        f1 = faces[f1_idx]
                        # Orient so f0 has directed edge (u -> v) and opposite vertex opp0
                        opp0_list = [x for x in f0 if x not in (u, v)]
                        opp1_list = [x for x in f1 if x not in (u, v)]
                        if len(opp0_list) == 1 and len(opp1_list) == 1:
                            opp0, opp1 = opp0_list[0], opp1_list[0]
                            if opp0 != opp1 and opp1 not in v_adj[opp0]:
                                idx_u = f0.index(u)
                                if f0[(idx_u + 1) % 3] == v:
                                    # f0 = (u, v, opp0), f1 = (v, u, opp1)
                                    t0 = [opp0, u, opp1]
                                    t1 = [opp1, v, opp0]
                                else:
                                    # f0 = (v, u, opp0), f1 = (u, v, opp1)
                                    t0 = [opp0, v, opp1]
                                    t1 = [opp1, u, opp0]
                                avg_n = f_normals[f0_idx] + f_normals[f1_idx]
                                avg_nl = float(np.linalg.norm(avg_n))
                                if avg_nl > 1e-12:
                                    avg_n /= avg_nl
                                    ok_flip = True
                                    for tri in (t0, t1):
                                        nn = np.cross(
                                            verts[tri[1]] - verts[tri[0]],
                                            verts[tri[2]] - verts[tri[0]],
                                        )
                                        nl = float(np.linalg.norm(nn))
                                        if nl < 1e-10 or float(np.dot(nn / nl, avg_n)) < 0.5:
                                            ok_flip = False
                                            break
                                    if ok_flip:
                                        new_f = [
                                            t0 if fi == f0_idx else (t1 if fi == f1_idx else f)
                                            for fi, f in enumerate(faces)
                                        ]
                                        cand = trimesh.Trimesh(
                                            vertices=verts.copy(), faces=new_f, process=True
                                        )
                                        trimesh.repair.fix_winding(cand)
                                        if cand.is_watertight:
                                            trimesh.repair.fix_inversion(cand)
                                        candidates.append(cand)

            best_choice: tuple[tuple[float, int, int, float], trimesh.Trimesh] | None = None
            for cand in candidates:
                try:
                    _check_manifold_watertight(cand)
                except MeshError:
                    continue
                c_vol = abs(float(cand.volume))
                if c_vol <= 1e-12:
                    continue
                step_err = abs(c_vol - cur_vol) / max(cur_vol, 1e-6)
                total_err = abs(c_vol - orig_vol) / max(orig_vol, 1e-6)
                if step_err > max_step_vol_err or total_err > max_total_vol_err:
                    continue

                c_info = _face_polygons_and_inradii(cand, angle_tol_deg=angle_tol_deg)
                if len(c_info) < 4:
                    continue
                c_min_inr = min(x[0] for x in c_info)
                c_small_count = sum(1 for x in c_info if x[0] < min_inradius_mm)
                c_face_count = len(c_info)

                # Allow a temporary dip on a multi-vertex sliver strip (e.g. narrow quad -> tri)
                # as long as triangle count strictly decreases; best_mesh guards against regression.
                allow_strip_step = (
                    len(target_loop) >= 4
                    and len(cand.faces) < len(cur.faces)
                    and c_min_inr >= cur_min_inr * 0.4
                )
                if c_min_inr < cur_min_inr - 1e-4 and not allow_strip_step:
                    continue
                makes_progress = (
                    c_min_inr > cur_min_inr + 1e-4
                    or c_small_count < cur_small_count
                    or c_face_count < cur_face_count
                    or allow_strip_step
                )
                if not makes_progress:
                    continue

                score = (round(step_err, 4), c_small_count, c_face_count, -c_min_inr)
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, cand)

            if best_choice is not None:
                cur = best_choice[1]
                new_min_inr = -best_choice[0][3]
                if new_min_inr >= best_min_inr - 1e-4:
                    best_mesh = cur.copy()
                    best_min_inr = new_min_inr
                moved = True
                break

        if not moved:
            break

    return best_mesh


def _build_polymesh(
    mesh: trimesh.Trimesh,
    scale_factor: float,
    height_mm: float,
    angle_tol_deg: float = 0.5,
    edge_margin_mm: float = 3.0,
) -> PolyMesh:
    """Convert a triangulated Trimesh into a clean polygonal PolyMesh with diagnostics."""
    raw_groups = _group_coplanar_triangles(mesh, angle_tol_deg=angle_tol_deg)

    # Extract simple CCW polygon boundary per coplanar group; if a non-convex coplanar patch
    # has a hole or pinch vertex, fall back to its individual triangles cleanly.
    groups: list[list[int]] = []
    raw_loops: list[list[int]] = []
    for grp in raw_groups:
        try:
            loop = _extract_polygon_loop(mesh, grp)
            groups.append(grp)
            raw_loops.append(loop)
        except MeshError:
            for fi in grp:
                groups.append([fi])
                raw_loops.append([int(v) for v in mesh.faces[fi]])

    # Compact vertex indexing (only keep vertices referenced by polygon loops)
    used_verts = sorted({vid for loop in raw_loops for vid in loop})
    remap = {old: new for new, old in enumerate(used_verts)}
    verts_np = np.asarray(mesh.vertices[used_verts], dtype=float)
    poly_faces = [[remap[v] for v in loop] for loop in raw_loops]

    # Verify closed manifold edge pairing at the polygonal face level
    half_edges: set[tuple[int, int]] = set()
    for loop in poly_faces:
        n = len(loop)
        for i in range(n):
            he = (loop[i], loop[(i + 1) % n])
            if he in half_edges:
                raise MeshError(f"Duplicate directed polygon half-edge {he}; mesh is non-manifold.")
            half_edges.add(he)
    unpaired = [he for he in half_edges if (he[1], he[0]) not in half_edges]
    if unpaired:
        raise MeshError(
            f"Polygonal mesh has {len(unpaired)} unpaired boundary half-edges after facet merging."
        )

    # Compute face normals, areas, inradii, and vertex angle sums
    face_normals: list[tuple[float, float, float]] = []
    face_areas: list[float] = []
    face_inradii: list[float] = []
    angle_sums = np.zeros(len(verts_np), dtype=float)

    for grp, loop in zip(groups, poly_faces, strict=True):
        # Area-weighted average normal of constituent triangles
        tri_areas = mesh.area_faces[grp]
        avg_n = np.sum(mesh.face_normals[grp] * tri_areas[:, None], axis=0)
        norm_len = float(np.linalg.norm(avg_n))
        if norm_len < 1e-12:
            raise MeshError("Degenerate zero-normal polygonal face.")
        unit_n = avg_n / norm_len
        face_normals.append((float(unit_n[0]), float(unit_n[1]), float(unit_n[2])))

        poly_pts = verts_np[loop]
        area, inradius = _polygon_area_and_inradius(poly_pts, unit_n)
        face_areas.append(area)
        face_inradii.append(inradius)

        # Accumulate interior angles at each vertex
        n = len(loop)
        for i in range(n):
            v_prev = verts_np[loop[(i - 1) % n]]
            v_curr = verts_np[loop[i]]
            v_next = verts_np[loop[(i + 1) % n]]
            e1 = v_prev - v_curr
            e2 = v_next - v_curr
            d1 = float(np.linalg.norm(e1))
            d2 = float(np.linalg.norm(e2))
            if d1 > 1e-12 and d2 > 1e-12:
                cos_a = float(np.clip(np.dot(e1, e2) / (d1 * d2), -1.0, 1.0))
                angle_sums[loop[i]] += float(np.arccos(cos_a))

    max_angle_sum = float(angle_sums.max()) if len(angle_sums) > 0 else 0.0
    min_inradius = float(min(face_inradii)) if face_inradii else 0.0
    adj_angles = np.asarray(mesh.face_adjacency_angles, dtype=float)
    adj_convex = np.asarray(mesh.face_adjacency_convex, dtype=bool)
    has_reflex_edges = bool(np.any((~adj_convex) & (adj_angles > np.radians(1.0))))
    is_convex = (
        bool(mesh.is_convex)
        or (not has_reflex_edges and max_angle_sum < (2.0 * np.pi - 1e-4))
    )

    warnings: list[str] = []
    saddle_count = int(np.sum(angle_sums >= 2.0 * np.pi - 1e-4))
    if saddle_count > 0:
        warnings.append(
            f"{saddle_count} vertex/vertices have angle sum >= 2*pi "
            f"(max {max_angle_sum:.3f} rad); pull-up folding may not close cleanly."
        )
    if len(poly_faces) > 100:
        warnings.append(
            f"Mesh has {len(poly_faces)} faces (>100); routing and folding friction may be high."
        )
    if min_inradius < edge_margin_mm:
        warnings.append(
            f"Smallest face inradius is {min_inradius:.2f} mm (< edge_margin {edge_margin_mm:.2f} "
            f"mm); consider increasing --height-mm, lowering --target-faces, "
            f"or passing --min-face-inradius {edge_margin_mm:.1f}."
        )

    vertices_list = [(float(v[0]), float(v[1]), float(v[2])) for v in verts_np]
    return PolyMesh(
        vertices=vertices_list,
        faces=poly_faces,
        face_normals=face_normals,
        face_areas=face_areas,
        scale_factor=scale_factor,
        height_mm=height_mm,
        is_convex=is_convex,
        max_vertex_angle_sum_rad=max_angle_sum,
        min_face_inradius_mm=min_inradius,
        warnings=warnings,
    )


def preprocess_mesh(
    mesh_path: Path,
    *,
    height_mm: float = 100.0,
    target_faces: int = 40,
    convex_hull: bool = True,
    edge_margin_mm: float = 3.0,
    min_face_inradius_mm: float = 0.0,
    angle_tol_deg: float = 0.5,
) -> tuple[PolyMesh, MeshDiagnostics]:
    """Load, clean, simplify, scale, and merge coplanar facets of a 3D mesh."""
    if min_face_inradius_mm < 0.0:
        raise ValueError("min_face_inradius_mm must be >= 0.")

    raw = load_trimesh(mesh_path)
    raw_verts = len(raw.vertices)
    raw_faces = len(raw.faces)

    cleaned, num_components = _clean_mesh(raw)
    raw_watertight = bool(cleaned.is_watertight)
    raw_winding = bool(cleaned.is_winding_consistent)

    if convex_hull:
        processed = _simplify_convex(
            cleaned, target_faces=target_faces, angle_tol_deg=angle_tol_deg
        )
    else:
        _check_manifold_watertight(cleaned)
        processed = _simplify_general(
            cleaned, target_faces=target_faces, angle_tol_deg=angle_tol_deg
        )

    # Scale so the vertical/principal size matches height_mm
    extents = np.asarray(processed.extents, dtype=float)
    ref_extent = float(max(extents))
    if ref_extent <= 1e-12:
        raise MeshError("Mesh has zero spatial extent.")
    scale_factor = float(height_mm) / ref_extent
    processed = processed.copy()
    processed.apply_scale(scale_factor)

    # Optionally prune sliver faces with inradius < min_face_inradius_mm
    if min_face_inradius_mm > 0.0:
        pruner = _prune_slivers_convex if convex_hull else _prune_slivers_general
        processed = pruner(
            processed,
            min_inradius_mm=min_face_inradius_mm,
            angle_tol_deg=angle_tol_deg,
        )
        post_extent = float(max(np.asarray(processed.extents, dtype=float)))
        if post_extent > 1e-12 and abs(post_extent - height_mm) / height_mm > 1e-4:
            adj_scale = float(height_mm) / post_extent
            processed.apply_scale(adj_scale)
            scale_factor *= adj_scale
            if adj_scale < 0.999:
                processed = pruner(
                    processed,
                    min_inradius_mm=min_face_inradius_mm,
                    angle_tol_deg=angle_tol_deg,
                )

    # Place bottom at z=0, centered in X/Y
    bounds = processed.bounds
    cx = 0.5 * (bounds[0][0] + bounds[1][0])
    cy = 0.5 * (bounds[0][1] + bounds[1][1])
    min_z = bounds[0][2]
    processed.apply_translation((-cx, -cy, -min_z))

    scaled_height = float(max(processed.extents))
    poly = _build_polymesh(
        processed,
        scale_factor=scale_factor,
        height_mm=scaled_height,
        angle_tol_deg=angle_tol_deg,
        edge_margin_mm=edge_margin_mm,
    )

    diag = MeshDiagnostics(
        source_path=str(mesh_path),
        raw_vertices=raw_verts,
        raw_faces=raw_faces,
        components=num_components,
        is_watertight=bool(processed.is_watertight) if convex_hull else raw_watertight,
        is_winding_consistent=bool(processed.is_winding_consistent) if convex_hull else raw_winding,
        is_convex=poly.is_convex,
        polygon_faces=len(poly.faces),
        vertices_count=len(poly.vertices),
        height_mm=poly.height_mm,
        surface_area_mm2=poly.total_area_mm2,
        max_vertex_angle_sum_rad=poly.max_vertex_angle_sum_rad,
        min_face_inradius_mm=poly.min_face_inradius_mm,
        warnings=list(poly.warnings),
    )
    return poly, diag


def inspect_mesh(
    mesh_path: Path,
    *,
    height_mm: float = 100.0,
    target_faces: int = 40,
    convex_hull: bool = True,
    edge_margin_mm: float = 3.0,
    min_face_inradius_mm: float = 0.0,
) -> MeshDiagnostics:
    """Return MeshDiagnostics for `stringfold inspect`."""
    _, diag = preprocess_mesh(
        mesh_path,
        height_mm=height_mm,
        target_faces=target_faces,
        convex_hull=convex_hull,
        edge_margin_mm=edge_margin_mm,
        min_face_inradius_mm=min_face_inradius_mm,
    )
    return diag
