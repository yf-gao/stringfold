"""M1: Mesh ingestion, cleanup, convexity-preserving decimation, and coplanar facet merging."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import fast_simplification
import networkx as nx
import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon as ShapelyPolygon

from stringfold.schema import MeshDiagnostics, PolyMesh


class MeshError(ValueError):
    """Raised when an input 3D mesh violates required manifold/watertight constraints."""


def load_trimesh(mesh_path: Path) -> trimesh.Trimesh:
    """Load an OBJ, STL, or PLY file as a single Trimesh."""
    loaded = trimesh.load(mesh_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise MeshError(f"No triangle mesh geometry found in '{mesh_path}'.")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded.copy()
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


def _simplify_general(
    mesh: trimesh.Trimesh,
    target_faces: int,
    angle_tol_deg: float = 0.5,
) -> trimesh.Trimesh:
    """Decimate a general watertight mesh without taking its convex hull."""
    groups = _group_coplanar_triangles(mesh, angle_tol_deg=angle_tol_deg)
    if len(groups) <= target_faces:
        return mesh

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    reduction = max(0.05, min(0.98, 1.0 - target_faces / len(faces)))
    v_out, f_out = fast_simplification.simplify(verts, faces, target_reduction=reduction)
    simplified = trimesh.Trimesh(vertices=np.asarray(v_out, dtype=float), faces=f_out, process=True)
    trimesh.repair.fix_normals(simplified)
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


def _build_polymesh(
    mesh: trimesh.Trimesh,
    scale_factor: float,
    height_mm: float,
    angle_tol_deg: float = 0.5,
    edge_margin_mm: float = 3.0,
) -> PolyMesh:
    """Convert a triangulated Trimesh into a clean polygonal PolyMesh with diagnostics."""
    groups = _group_coplanar_triangles(mesh, angle_tol_deg=angle_tol_deg)

    raw_loops = [_extract_polygon_loop(mesh, grp) for grp in groups]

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
    is_convex = bool(mesh.is_convex) or max_angle_sum < (2.0 * np.pi - 1e-4)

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
            f"mm); consider increasing --height-mm or lowering --target-faces."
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
    angle_tol_deg: float = 0.5,
) -> tuple[PolyMesh, MeshDiagnostics]:
    """Load, clean, simplify, scale, and merge coplanar facets of a 3D mesh."""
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
) -> MeshDiagnostics:
    """Return MeshDiagnostics for `stringfold inspect`."""
    _, diag = preprocess_mesh(
        mesh_path,
        height_mm=height_mm,
        target_faces=target_faces,
        convex_hull=convex_hull,
        edge_margin_mm=edge_margin_mm,
    )
    return diag
