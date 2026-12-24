"""Unit tests for non-convex single-sheet hinged convex decomposition and routing."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
import trimesh
from shapely.geometry import LineString
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from stringfold.config import BuildConfig
from stringfold.pipeline import run_build
from stringfold.preprocess import preprocess_mesh
from stringfold.unfold import unfold_mesh


def _make_l_block() -> trimesh.Trimesh:
    """Create a watertight non-convex L-shaped prism with a 90-degree reflex (mountain) crease."""
    # 6 vertices on bottom (z=0) and 6 on top (z=1) forming an L-profile
    bot = [
        [0.0, 0.0, 0.0],  # 0
        [2.0, 0.0, 0.0],  # 1
        [2.0, 1.0, 0.0],  # 2
        [1.0, 1.0, 0.0],  # 3 (reflex corner)
        [1.0, 2.0, 0.0],  # 4
        [0.0, 2.0, 0.0],  # 5
    ]
    top = [[x, y, 1.0] for x, y, _ in bot]
    verts = np.array(bot + top, dtype=float)
    # Bottom face (normal -Z): split L into 4 CCW-from-below triangles
    faces: list[list[int]] = [
        [0, 3, 1],
        [1, 3, 2],
        [0, 5, 3],
        [3, 5, 4],
        # Top face (normal +Z)
        [6, 7, 9],
        [7, 8, 9],
        [6, 9, 11],
        [9, 10, 11],
    ]
    # 6 rectangular side walls
    for i in range(6):
        j = (i + 1) % 6
        faces.append([i, j, j + 6])
        faces.append([i, j + 6, i + 6])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=int), process=True)
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_inversion(mesh)
    return mesh


def _verify_single_sheet_invariants(plan) -> None:
    """Verify overlap-free single-sheet net, zero mismatches, zero back traps, 100% cut cover."""
    assert len(plan.pieces) == 1
    piece = plan.pieces[0]

    # 1. Exact area conservation & zero pairwise face overlaps
    area_err = abs(piece.total_area_mm2 - plan.mesh.total_area_mm2 * (plan.layout.layout_scale**2))
    assert area_err / max(piece.total_area_mm2, 1e-6) < 1e-2

    polys = [ShapelyPolygon(f.vertices_2d) for f in piece.faces]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area <= 1e-3

    # 2. Connected spanning tree: F - 1 fold edges, every cut edge paired twice
    fold_edges = [e for e in piece.edges if e.edge_type == "fold"]
    cut_edges = [e for e in piece.edges if e.edge_type == "cut"]
    assert len(fold_edges) == len(piece.faces) - 1
    cut_counts = Counter(e.v3d_pair for e in cut_edges)
    assert all(count == 2 for count in cut_counts.values())

    # Build 2D vertex cluster map first so both cross-gap and over-paper joins are detected
    fvc: dict[tuple[int, int], tuple[int, int]] = {}
    cbv: dict[int, list[tuple[float, float]]] = {}
    for f in piece.faces:
        for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True):
            pts = cbv.setdefault(vid, [])
            for idx, ex in enumerate(pts):
                if math.hypot(ex[0] - pt[0], ex[1] - pt[1]) < 1e-3:
                    fvc[(f.face_id, vid)] = (vid, idx)
                    break
            else:
                fvc[(f.face_id, vid)] = (vid, len(pts))
                pts.append(pt)

    # 3. Zero cross-gap mismatched pulls & zero back-side traps
    face_polys = {f.face_id: ShapelyPolygon(f.vertices_2d) for f in piece.faces}
    net_poly = unary_union([fp.buffer(1e-3) for fp in face_polys.values()])
    hole_by_id = {h.hole_id: h for h in plan.routing.holes}

    by_str: dict[int, list] = {}
    for st in plan.routing.steps:
        by_str.setdefault(st.string_id, []).append(st)

    join_pairs: list[tuple[int, int, int]] = []
    for sid, grp in sorted(by_str.items()):
        for i in range(len(grp)):
            sa = grp[i]
            sb = grp[(i + 1) % len(grp)]
            ha = hole_by_id[sa.hole_id]
            hb = hole_by_id[sb.hole_id]
            seg = LineString([(ha.x, ha.y), (hb.x, hb.y)])
            out_len = float(seg.difference(net_poly).length)
            on_back = sa.entry_side == "concave"

            is_same_v_join = (
                ha.vertex_3d_id is not None
                and ha.vertex_3d_id == hb.vertex_3d_id
                and fvc.get((ha.face_id, ha.vertex_3d_id)) != fvc.get((hb.face_id, hb.vertex_3d_id))
            )
            if is_same_v_join:
                join_pairs.append((ha.vertex_3d_id, ha.face_id, hb.face_id))
                if out_len > 0.2:
                    incident: set[int] = {ha.face_id, hb.face_id}
                    for f in piece.faces:
                        if ha.vertex_3d_id in f.vertex_3d_ids:
                            for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True):
                                if vid == ha.vertex_3d_id and (
                                    math.hypot(pt[0] - ha.x, pt[1] - ha.y) < 12.0
                                    or math.hypot(pt[0] - hb.x, pt[1] - hb.y) < 12.0
                                ):
                                    incident.add(f.face_id)
                    other_fps = [
                        fp.buffer(1e-3) for fid, fp in face_polys.items() if fid not in incident
                    ]
                    if other_fps:
                        over_len = float(
                            seg.intersection(unary_union(other_fps).buffer(-0.2)).length
                        )
                        assert not (on_back and over_len > 1.0), (
                            f"Back-side trap on string {sid} step {i + 1}: over={over_len:.2f} mm"
                        )
            else:
                assert out_len <= 0.2, (
                    f"Cross-gap mismatch on string {sid} step {i + 1}: out={out_len:.2f} mm"
                )

    # 4. 100% intra-island cut-edge coverage + exterior pinch on every mountain fold
    val_tree = nx.Graph()
    val_tree.add_nodes_from(f.face_id for f in piece.faces)
    mnt_pairs: set[frozenset[int]] = set()
    for e in fold_edges:
        if e.fold_direction == "mountain":
            mnt_pairs.add(frozenset(e.face_ids))
        else:
            val_tree.add_edge(e.face_ids[0], e.face_ids[1])
    isl_of: dict[int, int] = {}
    for isl_id, comp in enumerate(nx.connected_components(val_tree)):
        for fid in comp:
            isl_of[fid] = isl_id

    jg = nx.Graph()
    for vid, fa, fb in join_pairs:
        jg.add_edge(fvc[(fa, vid)], fvc[(fb, vid)])

    cuts_map: dict[tuple[int, int], list[int]] = {}
    for e in cut_edges:
        cuts_map.setdefault(e.v3d_pair, []).append(e.face_ids[0])

    for (u, v), fids in cuts_map.items():
        if len(fids) != 2:
            continue
        fa, fb = fids
        # Inter-island mountain seams are closed via their exterior mountain bridge stitch
        if isl_of[fa] != isl_of[fb]:
            continue
        cua, cub = fvc[(fa, u)], fvc[(fb, u)]
        cva, cvb = fvc[(fa, v)], fvc[(fb, v)]
        u_ok = cua == cub or (jg.has_node(cua) and jg.has_node(cub) and nx.has_path(jg, cua, cub))
        v_ok = cva == cvb or (jg.has_node(cva) and jg.has_node(cvb) and nx.has_path(jg, cva, cvb))
        assert u_ok or v_ok, f"Uncovered intra-island cut edge ({u}, {v})"

    # Every mountain fold edge (>= 1.5 deg) must have a dedicated exterior mountain stitch
    ext_pinch_pairs = {
        frozenset((hole_by_id[grp[0].hole_id].face_id, hole_by_id[grp[1].hole_id].face_id))
        for grp in by_str.values()
        if len(grp) == 2 and grp[0].entry_side == "concave"
    }
    for e in fold_edges:
        if e.fold_direction == "mountain" and e.dihedral_angle_rad >= math.radians(1.5):
            assert frozenset(e.face_ids) in ext_pinch_pairs, (
                f"Mountain fold {e.face_ids} missing exterior pinch stitch"
            )


def test_nonconvex_l_block_single_sheet_build(tmp_path: Path) -> None:
    """Non-convex L-block unfolds as 1 connected sheet and builds cleanly to DXF + SVG."""
    stl_path = tmp_path / "l_block.stl"
    _make_l_block().export(stl_path)

    poly, diag = preprocess_mesh(stl_path, height_mm=80.0, target_faces=40, convex_hull=False)
    assert diag.is_watertight
    assert not poly.is_convex

    pieces = unfold_mesh(poly)
    assert len(pieces) == 1
    assert pieces[0].heuristic == "hinged_convex_decomp"

    cfg = BuildConfig(
        convex_hull=False,
        height_mm=80.0,
        target_faces=40,
        cut_format="both",
        edge_margin_mm=3.0,
    )
    outputs = run_build(stl_path, tmp_path / "out", cfg)
    _verify_single_sheet_invariants(outputs.plan)
    assert outputs.cut_dxf_path is not None and outputs.cut_dxf_path.exists()
    assert outputs.cut_svg_path is not None and outputs.cut_svg_path.exists()


def test_little_dog_single_sheet_hinged_convex_decomp(tmp_path: Path) -> None:
    """Real-world deeply non-convex dog STL builds as 1 connected sheet with convex sub-shells."""
    dog_path = Path("examples/little-dog.stl")
    if not dog_path.exists():
        pytest.skip("examples/little-dog.stl not present")

    cfg = BuildConfig(
        convex_hull=False,
        target_faces=50,
        height_mm=110.0,
        edge_margin_mm=2.5,
        cut_format="both",
    )
    outputs = run_build(dog_path, tmp_path / "out", cfg)
    plan = outputs.plan

    assert not plan.mesh.is_convex
    assert len(plan.pieces) == 1
    piece = plan.pieces[0]
    assert piece.heuristic == "hinged_convex_decomp"
    assert piece.region_count >= 2
    assert all(f.region_id is not None for f in piece.faces)

    # Verify exact bilateral X-symmetry of the simplified 3D dog mesh
    verts = np.asarray(plan.mesh.vertices, dtype=float)
    cx = 0.5 * (float(verts[:, 0].min()) + float(verts[:, 0].max()))
    centered = verts.copy()
    centered[:, 0] -= cx
    mirrored = centered.copy()
    mirrored[:, 0] *= -1.0
    dists = np.min(np.linalg.norm(mirrored[:, None, :] - centered[None, :, :], axis=2), axis=1)
    assert float(dists.max()) < 1e-2

    _verify_single_sheet_invariants(plan)

    # Verify mountain fold styling appears in threading guide and cut SVG
    guide_svg = outputs.threading_svg_path.read_text(encoding="utf-8")
    cut_svg = outputs.cut_svg_path.read_text(encoding="utf-8")  # type: ignore[union-attr]
    n_mnt = sum(1 for e in piece.edges if e.edge_type == "fold" and e.fold_direction == "mountain")
    if n_mnt > 0:
        assert "mountain hinge" in guide_svg
        assert 'data-fold="mountain"' in cut_svg
