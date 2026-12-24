"""Unit tests for M3 Mode A routing and M4 reinforcement flaps + washers."""

from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from shapely.geometry import LineString, Point
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import unary_union

from stringfold.config import BuildConfig
from stringfold.pipeline import run_build
from stringfold.primitives import (
    make_cube,
    make_icosahedron,
    make_truncated_octahedron,
)


def _reflect_point_across_line(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float]:
    p = np.array(pt, dtype=float)
    pa = np.array(a, dtype=float)
    pb = np.array(b, dtype=float)
    u = pb - pa
    u = u / float(np.linalg.norm(u))
    foot = pa + float(np.dot(p - pa, u)) * u
    reflected = 2.0 * foot - p
    return (float(reflected[0]), float(reflected[1]))


@pytest.mark.parametrize(
    ("factory", "height_mm"),
    [
        (make_cube, 55.0),
        (make_icosahedron, 100.0),
        (make_truncated_octahedron, 100.0),
    ],
)
def test_routing_flaps_and_washers_invariants(
    tmp_path: Path,
    factory,
    height_mm: float,
) -> None:
    obj_path = tmp_path / "model.obj"
    factory().export(obj_path)

    cfg = BuildConfig(height_mm=height_mm, edge_margin_mm=3.0, hole_d_mm=1.2)
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    plan = outputs.plan

    holes = plan.routing.holes
    steps = plan.routing.steps
    assert len(holes) >= 4
    # Mode A visits every hole exactly once
    assert len(steps) == len(holes)
    assert sorted(s.hole_id for s in steps) == sorted(h.hole_id for h in holes)

    # Holes satisfy edge_margin against their owning face and do not overlap each other
    face_polys = {
        (p.piece_id, f.face_id): ShapelyPolygon(f.vertices_2d)
        for p in plan.pieces
        for f in p.faces
    }
    for h in holes:
        fp = face_polys[(h.piece_id, h.face_id)]
        pt = Point(h.x, h.y)
        assert fp.contains(pt)
        dist = float(fp.boundary.distance(pt))
        assert dist >= cfg.edge_margin_mm - 0.05

    for i in range(len(holes)):
        for j in range(i + 1, len(holes)):
            d = math.hypot(holes[i].x - holes[j].x, holes[i].y - holes[j].y)
            assert d >= cfg.hole_d_mm * 1.5

    # Estimated string length matches geometric closed loop(s) (within tail allowance + tolerance)
    hole_by_id = {h.hole_id: h for h in holes}
    steps_by_str: dict[int, list] = {}
    for st in steps:
        steps_by_str.setdefault(st.string_id, []).append(st)
    geom_len = sum(
        math.hypot(
            hole_by_id[grp[(i + 1) % len(grp)].hole_id].x - hole_by_id[grp[i].hole_id].x,
            hole_by_id[grp[(i + 1) % len(grp)].hole_id].y - hole_by_id[grp[i].hole_id].y,
        )
        for grp in steps_by_str.values()
        if len(grp) >= 2
        for i in range(len(grp))
    )
    assert plan.routing.estimated_string_length_mm >= geom_len * 0.8

    # Every hole has either a flap or a washer
    assert len(plan.fabrication.flaps) + len(plan.fabrication.washers) == len(holes)

    # Flaps: only on cut edges, mirror hole aligns within <0.05 mm, zero overlap with net or flaps
    edge_by_key = {(p.piece_id, e.edge_id): e for p in plan.pieces for e in p.edges}
    flap_polys: list[ShapelyPolygon] = []
    for fl in plan.fabrication.flaps:
        edge = edge_by_key[(fl.piece_id, fl.edge_id)]
        assert edge.edge_type == "cut"

        parent_hole = hole_by_id[fl.hole_id]
        folded_back = _reflect_point_across_line(fl.mirror_hole, fl.hinge_p0, fl.hinge_p1)
        align_err = math.hypot(folded_back[0] - parent_hole.x, folded_back[1] - parent_hole.y)
        assert align_err < 0.05

        fpoly = ShapelyPolygon(fl.polygon)
        assert fpoly.is_valid
        for fp in face_polys.values():
            assert fpoly.intersection(fp).area <= 1e-3
        for prev in flap_polys:
            assert fpoly.intersection(prev).area <= 1e-3
        flap_polys.append(fpoly)


@pytest.mark.parametrize("shape", ["circle", "flower", "star"])
def test_all_washer_shapes_valid(tmp_path: Path, shape: str) -> None:
    obj_path = tmp_path / "icosahedron.obj"
    make_icosahedron().export(obj_path)
    cfg = BuildConfig(
        height_mm=100.0,
        washer_shape=shape,  # type: ignore[arg-type]
        enable_flaps=False,
        enable_washers=True,
    )
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert len(outputs.plan.fabrication.washers) == len(outputs.plan.routing.holes)
    for w in outputs.plan.fabrication.washers:
        assert w.shape == shape
        poly = ShapelyPolygon(w.outer_polygon)
        assert poly.is_valid and poly.area > 10.0


@pytest.mark.parametrize(
    ("factory", "height_mm"),
    [
        (make_cube, 55.0),
        (make_icosahedron, 100.0),
        (make_truncated_octahedron, 100.0),
    ],
)
def test_pullupstructs_physical_invariants(
    tmp_path: Path,
    factory,
    height_mm: float,
) -> None:
    """Verify zero cross-gap mismatched-vertex pulls, zero back-side traps, and full 3D rigidity."""
    obj_path = tmp_path / "model.obj"
    factory().export(obj_path)

    cfg = BuildConfig(
        height_mm=height_mm,
        mode="pullupstructs",
        edge_margin_mm=3.0,
        hole_d_mm=1.2,
    )
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    plan = outputs.plan
    piece = plan.pieces[0]

    face_polys = {f.face_id: ShapelyPolygon(f.vertices_2d) for f in piece.faces}
    net_poly = unary_union([fp.buffer(1e-3) for fp in face_polys.values()])
    hole_by_id = {h.hole_id: h for h in plan.routing.holes}
    steps = plan.routing.steps

    # 1 & 2: Cross-gap segments (per parallel loop) must join identical 3D vertices;
    #        over-paper joins must stay on front (concave/inside)
    steps_by_str: dict[int, list] = {}
    for st in steps:
        steps_by_str.setdefault(st.string_id, []).append(st)

    join_pairs: list[tuple[int, int, int]] = []
    for sid, grp in sorted(steps_by_str.items()):
        for i in range(len(grp)):
            sa = grp[i]
            sb = grp[(i + 1) % len(grp)]
            ha = hole_by_id[sa.hole_id]
            hb = hole_by_id[sb.hole_id]
            seg = LineString([(ha.x, ha.y), (hb.x, hb.y)])
            out_len = float(seg.difference(net_poly).length)
            on_back = sa.entry_side == "concave"

            if ha.vertex_3d_id is not None and ha.vertex_3d_id == hb.vertex_3d_id and out_len > 0.2:
                join_pairs.append((ha.vertex_3d_id, ha.face_id, hb.face_id))
                # Check non-incident faces for back-side trapping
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
                    over_len = float(seg.intersection(unary_union(other_fps).buffer(-0.2)).length)
                    assert not (on_back and over_len > 1.0), (
                        f"Back-side over-paper join on string {sid} step {i + 1}: "
                        f"v{ha.vertex_3d_id} f{ha.face_id}->f{hb.face_id} over={over_len:.2f} mm"
                    )
            else:
                assert out_len <= 0.2, (
                    f"Cross-gap mismatch on string {sid} step {i + 1}->{((i + 1) % len(grp)) + 1}: "
                    f"f{ha.face_id}(v{ha.vertex_3d_id})->f{hb.face_id}(v{hb.vertex_3d_id}) "
                    f"leaves net by {out_len:.2f} mm"
                )

    # 3. Full 3D kinematic rigidity: joined pairs lock all (num_faces - 1) hinge DOFs
    verts3 = np.asarray(plan.mesh.vertices, dtype=float)
    faces = {f.face_id: f for f in piece.faces}
    root = piece.root_face_id
    non_root = sorted(fid for fid in faces if fid != root)
    dof_idx = {fid: idx for idx, fid in enumerate(non_root)}
    hinge_info: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for fid in non_root:
        f = faces[fid]
        pf = faces[f.parent_face_id]  # type: ignore[index]
        shared = list(set(f.vertex_3d_ids) & set(pf.vertex_3d_ids))
        p0 = verts3[shared[0]]
        axis = verts3[shared[1]] - p0
        axis = axis / float(np.linalg.norm(axis))
        hinge_info[fid] = (p0, axis)

    def vel_row(fid: int, vid: int) -> np.ndarray:
        J = np.zeros((3, len(non_root)), dtype=float)
        pos = verts3[vid]
        cur = fid
        while cur != root:
            p0, axis = hinge_info[cur]
            J[:, dof_idx[cur]] = np.cross(axis, pos - p0)
            cur = faces[cur].parent_face_id  # type: ignore[assignment]
        return J

    rows = [vel_row(fb, vid) - vel_row(fa, vid) for vid, fa, fb in join_pairs]
    assert rows
    rank = int(np.sum(np.linalg.svd(np.vstack(rows), compute_uv=False) > 1e-6))
    assert rank == len(non_root)

    # 4. 100% cut-edge coverage: every 3D cut seam has at least one endpoint fused or joined
    face_v_to_cluster: dict[tuple[int, int], tuple[int, int]] = {}
    clusters_by_v: dict[int, list[tuple[float, float]]] = {}
    for f in piece.faces:
        for pt, vid in zip(f.vertices_2d, f.vertex_3d_ids, strict=True):
            pts = clusters_by_v.setdefault(vid, [])
            for idx, existing in enumerate(pts):
                if math.hypot(existing[0] - pt[0], existing[1] - pt[1]) < 1e-3:
                    face_v_to_cluster[(f.face_id, vid)] = (vid, idx)
                    break
            else:
                face_v_to_cluster[(f.face_id, vid)] = (vid, len(pts))
                pts.append(pt)

    join_graph = nx.Graph()
    for vid, fa, fb in join_pairs:
        join_graph.add_edge(face_v_to_cluster[(fa, vid)], face_v_to_cluster[(fb, vid)])

    cut_edges_map: dict[tuple[int, int], list[int]] = {}
    for edge in piece.edges:
        if edge.edge_type == "cut":
            cut_edges_map.setdefault(edge.v3d_pair, []).append(edge.face_ids[0])

    for (u, v), fids in cut_edges_map.items():
        if len(fids) != 2:
            continue
        fa, fb = fids
        cu_a, cu_b = face_v_to_cluster[(fa, u)], face_v_to_cluster[(fb, u)]
        cv_a, cv_b = face_v_to_cluster[(fa, v)], face_v_to_cluster[(fb, v)]
        u_ok = cu_a == cu_b or (
            join_graph.has_node(cu_a)
            and join_graph.has_node(cu_b)
            and nx.has_path(join_graph, cu_a, cu_b)
        )
        v_ok = cv_a == cv_b or (
            join_graph.has_node(cv_a)
            and join_graph.has_node(cv_b)
            and nx.has_path(join_graph, cv_a, cv_b)
        )
        assert u_ok or v_ok, f"Cut edge ({u}, {v}) between faces ({fa}, {fb}) is left uncovered!"


def test_baseline_mode_still_supported(tmp_path: Path) -> None:
    obj_path = tmp_path / "cube.obj"
    make_cube().export(obj_path)
    cfg = BuildConfig(height_mm=55.0, mode="baseline")
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert outputs.plan.routing.mode == "baseline"
    assert len(outputs.plan.routing.holes) >= 4


@pytest.mark.parametrize("num_strings", [1, 2, 3])
def test_multi_string_parallel_routing_icosahedron(tmp_path: Path, num_strings: int) -> None:
    """Explicit --strings 1/2/3 splits icosahedron into balanced parallel loops."""
    obj_path = tmp_path / "icosahedron.obj"
    make_icosahedron().export(obj_path)
    cfg = BuildConfig(height_mm=100.0, mode="pullupstructs", num_strings=num_strings)
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    routing = outputs.plan.routing

    assert routing.string_count == num_strings
    assert len(routing.per_string_lengths_mm) == num_strings
    by_str: dict[int, list] = {}
    for st in routing.steps:
        by_str.setdefault(st.string_id, []).append(st)
    assert sorted(by_str.keys()) == list(range(num_strings))
    for grp in by_str.values():
        assert len(grp) >= 3

    # Verify SVG labels include loop letters A/B/C when multi-string
    svg_text = outputs.threading_svg_path.read_text(encoding="utf-8")
    if num_strings > 1:
        assert "A1" in svg_text and "B1" in svg_text
        if num_strings >= 3:
            assert "C1" in svg_text
