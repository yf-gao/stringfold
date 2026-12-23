"""Unit tests for M2 isometric unfolding, area conservation, and 2D<->3D topology."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon as ShapelyPolygon

from stringfold.preprocess import preprocess_mesh
from stringfold.primitives import (
    make_cube,
    make_cute_ghost,
    make_icosahedron,
    make_truncated_octahedron,
)
from stringfold.unfold import unfold_mesh


def _interior_angles_3d(pts: np.ndarray) -> list[float]:
    n = len(pts)
    angles: list[float] = []
    for i in range(n):
        e1 = pts[(i - 1) % n] - pts[i]
        e2 = pts[(i + 1) % n] - pts[i]
        cos_a = float(
            np.clip(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2)), -1.0, 1.0)
        )
        angles.append(math.acos(cos_a))
    return angles


def _interior_angles_2d(pts: list[tuple[float, float]]) -> list[float]:
    arr = np.asarray(pts, dtype=float)
    return _interior_angles_3d(arr)


@pytest.mark.parametrize(
    "factory",
    [make_cube, make_icosahedron, make_truncated_octahedron, make_cute_ghost],
)
def test_isometric_unfold_invariants(tmp_path: Path, factory) -> None:
    obj_path = tmp_path / "solid.obj"
    factory().export(obj_path)
    poly, _ = preprocess_mesh(obj_path, height_mm=100.0, target_faces=40, convex_hull=True)

    pieces = unfold_mesh(poly)
    assert len(pieces) == 1
    piece = pieces[0]

    # 1. All faces present and area conserved within 0.1%
    assert len(piece.faces) == len(poly.faces)
    area_err = abs(piece.total_area_mm2 - poly.total_area_mm2) / poly.total_area_mm2
    assert area_err < 1e-3

    # 2. Exact isometric edge lengths and interior angles per face
    verts_3d = np.asarray(poly.vertices, dtype=float)
    for f2 in piece.faces:
        loop_3d = poly.faces[f2.face_id]
        assert f2.vertex_3d_ids == loop_3d
        pts_3d = verts_3d[loop_3d]
        n = len(loop_3d)
        for i in range(n):
            len_3d = float(np.linalg.norm(pts_3d[(i + 1) % n] - pts_3d[i]))
            p0, p1 = f2.vertices_2d[i], f2.vertices_2d[(i + 1) % n]
            len_2d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            assert len_2d == pytest.approx(len_3d, abs=1e-5)

        ang_3d = _interior_angles_3d(pts_3d)
        ang_2d = _interior_angles_2d(f2.vertices_2d)
        for a3, a2 in zip(ang_3d, ang_2d, strict=True):
            assert a2 == pytest.approx(a3, abs=1e-5)

    # 3. Pairwise non-overlap of unfolded faces
    polys = [ShapelyPolygon(f.vertices_2d) for f in piece.faces]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area <= 1e-3

    # 4. Every cut edge appears exactly twice on the net; fold edges form a spanning tree (F - 1)
    fold_edges = [e for e in piece.edges if e.edge_type == "fold"]
    cut_edges = [e for e in piece.edges if e.edge_type == "cut"]
    assert len(fold_edges) == len(poly.faces) - 1
    assert all(e.fold_direction == "valley" and e.dihedral_angle_rad > 0.0 for e in fold_edges)

    cut_counts = Counter(e.v3d_pair for e in cut_edges)
    assert all(count == 2 for count in cut_counts.values())
