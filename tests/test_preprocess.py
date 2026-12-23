"""Unit tests for M1 mesh preprocessing, facet merging, decimation, and diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from stringfold.preprocess import MeshError, preprocess_mesh
from stringfold.primitives import (
    make_cube,
    make_cute_ghost,
    make_icosahedron,
    make_truncated_octahedron,
)


@pytest.mark.parametrize(
    ("factory", "expected_faces"),
    [
        (make_cube, 6),
        (make_icosahedron, 20),
        (make_truncated_octahedron, 14),
        (make_cute_ghost, 25),
    ],
)
def test_standard_solids_and_ghost_preprocess(
    tmp_path: Path,
    factory,
    expected_faces: int,
) -> None:
    obj_path = tmp_path / "model.obj"
    factory().export(obj_path)

    poly, diag = preprocess_mesh(obj_path, height_mm=100.0, target_faces=40, convex_hull=True)

    assert diag.is_watertight
    assert diag.is_winding_consistent
    assert diag.is_convex
    assert len(poly.faces) == expected_faces
    assert poly.height_mm == pytest.approx(100.0, rel=1e-4)
    assert poly.max_vertex_angle_sum_rad < 2.0 * np.pi
    assert poly.min_face_inradius_mm > 3.0


def test_high_poly_sphere_decimates_near_target_faces(tmp_path: Path) -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3)  # 1280 triangles
    assert len(sphere.faces) > 500
    obj_path = tmp_path / "sphere.obj"
    sphere.export(obj_path)

    poly, diag = preprocess_mesh(obj_path, height_mm=100.0, target_faces=40, convex_hull=True)

    assert diag.is_convex
    assert 12 <= len(poly.faces) <= 55
    assert poly.max_vertex_angle_sum_rad < 2.0 * np.pi


def test_open_non_watertight_mesh_rejected_without_convex_hull(tmp_path: Path) -> None:
    cube = make_cube()
    # Drop one triangle to create an open boundary hole
    open_mesh = trimesh.Trimesh(vertices=cube.vertices, faces=cube.faces[:-1], process=False)
    obj_path = tmp_path / "open_cube.obj"
    open_mesh.export(obj_path)

    with pytest.raises(MeshError, match="watertight"):
        preprocess_mesh(obj_path, convex_hull=False)


def test_disconnected_small_component_discarded(tmp_path: Path) -> None:
    main_box = make_cube(10.0)
    tiny_eye = make_cube(0.5)
    tiny_eye.apply_translation((25.0, 0.0, 0.0))
    combined = trimesh.util.concatenate([main_box, tiny_eye])
    obj_path = tmp_path / "multi.obj"
    combined.export(obj_path)

    poly, diag = preprocess_mesh(obj_path, height_mm=100.0, convex_hull=True)
    assert diag.components == 2
    assert len(poly.faces) == 6
    assert poly.total_area_mm2 == pytest.approx(60000.0, rel=1e-3)
