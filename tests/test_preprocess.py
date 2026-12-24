"""Unit tests for M1 mesh preprocessing, facet merging, decimation, and diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from stringfold.preprocess import MeshError, preprocess_mesh
from stringfold.primitives import (
    make_cube,
    make_icosahedron,
    make_truncated_octahedron,
)


@pytest.mark.parametrize(
    ("factory", "expected_faces"),
    [
        (make_cube, 6),
        (make_icosahedron, 20),
        (make_truncated_octahedron, 14),
    ],
)
def test_standard_solids_preprocess(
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


def test_obj_with_materials_and_ply_load_without_pil(tmp_path: Path) -> None:
    """OBJ files referencing mtllib/usemtl and PLY files load cleanly without Pillow."""
    cube = make_cube(10.0)
    raw_obj = cube.export(file_type="obj")
    obj_with_mtl = "mtllib missing.mtl\no part1\nusemtl blinn1\n" + raw_obj
    obj_path = tmp_path / "textured_cube.obj"
    obj_path.write_text(obj_with_mtl, encoding="utf-8")

    poly_obj, diag_obj = preprocess_mesh(obj_path, height_mm=80.0, convex_hull=True)
    assert diag_obj.is_watertight
    assert len(poly_obj.faces) == 6

    ply_path = tmp_path / "cube.ply"
    cube.export(ply_path)
    poly_ply, diag_ply = preprocess_mesh(ply_path, height_mm=80.0, convex_hull=True)
    assert diag_ply.is_watertight
    assert len(poly_ply.faces) == 6


def _make_chamfered_cube() -> trimesh.Trimesh:
    """Create a convex cube with a narrow bevel sliver along one edge."""
    pts: list[list[float]] = []
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                if x > 0 and z > 0:
                    pts.append([1.0 - 0.015, y, 1.0])
                    pts.append([1.0, y, 1.0 - 0.015])
                else:
                    pts.append([x, y, z])
    mesh = trimesh.convex.convex_hull(np.array(pts, dtype=float))
    trimesh.repair.fix_normals(mesh)
    return mesh


def _make_chamfered_l_block() -> trimesh.Trimesh:
    """Create a watertight non-convex L-block with a narrow bevel strip along one outer corner."""
    bot = [
        [0.0, 0.0, 0.0],
        [1.98, 0.0, 0.0],
        [2.0, 0.02, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
    ]
    top = [[x, y, 1.0] for x, y, _ in bot]
    verts = np.array(bot + top, dtype=float)
    faces = [
        [0, 4, 1],
        [1, 4, 2],
        [2, 4, 3],
        [0, 6, 4],
        [4, 6, 5],
        [7, 8, 11],
        [8, 9, 11],
        [9, 10, 11],
        [7, 11, 13],
        [11, 12, 13],
    ]
    for i in range(7):
        j = (i + 1) % 7
        faces.append([i, j, j + 7])
        faces.append([i, j + 7, i + 7])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=int), process=True)
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_inversion(mesh)
    return mesh


def test_min_face_inradius_prunes_convex_slivers(tmp_path: Path) -> None:
    obj_path = tmp_path / "chamfered_cube.obj"
    _make_chamfered_cube().export(obj_path)

    # Disabled by default (min_face_inradius_mm=0.0) preserves existing sliver behavior
    poly_raw, diag_raw = preprocess_mesh(
        obj_path, height_mm=100.0, target_faces=40, convex_hull=True
    )
    assert len(poly_raw.faces) == 7
    assert poly_raw.min_face_inradius_mm < 1.0
    assert any("--min-face-inradius" in w for w in diag_raw.warnings)

    # Explicit threshold prunes the bevel sliver while staying convex, watertight, and 100 mm tall
    poly_clean, diag_clean = preprocess_mesh(
        obj_path,
        height_mm=100.0,
        target_faces=40,
        convex_hull=True,
        min_face_inradius_mm=3.0,
    )
    assert diag_clean.is_watertight
    assert diag_clean.is_winding_consistent
    assert diag_clean.is_convex
    assert poly_clean.height_mm == pytest.approx(100.0, rel=1e-3)
    assert poly_clean.min_face_inradius_mm >= 3.0
    assert len(poly_clean.faces) == 6
    assert not diag_clean.warnings


def test_min_face_inradius_prunes_nonconvex_slivers(tmp_path: Path) -> None:
    obj_path = tmp_path / "chamfered_l.obj"
    _make_chamfered_l_block().export(obj_path)

    poly_raw, _ = preprocess_mesh(
        obj_path, height_mm=100.0, target_faces=40, convex_hull=False
    )
    assert poly_raw.min_face_inradius_mm < 1.0

    poly_clean, diag_clean = preprocess_mesh(
        obj_path,
        height_mm=100.0,
        target_faces=40,
        convex_hull=False,
        min_face_inradius_mm=3.0,
    )
    assert diag_clean.is_watertight
    assert diag_clean.is_winding_consistent
    assert not diag_clean.is_convex
    assert poly_clean.height_mm == pytest.approx(100.0, rel=1e-3)
    assert poly_clean.min_face_inradius_mm >= 3.0
    assert len(poly_clean.faces) < len(poly_raw.faces)


def test_negative_min_face_inradius_raises(tmp_path: Path) -> None:
    obj_path = tmp_path / "cube.obj"
    make_cube().export(obj_path)
    with pytest.raises(ValueError, match="min_face_inradius_mm"):
        preprocess_mesh(obj_path, min_face_inradius_mm=-0.5)
