"""Procedural CC0 3D test meshes: Platonic and Archimedean solids."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import trimesh


def make_cube(size: float = 1.0) -> trimesh.Trimesh:
    """Create a unit cube centered at the origin with flat bottom on z=0."""
    mesh = trimesh.creation.box(extents=(size, size, size))
    mesh.apply_translation((0.0, 0.0, size / 2.0))
    return mesh


def make_icosahedron(radius: float = 1.0) -> trimesh.Trimesh:
    """Create a regular icosahedron (20 triangular faces)."""
    mesh = trimesh.creation.icosahedron()
    mesh.apply_scale(radius)
    min_z = float(mesh.vertices[:, 2].min())
    mesh.apply_translation((0.0, 0.0, -min_z))
    return mesh


def make_truncated_octahedron(scale: float = 1.0) -> trimesh.Trimesh:
    """Create a truncated octahedron (14 faces: 6 squares + 8 regular hexagons)."""
    pts: list[tuple[float, float, float]] = []
    for perm in set(itertools.permutations((0.0, 1.0, 2.0))):
        signs_per_axis = [(-1.0, 1.0) if v != 0.0 else (1.0,) for v in perm]
        for s0, s1, s2 in itertools.product(*signs_per_axis):
            pts.append((perm[0] * s0, perm[1] * s1, perm[2] * s2))
    hull = trimesh.convex.convex_hull(np.array(pts, dtype=float) * scale)
    min_z = float(hull.vertices[:, 2].min())
    hull.apply_translation((0.0, 0.0, -min_z))
    return hull


def write_example_meshes(out_dir: Path) -> dict[str, Path]:
    """Generate and export all built-in starter meshes into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "cube": make_cube,
        "icosahedron": make_icosahedron,
        "truncated_octahedron": make_truncated_octahedron,
    }
    paths: dict[str, Path] = {}
    for name, fn in builders.items():
        path = out_dir / f"{name}.obj"
        mesh = fn()
        mesh.export(path)
        paths[name] = path
    return paths
