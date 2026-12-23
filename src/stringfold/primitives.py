"""Procedural CC0 3D test meshes: Platonic/Archimedean solids and a cute convex ghost."""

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


def make_cute_ghost(
    height: float = 100.0,
    radial_segments: int = 8,
) -> trimesh.Trimesh:
    """Create a chubby, strictly convex low-poly ghost (25 planar polygonal faces).

    Constant aspect ratio across rings ensures every side band merges cleanly into
    planar trapezoids (1 octagonal base + 16 body quads + 8 rounded crown triangles):
    - Flat octagonal base (z = 0.00) for stable standing & camera-friendly string exit
    - Plump lower belly ring (z = 0.34)
    - Cozy upper head ring (z = 0.72)
    - Soft rounded dome crown (z = 1.00)
    """
    angles = np.linspace(0.0, 2.0 * np.pi, radial_segments, endpoint=False)
    # Phase offset so a flat front face points cleanly toward +Y
    angles = angles + np.pi / radial_segments

    # Constant elliptical aspect ratio (chubby oval) keeps side quads strictly planar
    aspect_y = 0.92
    rings = [
        (0.00, 0.36),
        (0.34, 0.42),
        (0.72, 0.34),
    ]

    points: list[list[float]] = []
    for z_f, r_f in rings:
        rx = r_f * height
        ry = r_f * aspect_y * height
        z = z_f * height
        for a in angles:
            points.append([rx * float(np.cos(a)), ry * float(np.sin(a)), z])

    # Soft rounded crown apex
    points.append([0.0, 0.0, 1.00 * height])

    mesh = trimesh.convex.convex_hull(np.array(points, dtype=float))
    min_z = float(mesh.vertices[:, 2].min())
    mesh.apply_translation((0.0, 0.0, -min_z))
    return mesh


def write_example_meshes(out_dir: Path) -> dict[str, Path]:
    """Generate and export all CC0 starter meshes into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "cube": make_cube,
        "icosahedron": make_icosahedron,
        "truncated_octahedron": make_truncated_octahedron,
        "ghost": make_cute_ghost,
    }
    paths: dict[str, Path] = {}
    for name, fn in builders.items():
        path = out_dir / f"{name}.obj"
        mesh = fn()
        mesh.export(path)
        paths[name] = path
    return paths
