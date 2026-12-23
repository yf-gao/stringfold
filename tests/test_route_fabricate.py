"""Unit tests for M3 Mode A routing and M4 reinforcement flaps + washers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point
from shapely.geometry import Polygon as ShapelyPolygon

from stringfold.config import BuildConfig
from stringfold.pipeline import run_build
from stringfold.primitives import (
    make_cube,
    make_cute_ghost,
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
        (make_cute_ghost, 100.0),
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

    # Estimated string length matches geometric closed loop (within 150 mm tail + tolerance)
    hole_by_id = {h.hole_id: h for h in holes}
    geom_len = sum(
        math.hypot(
            hole_by_id[steps[(i + 1) % len(steps)].hole_id].x - hole_by_id[steps[i].hole_id].x,
            hole_by_id[steps[(i + 1) % len(steps)].hole_id].y - hole_by_id[steps[i].hole_id].y,
        )
        for i in range(len(steps))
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
    obj_path = tmp_path / "ghost.obj"
    make_cute_ghost().export(obj_path)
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
