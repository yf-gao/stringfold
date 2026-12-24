"""Unit tests for SVG units, layers, page margin bounds, presets, and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

import ezdxf
import pytest
from typer.testing import CliRunner

from stringfold.cli import app
from stringfold.config import BuildConfig, load_preset
from stringfold.export.dxf_cut import ACI_BLUE, ACI_RED, LAYER_CUT, LAYER_ENGRAVE
from stringfold.export.svg_cut import dashed_fold_segments
from stringfold.export.svg_paint_guide import (
    compute_face_up_vector_2d,
    mirror_x,
    registration_targets_cut,
)
from stringfold.pipeline import run_build
from stringfold.primitives import make_cube, make_icosahedron

SVG_NS = "{http://www.w3.org/2000/svg}"
runner = CliRunner()


def _extract_svg_xy_bounds(svg_path: Path) -> tuple[float, float, float, float]:
    tree = ET.parse(svg_path)
    root = tree.getroot()
    xs: list[float] = []
    ys: list[float] = []

    for el in root.iter():
        tag = el.tag.replace(SVG_NS, "")
        if tag == "line":
            xs.extend([float(el.attrib["x1"]), float(el.attrib["x2"])])
            ys.extend([float(el.attrib["y1"]), float(el.attrib["y2"])])
        elif tag == "circle":
            cx, cy, r = float(el.attrib["cx"]), float(el.attrib["cy"]), float(el.attrib["r"])
            xs.extend([cx - r, cx + r])
            ys.extend([cy - r, cy + r])
        elif tag in ("polyline", "polygon"):
            for pair in el.attrib["points"].split():
                px, py = pair.split(",")
                xs.append(float(px))
                ys.append(float(py))

    assert xs and ys
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.parametrize("score_mode", ["engrave", "perforate", "layer"])
def test_cut_dxf_layers_units_and_bounds(tmp_path: Path, score_mode: str) -> None:
    obj_path = tmp_path / "icosahedron.obj"
    make_icosahedron().export(obj_path)

    cfg = BuildConfig(
        height_mm=100.0,
        cut_format="dxf",
        score_mode=score_mode,  # type: ignore[arg-type]
    )
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert outputs.cut_dxf_path is not None and outputs.cut_dxf_path.exists()
    assert outputs.cut_svg_path is None

    doc = ezdxf.readfile(outputs.cut_dxf_path)
    assert doc.header["$INSUNITS"] == 4  # Millimeters
    assert LAYER_CUT in doc.layers
    assert LAYER_ENGRAVE in doc.layers
    assert doc.layers.get(LAYER_CUT).color == ACI_RED
    assert doc.layers.get(LAYER_ENGRAVE).color == ACI_BLUE

    msp = doc.modelspace()
    cut_entities = [e for e in msp if e.dxf.layer == LAYER_CUT]
    engrave_entities = [e for e in msp if e.dxf.layer == LAYER_ENGRAVE]
    assert len(cut_entities) > 0
    assert len(engrave_entities) > 0

    engrave_lines = [e for e in engrave_entities if e.dxftype() == "LINE"]
    if score_mode in ("engrave", "layer"):
        # Physical dashed segments on ENGRAVE produce significantly more short segments than folds
        assert len(engrave_lines) > len(outputs.plan.mesh.faces) - 1
    else:
        # Only the 4 crosshair lines remain on ENGRAVE when folds are perforated on CUT
        assert len(engrave_lines) == 4

    # All geometry coordinates sit strictly within page margins (Y-up DXF coordinates)
    xs: list[float] = []
    ys: list[float] = []
    for e in msp:
        if e.dxftype() == "LINE":
            xs.extend([e.dxf.start.x, e.dxf.end.x])
            ys.extend([e.dxf.start.y, e.dxf.end.y])
        elif e.dxftype() == "CIRCLE":
            cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
            xs.extend([cx - r, cx + r])
            ys.extend([cy - r, cy + r])
        elif e.dxftype() == "LWPOLYLINE":
            for pt in e.get_points("xy"):
                xs.append(pt[0])
                ys.append(pt[1])

    margin = cfg.page_margin_mm
    assert min(xs) >= margin - 0.5
    assert min(ys) >= margin - 0.5
    assert max(xs) <= cfg.page_width_mm - margin + 0.5
    assert max(ys) <= cfg.page_height_mm - margin + 0.5


def test_dashed_fold_segments_respect_boundary_inset_and_dash_gap() -> None:
    # 25 mm fold edge with 2.0 mm inset, 1.0 mm dash, 2.5 mm gap
    segs = dashed_fold_segments((0.0, 0.0), (25.0, 0.0), cut_len=1.0, gap_len=2.5, fold_inset=2.0)
    assert len(segs) >= 4
    # First dash starts >= 2.0 mm from vertex 0, last dash ends >= 2.0 mm from vertex 1
    assert segs[0][0][0] >= 2.0 - 1e-6
    assert 25.0 - segs[-1][1][0] >= 2.0 - 1e-6
    for s0, s1 in segs:
        assert (s1[0] - s0[0]) == pytest.approx(1.0, abs=1e-6)
    for i in range(len(segs) - 1):
        gap = segs[i + 1][0][0] - segs[i][1][0]
        assert gap == pytest.approx(2.5, abs=1e-6)

    # Short 7.5 mm flap hinge: 1 centered 1.0 mm dash leaving 3.25 mm solid bridges on each side
    hinge = dashed_fold_segments((0.0, 0.0), (7.5, 0.0), cut_len=1.0, gap_len=2.5, fold_inset=2.0)
    assert len(hinge) == 1
    assert hinge[0][0][0] >= 2.0 - 1e-6
    assert 7.5 - hinge[0][1][0] >= 2.0 - 1e-6

    # Tiny <3.5 mm edge is skipped completely to prevent severing small parts
    tiny = dashed_fold_segments((0.0, 0.0), (3.0, 0.0), cut_len=1.0, gap_len=2.5, fold_inset=2.0)
    assert tiny == []


def test_dxf_dashed_engrave_never_touches_fold_vertices(tmp_path: Path) -> None:
    obj_path = tmp_path / "icosahedron.obj"
    make_icosahedron().export(obj_path)
    cfg = BuildConfig(
        height_mm=100.0,
        cut_format="dxf",
        score_mode="engrave",
        engrave_dashed=True,
        cut_len_mm=1.0,
        gap_len_mm=2.5,
        fold_inset_mm=2.0,
        align_marks=False,
        engrave_labels=False,
    )
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert outputs.cut_dxf_path is not None

    doc = ezdxf.readfile(outputs.cut_dxf_path)
    msp = doc.modelspace()
    h = outputs.plan.layout.page_height_mm

    # Collect all net vertices in DXF Y-up space
    net_verts = [
        (p[0], h - p[1])
        for piece in outputs.plan.pieces
        for face in piece.faces
        for p in face.vertices_2d
    ]

    engrave_lines = [e for e in msp if e.dxf.layer == LAYER_ENGRAVE and e.dxftype() == "LINE"]
    assert len(engrave_lines) > 40
    for line in engrave_lines:
        dx = line.dxf.end.x - line.dxf.start.x
        dy = line.dxf.end.y - line.dxf.start.y
        seg_len = (dx * dx + dy * dy) ** 0.5
        assert seg_len <= cfg.cut_len_mm + 1e-5
        for pt in (line.dxf.start, line.dxf.end):
            min_v_dist = min(((pt.x - vx) ** 2 + (pt.y - vy) ** 2) ** 0.5 for vx, vy in net_verts)
            assert min_v_dist >= cfg.fold_inset_mm - 0.05


@pytest.mark.parametrize("score_mode", ["perforate", "layer"])
def test_cut_svg_units_layers_and_margins(tmp_path: Path, score_mode: str) -> None:
    obj_path = tmp_path / "icosahedron.obj"
    make_icosahedron().export(obj_path)

    cfg = BuildConfig(
        height_mm=100.0,
        cut_format="svg",
        score_mode=score_mode,  # type: ignore[arg-type]
    )
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert outputs.cut_svg_path is not None

    root = ET.parse(outputs.cut_svg_path).getroot()
    assert root.attrib["width"] == "297.000mm"
    assert root.attrib["height"] == "210.000mm"

    groups = {g.attrib["id"]: g for g in root.findall(f"{SVG_NS}g")}
    assert {"cut", "score", "engrave", "align"} <= set(groups.keys())
    assert groups["cut"].attrib["stroke"] == "#FF0000"
    assert groups["score"].attrib["stroke"] == "#0000FF"

    score_lines = groups["score"].findall(f"{SVG_NS}line")
    if score_mode == "perforate":
        assert len(score_lines) == 0
    else:
        assert len(score_lines) > 0

    minx, miny, maxx, maxy = _extract_svg_xy_bounds(outputs.cut_svg_path)
    margin = cfg.page_margin_mm
    assert minx >= margin - 0.5
    assert miny >= margin - 0.5
    assert maxx <= cfg.page_width_mm - margin + 0.5
    assert maxy <= cfg.page_height_mm - margin + 0.5

    # plan.json parses cleanly and has schema_version
    plan_data = json.loads(outputs.plan_json_path.read_text(encoding="utf-8"))
    assert plan_data["schema_version"] == "1.0"
    assert plan_data["model_name"] == "icosahedron"


def test_presets_load_cleanly() -> None:
    laser = load_preset("lightburn_laser")
    assert laser.cut_format == "dxf"
    assert laser.cut_color == "#FF0000"
    assert laser.hole_d_mm == pytest.approx(1.2)
    assert laser.score_mode == "engrave"

    cricut = load_preset("cricut_300gsm")
    assert cricut.cut_format == "svg"
    assert cricut.hole_d_mm == pytest.approx(1.8)
    assert cricut.score_mode == "layer"


def test_cli_end_to_end(tmp_path: Path) -> None:
    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert "stringfold" in res_ver.stdout

    cube_path = tmp_path / "cube.obj"
    make_cube().export(cube_path)

    res_inspect = runner.invoke(app, ["inspect", str(cube_path)])
    assert res_inspect.exit_code == 0
    assert "6 polygon faces" in res_inspect.stdout

    out_dir = tmp_path / "out"
    res_build = runner.invoke(
        app,
        [
            "build",
            str(cube_path),
            "--height-mm",
            "55",
            "--preset",
            "lightburn_laser",
            "--out",
            str(out_dir),
        ],
    )
    assert res_build.exit_code == 0
    assert (out_dir / "cube_cut.dxf").exists()
    assert not (out_dir / "cube_cut.svg").exists()
    assert (out_dir / "cube_threading.svg").exists()
    assert (out_dir / "cube_paint_guide.svg").exists()
    assert (out_dir / "cube_plan.json").exists()


def test_paint_guide_exterior_mirror_and_up_vectors(tmp_path: Path) -> None:
    obj_path = tmp_path / "icosahedron.obj"
    make_icosahedron().export(obj_path)

    cfg = BuildConfig(height_mm=100.0, paint_guide=True)
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert outputs.paint_guide_svg_path is not None
    assert outputs.paint_guide_svg_path.exists()

    root = ET.parse(outputs.paint_guide_svg_path).getroot()
    assert root.attrib["width"] == "297.000mm"
    assert root.attrib["height"] == "210.000mm"

    groups = {g.attrib["id"]: g for g in root.findall(f"{SVG_NS}g")}
    assert {
        "exterior-faces",
        "hole-avoidance",
        "orientation-guides",
        "align",
        "header-and-scale",
    } <= set(groups.keys())

    # Verify mirrored registration crosshairs match x' = W - x
    w = outputs.plan.layout.page_width_mm
    h = outputs.plan.layout.page_height_mm
    m = outputs.plan.layout.margin_mm
    expected_centers = {
        (round(mirror_x(pt, w)[0], 2), round(mirror_x(pt, w)[1], 2))
        for _, pt in registration_targets_cut(w, h, m)
    }
    actual_centers = {
        (round(float(c.attrib["cx"]), 2), round(float(c.attrib["cy"]), 2))
        for c in groups["align"].findall(f"{SVG_NS}circle")
    }
    assert actual_centers == expected_centers

    # Verify 3D UP vector is None on flat BASE face and unit-length on every non-flat side face
    piece = outputs.plan.pieces[0]
    for face in piece.faces:
        nz = outputs.plan.mesh.face_normals[face.face_id][2]
        vec = compute_face_up_vector_2d(outputs.plan, face, mirrored=True)
        if abs(nz) > 0.98:
            assert vec is None
        else:
            assert vec is not None
            assert (vec[0] ** 2 + vec[1] ** 2) == pytest.approx(1.0, abs=1e-5)
            # Check direction aligns with actual 3D vertex height increase on the mirrored 2D face
            v3_z = [outputs.plan.mesh.vertices[vid][2] for vid in face.vertex_3d_ids]
            m_pts = [mirror_x(p, w) for p in face.vertices_2d]
            i_low = min(range(len(v3_z)), key=lambda i: v3_z[i])
            i_high = max(range(len(v3_z)), key=lambda i: v3_z[i])
            if v3_z[i_high] - v3_z[i_low] > 1.0:
                dx = m_pts[i_high][0] - m_pts[i_low][0]
                dy = m_pts[i_high][1] - m_pts[i_low][1]
                assert dx * vec[0] + dy * vec[1] > 0.0


def test_cli_min_face_inradius_flag(tmp_path: Path) -> None:
    import numpy as np
    import trimesh

    pts = []
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                if x > 0 and z > 0:
                    pts.append([1.0 - 0.015, y, 1.0])
                    pts.append([1.0, y, 1.0 - 0.015])
                else:
                    pts.append([x, y, z])
    chamfered = trimesh.convex.convex_hull(np.array(pts, dtype=float))
    trimesh.repair.fix_normals(chamfered)
    mesh_path = tmp_path / "chamfered.obj"
    chamfered.export(mesh_path)
    out_dir = tmp_path / "chamfered_out"

    res_inspect = runner.invoke(
        app,
        ["inspect", str(mesh_path), "--height-mm", "55", "--min-face-inradius", "3.0"],
    )
    assert res_inspect.exit_code == 0
    assert "Warnings:" not in res_inspect.stdout

    res_build = runner.invoke(
        app,
        [
            "build",
            str(mesh_path),
            "--height-mm",
            "55",
            "--min-face-inradius",
            "3.0",
            "--out",
            str(out_dir),
        ],
    )
    assert res_build.exit_code == 0
    assert "Warnings:" not in res_build.stdout
    plan_data = json.loads((out_dir / "chamfered_plan.json").read_text(encoding="utf-8"))
    assert plan_data["config"]["min_face_inradius_mm"] == pytest.approx(3.0)
    assert plan_data["mesh"]["min_face_inradius_mm"] >= 3.0
    assert len(plan_data["mesh"]["faces"]) == 6

    res_bad = runner.invoke(
        app,
        ["build", str(mesh_path), "--min-face-inradius", "-1.0", "--out", str(out_dir)],
    )
    assert res_bad.exit_code != 0
