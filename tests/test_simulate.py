"""Unit tests for M6 rigid-panel pull-up physics simulation and interactive HTML preview."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from stringfold.cli import app
from stringfold.config import BuildConfig
from stringfold.export.html_preview import export_preview_html
from stringfold.pipeline import run_build
from stringfold.primitives import make_cube, make_icosahedron
from stringfold.simulate import simulate_pullup


@pytest.mark.parametrize(
    ("factory", "height_mm"),
    [
        (make_cube, 55.0),
        (make_icosahedron, 100.0),
    ],
)
def test_convex_models_pass_pure_string_pull_verification(
    tmp_path: Path,
    factory,
    height_mm: float,
) -> None:
    """Convex pull-up nets must close 100% under pure string tension with 0 intersections."""
    obj_path = tmp_path / "solid.obj"
    factory().export(obj_path)

    cfg = BuildConfig(height_mm=height_mm, mode="pullupstructs", preview_html=True)
    outputs = run_build(obj_path, tmp_path / "out", cfg)
    assert outputs.preview_html_path is not None and outputs.preview_html_path.exists()

    sim = simulate_pullup(outputs.plan)
    assert sim.fk_target_closure_err_mm < 1e-3
    assert sim.passed_verification
    assert sim.closed_hinges == sim.total_hinges
    assert sim.inverted_hinges == 0
    assert sim.final_max_seam_gap_mm < 0.5
    assert sim.self_intersecting_pairs_final == 0
    assert len(sim.physics_frames) >= 15
    assert len(sim.ideal_frames) >= 20
    # Every string loop must physically shorten as the model pulls up
    for sr in sim.string_reports:
        assert sr.pull_in_mm > 10.0
        assert sr.simulated_length_mm < sr.flat_length_mm


def test_preview_cli_and_standalone_html_integrity(tmp_path: Path) -> None:
    """`stringfold preview` emits self-contained HTML with embedded JSON and optional report."""
    obj_path = tmp_path / "cube.obj"
    make_cube().export(obj_path)
    out_dir = tmp_path / "out"
    outputs = run_build(obj_path, out_dir, BuildConfig(height_mm=55.0))

    html_out = out_dir / "cube_custom_preview.html"
    report_out = out_dir / "cube_sim_report.json"

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "preview",
            str(outputs.plan_json_path),
            "--out",
            str(html_out),
            "--report-json",
            str(report_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "PASS" in res.output
    assert html_out.exists()
    assert report_out.exists()

    html_text = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "__SIM_DATA_JSON__" not in html_text
    assert "Physics Pull-Up" in html_text
    assert "Verify Heatmap" in html_text
    # Ensure zero external CDN dependencies
    assert "https://" not in html_text and "http://" not in html_text

    rep = json.loads(report_out.read_text(encoding="utf-8"))
    assert rep["passed_verification"] is True
    assert rep["fk_target_closure_err_mm"] < 1e-3


def test_nonconvex_dog_simulation_produces_diagnostics_and_html(tmp_path: Path) -> None:
    """Non-convex little-dog.stl simulates cleanly and reports per-hinge mountain/valley metrics."""
    dog_plan = Path("out/little-dog_plan.json")
    if not dog_plan.exists():
        dog_stl = Path("examples/little-dog.stl")
        if not dog_stl.exists():
            pytest.skip("examples/little-dog.stl not present")
        cfg = BuildConfig(height_mm=100.0, convex_hull=False, target_faces=100)
        outputs = run_build(dog_stl, tmp_path / "dog_out", cfg)
        dog_plan = outputs.plan_json_path

    html_out = tmp_path / "dog_preview.html"
    path, sim = export_preview_html(dog_plan, html_out)
    assert path.exists()
    assert sim.fk_target_closure_err_mm < 0.25
    assert sim.passed_verification
    assert sim.total_hinges >= 40
    assert sim.closed_hinges == sim.total_hinges
    assert sim.inverted_hinges == 0
    assert sim.self_intersecting_pairs_final == 0
    assert sim.final_max_seam_gap_mm < 2.0
    assert any(h.fold_direction == "mountain" for h in sim.hinge_reports)
    main_loops = [s for s in sim.string_reports if s.hole_count >= 4]
    assert len(main_loops) >= 2
    assert all(s.pull_in_mm > 20.0 for s in main_loops)
