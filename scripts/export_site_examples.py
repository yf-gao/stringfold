"""Export showcase example assets (sim.json, preview.html, DXF, SVGs) for the website."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from stringfold.config import BuildConfig
from stringfold.export.html_preview import _build_preview_payload, export_preview_html
from stringfold.pipeline import run_build
from stringfold.simulate import _load_plan_dict, simulate_pullup

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"
WEB_PUBLIC = ROOT / "website" / "public" / "examples"
WEB_DATA = ROOT / "website" / "src" / "data" / "examples.json"

EXAMPLES = [
    {
        "slug": "icosahedron",
        "source_stem": "icosahedron",
        "mesh_path": "examples/icosahedron.obj",
        "title": "Icosahedron",
        "subtitle": "20-face regular polyhedron with 2 balanced parallel string loops",
        "tag": "Convex · 2 Loops",
        "difficulty": "Intermediate",
        "description": (
            "A classic geodesic dome pattern split into two parallel pull-loops to cut friction "
            "in half. Pull both threads together and all twenty equilateral faces rise "
            "symmetrically off the sheet."
        ),
        "cli": "uv run stringfold build examples/icosahedron.obj --height-mm 100 --preview",
        "default_color_mode": "paper",
        "hero_yaw": 0.68,
        "hero_pitch": 0.34,
        "build_kwargs": {"height_mm": 100.0, "convex_hull": True, "target_faces": 40},
    },
    {
        "slug": "heart",
        "source_stem": "heart",
        "mesh_path": "examples/heart.obj",
        "title": "Heart",
        "subtitle": "23-face faceted convex heart with sliver-free panels and 2 loops",
        "tag": "Convex · 2 Loops",
        "difficulty": "Intermediate",
        "description": (
            "A faceted 3D heart cleaned with --min-face-inradius 3.0 so every panel has full "
            "hole margin: 23 crisp faces, 11 fold-over edge tabs, 5 washers, and two balanced "
            "pull-loops that close all 22 hinges cleanly."
        ),
        "cli": (
            "uv run stringfold build examples/heart.obj --height-mm 100 "
            "--min-face-inradius 3.0 --preview"
        ),
        "default_color_mode": "paper",
        "hero_yaw": 0.45,
        "hero_pitch": 0.72,
        "build_kwargs": {
            "height_mm": 100.0,
            "convex_hull": True,
            "target_faces": 40,
            "min_face_inradius_mm": 3.0,
        },
    },
    {
        "slug": "little-dog",
        "source_stem": "little-dog",
        "mesh_path": "examples/little-dog.stl",
        "title": "Little Dog",
        "subtitle": "98-face non-convex sculpture on a single connected cardstock sheet",
        "tag": "Non-Convex · Multi-Region",
        "difficulty": "Showcase",
        "description": (
            "Demonstrates stringfold's non-convex decomposition pipeline: automatically "
            "segments concave regions with both valley and mountain creases while keeping "
            "all 98 panels connected on one sheet."
        ),
        "cli": (
            "uv run stringfold build examples/little-dog.stl --no-convex-hull "
            "--target-faces 100 --height-mm 100 --preview"
        ),
        "default_color_mode": "region",
        "hero_yaw": 0.58,
        "hero_pitch": 0.26,
        "build_kwargs": {"height_mm": 100.0, "convex_hull": False, "target_faces": 100},
    },
]


def main() -> None:
    WEB_PUBLIC.mkdir(parents=True, exist_ok=True)
    WEB_DATA.parent.mkdir(parents=True, exist_ok=True)

    metadata: list[dict] = []

    for spec in EXAMPLES:
        slug = spec["slug"]
        stem = spec["source_stem"]
        plan_path = OUT_DIR / f"{stem}_plan.json"
        cut_path = OUT_DIR / f"{stem}_cut.dxf"
        threading_path = OUT_DIR / f"{stem}_threading.svg"
        paint_path = OUT_DIR / f"{stem}_paint_guide.svg"

        if not (plan_path.exists() and cut_path.exists() and threading_path.exists()):
            cfg = BuildConfig(**spec["build_kwargs"], preview_html=True)
            run_build(mesh_path=ROOT / spec["mesh_path"], out_dir=OUT_DIR, cfg=cfg)

        dest = WEB_PUBLIC / slug
        dest.mkdir(parents=True, exist_ok=True)

        plan_dict = _load_plan_dict(plan_path)
        sim = simulate_pullup(plan_dict)
        payload = _build_preview_payload(plan_dict, sim)
        payload["model_name"] = spec["title"]

        sim_json_path = dest / "sim.json"
        sim_json_path.write_text(
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )

        # Write full standalone interactive preview HTML
        export_preview_html(plan_dict, dest / "preview.html", sim=sim)

        shutil.copy2(cut_path, dest / "cut.dxf")
        shutil.copy2(threading_path, dest / "threading.svg")
        if paint_path.exists():
            shutil.copy2(paint_path, dest / "paint_guide.svg")

        mesh_d = plan_dict["mesh"]
        routing_d = plan_dict["routing"]
        fab_d = plan_dict["fabrication"]
        p0 = plan_dict["pieces"][0]
        valley_folds = sum(
            1 for e in p0["edges"] if e["edge_type"] == "fold" and e["fold_direction"] == "valley"
        )
        mountain_folds = sum(
            1 for e in p0["edges"] if e["edge_type"] == "fold" and e["fold_direction"] == "mountain"
        )

        metadata.append(
            {
                "slug": slug,
                "title": spec["title"],
                "subtitle": spec["subtitle"],
                "tag": spec["tag"],
                "difficulty": spec["difficulty"],
                "description": spec["description"],
                "cli": spec["cli"],
                "defaultColorMode": spec["default_color_mode"],
                "heroYaw": spec["hero_yaw"],
                "heroPitch": spec["hero_pitch"],
                "stats": {
                    "faces": len(mesh_d["faces"]),
                    "isConvex": bool(mesh_d["is_convex"]),
                    "regions": int(p0.get("region_count", 1)),
                    "valleyFolds": valley_folds,
                    "mountainFolds": mountain_folds,
                    "holes": len(routing_d["holes"]),
                    "strings": int(routing_d["string_count"]),
                    "stringLengthMm": round(float(routing_d["estimated_string_length_mm"])),
                    "flaps": len(fab_d["flaps"]),
                    "washers": len(fab_d["washers"]),
                    "heightMm": round(float(plan_dict["config"]["height_mm"])),
                    "passedVerification": bool(sim.passed_verification),
                    "closedHinges": int(sim.closed_hinges),
                    "totalHinges": int(sim.total_hinges),
                    "fkErrMm": round(float(sim.fk_target_closure_err_mm), 4),
                    "meanGapMm": round(float(sim.final_mean_seam_gap_mm), 2),
                },
                "files": {
                    "simJson": f"examples/{slug}/sim.json",
                    "previewHtml": f"examples/{slug}/preview.html",
                    "cutDxf": f"examples/{slug}/cut.dxf",
                    "threadingSvg": f"examples/{slug}/threading.svg",
                    "paintGuideSvg": f"examples/{slug}/paint_guide.svg"
                    if paint_path.exists()
                    else None,
                },
            }
        )
        print(
            f"Exported {slug:12s} | faces={len(mesh_d['faces']):2d} "
            f"| sim.json={sim_json_path.stat().st_size / 1024:.1f} KB "
            f"| passed={sim.passed_verification}"
        )

    WEB_DATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {WEB_DATA}")


if __name__ == "__main__":
    main()
