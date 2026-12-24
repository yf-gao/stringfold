"""Configuration and machine/material preset loading for stringfold."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

PAGE_SIZES_MM: dict[str, tuple[float, float]] = {
    "a4": (297.0, 210.0),
    "letter": (279.4, 215.9),
    "a3": (420.0, 297.0),
    "50x70cm": (700.0, 500.0),
}


@dataclass
class BuildConfig:
    """Resolved configuration for a `stringfold build` run."""

    # Machine / output styling (LightBurn / generic laser default)
    preset_name: str = "lightburn_laser"
    cut_format: Literal["dxf", "svg", "both"] = "dxf"
    cut_color: str = "#FF0000"
    score_color: str = "#0000FF"
    engrave_color: str = "#000000"
    stroke_width_mm: float = 0.05

    # Material / scoring
    paper_name: str = "Folia Fotokarton 300 g/m²"
    paper_thickness_mm: float = 0.38
    score_mode: Literal["engrave", "layer", "perforate"] = "engrave"
    engrave_dashed: bool = True
    cut_len_mm: float = 1.0
    gap_len_mm: float = 2.5
    fold_inset_mm: float = 2.0

    # Mesh preprocessing
    convex_hull: bool = True
    target_faces: int = 40
    height_mm: float = 100.0
    min_face_inradius_mm: float = 0.0

    # Routing
    mode: Literal["baseline", "pullupstructs"] = "pullupstructs"
    string_side: Literal["concave", "convex"] = "concave"
    num_strings: int = 0  # 0 = auto (1 for <=12 holes, 2 for 13-20, 3 for 21+)

    # Fabrication
    hole_d_mm: float = 1.2
    edge_margin_mm: float = 3.0
    flap_extra_mm: float = 3.0
    washer_outer_d_mm: float = 5.5
    washer_shape: Literal["circle", "flower", "star"] = "flower"
    enable_flaps: bool = True
    enable_washers: bool = True
    engrave_labels: bool = True
    paint_guide: bool = True
    align_marks: bool = True
    preview_html: bool = False

    # Page / layout
    page: str = "a4"
    page_width_mm: float = 297.0
    page_height_mm: float = 210.0
    page_margin_mm: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_presets_dir() -> Path:
    """Return the presets directory (repo checkout first, then packaged wheel fallback)."""
    repo_candidate = Path(__file__).resolve().parents[2] / "presets"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path(__file__).resolve().parent / "presets"


def load_preset(preset: str | Path) -> BuildConfig:
    """Load a BuildConfig from a named preset (e.g. 'lightburn_laser') or TOML file path."""
    cfg = BuildConfig()
    path = Path(preset)
    if not path.exists():
        presets_dir = default_presets_dir()
        candidate = presets_dir / f"{preset}.toml"
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(
                f"Preset '{preset}' not found (checked '{path}' and '{candidate}')."
            )

    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    machine = raw.get("machine", {})
    material = raw.get("material", {})
    fabrication = raw.get("fabrication", {})
    page = raw.get("page", {})

    cfg.preset_name = str(machine.get("name", path.stem))
    cut_format = str(machine.get("cut_format", cfg.cut_format))
    if cut_format not in ("dxf", "svg", "both"):
        raise ValueError(f"Unsupported cut_format in preset: {cut_format}")
    cfg.cut_format = cut_format  # type: ignore[assignment]
    cfg.cut_color = str(machine.get("cut_color", cfg.cut_color))
    cfg.score_color = str(machine.get("score_color", cfg.score_color))
    cfg.engrave_color = str(machine.get("engrave_color", cfg.engrave_color))
    cfg.stroke_width_mm = float(machine.get("stroke_width_mm", cfg.stroke_width_mm))

    cfg.paper_name = str(material.get("paper_name", cfg.paper_name))
    cfg.paper_thickness_mm = float(material.get("paper_thickness_mm", cfg.paper_thickness_mm))
    score_mode = str(material.get("score_mode", cfg.score_mode))
    if score_mode not in ("engrave", "layer", "perforate"):
        raise ValueError(f"Unsupported score_mode in preset: {score_mode}")
    cfg.score_mode = score_mode  # type: ignore[assignment]
    cfg.engrave_dashed = bool(material.get("engrave_dashed", cfg.engrave_dashed))
    cfg.cut_len_mm = float(material.get("cut_len_mm", cfg.cut_len_mm))
    cfg.gap_len_mm = float(material.get("gap_len_mm", cfg.gap_len_mm))
    cfg.fold_inset_mm = float(material.get("fold_inset_mm", cfg.fold_inset_mm))

    cfg.hole_d_mm = float(fabrication.get("hole_d_mm", cfg.hole_d_mm))
    cfg.edge_margin_mm = float(fabrication.get("edge_margin_mm", cfg.edge_margin_mm))
    cfg.flap_extra_mm = float(fabrication.get("flap_extra_mm", cfg.flap_extra_mm))
    cfg.washer_outer_d_mm = float(fabrication.get("washer_outer_d_mm", cfg.washer_outer_d_mm))
    washer_shape = str(fabrication.get("washer_shape", cfg.washer_shape))
    if washer_shape not in ("circle", "flower", "star"):
        raise ValueError(f"Unsupported washer_shape in preset: {washer_shape}")
    cfg.washer_shape = washer_shape  # type: ignore[assignment]

    if "size" in page:
        apply_page_size(cfg, str(page["size"]))
    if "width_mm" in page:
        cfg.page_width_mm = float(page["width_mm"])
    if "height_mm" in page:
        cfg.page_height_mm = float(page["height_mm"])
    if "margin_mm" in page:
        cfg.page_margin_mm = float(page["margin_mm"])

    return cfg


def apply_page_size(cfg: BuildConfig, page_name: str) -> None:
    """Resolve a page preset name (or WxH in mm) onto BuildConfig."""
    key = page_name.lower().strip()
    if key in PAGE_SIZES_MM:
        w, h = PAGE_SIZES_MM[key]
        cfg.page = key
        cfg.page_width_mm = w
        cfg.page_height_mm = h
        return
    if "x" in key:
        parts = key.replace("mm", "").split("x")
        if len(parts) == 2:
            cfg.page = key
            cfg.page_width_mm = float(parts[0])
            cfg.page_height_mm = float(parts[1])
            return
    raise ValueError(
        f"Unknown page size '{page_name}'. Use one of {sorted(PAGE_SIZES_MM)} or 'WxH' in mm."
    )
