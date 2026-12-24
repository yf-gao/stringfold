"""Data schemas for stringfold pipeline stages and plan.json serialization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = "1.0"

Point2D = tuple[float, float]
Point3D = tuple[float, float, float]


@dataclass
class MeshDiagnostics:
    """Diagnostic summary returned by `stringfold inspect` and preprocessing."""

    source_path: str
    raw_vertices: int
    raw_faces: int
    components: int
    is_watertight: bool
    is_winding_consistent: bool
    is_convex: bool
    polygon_faces: int
    vertices_count: int
    height_mm: float
    surface_area_mm2: float
    max_vertex_angle_sum_rad: float
    min_face_inradius_mm: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class PolyMesh:
    """Cleaned polygonal 3D mesh (coplanar triangles merged into convex n-gons)."""

    vertices: list[Point3D]
    faces: list[list[int]]
    face_normals: list[Point3D]
    face_areas: list[float]
    scale_factor: float
    height_mm: float
    is_convex: bool
    max_vertex_angle_sum_rad: float
    min_face_inradius_mm: float
    warnings: list[str] = field(default_factory=list)

    @property
    def total_area_mm2(self) -> float:
        return float(sum(self.face_areas))


@dataclass
class Face2D:
    """A single unfolded 2D polygonal face preserving exact 3D correspondence."""

    face_id: int
    vertices_2d: list[Point2D]
    vertex_3d_ids: list[int]
    parent_face_id: int | None
    hinge_edge_local: int | None
    depth: int
    region_id: int | None = None


@dataclass
class Edge2D:
    """An edge in the unfolded 2D net (either a fold crease or a free cut edge)."""

    edge_id: int
    v3d_pair: tuple[int, int]
    p0: Point2D
    p1: Point2D
    face_ids: list[int]
    edge_type: Literal["fold", "cut"]
    fold_direction: Literal["valley", "mountain", "none"]
    dihedral_angle_rad: float


@dataclass
class UnfoldedPiece:
    """A connected, overlap-free 2D unfolded net piece."""

    piece_id: int
    root_face_id: int
    heuristic: str
    faces: list[Face2D]
    edges: list[Edge2D]
    total_area_mm2: float
    region_count: int = 1


@dataclass
class Hole:
    """A punched/laser-cut threading hole in a 2D face."""

    hole_id: int
    piece_id: int
    face_id: int
    x: float
    y: float
    diameter_mm: float
    vertex_3d_id: int | None
    min_edge_distance_mm: float
    nearest_edge_id: int | None
    reinforcement: Literal["flap", "washer", "none"] = "none"


@dataclass
class ThreadingStep:
    """One ordered step in a string path through a hole."""

    step_index: int
    hole_id: int
    entry_side: Literal["concave", "convex"]
    string_id: int = 0


@dataclass
class RoutingPlan:
    """Complete hole and threading sequence specification."""

    mode: Literal["baseline", "pullupstructs"]
    holes: list[Hole]
    steps: list[ThreadingStep]
    estimated_string_length_mm: float
    total_turn_angle_rad: float
    exit_face_id: int | None = None
    string_count: int = 1
    per_string_lengths_mm: list[float] = field(default_factory=list)


@dataclass
class ReinforcementFlap:
    """Fold-over paper flap attached to a free cut edge to reinforce a hole."""

    flap_id: int
    hole_id: int
    piece_id: int
    hinge_p0: Point2D
    hinge_p1: Point2D
    polygon: list[Point2D]
    mirror_hole: Point2D
    hole_diameter_mm: float
    edge_id: int


@dataclass
class Washer:
    """Standalone reinforcement washer cut separately for holes without flaps."""

    washer_id: int
    hole_id: int
    shape: Literal["circle", "flower", "star"]
    center: Point2D
    outer_diameter_mm: float
    inner_diameter_mm: float
    outer_polygon: list[Point2D]


@dataclass
class FabricationData:
    """All fabrication geometry generated on top of unfolded pieces and routing."""

    flaps: list[ReinforcementFlap]
    washers: list[Washer]
    score_mode: Literal["engrave", "layer", "perforate"]
    cut_len_mm: float
    gap_len_mm: float
    paper_thickness_mm: float
    fold_inset_mm: float = 2.0
    engrave_dashed: bool = True


@dataclass
class PieceTransform:
    """Rigid 2D placement transform applied to a piece during sheet layout."""

    piece_id: int
    sheet_index: int
    rotation_deg: float
    translate_x: float
    translate_y: float


@dataclass
class LayoutResult:
    """Sheet dimensions, scale adjustment, and per-piece/washer placements."""

    page_name: str
    page_width_mm: float
    page_height_mm: float
    margin_mm: float
    sheet_count: int
    layout_scale: float
    final_height_mm: float
    piece_transforms: list[PieceTransform]
    warnings: list[str] = field(default_factory=list)


@dataclass
class BuildPlan:
    """Top-level serializable artifact saved to `<name>_plan.json`."""

    schema_version: str
    model_name: str
    source_path: str
    config: dict[str, Any]
    mesh: PolyMesh
    pieces: list[UnfoldedPiece]
    routing: RoutingPlan
    fabrication: FabricationData
    layout: LayoutResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
