"""Surface convex sub-shell decomposition for single-sheet hinged non-convex unfolding."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np

from stringfold.schema import PolyMesh


def build_dual_dihedral_graph(mesh: PolyMesh) -> nx.Graph:
    """Build the face dual graph annotated with 3D edge, length, dihedral angle, and fold sign."""
    verts = np.asarray(mesh.vertices, dtype=float)
    normals = np.asarray(mesh.face_normals, dtype=float)

    undirected_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi, loop in enumerate(mesh.faces):
        n = len(loop)
        for li in range(n):
            u, v = loop[li], loop[(li + 1) % n]
            key = (min(u, v), max(u, v))
            undirected_to_faces.setdefault(key, []).append(fi)

    dual = nx.Graph()
    dual.add_nodes_from(range(len(mesh.faces)))

    for (u, v), fpair in undirected_to_faces.items():
        if len(fpair) != 2:
            continue
        fi, fj = fpair[0], fpair[1]
        ni, nj = normals[fi], normals[fj]
        dot = float(np.clip(np.dot(ni, nj), -1.0, 1.0))
        angle = float(np.arccos(dot))
        cj = verts[mesh.faces[fj]].mean(axis=0)
        signed = float(np.dot(cj - verts[u], ni))
        direction = "valley" if signed <= 1e-9 else "mountain"
        elen = float(np.linalg.norm(verts[u] - verts[v]))
        dual.add_edge(
            fi,
            fj,
            edge=(u, v),
            angle=angle,
            direction=direction,
            length=elen,
        )

    return dual


def _split_reflex_notched_region(
    region_faces: set[int],
    dual: nx.Graph,
    reflex_notch_rad: float,
) -> list[set[int]]:
    """Split a region if it wraps around an internal sharp reflex crease (> reflex_notch_rad).

    When two faces in the same region meet across a sharp mountain crease (e.g., the dog's
    neck/back dip where the torso and head are still bridged along the flanks), a weighted
    minimum cut cleanly separates the two convex lobes along the concavity seam.
    """
    if len(region_faces) < 6:
        return [region_faces]

    # Look for sharpest mountain edge whose endpoints are both inside `region_faces`
    sharp_notches = [
        (d["angle"], u, v)
        for u, v, d in dual.edges(data=True)
        if u in region_faces
        and v in region_faces
        and d["direction"] == "mountain"
        and d["angle"] >= reflex_notch_rad
    ]
    if not sharp_notches:
        return [region_faces]

    sharp_notches.sort(reverse=True)
    _, src, dst = sharp_notches[0]

    # Build capacitated subgraph on region_faces: mountain/concavity edges have tiny capacity
    # (preferred cut seam), valley edges have higher capacity.
    cap_g = nx.Graph()
    cap_g.add_nodes_from(region_faces)
    for u, v, d in dual.edges(data=True):
        if u not in region_faces or v not in region_faces:
            continue
        if (u == src and v == dst) or (u == dst and v == src):
            continue
        if d["direction"] == "mountain":
            cap = max(0.05, 0.5 / (1.0 + 10.0 * d["angle"]))
        else:
            cap = 5.0 + 0.2 * d["length"]
        cap_g.add_edge(u, v, capacity=cap)

    if not nx.has_path(cap_g, src, dst):
        comp_src = set(nx.node_connected_component(cap_g, src))
        comp_dst = region_faces - comp_src
        if len(comp_src) >= 3 and len(comp_dst) >= 3:
            return [comp_src, comp_dst]
        return [region_faces]

    _, (part_a, part_b) = nx.minimum_cut(cap_g, src, dst, capacity="capacity")
    part_a_s, part_b_s = set(part_a), set(part_b)
    if len(part_a_s) < 3 or len(part_b_s) < 3:
        return [region_faces]

    # Verify both halves are connected in the dual graph
    if not nx.is_connected(dual.subgraph(part_a_s)) or not nx.is_connected(
        dual.subgraph(part_b_s)
    ):
        return [region_faces]
    return [part_a_s, part_b_s]


def decompose_convex_regions(
    mesh: PolyMesh,
    *,
    reflex_threshold_deg: float = 8.0,
    reflex_notch_deg: float = 22.0,
    min_region_faces: int = 3,
) -> dict[int, int]:
    """Partition `mesh` faces into locally convex sub-shells for single-sheet hinged unfolding.

    Returns a mapping `face_id -> region_id` ordered by descending region surface area
    (so region 0 is the primary body/torso).
    """
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return {}
    if mesh.is_convex:
        return {fi: 0 for fi in range(n_faces)}

    dual = build_dual_dihedral_graph(mesh)
    thresh_rad = math.radians(reflex_threshold_deg)
    notch_rad = math.radians(reflex_notch_deg)

    # 1. Remove all reflex (mountain) edges exceeding reflex_threshold_deg
    conv_g = nx.Graph()
    conv_g.add_nodes_from(range(n_faces))
    for u, v, d in dual.edges(data=True):
        if d["direction"] == "valley" or d["angle"] < thresh_rad:
            conv_g.add_edge(u, v)

    regions: list[set[int]] = [set(comp) for comp in nx.connected_components(conv_g)]

    # 2. Iteratively split any region that still wraps around a sharp reflex notch
    changed = True
    max_splits = 12
    splits_done = 0
    while changed and splits_done < max_splits:
        changed = False
        next_regions: list[set[int]] = []
        for reg in regions:
            pieces = _split_reflex_notched_region(reg, dual, reflex_notch_rad=notch_rad)
            if len(pieces) > 1:
                changed = True
                splits_done += 1
            next_regions.extend(pieces)
        regions = next_regions

    # 3. Absorb tiny 1-2 face slivers into their best adjacent region (preferring valley seams)
    if len(regions) > 1:
        merged = True
        while merged and len(regions) > 1:
            merged = False
            small_idx = next(
                (i for i, r in enumerate(regions) if len(r) < min_region_faces),
                None,
            )
            if small_idx is None:
                break
            small = regions[small_idx]
            best_target: tuple[tuple[int, float, float], int] | None = None
            for j, cand in enumerate(regions):
                if j == small_idx:
                    continue
                shared = [
                    dual[u][v]
                    for u in small
                    for v in dual.neighbors(u)
                    if v in cand
                ]
                if not shared:
                    continue
                n_val = sum(1 for d in shared if d["direction"] == "valley")
                max_mnt = max(
                    (d["angle"] for d in shared if d["direction"] == "mountain"),
                    default=0.0,
                )
                tot_len = sum(d["length"] for d in shared)
                # Prefer neighbor sharing a valley edge, else gentlest mountain angle, longest seam
                score = (0 if n_val > 0 else 1, max_mnt, -tot_len)
                if best_target is None or score < best_target[0]:
                    best_target = (score, j)
            if best_target is not None:
                regions[best_target[1]] |= small
                regions.pop(small_idx)
                merged = True

    # 4. Sort regions by total surface area descending and assign compact IDs 0..K-1
    regions.sort(key=lambda r: sum(mesh.face_areas[fi] for fi in r), reverse=True)
    face_to_region: dict[int, int] = {}
    for rid, reg in enumerate(regions):
        for fi in reg:
            face_to_region[fi] = rid
    return face_to_region
