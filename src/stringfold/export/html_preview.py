"""M6: Self-contained interactive WebGL 3D pull-up simulation & verification HTML preview."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from stringfold.export.svg_guide import MULTI_LOOP_COLORS, loop_label
from stringfold.schema import BuildPlan
from stringfold.simulate import (
    KinematicNet,
    SimulationResult,
    _load_plan_dict,
    simulate_pullup,
)

# Subtle pastel RGB (0..1) palette for convex sub-shell visualization
_REGION_RGB = [
    [0.97, 0.93, 0.87],
    [0.86, 0.93, 0.98],
    [0.88, 0.96, 0.90],
    [0.99, 0.91, 0.85],
    [0.94, 0.89, 0.97],
    [0.98, 0.89, 0.90],
    [0.87, 0.96, 0.95],
    [0.96, 0.97, 0.86],
]

_TEMPLATE_PATH = Path(__file__).with_name("preview_template.html")


def _build_preview_payload(
    plan_dict: dict[str, Any],
    sim: SimulationResult,
    piece_index: int = 0,
) -> dict[str, Any]:
    """Pack minimal geometric, kinematic, and verification data for the 3D HTML viewer."""
    kin = KinematicNet(plan_dict, piece_index=piece_index)
    piece = kin.piece

    report_by_face = {r.face_id: r for r in sim.hinge_reports}

    faces_payload: list[dict[str, Any]] = []
    for fid in kin.order:
        f = kin.faces[fid]
        pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in kin.flat_verts[fid]]
        tris = [[int(a), int(b), int(c)] for a, b, c in kin.face_tris_local[fid]]
        pfid = f["parent_face_id"]
        if pfid is not None:
            pa, pb = kin.hinges_flat[fid]
            hinge = [
                [round(float(pa[0]), 3), round(float(pa[1]), 3)],
                [round(float(pb[0]), 3), round(float(pb[1]), 3)],
            ]
            rep = report_by_face[fid]
            fold_dir = rep.fold_direction
            status = rep.status
            err_deg = rep.error_deg
            tgt_deg = rep.target_angle_deg
            sim_deg = rep.simulated_angle_deg
        else:
            hinge = None
            fold_dir = "root"
            status = "closed"
            err_deg = 0.0
            tgt_deg = 0.0
            sim_deg = 0.0

        faces_payload.append(
            {
                "face_id": fid,
                "parent_face_id": int(pfid) if pfid is not None else None,
                "dof": kin.dof_idx.get(fid, -1),
                "region_id": f.get("region_id"),
                "pts": pts,
                "tris": tris,
                "hinge": hinge,
                "fold_direction": fold_dir,
                "status": status,
                "error_deg": err_deg,
                "target_deg": tgt_deg,
                "sim_deg": sim_deg,
            }
        )

    edges_payload: list[dict[str, Any]] = []
    ox, oy = float(kin.origin_2d[0]), float(kin.origin_2d[1])
    for edge in piece["edges"]:
        owner_fid = int(edge["face_ids"][0])
        edges_payload.append(
            {
                "face_id": owner_fid,
                "p0": [round(float(edge["p0"][0]) - ox, 3), round(float(edge["p0"][1]) - oy, 3)],
                "p1": [round(float(edge["p1"][0]) - ox, 3), round(float(edge["p1"][1]) - oy, 3)],
                "edge_type": edge["edge_type"],
                "fold_direction": edge["fold_direction"],
            }
        )

    holes_payload: dict[str, dict[str, Any]] = {}
    for hid, h in kin.holes.items():
        p = kin.hole_flat_pos[hid]
        holes_payload[str(hid)] = {
            "hole_id": hid,
            "face_id": int(h["face_id"]),
            "x": round(float(p[0]), 3),
            "y": round(float(p[1]), 3),
            "diameter_mm": round(float(h["diameter_mm"]), 2),
        }

    # Precompute 2D face polygons and fold edges (centered flat coords) for surface-hugging
    # string waypoints so exterior (-Z) strings wrap around valley creases instead of clipping
    # straight through the paper onto the interior (+Z) side.
    face_polys_2d = [Polygon(kin.flat_verts[fid]) for fid in kin.order]
    fold_edges_2d: list[tuple[LineString, int, int, str]] = []
    for edge in piece["edges"]:
        if edge["edge_type"] == "fold" and len(edge["face_ids"]) == 2:
            p0 = (float(edge["p0"][0]) - ox, float(edge["p0"][1]) - oy)
            p1 = (float(edge["p1"][0]) - ox, float(edge["p1"][1]) - oy)
            fold_edges_2d.append(
                (
                    LineString([p0, p1]),
                    int(edge["face_ids"][0]),
                    int(edge["face_ids"][1]),
                    str(edge["fold_direction"]),
                )
            )

    def _segment_waypoints(
        hid_a: int, hid_b: int, entry_side_a: str
    ) -> list[list[float | int]]:
        pa = kin.hole_flat_pos[hid_a]
        pb = kin.hole_flat_pos[hid_b]
        seg = LineString([(float(pa[0]), float(pa[1])), (float(pb[0]), float(pb[1]))])
        if seg.length < 1e-4:
            return []
        covered = sum(seg.intersection(poly).length for poly in face_polys_2d)
        if covered / seg.length < 0.95:
            return []
        z_sign = 1.0 if entry_side_a == "convex" else -1.0
        crossings: list[tuple[float, float, float, int, int]] = []
        for ls, fa, fb, fdir in fold_edges_2d:
            # Only creases bending away from the string's side push into the thread
            if not ((z_sign < 0 and fdir == "valley") or (z_sign > 0 and fdir == "mountain")):
                continue
            inter = seg.intersection(ls)
            if isinstance(inter, Point):
                u = float(seg.project(inter, normalized=True))
                if 1e-3 < u < 1.0 - 1e-3:
                    crossings.append((u, float(inter.x), float(inter.y), fa, fb))
        crossings.sort(key=lambda item: item[0])
        # Deduplicate near-identical vertex crossings
        deduped: list[list[float | int]] = []
        last_u = -1.0
        for u, wx, wy, fa, fb in crossings:
            if u - last_u < 1e-3:
                continue
            last_u = u
            deduped.append([round(wx, 3), round(wy, 3), fa, fb])
        return deduped

    strings_payload: list[dict[str, Any]] = []
    for idx, sid in enumerate(sorted(kin.string_loops)):
        seq = kin.string_loops[sid]
        color = MULTI_LOOP_COLORS[sid % len(MULTI_LOOP_COLORS)]
        label = loop_label(sid)
        rep_s = sim.string_reports[idx]
        n_steps = len(seq)
        steps_list: list[dict[str, Any]] = []
        for si, (hid, side) in enumerate(seq):
            next_hid, _ = seq[(si + 1) % n_steps]
            step_item: dict[str, Any] = {"hole_id": hid, "entry_side": side}
            if not (n_steps == 2 and si == 1):
                wps = _segment_waypoints(hid, next_hid, side)
                if wps:
                    step_item["waypoints"] = wps
            steps_list.append(step_item)
        strings_payload.append(
            {
                "string_id": sid,
                "label": label,
                "color": color,
                "flat_length_mm": rep_s.flat_length_mm,
                "target_length_mm": rep_s.target_length_mm,
                "simulated_length_mm": rep_s.simulated_length_mm,
                "pull_in_mm": rep_s.pull_in_mm,
                "steps": steps_list,
            }
        )

    rot_t, trn_t, _ = kin.forward_kinematics(kin.target_theta)
    target_edges_3d: list[list[float]] = []
    seen_v3_edges: set[tuple[int, int]] = set()
    all_target_pts: list[np.ndarray] = []
    for fid in kin.order:
        f = kin.faces[fid]
        pts3 = (kin.flat_verts[fid] @ rot_t[fid].T) + trn_t[fid]
        all_target_pts.append(pts3)
        vids = [int(v) for v in f["vertex_3d_ids"]]
        n = len(vids)
        for i in range(n):
            u, v = vids[i], vids[(i + 1) % n]
            ek = (min(u, v), max(u, v))
            if ek in seen_v3_edges:
                continue
            seen_v3_edges.add(ek)
            pa, pb = pts3[i], pts3[(i + 1) % n]
            target_edges_3d.append(
                [
                    round(float(pa[0]), 2),
                    round(float(pa[1]), 2),
                    round(float(pa[2]), 2),
                    round(float(pb[0]), 2),
                    round(float(pb[1]), 2),
                    round(float(pb[2]), 2),
                ]
            )

    all_flat = np.vstack([kin.flat_verts[fid] for fid in kin.order])
    all_tgt = np.vstack(all_target_pts)
    flat_span = float(np.linalg.norm(all_flat.max(axis=0) - all_flat.min(axis=0)))
    tgt_span = float(np.linalg.norm(all_tgt.max(axis=0) - all_tgt.min(axis=0)))
    tgt_center = all_tgt.mean(axis=0)

    # Compute exact rigid upright alignment (R_up, t_up) mapping folded target net back onto
    # the canonical input 3D mesh orientation (+Z UP, bottom resting on z=0, centered in X/Y).
    verts3_orig = np.asarray(plan_dict["mesh"]["vertices"], dtype=float)
    layout_scale = float(plan_dict.get("layout", {}).get("layout_scale", 1.0))
    p_src_list: list[np.ndarray] = []
    q_dst_list: list[np.ndarray] = []
    for fid in kin.order:
        f = kin.faces[fid]
        pts_folded = (kin.flat_verts[fid] @ rot_t[fid].T) + trn_t[fid]
        pts_orig = verts3_orig[[int(v) for v in f["vertex_3d_ids"]]] * layout_scale
        p_src_list.append(pts_folded)
        q_dst_list.append(pts_orig)
    p_src = np.vstack(p_src_list)
    q_dst = np.vstack(q_dst_list)
    p_mean = p_src.mean(axis=0)
    q_mean = q_dst.mean(axis=0)
    cov = (p_src - p_mean).T @ (q_dst - q_mean)
    u_svd, _, vt_svd = np.linalg.svd(cov)
    r_up = vt_svd.T @ u_svd.T
    if float(np.linalg.det(r_up)) < 0.0:
        vt_svd[-1, :] *= -1.0
        r_up = vt_svd.T @ u_svd.T
    # Center upright target in X/Y with bottom resting cleanly at z = 0
    all_up = (all_tgt - p_mean) @ r_up.T
    up_min = all_up.min(axis=0)
    up_max = all_up.max(axis=0)
    up_shift = np.array(
        [
            -0.5 * (up_min[0] + up_max[0]),
            -0.5 * (up_min[1] + up_max[1]),
            -up_min[2],
        ],
        dtype=float,
    )
    t_up = up_shift - r_up @ p_mean
    tgt_center_up = 0.5 * (up_min + up_max) + up_shift

    # Extract Rodrigues axis-angle of r_up for smooth flat-to-upright interpolation
    trace_r = float(np.clip(np.trace(r_up), -1.0, 3.0))
    up_angle = math.acos(max(-1.0, min(1.0, 0.5 * (trace_r - 1.0))))
    if up_angle < 1e-6:
        up_axis = np.array([0.0, 0.0, 1.0], dtype=float)
    elif abs(up_angle - math.pi) < 1e-4:
        # 180-degree rotation: pick largest diagonal column of (r_up + I)
        diag = np.diag(r_up) + 1.0
        idx_m = int(np.argmax(diag))
        col = r_up[:, idx_m] + np.eye(3)[idx_m]
        up_axis = col / max(float(np.linalg.norm(col)), 1e-12)
    else:
        up_axis = np.array(
            [r_up[2, 1] - r_up[1, 2], r_up[0, 2] - r_up[2, 0], r_up[1, 0] - r_up[0, 1]],
            dtype=float,
        ) / (2.0 * math.sin(up_angle))
        up_axis /= max(float(np.linalg.norm(up_axis)), 1e-12)

    def pack_frames(frames) -> list[dict[str, Any]]:
        return [
            {
                "t": round(f.t, 4),
                "a": [round(x, 5) for x in f.angles_rad],
                "sl": [round(x, 1) for x in f.string_lengths_mm],
                "mg": round(f.max_seam_gap_mm, 2),
                "ag": round(f.mean_seam_gap_mm, 2),
            }
            for f in frames
        ]

    sorted_hinges = sorted(
        [
            {
                "face_id": r.face_id,
                "parent_face_id": r.parent_face_id,
                "dir": r.fold_direction,
                "target_deg": r.target_angle_deg,
                "sim_deg": r.simulated_angle_deg,
                "err_deg": r.error_deg,
                "status": r.status,
            }
            for r in sim.hinge_reports
        ],
        key=lambda x: (-x["err_deg"], x["face_id"]),
    )

    return {
        "model_name": sim.model_name,
        "root_face_id": kin.root_face_id,
        "region_count": int(piece.get("region_count", 1)),
        "is_convex": bool(plan_dict.get("mesh", {}).get("is_convex", True)),
        "paper_thickness_mm": kin.paper_thickness_mm,
        "flat_span": round(flat_span, 2),
        "target_span": round(tgt_span, 2),
        "target_center": [round(float(c), 2) for c in tgt_center],
        "target_center_upright": [round(float(c), 2) for c in tgt_center_up],
        "upright_axis": [round(float(c), 6) for c in up_axis],
        "upright_angle": round(float(up_angle), 6),
        "upright_trans": [round(float(c), 3) for c in t_up],
        "region_palette": _REGION_RGB,
        "faces": faces_payload,
        "edges": edges_payload,
        "holes": holes_payload,
        "strings": strings_payload,
        "target_edges_3d": target_edges_3d,
        "physics_frames": pack_frames(sim.physics_frames),
        "ideal_frames": pack_frames(sim.ideal_frames),
        "summary": {
            "passed": sim.passed_verification,
            "closed_hinges": sim.closed_hinges,
            "total_hinges": sim.total_hinges,
            "inverted_hinges": sim.inverted_hinges,
            "fk_err_mm": sim.fk_target_closure_err_mm,
            "final_max_gap_mm": sim.final_max_seam_gap_mm,
            "final_mean_gap_mm": sim.final_mean_seam_gap_mm,
            "intersections": sim.self_intersecting_pairs_final,
            "pre_crease_pct": round(sim.pre_crease_frac * 100.0, 1),
            "friction_mu": sim.friction_mu,
            "notes": sim.summary_notes,
            "hinges": sorted_hinges,
        },
    }


def export_preview_html(
    plan_or_path: BuildPlan | dict[str, Any] | Path,
    out_path: Path,
    *,
    sim: SimulationResult | None = None,
    piece_index: int = 0,
    pre_crease_frac: float = 0.15,
    friction_mu: float = 0.06,
) -> tuple[Path, SimulationResult]:
    """Run pull-up simulation (if not provided) and write a standalone 3D HTML visualizer."""
    plan_dict = _load_plan_dict(plan_or_path)
    if sim is None:
        sim = simulate_pullup(
            plan_dict,
            piece_index=piece_index,
            pre_crease_frac=pre_crease_frac,
            friction_mu=friction_mu,
        )

    payload = _build_preview_payload(plan_dict, sim, piece_index=piece_index)
    payload_json = json.dumps(payload, separators=(",", ":"))
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    html = template.replace("__MODEL_NAME__", sim.model_name).replace(
        "__SIM_DATA_JSON__", payload_json
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path, sim
