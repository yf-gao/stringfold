"""M6: Rigid-panel + pull-string physics simulation and verification for pull-up nets."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from stringfold.schema import BuildPlan

LOOP_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _loop_label(sid: int) -> str:
    n = len(LOOP_LETTERS)
    if sid < n:
        return LOOP_LETTERS[sid]
    out: list[str] = []
    cur = sid
    while True:
        out.append(LOOP_LETTERS[cur % n])
        cur = cur // n - 1
        if cur < 0:
            break
    return "".join(reversed(out))


@dataclass
class HingeReport:
    """Per-hinge convergence and actuation diagnostic."""

    face_id: int
    parent_face_id: int
    fold_direction: Literal["valley", "mountain"]
    target_angle_deg: float
    simulated_angle_deg: float
    error_deg: float
    status: Literal["closed", "partial", "stalled", "inverted"]


@dataclass
class StringLoopReport:
    """Per-string length and pull-in telemetry."""

    string_id: int
    label: str
    hole_count: int
    flat_length_mm: float
    target_length_mm: float
    simulated_length_mm: float
    pull_in_mm: float


@dataclass
class SimulationFrame:
    """One sampled state along a folding trajectory."""

    t: float
    angles_rad: list[float]
    string_lengths_mm: list[float]
    max_seam_gap_mm: float
    mean_seam_gap_mm: float


@dataclass
class SimulationResult:
    """Full physics pull-up simulation trajectory and quantitative verification report."""

    model_name: str
    piece_id: int
    root_face_id: int
    non_root_face_ids: list[int]
    target_angles_rad: list[float]
    simulated_angles_rad: list[float]
    physics_frames: list[SimulationFrame]
    ideal_frames: list[SimulationFrame]
    hinge_reports: list[HingeReport]
    string_reports: list[StringLoopReport]
    fk_target_closure_err_mm: float
    final_max_seam_gap_mm: float
    final_mean_seam_gap_mm: float
    closed_hinges: int
    total_hinges: int
    inverted_hinges: int
    self_intersecting_pairs_final: int
    passed_verification: bool
    pre_crease_frac: float
    friction_mu: float
    summary_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 right-handed rotation matrix around unit `axis` by `angle` radians."""
    if abs(angle) < 1e-12:
        return np.eye(3, dtype=float)
    ax = axis / max(float(np.linalg.norm(axis)), 1e-12)
    c = math.cos(angle)
    s = math.sin(angle)
    kx, ky, kz = float(ax[0]), float(ax[1]), float(ax[2])
    k_mat = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=float,
    )
    return np.eye(3, dtype=float) + s * k_mat + (1.0 - c) * (k_mat @ k_mat)


def _ear_clip_triangulate_2d(pts: list[tuple[float, float]]) -> list[tuple[int, int, int]]:
    """Triangulate a simple 2D polygon (convex or non-convex, CW or CCW) into local index tris."""
    n = len(pts)
    if n < 3:
        return []
    if n == 3:
        return [(0, 1, 2)]

    # Signed area determines winding (+ = CCW, - = CW)
    area2 = sum(
        pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
        for i in range(n)
    )
    orient = 1.0 if area2 >= 0.0 else -1.0

    def cross2(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def pt_in_tri(
        p: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
        c: tuple[float, float],
    ) -> bool:
        c1 = cross2(a, b, p) * orient
        c2 = cross2(b, c, p) * orient
        c3 = cross2(c, a, p) * orient
        return c1 >= -1e-9 and c2 >= -1e-9 and c3 >= -1e-9

    idx = list(range(n))
    tris: list[tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n * n + 10:
        guard += 1
        clipped = False
        m = len(idx)
        for i in range(m):
            ia, ib, ic = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            pa, pb, pc = pts[ia], pts[ib], pts[ic]
            if cross2(pa, pb, pc) * orient <= 1e-10:
                continue
            if any(
                pt_in_tri(pts[k], pa, pb, pc)
                for k in idx
                if k not in (ia, ib, ic)
            ):
                continue
            tris.append((ia, ib, ic))
            idx.pop(i)
            clipped = True
            break
        if not clipped:
            break

    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    elif len(idx) > 3:
        # Degenerate fallback: fan from first remaining vertex
        for i in range(1, len(idx) - 1):
            tris.append((idx[0], idx[i], idx[i + 1]))
    return tris


def _segment_intersects_triangle_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-4,
) -> bool:
    """Möller-Trumbore strict interior intersection test between 3D segment p0->p1 and triangle."""
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < 1e-9:
        return False
    f = 1.0 / a
    s = p0 - v0
    u = f * float(np.dot(s, h))
    if u < eps or u > 1.0 - eps:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v < eps or (u + v) > 1.0 - eps:
        return False
    t = f * float(np.dot(e2, q))
    return eps < t < 1.0 - eps


def _triangles_intersect_3d(
    ta: tuple[np.ndarray, np.ndarray, np.ndarray],
    tb: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> bool:
    """Return True if two non-adjacent 3D triangles strictly penetrate each other."""
    for i in range(3):
        if _segment_intersects_triangle_3d(ta[i], ta[(i + 1) % 3], tb[0], tb[1], tb[2]):
            return True
    for i in range(3):
        if _segment_intersects_triangle_3d(tb[i], tb[(i + 1) % 3], ta[0], ta[1], ta[2]):
            return True
    return False


def _load_plan_dict(plan_or_path: BuildPlan | dict[str, Any] | Path) -> dict[str, Any]:
    if isinstance(plan_or_path, Path):
        return json.loads(plan_or_path.read_text(encoding="utf-8"))
    if isinstance(plan_or_path, BuildPlan):
        return plan_or_path.to_dict()
    return plan_or_path


class KinematicNet:
    """Exact rigid-panel forward kinematics and analytical string Jacobian for an unfolded piece."""

    def __init__(self, plan_dict: dict[str, Any], piece_index: int = 0) -> None:
        self.plan = plan_dict
        self.piece = plan_dict["pieces"][piece_index]
        self.piece_id: int = int(self.piece["piece_id"])
        self.root_face_id: int = int(self.piece["root_face_id"])
        self.paper_thickness_mm: float = float(
            plan_dict.get("fabrication", {}).get("paper_thickness_mm", 0.38)
        )

        self.faces: dict[int, dict[str, Any]] = {
            int(f["face_id"]): f for f in self.piece["faces"]
        }
        fold_by_pair: dict[frozenset[int], dict[str, Any]] = {}
        for edge in self.piece["edges"]:
            if edge["edge_type"] == "fold":
                fold_by_pair[frozenset(int(x) for x in edge["face_ids"])] = edge

        # BFS topological order (parent always before child)
        self.order: list[int] = sorted(
            self.faces.keys(), key=lambda fid: (int(self.faces[fid]["depth"]), fid)
        )
        self.non_root: list[int] = [fid for fid in self.order if fid != self.root_face_id]
        self.dof_idx: dict[int, int] = {fid: i for i, fid in enumerate(self.non_root)}

        # Center flat coordinates around root face centroid for clean 3D framing
        root_pts = np.asarray(self.faces[self.root_face_id]["vertices_2d"], dtype=float)
        self.origin_2d = root_pts.mean(axis=0)

        self.flat_verts: dict[int, np.ndarray] = {}
        self.face_tris_local: dict[int, list[tuple[int, int, int]]] = {}
        self.face_v3d_sets: dict[int, set[int]] = {}
        for fid, f in self.faces.items():
            pts2 = [(p[0] - self.origin_2d[0], p[1] - self.origin_2d[1]) for p in f["vertices_2d"]]
            self.flat_verts[fid] = np.array([[x, y, 0.0] for x, y in pts2], dtype=float)
            self.face_tris_local[fid] = _ear_clip_triangulate_2d(pts2)
            self.face_v3d_sets[fid] = {int(v) for v in f["vertex_3d_ids"]}

        # Hinge edges (pa_flat, pb_flat) in parent's directed loop orientation:
        # interior lies RIGHT of pa->pb, child lies LEFT -> +theta folds UP (+Z valley)
        self.hinges_flat: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.fold_directions: dict[int, Literal["valley", "mountain"]] = {}
        self.target_theta = np.zeros(len(self.non_root), dtype=float)

        for fid in self.non_root:
            f = self.faces[fid]
            pfid = int(f["parent_face_id"])
            pf = self.faces[pfid]
            f_vids = [int(v) for v in f["vertex_3d_ids"]]
            pf_vids = [int(v) for v in pf["vertex_3d_ids"]]
            f_dir_edges = {(f_vids[i], f_vids[(i + 1) % len(f_vids)]) for i in range(len(f_vids))}
            pa_flat = pb_flat = None
            for i in range(len(pf_vids)):
                u, v = pf_vids[i], pf_vids[(i + 1) % len(pf_vids)]
                if (v, u) in f_dir_edges:
                    pa_flat = self.flat_verts[pfid][i]
                    pb_flat = self.flat_verts[pfid][(i + 1) % len(pf_vids)]
                    break
            if pa_flat is None or pb_flat is None:
                raise RuntimeError(f"Could not locate shared hinge edge for face {fid}->{pfid}")
            self.hinges_flat[fid] = (pa_flat, pb_flat)

            e_info = fold_by_pair[frozenset((fid, pfid))]
            direction: Literal["valley", "mountain"] = (
                "mountain" if e_info["fold_direction"] == "mountain" else "valley"
            )
            self.fold_directions[fid] = direction
            sign = 1.0 if direction == "valley" else -1.0
            self.target_theta[self.dof_idx[fid]] = sign * float(e_info["dihedral_angle_rad"])

        # Ancestor hinge chain per face
        self.ancestors: dict[int, list[int]] = {}
        for fid in self.faces:
            anc: list[int] = []
            cur = fid
            while cur != self.root_face_id:
                anc.append(cur)
                cur = int(self.faces[cur]["parent_face_id"])
            self.ancestors[fid] = anc

        # Cut-seam coincident 3D vertex pairs: (face_a, local_idx_a, face_b, local_idx_b)
        v_copies: dict[int, list[tuple[int, int]]] = {}
        for fid, f in self.faces.items():
            for li, vid in enumerate(f["vertex_3d_ids"]):
                v_copies.setdefault(int(vid), []).append((fid, li))
        self.seam_vertex_pairs: list[tuple[int, int, int, int]] = []
        for copies in v_copies.values():
            for i in range(len(copies)):
                fa, la = copies[i]
                pa = self.flat_verts[fa][la]
                for j in range(i + 1, len(copies)):
                    fb, lb = copies[j]
                    pb = self.flat_verts[fb][lb]
                    # Only track pairs that are separated in the flat 2D net
                    if float(np.linalg.norm(pa - pb)) > 1e-3:
                        self.seam_vertex_pairs.append((fa, la, fb, lb))

        # Routing holes and ordered string loops for this piece
        self.holes: dict[int, dict[str, Any]] = {}
        self.hole_flat_pos: dict[int, np.ndarray] = {}
        for h in plan_dict["routing"]["holes"]:
            if int(h["piece_id"]) != self.piece_id:
                continue
            hid = int(h["hole_id"])
            self.holes[hid] = h
            self.hole_flat_pos[hid] = np.array(
                [float(h["x"]) - self.origin_2d[0], float(h["y"]) - self.origin_2d[1], 0.0],
                dtype=float,
            )

        self.string_loops: dict[int, list[tuple[int, str]]] = {}
        for st in plan_dict["routing"]["steps"]:
            hid = int(st["hole_id"])
            if hid not in self.holes:
                continue
            sid = int(st.get("string_id", 0))
            self.string_loops.setdefault(sid, []).append((hid, str(st["entry_side"])))

    def forward_kinematics(
        self, theta: np.ndarray
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, tuple[np.ndarray, np.ndarray]],
    ]:
        """Return (R_by_face, t_by_face, hinge_world_origin_axis) for fold vector `theta`."""
        rot: dict[int, np.ndarray] = {self.root_face_id: np.eye(3, dtype=float)}
        trn: dict[int, np.ndarray] = {self.root_face_id: np.zeros(3, dtype=float)}
        hinge_world: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for fid in self.non_root:
            pfid = int(self.faces[fid]["parent_face_id"])
            pa0, pb0 = self.hinges_flat[fid]
            rp, tp = rot[pfid], trn[pfid]
            pa = rp @ pa0 + tp
            pb = rp @ pb0 + tp
            axis = pb - pa
            axis_len = float(np.linalg.norm(axis))
            axis_u = axis / max(axis_len, 1e-12)
            hinge_world[fid] = (pa, axis_u)

            dr = _rodrigues(axis_u, float(theta[self.dof_idx[fid]]))
            rot[fid] = dr @ rp
            trn[fid] = pa + dr @ (tp - pa)

        return rot, trn, hinge_world

    def seam_gap_stats(self, theta: np.ndarray) -> tuple[float, float]:
        """Return (max_seam_gap_mm, mean_seam_gap_mm) across all separated 3D vertex copies."""
        if not self.seam_vertex_pairs:
            return 0.0, 0.0
        rot, trn, _ = self.forward_kinematics(theta)
        gaps: list[float] = []
        for fa, la, fb, lb in self.seam_vertex_pairs:
            pa = rot[fa] @ self.flat_verts[fa][la] + trn[fa]
            pb = rot[fb] @ self.flat_verts[fb][lb] + trn[fb]
            gaps.append(float(np.linalg.norm(pa - pb)))
        return float(max(gaps)), float(sum(gaps) / len(gaps))

    def string_lengths_and_grad(
        self,
        theta: np.ndarray,
        *,
        friction_mu: float = 0.0,
        use_thickness_offset: bool = True,
        intra_island_only: bool = False,
        mountain_stitch_weight: float = 1.0,
    ) -> tuple[list[float], np.ndarray]:
        """Compute per-loop 3D string lengths and analytical generalized gradient dL/dtheta."""
        rot, trn, hw = self.forward_kinematics(theta)
        half_t = 0.5 * self.paper_thickness_mm if use_thickness_offset else 0.0

        # Precompute midplane hole world positions & face interior (+Z) normals
        hole_mid: dict[int, np.ndarray] = {}
        face_in_n: dict[int, np.ndarray] = {}
        for fid, rmat in rot.items():
            face_in_n[fid] = rmat[:, 2]
        for hid, p0 in self.hole_flat_pos.items():
            fid = int(self.holes[hid]["face_id"])
            hole_mid[hid] = rot[fid] @ p0 + trn[fid]

        lengths: list[float] = []
        grad = np.zeros(len(self.non_root), dtype=float)

        for sid in sorted(self.string_loops):
            seq = self.string_loops[sid]
            n = len(seq)
            if n < 2:
                lengths.append(0.0)
                continue
            is_mnt_stitch = n == 2

            seg_vecs: list[np.ndarray] = []
            seg_pts: list[tuple[np.ndarray, np.ndarray, int, int]] = []
            loop_len = 0.0

            for i in range(n):
                ha, side_a = seq[i]
                hb, _ = seq[(i + 1) % n]
                fa = int(self.holes[ha]["face_id"])
                fb = int(self.holes[hb]["face_id"])
                # Entering from convex (back) exits onto concave (+Z inside) surface
                z_sign = 1.0 if side_a == "convex" else -1.0
                pa = hole_mid[ha] + (z_sign * half_t) * face_in_n[fa]
                pb = hole_mid[hb] + (z_sign * half_t) * face_in_n[fb]
                diff = pb - pa
                dist = float(np.linalg.norm(diff))
                loop_len += dist
                seg_vecs.append(diff / max(dist, 1e-9))
                seg_pts.append((pa, pb, fa, fb))

            lengths.append(loop_len)

            if intra_island_only and is_mnt_stitch:
                continue

            # Capstan friction attenuation symmetrically from both pull tails (at index 0)
            cum_turn = np.zeros(n, dtype=float)
            if friction_mu > 1e-9 and n >= 3:
                turn_at = np.zeros(n, dtype=float)
                for i in range(n):
                    u_prev = seg_vecs[(i - 1) % n]
                    u_curr = seg_vecs[i]
                    cos_t = float(np.clip(np.dot(u_prev, u_curr), -1.0, 1.0))
                    turn_at[i] = math.acos(cos_t)
                fwd = np.cumsum(turn_at)
                bwd = np.cumsum(turn_at[::-1])[::-1]
                for i in range(n):
                    # Distance in cumulative turn angle from either tail at step 0
                    cum_turn[i] = min(float(fwd[i]), float(bwd[i]))

            for i in range(n):
                pa, pb, fa, fb = seg_pts[i]
                if intra_island_only:
                    path_dofs = set(self.ancestors[fa]) ^ set(self.ancestors[fb])
                    if any(self.fold_directions[f] == "mountain" for f in path_dofs):
                        continue
                u = seg_vecs[i]
                if float(np.linalg.norm(pb - pa)) < 1e-6:
                    continue
                base_w = mountain_stitch_weight if is_mnt_stitch else 1.0
                tension = (
                    base_w * math.exp(-friction_mu * float(cum_turn[i]))
                    if friction_mu > 1e-9
                    else base_w
                )
                tu = tension * u
                for anc in self.ancestors[fb]:
                    o, ax = hw[anc]
                    grad[self.dof_idx[anc]] += float(np.dot(tu, np.cross(ax, pb - o)))
                for anc in self.ancestors[fa]:
                    o, ax = hw[anc]
                    grad[self.dof_idx[anc]] -= float(np.dot(tu, np.cross(ax, pa - o)))

        return lengths, grad

    def count_self_intersections(self, theta: np.ndarray) -> int:
        """Count pairs of faces whose 3D interiors strictly penetrate each other.

        Shrinking each triangle by 2% toward its centroid ignores clean boundary/vertex
        contact along closed seams while catching inverted panels slicing through
        vertex-adjacent neighbors.
        """
        rot, trn, _ = self.forward_kinematics(theta)
        fids = self.order
        fold_pairs: set[tuple[int, int]] = set()
        for fid in self.non_root:
            pfid = int(self.faces[fid]["parent_face_id"])
            fold_pairs.add((min(fid, pfid), max(fid, pfid)))

        world_tris: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        bboxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        shrink = 0.98

        for fid in fids:
            pts3 = (self.flat_verts[fid] @ rot[fid].T) + trn[fid]
            shrunk_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for a, b, c in self.face_tris_local[fid]:
                pa, pb, pc = pts3[a], pts3[b], pts3[c]
                ctr = (pa + pb + pc) / 3.0
                shrunk_tris.append(
                    (
                        ctr + shrink * (pa - ctr),
                        ctr + shrink * (pb - ctr),
                        ctr + shrink * (pc - ctr),
                    )
                )
            world_tris[fid] = shrunk_tris
            bboxes[fid] = (pts3.min(axis=0), pts3.max(axis=0))

        colliding_pairs = 0
        for i in range(len(fids)):
            fa = fids[i]
            lo_a, hi_a = bboxes[fa]
            for j in range(i + 1, len(fids)):
                fb = fids[j]
                if (min(fa, fb), max(fa, fb)) in fold_pairs:
                    continue
                lo_b, hi_b = bboxes[fb]
                if np.any(hi_a < lo_b + 1e-4) or np.any(hi_b < lo_a + 1e-4):
                    continue
                hit = False
                for ta in world_tris[fa]:
                    for tb in world_tris[fb]:
                        if _triangles_intersect_3d(ta, tb):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    colliding_pairs += 1
        return colliding_pairs


def simulate_pullup(
    plan_or_path: BuildPlan | dict[str, Any] | Path,
    *,
    piece_index: int = 0,
    pre_crease_frac: float = 0.15,
    friction_mu: float = 0.06,
    crease_stiffness: float = 0.015,
    num_steps: int = 750,
    sample_frames: int = 44,
) -> SimulationResult:
    """Run rigid-panel + pull-string tension physics simulation and return verification results.

    Physical model:
      - Panels are rigid polygons hinged along the unfolding spanning tree.
      - Strings exert exact analytical generalized torque `-T * dL/dtheta` along each loop
        (with optional capstan friction attenuation `exp(-mu * cumulative_turn)` and paper
        thickness front/back offset).
      - Paper creases start gently pre-creased at `pre_crease_frac * target_theta` with mild
        elastic restoring torque `crease_stiffness * (theta_rest - theta)`.
      - Unilateral shell-contact stops prevent panels from over-folding *past* their closed 3D
        contact angle, while intentionally NOT preventing wrong-way inversion — so any mountain
        or valley hinge pulled the wrong way is faithfully exposed for verification.
    """
    plan = _load_plan_dict(plan_or_path)
    kin = KinematicNet(plan, piece_index=piece_index)
    n_dof = len(kin.non_root)
    target = kin.target_theta.copy()

    # 1. Verify exact 3D closure of target geometry
    fk_err, _ = kin.seam_gap_stats(target)

    # 2. Compute baseline flat & target string lengths
    flat_theta = np.zeros(n_dof, dtype=float)
    flat_lens, _ = kin.string_lengths_and_grad(flat_theta, friction_mu=0.0)
    target_lens, _ = kin.string_lengths_and_grad(target, friction_mu=0.0)

    # 3. Record trajectory: flat (t=0) -> pre-crease (t=0.08) -> physics string pull (t=0.08..1.0)
    theta_rest = float(pre_crease_frac) * target
    physics_frames: list[SimulationFrame] = []

    def make_frame(t_val: float, th: np.ndarray) -> SimulationFrame:
        lens, _ = kin.string_lengths_and_grad(th, friction_mu=0.0)
        max_g, mean_g = kin.seam_gap_stats(th)
        return SimulationFrame(
            t=float(t_val),
            angles_rad=[float(x) for x in th],
            string_lengths_mm=[float(x) for x in lens],
            max_seam_gap_mm=max_g,
            mean_seam_gap_mm=mean_g,
        )

    # Pre-crease phase (4 frames: 0.00 -> 0.08)
    n_pre = 4
    for k in range(n_pre):
        frac = k / max(n_pre - 1, 1)
        th_pre = frac * theta_rest
        physics_frames.append(make_frame(0.08 * frac, th_pre))

    # Physics pull-up integration (overdamped quasi-static dynamics as tension ramps 0 -> 1)
    theta = theta_rest.copy()
    n_pull_frames = max(10, sample_frames - n_pre)
    # Non-linear capture schedule (denser early when folding motion is fastest)
    capture_iters = sorted(
        {
            min(
                num_steps - 1,
                max(0, int(round(((k + 1) / n_pull_frames) ** 1.35 * (num_steps - 1)))),
            )
            for k in range(n_pull_frames)
        }
    )
    capture_set = set(capture_iters)
    cap_idx = 0

    for it in range(num_steps):
        ramp = min(1.0, (it + 1) / max(1, int(0.15 * num_steps)))
        _, grad_l = kin.string_lengths_and_grad(theta, friction_mu=friction_mu)
        tau_string = -ramp * grad_l
        tau_crease = crease_stiffness * (theta_rest - theta)
        tau = tau_string + tau_crease

        step = np.clip(0.0045 * tau, -0.035, 0.035)
        theta = theta + step

        # Unilateral physical shell contact: stop over-folding past closed 3D contact,
        # while allowing wrong-way bending up to +/- 120 deg so inversions are exposed honestly!
        for i in range(n_dof):
            if target[i] >= 0.0:
                theta[i] = min(theta[i], target[i])
                theta[i] = max(theta[i], -2.0 * math.pi / 3.0)
            else:
                theta[i] = max(theta[i], target[i])
                theta[i] = min(theta[i], 2.0 * math.pi / 3.0)

        if it in capture_set:
            cap_idx += 1
            t_val = 0.08 + 0.92 * (cap_idx / len(capture_iters))
            physics_frames.append(make_frame(t_val, theta))

    # 4. Build ideal geometric interpolation trajectory for visual comparison
    ideal_frames: list[SimulationFrame] = []
    n_ideal = max(20, sample_frames)
    for k in range(n_ideal):
        t_val = k / (n_ideal - 1)
        # Smooth ease-in-out
        s = t_val * t_val * (3.0 - 2.0 * t_val)
        ideal_frames.append(make_frame(t_val, s * target))

    # 5. Per-hinge verification report
    hinge_reports: list[HingeReport] = []
    closed_cnt = 0
    inverted_cnt = 0
    for fid in kin.non_root:
        i = kin.dof_idx[fid]
        tgt_deg = math.degrees(float(target[i]))
        sim_deg = math.degrees(float(theta[i]))
        err_deg = abs(sim_deg - tgt_deg)

        is_inverted = (
            (tgt_deg > 1.0 and sim_deg < -5.0) or (tgt_deg < -1.0 and sim_deg > 5.0)
        )
        if err_deg <= 5.0:
            status: Literal["closed", "partial", "stalled", "inverted"] = "closed"
            closed_cnt += 1
        elif is_inverted:
            status = "inverted"
            inverted_cnt += 1
        elif abs(tgt_deg) > 1e-3 and (sim_deg / tgt_deg) >= 0.4:
            status = "partial"
        else:
            status = "stalled"

        hinge_reports.append(
            HingeReport(
                face_id=fid,
                parent_face_id=int(kin.faces[fid]["parent_face_id"]),
                fold_direction=kin.fold_directions[fid],
                target_angle_deg=round(tgt_deg, 2),
                simulated_angle_deg=round(sim_deg, 2),
                error_deg=round(err_deg, 2),
                status=status,
            )
        )

    # 6. Per-string loop report
    final_lens, _ = kin.string_lengths_and_grad(theta, friction_mu=0.0)
    string_reports: list[StringLoopReport] = []
    for idx, sid in enumerate(sorted(kin.string_loops)):
        fl = flat_lens[idx]
        tl = target_lens[idx]
        sl = final_lens[idx]
        string_reports.append(
            StringLoopReport(
                string_id=sid,
                label=_loop_label(sid),
                hole_count=len(kin.string_loops[sid]),
                flat_length_mm=round(fl, 1),
                target_length_mm=round(tl, 1),
                simulated_length_mm=round(sl, 1),
                pull_in_mm=round(fl - sl, 1),
            )
        )

    final_max_gap, final_mean_gap = kin.seam_gap_stats(theta)
    intersections = kin.count_self_intersections(theta)

    passed = (
        closed_cnt == n_dof
        and inverted_cnt == 0
        and final_max_gap <= 2.5
        and intersections == 0
    )

    notes: list[str] = []
    if passed:
        notes.append(
            f"PASS: All {n_dof}/{n_dof} hinges closed cleanly under pure string tension "
            f"(max seam gap {final_max_gap:.2f} mm, 0 self-intersections)."
        )
    else:
        notes.append(
            f"PARTIAL CLOSURE: {closed_cnt}/{n_dof} hinges closed (<=5 deg error), "
            f"mean seam gap {final_mean_gap:.2f} mm, max gap {final_max_gap:.2f} mm."
        )
        if inverted_cnt > 0:
            inv_faces = [r.face_id for r in hinge_reports if r.status == "inverted"]
            notes.append(
                f"{inverted_cnt} hinge(s) inverted under interior tension (faces {inv_faces}) — "
                "pre-fold mountain hinges firmly outward or assist by hand during pull-up."
            )
        stalled = [r.face_id for r in hinge_reports if r.status == "stalled"]
        if stalled:
            notes.append(
                f"{len(stalled)} hinge(s) stalled (<40% folded: faces {stalled}) — "
                "check string tension or add a local join across that seam."
            )
        if intersections > 0:
            notes.append(
                f"{intersections} non-adjacent face pair(s) intersect at final simulated state."
            )

    return SimulationResult(
        model_name=str(plan.get("model_name", "model")),
        piece_id=kin.piece_id,
        root_face_id=kin.root_face_id,
        non_root_face_ids=list(kin.non_root),
        target_angles_rad=[float(x) for x in target],
        simulated_angles_rad=[float(x) for x in theta],
        physics_frames=physics_frames,
        ideal_frames=ideal_frames,
        hinge_reports=hinge_reports,
        string_reports=string_reports,
        fk_target_closure_err_mm=round(fk_err, 6),
        final_max_seam_gap_mm=round(final_max_gap, 3),
        final_mean_seam_gap_mm=round(final_mean_gap, 3),
        closed_hinges=closed_cnt,
        total_hinges=n_dof,
        inverted_hinges=inverted_cnt,
        self_intersecting_pairs_final=intersections,
        passed_verification=passed,
        pre_crease_frac=pre_crease_frac,
        friction_mu=friction_mu,
        summary_notes=notes,
    )
