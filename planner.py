"""Collision model and path planner on the observed point cloud. Port of the running evaluation's planner:

  pc_collision_mm, _build_env_tree, segment_collision_mm, plan_rrt_connect   conspace/libero/pure_rgbd_ctrl.py
  hull_pen_mm, collision_part                                               semcon/sim_worker.py (SessionV1)

Same checks, same constants, same order. The obstacles are the points the cameras saw and the table plane. Differences, both
because the robot is another one: kinematics from robot_model.py instead of MuJoCo, and 6 joints instead of 7. As in the
running code, the robot's own links are not checked against each other.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from robot_model import LINKS, RobotModel

HULL_CLEAR_M = 0.006           # an observed point closer than this to a link counts as touching it


class PureRGBDController:
    def __init__(self, model: RobotModel, table_z: float, q_photo, seed: int = 0, *, fast_collision: bool | None = None):
        self.model, self.table_z, self.q_photo = model, float(table_z), np.asarray(q_photo, float)
        self.q_lo, self.q_hi = model.q_lo, model.q_hi
        self._rng = np.random.default_rng(seed)
        self._F: dict[str, np.ndarray] = {}              # link poses of the last configuration looked at
        if fast_collision is None:
            import os
            fast_collision = os.environ.get("SEMCON_FAST_COLLISION", "1").strip().lower() not in ("0", "false", "no")
        self.fast_collision = bool(fast_collision)

    def _fk(self, q_arm, open_w: float = 0.04) -> np.ndarray:
        self._F = self.model.frames(q_arm, open_w=open_w)
        return self._F["G"]

    # ------------------------------------------------------------------------------------------ robot against the scene
    def hull_pen_mm(self, tree, table: bool = True) -> tuple[float, str, dict | None]:
        """Penetration (mm) of the link hulls into the points of tree and the table plane, at the kinematics in self._F."""
        tz = float(self.table_z)
        best, lab, ex = 0.0, "none", None
        for h in self.model.link_hulls:
            Rb, pb = self._F[h["body"]][:3, :3], self._F[h["body"]][:3, 3]
            if table:
                zmin = float(np.min(h["V"] @ Rb[2] + pb[2]))
                pt = 1500.0 * ((tz - 0.004) - zmin)
                if pt > best:
                    best, lab, ex = pt, f"table:{h['name']}", None
            if tree is None:
                continue
            idx = tree.query_ball_point(pb + Rb @ h["c"], h["R"] + HULL_CLEAR_M)
            if not idx:
                continue
            P = (tree.data[idx] - pb) @ Rb                     # points in the link frame
            sd = np.max(P @ h["A"].T + h["b"], axis=1)         # signed distance lower bound (<0 inside)
            k = int(np.argmin(sd))
            pc = 1000.0 * (HULL_CLEAR_M - float(sd[k]))
            if pc > best:
                best, lab = pc, f"cloud:{h['name']}"
                ex = dict(part=h["name"], pen_mm=round(pc, 1), pt=np.round(tree.data[idx[k]], 3).tolist())
        return best, lab, ex

    def pc_collision_mm(self, q_arm, open_w: float = 0.04, env_tree: cKDTree | None = None, held_pts_tcp=None,
                        check_fingers: bool = True, allow_support_z: float | None = None) -> float:
        """Penetration (mm) of hand, links and held object into the table plane and the observed points."""
        T_tcp = self._fk(q_arm, open_w=open_w)
        table_z, worst = float(self.table_z), 0.0
        worst = max(worst, 1500.0 * ((table_z - 0.006) - float(T_tcp[2, 3])))

        R, p = T_tcp[:3, :3], T_tcp[:3, 3]
        half_g = float(np.clip(0.5 * open_w, 0.0025, 0.045))
        tip_pts = [p + half_g * R[:, 0], p - half_g * R[:, 0]]
        for tp in tip_pts:
            pen = (table_z + (0.008 if check_fingers else 0.002)) - float(tp[2])
            if pen > 0.0:
                worst = max(worst, 1200.0 * pen)

        if env_tree is not None:
            if check_fingers:
                fdists, _ = env_tree.query(np.asarray(tip_pts, float), workers=1)
                worst = max(worst, float(np.max((0.014 - fdists) * 1000.0)))
            if held_pts_tcp is not None and len(held_pts_tcp) > 0:
                h_w = (R @ np.asarray(held_pts_tcp, float).T).T + p
                h_min_z = float(h_w[:, 2].min())
                if allow_support_z is None and h_min_z < table_z + 0.004:
                    worst = max(worst, 1200.0 * ((table_z + 0.004) - h_min_z))
                h_check = h_w[h_w[:, 2] > allow_support_z] if allow_support_z is not None else h_w
                if len(h_check) > 0:
                    hd, _ = env_tree.query(h_check, workers=1)
                    worst = max(worst, float(np.max((0.012 - hd) * 1000.0)))
        return max(0.0, float(worst), self.hull_pen_mm(env_tree)[0])

    def collision_part(self, q, open_w, tree, check_fingers=True) -> str:
        """Which part of the robot is deepest in collision at q, and against what: the reason a contact was rejected."""
        T = self._fk(np.asarray(q, float), open_w=open_w)
        best, lab, _ = self.hull_pen_mm(tree)
        if check_fingers and tree is not None:
            R, p = T[:3, :3], T[:3, 3]
            hg = float(np.clip(0.5 * open_w, 0.0025, 0.045))
            for tp in (p + hg * R[:, 0], p - hg * R[:, 0]):
                dd, _ = tree.query(tp)
                if 1000.0 * (0.014 - float(dd)) > best:
                    best, lab = 1000.0 * (0.014 - float(dd)), "cloud:fingertips"
        return lab

    def _build_env_tree(self, env_pts_w: Any) -> cKDTree | None:
        if env_pts_w is None or len(env_pts_w) < 5:
            return None
        arr = np.asarray(env_pts_w, dtype=float)
        # Keep above-table points for obstacle queries (tabletop itself is handled analytically by table_z)
        m = arr[:, 2] >= float(self.table_z) + 0.014
        arr = arr[m]
        if len(arr) < 5:
            return None
        return cKDTree(arr)

    def trajectory_collision_free(
        self,
        qs: np.ndarray,
        *,
        open_w: float = 0.04,
        env_tree: cKDTree | None = None,
        held_pts_tcp=None,
        check_fingers: bool = True,
        allow_support_z: float | None = None,
        tol_mm: float = 6.0,
        links_only: bool = False,
        sample_padding: float | np.ndarray = 0.0,
    ) -> bool:
        """Exact upper-bound kinematic safety certificate over sampled configurations `qs` ([N, 6]):
            D_b = sum_{j < dof(b)} 2 * sin(min(h_j, pi) / 2) * (d_{j,b} + R_b).
        Supports inter-sample quadratic curvature padding (`a_max * dt^2 / 8`), tight J1 vertical scaling,
        and vectorized batch narrow-phase checking of unresolved parts before scalar fallback."""
        arr = np.asarray(qs, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 6 or len(arr) == 0:
            return len(arr) == 0
        if not np.isfinite(arr).all():
            return False
        pad_arr = np.broadcast_to(np.asarray(sample_padding, dtype=float), (6,))
        if not np.isfinite(pad_arr).all() or np.any(pad_arr < 0.0):
            return False

        table_z = float(self.table_z)
        tol_m = float(tol_mm) / 1000.0
        half_g = float(np.clip(0.5 * open_w, 0.0025, 0.045))
        tip_z_req = table_z + (0.008 if check_fingers else 0.002)
        hulls = self.model.link_hulls
        n_hulls = len(hulls)

        if not links_only and held_pts_tcp is not None and len(held_pts_tcp) > 0:
            h_arr = np.asarray(held_pts_tcp, dtype=float)
            c_h = h_arr.mean(axis=0)
            R_h = float(np.linalg.norm(h_arr - c_h, axis=1).max())
        else:
            h_arr = c_h = None
            R_h = 0.0

        if links_only:
            if env_tree is None:
                return True
            init_misc = (False, False, False, False, False)
            init_htbl: tuple[int, ...] = ()
            init_henv: tuple[int, ...] = tuple(range(n_hulls))
        else:
            init_misc = (
                True,
                True,
                bool(env_tree is not None and check_fingers),
                bool(h_arr is not None and allow_support_z is None),
                bool(h_arr is not None and env_tree is not None),
            )
            init_htbl = tuple(range(n_hulls))
            init_henv = tuple(range(n_hulls)) if env_tree is not None else ()

        def _check_single(
            q_one: np.ndarray,
            misc: tuple[bool, bool, bool, bool, bool],
            htbl: tuple[int, ...],
            henv: tuple[int, ...],
        ) -> bool:
            chk_tcp_tbl, chk_tip_tbl, chk_tip_env, chk_held_tbl, chk_held_env = misc
            F = self.model.frames(q_one, open_w=open_w)
            T_tcp = F["G"]
            R, p = T_tcp[:3, :3], T_tcp[:3, 3]
            if chk_tcp_tbl and 1500.0 * ((table_z - 0.006) - float(p[2])) > tol_mm:
                return False
            if chk_tip_tbl or chk_tip_env:
                t0 = p + half_g * R[:, 0]
                t1 = p - half_g * R[:, 0]
                if chk_tip_tbl and (
                    1200.0 * (tip_z_req - float(t0[2])) > tol_mm
                    or 1200.0 * (tip_z_req - float(t1[2])) > tol_mm
                ):
                    return False
                if chk_tip_env:
                    fd, _ = env_tree.query(np.array([t0, t1]), workers=1)
                    if float(np.max((0.014 - fd) * 1000.0)) > tol_mm:
                        return False
            if chk_held_tbl or chk_held_env:
                h_w = h_arr @ R.T + p
                if chk_held_tbl:
                    h_min_z = float(h_w[:, 2].min())
                    if h_min_z < table_z + 0.004 and 1200.0 * ((table_z + 0.004) - h_min_z) > tol_mm:
                        return False
                if chk_held_env:
                    h_check = h_w[h_w[:, 2] > allow_support_z] if allow_support_z is not None else h_w
                    if len(h_check) > 0:
                        hd, _ = env_tree.query(h_check, workers=1)
                        if float(np.max((0.012 - hd) * 1000.0)) > tol_mm:
                            return False
            for hi in htbl:
                h = hulls[hi]
                Fb = F[h["body"]]
                zmin = float(np.min(h["V"] @ Fb[2, :3] + Fb[2, 3]))
                if 1500.0 * ((table_z - 0.004) - zmin) > tol_mm:
                    return False
            for hi in henv:
                h = hulls[hi]
                Fb = F[h["body"]]
                Rb, pb = Fb[:3, :3], Fb[:3, 3]
                idx = env_tree.query_ball_point(pb + Rb @ h["c"], h["R"] + HULL_CLEAR_M)
                if idx:
                    P = (env_tree.data[idx] - pb) @ Rb
                    sd = np.max(P @ h["A"].T + h["b"], axis=1)
                    if 1000.0 * (HULL_CLEAR_M - float(np.min(sd))) > tol_mm:
                        return False
            return True

        def _batch_narrow_phase(
            sub_qs: np.ndarray,
            misc: tuple[bool, bool, bool, bool, bool],
            htbl: tuple[int, ...],
            henv: tuple[int, ...],
        ) -> bool:
            """Vectorized FK + KD-tree narrow phase over `sub_qs` ([n, 6]); retries borderline rows exactly."""
            chk_tcp_tbl, chk_tip_tbl, chk_tip_env, chk_held_tbl, chk_held_env = misc
            n = len(sub_qs)
            T = np.broadcast_to(np.eye(4), (n, 4, 4))
            Z = T.copy()
            frames: dict[str, np.ndarray] = {}
            for link, A, B, q_col in zip(LINKS, self.model.pre, self.model.post, sub_qs.T):
                c_q, s_q = np.cos(q_col), np.sin(q_col)
                Z[:, 0, 0] = Z[:, 1, 1] = c_q
                Z[:, 1, 0] = s_q
                Z[:, 0, 1] = -s_q
                T = T @ A @ Z @ B
                frames[link] = T
            G = T @ self.model.T_tool
            frames["G"] = G
            eps = 1e-7
            retry = np.zeros(n, dtype=bool)

            if chk_tcp_tbl:
                retry |= 1500.0 * ((table_z - 0.006) - G[:, 2, 3]) > tol_mm - eps
            if chk_tip_tbl or chk_tip_env:
                t0 = G[:, :3, 3] + half_g * G[:, :3, 0]
                t1 = G[:, :3, 3] - half_g * G[:, :3, 0]
                if chk_tip_tbl:
                    retry |= (1200.0 * (tip_z_req - t0[:, 2]) > tol_mm - eps) | (
                        1200.0 * (tip_z_req - t1[:, 2]) > tol_mm - eps
                    )
                if chk_tip_env:
                    d0 = env_tree.query(t0, workers=1)[0]
                    d1 = env_tree.query(t1, workers=1)[0]
                    retry |= ((0.014 - d0) * 1000.0 > tol_mm - eps) | ((0.014 - d1) * 1000.0 > tol_mm - eps)
            if chk_held_tbl or chk_held_env:
                if n * len(h_arr) > 50000:
                    retry[:] = True
                else:
                    pts_h = h_arr @ G[:, :3, :3].transpose(0, 2, 1) + G[:, None, :3, 3]
                    if chk_held_tbl:
                        h_min = pts_h[:, :, 2].min(axis=1)
                        retry |= (h_min < table_z + 0.004) & (1200.0 * ((table_z + 0.004) - h_min) > tol_mm - eps)
                    if chk_held_env:
                        if allow_support_z is None:
                            hd = env_tree.query(pts_h.reshape(-1, 3), workers=1)[0].reshape(n, -1).min(axis=1)
                            retry |= (0.012 - hd) * 1000.0 > tol_mm - eps
                        else:
                            mask_hi = pts_h[:, :, 2] > allow_support_z
                            rows_hi, pts_hi = np.nonzero(mask_hi)
                            if len(rows_hi):
                                hd = env_tree.query(pts_h[rows_hi, pts_hi], workers=1)[0]
                                bad = rows_hi[(0.012 - hd) * 1000.0 > tol_mm - eps]
                                if len(bad):
                                    retry[bad] = True
            for hi in htbl:
                h = hulls[hi]
                F = frames[h["body"]]
                zmin = (F[:, 2, :3] @ h["V"].T).min(axis=1) + F[:, 2, 3]
                retry |= 1500.0 * ((table_z - 0.004) - zmin) > tol_mm - eps
            for hi in henv:
                h = hulls[hi]
                F = frames[h["body"]]
                R_b, p_b = F[:, :3, :3], F[:, :3, 3]
                center = p_b + np.einsum("nij,j->ni", R_b, h["c"])
                ball = h["R"] + HULL_CLEAR_M + eps
                idx = np.flatnonzero(env_tree.query(center, workers=1)[0] <= ball)
                if len(idx):
                    if len(idx) * len(h["A"]) > 200000:
                        retry[idx] = True
                        continue
                    counts = env_tree.query_ball_point(center[idx], ball, return_length=True)
                    if int(np.sum(counts)) * len(h["A"]) > 200000:
                        retry[idx] = True
                        continue
                    near = env_tree.query_ball_point(center[idx], ball)
                    ids = np.repeat(idx, counts)
                    if len(ids):
                        pts_e = env_tree.data[np.concatenate(near).astype(int)]
                        local = np.einsum("ni,nij->nj", pts_e - p_b[ids], R_b[ids])
                        sd = (local @ h["A"].T + h["b"]).max(axis=1)
                        bad_ids = ids[1000.0 * (HULL_CLEAR_M - sd) > tol_mm - eps]
                        if len(bad_ids):
                            retry[bad_ids] = True

            for bad_i in np.flatnonzero(retry):
                if not _check_single(sub_qs[int(bad_i)], misc, htbl, henv):
                    return False
            return True

        def _certify(
            sub_qs: np.ndarray,
            misc: tuple[bool, bool, bool, bool, bool],
            htbl: tuple[int, ...],
            henv: tuple[int, ...],
            depth: int = 2,
        ) -> bool:
            chk_tcp_tbl, chk_tip_tbl, chk_tip_env, chk_held_tbl, chk_held_env = misc
            if not (chk_tcp_tbl or chk_tip_tbl or chk_tip_env or chk_held_tbl or chk_held_env or htbl or henv):
                return True

            if len(sub_qs) == 1:
                return _check_single(sub_qs[0], misc, htbl, henv)

            q_ref = 0.5 * (sub_qs.min(axis=0) + sub_qs.max(axis=0))
            dq_half = np.minimum(np.max(np.abs(sub_qs - q_ref), axis=0) + pad_arr, math.pi)
            two_sin = 2.0 * np.sin(0.5 * dq_half)
            F_ref, O_j, Z_j = self.model.frames_and_joints(q_ref, open_w=open_w)
            # Base joint 1 axis is nearly vertical: rotating around Z_j[0] shifts Z by at most ||Z_j[0,:2]|| * chord
            two_sin_z = two_sin.copy()
            two_sin_z[0] *= float(np.linalg.norm(Z_j[0, :2]))
            T_tcp = F_ref["G"]
            R_ref, p_ref = T_tcp[:3, :3], T_tcp[:3, 3]

            def _lever_perp(pts_w: np.ndarray) -> np.ndarray:
                diff = pts_w[:, None, :] - O_j[None, :, :]
                proj = np.sum(diff * Z_j[None, :, :], axis=2, keepdims=True) * Z_j[None, :, :]
                return np.linalg.norm(diff - proj, axis=2)

            # Collect batch KD-tree query points for all active env checks in one vectorized call
            env_q_pts: list[np.ndarray] = []
            tip_q_slice: slice | None = None
            held_q_idx: int | None = None
            henv_q_slice: slice | None = None

            t0_ref = p_ref + half_g * R_ref[:, 0]
            t1_ref = p_ref - half_g * R_ref[:, 0]
            if chk_tip_env:
                s0 = len(env_q_pts)
                env_q_pts.extend((t0_ref, t1_ref))
                tip_q_slice = slice(s0, s0 + 2)

            c_hw_ref = (R_ref @ c_h + p_ref) if (chk_held_tbl or chk_held_env) else None
            if chk_held_env:
                held_q_idx = len(env_q_pts)
                env_q_pts.append(c_hw_ref)

            active_hull_union = sorted(set(htbl) | set(henv))
            hull_c_map: dict[int, np.ndarray] = {}
            for hi in active_hull_union:
                h = hulls[hi]
                Fb = F_ref[h["body"]]
                hull_c_map[hi] = Fb[:3, 3] + Fb[:3, :3] @ h["c"]

            if henv:
                s0 = len(env_q_pts)
                for hi in henv:
                    env_q_pts.append(hull_c_map[hi])
                henv_q_slice = slice(s0, s0 + len(henv))

            env_dists = (
                env_tree.query(np.asarray(env_q_pts, dtype=float), workers=1)[0]
                if env_q_pts
                else None
            )

            if chk_tcp_tbl:
                d_tcp = _lever_perp(p_ref[None, :])[0]
                D_tcp_z = float(np.dot(two_sin_z, d_tcp))
                if 1500.0 * ((table_z - 0.006) - (float(p_ref[2]) - D_tcp_z)) <= tol_mm - 1e-9:
                    chk_tcp_tbl = False

            if chk_tip_tbl or chk_tip_env:
                d_tips = _lever_perp(np.array([t0_ref, t1_ref]))
                if chk_tip_tbl:
                    D_t0_z = float(np.dot(two_sin_z, d_tips[0]))
                    D_t1_z = float(np.dot(two_sin_z, d_tips[1]))
                    if (
                        1200.0 * (tip_z_req - (float(t0_ref[2]) - D_t0_z)) <= tol_mm - 1e-9
                        and 1200.0 * (tip_z_req - (float(t1_ref[2]) - D_t1_z)) <= tol_mm - 1e-9
                    ):
                        chk_tip_tbl = False
                if chk_tip_env:
                    D_t0 = float(np.dot(two_sin, d_tips[0]))
                    D_t1 = float(np.dot(two_sin, d_tips[1]))
                    fd0, fd1 = float(env_dists[tip_q_slice][0]), float(env_dists[tip_q_slice][1])
                    if fd0 > D_t0 + 0.014 - tol_m + 1e-9 and fd1 > D_t1 + 0.014 - tol_m + 1e-9:
                        chk_tip_env = False

            if chk_held_tbl or chk_held_env:
                d_hc = _lever_perp(c_hw_ref[None, :])[0]
                if chk_held_tbl:
                    D_h_z = float(np.dot(two_sin_z, d_hc + R_h))
                    h_min_z_ref = float((h_arr @ R_ref.T + p_ref)[:, 2].min())
                    if 1200.0 * ((table_z + 0.004) - (h_min_z_ref - D_h_z)) <= tol_mm - 1e-9:
                        chk_held_tbl = False
                if chk_held_env:
                    D_h = float(np.dot(two_sin, d_hc + R_h))
                    hd_c = float(env_dists[held_q_idx])
                    if hd_c > R_h + D_h + 0.012 - tol_m + 1e-9:
                        chk_held_env = False

            hull_d_map: dict[int, np.ndarray] = {}
            if active_hull_union:
                d_all = _lever_perp(np.array([hull_c_map[hi] for hi in active_hull_union]))
                for idx_u, hi in enumerate(active_hull_union):
                    hull_d_map[hi] = d_all[idx_u]

            next_htbl: list[int] = []
            for hi in htbl:
                h = hulls[hi]
                dof = h["dof"]
                D_b_z = float(np.dot(two_sin_z[:dof], hull_d_map[hi][:dof] + h["R"]))
                Fb = F_ref[h["body"]]
                zmin_ref = float(np.min(h["V"] @ Fb[2, :3] + Fb[2, 3]))
                if 1500.0 * ((table_z - 0.004) - (zmin_ref - D_b_z)) > tol_mm - 1e-9:
                    next_htbl.append(hi)

            next_henv: list[int] = []
            if henv:
                hdists = env_dists[henv_q_slice]
                for idx_e, hi in enumerate(henv):
                    h = hulls[hi]
                    dof = h["dof"]
                    D_center = float(np.dot(two_sin[:dof], hull_d_map[hi][:dof]))
                    if float(hdists[idx_e]) <= D_center + h["R"] + HULL_CLEAR_M + 1e-9:
                        next_henv.append(hi)

            new_misc = (chk_tcp_tbl, chk_tip_tbl, chk_tip_env, chk_held_tbl, chk_held_env)
            t_htbl, t_henv = tuple(next_htbl), tuple(next_henv)
            if not (any(new_misc) or t_htbl or t_henv):
                return True

            if len(sub_qs) <= 512 and (depth <= 0 or len(sub_qs) <= 48):
                return _batch_narrow_phase(sub_qs, new_misc, t_htbl, t_henv)

            mid = len(sub_qs) // 2
            return _certify(sub_qs[:mid], new_misc, t_htbl, t_henv, depth - 1) and _certify(
                sub_qs[mid:], new_misc, t_htbl, t_henv, depth - 1
            )

        return _certify(arr, init_misc, init_htbl, init_henv)

    def segment_collision_mm(self, q_a, q_b, open_w: float = 0.04, env_tree=None, held_pts_tcp=None, check_fingers: bool = True,
                             step_rad: float = 0.10, early_stop_mm: float = 1e9) -> float:
        dq = float(np.max(np.abs(q_b - q_a)))
        n = max(1, int(math.ceil(dq / step_rad)))
        if self.fast_collision and early_stop_mm < 1e8:
            alphas = np.arange(1, n + 1, dtype=float)[:, None] / float(n)
            qs = q_a[None, :] + alphas * (q_b - q_a)[None, :]
            ok = self.trajectory_collision_free(
                qs,
                open_w=open_w,
                env_tree=env_tree,
                held_pts_tcp=held_pts_tcp,
                check_fingers=check_fingers,
                tol_mm=early_stop_mm,
            )
            return 0.0 if ok else (float(early_stop_mm) + 1.0)
        worst = 0.0
        for k in range(1, n + 1):
            qk = q_a + (k / n) * (q_b - q_a)
            c = self.pc_collision_mm(qk, open_w=open_w, env_tree=env_tree,
                                     held_pts_tcp=held_pts_tcp, check_fingers=check_fingers)
            worst = max(worst, c)
            if worst > early_stop_mm:
                return worst
        return worst

    # ------------------------------------------------------------------------------------------ bidirectional RRT-Connect
    def plan_rrt_connect(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        open_w: float = 0.04,
        env_tree: cKDTree | None = None,
        held_pts_tcp: np.ndarray | None = None,
        col_tol_mm: float = 6.0,
        max_iters: int = 280,
    ) -> tuple[list[np.ndarray], bool]:
        q_start = np.clip(np.asarray(q_start, float), self.q_lo, self.q_hi)
        q_goal = np.clip(np.asarray(q_goal, float), self.q_lo, self.q_hi)

        if self.segment_collision_mm(q_start, q_goal, open_w=open_w, env_tree=env_tree,
                                     held_pts_tcp=held_pts_tcp, early_stop_mm=col_tol_mm) <= col_tol_mm:
            return [q_start, q_goal], True

        for alpha in (0.5, 0.75, 1.0):
            q_mid = (1.0 - alpha) * 0.5 * (q_start + q_goal) + alpha * self.q_photo
            if self.segment_collision_mm(q_start, q_mid, open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, early_stop_mm=col_tol_mm) <= col_tol_mm and \
               self.segment_collision_mm(q_mid, q_goal, open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, early_stop_mm=col_tol_mm) <= col_tol_mm:
                return [q_start, q_mid, q_goal], True

        step = 0.25
        Ta_q = [q_start]; Ta_p = [-1]
        Tb_q = [q_goal];  Tb_p = [-1]
        z_start = float(self.model.fk(q_start)[2, 3])
        z_goal = float(self.model.fk(q_goal)[2, 3])
        z_cap = max(z_start, z_goal, 0.28) + 0.12

        def _low_profile(q_cand: np.ndarray) -> bool:
            # Avoid skyward overhead postures (e.g. small J2 with negative J3 lifting TCP to 0.50-0.65 m)
            if float(q_cand[1]) > -0.35 and float(q_cand[2]) < -0.95:
                return False
            return float(self.model.fk(q_cand)[2, 3]) <= z_cap

        def nearest(tree_q, q):
            arr = np.asarray(tree_q)
            return int(np.argmin(np.sum((arr - q) ** 2, axis=1)))

        def extend(tree_q, tree_p, q_tgt, *, enforce_low_profile: bool = True):
            idx = nearest(tree_q, q_tgt)
            q_near = tree_q[idx]
            diff = q_tgt - q_near
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                return "reached", idx
            q_new = q_tgt if dist <= step else (q_near + (step / dist) * diff)
            q_new = np.clip(q_new, self.q_lo, self.q_hi)
            if enforce_low_profile and not _low_profile(q_new):
                return "trapped", idx
            if self.segment_collision_mm(q_near, q_new, open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, step_rad=0.12,
                                         early_stop_mm=col_tol_mm) <= col_tol_mm:
                tree_q.append(q_new)
                tree_p.append(idx)
                return ("reached" if dist <= step else "advanced"), len(tree_q) - 1
            return "trapped", idx

        def connect(tree_q, tree_p, q_tgt, *, enforce_low_profile: bool = True):
            status, last = "advanced", -1
            for _ in range(16):
                status, last = extend(tree_q, tree_p, q_tgt, enforce_low_profile=enforce_low_profile)
                if status != "advanced":
                    break
            return status, last

        def trace(tree_q, tree_p, idx):
            path = []
            while idx != -1:
                path.append(tree_q[idx])
                idx = tree_p[idx]
            return path[::-1]

        swapped = False
        found = None
        low_profile_iters = int(0.75 * max_iters)
        for it in range(max_iters):
            use_low = it < low_profile_iters
            u = float(self._rng.random())
            if u < 0.15:
                q_rand = Tb_q[0]
            elif u < 0.55:
                base = self.q_photo if (it % 2 == 0) else 0.5 * (q_start + q_goal)
                q_rand = np.clip(base + self._rng.normal(0.0, 0.75, size=len(self.q_lo)), self.q_lo, self.q_hi)
            else:
                q_rand = self._rng.uniform(self.q_lo, self.q_hi)
            st, idx_a = extend(Ta_q, Ta_p, q_rand, enforce_low_profile=use_low)
            if st != "trapped":
                st_b, idx_b = connect(Tb_q, Tb_p, Ta_q[idx_a], enforce_low_profile=use_low)
                if st_b == "reached":
                    pa = trace(Ta_q, Ta_p, idx_a)
                    pb = trace(Tb_q, Tb_p, idx_b)[::-1]
                    found = (pb[::-1] + pa[::-1][1:]) if swapped else (pa + pb[1:])
                    break
            Ta_q, Tb_q = Tb_q, Ta_q
            Ta_p, Tb_p = Tb_p, Ta_p
            swapped = not swapped

        if found is None:
            return [q_start, self.q_photo, q_goal], False

        path = list(found)
        for _ in range(24):
            if len(path) <= 2:
                break
            i = int(self._rng.integers(0, len(path) - 2))
            j = int(self._rng.integers(i + 2, len(path)))
            if self.segment_collision_mm(path[i], path[j], open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, step_rad=0.10,
                                         early_stop_mm=col_tol_mm) <= col_tol_mm:
                path = path[:i + 1] + path[j:]
        return path, True
