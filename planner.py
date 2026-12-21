"""Collision model and path planner on the observed point cloud. Port of the running evaluation's planner:

  pc_collision_mm, _build_env_tree, segment_collision_mm, plan_rrt_connect   conspace/libero/pure_rgbd_ctrl.py
  hull_pen_mm, collision_part                                               semcon/sim_worker.py (SessionV1)

Same checks, same constants, same order. The obstacles are the points the cameras saw and the table plane. Differences, both
because the robot is another one: kinematics from robot_model.py instead of MuJoCo, and 6 joints instead of 7. As in the
running code, the robot's own links are not checked against each other.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from robot_model import RobotModel

HULL_CLEAR_M = 0.006           # an observed point closer than this to a link counts as touching it


class PureRGBDController:
    def __init__(self, model: RobotModel, table_z: float, q_photo, seed: int = 0):
        self.model, self.table_z, self.q_photo = model, float(table_z), np.asarray(q_photo, float)
        self.q_lo, self.q_hi = model.q_lo, model.q_hi
        self._rng = np.random.default_rng(seed)
        self._F: dict[str, np.ndarray] = {}              # link poses of the last configuration looked at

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
        if not env_pts_w or len(env_pts_w) < 5:
            return None
        arr = np.asarray(env_pts_w, dtype=float)
        # Keep above-table points for obstacle queries (tabletop itself is handled analytically by table_z)
        m = arr[:, 2] >= float(self.table_z) + 0.014
        arr = arr[m]
        if len(arr) < 5:
            return None
        return cKDTree(arr)

    def segment_collision_mm(self, q_a, q_b, open_w: float = 0.04, env_tree=None, held_pts_tcp=None, check_fingers: bool = True,
                             step_rad: float = 0.10, early_stop_mm: float = 1e9) -> float:
        dq = float(np.max(np.abs(q_b - q_a)))
        n = max(1, int(math.ceil(dq / step_rad)))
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
        *,
        deadline: float | None = None,
        max_step_rad: float | None = None,
    ) -> tuple[list[np.ndarray], bool]:
        def segment(start, end, **kwargs):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("route search budget elapsed")
            if max_step_rad is not None:
                kwargs["step_rad"] = min(max_step_rad, kwargs.get("step_rad", 0.10))
            return self.segment_collision_mm(start, end, **kwargs)

        q_start = np.clip(np.asarray(q_start, float), self.q_lo, self.q_hi)
        q_goal = np.clip(np.asarray(q_goal, float), self.q_lo, self.q_hi)

        if segment(q_start, q_goal, open_w=open_w, env_tree=env_tree,
                                     held_pts_tcp=held_pts_tcp, early_stop_mm=col_tol_mm) <= col_tol_mm:
            return [q_start, q_goal], True

        for alpha in (0.5, 0.75, 1.0):
            q_mid = (1.0 - alpha) * 0.5 * (q_start + q_goal) + alpha * self.q_photo
            if segment(q_start, q_mid, open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, early_stop_mm=col_tol_mm) <= col_tol_mm and \
               segment(q_mid, q_goal, open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, early_stop_mm=col_tol_mm) <= col_tol_mm:
                return [q_start, q_mid, q_goal], True

        step = 0.25
        Ta_q = [q_start]; Ta_p = [-1]
        Tb_q = [q_goal];  Tb_p = [-1]

        def nearest(tree_q, q):
            arr = np.asarray(tree_q)
            return int(np.argmin(np.sum((arr - q) ** 2, axis=1)))

        def extend(tree_q, tree_p, q_tgt):
            idx = nearest(tree_q, q_tgt)
            q_near = tree_q[idx]
            diff = q_tgt - q_near
            dist = float(np.linalg.norm(diff))
            if dist < 1e-6:
                return "reached", idx
            q_new = q_tgt if dist <= step else (q_near + (step / dist) * diff)
            q_new = np.clip(q_new, self.q_lo, self.q_hi)
            if segment(q_near, q_new, open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, step_rad=0.12,
                                         early_stop_mm=col_tol_mm) <= col_tol_mm:
                tree_q.append(q_new)
                tree_p.append(idx)
                return ("reached" if dist <= step else "advanced"), len(tree_q) - 1
            return "trapped", idx

        def connect(tree_q, tree_p, q_tgt):
            status, last = "advanced", -1
            for _ in range(16):
                status, last = extend(tree_q, tree_p, q_tgt)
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
        for it in range(max_iters):
            u = float(self._rng.random())
            if u < 0.15:
                q_rand = Tb_q[0]
            elif u < 0.55:
                base = self.q_photo if (it % 2 == 0) else 0.5 * (q_start + q_goal)
                q_rand = np.clip(base + self._rng.normal(0.0, 0.75, size=len(self.q_lo)), self.q_lo, self.q_hi)
            else:
                q_rand = self._rng.uniform(self.q_lo, self.q_hi)
            st, idx_a = extend(Ta_q, Ta_p, q_rand)
            if st != "trapped":
                st_b, idx_b = connect(Tb_q, Tb_p, Ta_q[idx_a])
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
            if segment(path[i], path[j], open_w=open_w, env_tree=env_tree,
                                         held_pts_tcp=held_pts_tcp, step_rad=0.10,
                                         early_stop_mm=col_tol_mm) <= col_tol_mm:
                path = path[:i + 1] + path[j:]
        return path, True
