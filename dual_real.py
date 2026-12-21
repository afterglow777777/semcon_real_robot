"""Native synchronous dual-arm closed-loop execution built directly on the proven single-arm stack.

Architecture:
  - Spawns TWO persistent `real_worker.py` subprocesses in parallel (`left` on `can1@1000000` + Front D435i + Left D405;
    `right` on `can0@1000000` + Right D405), reusing 100% of `_B601Hub` (500 Hz MIT + Pinocchio generalized gravity,
    zero software torque-disable faults), Seeed official Pinocchio `MIN_JERK` planning, `UfcaIKC`, calibrated
    `torque_ramp_hold` gripping, and closed-loop wrist D405 re-grasp (`WRIST_REGRASP_RETRIES`).
  - `InterArmCoordinator` wraps both workers' RPC calls during simultaneous phases:
      * Checks continuous 3D link + D405 bracket + finger convex-hull clearance (`dual_motion._path_collision`)
        in <8 ms before dispatching each motion segment.
      * Disjoint left/right motions run 100% concurrently with zero delay (both arms move together!).
      * Shared narrow airspace (e.g. both wrists dipping into the same small drawer opening at the same instant)
        is automatically pipelined so the second arm hovers briefly until the first arm clears, then immediately enters.
  - `run_dual_episode` runs the full multi-phase closed-loop task autonomously from start to finish with
    2-stage Gemini (`SplitPlanner`), parallel workspace SAM 2.1, dual-arm 3D self-masking, and physical+visual `Inspector`.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
import base64
import json
import math
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import urllib.request

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import config as C
from dual_motion import _path_collision, transform_table
from dual_shadow import arm_view
from real_worker import MODEL, Q_LO, Q_HI, along
import run_real as RR
from ufca_ik import UfcaIK, UfcaIKC

ARMS = ("left", "right")
MOTION_CMDS = (
    "exec_path",
    "dynamic_grasp_approach",
    "move_linear",
    "lift_off",
    "set_down",
    "leave",
    "follow",
    "carry_photo",
    "retract_photo",
    "retract_ready",
    "wrist_look",
)


class _ThreadSafeModelProxy:
    """Serialize CUDA inference across concurrent left/right Executor threads without blocking worker RPCs."""

    def __init__(self, inner, lock: threading.RLock):
        self._inner = inner
        self._lock = lock

    def __getattr__(self, name: str):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def _wrapped(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return _wrapped

    def __call__(self, *args, **kwargs):
        with self._lock:
            return self._inner(*args, **kwargs)


def _arm_self_mask(
    depth: np.ndarray,
    Km: np.ndarray,
    T_base_front: np.ndarray,
    q_kin: np.ndarray,
    gap_m: float,
    margin_m: float = 0.018,
) -> np.ndarray:
    """Project one arm's 3D link/bracket/finger convex hulls onto the front D435i depth map."""
    valid = (depth > 0.05) & np.isfinite(depth)
    mask = np.zeros(valid.shape, bool)
    vy, ux = np.nonzero(valid)
    if not len(vy):
        return mask
    T = np.asarray(T_base_front, float)
    q_clamped = np.clip(np.asarray(q_kin, float), Q_LO, Q_HI)
    F_frames = MODEL.frames(q_clamped, open_w=float(np.clip(gap_m, 0.0, 0.085)))

    hull_specs = []
    lo_all = np.array([1e9, 1e9, 1e9], dtype=float)
    hi_all = np.array([-1e9, -1e9, -1e9], dtype=float)
    for h in MODEL.self_hulls:
        Rb, pb = F_frames[h["body"]][:3, :3], F_frames[h["body"]][:3, 3]
        cw = Rb @ h["c"] + pb
        has_cable = h["body"] not in ("F1", "F2")
        rad_max = h["R"] + (max(margin_m, 0.11) if has_cable else margin_m)
        lo_all = np.minimum(lo_all, cw - rad_max)
        hi_all = np.maximum(hi_all, cw + rad_max)
        hull_specs.append((h, Rb, pb, cw, has_cable))

    z = depth[vy, ux].astype(np.float64, copy=False)
    xc = (ux.astype(np.float64) - float(Km[0, 2])) * (z / float(Km[0, 0]))
    yc = (vy.astype(np.float64) - float(Km[1, 2])) * (z / float(Km[1, 1]))
    R_wc, t_wc = T[:3, :3], T[:3, 3]
    px = xc * R_wc[0, 0] + yc * R_wc[0, 1] + z * R_wc[0, 2] + t_wc[0]
    in_x = (px >= lo_all[0]) & (px <= hi_all[0])
    if not np.any(in_x):
        return mask
    sub0 = np.flatnonzero(in_x)
    xc0, yc0, z0 = xc[sub0], yc[sub0], z[sub0]
    py0 = xc0 * R_wc[1, 0] + yc0 * R_wc[1, 1] + z0 * R_wc[1, 2] + t_wc[1]
    pz0 = xc0 * R_wc[2, 0] + yc0 * R_wc[2, 1] + z0 * R_wc[2, 2] + t_wc[2]
    in_yz = (py0 >= lo_all[1]) & (py0 <= hi_all[1]) & (pz0 >= lo_all[2]) & (pz0 <= hi_all[2])
    if not np.any(in_yz):
        return mask
    sub = sub0[in_yz]
    P = np.column_stack([px[sub], py0[in_yz], pz0[in_yz]])
    vy_s, ux_s = vy[sub], ux[sub]
    hit = np.zeros(len(P), dtype=bool)

    for h, Rb, pb, cw, has_cable in hull_specs:
        rad = h["R"] + margin_m
        b_near = (
            (np.abs(P[:, 0] - cw[0]) <= rad)
            & (np.abs(P[:, 1] - cw[1]) <= rad)
            & (np.abs(P[:, 2] - cw[2]) <= rad)
        )
        near0 = np.flatnonzero(b_near)
        if len(near0):
            d = P[near0] - cw
            near = near0[np.einsum("ij,ij->i", d, d) <= rad * rad]
            if len(near):
                inside = np.max((P[near] - pb) @ (Rb @ h["A"].T) + h["b"], axis=1) <= margin_m
                hit[near[inside]] = True
        if has_cable:
            rc = h["R"] + 0.11
            b_cab = (
                (P[:, 2] > 0.065)
                & (np.abs(P[:, 0] - cw[0]) <= rc)
                & (np.abs(P[:, 1] - cw[1]) <= rc)
                & (np.abs(P[:, 2] - cw[2]) <= rc)
            )
            cab0 = np.flatnonzero(b_cab)
            if len(cab0):
                dc = P[cab0] - cw
                hi_air = cab0[np.einsum("ij,ij->i", dc, dc) <= rc * rc]
                if len(hi_air):
                    in_cable = np.max((P[hi_air] - pb) @ (Rb @ h["A"].T) + h["b"], axis=1) <= 0.11
                    hit[hi_air[in_cable]] = True

    mask[vy_s[hit], ux_s[hit]] = True
    return mask


def _build_fast_ik() -> UfcaIKC:
    return MODEL.build_ufca_solver(UfcaIKC)


def _clean_se3(T_in: np.ndarray) -> np.ndarray:
    return RobotModel.clean_se3(T_in)


def _solve_nearest_ik(solver: UfcaIKC, T_goal: np.ndarray, q_ref: np.ndarray) -> np.ndarray | None:
    q_mid = 0.5 * (Q_LO + Q_HI)
    T_c = _clean_se3(T_goal)
    info: dict = {}
    sols = solver.ik(T_c, info)
    if sols is None or len(sols) == 0:
        return None
    Q_k = np.asarray(sols, dtype=np.float64)
    Q_w = q_mid[None, :] + ((Q_k - q_mid[None, :] + math.pi) % (2.0 * math.pi) - math.pi)
    in_lim = ((Q_w >= Q_LO[None, :] - 0.02) & (Q_w <= Q_HI[None, :] + 0.02)).all(axis=1)
    if not in_lim.any():
        return None
    Q_ok = np.clip(Q_w[in_lim], Q_LO[None, :], Q_HI[None, :])
    fk_good = [i for i, x in enumerate(Q_ok) if float(np.max(np.abs(MODEL.fk(x) - T_c))) <= 1.0e-5]
    if not fk_good:
        return None
    Q_ok = Q_ok[fk_good]
    dists = np.linalg.norm(Q_ok - np.asarray(q_ref, dtype=np.float64)[None, :], axis=1)
    return Q_ok[int(np.argmin(dists))]


class InterArmCoordinator:
    """Real-time 3D convex-hull trajectory reservation & pipelining for simultaneous left+right motion."""

    def __init__(self, dual_client: "DualResidentClient"):
        self.dual = dual_client
        self._lock = threading.Lock()
        self._ik_lock = threading.Lock()
        self._ufca = _build_fast_ik()
        self._q: dict[str, np.ndarray] = {
            s: np.asarray(C._CELL_PROFILES[s]["q_photo"], dtype=float).copy() for s in ARMS
        }
        self._gap: dict[str, float] = {
            s: float(C._CELL_PROFILES[s]["gripper"]["max_gap_m"]) for s in ARMS
        }
        # Active reservation per arm: dict(t0, dt, q_traj (N,6), gap) or None
        self._active: dict[str, dict | None] = {s: None for s in ARMS}
        self._executor_busy: dict[str, bool] = {s: False for s in ARMS}
        self.simultaneous_count = 0
        self.pipelined_waits = 0

    def sync_from_workers(self) -> None:
        for s in ARMS:
            try:
                st = self.dual.arms[s].call(dict(cmd="state_public"))
                if st.get("ok"):
                    with self._lock:
                        self._q[s] = np.clip(np.asarray(st["q"], float), Q_LO, Q_HI)
                        if st.get("gap_m") is not None:
                            self._gap[s] = float(st["gap_m"])
                        self._active[s] = None
                        self._executor_busy[s] = False
            except Exception:  # noqa: BLE001
                pass

    def _ik_near(self, T_goal: np.ndarray, q_seed: np.ndarray) -> np.ndarray | None:
        with self._ik_lock:
            return _solve_nearest_ik(self._ufca, T_goal, q_seed)

    def _interp_waypoints(self, waypoints: list[np.ndarray], dur_s: float, dt_chk: float = 0.05) -> tuple[np.ndarray, float]:
        wps = [np.clip(np.asarray(w, float), Q_LO, Q_HI) for w in waypoints]
        if len(wps) == 1:
            wps = [wps[0], wps[0].copy()]
        seg_d = [float(np.max(np.abs(b - a))) for a, b in zip(wps[:-1], wps[1:])]
        total_d = sum(seg_d)
        vmax = max(0.20, float(getattr(C, "JOINT_SPEED_MAX", 0.5)))
        dur = max(0.20, float(dur_s), 1.875 * total_d / vmax)
        n_steps = max(2, int(math.ceil(dur / dt_chk)) + 1)
        if total_d < 1e-6:
            return np.repeat(wps[0][None, :], n_steps, axis=0), dur / (n_steps - 1)
        cum = np.r_[0.0, np.cumsum(seg_d)] / total_d
        raw = np.vstack(wps)
        u = np.linspace(0.0, 1.0, n_steps)
        # Minimum-jerk time scaling across cumulative joint distance
        s_mj = u ** 3 * (10.0 + u * (-15.0 + 6.0 * u))
        out = np.column_stack([np.interp(s_mj, cum, raw[:, j]) for j in range(6)])
        return out, dur / (n_steps - 1)

    def _predict_motion(self, side: str, req: dict, q_cur: np.ndarray, gap_cur: float) -> tuple[np.ndarray, float, float]:
        cmd = req["cmd"]
        q_photo = np.asarray(C._CELL_PROFILES[side]["q_photo"], float)
        if cmd == "exec_path":
            wps = [q_cur, *[np.asarray(q, float) for q in req.get("path") or []]]
            q_arr, dt = self._interp_waypoints(wps, float(req.get("seconds", 1.2)))
            return q_arr, dt, gap_cur
        if cmd == "dynamic_grasp_approach":
            wps = [q_cur, *[np.asarray(q, float) for q in req.get("path") or []]]
            if req.get("T_con") is not None:
                q_con = self._ik_near(np.asarray(req["T_con"], float), wps[-1])
                if q_con is not None:
                    wps.append(q_con)
            dur = float(req.get("approach_seconds", 1.2)) + float(req.get("entry_seconds", 0.6))
            q_arr, dt = self._interp_waypoints(wps, dur)
            return q_arr, dt, gap_cur
        if cmd == "move_linear":
            T0 = MODEL.fk(q_cur)
            T1 = np.asarray(req["T"], float)
            wps = [q_cur]
            q_prev = q_cur
            for alpha in (0.35, 0.70, 1.0):
                Ta = T0.copy()
                Ta[:3, 3] = (1.0 - alpha) * T0[:3, 3] + alpha * T1[:3, 3]
                if alpha == 1.0:
                    Ta[:3, :3] = T1[:3, :3]
                qa = self._ik_near(Ta, q_prev)
                if qa is not None:
                    wps.append(qa)
                    q_prev = qa
            q_arr, dt = self._interp_waypoints(wps, float(req.get("seconds", 1.0)))
            return q_arr, dt, gap_cur
        if cmd == "lift_off":
            T1 = MODEL.fk(q_cur)
            T1[2, 3] += float(req.get("up_m", 0.08))
            q1 = self._ik_near(T1, q_cur)
            wps = [q_cur, q1] if q1 is not None else [q_cur]
            q_arr, dt = self._interp_waypoints(wps, 1.0)
            return q_arr, dt, gap_cur
        if cmd == "leave":
            T1 = MODEL.fk(q_cur)
            back_m = float(req.get("back_m", 0.07))
            T1[:3, 3] -= back_m * T1[:3, 2]
            q1 = self._ik_near(T1, q_cur)
            wps = [q_cur, q1] if q1 is not None else [q_cur]
            q_arr, dt = self._interp_waypoints(wps, 0.8)
            return q_arr, dt, max(gap_cur, 0.075)
        if cmd == "set_down":
            place = req.get("place") or {}
            wps = [q_cur]
            q_prev = q_cur
            if place.get("q_before") is not None:
                qb = np.clip(np.asarray(place["q_before"], float), Q_LO, Q_HI)
                wps.append(qb)
                q_prev = qb
            if place.get("T") is not None:
                qk = self._ik_near(np.asarray(place["T"], float), q_prev)
                if qk is not None:
                    wps.append(qk)
            elif place.get("point") is not None:
                T_cur = MODEL.fk(q_cur)
                pt = np.asarray(place["point"], float)
                ent = np.asarray(place.get("enter", [0.0, 0.0, -1.0]), float)
                ent = ent / max(1e-9, float(np.linalg.norm(ent)))
                for off in (0.10, 0.02):
                    Tp = T_cur.copy()
                    Tp[:3, 3] = pt - off * ent
                    qk = self._ik_near(Tp, q_prev)
                    if qk is not None:
                        wps.append(qk)
                        q_prev = qk
            q_arr, dt = self._interp_waypoints(wps, 1.8)
            return q_arr, dt, gap_cur
        if cmd == "follow":
            tr = req.get("traj") or {}
            T0 = MODEL.fk(q_cur)
            dist = float(tr.get("amount") or tr.get("distance_m") or tr.get("angle_rad") or 0.15)
            wps = [q_cur]
            q_prev = q_cur
            for alpha in (0.25, 0.5, 0.75, 1.0):
                try:
                    Ta = along(T0, tr, alpha * dist)
                    qa = self._ik_near(Ta, q_prev)
                    if qa is not None:
                        wps.append(qa)
                        q_prev = qa
                except Exception:  # noqa: BLE001
                    break
            q_arr, dt = self._interp_waypoints(wps, max(1.5, abs(dist) / 0.06))
            return q_arr, dt, gap_cur
        if cmd in ("carry_photo", "retract_photo", "retract_ready"):
            T0 = MODEL.fk(q_cur)
            wps = [q_cur]
            if float(T0[2, 3]) < float(C._CELL_PROFILES[side]["table_z"]) + 0.095:
                T_up = T0.copy()
                T_up[2, 3] = float(C._CELL_PROFILES[side]["table_z"]) + 0.12
                qup = self._ik_near(T_up, q_cur)
                if qup is not None:
                    wps.append(qup)
            wps.append(q_photo)
            gap_end = float(C._CELL_PROFILES[side]["gripper"]["max_gap_m"]) if cmd == "retract_photo" else gap_cur
            q_arr, dt = self._interp_waypoints(wps, 1.6)
            return q_arr, dt, max(gap_cur, gap_end)
        if cmd == "wrist_look":
            wps = [q_cur]
            T_wt = np.linalg.inv(np.asarray(C.T_TCP_WRIST, float))
            for v in (req.get("views") or [])[:3]:
                try:
                    eye, look = np.asarray(v["eye"], float), np.asarray(v["look"], float)
                    z = (look - eye) / max(1e-9, float(np.linalg.norm(look - eye)))
                    up = np.array([1.0, 0.0, 0.0]) if abs(z[2]) > 0.96 else np.array([0.0, 0.0, 1.0])
                    x = np.cross(z, up)
                    x /= max(1e-9, float(np.linalg.norm(x)))
                    T_cam = np.eye(4)
                    T_cam[:3, :3] = np.column_stack([x, np.cross(z, x), z])
                    T_cam[:3, 3] = eye
                    qv = self._ik_near(T_cam @ T_wt, q_photo)
                    if qv is not None:
                        wps.append(qv)
                        break
                except Exception:  # noqa: BLE001
                    continue
            q_arr, dt = self._interp_waypoints(wps, 1.4)
            return q_arr, dt, gap_cur
        q_arr, dt = self._interp_waypoints([q_cur, q_cur], 0.25)
        return q_arr, dt, gap_cur

    def _peer_trajectory_at(self, peer: str, t_now: float, n_steps: int, dt: float) -> tuple[np.ndarray, float]:
        act = self._active[peer]
        q_hold = self._q[peer].copy()
        gap = self._gap[peer]
        if act is None:
            return np.repeat(q_hold[None, :], n_steps, axis=0), gap
        t0, dt_p, arr_p, gap_p = act["t0"], act["dt"], act["q_traj"], act["gap"]
        times = (t_now + np.arange(n_steps, dtype=float) * dt) - t0
        idx_f = np.clip(times / max(dt_p, 1e-4), 0.0, float(len(arr_p) - 1))
        k0 = np.minimum(idx_f.astype(int), len(arr_p) - 1)
        k1 = np.minimum(k0 + 1, len(arr_p) - 1)
        w = (idx_f - k0)[:, None]
        interp = (1.0 - w) * arr_p[k0] + w * arr_p[k1]
        return interp, gap_p

    def _check_clear_locked(self, side: str, q_my: np.ndarray, dt_my: float, gap_my: float, t_now: float) -> dict | None:
        peer = "right" if side == "left" else "left"
        q_peer, gap_peer = self._peer_trajectory_at(peer, t_now, len(q_my), dt_my)
        # Enclose full open jaw width in the 3D finger hulls + 14 mm physical margin (without double-counting finger travel).
        my_7 = np.column_stack([q_my, np.full(len(q_my), max(gap_my, 0.082))])
        peer_7 = np.column_stack([q_peer, np.full(len(q_peer), max(gap_peer, 0.082))])
        left_7, right_7 = (my_7, peer_7) if side == "left" else (peer_7, my_7)
        rep = dict(checked_intervals=0)
        return _path_collision(left_7, right_7, rep, live=False, margin_m=0.014)

    def peer_obstacle_points_in(self, dst_side: str) -> np.ndarray:
        """Sample sparse 3D hull points of the peer arm in dst_side's base frame so `reach` avoids a stationary peer."""
        peer = "right" if dst_side == "left" else "left"
        with self._lock:
            q_p = self._q[peer].copy()
            gap_p = self._gap[peer]
        F_p = MODEL.frames(np.clip(q_p, Q_LO, Q_HI), open_w=gap_p)
        pts_p = []
        for h in MODEL.self_hulls:
            M = F_p[h["body"]]
            pts_p.append(h["V"] @ M[:3, :3].T + M[:3, 3])
        cloud_peer = np.vstack(pts_p)
        return transform_table(cloud_peer, peer, dst_side)

    def call_arm(self, side: str, req: dict, *, dual_active: bool = False, on_event=None) -> dict:
        cmd = req.get("cmd", "")
        worker = self.dual.arms[side]

        # Disable single-arm front-camera dynamic ICP tracking ONLY when both arms sweep the camera simultaneously,
        # preventing the moving peer arm from pulling the object ICP window.
        if dual_active and cmd == "dynamic_grasp_approach" and req.get("track_payload") is not None:
            req = dict(req, track_payload=None)

        # Inject stationary peer-arm hull points into planning & placement checks so trajectories avoid the parked peer arm.
        if cmd in ("reach", "set_down", "plan_path", "retract_photo", "wrist_look") and req.get("env_pts_w") is not None:
            try:
                peer_pts = self.peer_obstacle_points_in(side)
                req = dict(req, env_pts_w=list(req["env_pts_w"]) + peer_pts[::2].tolist())
            except Exception:  # noqa: BLE001
                pass

        if cmd == "set_grasp_overlay":
            # Left worker hosts the single front D435i MJPEG stream: transform right-arm poses into left-base frame!
            ov_req = dict(req)
            if side == "right" and not ov_req.get("clear") and ov_req.get("T_con") is not None:
                try:
                    T_fl = np.asarray(C._CELL_PROFILES["left"]["t_base_front"], dtype=np.float64)
                    T_fr = np.asarray(C._CELL_PROFILES["right"]["t_base_front"], dtype=np.float64)
                    T_lr = T_fl @ np.linalg.inv(T_fr)
                    ov_req["T_con"] = (T_lr @ np.asarray(ov_req["T_con"], dtype=np.float64)).tolist()
                    if ov_req.get("T_pre") is not None:
                        ov_req["T_pre"] = (T_lr @ np.asarray(ov_req["T_pre"], dtype=np.float64)).tolist()
                    lbl = str(ov_req.get("label", ""))
                    ov_req["label"] = f"R:{lbl}" if lbl else "R"
                except Exception:  # noqa: BLE001
                    pass
            elif side == "left" and not ov_req.get("clear"):
                lbl = str(ov_req.get("label", ""))
                ov_req["label"] = f"L:{lbl}" if lbl else "L"
            return self.dual.arms["left"].call(ov_req)

        if cmd not in MOTION_CMDS or worker.preview_mode:
            # Share the front D435i across processes so right-arm wrist re-grasp gets exact metric XY alignment too.
            if cmd == "capture" and req.get("camera", "front") == "front":
                base_out = self.dual.current_out_dir or Path(getattr(worker, "out_dir", ".") or ".")
                target_dir = base_out / side
                target_dir.mkdir(parents=True, exist_ok=True)
                return self.dual.capture_dual(str(req.get("tag", "fref")), target_dir, arm_side=side)
            resp = worker.call(req)
            if cmd == "open_gripper" and isinstance(resp.get("tactile"), dict):
                w_mm = resp["tactile"].get("width_mm")
                if isinstance(w_mm, (int, float)):
                    with self._lock:
                        self._gap[side] = float(w_mm) / 1000.0
            elif cmd == "state_public" and resp.get("ok"):
                with self._lock:
                    self._q[side] = np.clip(np.asarray(resp["q"], float), Q_LO, Q_HI)
                    if resp.get("gap_m") is not None:
                        self._gap[side] = float(resp["gap_m"])
            return resp

        peer = "right" if side == "left" else "left"
        waited = False
        wait_deadline = time.monotonic() + 35.0
        while True:
            if self.dual.interrupted:
                raise KeyboardInterrupt("Ctrl+C")
            with self._lock:
                q_cur = self._q[side].copy()
                gap_cur = self._gap[side]
            q_my, dt_my, gap_my = self._predict_motion(side, req, q_cur, gap_cur)
            with self._lock:
                t_now = time.monotonic()
                hit = self._check_clear_locked(side, q_my, dt_my, gap_my, t_now)
                peer_moving = self._active[peer] is not None
                peer_can_clear = peer_moving or self._executor_busy[peer]
                if hit is None:
                    if peer_moving:
                        self.simultaneous_count += 1
                    self._active[side] = dict(t0=t_now, dt=dt_my, q_traj=q_my, gap=gap_my)
                    break
                if not peer_can_clear or t_now >= wait_deadline:
                    detail = (
                        f"双臂防碰保护拦截 ({hit.get('left_part')} ↔ {hit.get('right_part')})，对侧臂当前占据目标空间"
                    )
                    if on_event:
                        on_event(side, "collision_blocked", detail)
                    return dict(ok=False, event="inter_arm_clearance", detail=detail, why=detail)
            if not waited:
                waited = True
                self.pipelined_waits += 1
                if on_event:
                    on_event(
                        side,
                        "pipelined_wait",
                        f"{'左臂' if side == 'left' else '右臂'} 在安全位短暂礼让对侧臂离开共享区 ({hit.get('left_part')} ↔ {hit.get('right_part')})...",
                    )
            time.sleep(0.10)

        try:
            resp = worker.call(req)
        finally:
            try:
                st = worker.call(dict(cmd="state_public"))
                with self._lock:
                    if st.get("ok"):
                        self._q[side] = np.clip(np.asarray(st["q"], float), Q_LO, Q_HI)
                        if st.get("gap_m") is not None:
                            self._gap[side] = float(st["gap_m"])
                    else:
                        self._q[side] = q_my[-1].copy()
                    self._active[side] = None
            except BaseException:
                with self._lock:
                    self._q[side] = q_my[-1].copy()
                    self._active[side] = None

        return resp


class DualArmProxy:
    """Presents the standard single-arm `SimClient.call(req)` interface to one arm's `Executor`."""

    def __init__(self, side: str, coord: InterArmCoordinator, *, dual_active: bool, on_rpc=None):
        self.side = side
        self.coord = coord
        self.dual_active = dual_active
        self.on_rpc = on_rpc

    def call(self, req: dict, **kwargs) -> dict:
        cmd = req.get("cmd", "")
        if self.on_rpc:
            self.on_rpc(self.side, "before", cmd, req)
        resp = self.coord.call_arm(
            self.side,
            req,
            dual_active=self.dual_active,
            on_event=lambda s, ev, msg: self.on_rpc(s, ev, cmd, dict(detail=msg)) if self.on_rpc else None,
        )
        if self.on_rpc:
            self.on_rpc(self.side, "after", cmd, resp)
        return resp


class DualResidentClient:
    """Paired resident hardware client managing BOTH `left` and `right` `real_worker.py` processes."""

    def __init__(self, *, boot_dry_run: bool = False, left_stream_port: int = 8766, right_stream_port: int = 8767):
        self.preview_mode = bool(boot_dry_run)
        self.left_stream_port = int(left_stream_port)
        self.right_stream_port = int(right_stream_port)
        self.arms: dict[str, RR.PersistentRealSimClient] = {}
        self.interrupted = False
        self.live_pending = False
        self.review_required = False
        self.interrupt_file: Path | None = None
        self.current_out_dir: Path | None = None

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-boot") as pool:
            f_left = pool.submit(
                RR.PersistentRealSimClient,
                boot_dry_run=boot_dry_run,
                arm_side="left",
                skip_front_cam=False,
                stream_port=self.left_stream_port,
            )
            f_right = pool.submit(
                RR.PersistentRealSimClient,
                boot_dry_run=boot_dry_run,
                arm_side="right",
                skip_front_cam=True,
                stream_port=self.right_stream_port,
            )
            done_arms = {}
            try:
                done_arms["left"] = f_left.result()
                done_arms["right"] = f_right.result()
            except BaseException:
                for fut in (f_left, f_right):
                    if not fut.cancel():
                        try:
                            fut.result().return_origin_and_close()
                        except BaseException:
                            pass
                raise
            self.arms = done_arms

        self.coord = InterArmCoordinator(self)
        self.coord.sync_from_workers()

    @property
    def calls(self) -> dict:
        return {s: dict(w.calls) for s, w in self.arms.items()}

    def workers_alive(self) -> bool:
        return len(self.arms) == 2 and all(w.proc.poll() is None for w in self.arms.values())

    def trigger_interrupt(self) -> None:
        self.interrupted = True
        if self.interrupt_file is not None:
            try:
                self.interrupt_file.write_text("1", encoding="utf-8")
            except OSError:
                pass
        for w in self.arms.values():
            w.trigger_interrupt()

    def _reset_stop(self) -> None:
        if self.interrupt_file is not None:
            self.interrupt_file.unlink(missing_ok=True)
        self.interrupted = False
        for w in self.arms.values():
            w._reset_stop()

    def prepare_task(self) -> None:
        if self.review_required or self.live_pending:
            raise RuntimeError("上次双臂实机任务未验收，请先检查现场并确认双臂空爪。")
        self._reset_stop()

    def confirm_empty(self) -> None:
        if not self.review_required or self.live_pending:
            raise RuntimeError("当前没有待确认的空爪状态。")
        self._reset_stop()
        self.review_required = False
        for w in self.arms.values():
            w.review_required = False
            w.live_pending = False

    def recover_to_zero(self) -> dict:
        """Sequentially lift and return both arms to folded zero Q_PHOTO (farthest arm first to avoid any collision)."""
        if self.preview_mode:
            self.live_pending = False
            self.review_required = False
            return dict(ok=True, ready=True, preview=True)
        self._reset_stop()
        try:
            self.coord.sync_from_workers()
        except Exception:  # noqa: BLE001
            pass
        # Retract whichever arm is farthest from Q_PHOTO first, strictly one arm at a time
        order = sorted(
            ARMS,
            key=lambda s: float(
                np.max(np.abs(self.coord._q[s] - np.asarray(C._CELL_PROFILES[s]["q_photo"], float)))
            ),
            reverse=True,
        )
        out = {}
        all_ok = True
        for s in order:
            r = self.arms[s].recover_to_zero()
            out[s] = r
            if not (r.get("ok") and r.get("ready")):
                all_ok = False
        try:
            self.coord.sync_from_workers()
        except Exception:  # noqa: BLE001
            pass
        self.live_pending = False
        self.review_required = not all_ok
        return dict(ok=all_ok, ready=all_ok, arms=out)

    def abort_episode(self) -> None:
        if bool(getattr(C, "AUTO_ZERO_ON_ERROR", True)) and not self.preview_mode:
            self.recover_to_zero()
            return
        any_holding = False
        if self.live_pending and not self.interrupted:
            for w in self.arms.values():
                try:
                    tac = (w.call(dict(cmd="state_public")).get("tactile") or {})
                    if tac.get("contact_any") or tac.get("contact_both"):
                        any_holding = True
                except BaseException:
                    any_holding = True
        else:
            any_holding = bool(self.live_pending)
        self.live_pending = False
        if any_holding:
            self.review_required = True
            self.trigger_interrupt()
            for w in self.arms.values():
                w.abort_episode()
        else:
            for w in self.arms.values():
                w.live_pending = False
                w.review_required = False

    def prepare_manual_open(self) -> None:
        if self.live_pending or self.preview_mode:
            raise RuntimeError("执行中或预演模式下无法手动张爪。")
        self._reset_stop()

    def manual_open(self, width_m: float = 0.081) -> None:
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = {
                    s: pool.submit(
                        self.arms[s].call,
                        dict(cmd="open_gripper", width_m=min(width_m, C._CELL_PROFILES[s]["gripper"]["max_gap_m"]), seconds=0.5),
                    )
                    for s in ARMS
                }
                for s, f in futs.items():
                    r = f.result()
                    if not r.get("ok"):
                        raise RuntimeError(f"{s} 张爪未完成: {r.get('error')}")
            self.coord.sync_from_workers()
        finally:
            if self.review_required:
                self.trigger_interrupt()

    def retract_ready(self, *, open_hand: bool = False) -> dict:
        self.coord.sync_from_workers()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                s: pool.submit(self.coord.call_arm, s, dict(cmd="retract_ready", open_hand=bool(open_hand)))
                for s in ARMS
            }
            out = {s: f.result() for s, f in futs.items()}
        for s, r in out.items():
            if not r.get("ok") or not r.get("ready"):
                raise RuntimeError(f"{'左臂' if s == 'left' else '右臂'} 未能回到拍照位: {r.get('error') or r.get('detail')}")
        self.coord.sync_from_workers()
        return dict(ok=True, ready=True, arms=out)

    def begin_episode(self, task: str, out_dir: Path, *, dry_run: bool, record_video: bool) -> dict:
        if self.interrupted:
            raise KeyboardInterrupt("Ctrl+C")
        if self.review_required or self.live_pending:
            raise RuntimeError("双臂夹爪状态待确认，禁止自动初始化。")
        self.current_out_dir = out_dir
        self.interrupt_file = out_dir / ".ctrl_c_interrupt"
        if self.interrupt_file.exists():
            self.trigger_interrupt()
            raise KeyboardInterrupt("Ctrl+C")
        self.preview_mode = bool(dry_run)
        self.live_pending = not dry_run

        for s in ARMS:
            w = self.arms[s]
            w.calls.clear()
            w.priv_log.clear()
            w.finalized = False
            w.interrupt_file = self.interrupt_file
            w.preview_mode = bool(dry_run)
            w.live_pending = not dry_run
            (out_dir / s).mkdir(parents=True, exist_ok=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                s: pool.submit(
                    self.arms[s].call,
                    dict(
                        cmd="init",
                        out_dir=str(out_dir / s),
                        language=task,
                        record_video=record_video and (s == "left"),
                        dry_run=dry_run,
                        interrupt_file=str(self.interrupt_file),
                    ),
                )
                for s in ARMS
            }
            resps = {s: f.result() for s, f in futs.items()}
        for s, r in resps.items():
            if not r.get("ok"):
                raise RuntimeError(f"{s} episode init failed: {r.get('error')}\n{r.get('trace', '')}")
        self.coord.sync_from_workers()
        info = dict(resps["left"], dry_run=bool(dry_run), dual=True)
        return info

    def capture_dual(self, tag: str, out_dir: Path, *, arm_side: str = "left") -> dict:
        """Capture front D435i RGB-D from left worker, mask BOTH arms' 3D hulls, and express T_w_cam in arm_side's base frame."""
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cap = pool.submit(self.arms["left"].call, dict(cmd="capture", tag=tag))
            f_right = pool.submit(self.arms["right"].call, dict(cmd="state_public"))
            cap = f_cap.result()
            st_r = f_right.result()
        if not cap.get("ok"):
            raise RuntimeError(f"front camera capture failed: {cap.get('error')}")

        src_npz = Path(cap["npz"])
        dst_npz = out_dir / f"obs_{tag}.npz"
        with np.load(src_npz, allow_pickle=False) as z:
            rgb = z["rgb"]
            depth = z["depth"]
            K = z["K"]
            T_w_cam = (
                z["T_w_cam"]
                if arm_side == "left"
                else np.asarray(C._CELL_PROFILES[arm_side]["t_base_front"], dtype=z["T_w_cam"].dtype)
            )
            mask_left = z["self_mask"].astype(bool)

        q_r = np.asarray(st_r.get("q") or C._CELL_PROFILES["right"]["q_photo"], float)
        gap_r = float(st_r.get("gap_m") if st_r.get("gap_m") is not None else 0.082)
        T_right_front = np.asarray(C._CELL_PROFILES["right"]["t_base_front"], float)
        mask_right = _arm_self_mask(depth, K, T_right_front, q_r, gap_r)
        merged_mask = mask_left | mask_right

        np.savez_compressed(dst_npz, rgb=rgb, depth=depth, K=K, T_w_cam=T_w_cam, self_mask=merged_mask)
        return dict(
            cap,
            npz=str(dst_npz),
            self_mask_b64=base64.b64encode(np.packbits(merged_mask.ravel())).decode(),
            self_mask_px=int(merged_mask.sum()),
        )

    def finish_episode(self, *, accepted: bool, retract: bool = True, held_map: dict | None = None) -> None:
        auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
        if self.interrupted:
            if auto_zero and not self.preview_mode:
                self.recover_to_zero()
                return
            raise KeyboardInterrupt("Ctrl+C")
        if not self.preview_mode:
            if not accepted:
                self.abort_episode()
                return
            if held_map and any(v is not None for v in held_map.values()):
                self.abort_episode()
                if auto_zero:
                    return
                raise RuntimeError("仍有机械臂处于持物状态，已暂停自动回撤。")
        if retract and not self.preview_mode:
            self.retract_ready(open_hand=False)
        self.live_pending = False
        for w in self.arms.values():
            w.live_pending = False

    def save_video(self, out_dir: Path, filename: str = "video.mp4") -> dict:
        r = self.arms["left"].call(dict(cmd="save_video", filename=str(out_dir / filename)))
        return r

    def return_origin_and_close(self) -> dict:
        auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
        do_return = (not self.preview_mode) if auto_zero else not (
            self.interrupted or self.review_required or self.live_pending or self.preview_mode
        )
        if do_return:
            try:
                if auto_zero:
                    self.recover_to_zero()
                else:
                    self.retract_ready(open_hand=False)
            except Exception:  # noqa: BLE001
                pass
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {s: pool.submit(w.return_origin_and_close) for s, w in self.arms.items()}
            return {s: f.result() for s, f in futs.items()}

    def close(self) -> None:
        self.return_origin_and_close()


def boot_dual_resident(*, boot_dry_run: bool = False, left_stream_port: int = 8766, right_stream_port: int = 8767):
    """Warm GPU models and initialize BOTH B601-RS arms + 3 RealSense cameras in parallel."""
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-resident") as pool:
        f_models = pool.submit(RR.load_models_and_warmup)
        f_dual = pool.submit(
            DualResidentClient,
            boot_dry_run=boot_dry_run,
            left_stream_port=left_stream_port,
            right_stream_port=right_stream_port,
        )
        try:
            models, everything = f_models.result()
            return models, everything, f_dual.result()
        except BaseException:
            if not f_dual.cancel() and f_dual.exception() is None:
                try:
                    f_dual.result().return_origin_and_close()
                except BaseException:
                    pass
            raise


def render_dual_phase_preview(obs, compiled_left_frame: dict, out_path: Path) -> None:
    """Draw BOTH arms' target objects and 3D planned trajectories onto the D435i frame (`plan_preview.jpg`)."""
    img = cv2.cvtColor(np.asarray(obs.rgb, np.uint8).copy(), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    K = obs.K
    fx, fy, cx, cy = float(K["fx"]), float(K["fy"]), float(K["cx"]), float(K["cy"])
    T_cam_w = np.linalg.inv(np.asarray(obs.T_t_cam, float))

    def proj(pt_w: np.ndarray) -> tuple[int, int] | None:
        p = T_cam_w[:3, :3] @ np.asarray(pt_w, float) + T_cam_w[:3, 3]
        if p[2] <= 0.08:
            return None
        u = int(round(fx * p[0] / p[2] + cx))
        v = int(round(fy * p[1] / p[2] + cy))
        if -200 <= u <= W + 200 and -200 <= v <= H + 200:
            return (u, v)
        return None

    colors = {"left": (238, 211, 34), "right": (36, 191, 251)}  # BGR: cyan for left, amber for right
    y_banner = 34
    for side in ARMS:
        if side not in compiled_left_frame:
            continue
        beat = compiled_left_frame[side]
        col = colors[side]
        pts = np.asarray(beat.region if beat.region is not None else beat.obj, float)
        if len(pts) == 0:
            continue
        c0 = np.median(pts, axis=0)
        lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
        corners = np.array([
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ])
        uvs = [proj(c) for c in corners]
        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        for a, b in edges:
            if uvs[a] and uvs[b]:
                cv2.line(img, uvs[a], uvs[b], col, 2, cv2.LINE_AA)

        p_start = proj(c0)
        p_lift = proj(c0 + np.array([0.0, 0.0, 0.11]))
        tr = beat.traj
        p_goal = None
        if tr.get("kind") == "to_point" and tr.get("point") is not None:
            g_pt = np.asarray(tr["point"], float)
            p_hover = proj(g_pt + np.array([0.0, 0.0, 0.09]))
            p_goal = proj(g_pt)
            chain = [p for p in (p_start, p_lift, p_hover, p_goal) if p is not None]
        elif tr.get("kind") == "line" and tr.get("d") is not None:
            d_vec = np.asarray(tr["d"], float)
            dist = float(tr.get("amount") or tr.get("distance_m") or 0.15)
            g_pt = c0 + d_vec / max(1e-9, float(np.linalg.norm(d_vec))) * dist
            p_goal = proj(g_pt)
            chain = [p for p in (p_start, p_goal) if p is not None]
        else:
            chain = [p for p in (p_start, p_lift) if p is not None]

        for p1, p2 in zip(chain[:-1], chain[1:]):
            cv2.line(img, p1, p2, (12, 18, 30), 6, cv2.LINE_AA)
            cv2.line(img, p1, p2, col, 3, cv2.LINE_AA)
        if p_start:
            cv2.circle(img, p_start, 8, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, p_start, 8, col, 3, cv2.LINE_AA)
        if p_goal:
            cv2.drawMarker(img, p_goal, col, cv2.MARKER_TILTED_CROSS, 18, 3, cv2.LINE_AA)

        tag_txt = f"{'LEFT' if side == 'left' else 'RIGHT'}: {beat.name[:34]}"
        cv2.rectangle(img, (14, y_banner - 22), (14 + 10 * len(tag_txt) + 20, y_banner + 8), (10, 15, 26), -1)
        cv2.putText(img, tag_txt, (22, y_banner), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
        y_banner += 36

    cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def _held_in_left_frame(held_map: dict, src_side: str = "left") -> dict:
    """Wrap each arm's held point cloud (stored in that arm's base frame) so SplitPlanner sees it in `src_side` table frame."""

    class _TransformedHeld:
        def __init__(self, side: str, inner_held):
            self.side = side
            self.inner = inner_held
            self.name = inner_held.name

        def now(self, obs_left):
            pts_arm = self.inner.now(obs_left)
            return transform_table(pts_arm, self.side, src_side)

    return {
        s: (_TransformedHeld(s, h) if h is not None else None)
        for s, h in held_map.items()
    }


def run_dual_episode(
    dual_sim: DualResidentClient,
    info: dict,
    models: dict,
    ask,
    out_dir: Path,
    *,
    max_beats: int = 8,
    max_brain_calls: int = 14,
    top_k_reach: int = 12,
    adaptive_wrist: bool = True,
    everything=None,
    on_rpc=None,
):
    """Autonomous multi-phase synchronous dual-arm closed-loop runner modeled directly on `run_lookahead_tactile_episode`."""
    import fast_v3_er2 as F
    from inspector_feedback import inspector_prompt, physical_feedback, physical_findings, validate_verdict
    from semcon.perception import load_obs
    from semcon.v3.brain import BRAIN_SYSTEM, BeatError, INSPECT_SYSTEM, Result, compile_beat, parse_json, plain
    from semcon.v3.executor import Executor, Outcome
    from upper.semcon_v22g.coordination import confirms, verify_pair
    from upper.semcon_v22g.frame import Frame
    from upper.semcon_v22g.planner import SplitPlanner
    from which_one import draw

    preview = bool(info.get("dry_run"))
    table_z_left = float(C._CELL_PROFILES["left"]["table_z"])
    os.environ["SEMCON_WRIST_REGRASP_RETRIES"] = "0" if preview else str(int(getattr(C, "WRIST_REGRASP_RETRIES", 2)))

    gpu_lock = threading.RLock()
    sam_raw = models["grounder"].sam
    sam_safe = _ThreadSafeModelProxy(sam_raw, gpu_lock)
    taskgeo_safe = _ThreadSafeModelProxy(models["taskgeo"], gpu_lock)
    tip_safe = _ThreadSafeModelProxy(models["tip"], gpu_lock)
    everything = everything or F.FastEverything(sam_raw, nx=32, ny=20)

    sequential_only = bool(getattr(C, "DUAL_SEQUENTIAL_ONLY", True))
    right_base_in_left = transform_table(np.zeros((1, 3), dtype=float), "right", "left")[0, :2].tolist()
    planner = SplitPlanner(
        info["language"],
        out_dir,
        C.V22G_PROFILE,
        roi=getattr(C, "SAM_ROI", (0, 58, 925, 700)),
        preview=preview,
        arm="left",
        dual_arm=True,
        arm_bases_xy={"left": [0.0, 0.0], "right": right_base_in_left},
        sequential_dual=sequential_only,
    )

    def picture(n_idx: int):
        started = time.perf_counter()
        cap = dual_sim.capture_dual(f"s{n_idx:02d}", out_dir)
        o = load_obs(cap, table_z_left)
        p = out_dir / f"s{n_idx:02d}.jpg"
        Image.fromarray(o.rgb).save(p, quality=92)
        return o, p, round(time.perf_counter() - started, 4)

    def inspect(step: dict, question: str, images: list, label: str = "inspector"):
        start = time.perf_counter()
        response = ask("inspector", INSPECT_SYSTEM, question, images)
        step["timings"][label + "_s"] = round(time.perf_counter() - start, 4)
        return validate_verdict(response.get("text"))

    def final_evidence():
        return "\n".join(f"Effect: {effect}" + inspector_prompt(data) for effect, data in receipts)

    receipts: list[tuple[str, dict]] = []
    res = Result(info["language"])
    history: list[str] = []
    findings: list[str] = []
    held: dict[str, object | None] = {"left": None, "right": None}
    note = ""
    bad = 0
    n = 0
    close_imgs: list[Path] = []
    final_checks = 0

    obs, pic, capture_s = picture(0)
    pic0 = pic
    frame: Frame | None = None

    while True:
        if res.n_beats >= max_beats or res.n_brain_calls >= max_brain_calls or bad >= 3:
            res.stop_reason = "three unusable answers in a row" if bad >= 3 else "budget"
            break

        timing: dict[str, float] = {}
        if frame is None:
            timing["capture_s"] = capture_s
            frame = Frame(obs, n, everything, draw, out_dir)

        sp = out_dir / f"s{n:02d}_seg.jpg"
        hands_desc = f"left={held['left'].name if held['left'] else 'nothing'}, right={held['right'].name if held['right'] else 'nothing'}"
        t_prompt = (
            f"The task: {info['language']}\nPicture size: {obs.rgb.shape[1]} x {obs.rgb.shape[0]} pixels\n"
            f"In hands: {hands_desc}\n"
        )
        t_prompt += "History:\n" + "\n".join(f"{k + 1}. {h}" for k, h in enumerate(history)) if history else "History: nothing done yet."
        if note:
            t_prompt += f"\nYour last answer could not be carried out: {note}"

        scene = planner.scene(obs, [], sam_raw)
        held_scene = _held_in_left_frame(held, "left")
        t_brain0 = time.perf_counter()
        a = ask(
            "brain",
            BRAIN_SYSTEM,
            t_prompt,
            [pic, sp] + close_imgs[:1],
            planner=planner,
            scene=scene,
            held=held_scene,
            note=note,
            findings=findings,
            n=n,
            frame=frame,
            close=close_imgs[0] if close_imgs else None,
        )
        timing["brain_s"] = round(time.perf_counter() - t_brain0, 4)
        res.n_brain_calls += 1
        plan = parse_json(a.get("text", ""))
        step = dict(
            n=n,
            plan=plan,
            raw=None if plan else a.get("text"),
            timings=timing,
            split=a.get("split"),
        )
        res.steps.append(step)

        if a.get("fatal"):
            res.stop_reason = a.get("error") or "fatal brain error"
            break

        if not isinstance(plan, dict) or (not plan.get("beats") and plan.get("task_status") != "done"):
            note = a.get("error") or "it was not valid JSON"
            bad += 1
            continue

        beats = plan.get("beats") or []
        all_empty = all(v is None for v in held.values())

        # Final completion verification gate
        if plan.get("task_status") == "done" or not beats:
            if final_checks >= 2 or res.n_beats == 0 or not all_empty or beats:
                res.stop_reason = "completion not verified"
                break
            final_checks += 1
            q_done = (
                f"The task: {info['language']}\nCompare the initial image and the current image. "
                f"Both left and right hands are now empty. Independently verify ALL goals."
                + (f"\nCheck unresolved issues: {findings}" if findings else "")
            )
            v_done = inspect(step, q_done + "\n" + final_evidence(), [pic0, pic] + close_imgs[:2], "final_inspector")
            step["final_verdict"] = v_done
            if not v_done["_valid"]:
                res.stop_reason = "invalid or conflicting final verdict"
                break
            if not v_done.get("task_done") or not planner.confirmed(held, findings, v_done):
                findings = [str(x) for x in v_done.get("open_findings") or []]
                msg = f"Final verification rejected done: {v_done.get('seen', '')}"
                if v_done.get("problem"):
                    msg += f" Problem: {v_done['problem']}"
                history.append(msg)
                note, bad = msg, bad + 1
                continue
            res.declared_done, res.stop_reason = True, "verified done"
            break

        # Compile all simultaneous beats in Phase 0 (`{"left": ..., "right": ...}` or single active arm)
        split_trace = a.get("split") or {}
        phases = split_trace.get("phases") or []
        phase0 = phases[0] if phases else dict(
            phase=1,
            coordination="independent",
            actions={b.get("arm", "left"): b for b in beats},
            before={s: getattr(held[s], "name", None) for s in ARMS},
            after={s: None for s in ARMS},
        )

        try:
            compiled_left: dict[str, object] = {}
            ot_mod = F._get_object_tracker()
            for b in beats:
                arm = b.get("arm", "left")
                cb = compile_beat(b, scene, held_scene.get(arm))
                if ot_mod is not None and getattr(cb, "obj", None) is not None and len(cb.obj) >= 40:
                    was_full = cb.region is cb.obj
                    cb.obj = ot_mod.clean_object_cluster(cb.obj, obs)
                    if was_full:
                        cb.region = cb.obj
                    elif cb.region is not None:
                        dist = cKDTree(cb.obj).query(cb.region)[0]
                        cb.region = cb.region[dist < 1e-6]
                        if len(cb.region) < 12:
                            raise BeatError(f"{arm} requested contact region is not on retained object")
                compiled_left[arm] = cb
            verify_pair(phase0, compiled_left)
        except (ValueError, AttributeError, TypeError, KeyError) as exc:
            note, bad = str(exc), bad + 1
            step["compile_error"] = note
            continue

        # Render combined dual-arm 3D grasp & trajectory preview image immediately!
        try:
            render_dual_phase_preview(obs, compiled_left, out_dir / "plan_preview.jpg")
        except Exception:  # noqa: BLE001
            pass

        note, bad = "", 0
        dual_active = (len(compiled_left) == 2) and not sequential_only
        dual_sim.coord.sync_from_workers()

        # Prepare per-arm localized views (`arm_view` transforms table coordinates into each arm's calibrated base frame)
        arm_jobs: dict[str, tuple] = {}
        tspecs_by_arm = {}
        for side, beat_in_left in compiled_left.items():
            view_s, beat_s = arm_view(obs, beat_in_left, "left", side)
            st_s = dual_sim.arms[side].call(dict(cmd="state_public"))
            if st_s.get("tcp") is not None:
                view_s.tcp = np.asarray(st_s["tcp"], float)
            lc = F.compile_lookahead_constraints(beat_s, None, table_z=view_s.table_z)
            if lc.extra_keep_clear:
                beat_s.stay_off = list(beat_s.stay_off) + lc.extra_keep_clear
            beat_s._lookahead = lc
            tspec = F.compile_tactile_spec(beat_s, None, prefer_side=lc.prefer_side)
            beat_s.touch["grip_n"] = tspec.grip_n_target
            beat_s.touch["max_n"] = tspec.grip_n_cap
            beat_s._tactile_spec = tspec
            tspecs_by_arm[side] = tspec
            dual_sim.arms[side].call(
                dict(cmd="set_caption", caption=f"phase {res.n_beats + 1} [{side}]: {beat_s.text[:68]}")
            )
            arm_jobs[side] = (view_s, beat_s, tspec)

        obs_before = obs
        before_pic = pic
        t_exec0 = time.perf_counter()

        def _run_one_arm(side: str) -> Outcome:
            with dual_sim.coord._lock:
                dual_sim.coord._executor_busy[side] = True
            try:
                view_s, beat_s, _ = arm_jobs[side]
                arm_dir = out_dir / side
                arm_dir.mkdir(parents=True, exist_ok=True)
                proxy = DualArmProxy(side, dual_sim.coord, dual_active=dual_active, on_rpc=on_rpc)
                ex_s = Executor(proxy, sam_safe, taskgeo_safe, tip_safe, view_s.table_z, arm_dir)
                ex_s.preview = preview
                ex_s.sam_roi = getattr(C, "SAM_ROI", None)
                ex_s.use_object_cache = bool(getattr(C, "OBJECT_GRASP_CACHE", True))
                F.patch_fast_executor(ex_s, top_k_reach=top_k_reach, adaptive_wrist=adaptive_wrist and not preview)
                out_s = ex_s.run(beat_s, view_s, held[side], tag=f"{n:02d}_{side}")
                # Copy latest wrist close-up to root out_dir so UI gallery shows it immediately
                if out_s.close_up and Path(out_s.close_up).exists():
                    dst_hand = out_dir / f"s{n:02d}_{side}_hand.jpg"
                    try:
                        dst_hand.write_bytes(Path(out_s.close_up).read_bytes())
                        out_s = replace(out_s, close_up=dst_hand)
                    except OSError:
                        pass
                return out_s
            finally:
                with dual_sim.coord._lock:
                    dual_sim.coord._executor_busy[side] = False

        outcomes: dict[str, Outcome] = {}
        if sequential_only or len(arm_jobs) <= 1:
            # STRICT SEQUENTIAL EXECUTION: move strictly ONE arm at a time while ensuring the idle peer is parked at Q_PHOTO.
            for side in arm_jobs:
                peer = "right" if side == "left" else "left"
                if not preview and held.get(peer) is None:
                    try:
                        st_peer = dual_sim.arms[peer].call(dict(cmd="state_public"))
                        q_photo_peer = np.asarray(C._CELL_PROFILES[peer]["q_photo"], float)
                        if st_peer.get("ok") and float(np.max(np.abs(np.asarray(st_peer["q"], float) - q_photo_peer))) > 0.10:
                            if on_rpc:
                                on_rpc(
                                    peer,
                                    "pipelined_wait",
                                    "park_peer",
                                    dict(detail=f"{'左臂' if peer == 'left' else '右臂'} 空爪未在拍照安全位，先自动收拢回拍照位再启动对侧臂"),
                                )
                            dual_sim.arms[peer].call(dict(cmd="exec_path", path=[q_photo_peer.tolist()], seconds=2.0))
                            dual_sim.coord.sync_from_workers()
                    except Exception:  # noqa: BLE001
                        pass
                outcomes[side] = _run_one_arm(side)
                dual_sim.coord.sync_from_workers()
        else:
            with ThreadPoolExecutor(max_workers=len(arm_jobs), thread_name_prefix="dual-exec") as pool:
                futs = {side: pool.submit(_run_one_arm, side) for side in arm_jobs}
                for side, fut in futs.items():
                    outcomes[side] = fut.result()

        timing["execution_s"] = round(time.perf_counter() - t_exec0, 4)
        res.n_beats += 1
        for side, out_s in outcomes.items():
            held[side] = out_s.held
        n += 1
        if frame is not None and not frame.future.cancel():
            try:
                frame.future.exception()
            except Exception:  # noqa: BLE001
                pass
        frame = None

        # Dry-run preview finishes cleanly after generating & logging the dual-arm plan
        all_ok = all(o.ok for o in outcomes.values())
        step["exec_log"] = {s: plain(o.log) for s, o in outcomes.items()}
        step["outcome"] = {
            "ok": all_ok,
            "arms": {s: dict(ok=o.ok, detail=o.text, held=getattr(o.held, "name", None)) for s, o in outcomes.items()},
        }
        if preview:
            res.declared_done = True
            res.stop_reason = "dry_run preview complete"
            break

        obs, pic, capture_s = picture(n)
        timing["post_capture_s"] = capture_s
        close_imgs = [Path(o.close_up) for o in outcomes.values() if o.close_up and Path(o.close_up).exists()]

        # Physical feedback + Inspector across all active arms in this phase
        fb_by_arm = {}
        conflicts: list[str] = []
        sensor_contradictions: list[str] = []
        summary_lines: list[str] = []
        review = False
        need_inspector = False
        for b in beats:
            side = b.get("arm", "left")
            out_s = outcomes[side]
            tspec = tspecs_by_arm[side]
            taudit = F.audit_tactile_execution(tspec, out_s.log, out_s.ok)
            pm = F.evaluate_physical_beat(
                exec_ok=out_s.ok,
                exec_log=plain(out_s.log),
                tactile_audit=taudit,
                obs_before=obs_before,
                obs_after=obs,
            )
            fb = physical_feedback(
                plain(out_s.log),
                taudit,
                pm,
                dry_run=preview,
                held=held[side].name if held[side] else None,
                ok=out_s.ok,
            )
            fb_by_arm[side] = fb
            arm_findings = [f"[{side}] {c}" for c in physical_findings(fb)]
            conflicts.extend(arm_findings)
            if out_s.ok:
                sensor_contradictions.extend(arm_findings)
            review = review or bool(out_s.log.get("review_required"))
            need_inspector = need_inspector or bool(out_s.touched or out_s.ok or out_s.log.get("blocked"))
            if out_s.ok or out_s.touched:
                receipts.append((f"[{side}] {b.get('expect', '')}", fb))
            summary_lines.append(
                f"[{side}] {compiled_left[side].text} -> {'carried out' if out_s.ok else 'NOT carried out'}: {out_s.text}"
            )

        step["physical_feedback_by_arm"] = fb_by_arm
        step["physical_findings"] = conflicts

        if need_inspector:
            act_block = "\n".join(
                f"- Arm {b.get('arm', 'left')}: action={compiled_left[b.get('arm', 'left')].text} | "
                f"expected={b.get('expect')} | measured={'ok' if outcomes[b.get('arm', 'left')].ok else 'failed'}: "
                f"{outcomes[b.get('arm', 'left')].text}"
                + inspector_prompt(fb_by_arm[b.get('arm', 'left')])
                for b in beats
            )
            hands_now = f"left={held['left'].name if held['left'] else 'nothing'}, right={held['right'].name if held['right'] else 'nothing'}"
            q_insp = (
                f"The task: {info['language']}\nSimultaneous phase actions:\n{act_block}\n"
                f"In hands now: {hands_now}\nOpen findings so far: {'; '.join(findings) or 'none'}"
            )
            v = inspect(step, q_insp, [before_pic, pic] + close_imgs[:2])
            if sensor_contradictions and (v["reached"] or v["task_done"]):
                # Claimed ok=True contradicted by physical sensors -> genuinely conflicting evidence.
                v.update(_valid=False, task_done=False, reached=False, problem=" ".join(sensor_contradictions))
            elif not all_ok and (v["reached"] or v["task_done"]):
                # Partial dual-arm execution (one arm succeeded, peer arm honestly reported ok=False):
                # keep _valid=True so the succeeded arm's progress is recorded and the episode continues!
                v.update(task_done=False, reached=False, problem=" ".join(conflicts) or v.get("problem", ""))
            step["verdict"] = v
            findings = [str(x) for x in v.get("open_findings") or []]
            line = " ; ".join(summary_lines) + f" | inspector: {'reached' if v.get('reached') else 'NOT reached'}. {v.get('seen', '')}"
            if v.get("problem"):
                line += f" Problem: {v['problem']}"
            history.append(line)
            note = planner.observe_phase(step, obs_before, obs, outcomes, v)
            if review:
                dual_sim.review_required = True
                res.stop_reason = "execution stopped for physical review"
                break
            if v.get("moved_by_mistake") or not v["_valid"]:
                dual_sim.review_required = True
                res.stop_reason = (
                    "unexpected object movement reported; review required"
                    if v.get("moved_by_mistake")
                    else "missing or conflicting execution evidence; review required"
                )
                break
        else:
            v_none = dict(reached=False, task_done=False, seen="no physical contact made", _valid=True)
            note = planner.observe_phase(step, obs_before, obs, outcomes, v_none)
            history.append(" ; ".join(summary_lines))

    if frame is not None and not frame.future.cancel():
        try:
            frame.future.exception()
        except Exception:  # noqa: BLE001
            pass
    res.held_final = {s: getattr(h, "name", None) for s, h in held.items()}
    return res
