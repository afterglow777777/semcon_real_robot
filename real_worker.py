#!/usr/bin/env python3
"""The real robot behind the JSON protocol of the running evaluation's simulator worker (one JSON object per line on stdin
and stdout). The upper stack cannot tell the difference: same commands, same arguments, same answers.

The method bodies are those of the running code; each section names its source:
  base   conspace/libero/sim_worker.py            v1     semcon/sim_worker.py
  wrist  semcon/v2/sim_worker_wrist.py            v3     semcon/v3/worker.py
  fix    semcon_er2_v3/ease_in_fix.py
Only what touches MuJoCo is new: section 1 (state, setpoints, time), section 2 (cameras), `tactile`, `arm_contact`,
`finger_force_w` and the kinematics under the inverse kinematics. World frame = robot base frame.

Commands the upper stack uses: init capture set_caption state_public open_gripper plan_path exec_path move_linear wrist_look
wrist_here reach squeeze lift_off follow set_down leave carry_photo retract_photo save_video close
"""
from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import math
import os
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

_RPC_FD = os.dup(1)                     # what SDKs print must not get into the protocol
os.dup2(2, 1)
RPC_OUT = os.fdopen(_RPC_FD, "w", buffering=1)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from planner import PureRGBDController  # noqa: E402
from robot_model import RobotModel  # noqa: E402


def load_config():
    """config.py, or the file named by SEMCON_REAL_CONFIG."""
    spec = importlib.util.spec_from_file_location("real_config", os.environ.get("SEMCON_REAL_CONFIG", str(HERE / "config.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load_config()
MODEL = RobotModel(C.T_LINK6_TCP, C.Q_LOWER, C.Q_UPPER, C.TOOL_BOXES)
Q_LO, Q_HI = MODEL.q_lo, MODEL.q_hi
Q_PHOTO = None if C.Q_PHOTO is None else np.asarray(C.Q_PHOTO, float)

# ---- constants of the running code (v1, v3); none was changed
UP = np.array([0.0, 0.0, 1.0])
CTRL_LO, CTRL_HI = -0.012, 0.045
HALF_MIN, HALF_MAX = 0.0025, 0.045
F_RATED = 20.0
CONTACT_N = 0.3             # pad in contact above this normal force
ARM_BLOCK_N = 25.0          # force on the arm, the fingers not counted, at which a motion is stopped
JPOS_LEAD = 0.20            # rad: a setpoint is never further than this from the measured joint (base: _jpos_scale)
W_SLIP = 0.8                # share of the estimated friction the tangential force may use
DT = 0.05                   # control period
V_LIN, V_ROT = 0.06, 0.30   # nominal speed along a trajectory, m/s and rad/s
LEAD_LIN, LEAD_ROT = 0.045, 0.30      # the setpoint is never further ahead of the hand than this
COL_MM = 2.0                # tolerated overlap with observed points on the way
PLACE_MM = 6.0              # the same where an object goes in: touching its surroundings is expected there
BACKOFFS = (0.20, 0.15, 0.10, 0.06, 0.03)
PANEL = (640, 360)          # one camera in the review video


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def rot_between(a, b) -> np.ndarray:
    ax, c = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        if c > 0:
            return np.eye(3)
        ax = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        n = float(np.linalg.norm(ax))
    return Rotation.from_rotvec(ax / n * math.acos(c)).as_matrix()


def angle(R) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))


def along(T0, tr: dict, u: float) -> np.ndarray:
    """Pose after u (metres or radians) of the trajectory."""
    T = np.asarray(T0, float).copy()
    if tr["kind"] == "line":
        T[:3, 3] += u * unit(tr["d"])
        return T
    R, p = Rotation.from_rotvec(u * unit(tr["axis"])).as_matrix(), np.asarray(tr["through"], float)
    T[:3, :3], T[:3, 3] = R @ T[:3, :3], p + R @ (T[:3, 3] - p)
    return T


def denoise_depth(stack: list, z_min: float, z_max: float = 2.2) -> np.ndarray:
    """Temporal median and edge-preserving filter (real_worker.py template). Pixels without a measurement stay 0."""
    arr = np.stack([np.where((d > z_min) & (d < z_max), d, np.nan) for d in stack])
    ok = np.isfinite(arr).any(0)
    med = np.zeros(arr.shape[1:], np.float32)
    med[ok] = np.nanmedian(arr[:, ok], axis=0)
    return np.where(ok, cv2.bilateralFilter(med, d=5, sigmaColor=0.025, sigmaSpace=5.0), 0.0).astype(np.float32)


class SessionReal:
    def __init__(self, out_dir: str, language: str, record_video: bool = True, dry_run: bool = False, seed: int = 0, accelerated=False, online_follow=False):
        missing = [k for k in C.NEEDED if getattr(C, k) is None]
        if missing:
            raise RuntimeError(f"config.py is not filled in: {', '.join(missing)}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.language, self.dry_run, self.record_video = language, bool(dry_run), bool(record_video)
        self.table_z = float(C.TABLE_Z)
        self.T_front, self.T_tcp_wrist = np.asarray(C.T_BASE_FRONT, float), np.asarray(C.T_TCP_WRIST, float)
        self.T_wrist_tcp = np.linalg.inv(self.T_tcp_wrist)
        self.pure = PureRGBDController(MODEL, self.table_z, Q_PHOTO, seed=seed)
        self.fast = None
        if accelerated:
            from sim_acceleration.real_fast import RealFast
            self.fast = RealFast(self.pure)
        self.live = None
        self.front_stamp = 0.
        if online_follow:
            sys.path.append(str(C.CONSPACE))
            sys.path.append(str(HERE / "upper" / "conspace"))
            from semcon_components.online_follow.hardware import LiveApproach
            self.live = LiveApproach(C, MODEL, DT)
        self.force_target: float | None = None
        self.force_cap: float = F_RATED
        self._f_int = 0.0
        self.monitor: dict | None = None
        self.max_pad_force = 0.0
        self.arm_peak: tuple[float, str] = (0.0, "")
        self.arm_base = 0.0
        self.grip_cmd = -1.0                  # argument of the old simulator controller, kept so that the bodies stay the same
        self.video_caption, self.frames = "", []

        D = importlib.import_module(C.DRIVERS)
        self.arm, self.grip_dev, self.touch = D.Arm(C), D.Gripper(C), D.Touch(C)
        self.cams = dict(front=D.Camera("front", C), wrist=D.Camera("wrist", C))
        self.hw = threading.RLock()
        self._tick_t, self._stop, self._hold_error = time.monotonic(), False, None
        self.step_s = DT
        self.q_cmd = self.q_target = self.q()
        self.half_cmd: float | None = None
        if not self.dry_run:
            self._keeper = threading.Thread(target=self._keep_holding, daemon=True)
            self._keeper.start()
            self.open_gripper(2 * HALF_MAX, seconds=0.8)
            self.touch.tare()

    # ============================================================ 1. state, setpoints and time (new: replaces MuJoCo)
    def q(self) -> np.ndarray:
        with self.hw:
            return np.asarray(self.arm.read_q(), float).copy()

    def gripper_width(self) -> float:
        with self.hw:
            return float(self.grip_dev.read_width())

    def tcp_w(self) -> np.ndarray:
        return MODEL.fk(self.q())

    def set_override(self, half: float) -> None:
        """Position setpoint of each finger (the simulator's ctrl_half_override)."""
        self.half_cmd = float(np.clip(half, CTRL_LO, CTRL_HI))

    def _send(self, q_sub) -> None:
        q = self.q()
        self.arm.send_q(q + np.clip(np.asarray(q_sub, float) - q, -JPOS_LEAD, JPOS_LEAD))
        if self.half_cmd is not None:
            self.grip_dev.send_half_gap(self.half_cmd)

    def _wait_period(self) -> None:
        if self._hold_error is not None:
            raise RuntimeError(f"hardware error while holding still: {self._hold_error}")
        now, due = time.monotonic(), self._tick_t + DT
        if due > now:
            time.sleep(due - now)
        self._tick_t = max(due, now)

    def _keep_holding(self) -> None:
        """The simulator stands still while the models think and the planner plans; the real world does not. Between motions
        this repeats the last setpoint and lets the force controller go on, so a held object stays held."""
        while not self._stop:
            time.sleep(DT / 2)
            with self.hw:
                if self._stop or time.monotonic() - self._tick_t < 2 * DT:
                    continue
                try:
                    if self.force_target is not None:
                        self._regulate(self.tactile())
                    self._send(self.q_cmd)
                    self._tick_t = time.monotonic()
                except Exception as e:  # noqa: BLE001  (shown at the next motion)
                    self._hold_error = f"{type(e).__name__}: {e}"
                    return

    def _step_ctrl(self, q_des, grip_cmd, record: bool = True) -> None:
        """One control step, v3 over v1 over base: force regulation, setpoint, then read touch, arm force and the slip monitor.
        A step that would need more than JOINT_SPEED_MAX is divided into several periods."""
        t0 = time.monotonic()
        self.q_target, self.grip_cmd = np.clip(np.asarray(q_des, float), Q_LO, Q_HI), grip_cmd
        q0 = np.asarray(self.q_cmd, float).copy()
        n = max(1, int(math.ceil(float(np.max(np.abs(self.q_target - q0))) / (C.JOINT_SPEED_MAX * DT))))
        for k in range(1, n + 1):
            with self.hw:
                if self.force_target is not None:
                    self._regulate(self.tactile())
                self.q_cmd = q0 + k / n * (self.q_target - q0)
                self._send(self.q_cmd)
            self._wait_period()
            if record and self.record_video and not (self.live and self.live.stream):
                self._record()
            self._after_step()
            if self._aborted() or self._arm_blocked():
                break
        self.step_s = max(DT, time.monotonic() - t0)

    def _after_step(self) -> None:
        t = self.tactile()
        fa, link = self.arm_contact()
        if fa > self.arm_peak[0]:
            self.arm_peak = (fa, link)
        self.max_pad_force = max(self.max_pad_force, t["pad1_n"], t["pad2_n"])
        hold = self.monitor                                     # from here on: v3 `_step_ctrl`
        if hold is None or hold.get("slipped"):
            return
        if not t["contact_both"]:
            hold["lost"] = hold.get("lost", 0) + 1
            hold["slipped"] = hold["lost"] >= 3
            return
        hold["lost"] = 0
        hold["max_ratio"] = max(hold.get("max_ratio", 0.0), t["shear_ratio"])
        if self.force_target is not None and t["shear_ratio"] > W_SLIP * hold["mu"] and self.force_target < self.force_cap - 1e-6:
            self.force_target = min(self.force_cap, 1.1 * self.force_target + 0.1)     # close to the friction limit: hold tighter
            hold["raises"] = hold.get("raises", 0) + 1

    def tactile(self) -> dict:
        """The touch reading in the fields the running code uses (v1 `tactile`), from the forces in G."""
        with self.hw:
            F = np.asarray(self.touch.read(), float).reshape(3, 3)
            q, w = self.q(), self.gripper_width()
        fn, ft = [abs(float(F[k, 0])) for k in (0, 1)], [float(np.hypot(F[k, 1], F[k, 2])) for k in (0, 1)]
        ratio = max((ft[k] / fn[k]) if fn[k] > CONTACT_N else 0.0 for k in (0, 1))
        load_up = -float((MODEL.fk(q)[:3, :3] @ (F[0] + F[1]))[2])          # upward force of the pads on the object
        return dict(pad1_n=round(fn[0], 3), pad2_n=round(fn[1], 3), pad1_t=round(ft[0], 3), pad2_t=round(ft[1], 3),
                    shear_ratio=round(ratio, 4), load_up_n=round(load_up, 4),
                    tip_total_n=round(float(np.linalg.norm(F, axis=1).sum()), 3),
                    contact_both=bool(fn[0] > CONTACT_N and fn[1] > CONTACT_N),
                    contact_any=bool(fn[0] > CONTACT_N or fn[1] > CONTACT_N),
                    width_mm=round(1000.0 * w, 2), force_target=self.force_target)

    def tactile_public(self) -> dict:
        return self.tactile()

    def finger_force_w(self) -> np.ndarray:
        """Net force the scene exerts on the fingers and pads, base frame."""
        with self.hw:
            return self.tcp_w()[:3, :3] @ np.asarray(self.touch.read(), float).reshape(3, 3).sum(0)

    def arm_contact(self) -> tuple[float, str]:
        """Force on the arm, that on the fingers not counted. The simulator names the link; motor torques do not."""
        with self.hw:
            return float(np.linalg.norm(np.asarray(self.arm.external_force(), float) - self.finger_force_w())), "the arm"

    # ============================================================ 2. cameras (new)
    def _picture(self, cam: str, T_w_cam: np.ndarray, path: Path, n: int, z_min: float) -> dict:
        dev = self.cams[cam]
        shots = [dev.read_rgbd() for _ in range(max(1, int(n)))]
        rgb, depth = np.asarray(shots[-1][0], np.uint8), denoise_depth([np.asarray(d, np.float32) for _, d in shots], z_min)
        K = np.asarray(dev.intrinsics(), float)
        np.savez_compressed(path, rgb=rgb, depth=depth, K=K, T_w_cam=T_w_cam)
        mask = self.self_mask(depth, K, T_w_cam)
        return dict(npz=str(path), tcp=self.tcp_w().tolist(), H=int(rgb.shape[0]), W=int(rgb.shape[1]),
                    self_mask_b64=base64.b64encode(np.packbits(mask.ravel())).decode(), self_mask_px=int(mask.sum()))

    def capture_v1(self, tag: str) -> dict:
        """The front camera: colour, depth aligned to it, K, camera pose, and where the robot itself is in the picture."""
        self.front_stamp = time.monotonic()
        return dict(self._picture("front", self.T_front, self.out_dir / f"obs_{tag}.npz", C.N_DEPTH_FRONT, 0.15), table_z=self.table_z)

    def wrist_capture(self, tag: str) -> dict:
        T = self.tcp_w() @ self.T_tcp_wrist
        return dict(self._picture("wrist", T, self.out_dir / f"wrist_{tag}.npz", C.N_DEPTH_WRIST, 0.07), T_w_cam=T.tolist())

    def self_mask(self, depth, Km, T_w_cam, margin_m: float = 0.015) -> np.ndarray:
        """Pixels whose depth point lies inside, or within margin_m of, the robot's moving parts as they are now (v1)."""
        H, W = depth.shape
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        Pc = np.stack([(u - Km[0][2]) * depth / Km[0][0], (v - Km[1][2]) * depth / Km[1][1], depth], -1)
        valid, T = depth > 0.05, np.asarray(T_w_cam, float)
        mask, idx = np.zeros(valid.shape, bool), np.flatnonzero(valid.ravel())
        P = (Pc @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3)[idx]
        F = MODEL.frames(self.q(), open_w=self.gripper_width())
        for h in MODEL.self_hulls:
            Rb, pb = F[h["body"]][:3, :3], F[h["body"]][:3, 3]
            near = np.flatnonzero(np.sum((P - Rb @ h["c"] - pb) ** 2, axis=1) <= (h["R"] + margin_m) ** 2)
            if not len(near):
                continue
            inside = np.max((P[near] - pb) @ Rb @ h["A"].T + h["b"], axis=1) <= margin_m
            mask.ravel()[idx[near[inside]]] = True
        return mask

    def _record(self) -> None:
        """Front view left, wrist view right, the beat on top (wrist `_SplitFrames`); JPEG in memory."""
        w, h = PANEL
        both = np.ascontiguousarray(np.hstack([cv2.resize(np.asarray(self.cams[c].latest_rgb()), (w, h), interpolation=cv2.INTER_AREA)
                                               for c in ("front", "wrist")]))
        cv2.rectangle(both, (0, 0), (both.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(both, (self.video_caption or "")[:110], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        self.frames.append(cv2.imencode(".jpg", both[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1])

    def save_video(self, filename: str = "video.mp4") -> str:
        out = self.out_dir / filename
        if self.frames:
            import imageio
            with imageio.get_writer(str(out), fps=int(round(1 / DT))) as wr:
                for b in self.frames:
                    wr.append_data(cv2.imdecode(b, cv2.IMREAD_COLOR)[..., ::-1])
        return str(out)

    # ============================================================ 3. inverse kinematics (base, v3)
    def _solve_ik_single(self, T_target, q_seed, max_iters=80, pos_tol=1.5e-3, rot_tol=0.015):
        """base: damped least squares. The pull toward the photo pose in the null space is gone: 6 joints have none."""
        q = np.clip(np.asarray(q_seed, float).copy(), Q_LO + 1e-3, Q_HI - 1e-3)
        p_des, R_des = np.asarray(T_target[:3, 3], float), np.asarray(T_target[:3, :3], float)
        best_q, best_pe, best_re = None, 1e9, 1e9
        for _ in range(max_iters):
            T, J = MODEL.jacobian(q)
            e_p = p_des - T[:3, 3]
            e_r = Rotation.from_matrix(R_des @ T[:3, :3].T).as_rotvec()
            pe = float(np.linalg.norm(e_p))
            re = float(np.linalg.norm(e_r))
            if pe + 0.1 * re < best_pe + 0.1 * best_re:
                best_q, best_pe, best_re = q.copy(), pe, re
            if pe < pos_tol and re < rot_tol:
                return q, pe, re
            lam = 0.04
            dq = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), np.concatenate([e_p, e_r]))
            q = np.clip(q + np.clip(dq, -0.25, 0.25), Q_LO + 1e-3, Q_HI - 1e-3)
        if best_pe < 0.008 and best_re < 0.08:
            return best_q, best_pe, best_re
        return None, best_pe, best_re

    def solve_ik(self, T_target, q_seed=None, max_iters=80, pos_tol=1.5e-3, rot_tol=0.015, symmetric_z=False, multi_seed=False):
        """base + v3: the seed first; with multi_seed also the photo pose, the last joint turned by half a turn, and then the
        shoulder turned to the target with other wrist positions (v3 does the same for its 7-joint arm)."""
        T, q0 = np.asarray(T_target, float), self.q() if q_seed is None else np.asarray(q_seed, float)
        Ts, seeds = [T], [q0]
        if symmetric_z:
            Ts.append(T @ np.diag([-1.0, -1.0, 1.0, 1.0]))
        if self.fast is not None:
            result = self.fast.near(Ts, q0, pos_tol, rot_tol)
            if result is not None:
                return result
        if multi_seed:
            seeds.append(Q_PHOTO)
            for s in (math.pi, -math.pi):
                q_w = q0.copy()
                q_w[-1] = np.clip(q_w[-1] + s, Q_LO[-1] + 0.05, Q_HI[-1] - 0.05)
                seeds.append(q_w)
        best, fail = None, (1e9, 1e9)
        for Tc in Ts:
            for sd in seeds:
                qk, pe, re = self._solve_ik_single(Tc, sd, max_iters=max_iters, pos_tol=pos_tol, rot_tol=rot_tol)
                if qk is None:
                    fail = min(fail, (pe, re))
                    continue
                cost = float(np.linalg.norm(qk - q0)) + 2.0 * pe
                if best is None or cost < best[0]:
                    best = (cost, qk, pe, re)
                if not multi_seed and not symmetric_z:
                    return qk, pe, re
        if best is not None or not multi_seed:
            return best[1:] if best is not None else (None, *fail)
        az = math.atan2(T[1, 3], T[0, 3])
        for d4, j6 in ((0.0, 0.0), (0.8, 0.0), (-0.8, 0.0), (0.0, math.pi / 2), (0.0, -math.pi / 2)):
            sd = Q_PHOTO.copy()
            sd[0], sd[3], sd[5] = az, sd[3] + d4, j6
            q, pe, re = self._solve_ik_single(T, np.clip(sd, Q_LO, Q_HI), max_iters=max_iters, pos_tol=pos_tol, rot_tol=rot_tol)
            if q is not None:
                return q, pe, re
        return (None, *fail)

    def track(self, T, q):
        """Joint target for a pose next to the last one; a looser solution rather than none."""
        r, _, _ = self.solve_ik(T, q_seed=q, max_iters=45)
        if r is None:
            r, _, _ = self._solve_ik_single(np.asarray(T, float), q, max_iters=25, pos_tol=0.035, rot_tol=0.35)
        return q if r is None else r

    # ============================================================ 4. touch and grip (v1, v3)
    def half_gap(self) -> float:
        return 0.5 * self.gripper_width()

    def _regulate(self, tac: dict) -> None:
        cap = min(self.force_cap, F_RATED)
        f_t = min(self.force_target, cap)
        f_meas = 0.5 * (tac["pad1_n"] + tac["pad2_n"]) if tac["contact_both"] else 0.0
        self._f_int = float(np.clip(self._f_int + 0.35 * (f_t - f_meas), -8.0, 8.0))
        f_cmd = float(np.clip(f_t + self._f_int, 0.0, cap))        # the commanded force never exceeds the cap
        self.set_override(self.half_gap() - f_cmd / float(C.KP_FINGER))

    def feel(self) -> dict:
        t = self.tactile_public()
        return dict(pads_n=[round(t["pad1_n"], 1), round(t["pad2_n"], 1)], shear_n=round(t["pad1_t"] + t["pad2_t"], 1),
                    load_n=round(t["load_up_n"], 2), width_mm=round(t["width_mm"], 1), both=t["contact_both"])

    def squeeze(self, f_target: float, f_cap: float) -> dict:
        """Close until both pads touch, then regulate. Held means: both pads feel it."""
        self.force_cap = float(min(f_cap, F_RATED))
        q, h = self.q(), self.half_gap()
        for _ in range(60):
            h = max(h - min(0.003, C.FINGER_SPEED_MAX * DT), HALF_MIN - 0.004)
            self.set_override(h)
            self._step_ctrl(q, self.grip_cmd)
            if self.tactile()["contact_both"]:
                break
        else:
            self.force_target = None
            return dict(ok=False, why="the fingers closed and the two pads never both touched something", **self.feel())
        self.force_target, self._f_int = float(min(f_target, self.force_cap)), 0.0
        for _ in range(24):
            self._step_ctrl(q, self.grip_cmd)
        s = self.feel()
        return dict(ok=bool(s["both"]), why="" if s["both"] else "touched, then lost while the force was built up", **s)

    def open_gripper(self, width_m: float, seconds: float = 0.4) -> dict:
        """v1, plus: waits as long as the fingers need at FINGER_SPEED_MAX."""
        half = float(np.clip(0.5 * width_m, HALF_MIN, HALF_MAX))
        n = max(4, int(round(seconds * 20)), int(math.ceil(abs(half - self.half_gap()) / (C.FINGER_SPEED_MAX * DT))))
        with self.hw:                                        # at once, or the holding thread could close the hand again
            self.force_target = None
            self.monitor = None
            self.set_override(half)
        q = self.q()
        for _ in range(n):
            self._step_ctrl(q, self.grip_cmd)
        return self.tactile_public()

    # ============================================================ 5. blocked arm (v1)
    def _arm_reset(self) -> None:
        """Start of a motion: a contact already present (e.g. after a push) may be backed out of, not pressed into."""
        self.arm_base = self.arm_contact()[0]
        self.arm_peak = (0.0, "")

    def _arm_blocked(self) -> bool:
        return self.arm_peak[0] > max(ARM_BLOCK_N, self.arm_base + 5.0)

    def _blocked_result(self, what: str, peak: tuple | None = None, **extra) -> dict:
        f, link = peak or self.arm_peak
        q = self.q()
        for _ in range(6):                                   # stop where the arm is; do not keep pressing
            with self.hw:
                self.q_cmd = q
                self._send(q)
            self._wait_period()
        return dict(ok=False, event="stuck", detail=f"the arm is blocked {what} ({f:.0f} N on {link})",
                    arm_contact_n=round(f, 1), arm_link=link, **extra)

    # ============================================================ 6. motion (v1)
    def _aborted(self) -> bool:
        return bool(self.monitor and self.monitor.get("slipped"))

    def exec_path(self, qs: list, seconds: float) -> dict:
        qs = [np.clip(np.asarray(q, float), Q_LO, Q_HI) for q in qs]
        if len(qs) == 1:
            qs = [self.q(), qs[0]]
        seg = [max(1e-4, float(np.linalg.norm(qs[i + 1] - qs[i]))) for i in range(len(qs) - 1)]
        tot = sum(seg)
        self._arm_reset()
        for i in range(len(qs) - 1):
            n = max(4, int(round(max(0.25, seconds * seg[i] / tot) * 20)))
            for k in range(1, n + 1):
                a = 0.5 * (1.0 - math.cos(math.pi * k / n))
                self._step_ctrl(qs[i] + a * (qs[i + 1] - qs[i]), self.grip_cmd)
                if self._aborted():
                    return dict(ok=False, event="slip", detail="pads lost the object during transport")
                if self._arm_blocked():
                    return self._blocked_result("on the planned path")
        for _ in range(15):
            self._step_ctrl(qs[-1], self.grip_cmd)
            if self._arm_blocked():
                return self._blocked_result("at the end of the planned path")
            if float(np.max(np.abs(self.q() - qs[-1]))) < 0.005:
                break
        return dict(ok=True, event=None, err_rad=round(float(np.max(np.abs(self.q() - qs[-1]))), 4))

    def move_linear(self, T_goal, seconds: float = 1.0, stop_force_n: float | None = None) -> dict:
        T0, T1 = self.tcp_w(), np.asarray(T_goal, float)
        p0, p1 = T0[:3, 3], T1[:3, 3]
        dR = Rotation.from_matrix(T0[:3, :3].T @ T1[:3, :3]).as_rotvec()
        n = max(6, int(round(seconds * 20)))
        q = self.q()
        stopped = None
        self._arm_reset()
        for k in range(1, n + 1):
            s = k / n
            Tk = np.eye(4)
            Tk[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec(s * dR).as_matrix()
            Tk[:3, 3] = p0 + s * (p1 - p0)
            qk, _, _ = self.solve_ik(Tk, q_seed=q, max_iters=60, multi_seed=False)
            if qk is None:
                qk, _, _ = self._solve_ik_single(Tk, q, max_iters=25, pos_tol=0.02, rot_tol=0.2)
            if qk is not None:
                q = qk
            self._step_ctrl(q, self.grip_cmd)
            if self._aborted():
                return dict(ok=False, event="slip", detail="pads lost the object during a linear move")
            if self._arm_blocked():
                return self._blocked_result("on a straight move")
            if stop_force_n is not None and self.tactile()["tip_total_n"] >= stop_force_n:
                stopped = round(self.tactile()["tip_total_n"], 2)
                break
        for _ in range(20):
            self._step_ctrl(q, self.grip_cmd)
            if self._arm_blocked():
                return self._blocked_result("on a straight move")
            if float(np.max(np.abs(self.q() - q))) < 0.004:
                break
        err = 1000.0 * float(np.linalg.norm(self.tcp_w()[:3, 3] - p1))
        return dict(ok=True, event=None, pos_err_mm=round(err, 1), stopped_force_n=stopped)

    def env_tree(self, env_pts_w, avoid_pts_w=None):
        pts = list(env_pts_w or [])
        if avoid_pts_w:
            A = np.asarray(avoid_pts_w, float)
            offs = np.array([[dx, dy, dz] for dx in (-0.02, 0, 0.02) for dy in (-0.02, 0, 0.02) for dz in (0, 0.03)])
            pts += (A[:, None, :] + offs[None]).reshape(-1, 3).tolist()
        return self.pure._build_env_tree(pts)

    def plan_path(self, q_goal, open_w: float, env_pts_w, held_pts_tcp=None, avoid_pts_w=None,
                  col_tol_mm: float = 6.0) -> dict:
        tree = self.env_tree(env_pts_w, avoid_pts_w)
        h = np.asarray(held_pts_tcp, float) if held_pts_tcp else None
        path, ok = self.pure.plan_rrt_connect(self.q(), np.asarray(q_goal, float), open_w=open_w, env_tree=tree,
                                              held_pts_tcp=h, col_tol_mm=col_tol_mm)
        if not ok:
            return dict(ok=False, event="plan_failed", detail="RRT-Connect found no collision-free path", path=None)
        return dict(ok=True, event=None, path=[np.asarray(q).tolist() for q in path])

    def links_vs_mm(self, q, tree, open_w: float) -> float:
        """Penetration (mm) of the arm links and gripper housing (not the fingers) into the given points."""
        if tree is None:
            return 0.0
        self.pure._fk(np.asarray(q, float), open_w=open_w)
        return float(max(0.0, self.pure.hull_pen_mm(tree, table=False)[0]))

    def collision_part(self, q, open_w, tree, check_fingers=True) -> str:
        return self.pure.collision_part(q, open_w, tree, check_fingers)

    def retract_photo(self, env_pts_w, open_w: float = 0.09) -> dict:
        for attempt in range(2):
            pp = self.plan_path(Q_PHOTO, open_w, env_pts_w)
            if not pp["ok"]:
                return dict(ok=False, event="plan_failed", detail="no collision-free retract path to the photo pose")
            r = self.exec_path(pp["path"], seconds=max(1.0, 0.5 * len(pp["path"])))
            if r.get("ok") or attempt:
                return r
            T = self.tcp_w()                              # blocked: back out along the tool axis, then re-plan
            T[:3, 3] -= 0.05 * T[:3, 2]
            T[2, 3] += 0.03
            self.move_linear(T, seconds=0.6)
        return r

    # ============================================================ 7. looking with the hand (wrist)
    def wrist_look(self, views: list, env_pts_w: list, tag: str, col_tol_mm: float = 4.0, open_w: float = 0.09) -> dict:
        """views: [{name, eye, look}] in order of preference (world). The first one the arm can reach is taken."""
        tree, why = self.env_tree(env_pts_w), {}
        for v in views:
            eye, look = np.asarray(v["eye"], float), np.asarray(v["look"], float)
            z = (look - eye) / np.linalg.norm(look - eye)
            up = np.array([1.0, 0.0, 0.0]) if abs(z[2]) > 0.96 else np.array([0.0, 0.0, 1.0])
            x = np.cross(z, up)
            x /= np.linalg.norm(x)
            R = np.column_stack([x, np.cross(z, x), z])
            best = None
            for roll in (0, 180, 90, -90):              # the image may be turned: the wrist joint decides
                T = np.eye(4)
                T[:3, :3] = R @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
                T[:3, 3] = eye
                q, _, _ = self.solve_ik(T @ self.T_wrist_tcp, q_seed=Q_PHOTO, multi_seed=True)
                if q is None:
                    why[v["name"]] = why.get(v["name"], "ik")
                    continue
                col = self.pure.pc_collision_mm(q, open_w=open_w, env_tree=tree, check_fingers=True)
                if col > col_tol_mm:
                    why[v["name"]] = f"collision {col:.0f} mm"
                    continue
                c = float(np.linalg.norm(q - self.q()))
                if best is None or c < best[0]:
                    best = (c, q)
            if best is None:
                continue
            pp = self.plan_path(best[1], open_w, env_pts_w)
            if not pp["ok"]:
                why[v["name"]] = "no path"
                continue
            mv = self.exec_path(pp["path"], seconds=max(1.0, 0.4 * len(pp["path"])))
            if not mv.get("ok"):
                return dict(ok=False, moved=True, why=why | {v["name"]: mv.get("detail")})
            for _ in range(4):
                self._step_ctrl(self.q_target, self.grip_cmd)
            return dict(ok=True, moved=True, name=v["name"], why=why, **self.wrist_capture(tag))
        return dict(ok=False, moved=False, why=why)

    # ============================================================ 8. which contact can be used (v3)
    def reach(self, cands_T, symmetric: bool, open_ws: list, back_m: float, env_pts_w, obj_pts_w, traj: dict | None = None,
              place: dict | None = None, max_out: int = 3, t_max: float = 60.0) -> dict:
        tree, ttree = self.env_tree(env_pts_w), self.pure._build_env_tree(list(obj_pts_w))
        why, full, part, t0 = Counter(), [], [], time.time()
        ptree, where = self.env_tree(place["env_pts_w"]) if place else None, None
        ranking = symmetric and self.live is not None and self.fast is not None
        # After a change in visible surfaces the wrist may be far from Q_PHOTO.
        # Compare both pad symmetries from the actual hold, through the same reach checks.
        fresh = ranking and self.live.stream is not None and self.live.stream.result is not None
        seed = self.q() if fresh else Q_PHOTO
        for ci, T in enumerate(cands_T):
            if len(full) >= (2*max_out if ranking else max_out) or time.time() - t0 > t_max:
                why["not tried"] += len(cands_T) - ci
                break
            reason, open_w = None, float(open_ws[ci])
            for fl in ((False, True) if symmetric else (False,)):
                Tc = np.asarray(T, float).copy()
                if fl:
                    Tc[:3, :3] = Tc[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
                Tp = Tc.copy()
                Tp[:3, 3] -= back_m * Tc[:3, 2]
                qp, _, _ = self.solve_ik(Tp, q_seed=seed, max_iters=65, multi_seed=True)
                qc = None if qp is None else self.solve_ik(Tc, q_seed=qp, max_iters=65)[0]
                if qc is None or float(np.max(np.abs(qc - qp))) > 1.6:
                    reason = "the arm has no joint solution"
                    continue
                hit = None
                for q, fingers in ((qp, True), (qc, False)):
                    if self.pure.pc_collision_mm(q, open_w=open_w, env_tree=tree, check_fingers=fingers) > COL_MM:
                        hit = "the " + self.collision_part(q, open_w, tree, fingers).replace("cloud:", "").replace(":", " ") + \
                            " would hit the scene"
                        break
                    if self.links_vs_mm(q, ttree, open_w) > COL_MM:
                        hit = "the arm would run into the object itself"
                        break
                if hit is None and self.pure.segment_collision_mm(qp, qc, open_w=open_w, env_tree=tree, check_fingers=False,
                                                                  early_stop_mm=COL_MM) > COL_MM:
                    hit = "the straight way in is blocked"
                if hit:
                    reason = hit
                    continue
                it = dict(i=ci, T_con=Tc.tolist(), T_pre=Tp.tolist(), q_pre=qp.tolist(), share=1.0)
                if place is not None:
                    g = self.goals(Tc[:3, :3], self.held_pts(obj_pts_w, Tc),
                                   dict(place, end_local=(Tc[:3, :3].T @ np.asarray(place["end_w"], float)).tolist()),
                                   ptree, qp, n_want=1, t_max=5.0)
                    if not g[0]:
                        where = where or getattr(g[1], "where", None)
                        reason = "it could be held there, but not brought to the place: " + (g[1].most_common(1) or [("?", 0)])[0][0]
                        continue
                if traj is not None:
                    it["share"] = self.share(qc, Tc, traj, open_w, tree)
                if ranking:
                    it["follow_room"] = self.fast.follow_room(Tp, Tc, qp, qc)
                (full if it["share"] >= 0.999 else part).append(it)
                reason = None
                if not fresh:
                    break
            if reason and not (fresh and any(x["i"] == ci for x in full + part)):
                why[reason] += 1
        if fresh:
            def fresh_cost(item):
                # Do not shorten a wrist turn by sliding the pads off an object's end.
                T = np.asarray(item["T_con"])
                along = (np.asarray(obj_pts_w) - T[:3, 3]) @ T[:3, 1]
                lo, hi = np.quantile(along, [.05, .95])
                edge = min(-lo, hi) < .005
                travel = float(np.max(np.abs(np.asarray(item["q_pre"]) - seed)))
                return travel > math.pi / 2, edge, travel, -item["follow_room"]
            full.sort(key=fresh_cost)
        elif ranking:
            full.sort(key=lambda item: -item["follow_room"])
        out = (full + sorted(part, key=lambda x: -x["share"]))[:max_out]
        return dict(ok=bool(out), selected=out, reasons=dict(why.most_common(6)), n_full=len(full), n_part=len(part), where=where,
                    seconds=round(time.time() - t0, 1))

    def share(self, qc, Tc, traj, open_w, tree, n: int = 8) -> float:
        """Share of the trajectory the arm can follow from this contact."""
        q = np.asarray(qc, float)
        for k in range(1, n + 1):
            q2, _, _ = self.solve_ik(along(Tc, traj, traj["amount"] * k / n), q_seed=q, max_iters=60)
            if q2 is None or float(np.max(np.abs(q2 - q))) > 0.9 or \
                    self.pure.pc_collision_mm(q2, open_w=open_w, env_tree=tree, check_fingers=False) > COL_MM:
                return round((k - 1) / n, 3)
            q = q2
        return 1.0

    # ============================================================ 9. trajectory in contact (v3)
    def follow(self, traj: dict, contact: str, f_max: float, mu: float) -> dict:
        """The setpoint runs ahead of the measured hand only as far as the contact can bear: for pads, while the force along
        the motion stays inside the friction cone and the pads are not forced apart (a turn); for fingertips, below f_max.
        Known fault (2026-12-15): in a turn it can stall, the pads a little over the limit apart and the lead gone to zero."""
        T0, q, line = self.tcp_w(), self.q(), traj["kind"] == "line"
        goal, vmax, cap = float(traj["amount"]), (V_LIN if line else V_ROT), (LEAD_LIN if line else LEAD_ROT)
        ax = unit(traj["d"] if line else traj["axis"])
        tol = 0.002 if line else 0.02
        still = 0.003 if line else 0.015

        def progress() -> float:
            T = self.tcp_w()
            return float((T[:3, 3] - T0[:3, 3]) @ ax) if line else \
                float(Rotation.from_matrix(T[:3, :3] @ T0[:3, :3].T).as_rotvec() @ ax)
        w0, lead, hist, forces, touched, away, stopped, n = float(self.gripper_width()), 0.02 * cap, [0.0], [], 0, 0, "it was still moving slowly when the time ran out", 0
        pushing = at_limit = 0
        apart, trace = 0.0, []                              # trace: step, moved, lead, load, pad forces, pads apart (mm)
        self._arm_reset()
        for n in range(1, int(min(1200, 80 + 10.0 * goal / (vmax * DT))) + 1):
            act = progress()
            des = min(goal + tol, act + lead)
            Tk, Ta, T = along(T0, traj, des), along(T0, traj, act), self.tcp_w()
            Tk[:3, 3] += 0.65 * (T[:3, 3] - Ta[:3, 3])            # yields sideways: the thing may guide the hand
            q = self.track(Tk, q)
            self._step_ctrl(q, self.grip_cmd)
            t = self.tactile()
            if contact == "pads":
                on = t["contact_both"]
                f = abs(float(self.finger_force_w() @ ax)) if line else t["pad1_t"] + t["pad2_t"]
                load = f / max(W_SLIP * mu * (t["pad1_n"] + t["pad2_n"]), 0.1) if line else 0.0
                spread = 1000.0 * (float(self.gripper_width()) - w0)
                apart, load = max(apart, spread), max(load, spread / 1.0)
                if load > 1.0 and self.force_target is not None and self.force_target < self.force_cap - 1e-6:
                    self.force_target = min(self.force_cap, 1.1 * self.force_target + 0.1)     # hold tighter, as while carrying
            else:
                f = t["tip_total_n"]
                on, load = f > 0.8, f / f_max
            forces.append(f)
            touched += int(on)
            away = 0 if on else away + 1
            hist.append(progress())
            speed = (hist[-1] - hist[-2]) / self.step_s
            at_limit += int(load > 0.9)
            if n % 4 == 1:
                trace.append([n, round(hist[-1], 4), round(lead, 4), round(load, 2), round(t["pad1_n"], 1), round(t["pad2_n"], 1),
                              round(1000.0 * (float(self.gripper_width()) - w0), 2)])
            lead = float(np.clip(lead + 0.03 * cap * float(np.clip(1.0 - max(load, speed / vmax), -4.0, 1.0)), -0.05 * cap, cap))
            if self._arm_blocked():
                stopped = "the arm itself met something"
                break
            if hist[-1] >= goal - tol:
                stopped = "the whole amount was done"
                break
            if touched and away > (4 if contact == "pads" else 15) or not touched and contact == "pads" and away > 4:
                stopped = "the contact was lost"
                break
            pushing = pushing + 1 if lead > 0.9 * cap or load > 0.9 else 0          # as hard as it may, and nothing gives
            if pushing > 40 and hist[-1] - hist[-41] < still and (touched or n > 120):
                stopped = "it did not move any further"
                break
        done = hist[-1]
        k = 1000.0 if line else 180.0 / math.pi
        return dict(ok=True, stopped=stopped, unit="mm" if line else "deg", moved=round(k * done, 1), asked=round(k * goal, 1),
                    contact_share=round(touched / max(1, n), 2), force_max_n=round(max(forces), 1),
                    force_mean_n=round(float(np.mean(forces)), 1), limit_share=round(at_limit / max(1, n), 2),
                    apart_mm=round(apart, 1), grip_n=self.force_target, arm_contact_n=round(self.arm_peak[0], 1),
                    arm_link=self.arm_peak[1], steps=n, feel=self.feel(), steps_log=trace[:150])

    def leave(self, back_m: float = 0.07) -> dict:
        """Open just clear of what was held and back out along the tool."""
        self.open_gripper(min(0.09, float(self.gripper_width()) + 0.02))
        T = self.tcp_w()
        T[:3, 3] -= back_m * T[:3, 2]
        r = self.move_linear(T, seconds=0.7)
        return dict(ok=bool(r.get("ok")), detail=r.get("detail"))

    # ============================================================ 10. bring to a point (v3, fix)
    def held_pts(self, obj_pts_w, T) -> np.ndarray:
        T, P = np.asarray(T, float), np.asarray(obj_pts_w, float)
        return (P - T[:3, 3]) @ T[:3, :3]

    def goals(self, R0, h_pts, place, tree, q_seed, n_want: int = 4, t_max: float = 20.0):
        """Poses that put the object over the point with its lowest side just above it, `end` (a direction fixed to the
        object) pointing `toward`; free to turn about that direction, the smallest turn of the hand first."""
        R0, why, t0, out = np.asarray(R0, float), Counter(), time.time(), []
        p, toward, enter = (np.asarray(place[k], float) for k in ("point", "toward", "enter"))
        base = rot_between(unit(R0 @ np.asarray(place["end_local"], float)), unit(toward)) @ R0
        Rs = [Rotation.from_rotvec(math.radians(a) * unit(toward)).as_matrix() @ base for a in range(0, 360, 15)]
        Rs.sort(key=lambda R: angle(R @ R0.T))
        for R in Rs:
            if len(out) >= n_want or time.time() - t0 > t_max:
                break
            H = h_pts @ R.T
            T = np.eye(4)
            T[:3, :3] = R
            T[:2, 3] = p[:2] - 0.5 * (H[:, :2].min(0) + H[:, :2].max(0))
            T[2, 3] = p[2] - float(H[:, 2].min()) + 0.008
            qg, _, _ = self.solve_ik(T, q_seed=q_seed, max_iters=70, multi_seed=True)
            if qg is None:
                why["the arm has no joint solution"] += 1
                continue
            if self.pure.pc_collision_mm(qg, open_w=0.04, env_tree=tree, held_pts_tcp=h_pts, allow_support_z=p[2] + 0.03) > PLACE_MM:
                why["the hand, the arm or the object would hit something there"] += 1
                if not hasattr(why, "where"):
                    why.where = self.overlap(h_pts @ R.T + T[:3, 3], tree, p[2] + 0.03)
                continue
            for b in BACKOFFS:
                Te = T.copy()
                Te[:3, 3] -= b * unit(enter)
                qe, _, _ = self.solve_ik(Te, q_seed=qg, max_iters=70)
                if qe is None or float(np.max(np.abs(qe - qg))) > 1.6:
                    continue
                if self.pure.pc_collision_mm(qe, open_w=0.04, env_tree=tree, held_pts_tcp=h_pts) > PLACE_MM:
                    continue
                out.append(dict(T=T.tolist(), T_before=Te.tolist(), q_before=qe.tolist(), back_m=b))
                break
            else:
                why["no free way in along that direction"] += 1
        return out, why

    def overlap(self, O, tree, z0) -> dict | None:
        """What was seen inside the space (box) the object would take up there: where, from its middle."""
        if tree is None:
            return None
        E = np.asarray(tree.data)
        lo, hi = O.min(0), O.max(0)
        E = E[np.all((E > lo) & (E < hi), axis=1) & (E[:, 2] > z0)]
        if len(E) < 5:
            return None
        return dict(side=(E.mean(0) - 0.5 * (lo + hi)).tolist(), n=len(E))

    def set_down(self, held_pts_tcp, place: dict, env_pts_w, mu: float) -> dict:
        h, tree = np.asarray(held_pts_tcp, float), self.env_tree(env_pts_w)
        gs, why = self.goals(self.tcp_w()[:3, :3], h, place, tree, self.q(), n_want=4, t_max=40.0)
        if not gs:
            return dict(ok=False, holding=True, where=getattr(why, "where", None),
                        why="no pose of the object at that point works: " + "; ".join(f"{k} ({v}x)" for k, v in why.most_common(3)))
        few = h[np.linspace(0, len(h) - 1, min(len(h), 60), dtype=int)].tolist()
        for g in gs:
            pp = self.plan_path(g["q_before"], 0.04, env_pts_w, held_pts_tcp=few, col_tol_mm=PLACE_MM)
            if pp["ok"]:
                break
        else:
            return dict(ok=False, holding=True, why="no collision-free path to the place was found")
        self.monitor = dict(mu=mu)
        r = self.exec_path(pp["path"], seconds=max(1.2, 0.55 * len(pp["path"])))
        if not r.get("ok"):
            ok = self.tactile()["contact_both"]
            self.monitor = None
            return dict(ok=False, holding=bool(ok), why=r.get("detail") or "stopped on the way", feel=self.feel())
        r = self.ease_in(np.asarray(g["T"]))
        self.monitor = None
        T, G = self.tcp_w(), np.asarray(g["T"])
        r.update(off_mm=round(1000 * float(np.linalg.norm((T - G)[:2, 3])), 1), lowered_mm=round(1000 * float((G - T)[2, 3]), 1),
                 back_m=g["back_m"], feel=self.feel())
        return r

    def weigh(self, n: int = 12) -> float:
        """Vertical load on the pads, the hand at rest (median: single readings of the contact solver jump)."""
        out = []
        for _ in range(n):
            self._step_ctrl(self.q_target, self.grip_cmd)
            out.append(float(self.tactile()["load_up_n"]))
        return float(np.median(out[n // 3:]))

    def _weigh_stats(self, n: int = 12) -> tuple[float, float]:
        out = []
        for _ in range(n):
            self._step_ctrl(self.q_target, self.grip_cmd)
            out.append(float(self.tactile()["load_up_n"]))
        arr = np.asarray(out[n // 3:], float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sigma = max(1.4826 * mad, 0.02)
        return med, sigma

    def ease_in(self, T_goal) -> dict:
        load0, sigma0 = self._weigh_stats()
        T0, q, last = self.tcp_w(), self.q(), []
        gone = max(0.5 * load0, 5.0 * sigma0) if load0 >= 0.0 else max(0.25 * abs(load0), 5.0 * sigma0)
        step_m = 0.004
        n = max(4, int(math.ceil(float(np.linalg.norm(T_goal[:3, 3] - T0[:3, 3])) / step_m)))
        dR = Rotation.from_matrix(T0[:3, :3].T @ T_goal[:3, :3]).as_rotvec()
        self._arm_reset()
        for k in range(1, n + 150):
            T = np.asarray(T_goal, float).copy()
            if k <= n:
                T[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec(k / n * dR).as_matrix()
                T[:3, 3] = T0[:3, 3] + k / n * (T_goal[:3, 3] - T0[:3, 3])
            else:
                T[2, 3] -= step_m * (k - n)
                if T[2, 3] < float(self.table_z) + 0.015:
                    break
            q = self.track(T, q)
            self._step_ctrl(q, self.grip_cmd)
            t = self.tactile()
            lag = float(np.linalg.norm(self.tcp_w()[:3, 3] - T[:3, 3]))
            base = dict(load_before_n=round(load0, 2), sigma_n=round(sigma0, 3), short_of_goal_mm=round(1000 * step_m * max(0, n - k), 0))
            if not t["contact_both"]:
                return dict(ok=False, holding=False, why="the pads lost the object on the last stretch", **base)
            last = (last + [float(t["load_up_n"])])[-3:]
            if len(last) == 3:
                med = float(np.median(last))
                if load0 >= 0.0 and (load0 - med) > gone:
                    return dict(ok=True, holding=True, by="something carries it from below", **base)
                if load0 < 0.0 and abs(med - load0) > gone:
                    return dict(ok=True, holding=True, by="something carries it from below", **base)
            if lag > 0.03 or self._arm_blocked():
                return dict(
                    ok=False,
                    holding=True,
                    why=f"it met resistance before anything carried it ({self.arm_peak[0]:.0f} N on the arm, hand {1000 * lag:.0f} mm behind)",
                    **base,
                )
        return dict(ok=False, holding=True, why="no support was felt below that point", load_before_n=round(load0, 2))

    def carry_photo(self, env_pts_w, held_pts_tcp) -> dict:
        pp = self.plan_path(Q_PHOTO, 0.04, env_pts_w, held_pts_tcp=held_pts_tcp)
        if not pp["ok"]:
            return dict(ok=False, why="no free path to the photo pose with the object")
        r = self.exec_path(pp["path"], seconds=max(1.2, 0.6 * len(pp["path"])))
        return dict(ok=bool(r.get("ok")), why=r.get("detail"))

    def lift_off(self, up_m: float, mu: float) -> dict:
        """Straight up with what the pads hold."""
        self.monitor = dict(mu=mu)
        T = self.tcp_w()
        T[2, 3] += up_m
        r = self.move_linear(T, seconds=1.0)
        load = self.weigh()
        s, m = dict(self.feel(), load_n=round(load, 2)), dict(self.monitor or {})
        self.monitor = None
        ok = bool(r.get("ok")) and s["both"]
        return dict(ok=ok, why="" if ok else (r.get("detail") if s["both"] else "the pads lost it while lifting"), feel=s,
                    grip_n=self.force_target, raises=m.get("raises", 0), max_ratio=round(m.get("max_ratio", 0.0), 2))

    # ============================================================ 11. dry run and the end
    def not_moved(self, req: dict) -> dict:
        """dry_run: everything up to the first motion is real; the motion is written down and reported as not done."""
        self.n_dry = getattr(self, "n_dry", 0) + 1
        rec = {k: v for k, v in req.items() if k not in ("env_pts_w", "held_pts_tcp")}
        if req["cmd"] == "exec_path":
            rec["tcp"] = [MODEL.fk(q).tolist() for q in req["path"]]
        (self.out_dir / f"dry_{self.n_dry:02d}_{req['cmd']}.json").write_text(json.dumps(_np(rec), indent=1), encoding="utf-8")
        return dict(ok=False, event="dry_run", moved=False, why="dry run: not moved", detail="dry run: the motion was planned, not carried out")

    def close(self) -> None:
        self._stop = True
        if self.live is not None:
            self.live.close()
            self.live.planner = None
        with self.hw:
            for d in (self.arm, self.grip_dev, self.touch, *self.cams.values()):
                d.close()


def _np(o):
    if isinstance(o, dict):
        return {k: _np(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_np(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


V3_CMDS = ("reach", "follow", "set_down", "carry_photo", "lift_off", "squeeze", "leave")
MOVES = ("open_gripper", "exec_path", "move_linear", "wrist_look", "squeeze", "lift_off", "follow", "set_down", "leave",
         "carry_photo", "retract_photo")


def handle(S: SessionReal | None, req: dict):
    """Command names, arguments, defaults and answers: v1, wrist and v3 `handle`."""
    cmd = req["cmd"]
    if cmd == "init":
        s = SessionReal(req["out_dir"], req["language"], req.get("record_video", True), req.get("dry_run", False), int(req.get("seed", 0)), accelerated=req.get("accelerated") is True, online_follow=req.get("online_follow") is True)
        return s, dict(ok=True, online_follow=s.live is not None, accelerated=s.fast is not None, task_name=s.language, language=s.language, table_z=s.table_z, tcp=s.tcp_w().tolist(),
                       camera=dict(name="d435i_720", W=C.FRONT["W"], H=C.FRONT["H"]))
    if S is None:
        return S, dict(ok=False, error="session not initialised")
    if cmd == "follow_begin":
        return S, S.live.begin(S)
    if cmd == "follow_stop":
        S.live.close()
        return S, dict(ok=True)
    if cmd == "follow_grasp":
        if S.dry_run:
            return S, S.not_moved(req)
        return S, S.live.execute(S, **{k:v for k,v in req.items() if k!="cmd"})
    if S.dry_run and cmd in MOVES:
        return S, S.not_moved(req)
    if cmd in V3_CMDS:
        return S, getattr(S, cmd)(**{k: v for k, v in req.items() if k != "cmd"})
    table = {
        "capture": lambda: dict(ok=True, **S.capture_v1(req.get("tag", "frame")), tactile=S.tactile_public()),
        "set_caption": lambda: (setattr(S, "video_caption", str(req.get("caption", ""))), dict(ok=True))[1],
        "state_public": lambda: dict(ok=True, tcp=S.tcp_w().tolist(), q=S.q().tolist(), tactile=S.tactile_public(),
                                     max_pad_force_n=S.max_pad_force, acceleration_stats=dict(S.fast.stats) if S.fast else None),
        "open_gripper": lambda: dict(ok=True, tactile=S.open_gripper(float(req.get("width_m", 0.09)), float(req.get("seconds", 0.4)))),
        "plan_path": lambda: S.plan_path(req["q_goal"], float(req.get("open_w", 0.09)), req.get("env_pts_w"),
                                         req.get("held_pts_tcp"), req.get("avoid_pts_w"), float(req.get("col_tol_mm", 6.0))),
        "exec_path": lambda: S.exec_path(req["path"], float(req.get("seconds", 1.2))),
        "move_linear": lambda: S.move_linear(np.asarray(req["T"], float), float(req.get("seconds", 1.0)), req.get("stop_force_n")),
        "wrist_look": lambda: S.wrist_look(req["views"], req.get("env_pts_w"), str(req.get("tag", "look"))),
        "wrist_here": lambda: dict(ok=True, **S.wrist_capture(str(req["tag"]))),
        "retract_photo": lambda: S.retract_photo(req.get("env_pts_w"), float(req.get("open_w", 0.09))),
        "save_video": lambda: dict(ok=True, video=S.save_video(req.get("filename", "video.mp4")), n_frames=len(S.frames)),
    }
    if cmd not in table:
        return S, dict(ok=False, error=f"unknown cmd: {cmd}")
    return S, table[cmd]()


def main() -> None:
    sess = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            if req["cmd"] == "close":
                if sess is not None:
                    sess.close()
                RPC_OUT.write(json.dumps(dict(ok=True)) + "\n")
                RPC_OUT.flush()
                break
            sess, resp = handle(sess, req)
        except Exception as e:  # noqa: BLE001
            resp = dict(ok=False, error=str(e), trace=traceback.format_exc()[-1500:])
        RPC_OUT.write(json.dumps(_np(resp)) + "\n")
        RPC_OUT.flush()


if __name__ == "__main__":
    main()
