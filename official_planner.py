"""Bridge to Seeed's unmodified official reBotArm_control_py (Pinocchio) planner.

Runs a persistent, motor-free child process inside the Windows Pinocchio environment (.venv-motion)
so the CUDA / PyTorch 2.7 process (.venv-vlm) uses the exact official RebotArmEndPose IK, SE(3)
geodesic MIN_JERK + CLIK trajectory planner, and safe_home MIN_JERK joint trajectory generator.

Joint sign convention:
- SemCon RobotModel (assets/rebot_kin.json, Isaac Sim USD +Z axes): q_kin
- URDF values (the legacy subprocess protocol calls these q_mot) = q_kin / kin_sign.
- Encoder positions additionally include motor_zero. Only apply that offset at
  the hardware boundary and when checking physical limits, never in Pinocchio.
"""
from __future__ import annotations

import atexit
import contextlib
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np


def _worker_main() -> None:
    """Entry point executed inside .venv-motion/python.exe (`python official_planner.py --worker`)."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (AttributeError, ValueError):
        pass
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    sdk_root = os.environ.get("SEMCON_OFFICIAL_SDK_ROOT", "")
    if sdk_root and sdk_root not in sys.path:
        sys.path.insert(0, sdk_root)

    import pinocchio as pin
    from scipy.spatial.transform import Rotation
    from reBotArm_control_py.kinematics import compute_fk, load_robot_model, solve_ik_with_retry
    from reBotArm_control_py.kinematics.inverse_kinematics import IKParams as SolveIKParams, solve_ik
    from reBotArm_control_py.trajectory import (
        IKParams as ClikIKParams,
        TrajPlanParams,
        TrajProfile,
        plan_cartesian_geodesic_trajectory,
        track_trajectory,
    )
    from reBotArm_control_py.trajectory.sampler import CartesianTrajectory, _apply_profile

    models_cache: dict[tuple, tuple] = {}

    def get_model(urdf_path: str, t_link6_tcp) -> tuple:
        p = Path(urdf_path).resolve()
        offset = np.asarray(t_link6_tcp, dtype=np.float64)
        key = (str(p), p.stat().st_mtime_ns, offset.tobytes())
        if key not in models_cache:
            model = load_robot_model(str(p))
            parent = model.getFrameId("link6")
            if parent >= model.nframes:
                raise ValueError("Official URDF has no link6 frame")
            frame = model.frames[parent]
            tcp_id = model.addFrame(
                pin.Frame(
                    "taskgeo_tcp",
                    frame.parentJoint,
                    parent,
                    frame.placement * pin.SE3(offset),
                    pin.FrameType.OP_FRAME,
                )
            )
            if len(models_cache) >= 8:
                models_cache.clear()
            models_cache[key] = (model, tcp_id)
        return models_cache[key]

    def pad_q(model, q6) -> np.ndarray:
        q = pin.neutral(model)
        q[:6] = np.clip(np.asarray(q6, dtype=np.float64), model.lowerPositionLimit[:6], model.upperPositionLimit[:6])
        return q

    def pose_errors(T_actual: np.ndarray, T_des: np.ndarray) -> tuple[float, float]:
        pe = float(np.linalg.norm(T_des[:3, 3] - T_actual[:3, 3]))
        re = float(np.linalg.norm(Rotation.from_matrix(T_des[:3, :3] @ T_actual[:3, :3].T).as_rotvec()))
        return pe, re

    def run_clik(model, tcp_id, T_start_se3, T_end_se3, q_start_full, duration: float, dt: float, tol: float, gain: float):
        cart = plan_cartesian_geodesic_trajectory(
            T_start_se3, T_end_se3, float(duration), TrajPlanParams(dt=float(dt), profile=TrajProfile.MIN_JERK)
        ).trajectory
        pts = cart.points()
        if not pts:
            return None
        clik_params = ClikIKParams(max_iter=200, tolerance=float(tol), damping=1e-6, step_size=0.8)
        tracked = []
        q_cur = q_start_full.copy()
        batch_size = 64
        for off in range(0, len(pts), batch_size):
            chunk = CartesianTrajectory(pts[off : off + batch_size])
            batch = track_trajectory(
                model, tcp_id, chunk, q_cur, clik_params, null_gain=float(gain), controlled_joints=6
            )
            for pt in batch:
                if not pt.ik_success:
                    return None
            tracked.extend(batch)
            q_cur = batch[-1].q.copy()
        qout = np.array([pt.q[:6] for pt in tracked], dtype=np.float64)
        if not np.isfinite(qout).all():
            return None
        if len(qout) > 1 and float(np.max(np.abs(np.diff(qout, axis=0)))) > 0.35:
            return None
        return qout, [float(pt.time) for pt in tracked]

    def handle(req: dict) -> dict:
        op = req["op"]
        if op == "ping":
            return dict(
                pinocchio=pin.__version__,
                python=sys.version.split()[0],
                vendor="Seeed-Projects/reBotArm_control_py",
                motors_opened=False,
            )

        if op == "joint_waypoints":
            qs = [np.asarray(q, dtype=np.float64) for q in req["qs_mot"]]
            dt = float(req.get("dt_s", 0.01))
            total_s = float(req.get("duration_s", 1.0))
            max_vel = float(req.get("max_vel", 0.3))
            if len(qs) <= 1:
                q0 = qs[0] if qs else np.zeros(6)
                return dict(q_mot=[q0.tolist()], dt_s=dt, duration_s=0.0, source="official_MIN_JERK_joint")
            seg_norms = [max(1e-5, float(np.linalg.norm(qs[i + 1] - qs[i]))) for i in range(len(qs) - 1)]
            norm_sum = sum(seg_norms)
            out_q: list[np.ndarray] = []
            total_dur = 0.0
            for i in range(len(qs) - 1):
                qa, qb = qs[i], qs[i + 1]
                dq_max = float(np.max(np.abs(qb - qa)))
                # Official RebotArmEndPose.safe_home duration rule: t_total >= 2.0 * max|dq| / max_vel
                t_vel = (2.0 * dq_max / max_vel) if max_vel > 1e-6 else 0.0
                t_share = total_s * (seg_norms[i] / norm_sum)
                t_seg = max(0.10, t_share, t_vel)
                n_steps = max(2, int(math.ceil(t_seg / dt)))
                t_seg = n_steps * dt
                u = np.linspace(0.0, 1.0, n_steps + 1)
                s = np.array([_apply_profile(float(uk), TrajProfile.MIN_JERK, 0.25) for uk in u], dtype=np.float64)
                seg = qa[None, :] + s[:, None] * (qb - qa)[None, :]
                if out_q:
                    out_q.extend(seg[1:])
                else:
                    out_q.extend(seg)
                total_dur += t_seg
            return dict(
                q_mot=[q.tolist() for q in out_q],
                dt_s=dt,
                duration_s=round(total_dur, 4),
                source="official_RebotArmEndPose_MIN_JERK_joint",
            )

        model, tcp_id = get_model(req["urdf"], req["T_link6_tcp"])

        if op == "ik_multi":
            targets = [np.asarray(T, dtype=np.float64) for T in req["targets"]]
            seeds = [np.asarray(s, dtype=np.float64) for s in req["seeds_mot"]]
            q_ref = np.asarray(req["q_ref_mot"], dtype=np.float64)
            pos_tol = float(req.get("pos_tol", 1.5e-3))
            rot_tol = float(req.get("rot_tol", 0.015))
            exact_tol = float(req.get("exact_tol", 1e-4))
            stop_first = bool(req.get("stop_first", False))
            use_retry = bool(req.get("use_retry", False))
            max_iter = int(req.get("max_iter", 200))

            data = model.createData()
            ik_params = SolveIKParams(max_iter=max_iter, tolerance=exact_tol, step_size=0.5, damping=1e-6)
            best = None
            best_fail = (1e9, 1e9)
            best_loose = None

            for Tc in targets:
                goal_se3 = pin.SE3(Tc)
                for sd in seeds:
                    q_init = pad_q(model, sd)
                    res = solve_ik(model, data, tcp_id, goal_se3, q_init, ik_params, controlled_joints=6)
                    q_sol = np.clip(np.asarray(res.q[:6], dtype=np.float64), model.lowerPositionLimit[:6], model.upperPositionLimit[:6])
                    q_chk = pad_q(model, q_sol)
                    T_fk = compute_fk(model, q_chk, "taskgeo_tcp")[2]
                    pe, re = pose_errors(T_fk, Tc)
                    if pe < pos_tol and re < rot_tol:
                        cost = float(np.linalg.norm(q_sol - q_ref)) + 2.0 * pe
                        if best is None or cost < best[0]:
                            best = (cost, q_sol, pe, re)
                        if stop_first:
                            return dict(ok_ik=True, q_mot=q_sol.tolist(), pos_err=pe, rot_err=re)
                    else:
                        if pe + 0.1 * re < best_fail[0] + 0.1 * best_fail[1]:
                            best_fail = (pe, re)
                        if pe < 0.008 and re < 0.08:
                            lcost = pe + 0.1 * re + 0.05 * float(np.linalg.norm(q_sol - q_ref))
                            if best_loose is None or lcost < best_loose[0]:
                                best_loose = (lcost, q_sol, pe, re)

                if best is None and use_retry and seeds:
                    res_r = solve_ik_with_retry(
                        model, data, tcp_id, goal_se3, pad_q(model, seeds[0]), params=ik_params, max_retries=4
                    )
                    q_sol = np.clip(np.asarray(res_r.q[:6], dtype=np.float64), model.lowerPositionLimit[:6], model.upperPositionLimit[:6])
                    T_fk = compute_fk(model, pad_q(model, q_sol), "taskgeo_tcp")[2]
                    pe, re = pose_errors(T_fk, Tc)
                    if pe < pos_tol and re < rot_tol:
                        cost = float(np.linalg.norm(q_sol - q_ref)) + 2.0 * pe
                        if best is None or cost < best[0]:
                            best = (cost, q_sol, pe, re)

            if best is not None:
                return dict(ok_ik=True, q_mot=best[1].tolist(), pos_err=best[2], rot_err=best[3])
            if best_loose is not None and bool(req.get("allow_loose", True)):
                return dict(ok_ik=True, q_mot=best_loose[1].tolist(), pos_err=best_loose[2], rot_err=best_loose[3])
            return dict(ok_ik=False, q_mot=None, pos_err=best_fail[0], rot_err=best_fail[1])

        if op == "cartesian":
            q_start = pad_q(model, req["q_start_mot"])
            T_goal = np.asarray(req["T_goal"], dtype=np.float64)
            dt = float(req.get("dt_s", 0.01))
            max_vel = float(req.get("max_vel", 0.3))
            req_dur = float(req.get("duration_s", 1.0))

            T_start_mat = compute_fk(model, q_start, "taskgeo_tcp")[2]
            T_start_se3 = pin.SE3(T_start_mat)
            dist = float(np.linalg.norm(T_goal[:3, 3] - T_start_mat[:3, 3]))
            rot_ang = float(np.linalg.norm(Rotation.from_matrix(T_goal[:3, :3] @ T_start_mat[:3, :3].T).as_rotvec()))
            v_lin = max(0.05, float(req.get("max_lin_vel", 0.10 * max(1.0, max_vel / 0.5))))
            v_rot = max(0.30, float(req.get("max_rot_vel", 0.60 * max(1.0, max_vel / 0.5))))
            # Official RebotArmEndPose.move_to_traj speed rule scaled with requested joint speed
            dur = max(req_dur, 0.15, dist / v_lin, rot_ang / v_rot)

            data = model.createData()
            ik_params = SolveIKParams(max_iter=200, tolerance=1e-4, step_size=0.5, damping=1e-6)
            goal_se3 = pin.SE3(T_goal)
            ik_res = solve_ik(model, data, tcp_id, goal_se3, q_start, ik_params, controlled_joints=6)
            if ik_res.success:
                q_end = pad_q(model, ik_res.q[:6])
                T_end_se3 = pin.SE3(compute_fk(model, q_end, "taskgeo_tcp")[2])
            else:
                T_end_se3 = goal_se3

            solved = None
            used_gain = 0.1
            used_tol = 1e-4
            # Tier 1: Exact official RebotArmEndPose.move_to_traj (null_gain=0.1, then fallback null_gain=0.0)
            for gain in (0.1, 0.0):
                out = run_clik(model, tcp_id, T_start_se3, T_end_se3, q_start, dur, dt, 1e-4, gain)
                if out is not None:
                    solved = out
                    used_gain = gain
                    used_tol = 1e-4
                    break

            # Tier 2: Best-effort official CLIK when backing out near workspace boundary (e.g. leave())
            if solved is None:
                cart = plan_cartesian_geodesic_trajectory(
                    T_start_se3, goal_se3, float(dur), TrajPlanParams(dt=float(dt), profile=TrajProfile.MIN_JERK)
                ).trajectory
                clik_loose = ClikIKParams(max_iter=80, tolerance=3e-3, damping=5e-3, step_size=0.35)
                pts_c = cart.points()
                q_list = []
                t_list = []
                q_prev = q_start.copy()
                for pt_c in pts_c:
                    sub = track_trajectory(model, tcp_id, CartesianTrajectory([pt_c]), q_prev, clik_loose, null_gain=0.0, controlled_joints=6)
                    if not sub:
                        break
                    q_cand = np.clip(np.asarray(sub[0].q[:6], dtype=np.float64), model.lowerPositionLimit[:6], model.upperPositionLimit[:6])
                    # Stop extending past workspace boundary if a single 10ms step tries to jump branches
                    if q_list and float(np.max(np.abs(q_cand - q_prev[:6]))) > 0.05:
                        q_cand = q_prev[:6].copy()
                    q_list.append(q_cand)
                    t_list.append(float(pt_c.time))
                    q_prev = pad_q(model, q_cand)
                if q_list:
                    solved = (np.asarray(q_list, dtype=np.float64), t_list)
                    used_gain = 0.0
                    used_tol = 3e-3

            if solved is None:
                raise ValueError("Official Cartesian geodesic + CLIK planner produced no trajectory")

            qout, times = solved
            # Stretch duration smoothly in Pinocchio if peak joint speed exceeds max_vel
            if max_vel > 1e-6 and len(qout) > 1:
                v_peak = float(np.max(np.abs(np.diff(qout, axis=0)))) / dt
                if v_peak > max_vel * 1.02:
                    dur_stretched = dur * (v_peak / max_vel)
                    out2 = run_clik(model, tcp_id, T_start_se3, T_end_se3, q_start, dur_stretched, dt, used_tol, used_gain)
                    if out2 is not None:
                        qout, times = out2
                        dur = dur_stretched
                    else:
                        # Exact MIN_JERK time-stretch interpolation fallback
                        n_new = max(2, int(math.ceil(dur_stretched / dt)))
                        t_old = np.linspace(0.0, 1.0, len(qout))
                        t_new = np.linspace(0.0, 1.0, n_new + 1)
                        qout = np.column_stack([np.interp(t_new, t_old, qout[:, j]) for j in range(6)])
                        dur = n_new * dt
                        times = (t_new * dur).tolist()

            return dict(
                q_mot=qout.tolist(),
                times_s=times,
                dt_s=dt,
                duration_s=round(float(dur), 4),
                null_gain=used_gain,
                ik_tolerance=used_tol,
                source="official_RebotArmEndPose_move_to_traj",
            )

        raise ValueError(f"Unknown official_planner op: {op!r}")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = {}
        try:
            req = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                res = handle(req)
            ans = dict(ok=True, result=res)
        except Exception as exc:  # noqa: BLE001
            ans = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
        if isinstance(req, dict) and "_req_id" in req:
            ans["_req_id"] = req["_req_id"]
        print(json.dumps(ans, allow_nan=False), flush=True)


def joint_bounds(cfg):
    """Joint interval common to the model and encoders, with no periodic wrapping."""
    sign = np.asarray(cfg.KIN_SIGN, float)
    zero = np.asarray(cfg.MOTOR_ZERO_RAD, float)
    limits = np.array(cfg.MOTOR_LIMITS_RAD, dtype=float, copy=True)
    # The folded J6 encoder zero is -pi. The driver rounds this end stop to -3.14.
    if sign[5] == -1 and abs(zero[5] + np.pi) < 1e-10 and abs(limits[5, 0] + 3.14) < 1e-10:
        limits[5, 0] = -np.pi
    kin = (limits - zero[:, None]) * sign[:, None]
    lo, hi = np.maximum(cfg.Q_LOWER, kin.min(1)), np.minimum(cfg.Q_UPPER, kin.max(1))
    if not np.isfinite([lo, hi]).all() or np.any(lo >= hi):
        raise ValueError("inconsistent motor and model calibration")
    return lo, hi


def motor_feasible(cfg, q_kin):
    q = np.asarray(q_kin, dtype=float)
    lo, hi = joint_bounds(cfg)
    return np.all((q >= lo - 1e-10) & (q <= hi + 1e-10), axis=-1)


class OfficialSeeedPlanner:
    """Client running in .venv-vlm that delegates all IK & trajectory generation to Seeed's official SDK."""

    def __init__(self, cfg, t_link6_tcp: np.ndarray):
        self.cfg = cfg
        self.urdf_path = str(Path(cfg.URDF_PATH).resolve())
        self.t_link6_tcp = np.asarray(t_link6_tcp, dtype=np.float64).tolist()
        self.kin_sign = np.asarray(getattr(cfg, "KIN_SIGN", [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]), dtype=np.float64)
        self.dt_s = float(getattr(cfg, "OFFICIAL_TRAJ_DT", 0.01))

        py_exe = Path(
            getattr(
                cfg,
                "OFFICIAL_MOTION_PYTHON",
                r"E:\reBot-DevArm-main\taskgeo_dual_windows\.venv-motion\python.exe",
            )
        )
        sdk_root = Path(
            getattr(
                cfg,
                "OFFICIAL_SDK_ROOT",
                r"E:\reBot-DevArm-main\taskgeo_dual_windows\references\reBotArm_control_py",
            )
        )
        if not py_exe.is_file():
            raise RuntimeError(f"Official Pinocchio Python environment not found: {py_exe}")
        if not sdk_root.is_dir():
            raise RuntimeError(f"Official Seeed reBotArm_control_py SDK not found: {sdk_root}")

        prefix = py_exe.parent
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["SEMCON_OFFICIAL_SDK_ROOT"] = str(sdk_root)
        env["PATH"] = os.pathsep.join(
            [str(prefix), str(prefix / "Library" / "bin"), str(prefix / "Scripts"), env.get("PATH", "")]
        )

        self._lock = threading.Lock()
        self._req_seq = 0
        self._responses: queue.Queue[str | None] = queue.Queue()

        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if os.name == "nt":
            flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

        self._proc = subprocess.Popen(
            [str(py_exe), "-B", "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            env=env,
            creationflags=flags,
        )

        def _reader():
            assert self._proc.stdout is not None
            for ln in self._proc.stdout:
                self._responses.put(ln)
            self._responses.put(None)

        self._reader_thread = threading.Thread(target=_reader, name="official_seeed_planner_rx", daemon=True)
        self._reader_thread.start()
        atexit.register(self.close)
        self.meta = self._request(dict(op="ping"), timeout=15.0)

    def kin_to_urdf(self, q_kin) -> np.ndarray:
        return np.asarray(q_kin, dtype=np.float64) / self.kin_sign

    def urdf_to_kin(self, q_mot) -> np.ndarray:
        return self.kin_sign * np.asarray(q_mot, dtype=np.float64)

    def _request(self, payload: dict, timeout: float = 20.0) -> dict:
        with self._lock:
            if self._proc.poll() is not None:
                raise RuntimeError("Official Seeed planner subprocess exited unexpectedly")
            self._req_seq += 1
            rid = self._req_seq
            wire = dict(payload, _req_id=rid)
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(wire, allow_nan=False) + "\n")
            self._proc.stdin.flush()
            deadline = time.perf_counter() + float(timeout)
            while True:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    raise TimeoutError(f"Official Seeed planner timed out on op={payload.get('op')}")
                try:
                    line = self._responses.get(timeout=min(0.05, rem))
                except queue.Empty:
                    continue
                if line is None:
                    raise RuntimeError("Official Seeed planner subprocess closed stdout")
                ans = json.loads(line)
                if ans.get("_req_id", rid) != rid:
                    continue
                if not ans.get("ok"):
                    raise RuntimeError(ans.get("error", "Official planner error"))
                return ans["result"]

    def solve_ik(
        self,
        targets_base: list[np.ndarray],
        seeds_kin: list[np.ndarray],
        q_ref_kin: np.ndarray,
        *,
        max_iters: int = 200,
        pos_tol: float = 1.5e-3,
        rot_tol: float = 0.015,
        stop_first: bool = False,
        use_retry: bool = False,
        allow_loose: bool = True,
    ) -> tuple[np.ndarray | None, float, float]:
        res = self._request(
            dict(
                op="ik_multi",
                urdf=self.urdf_path,
                T_link6_tcp=self.t_link6_tcp,
                targets=[np.asarray(T, float).tolist() for T in targets_base],
                seeds_mot=[self.kin_to_urdf(s).tolist() for s in seeds_kin if s is not None],
                q_ref_mot=self.kin_to_urdf(q_ref_kin).tolist(),
                max_iter=max(80, int(max_iters)),
                pos_tol=float(pos_tol),
                rot_tol=float(rot_tol),
                exact_tol=min(1e-4, float(pos_tol) * 0.5),
                stop_first=bool(stop_first),
                use_retry=bool(use_retry),
                allow_loose=bool(allow_loose),
            )
        )
        if not res["ok_ik"] or res["q_mot"] is None:
            return None, float(res["pos_err"]), float(res["rot_err"])
        q = self.urdf_to_kin(res["q_mot"])
        if not motor_feasible(self.cfg, q):
            return None, float("inf"), float("inf")
        return q, float(res["pos_err"]), float(res["rot_err"])

    def _checked_trajectory(self, result):
        q = self.urdf_to_kin(result["q_mot"])
        dt = float(result["dt_s"])
        if q.ndim != 2 or q.shape[1] != 6 or not len(q) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("invalid planner trajectory")
        lo, hi = joint_bounds(self.cfg)
        bad = np.argwhere(~((q >= lo - 1e-10) & (q <= hi + 1e-10)))
        if len(bad):
            i, j = bad[0]
            raise ValueError(f"calibrated limit at sample {i}, J{j+1}: {q[i,j]:.6f} rad "
                             f"outside [{lo[j]:.6f}, {hi[j]:.6f}]")
        return q, dt

    def plan_cartesian_traj(
        self,
        q_start_kin: np.ndarray,
        T_goal_base: np.ndarray,
        duration_s: float = 1.0,
        max_joint_vel: float | None = None,
    ) -> tuple[np.ndarray, float]:
        vmax = float(max_joint_vel if max_joint_vel is not None else getattr(self.cfg, "JOINT_SPEED_MAX", 0.3))
        scale = max(1.0, vmax / 0.5)
        res = self._request(
            dict(
                op="cartesian",
                urdf=self.urdf_path,
                T_link6_tcp=self.t_link6_tcp,
                q_start_mot=self.kin_to_urdf(q_start_kin).tolist(),
                T_goal=np.asarray(T_goal_base, float).tolist(),
                duration_s=float(duration_s),
                dt_s=self.dt_s,
                max_vel=vmax,
                max_lin_vel=0.10 * scale,
                max_rot_vel=0.60 * scale,
            )
        )
        return self._checked_trajectory(res)

    def plan_joint_waypoints_traj(
        self,
        qs_kin: list[np.ndarray],
        duration_s: float = 1.0,
        max_joint_vel: float | None = None,
    ) -> tuple[np.ndarray, float]:
        vmax = float(max_joint_vel if max_joint_vel is not None else getattr(self.cfg, "JOINT_SPEED_MAX", 0.3))
        res = self._request(
            dict(
                op="joint_waypoints",
                qs_mot=[self.kin_to_urdf(q).tolist() for q in qs_kin],
                duration_s=float(duration_s),
                dt_s=self.dt_s,
                max_vel=vmax,
            )
        )
        return self._checked_trajectory(res)

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        if proc is not None:
            for st in (proc.stdin, proc.stdout):
                if st is not None and not st.closed:
                    try:
                        st.close()
                    except Exception:  # noqa: BLE001
                        pass


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()
