"""Front RGB-D feedback for one real B601 approach. No background arm commands."""

from __future__ import annotations

import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from ..arm import SerialArm
from ..motion import MotionPlanner
from ..state import Frame, inverse, moved, rigid
from .tracker import RigidTracker, TrackerConfig

clock = time.monotonic


class Stopped(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Stopped(reason)


def start_from_obs(ex, beat, obs):
    """Use the actual front image used by the Brain, never a hand-picked box."""
    valid = obs.valid
    m = np.zeros_like(valid, dtype=bool)
    m[valid] = cKDTree(beat.obj).query(obs.Pw[valid], distance_upper_bound=0.004)[0] < 0.004
    require(m.sum() >= 50, "not enough valid target pixels")
    K = obs.K
    path = ex.out / "follow_seed.npz"
    np.savez(
        path,
        rgb=obs.rgb,
        depth=obs.depth,
        mask=m,
        K=[[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]],
    )
    answer = ex.call(cmd="follow_begin")
    require(answer.get("ok"), answer.get("error", "follow_begin failed"))


def approach(ex, beat, chosen, path, env, obj, width, jaw, force):
    r = ex.call(
        cmd="follow_grasp",
        target=chosen["T_con"],
        pre=chosen["T_pre"],
        path=path,
        env=env,
        obj=ex.world(obj),
        width=float(width),
        jaw=jaw,
        force=force,
        grip=beat.touch["grip_n"],
        cap=beat.touch["max_n"],
        off=[(n, np.asarray(x).tolist()) for n, x in beat.stay_off],
        leave=[(n, np.asarray(x).tolist()) for n, x in beat.leave],
    )
    require(r.get("ok"), r.get("error", "follow_grasp failed"))
    return r


class Stream:
    """Single camera owner. Track continuously even while the main thread plans or holds."""

    def __init__(self, s, masks, tracker_cfg: TrackerConfig | None = None, *, stream_timeout_s: float = 2.0, model=None, wrist_handoff: bool = False):
        self.s, self.stop = s, threading.Event()
        self.model = model
        self.wrist_handoff = bool(wrist_handoff)
        self.error, self.latest = None, None
        self.cv = threading.Condition()
        self._last_seq = -1
        self._last_wrist_seq = -1
        self.stream_timeout_s = max(0.55, float(stream_timeout_s))
        self.wrist_cam = s.cams.get("wrist") if hasattr(s, "cams") else None
        self.K_wrist = np.asarray(self.wrist_cam.intrinsics(), dtype=np.float64) if self.wrist_cam is not None else None
        with np.load(s.out_dir / "follow_seed.npz", allow_pickle=False) as a:
            self.K = a["K"]
            require(np.allclose(self.K, s.cams["front"].intrinsics()), "front intrinsics changed")
            self.shape = a["depth"].shape
            seed = Frame(a["rgb"], a["depth"], self.K, rigid(s.T_front), s.front_stamp)
            self.tracker = RigidTracker(masks, config=tracker_cfg or TrackerConfig())
            self.tracker.start(seed, a["mask"])
        self.initial = inverse(self.tracker.sight.T)
        self.thread = threading.Thread(target=self.run, name="target-rgbd", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)
        require(not self.thread.is_alive(), "front camera did not stop")

    def _read_next_frame(self):
        """Acquire the next freshly arrived front RGB-D frame (~33 ms) without read_rgbd()'s 2-frame static settle penalty."""
        cam = self.s.cams["front"]
        if hasattr(cam, "latest_rgbd_with_seq"):
            deadline = clock() + 2.0
            while not self.stop.is_set():
                snap = cam.latest_rgbd_with_seq()
                if snap is not None:
                    rgb, depth, seq, recv_t = snap
                    if seq > self._last_seq:
                        self._last_seq = int(seq)
                        stamp = float(recv_t) if (recv_t is not None and math.isfinite(recv_t)) else clock()
                        return stamp, rgb, depth
                if clock() >= deadline:
                    raise TimeoutError("front camera stream timed out waiting for next frame")
                time.sleep(0.004)
            return None
        t = clock()
        rgb, depth = cam.read_rgbd()
        return t, rgb, depth

    def _try_wrist_frame(self):
        """Non-blocking acquisition of the live wrist D405 RGB-D frame + calibrated base-frame pose T_base_wrist."""
        cam = self.wrist_cam
        s = self.s
        if cam is None or self.K_wrist is None or getattr(s, "T_tcp_wrist", None) is None:
            return None
        try:
            q_now = s.q()
            if hasattr(cam, "latest_rgbd_with_seq"):
                snap = cam.latest_rgbd_with_seq()
                if snap is None:
                    return None
                rgb, depth, seq, recv_t = snap
                stamp = float(recv_t) if (recv_t is not None and math.isfinite(recv_t)) else clock()
                if clock() - stamp > 0.50:
                    return None
            else:
                stamp = clock()
                rgb, depth = cam.read_rgbd()
            rgb = np.asarray(rgb).copy()
            depth = np.asarray(depth, np.float32).copy()
            depth[~np.isfinite(depth) | (depth < 0.06) | (depth > 0.85)] = 0.0
            if self.model is not None:
                T_tcp = self.model.fk(q_now)
            elif hasattr(s, "tcp_w"):
                T_tcp = s.tcp_w()
            else:
                return None
            T_bw = rigid(np.asarray(T_tcp, float) @ np.asarray(s.T_tcp_wrist, float))
            step_w = 4
            Kw = self.K_wrist.copy()
            Kw[:2] /= step_w
            dw = depth[::step_w, ::step_w]
            try:
                self_w = s.self_mask(dw, Kw, T_bw, margin_m=0.004, include_cable=False)
            except TypeError:
                self_w = s.self_mask(dw, Kw, T_bw, margin_m=0.004)
            rob_w = np.repeat(np.repeat(self_w, step_w, 0), step_w, 1)[: depth.shape[0], : depth.shape[1]]
            return stamp, Frame(rgb, depth, self.K_wrist, T_bw, stamp, rob_w)
        except Exception:  # noqa: BLE001
            return None

    def run(self):
        s = self.s
        try:
            while not self.stop.is_set():
                got = self._read_next_frame()
                if got is None:
                    break
                t, rgb, depth = got
                rgb, depth = np.asarray(rgb).copy(), np.asarray(depth, np.float32).copy()
                require(
                    depth.shape == self.shape and rgb.shape == (*self.shape, 3), "front resolution changed"
                )
                depth[~np.isfinite(depth) | (depth < 0.15) | (depth > 2.2)] = 0
                # Project calibrated robot hulls at reduced resolution (::6 -> ~2.5 mm/px) for fast self-mask & live obstacle cloud.
                step_px = 6
                K = self.K.copy()
                K[:2] /= step_px
                d = depth[::step_px, ::step_px]
                # Keep only a tight robot margin so target points between open pads are retained.
                self_pixels = s.self_mask(d, K, s.T_front, margin_m=0.004)
                robot = np.repeat(np.repeat(self_pixels, step_px, 0), step_px, 1)[: depth.shape[0], : depth.shape[1]]
                track = self.tracker.update(Frame(rgb, depth, self.K, s.T_front, t, robot))
                if isinstance(track.info, dict):
                    track.info.setdefault("view", "front")
                front_rob_frac = float((track.info or {}).get("rob_frac", 0.0))
                # Dual-view handoff: when the arm approaches and begins occluding third-person front D435i
                # (or whenever front loses sight), immediately engage wrist D405 using the SAME global object pose.
                if self.wrist_handoff and self.wrist_cam is not None and (not track.visible or front_rob_frac >= 0.25):
                    w_got = self._try_wrist_frame()
                    if w_got is not None:
                        t_w, w_frame = w_got
                        w_track = self.tracker.update_aux(w_frame, source="wrist")
                        if w_track is not None and w_track.visible:
                            track = w_track
                            t = max(t, t_w)
                elif track.visible and front_rob_frac < 0.12 and hasattr(self.tracker, "reset_aux"):
                    self.tracker.reset_aux()
                v, u = np.nonzero((d > 0) & ~self_pixels)
                z = d[v, u]
                pts = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
                pts = pts @ s.T_front[:3, :3].T + s.T_front[:3, 3]
                pts = pts[pts[:, 2] > s.table_z + 0.014]
                if len(pts) > 2500:
                    pts = pts[:: max(1, len(pts) // 2500)]
                with self.cv:
                    self.latest = (t, track, track.state.T_O @ self.initial, pts)
                    self.cv.notify_all()
        except Exception as e:
            with self.cv:
                self.error = str(e) or type(e).__name__
                self.cv.notify_all()

    def next(self, after):
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.error or (self.latest and self.latest[0] > after), timeout=self.stream_timeout_s
            ):
                raise Stopped("camera timeout")
            require(not self.error, self.error)
            return self.latest


class LiveApproach:
    """Keep the V3-selected grasp, calibrated model, original limits and force checks."""

    def __init__(self, cfg, model, dt):
        from .masks import Sam2Track, Sam2Weights

        self.weights = Sam2Weights()
        # Warm up Sam2Track CUDA kernels once at boot so step-1 follow_begin locks on in <0.2s instead of ~6s.
        try:
            _w_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
            _w_mask = np.zeros((128, 128), dtype=bool)
            _w_mask[44:84, 44:84] = True
            _wt = Sam2Track(self.weights, _w_rgb, _w_mask)
            _wt(_w_rgb)
            del _wt
        except Exception:  # noqa: BLE001
            pass
        self.masks = lambda rgb, mask: Sam2Track(self.weights, rgb, mask)
        self.model, self.dt = model, dt
        self.speed = min(float(getattr(cfg, "ONLINE_FOLLOW_SPEED_MAX", 0.50)), float(cfg.JOINT_SPEED_MAX))
        require(0 < self.speed <= 0.65, "invalid joint speed")
        limits = SerialArm.load("b601", q_lo=model.q_lo, q_hi=model.q_hi, tool=model.T_tool)
        limits.v[:] = self.speed * 0.85
        limits.a[:] = min(4.0, max(2.0, float(getattr(cfg, "JOINT_ACCEL_MAX", 4.0))))
        limits.j[:] = min(20.0, max(10.0, float(getattr(cfg, "JOINT_JERK_MAX", 20.0))))
        self.planner = MotionPlanner(limits)
        self.ttl = float(getattr(cfg, "ONLINE_FOLLOW_TTL_S", 0.80))
        self.stream_timeout_s = float(getattr(cfg, "ONLINE_FOLLOW_STREAM_TIMEOUT_S", 2.0))
        self.tracker_cfg = TrackerConfig(
            whole_share=float(getattr(cfg, "ONLINE_FOLLOW_WHOLE_SHARE", 0.50)),
            unexplained=float(getattr(cfg, "ONLINE_FOLLOW_UNEXPLAINED", 0.28)),
            alike=float(getattr(cfg, "ONLINE_FOLLOW_ALIKE", 0.15)),
            tilt_deg=float(getattr(cfg, "ONLINE_FOLLOW_TILT_DEG", 75.0)),
            fit_rms=float(getattr(cfg, "ONLINE_FOLLOW_FIT_RMS", 0.008)),
            depth_tol=float(getattr(cfg, "ONLINE_FOLLOW_DEPTH_TOL", 0.016)),
            near_tol=float(getattr(cfg, "ONLINE_FOLLOW_NEAR_TOL", 0.010)),
            confirm=int(getattr(cfg, "ONLINE_FOLLOW_BAD_CONFIRM", 4)),
            void_on_unsure=False,
            void_on_tilt=False,
            ignore_robot_occlusion=True,
        )
        self.stream = None
        self.cfg = cfg

    def _cfg_float(self, name: str, default: float) -> float:
        cfg = getattr(self, "cfg", None)
        return float(getattr(cfg, name, default)) if cfg is not None else float(default)

    def _dispatch_smooth_step(self, s, m, point: np.ndarray) -> None:
        """Dispatch one bounded dt Ruckig step smoothly (100 Hz sub-updates on real 500 Hz MIT hardware, _step_ctrl on mock)."""
        use_substep = (
            not getattr(s, "dry_run", False)
            and hasattr(s, "arm")
            and hasattr(s.arm, "start_trajectory")
            and hasattr(s, "_after_step")
        )
        if not use_substep:
            s._step_ctrl(point, s.grip_cmd, record=False)
            return
        n_sub = 5
        dt_sub = self.dt / n_sub
        t0 = clock()
        for k in range(1, n_sub + 1):
            if hasattr(s, "_interrupted") and s._interrupted():
                raise Stopped("interrupted by user")
            sub_q = np.clip(m.at(k * dt_sub)[0], self.model.q_lo, self.model.q_hi) if k < n_sub else point
            with s.hw:
                s.q_cmd = sub_q.copy()
                s.q_target = sub_q.copy()
                s._send(sub_q)
            due = t0 + k * dt_sub
            rem = due - clock()
            if rem > 0:
                time.sleep(rem)
            s._tick_t = clock()
            s._after_step()
            if s._arm_blocked() or s._aborted():
                break
        s.step_s = max(self.dt, clock() - t0)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def begin(self, s):
        self.close()
        self.stream = Stream(
            s,
            self.masks,
            tracker_cfg=getattr(self, "tracker_cfg", None),
            stream_timeout_s=getattr(self, "stream_timeout_s", 2.0),
            model=self.model,
            wrist_handoff=bool(getattr(self.cfg, "ONLINE_FOLLOW_WRIST_HANDOFF", False)) if getattr(self, "cfg", None) is not None else False,
        )
        return dict(ok=True)

    def _check_motor_faults(self, s) -> None:
        arm = getattr(s, "arm", None)
        if arm is None or not hasattr(arm, "motor_faults"):
            return
        faults = arm.motor_faults()
        if faults:
            desc = ", ".join(
                f"J{int(f.get('joint', 0))}(fault={f.get('fault_code', 0)}, raw=0x{int(f.get('fault_raw', 0)):08X}: {f.get('detail', '')})"
                for f in faults
            )
            raise Stopped(f"motor fault: {desc}")

    def hold(self, s):
        with s.hw:
            q = s.q()
            require(np.isfinite(q).all(), "invalid measured joints")
            s.q_cmd = s.q_target = q.copy()
            s._send(q)
        self.v = np.zeros_like(q)
        self.a = np.zeros_like(q)
        self._stall_since = [None] * len(q)
        self._stall_q0 = [0.0] * len(q)
        self._stall_frames = [0] * len(q)

    def execute(self, s, **args):
        require(self.stream is not None, "missing active tracking session")
        try:
            with (s.out_dir / "follow.jsonl").open("a", buffering=1) as f:
                return self.loop(s, f, **args)
        except Exception as e:
            self.hold(s)
            return dict(ok=False, error=f"online approach stopped: {e}")
        finally:
            self.close()

    def loop(self, s, f, target, pre, path, env, obj, width, jaw, force, grip, cap, off, leave):
        from semcon.v3.executor import Constraints

        constraint = Constraints(SimpleNamespace(stay_off=off, leave=[(n, np.asarray(P)) for n, P in leave]))
        T, B, X = rigid(target), rigid(pre), np.asarray(obj, float)
        require(X.ndim == 2 and X.shape[1] == 3 and len(X) >= 8 and np.isfinite(X).all(), "bad target cloud")
        require(
            0 < width < jaw <= 0.090 and 0 < force and 0 < grip <= cap,
            f"invalid grasp (w={width:.4f}m, jaw={jaw:.4f}m)",
        )
        require(len(path) >= 2, "empty approach path")
        require(
            np.linalg.norm(self.model.fk(np.asarray(path[-1]))[:3, 3] - B[:3, 3]) < 0.01, "pregrasp mismatch"
        )
        pre_q = np.asarray(path[-1], float)
        approach_axis = B[:3, 3] - T[:3, 3]
        offset = float(np.linalg.norm(approach_axis))
        require(offset > 0.02, "bad pregrasp")
        approach_axis /= offset
        via = [np.asarray(x, float) for x in path[1:-1]]
        fixed = np.asarray(env, float).reshape(-1, 3)
        fixed = fixed[fixed[:, 2] > s.table_z + 0.014]
        s._arm_reset()
        self.hold(s)
        deadline_s = self._cfg_float("ONLINE_FOLLOW_DEADLINE_S", 90.0) if getattr(self, "cfg", None) is not None else 45.0
        last, deadline, missing = clock(), clock() + deadline_s, None
        phase, stable, frames, replans = "pre", 0, 0, 0
        Dprev, moved_from = None, np.eye(4)
        q_margin = self._cfg_float("ONLINE_FOLLOW_Q_MARGIN_RAD", 0.08)
        jaw_tol = self._cfg_float("ONLINE_FOLLOW_JAW_TOL_M", 0.025)
        lag_tol = self._cfg_float("ONLINE_FOLLOW_LAG_RAD", 0.45)
        pre_tol = self._cfg_float("ONLINE_FOLLOW_PRE_TOL_M", 0.018)
        close_pos_tol = self._cfg_float("ONLINE_FOLLOW_CLOSE_POS_TOL_M", 0.012)
        close_rot_tol = self._cfg_float("ONLINE_FOLLOW_CLOSE_ROT_TOL", 0.25 if getattr(self, "cfg", None) is not None else 0.06)
        close_delta_tol = self._cfg_float("ONLINE_FOLLOW_CLOSE_DELTA_M", 0.010 if getattr(self, "cfg", None) is not None else 0.006)
        close_speed_tol = self._cfg_float("ONLINE_FOLLOW_CLOSE_SPEED_MPS", 0.09 if getattr(self, "cfg", None) is not None else 0.05)
        col_tol_mm = self._cfg_float("ONLINE_FOLLOW_COL_MM", 5.0)
        force_tol = max(float(force), 20.0) if getattr(self, "cfg", None) is not None else float(force)
        eps_max = self._cfg_float("ONLINE_FOLLOW_MAX_EPS_M", 0.018)
        max_range = self._cfg_float("ONLINE_FOLLOW_MAX_RANGE_M", 0.35) if getattr(self, "cfg", None) is not None else 0.15
        max_step_jump = self._cfg_float("ONLINE_FOLLOW_MAX_STEP_JUMP_M", 0.10)
        max_reacquire_jump = self._cfg_float("ONLINE_FOLLOW_REACQUIRE_JUMP_M", 0.25)
        missing_timeout = self._cfg_float("ONLINE_FOLLOW_OCCLUSION_S", 8.0) if getattr(self, "cfg", None) is not None else 1.5
        jaw_eff = min(float(jaw), float(getattr(s, "width_limit", jaw)))
        last_good_goal, last_good_D, last_good_t = None, None, -1e9
        last_good_delta, last_good_w, last_good_tree = math.inf, math.inf, None
        self_occ_frames = 0
        while clock() < deadline:
            if hasattr(s, "_interrupted") and s._interrupted():
                raise Stopped("interrupted by user")
            stamp, track, D, cloud = self.stream.next(last)
            frames += 1
            now, last = clock(), stamp
            require(track.status != "invalidated_tilt", "identity/tilt invalidated")
            tinfo = getattr(track, "info", None) or {}
            ok = track.visible and 0 <= now - stamp <= self.ttl and track.state.eps0 <= eps_max
            if not ok:
                # If the gripper has already arrived around a small steady object and ONLY our own fingers now cover
                # it from the front camera (rob_occluded=True, no external hand), complete closure instead of timing out.
                if (
                    phase == "in"
                    and track.status == "occluded"
                    and bool(tinfo.get("rob_occluded", False))
                    and last_good_goal is not None
                    and (now - last_good_t) <= 2.0
                    and last_good_delta < close_delta_tol
                    and last_good_w < close_speed_tol
                ):
                    self._check_motor_faults(s)
                    q_occ, gap_occ = s.q(), s.gripper_width()
                    tcp_occ = self.model.fk(q_occ)
                    err_occ = float(np.linalg.norm(tcp_occ[:3, 3] - last_good_goal[:3, 3]))
                    rot_occ = float(np.linalg.norm(tcp_occ[:3, :3] - last_good_goal[:3, :3]))
                    if err_occ < close_pos_tol and rot_occ < close_rot_tol:
                        self.hold(s)
                        self_occ_frames += 1
                        print(
                            json.dumps(dict(
                                frame=frames, phase="self_occ_close", status=track.status,
                                err_mm=round(err_occ * 1000, 2), rot=round(rot_occ, 3),
                                rob_frac=tinfo.get("rob_frac"), count=self_occ_frames,
                            )),
                            file=f,
                        )
                        if self_occ_frames >= 2:
                            require(
                                s.pure.pc_collision_mm(q_occ, gap_occ, last_good_tree, check_fingers=False) <= col_tol_mm + 4.0,
                                "closing clearance",
                            )
                            require(not s._arm_blocked() and s.tactile()["tip_total_n"] < force_tol, "force at closure")
                            if hasattr(s, "_interrupted") and s._interrupted():
                                raise Stopped("interrupted by user")
                            g = s.squeeze(grip, cap)
                            return dict(
                                ok=True,
                                squeeze=g,
                                delta=last_good_D.tolist(),
                                frames=frames,
                                updates=replans,
                                tcp=tcp_occ.tolist(),
                                goal=last_good_goal.tolist(),
                                shift_mm=round(moved(last_good_D, np.eye(4), X) * 1000, 2),
                                closed_under_self_occlusion=True,
                            )
                        continue
                self_occ_frames = 0
                self.hold(s)
                stable = 0
                missing = now if missing is None else missing
                if hasattr(s, "_live_track_msg"):
                    s._live_track_msg = f"hold ({track.status}, age={now - stamp:.2f}s)"
                print(
                    json.dumps(dict(
                        frame=frames, phase="hold", status=track.status, age=now - stamp,
                        eps_mm=round(float(track.state.eps0) * 1000, 2),
                        rms_mm=round(float(tinfo.get("rms_mm", -1)), 2) if "rms_mm" in tinfo else None,
                        match=round(float(tinfo.get("match", -1)), 2) if "match" in tinfo else None,
                        rob_frac=tinfo.get("rob_frac"),
                        rob_occluded=tinfo.get("rob_occluded"),
                    )),
                    file=f,
                )
                require(now - missing < missing_timeout, "lost or stale target")
                continue
            self_occ_frames = 0
            require(moved(D, np.eye(4), X) < max_range, "target left local tracking range")
            delta = moved(D, Dprev, X) if Dprev is not None else math.inf
            jump_cap = max_reacquire_jump if missing is not None else max_step_jump
            require(Dprev is None or delta < jump_cap, "target jumped")
            Dprev = D
            if moved(D, moved_from, X) > 0.002:
                replans += 1
                moved_from = D
            if missing is not None:
                missing = None
                self.hold(s)
                continue
            goal = D @ T
            local = goal.copy()
            local[2, 3] -= s.table_z
            require(constraint(local, width)[0], "V3 keep-clear constraint")
            self._check_motor_faults(s)
            q, gap = s.q(), s.gripper_width()
            require(
                np.isfinite(q).all()
                and (q >= self.model.q_lo - q_margin).all()
                and (q <= self.model.q_hi + q_margin).all(),
                "joint state",
            )
            require(abs(gap - jaw_eff) < jaw_tol and gap >= width, "jaw not open")
            cur_lag = float(np.max(abs(q - s.q_cmd)))
            require(cur_lag < lag_tol, f"arm not following (lag={cur_lag:.3f}rad)")
            tcp = self.model.fk(q)
            err = np.linalg.norm(tcp[:3, 3] - goal[:3, 3])
            rotation = np.linalg.norm(tcp[:3, :3] - goal[:3, :3])
            shift_mm = round(moved(D, np.eye(4), X) * 1000, 2)
            active_view = str(tinfo.get("view", "front"))
            view_zh = "腕部接管" if active_view == "wrist" else "前置"
            view_tag = "WRIST" if active_view == "wrist" else "FRONT"
            if hasattr(s, "_live_phase"):
                s._live_phase = f"SAM2 6-DOF 实时跟抓 ({phase} · {view_zh})"
            if hasattr(s, "_live_track_msg"):
                s._live_track_msg = f"[{view_tag}] err={err * 1000:.1f}mm shift={shift_mm:.1f}mm upd={replans}"
            if hasattr(s, "set_grasp_overlay"):
                try:
                    s.set_grasp_overlay(
                        T_con=goal,
                        T_pre=D @ B,
                        open_w=gap,
                        label=f"FOLLOW {phase} [{view_tag}] {shift_mm:.0f}mm",
                        kind="grasp",
                        tracked=(replans > 0),
                    )
                except Exception:  # noqa: BLE001
                    pass
            require(not s._arm_blocked() and s.tactile()["tip_total_n"] < force_tol, "unexpected force")
            if via and np.max(abs(q - via[0])) < 0.08:
                via.pop(0)
            if not via and phase == "pre" and np.linalg.norm(tcp[:3, 3] - (D @ B)[:3, 3]) < pre_tol:
                phase = "in"
            if phase == "in":
                rel_local = goal[:3, :3].T @ (tcp[:3, 3] - goal[:3, 3])
                side = float(np.linalg.norm(rel_local[:2]))
                if side >= max(0.012, (gap - width) * 0.5):
                    # Target shifted sideways relative to open fingers: step back to pre-grasp tracking instead of aborting.
                    phase = "pre"
            live = X @ D[:3, :3].T + D[:3, 3]
            if len(cloud):
                cloud = cloud[cKDTree(live).query(cloud, distance_upper_bound=0.008)[0] > 0.008]
            obstacles = np.vstack([fixed, cloud] + ([live] if phase == "pre" else []))
            tree = cKDTree(obstacles) if len(obstacles) else None
            w_cur = float(getattr(track.state, "w", 0.0))
            last_good_goal, last_good_D, last_good_t = goal.copy(), D.copy(), now
            last_good_delta, last_good_w, last_good_tree = float(delta), w_cur, tree
            print(
                json.dumps(
                    dict(
                        frame=frames,
                        phase=phase,
                        capture_monotonic=stamp,
                        age=now - stamp,
                        goal=goal[:3, 3].tolist(),
                        tcp=tcp[:3, 3].tolist(),
                        q=[round(float(x), 4) for x in q],
                        q_cmd=[round(float(x), 4) for x in np.asarray(s.q_cmd, float)],
                        lag_rad=round(cur_lag, 4),
                        err_mm=round(err * 1000, 2),
                        rot=round(float(rotation), 3),
                        delta_mm=round(float(delta) * 1000, 2) if math.isfinite(delta) else None,
                        w_mps=round(w_cur, 4),
                        rob_frac=tinfo.get("rob_frac"),
                        view=active_view,
                        updates=replans,
                    )
                ),
                file=f,
            )
            if phase == "in" and err < close_pos_tol and rotation < close_rot_tol:
                self.hold(s)
                stable = stable + 1 if delta < close_delta_tol and w_cur < close_speed_tol else 0
                if stable >= 2:
                    if clock() - stamp > self.ttl:
                        now_c = clock()
                        missing = now_c if missing is None else missing
                        require(now_c - missing < missing_timeout, "lost or stale target")
                        continue
                    require(
                        s.pure.pc_collision_mm(q, gap, tree, check_fingers=False) <= col_tol_mm + 4.0, "closing clearance"
                    )
                    require(not s._arm_blocked() and s.tactile()["tip_total_n"] < force_tol, "force at closure")
                    if clock() - stamp > self.ttl:
                        now_c = clock()
                        missing = now_c if missing is None else missing
                        require(now_c - missing < missing_timeout, "lost or stale target")
                        continue
                    if hasattr(s, "_interrupted") and s._interrupted():
                        raise Stopped("interrupted by user")
                    g = s.squeeze(grip, cap)
                    return dict(
                        ok=True,
                        squeeze=g,
                        delta=D.tolist(),
                        frames=frames,
                        updates=replans,
                        tcp=tcp.tolist(),
                        goal=goal.tolist(),
                        shift_mm=shift_mm,
                    )
                continue
            stable = 0
            if via:
                dest = via[0]
            else:
                seed = pre_q if phase == "pre" else q
                # The contact is fixed in object coordinates. Standoff is a free
                # variable: a translated/tilted pregrasp can approach workspace edges.
                found_ik = False
                half_turn = np.diag([-1.0, -1.0, 1.0, 1.0])
                max_dq = 0.85 if phase == "pre" else 1.0
                while True:
                    requested = D @ B if phase == "pre" else goal
                    dest = None
                    for cand_pose in (requested, requested @ half_turn):
                        d_try = s.solve_ik(cand_pose, q_seed=seed, multi_seed=False)[0]
                        if d_try is not None and np.max(abs(d_try - seed)) < max_dq:
                            fk = self.model.fk(d_try)
                            if (
                                np.linalg.norm(fk[:3, 3] - cand_pose[:3, 3]) <= 0.0025
                                and np.linalg.norm(fk[:3, :3] - cand_pose[:3, :3]) <= 0.04
                            ):
                                dest = d_try
                                break
                    if dest is not None:
                        found_ik = True
                        break
                    if not (phase == "pre" and offset > 0.04001):
                        break
                    offset = max(0.04, offset - 0.005)
                    B[:3, 3] = T[:3, 3] + approach_axis * offset
                    print(json.dumps(dict(frame=frames, phase="adjust_pre", offset=offset)), file=f)
                if not found_ik:
                    # Hold smoothly while target is temporarily tilted/shifted outside continuous IK instead of instantly dropping.
                    self.hold(s)
                    now_ik = clock()
                    missing = now_ik if missing is None else missing
                    if hasattr(s, "_live_track_msg"):
                        s._live_track_msg = "hold (等待目标回到可达姿态)"
                    print(json.dumps(dict(frame=frames, phase="hold", reason="no_ik")), file=f)
                    require(now_ik - missing < missing_timeout, "no continuous IK")
                    continue
                if phase == "pre":
                    pre_q = dest
            # Per-joint unresponsive / stall guard: catches a dead/fault-locked joint even when q_anchor bounds lead
            for j in range(len(q)):
                diff_dest = float(dest[j] - q[j])
                pull_cmd = float(s.q_cmd[j] - q[j]) * (1.0 if diff_dest >= 0.0 else -1.0)
                if abs(diff_dest) > 0.18 and pull_cmd > 0.04:
                    if self._stall_since[j] is None:
                        self._stall_since[j] = now
                        self._stall_q0[j] = float(q[j])
                        self._stall_frames[j] = 1
                    else:
                        prog = (float(q[j]) - self._stall_q0[j]) * (1.0 if diff_dest >= 0.0 else -1.0)
                        if prog >= 0.015:
                            self._stall_since[j] = now
                            self._stall_q0[j] = float(q[j])
                            self._stall_frames[j] = 1
                        else:
                            self._stall_frames[j] += 1
                            if self._stall_frames[j] >= 6 and (now - self._stall_since[j]) >= 1.0:
                                raise Stopped(
                                    f"J{j + 1} not responding (meas={q[j]:+.3f}rad, cmd={float(s.q_cmd[j]):+.3f}rad, dest={float(dest[j]):+.3f}rad)"
                                )
                else:
                    self._stall_since[j] = None
                    self._stall_frames[j] = 0
            # Execute one bounded Ruckig step from a smoothly anchored command state:
            # keep small gravity-sag lead over measured q, but cap lead at +-0.10 rad so s.q_cmd never runs away under MIT damping.
            q_anchor = q + np.clip(np.asarray(s.q_cmd, float) - q, -0.10, 0.10)
            q_start = np.clip(q_anchor, self.model.q_lo + 1e-4, self.model.q_hi - 1e-4)
            m = self.planner.to([q_start, self.v, self.a], dest)
            require(m is not None, "trajectory infeasible")
            point, v, acc = m.at(self.dt)
            require(
                np.isfinite(point).all()
                and (point >= self.model.q_lo).all()
                and (point <= self.model.q_hi).all(),
                "limits",
            )
            require(np.max(abs(point - q_start)) <= self.speed * self.dt + 0.005, "step limit")
            pen = s.pure.segment_collision_mm(
                q, point, gap, tree, check_fingers=(phase == "pre"), step_rad=0.005, early_stop_mm=col_tol_mm
            )
            if not (np.isfinite(pen) and pen <= col_tol_mm):
                # Hold in place if a transient obstacle (e.g. pusher/tilted edge) temporarily blocks the step.
                self.hold(s)
                now_col = clock()
                missing = now_col if missing is None else missing
                if hasattr(s, "_live_track_msg"):
                    s._live_track_msg = "hold (局部障碍等待让开)"
                print(json.dumps(dict(frame=frames, phase="hold", reason="collision", pen_mm=round(float(pen), 2) if np.isfinite(pen) else None)), file=f)
                require(now_col - missing < missing_timeout, "blocked approach")
                continue
            now_disp = clock()
            if now_disp - stamp > self.ttl:
                # Never dispatch a stale step, but hold and wait for the next fresh frame instead of aborting on one OS hiccup.
                self.hold(s)
                missing = now_disp if missing is None else missing
                if hasattr(s, "_live_track_msg"):
                    s._live_track_msg = f"hold (stale {now_disp - stamp:.2f}s)"
                print(json.dumps(dict(frame=frames, phase="hold", reason="stale", age=round(now_disp - stamp, 3))), file=f)
                require(now_disp - missing < missing_timeout, "lost or stale target")
                continue
            self._dispatch_smooth_step(s, m, point)
            self._check_motor_faults(s)
            require(not s._arm_blocked() and not s._aborted(), "arm stopped")
            self.v, self.a = v, acc
        raise Stopped("approach deadline")
