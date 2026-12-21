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
from .recovery import Reacquired, StableTarget, can_reseed
from .route import LiveRoute
from .tracker import RigidTracker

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
        allow_reseed=can_reseed(beat),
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
    if r.get("event") == "reacquired":
        raise Reacquired(r)
    require(r.get("ok"), r.get("error", "follow_grasp failed"))
    return r


class Stream:
    """Single camera owner. Track continuously even while the main thread plans or holds."""

    def __init__(self, s, masks):
        self.s, self.stop = s, threading.Event()
        self.error, self.latest = None, None
        self.cv = threading.Condition()
        with np.load(s.out_dir / "follow_seed.npz", allow_pickle=False) as a:
            self.K = a["K"]
            require(np.allclose(self.K, s.cams["front"].intrinsics()), "front intrinsics changed")
            self.shape = a["depth"].shape
            seed = Frame(a["rgb"], a["depth"], self.K, rigid(s.T_front), s.front_stamp)
            self.tracker = RigidTracker(masks)
            self.tracker.start(seed, a["mask"])
            self.gate = StableTarget(seed, a["mask"], self.tracker, s.table_z)
        self.request = threading.Event()
        self.result = self.reason = self.unseen = None
        self.deadline = None
        self.initial = inverse(self.tracker.sight.T)
        self.thread = threading.Thread(target=self.run, name="target-rgbd", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)
        require(not self.thread.is_alive(), "front camera did not stop")

    def run(self):
        s = self.s
        try:
            while not self.stop.is_set():
                t = clock()
                rgb, depth = s.cams["front"].read_rgbd()
                rgb, depth = np.asarray(rgb).copy(), np.asarray(depth, np.float32).copy()
                require(
                    depth.shape == self.shape and rgb.shape == (*self.shape, 3), "front resolution changed"
                )
                depth[~np.isfinite(depth) | (depth < 0.15) | (depth > 2.2)] = 0
                # Project calibrated robot hulls at reduced resolution for the live obstacle cloud.
                K = self.K.copy()
                K[:2] /= 3
                d = depth[::3, ::3]
                # The wide static scene filter erases a target between open pads
                # (10 mm nominal side clearance). Only mask the immediate robot
                # surface here. This retains MORE obstacle points in the live check.
                self_pixels = s.self_mask(d, K, s.T_front, margin_m=0.002)
                robot = np.repeat(np.repeat(self_pixels, 3, 0), 3, 1)[: depth.shape[0], : depth.shape[1]]
                frame = Frame(rgb, depth, self.K, s.T_front, t, robot)
                track = self.tracker.update(frame)
                if self.request.is_set() and t > self.after_hold:
                    if clock() - t <= self.ttl:
                        mask = self.gate.observe(self.tracker, frame)
                        if mask is not None and clock() - t <= self.ttl:
                            self.reseed(frame, mask)
                            continue
                    else:
                        self.gate.clear("stale")
                elif not self.reason:
                    # Latch even when the foreground is busy running TaskGeo or IK.
                    if track.status == "invalidated_tilt":
                        self.reason = track.status
                    elif track.visible:
                        self.unseen = None
                    elif track.status in ("lost", "occluded", "unsure"):
                        if self.unseen is None:
                            self.unseen = t
                        if t - self.unseen >= 0.25:
                            self.reason = track.status
                v, u = np.nonzero((d > 0) & ~self_pixels)
                z = d[v, u]
                pts = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
                pts = pts @ s.T_front[:3, :3].T + s.T_front[:3, 3]
                pts = pts[pts[:, 2] > s.table_z + 0.014]
                with self.cv:
                    self.latest = (t, track, track.state.T_O @ self.initial, pts)
                    self.cv.notify_all()
        except Exception as e:
            with self.cv:
                self.error = str(e) or type(e).__name__
                self.cv.notify_all()

    def reseed(self, frame, mask):
        # Only the camera thread may touch SAM memory. Publish the same exposure to
        # both the new tracker and TaskGeo before the next controller iteration.
        s = self.s
        path = s.out_dir / "follow_reacquired.npz"
        depth = frame.depth.copy()
        depth[frame.robot] = 0
        np.savez(path, rgb=frame.rgb, depth=depth, K=self.K, T_w_cam=s.T_front, mask=mask)
        tracker = RigidTracker(self.tracker.make)
        tracker.start(frame, mask)
        self.tracker = tracker
        self.initial = inverse(tracker.sight.T)
        with self.cv:
            self.result = dict(
                ok=False,
                event="reacquired",
                reason=self.reason,
                npz=str(path),
                stable_frames=self.gate.count,
                stable_s=frame.timestamp - self.gate.first,
            )
            self.latest = self.reason = self.unseen = None
            self.request.clear()
            self.cv.notify_all()

    def recover(self, s, ttl, force):
        require(self.result is None, "second pose loss; stopping")
        self.ttl, self.after_hold = ttl, clock()
        self.request.set()
        while clock() < min(self.deadline, self.after_hold + 4.0):
            require(
                not s._aborted()
                and not s._arm_blocked()
                and s.arm_contact()[0] < force
                and s.tactile()["tip_total_n"] < force,
                "contact during hold",
            )
            require(np.max(abs(s.q() - s.q_cmd)) < 0.035, "arm moved during hold")
            with self.cv:
                require(not self.error, self.error)
                if self.result is not None:
                    return self.result
                self.cv.wait(timeout=0.05)
        raise Stopped(f"no stable visible target: {self.gate.reason}")

    def superseded(self, stamp):
        with self.cv:
            require(not self.error, self.error)
            return bool(self.reason or not self.latest or self.latest[0] > stamp)

    def next(self, after):
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.error or (self.latest and self.latest[0] > after), timeout=0.55
            ):
                raise Stopped("camera timeout")
            require(not self.error, self.error)
            return self.latest


class LiveApproach:
    """Keep the V3-selected grasp, calibrated model, original limits and force checks."""

    def __init__(self, cfg, model, dt):
        from .masks import Sam2Track, Sam2Weights

        self.weights = Sam2Weights()
        self.masks = lambda rgb, mask: Sam2Track(self.weights, rgb, mask)
        self.model, self.dt = model, dt
        self.speed = min(0.30, float(cfg.JOINT_SPEED_MAX))
        require(0 < self.speed <= 0.30, "invalid joint speed")
        limits = SerialArm.load("b601", q_lo=model.q_lo, q_hi=model.q_hi, tool=model.T_tool)
        limits.v[:] = self.speed * 0.85
        self.planner = MotionPlanner(limits)
        self.ttl = 0.20
        self.stream = None
        self.cfg = cfg

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def begin(self, s):
        self.close()
        self.stream = Stream(s, self.masks)
        return dict(ok=True)

    def hold(self, s):
        with s.hw:
            q = s.q()
            require(np.isfinite(q).all(), "invalid measured joints")
            s.q_cmd = s.q_target = q.copy()
            s._send(q)
        self.v = np.zeros_like(q)
        self.a = np.zeros_like(q)

    def execute(self, s, **args):
        require(self.stream is not None, "missing active tracking session")
        keep_stream = False
        try:
            with (s.out_dir / "follow.jsonl").open("a", buffering=1) as f:
                result = self.loop(s, f, **args)
                keep_stream = result.get("event") == "reacquired"
                return result
        except Exception as e:
            self.hold(s)
            return dict(ok=False, error=f"online approach stopped: {e}")
        finally:
            if not keep_stream:
                self.close()

    def loop(
        self, s, f, target, pre, path, env, obj, width, jaw, force, grip, cap, off, leave, allow_reseed=False
    ):
        from semcon.v3.executor import Constraints

        constraint = Constraints(SimpleNamespace(stay_off=off, leave=[(n, np.asarray(P)) for n, P in leave]))
        T, B, X = rigid(target), rigid(pre), np.asarray(obj, float)
        require(X.ndim == 2 and X.shape[1] == 3 and len(X) >= 8 and np.isfinite(X).all(), "bad target cloud")
        require(0 < width < jaw <= 0.090 and 0 < force and 0 < grip <= cap, "invalid grasp")
        require(len(path) >= 2, "empty approach path")
        require(
            np.linalg.norm(self.model.fk(np.asarray(path[-1]))[:3, 3] - B[:3, 3]) < 0.01, "pregrasp mismatch"
        )
        pre_q = np.asarray(path[-1], float)
        approach_axis = B[:3, 3] - T[:3, 3]
        offset = float(np.linalg.norm(approach_axis))
        require(offset > 0.02, "bad pregrasp")
        approach_axis /= offset
        route = LiveRoute(path)
        fixed = np.asarray(env, float).reshape(-1, 3)
        fixed = fixed[fixed[:, 2] > s.table_z + 0.014]
        adjust_jaw = getattr(self.stream, "result", None) is not None
        if not adjust_jaw:
            s._arm_reset()
            self.stream.deadline = clock() + 45.0
        self.hold(s)
        last, deadline, missing = clock(), self.stream.deadline, None
        phase, stable, frames, replans = "pre", 0, 0, 0
        Dprev, moved_from = None, np.eye(4)
        while clock() < deadline:
            stamp, track, D, cloud = self.stream.next(last)
            frames += 1
            now, last = clock(), stamp
            reason = getattr(self.stream, "reason", None)
            if reason or track.status == "invalidated_tilt":
                self.hold(s)
                print(
                    json.dumps(dict(frame=frames, phase="hold_for_reseed", status=reason or track.status)),
                    file=f,
                )
                require(allow_reseed, "identity/tilt invalidated; semantic re-grounding required")
                result = self.stream.recover(s, self.ttl, force)
                print(json.dumps(dict(phase="reseed", **result)), file=f)
                return result
            ok = track.visible and 0 <= now - stamp <= self.ttl and track.state.eps0 <= 0.008
            if not ok:
                self.hold(s)
                stable = 0
                missing = now if missing is None else missing
                print(
                    json.dumps(dict(frame=frames, phase="hold", status=track.status, age=now - stamp)), file=f
                )
                require(now - missing < 1.5, "lost or stale target")
                continue
            require(moved(D, np.eye(4), X) < 0.15, "target left local tracking range")
            delta = moved(D, Dprev, X) if Dprev is not None else math.inf
            require(Dprev is None or delta < 0.045, "target jumped")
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
            q, gap = s.q(), s.gripper_width()
            require(
                np.isfinite(q).all() and (q >= self.model.q_lo).all() and (q <= self.model.q_hi).all(),
                "joint state",
            )
            if adjust_jaw:
                require(
                    not s._arm_blocked()
                    and not s._aborted()
                    and s.arm_contact()[0] < force
                    and s.tactile()["tip_total_n"] < force,
                    "contact before fresh approach",
                )
                require(np.max(abs(q - s.q_cmd)) < 0.035, "arm moved before fresh approach")
                if abs(gap - jaw) > 0.001:
                    tree = cKDTree(np.vstack([fixed, cloud, X]))
                    for g in np.linspace(gap, jaw, 2 + int(abs(gap - jaw) / 0.002)):
                        require(
                            s.pure.pc_collision_mm(q, g, tree, check_fingers=True) <= 0, "jaw sweep blocked"
                        )
                    require(clock() - stamp <= self.ttl, "stale before jaw adjustment")
                    if self.stream.superseded(stamp):
                        self.hold(s)
                        continue
                    reading = s.open_gripper(jaw)
                    require(
                        abs(reading["width_mm"] * 0.001 - jaw) < 0.004
                        and not reading["contact_any"]
                        and not s._arm_blocked(),
                        "jaw adjustment failed",
                    )
                adjust_jaw = False
                last = clock()
                continue
            require(abs(gap - jaw) < 0.004 and gap > width, "jaw not open")
            require(np.max(abs(q - s.q_cmd)) < 0.035, "arm not following")
            tcp = self.model.fk(q)
            err = np.linalg.norm(tcp[:3, 3] - goal[:3, 3])
            rotation = np.linalg.norm(tcp[:3, :3] - goal[:3, :3])
            require(not s._arm_blocked() and s.tactile()["tip_total_n"] < force, "unexpected force")
            route.advance(q)
            if not route.via and phase == "pre" and np.linalg.norm(tcp[:3, 3] - (D @ B)[:3, 3]) < 0.004:
                phase = "in"
            if phase == "in":
                side = np.linalg.norm((goal[:3, :3].T @ (tcp[:3, 3] - goal[:3, 3]))[:2])
                require(err > 0.025 or side < (gap - width) * 0.5, "target shifted out of open fingers")
            live = X @ D[:3, :3].T + D[:3, 3]
            if len(cloud):
                cloud = cloud[cKDTree(live).query(cloud, distance_upper_bound=0.008)[0] > 0.008]
            obstacles = np.vstack([fixed, cloud] + ([live] if phase == "pre" else []))
            tree = cKDTree(obstacles) if len(obstacles) else None
            print(
                json.dumps(
                    dict(
                        frame=frames,
                        phase=phase,
                        capture_monotonic=stamp,
                        age=now - stamp,
                        goal=goal[:3, 3].tolist(),
                        tcp=tcp[:3, 3].tolist(),
                        err_mm=round(err * 1000, 2),
                        updates=replans,
                        route_changes=route.changes,
                        route_searches=route.searches,
                    )
                ),
                file=f,
            )
            if phase == "in" and err < 0.003 and rotation < 0.04:
                self.hold(s)
                stable = stable + 1 if delta < 0.002 and track.state.w < 0.02 else 0
                if stable >= 2:
                    require(
                        clock() - stamp <= self.ttl and err + track.state.eps0 < (gap - width) * 0.5,
                        "uncertain closing pose",
                    )
                    require(
                        s.pure.pc_collision_mm(q, gap, tree, check_fingers=True) <= 0, "closing clearance"
                    )
                    require(not s._arm_blocked() and s.tactile()["tip_total_n"] < force, "force at closure")
                    require(clock() - stamp <= self.ttl, "stale before closing")
                    if self.stream.superseded(stamp):
                        stable = 0
                        continue
                    g = s.squeeze(grip, cap)
                    return dict(
                        ok=True,
                        squeeze=g,
                        delta=D.tolist(),
                        frames=frames,
                        updates=replans,
                        route_changes=route.changes,
                        route_searches=route.searches,
                        tcp=tcp.tolist(),
                        goal=goal.tolist(),
                        shift_mm=round(moved(D, np.eye(4), X) * 1000, 2),
                    )
                continue
            stable = 0
            seed = pre_q if phase == "pre" else q
            # The contact is fixed in object coordinates. Standoff is a free
            # variable: a translated pregrasp can leave the workspace near its edge.
            while True:
                requested = D @ B if phase == "pre" else goal
                dest = s.solve_ik(requested, q_seed=seed, multi_seed=False)[0]
                if dest is not None and np.max(abs(dest - seed)) < (0.35 if phase == "pre" else 0.9):
                    fk = self.model.fk(dest)
                    if (
                        np.linalg.norm(fk[:3, 3] - requested[:3, 3]) <= 0.002
                        and np.linalg.norm(fk[:3, :3] - requested[:3, :3]) <= 0.03
                    ):
                        break
                require(phase == "pre" and offset > 0.04001, "no continuous IK")
                offset = max(0.04, offset - 0.005)
                B[:3, 3] = T[:3, 3] + approach_axis * offset
                print(json.dumps(dict(frame=frames, phase="adjust_pre", offset=offset)), file=f)
            if phase == "pre":
                pre_q = dest
                event = route.inspect(s.pure, q, pre_q, gap, tree)
                if event == "direct":
                    print(json.dumps(dict(frame=frames, phase="route_direct")), file=f)
                elif event:
                    self.hold(s)
                    t0 = clock()
                    require(t0 - stamp <= self.ttl, "stale before reroute")
                    route.search(s.pure, s.q(), pre_q, gap, tree, min(deadline, t0 + 1.2))
                    print(
                        json.dumps(
                            dict(
                                frame=frames,
                                phase="reroute",
                                reason=event,
                                via=len(route.via),
                                ms=round((clock() - t0) * 1e3, 2),
                            )
                        ),
                        file=f,
                    )
                    # Never dispatch from the search snapshot. The next exposure
                    # must pass identity, live corridor and step tests again.
                    last = clock()
                    continue
                dest = route.next_goal(pre_q)
            # Execute just one bounded setpoint then wait for another observation.
            m = self.planner.to([q, self.v, self.a], dest)
            require(m is not None, "trajectory infeasible")
            point, v, acc = m.at(self.dt)
            require(
                np.isfinite(point).all()
                and (point >= self.model.q_lo).all()
                and (point <= self.model.q_hi).all(),
                "limits",
            )
            require(np.max(abs(point - q)) <= self.speed * self.dt + 1e-8, "step limit")
            require(np.max(abs(point - s.q_cmd)) <= self.speed * self.dt + 1e-8, "setpoint lead")
            require(np.linalg.norm(self.model.fk(point)[:3, 3] - tcp[:3, 3]) <= 0.012, "TCP step")
            pen = s.pure.segment_collision_mm(
                q, point, gap, tree, check_fingers=True, step_rad=0.003, early_stop_mm=0.0
            )
            require(np.isfinite(pen) and pen <= 0, "blocked approach")
            if self.stream.superseded(stamp) or clock() - stamp > self.ttl:
                # E.g. initial standoff IK or a long direct edge consumed the frame.
                # Discard its command, then re-check the route from a newer exposure.
                self.hold(s)
                print(
                    json.dumps(dict(frame=frames, phase="hold_for_fresh_frame", age=clock() - stamp)), file=f
                )
                last = clock()
                continue
            s._step_ctrl(point, s.grip_cmd, record=False)
            require(not s._arm_blocked() and not s._aborted(), "arm stopped")
            self.v, self.a = v, acc
        raise Stopped("approach deadline")
