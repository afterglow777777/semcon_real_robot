"""Plan a complete synchronized phase against one recorded scene. No driver construction."""

from copy import copy, deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from run_real import C
from dual_motion import measured_start, transform_table
from real_worker import MODEL, SessionReal, handle
from semcon.v3.executor import Executor, Outcome
from semcon.v3.brain import plain
from upper.semcon_v22g.coordination import ARMS, confirms, dispatch
from upper.semcon_v22g.spatial import need
import fast_v3_er2 as F


def arm_view(obs, beat, src, dst):
    """Transform geometric coordinates once. Pixel references remain on the same camera frame."""
    def xyz(p):
        return transform_table(p, src, dst)

    shift = xyz(np.zeros(3))
    rot = (xyz(np.eye(3)) - shift).T
    view = copy(obs)
    view.table_z = C._CELL_PROFILES[dst]["table_z"]
    view.Pw = xyz(obs.Pw)
    view.scene_pts = view.Pw[view.valid]
    view.T_t_cam = obs.T_t_cam.copy()
    view.T_t_cam[:3] = rot @ view.T_t_cam[:3]
    view.T_t_cam[:3, 3] += shift
    traj = {}
    for k, v in beat.traj.items():
        if k in ("point", "through"):
            traj[k] = xyz(v)
        elif k in ("axis", "d", "end_w", "enter", "toward"):
            traj[k] = rot @ v
        else:
            traj[k] = v
    localized = replace(beat, obj=xyz(beat.obj), region=None if beat.region is None else xyz(beat.region),
                        leave=[(k, xyz(p)) for k, p in beat.leave], stay_off=[(k, xyz(p)) for k, p in beat.stay_off],
                        touch=dict(beat.touch), traj=traj)
    return view, localized


class ShadowArm(SessionReal):
    """Kinematics and shadow commands only. Never call the base hardware constructor."""
    measured_start = False

    def __init__(self, side):
        spec = C._CELL_PROFILES[side]
        cfg = SimpleNamespace(**vars(C))
        cfg.TABLE_Z, cfg.T_BASE_FRONT = spec["table_z"], spec["t_base_front"]
        cfg.ARM_SIDE, cfg.Q_PHOTO = side, spec["q_photo"]
        cfg.MOTOR_ZERO_RAD = spec["motor_zero_rad"]
        cfg.MOTOR_LIMITS_RAD = spec.get("motor_limits_rad", C.MOTOR_LIMITS_RAD)
        cfg.GRIPPER_SPEC = spec["gripper"]
        self.side = side
        self.dry_run = True
        self.record_video = self._hardware_live = self._returning_origin = False
        self._interrupt_file = self.monitor = self.force_target = self.half_cmd = None
        self.max_pad_force = self._f_int = 0.
        self.arm_peak, self.arm_base, self.grip_cmd = (0., ""), 0., -1.
        self.width_limit = float(spec["gripper"]["max_gap_m"])
        self.dt = C.OFFICIAL_TRAJ_DT
        self._init_shadow_state(np.asarray(spec["q_photo"], float), initial_width=self.width_limit)
        self.q_cmd = self.q_target = self.q()
        self._planning_state(cfg, 0)
        self.begin()

    def begin(self):
        self.curve = [np.r_[self.q(), self.gripper_width()][None, :]]
        self.events = []
        self._awaiting_support = False
        self.shadow_log["segments"] = []

    def _render_shadow(self):
        pass

    def close(self):
        self.official.close()

    def fork(self):
        """Keep the live planner processes, isolate mutable command and simulation state."""
        arm = copy(self)
        arm.pure = copy(self.pure)
        arm.pure._rng = deepcopy(self.pure._rng)
        arm.pure._F = {}
        for name, value in vars(self).items():
            if name not in ("curve", "events") and isinstance(value, (dict, list, np.ndarray)):
                setattr(arm, name, deepcopy(value))
        arm.begin()
        return arm

    def seed_measurement(self, state, held):
        """Initialize a shadow from measured joints and contact, without enabling a device."""
        need(self.dry_run and not getattr(self, "_hardware_live", False), "requires a shadow arm")
        need(isinstance(state, dict) and {"q", "gap_m", "in_contact"} <= state.keys(),
             f"{self.side} missing measured arm state")
        q = np.asarray(state["q"], float)
        spec = C._CELL_PROFILES[self.side]
        start = measured_start(self.side, q)
        gap, contact = state["gap_m"], state["in_contact"]
        need(isinstance(gap, (float, int, np.floating)) and not isinstance(gap, bool)
             and spec["gripper"]["min_gap_m"] <= gap <= spec["gripper"]["max_gap_m"],
             f"{self.side} invalid measured gap")
        need(isinstance(contact, (bool, np.bool_)) and contact == (held is not None),
             f"{self.side} measured contact disagrees with verified held object")
        self.measured_start = True
        self._init_shadow_state(start, initial_width=gap)
        # Keep the acquisition pose for image masking and held-object geometry.
        # Planning and audited phase events begin at the commandable pose.
        self._shadow_initial_q = q.copy()
        self._shadow_holding = bool(contact)
        self._measured = np.r_[q, gap]
        self.q_cmd, self.q_target = start.copy(), start.copy()
        self.monitor = self.force_target = self.half_cmd = None
        self.begin()

    def tactile(self):
        if not self.measured_start:
            return super().tactile()
        # The planner uses the held-state hypothesis to choose its next motion.
        # A sensor snapshot provides no force observation for a future motion.
        return dict(contact_both=self._shadow_holding, contact_any=self._shadow_holding,
                    width_mm=round(1000 * self.gripper_width(), 2), measured_forces=False)

    def feel(self):
        if not self.measured_start:
            return super().feel()
        return dict(pads_n=[None, None], shear_n=None, load_n=None, both=self._shadow_holding,
                    width_mm=round(1000 * self.gripper_width(), 2))

    def _event_start(self):
        if self.measured_start:
            need(np.allclose(self.curve[-1][-1], np.r_[self.q(), self.gripper_width()], rtol=0, atol=1e-10),
                 f"{self.side} unrecorded motion before event")
        return sum(map(len, self.curve)) - 1

    def validate_events(self, path):
        """Every measured-start sample must belong to a recorded move or gripper operation."""
        first = np.r_[measured_start(self.side, self._measured[:6]), self._measured[6]]
        need(np.array_equal(path[0], first), f"{self.side} measured start changed")
        index = 0
        for event in self.events:
            start, end = event["start"], event["end"]
            need(index == start and start <= end < len(path), f"{self.side} unrecorded motion between events")
            segment = path[start:end + 1]
            if event["kind"] == "move":
                need(np.allclose(segment[:, 6], segment[0, 6], rtol=0, atol=1e-10),
                     f"{self.side} unrecorded gap change")
            else:
                need(event["kind"] in ("position", "squeeze")
                     and np.allclose(segment[:, :6], segment[0, :6], rtol=0, atol=1e-10)
                     and abs(segment[-1, 6] - event["width"]) <= 1e-10,
                     f"{self.side} unrecorded motion during gripper event")
            index = end
        need(index == self._event_start(), f"{self.side} unrecorded motion after events")

    def _gap(self, start, width, duration, kind, **extra):
        initial = self.curve[-1][-1, -1]
        spec = C._CELL_PROFILES[self.side]["gripper"]
        table = np.asarray(spec["gap_m_motor_rad"])
        slope = np.max(np.abs(np.diff(table[:, 1]) / np.diff(table[:, 0])))
        speed = min(2 * C.FINGER_SPEED_MAX, spec["max_speed_rad_s"] / slope)
        duration = max(duration, 1.875 * abs(width - initial) / speed)
        n = max(1, int(np.ceil(duration / self.dt)))
        u = np.linspace(0, 1, n + 1)[1:]
        gap = initial + (width - initial) * u**3 * (10 + u * (-15 + 6*u))
        gap[-1] = width
        self.curve.append(np.column_stack((np.repeat(self.q()[None, :], n, axis=0), gap)))
        self.events.append(dict(kind=kind, start=start, end=start + n, width=float(width), **extra))

    def open_gripper(self, width_m, seconds=0.4):
        start = self._event_start()
        r = super().open_gripper(min(width_m, self.width_limit), seconds)
        self._gap(start, self.gripper_width(), seconds, "position", requires_support=self._awaiting_support)
        self._awaiting_support = False
        return r

    def squeeze(self, f_target, f_cap):
        start = self._event_start()
        r = super().squeeze(f_target, f_cap)
        if self.measured_start:
            # Keep only the object-width estimate from the dry worker. Squeeze is
            # a torque request, never a position command or proof of a grasp.
            self._shadow_pad_n = self._shadow_load_n = self.max_pad_force = 0.
            self.shadow_log["grasp_planned"] = self.shadow_log.pop("grasp_executed", None)
        self._gap(start, self.gripper_width(), C.GRIPPER_TORQUE_RAMP_S, "squeeze",
                  f_target=float(f_target), f_cap=float(f_cap))
        return r

    def follow(self, traj, contact, f_max, mu):
        index = len(self.events)
        result = super().follow(traj, contact, f_max, mu)
        if self.measured_start:
            for event in self.events[index:]:
                if event["kind"] == "move":
                    event["stop_force_n"] = float(f_max)
        return result

    def set_down(self, held_pts_tcp, place, env_pts_w, mu):
        result = super().set_down(held_pts_tcp, place, env_pts_w, mu)
        self._awaiting_support = bool(result.get("ok"))
        if self.measured_start and self._awaiting_support:
            self._shadow_load_n = 0.
            self.shadow_log["place_planned"] = self.shadow_log.pop("place_executed", None)
            result.pop("load_before_n", None)
            result.pop("sigma_n", None)
            result["by"] = "planned pose only, support confirmation pending"
        return result

    def _run_official_traj(self, q_traj, dt_s, stop_force_n=None, phase=None):
        start = self._event_start()
        q = np.asarray(q_traj, dtype=float)
        need(q.ndim == 2 and q.shape[1] == 6 and len(q) and np.isfinite(q).all()
             and np.isfinite(dt_s) and dt_s > 0, "invalid joint trajectory")
        # Retain every original waypoint. Stretch time when interpolation would exceed a joint limit.
        for i, (a, b) in enumerate(zip(np.vstack([self.q(), q[:-1]]), q)):
            distance = float(np.max(np.abs(b - a)))
            if i == 0 and distance < 1e-12:
                continue
            ticks = max(1, int(round(dt_s / self.dt)),
                        int(np.ceil(distance / (self.dt * C.JOINT_SPEED_MAX) - 1e-9)))
            self.curve.append(np.column_stack((np.linspace(a, b, ticks + 1)[1:],
                                               np.full(ticks, self.gripper_width()))))
        result = super()._run_official_traj(q, dt_s, stop_force_n, phase)
        self.events.append(dict(kind="move", start=start, end=self._event_start(),
                                stop_force_n=None if stop_force_n is None else float(stop_force_n),
                                phase=self.shadow_log["segments"][-1]["phase"]))
        return result

    def call(self, req):
        cmd = req["cmd"]
        if cmd == "wrist_look":
            return dict(ok=False, detail="no fresh wrist frame in offline scene")
        need(cmd in ("state_public", "open_gripper", "reach", "plan_path", "dynamic_grasp_approach",
                     "exec_path", "move_linear", "squeeze", "lift_off", "set_down", "leave", "follow",
                     "set_grasp_overlay", "retract_ready"),
             "unsupported offline command " + cmd)
        return handle(self, req)[1]


class OfflinePair:
    """Each pair of shadow trajectories is committed together or rejected together."""
    arms = ARMS

    def __init__(self, models, folder, src):
        self.models, self.folder, self.src = models, folder, src
        self.workers, self.held = {}, dict.fromkeys(ARMS)
        self.report = dict(offline=True, ok=False, arms={})
        self._prepared = None
        self.on_stage = None
        self.measured_start = False
        self._owns_planners = True

    def preview_session(self, folder, on_stage):
        """Use the resident kinematics from their original photo poses, with new per-task state.

        The resident pair owns the two planner processes. prepare_phase only moves staged
        forks, so a committed simulation can never change the start of the next request.
        """
        need(set(self.workers) == set(ARMS) and not any(self.held.values()), "preview pair unavailable")
        session = OfflinePair(self.models, folder, self.src)
        session.workers = self.workers.copy()
        session._owns_planners = False
        session.on_stage = on_stage
        return session

    def live_session(self, folder, on_stage, snapshot, held):
        """Build a single-phase simulation from one measured snapshot and verified hand state.

        Neither its predicted held objects nor its event list are hardware receipts.
        Construct a fresh session from new measurements after each real phase.
        """
        need(isinstance(snapshot, dict) and isinstance(held, dict) and set(ARMS) <= snapshot.keys()
             and set(held) == set(ARMS), "both measured arms and verified hand states are required")
        session = self.preview_session(folder, on_stage)
        session.measured_start = True
        session.held = deepcopy(held)
        for side in ARMS:
            arm = self.workers[side].fork()
            arm.seed_measurement(snapshot[side], session.held[side])
            session.workers[side] = arm
        return session

    def __enter__(self):
        if not self._owns_planners:
            return self
        try:
            for side in ARMS:
                self.workers[side] = ShadowArm(side)
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self._owns_planners:
            for arm in self.workers.values():
                arm.close()
        self.workers.clear()

    def __exit__(self, *args):
        self.close()

    def stop_all(self):
        self._prepared = None

    def mask_parked_arms(self, obs):
        """Mask measured acquisition poses, or explicitly assumed parked poses in offline replay."""
        K = obs.K
        km = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]])
        mask = np.zeros_like(obs.valid) if obs.self_mask is None else obs.self_mask.copy()
        for arm in self.workers.values():
            if self.measured_start:
                # SessionReal.self_mask in dry mode reads _shadow_initial_q and
                # width_limit. Use the capture gap without changing the planner's limit.
                arm = copy(arm)
                arm.width_limit = float(arm._measured[6])
            mask |= arm.self_mask(obs.depth, km, arm.T_front)
        obs.self_mask = mask
        return int(mask.sum())

    def held_in_scene(self):
        """Provide the compiler with held points in the common table frame."""
        class FixedCloud:
            def __init__(self, name, cloud):
                self.name, self.cloud = name, cloud

            def now(self, obs):
                return self.cloud

        out = dict.fromkeys(ARMS)
        for k, held in self.held.items():
            if held is not None:
                arm = self.workers[k]
                tcp = MODEL.fk(arm._measured[:6]) if self.measured_start else arm.tcp_w()
                current = held.now(SimpleNamespace(tcp=tcp, table_z=arm.table_z))
                out[k] = FixedCloud(held.name, transform_table(current, k, self.src))
        return out

    def prepare_phase(self, phase, compiled, frame_id):
        from dual_replay import replay_joint_phase
        staged = {k: arm.fork() for k, arm in self.workers.items()}
        outcomes = {}
        for side, action in compiled.items():
            if self.on_stage:
                self.on_stage(3, ("左臂" if side == "left" else "右臂") + "抓姿、逆解与路径规划")
            worker = staged[side]
            view, beat = arm_view(self.obs, action, self.src, side)
            view.tcp = worker.tcp_w()
            ex = Executor(worker, self.models["grounder"].sam, self.models["taskgeo"], self.models["tip"],
                          view.table_z, self.folder)
            # This isolates the executor's grasp bank. The separate SplitPlanner
            # controls whether unverified geometry is allowed in a camera preview.
            ex.preview, ex.use_object_cache = True, False
            ex.sam_roi = getattr(C, "SAM_ROI", None)
            # No generated wrist evidence, no automatic photo-pose motion between consecutive phases.
            ex.end = lambda ok, text, held, log, env, tag, moved=True: Outcome(ok, text, held, log, moved)
            F.patch_fast_executor(ex)
            lc = F.compile_lookahead_constraints(beat, None, table_z=view.table_z)
            beat._lookahead = lc
            spec = F.compile_tactile_spec(beat, None, prefer_side=lc.prefer_side)
            beat._tactile_spec = spec
            beat.touch.update(grip_n=spec.grip_n_target, max_n=spec.grip_n_cap)
            outcome = ex.run(beat, view, self.held[side], tag=side)
            if self.measured_start:
                # The dry executor formats assumed force, support and contact values
                # into its text. Only publish geometric planning evidence.
                log = {k: v for k, v in outcome.log.items() if k in (
                    "contact", "trajectory", "query", "front", "both", "look", "chosen", "perf", "object_frame", "dynamic_tracking",
                    "approach", "transport", "blocked", "review_required")}
                detail = "kinematic plan only"
                if not outcome.ok:
                    detail = next((outcome.log[k].get("why") or f"{k} planning failed"
                                   for k in ("squeeze", "lift", "set_down", "follow", "leave")
                                   if k in outcome.log and not outcome.log[k].get("ok")), None)
                    detail = detail or ("kinematic planning failed" if worker.events else outcome.text)
                outcome = replace(outcome, text=detail, log=log, touched=False)
            outcomes[side] = outcome
            self.report["arms"][side] = dict(ok=outcome.ok, detail=outcome.text, log=plain(outcome.log),
                                               target=plain(beat.traj), table_z=view.table_z)
        need(all(o.ok for o in outcomes.values()), "infeasible arm action")
        need(all(o.ok is True and confirms(o.held, phase["after"][k]) for k, o in outcomes.items()),
             "inconsistent hand feedback")
        if self.on_stage:
            self.on_stage(4, "正在检查双臂的同步轨迹、运动限位和相互碰撞")
        left, right = [np.vstack(staged[k].curve) for k in ARMS]
        if self.measured_start:
            for side, path in zip(ARMS, (left, right)):
                staged[side].validate_events(path)
        path = self.folder / f"phase_{frame_id:02d}.npz"
        joint = replay_joint_phase(left[:, :6], right[:, :6], C.OFFICIAL_TRAJ_DT,
                                   left_open_m=left[:, 6], right_open_m=right[:, 6],
                                   coupled=phase["coordination"] == "coupled", save_to=path)
        joint.pop("trajectory", None)
        self.report["joint"] = joint
        need(joint["ok"], joint["reason"])
        self._prepared = SimpleNamespace(arms=tuple(compiled), frame_id=frame_id, outcomes=outcomes, workers=staged,
                                         paths_verified=True, interarm_verified=True, coupling_verified=True)
        return self._prepared

    def execute_phase(self, ticket):
        need(ticket is self._prepared, "stale synchronized phase")
        self.stop_all()
        self.workers = ticket.workers
        for side, result in ticket.outcomes.items():
            self.held[side] = result.held
        return ticket.outcomes

    def run(self, phase, compiled, obs, frame_id):
        self.obs = obs
        self.report = dict(offline=True, ok=False, arms={}, frame=frame_id, phase=phase["phase"])
        if self.measured_start:
            self.report.update(measured_start=True, executed=False, physical_feedback=None)
        original, hands = self.workers, self.held.copy()
        try:
            need(all(confirms(self.held[k], phase["before"][k]) for k in ARMS),
                 "recorded hand state disagrees with requested phase")
            dispatch(self, phase, compiled, frame_id)
            self.report.update(ok=True, reason="kinematic replay only")
        except (ValueError, RuntimeError) as exc:
            self.report.update(reason=str(exc))
        finally:
            if not self.report["ok"]:
                self.stop_all()
                self.workers, self.held = original, hands
        return self.report
