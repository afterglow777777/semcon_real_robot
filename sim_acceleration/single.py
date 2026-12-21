"""Offline, single-arm free-space proposals. No controller, task logic or actuation."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
from ruckig import InputParameter, Ruckig, RuckigError, Trajectory

from .ik import make, rigid, verified_batch


class Rejected(RuntimeError):
    """Discard the proposal. Never continue with a stale path."""


def transport(old_object, new_object, old_targets):
    """Move cached base_T_TCP proposals with a rigid object, preserving local offsets."""
    old, new = rigid([old_object, new_object])
    return new @ np.linalg.inv(old) @ rigid(old_targets)


@dataclass(frozen=True)
class Proposal:
    times: np.ndarray
    states: np.ndarray  # [N,3,6] positions, velocities and accelerations
    revision: tuple  # target identity, observation revision, scene revision
    expires: float

    def current(self, revision, measured, tolerance, *, now=None):
        """Recheck after async computation, including start velocities and accelerations."""
        now = monotonic() if now is None else now
        x, eps = np.asarray(measured, float), np.asarray(tolerance, float)
        return bool(
            revision == self.revision
            and now <= self.expires
            and x.shape == eps.shape == (3, 6)
            and np.isfinite(eps).all()
            and (abs(x - self.states[0]) <= eps).all()
        )


class SingleArm:
    """Construct once per model and worker. The collision checker has mutable FK buffers."""

    def __init__(self, checker, limits, *, hz=120, fast_collision=False):
        self.checker = checker
        self.model = checker.model
        self.solver = make(self.model)
        self.limits = np.array(limits, float, copy=True)  # v, a, jerk
        if (
            self.limits.shape != (3, 6)
            or not np.isfinite(self.limits).all()
            or (self.limits <= 0).any()
            or not 1 <= hz <= 2000
        ):
            raise ValueError("expected positive finite [3,6] kinematic limits and valid Hz")
        self.hz = hz
        if fast_collision:
            from robot_model import RobotModel

            if type(self.model) is not RobotModel or type(checker).__name__ != "PureRGBDController":
                raise ValueError("bounded checks support only the reference reBot checker")
        self.fast_collision = fast_collision
        self.otg = Ruckig(6)

    def replan(self, state, goal, *, revision, expires, tree, open_w, held_pts_tcp, timings=None):
        """Rebuild one free-space segment from a measured or predicted handover state.
        A fresh obstacle tree and explicit payload (None for empty) are mandatory.
        """

        stamp = monotonic()

        def mark(name):
            nonlocal stamp
            if timings is not None:
                now = monotonic()
                timings[name] = 1000 * (now - stamp)
                stamp = now

        def deadline():
            if not np.isfinite(expires) or monotonic() > expires:
                raise Rejected("stale")

        deadline()
        x = np.array(state, float, copy=True)
        if x.shape != (3, 6) or not np.isfinite(x).all() or (abs(x[1:]) > self.limits[:2]).any():
            raise Rejected("invalid start")
        if not isinstance(revision, tuple) or len(revision) != 3 or None in revision:
            raise Rejected("missing revision")
        if (
            tree is None
            or tree.n < 5
            or tree.m != 3
            or not np.isfinite(self.checker.table_z)
            or not 0.005 <= open_w <= 0.09
        ):
            raise Rejected("missing scene or jaw state")
        if held_pts_tcp is not None:
            held_pts_tcp = np.asarray(held_pts_tcp, float)
            if (
                held_pts_tcp.ndim != 2
                or held_pts_tcp.shape[1] != 3
                or not len(held_pts_tcp)
                or not np.isfinite(held_pts_tcp).all()
            ):
                raise Rejected("invalid payload")
        q, qd, qdd = x
        if (q < self.model.q_lo).any() or (q > self.model.q_hi).any():
            raise Rejected("start outside limits")
        mark("input")
        target = verified_batch(self.solver, self.model, [goal], q)[0]
        if target is None:
            raise Rejected("IK")
        mark("ik_fk")
        p = InputParameter(6)
        p.current_position, p.current_velocity, p.current_acceleration = x.tolist()
        p.target_position = target.tolist()
        p.max_velocity, p.max_acceleration, p.max_jerk = self.limits.tolist()
        tr = Trajectory(6)
        try:
            status = self.otg.calculate(p, tr)
        except RuckigError as err:
            raise Rejected("trajectory") from err
        if int(status) < 0 or not 0 <= tr.duration <= 30:
            raise Rejected("trajectory")
        mark("ruckig")
        ts = np.linspace(0, tr.duration, max(2, int(np.ceil(tr.duration * self.hz)) + 1))
        states = np.array([tr.at_time(t) for t in ts])
        positions = states[:, 0]
        if (
            not np.isfinite(states).all()
            or (positions < self.model.q_lo).any()
            or (positions > self.model.q_hi).any()
            or (abs(states[:, 1:]) > self.limits[:2] + 1e-7).any()
        ):
            raise Rejected("sampled limits")
        mark("sampling")
        if self.fast_collision:
            from .collision_bound import Stats, checked

            pad = self.limits[1] * np.diff(ts).max() ** 2 / 8
            if not checked(
                self.checker,
                q,
                positions,
                tree,
                open_w,
                held_pts_tcp,
                stats=Stats(),
                deadline=deadline,
                padding=pad,
            ):
                raise Rejected("collision")
        else:
            prev = q
            for pos in positions:
                deadline()
                pen = self.checker.segment_collision_mm(
                    prev,
                    pos,
                    open_w=open_w,
                    env_tree=tree,
                    held_pts_tcp=held_pts_tcp,
                    check_fingers=True,
                    step_rad=0.02,
                    early_stop_mm=0.0,
                )
                if not np.isfinite(pen) or pen > 0:
                    raise Rejected("collision")
                prev = pos
            deadline()
        mark("collision")
        ts.flags.writeable = states.flags.writeable = False
        return Proposal(ts, states, revision, expires)
