"""Time-optimal joint motion from the present position, velocity and acceleration, limited in speed, acceleration and jerk."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import reuse
from .arm import SerialArm


@dataclass(frozen=True)
class Motion:
    """Pieces one after the other, each a solved profile that starts where the one before it ends."""
    t0: float
    pieces: tuple                    # (profile, duration)
    before: "Motion | None" = None   # what the arm does until t0

    @property
    def cuts(self):
        return self.t0 + np.cumsum([0.0, *(d for _, d in self.pieces)])

    @property
    def end(self) -> float:
        return float(self.cuts[-1])

    def at(self, t) -> np.ndarray:
        """(3, n): position, velocity, acceleration at time t; at rest at the end after it."""
        if t < self.t0 and self.before is not None:
            return self.before.at(t)
        c = self.cuts
        i = int(np.clip(np.searchsorted(c, t, side="right") - 1, 0, len(self.pieces) - 1))
        p, d = self.pieces[i]
        x = np.array(p.at_time(float(np.clip(t - c[i], 0, d))))
        if t > c[-1]:
            x[1:] = 0
        return x

    def samples(self, piece, hz, start=0.0):
        """Positions of one piece at hz, ends included, and the longest step between two of them."""
        p, d = self.pieces[piece]
        ts = np.linspace(min(start, d), d, max(2, int(np.ceil((d - start) * hz)) + 1))
        return np.array([p.at_time(t)[0] for t in ts]), float(ts[1] - ts[0])


class MotionPlanner:
    def __init__(self, arm: SerialArm):
        self.arm, self.R = arm, reuse.ruckig()
        self.otg = self.R.Ruckig(arm.n)

    def _input(self, x):
        p = self.R.InputParameter(self.arm.n)
        v = np.clip(x[1], -self.arm.v, self.arm.v)
        p.current_position, p.current_velocity = x[0].tolist(), v.tolist()
        p.current_acceleration = np.clip(x[2], -self.arm.a, self.arm.a).tolist()
        p.max_velocity, p.max_acceleration, p.max_jerk = self.arm.v.tolist(), self.arm.a.tolist(), self.arm.j.tolist()
        return p

    def _solve(self, p):
        tr = self.R.Trajectory(self.arm.n)
        try:
            r = self.otg.calculate(p, tr)
        except self.R.RuckigError:
            return None
        return (tr, float(tr.duration)) if int(r) >= 0 and np.isfinite(tr.duration) else None

    def to(self, x, *goals, t0=0.0) -> Motion | None:
        """From state x (3, n) through the goals, at rest in each. None if a profile would leave the joint limits."""
        out, x = [], np.asarray(x, float)
        for q in goals:
            p = self._input(x)
            p.target_position = np.asarray(q, float).tolist()
            s = self._solve(p)
            if s is None:
                return None
            for lo_hi, lo, hi in zip(s[0].position_extrema, self.arm.q_lo, self.arm.q_hi):
                if lo_hi.min < lo - 1e-6 or lo_hi.max > hi + 1e-6:
                    return None
            out.append(s)
            x = np.array([q, np.zeros(self.arm.n), np.zeros(self.arm.n)], float)
        return Motion(t0, tuple(out))

    def stop(self, x, t0=0.0) -> Motion:
        """Come to rest as fast as the limits allow."""
        p = self._input(np.asarray(x, float))
        p.control_interface = self.R.ControlInterface.Velocity
        p.target_velocity = [0.0] * self.arm.n
        p.target_acceleration = [0.0] * self.arm.n
        s = self._solve(p)
        if s is None:
            raise RuntimeError("no stopping profile")
        return Motion(t0, (s,))
