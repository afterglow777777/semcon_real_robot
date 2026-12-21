"""Follow a thing that moves without planning again, and decide with one inequality when the hand may cover it.

    E = a + T_rem  <=  A = (rho - eps0) / w

a: age of the last look that saw the thing whole; T_rem: time until the pads are around it; rho: how far off the thing may be and
the grasp still closes; eps0: error of that look (with what the plan is off from it); w: speed the thing may have. While no new
look comes a grows as fast as T_rem falls, so E stays what it was: a hand that was let in may finish blind, and only a new look
can change the answer.

    seen, on the way                    follow: every pose of the thing moves the goal, from the present q, qd, qdd
    E <= A                              go in and finish, seen or not
    otherwise                           slow down, go back to where the thing was last seen whole, wait for a look
Three ways to give the beat back: invalidated_tilt, grasp_bank_exhausted, occlusion_timeout."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree

from ..arm import ArmKinematicsAdapter
from ..collision import PathCheck, Scene
from ..ik import BatchIK
from ..motion import Motion, MotionPlanner
from ..state import Frame, inverse
from .grasp_bank import GraspBank

BREAKS = ("invalidated_tilt", "grasp_bank_exhausted", "occlusion_timeout")


@dataclass(frozen=True)
class FollowConfig:
    standoff: float = 0.08           # m, straight way in along the approach axis
    dead: float = 0.002              # m, the goal is not moved for less
    lock: float = 0.5                # rad, greatest change of any joint of the goal for the same grasp
    fresh: float = 0.12              # s, a look older than this is not "seen now"
    patience: float = 4.0            # s of waiting in one beat, all waits together: give up
    lead: float = 0.02               # s, a new motion starts this far ahead of now, on the old one
    fine: float = 0.02               # rad, longest joint step between two checked samples, as in segment_collision_mm
    budget: float = 0.008            # s for one replanning; grasps that do not fit wait for the next step
    slip_q: float = 0.05             # rad, measured joints farther than this from the plan: start from the measured ones


@dataclass(frozen=True)
class Step:
    motion: Motion                   # what the arm has to do now; sample it with motion.at(t)
    phase: str                       # follow | go_in | wait | contact | break
    reason: str | None = None        # one of BREAKS
    grasp: int | None = None         # index into the bank
    jaw: float = 0.09
    gate: dict = field(default_factory=dict)
    ms: dict = field(default_factory=dict)


class OnlineFollower:
    def __init__(self, robot: ArmKinematicsAdapter, tracker, bank: GraspBank, scene: Scene, *, config=FollowConfig(), margins=None):
        """tracker: started RigidTracker (or anything with .update(Frame) -> Track and .sight). scene: seen points without the
        thing and without the robot, and the support plane, in the arm's base."""
        self.robot, self.tracker, self.bank, self.scene, self.cfg = robot, tracker, bank, scene, config
        arm = robot.arm
        self.ik, self.plan_, self.check = BatchIK(arm), MotionPlanner(arm), PathCheck(arm) if margins is None else PathCheck(arm, margins=margins)
        self.thing = cKDTree(bank.cloud) if len(bank) else None
        self.hz = float(arm.v.max()) / config.fine
        self.motion = self.phase = None
        self.grasp = None
        self.goal = self.pre = self.H = None                       # joints at the grasp, before it; pose of the thing they are for
        self.q_seen, self.waited, self.last = None, 0.0, None
        self.tracker_info = {}
        self.queue = []                                            # still to try: (grasp, joints there), or (grasp, None) for all ways to it
        self.asked, self.failed, self.H_failed = set(), set(), None   # from rest, for this pose: grasps looked at, those that failed

    # ------------------------------------------------------------------------------------------ pieces
    def _pad(self, dt):
        return self.robot.arm.a * dt**2 / 8

    def _clear(self, m: Motion, piece, jaw, *, with_thing) -> bool:
        Q, dt = m.samples(piece, self.hz)
        s = self.scene
        if with_thing:
            s = s.plus(self.thing, self.robot.to_base(self.tracker.sight.T))
        r = self.check.path(Q, s, jaw, pad=self._pad(dt))
        if not r.clear:
            self.why = f"{r.part} touches at sample {r.sample} of {len(Q)}, piece {piece}"
        return r.clear

    def _ways(self, k, x):
        """Joints at grasp k: all that differ by more than the lock and touch nothing there, the nearest first."""
        W = self.ik.solve_batch(self.robot.to_base(self.tracker.sight.T @ self.bank.rel[k]), x[0], apart=self.cfg.lock).ways[0]
        self.why = "touches at the grasp in every way" if len(W) else "no joints at the grasp"
        return list(W[self.check.free(W, self.scene, float(self.bank.jaw[k]))]) if len(W) else []

    def _try(self, k, way, x, t0, near):
        """Motion from state x for grasp k with joints close to `way`, or None. near: the hand is on its way in and may go on
        from where it is."""
        H, c = self.tracker.sight.T, self.cfg
        self.why = "no joints at the grasp"
        G = self.robot.to_base(H @ self.bank.rel[k])
        B = G.copy()
        B[:3, 3] -= c.standoff * G[:3, 2]
        same = way is self.goal
        r = self.ik.solve_batch(G, way, lock=c.lock)
        if not r.ok[0]:
            return None
        self.why = "no joints before the grasp"
        s = self.ik.solve_batch(B, self.pre if same else r.q[0], lock=c.lock)
        if not s.ok[0] or np.abs(s.q[0] - r.q[0]).max() > 2 * c.lock:
            return None
        jaw = float(self.bank.jaw[k])
        if near and same:
            off = inverse(G) @ self.robot.arm.fk(x[0])
            if np.linalg.norm(off[:2, 3]) < self.bank.rho[k] - self.tracker.sight.eps0:
                m = self.plan_.to(x, r.q[0], t0=t0)
                if m is not None and self._clear(m, 0, jaw, with_thing=False):
                    return m, r.q[0], s.q[0], True
            return None
        m = self.plan_.to(x, s.q[0], r.q[0], t0=t0)
        self.why = "joint limits on the way"
        sight = self.tracker.sight
        if m is not None and m.pieces[1][1] + c.fresh > (self.bank.rho[k] - sight.eps0 - sight.dead) / sight.W0:
            self.why = "would not be let in even if the thing were at rest"
            return None
        if m is None or not self._clear(m, 0, jaw, with_thing=True) or not self._clear(m, 1, jaw, with_thing=False):
            return None
        return m, r.q[0], s.q[0], False

    def _state(self, t, q, qd, qdd):
        """Where the arm will be at time t: on its motion if it follows it, else as measured."""
        if self.motion is not None and np.abs(self.motion.at(self.now)[0] - q).max() < self.cfg.slip_q:
            return self.motion.at(t)
        return np.array([q, qd, qdd], float)


    def _t_in(self, now):
        """When the straight way in can start: at the end of the way there, or now if the arm already waits before the thing."""
        return max(self.reach.cuts[1], now + self.cfg.lead)

    def _gate(self, now):
        s, k = self.tracker.sight, self.grasp
        off = s.off(self.H)
        end = self.motion.end if self.phase == "go_in" else self._t_in(now) + self.reach.pieces[1][1]
        a, T, w, rho = s.age(now), max(0.0, end - now), s.speed(), float(self.bank.rho[k])
        A = (rho - s.eps0 - off) / w                                 # aim: with the goal put right where the thing is
        return dict(a=a, T_rem=T, E=a + T, A=A, ok=a + T <= A, aim=A < a + T <= (rho - s.eps0) / w, rho=rho, eps0=s.eps0 + off, w=w)

    def _wait(self, x, t0):
        """Back to where the thing was last seen whole; if that way is not free, come to rest where the arm is."""
        for q in ([self.pre] if self.phase == "go_in" else []) + ([self.q_seen] if self.q_seen is not None else []):
            if np.abs(q - x[0]).max() < 0.01:
                continue
            m = self.plan_.to(x, q, t0=t0)
            if m is not None and self._clear(m, 0, 0.09 if self.grasp is None else float(self.bank.jaw[self.grasp]), with_thing=self.phase != "go_in"):
                return m
        return self.plan_.stop(x, t0)

    def _break(self, x, t0, reason, gate, ms):
        self.motion, self.phase, self.reason = self.plan_.stop(x, t0), "break", reason
        return self._out(gate, ms, reason)

    def _out(self, gate, ms, reason=None):
        m, old = self.motion, self.old
        if m is not old and old is not None and m.before is None and m.t0 > self.now:
            self.motion = replace(m, before=old if old.t0 > self.now else replace(old, before=None))
        ms["step"] = 1e3 * (time.perf_counter() - self.clock) - ms.get("look", 0.0)
        return Step(self.motion, self.phase, reason, self.grasp, 0.09 if self.grasp is None else float(self.bank.jaw[self.grasp]), gate, ms)

    # ------------------------------------------------------------------------------------------ one step, 10 to 30 times a second
    def step(self, now, q, qd, qdd, frame: Frame | None = None) -> Step:
        """now: time of the measured q, qd, qdd. frame: a new look, or None."""
        self.clock, ms, c = time.perf_counter(), {}, self.cfg
        self.why = None
        self.now, self.old = now, self.motion
        q, qd, qdd = (np.asarray(a, float) for a in (q, qd, qdd))
        if self.phase in ("break", "contact"):
            return self._out({}, ms, getattr(self, "reason", None))
        track = None
        if frame is not None:
            track = self.tracker.update(frame)
            self.tracker_info = track.info
            ms["look"] = 1e3 * (time.perf_counter() - self.clock)
        t0 = now + ms.get("look", 0.0) / 1e3 + c.lead                # the arm moves on while the look is worked out
        x = self._state(t0, q, qd, qdd)
        sight = self.tracker.sight
        if track is not None and track.status == "invalidated_tilt":
            return self._break(x, t0, "invalidated_tilt", {}, ms)
        seen = sight.age(now) <= c.fresh
        if track is not None and track.visible:
            self.q_seen = q.copy()
        dt, self.last = 0.0 if self.last is None else now - self.last, now
        gate = self._gate(now) if self.phase in ("follow", "go_in") else {}
        # ---- in: finish, unless a new look says no
        if self.phase == "go_in":
            if now >= self.motion.end:
                self.phase = "contact"
                return self._out(gate, ms)
            if gate["ok"]:
                if track is not None and track.visible and sight.off(self.H) > c.dead:
                    self._replan(x, t0, near=True, ms=ms)            # the goal moves with the thing; else the old one still holds
                return self._out(self._gate(now), ms)
            self.motion, self.phase = self._wait(x, t0), "wait"
            return self._out(gate, ms)
        # ---- outside
        if self.phase == "follow" and not seen and not gate["ok"]:
            self.motion, self.phase = self._wait(x, t0), "wait"
        elif seen and (self.phase != "follow" or gate["aim"] or sight.off(self.H) > c.dead):
            self._replan(x, t0, near=False, ms=ms)
        elif self.motion is None:
            self.motion, self.phase = self.plan_.stop(x, t0), "wait"
        elif self.phase == "wait" and not seen and now >= self.motion.end:
            self.motion = self._wait(x, t0)
        if self.phase == "wait":
            self.waited += dt
            none_left = seen and self.failed >= set(self.bank.order(None, sight.eps0))
            if none_left:                                            # no way to any grasp works, from rest and from a free place
                return self._break(x, t0, "grasp_bank_exhausted", gate, ms)
            if self.waited > c.patience:                             # waiting did not help
                return self._break(x, t0, "occlusion_timeout", gate, ms)
            return self._out(gate, ms)
        gate, start = self._gate(now), self.reach.cuts[1]
        if t0 >= start:                                              # before the thing: the one question
            if gate["ok"]:
                late = t0 > start + 1e-9                             # it has been waiting there, at rest
                self.motion, self.phase = Motion(t0, self.reach.pieces[1:]) if late else self.reach, "go_in"
            else:
                self.waited += dt                                    # it stands ready and is not let in
                if self.waited > c.patience:
                    return self._break(x, t0, "occlusion_timeout", gate, ms)
                if not seen:
                    self.motion, self.phase = self._wait(x, t0), "wait"
        return self._out(gate, ms)

    def _replan(self, x, t0, *, near, ms):
        """The grasp in use in the way it is used first, then all ways to all grasps in turn, as many as fit in the budget (the rest
        next time). Sets motion, grasp and goal if one works."""
        t, sight, longest, k0 = time.perf_counter(), self.tracker.sight, 0.0, self.grasp
        out = self.motion is None or (self.phase == "wait" and self.now >= self.motion.end)       # at rest, away from the thing
        if not out or self.H_failed is None or sight.shape.gap(sight.T, self.H_failed) > self.cfg.dead:
            self.asked, self.failed, self.H_failed = set(), set(), sight.T       # what failed elsewhere says nothing about here
        rank = self.bank.order(k0, sight.eps0)
        todo = [(k0, self.goal)] if k0 in rank and self.goal is not None else []
        if not near:
            todo += [(k0, None)] * len(todo) + [u for u in self.queue if u[0] in rank and u[0] != k0]
            have = {k for k, _ in todo} | self.failed
            todo += [(k, None) for k in rank if k not in have]
        n = 0
        while todo:
            t1 = time.perf_counter()
            if n and t1 - t + longest > self.cfg.budget:
                break
            (k, way), r, n = todo.pop(0), None, n + 1
            if way is None:
                if out:
                    self.asked.add(k)
                todo[:0] = [(k, w) for w in self._ways(k, x)]
            else:
                r = self._try(k, way, x, t0, near)
            longest = max(longest, time.perf_counter() - t1)
            if r is None:
                if k in self.asked and all(u[0] != k for u in todo):
                    self.failed.add(k)                             # every way to it was tried from here
                continue
            m, self.goal, self.pre, direct = r
            self.grasp, self.H, self.queue = k, sight.T, []
            if direct:
                self.motion = m
            else:                                                  # up to the place before the thing; the rest needs leave
                self.reach, self.motion, self.phase = m, Motion(m.t0, m.pieces[:1]), "follow"
            ms["replan"] = 1e3 * (time.perf_counter() - t)
            return
        self.queue = todo
        if not near:
            if self.phase == "follow":                             # nothing here: back to where it was last seen whole
                self.motion = self._wait(x, t0)
            elif self.motion is None:
                self.motion = self.plan_.stop(x, t0)
            self.phase, self.grasp, self.goal = "wait", None, None
        ms["replan"] = 1e3 * (time.perf_counter() - t)
