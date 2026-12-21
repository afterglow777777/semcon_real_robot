"""Online updates of the free-space route. No commands and no cached collision answers."""

from __future__ import annotations

import itertools
import time

import numpy as np


class LiveRoute:
    def __init__(self, path):
        self.via = [np.array(q, float) for q in path[1:-1]]
        self.end = np.array(path[-1], float)
        self.changes = self.searches = 0

    def advance(self, q):
        while self.via and np.max(abs(q - self.via[0])) < 0.006:
            self.via.pop(0)

    def next_goal(self, goal):
        return self.via[0] if self.via else goal

    @staticmethod
    def clear(checker, q, goal, gap, tree, step=0.012):
        return (
            checker.segment_collision_mm(
                q, goal, gap, tree, step_rad=step, check_fingers=True, early_stop_mm=0.0
            )
            <= 0.0
        )

    def inspect(self, checker, q, goal, gap, tree):
        # Re-target the whole route when the IK solution moves. Before dispatch
        # check the upcoming corridor even if the target did not move.
        if np.max(abs(goal - self.end)) > 0.03:
            if self.clear(checker, q, goal, gap, tree):
                self.via.clear()
                self.end = goal.copy()
                self.changes += 1
                return "direct"
            return "goal_changed"
        d = self.next_goal(goal) - q
        near = q + d * min(1.0, 0.16 / max(1e-9, np.max(abs(d))))
        if not self.clear(checker, q, near, gap, tree):
            return "blocked"
        return None

    def search(self, checker, q, goal, gap, tree, deadline):
        """Called only while holding. A rejected path never replaces the active route."""
        if self.searches >= 4:
            raise RuntimeError("route retry limit")
        self.searches += 1
        if not all(checker.pc_collision_mm(x, gap, tree, check_fingers=True) <= 0 for x in (q, goal)):
            raise RuntimeError("route start or pregrasp obstructed")
        path, ok = checker.plan_rrt_connect(
            q,
            goal,
            open_w=gap,
            env_tree=tree,
            col_tol_mm=0.0,
            max_iters=120,
            deadline=deadline,
            max_step_rad=0.02,
        )
        if (
            not ok
            or len(path) < 2
            or not np.allclose(path[0], q)
            or not np.allclose(path[-1], goal)
            or not all(
                np.isfinite(x).all() and (x >= checker.q_lo).all() and (x <= checker.q_hi).all() for x in path
            )
        ):
            raise RuntimeError("no fresh collision-free route")
        for a, b in itertools.pairwise(path):
            if time.monotonic() >= deadline or not self.clear(checker, a, b, gap, tree):
                raise RuntimeError("route expired or obstructed")
        if time.monotonic() >= deadline:
            raise RuntimeError("route expired")
        self.end = goal.copy()
        self.via = [np.array(v, float) for v in path[1:-1]]
        self.changes += 1
