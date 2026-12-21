"""No drivers. Fixtures use the uncalibrated model in this repo."""

import unittest
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from .bench_single import setup
from .single import Rejected, transport


class SingleTests(unittest.TestCase):
    def setUp(self):
        self.arm, self.x, tree = setup()
        self.start = self.arm.model.fk(self.x[0])
        self.goal = self.start.copy()
        self.goal[0, 3] += 0.009
        self.kw = dict(
            revision=("cup", 7, 2), expires=monotonic() + 2, tree=tree, open_w=0.04, held_pts_tcp=None
        )

    def plan(self):
        return self.arm.replan(self.x, self.goal, **self.kw)

    def test_cache_rotation_and_offset(self):
        obj = np.eye(4)
        obj[1, 3] = 0.5
        moved = obj.copy()
        moved[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
        moved[0, 3] = 0.08
        group = np.stack([self.start, self.goal])
        result = transport(obj, moved, group)
        np.testing.assert_allclose(np.linalg.inv(moved) @ result, np.linalg.inv(obj) @ group, atol=1e-8)
        moved[2, 2] = -1.0
        with self.assertRaises(ValueError):
            transport(obj, moved, group)

    def test_moving_start(self):
        self.x[1, 0] = 0.02
        path = self.plan()
        np.testing.assert_allclose(path.states[0], self.x, atol=1e-7)
        np.testing.assert_allclose(self.arm.model.fk(path.states[-1, 0]), self.goal, atol=1e-5)
        np.testing.assert_allclose(path.states[-1, 1:], 0.0, atol=1e-7)

    def test_late_or_superseded(self):
        p = self.plan()
        eps = np.full_like(self.x, 1e-4)
        key = self.kw["revision"]
        self.assertTrue(p.current(key, self.x, eps))
        self.assertFalse(p.current(("cup", 8, 2), self.x, eps))
        self.assertFalse(p.current(("bowl", 7, 2), self.x, eps))
        self.assertFalse(p.current(("cup", 7, 3), self.x, eps))
        self.assertFalse(p.current(key, self.x, eps, now=p.expires + 0.01))
        self.assertFalse(p.current(key, self.x + 0.02, eps))
        self.kw["expires"] = monotonic() - 1
        with self.assertRaisesRegex(Rejected, "stale"):
            self.plan()

    def test_unreachable(self):
        self.goal[2, 3] = 5.0
        with self.assertRaisesRegex(Rejected, "IK"):
            self.plan()

    def test_missing_cloud(self):
        self.kw["tree"] = None
        with self.assertRaises(Rejected):
            self.plan()

    def test_collision(self):
        tip = self.start[:3, 3] + 0.02 * self.start[:3, 0]
        self.kw["tree"] = cKDTree(tip + np.arange(5)[:, None] * 0.0001)
        with self.assertRaisesRegex(Rejected, "collision"):
            self.plan()

    def test_payload(self):
        self.kw["held_pts_tcp"] = [(np.linalg.inv(self.start) @ np.array([0.3, 0.1, 0.04, 1.0]))[:3]]
        with self.assertRaisesRegex(Rejected, "collision"):
            self.plan()


class BoundedSingleTests(SingleTests):
    """Run the same acceptance and rejection cases through the new planner."""

    def setUp(self):
        super().setUp()
        from .single import SingleArm

        self.arm = SingleArm(self.arm.checker, self.arm.limits, fast_collision=True)
