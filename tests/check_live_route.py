"""Exercise the B601 route refresh with a new obstacle on the old path, no hardware."""

import sys
import unittest
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools

from planner import PureRGBDController
from robot_model import RobotModel
from semcon_components.online_follow.route import LiveRoute


class LiveRouteTest(unittest.TestCase):
    def setUp(self):
        self.q = np.array([1.0, -1.779, -1.808, 1.346, 0.0, 0.0])
        self.goal = self.q.copy()
        self.goal[0] -= 0.42
        self.checker = PureRGBDController(RobotModel(), 0.05, self.q)
        self.route = LiveRoute([self.q, self.goal])

    def tip(self, q):
        tcp = self.checker.model.fk(q)
        return tcp[:3, 3] + 0.03 * tcp[:3, 0]

    def test_stationary_target_new_obstacle(self):
        tree = cKDTree([self.tip((2 * self.q + self.goal) / 3)])
        self.assertIsNone(self.route.inspect(self.checker, self.q, self.goal, 0.06, None))
        self.assertEqual(self.route.inspect(self.checker, self.q, self.goal, 0.06, tree), "blocked")
        self.route.search(self.checker, self.q, self.goal, 0.06, tree, monotonic() + 2)
        self.assertTrue(self.route.via)
        points = [self.q, *self.route.via, self.goal]
        for a, b in itertools.pairwise(points):
            self.assertTrue(self.route.clear(self.checker, a, b, 0.06, tree))
        self.assertEqual(self.route.inspect(self.checker, self.q, self.goal + 0.04, 0.06, None), "direct")
        self.assertFalse(self.route.via)

    def test_failure_never_installs_fallback(self):
        tree = cKDTree([self.tip(self.goal)])
        with self.assertRaisesRegex(RuntimeError, "obstructed"):
            self.route.search(self.checker, self.q, self.goal, 0.06, tree, monotonic() + 2)
        with self.assertRaises(TimeoutError):
            self.route.search(self.checker, self.q, self.goal, 0.06, None, monotonic() - 1)
        self.assertEqual(self.route.changes, 0)


if __name__ == "__main__":
    unittest.main()
