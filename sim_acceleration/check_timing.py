"""Optional dual-arm time-map tests. Run make in this directory first."""

import unittest

import numpy as np

from .timing import HZ, constrain, rollout, step, stretch, value


class TimingTests(unittest.TestCase):
    def test_free(self):
        V = value(np.ones((21, 23), bool))
        self.assertEqual(V[0, 0], 22)
        x, ok = rollout(V)
        self.assertTrue(ok)
        self.assertTrue(np.all(np.diff(x, axis=0) >= 0))

    def test_corner(self):
        V = value(np.eye(2, dtype=bool))
        self.assertTrue(np.isinf(V[0, 0]))
        self.assertFalse(rollout(V)[1])

    def test_order(self):
        F = constrain(np.ones((45, 45), bool), [(1, 4, 20)])
        V = value(F)
        self.assertEqual(V[0, 0], 60)
        x, ok = rollout(V)
        self.assertTrue(ok)
        self.assertTrue(F[tuple(np.rint(x).astype(int).T)].all())

    def test_gate(self):
        V = value(np.ones((50, 50), bool))
        x, v = np.zeros(2), np.zeros(2)
        for _ in range(60):
            self.assertTrue(step(V, x, v, [2.0, np.inf]))
        self.assertLessEqual(x[0], 2.0 + 1e-6)
        self.assertGreater(x[1], 10)
        with self.assertRaises(ValueError):
            step(V, x.astype(np.float32), v, [3, 4])
        with self.assertRaises(ValueError):
            step(V, x, v, [np.nan, 4])

    def test_peak(self):
        q = np.zeros((100, 6))
        q[47:, 1] = 0.02
        for pad in [True, False]:
            out = stretch(q, np.ones(6), pad_end=pad)
            self.assertEqual(len(out) % 6, int(not pad))
            self.assertLessEqual(abs(np.diff(out, axis=0)).max() * HZ, 1.0 + 1e-9)
            np.testing.assert_array_equal(out[[0, -1]], q[[0, -1]])
