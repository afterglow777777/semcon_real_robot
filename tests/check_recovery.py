"""CPU-only. Exercise SAM crop rejection and the new-view stability window."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semcon_components.online_follow.recovery import StableTarget, can_reseed
from semcon_components.online_follow.tracker import RigidTracker
from semcon_components.state import Frame


class Reacquisition(unittest.TestCase):
    def setUp(self):
        self.t = 0.0
        self.tracker = RigidTracker(lambda image, mask: lambda rgb: self.seg)
        seed = self.frame(upright=True)
        self.tracker.start(seed, self.seg[0])
        self.gate = StableTarget(seed, self.seg[0], self.tracker, 0.0)
        self.tracker.void = True

    def frame(self, upright=False, x=0, score=4.0, hidden=False, wrong=False, robot=False):
        self.t += 0.09
        shape = 100, 120
        rgb = np.zeros((*shape, 3), np.uint8)
        depth = np.ones(shape, np.float32)
        mask = np.zeros(shape, bool)
        body = np.s_[25:75, 48:72] if upright else np.s_[38:62, 35 + x : 85 + x]
        mask[body] = True
        depth[mask] = 0.92 if upright else 0.96
        rgb[mask] = [20, 20, 200] if wrong else [200, 20, 30]
        if hidden:
            depth[mask] = 0.0
        self.seg = mask, (0, 0), score
        K = np.array([[600.0, 0, 60], [0, 600.0, 50], [0, 0, 1.0]])
        T = np.diag([1.0, -1.0, -1.0, 1.0])
        T[2, 3] = 1.0
        return Frame(rgb, depth, K, T, self.t, mask if robot else None)

    def observe(self, **kwargs):
        frame = self.frame(**kwargs)
        self.assertEqual(self.tracker.update(frame).status, "invalidated_tilt")
        return self.gate.observe(self.tracker, frame)

    def test_accept_only_stable_new_view(self):
        for i in range(6):
            self.assertIsNone(self.observe(x=i * 3))
        for problem in [dict(score=-1), dict(hidden=True), dict(wrong=True), dict(robot=True)]:
            for _ in range(5):
                self.assertIsNone(self.observe(**problem))
            self.assertEqual(self.gate.count, 0)
            for _ in range(3):
                self.assertIsNone(self.observe())
        new = self.observe()
        self.assertIsNotNone(new, self.gate.reason)
        v, u = np.nonzero(new)
        self.assertGreater(np.ptp(u), np.ptp(v))

    def test_old_frames_cannot_complete_window(self):
        for _ in range(8):
            self.t += 0.25
            self.assertIsNone(self.observe())

    def test_semantic_restrictions(self):
        beat = SimpleNamespace(
            raw=dict(query={}, trajectory={}),
            region=[1],
            obj=[1],
            traj={"kind": "to_point"},
            stay_off=[],
            leave=[],
        )
        self.assertTrue(can_reseed(beat))
        beat.raw["query"]["region"] = {"name": "handle"}
        self.assertFalse(can_reseed(beat))
        beat.raw["query"].clear()
        beat.stay_off = ["rim"]
        self.assertFalse(can_reseed(beat))


if __name__ == "__main__":
    unittest.main()
