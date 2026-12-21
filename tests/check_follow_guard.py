"""No model weights or devices. Verify rejected frames cannot advance or close the gripper."""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "upper/conspace")]
from robot_model import RobotModel
from semcon_components.online_follow.hardware import LiveApproach


class Driver:
    def __init__(self, folder):
        self.hw = threading.RLock()
        self.q_cmd = self.q_target = self.q()
        self.out_dir = Path(folder)
        self.commands = []
        self.table_z = 0.05

    def q(self):
        return np.array([2.2, -1.779, -1.808, 1.346, 0.0, 0.0])

    def _send(self, q):
        self.commands.append(q.copy())

    def _arm_reset(self):
        pass

    def squeeze(self, *a):
        raise AssertionError("unexpected squeeze")


class Feed:
    def __init__(self, mode):
        self.mode = mode
        self.closed = False

    def next(self, last):
        if self.mode == "lost":
            raise TimeoutError("no RGB-D")
        stamp = last + 0.01 if self.mode == "stale" else timer()
        t = SimpleNamespace(
            visible=self.mode != "hidden",
            status="invalidated_tilt" if self.mode == "tilt" else "tracking",
            state=SimpleNamespace(eps0=0.003),
        )
        T = np.eye(4)
        if self.mode == "jump":
            T[0, 3] = 0.20
        return stamp, t, T, np.empty((0, 3))

    def close(self):
        self.closed = True


def timer():
    global tick
    tick += 0.12
    return tick


class Guards(unittest.TestCase):
    def test_stop(self):
        global tick
        for mode, reason in (
            ("lost", "no RGB-D"),
            ("hidden", "stale target"),
            ("stale", "stale target"),
            ("tilt", "tilt"),
            ("jump", "tracking range"),
        ):
            with (
                self.subTest(mode=mode),
                tempfile.TemporaryDirectory() as folder,
                patch("semcon_components.online_follow.hardware.clock", timer),
            ):
                tick = 0.0
                s = Driver(folder)
                live = LiveApproach.__new__(LiveApproach)
                live.model, live.ttl = RobotModel(), 0.2
                feed = live.stream = Feed(mode)
                T = live.model.fk(s.q())
                target = T.copy()
                target[:3, 3] += .08*T[:3, 2]
                r = live.execute(
                    s,
                    target=target,
                    pre=T,
                    path=[s.q(), s.q()],
                    env=[],
                    obj=np.zeros((16, 3)),
                    width=0.04,
                    jaw=0.06,
                    force=8.0,
                    grip=3.0,
                    cap=5.0,
                    off=[],
                    leave=[],
                )
                self.assertFalse(r["ok"])
                self.assertIn(reason, r["error"])
                self.assertTrue(feed.closed and s.commands)
                for q in s.commands:
                    np.testing.assert_equal(s.q(), q)


if __name__ == "__main__":
    unittest.main()
