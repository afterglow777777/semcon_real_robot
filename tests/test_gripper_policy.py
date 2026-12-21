"""Unit tests for gripper pre-open margin, torque-hold stall confirmation, and post-release opening."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONSPACE = ROOT / "upper" / "conspace"
if str(CONSPACE) not in sys.path:
    sys.path.insert(0, str(CONSPACE))

import real_worker as RW
from semcon.v3.executor import opening


class _DummyLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeGripDev:
    def __init__(self, states: list[dict]):
        self._states = list(states)
        self._idx = 0
        self.started = False

    def start_torque_hold(self):
        self.started = True

    def status(self):
        i = min(self._idx, len(self._states) - 1)
        self._idx += 1
        return dict(self._states[i])


class GripperPolicyTests(unittest.TestCase):
    def test_opening_generous_on_open_tabletop_and_tight_inside_cavity(self):
        beat_open = SimpleNamespace(contact="two_finger", _clean_cavity_boxes=[])
        beat_cav = SimpleNamespace(contact="two_finger", _clean_cavity_boxes=[("box",)])
        beat_tip = SimpleNamespace(contact="fingertip")

        self.assertAlmostEqual(opening(beat_tip, dict(src="tip", width=0.04)), 0.010, places=4)
        # 49 mm white plug on open tabletop -> +28 mm = 77 mm
        self.assertAlmostEqual(opening(beat_open, dict(src="cavity_obb_top", width=0.049)), 0.077, places=4)
        # 22 mm small object on open tabletop -> min 52 mm
        self.assertAlmostEqual(opening(beat_open, dict(src="antipodal", width=0.022)), 0.052, places=4)
        # Inside tight cavity -> +18 mm clearance
        self.assertAlmostEqual(opening(beat_cav, dict(src="cavity_obb_top", width=0.040)), 0.058, places=4)
        # Clamped at 85 mm upper ceiling
        self.assertAlmostEqual(opening(beat_open, dict(src="antipodal", width=0.070)), 0.085, places=4)

    def test_squeeze_rejects_moving_midair_drift_and_empty_close(self):
        # Simulate slow closing drift (vel=0.20 rad/s, gap shrinking 3 mm/step) then hitting empty closed stop
        states = [
            dict(in_contact=True, empty_closed=False, elapsed_s=0.35 + 0.05 * k, gap_m=0.030 - 0.004 * k, vel_rad_s=-0.20)
            for k in range(6)
        ] + [
            dict(in_contact=False, empty_closed=True, elapsed_s=0.80, gap_m=0.002, vel_rad_s=0.0)
        ]
        sess = RW.SessionReal.__new__(RW.SessionReal)
        sess.dry_run = False
        sess.hw = _DummyLock()
        sess.grip_dev = _FakeGripDev(states)
        sess.force_cap = 14.0
        sess.force_target = None
        sess.record_video = False
        sess._interrupt_file = None
        sess._after_step = lambda: None
        sess.feel = lambda: dict(both=False, width_mm=2.0, pads_n=[0.0, 0.0])

        orig_dt = RW.DT
        RW.DT = 0.005
        try:
            res = sess.squeeze(6.0, 14.0)
        finally:
            RW.DT = orig_dt
        self.assertFalse(res["ok"])
        self.assertIn("never both touched", res["why"])

    def test_squeeze_confirms_stalled_real_object_contact(self):
        # Approach for 2 ticks, then stall cleanly on a 48 mm plug (vel <= 0.02 rad/s, gap drift <= 0.3 mm)
        states = [
            dict(in_contact=False, empty_closed=False, elapsed_s=0.10, gap_m=0.070, vel_rad_s=-0.80),
            dict(in_contact=True, empty_closed=False, elapsed_s=0.25, gap_m=0.055, vel_rad_s=-0.18),
        ] + [
            dict(in_contact=True, empty_closed=False, elapsed_s=0.35 + 0.05 * k, gap_m=0.0480 - 0.0001 * (k % 2), vel_rad_s=0.01)
            for k in range(40)
        ]
        sess = RW.SessionReal.__new__(RW.SessionReal)
        sess.dry_run = False
        sess.hw = _DummyLock()
        sess.grip_dev = _FakeGripDev(states)
        sess.force_cap = 14.0
        sess.force_target = None
        sess.record_video = False
        sess._interrupt_file = None
        sess._after_step = lambda: None
        sess.feel = lambda: dict(both=True, width_mm=48.0, pads_n=[12.0, 12.0])

        orig_dt = RW.DT
        RW.DT = 0.005
        try:
            res = sess.squeeze(6.0, 14.0)
        finally:
            RW.DT = orig_dt
        self.assertTrue(res["ok"])
        self.assertAlmostEqual(res["width_mm"], 48.0)

    def test_leave_opens_generously_even_from_narrow_grip(self):
        opened = []
        sess = RW.SessionReal.__new__(RW.SessionReal)
        sess.width_limit = 0.081
        sess.gripper_width = lambda: 0.005
        sess.open_gripper = lambda w, seconds=0.4: opened.append(float(w))
        sess.tcp_w = lambda: __import__("numpy").eye(4)
        sess.move_linear = lambda T, seconds=0.7: dict(ok=True, detail=None)

        out = sess.leave()
        self.assertTrue(out["ok"])
        self.assertEqual(len(opened), 1)
        self.assertGreaterEqual(opened[0], 0.058)


if __name__ == "__main__":
    unittest.main()
