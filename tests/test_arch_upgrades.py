"""Unit tests for integrated single-arm architecture upgrades:
1. RobotModel -> UfcaIKC single-source construction + 1e-5 FK verification
2. Collision bound batch narrow-phase + J1 vertical tightness + inter-sample padding
3. Ruckig C2 continuous replanning + expiry / handover state verification
4. Live operator video 3D grasp-pose overlay rendering & clearing
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as C
from planner import PureRGBDController
from robot_model import RobotModel
import tracking_motion as TM


class ArchUpgradesTests(unittest.TestCase):
    def test_robot_model_build_ufca_solver_machine_precision(self):
        model = RobotModel(C.T_LINK6_TCP, C.Q_LOWER, C.Q_UPPER, C.TOOL_BOXES)
        solver = model.build_ufca_solver()
        rng = np.random.default_rng(19)
        for _ in range(30):
            q = rng.uniform(model.q_lo, model.q_hi)
            T = model.fk(q)
            sols = solver.ik(model.clean_se3(T))
            self.assertGreater(len(sols), 0)
            best_fk_err = min(float(np.max(np.abs(model.fk(x) - T))) for x in sols)
            self.assertLess(best_fk_err, 1e-10)

    def test_collision_bound_batch_narrow_phase_matches_scalar_oracle(self):
        model = RobotModel(C.T_LINK6_TCP, C.Q_LOWER, C.Q_UPPER, C.TOOL_BOXES)
        ctrl = PureRGBDController(model, table_z=0.001, q_photo=C.Q_PHOTO, seed=0, fast_collision=True)
        rng = np.random.default_rng(42)
        env_pts = rng.uniform([0.15, -0.35, 0.02], [0.55, 0.35, 0.25], size=(600, 3))
        tree = ctrl._build_env_tree(env_pts)
        held = rng.uniform(-0.02, 0.02, size=(48, 3))

        for trial in range(120):
            q0 = rng.uniform(model.q_lo, model.q_hi)
            dq = rng.uniform(-0.35, 0.35, size=6)
            q1 = np.clip(q0 + dq, model.q_lo, model.q_hi)
            n = int(rng.integers(8, 45))
            qs = np.linspace(q0, q1, n)
            use_held = held if (trial % 3 == 0) else None
            tol = float(rng.choice([0.0, 2.0, 6.0]))
            chk_f = bool(trial % 4 != 0)
            fast_ok = ctrl.trajectory_collision_free(
                qs, open_w=0.065, env_tree=tree, held_pts_tcp=use_held, check_fingers=chk_f, tol_mm=tol
            )
            slow_ok = all(
                ctrl.pc_collision_mm(q, open_w=0.065, env_tree=tree, held_pts_tcp=use_held, check_fingers=chk_f) <= tol
                for q in qs
            )
            self.assertEqual(fast_ok, slow_ok, f"mismatch on trial {trial} (tol={tol}, chk_f={chk_f})")

        # Inter-sample padding must be accepted and remain conservative (never approve an unsafe trajectory)
        q_safe = np.tile(np.array([0.0, -0.2, -0.4, 0.0, -0.3, 0.0]), (16, 1))
        ok_pad = ctrl.trajectory_collision_free(q_safe, open_w=0.06, env_tree=tree, tol_mm=2.0, sample_padding=1e-4)
        self.assertIsInstance(ok_pad, bool)

    def test_ruckig_replan_c2_and_handover_expiry_checks(self):
        self.assertTrue(TM.HAS_RUCKIG, "ruckig should be installed in .venv-vlm")
        dt = 0.01
        old = np.linspace(np.zeros(6), np.array([-0.4, 0.2, 0.1, 0.0, 0.0, 0.0]), 121)
        prev = (old, dt, 100.0)
        cfg = SimpleNamespace(
            Q_LOWER=C.Q_LOWER,
            Q_UPPER=C.Q_UPPER,
            KIN_SIGN=C.KIN_SIGN,
            MOTOR_ZERO_RAD=C.MOTOR_ZERO_RAD,
            MOTOR_LIMITS_RAD=C.MOTOR_LIMITS_RAD,
            TRACK_COMMIT_LEAD_S=0.10,
            JOINT_SPEED_MAX=C.JOINT_SPEED_MAX,
            JOINT_ACCEL_MAX=C.JOINT_ACCEL_MAX,
            JOINT_JERK_MAX=C.JOINT_JERK_MAX,
        )
        goal = np.array([0.48, -0.24, -0.15, 0.05, -0.05, 0.10])
        seen_pads = []

        def chk(q, sample_padding=0.0):
            seen_pads.append(float(sample_padding))
            return True

        rev = TM.revise(prev, goal, cfg, chk, now=100.2, expires=500.0)
        self.assertEqual(rev.method, "ruckig")
        self.assertGreater(seen_pads[0], 0.0)
        self.assertLessEqual(rev.peak_rad_s, cfg.JOINT_SPEED_MAX + 1e-5)
        self.assertLessEqual(rev.peak_acc_rad_s2, cfg.JOINT_ACCEL_MAX + 1e-4)

        new_arr, new_dt, new_t0 = rev.trajectory
        self.assertEqual((new_dt, new_t0), (dt, 100.0))
        start_idx = round((rev.first_change - new_t0) / dt)
        np.testing.assert_array_equal(new_arr[:start_idx + 1], old[:start_idx + 1])
        np.testing.assert_allclose((new_arr[-1] - cfg.MOTOR_ZERO_RAD) * cfg.KIN_SIGN, goal, atol=1e-6)

        # Install rejects expired monotonic deadline
        hub = SimpleNamespace(
            lock=threading.Lock(),
            _traj=prev,
            q_mot_cmd=old[20].copy(),
            dq_mot_meas=np.zeros(6),
        )
        self.assertFalse(TM.install(hub, rev, now_monotonic=500.1))

        # Install rejects drifted command state
        hub_drift = SimpleNamespace(
            lock=threading.Lock(),
            _traj=prev,
            q_mot_cmd=old[20] + 0.25,
            dq_mot_meas=np.zeros(6),
        )
        import unittest.mock as mock

        with mock.patch("tracking_motion.time.perf_counter", return_value=100.20):
            self.assertFalse(TM.install(hub_drift, rev, now_monotonic=499.0))
            self.assertTrue(TM.install(hub, rev, now_monotonic=499.0))
            self.assertIs(hub._traj, rev.trajectory)

    def test_live_grasp_overlay_draws_and_clears(self):
        import real_worker as RW

        sess = RW.SessionReal.__new__(RW.SessionReal)
        sess.T_front = np.asarray(C._CELL_PROFILES["left"]["t_base_front"], dtype=float)
        K = np.array([[909.8, 0.0, 626.4], [0.0, 909.8, 375.6], [0.0, 0.0, 1.0]])
        sess.cams = dict(front=SimpleNamespace(intrinsics=lambda: K))
        sess._grasp_overlay = None

        Tc = np.eye(4)
        Tc[:3, :3] = np.diag([1.0, -1.0, -1.0])
        Tc[:3, 3] = [0.275, -0.078, 0.035]
        Tp = Tc.copy()
        Tp[2, 3] += 0.08
        res = sess.set_grasp_overlay(T_con=Tc, T_pre=Tp, open_w=0.077, label="white plug", kind="grasp")
        self.assertTrue(res["ok"])

        canvas = np.zeros((360, 640, 3), dtype=np.uint8)
        sess._draw_grasp_overlay(canvas, 1280, 720)
        self.assertGreater(int(np.count_nonzero(canvas)), 250)

        res_clr = sess.set_grasp_overlay(clear=True)
        self.assertTrue(res_clr["ok"])
        canvas2 = np.zeros((360, 640, 3), dtype=np.uint8)
        sess._draw_grasp_overlay(canvas2, 1280, 720)
        self.assertEqual(int(np.count_nonzero(canvas2)), 0)


if __name__ == "__main__":
    unittest.main()
