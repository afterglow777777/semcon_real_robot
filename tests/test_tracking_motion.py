"""Pure CPU checks of incremental motion changes. No device or planner is constructed."""
from concurrent.futures import Future
import importlib.util
import os
from pathlib import Path
import math
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivers import Arm
from tracking_motion import collision_free, revise, warp

spec = importlib.util.spec_from_file_location("_offline_tracking_worker", ROOT / "real_worker.py")
W = importlib.util.module_from_spec(spec)
with patch("os.dup2"), patch.dict(sys.modules, ufca_ik=Mock()), patch.dict(
        os.environ, SEMCON_REAL_CONFIG=str(ROOT / "config.py"), SEMCON_ARM_SIDE="left"):
    spec.loader.exec_module(W)
W.RPC_OUT.close()
C = W.C


def joints(x):
    return np.array([x, 0., 0., 0., 0., 0.])


def pose(x, y, z, yaw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    T[:3, 3] = (x, y, z)
    return T


class RevisionTest(unittest.TestCase):
    def setUp(self):
        self.dt = 0.01
        self.old = np.linspace(joints(0), joints(-0.5), 101)
        self.prev = (self.old, self.dt, 100.)
        self.cfg = SimpleNamespace(**{key: getattr(C, key) for key in (
            "Q_LOWER", "Q_UPPER", "KIN_SIGN", "MOTOR_ZERO_RAD", "MOTOR_LIMITS_RAD",
            "TRACK_COMMIT_LEAD_S", "JOINT_SPEED_MAX")})

    def plan(self, goal=0.6, check=lambda _: True, now=100.2):
        return revise(self.prev, joints(goal), self.cfg, check, now=now)

    def test_revise_preserves_prefix_and_extends_a_saturated_motion(self):
        original = self.old.copy()
        seen = []
        r = self.plan(check=lambda q: seen.append(q) is None)
        changed, dt, start = r.trajectory
        self.assertEqual((dt, start), self.prev[1:])
        self.assertGreaterEqual(r.first_change, 100.2 + self.cfg.TRACK_COMMIT_LEAD_S - 1e-8)
        n = round((r.first_change - start) / dt)
        np.testing.assert_array_equal(changed[:n + 1], original[:n + 1])
        np.testing.assert_array_equal(self.old, original)
        self.assertGreater(len(changed), len(original))
        np.testing.assert_allclose(changed[-1], joints(-0.6))
        np.testing.assert_allclose(seen[0][-1], joints(0.6))
        velocity = np.max(np.abs(np.diff(changed, axis=0))) / dt
        self.assertLessEqual(velocity, self.cfg.JOINT_SPEED_MAX + 1e-8)
        self.assertLessEqual(r.peak_rad_s, self.cfg.JOINT_SPEED_MAX + 1e-8)

    def test_reject_late_invalid_out_of_motor_range_and_blocked(self):
        for target in [np.nan, np.inf, C.Q_UPPER[0] + 0.01]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.plan(target)
        with self.assertRaises(ValueError):
            self.plan(now=100.99)
        with self.assertRaises(ValueError):
            self.plan(check=lambda q: False)
        self.cfg.MOTOR_ZERO_RAD = [-2.7, 0., 0., 0., 0., 0.]
        with self.assertRaises(ValueError):
            self.plan()

    def test_atomic_install_rejects_expired_and_replaced_schedules(self):
        arm = Arm.__new__(Arm)
        arm.hub = SimpleNamespace(lock=threading.Lock(), _traj=self.prev)
        self.assertIs(arm.snapshot_trajectory(), self.prev)
        r = self.plan()
        with patch("tracking_motion.time.perf_counter", return_value=r.first_change):
            self.assertFalse(arm.install_revision(r))
        self.assertIs(arm.snapshot_trajectory(), self.prev)
        with patch("tracking_motion.time.perf_counter", return_value=r.first_change - 0.001):
            arm.hub._traj = (self.old.copy(), self.dt, self.prev[2])
            self.assertFalse(arm.install_revision(r))
            arm.hub._traj = self.prev
            self.assertTrue(arm.install_revision(r))
            self.assertIs(arm.snapshot_trajectory(), r.trajectory)
            self.assertFalse(arm.install_revision(r))

    def test_collision_checks_mid_path_and_final_point(self):
        qs = np.linspace(joints(0), joints(0.20), 101)
        controller = Mock()
        controller.pure.pc_collision_mm.return_value = 0.
        controller.links_vs_mm.return_value = 0.

        def ok():
            return collision_free(controller, qs, 0.05, "env", "target", 2.)

        self.assertTrue(ok())
        controller.pure.pc_collision_mm.side_effect = lambda q, **k: (
            4. if k["env_tree"] == "env" and k["check_fingers"] and 0.075 <= q[0] <= 0.090 else 0.)
        self.assertFalse(ok())
        controller.pure.pc_collision_mm.side_effect = None
        controller.links_vs_mm.side_effect = lambda q, *_: 3. if q[0] == 0.20 else 0.
        self.assertFalse(ok())

    def test_short_bend_single_point_and_contact_clearance(self):
        c = Mock()
        c.links_vs_mm.return_value = 0.
        c.pure.pc_collision_mm.side_effect = lambda q, **kw: (
            4. if kw["check_fingers"] and kw["env_tree"] == "target" and q[0] >= 0.018 else 0.)
        path = np.array([joints(x) for x in (0., 0.003, 0.018, 0.)])
        self.assertFalse(collision_free(c, path, 0.05, "env", "target", 2.))
        self.assertFalse(collision_free(c, path[2:3], 0.05, "env", "target", 2.))
        self.assertFalse(collision_free(c, path[:0], 0.05, "env", "target", 2.))
        self.assertTrue(collision_free(c, path, 0.05, "env", "target", 2., entering=True))
        c.links_vs_mm.return_value = 4.
        self.assertFalse(collision_free(c, path, 0.05, "env", "target", 2., entering=True))


def immediate(call, *args):
    """Publish a completed future for deterministic tests of the control loop."""
    result = Future()
    try:
        result.set_result(call(*args))
    except Exception as exc:
        result.set_exception(exc)
    return result


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(W.time, "sleep", return_value=None))
        self.enterContext(patch.object(W._TRACKING_POOL, "submit", side_effect=immediate))
        s = self.s = W.SessionReal.__new__(W.SessionReal)
        s.dry_run = s.record_video = s._shadow_holding = False
        s._hardware_live = True
        s.hw = threading.RLock()
        s._shadow_phase = s.monitor = s._interrupt_file = None
        s.shadow_log = {}
        s.table_z = 0.037
        s.arm, s.pure, s.official = Mock(), Mock(), Mock()
        s._arm_reset, s._after_step = Mock(), Mock()
        s.q = Mock(return_value=joints(0.))
        s._arm_guard_pts_w = Mock(return_value=np.empty((0, 3)))
        self.qp = joints(0.1)
        s.solve_ik_all = Mock(side_effect=[self.qp[None], joints(0.12)[None]])
        s.env_tree = Mock(return_value="tree")
        s.pure.pc_collision_mm.return_value = 0.
        s.pure.segment_collision_mm.return_value = 0.
        s.links_vs_mm = Mock(return_value=0.)
        s.goals = Mock(return_value=([dict()], {}))
        s.official.plan_joint_waypoints_traj.return_value = (np.zeros((201, 6)), 0.01)
        s.arm.snapshot_trajectory.side_effect = lambda: (np.zeros((201, 6)), 0.01, time.perf_counter())
        self.original = pose(0.44, -0.12, 0.09, 20)
        self.moved = pose(0.46, -0.115, 0.091, 35)
        self.local = pose(0.014, -0.003, -0.011, 22)
        self.local[:3, :3] = self.local[:3, :3] @ np.diag([1., -1., -1.])
        pts = np.random.default_rng(7).uniform(-0.022, 0.022, (32, 3))
        self.payload = dict(
            T_w_obj_0=self.original.tolist(), local_pts=pts.tolist(), L_long=0.067, L_short=0.048,
            local_grasps=[dict(T_local=self.local.tolist(), open_w=0.046)], back_m=0.075,
            height=0.04, rgb_mean=[50] * 3, rgb_std=[30] * 3, hsv_mean=[0, 0, 50],
            place=dict(end_w=[1., 0., 0.]))
        self.tracker = W.RealtimeRGBDObjectTracker(self.payload, np.eye(3), np.eye(4), s.table_z)
        self.tracker._observe = Mock(return_value=(self.moved, 0.001))
        self.enterContext(patch.object(W, "RealtimeRGBDObjectTracker", return_value=self.tracker))
        cam = Mock()
        sequence = iter(range(1, 20))
        cam.latest_rgbd_with_seq.side_effect = lambda: (None, None, next(sequence), time.monotonic())
        s.cams = dict(front=cam)
        s.move_linear = Mock(return_value=dict(ok=True))

    def revision(self):
        return self.s._tracking_revision(dict(T_w_obj=self.moved), self.s.arm.snapshot_trajectory(),
                                         self.payload, "protected")

    def test_revised_contact_preserves_local_pose_held_cloud_and_end_direction(self):
        _, contact, qp, delta = self.revision()
        np.testing.assert_allclose(qp, self.qp)
        np.testing.assert_allclose(contact, self.moved @ self.local)
        initial_world_pts = warp(self.payload["local_pts"], self.original)
        updated = warp(initial_world_pts, delta)
        np.testing.assert_allclose(updated, warp(self.payload["local_pts"], self.moved))
        np.testing.assert_allclose(self.s.env_tree.call_args.args[0], updated)
        args = self.s.goals.call_args.args
        np.testing.assert_allclose(args[1], self.s.held_pts(initial_world_pts, self.original @ self.local))
        np.testing.assert_allclose(args[2]["end_local"], (self.original @ self.local)[:3, :3].T @ [1., 0., 0.])
        np.testing.assert_allclose(self.s.solve_ik_all.call_args_list[0].args[0][:3, 3],
                                   contact[:3, 3] - self.payload["back_m"] * contact[:3, 2])

    def test_unreachable_placement_and_entry_obstacle_fail_before_install(self):
        self.s.goals.return_value = ([], {})
        with self.assertRaises(ValueError):
            self.revision()
        self.s.solve_ik_all.side_effect = [self.qp[None], joints(0.12)[None]]
        self.s.pure.segment_collision_mm.return_value = W.COL_MM + 1.
        with self.assertRaises(ValueError):
            self.revision()
        self.s.arm.install_revision.assert_not_called()

    def approach(self, accept):
        s = self.s

        def install(revision):
            self.assertEqual(self.tracker.updates_applied, 0)
            if accept:
                s.q.return_value = self.qp
            return accept

        s.arm.install_revision.side_effect = install
        s.arm.trajectory_done.side_effect = lambda: bool(s.arm.install_revision.called)
        return s.dynamic_grasp_approach([joints(0), joints(0)], 2., self.original @ self.local,
                                        track_payload=self.payload, env_pts_w=[[0., 0., 0.]])

    def test_worker_installs_then_commits_then_enters(self):
        r = self.approach(True)
        self.assertTrue(r["ok"], r)
        self.assertEqual(self.tracker.updates_applied, 1)
        self.assertEqual(r["track_updates"], 1)
        self.assertEqual(r["track_events"][0]["frame_seq"], 2)
        np.testing.assert_allclose(r["T_con_final"], self.moved @ self.local)
        np.testing.assert_allclose(self.s.move_linear.call_args.args[0], self.moved @ self.local)
        np.testing.assert_allclose(np.asarray(r["object_delta"]) @ self.original, self.moved, atol=1e-12)
        self.s.arm.stop_trajectory_and_hold.assert_not_called()

    def test_worker_never_enters_after_rejected_install(self):
        r = self.approach(False)
        self.assertFalse(r["ok"])
        self.assertEqual(self.tracker.updates_applied, 0)
        self.s.arm.stop_trajectory_and_hold.assert_called_once()
        self.s.move_linear.assert_not_called()

    def test_expired_frame_rejected_after_validation(self):
        now = [1.]
        self.enterContext(patch.object(W.time, "monotonic", side_effect=lambda: now[0]))
        real_revision = self.s._tracking_revision

        def slow_check(*args):
            valid = real_revision(*args)
            now[0] += C.TRACK_MAX_FRAME_AGE_S + 0.01
            return valid

        self.s._tracking_revision = slow_check
        r = self.approach(True)
        self.assertFalse(r["ok"])
        self.assertEqual(self.tracker.updates_applied, 0)
        self.s.arm.install_revision.assert_not_called()
        self.s.move_linear.assert_not_called()

    def test_missing_reference_stops_before_trajectory(self):
        self.tracker.reference_error = "reference_camera_mismatch"
        r = self.approach(True)
        self.assertFalse(r["ok"])
        self.assertTrue(r["review_required"])
        self.s.arm.start_trajectory.assert_not_called()
        self.s.move_linear.assert_not_called()

    def test_unconfirmed_motion_or_lost_target_at_last_frame_blocks_entry(self):
        for last in (None, (self.moved, 0.001)):
            self.tracker._observe.side_effect = [(self.original, .001), last]
            self.tracker._last_frame_id = None
            self.s.arm.trajectory_done.side_effect = [False, False, False, True, True]
            r = self.s.dynamic_grasp_approach([joints(0), joints(0)], 2., self.original @ self.local,
                                              track_payload=self.payload)
            self.assertFalse(r["ok"])
            self.assertIn("unconfirmed", r["detail"])
            self.s.move_linear.assert_not_called()

    def test_invalid_joint_feedback_prevents_entry(self):
        self.s.arm.trajectory_done.return_value = True
        self.s.q.return_value = joints(np.nan)
        r = self.s.dynamic_grasp_approach([joints(0), self.qp], 2., self.original @ self.local,
                                          track_payload=self.payload)
        self.assertFalse(r["ok"])
        self.assertEqual(r["event"], "not_reached")
        self.s.move_linear.assert_not_called()

    def test_worker_follows_hand_moved_object_up_to_20cm_and_rotations(self):
        # 12 cm translation + 45 deg rotation should be smoothly followed with Ruckig!
        moved_big = pose(0.56, -0.10, 0.09, 65)
        self.tracker._observe.return_value = (moved_big, 0.002)
        r = self.approach(True)
        self.assertTrue(r["ok"], r)
        self.assertFalse(self.tracker.needs_reobserve)
        self.assertEqual(r["track_updates"], 1)
        np.testing.assert_allclose(r["T_con_final"], moved_big @ self.local)

    def test_worker_reobserves_after_confirmed_jump(self):
        # Beyond max single-step follow threshold (> 20 cm teleport) triggers reobserve
        self.tracker._observe.return_value = (pose(0.70, -0.12, 0.09, 20), 0.002)
        r = self.approach(True)
        self.assertFalse(r["ok"])
        self.assertTrue(self.tracker.needs_reobserve)
        self.s.arm.install_revision.assert_not_called()
        self.s.move_linear.assert_not_called()

    def test_stationary_driver_cannot_report_reached(self):
        s = self.s
        s.arm.trajectory_done.return_value = True
        s.official.plan_joint_waypoints_traj.return_value = (np.linspace(joints(0), self.qp, 41), 0.01)
        r = s.exec_path([joints(0), self.qp], 0.4)
        self.assertFalse(r["ok"])
        self.assertEqual(r["event"], "not_reached")
        self.assertAlmostEqual(r["err_rad"], 0.1)

    def test_revise_from_rest_plans_c2_chase_without_already_ending(self):
        from tracking_motion import revise_from_rest

        q0_mot = np.zeros(6, dtype=float)
        rev = revise_from_rest(q0_mot, self.qp, C, lambda q, sample_padding=0.0: True, dt=0.01)
        arr, dt, _ = rev.trajectory
        self.assertGreaterEqual(len(arr), 3)
        self.assertEqual(dt, 0.01)
        np.testing.assert_allclose(arr[0], q0_mot, atol=1e-9)
        np.testing.assert_allclose((arr[-1] - C.MOTOR_ZERO_RAD) * C.KIN_SIGN, self.qp, atol=1e-6)

    def test_end_of_approach_chase_executes_cleanly(self):
        s = self.s
        # Simulate trajectory almost finished (only 2 samples remaining -> revise() raises "already ending")
        s.arm.snapshot_trajectory.side_effect = lambda: (np.zeros((2, 6)), 0.01, time.perf_counter())
        chased = {"n": 0}

        def _on_blend(q_kin, dt_s=0.01, blend_s=0.10):
            chased["n"] += 1
            s.q.return_value = self.qp

        s.arm.blend_trajectory.side_effect = _on_blend
        s.arm.trajectory_done.side_effect = lambda: chased["n"] > 0
        r = s.dynamic_grasp_approach([joints(0), joints(0)], 2., self.original @ self.local,
                                     track_payload=self.payload, env_pts_w=[[0., 0., 0.]])
        self.assertTrue(r["ok"], r)
        self.assertEqual(chased["n"], 1)
        self.assertEqual(r["track_updates"], 1)

    def test_stopped_object_speed_decays_before_arm_occlusion(self):
        s = self.s
        now = [10.0]
        self.enterContext(patch.object(W.time, "monotonic", side_effect=lambda: now[0]))
        s.cams["front"].latest_rgbd_with_seq.side_effect = lambda: (None, None, next(seq_it), now[0])
        seq_it = iter(range(1, 50))
        occ_flag = {"on": False}
        s._arm_occludes_target = Mock(side_effect=lambda *a, **kw: occ_flag["on"])
        installed = {"n": 0}

        def _install(rev):
            installed["n"] += 1
            s.q.return_value = self.qp
            return True

        s.arm.install_revision.side_effect = _install
        # First 3 frames update object (object moved); then object stops and 0.6s passes before arm enters occlusion;
        # arm must NOT falsely abort with "moving object occluded too long before contact".
        step_i = {"k": 0}

        def _done():
            step_i["k"] += 1
            if installed["n"] >= 1 and step_i["k"] == 6:
                now[0] += 0.50
                occ_flag["on"] = True
            if step_i["k"] == 9:
                now[0] += 0.25
            return step_i["k"] >= 11

        s.arm.trajectory_done.side_effect = _done
        r = s.dynamic_grasp_approach([joints(0), joints(0)], 2., self.original @ self.local,
                                     track_payload=self.payload, env_pts_w=[[0., 0., 0.]])
        self.assertTrue(r["ok"], r)
        self.s.arm.stop_trajectory_and_hold.assert_not_called()

    def test_tracking_rejects_sudden_z_jump_and_j6_unwrap(self):
        jumped_z = self.original.copy()
        jumped_z[2, 3] += 0.12
        with self.assertRaisesRegex(ValueError, "height jumped"):
            self.s._tracking_revision(dict(T_w_obj=jumped_z), self.s.arm.snapshot_trajectory(),
                                      self.payload, "protected")
        # Huge J6 wrap jump (>2.2 rad) with no valid symmetric branch must be rejected instead of spinning wrist
        bad_j6 = self.qp.copy()
        bad_j6[5] = 2.9
        self.s.solve_ik_all = Mock(side_effect=[bad_j6[None], bad_j6[None]])
        with self.assertRaisesRegex(ValueError, "continuous IK branch"):
            self.revision()

    def test_register_pose_25d_suppresses_cylinder_yaw_jitter(self):
        from object_tracker import compute_object_frame, register_pose_25d

        rng = np.random.default_rng(123)
        th = rng.uniform(0, 2 * np.pi, 320)
        rad = rng.uniform(0.0, 0.022, 320)
        pts = np.column_stack([rad * np.cos(th), rad * np.sin(th), rng.uniform(0.01, 0.03, 320)])
        fi = compute_object_frame(pts)
        # Add small stereo noise to cylinder cloud — yaw must remain locked to prior_T
        noisy = pts + rng.normal(0.0, 0.0007, pts.shape)
        pose_fit, rmse = register_pose_25d(fi.local_pts, noisy, fi.L_long, fi.L_short, prior_T=fi.T_obj)
        self.assertIsNotNone(pose_fit)
        cos_yaw = float(np.clip(pose_fit[0, 0] * fi.T_obj[0, 0] + pose_fit[1, 0] * fi.T_obj[1, 0], -1.0, 1.0))
        self.assertLess(math.degrees(math.acos(cos_yaw)), 1.0)

    def test_rrt_low_profile_blocks_skyward_posture(self):
        from planner import PureRGBDController

        ctrl = PureRGBDController(W.MODEL, float(C.TABLE_Z), C.Q_PHOTO, seed=9)
        ctrl.q_lo, ctrl.q_hi = W.Q_LO, W.Q_HI
        q_start = np.zeros(6)
        q_goal = np.deg2rad([-42.1, -101.5, -84.7, 66.4, -8.3, -50.1])
        q_mid = 0.5 * (q_start + q_goal)
        p_blk = W.MODEL.fk(q_mid)[:3, 3]
        blk = [p_blk + np.array([dx, dy, dz]) for dx in (-0.03, 0, 0.03) for dy in (-0.03, 0, 0.03) for dz in (-0.03, 0, 0.03)]
        tree = ctrl._build_env_tree(blk)
        path, ok = ctrl.plan_rrt_connect(q_start, q_goal, open_w=0.075, env_tree=tree, col_tol_mm=3.0)
        self.assertTrue(ok)
        max_gz = max(float(W.MODEL.fk(q)[2, 3]) for q in path)
        self.assertLessEqual(max_gz, 0.42)


if __name__ == "__main__":
    unittest.main()
