"""CPU-only tests using synthetic RGB-D and an uninitialized camera with a fake stream."""
import json
import math
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drivers import Camera
from object_tracker import ObjectLocalGraspBank, RealtimeRGBDObjectTracker, compute_object_frame


K = np.array([[500., 0, 180], [0, 500, 150], [0, 0, 1]])
TABLE_Z = 0.037
T_W_CAM = np.diag([1., -1., -1., 1.])
T_W_CAM[2, 3] = TABLE_Z + 0.5


def view(x=0., y=0., z=0.05, yaw=0., shape="rect", color=(40, 175, 105)):
    """Render a planar object seen from above. Points are in table coordinates."""
    v, u = np.mgrid[:300, :360]
    scale = (0.5 - z) / 500.
    X, Y = (u - 180) * scale, -(v - 150) * scale
    dx, dy = X - x, Y - y
    a = math.radians(yaw)
    ax = dx * math.cos(a) + dy * math.sin(a)
    ay = -dx * math.sin(a) + dy * math.cos(a)
    if shape == "round":
        mask = dx ** 2 + dy ** 2 < 0.029 ** 2
    elif shape == "square":
        mask = (abs(ax) <= 0.03) & (abs(ay) <= 0.03)
    else:
        mask = (abs(ax) <= 0.04) & (abs(ay) <= 0.02)
    depth = np.full(u.shape, 0.5, dtype=np.float32)
    rgb = np.full((*depth.shape, 3), 135, np.uint8)
    depth[mask] = 0.5 - z
    rgb[mask] = color
    pts = np.column_stack([X[mask], Y[mask], np.full(mask.sum(), z)])
    T = T_W_CAM.copy()
    T[2, 3] -= TABLE_Z
    return SimpleNamespace(rgb=rgb, depth=depth, K=K, T_t_cam=T, pts=pts)


def tracker_for(obs):
    selected = T_W_CAM.copy()
    selected[:3, 3] = (0.014, 0.003, TABLE_Z + 0.038)
    candidates = [dict(T=np.eye(4), width=0.04)] * 2
    payload = ObjectLocalGraspBank().build_live_tracking_payload(
        obs.pts, obs, candidates, 1, selected, 0.035, 0.075, TABLE_Z)
    return RealtimeRGBDObjectTracker(payload, K, T_W_CAM, TABLE_Z), selected


def observe(tracker, obs, seq):
    return tracker.update(obs.rgb, obs.depth, frame_id=seq)


class TrackingTest(unittest.TestCase):
    def test_measurement_matches_the_planning_frame_not_the_first_live_frame(self):
        # The visible colored surface is rotated relative to the segmented footprint.
        obs = view(yaw=17)
        obs.pts = view().pts
        obs.K = dict(fx=500., fy=500., cx=180., cy=150.)
        roi = (0, 0, 365, 310)
        selected = T_W_CAM.copy()
        selected[:3, 3] = (0.01, 0., TABLE_Z + 0.03)
        payload = ObjectLocalGraspBank().build_live_tracking_payload(
            obs.pts, obs, [], 0, selected, 0.04, 0.08, TABLE_Z, sam_roi=roi)
        payload = json.loads(json.dumps(payload))
        t = RealtimeRGBDObjectTracker(payload, K, T_W_CAM, TABLE_Z, roi)
        self.assertIsNone(t.reference_error)
        self.assertGreater(t._pose_delta(t._T_tracker_ref, t.T_w_obj_init)[1], 10)
        for seq in (1, 2, 3):
            self.assertIsNone(observe(t, obs, seq))
        self.assertEqual(t.valid_observations, 3)
        self.assertFalse(t.needs_reobserve)
        # Real motion which took place during planning still counts from the original frame.
        t = RealtimeRGBDObjectTracker(payload, K, T_W_CAM, TABLE_Z, roi)
        moved = view(x=0.023, yaw=29)
        self.assertIsNone(observe(t, moved, 1))
        proposal = observe(t, moved, 2)
        np.testing.assert_allclose(proposal["total_shift_mm"], [23., 0., 0.], atol=1.5)
        self.assertAlmostEqual(proposal["total_yaw_deg"], 12., delta=2.)
        self.assertTrue(t.commit(proposal))
        self.assertIsNone(observe(t, moved, 3))
        other_camera = T_W_CAM.copy()
        other_camera[2, 3] += 0.035
        wrist = RealtimeRGBDObjectTracker(payload, K, other_camera, TABLE_Z, roi)
        self.assertEqual(wrist.reference_error, "reference_camera_mismatch")

    def test_mismatched_reference_and_missing_depth_never_become_live_calibration(self):
        obs = view(x=0.033)
        obs.pts = view().pts
        t, _ = tracker_for(obs)
        self.assertIsNotNone(t.reference_error)
        obs = view()
        obs.depth[:] = 0.
        t, _ = tracker_for(obs)
        self.assertEqual(t.reference_error, "invalid_depth")
        self.assertIsNone(observe(t, view(x=0.035), 1))
        self.assertIsNone(observe(t, view(x=0.035), 2))
        self.assertEqual(t.valid_observations, 0)

    def test_fixed_selected_pose_and_table_offset(self):
        origin = view()
        t, selected = tracker_for(origin)
        local = np.linalg.inv(t.T_w_obj_init) @ selected
        np.testing.assert_array_equal(t.local_pts, np.round(compute_object_frame(origin.pts, origin).local_pts, 4))
        self.assertIsNone(observe(t, origin, 0))
        moved = view(0.023, z=0.06, yaw=17)
        self.assertIsNone(observe(t, moved, 1))
        p = observe(t, moved, 2)
        self.assertEqual(len(p["cands_w"]), 1)
        self.assertAlmostEqual(p["total_yaw_deg"], 17., delta=2.)
        np.testing.assert_allclose(p["total_shift_mm"], [23, 0, 10], atol=1.5)
        contact = p["cands_w"][0]
        np.testing.assert_allclose(contact["T_con"], p["T_w_obj"] @ local, atol=1e-8)
        self.assertAlmostEqual(contact["T_con"][2, 3], TABLE_Z + 0.048, delta=0.001)
        self.assertEqual(contact["open_w"], 0.035)
        np.testing.assert_array_equal(t.T_w_obj_active, t.T_w_obj_init)
        self.assertEqual(t.updates_applied, 0)
        self.assertTrue(t.commit(p))
        self.assertFalse(t.commit(p))
        self.assertIsNone(observe(t, moved, 3))
        self.assertEqual(t.updates_applied, 1)

    def test_first_frame_movement_dedup_rejection_and_stale_proposals(self):
        t, _ = tracker_for(view())
        moved = view(0.022)
        self.assertIsNone(observe(t, moved, 10))
        self.assertIsNone(observe(t, moved, 10))
        self.assertIsNone(observe(t, moved, 9))
        p = observe(t, moved, 11)
        self.assertIsNotNone(p)
        t.reject(p)
        self.assertFalse(t.commit(p))
        self.assertIsNone(observe(t, moved, 12))
        older = observe(t, moved, 13)
        newer = observe(t, moved, 14)
        self.assertFalse(t.commit(older))
        np.testing.assert_array_equal(t.T_w_obj_active, t.T_w_obj_init)
        self.assertTrue(t.commit(newer))
        self.assertEqual(t.updates_applied, 1)

    def test_symmetry_and_axis_sign(self):
        for shape, yaw0, yaw1, expected in [
            ("round", 0, 40, 0), ("rect", 87, 102, 15),
            ("rect", 0, 179, 1), ("square", 0, 107, 17)
        ]:
            with self.subTest(shape=shape, yaw=yaw1):
                t, _ = tracker_for(view(yaw=yaw0, shape=shape))
                moved = view(0.023, yaw=yaw1, shape=shape)
                observe(t, moved, 1)
                p = observe(t, moved, 2)
                self.assertAlmostEqual(p["total_yaw_deg"], expected, delta=2.)
                self.assertFalse(t.needs_reobserve)

    def test_large_jump_requires_two_good_frames(self):
        for moved in (view(0.068), view(yaw=36)):
            t, _ = tracker_for(view())
            self.assertIsNone(observe(t, moved, 1))
            self.assertIsNone(t.update(moved.rgb, np.zeros_like(moved.depth), frame_id=2))
            self.assertIsNone(observe(t, moved, 3))
            self.assertFalse(t.needs_reobserve)
            self.assertIsNone(observe(t, moved, 4))
            self.assertTrue(t.needs_reobserve)
            np.testing.assert_array_equal(t.T_w_obj_active, t.T_w_obj_init)

    def test_no_seq_repeated_frame_does_not_confirm_motion(self):
        t, _ = tracker_for(view())
        moved = view(0.022)
        self.assertIsNone(observe(t, moved, None))
        self.assertIsNone(observe(t, moved, None))
        self.assertEqual(t.valid_observations, 1)

    def test_visible_stationary_object_and_missing_depth_are_distinguishable(self):
        still = view()
        t, _ = tracker_for(still)
        self.assertIsNone(observe(t, still, 1))
        for seq in (2, 2, 3):
            self.assertIsNone(t.update(still.rgb, np.zeros_like(still.depth), frame_id=seq))
        self.assertEqual((t.valid_observations, t.last_valid_frame_id), (1, 1))
        self.assertEqual((t.missed_observations, t.consecutive_misses), (2, 2))
        self.assertEqual(t.last_miss_frame_id, 3)
        self.assertEqual(t.last_miss_reason, "invalid_depth")
        self.assertEqual(t.miss_counts, {"invalid_depth": 2})
        self.assertIsNone(observe(t, still, 4))
        self.assertEqual((t.valid_observations, t.last_valid_frame_id, t.consecutive_misses), (2, 4, 0))
        self.assertEqual(t.updates_applied, 0)

    def test_cached_poses_are_table_relative_and_still_filtered(self):
        a = view()
        b = view(0.029, z=0.072, yaw=18)
        grasp = T_W_CAM.copy()
        grasp[:3, 3] = (0.014, 0.003, 0.038)
        bank = ObjectLocalGraspBank()
        bank.store(a.pts, None, a, [dict(T=grasp, width=0.026)])
        out, _ = bank.lookup(b.pts, b.pts, b)
        self.assertAlmostEqual(out[0]["T"][2, 3], 0.060, delta=0.001)
        self.assertAlmostEqual(out[0]["T"][0, 3], 0.0414, delta=0.0015)
        self.assertIsNone(bank.lookup(b.pts, None, b, limits_fn=lambda *_: (False,))[0])
        self.assertIsNone(bank.lookup(b.pts, b.pts[:-4], b)[0])
        self.assertIsNone(bank.lookup(a.pts, None, view(color=(210, 40, 10)))[0])
        self.assertIsNone(ObjectLocalGraspBank().lookup(b.pts, None, b)[0])
        self.assertEqual(bank.evict(a.pts, a), 1)
        self.assertIsNone(bank.lookup(a.pts, None, a)[0])

    def test_camera_publishes_one_atomic_snapshot_and_rejects_failure(self):
        cam = Camera.__new__(Camera)
        cam._cond = threading.Condition()
        cam._seq, cam._stop, cam._err = 0, False, None
        cam.depth_scale = 0.001
        cam.pipe, cam.align = Mock(), Mock()
        aligned = cam.align.process.return_value
        aligned.get_color_frame.return_value.get_data.return_value = np.full((2, 3, 3), 23, np.uint8)
        aligned.get_depth_frame.return_value.get_data.return_value = np.full((2, 3), 450, np.uint16)
        snaps = []

        def receive(_):
            if cam._seq == 1:
                snaps.append(cam.latest_rgbd_with_seq())
                raise RuntimeError("disconnected")
            return object()

        cam.pipe.wait_for_frames.side_effect = receive
        cam._grab_loop()
        rgb, depth, seq, timestamp = snaps[0]
        self.assertEqual(seq, 1)
        self.assertGreater(timestamp, 0.)
        np.testing.assert_allclose(depth, 0.45)
        self.assertEqual(rgb[0, 0, 0], 23)
        self.assertIsNone(cam.latest_rgbd_with_seq())


if __name__ == "__main__":
    unittest.main()
