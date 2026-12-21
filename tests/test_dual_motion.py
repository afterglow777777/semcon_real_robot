"""Offline dual-arm kinematics using the calibrated geometry and synthetic paths."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual_motion as D
from robot_model import box, hull


def facing(angle, q3=-0.8, q5=0.):
    left = np.array([[-angle, -1.6, q3, 0., q5, -0.1]])
    right = left.copy()
    right[:, 0] *= -1
    return left, right


class TableTest(unittest.TestCase):
    def test_common_camera_points_in_each_table_frame(self):
        camera = np.array([[[0.02, 0.03, 0.45], [0.04, -0.1, 0.5]], [[0., 0., 0.], [-0.13, 0., 0.7]]])

        def project(side):
            p = D.C._CELL_PROFILES[side]
            T = np.array(p["t_base_front"])
            result = camera @ T[:3, :3].T + T[:3, 3]
            result[..., 2] -= p["table_z"]
            return result

        left, right = project("left"), project("right")
        actual = D.transform_table(left, "left", "right")
        self.assertEqual(actual.shape, camera.shape)
        np.testing.assert_allclose(actual, right, atol=1e-12, rtol=0)
        np.testing.assert_allclose(D.transform_table(actual, "right", "left"), left, atol=1e-12, rtol=0)
        np.testing.assert_allclose(D.transform_table(left[0, 0], "left", "right"), right[0, 0], atol=1e-12)
        np.testing.assert_array_equal(D.transform_table(left, "left", "left"), left)
        self.assertEqual(D.transform_table(np.empty((0, 3)), "left", "right").shape, (0, 3))

    def test_bad_side_shape_and_missing_calibration_fail(self):
        with self.assertRaises(ValueError):
            D.transform_table([0, 0, 0], "left", "east")
        with self.assertRaises(ValueError):
            D.transform_table([0, 0], "left", "right")
        with patch.object(D.C, "_CELL_PROFILES", {}):
            with self.assertRaisesRegex(ValueError, "_CELL_PROFILES"):
                D.transform_table([0, 0, 0], "left", "right")
            q = np.zeros((1, 6))
            report = D.joint_path_report(q, q, 1, left_open_m=.04, right_open_m=.04)
            self.assertFalse(report["ok"])
            self.assertIn("_CELL_PROFILES", report["detail"])


class JointPathTest(unittest.TestCase):
    def check(self, left, right, dt=0.01, left_open=.04, right_open=.04):
        result = D.joint_path_report(left, right, dt, left_open_m=left_open, right_open_m=right_open)
        json.dumps(result, allow_nan=False)
        self.assertIs(type(result["ok"]), bool)
        self.assertIn("geometry", result["scope"])
        return result

    def test_folded_right_j6_has_full_symmetric_range_around_neg_pi(self):
        left = np.zeros((3, 6))
        right = left.copy()
        right[:, 5] = [0., .002, -.003]
        report = self.check(left, right)
        self.assertTrue(report["ok"], report)
        right[1, 5] = 3.15
        report = self.check(left, right)
        self.assertEqual((report["reason"], report["side"], report["joint"]), ("joint_limit", "right", 6))

    def test_nonfinite_shape_dt_and_opening_fail(self):
        q = np.zeros((2, 6))
        moving = q.copy()
        moving[1, 0] = 1.
        for args in ((q, q[:1]), (q[0], q[0]), (q[:, :5], q[:, :5]), (q[:0], q[:0]),
                     (q, q, 0), (q, q, -1), (q, q, np.inf), (q, q + np.nan),
                     (moving, q, 1e-321), (q, q, 1., np.nan), (q, q, 1., .04, [0., .02, .04])):
            with self.subTest(args=args):
                self.assertEqual(self.check(*args)["reason"], "invalid_input")

    def test_joint_limits_and_speed_include_intermediate_samples(self):
        left, right = np.zeros((3, 6)), np.zeros((3, 6))
        left[1, 1] = .01
        result = self.check(left, right)
        self.assertEqual((result["reason"], result["sample"], result["joint"]), ("joint_limit", 1, 2))
        max_step = float(D.C.JOINT_SPEED_MAX) * 0.01
        left[1, 1] = -max_step
        self.assertTrue(self.check(left, right)["ok"])
        right[1, 2] = -(max_step + 0.0002)
        result = self.check(left, right)
        self.assertEqual((result["reason"], result["side"], result["joint"]), ("joint_speed", "right", 3))

    def test_independent_gap_ranges_and_motion_limits(self):
        q = np.zeros((2, 6))
        self.assertTrue(self.check(q, q, 1., .081, .082)["ok"])
        self.assertEqual(self.check(q, q, 1., .082, .081)["reason"], "gripper_limit")
        self.assertEqual(self.check(q, q, .01, [.01, .03])["reason"], "finger_speed")
        self.assertEqual(self.check(q, q, 1., [0., .05])["reason"], "gripper_motor_speed")
        self.assertTrue(self.check(q, q, 1., [0., .02], [.02, .04])["ok"])

    def test_arm_camera_gripper_and_finger_intersections(self):
        for angle, part in ((.55, "gripper:rail_seat"), (.9, "link4"), (1.57, "gripper:tool_box0")):
            r = self.check(*facing(angle))
            self.assertEqual(r["reason"], "inter_arm_contact")
            self.assertIn(part, [r["left_part"], r["right_part"]])
        poses = facing(.46, -1.3, .8)
        self.assertTrue(self.check(*poses, left_open=.01, right_open=.01)["ok"])
        r = self.check(*poses, left_open=.081, right_open=.081)
        self.assertEqual((r["reason"], r["left_part"]), ("inter_arm_contact", "finger1"))

    def test_swept_path_rejects_intersection_between_clear_endpoints(self):
        start, end = facing(.20), facing(2.80)
        self.assertTrue(self.check(*start)["ok"])
        self.assertTrue(self.check(*end)["ok"])
        left, right = (np.vstack(pair) for pair in zip(start, end))
        result = self.check(left, right, 10.)
        self.assertEqual(result["reason"], "inter_arm_contact")
        self.assertTrue(0 < result["fraction"] < 1)
        self.assertGreater(result["checked_intervals"], 1)

    def test_convex_test_includes_edge_crossings_and_tangency(self):
        # Two crossed bars overlap without a vertex of either lying in the other.
        a = hull("A", "A", box([-.10, -.01, -.01], [.10, .01, .01]))
        b = hull("B", "B", box([-.01, -.10, -.01], [.01, .10, .01]))
        T = np.eye(4)
        for height, result in ((0., "contact"), (.02, "contact"), (.0201, "clear")):
            T[2, 3] = height
            self.assertEqual(D._overlap(a, np.eye(4), b, T, 2e-7), result)


if __name__ == "__main__":
    unittest.main()
