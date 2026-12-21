"""Offline dual replay using synthetic paths and the project's calibrated RobotModel."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dual_replay as R


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.target = self.root / "replay.npz"
        self.left = np.zeros((4, 6))
        self.left[:, 0] = [0., .01, .02, .03]
        self.right = np.zeros((2, 6))
        self.right[:, 1] = [0., -.01]

    def replay(self, a=None, b=None, dt=.1, left_open=.04, right_open=.04, **kwargs):
        result = R.replay_joint_phase(self.left if a is None else a, self.right if b is None else b, dt,
                                      left_open_m=left_open, right_open_m=right_open, **kwargs)
        json.dumps(result, allow_nan=False)
        self.assertTrue(result["offline"])
        return result

    def test_hold_shorter_arm_and_matching_opening(self):
        with patch.object(R.D, "joint_path_report", wraps=R.D.joint_path_report) as validate:
            r = self.replay(right_open=[.04, .041])
            validate.assert_called_once()
            L, B, dt = validate.call_args.args
            self.assertEqual(L.shape, B.shape)
            np.testing.assert_array_equal(B[2:], [self.right[-1], self.right[-1]])
            np.testing.assert_array_equal(validate.call_args.kwargs["right_open_m"], [.04, .041, .041, .041])
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["samples"], 4)
        self.assertAlmostEqual(r["duration_s"], .3)
        self.assertEqual(r["hold_samples"], {"left": 0, "right": 2})
        data = r["trajectory"]
        np.testing.assert_allclose(data["time_s"], [0., .1, .2, .3])
        np.testing.assert_array_equal(data["left_open_m"], [.04] * 4)
        np.testing.assert_array_equal(data["right_open_m"], [.04, .041, .041, .041])
        np.testing.assert_allclose(np.array(data["right_q"])[:, 5], 0.)
        np.testing.assert_array_equal(self.right[:, 5], [0., 0.])
        np.testing.assert_allclose(data["right_tcp"][1], data["right_tcp"][-1])
        self.assertFalse(np.allclose(data["left_tcp"][0], data["left_tcp"][-1]))
        self.assertEqual(self.replay(self.right, self.left)["hold_samples"]["left"], 2)

    def test_npz_contains_effective_joints_and_common_frame_geometry(self):
        r = self.replay(save_to=self.target)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["save_to"], str(self.target))
        C = R.D.C
        T = np.asarray(C._CELL_PROFILES["left"]["t_base_front"]) @ np.linalg.inv(
            C._CELL_PROFILES["right"]["t_base_front"])
        model = R.D._geometry(C)[0]
        with np.load(self.target, allow_pickle=False) as data:
            self.assertEqual(data["frame"].item(), "left_base")
            self.assertTrue(json.loads(data["report_json"].item())["ok"])
            self.assertEqual(data["left_tcp"].shape, (4, 4, 4))
            self.assertEqual(data["right_tcp"].shape, (4, 4, 4))
            np.testing.assert_allclose(data["right_q_requested"][:, 5], 0.)
            np.testing.assert_allclose(data["left_tcp"][-1], model.fk(self.left[-1]), atol=1e-12)
            np.testing.assert_allclose(data["right_tcp"][-1], T @ model.fk(data["right_q"][-1]), atol=1e-12)
            np.testing.assert_allclose(data["right_tcp"], r["trajectory"]["right_tcp"])
            names = data["frame_names"].tolist()
            for side in ("left", "right"):
                links = data[side + "_links"]
                np.testing.assert_allclose(links[:, names.index("G")], data[side + "_tcp"])
                self.assertIn("F1", names)
                self.assertIn("F2", names)

    def test_joint_failure_prevents_replay_and_file_creation(self):
        with patch.object(R, "_poses", side_effect=AssertionError("replay before rejection")):
            r = self.replay(dt=.001, save_to=self.target)
            self.assertEqual(r["reason"], "joint_speed")
            self.assertFalse(r["joint_report"]["ok"])
            self.assertNotIn("trajectory", r)
            left = np.array([[-.9, -1.6, -.8, 0., 0., -.1]])
            right = left.copy()
            right[0, 0] *= -1
            r = self.replay(left, right, save_to=self.target)
            self.assertFalse(r["ok"])
            self.assertEqual(r["reason"], "inter_arm_contact")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_coupling_static_pose_passes_and_reports_tolerances(self):
        r = self.replay(np.zeros((1, 6)), np.zeros((3, 6)), coupled=True)
        self.assertTrue(r["ok"], r)
        c = r["coupling"]
        self.assertTrue(c["ok"])
        self.assertAlmostEqual(c["position_tolerance_m"], .003)
        self.assertAlmostEqual(c["rotation_tolerance_rad"], np.deg2rad(1.))
        self.assertAlmostEqual(c["max_position_error_m"], 0.)
        self.assertAlmostEqual(c["max_rotation_error_rad"], 0.)

    def test_coupling_position_and_rotation_limits_are_independent(self):
        left = np.zeros((1, 6))
        right = np.zeros((2, 6))
        right[-1, 0] = .013
        result = self.replay(left, right, coupled=True, save_to=self.target)
        self.assertEqual(result["reason"], "coupling_error")
        self.assertGreater(result["coupling"]["max_position_error_m"], .003)
        self.assertLess(result["coupling"]["max_rotation_error_rad"], np.deg2rad(1.))
        self.assertFalse(self.target.exists())
        right[:, 0] = 0.
        right[:, 5] = [-.1, -.14]
        result = self.replay(left, right, coupled=True)
        self.assertNotIn("trajectory", result)
        self.assertFalse(result["ok"])
        self.assertAlmostEqual(result["coupling"]["max_rotation_error_rad"], .04, places=6)
        self.assertLess(result["coupling"]["max_position_error_m"], .003)
        with patch.object(R.D.C, "DUAL_COUPLED_ROT_TOL_RAD", .05, create=True):
            self.assertTrue(self.replay(left, right, coupled=True)["ok"])
        with patch.object(R.D.C, "DUAL_COUPLED_POS_TOL_M", np.nan, create=True):
            self.assertFalse(self.replay(left, right, coupled=True)["ok"])

    def test_constraints_checked_between_samples_even_when_endpoints_match(self):
        # The endpoint rotations differ by less than 1°, but the path crosses a half turn.
        left = np.zeros((2, 6))
        left[:, 5] = [-3.14, 3.14]
        right = np.zeros((1, 6))
        right[:, 5] = -.1
        result = self.replay(left, right, 13., coupled=True)
        self.assertTrue(result["joint_report"]["ok"])
        self.assertEqual(result["reason"], "coupling_error")
        self.assertEqual(result["coupling"]["failed_at_sample"], .5)

    def test_invalid_input_and_unwritable_target_never_report_success(self):
        for kwargs in (dict(a=[]), dict(b=self.right[:, :5]), dict(right_open=[.04] * 4),
                       dict(dt=0.), dict(dt=np.nan), dict(left_open=np.inf), dict(coupled="yes"),
                       dict(save_to=self.root / "out.json")):
            with self.subTest(kwargs=kwargs):
                result = self.replay(**kwargs)
                self.assertFalse(result["ok"])
                self.assertNotIn("trajectory", result)
        with patch.object(R.os, "replace", side_effect=OSError("cannot replace file")):
            result = self.replay(save_to=self.target)
            self.assertFalse(result["ok"])
            self.assertEqual(result["reason"], "replay_error")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cli_npz_success_and_rejection_with_no_hardware(self):
        source = self.root / "phase.npz"
        data = dict(left_q=self.left, right_q=self.right, dt_s=.1, left_open_m=.04, right_open_m=.04)
        cmd = [sys.executable, "-B", str(ROOT / "dual_replay.py"), str(source), "-o", str(self.target)]
        np.savez(source, **data)
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        self.assertTrue(json.loads(result.stdout)["ok"])
        self.assertTrue(self.target.is_file())
        self.target.unlink()
        np.savez(source, **data, coupled=True)
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(json.loads(result.stdout)["reason"], "coupling_error")
        self.assertFalse(self.target.exists())


if __name__ == "__main__":
    unittest.main()
