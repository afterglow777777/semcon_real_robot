"""CPU replay overlays. Uses only synthetic camera arrays and the FK model."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual_motion as D
import dual_preview_render as R
from dual_replay import replay_joint_phase


class DualPreviewRenderTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.observation = self.root / "obs.npz"
        self.phase = self.root / "phase.npz"
        self.rgb = np.full((360, 640, 3), (30, 110, 180), dtype=np.uint8)
        self.K = np.array([[70., 0., 320.], [0., 70., 180.], [0., 0., 1.]])
        self.capture(D._front("left"))

    def capture(self, t):
        np.savez(self.observation, rgb=self.rgb, K=self.K, T_w_cam=t)

    def replay(self, n=5):
        q = np.zeros((n, 6))
        q[:, 0] = np.arange(n) * .002
        report = replay_joint_phase(q, np.zeros((1, 6)), .01, left_open_m=.042, right_open_m=.035,
                                    save_to=self.phase)
        self.assertTrue(report["ok"], report["reason"])

    def render(self, folder):
        out = self.root / folder
        result = R.render_dual_preview(self.observation, self.phase, out)
        playback = json.loads((out / result["playback"]).read_text(encoding="utf-8"))
        self.assertEqual(result["frame_count"], len(playback["frames"]))
        return playback

    def test_both_source_frames_align_and_endpoint_matches_fk(self):
        self.replay(171)
        left = self.render("left")
        self.capture(D._front("right"))
        right = self.render("right")
        self.assertEqual(left, right)
        self.assertEqual((left["width"], left["height"]), (640, 360))
        self.assertEqual(left["colors"], {"left": "#22d3ee", "right": "#fbbf24"})
        frames = left["frames"]
        self.assertEqual(len(frames), 140)
        self.assertEqual(frames[0]["time_s"], 0.)
        self.assertAlmostEqual(frames[-1]["time_s"], 1.7)
        self.assertTrue(all(f["right"] == frames[0]["right"] for f in frames))
        self.assertEqual(frames[-1]["left"]["gap_mm"], 42.)
        self.assertEqual(frames[-1]["right"]["gap_mm"], 35.)
        with np.load(self.phase, allow_pickle=False) as z:
            for side in ("left", "right"):
                arm = frames[-1][side]
                self.assertEqual(len(arm["joints"]), 8)
                self.assertEqual(len(arm["gripper"]), 4)
                point = np.linalg.inv(D._front("left")) @ z[side + "_tcp"][-1, :, 3]
                uvz = self.K @ point[:3]
                np.testing.assert_allclose(arm["tcp"], uvz[:2]/uvz[2], atol=.051)
        jpg = cv2.imread(str(self.root / "left" / "dual_scene.jpg"))
        overlay = cv2.imread(str(self.root / "left" / "plan_preview.jpg"))
        np.testing.assert_allclose(jpg[:, :, ::-1], self.rgb, atol=2)
        self.assertTrue(np.any(overlay != jpg))

    def test_single_instant_and_invalid_projection_gaps(self):
        self.replay(1)
        playback = self.render("stationary")
        self.assertEqual(len(playback["frames"]), 1)
        self.assertEqual(playback["duration_s"], 0.)
        points = np.array([[0., 0., -1.], [0., 0., 0.], [0., 0., .01], [40., 0., 1.]])
        self.assertEqual(R._project(points, self.K, np.eye(4)), [None, None, None, [3120., 180.]])

    def test_bad_calibration_and_rejected_or_corrupt_phases_never_publish(self):
        self.replay()
        self.capture(np.eye(4))
        with self.assertRaises(ValueError):
            self.render("bad")
        self.capture(D._front("left"))
        with np.load(self.phase, allow_pickle=False) as z:
            data = dict(z)
        report = json.loads(data["report_json"].item())
        report["joint_report"]["ok"] = False
        for key, value in (("report_json", json.dumps(report)), ("frame", "right_base"),
                           ("time_s", np.zeros(5)), ("left_open_m", np.full(5, np.nan)),
                           ("T_left_base_right_base", np.eye(4))):
            np.savez(self.phase, **dict(data, **{key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.render("bad")
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
