"""Front-only preview, exercised with generated aligned frames and no devices."""
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preview_camera import PreviewCamera


class PreviewCameraTest(unittest.TestCase):
    def setUp(self):
        T = np.eye(4)
        T[:3, 3] = [.1, .2, .3]
        self.cfg = SimpleNamespace(T_BASE_FRONT=T)
        self.cam = Mock()
        self.cam.intrinsics.return_value = np.array([[550., 0, 320], [0, 550., 180], [0, 0, 1]])
        self.rgb = np.zeros((360, 640, 3), np.uint8)
        self.rgb[..., 0] = 230
        self.depth = np.full(self.rgb.shape[:2], .465, np.float32)
        self.cam.latest_rgbd_with_seq.side_effect = self.frame
        self.cam.read_rgbd.return_value = (np.zeros_like(self.rgb), np.zeros_like(self.depth))
        self.seq = 9
        self.preview = PreviewCamera(self.cfg, camera_factory=Mock(return_value=self.cam))
        self.addCleanup(self.preview.close)
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run" / "obs_s00.npz"

    def frame(self):
        self.seq += 1
        return self.rgb, self.depth, self.seq, time.monotonic()

    def test_opens_front_only_and_close_is_idempotent(self):
        with patch("drivers.Camera") as factory, patch("drivers.Arm") as arm, \
                patch("drivers.Gripper") as gripper, patch("drivers.Touch") as touch:
            preview = PreviewCamera(self.cfg)
            factory.assert_called_once_with("front", self.cfg)
            preview.close()
            preview.close()
            factory.return_value.close.assert_called_once_with()
            for device in arm, gripper, touch:
                device.assert_not_called()
            self.assertFalse(preview.healthy())
            self.assertEqual(list(preview.mjpeg()), [])
            with self.assertRaises(RuntimeError):
                preview.capture(self.path)

    def test_capture_preserves_atomic_pixels_metres_calibration_and_sequence(self):
        info = self.preview.capture(self.path)
        self.cam.read_rgbd.assert_called_once_with()
        self.assertEqual(info["seq"], 11)
        self.assertIsNotNone(datetime.fromisoformat(info["captured_at"]).tzinfo)
        self.assertGreaterEqual(info["age_ms"], 0.)
        with np.load(info["npz"], allow_pickle=False) as saved:
            self.assertNotIn("self_mask", saved)
            for k in ("seq", "captured_at", "age_ms"):
                self.assertEqual(saved[k].item(), info[k])
            np.testing.assert_array_equal(saved["rgb"], self.rgb)
            np.testing.assert_array_equal(saved["depth"], self.depth)
            np.testing.assert_array_equal(saved["K"], self.cam.intrinsics.return_value)
            np.testing.assert_array_equal(saved["T_w_cam"], self.cfg.T_BASE_FRONT)

    def test_stalled_and_disconnected_streams_do_not_reuse_cached_pixels(self):
        for frame in (None, (self.rgb, self.depth, 12, time.monotonic() - 5.)):
            self.cam.latest_rgbd_with_seq.side_effect = lambda: frame
            self.assertFalse(self.preview.healthy())
            with self.assertRaises(RuntimeError):
                self.preview.capture(self.path)
            with self.assertRaises(RuntimeError):
                self.preview.snapshot()
            self.assertEqual(list(self.preview.mjpeg()), [])
        self.assertFalse(self.path.exists())

    def test_missing_or_late_arrival_after_request_rejects_capture(self):
        with patch("preview_camera.time.monotonic", return_value=20.):
            before = (self.rgb, self.depth, 19, 19.95)
            for after in (before, (self.rgb, self.depth, 20, 19.99), None):
                self.cam.latest_rgbd_with_seq.side_effect = [before, after]
                with self.assertRaises(RuntimeError):
                    self.preview.capture(self.path)
        self.assertFalse(self.path.exists())

    def test_missing_or_invalid_depth_rejected(self):
        valid = self.depth
        for depth in (valid[:-1], valid * 0, valid * np.nan, (valid * 1000).astype(np.uint16)):
            self.depth = depth
            with self.assertRaises(ValueError):
                self.preview.capture(self.path)
        self.assertFalse(self.path.exists())

    def test_voice_and_browser_jpeg_use_rgb_colour_and_front_stream(self):
        self.assertTrue(self.preview.healthy())
        def decode(jpeg):
            return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        small = decode(self.preview.snapshot(small=True))
        self.assertEqual(small.shape, (270, 480, 3))
        self.assertGreater(int(small[0, 0, 2]), 200)
        stream = self.preview.mjpeg()
        header, payload = next(stream).split(b"\r\n\r\n", 1)
        self.assertEqual(header, b"--frame\r\nContent-Type: image/jpeg")
        self.assertEqual(decode(payload).shape, self.rgb.shape)
        self.preview.close()
        with self.assertRaises(StopIteration):
            next(stream)
        self.cam.read_rgbd.assert_not_called()
