"""Exercise the recording path using synthetic JPEGs and an uninitialised worker."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("_offline_video_worker", ROOT / "real_worker.py")
W = importlib.util.module_from_spec(spec)
with patch("os.dup2"), patch.dict(sys.modules, ufca_ik=Mock()), \
        patch.dict(os.environ, SEMCON_REAL_CONFIG=str(ROOT / "config.py")):
    spec.loader.exec_module(W)
W.RPC_OUT.close()


class VideoExportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.s = s = W.SessionReal.__new__(W.SessionReal)
        s.out_dir = self.root
        s._video_output = s._video_thread = None
        s._video_count = 0
        s.record_video = s.dry_run = True
        s.frames = [cv2.imencode(".jpg", np.full((32, 64, 3), colour, np.uint8))[1]
                    for colour in ((250, 0, 0), (0, 0, 250))]
        s.hw, s._interrupt_file, s.table_z = threading.RLock(), None, 0.
        s.arm, s.grip_dev, s.touch, s.cams, s.official = Mock(), Mock(), Mock(), {}, Mock()
        s.arm.read_q.return_value = np.zeros(6)
        s._write_origin_json, s._init_shadow_state, s._render_shadow = Mock(), Mock(), Mock()
        s.q, s.tcp_w = Mock(return_value=np.zeros(6)), Mock(return_value=np.eye(4))
        self.addCleanup(s._wait_for_video)

    def pause_writer(self):
        entered, release = threading.Event(), threading.Event()
        writer = Mock()
        writer.__enter__ = Mock(return_value=writer)
        writer.__exit__ = Mock(return_value=False)

        def write_frame(frame):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("Test did not resume the encoder")
            writer.path.write_bytes(b"encoded")

        def open_writer(filename, **kwargs):
            writer.path = Path(filename)
            return writer

        writer.append_data.side_effect = write_frame
        self.enterContext(patch("imageio.get_writer", side_effect=open_writer))
        self.addCleanup(release.set)
        return entered, release

    def test_save_returns_while_encoding_and_repeated_save_is_idempotent(self):
        entered, release = self.pause_writer()
        frames = self.s.frames
        req = dict(cmd="save_video", filename="review.mp4")
        _, reply = W.handle(self.s, req)
        self.assertTrue(entered.wait(3))
        expected = self.root / "review.mp4"
        self.assertEqual(reply, dict(ok=True, video=str(expected), n_frames=2, pending=True))
        self.assertEqual(W.handle(self.s, req)[1], reply)
        self.assertFalse(expected.exists())
        self.assertFalse(self.s.record_video)
        self.assertEqual(self.s.frames, [])
        self.assertEqual(len(frames), 2)
        release.set()
        self.s._wait_for_video()
        self.assertEqual(frames, [])
        self.assertEqual(expected.read_bytes(), b"encoded")
        self.assertFalse(W.handle(self.s, req)[1]["pending"])

    def test_next_init_can_be_interrupted_without_crossing_directories(self):
        entered, release = self.pause_writer()
        self.s.save_video()
        self.assertTrue(entered.wait(3))
        next_dir = self.root / "next"
        stop = self.root / "interrupt"
        stop.touch()
        with self.assertRaises(InterruptedError):
            self.s.reset_episode(str(next_dir), "test", dry_run=True, interrupt_file=str(stop))
        self.assertFalse(next_dir.exists())
        self.s.arm.read_q.assert_not_called()
        release.set()
        self.s.reset_episode(str(next_dir), "test", dry_run=True)
        self.assertIsNone(self.s._video_thread)
        self.assertTrue(self.s.record_video)
        self.assertEqual((self.root / "video.mp4").read_bytes(), b"encoded")
        _, empty = W.handle(self.s, dict(cmd="save_video"))
        self.assertEqual(empty, dict(ok=True, video=str(next_dir / "video.mp4"), n_frames=0, pending=False))
        self.assertFalse((next_dir / "video.mp4").exists())

    def test_close_releases_devices_before_waiting_for_video(self):
        entered, release = self.pause_writer()
        self.s.save_video()
        self.assertTrue(entered.wait(3))
        self.s.official.close.side_effect = release.set
        self.s.close()
        self.s.arm.close.assert_called_once()
        self.assertIsNone(self.s._video_thread)
        self.assertEqual((self.root / "video.mp4").read_bytes(), b"encoded")

    def test_failure_records_diagnostics_and_cleans_temp_file(self):
        with patch("imageio.get_writer", side_effect=OSError("offline encoder failure")):
            self.s.save_video()
            self.s._wait_for_video()
        error_file = self.root / "video_error.json"
        self.assertEqual(list(self.root.iterdir()), [error_file])
        error = json.loads(error_file.read_text(encoding="utf-8"))
        self.assertEqual((error["video"], error["n_frames"]), ("video.mp4", 2))
        self.assertIn("offline encoder failure", error["error"])

    def test_thread_error_keeps_original_batch_for_retry(self):
        originals = self.s.frames
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
            with self.assertRaisesRegex(RuntimeError, "no threads"):
                self.s.save_video()
        self.assertIsNone(self.s._video_thread)
        self.assertIsNone(self.s._video_output)
        self.assertIs(self.s.frames, originals)
        self.assertIn("no threads", (self.root / "video_error.json").read_text(encoding="utf-8"))

    def test_real_mp4_is_decodable_and_keeps_frame_order(self):
        target = self.s.save_video()
        self.s._wait_for_video()
        cap = cv2.VideoCapture(target)
        try:
            self.assertTrue(cap.isOpened())
            self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), 1 / W.DT)
            for channel in (0, 2):
                ok, bgr = cap.read()
                self.assertTrue(ok)
                self.assertEqual(np.argmax(bgr.mean(axis=(0, 1))), channel)
            self.assertFalse(cap.read()[0])
        finally:
            cap.release()


if __name__ == "__main__":
    unittest.main()
