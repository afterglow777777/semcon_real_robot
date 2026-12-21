"""Camera-only voice console contracts. No sockets, motors, model loads or camera access."""
import base64
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_ui as ui


class DualConsoleTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        key = root / "mock-key"
        key.write_text("offline", encoding="utf8")
        self.enterContext(patch.object(ui.C, "GOOGLE_KEY_FILE", str(key)))
        self.enterContext(patch.object(ui.C, "OUT_ROOT", str(root)))
        self.enterContext(patch("builtins.print"))
        self.forbidden = []
        for target in ("run_real.boot_resident", "run_real.PersistentRealSimClient", "run_real.run_episode",
                       "drivers.Camera", "drivers.Arm", "drivers.Gripper", "drivers.Touch",
                       "real_worker.SessionReal.__init__", "real_worker.OfficialSeeedPlanner",
                       "urllib.request.urlopen"):
            self.forbidden.append(self.enterContext(patch(target, side_effect=AssertionError(target))))
        self.client_factory = self.enterContext(patch.object(ui.RR, "make_client"))
        self.close_client = self.enterContext(patch.object(ui.RR, "close_client"))
        self.load = self.enterContext(patch.object(ui.RR, "load_models_and_warmup", return_value=({}, Mock())))
        self.camera_factory = self.enterContext(patch("preview_camera.PreviewCamera"))
        self.camera = self.camera_factory.return_value
        self.camera.healthy.return_value = True
        self.camera.snapshot.return_value = b"live JPEG"
        self.camera.capture.return_value = dict(npz="fake.npz", seq=23, age_ms=4.2,
                                                captured_at="2026-12-20T17:00:00Z")
        self.pair_context = self.enterContext(patch("dual_shadow.OfflinePair")).return_value
        self.pair = self.pair_context.__enter__.return_value
        self.pair.workers = {k: Mock() for k in ("left", "right")}
        for arm in self.pair.workers.values():
            arm.official._proc.poll.return_value = None
        self.plan = self.enterContext(patch("dual_planning.plan_observation"))
        self.render = self.enterContext(patch("dual_preview_render.render_dual_preview"))
        self.engine = ui.DualPreviewEngine(tag="dual_test", brain_model="gemini-v22g", replans=2)
        self.addCleanup(self.engine.close)
        self.http = ui.create_app(self.engine).test_client()
        self.request = dict(text="双手各拿一个罐子", dry_run=True, dual_preview=True)

    def tearDown(self):
        self.engine.close()
        for forbidden in self.forbidden:
            forbidden.assert_not_called()

    def status(self):
        return self.http.get("/api/status").get_json()

    def finish(self):
        self.engine.task_thread.join(timeout=4)
        self.assertFalse(self.engine.task_thread.is_alive())
        state = self.status()
        replay = self.engine.root_out / state["run_id"] / "replay.json"
        log = json.loads(replay.read_text(encoding="utf8"))
        self.assertIs(log["motion_sent"], False)
        self.assertIs(log["task_verified"], False)
        return state, log

    def test_only_camera_and_software_planners_start_and_close_once(self):
        self.assertEqual(self.http.get("/api/dual/front.mjpg").status_code, 503)
        self.engine.boot()
        self.camera_factory.assert_called_once_with(ui.C)
        self.load.assert_called_once()
        self.assertIsNone(self.engine.sim)
        state = self.status()
        self.assertEqual(state["status"], "idle")
        for key in ("dual_preview", "dry_boot", "dry_run", "camera_ready"):
            self.assertIs(state[key], True)
        self.camera.mjpeg.return_value = iter([b"--frame\r\n"])
        stream = self.http.get("/api/dual/front.mjpg")
        self.assertIn("boundary=frame", stream.content_type)
        self.assertEqual(stream.data, b"--frame\r\n")
        self.engine.close()
        self.engine.close()
        self.pair_context.__exit__.assert_called_once()
        self.camera.close.assert_called_once()
        self.close_client.assert_called_once_with(self.client_factory.return_value)
        self.assertEqual(self.http.get("/api/dual/front.mjpg").status_code, 503)

    def test_model_boot_failure_releases_both_software_arms_and_camera(self):
        self.load.side_effect = RuntimeError("no local model")
        self.engine.boot()
        self.assertEqual(self.status()["status"], "error")
        self.assertIn("no local model", self.engine.boot_error)
        self.camera.close.assert_called_once()
        self.pair_context.__exit__.assert_called_once()
        self.close_client.assert_called_once()
        self.assertEqual(self.http.post("/api/run", json=self.request).status_code, 409)

    def test_only_matching_resident_with_healthy_camera_and_planners_is_reusable(self):
        self.engine.boot()
        expected = ui._identity(8765, 8766, True, "gemini-v22g", "dual_test", True, 2)
        info = self.http.get("/api/resident").get_json()
        self.assertIs(info["worker_alive"], True)
        with patch.object(ui.http.client, "HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(info).encode()
            self.assertTrue(ui._reuse_console(expected))
            for change in (dict(dual_preview=False), dict(replans=0), dict(dry_boot=False)):
                with self.assertRaises(SystemExit):
                    ui._reuse_console(dict(expected, **change))
            self.pair.workers["left"].official._proc.poll.return_value = 1
            down = self.http.get("/api/resident").get_json()
            self.assertIs(down["worker_alive"], False)
            response.read.return_value = json.dumps(down).encode()
            with self.assertRaises(SystemExit):
                ui._reuse_console(expected)

    def test_refuse_real_motion_wrong_modes_and_non_boolean_flags(self):
        self.engine.boot()
        for act in ("open", "zero", "confirm_empty", "unexpected"):
            self.assertEqual(self.http.post("/api/action/" + act, json=dict(dual_preview=True)).status_code, 409)
        for change in (dict(dry_run=False), dict(dry_run="false"), dict(assume_photo="true"),
                       dict(dual_preview=1), dict(dual_preview=False)):
            response = self.http.post("/api/run", json=dict(self.request, **change))
            self.assertIn(response.status_code, (400, 409))
        for path in ("/api/stop", "/api/action/shutdown", "/api/run"):
            self.assertEqual(self.http.post(path, json=dict(text="lift", dry_run=True)).status_code, 409)
        self.assertFalse(self.engine.shutting_down)
        self.camera.capture.assert_not_called()
        self.assertIsNone(self.engine.task_thread)
        # A stale dual-preview tab cannot operate a live single-arm server either.
        single = ui.RobotConsoleEngine()
        single.start_task = Mock()
        other = ui.create_app(single).test_client()
        self.assertEqual(other.post("/api/run", json=self.request).status_code, 409)
        single.start_task.assert_not_called()

    def test_voice_uses_live_camera_snapshot_and_does_not_start_a_task(self):
        self.engine.boot()
        wav = b"fake" * 128
        with patch.object(self.engine, "_call_gemini_grounding",
                          return_value=dict(transcript="双臂同时抬起", english_task="Lift both together")) as ask:
            result = self.http.post("/api/voice", data=dict(audio=(io.BytesIO(wav), "voice.wav")))
            self.assertEqual(result.get_json()["english_task"], "Lift both together")
            self.camera.snapshot.assert_called_once_with(small=True)
            parts = ask.call_args.args[0]
            inline = {part["inlineData"]["mimeType"]: base64.b64decode(part["inlineData"]["data"])
                      for part in parts if "inlineData" in part}
            self.assertEqual(inline, {"image/jpeg": b"live JPEG", "audio/wav": wav})
        self.assertEqual(self.status()["status"], "idle")
        self.plan.assert_not_called()
        self.camera.capture.assert_not_called()

    def test_lost_camera_and_stale_capture_block_planning(self):
        self.engine.boot()
        self.camera.healthy.return_value = False
        self.assertIs(self.status()["camera_ready"], False)
        self.assertEqual(self.http.post("/api/run", json=self.request).status_code, 409)
        self.camera.capture.assert_not_called()
        self.camera.healthy.return_value = True
        self.camera.capture.side_effect = RuntimeError("stale RGB-D")
        self.assertEqual(self.http.post("/api/run", json=self.request).status_code, 200)
        state, log = self.finish()
        self.assertIs(log["preview_ok"], False)
        self.assertIn("stale RGB-D", state["dual"]["reason"])
        self.assertFalse(state["images"])
        self.plan.assert_not_called()
        self.render.assert_not_called()

    def test_cancel_prevents_late_success_and_no_task_can_overlap(self):
        self.engine.boot()
        entered, release = threading.Event(), threading.Event()
        def delayed_plan(file, **kwargs):
            kwargs["progress"]("semantic", dict(attempt=0))
            entered.set()
            release.wait(3)
            return True
        self.plan.side_effect = delayed_plan
        mode = dict(dual_preview=True)
        try:
            self.assertEqual(self.http.post("/api/run", json=self.request).status_code, 200)
            self.assertTrue(entered.wait(3))
            self.assertEqual(self.http.post("/api/run", json=self.request).status_code, 409)
            self.assertEqual(self.http.post("/api/action/shutdown", json=mode).status_code, 409)
            self.assertTrue(self.http.post("/api/stop", json=mode).get_json()["ok"])
            self.assertEqual(self.status()["status"], "stopping")
        finally:
            release.set()
        state, log = self.finish()
        self.assertEqual(state["status"], "stopped")
        self.assertIs(log["preview_ok"], False)
        self.assertFalse(state["images"])
        self.render.assert_not_called()
        self.assertEqual(self.http.post("/api/action/shutdown", json=mode).status_code, 200)
        self.assertEqual(self.status()["status"], "shutdown")
