"""Offline checks for the resident CLI and voice console. No robot, model, or API startup."""

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
from semcon.v3.brain import Result
from upper.semcon_v22g.planner import GeminiBrain


DEFAULT_BRAIN = "gpt-5.5"
DEFAULT_INSPECTOR = "gpt-5.4-mini"
GEMINI = "gemini-3.8-flash"
SPLIT = "gemini-v22g"


class EntryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("tempfile.gettempdir", return_value=str(self.root)))
        self.enterContext(patch.object(RR.C, "OUT_ROOT", str(self.root)))
        key = self.root / "test-key"
        key.write_text("offline-test", encoding="utf-8")
        self.enterContext(patch.object(RR.C, "GOOGLE_KEY_FILE", str(key)))
        self.enterContext(patch.object(RR.C, "OPENAI_KEY_FILE", str(key)))
        self.enterContext(patch.object(RR, "ensure_api_key_for_model"))
        self.enterContext(patch("upper.semcon_v22g.remote.RemoteBrain._spawn",
                                side_effect=AssertionError("unexpected SSH launch")))
        self.enterContext(patch("er2_client.ER2Client", side_effect=lambda **kw: SimpleNamespace(
            **kw, ask=Mock(return_value=dict(text="{}", model=kw["brain_model"])))))
        self.enterContext(patch("builtins.print"))

    def test_old_cell_config_preserves_existing_overrides(self):
        old = self.root / "old_config.py"
        old.write_text('BRAIN_MODEL = "gemini-3.8-flash"\nSAM_ROI = None\n', encoding="utf-8")
        with patch.dict(os.environ, SEMCON_REAL_CONFIG=str(old)):
            cfg = RR.load_config()
        self.assertEqual(cfg.BRAIN_MODEL, GEMINI)
        self.assertEqual(cfg.INSPECTOR_MODEL, DEFAULT_INSPECTOR)
        self.assertEqual(cfg.V22G_PROFILE, RR.C.V22G_PROFILE)
        self.assertIsNone(cfg.SAM_ROI)

    def test_default_client_and_switch_to_single_stage(self):
        self.assertEqual((RR.C.BRAIN_MODEL, RR.C.INSPECTOR_MODEL), (DEFAULT_BRAIN, DEFAULT_INSPECTOR))
        legacy = RR.make_client(RR.C.BRAIN_MODEL, RR.C.INSPECTOR_MODEL)
        self.assertEqual(legacy.brain_model, DEFAULT_BRAIN)
        self.assertEqual(legacy.inspector_model, DEFAULT_INSPECTOR)
        client = RR.make_client(SPLIT, DEFAULT_INSPECTOR, current=legacy)
        self.assertIsInstance(client.remote, GeminiBrain)
        self.assertEqual(client.remote.client.brain_model, GEMINI)
        client.ask("inspector", "system", "user", [])
        client.inspector.ask.assert_called_once_with("inspector", "system", "user", [])
        with self.assertRaises(SystemExit):
            RR.make_client(DEFAULT_BRAIN, SPLIT, current=legacy)
        RR.close_client(client)
        RR.close_client(legacy)

    @staticmethod
    def fake_episode(sim, info, models, ask, out, *, split_brain, everything, **kwargs):
        if split_brain:
            assert everything.accepts_obs
            everything("rgb", obs="rgbd")
            (out / "s00_seg.jpg").touch()
            (out / "candidates_00.jpg").touch()
            trace = dict(semantic_s=0.5, ground_s=0.7, candidates=[[2, 3, 12, 13]],
                         sam_numbers=[np.int64(3)], ground=dict(items=[dict(source=1)]))
            beat = dict(query=dict(object=dict(name="tin", numbers=[3])), trajectory=dict(kind="line"))
            planner = Mock()
            planner.plan.return_value = dict(text=json.dumps(dict(beats=[beat])), split=trace)
            ask("brain", "", "", [], planner=planner, scene="frame")
            assert planner.plan.call_args.kwargs["scene"] == "frame"
        else:
            ask("brain", "", "", [])
        return Result("move tin", n_brain_calls=1, stop_reason="budget")

    def test_resident_cli_switches_both_directions(self):
        commands = ["move tin", "brain " + SPLIT, "move tin", "brain " + GEMINI, "move tin", "q"]
        with patch.object(sys, "argv", ["run_real.py", "--dry_run"]), \
             patch("builtins.input", side_effect=commands), \
             patch.object(RR, "load_models_and_warmup", return_value=({}, Mock(accepts_obs=True))), \
             patch.object(RR, "PersistentRealSimClient", return_value=Mock(calls={})), \
             patch.object(RR, "run_episode", side_effect=self.fake_episode) as run:
            RR.main()
        self.assertEqual([c.kwargs["split_brain"] for c in run.call_args_list], [False, True, False])
        for call, model, api_model in zip(run.call_args_list, (DEFAULT_BRAIN, SPLIT, GEMINI), (DEFAULT_BRAIN, GEMINI, GEMINI)):
            record = json.loads((call.args[4] / "episode.json").read_text(encoding="utf-8"))
            self.assertEqual(record["brain"], model)
            self.assertEqual(record["api_calls"][0]["model"], api_model)
            self.assertEqual("split" in record["api_calls"][0], model == SPLIT)

    def test_console_forwards_observation_and_displays_current_gallery(self):
        with patch.dict(os.environ):
            import voice_ui as ui
        engine = ui.RobotConsoleEngine(brain_model=SPLIT)
        self.assertEqual(engine.brain_model, SPLIT)
        engine.sim = Mock()
        engine.client = RR.make_client(engine.brain_model, engine.inspector_model)
        engine.everything = Mock(accepts_obs=True, return_value=[])
        with patch.object(RR, "run_episode", side_effect=self.fake_episode) as run:
            engine._execute_task_worker("move tin", "move tin", "", True)
        engine.everything.assert_called_once_with("rgb", obs="rgbd")
        self.assertIn("图册 ID 1", engine.state["current_beat"]["object"])
        self.assertIn("SAM [3]", engine.state["current_beat"]["object"])
        self.assertIn("candidates_00.jpg", engine.state["images"]["candidates"])
        out = run.call_args.args[4]
        record = json.loads((out / "episode.json").read_text(encoding="utf-8"))
        self.assertEqual(record["api_calls"][0]["split"]["sam_numbers"], [3])
        (out / "s01_seg.jpg").touch()
        engine._refresh_run_images(out, out.name)
        self.assertFalse(engine.state["images"].get("candidates"))

    def test_resident_cli_retry_preserves_preview_and_does_not_reload(self):
        sim = Mock(calls={})
        with patch.object(sys, "argv", ["run_real.py"]), \
             patch("builtins.input", side_effect=["dry: move tin", "r", "q"]), \
             patch.object(RR, "load_models_and_warmup", return_value=({}, Mock(accepts_obs=True))) as load, \
             patch.object(RR, "PersistentRealSimClient", return_value=sim) as worker, \
             patch.object(RR, "run_episode", side_effect=self.fake_episode):
            RR.main()
        load.assert_called_once()
        worker.assert_called_once_with(boot_dry_run=False)
        self.assertEqual([c.kwargs["dry_run"] for c in sim.begin_episode.call_args_list], [True, True])

    def test_resident_lock_releases_on_exit(self):
        with RR.resident_lock():
            with self.assertRaises(SystemExit), RR.resident_lock():
                self.fail("duplicate session acquired the camera")
        with RR.resident_lock():
            pass

    def test_parallel_boot_cleans_up_worker_on_model_failure(self):
        sim = Mock()
        opened = threading.Event()

        def worker(**_):
            opened.set()
            return sim

        def load():
            self.assertTrue(opened.wait(timeout=5))
            raise ValueError("model failure")

        with patch.object(RR, "load_models_and_warmup", load), patch.object(RR, "PersistentRealSimClient", worker):
            with self.assertRaisesRegex(ValueError, "model failure"):
                RR.boot_resident(boot_dry_run=True)
        sim.return_origin_and_close.assert_called_once()

    def test_console_reuse_checks_identity_health_and_preview(self):
        with patch.dict(os.environ):
            import voice_ui as ui
        engine = ui.RobotConsoleEngine(tag="voice_ui", dry_boot=True)
        engine.sim = Mock()
        engine.sim.proc.poll.return_value = None
        engine.models = {}
        engine.booting = False
        engine.state["status"] = "idle"
        app = ui.create_app(engine).test_client()
        resident = app.get("/api/resident").get_json()
        self.assertTrue(app.get("/api/status").get_json()["dry_boot"])
        self.assertEqual(app.post("/api/run", json={"text": "move tin"}).status_code, 409)
        with patch.object(ui.http.client, "HTTPConnection") as connect, patch.object(ui, "_serve_console") as serve, \
             patch.object(sys, "argv", ["voice_ui.py", "--single", "--dry_boot", "--no_browser"]):
            conn = connect.return_value
            response = conn.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(resident).encode()
            ui.main()
            conn.request.assert_called_once_with("GET", "/api/resident")
            for change in (dict(dry_boot=False), dict(worker_alive=False), dict(stream_port=8799),
                           dict(brain_model=SPLIT), dict(arm_side="other"), dict(status="shutdown")):
                response.read.return_value = json.dumps(resident | change).encode()
                with self.assertRaises(SystemExit):
                    ui.main()
            response.status = 404
            with self.assertRaises(SystemExit):
                ui.main()
            serve.assert_not_called()
            conn.connect.side_effect = ConnectionRefusedError
            ui.main()
            serve.assert_called_once()


if __name__ == "__main__":
    unittest.main()
