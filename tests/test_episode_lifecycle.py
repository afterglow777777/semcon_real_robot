"""Exercise stop, acceptance, and shutdown with a local fake worker pipe."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_real as RR
import voice_ui as UI
from semcon.v3.brain import Result


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(RR.C, "OUT_ROOT", str(self.root)))
        self.enterContext(patch.object(RR.C, "AUTO_ZERO_ON_ERROR", False))
        self.enterContext(patch.object(UI.C, "AUTO_ZERO_ON_ERROR", False))
        self.enterContext(patch.object(RR.C, "GOOGLE_KEY_FILE", str(self.root / "dummy")))
        (self.root / "dummy").write_text("offline", encoding="utf-8")
        self.enterContext(patch("builtins.print"))
        self.sent = []
        self.tactile = dict(contact_both=False, contact_any=False)
        worker = Mock()
        worker.poll.return_value = None
        worker.stdin.write.side_effect = lambda s: self.sent.append(json.loads(s))
        worker.stdout.readline.side_effect = lambda: json.dumps(
            dict(ok=True, ready=True, tactile=self.tactile, max_pad_force_n=0))
        with patch.object(RR.subprocess, "Popen", return_value=worker):
            self.sim = RR.PersistentRealSimClient()
        self.ui = UI.RobotConsoleEngine()
        self.ui.sim, self.ui.models, self.ui.booting = self.sim, {}, False
        self.ui.state["status"] = "idle"

    @property
    def commands(self):
        return [x["cmd"] for x in self.sent]

    def run_ui(self, result, dry=False):
        with patch.object(RR, "run_episode", return_value=result,
                          side_effect=result if isinstance(result, BaseException) else None):
            self.assertTrue(self.ui.start_task("move tin", dry_run=dry)[0])
            self.ui.task_thread.join(5)
            self.assertFalse(self.ui.task_thread.is_alive())

    def test_stop_during_translation_cannot_be_cleared_by_init_or_double_click(self):
        translating, resume = threading.Event(), threading.Event()

        def translate(_):
            translating.set()
            resume.wait(5)
            return dict(english_task="move tin")

        with patch.object(self.ui, "ground_text_instruction", translate), patch.object(RR, "run_episode") as run:
            self.assertTrue(self.ui.start_task("移动盒子")[0])
            self.assertTrue(translating.wait(5))
            self.assertTrue(self.ui.emergency_stop()[0])
            self.assertFalse(self.ui.start_task("move tin")[0])
            self.assertFalse(self.ui.quick_action("zero")[0])
            resume.set()
            self.ui.task_thread.join(5)
            run.assert_not_called()
        self.assertEqual(self.ui.state["status"], "stopped")
        self.assertEqual(self.commands, ["boot"])
        with self.assertRaises(KeyboardInterrupt):
            self.sim.begin_episode("move tin", self.root, dry_run=False, record_video=False)
        self.run_ui(Result("preview"), dry=True)
        self.assertEqual(self.ui.state["status"], "idle")
        self.assertTrue(self.sent[1]["dry_run"])
        self.assertFalse(self.sent[-1]["open_hand"])

    def test_unverified_requires_explicit_empty_confirmation(self):
        self.run_ui(Result("move tin", stop_reason="not verified"))
        self.assertEqual(self.ui.state["status"], "review")
        self.assertTrue(self.sim.interrupt_file.exists())
        self.assertFalse(self.ui.start_task("next")[0])
        self.assertFalse(self.ui.start_task("preview", dry_run=True)[0])
        self.assertFalse(self.ui.quick_action("zero")[0])
        self.assertNotIn("retract_ready", self.commands)
        self.assertNotIn("open_gripper", self.commands)
        self.assertTrue(self.ui.quick_action("open")[0])
        self.assertTrue(self.sim.review_required)
        before = self.commands
        self.assertTrue(self.ui.quick_action("confirm_empty")[0])
        self.assertEqual(self.commands, before)
        self.assertEqual(self.ui.state["status"], "idle")
        self.run_ui(Result("next", declared_done=True))
        self.assertEqual(self.sent[-1], dict(cmd="retract_ready", open_hand=False))

    def test_error_or_interrupt_cannot_return_on_exit(self):
        self.run_ui(RuntimeError("inspector unavailable"))
        self.assertEqual(self.ui.state["status"], "review")
        self.sim.return_origin_and_close()
        self.assertEqual(self.commands, ["boot", "init", "close"])
        self.assertFalse(self.sent[-1]["return_to_origin"])

    def test_contact_overrides_claimed_completion(self):
        self.tactile["contact_any"] = True
        self.run_ui(Result("move tin", declared_done=True))
        self.assertEqual(self.ui.state["status"], "review")
        self.assertNotIn("retract_ready", self.commands)
        self.assertNotIn("open_gripper", self.commands)

    def test_stop_during_manual_action_cannot_be_overwritten(self):
        self.run_ui(Result("move tin"))
        manual = self.sim.manual_open

        def stop_then_open(width):
            self.assertTrue(self.ui.emergency_stop()[0])
            self.assertFalse(self.ui.start_task("move tin")[0])
            manual(width)

        with patch.object(self.sim, "manual_open", stop_then_open):
            self.assertFalse(self.ui.quick_action("open")[0])
        self.assertNotIn("open_gripper", self.commands)
        self.assertTrue(self.sim.interrupted)
        self.assertEqual(self.ui.state["status"], "review")

    def test_verified_release_normal_exit_has_one_return_and_no_open(self):
        self.run_ui(Result("move tin", declared_done=True))
        self.assertEqual(self.ui.state["status"], "idle")
        self.sim.return_origin_and_close()
        self.assertEqual(self.commands[-3:], ["retract_ready", "return_origin", "close"])
        self.assertFalse(self.sent[-3]["open_hand"])
        self.assertFalse(self.sent[-1]["return_to_origin"])

    def test_preview_exit_never_returns_live_arm(self):
        self.run_ui(Result("preview"), dry=True)
        self.sim.return_origin_and_close()
        self.assertTrue(self.sent[1]["dry_run"])
        self.assertNotIn("return_origin", self.commands)
        self.assertEqual(self.commands[-1], "close")

    def test_stop_after_init_blocks_followup_rpc(self):
        self.sim.begin_episode("test", self.root, dry_run=False, record_video=False)
        self.sim.trigger_interrupt()
        for action in (self.sim.retract_ready, lambda: self.sim.call(dict(cmd="open_gripper"))):
            with self.assertRaises(KeyboardInterrupt):
                action()
        self.sim.abort_episode()
        self.assertTrue(self.sim.review_required)
        self.assertTrue(self.sim.interrupt_file.exists())
        self.assertEqual(self.commands, ["boot", "init"])

    def test_cli_unaccepted_and_retry_do_not_reset_arm(self):
        with patch.object(sys, "argv", ["run_real.py", "--no_video"]), \
             patch("builtins.input", side_effect=["move tin", "n", "r", "q"]), \
             patch.object(RR, "make_client", return_value=Mock()), \
             patch.object(RR, "boot_resident", return_value=({}, None, self.sim)), \
             patch.object(RR, "run_episode", return_value=Result("move tin", declared_done=True)):
            RR.main()
        self.assertEqual(self.commands, ["boot", "init", "state_public", "close"])
        self.assertTrue(self.sim.review_required)

    def test_reset_and_close_preserve_inflight_interrupt(self):
        spec = importlib.util.spec_from_file_location("_offline_lifecycle_worker", ROOT / "real_worker.py")
        worker = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, ufca_ik=Mock()):
            spec.loader.exec_module(worker)
        worker.RPC_OUT.close()
        s = worker.SessionReal.__new__(worker.SessionReal)
        s._hardware_live = s._returning_origin = True
        s._did_return_origin = s.dry_run = False
        s._wait_for_video = Mock()
        marker = self.root / ".ctrl_c_interrupt"
        marker.touch()
        result = s.reset_episode(str(self.root), "test", interrupt_file=str(marker))
        self.assertEqual(result["event"], "interrupted")
        self.assertTrue(marker.exists())
        self.assertFalse(s.retract_ready(open_hand=True)["ok"])
        self.assertFalse(s.return_origin()["ok"])
        s.arm, s.grip_dev, s.touch, s.cams, s.official = Mock(), Mock(), Mock(), {}, Mock()
        s.hw, s.return_origin = threading.Lock(), Mock()
        s.close()
        s.return_origin.assert_not_called()
        s.arm.close.assert_called_once()

    def test_auto_zero_on_error_recovers_on_unverified_exception_and_stop(self):
        with patch.object(RR.C, "AUTO_ZERO_ON_ERROR", True), patch.object(UI.C, "AUTO_ZERO_ON_ERROR", True):
            # 1. Unverified episode automatically forces return-to-zero and returns UI to idle
            self.sent.clear()
            self.run_ui(Result("move tin", stop_reason="not verified"))
            self.assertEqual(self.ui.state["status"], "idle")
            self.assertIn("retract_ready", self.commands)
            self.assertTrue(self.sent[-1].get("force"))

            # 2. Runtime exception automatically forces return-to-zero
            self.sent.clear()
            self.run_ui(RuntimeError("tracking failed"))
            self.assertEqual(self.ui.state["status"], "idle")
            self.assertIn("retract_ready", self.commands)
            self.assertTrue(self.sent[-1].get("force"))

            # 3. Manual stop (KeyboardInterrupt) automatically forces return-to-zero
            self.sent.clear()
            self.run_ui(KeyboardInterrupt("Ctrl+C"))
            self.assertEqual(self.ui.state["status"], "idle")
            self.assertIn("retract_ready", self.commands)
            self.assertTrue(self.sent[-1].get("force"))


if __name__ == "__main__":
    unittest.main()
