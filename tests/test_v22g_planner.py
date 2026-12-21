"""Offline planning and V3 episode integration. No credentials, robot, or network."""

import base64
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
import fast_v3_er2 as F
from semcon.v3.brain import compile_beat
from upper.semcon_v22g.planner import SplitPlanner, SplitClient


def beat(name="green tin", motion="place_on", contact="two_finger", hand="open"):
    return dict(object=name, motion=dict(kind=motion, destination="plate"), finish=dict(hand=hand),
                contact=contact, until="green tin on plate", leave_behind=["white box"])


def plan(*beats):
    return dict(task_status="in_progress", beats=list(beats))


PICK = dict(source="ID 1", target=3, constraints=dict(l0=2))
DONE = dict(task_status="done", beats=[])


class PlanningTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        y, x = np.indices((260, 520))
        src = (x >= 50) & (x < 75) & (y >= 50) & (y < 75)
        box = (x >= 115) & (x < 211) & (y >= 30) & (y < 80)
        plate = (x >= 280) & (x < 380) & (y >= 60) & (y < 160)
        z = src * .06 + box * .08 + plate * .016
        self.obs = SimpleNamespace(
            rgb=np.zeros((*x.shape, 3), np.uint8), valid=np.ones_like(x, bool), self_mask=None,
            Pw=np.stack([x * .002, y * .002, z], axis=-1), depth=1.0 - z, table_z=0.,
            dirs=dict(zip(("right", "forward", "up"), np.eye(3))),
        )
        self.masks = [plate, box, src]
        self.planner = SplitPlanner("move the tin", self.folder, RR.C.V22G_PROFILE)
        self.sam = Mock()
        self.scene = self.planner.scene(self.obs, self.masks, self.sam)
        self.model = Mock()

    def request(self, *answers, held=None):
        self.model.ask.side_effect = list(answers)
        return self.planner.plan(self.model, scene=self.scene, held=held, note="", findings=[], n=0)

    def test_gallery_to_v3(self):
        r = self.request(plan(beat()), PICK.copy())
        first, second = self.model.ask.call_args_list
        self.assertFalse(first.kwargs["native"])
        self.assertEqual(first.args[2][0].size, (384, 192))
        self.assertTrue(second.kwargs["native"])
        self.assertIs(second.args[2][0], self.obs.rgb)
        self.assertEqual(second.args[2][1].size, (800, 204))
        self.assertEqual(r["split"]["sam_numbers"], [3, 2, 1])
        b = json.loads(r["text"])["beats"][0]
        self.assertEqual(b["query"]["object"]["numbers"], [3])
        compiled = compile_beat(b, self.scene, None)
        np.testing.assert_allclose(compiled.traj["point"], [.659, .219, .016], atol=.002)
        self.assertEqual(compiled.leave[0][0], "white box")
        self.sam.mask.assert_not_called()
        self.assertTrue((self.folder / "candidates_00.jpg").exists())

    def test_keep_lookahead_and_box_refinement(self):
        self.sam.mask.return_value = (self.masks[2], .95)
        lift = beat(motion="pick_up", hand="hold")
        lift["leave_behind"] = []
        move = beat(contact="keep")
        r = self.request(plan(lift, move), dict(items=[dict(source=[90, 180, 150, 300],
                         trajectory=dict(kind="line"))]), dict(PICK, source=None))
        a, b = json.loads(r["text"])["beats"]
        self.assertEqual(a["trajectory"]["cm"], 12.)
        self.assertEqual(a["query"]["object"]["box"], [47, 47, 78, 78])
        self.assertEqual(b["query"]["contact"], "keep")
        self.assertIsNone(b["query"]["object"]["box"])
        self.sam.mask.assert_called_once()
        self.assertEqual(len(self.masks), 3)

    def test_refuse_bad_state_or_candidate(self):
        for answers in [(DONE,), ({},), (plan(beat(contact="keep")),),
                        (plan(beat()), dict(PICK, source=20)), (plan(beat()), dict(PICK, constraints={})),
                        (plan(beat()), dict(PICK, target=1)), (plan(beat()), dict(error="unknown")),
                        (plan(beat()), dict(PICK, source=[0, 0, 1001, 50]))]:
            r = self.request(*answers)
            self.assertEqual(r["text"], "")
            self.assertTrue(r["error"])
        r = self.request(DONE, held=SimpleNamespace(name="tin"))
        self.assertIn("empty hand", r["error"])

    def test_gemini_split_has_no_ssh_or_extra_scaling(self):
        with patch("run_real.ensure_api_key_for_model"), patch("er2_client.ER2Client") as cls, \
                patch("upper.semcon_v22g.remote.RemoteBrain.start") as start:
            client = RR.make_client("gemini-v22g", "gemini-3.8-flash")
            api = cls.return_value
            api.brain_model = "gemini-3.8-flash"
            api._ask_gemini.side_effect = [dict(text=json.dumps(s)) for s in (plan(beat()), PICK)]
            r = client.ask("brain", "", "", [], planner=self.planner, scene=self.scene, held=None,
                           note="", findings=[], n=0)
            self.assertEqual(json.loads(r["text"])["beats"][0]["query"]["object"]["box"], [50, 50, 75, 75])
            self.assertEqual(r["thinking_level"], "split-gemini")
            calls = api._ask_gemini.call_args_list
            self.assertIsNone(calls[1].args[5])
            sizes = [Image.open(io.BytesIO(base64.b64decode(data))).size for data in calls[1].args[4]]
            self.assertEqual(sizes, [(520, 260), (800, 204)])
            client.ask("inspector", "", "", [])
            api.ask.assert_called_once_with("inspector", "", "", [])
            start.assert_not_called()
            RR.close_client(client)

    def episode(self, answers, outcome=None, *, split=True, after=None, verdicts=None):
        self.model.ask.side_effect = answers
        client = SplitClient(self.model, Mock())
        sim = Mock()
        ex = Mock()
        ex.run.return_value = outcome
        models = dict(grounder=SimpleNamespace(sam=self.sam), taskgeo=None, tip=None)
        seen = []

        def segment(rgb, obs):
            seen.append(obs)
            return self.masks
        segment.accepts_obs = True

        def ask(kind, system, text, images, **kw):
            if kind == "inspector":
                if verdicts is not None:
                    return dict(text=json.dumps(next(verdicts)))
                return dict(text=json.dumps(dict(reached=True, task_done=True, open_findings=[],
                                                 moved_by_mistake=["white box"], seen="box moved")))
            if split:
                return client.ask(kind, system, text, images, **kw)
            self.assertFalse(kw)
            return dict(text=json.dumps(answers[0]))

        with patch("semcon.perception.load_obs", side_effect=[self.obs, after or self.obs]), \
             patch("semcon.v3.executor.Executor", return_value=ex), patch.object(F, "patch_fast_executor"), \
             patch.object(F, "_get_object_tracker", return_value=None), \
             patch.object(F, "check_obs_quality", return_value={"unreliable": False, "reasons": []}), \
             patch.object(RR.C, "SAM_ROI", None):
            res = RR.run_episode(sim, dict(language="move the tin", table_z=0), models, ask, self.folder,
                                 max_beats=1, everything=segment, split_brain=split)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], self.obs)
        json.dumps(res.to_dict(), allow_nan=False)
        return res, ex

    def test_episode_does_not_execute_invalid_output_or_lose_error(self):
        res, ex = self.episode([plan(beat()), dict(PICK, source=99)] * 3)
        self.assertFalse(res.declared_done)
        self.assertEqual(res.n_brain_calls, 3)
        self.assertIn("invalid candidate ID", res.steps[1]["split"]["error"])
        self.assertIn("invalid candidate ID", self.model.ask.call_args_list[2].args[1])
        ex.run.assert_not_called()

    def test_episode_mistake_overrides_done(self):
        outcome = SimpleNamespace(held=None, ok=True, text="attempted", touched=True, log={}, close_up="wrist.jpg")
        res, ex = self.episode([plan(beat()), PICK.copy()], outcome)
        ex.run.assert_called_once()
        self.assertFalse(res.declared_done)
        self.assertIn("unexpected object movement", res.stop_reason)
        self.assertEqual(res.n_brain_calls, 1)
        self.assertTrue(res.steps[0]["split"]["evidence"]["reason"])

    def test_independent_verdict_required_after_depth_evidence(self):
        after = SimpleNamespace(**vars(self.obs))
        after.Pw = self.obs.Pw.copy()
        after.Pw[self.masks[2], 2] = 0
        after.Pw[100:120, 320:340, 2] += .06
        after.depth = 1.0 - after.Pw[..., 2]
        outcome = SimpleNamespace(held=None, ok=True, text="released", touched=True, log={}, close_up="wrist.jpg")
        yes = dict(reached=True, task_done=True, open_findings=[], moved_by_mistake=[], seen="tin on plate", problem="")
        for final in (yes, {}, dict(yes, reached=False), dict(yes, open_findings=["missing tin"])):
            res, _ = self.episode([plan(beat()), PICK.copy()], outcome, after=after, verdicts=iter([yes, final]))
            self.assertEqual(res.steps[0]["final_verdict"]["_valid"], final == yes)
            self.assertEqual(res.declared_done, final == yes)

    def test_default_brain_callback_unchanged(self):
        b = json.loads(self.request(plan(beat()), PICK.copy())["text"])
        outcome = SimpleNamespace(held=None, ok=False, text="no reach", touched=False, log={}, close_up=None)
        res, ex = self.episode([b], outcome, split=False)
        ex.run.assert_called_once()
        self.assertNotIn("split", res.steps[0])


if __name__ == "__main__":
    unittest.main()
