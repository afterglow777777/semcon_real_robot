"""One captured frame, mock semantic plans and software arms. No devices or network."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual_planning as D


class ObservationTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = root / "obs.npz"
        np.savez(self.file, T_w_cam=D.C._CELL_PROFILES["left"]["t_base_front"],
                 K=np.eye(3), rgb=np.zeros((8, 8, 3), np.uint8), depth=np.full((8, 8), .5))
        self.pair = Mock(src="left", folder=root, models={"grounder": NS(sam=object())})
        self.pair.held_in_scene.return_value = dict(left=None, right=None)
        self.pair.run.return_value = dict(ok=True)
        self.pair.mask_parked_arms.side_effect = lambda obs: setattr(obs, "self_mask", np.eye(8, dtype=bool))
        self.planner = Mock(history=[])
        self.planner.scene.side_effect = lambda obs, masks, sam: NS(
            obs=obs, masks=masks, workspace=np.ones_like(obs.valid))
        self.planner.plan.side_effect = self.answer
        self.segment = Mock(return_value=[np.eye(8, dtype=bool)], accepts_obs=True)
        self.log = dict(phases=[], task_verified=False, motion_sent=False)
        self.events = []
        self.enterContext(patch.object(D, "draw"))
        self.compile = self.enterContext(patch.object(D, "compile_beat", side_effect=lambda b, *_: b["arm"]))

    def answer(self, model, *, frame, scene, n, on_schedule, **_):
        arms = ["left", "right"] if not self.planner.history else ["left"]
        phases = [dict(phase=1, arms=arms), dict(phase=2, arms=["right"])]
        on_schedule(phases)
        self.assertEqual(scene.masks, [])
        frame.resolve(scene, n, {})
        self.assertEqual(len(scene.masks), 1)
        return dict(text=json.dumps(dict(beats=[dict(arm=k) for k in arms])),
                    split=dict(phases=phases, semantic=dict(arms=arms)))

    def preview(self, **opts):
        return D.plan_observation(self.file, pair=self.pair, planner=self.planner, model=Mock(),
                                  segment=self.segment, log=self.log,
                                  progress=lambda event, item, **kw: self.events.append(event), **opts)

    def test_collision_retry_uses_same_observation_and_only_simulates_the_revised_first_phase(self):
        collision = dict(reason="inter_arm_contact", sample=81, left_part="wrist", right_part="finger")
        self.pair.run.side_effect = [
            dict(ok=False, reason=collision["reason"], arms={}, joint=dict(joint_report=collision)),
            dict(ok=True),
        ]
        self.assertTrue(self.preview(replans=2))
        self.segment.assert_called_once()
        self.pair.mask_parked_arms.assert_not_called()
        self.pair.held_in_scene.assert_called_once()
        first, second = self.planner.plan.call_args_list
        self.assertIs(first.kwargs["frame"], second.kwargs["frame"])
        self.assertIsNot(first.kwargs["scene"], second.kwargs["scene"])
        self.assertEqual(first.kwargs["note"], "")
        self.assertIn("inter_arm_contact", second.kwargs["note"])
        self.assertIn("finger", second.kwargs["note"])
        failed, accepted = self.log["phases"]
        self.assertEqual(failed["feedback"]["joint"], collision)
        self.assertIs(failed["feedback"]["executed"], False)
        self.assertEqual(self.planner.history[0]["rejected"], failed["feedback"])
        self.assertIs(self.planner.history[1]["visually_verified"], False)
        self.assertIsNone(accepted["self_mask_px"])
        self.assertEqual(self.log["pending_phases"], 1)
        self.assertFalse(self.log["task_verified"] or self.log["motion_sent"])
        attempt, retry = self.pair.run.call_args_list
        self.assertIs(attempt.args[2], retry.args[2])
        self.assertEqual(retry.args[0]["phase"], 1)
        self.assertEqual(retry.args[1], {"left": "left"})
        self.assertEqual(self.events.count("rejected"), 1)
        self.assertEqual(self.events.count("validated"), 2)

    def test_explicit_parked_mask_is_applied_once_across_retries(self):
        self.pair.run.return_value = dict(ok=False, reason="unreachable", arms={})
        self.assertFalse(self.preview(assume_photo=True, replans=1))
        self.pair.mask_parked_arms.assert_called_once()
        self.assertEqual([item["self_mask_px"] for item in self.log["phases"]], [8, 8])
        self.assertEqual(self.pair.run.call_count, 2)
        self.segment.assert_called_once()
        self.assertNotIn("pending_phases", self.log)

    def test_mismatched_and_unknown_camera_frames_fail_before_perception(self):
        self.pair.src = "right"
        with self.assertRaises(ValueError):
            self.preview()
        np.savez(self.file, T_w_cam=np.eye(4))
        with self.assertRaises(ValueError):
            self.preview()
        self.segment.assert_not_called()
        self.planner.plan.assert_not_called()
        self.pair.run.assert_not_called()

    def test_no_action_does_not_mean_verified_completion(self):
        self.planner.plan.side_effect = None
        self.planner.plan.return_value = dict(text='{"beats":[]}', split=dict(phases=[]))
        with self.assertRaises(ValueError):
            self.preview()
        self.pair.run.assert_not_called()
        self.assertIs(self.log["task_verified"], False)

    def test_fatal_semantic_error_drains_inflight_segmentation_without_retry(self):
        self.planner.plan.side_effect = None
        self.planner.plan.return_value = dict(error="backend unavailable", fatal=True, split={})
        with patch.object(D, "Frame") as frame:
            frame.return_value.future.cancel.return_value = False
            with self.assertRaisesRegex(RuntimeError, "backend unavailable"):
                self.preview(replans=2)
            frame.return_value.future.exception.assert_called_once()
        self.planner.plan.assert_called_once()
        self.pair.run.assert_not_called()
