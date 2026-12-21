"""Inspector protocol and telemetry replay. No camera, worker or model is imported."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upper.semcon_er2_v3.inspector_feedback import (
    inspector_prompt, physical_feedback, physical_findings, validate_verdict,
)


class PhysicalFeedbackTest(unittest.TestCase):
    def test_historical_early_support_is_evidence_for_review(self):
        # runs/voice_ui/1220_161346, beat 1. The worker samples feel before leave().
        log = dict(set_down=dict(
            ok=True, holding=True, by="something carries it from below",
            load_before_n=2.17, sigma_n=0.171, short_of_goal_mm=184., off_mm=5.9,
            lowered_mm=-189.7, back_m=0.2,
            feel=dict(pads_n=[12., 12.], shear_n=3.8, load_n=-1.22, width_mm=16.4, both=True),
        ))
        feedback = physical_feedback(log, monitor=dict(anomaly=False), held=None, ok=True)
        sd = feedback["set_down"]
        self.assertTrue(sd["holding"])
        self.assertIsNone(feedback["held"])
        self.assertEqual(sd["tcp_above_goal_mm"], 189.7)
        self.assertEqual(sd["short_of_goal_mm"], 184.)
        self.assertEqual(sd["off_mm"], 5.9)
        self.assertEqual(sd["feel"]["load_n"], -1.22)
        self.assertEqual(sd["command"]["back_m"], 0.2)
        self.assertIn("set_down_stopped_before_goal", feedback["flags"])
        self.assertFalse(physical_findings(feedback))
        prompt = inspector_prompt(feedback)
        self.assertIn("Cross-check support", prompt)
        self.assertIn("before release", prompt)
        self.assertEqual(json.loads(prompt.splitlines()[-1]), feedback)

    def test_pose_estimates_and_commands(self):
        feedback = physical_feedback(dict(
            contact="two_finger", trajectory="to_point",
            approach=dict(ok=True, err_rad=0.01, pos_err_mm=3., stopped_force_n=8.8),
            transport=dict(err_rad=0.02),
            squeeze=dict(ok=True, pads_n=[7., 8.], both=True, width_mm=19.5),
            lift=dict(ok=True, grip_n=12., raises=0, feel=dict(load_n=1.5, both=True)),
            dynamic_tracking=dict(track_events=[{}, dict(total_shift_mm=[3, -2, 0])]),
        ), held=SimpleNamespace(name="blue tin"))
        self.assertEqual(feedback["approach"]["pos_err_mm"], 3.)
        self.assertEqual(feedback["approach"]["stopped_force_n"], 8.8)
        self.assertEqual(feedback["transport"], {"err_rad": 0.02})
        self.assertEqual(feedback["squeeze"]["feel"]["pads_n"], [7., 8.])
        self.assertEqual(feedback["lift"]["command"], dict(grip_n=12., raises=0))
        self.assertEqual(feedback["lift"]["feel"]["load_n"], 1.5)
        self.assertEqual(feedback["tracking"]["last_estimated_shift_mm"], [3, -2, 0])
        self.assertEqual(feedback["held"], "blue tin")
        self.assertIn("estimates", inspector_prompt(feedback))
        self.assertFalse(physical_findings(feedback))

    def test_definite_conflicts_even_when_overall_ok(self):
        for log in (
            dict(blocked=dict(event="stuck", arm_contact_n=4., arm_link="wrist")),
            dict(transport=dict(event="slip")), dict(approach=dict(event="not_reached")),
            dict(leave=dict(ok=False)), dict(photo=dict(ok=False)),
            dict(squeeze=dict(both=False)), dict(lift=dict(feel=dict(both=False))),
            dict(set_down=dict(ok=True, holding=False)),
            dict(set_down=dict(ok=False, holding=True, why="no support was felt below that point")),
            dict(contact="keep", follow=dict(feel=dict(both=False))),
            dict(follow=dict(ok=True, contact_share=0.)),
        ):
            with self.subTest(log=log):
                self.assertTrue(physical_findings(physical_feedback(log, ok=True)))
        self.assertTrue(physical_findings(physical_feedback({}, ok=False)))

    def test_follow_distinguishes_normal_stop_from_interruptions(self):
        for stop in ("the contact was lost", "the arm itself met something", "interrupted by Ctrl+C",
                     "it was still moving slowly when the time ran out"):
            with self.subTest(stop=stop):
                feedback = physical_feedback(dict(follow=dict(ok=True, stopped=stop)))
                self.assertTrue(physical_findings(feedback))
        log = dict(contact="fingertip", follow=dict(
            ok=True, stopped="it did not move any further", moved=20., asked=35., unit="mm",
            feel=dict(both=False), contact_share=0.86, force_max_n=4., steps_log=[0] * 10000,
        ))
        feedback = physical_feedback(log, monitor=dict(anomaly=True, reasons=["no_scene_change"]))
        self.assertEqual(feedback["follow"]["command"]["asked"], 35.)
        self.assertEqual(feedback["follow"]["moved"], 20.)
        self.assertNotIn("steps_log", feedback["follow"])
        self.assertFalse(physical_findings(feedback))
        self.assertTrue(physical_findings(physical_feedback(log, {"force_not_done": True})))

    def test_only_available_signals_are_sent(self):
        self.assertFalse(physical_findings(physical_feedback(None)))
        log = dict(approach=dict(pos_err_mm=float("nan")),
                   follow=dict(contact_share=0., force_mean_n=float("inf")),
                   squeeze=dict(both=False, pads_n=[1., None]))
        feedback = physical_feedback(log, monitor=dict(anomaly=True, reasons=["x" * 500] * 1000))
        self.assertNotIn("approach", feedback)
        self.assertEqual(feedback["follow"], {"contact_share": 0.})
        self.assertEqual(feedback["squeeze"]["feel"], {"both": False})
        self.assertLess(len(inspector_prompt(feedback)), 1500)
        preview = physical_feedback(log, dry_run=True, ok=True, held="tin")
        self.assertEqual(preview["source"], "dry_run")
        self.assertNotIn("squeeze", preview)
        self.assertNotIn("held", preview)
        self.assertIn("No physical execution", inspector_prompt(preview))


class VerdictTest(unittest.TestCase):
    yes = dict(seen="The tin is now on the plate.", reached=True, task_done=True, problem="",
               moved_by_mistake=[], open_findings=[])

    def test_historical_unintended_displacement(self):
        # runs/voice_ui/1220_153127. The object was moved but a bystander was overturned.
        raw = dict(self.yes, seen="The white square box is now upside down.",
                   moved_by_mistake=["white square box"],
                   problem="The white square box was flipped upside down during the grasp or extraction.")
        result = validate_verdict(raw)
        self.assertFalse(result["_valid"])
        self.assertFalse(result["task_done"])
        self.assertFalse(result["reached"])
        self.assertEqual(result["moved_by_mistake"], raw["moved_by_mistake"])
        self.assertEqual(result["problem"], raw["problem"])
        self.assertTrue(result["_reported"]["task_done"])
        self.assertTrue(raw["task_done"])

    def test_valid_full_and_partial_progress(self):
        text = json.dumps(self.yes)
        for raw in (self.yes, text, "```json\n" + text + "\n```"):
            self.assertTrue(validate_verdict(raw)["_valid"])
            self.assertTrue(validate_verdict(raw)["task_done"])
        partial = dict(self.yes, task_done=False, open_findings=["The lid is still open."])
        self.assertTrue(validate_verdict(partial)["_valid"])
        self.assertTrue(validate_verdict(partial)["reached"])
        incomplete = dict(partial, reached=False, problem="The lid stuck.")
        self.assertTrue(validate_verdict(incomplete)["_valid"])

    def test_reject_incomplete_mistaken_or_conflicting_output(self):
        missing = [{k: v for k, v in self.yes.items() if k != field} for field in self.yes]
        duplicate = json.dumps(self.yes)[:-1] + ', "task_done": true}'
        for raw in (None, {}, [], "", "{}", "null", "not JSON", duplicate, *missing,
                    dict(self.yes, reached=False), dict(self.yes, reached=1),
                    dict(self.yes, problem="Wrong object."), dict(self.yes, problem=None),
                    dict(self.yes, moved_by_mistake=["bottle"]), dict(self.yes, seen="   "),
                    dict(self.yes, task_done="true"), dict(self.yes, open_findings=["object lost"]),
                    dict(self.yes, moved_by_mistake="none"), dict(self.yes, open_findings=[None])):
            with self.subTest(raw=raw):
                result = validate_verdict(raw)
                self.assertFalse(result["_valid"])
                self.assertFalse(result["task_done"])
                self.assertFalse(result["reached"])
                self.assertTrue(result["_errors"])
                self.assertFalse(validate_verdict(result)["_valid"])


if __name__ == "__main__":
    unittest.main()
