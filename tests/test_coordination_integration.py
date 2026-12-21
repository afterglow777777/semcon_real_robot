"""Offline phase, single-arm dispatch, frame reuse and physical evidence integration tests."""

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
import fast_v3_er2 as F
from upper.semcon_v22g.coordination import ARMS, dispatch, schedule
from upper.semcon_v22g.frame import Frame
from upper.semcon_v22g.planner import GeminiBrain, SplitClient, SplitPlanner


EMPTY = dict(left=None, right=None)
YES = dict(seen="Tin on plate", reached=True, problem="", task_done=True,
           moved_by_mistake=[], open_findings=[])


def action(arm, phase=1, *, hold=False, keep=False, mode="independent"):
    name = "green tin" if arm == "left" else "white box"
    return dict(arm=arm, phase=phase, object=name, coordination=mode,
                contact="keep" if keep else "two_finger",
                motion=dict(kind="lift") if hold else dict(kind="place_on", destination="plate"),
                finish=dict(hand="hold" if hold else "open"), until=name + (" held" if hold else " on plate"))


def plan(*actions):
    return dict(task_status="in_progress", beats=list(actions))


class PhaseTest(unittest.TestCase):
    def test_wait_preserves_grasp_and_keep_is_arm_specific(self):
        beats = [action("left", hold=True), action("right", 2), action("left", 3, keep=True)]
        phases = schedule(plan(*beats), "right", EMPTY)
        self.assertEqual(phases[1]["before"], dict(left="green tin", right=None))
        self.assertEqual(phases[1]["after"], phases[2]["before"])
        self.assertEqual(phases[2]["after"], EMPTY)
        self.assertEqual(EMPTY, {"left": None, "right": None})
        for bad in (action("right", 3, keep=True), action("left", 3),
                    dict(beats[-1], object="different object")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                schedule(plan(*beats[:2], bad), "right", EMPTY)

    def test_reject_invalid_timing_and_incomplete_pairs(self):
        for beats in ([action("left", 2)], [action("left"), action("right", 3)],
                      [action("left"), action("left")], [action("right", mode="coupled")],
                      [action("left"), action("right", mode="coupled")],
                      [action("left", True)], [action("other")],
                      [dict(action("left", hold=True), finish={"hand": "open"})]):
            with self.subTest(beats=beats), self.assertRaises(ValueError):
                schedule(plan(*beats), "left", EMPTY)

    def pair(self, mode="independent"):
        phase, = schedule(plan(*(action(k, mode=mode) for k in ARMS)), "left", EMPTY)
        points = np.eye(3) * .01
        compiled = {k: NS(obj=points + .1*i, region=points + .1*i) for i, k in enumerate(ARMS)}
        backend = Mock(arms=ARMS)
        backend.prepare_phase.return_value = NS(
            frame_id=7, arms=ARMS, paths_verified=True, interarm_verified=True, coupling_verified=True)
        backend.execute_phase.return_value = {k: NS(ok=True, held=None) for k in ARMS}
        return phase, compiled, backend

    def test_never_submit_partial_or_overlapping_geometry(self):
        for reason in ("missing arm", "partial", "same object", "same contact"):
            phase, compiled, backend = self.pair("coupled" if reason == "same contact" else "independent")
            if reason == "missing arm":
                backend.arms = ("left",)
            elif reason == "partial":
                del compiled["right"]
            elif reason == "same object":
                compiled["right"].obj = compiled["left"].obj.copy()
            else:
                compiled["right"].region = compiled["left"].region.copy()
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                dispatch(backend, phase, compiled, 7)
            backend.prepare_phase.assert_not_called()
            backend.execute_phase.assert_not_called()

    def test_only_verified_complete_current_ticket_executes(self):
        for key, value in (("frame_id", 6), ("arms", ("left",)), ("paths_verified", False),
                           ("interarm_verified", False), ("coupling_verified", False)):
            phase, compiled, backend = self.pair("coupled")
            setattr(backend.prepare_phase.return_value, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                dispatch(backend, phase, compiled, 7)
            backend.execute_phase.assert_not_called()
        phase, compiled, backend = self.pair()
        self.assertEqual(set(dispatch(backend, phase, compiled, 7)), set(ARMS))
        backend.execute_phase.assert_called_once_with(backend.prepare_phase.return_value)
        backend.stop_all.assert_not_called()

    def test_stop_both_on_interruption_or_inconsistent_receipts(self):
        for cause in ("interrupted", "partial", "failure", "malformed held", "not released"):
            phase, compiled, backend = self.pair()
            receipts = backend.execute_phase.return_value
            if cause == "interrupted":
                backend.execute_phase.side_effect = KeyboardInterrupt
            elif cause == "partial":
                del receipts["right"]
            elif cause == "failure":
                receipts["left"].ok = False
            elif cause == "malformed held":
                receipts["left"].held = "tin"
            else:
                receipts["right"].held = NS(name="white box")
            with self.subTest(cause=cause), self.assertRaises(KeyboardInterrupt if cause == "interrupted" else ValueError):
                dispatch(backend, phase, compiled, 7)
            backend.stop_all.assert_called_once()

    def test_completion_requires_both_hands_known_empty(self):
        planner = SplitPlanner("move both", Path("."), RR.C.V22G_PROFILE)
        planner.records = [dict(verified=True)]
        self.assertTrue(planner.ready(EMPTY, []))
        self.assertTrue(planner.confirmed(EMPTY, [], YES))
        for hands in (dict(left=None), dict(EMPTY, right=NS(name="box")), dict(EMPTY, left=NS(name="tin"))):
            self.assertFalse(planner.ready(hands, []))
            self.assertFalse(planner.confirmed(hands, [], YES))
        self.assertFalse(planner.confirmed(EMPTY, ["unresolved"], YES))


class CoordinationIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        y, x = np.indices((260, 520))
        tin = (x >= 50) & (x < 75) & (y >= 50) & (y < 75)
        box = (x >= 115) & (x < 211) & (y >= 30) & (y < 80)
        plate = (x >= 280) & (x < 380) & (y >= 60) & (y < 160)
        tray = (x >= 404) & (x < 504) & (y >= 60) & (y < 160)
        self.masks = [plate, box, tin, tray]
        fixed = .08 * box + .016 * plate + .016 * tray
        self.before, self.after = [
            NS(rgb=np.full((*x.shape, 3), i, np.uint8), valid=np.ones_like(tin), self_mask=None,
               Pw=np.stack((x * .002, y * .002, z), axis=-1), depth=1. - z,
               table_z=0., dirs=dict(zip(("right", "forward", "up"), np.eye(3))))
            for i, z in enumerate((.06 * tin + fixed, .06 * np.roll(tin, (48, 268), axis=(0, 1)) + fixed))
        ]
        self.close = self.folder / "wrist.jpg"
        Image.new("RGB", (120, 80)).save(self.close)
        self.left = dict(source=1, target=3, constraints={})
        self.right = dict(source=2, target=3, constraints={})

    def episode(self, answers, *, verdicts=(), log=None, arm="left", max_beats=1, outcome=None):
        model = GeminiBrain(NS(brain_model="offline"))
        model.parallel_grounding = False  # A scripted queue has a fixed question order.
        inspector = Mock()
        inspector.ask.side_effect = [dict(text=json.dumps(v)) for v in verdicts]
        client = SplitClient(model, inspector)
        sim, executor = Mock(), Mock()
        executor.run.return_value = outcome or NS(held=None, ok=True, text="released", touched=True,
                                                  log=log or {}, close_up=self.close)
        models = dict(grounder=NS(sam=Mock()), taskgeo=None, tip=None)
        # A barrier proves real overlap without inferring it from durations.
        started, semantic = threading.Event(), threading.Event()
        observations, frames = [], []
        replies = iter(answers)

        def segment(rgb, obs):
            self.assertIs(rgb, obs.rgb)
            observations.append(obs)
            started.set()
            self.assertTrue(semantic.wait(5), "SAM blocked the start of semantic planning")
            return self.masks

        segment.accepts_obs = True

        def respond(system, user, images, *, native, limit):
            if not native:
                self.assertTrue(started.wait(5))
                semantic.set()
            return next(replies)

        def make_frame(*args):
            frames.append(Frame(*args))
            return frames[-1]

        model.ask = Mock(side_effect=respond)
        with patch("semcon.perception.load_obs", side_effect=[self.before, self.after]), \
             patch("semcon.v3.executor.Executor", return_value=executor), patch.object(F, "patch_fast_executor"), \
             patch.object(F, "_get_object_tracker", return_value=None), \
             patch.object(F, "check_obs_quality", return_value={"unreliable": False, "reasons": []}), \
             patch.object(RR.C, "SAM_ROI", None), patch.object(RR.C, "ARM_SIDE", arm, create=True), \
             patch("upper.semcon_v22g.frame.Frame", side_effect=make_frame):
            try:
                result = RR.run_episode(sim, dict(language="move the objects", table_z=0), models, client.ask,
                                        self.folder, max_beats=max_beats, everything=segment, split_brain=True)
            finally:
                semantic.set()
                for frame in frames:
                    frame.future.result(timeout=5)
        return NS(res=result, sim=sim, executor=executor, model=model,
                  inspector=inspector.ask, observations=observations)

    def test_single_arm_never_executes_any_prefix_of_joint_job(self):
        other_target = dict(action("right"), motion=dict(kind="place_on", destination="tray"),
                            until="white box on tray")
        for name, answers in (
            ("simultaneous", [plan(action("left"), other_target), self.left, dict(self.right, target=4)]),
            ("later other arm", [plan(action("left"), action("right", 2)), self.left]),
            ("wrong arm", [plan(action("left")), self.left]),
            ("failed grounding", [plan(action("left"), action("right", 2)), dict(self.left, source=99)]),
        ):
            with self.subTest(case=name):
                run = self.episode(answers, arm="right" if name == "wrong arm" else "left")
                step, = run.res.steps
                self.assertTrue(step["split"]["requires_coordinator"])
                self.assertEqual(run.res.n_beats, 0)
                self.assertFalse(run.res.declared_done)
                self.assertEqual([c.args[0]["cmd"] for c in run.sim.call.call_args_list], ["capture"])
                run.executor.run.assert_not_called()
                if name == "simultaneous":
                    self.assertEqual(set(step["split"]["phase_geometry"]), set(ARMS))
                    self.assertEqual([b["arm"] for b in step["plan"]["beats"]], list(ARMS))
                    self.assertEqual([g["target"][0] for g in step["split"]["geometry"]], [280, 404])

    def test_gemini_grounding_overlaps_but_retains_arm_order(self):
        model = GeminiBrain(NS(brain_model="offline"))
        barrier = threading.Barrier(2, timeout=3)
        def answer(system, user, images, *, native, limit):
            if not native:
                return plan(action("left"), dict(action("right"), motion=dict(kind="place_on", destination="tray")))
            barrier.wait()
            if json.loads(user)["source"] == "green tin":
                return dict(self.left)
            return dict(self.right, target=4)
        model.ask = answer
        planner = SplitPlanner("move both", self.folder, RR.C.V22G_PROFILE)
        scene = planner.scene(self.before, self.masks, Mock())
        result = planner.plan(model, scene=scene, held=EMPTY, note="", findings=[], n=0)
        self.assertNotIn("error", result)
        self.assertEqual([g["target"][0] for g in result["split"]["geometry"]], [280, 404])

    def test_simultaneous_placements_cannot_claim_overlapping_support(self):
        run = self.episode([plan(action("left"), action("right")), self.left, self.right])
        step, = run.res.steps
        self.assertTrue(step["split"]["requires_coordinator"])
        a, b = [item["zone"] for item in step["split"]["geometry"]]
        self.assertLess(np.linalg.norm(np.subtract(a[:2], b[:2])), a[3] + b[3])
        self.assertFalse(step["plan"])
        self.assertIn("overlap", step["split"]["error"])
        run.executor.run.assert_not_called()

    def test_same_frame_retry_keeps_constraints_and_reuses_one_sam_pass(self):
        first = dict(action("right"), leave_behind=["green tin"])
        bad = dict(self.right, source=99, constraints={"l0": 1})
        good = dict(self.right, constraints={"l0": 1})
        run = self.episode([plan(first), bad, plan(action("right")), good], arm="right", verdicts=[YES])
        self.assertEqual(len(run.observations), 1)
        self.assertIs(run.observations[0], self.before)
        machine = run.model.ask.call_args_list
        self.assertEqual([c.kwargs["native"] for c in machine], [False, True, False, True])
        for call in machine[1::2]:
            self.assertIs(call.args[2][0], self.before.rgb)
            self.assertEqual(json.loads(call.args[1])["constraints"], {"l0": "green tin"})
        self.assertEqual(json.loads(machine[0].args[1])["preferred_arm"], "right")
        run.executor.run.assert_called_once()
        self.assertEqual(run.res.steps[-1]["plan"]["beats"][0]["arm"], "right")
        self.assertEqual(run.executor.run.call_args.args[0].leave[0][0], "green tin")

    def test_no_mask_reuse_across_frame_or_observation_boundaries(self):
        frame = Frame(self.before, 4, lambda _: self.masks, lambda rgb, _: Image.fromarray(rgb), self.folder)
        frame.future.result(timeout=5)
        for obs, n in ((self.after, 4), (self.before, 5)):
            scene = NS(obs=obs, masks=[], workspace=obs.valid)
            with self.assertRaises(ValueError):
                frame.resolve(scene, n, {})
            self.assertEqual(scene.masks, [])

    def test_actual_measurements_reach_both_independent_inspections(self):
        log = dict(approach=dict(pos_err_mm=1.7), lift=dict(grip_n=10, feel=dict(load_n=2.45, both=True)),
                   set_down=dict(ok=True, holding=True, lowered_mm=-18.9, short_of_goal_mm=16, off_mm=2.8))
        run = self.episode([plan(action("left")), self.left], verdicts=[dict(YES, seen="first opinion"), YES], log=log)
        self.assertTrue(run.res.declared_done)
        first, final = run.inspector.call_args_list
        self.assertEqual([len(c.args[3]) for c in (first, final)], [3, 2])
        self.assertNotIn("first opinion", final.args[2])
        for call in (first, final):
            data = json.loads(call.args[2].splitlines()[-1])
            self.assertEqual(data, run.res.steps[0]["physical_feedback"])
            self.assertEqual(data["lift"]["feel"]["load_n"], 2.45)
            self.assertEqual(data["set_down"]["tcp_above_goal_mm"], 18.9)

    def test_physical_contradiction_vetoes_positive_visual_verdict(self):
        log = dict(transport=dict(event="slip", ok=False))
        run = self.episode([plan(action("left")), self.left], verdicts=[YES], log=log, max_beats=2)
        step, = run.res.steps
        self.assertTrue(step["physical_findings"])
        self.assertFalse(step["verdict"]["_valid"])
        self.assertFalse(run.res.declared_done)
        run.inspector.assert_called_once()
        run.executor.run.assert_called_once()

    def test_manual_review_stops_even_when_inspector_requests_replan(self):
        outcome = NS(held=None, ok=False, touched=True, text="approach blocked", close_up=None,
                     log=dict(review_required=True, blocked=dict(ok=False, event="not_reached", pos_err_mm=29)))
        retry = dict(YES, reached=False, task_done=False, problem="Approach stopped")
        with patch.object(F, "_active_wrist_reobserve") as reobserve:
            run = self.episode([plan(action("left")), self.left], verdicts=[retry], max_beats=2, outcome=outcome)
        reobserve.assert_not_called()
        run.executor.run.assert_called_once()
        run.inspector.assert_called_once()
        self.assertEqual(run.res.n_brain_calls, 1)
        self.assertFalse(run.res.declared_done)
        label = run.inspector.call_args.args[2]
        self.assertEqual(json.loads(label.splitlines()[-1])["blocked"]["pos_err_mm"], 29)

    def test_reobservation_refreshes_sam_and_supplies_physics_to_next_gemini_call(self):
        log = dict(approach=dict(pos_err_mm=1.4), set_down=dict(ok=True, off_mm=0.8))
        run = self.episode([plan(action("left")), self.left, dict(task_status="done", beats=[])],
                           verdicts=[dict(YES, task_done=False, seen="earlier opinion"), YES], log=log, max_beats=2)
        self.assertTrue(run.res.declared_done)
        self.assertEqual([id(obs) for obs in run.observations], [id(self.before), id(self.after)])
        retry = run.model.ask.call_args_list[-1]
        overview, wrist = retry.args[2]
        self.assertEqual(overview.getpixel((0, 0)), (1, 1, 1))
        self.assertEqual(wrist.size, (120, 80))
        history = json.loads(retry.args[1])["history"]
        self.assertEqual(history[0]["physical_feedback"], run.res.steps[0]["physical_feedback"])
        question = run.inspector.call_args.args[2]
        self.assertNotIn("earlier opinion", question)
        self.assertEqual(json.loads(question.splitlines()[-1]), history[0]["physical_feedback"])


if __name__ == "__main__":
    unittest.main()
