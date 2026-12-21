"""Measured-state planning tests. Only in-memory shadows, no camera, drive or planner process."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dual_shadow as S
from semcon.v3.executor import Held


class MeasuredSessionTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pair = S.OfflinePair(dict(grounder=NS(sam=None), taskgeo=None, tip=None), self.folder, "left")
        self.held = dict.fromkeys(S.ARMS)
        self.snapshot = {}
        for i, side in enumerate(S.ARMS):
            arm = S.ShadowArm.__new__(S.ShadowArm)
            spec = S.C._CELL_PROFILES[side]
            arm.side, arm.dry_run = side, True
            arm._interrupt_file = arm.force_target = None
            arm.width_limit = float(spec["gripper"]["max_gap_m"])
            arm.T_front = np.asarray(spec["t_base_front"])
            arm.dt = S.C.OFFICIAL_TRAJ_DT
            arm.max_pad_force = 0.
            arm.official = Mock()
            arm._init_shadow_state(np.zeros(6), initial_width=arm.width_limit)
            arm.pure = NS(_rng=np.random.default_rng(99))
            arm.begin()
            arm.events.append(dict(kind="stale"))
            self.pair.workers[side] = arm
            self.snapshot[side] = dict(q=[.002 + i * .001, 0., 0., 0., 0., 0.],
                                       gap_m=.045 + i * .003, in_contact=False)

    def session(self):
        return self.pair.live_session(self.folder, None, self.snapshot, self.held)

    def run_left(self, session, runner):
        phase = dict(phase=1, before=dict.fromkeys(S.ARMS), after=dict.fromkeys(S.ARMS),
                     coordination="independent", actions={"left": {}})
        beat = NS(obj=np.eye(3), touch={}, traj={})
        self.enterContext(patch.object(S, "arm_view", return_value=(NS(table_z=0.), beat)))
        for name in ("patch_fast_executor", "compile_lookahead_constraints", "compile_tactile_spec"):
            self.enterContext(patch.object(S.F, name))
        with patch.object(S.Executor, "run", runner):
            return session.run(phase, {"left": beat}, None, 0)

    def test_measured_mask_uses_capture_gap_and_pose_without_changing_limits(self):
        self.snapshot["left"]["in_contact"] = True
        self.held["left"] = Held("part", np.eye(3), .5)
        seen = {}

        def record(arm, depth, K, T):
            seen[arm.side] = (arm._shadow_initial_q.copy(), arm.width_limit)
            return np.full_like(depth, arm.side == "left", dtype=bool)

        with self.session() as session:
            left = session.workers["left"]
            self.assertIsNot(left, self.pair.workers["left"])
            self.assertIsNot(session.held["left"], self.held["left"])
            self.assertTrue(left.tactile()["contact_both"])
            self.assertIsNone(left.feel()["load_n"])
            self.assertEqual(left.events, [])
            self.assertEqual(left._shadow_pad_n, 0.)
            self.snapshot["left"]["q"][0] = .5
            obs = NS(K=dict(fx=1., fy=1., cx=1., cy=1.), depth=np.ones((3, 4)),
                     self_mask=None, valid=np.ones((3, 4), bool))
            with patch.object(S.ShadowArm, "self_mask", record):
                self.assertEqual(session.mask_parked_arms(obs), 12)
            self.assertEqual(seen["left"][0][0], .002)
            self.assertEqual(seen["right"][0][0], .003)
            for side in S.ARMS:
                self.assertEqual(seen[side][1], self.snapshot[side]["gap_m"])
                self.assertEqual(session.workers[side].width_limit, self.pair.workers[side].width_limit)
        for arm in self.pair.workers.values():
            arm.official.close.assert_not_called()
            np.testing.assert_array_equal(arm.q(), np.zeros(6))

    def test_validate_measurement_before_planning(self):
        for k, v in [("q", [0.] * 5), ("q", [np.nan] * 6), ("q", [8.] * 6),
                     ("gap_m", -.1), ("gap_m", np.nan), ("gap_m", .3), ("in_contact", "false"),
                     ("in_contact", True)]:
            with self.subTest(k=k, v=v), patch.dict(self.snapshot["right"], {k: v}):
                with self.assertRaisesRegex(ValueError, "right"):
                    self.session()
        self.held["left"] = Held("part", np.eye(3), .5)
        with self.assertRaisesRegex(ValueError, "contact"):
            self.session()

    def test_measured_near_stop_pose_is_retained_but_only_legal_start_is_planned(self):
        self.snapshot["left"]["q"][1:3] = [.007286408916115761, .00021304024267]
        session = self.session()
        left, right = (session.workers[s] for s in S.ARMS)
        np.testing.assert_array_equal(left._shadow_initial_q, self.snapshot["left"]["q"])
        np.testing.assert_array_equal(left._measured[:6], self.snapshot["left"]["q"])
        np.testing.assert_array_equal(left.q()[1:3], [0., 0.])
        self.assertAlmostEqual(right.q()[5], 0.)
        self.assertEqual(right._shadow_initial_q[5], 0.)
        for arm in (left, right):
            arm.validate_events(np.vstack(arm.curve))
        self.snapshot["left"]["q"][1] = .026
        with self.assertRaisesRegex(ValueError, "left"):
            self.session()

    def test_contiguous_events_waiting_arm_and_no_synthetic_feedback(self):
        def run(ex, beat, view, held, tag):
            a = ex.sim
            a.open_gripper(.05)
            q = a.q()
            goal = q.copy()
            goal[0] += .01
            a._run_official_traj([q, goal], a.dt, stop_force_n=8., phase="2_grasp_entry")
            a.squeeze(3., 5.)
            with patch.object(S.SessionReal, "set_down", return_value=dict(ok=True)):
                a.call(dict(cmd="set_down", held_pts_tcp=[], place={}, env_pts_w=[], mu=.5))
            with patch.object(a, "move_linear", return_value=dict(ok=True)):
                a.call(dict(cmd="leave"))
            return S.Outcome(True, "simulated load 1.5 N", None,
                             dict(chosen=dict(rank=1), squeeze=dict(ok=True, load_n=1.5)))

        session = self.session()
        session.workers["right"].events.append(dict(kind="stale"))
        report = self.run_left(session, run)
        self.assertTrue(report["ok"], report)
        self.assertFalse(report["executed"])
        self.assertIsNone(report["physical_feedback"])
        self.assertNotIn("simulated load", str(report))
        self.assertEqual(report["arms"]["left"]["log"], dict(chosen=dict(rank=1)))
        left, right = (session.workers[k] for k in S.ARMS)
        self.assertEqual(right.events, [])
        self.assertEqual(np.vstack(right.curve).shape, (1, 7))
        curve = np.vstack(left.curve)
        self.assertEqual(curve.shape[1], 7)
        self.assertEqual([e["kind"] for e in left.events], ["position", "move", "squeeze", "position"])
        first, move, squeeze, release = left.events
        self.assertEqual(first["start"], 0)
        self.assertFalse(first["requires_support"])
        self.assertEqual(move["phase"], "2_grasp_entry")
        self.assertEqual(move["stop_force_n"], 8.)
        self.assertEqual(squeeze["f_target"], 3.)
        self.assertEqual(squeeze["f_cap"], 5.)
        self.assertTrue(release["requires_support"])
        self.assertEqual(release["end"], len(curve) - 1)
        for a, b in zip(left.events, left.events[1:]):
            self.assertEqual(a["end"], b["start"])
        for event in (first, squeeze, release):
            self.assertEqual(event["width"], curve[event["end"], 6])
        left.begin()
        self.assertEqual(left.events, [])

    def test_unrecorded_joint_changes_fail_before_replay(self):
        for mode in ("before_move", "after_grip", "extra_curve_row"):
            def run(ex, beat, view, held, tag):
                a = ex.sim
                if mode == "after_grip":
                    a.open_gripper(.05)
                a._shadow_q[0] += .001
                if mode == "before_move":
                    a._run_official_traj([a.q(), a.q()], a.dt)
                if mode == "extra_curve_row":
                    a.curve.append(np.r_[a.q(), a.gripper_width()][None, :])
                return S.Outcome(True, "ok", None)

            session = self.session()
            with self.subTest(mode=mode), patch("dual_replay.replay_joint_phase") as replay:
                report = self.run_left(session, run)
                self.assertFalse(report["ok"])
                self.assertIn("unrecorded motion", report["reason"])
                replay.assert_not_called()
                self.assertEqual(session.workers["left"].events, [])
                self.assertEqual(session.workers["left"].q()[0], self.snapshot["left"]["q"][0])

    def test_confirmed_hold_transport_and_release_keep_support_boundary(self):
        self.held["right"] = Held("part", np.eye(3), .5)
        self.snapshot["right"]["in_contact"] = True
        arm = self.session().workers["right"]
        q = arm.q()
        goal = dict(q_before=q, T=arm.tcp_w(), back_m=.05)
        arm.env_tree = Mock(return_value=None)
        arm.goals = Mock(return_value=([goal], None))
        arm.plan_path = Mock(return_value=dict(ok=True, path=[q, q]))
        arm.official.plan_joint_waypoints_traj.return_value = ([q, q], arm.dt)
        arm.official.plan_cartesian_traj.return_value = ([q, q], arm.dt)
        result = arm.call(dict(cmd="set_down", held_pts_tcp=np.eye(3).tolist(),
                               place={}, env_pts_w=[], mu=.5))
        self.assertTrue(result["ok"])
        self.assertNotIn("load_before_n", result)
        self.assertIsNone(result["feel"]["load_n"])
        self.assertIn("pending", result["by"])
        self.assertTrue(arm.call(dict(cmd="leave", back_m=0.))["ok"])
        transport, place, release, retreat = arm.events
        self.assertEqual(transport["phase"], "4_transport")
        self.assertEqual(place["phase"], "5_place_down")
        self.assertEqual(release["start"], place["end"])
        self.assertTrue(release["requires_support"])
        self.assertEqual(retreat["phase"], "6_leave")
        arm.validate_events(np.vstack(arm.curve))


if __name__ == "__main__":
    unittest.main()
