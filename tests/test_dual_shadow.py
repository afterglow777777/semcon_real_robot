"""Only numerical models and synthetic worker state. No driver or worker process is started."""
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
import dual_shadow as S
from official_planner import OfficialSeeedPlanner, joint_bounds, motor_feasible
from real_worker import MODEL, SessionReal
from semcon.perception import load_obs
from semcon.v3.executor import Executor, Held
from tools.replay_dual import rejected_phase
from ufca_ik import UfcaIK


class FrameConventionTest(unittest.TestCase):
    def test_joint_mapping_matches_the_urdf_even_with_an_encoder_offset(self):
        cfg = NS(**vars(RR.C))
        cfg.MOTOR_ZERO_RAD = cfg._CELL_PROFILES["right"]["motor_zero_rad"]
        bridge = OfficialSeeedPlanner.__new__(OfficialSeeedPlanner)
        bridge.cfg, bridge.kin_sign = cfg, np.array(cfg.KIN_SIGN)
        bridge.dt_s = .01
        q = np.array([.3, -1.25, -.83, .38, -.49, -1.2])
        urdf = UfcaIK.from_urdf(str(cfg.URDF_PATH), tip_link="link6", limits=False)
        u = bridge.kin_to_urdf(q)
        np.testing.assert_allclose(urdf.fk(u) @ MODEL.T_tool, MODEL.fk(q), atol=2e-6)
        np.testing.assert_allclose(bridge.urdf_to_kin(u), q)
        self.assertEqual(joint_bounds(cfg)[1][5], 0.)
        self.assertTrue(motor_feasible(cfg, q))
        self.assertTrue(motor_feasible(cfg, np.zeros(6)))
        q[5] = .01
        self.assertFalse(motor_feasible(cfg, q))
        bridge._request = Mock(return_value=dict(q_mot=[-q], dt_s=.01))
        with self.assertRaisesRegex(ValueError, "J6"):
            bridge.plan_joint_waypoints_traj([q])

    def test_recorded_mask_and_legacy_capture(self):
        file = Path(self.enterContext(tempfile.TemporaryDirectory())) / "frame.npz"
        arrays = dict(K=np.eye(3), T_w_cam=np.eye(4), depth=np.full((4, 5), .5),
                      rgb=np.zeros((4, 5, 3), np.uint8))
        np.savez(file, **arrays)
        self.assertIsNone(load_obs(dict(npz=file), .001).self_mask)
        mask = np.arange(20).reshape(4, 5) < 7
        np.savez(file, **arrays, self_mask=mask)
        np.testing.assert_array_equal(load_obs(dict(npz=file), .001).self_mask, mask)


class TransactionTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pair = S.OfflinePair(dict(grounder=NS(sam=None), taskgeo=None, tip=None), self.folder, "left")
        for arm in S.ARMS:
            worker = S.ShadowArm.__new__(S.ShadowArm)
            worker.dry_run = True
            worker._init_shadow_state(np.zeros(6), initial_width=.04)
            worker.pure = NS(_rng=np.random.default_rng(99))
            worker.begin()
            self.pair.workers[arm] = worker
        self.original = self.pair.workers
        self.phase = dict(phase=1, before=dict.fromkeys(S.ARMS), after=dict.fromkeys(S.ARMS),
                          coordination="independent", actions=dict.fromkeys(S.ARMS))
        self.beats = {k: NS(obj=np.eye(3)+i, touch={}, traj={}) for i, k in enumerate(S.ARMS)}
        self.enterContext(patch.object(S, "arm_view", side_effect=lambda o,b,*_: (NS(table_z=0.), b)))
        for name in ("patch_fast_executor", "compile_lookahead_constraints", "compile_tactile_spec"):
            self.enterContext(patch.object(S.F, name))
        def run(ex, beat, view, held, tag):
            ex.sim._shadow_q[0] += .001
            ex.sim.shadow_log["segments"].append(tag)
            ex.sim.pure._rng.random()
            ex.sim.curve.append(np.r_[ex.sim.q(), .04][None, :])
            return S.Outcome(True, "ok", None, {})
        self.enterContext(patch.object(Executor, "run", run))

    def test_rejected_pair_does_not_advance_state_or_random_sequence(self):
        check = dict(reason="inter_arm_contact", left_part="F1", right_part="F2", sample=2)
        with patch("dual_replay.replay_joint_phase", return_value=dict(ok=False, reason=check["reason"],
                                                                        joint_report=check)):
            report = self.pair.run(self.phase, self.beats, None, 0)
        self.assertFalse(report["ok"])
        self.assertFalse(rejected_phase(report)["executed"])
        self.assertEqual(rejected_phase(report)["joint"], check)
        self.assertIs(self.original, self.pair.workers)
        for arm in self.pair.workers.values():
            self.assertEqual(arm.shadow_log["segments"], [])
            np.testing.assert_array_equal(arm.q(), np.zeros(6))
            self.assertEqual(arm.pure._rng.random(), np.random.default_rng(99).random())
        self.assertIsNone(self.pair._prepared)
        self.assertFalse(list(self.folder.iterdir()))

    def test_validated_pair_commits_together_and_idle_arm_waits(self):
        report = self.pair.run(self.phase, self.beats, None, 0)
        self.assertTrue(report["ok"], report)
        self.assertTrue((self.folder / "phase_00.npz").is_file())
        self.assertTrue(all(w.q()[0] == .001 for w in self.pair.workers.values()))
        self.phase["actions"].pop("right")
        self.beats.pop("right")
        self.assertTrue(self.pair.run(self.phase, self.beats, None, 1)["ok"])
        self.assertEqual(self.pair.workers["left"].q()[0], .002)
        self.assertEqual(self.pair.workers["right"].q()[0], .001)


class SupportTest(unittest.TestCase):
    def test_early_unload_must_not_trigger_release(self):
        s = SessionReal.__new__(SessionReal)
        s.dry_run = False
        s.grip_cmd = 0.
        s._weigh_stats = lambda: (2., .02)
        s._arm_reset = s._step_ctrl = Mock()
        s._interrupted = s._arm_blocked = s._aborted = lambda: False
        s.tactile = lambda: dict(contact_both=True, load_up_n=.1)
        s.q = lambda: np.zeros(6)
        s.tcp_w = lambda: np.eye(4)
        s.track = lambda T, q: q
        goal = np.eye(4)
        goal[2, 3] = -.020
        receipt = s.ease_in(goal)
        self.assertEqual(receipt["event"], "early_contact")
        self.assertTrue(receipt["review_required"])
        ex = Executor.__new__(Executor)
        ex.call = Mock(side_effect=[dict(tcp=np.eye(4)), receipt])
        held = Held("object", np.eye(3), .5)
        place = dict(point=[0., 0., 0.], enter=[0.,0.,-1.], toward=[0.,0.,1.], end_w=[0.,0.,1.])
        outcome = ex.move_held(NS(hand="open"), held, place, [], {}, "test")
        self.assertFalse(outcome.ok)
        self.assertIs(outcome.held, held)
        self.assertEqual([c.kwargs["cmd"] for c in ex.call.call_args_list], ["state_public", "set_down"])

    def test_motor_estimate_ignores_midair_torque_jitter_and_seats_at_goal(self):
        s = SessionReal.__new__(SessionReal)
        s.dry_run = False
        s.grip_cmd = 0.
        s.table_z = 0.001
        s.touch = NS(mode="motor_estimate")
        s._weigh_stats = lambda: (2.17, .15)
        s._arm_reset = Mock()
        s._interrupted = s._arm_blocked = s._aborted = lambda: False
        s.tactile = lambda: dict(contact_both=True, load_up_n=.85)
        s.q = lambda: np.zeros(6)
        cur = [np.eye(4)]
        cur[0][2, 3] = 0.140
        s.tcp_w = lambda: cur[0].copy()

        def track(T, q):
            cur[0] = T.copy()
            return q

        s.track = track
        s._step_ctrl = Mock()
        goal = np.eye(4)
        goal[2, 3] = 0.040
        receipt = s.ease_in(goal)
        self.assertTrue(receipt["ok"])
        self.assertNotEqual(receipt.get("event"), "early_contact")
        self.assertLessEqual(cur[0][2, 3], goal[2, 3])
        self.assertGreaterEqual(cur[0][2, 3], goal[2, 3] - 0.012)
