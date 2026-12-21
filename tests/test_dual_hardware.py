"""Exercise the real paired loops with in-memory buses only."""
import copy
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import config
import drivers
from dual_hardware import DualHardware, _MAX_AGE


class Motor:
    def __init__(self, bus, idx):
        self.bus, self.idx = bus, idx
        self.state = SimpleNamespace(pos=bus.pos[idx-1], vel=0., torq=0., fault_code=0)
        self.seq, self.age, self.stale, self.fail = 0, .001, False, False
        self.sends = []
        self.reports = []

    def robstride_get_param_f32(self, param, timeout):
        self.bus.log.append(("read", self.bus.ch, self.idx))
        return self.state.pos

    def get_state_snapshot(self):
        if not self.stale:
            self.seq += 1
        return SimpleNamespace(state=copy.copy(self.state), feedback_age_s=self.age, feedback_sequence=self.seq)

    def ensure_mode(self, mode, timeout):
        self.bus.log.append(("mode", self.bus.ch, self.idx))

    def robstride_set_active_report(self, active):
        self.reports.append(active)
        self.bus.log.append(("report", self.bus.ch, self.idx))

    def enable(self):
        self.bus.log.append(("enable", self.bus.ch, self.idx))

    def send_mit(self, *args):
        if self.fail:
            raise OSError("test send failure")
        self.sends.append(args)

    def close(self):
        pass


class Bus:
    def __init__(self, ch, log, pos):
        self.ch, self.pos, self.log = ch, pos, log
        self.motors = []
        self.closed = False

    def add_robstride_motor(self, idx, host, model):
        self.motors.append(Motor(self, idx))
        return self.motors[-1]

    def poll_feedback_once(self):
        pass

    def close_bus(self):
        self.closed = True

    def close(self):
        pass


class TestDualHardware(unittest.TestCase):
    def setUp(self):
        self.log, self.buses = [], {}
        self.left, self.right = "can1@1000000", "can0@1000000"
        self.poses = {self.left: [.1, .4, .5, -.1, 0., .2, 1.2],
                      self.right: [.2, .4, .3, .1, .1, -2.9, 2.1]}

        def controller(ch):
            self.buses[ch] = Bus(ch, self.log, self.poses[ch])
            return self.buses[ch]

        bridge = SimpleNamespace(Controller=controller, Mode=SimpleNamespace(MIT=1), Motor=type("NativeMotor", (), {}))
        model = SimpleNamespace(jacobian=lambda q: (None, np.eye(6)))
        for p in (patch.dict(sys.modules, motorbridge=bridge),
                  patch.object(drivers, "_boost_realtime_thread", return_value=None),
                  patch.object(drivers, "_UrdfGravity", return_value=lambda q: np.array(q)),
                  patch.object(drivers, "RobotModel", return_value=model),
                  patch.object(drivers._B601Hub, "_instances", {})):
            p.start()
            self.addCleanup(p.stop)
        self.cfg = SimpleNamespace(**vars(config))
        self.cfg._CELL_PROFILES = copy.deepcopy(config._CELL_PROFILES)
        self.cfg.DUAL_CAN_CONFIRMED = True
        self.hw = DualHardware(self.cfg)
        self.addCleanup(self.hw.close)

    def paths(self):
        return {s: np.tile(row["q"], (3, 1)) for s, row in self.hw.snapshot().items()}

    def wait_for(self, condition, timeout=.6):
        end = time.perf_counter() + timeout
        while not condition():
            if time.perf_counter() >= end:
                self.fail("controller did not reach expected state")
            time.sleep(.003)

    def test_no_connection_or_writes_without_explicit_current_mapping(self):
        self.assertEqual(self.buses, {})
        self.cfg.DUAL_CAN_CONFIRMED = False
        with self.assertRaises(RuntimeError):
            self.hw.connect()
        self.cfg.DUAL_CAN_CONFIRMED = True
        self.cfg._CELL_PROFILES["right"]["can_channel"] = self.left
        with self.assertRaises(RuntimeError):
            self.hw.connect()
        self.assertEqual(self.buses, {})

    def test_bad_right_wrist_before_any_mode_or_enable(self):
        self.poses[self.right][5] = .2
        with self.assertRaises(RuntimeError):
            self.hw.connect()
        self.assertEqual([entry[0] for entry in self.log], ["read"]*14)
        self.assertTrue(all(b.closed for b in self.buses.values()))

    def test_reversed_wrist_signature_refused_before_mode_write(self):
        self.poses[self.left][5], self.poses[self.right][5] = -np.pi, 0.
        with self.assertRaisesRegex(RuntimeError, "腕部零位"):
            self.hw.connect()
        self.assertEqual([entry[0] for entry in self.log], ["read"]*14)

    def test_probe_precedes_enable_side_calibration_and_hold(self):
        self.hw.connect()
        self.assertEqual([entry[0] for entry in self.log[:14]], ["read"]*14)
        for ch, bus in self.buses.items():
            self.assertEqual([m.sends[0][0] for m in bus.motors], self.poses[ch])
        self.assertAlmostEqual(self.buses[self.right].motors[5].sends[0][4], np.pi-2.9)
        state = self.hw.snapshot()
        self.assertAlmostEqual(state["right"]["q"][5], 2.9-np.pi)
        for s, h in self.hw.hubs.items():
            self.assertEqual(h.cfg.GRIPPER_GAP_RAD_TABLE, config._CELL_PROFILES[s]["gripper"]["gap_m_motor_rad"])
            self.assertEqual(h.gmap.max_gap, .081 if s == "left" else .082)
            self.assertEqual(state[s]["q"], state[s]["q_cmd"])
            self.assertEqual(len(state[s]["dq"]), 6)
            self.assertEqual(len(state[s]["external_force_n"]), 3)
            self.assertFalse(state[s]["stopped"])
        with self.assertRaises(RuntimeError):
            drivers._B601Hub.acquire(self.cfg)
        self.hw.close()
        self.hw.close()
        for ch, bus in self.buses.items():
            self.assertTrue(bus.closed)
            self.assertEqual([m.sends[-1][0] for m in bus.motors], self.poses[ch])

    def test_same_source_selection_and_hold_as_single_arm(self):
        # The earlier dual driver would reject both the first reading and velocity here.
        # Deliberately exercise all three sources: mechPos, matching report, last hold sample.
        original_read = Motor.robstride_get_param_f32

        def read(m, param, timeout):
            original_read(m, param, timeout)
            if m.bus.ch == self.left and m.idx == 1:
                m.state.pos, m.state.vel = .135, .12
            if m.bus.ch == self.left and m.idx == 2:
                m.state.pos = .409
            return m.bus.pos[m.idx-1]

        with patch.object(Motor, "robstride_get_param_f32", read):
            single = drivers._B601Hub.acquire(self.cfg)
            try:
                selected = single.origin_q_mot.copy()
                hold = [m.sends[0][0] for m in single.motors]
                handshake = [m.reports[:] for m in single.motors]
            finally:
                single.release()
            self.hw.connect()
        left = self.hw.hubs["left"]
        self.assertEqual(selected[:2].tolist(), [.1, .409])
        np.testing.assert_array_equal(left.origin_q_mot, selected)
        self.assertEqual([m.sends[0][0] for m in left.motors], hold)
        self.assertEqual(hold[0], .135)
        self.assertEqual([m.reports for m in left.motors], handshake)
        self.assertTrue(all(flags == [True, False] for flags in handshake))
        self.assertEqual(self.hw.startup["left"]["readings"][0]["source"], "mechPos")
        self.assertEqual(self.hw.startup["left"]["readings"][1]["source"], "report")
        self.assertEqual(self.hw.snapshot()["left"]["dq"][0], -.12)

    def test_persistent_missing_mit_replies_restore_unsolicited_reports(self):
        original = Motor.robstride_set_active_report
        def active(m, enabled):
            original(m, enabled)
            m.stale = not enabled
        with patch.object(Motor, "robstride_set_active_report", active):
            self.hw.connect()
        for h in self.hw.hubs.values():
            self.assertTrue(h.active_report_during_mit)
            self.assertTrue(all(m.reports == [True, False, True] for m in h.motors))

    def test_historical_joint_two_just_outside_zero_held_then_joined(self):
        from dual_motion import plan_start_join, measured_start
        # runs/run01/1216_231603/origin.json, q_kin = -motor_angle on left.
        self.poses[self.left][1] = -.007286408916115761
        self.hw.connect()
        self.assertEqual(self.buses[self.left].motors[1].sends[0][0], self.poses[self.left][1])
        self.assertTrue(self.hw.done())
        state = self.hw.snapshot()
        paths = {s: np.r_[measured_start(s, row["q"]), row["gap_m"]][None, :] for s,row in state.items()}
        join, report = plan_start_join(state, paths, .01)
        self.assertTrue(report["enabled"])
        self.assertEqual(join["left"][-1,1], 0.)
        self.hw.join_start(join, .01)
        self.wait_for(self.hw.done)
        self.assertAlmostEqual(self.hw.snapshot()["left"]["q_cmd"][1], 0.)

    def test_feedback_fault_before_activation_is_not_a_source_fallback(self):
        original = Motor.ensure_mode
        def fail_right_j7(m, mode, timeout):
            original(m, mode, timeout)
            if m.bus.ch == self.right and m.idx == 7:
                m.state.fault_code = 4
        with patch.object(Motor, "ensure_mode", fail_right_j7), self.assertRaisesRegex(RuntimeError, "right J7"):
            self.hw.connect()
        self.assertNotIn("enable", [e[0] for e in self.log])
        self.assertFalse(self.hw.guard.activation_started)

    def test_common_clock_and_no_mutation(self):
        self.hw.connect()
        paths = self.paths()
        paths["left"][:, 0] += [0, .001, .002]
        t0 = self.hw.start(paths, .02)
        paths["left"][:] = 99.
        self.assertEqual([h._traj[2] for h in self.hw.hubs.values()], [t0, t0])
        self.assertFalse(self.hw.done())
        self.wait_for(self.hw.done)
        self.assertAlmostEqual(self.hw.snapshot()["left"]["q_cmd"][0], -.098)

    def test_no_motor_limit_clipping(self):
        self.hw.connect()
        paths = self.paths()
        paths["right"][-1, 5] = 3.20  # Exceeds symmetric [-3.14, 3.14] J6 bound.
        with self.assertRaisesRegex(RuntimeError, "范围"):
            self.hw.start(paths, 1.)
        self.assertTrue(all(h._traj is None for h in self.hw.hubs.values()))
        with self.assertRaises(RuntimeError):
            self.hw.grip("left", "squeeze", None)

    def test_reject_stale_start_and_latch_both(self):
        self.hw.connect()
        paths = self.paths()
        paths["right"][:, 0] += .04
        with self.assertRaisesRegex(RuntimeError, "起点"):
            self.hw.start(paths, .2)
        self.assertTrue(all(r["stopped"] for r in self.hw.snapshot().values()))

    def test_stop_retains_contact_cancels_unfinished_jaw_and_latches(self):
        self.hw.connect()
        self.buses[self.left].motors[6].state.torq = -1.5
        self.hw.grip("left", "squeeze", None)
        self.wait_for(lambda: self.hw.snapshot()["left"]["in_contact"])
        self.hw.grip("right", "position", .075)
        self.assertFalse(self.hw.snapshot()["right"]["position_done"])
        self.hw.stop("cancelled")
        self.hw.stop("again")
        snap = self.hw.snapshot()
        self.assertEqual(snap["left"]["mode"], "torque_ramp_hold")
        self.assertEqual(snap["right"]["stop_reason"], "cancelled")
        self.assertTrue(snap["right"]["position_done"])
        right = self.hw.hubs["right"]
        self.assertIsNone(right._grip_pos_traj)
        self.assertEqual(right.g_rad_cmd, right.g_rad_meas)
        with self.assertRaises(RuntimeError):
            self.hw.start(self.paths(), .01)

    def test_stop_unconfirmed_squeeze(self):
        self.hw.connect()
        self.hw.grip("right", "squeeze", .02)
        self.hw.stop("abort")
        self.assertEqual(self.hw.snapshot()["right"]["mode"], "position")

    def test_peer_stops_on_send_failure_without_supervisor(self):
        self.hw.connect()
        self.hw.start(self.paths(), .5)
        self.buses[self.left].motors[1].fail = True
        self.wait_for(lambda: all(h._frozen for h in self.hw.hubs.values()))
        self.assertTrue(all(h._traj is None for h in self.hw.hubs.values()))
        self.assertIn("发送失败", self.hw.guard.reason)
        with self.assertWarnsRegex(RuntimeWarning, "未确认发送保持"):
            self.hw.close()

    def test_gripper_sequence_stall_despite_fresh_reported_age(self):
        self.hw.connect()
        self.buses[self.right].motors[-1].stale = True
        self.wait_for(self.hw.guard.stopped.is_set)
        with self.assertRaisesRegex(RuntimeError, "序号停滞"):
            self.hw.snapshot()

    def test_stale_and_nonfinite_and_faulted_feedback(self):
        self.hw.connect()
        motor = self.buses[self.left].motors[4]
        motor.age = _MAX_AGE + .005
        with self.assertRaisesRegex(RuntimeError, "过期"):
            self.hw.snapshot()
        motor.age = 0.
        motor.state.vel = np.nan
        with self.assertRaisesRegex(RuntimeError, "无效"):
            self.hw.snapshot()
        motor.state.vel, motor.state.fault_code = 0., 8
        with self.assertRaisesRegex(RuntimeError, "故障"):
            self.hw.snapshot()

    def test_transient_0x7019_timeout_after_warm_reports_retries_and_succeeds(self):
        calls = {"n": 0}
        original = Motor.robstride_get_param_f32

        def flaky_read(m, param, timeout):
            if m.bus.ch == self.right and m.idx == 1 and m.reports:
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("parameter 0x7019 not received within 250ms")
            return original(m, param, timeout)

        with patch.object(Motor, "robstride_get_param_f32", flaky_read):
            self.hw.connect()
        self.assertEqual(calls["n"], 2)
        self.assertTrue(self.hw._connected)

    def test_dead_thread_stops_peer(self):
        self.hw.connect()
        self.hw.start(self.paths(), .5)
        self.hw.hubs["left"]._stop = True
        self.wait_for(lambda: self.hw.hubs["right"]._frozen)
        self.assertIsNone(self.hw.hubs["right"]._traj)
        with self.assertRaisesRegex(RuntimeError, "线程"):
            self.hw.snapshot()
