"""No CAN or cameras. Exercise the approval boundary and paired motion supervisor."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import voice_ui as ui
from dual_execution import SIDES, PhaseRunner, compile_program, same_start, require_same_scene
from dual_motion import validate_start_join, MAX_ACCEL, MAX_SPEED, START_ERROR
from dual_live import Candidate


def measured():
    q = [0., -.1, -.1, 0., 0., -.01]
    return {s: dict(q=q.copy(), q_cmd=q.copy(), gap_m=.060, dq=[0.]*6, mode="position",
                    external_force_n=[0.]*3, closing_torque_nm=0., vel_rad_s=0.,
                    empty_closed=False, in_contact=False) for s in SIDES}


def build():
    snapshot = measured()
    workers = {}
    for s in SIDES:
        q = np.tile(snapshot[s]["q"], (3,1))
        q[1:,0] = [.0001,.0002]
        workers[s] = NS(curve=[np.c_[q,[.06]*3]],events=[dict(kind="move",start=0,end=2)])
    pair = NS(workers=workers, held=dict.fromkeys(SIDES))
    phase = dict(before=dict.fromkeys(SIDES), after=dict.fromkeys(SIDES), coordination="independent")
    return pair, phase, snapshot


def near_stop(distance=.007286408916115761):
    pair, phase, snapshot = build()
    snapshot["left"]["q"][1:3] = [distance, .00021304024267]
    snapshot["left"]["q_cmd"] = snapshot["left"]["q"].copy()
    pair.workers["left"].curve[0][:, 1:3] = 0.
    # Waiting right wrist at folded zero. Other joints retain their previous
    # command despite a small discrepancy between feedback and setpoint.
    snapshot["right"]["q"][5] = 0.
    snapshot["right"]["q_cmd"][5] = 0.
    snapshot["right"]["q_cmd"][0] = .004
    first = np.r_[snapshot["right"]["q"], .06]
    pair.workers["right"] = NS(curve=[first[None, :]], events=[])
    phase["actions"] = {"left": {}}
    return pair, phase, snapshot


class PairedTests(unittest.TestCase):
    def test_start_join_restores_joint_limits_without_moving_waiting_arm(self):
        for distance in (.00501, .007286408916115761, .010):
            with self.subTest(distance=distance):
                pair, phase, snap = near_stop(distance)
                p = compile_program(pair, phase, snap)
                join, dt = p.join_paths, p.join_dt_s
                validate_start_join(join, dt)
                self.assertTrue(p.checks["start_join"]["enabled"])
                self.assertGreater(p.checks["start_join"]["checked_intervals"], 0)
                self.assertEqual(join["left"].shape, join["right"].shape)
                self.assertTrue(np.all(join["right"][:, 0] == .004))
                self.assertTrue(np.all(p.paths["right"][:, 0] == .004))
                self.assertAlmostEqual(join["right"][-1, 5], 0.)
                self.assertTrue(np.all(np.diff(join["left"][:, 1:3], axis=0) <= 0.))
                for s in SIDES:
                    np.testing.assert_array_equal(join[s][0], snap[s]["q_cmd"])
                    np.testing.assert_array_equal(join[s][-1], p.paths[s][0, :6])
                    self.assertFalse(join[s].flags.writeable)
                    speed = np.diff(join[s], axis=0) / dt
                    self.assertLessEqual(np.max(np.abs(speed)), MAX_SPEED)
                    self.assertLessEqual(np.abs(np.diff(speed, axis=0, prepend=0., append=0.) / dt).max(),
                                         MAX_ACCEL)

    def test_entry_threshold_and_only_calibrated_wrist_rounding(self):
        for distance in (0., .0002, .005):
            p = compile_program(*near_stop(distance))
            self.assertIsNone(p.join_paths)
            self.assertFalse(p.checks["start_join"]["enabled"])
            self.assertAlmostEqual(p.paths["right"][0, 5], 0.)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            compile_program(*near_stop(START_ERROR + .0001))
        pair, phase, snap = near_stop()
        pair.workers["left"].curve[0][1:, 2] = .0001
        with self.assertRaisesRegex(ValueError, "越界"):
            compile_program(pair, phase, snap)
        pair, phase, snap = build()
        pair.workers["right"].curve[0][:, 5] = [0., .001, -.002]
        snap["right"]["q"][5] = snap["right"]["q_cmd"][5] = 0.
        p = compile_program(pair, phase, snap)
        np.testing.assert_allclose(p.paths["right"][:, 5], [0., .001, -.002])
        pair.workers["right"].curve[0][1, 5] = 3.15
        with self.assertRaisesRegex(ValueError, "越界"):
            compile_program(pair, phase, snap)

    def test_reject_join_collision_reversal_and_stale_reference(self):
        pair, phase, snap = near_stop()
        with patch("dual_motion._path_collision", return_value=dict(reason="inter_arm_contact")):
            with self.assertRaisesRegex(ValueError, "接入碰撞"):
                compile_program(pair, phase, snap)
        p = compile_program(pair, phase, snap)
        for i, q2 in ((1, .008), (-1, .0001)):
            bad = {s: q.copy() for s, q in p.join_paths.items()}
            bad["left"][i, 1] = q2
            with self.assertRaises(ValueError):
                validate_start_join(bad, p.join_dt_s)
        with self.assertRaises(ValueError):
            validate_start_join({s: q[::2] for s, q in p.join_paths.items()}, p.join_dt_s)
        moved = near_stop()[2]
        moved["right"]["q_cmd"][0] += .001
        with self.assertRaisesRegex(ValueError, "起点"):
            same_start(snap, moved, set())

    def test_join_runs_before_first_action_and_failure_stops_both(self):
        pair, phase, snap = near_stop()
        program = compile_program(pair, phase, snap)
        hw = Mock()
        hw.snapshot.return_value = snap
        hw.done.return_value = True
        order = []

        def send(kind, paths, dt):
            order.append(kind)
            for side in SIDES:
                snap[side]["q_cmd"] = paths[side][-1].tolist()
                snap[side]["q"] = paths[side][-1].tolist()
            return time.perf_counter() - (len(paths["left"])-1) * dt

        hw.join_start.side_effect = lambda *args: send("join", *args)
        hw.start.side_effect = lambda *args: send("task", *args)
        journal = []
        PhaseRunner(hw, program, lambda: None, lambda x: None, journal).run()
        self.assertEqual(order, ["join", "task"])
        self.assertTrue(journal[0]["start_join"])
        hw.stop.assert_not_called()
        hw.reset_mock()
        hw.snapshot.return_value = near_stop()[2]
        hw.join_start.side_effect = RuntimeError("join refused")
        with self.assertRaisesRegex(RuntimeError, "join refused"):
            PhaseRunner(hw, program, lambda: None, lambda x: None, []).run()
        hw.stop.assert_called_once()
        hw.grip.assert_not_called()
        hw.start.assert_not_called()

    def test_shared_block_and_stop_on_missing_feedback(self):
        program = compile_program(*build())
        hw = Mock()
        r = PhaseRunner(hw, program, lambda: None, lambda x: None, [])
        bad = measured()
        bad["right"]["stopped"] = True
        hw.snapshot.return_value = bad
        with self.assertRaises(ValueError):
            r.run()
        hw.stop.assert_called_once()
        hw.start.assert_not_called()
        hw.reset_mock()
        hw.snapshot.return_value = measured()
        hw.start.side_effect = lambda *_: time.perf_counter()-.021
        hw.done.return_value = True
        r.run()
        self.assertEqual(set(hw.start.call_args.args[0]), set(SIDES))
        self.assertEqual(hw.start.call_count, 1)
        hw.stop.assert_not_called()

    def test_never_move_one_arm_if_the_other_grasps_air(self):
        program = compile_program(*build())
        program.events["right"] = [dict(start=0, end=1, kind="squeeze", width=.03)]
        hw = Mock()
        feedback = measured()
        feedback["right"]["empty_closed"] = True
        hw.snapshot.return_value = feedback
        with self.assertRaisesRegex(ValueError, "夹空"):
            PhaseRunner(hw, program, lambda: None, lambda x: None, []).run()
        hw.start.assert_not_called()
        hw.stop.assert_called_once()

    def test_explicit_hold_state_and_event_coverage(self):
        pair, phase, snap = build()
        phase["coordination"] = "coupled"
        with self.assertRaisesRegex(ValueError, "共同持物"):
            compile_program(pair,phase,snap)
        phase["coordination"] = "independent"
        pair.workers["left"].events.clear()
        with self.assertRaisesRegex(ValueError, "未登记"):
            compile_program(pair,phase,snap)
        changed = measured()
        changed["left"]["gap_m"] += .02
        with self.assertRaisesRegex(ValueError, "起点"):
            same_start(snap,changed,set())

    def test_scene_change_in_one_small_area(self):
        rgb = np.zeros((256,256,3),np.uint8)
        depth = np.full((256,256),.6,np.float32)
        after = depth.copy()
        after[140:160,110:130] = .42
        cam = Mock()
        cam.new_observation.return_value = rgb, after, np.eye(3), dict(seq=2)
        with self.assertRaisesRegex(ValueError, "现场变化"):
            require_same_scene((rgb,depth,np.eye(3),1),cam)

    def test_console_does_not_open_motors_and_approval_is_single_use(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        key = folder / "test"
        key.write_text("offline", encoding="utf8")
        self.enterContext(patch.object(ui.C,"GOOGLE_KEY_FILE",str(key)))
        self.enterContext(patch.object(ui.C,"OUT_ROOT",str(folder)))
        e = ui.DualPreviewEngine(dual_live=True, brain_model="gemini-v22g")
        http = ui.create_app(e).test_client()
        e.booting = False
        e.camera = Mock()
        e.camera.healthy.return_value = True
        e.state.update(status="idle", run_id=folder.name)
        self.assertIn(b"const DUAL_LIVE = true;", http.get("/").data)
        live = http.get("/api/status").get_json()["live"]
        args = dict(dual_preview=True,dual_live=True,session=live["session"],confirm=True)
        def call(op, **changes):
            return http.post("/api/dual/"+op, json={**args,**changes}).status_code
        self.assertEqual(call("connect",channels={"left":"can0","right":"can1"}),409)
        self.assertEqual(call("connect",channels=live["channels"],confirm=1),409)
        self.assertEqual(call("connect",channels=live["channels"],dual_live=False),409)
        self.assertIsNone(e.live.hw)
        e.live.connected = True
        candidate = Candidate(folder,(),measured(),"test",program=Mock())
        e.live.publish(candidate)
        e.live._execute = Mock()
        self.assertEqual(call("execute",ticket="other"),409)
        self.assertEqual(call("execute",ticket=candidate.token,session="old"),409)
        self.assertEqual(call("execute",ticket=candidate.token),200)
        e.task_thread.join(1)
        self.assertEqual(e.live._execute.call_count,1)
        e.live.executing = False
        e.state.update(status="idle")
        self.assertEqual(call("execute",ticket=candidate.token),409)
        self.assertEqual(http.post("/api/action/open",json=args).status_code,409)
        self.assertEqual(http.post("/api/run",json=dict(args,dry_run=False,text="test")).status_code,409)
        self.assertEqual(http.post("/api/dual/execute",json=args,headers={"Origin":"https://other.test"}).status_code,403)

    def test_pre_enable_connect_failure_stays_retryable_and_fault_can_be_reset(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        key = folder / "test"
        key.write_text("offline", encoding="utf8")
        self.enterContext(patch.object(ui.C, "GOOGLE_KEY_FILE", str(key)))
        self.enterContext(patch.object(ui.C, "OUT_ROOT", str(folder)))
        e = ui.DualPreviewEngine(dual_live=True, brain_model="gemini-v22g")
        http = ui.create_app(e).test_client()
        e.booting = False
        e.camera = Mock()
        e.camera.healthy.return_value = True
        e.state.update(status="idle", run_id=folder.name)
        live = http.get("/api/status").get_json()["live"]
        args = dict(dual_preview=True, dual_live=True, session=live["session"], confirm=True, channels=live["channels"])

        class FakeHW:
            def __init__(self, _cfg):
                self.guard = NS(activation_started=False)
                self.startup = {}

            def connect(self):
                raise RuntimeError("CAN can1@1000000 motor 1 did not answer mechPos (0x7019)")

            def close(self):
                pass

        fake_probe = dict(
            left=dict(online=False, count=0, channel="can1@1000000", summary="❌ 无响应 (0x7019)"),
            right=dict(online=True, count=7, channel="can0@1000000", j6_rad=-3.117, j6_deg=-178.6, gap_mm=0.4, summary="✅ 在线 (7/7)"),
        )
        with patch("dual_hardware.DualHardware", FakeHW), patch.object(e.live, "probe_buses", return_value=fake_probe):
            self.assertEqual(http.post("/api/dual/connect", json=args).status_code, 200)
            e.task_thread.join(2)
        st = http.get("/api/status").get_json()
        self.assertEqual(st["status"], "idle")
        self.assertEqual(st["live"]["fault"], "")
        self.assertIn("0x7019", st["live"]["connect_error"])
        self.assertIsNone(e.live.hw)
        # Latching a real post-enable fault locks until explicit reset_fault
        e.live.latch("操作员停止")
        st2 = http.get("/api/status").get_json()
        self.assertTrue(bool(st2["live"]["fault"]))
        self.assertEqual(http.post("/api/dual/connect", json=args).status_code, 409)
        self.assertEqual(http.post("/api/dual/reset_fault", json=dict(
            dual_preview=True, dual_live=True, session=live["session"], confirm=True)).status_code, 200)
        st3 = http.get("/api/status").get_json()
        self.assertEqual(st3["live"]["fault"], "")
        self.assertEqual(st3["status"], "idle")

    def test_real_robstride_velocity_noise_and_multiphase_pd_hold_offset(self):
        from dual_execution import validate_snapshot
        from dual_motion import measured_start
        from dual_live import LiveSession
        # Exact stationary telemetry recorded on B601-RS in connections/20261220_191656_036010800.json
        snap = {
            "left": dict(
                mode="position", gap_m=0.081, closing_torque_nm=0.0407, in_contact=False, empty_closed=False,
                vel_rad_s=-0.02316, q=[-0.03183, -0.00729, -0.00460, 0.00690, 0.00268, 0.09166],
                q_cmd=[-0.03222, -0.00345, 0.0, 0.01227, 0.00422, 0.09127],
                dq=[0.02441, 0.01984, 0.09613, -0.00806, -0.01813, 0.01511],
                external_force_n=[-0.027, -0.046, -0.150], position_done=True, stopped=False, stop_reason="",
            ),
            "right": dict(
                mode="position", gap_m=0.00040, closing_torque_nm=-0.0326, in_contact=False, empty_closed=False,
                vel_rad_s=-0.00604, q=[0.03490, 0.003835, -0.00537, 0.003835, -0.05407, -0.02560],
                q_cmd=[0.03336, 0.008053, 0.0, 0.00767, -0.05292, -0.02598],
                dq=[0.00458, -0.10834, 0.03815, -0.00705, -0.05338, -0.07654],
                external_force_n=[0.0, 0.0, 0.0], position_done=True, stopped=False, stop_reason="",
            ),
        }
        validate_snapshot(snap, set(), check_still=True)

        # Phase 2 start with 0.042 rad steady-state PD gravity offset (|q - q_cmd| > START_ERROR, <= JOIN_MAX)
        snap["left"]["q_cmd"][1] = -0.500
        snap["left"]["q"][1] = -0.542
        workers = {}
        for s in SIDES:
            q0 = measured_start(s, snap[s]["q"])
            q = np.tile(q0, (3, 1))
            q[1:, 0] += [0.0001, 0.0002]
            workers[s] = NS(curve=[np.c_[q, np.full(3, snap[s]["gap_m"])]], events=[dict(kind="move", start=0, end=2)])
        pair = NS(workers=workers, held=dict.fromkeys(SIDES))
        phase = dict(before=dict.fromkeys(SIDES), after=dict.fromkeys(SIDES), coordination="independent")
        program = compile_program(pair, phase, snap)
        self.assertIsNotNone(program.join_paths)

        hw = Mock()
        hw.snapshot.return_value = snap
        hw.done.return_value = True

        def send(_kind, paths, dt):
            for side in SIDES:
                snap[side]["q_cmd"] = paths[side][-1].tolist()
                snap[side]["q"] = paths[side][-1].tolist()
            return time.perf_counter() - (len(paths["left"]) - 1) * dt

        hw.join_start.side_effect = lambda *a: send("join", *a)
        hw.start.side_effect = lambda *a: send("task", *a)
        PhaseRunner(hw, program, lambda: None, lambda _x: None, []).run()

        # Transient single-packet velocity spike is absorbed by still_snapshot()
        spike = measured()
        spike["left"]["dq"][2] = 0.31
        sess = LiveSession(NS(lock=ui.threading.Lock(), shutting_down=False, camera=NS(healthy=lambda: True)))
        sess.connected = True
        sess.last_seen = time.monotonic()
        sess.hw = Mock()
        sess.hw.snapshot.side_effect = [spike, measured()]
        self.assertEqual(sess.still_snapshot()["left"]["dq"][2], 0.0)
        self.assertEqual(sess.hw.snapshot.call_count, 2)
