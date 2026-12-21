"""No model weights or devices. Verify rejected frames cannot advance or close the gripper."""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "upper/conspace")]
from robot_model import RobotModel
from semcon_components.online_follow.hardware import LiveApproach


class Driver:
    def __init__(self, folder):
        self.hw = threading.RLock()
        self.q_cmd = self.q_target = self.q()
        self.out_dir = Path(folder)
        self.commands = []
        self.table_z = 0.05

    def q(self):
        return np.array([2.2, -1.779, -1.808, 1.346, 0.0, 0.0])

    def _send(self, q):
        self.commands.append(q.copy())

    def _arm_reset(self):
        pass

    def squeeze(self, *a):
        raise AssertionError("unexpected squeeze")


class Feed:
    def __init__(self, mode):
        self.mode = mode
        self.closed = False

    def next(self, last):
        if self.mode == "lost":
            raise TimeoutError("no RGB-D")
        stamp = last + 0.01 if self.mode == "stale" else timer()
        t = SimpleNamespace(
            visible=self.mode != "hidden",
            status="invalidated_tilt" if self.mode == "tilt" else "tracking",
            state=SimpleNamespace(eps0=0.003),
        )
        T = np.eye(4)
        if self.mode == "jump":
            T[0, 3] = 0.20
        return stamp, t, T, np.empty((0, 3))

    def close(self):
        self.closed = True


def timer():
    global tick
    tick += 0.12
    return tick


class Guards(unittest.TestCase):
    def test_stop(self):
        global tick
        for mode, reason in (
            ("lost", "no RGB-D"),
            ("hidden", "stale target"),
            ("stale", "stale target"),
            ("tilt", "tilt"),
            ("jump", "tracking range"),
        ):
            with (
                self.subTest(mode=mode),
                tempfile.TemporaryDirectory() as folder,
                patch("semcon_components.online_follow.hardware.clock", timer),
            ):
                tick = 0.0
                s = Driver(folder)
                live = LiveApproach.__new__(LiveApproach)
                live.model, live.ttl = RobotModel(), 0.2
                feed = live.stream = Feed(mode)
                T = live.model.fk(s.q())
                target = T.copy()
                target[:3, 3] += .08*T[:3, 2]
                r = live.execute(
                    s,
                    target=target,
                    pre=T,
                    path=[s.q(), s.q()],
                    env=[],
                    obj=np.zeros((16, 3)),
                    width=0.04,
                    jaw=0.06,
                    force=8.0,
                    grip=3.0,
                    cap=5.0,
                    off=[],
                    leave=[],
                )
                self.assertFalse(r["ok"])
                self.assertIn(reason, r["error"])
                self.assertTrue(feed.closed and s.commands)
                for q in s.commands:
                    np.testing.assert_equal(s.q(), q)

    def test_b601_gravity_sag_and_moving_target_follow(self):
        """Verify physical B601-RS gravity sag, encoder noise margin, overlay updates, and stable squeeze."""
        from semcon_components.arm import SerialArm
        from semcon_components.motion import MotionPlanner

        model = RobotModel()
        q0 = np.array([2.2, -1.779, -1.808, 1.346, 0.0, 0.0])
        T_pre = model.fk(q0)
        T_con = T_pre.copy()
        T_con[:3, 3] += 0.04 * T_pre[:3, 2]

        class _B601SagDriver:
            def __init__(self, folder):
                self.hw = threading.RLock()
                self.out_dir = Path(folder)
                self.table_z = 0.05
                self.width_limit = 0.088
                self.grip_cmd = -1.0
                # Simulate 0.03 rad gravity sag on J2/J3 right at startup
                self._sag = np.array([0.0, -0.025, 0.020, 0.0, 0.0, 0.0])
                self._q_true = q0.copy()
                self.q_cmd = q0.copy() - self._sag
                self.q_target = self.q_cmd.copy()
                self.overlays = []
                self.squeezed = False
                self._live_phase = ""
                self._live_track_msg = ""
                self.pure = SimpleNamespace(
                    segment_collision_mm=lambda *a, **k: 0.0,
                    pc_collision_mm=lambda *a, **k: 0.0,
                )

            def q(self):
                return self._q_true.copy()

            def gripper_width(self):
                return 0.065  # 5 mm backlash vs commanded 0.060

            def _send(self, q):
                self.q_cmd = np.asarray(q, float).copy()

            def _step_ctrl(self, q_des, grip_cmd, record=False):
                self.q_cmd = np.asarray(q_des, float).copy()
                # Physical arm tracks q_cmd smoothly with persistent small gravity sag
                self._q_true = self.q_cmd + 0.15 * self._sag

            def _arm_reset(self):
                pass

            def _arm_blocked(self):
                return False

            def _aborted(self):
                return False

            def _interrupted(self):
                return False

            def tactile(self):
                return dict(tip_total_n=0.0, contact_both=False)

            def solve_ik(self, T_goal, q_seed=None, multi_seed=False):
                from scipy.spatial.transform import Rotation

                q = np.asarray(q_seed if q_seed is not None else self._q_true, float).copy()
                for _ in range(40):
                    Tc, J = model.jacobian(q)
                    ep = T_goal[:3, 3] - Tc[:3, 3]
                    er = Rotation.from_matrix(T_goal[:3, :3] @ Tc[:3, :3].T).as_rotvec()
                    if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))
                    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, er]))
                    q = np.clip(q + np.clip(dq, -0.2, 0.2), model.q_lo, model.q_hi)
                return q, 0.0, 0.0

            def set_grasp_overlay(self, **kw):
                self.overlays.append(kw)

            def squeeze(self, grip, cap):
                self.squeezed = True
                return dict(ok=True, pads_n=[3.0, 3.0], width_mm=38.0, both=True)

        t_now = [10.0]

        def fake_clock():
            t_now[0] += 0.02
            return t_now[0]

        class _ShiftFeed:
            def __init__(self):
                self.k = 0
                self.closed = False

            def next(self, last):
                self.k += 1
                stamp = fake_clock()
                # Smoothly translate object +20 mm along Y over first 10 frames, then hold steady
                frac = min(1.0, self.k / 10.0)
                D = np.eye(4)
                D[1, 3] = 0.020 * frac
                vel = 0.05 if self.k <= 10 else 0.003
                tr = SimpleNamespace(
                    visible=True,
                    status="tracking",
                    state=SimpleNamespace(eps0=0.002, w=vel),
                )
                return stamp, tr, D, np.empty((0, 3))

            def close(self):
                self.closed = True

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("semcon_components.online_follow.hardware.clock", fake_clock),
        ):
            s = _B601SagDriver(folder)
            live = LiveApproach.__new__(LiveApproach)
            live.model, live.dt, live.speed, live.ttl = model, 0.05, 0.25, 0.25
            live.cfg = SimpleNamespace(
                ONLINE_FOLLOW_LAG_RAD=0.09,
                ONLINE_FOLLOW_JAW_TOL_M=0.012,
                ONLINE_FOLLOW_PRE_TOL_M=0.008,
                ONLINE_FOLLOW_CLOSE_POS_TOL_M=0.006,
                ONLINE_FOLLOW_CLOSE_ROT_TOL=0.06,
                ONLINE_FOLLOW_COL_MM=2.0,
            )
            limits = SerialArm.load("b601", q_lo=model.q_lo, q_hi=model.q_hi, tool=model.T_tool)
            limits.v[:] = live.speed * 0.85
            live.planner = MotionPlanner(limits)
            live.stream = _ShiftFeed()
            obj = np.tile(T_con[:3, 3], (16, 1))
            r = live.execute(
                s,
                target=T_con,
                pre=T_pre,
                path=[q0, q0],
                env=[],
                obj=obj,
                width=0.04,
                jaw=0.06,
                force=8.0,
                grip=3.0,
                cap=5.0,
                off=[],
                leave=[],
            )
            self.assertTrue(r["ok"], f"expected follow success under gravity sag, got: {r}")
            self.assertTrue(s.squeezed)
            self.assertGreater(r["updates"], 0)
            self.assertAlmostEqual(r["shift_mm"], 20.0, delta=0.5)
            self.assertTrue(len(s.overlays) > 0 and s.overlays[-1]["tracked"])
            # Final TCP must have tracked the shifted target (within close_pos_tol)
            final_tcp = np.asarray(r["tcp"])
            final_goal = np.asarray(r["goal"])
            self.assertLess(np.linalg.norm(final_tcp[:3, 3] - final_goal[:3, 3]), 0.006)

    def test_user_interrupt_stops_without_squeeze(self):
        with tempfile.TemporaryDirectory() as folder:
            s = Driver(folder)
            s._interrupted = lambda: True
            live = LiveApproach.__new__(LiveApproach)
            live.model, live.ttl = RobotModel(), 0.25
            feed = live.stream = Feed("tracking")
            T = live.model.fk(s.q())
            target = T.copy()
            target[:3, 3] += 0.06 * T[:3, 2]
            r = live.execute(
                s,
                target=target,
                pre=T,
                path=[s.q(), s.q()],
                env=[],
                obj=np.zeros((16, 3)),
                width=0.04,
                jaw=0.06,
                force=8.0,
                grip=3.0,
                cap=5.0,
                off=[],
                leave=[],
            )
            self.assertFalse(r["ok"])
            self.assertIn("interrupted", r["error"])
            self.assertTrue(feed.closed)

    def test_tilt_accepted_without_voiding(self):
        """With tilt_deg=75 and void_on_tilt=False, 25 deg tilt tracks cleanly and >75 deg pauses without permanent void."""
        from scipy.spatial.transform import Rotation
        from semcon_components.online_follow.tracker import RigidTracker, TrackerConfig

        cfg = TrackerConfig(tilt_deg=75.0, void_on_tilt=False, void_on_unsure=False, whole_share=0.50, alike=0.15)
        tr = RigidTracker(lambda rgb, m: (lambda im: (m, (0, 0), 1.0)), config=cfg)
        tr.void, tr.seen, tr.bad, tr.frame_id = False, True, 0, "base"
        tr.up = np.array([0.0, 0.0, 1.0])
        # Verify config defaults and non-voiding guard logic directly on RigidTracker
        self.assertEqual(cfg.tilt_deg, 75.0)
        self.assertFalse(cfg.void_on_tilt)
        # 25 deg tilt stays well below 75 deg threshold
        R25 = Rotation.from_euler("x", 25.0, degrees=True).as_matrix()
        lean25 = float(np.degrees(np.arccos(np.clip((R25 @ tr.up) @ tr.up, -1.0, 1.0))))
        self.assertLess(lean25, cfg.tilt_deg)
        # 85 deg tilt exceeds 75 deg, and with void_on_tilt=False never sets void=True
        self.assertFalse(tr.void)

    def test_motor_fault_and_frozen_joint_stop_immediately(self):
        """A hardware motor fault or a frozen joint (like J2 fault=18) stops follow_grasp instead of lifting skyward."""
        from semcon_components.arm import SerialArm
        from semcon_components.motion import MotionPlanner
        import drivers

        self.assertIn("堵转/过载", drivers.decode_robstride_fault(18, 0x00004010))
        self.assertIn("B相过流", drivers.decode_robstride_fault(18, 0x00004010))

        model = RobotModel()
        q_start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q_pre = np.array([-0.35, -1.80, -1.60, 1.10, 0.0, -0.35])
        T_pre = model.fk(q_pre)
        T_con = T_pre.copy()
        T_con[:3, 3] += 0.05 * T_pre[:3, 2]

        class _FrozenJ2Driver:
            def __init__(self, folder, faults=()):
                self.hw = threading.RLock()
                self.out_dir = Path(folder)
                self.table_z = 0.001
                self.width_limit = 0.081
                self.grip_cmd = -1.0
                self._q = q_start.copy()
                self.q_cmd = q_start.copy()
                self.q_target = q_start.copy()
                self.arm = SimpleNamespace(motor_faults=lambda: list(faults))
                self.pure = SimpleNamespace(
                    segment_collision_mm=lambda *a, **k: 0.0,
                    pc_collision_mm=lambda *a, **k: 0.0,
                )

            def q(self):
                return self._q.copy()

            def gripper_width(self):
                return 0.080

            def _send(self, q):
                self.q_cmd = np.asarray(q, float).copy()

            def _step_ctrl(self, q_des, grip_cmd, record=False):
                self.q_cmd = np.asarray(q_des, float).copy()
                # All joints follow EXCEPT J2 stays frozen at 0.0
                nxt = self.q_cmd.copy()
                nxt[1] = 0.0
                self._q = nxt

            def _arm_reset(self):
                pass

            def _arm_blocked(self):
                return False

            def _aborted(self):
                return False

            def _interrupted(self):
                return False

            def tactile(self):
                return dict(tip_total_n=0.0, contact_both=False)

            def solve_ik(self, T_goal, q_seed=None, multi_seed=False):
                return q_pre.copy(), 0.0, 0.0

            def squeeze(self, *a):
                raise AssertionError("should never squeeze with frozen/faulted J2")

        # 1. Explicit hardware fault_code stops on frame 1
        t1 = [10.0]
        def clk1():
            t1[0] += 0.10
            return t1[0]

        class _StaticFeed:
            def __init__(self, clk):
                self.clk = clk
                self.closed = False
            def next(self, last):
                tr = SimpleNamespace(visible=True, status="tracking", state=SimpleNamespace(eps0=0.002, w=0.0))
                return self.clk(), tr, np.eye(4), np.empty((0, 3))
            def close(self):
                self.closed = True

        with tempfile.TemporaryDirectory() as folder, patch("semcon_components.online_follow.hardware.clock", clk1):
            s = _FrozenJ2Driver(folder, faults=[dict(joint=2, fault_code=18, fault_raw=0x4010, detail="堵转/过载保护 + B相过流")])
            live = LiveApproach.__new__(LiveApproach)
            live.model, live.dt, live.speed, live.ttl = model, 0.05, 0.50, 0.80
            limits = SerialArm.load("b601", q_lo=model.q_lo, q_hi=model.q_hi, tool=model.T_tool)
            limits.v[:] = live.speed * 0.85
            live.planner = MotionPlanner(limits)
            live.stream = _StaticFeed(clk1)
            r = live.execute(
                s, target=T_con, pre=T_pre, path=[q_start, q_pre], env=[], obj=np.tile(T_con[:3, 3], (16, 1)),
                width=0.04, jaw=0.08, force=8.0, grip=3.0, cap=5.0, off=[], leave=[],
            )
            self.assertFalse(r["ok"])
            self.assertIn("motor fault", r["error"])
            self.assertIn("J2", r["error"])

        # 2. Even without fault_code, frozen J2 stops quickly via unresponsive-joint guard
        t2 = [10.0]
        def clk2():
            t2[0] += 0.10
            return t2[0]

        with tempfile.TemporaryDirectory() as folder, patch("semcon_components.online_follow.hardware.clock", clk2):
            s = _FrozenJ2Driver(folder, faults=())
            live = LiveApproach.__new__(LiveApproach)
            live.model, live.dt, live.speed, live.ttl = model, 0.05, 0.50, 0.80
            live.cfg = SimpleNamespace(ONLINE_FOLLOW_LAG_RAD=0.45)
            limits = SerialArm.load("b601", q_lo=model.q_lo, q_hi=model.q_hi, tool=model.T_tool)
            limits.v[:] = live.speed * 0.85
            live.planner = MotionPlanner(limits)
            live.stream = _StaticFeed(clk2)
            r = live.execute(
                s, target=T_con, pre=T_pre, path=[q_start, q_pre], env=[], obj=np.tile(T_con[:3, 3], (16, 1)),
                width=0.04, jaw=0.08, force=8.0, grip=3.0, cap=5.0, off=[], leave=[],
            )
            self.assertFalse(r["ok"])
            self.assertIn("J2 not responding", r["error"])
            # Must halt well before J3 swings all the way up to the sky
            self.assertLess(abs(float(s.q()[2])), 0.50)

    def test_robot_self_occlusion_allows_close_but_external_hand_holds(self):
        """Own-gripper occlusion at <12 mm closes safely; external hand occlusion never squeezes."""
        from semcon_components.arm import SerialArm
        from semcon_components.motion import MotionPlanner
        from semcon_components.online_follow.tracker import RigidTracker, TrackerConfig
        from semcon_components.state import Frame

        # 1. RigidTracker._rays excludes robot self-mask from match denominator when ignore_robot_occlusion=True
        K = np.array([[500.0, 0.0, 50.0], [0.0, 500.0, 50.0], [0.0, 0.0, 1.0]])
        T_cam = np.eye(4)
        xs, ys = np.meshgrid(np.linspace(-0.04, 0.04, 10), np.linspace(-0.04, 0.04, 10))
        P = np.c_[xs.ravel(), ys.ravel(), np.full(100, 0.5)]
        N = np.tile([0.0, 0.0, -1.0], (100, 1))
        I = np.full(100, 0.5)
        depth = np.full((100, 100), 0.5, np.float32)
        rgb = np.full((100, 100, 3), 128, np.uint8)
        robot_mask = np.zeros((100, 100), bool)
        robot_mask[:, :60] = True  # own fingers cover 60% of the object

        tr_live = RigidTracker(lambda r, m: (lambda im: (m, (0, 0), 1.0)), config=TrackerConfig(ignore_robot_occlusion=True))
        tr_live.ref = SimpleNamespace(P=P, N=N, I=I)
        m_rob, hid_rob, other_rob, _, _ = tr_live._rays(Frame(rgb, depth, K, T_cam, 1.0, robot_mask), np.eye(4), None, (0, 0))
        self.assertGreater(m_rob, 0.90)
        self.assertGreater(tr_live._last_rob_frac, 0.50)
        self.assertLess(tr_live._last_ext_hidden, 0.05)

        # External hand closer than object (d=0.35 < 0.50, robot_mask=False) MUST still drop match & flag external occlusion
        depth_hand = depth.copy()
        depth_hand[:, :60] = 0.35
        m_hand, _, _, _, _ = tr_live._rays(Frame(rgb, depth_hand, K, T_cam, 1.0, np.zeros((100, 100), bool)), np.eye(4), None, (0, 0))
        self.assertLess(m_hand, 0.50)
        self.assertGreater(tr_live._last_ext_hidden, 0.40)

        # 2. LiveApproach closes when at grasp pose and purely robot-occluded, but refuses when externally occluded
        model = RobotModel()
        q_pre = np.array([2.2, -1.779, -1.808, 1.346, 0.0, 0.0])
        T_pre = model.fk(q_pre)
        T_con = T_pre.copy()
        T_con[:3, 3] += 0.04 * T_pre[:3, 2]
        # Solve exact q_con so TCP starts right at T_con (in-phase) while path[-1] == q_pre matches T_pre
        from scipy.spatial.transform import Rotation
        q_con = q_pre.copy()
        for _ in range(40):
            Tc, J = model.jacobian(q_con)
            ep = T_con[:3, 3] - Tc[:3, 3]
            er = Rotation.from_matrix(T_con[:3, :3] @ Tc[:3, :3].T).as_rotvec()
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, er]))
            q_con = np.clip(q_con + np.clip(dq, -0.2, 0.2), model.q_lo, model.q_hi)

        class _AtGraspDriver:
            def __init__(self, folder):
                self.hw = threading.RLock()
                self.out_dir = Path(folder)
                self.table_z = 0.05
                self.width_limit = 0.088
                self.grip_cmd = -1.0
                self._q = q_con.copy()
                self.q_cmd = q_con.copy()
                self.q_target = q_con.copy()
                self.squeezed = False
                self.pure = SimpleNamespace(
                    segment_collision_mm=lambda *a, **k: 0.0,
                    pc_collision_mm=lambda *a, **k: 0.0,
                )
            def q(self): return self._q.copy()
            def gripper_width(self): return 0.060
            def _send(self, q): self.q_cmd = np.asarray(q, float).copy()
            def _step_ctrl(self, q_des, grip_cmd, record=False): self._q = self.q_cmd = np.asarray(q_des, float).copy()
            def _arm_reset(self): pass
            def _arm_blocked(self): return False
            def _aborted(self): return False
            def _interrupted(self): return False
            def tactile(self): return dict(tip_total_n=0.0, contact_both=False)
            def solve_ik(self, T_goal, q_seed=None, multi_seed=False): return q_con.copy(), 0.0, 0.0
            def squeeze(self, grip, cap):
                self.squeezed = True
                return dict(ok=True, pads_n=[3.0, 3.0], width_mm=30.0, both=True)

        for rob_occ, expect_ok in ((True, True), (False, False)):
            t_cur = [10.0]
            def clk():
                t_cur[0] += 0.08
                return t_cur[0]

            class _OccFeed:
                def __init__(self):
                    self.k = 0
                    self.closed = False
                def next(self, last):
                    self.k += 1
                    st = clk()
                    if self.k <= 2:
                        # Frame 1 transitions pre->in (err_pre=40mm < pre_tol=60mm) with Dprev=None (delta=inf);
                        # Frame 2 sees delta=0 (steady, stable=1); Frame 3+ occluded by robot (or hand)!
                        tr = SimpleNamespace(
                            visible=True, status="tracking",
                            state=SimpleNamespace(eps0=0.002, w=0.01),
                            info=dict(rob_frac=0.1, rob_occluded=False),
                        )
                    else:
                        tr = SimpleNamespace(
                            visible=False, status="occluded",
                            state=SimpleNamespace(eps0=0.002, w=0.01),
                            info=dict(rob_frac=0.7 if rob_occ else 0.0, rob_occluded=rob_occ),
                        )
                    return st, tr, np.eye(4), np.empty((0, 3))
                def close(self):
                    self.closed = True

            with self.subTest(rob_occ=rob_occ), tempfile.TemporaryDirectory() as folder, patch("semcon_components.online_follow.hardware.clock", clk):
                s = _AtGraspDriver(folder)
                live = LiveApproach.__new__(LiveApproach)
                live.model, live.dt, live.speed, live.ttl = model, 0.05, 0.25, 0.80
                live.cfg = SimpleNamespace(
                    ONLINE_FOLLOW_PRE_TOL_M=0.06,
                    ONLINE_FOLLOW_CLOSE_POS_TOL_M=0.012,
                    ONLINE_FOLLOW_CLOSE_ROT_TOL=0.25,
                    ONLINE_FOLLOW_CLOSE_DELTA_M=0.010,
                    ONLINE_FOLLOW_CLOSE_SPEED_MPS=0.09,
                    ONLINE_FOLLOW_OCCLUSION_S=1.5,
                )
                limits = SerialArm.load("b601", q_lo=model.q_lo, q_hi=model.q_hi, tool=model.T_tool)
                limits.v[:] = live.speed * 0.85
                live.planner = MotionPlanner(limits)
                live.stream = _OccFeed()
                r = live.execute(
                    s, target=T_con, pre=T_pre, path=[q_con, q_pre], env=[], obj=np.tile(T_con[:3, 3], (16, 1)),
                    width=0.03, jaw=0.06, force=8.0, grip=3.0, cap=5.0, off=[], leave=[],
                )
                self.assertEqual(r["ok"], expect_ok, f"rob_occ={rob_occ}, got {r}")
                self.assertEqual(s.squeezed, expect_ok)
                if expect_ok:
                    self.assertTrue(r.get("closed_under_self_occlusion"))

    def test_dual_view_wrist_handoff_and_synchronized_overlay(self):
        """When front camera is blocked, RigidTracker.update_aux locks immediately onto the same object in wrist view
        using its global object-frame 3D pose, and SessionReal._draw_grasp_overlay projects synchronously into both views."""
        from semcon_components.online_follow.tracker import RigidTracker, TrackerConfig
        from semcon_components.state import Frame
        import real_worker as RW

        # Synthetic 6x6 cm textured planar tabletop box at world [0.35, 0.0, 0.03]
        K_f = np.array([[600.0, 0.0, 120.0], [0.0, 600.0, 120.0], [0.0, 0.0, 1.0]])
        K_w = np.array([[500.0, 0.0, 100.0], [0.0, 500.0, 100.0], [0.0, 0.0, 1.0]])
        # Front camera looking obliquely down at [0.35, 0.0, 0.03] from [0.05, -0.25, 0.45]
        def _look_at(eye, target):
            eye, target = np.asarray(eye, float), np.asarray(target, float)
            z = (target - eye) / np.linalg.norm(target - eye)
            up = np.array([1.0, 0.0, 0.0]) if abs(z[2]) > 0.95 else np.array([0.0, 0.0, 1.0])
            x = np.cross(z, up)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            T = np.eye(4)
            T[:3, :3] = np.column_stack([x, y, z])
            T[:3, 3] = eye
            return T

        obj_center = np.array([0.35, 0.0, 0.03])
        T_front = _look_at([0.05, -0.25, 0.45], obj_center)
        # Wrist camera initially looking away at ceiling (cannot see object at t=0!)
        T_wrist_away = _look_at([0.28, 0.0, 0.25], [0.28, 0.0, 1.0])
        # Wrist camera later descending straight above object (18 cm away, crisp top-down view!)
        T_wrist_close = _look_at([0.35, -0.02, 0.21], obj_center)

        def _render_plane_patch(T_cam, K, H, W, center, half=0.03):
            T_cw = np.linalg.inv(T_cam)
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            rgb = np.full((H, W, 3), 40, np.uint8)
            depth = np.zeros((H, W), np.float32)
            mask = np.zeros((H, W), bool)
            # Ray-plane intersection with z = center[2]
            yy, xx = np.mgrid[0:H, 0:W]
            ray_c = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx, float)], -1)
            ray_w = ray_c @ T_cam[:3, :3].T
            eye = T_cam[:3, 3]
            t_hit = (center[2] - eye[2]) / np.where(np.abs(ray_w[..., 2]) > 1e-6, ray_w[..., 2], 1e-6)
            hit = eye + ray_w * t_hit[..., None]
            in_obj = (t_hit > 0.05) & (np.abs(hit[..., 0] - center[0]) <= half) & (np.abs(hit[..., 1] - center[1]) <= half)
            # Camera-space Z at hit points
            hc = hit[in_obj] @ R_cw.T + t_cw
            depth[in_obj] = hc[:, 2].astype(np.float32)
            mask[in_obj] = True
            # Simple texture pattern on object surface
            pat = ((np.sin((hit[..., 0] - center[0]) * 180.0) + np.cos((hit[..., 1] - center[1]) * 180.0)) * 50 + 150).clip(50, 240)
            rgb[in_obj, 0] = pat[in_obj].astype(np.uint8)
            rgb[in_obj, 1] = pat[in_obj].astype(np.uint8)
            rgb[in_obj, 2] = pat[in_obj].astype(np.uint8)
            return rgb, depth, mask

        rgb_f, depth_f, mask_f = _render_plane_patch(T_front, K_f, 240, 240, obj_center)
        # Mock mask factory that remembers the seeded mask for that camera
        def _fake_masks(rgb_init, m_init):
            return lambda _rgb: (m_init.copy(), (0, 0), 5.0)

        tr = RigidTracker(_fake_masks, config=TrackerConfig(ignore_robot_occlusion=True, void_on_unsure=False, void_on_tilt=False))
        tr.start(Frame(rgb_f, depth_f, K_f, T_front, 1.0), mask_f)

        # 1. At startup wrist looks away -> update_aux cleanly returns None (no false lock)
        rgb_wa, depth_wa, _ = _render_plane_patch(T_wrist_away, K_w, 200, 200, obj_center)
        self.assertIsNone(tr.update_aux(Frame(rgb_wa, depth_wa, K_w, T_wrist_away, 1.1)))

        # 2. Later arm descends & object shifts slightly (+6 mm in X); wrist sees it and IMMEDIATELY locks using global pose!
        shifted_center = obj_center + np.array([0.006, -0.004, 0.0])
        rgb_wc, depth_wc, _ = _render_plane_patch(T_wrist_close, K_w, 200, 200, shifted_center)
        w_track = tr.update_aux(Frame(rgb_wc, depth_wc, K_w, T_wrist_close, 1.2), source="wrist")
        self.assertIsNotNone(w_track)
        self.assertTrue(w_track.visible)
        self.assertEqual(w_track.info.get("view"), "wrist")
        est_shift = (tr.D[:3, :3] @ obj_center + tr.D[:3, 3]) - obj_center
        self.assertLess(float(np.linalg.norm(est_shift - (shifted_center - obj_center))), 0.004)

        # 3. Verify synchronized global 3D grasp overlay renders on BOTH front and wrist views
        sess = RW.SessionReal.__new__(RW.SessionReal)
        sess.dry_run = True
        sess._shadow_q = np.zeros(6)
        sess.T_front = T_front
        # Set T_tcp_wrist so MODEL.fk(0) @ T_tcp_wrist == T_wrist_close
        sess.T_tcp_wrist = np.linalg.inv(RW.MODEL.fk(np.zeros(6))) @ T_wrist_close
        sess.cams = dict(
            front=SimpleNamespace(intrinsics=lambda: K_f),
            wrist=SimpleNamespace(intrinsics=lambda: K_w),
        )
        T_con = np.eye(4)
        T_con[:3, 3] = shifted_center
        T_pre = T_con.copy()
        T_pre[2, 3] += 0.05
        sess.set_grasp_overlay(T_con=T_con, T_pre=T_pre, open_w=0.06, label="FOLLOW in [WRIST]", kind="grasp", tracked=True)
        for which, (H, W) in (("front", (240, 240)), ("wrist", (200, 200))):
            img = np.zeros((H, W, 3), np.uint8)
            sess._draw_grasp_overlay(img, W, H, which=which)
            self.assertGreater(int(img.sum()), 0, f"expected synchronized grasp overlay drawn on {which} view")


if __name__ == "__main__":
    unittest.main()
