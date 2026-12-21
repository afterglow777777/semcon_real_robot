"""Unit tests for sequential-only dual-arm scheduling and exact upper-bound fast trajectory collision certificates."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock

import numpy as np

import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from robot_model import RobotModel
from tracking_motion import collision_free
from upper.semcon_v22g.coordination import schedule
from upper.semcon_v22g.planner import SplitPlanner, _serialize_dual_beats

_PL_SPEC = importlib.util.spec_from_file_location("cell_planner", Path(__file__).resolve().parents[1] / "planner.py")
_PL_MOD = importlib.util.module_from_spec(_PL_SPEC)
_PL_SPEC.loader.exec_module(_PL_MOD)
PureRGBDController = _PL_MOD.PureRGBDController


def _beat(arm: str, phase: int, obj: str, *, contact: str = "two_finger", hand: str = "open"):
    return {
        "phase": phase,
        "arm": arm,
        "coordination": "independent",
        "object": obj,
        "region": None,
        "contact": contact,
        "stay_off": [],
        "leave_behind": [],
        "motion": {"kind": "lift" if hand == "hold" else "place_inside", "destination": None if hand == "hold" else "open drawer", "direction_hint": None},
        "finish": {"hand": hand},
        "expected_visual_state": {
            "object": obj,
            "relation": "lifted" if hand == "hold" else "place_inside",
            "reference": None if hand == "hold" else "open drawer",
            "released": hand == "open",
        },
        "until": f"{obj} moved",
    }


class SequentialDualArmTest(unittest.TestCase):
    def test_simultaneous_llm_phase_is_unrolled_into_strict_single_arm_phases(self):
        hands = {"left": None, "right": None}
        raw = [
            _beat("left", 1, "white charger plug"),
            _beat("right", 1, "white 3D-printed bracket"),
            _beat("left", 2, "blue servo motor"),
            _beat("right", 2, "green mint box"),
        ]
        serial = _serialize_dual_beats(raw, "left", hands)
        phases = schedule({"task_status": "in_progress", "beats": serial}, "left", hands)
        self.assertEqual(len(phases), 4)
        for idx, ph in enumerate(phases, 1):
            self.assertEqual(ph["phase"], idx)
            self.assertEqual(len(ph["actions"]), 1)
        self.assertEqual([list(p["actions"].keys())[0] for p in phases], ["left", "right", "left", "right"])

    def test_interleaved_hold_and_keep_chains_stay_contiguous_per_arm(self):
        hands = {"left": None, "right": None}
        raw = [
            _beat("left", 1, "left tin", hand="hold"),
            _beat("right", 1, "right tin", hand="hold"),
            _beat("left", 2, "left tin", contact="keep", hand="open"),
            _beat("right", 2, "right tin", contact="keep", hand="open"),
        ]
        serial = _serialize_dual_beats(raw, "left", hands)
        phases = schedule({"task_status": "in_progress", "beats": serial}, "left", hands)
        self.assertEqual(len(phases), 4)
        self.assertEqual([list(p["actions"].keys())[0] for p in phases], ["left", "left", "right", "right"])
        # Right arm stays completely empty while left arm completes both hold + keep
        self.assertIsNone(phases[0]["after"]["right"])
        self.assertIsNone(phases[1]["after"]["left"])

    def test_coupled_beat_is_rejected_in_sequential_dual_mode(self):
        hands = {"left": None, "right": None}
        coupled_left = dict(_beat("left", 1, "big tray"), coordination="coupled")
        coupled_right = dict(_beat("right", 1, "big tray"), coordination="coupled")
        with self.assertRaisesRegex(ValueError, "disabled in sequential dual-arm mode"):
            _serialize_dual_beats([coupled_left, coupled_right], "left", hands)


class FastCollisionCertificateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = RobotModel(C.T_LINK6_TCP, C.Q_LOWER, C.Q_UPPER, C.TOOL_BOXES)
        cls.ctrl_fast = PureRGBDController(cls.model, table_z=0.0011, q_photo=np.zeros(6), fast_collision=True)
        cls.ctrl_ref = PureRGBDController(cls.model, table_z=0.0011, q_photo=np.zeros(6), fast_collision=False)

    def test_300_random_trajectories_match_exact_per_sample_checker(self):
        rng = np.random.default_rng(20261221)
        # 20,000 tabletop + obstacle points
        env_pts = np.c_[
            rng.uniform(0.14, 0.52, 20000),
            rng.uniform(-0.38, 0.38, 20000),
            rng.uniform(0.016, 0.16, 20000),
        ]
        # Carve an open corridor above z=0.085 except two obstacle pillars so ~half pass and ~half collide
        keep = (env_pts[:, 2] < 0.055) | (
            (np.linalg.norm(env_pts[:, :2] - np.array([0.30, -0.08]), axis=1) < 0.045)
            | (np.linalg.norm(env_pts[:, :2] - np.array([0.34, 0.12]), axis=1) < 0.045)
        )
        env_pts = env_pts[keep]
        tree = self.ctrl_ref._build_env_tree(env_pts)
        held = rng.uniform([-0.018, -0.018, -0.010], [0.018, 0.018, 0.025], size=(35, 3))

        lo = np.array([-1.4, -1.4, -1.5, -1.2, -1.2, -2.0])
        hi = np.array([1.4, -0.05, -0.05, 1.2, 1.2, 2.0])

        for k in range(300):
            q0 = rng.uniform(lo, hi)
            span = 0.035 if (k % 2 == 0) else 0.55
            q1 = np.clip(q0 + rng.uniform(-span, span, size=6), self.model.q_lo, self.model.q_hi)
            n_steps = 12 if (k % 2 == 0) else 28
            u = np.linspace(0.0, 1.0, n_steps)[:, None]
            qs = q0[None, :] + u * (q1 - q0)[None, :]
            open_w = float(rng.uniform(0.015, 0.080))
            use_held = held if (k % 3 == 0) else None
            chk_f = bool(k % 5 != 0)
            tol = 6.0 if (k % 4 != 0) else 3.0

            ref_ok = all(
                self.ctrl_ref.pc_collision_mm(
                    q, open_w=open_w, env_tree=tree, held_pts_tcp=use_held, check_fingers=chk_f
                ) <= tol
                for q in qs
            )
            fast_ok = self.ctrl_fast.trajectory_collision_free(
                qs, open_w=open_w, env_tree=tree, held_pts_tcp=use_held, check_fingers=chk_f, tol_mm=tol
            )
            self.assertEqual(fast_ok, ref_ok, f"Mismatch at trajectory {k}: fast={fast_ok} vs ref={ref_ok}")

    def test_30_mid_trajectory_obstacles_are_all_rejected(self):
        rng = np.random.default_rng(77)
        lo = np.array([-0.9, -1.0, -1.1, -0.8, -0.8, -1.2])
        hi = np.array([0.9, -0.2, -0.2, 0.8, 0.8, 1.2])
        for k in range(30):
            q0 = rng.uniform(lo, hi)
            q1 = np.clip(q0 + rng.uniform(-0.6, 0.6, size=6), self.model.q_lo, self.model.q_hi)
            qs = q0[None, :] + np.linspace(0.0, 1.0, 25)[:, None] * (q1 - q0)[None, :]
            q_mid = qs[12]
            T_mid = self.model.fk(q_mid)
            # Place a small dense obstacle cluster right on the midpoint fingertip!
            tip_mid = T_mid[:3, 3] + 0.02 * T_mid[:3, 0]
            tip_mid[2] = max(tip_mid[2], 0.03)
            blob = tip_mid[None, :] + rng.normal(0.0, 0.002, size=(12, 3))
            blob[:, 2] = np.maximum(blob[:, 2], 0.025)
            tree = self.ctrl_fast._build_env_tree(blob)
            self.assertFalse(
                self.ctrl_fast.trajectory_collision_free(qs, open_w=0.04, env_tree=tree, check_fingers=True, tol_mm=6.0),
                f"Mid-trajectory obstacle {k} was not rejected",
            )


if __name__ == "__main__":
    unittest.main()
