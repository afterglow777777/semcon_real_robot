"""Regression tests for task-agnostic background scene grasp precomputation and fast clear-view transitions."""
from __future__ import annotations

import math
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "upper" / "conspace") not in sys.path:
    sys.path.insert(0, str(ROOT / "upper" / "conspace"))

import object_tracker as ot
from scene_grasp_cache import SceneGraspPrecomputer


def _make_synthetic_scene():
    """Create a 240x320 synthetic tabletop RGB-D observation with 2 graspable boxes and 1 huge container."""
    H, W = 240, 320
    K = dict(fx=300.0, fy=300.0, cx=160.0, cy=120.0)
    T_t_cam = np.eye(4, dtype=np.float64)
    T_t_cam[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T_t_cam[:3, 3] = [0.35, 0.0, 0.55]

    rgb = np.full((H, W, 3), 40, dtype=np.uint8)
    Pw = np.zeros((H, W, 3), dtype=np.float64)
    depth = np.full((H, W), 0.55, dtype=np.float32)
    valid = np.ones((H, W), dtype=bool)
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    # Table plane z=0
    Pw[..., 0] = 0.35 + (v - 120.0) * 0.55 / 300.0
    Pw[..., 1] = (u - 160.0) * 0.55 / 300.0
    Pw[..., 2] = 0.0

    def _add_box(cx, cy, lx, ly, hz, color):
        m = (np.abs(Pw[..., 0] - cx) <= lx / 2) & (np.abs(Pw[..., 1] - cy) <= ly / 2)
        Pw[m, 2] = hz
        # Add realistic vertical height spread on rim so compute_object_frame sees true height
        inner = (np.abs(Pw[..., 0] - cx) <= lx * 0.35) & (np.abs(Pw[..., 1] - cy) <= ly * 0.35)
        Pw[m & ~inner, 2] = hz * 0.15
        depth[m] = 0.55 - Pw[m, 2]
        rgb[m] = color
        return m

    m_small_green = _add_box(0.32, -0.08, 0.065, 0.042, 0.032, (30, 180, 60))
    m_small_blue = _add_box(0.36, 0.07, 0.055, 0.036, 0.045, (40, 90, 210))
    # Huge container (160x140 mm > max_gripper_width_m=88 mm) must be skipped by precomputer
    m_huge_bin = _add_box(0.46, 0.0, 0.160, 0.140, 0.080, (220, 210, 190))

    obs = SimpleNamespace(
        rgb=rgb,
        depth=depth,
        valid=valid,
        Pw=Pw,
        K=K,
        T_t_cam=T_t_cam,
        self_mask=np.zeros((H, W), dtype=bool),
    )
    return obs, [m_small_green, m_small_blue, m_huge_bin]


class _FakeTaskGeo:
    def __init__(self, delay_s: float = 0.01):
        self.calls = 0
        self.delay_s = delay_s

    def plan(self, scene_pts, T_t_cam, part_pts, *, top_down=True, extra=None):
        self.calls += 1
        time.sleep(self.delay_s)
        c = np.median(part_pts, axis=0)
        z_top = float(np.percentile(part_pts[:, 2], 92))
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        T[:3, 3] = [c[0], c[1], max(0.022, z_top - 0.008)]
        return [dict(T=T, width=0.040, score=3.5, source="fake_tg")], dict(reason=None)


class TestSceneGraspCache(unittest.TestCase):
    def test_background_precompute_and_moved_rotated_reuse(self):
        obs, masks = _make_synthetic_scene()
        bank = ot.ObjectLocalGraspBank(max_entries=16)
        tg = _FakeTaskGeo(delay_s=0.01)
        logged = []
        pre = SceneGraspPrecomputer(tg, bank, max_objects=8, on_log=logged.append)
        self.assertTrue(pre.start(obs, masks))
        # Wait for background completion
        for _ in range(100):
            if pre.stats()["done"]:
                break
            time.sleep(0.02)
        st = pre.stats()
        pre.stop()
        # Only the 2 graspable objects should be precomputed (the 160x140 mm container is skipped)
        self.assertTrue(st["done"])
        self.assertEqual(st["n_candidates"], 2)
        self.assertEqual(st["n_computed"], 2)
        self.assertEqual(tg.calls, 2)
        self.assertEqual(len(logged), 1)

        # Now move AND rotate the green object by (+9 cm, +5 cm, 45 deg yaw) and verify instant bank hit!
        pts0 = obs.Pw[masks[0] & obs.valid]
        ang = math.radians(45.0)
        Rz = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
        cen0 = np.median(pts0, axis=0)
        shift = np.array([0.09, 0.05, 0.0])
        pts_moved = (pts0 - cen0) @ Rz.T + cen0 + shift
        # Pass obs=None so lookup uses default color? No: construct minimal obs matching moved RGB
        # Verify with exact same color mean by evaluating lookup on pts0 first, then on shifted pts with matching obs
        cands0, meta0 = bank.lookup(pts0, None, obs)
        self.assertIsNotNone(cands0)
        self.assertTrue(meta0["precomputed"])
        self.assertLess(meta0["rmse_mm"], 2.0)

        # Build a shifted observation where green box moved to cen0 + shift and rotated 45 deg
        obs_moved = SimpleNamespace(
            rgb=np.full_like(obs.rgb, (30, 180, 60)),
            K=obs.K,
            T_t_cam=obs.T_t_cam,
        )
        cands1, meta1 = bank.lookup(pts_moved, None, obs_moved)
        self.assertIsNotNone(cands1, "Moved & rotated object should hit precomputed scene grasp bank")
        self.assertTrue(meta1["precomputed"])
        self.assertLess(meta1["rmse_mm"], 3.0)
        # Verify transformed grasp center moved by shift (+9 cm, +5 cm)
        T0 = np.asarray(cands0[0]["T"])
        T1 = np.asarray(cands1[0]["T"])
        self.assertLess(np.linalg.norm((T1[:2, 3] - T0[:2, 3]) - shift[:2]), 0.006)

    def test_tipped_over_object_rejects_precomputed_grasp(self):
        obs, masks = _make_synthetic_scene()
        bank = ot.ObjectLocalGraspBank(max_entries=16)
        tg = _FakeTaskGeo(delay_s=0.005)
        pre = SceneGraspPrecomputer(tg, bank, max_objects=8)
        pre.start(obs, masks)
        for _ in range(100):
            if pre.stats()["done"]:
                break
            time.sleep(0.02)
        pre.stop()

        # Take the 45 mm tall blue object and squash it to 15 mm tall (simulating knocked flat / tipped)
        pts_blue = obs.Pw[masks[1] & obs.valid].copy()
        pts_tipped = pts_blue.copy()
        pts_tipped[:, 2] *= 0.33
        obs_blue = SimpleNamespace(rgb=np.full_like(obs.rgb, (40, 90, 210)), K=obs.K, T_t_cam=obs.T_t_cam)
        cands_tip, _ = bank.lookup(pts_tipped, None, obs_blue)
        self.assertIsNone(cands_tip, "Tipped/reshaped object must reject cached grasp and force fresh TaskGeo")

    def test_clear_view_skips_retract_when_unoccluded_and_retracts_when_blocked(self):
        import real_worker as RW

        s = RW.SessionReal.__new__(RW.SessionReal)
        s.dry_run = False
        s.table_z = 0.001
        s.width_limit = 0.081
        s.retract_calls = 0
        s._occ = 0.03
        s._contact = False
        s._tcp_z = 0.18
        s.tactile = lambda: dict(contact_both=s._contact, contact_any=s._contact)
        s.gripper_width = lambda: 0.080
        s.tcp_w = lambda: np.array([[1, 0, 0, 0.3], [0, 1, 0, 0.0], [0, 0, 1, s._tcp_z], [0, 0, 0, 1.0]])
        s._roi_occlusion_frac = lambda: s._occ
        s.q = lambda: np.zeros(6)
        s.solve_ik = lambda *a, **k: (None, 1e9, 1e9)

        def _fake_retract(env_pts_w, open_w=0.09):
            s.retract_calls += 1
            return dict(ok=True)

        s.retract_photo = _fake_retract

        # 1. High & unoccluded (3% < 8%) -> skips retract_photo completely!
        r1 = s.clear_view([], max_occlusion=0.08)
        self.assertTrue(r1["ok"] and r1["skipped_retract"])
        self.assertEqual(r1["mode"], "already_clear")
        self.assertEqual(s.retract_calls, 0)

        # 2. Occluded (25% >= 8%) -> automatically falls back to full retract_photo!
        s._occ = 0.25
        r2 = s.clear_view([], max_occlusion=0.08)
        self.assertTrue(r2["ok"] and not r2["skipped_retract"])
        self.assertEqual(r2["mode"], "full_retract")
        self.assertEqual(s.retract_calls, 1)

        # 3. Contact still present -> never skips full retract!
        s._occ = 0.01
        s._contact = True
        r3 = s.clear_view([], max_occlusion=0.08)
        self.assertTrue(r3["ok"] and not r3["skipped_retract"])
        self.assertEqual(r3["mode"], "contact_present_retract")
        self.assertEqual(s.retract_calls, 2)


if __name__ == "__main__":
    unittest.main()
