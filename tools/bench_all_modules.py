"""Pre-warmed per-module and end-to-end latency benchmark on the local real-robot workstation.

Measures every perceptual, grasp-synthesis, algebraic-IK, trajectory-revision, and collision-checking
stage AFTER full model initialization and warmup (zero cold-start / import / CUDA JIT overhead).
"""
from __future__ import annotations

import importlib.util
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as C
import run_real as RR
from dual_shadow import ShadowArm
from object_tracker import (
    GLOBAL_GRASP_BANK,
    clean_object_cluster,
    compute_object_frame,
    register_pose_25d,
)
from robot_model import RobotModel
from semcon.perception import load_obs
from tracking_motion import collision_free, revise


def _stats_ms(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "n": int(len(arr)),
    }


def _bench(fn, *, warmup: int = 5, runs: int = 30, cuda_sync: bool = False) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    if cuda_sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(runs):
        if cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda_sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return _stats_ms(times_ms)


def main() -> int:
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    print(f"[硬件环境] GPU: {gpu_name} ({vram_gb} GB) | CPU: {platform.processor()} | Python {platform.python_version()}", flush=True)
    print("[初始化] 正在加载并预热 SAM 2.1、TaskGeo GPU、UFCA-IK 与运动学模型（不计入测速）...", flush=True)

    models, segment = RR.load_models_and_warmup()

    # Load cell_planner (`planner.py`) AFTER TaskGeo vendor finishes loading its own `planner`
    pl_spec = importlib.util.spec_from_file_location("cell_planner", ROOT / "planner.py")
    pl_mod = importlib.util.module_from_spec(pl_spec)
    pl_spec.loader.exec_module(pl_mod)
    PureRGBDController = pl_mod.PureRGBDController

    # Load a real recorded D435i 1280x720 RGB-D scene from the workcell
    sample_npz = ROOT / "runs/voice_ui/1220_211427/obs_s00.npz"
    if not sample_npz.exists():
        candidates = sorted((ROOT / "runs/voice_ui").glob("*/obs_s00.npz"))
        if not candidates:
            raise FileNotFoundError("No recorded obs_s00.npz found under runs/voice_ui/")
        sample_npz = candidates[-1]

    obs = load_obs(dict(npz=sample_npz), C._CELL_PROFILES["left"]["table_z"])
    K = obs.K
    km = np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]], dtype=float)

    arm = ShadowArm("left")
    try:
        # Mask parked arms on the real frame
        arm_r = ShadowArm("right")
        try:
            sm_both = arm.self_mask(obs.depth, km, arm.T_front) | arm_r.self_mask(obs.depth, km, arm_r.T_front)
        finally:
            arm_r.close()
        obs.self_mask = sm_both

        results: dict[str, dict] = {
            "hardware": {"gpu": gpu_name, "vram_gb": vram_gb, "cpu": platform.processor(), "sample_frame": str(sample_npz.relative_to(ROOT))},
            "modules": {},
            "collision_compare": {},
            "contact_beat_scenarios": {},
        }

        # ------------------------------------------------------------------ 1. Perception & Self-Masking & SAM 2.1
        results["modules"]["self_mask_1280x720"] = _bench(
            lambda: arm.self_mask(obs.depth, km, arm.T_front), warmup=5, runs=30
        )
        rgb_masked = obs.rgb.copy()
        rgb_masked[sm_both] = 0
        results["modules"]["sam21_workspace_rgbd"] = _bench(
            lambda: segment(rgb_masked, obs),
            warmup=3,
            runs=12,
            cuda_sync=True,
        )

        # Extract a real foreground tabletop object cluster (white charger plug ~[311:420, 450:589])
        masks_real = segment(rgb_masked, obs)
        obj_mask = None
        for m_item in masks_real:
            mk = m_item["segmentation"] if isinstance(m_item, dict) else m_item
            pts_cand = obs.Pw[mk & obs.valid]
            if 500 <= len(pts_cand) <= 9000 and 0.15 < float(np.median(pts_cand[:, 0])) < 0.42:
                obj_mask = mk
                break
        if obj_mask is None:
            raise RuntimeError("Could not extract foreground tabletop object from sample frame")

        raw_obj_pts = obs.Pw[obj_mask & obs.valid]
        clean_pts = clean_object_cluster(raw_obj_pts, obs)
        scene_pts = obs.Pw[obs.valid & (~sm_both)]
        # Crop local 35 cm workspace around object for TaskGeo (standard executor call)
        ctr_obj = np.median(clean_pts, axis=0)
        local_scene = scene_pts[np.linalg.norm(scene_pts[:, :2] - ctr_obj[:2], axis=1) < 0.28]

        results["modules"]["object_frame_pca_obb"] = _bench(
            lambda: compute_object_frame(clean_pts), warmup=5, runs=30
        )
        obj_frame = compute_object_frame(clean_pts)

        # 2.5D pose tracking registration on shifted object cloud (+1.2 cm, +8 deg yaw)
        yaw = np.deg2rad(8.0)
        R_shift = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        moved_pts = (clean_pts - obj_frame.T_obj[:3, 3]) @ R_shift.T + obj_frame.T_obj[:3, 3] + np.array([0.009, -0.008, 0.0])
        results["modules"]["object_pose_register_25d"] = _bench(
            lambda: register_pose_25d(obj_frame.local_pts, moved_pts, obj_frame.L_long, obj_frame.L_short, prior_T=obj_frame.T_obj),
            warmup=5,
            runs=30,
        )

        # ------------------------------------------------------------------ 2. TaskGeo (Completion ON vs OFF vs 1.5mm Voxel)
        tg_planner = models["taskgeo"].planner
        orig_comp = getattr(tg_planner, "completion", False)
        orig_vox = getattr(tg_planner, "voxel", None)
        try:
            tg_planner.voxel = None
            tg_planner.completion = True
            results["modules"]["taskgeo_completion_on"] = _bench(
                lambda: models["taskgeo"].plan(local_scene, obs.T_t_cam, clean_pts, top_down=True),
                warmup=3,
                runs=15,
                cuda_sync=True,
            )
            tg_planner.completion = False
            results["modules"]["taskgeo_completion_off"] = _bench(
                lambda: models["taskgeo"].plan(local_scene, obs.T_t_cam, clean_pts, top_down=True),
                warmup=3,
                runs=15,
                cuda_sync=True,
            )
            tg_planner.voxel = 0.0015
            results["modules"]["taskgeo_completion_off_voxel1p5mm"] = _bench(
                lambda: models["taskgeo"].plan(local_scene, obs.T_t_cam, clean_pts, top_down=True),
                warmup=3,
                runs=15,
                cuda_sync=True,
            )
        finally:
            tg_planner.completion = orig_comp
            tg_planner.voxel = orig_vox

        cands_tg, _ = models["taskgeo"].plan(local_scene, obs.T_t_cam, clean_pts, top_down=True)
        # Pad/repeat up to 64 grasp poses to match 64-candidate batch benchmark
        poses_64 = np.array([cands_tg[i % len(cands_tg)]["T"] for i in range(64)], dtype=np.float64)
        T_inv_obj = np.linalg.inv(obj_frame.T_obj)
        T_local_64 = T_inv_obj[None, :, :] @ poses_64
        T_obj_moved = obj_frame.T_obj.copy()
        T_obj_moved[:3, 3] += [0.010, -0.006, 0.0]

        results["modules"]["update_64_grasps_on_moved_object"] = _bench(
            lambda: T_obj_moved[None, :, :] @ T_local_64, warmup=10, runs=50
        )

        # ------------------------------------------------------------------ 3. UFCA Algebraic IK + FK Verification
        T_single = poses_64[0].copy()
        T_single[2, 3] += 0.04
        q_seed = np.zeros(6, dtype=np.float64)

        results["modules"]["single_ik_fk_ufca"] = _bench(
            lambda: arm.solve_ik(T_single, q_seed=q_seed), warmup=10, runs=50
        )

        def _batch_64_ik_fk():
            out_q = []
            for k in range(64):
                Tk = poses_64[k].copy()
                Tk[2, 3] += 0.04
                qk, pe, _ = arm.solve_ik(Tk, q_seed=q_seed)
                if qk is not None and pe < 2e-3:
                    out_q.append(qk)
            return out_q

        results["modules"]["batch_64_ik_fk_ufca"] = _bench(_batch_64_ik_fk, warmup=5, runs=30)

        # ------------------------------------------------------------------ 4. Trajectory Sampling, KD-Tree & Collision Certificates
        rmodel = RobotModel(C.T_LINK6_TCP, C.Q_LOWER, C.Q_UPPER, C.TOOL_BOXES)
        ctrl_ref = PureRGBDController(rmodel, table_z=0.0011, q_photo=np.zeros(6), fast_collision=False)
        ctrl_fast = PureRGBDController(rmodel, table_z=0.0011, q_photo=np.zeros(6), fast_collision=True)

        rng = np.random.default_rng(20261221)
        pts_20k = np.c_[
            rng.uniform(0.16, 0.50, 20000),
            rng.uniform(-0.36, 0.36, 20000),
            rng.uniform(0.016, 0.052, 20000),
        ]
        results["modules"]["build_20k_env_kdtree"] = _bench(
            lambda: ctrl_fast._build_env_tree(pts_20k), warmup=5, runs=30
        )
        tree_20k = ctrl_fast._build_env_tree(pts_20k)
        held_pts = rng.uniform([-0.016, -0.016, -0.008], [0.016, 0.016, 0.022], size=(32, 3))

        # Construct realistic 100 Hz trajectories: ~1 cm shift, ~20 cm shift, held ~20 cm, and near-obstacle (~18 mm above obstacle top)
        q_base = np.array([0.05, -0.62, -0.86, 0.08, -0.45, 0.0], dtype=float)
        q_1cm = q_base + np.array([0.022, -0.015, 0.014, -0.008, 0.010, 0.015])
        q_20cm = np.array([-0.38, -0.46, -0.66, -0.14, -0.36, 0.24], dtype=float)
        q_near = np.array([0.08, -0.92, -0.82, 0.05, -0.22, 0.0], dtype=float)
        q_near_end = q_near + np.array([0.06, -0.03, 0.03, -0.02, 0.02, 0.04])

        def _lin_traj(qa, qb, min_n=45):
            req_n = int(np.ceil(1.875 * float(np.max(np.abs(qb - qa))) / (0.01 * 0.72 * float(C.JOINT_SPEED_MAX)))) + 2
            n = max(min_n, req_n)
            u = np.linspace(0.0, 1.0, n)[:, None]
            s = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
            return qa[None, :] + s * (qb - qa)[None, :]

        traj_1cm = _lin_traj(q_base, q_1cm, 45)
        traj_20cm = _lin_traj(q_base, q_20cm, 120)
        traj_near = _lin_traj(q_near, q_near_end, 60)

        # Trajectory revision + joint-limit & velocity sampling check (without collision)
        signs = np.asarray(C.KIN_SIGN, float)
        offset = np.asarray(C.MOTOR_ZERO_RAD, float)
        motor_old = traj_20cm / signs + offset
        t0_fixed = 100.0
        prev_tuple = (motor_old, 0.01, t0_fixed)

        results["modules"]["traj_revise_and_limit_check"] = _bench(
            lambda: revise(prev_tuple, q_20cm + np.array([0.02, -0.01, 0.01, 0.0, 0.0, 0.01]), C, lambda _q: True, now=t0_fixed + 0.05),
            warmup=10,
            runs=50,
        )

        # Helper wrappers mimicking controller with ref vs fast PureRGBDController
        class _DummyCtrl:
            def __init__(self, pure):
                self.pure = pure

            def links_vs_mm(self, q, tree, width):
                self.pure._fk(q, open_w=width)
                return float(max(0.0, self.pure.hull_pen_mm(tree, table=False)[0]))

        dc_ref = _DummyCtrl(ctrl_ref)
        dc_fast = _DummyCtrl(ctrl_fast)

        for name, tr, h_pts in (
            ("short_1cm_collision", traj_1cm, None),
            ("long_20cm_collision", traj_20cm, None),
            ("near_obstacle_collision", traj_near, None),
        ):
            b_ref = _bench(lambda tr=tr: collision_free(dc_ref, tr, 0.05, tree_20k, None, 6.0), warmup=5, runs=30)
            b_fast = _bench(lambda tr=tr: collision_free(dc_fast, tr, 0.05, tree_20k, None, 6.0), warmup=5, runs=30)
            results["collision_compare"][name] = {
                "before_p50_ms": b_ref["p50_ms"],
                "after_p50_ms": b_fast["p50_ms"],
                "after_p95_ms": b_fast["p95_ms"],
                "speedup_x": round(b_ref["p50_ms"] / max(b_fast["p50_ms"], 1e-4), 1),
            }

        # Held-object collision check (~20 cm, 20k points)
        idx_long = np.unique(np.linspace(0, len(traj_20cm) - 1, 22, dtype=int))
        sub_long = traj_20cm[idx_long]
        b_href = _bench(
            lambda: all(ctrl_ref.pc_collision_mm(q, open_w=0.04, env_tree=tree_20k, held_pts_tcp=held_pts) <= 6.0 for q in sub_long),
            warmup=5,
            runs=30,
        )
        b_hfast = _bench(
            lambda: ctrl_fast.trajectory_collision_free(sub_long, open_w=0.04, env_tree=tree_20k, held_pts_tcp=held_pts, tol_mm=6.0),
            warmup=5,
            runs=30,
        )
        results["collision_compare"]["held_20cm_collision"] = {
            "before_p50_ms": b_href["p50_ms"],
            "after_p50_ms": b_hfast["p50_ms"],
            "after_p95_ms": b_hfast["p95_ms"],
            "speedup_x": round(b_href["p50_ms"] / max(b_hfast["p50_ms"], 1e-4), 1),
        }

        # ------------------------------------------------------------------ 5. Complete Contact-Beat & Local Replanning Scenarios
        # (a) Local replanning (~1 cm move): pose transform + UFCA IK + trajectory revise + limit check + fast collision
        T_base_fk = rmodel.fk(q_1cm)

        def _replan_1cm():
            T_new = T_base_fk.copy()
            T_new[:3, 3] += [0.008, -0.006, 0.0]
            qg, _, _ = arm.solve_ik(T_new, q_seed=q_base)
            return revise(
                (traj_1cm / signs + offset, 0.01, t0_fixed),
                qg,
                C,
                lambda qs: collision_free(dc_fast, qs, 0.05, tree_20k, None, 6.0),
                now=t0_fixed + 0.02,
            )

        T_20_fk = rmodel.fk(q_20cm)

        def _replan_20cm():
            T_new = T_20_fk.copy()
            T_new[:3, 3] += [0.015, 0.012, 0.0]
            qg, _, _ = arm.solve_ik(T_new, q_seed=q_20cm)
            return revise(
                prev_tuple,
                qg,
                C,
                lambda qs: collision_free(dc_fast, qs, 0.05, tree_20k, None, 6.0),
                now=t0_fixed + 0.05,
            )

        def _replan_held_20cm():
            T_new = T_20_fk.copy()
            T_new[:3, 3] += [0.012, -0.010, 0.0]
            qg, _, _ = arm.solve_ik(T_new, q_seed=q_20cm)
            return revise(
                prev_tuple,
                qg,
                C,
                lambda qs: ctrl_fast.trajectory_collision_free(
                    qs[::5], open_w=0.04, env_tree=tree_20k, held_pts_tcp=held_pts, tol_mm=6.0
                ),
                now=t0_fixed + 0.05,
            )

        results["contact_beat_scenarios"]["replan_short_1cm"] = _bench(_replan_1cm, warmup=5, runs=30)
        results["contact_beat_scenarios"]["replan_long_20cm"] = _bench(_replan_20cm, warmup=5, runs=30)
        results["contact_beat_scenarios"]["replan_held_20k_pts"] = _bench(_replan_held_20cm, warmup=5, runs=30)

        # (b) First-time grasp from segmented point cloud: TaskGeo (completion OFF) + batch UFCA IK + RRT-Connect collision-free path (`arm.reach`)
        env_other = local_scene[np.linalg.norm(local_scene[:, :2] - ctr_obj[:2], axis=1) > 0.055].tolist()
        obj_list = clean_pts.tolist()

        def _first_time_full_beat():
            c_tg, _ = models["taskgeo"].plan(local_scene, obs.T_t_cam, clean_pts, top_down=True)
            c_T = [np.asarray(x["T"], float).tolist() for x in c_tg[:12]]
            c_w = [float(x["width"]) for x in c_tg[:12]]
            return arm.reach(c_T, True, c_w, 0.07, env_other, obj_list, max_out=1)

        # (c) Cached relative grasp hit on moved object: Transform cached grasps + batch UFCA IK + RRT-Connect collision-free path (`arm.reach`)
        GLOBAL_GRASP_BANK.store(
            clean_pts, None, obs, [dict(T=x["T"], width=x["width"], key=(-x["score"],), src=x["source"]) for x in cands_tg[:12]]
        )
        results["modules"]["object_grasp_cache_lookup"] = _bench(
            lambda: GLOBAL_GRASP_BANK.lookup(moved_pts, None, obs), warmup=5, runs=30
        )

        def _cached_grasp_full_beat():
            hit, _ = GLOBAL_GRASP_BANK.lookup(clean_pts, None, obs)
            c_T = [np.asarray(x["T"], float).tolist() for x in hit[:12]]
            c_w = [float(x["width"]) for x in hit[:12]]
            return arm.reach(c_T, True, c_w, 0.07, env_other, obj_list, max_out=1)

        results["contact_beat_scenarios"]["first_grasp_taskgeo_ik_path"] = _bench(
            _first_time_full_beat, warmup=2, runs=10, cuda_sync=True
        )
        results["contact_beat_scenarios"]["cached_grasp_ik_path"] = _bench(
            _cached_grasp_full_beat, warmup=3, runs=20
        )

        out_json = ROOT / "runs/speed_benchmark_local.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n=== BENCHMARK RESULTS JSON ===", flush=True)
        print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)
        return 0
    finally:
        arm.close()


if __name__ == "__main__":
    raise SystemExit(main())
