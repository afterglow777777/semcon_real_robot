#!/usr/bin/env python3
"""Run a task on the real robot with the loop of the running evaluation.

    python run_real.py --tag t01 --task "put the red cup on the plate" --dry_run      # plans one beat, moves nothing
    python run_real.py --tag t01 --task "put the red cup on the plate"

Default execution uses the existing stack. Online mode selects the bundled fast_v3_er2 hook:
  fast_v3_er2.py   FastEverything (SAM 2.1 segments), patch_fast_executor, run_lookahead_tactile_episode
  er2_client.py    ER2Client (brain and inspector)
  semcon/v3        prompts, compile_beat, Scene, Executor;   semcon/stack.py  load_models (SAM 2.1, TaskGeo, TaskGeo tip)
This file does what fast_v3_er2.main() does for one episode. Differences: the worker is real_worker.py, the task comes from
the command line, and the score, which the simulator reads from its own state, is the operator's answer.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_config():
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location("real_config", os.environ.get("SEMCON_REAL_CONFIG", str(HERE / "config.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load_config()
for p in (str(Path(C.CONSPACE) / "scripts" / "semcon_v2"), C.CONSPACE, C.ER2_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


def load_models(*, accelerated=False) -> dict:
    """semcon.stack.load_models. With config.TASKGEO_GPU its TaskGeo computes on the GPU (taskgeo_gpu.py)."""
    import os
    from conspace.sim import grounding as GR
    from semcon.stack import load_models as load
    if accelerated or getattr(C, "TASKGEO_GPU", True):
        os.environ["TASKGEO_FROZEN_ROOT"] = str(GR.VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1")      # as TaskGeoGrasp sets them
        os.environ["RGI14_GEOMETRY_CONFIG"] = str(GR.VENDOR / "models" / "gripper_cheap" / "gripper.json")
        sys.path.insert(0, str(GR.VENDOR / "taskgeo_backend_pkg"))
        if accelerated:
            from sim_acceleration.taskgeo import ObservedPlanner, building
            with building(voxel=getattr(C, "TASKGEO_VOXEL", None), completion=False):
                models = load()
            planner = models["taskgeo"].planner
            if not isinstance(planner, ObservedPlanner) or not planner.observed_only:
                raise RuntimeError("ObservedPlanner not installed")
            print("[accelerated] TaskGeo GPU, observed only", flush=True)
            return models
        import taskgeo_gpu
        taskgeo_gpu.install(getattr(C, "TASKGEO_VOXEL", None))
    return load()


def open_real(task: str, out_dir: Path, *, dry_run: bool, record_video: bool, accelerated=False, online_follow=False):
    """stack.open_task for the robot: start the worker, init, hand back (client, info)."""
    from semcon.simclient import SimClient
    sim = SimClient("deploy", python=sys.executable, worker=HERE / "real_worker.py")
    r = sim.call(dict(cmd="init", out_dir=str(out_dir), language=task, record_video=record_video, dry_run=dry_run, accelerated=accelerated, online_follow=online_follow))
    if not r.get("ok"):
        sim.close()
        raise RuntimeError(f"init failed: {r.get('error')}\n{r.get('trace', '')}")
    if online_follow and not r.get("online_follow"):
        sim.close()
        raise RuntimeError("worker did not acknowledge automatic following")
    if accelerated and not r.get("accelerated"):
        sim.close()
        raise RuntimeError("worker did not acknowledge acceleration")
    if accelerated:
        print("[accelerated] worker UFCA + FK, collision bounds. Online follow:", online_follow, flush=True)
    return sim, r


def make_client(brain: str, inspector: str):
    from er2_client import ER2Client
    for m in {brain, inspector}:
        key = C.DEEPSEEK_KEY_FILE if m.startswith("deepseek") else C.GOOGLE_KEY_FILE
        if not key or not Path(key).exists():
            raise SystemExit(f"no key file for {m}: fill in config.py")
    return ER2Client(google_key_file=C.GOOGLE_KEY_FILE or "/nonexistent", deepseek_key_file=C.DEEPSEEK_KEY_FILE or "/nonexistent",
                     project=C.GOOGLE_PROJECT, brain_model=brain, inspector_model=inspector, timeout_s=60.0)


def run_episode(sim, info: dict, models: dict, ask, out_dir: Path, *, max_beats: int = 8, max_brain_calls: int = 14,
                top_k_reach: int = 12, adaptive_wrist: bool = True, everything=None):
    """fast_v3_er2.main().one() without the simulator's score. ask(kind, system, text, images) -> dict with "text"."""
    if info.get("online_follow"):
        from upper.semcon_er2_v3 import fast_v3_er2 as F
    else:
        import fast_v3_er2 as F
    from semcon.v3.brain import Budget, check_prompts
    from semcon.v3.executor import Executor
    from which_one import draw
    assert not check_prompts(), f"task words in prompts: {check_prompts()}"
    sam = models["grounder"].sam
    everything = everything or F.FastEverything(sam, nx=32, ny=20)
    ex = Executor(sim, sam, models["taskgeo"], models["tip"], info["table_z"], out_dir)
    ex.online_follow = bool(info.get("online_follow"))
    F.patch_fast_executor(ex, top_k_reach=top_k_reach, adaptive_wrist=adaptive_wrist)
    return F.run_lookahead_tactile_episode(sim, ex, sam, everything, draw, ask, info["language"], info["table_z"], out_dir,
                                           Budget(max_beats=max_beats, max_brain_calls=max_brain_calls))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task", required=True, help="the instruction, as the brain gets it")
    ap.add_argument("--dry_run", action="store_true", help="real pictures, models and planning; one beat; no motion")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--brain_model", default=C.BRAIN_MODEL)
    ap.add_argument("--inspector_model", default=C.INSPECTOR_MODEL)
    ap.add_argument("--always_wrist", action="store_true")
    ap.add_argument("--top_k_reach", type=int, default=12)
    ap.add_argument("--max_beats", type=int, default=8)
    ap.add_argument("--max_brain_calls", type=int, default=14)
    ap.add_argument("--accelerated", action="store_true", help="observed-only GPU TaskGeo, nearby UFCA IK, segment bounds")
    ap.add_argument("--online_follow", action=argparse.BooleanOptionalAction, default=getattr(C, "ONLINE_FOLLOW", False),
                    help="continuous RGB-D feedback on every two-finger approach; implies --accelerated")
    a = ap.parse_args()
    if a.online_follow:
        a.accelerated = True

    root = Path(C.OUT_ROOT) / a.tag
    d = root / time.strftime("%m%d_%H%M%S")
    d.mkdir(parents=True)
    client, calls = make_client(a.brain_model, a.inspector_model), []

    def ask(kind, system, text, images):
        r = client.ask(kind, system, text, images)
        calls.append({k: r.get(k) for k in ("model", "elapsed_s", "replan", "thinking_level", "usage", "error")} | {"kind": kind})
        return r

    models = load_models(accelerated=a.accelerated)
    row, sim, t0 = dict(task=a.task, run=d.name, dry_run=a.dry_run, brain=a.brain_model, inspector=a.inspector_model), None, time.time()
    try:
        sim, info = open_real(a.task, d, dry_run=a.dry_run, record_video=not (a.no_video or a.dry_run), accelerated=a.accelerated, online_follow=a.online_follow)
        res = run_episode(sim, info, models, ask, d, max_beats=1 if a.dry_run else a.max_beats, max_brain_calls=a.max_brain_calls,
                          top_k_reach=a.top_k_reach, adaptive_wrist=not a.always_wrist)
        state = sim.call(dict(cmd="state_public"))
        row.update(online_follow=a.online_follow, max_pad_force_n=state.get("max_pad_force_n"), accelerated=a.accelerated,
                   acceleration_stats=state.get("acceleration_stats"))
        if not (a.no_video or a.dry_run):
            sim.call(dict(cmd="save_video", filename="video.mp4"))
        row.update(stop=res.stop_reason, done=res.declared_done, beats=res.n_beats, calls=res.n_brain_calls)
        if not a.dry_run:                                    # asked after the last decision, as the simulator's score was read
            row["success"] = input("Was the whole task fulfilled? [y/n] ").strip().lower().startswith("y")
        res.score = dict(source="operator", success=row.get("success"))
        e = dict(res.to_dict(), **row, api_calls=calls, sim_calls=dict(sim.calls), total_s=round(time.time() - t0, 1))
        (d / "episode.json").write_text(json.dumps(e, indent=1, default=str), encoding="utf-8")
    except Exception as x:  # noqa: BLE001
        row.update(error=f"{type(x).__name__}: {x}"[:600], trace=traceback.format_exc()[-1800:])
    finally:
        if sim is not None:
            sim.close()
    with (root / "episodes.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(json.dumps(row, indent=1, default=str))
    if "error" in row:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
