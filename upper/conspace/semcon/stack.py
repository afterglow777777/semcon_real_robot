"""Shared setup for every SemCon v1 script: perception/contact models, task sessions, and one scored episode.

Simulator truth enters only in `score_and_close` (after sim.finalize()); the policy and the executor see the
RGB-D captures, the robot state and the tactile readings.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

from semcon.executor import BeatExecutor, ExecConfig, observe
from semcon.perception import Grounder
from semcon.runner import Episode, RunConfig
from semcon.scoring import score_episode
from semcon.simclient import SimClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "semcon_v1"


def load_models(device: str = "cuda") -> dict:
    from conspace.sim import grounding as GR
    from conspace.sim.taskgeo_tip import TaskGeoTip
    return dict(grounder=Grounder.load(device), taskgeo=GR.TaskGeoGrasp(device=device), tip=TaskGeoTip(device=device))


def open_task(mode: str, suite: str, task_id: int, init_id: int, out_dir: Path, *, seed: int = 0,
              record_video: bool = True, cam_mode: str = "clear", worker=None) -> tuple[SimClient, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = SimClient(mode, **({"worker": worker} if worker else {}))
    r = sim.call(dict(cmd="init", suite=suite, task_id=int(task_id), init_id=int(init_id), out_dir=str(out_dir),
                      cam_mode=cam_mode, record_video=record_video, seed=seed))
    if not r.get("ok"):
        sim.close()
        raise RuntimeError(f"init failed: {r.get('error')}\n{r.get('trace', '')}")
    return sim, r


def make_episode(sim: SimClient, info: dict, policy, models: dict, exec_cfg: ExecConfig | None = None,
                 run_cfg: RunConfig | None = None, on_plan=None, exec_cls=BeatExecutor) -> Episode:
    ex = exec_cls(sim, models["grounder"], models["taskgeo"], models["tip"], info["table_z"], exec_cfg)
    return Episode(sim, policy, ex, info["language"], info["table_z"], run_cfg, on_plan=on_plan)


def score_and_close(sim: SimClient, ep_res, out_dir: Path, *, save_video: bool = True) -> dict:
    """finalize -> score -> video -> close. Returns the episode dict with score and the privileged-call audit."""
    from semcon.gate import audit_calls
    if save_video:
        try:
            sim.call(dict(cmd="save_video", filename="video.mp4"))
        except Exception:  # noqa: BLE001
            pass
    sim.finalize()
    ep_res.score = score_episode(sim)
    d = ep_res.to_dict()
    d["sim_calls"] = dict(sim.calls)
    d["privilege_audit"] = audit_calls(sim.mode, sim.priv_log)
    sim.close()
    (out_dir / "episode.json").write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
    return d


def run_one(policy_factory, models: dict, *, mode: str, suite: str, task_id: int, init_id: int, out_dir: Path,
            exec_cfg: ExecConfig | None = None, run_cfg: RunConfig | None = None, seed: int = 0,
            record_video: bool = True, worker=None, exec_cls=BeatExecutor) -> dict:
    """policy_factory(sim, info, first_obs) -> policy. One full episode, scored, written to out_dir/episode.json.
    worker / exec_cls: another sim worker script and executor class (semcon/v2/wrist.py)."""
    t0 = time.perf_counter()
    sim, info = open_task(mode, suite, task_id, init_id, out_dir, seed=seed, record_video=record_video,
                          worker=worker)
    try:
        obs0 = observe(sim, "init", info["table_z"])
        policy = policy_factory(sim, info, obs0)
        ep = make_episode(sim, info, policy, models, exec_cfg, run_cfg, exec_cls=exec_cls)
        res = ep.run()
    except Exception:
        sim.close()
        raise
    d = score_and_close(sim, res, out_dir, save_video=record_video)
    d.update(suite=suite, task_id=task_id, init_id=init_id, mode=mode, task_name=info.get("task_name"),
             exec_cfg=asdict(exec_cfg or ExecConfig()), run_cfg=asdict(run_cfg or RunConfig()),
             total_s=round(time.perf_counter() - t0, 1))
    (out_dir / "episode.json").write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
    return d


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """(rate, low, high) Wilson score interval."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), min(1.0, c + h)
