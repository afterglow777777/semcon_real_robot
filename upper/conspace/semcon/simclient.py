"""Sim worker client with a privilege guard.

Design principle (zero simulator privilege): simulator truth is used only for scoring and training rewards, never
inside a decision. The guard enforces this at runtime:

  deploy  no privileged command until finalize(); after finalize only scoring commands
  oracle  E1 executor ceiling: gt_bbox / articulation_info allowed for building the hand-written chunks;
          scoring only after finalize()
  train   gold search and RL: everything except audit commands (snapshots, rewards), still logged
  audit   E0 scene certification and the perfect-segmentation reference arm: oracle commands plus ground-truth
          masks and scene geometry; never used by a SemCon run that is reported as SemCon

Every call is logged by command name so the gate can audit a run.
"""
from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIBERO_PY = Path(os.environ.get("SEMCON_LIBERO_PY", str(Path.home() / "miniconda3/envs/libero/bin/python")))
WORKER = ROOT / "semcon" / "sim_worker.py"

SCORING = {"success", "goal_progress", "object_truth"}
ORACLE_ONLY = {"gt_bbox", "gt_bbox_part", "articulation_info", "goal_status"}
TRAIN_ONLY = {"snapshot", "restore"}
AUDIT_ONLY = {"gt_mask", "e0_scene", "body_pose", "site_box", "gripper_contacts"}
PRIVILEGED = SCORING | ORACLE_ONLY | TRAIN_ONLY | AUDIT_ONLY


class PrivilegeError(RuntimeError):
    pass


class WorkerError(RuntimeError):
    pass


def egl_env() -> dict:
    """Render on the same GPU the run is pinned to (CUDA_VISIBLE_DEVICES), never on another user's GPU."""
    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "egl")
    vis = env.get("CUDA_VISIBLE_DEVICES", "")
    if vis and "MUJOCO_EGL_DEVICE_ID" not in env:
        env["MUJOCO_EGL_DEVICE_ID"] = vis.split(",")[0].strip()
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


class SimClient:
    def __init__(self, mode: str = "deploy", python: Path | str = LIBERO_PY, worker: Path | str = WORKER):
        assert mode in ("deploy", "oracle", "train", "audit")
        self.mode = mode
        self.finalized = False
        self.calls: Counter = Counter()
        self.priv_log: list[tuple[str, bool]] = []      # (privileged command, finalized at call time) for the gate
        self.proc = subprocess.Popen([str(python), str(worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, env=egl_env())

    def allowed(self, cmd: str) -> bool:
        if cmd not in PRIVILEGED:
            return True
        if cmd in AUDIT_ONLY:
            return self.mode == "audit"
        if self.mode == "train":
            return True
        if cmd in SCORING:
            return self.finalized
        if cmd in ORACLE_ONLY:
            return self.mode in ("oracle", "audit")
        return False

    def call(self, req: dict, *, check: bool = False) -> dict:
        cmd = req["cmd"]
        if not self.allowed(cmd):
            raise PrivilegeError(f"'{cmd}' is privileged and not allowed in {self.mode} mode"
                                 + ("" if self.finalized else " before finalize()"))
        self.calls[cmd] += 1
        if cmd in PRIVILEGED:
            self.priv_log.append((cmd, self.finalized))
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise WorkerError(f"sim worker exited during '{cmd}' (exit code {self.proc.poll()})")
        resp = json.loads(line)
        if check and resp.get("error") and resp.get("trace"):
            raise WorkerError(f"{cmd}: {resp['error']}\n{resp['trace']}")
        return resp

    def finalize(self) -> None:
        """The episode's decisions are over; scoring may now read simulator truth."""
        self.finalized = True

    def close(self) -> None:
        try:
            self.proc.stdin.write(json.dumps(dict(cmd="close")) + "\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=15)
        except Exception:  # noqa: BLE001
            self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
