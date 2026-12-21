"""Shared first-phase simulation for a fresh RGB-D capture or a recorded file.

This module only constructs V3 plans. Motion is confined to the supplied OfflinePair.
"""
import json
import numpy as np

from run_real import C
from semcon.perception import load_obs
from semcon.v3.brain import compile_beat
from upper.semcon_v22g.frame import Frame
from upper.semcon_v22g.coordination import Protections
from which_one import draw


def source_of(file):
    with np.load(file, allow_pickle=False) as capture:
        transform = capture["T_w_cam"]
        matches = [k for k, spec in C._CELL_PROFILES.items()
                   if np.allclose(transform, spec["t_base_front"], atol=1e-5, rtol=0)]
    if len(matches) != 1:
        raise ValueError("recording has no unique calibrated front camera extrinsic")
    return matches[0]


def rejected_phase(report):
    """Feed kinematic constraints back to the semantic layer without simulated contact claims."""
    joint = (report.get("joint") or {}).get("joint_report") or {}
    reasons = {k: joint[k] for k in ("reason", "left_part", "right_part", "side", "joint", "sample")
               if k in joint}
    return dict(executed=False, reason=report["reason"], joint=reasons,
                rejected={k: v["detail"][:250] for k, v in report["arms"].items() if not v["ok"]})


def plan_observation(file, *, pair, planner, model, segment, log, n=0, assume_photo=False,
                     replans=0, progress=None, execution_filter=None, initial_note=""):
    """Reuse one immutable observation across rejected attempts. Never invent a post-action frame."""
    if source_of(file) != pair.src:
        raise ValueError("recording and planning frame disagree")
    obs = load_obs(dict(npz=file), C._CELL_PROFILES[pair.src]["table_z"])
    if assume_photo:
        pair.mask_parked_arms(obs)
    sam = pair.models["grounder"].sam
    held = pair.held_in_scene()
    frame = Frame(obs, n, segment, draw, pair.folder)
    note = initial_note
    try:
        for attempt in range(replans + 1):
            item = dict(source=str(file), frame=n, attempt=attempt,
                        self_mask_px=None if obs.self_mask is None else int(obs.self_mask.sum()))
            log["phases"].append(item)

            def notify(event, **data):
                if progress:
                    progress(event, item, **data)

            notify("semantic")
            scene = planner.scene(obs, [], sam)
            result = planner.plan(model, scene=scene, held=held, note=note, findings=[], n=n, frame=frame,
                                  on_schedule=lambda phases: notify("schedule", phases=phases))
            item["split"] = result["split"]
            notify("grounded")
            if result.get("error"):
                if result.get("fatal"):
                    raise RuntimeError(result["error"])
                failure = dict(executed=False, reason=result["error"])
            else:
                plan = item["plan"] = json.loads(result["text"])
                phases = result["split"]["phases"]
                if not phases:
                    raise ValueError("preview requires a concrete action, no physical results can be verified")
                if execution_filter is not None and phases[0]["coordination"] == "coupled":
                    raise ValueError("共同持物需要双臂内力控制，当前仅允许预演，不自动拆分")
                compiled = {b["arm"]: compile_beat(b, scene, held[b["arm"]]) for b in plan["beats"]}
                if execution_filter is not None:
                    previous = pair.workers, pair.held.copy()
                report = item["replay"] = pair.run(phases[0], compiled, obs, n)
                if report["ok"] and execution_filter is not None:
                    try:
                        item["live_checks"] = execution_filter(pair, phases[0])
                    except ValueError as exc:
                        pair.workers, pair.held = previous
                        report.update(ok=False, reason=str(exc))
                notify("validated")
                if report["ok"]:
                    planner.history.append(dict(phase=phases[0], replayed_only=True, visually_verified=False))
                    planner.protections = Protections()
                    log["pending_phases"] = len(phases) - 1
                    return True
                failure = rejected_phase(report)
            item["feedback"] = failure
            notify("rejected")
            note = (initial_note + " No actions executed. Preserve the requested effects and constraints. "
                    "Revise arm allocation, contacts or phase timing as appropriate. "
                    + json.dumps(failure, ensure_ascii=False))
            planner.history.append(dict(proposed=result["split"].get("semantic"), rejected=failure))
        return False
    finally:
        # The resident SAM object cannot be used by a new job until this frame is drained.
        if not frame.future.cancel():
            frame.future.exception()
