"""Episode loop (design doc: 大脑 / 快路径与慢路径 / 完成判断).

  capture -> (queue empty or preconditions changed) ? brain plans a chunk : keep executing the queued chunk
  before executing a freshly planned chunk: cheap geometric checks on the later beats (lookahead)
  execute the head beat -> verified events -> history
  failure or physics mismatch -> next plan on the slow path
  the episode ends when the BRAIN says done (or a budget runs out); simulator success is read only after
  sim.finalize(), for scoring

The policy is anything with plan(rgb, PlanContext, mode) -> PlanOutput: the brain (brain.py) or the oracle
(oracle.py). The runner treats them identically.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from semcon.brain import PlanContext, PlanOutput
from semcon.events import BeatRecord, EventKind, fail_event, render_history
from semcon.executor import BeatExecutor, Held, observe
from semcon.perception import GR, Obs, bbox_overlap_frac, depth_change


@dataclass
class RunConfig:
    max_beats: int = 8                 # executed beats per episode
    max_brain_calls: int = 12
    robot: str = "single_arm"
    fast_path_chaining: bool = True    # run the next queued beat without a brain call while its preconditions hold
    lookahead_check: bool = True
    precond_change_frac: float = 0.10
    caption: bool = True


@dataclass
class EpisodeResult:
    instruction: str
    records: list[BeatRecord] = field(default_factory=list)
    plans: list[dict] = field(default_factory=list)
    declared_done: bool = False
    stop_reason: str = ""
    n_brain_calls: int = 0
    n_beats: int = 0
    wall_s: float = 0.0
    brain_s: float = 0.0
    score: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(instruction=self.instruction, records=[r.to_dict() for r in self.records], plans=self.plans,
                    declared_done=self.declared_done, stop_reason=self.stop_reason, n_brain_calls=self.n_brain_calls,
                    n_beats=self.n_beats, wall_s=round(self.wall_s, 1), brain_s=round(self.brain_s, 1),
                    score=self.score)


def expected_change_boxes(beat: dict) -> list[list[int]]:
    """Image regions an executed beat was supposed to change: the object it moved and the region it acted on."""
    boxes = [beat["pre_contact"]["bbox_2d"]]
    if beat["post_contact"].get("target"):
        boxes.append(beat["post_contact"]["target"]["bbox_2d"])
    return boxes


def preconditions_hold(beat: dict, plan_obs: Obs, obs: Obs, thr: float,
                       expected: list[list[int]] | None = None) -> tuple[bool, str]:
    """The queued beat's boxes were drawn on plan_obs; they still apply if those regions did not change in ways the
    verified beats since plan_obs did not predict (design doc 快路径: 后续 beat 的前提仍成立). Changes inside the regions
    the executed beats acted on are their verified effect, not a broken precondition."""
    boxes = []
    if beat["contacting"]["topology"] != "keep":
        boxes.append(("object", beat["pre_contact"]["bbox_2d"]))
    if beat["post_contact"].get("target"):
        boxes.append(("target", beat["post_contact"]["target"]["bbox_2d"]))
    for name, bb in boxes:
        ch = depth_change(plan_obs.depth, obs.depth, bb, exclude=expected)
        if ch["n"] and ch["closer"] + ch["farther"] > thr:
            return False, f"{name} region changed ({100 * (ch['closer'] + ch['farther']):.0f}% of pixels)"
    return True, ""


def _box_center_t(obs: Obs, bb: list[int]) -> np.ndarray | None:
    c0, r0, c1, r1 = GR.box_px(bb, obs.valid.shape)
    P = obs.Pw[r0:r1, c0:c1][obs.valid[r0:r1, c0:c1]]
    P = P[P[:, 2] > 0.004] if len(P) else P
    return None if len(P) < 10 else np.median(P, 0)


def check_followups(beats: list[dict], obs: Obs, sim) -> list[str]:
    """Cheap checks of later beats before executing the head (design doc: 下层对后续 beat 做一次廉价的几何检查)."""
    issues = []
    head = beats[0]
    hp = head["post_contact"]
    if hp["motion"] == "place" and hp.get("target") and hp["target"]["relation"] in ("in", "on"):
        for b in beats[1:]:
            if b["contacting"]["topology"] in ("grasp", "push", "press") and \
                    b["pre_contact"]["target_object"].lower() != head["pre_contact"]["target_object"].lower() and \
                    bbox_overlap_frac(b["pre_contact"]["bbox_2d"], hp["target"]["bbox_2d"]) > 0.6 and \
                    b["post_contact"]["motion"] != "push":
                issues.append(f"beat {head['beat_id']} places onto the region of '{b['pre_contact']['target_object']}', "
                              f"which beat {b['beat_id']} must contact later")
    for b in beats[1:]:
        if b["contacting"]["topology"] == "keep":
            continue
        c = _box_center_t(obs, b["pre_contact"]["bbox_2d"])
        if c is None:
            issues.append(f"beat {b['beat_id']}: no depth for '{b['pre_contact']['target_object']}' in its box")
            continue
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])            # fingers down
        T[:3, 3] = [c[0], c[1], c[2] + obs.table_z + 0.10]
        r = sim.call(dict(cmd="ik", T=T.tolist(), multi_seed=True))
        if not r.get("ok"):
            issues.append(f"beat {b['beat_id']}: '{b['pre_contact']['target_object']}' is out of reach")
    return issues


class Episode:
    def __init__(self, sim, policy, executor: BeatExecutor, instruction: str, table_z: float,
                 cfg: RunConfig | None = None, on_plan=None):
        self.sim, self.policy, self.ex = sim, policy, executor
        self.instruction, self.table_z = instruction, float(table_z)
        self.cfg = cfg or RunConfig()
        self.on_plan = on_plan          # RL hook: called with every PlanOutput (keeps token ids for the update)

    def _plan(self, obs: Obs, held: Held | None, history: list[BeatRecord], mode: str, res: EpisodeResult) -> PlanOutput:
        ctx = PlanContext(self.instruction, render_history(history), held.target_object if held else None,
                          self.cfg.robot, n_total=len(history))
        out = self.policy.plan(obs.rgb, ctx, mode)
        res.n_brain_calls += 1
        res.brain_s += out.latency_s
        res.plans.append(dict(mode=mode, raw=out.raw, think=out.think, chunk=out.chunk, errors=out.errors,
                              latency_s=round(out.latency_s, 2), history=ctx.history, held=ctx.held_object,
                              step=len(history),   # = the capture tag s{step:02d} this plan saw
                              think_forced=bool((out.meta or {}).get("think_forced"))))
        if self.on_plan is not None:
            self.on_plan(out, len(res.records))
        return out

    def run(self) -> EpisodeResult:
        cfg = self.cfg
        res = EpisodeResult(self.instruction)
        t0 = time.perf_counter()
        history: list[BeatRecord] = []
        held: Held | None = None
        queue: list[dict] = []
        plan_obs: Obs | None = None
        expected: list[list[int]] = []
        mode = "fast"
        step = 0
        while True:
            if res.n_beats >= cfg.max_beats:
                res.stop_reason = "beat budget"
                break
            obs = observe(self.sim, f"s{step:02d}", self.table_z)
            if queue and plan_obs is not None:
                ok, why = preconditions_hold(queue[0], plan_obs, obs, cfg.precond_change_frac, expected) \
                    if cfg.fast_path_chaining else (False, "chaining off")
                if not ok:
                    queue = []
                    if res.plans:
                        res.plans[-1]["chain_break"] = why
            if not queue:
                if res.n_brain_calls >= cfg.max_brain_calls:
                    res.stop_reason = "brain-call budget"
                    break
                out = self._plan(obs, held, history, mode, res)
                if out.chunk is None:
                    history.append(BeatRecord(step, "plan", "", [fail_event(
                        EventKind.INVALID_PLAN, "plan", "; ".join(out.errors)[:300])], mode=mode))
                    mode, step = "slow", step + 1
                    continue
                if out.chunk["task_status"] == "done":
                    res.declared_done = True
                    res.stop_reason = "brain declared done"
                    break
                queue, plan_obs, expected = list(out.chunk["beats"]), obs, []
                if cfg.lookahead_check and len(queue) > 1:
                    issues = check_followups(queue, obs, self.sim)
                    if issues:
                        history.append(BeatRecord(step, "lookahead check", queue[0]["pre_contact"]["target_object"],
                                                  [fail_event(EventKind.LOOKAHEAD_INFEASIBLE, "lookahead",
                                                              "; ".join(issues)[:300])], mode=mode))
                        queue, mode, step = [], "slow", step + 1
                        continue
            head = queue.pop(0)
            if cfg.caption:
                self.sim.call(dict(cmd="set_caption", caption=f"B{step}: {head.get('intent', '')[:70]}"))
            br = self.ex.run(head, obs, held)
            rec = BeatRecord(step, head.get("intent", ""), head["pre_contact"]["target_object"], br.events,
                             br.measured, beat=head, mode=mode)
            rec_log = rec.to_dict()
            rec_log["exec_log"] = _jsonable(br.log)
            history.append(rec)
            res.records.append(rec)
            res.plans[-1].setdefault("exec", []).append(rec_log) if res.plans else None
            res.n_beats += 1
            held = br.held
            expected += expected_change_boxes(head)
            if hasattr(self.policy, "after_beat"):          # oracle bookkeeping (E1); the brain has no such hook
                self.policy.after_beat(rec)
            mode = "slow" if rec.needs_slow_path else "fast"
            if rec.needs_slow_path:
                queue = []
            step += 1
        res.wall_s = time.perf_counter() - t0
        return res


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 64 else f"<array {o.shape}>"
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)
