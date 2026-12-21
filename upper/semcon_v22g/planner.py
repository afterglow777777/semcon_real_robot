"""Episode-local v22g planning with Gemini or switchable Qwen over SSH."""

import base64
import io
import json
import time
from collections import Counter
from copy import copy

import numpy as np
from PIL import Image

from .contract import BRAIN, brain_user
from .guard import completion, matches
from .coordination import ARMS, GEMINI, Protections, schedule, verify_pair
from .runtime import assemble, ground, release_point, update_records
from .spatial import need, valid


class GeminiBrain:
    """Use Gemini for both prompts. Coordinates stay normalized until spatial.pixels."""

    parallel_grounding = True

    def __init__(self, client):
        self.client = client

    def ask(self, system, user, images, *, native, limit):
        from semcon.v3.brain import parse_json
        encoded = []
        for im in images:
            if not isinstance(im, Image.Image):
                im = Image.fromarray(im)
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=92)
            encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        # Bypass ER2's single-stage coordinate prompt and pixel conversion.
        response = self.client._ask_gemini("brain", self.client.brain_model, system, user, encoded, None, False)
        if response.get("error"):
            raise RuntimeError("Gemini request failed during " + ("grounding" if native else "semantic planning"))
        obj = parse_json(response.get("text", ""))
        need(isinstance(obj, dict), "Gemini did not return a JSON object")
        return obj


class SplitClient:
    """The resident model survives task changes. The planner and its records do not."""

    def __init__(self, remote, inspector):
        self.remote = remote
        self.inspector = inspector

    def ask(self, kind, system, text, images, *, planner=None, **context):
        if kind == "inspector":
            return self.inspector.ask(kind, system, text, images)
        if kind != "brain" or planner is None:
            raise ValueError("v22g needs the current RGB-D scene and episode planner")
        answer = planner.plan(self.remote, **context)
        if isinstance(self.remote, GeminiBrain):
            answer.update(model=self.remote.client.brain_model, thinking_level="split-gemini")
        return answer

    def close(self):
        if hasattr(self.remote, "close"):
            self.remote.close()


def _signature(b):
    q, t = b["query"], b["trajectory"]
    return json.dumps([q["object"]["name"], q["contact"], q["region"],
                       [x // 15 for x in q["object"]["box"] or []], t["kind"],
                       t.get("direction"), t.get("axis"), [x // 15 for x in t.get("point", [])]],
                      sort_keys=True)


def detect_single_arm_directive(task: str) -> str | None:
    """Return 'left' or 'right' if the user instruction explicitly restricts manipulation to one arm; else None."""
    import re
    t = (task or "").lower()
    dual_terms = (
        "both arms", "two arms", "each arm", "each hand", "both hands", "left and right", "right and left",
        "双臂", "两臂", "左右臂", "两只机械臂", "双手", "左右手",
    )
    if any(k in t for k in dual_terms):
        return None
    has_left = bool(re.search(r"\bleft\s+(?:arm|hand|gripper|robot)\b", t)) or any(
        k in t for k in ("左臂", "左手", "左机械臂")
    )
    has_right = bool(re.search(r"\bright\s+(?:arm|hand|gripper|robot)\b", t)) or any(
        k in t for k in ("右臂", "右手", "右机械臂")
    )
    if has_left and not has_right:
        return "left"
    if has_right and not has_left:
        return "right"
    return None


def _serialize_dual_beats(beats: list[dict], preferred: str, hands: dict[str, str | None]) -> list[dict]:
    """Ensure strictly ONE active arm per phase while preserving any hold -> keep continuation on an arm."""
    from copy import deepcopy

    pending = [deepcopy(b) for b in beats if isinstance(b, dict)]
    if not pending:
        return []
    for b in pending:
        need(b.get("coordination", "independent") != "coupled",
             "simultaneous coupled motion is disabled in sequential dual-arm mode; plan single-arm contact beats")
    sim_hands = dict(hands)
    out: list[dict] = []
    while pending:
        pick_idx = 0
        # If an arm is currently holding an object, finish its next 'keep' beat before moving the other arm
        for idx, cand in enumerate(pending):
            a = cand.get("arm", "single")
            a = preferred if a == "single" else a
            if sim_hands.get(a) is not None and cand.get("contact") == "keep":
                pick_idx = idx
                break
        chosen = pending.pop(pick_idx)
        arm = chosen.get("arm", "single")
        arm = preferred if arm == "single" else arm
        chosen["arm"] = arm
        chosen["coordination"] = "independent"
        chosen["phase"] = len(out) + 1
        finish_hand = (chosen.get("finish") or {}).get("hand")
        sim_hands[arm] = chosen.get("object") if finish_hand == "hold" else None
        out.append(chosen)
    return out


class SplitPlanner:
    def __init__(self, task, out_dir, profile, *, roi=None, preview=False, arm='left', dual_arm=False,
                 arm_bases_xy=None, sequential_dual=False):
        self.task, self.out_dir, self.profile = task, out_dir, profile
        self.roi, self.preview = roi, preview
        self.preferred = arm
        self.dual_arm = bool(dual_arm)
        self.sequential_dual = bool(sequential_dual)
        self.arm_bases_xy = dict(arm_bases_xy) if arm_bases_xy else None
        self.protections = Protections()
        self.history = []
        self.records = []
        self.failures = Counter()

    def scene(self, obs, masks, sam):
        from semcon.v3.brain import Scene

        workspace = np.ones_like(obs.valid, dtype=bool)
        if self.roi is not None:
            x, y, X, Y = self.roi
            workspace[:] = False
            workspace[y:Y, x:X] = True
        if obs.self_mask is not None:
            workspace &= ~obs.self_mask
        # Filter only the grounding view. Keep the complete obstacle cloud for the executor.
        view = copy(obs)
        view.valid = valid(obs) & workspace

        class WorkspaceScene(Scene):
            def at(self, uv, what):
                x, y = uv
                need(0 <= x < workspace.shape[1] and 0 <= y < workspace.shape[0] and workspace[y, x],
                     f"{what} outside camera workspace")
                need(view.valid[max(y-2, 0):y+3, max(x-2, 0):x+3].any(), f"{what} missing local depth")
                return super().at(uv, what)

        sc = WorkspaceScene(view, [m & workspace for m in masks], sam)
        sc.workspace = workspace
        return sc

    def plan(self, model, *, scene, held, note, findings, n, frame=None, close=None, on_schedule=None):
        start = time.perf_counter()
        trace = dict(n=n)
        reply = dict(text="", model="v22g", thinking_level="split-30b", replan=bool(note or self.history),
                     usd=0.0, split=trace)
        hand = getattr(held, "name", None)
        feedback = note
        if findings:
            feedback += " Remaining unfinished subgoals: " + "; ".join(findings)
        phase = "semantic"
        try:
            forced_arm = detect_single_arm_directive(self.task)
            effective_preferred = forced_arm or self.preferred
            im = Image.fromarray(scene.obs.rgb)
            im.thumbnail((384, 384), Image.Resampling.BICUBIC)
            images = [im]
            hands = {arm: None for arm in ARMS}
            hands[effective_preferred] = hand
            if isinstance(held, dict):
                hands = {k: getattr(held[k], "name", None) for k in ARMS}
            if isinstance(model, GeminiBrain):
                if close:
                    with Image.open(close) as wrist:
                        wrist.thumbnail((384, 384))
                        images.append(wrist.convert("RGB"))
                prompt = GEMINI
                payload = dict(preferred_arm=effective_preferred, task=self.task, hands=hands,
                               history=self.history, feedback=feedback)
                if forced_arm is not None:
                    other_arm = "right" if forced_arm == "left" else "left"
                    if not hands.get(other_arm):
                        payload["dual_arm_active"] = False
                        payload["single_arm_constraint"] = (
                            f"STRICT USER CONSTRAINT: The user explicitly asked to use ONLY the '{forced_arm}' arm. "
                            f"Assign EVERY beat to arm='{forced_arm}'. NEVER assign '{other_arm}'."
                        )
                elif self.dual_arm and self.sequential_dual:
                    payload["dual_arm_active"] = True
                    payload["sequential_policy"] = (
                        "BOTH left and right arms are online, so assign left/centre-left objects to arm='left' "
                        "and right/centre-right objects to arm='right' according to workspace reachability. "
                        "STRICT SEQUENTIAL RULE: The two arms MUST NEVER move simultaneously in the same phase! "
                        "Assign strictly ONE active arm per phase in consecutive phases (phase 1, phase 2, phase 3, ...), "
                        "and NEVER use coordination='coupled'."
                    )
                elif self.dual_arm:
                    payload["dual_arm_active"] = True
                    payload["parallel_policy"] = (
                        "BOTH left and right arms are online and execute same-phase actions simultaneously. "
                        "Whenever 2+ distinct objects need manipulation, assign left arm to left/centre-left objects "
                        "and right arm to right/centre-right objects in the SAME phase (e.g. phase 1). "
                        "Use coordination 'independent' for separate objects (if a container opening is narrow/half-open, "
                        "prefer pairing one smaller object or staging across phases)."
                    )
                user = json.dumps(payload, ensure_ascii=False)
            else:
                prompt, user = BRAIN, brain_user(self.task, hand, self.history, feedback)
            semantic = model.ask(prompt, user, images, native=False, limit=640)
            if forced_arm is not None and isinstance(semantic.get("beats"), list):
                other_arm = "right" if forced_arm == "left" else "left"
                if not hands.get(other_arm) and any(
                    isinstance(b_s, dict) and b_s.get("arm") == other_arm and b_s.get("coordination") != "coupled"
                    for b_s in semantic["beats"]
                ):
                    for idx_b, b_sem in enumerate(semantic["beats"], 1):
                        if isinstance(b_sem, dict) and b_sem.get("coordination") != "coupled":
                            b_sem["arm"] = forced_arm
                            b_sem["phase"] = idx_b
            elif self.sequential_dual and isinstance(semantic.get("beats"), list) and semantic["beats"]:
                semantic = dict(semantic, beats=_serialize_dual_beats(semantic["beats"], effective_preferred, hands))
            trace.update(semantic=semantic, semantic_s=round(time.perf_counter() - start, 3))
            # A failed localization cannot authorize a single-arm retry of a coordinated job.
            if isinstance(held, dict) or any(
                isinstance(b, dict) and (b.get("arm") in set(ARMS) - {effective_preferred}
                                         or b.get("coordination") == "coupled")
                for b in semantic.get("beats") or []
            ):
                trace["requires_coordinator"] = True
            phases = schedule(semantic, effective_preferred, hands)
            trace["phases"] = phases
            if on_schedule is not None:
                on_schedule(phases)
            if not phases:
                need(self.ready(held, findings), "Completion unverified. Check the remaining goals.")
                plan = dict(seen="", task_status="done", beats=[])
            else:
                phase = "ground"
                if frame is not None:
                    frame.resolve(scene, n, trace)
                self.protections.apply(phases[0])
                actions = phases[0]["actions"]
                bs = list(actions.values())
                needs_pair = isinstance(held, dict) or any(set(p["actions"]) - {self.preferred} for p in phases)
                if not needs_pair and len(phases) > 1:
                    next_beat = phases[1]["actions"][self.preferred]
                    if next_beat["contact"] == "keep":
                        bs.append(next_beat)
                t = time.perf_counter()
                qs, c, items = ground(model, scene, bs, self.task, feedback, self.records, trace, self.out_dir)
                dest = qs[0]["destination"]
                shared = any(matches(dest, b["motion"].get("destination")) for b in semantic["beats"][1:])
                plan = assemble(scene, bs, qs, c, items, self.profile, held, trace, shared, self.records,
                                preview=self.preview, fallback=lambda q: release_point(model, scene, q),
                                dual_arm=self.dual_arm, arm_bases_xy=self.arm_bases_xy, forced_arm=forced_arm)
                trace["ground_s"] = round(time.perf_counter() - t, 3)
                if trace.get("swapped_crossed_arms") or trace.get("rerouted_arm") or (
                    trace.get("deferred_peer_arm") and len(plan["beats"]) < len(bs)
                ):
                    kept_arms = {o.get("arm") for o in plan["beats"]}
                    bs = [a for a in bs if a.get("arm") in kept_arms]
                    phases[0]["actions"] = {a["arm"]: a for a in bs}
                    phases[0]["after"] = {
                        k: (phases[0]["actions"][k]["object"] if phases[0]["actions"][k]["finish"]["hand"] == "hold" else None)
                        if k in phases[0]["actions"] else phases[0]["before"][k]
                        for k in ARMS
                    }
                    needs_pair = isinstance(held, dict) or any(set(p["actions"]) - {effective_preferred} for p in phases)
                for output, action in zip(plan["beats"], bs, strict=True):
                    output.update(arm=action["arm"], phase=action["phase"])
                if needs_pair:
                    from semcon.v3.brain import compile_beat, plain
                    compiled = {b["arm"]: compile_beat(b, scene, held.get(b["arm"]) if isinstance(held, dict)
                                                       else held if b["arm"] == self.preferred else None)
                                for b in plan["beats"]}
                    verify_pair(phases[0], compiled)
                    if len(compiled) == 2 and phases[0]["coordination"] == "independent":
                        goals = [(beat.traj["point"], max(g["radius"], (g.get("zone") or [0])[-1]))
                                 for beat, g in zip(compiled.values(), trace["geometry"], strict=True)
                                 if beat.traj["kind"] == "to_point"]
                        if len(goals) == 2:
                            (a, ra), (b, rb) = goals
                            need(np.linalg.norm(a[:2] - b[:2]) >= ra + rb,
                                 "simultaneous placement footprints overlap; choose distinct free space or separate phases")
                    trace["phase_geometry"] = {
                        arm: dict(object=b.name, trajectory=plain(b.traj), points=len(b.obj),
                                  contact_center_table_m=np.median(b.region if b.region is not None else b.obj,
                                                                   axis=0).tolist())
                        for arm, b in compiled.items()}
                    # The existing single-arm V3 executor cannot dispatch any prefix of a paired task.
                    trace["requires_coordinator"] = True
                need(self.failures[_signature(plan["beats"][0])] < 2,
                     "Repeated ineffective action. Change contact, view or target.")
            reply["text"] = json.dumps(plan, allow_nan=False, ensure_ascii=False)
        except (ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError, np.linalg.LinAlgError) as exc:
            reply["error"] = trace["error"] = f"{phase}: {exc}"[:400]
        except RuntimeError as exc:
            # A lost model session cannot be repaired by asking the same question again.
            reply["error"] = trace["error"] = str(exc)[:400]
            reply["fatal"] = True
        reply["elapsed_s"] = round(time.perf_counter() - start, 3)
        return reply

    def observe(self, step, before, after, result, verdict):
        """Feed measured effects and actual hand state back to the next semantic request."""
        trace = step["split"]
        b = trace["semantic"]["beats"][0]
        primary = step["plan"]["beats"][0]
        hand = "hold" if result.held is not None else "open"
        problem = update_records(self.records, after, trace, before, verdict if result.ok else None, primary)
        entry = dict(object=b["object"], contact=b["contact"], motion=b["motion"], finish=dict(hand=hand),
                     exec_ok=bool(result.ok), measured=str(result.text)[:120],
                     seen=str((verdict or {}).get("seen", ""))[:140], reached=not problem)
        if problem:
            self.failures[_signature(primary)] += 1
            problem += f" Unverified goal: {b.get('until', '')}. Actual hand: {hand}. {str(result.text)[-160:]}"
            entry["problem"] = problem
        if not problem:
            self.protections = Protections()
        if step.get("physical_feedback"):
            entry["physical_feedback"] = step["physical_feedback"]
        self.history.append(entry)
        return problem

    def observe_phase(self, step, before, after, outcomes_by_arm: dict, verdict) -> str:
        """Feed measured effects and actual hand state of ALL simultaneous arms in a phase back to Gemini."""
        trace = step["split"]
        phase0 = (trace.get("phases") or [{}])[0]
        actions = phase0.get("actions") or {}
        problems: list[str] = []
        any_problem = False
        any_failed = any(not outcomes_by_arm[p.get("arm", self.preferred)].ok for p in step["plan"]["beats"])
        for idx, primary in enumerate(step["plan"]["beats"]):
            arm = primary.get("arm", self.preferred)
            result = outcomes_by_arm[arm]
            b = actions.get(arm) or trace["semantic"]["beats"][min(idx, len(trace["semantic"]["beats"]) - 1)]
            hand = "hold" if result.held is not None else "open"
            arm_verdict = None
            if result.ok and verdict is not None:
                # When one arm succeeds and the peer arm fails in a dual-arm phase, evaluate the succeeded arm's
                # 3D depth evidence independently instead of penalizing it with the peer arm's phase failure.
                arm_verdict = (
                    dict(verdict, reached=True)
                    if (any_failed and not verdict.get("moved_by_mistake"))
                    else verdict
                )
            problem = update_records(self.records, after, trace, before, arm_verdict, primary, idx=idx)
            entry = dict(
                arm=arm,
                object=b["object"],
                contact=b["contact"],
                motion=b["motion"],
                finish=dict(hand=hand),
                exec_ok=bool(result.ok),
                measured=str(result.text)[:120],
                seen=str((verdict or {}).get("seen", ""))[:140],
                reached=not problem,
            )
            if problem:
                any_problem = True
                self.failures[_signature(primary)] += 1
                full_p = f"[{arm}] {problem} Unverified goal: {b.get('until', '')}. Actual hand: {hand}. {str(result.text)[-140:]}"
                entry["problem"] = full_p
                problems.append(full_p)
            fb_map = step.get("physical_feedback_by_arm") or {}
            if fb_map.get(arm):
                entry["physical_feedback"] = fb_map[arm]
            self.history.append(entry)
        if not any_problem:
            self.protections = Protections()
        return " | ".join(problems)

    @staticmethod
    def _hands_empty(held):
        if isinstance(held, dict):
            return set(held) == set(ARMS) and all(hand is None for hand in held.values())
        return held is None

    def ready(self, held, findings):
        return bool(self.records and self._hands_empty(held) and not findings and all(r["verified"] for r in self.records))

    def confirmed(self, held, findings, verdict):
        return self._hands_empty(held) and completion(None, findings, self.records, verdict)
