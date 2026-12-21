"""Brain and inspector: what they are told, how their answers become a query for TaskGeo and a trajectory, and the loop.

The prompts describe the interface and the hardware. They name no object, no task and no strategy; what to do with a
thing is the model's decision (check_prompts() guards that). A beat has three parts:

  query       what is touched, where on it, with two fingers or the fingertips, what to stay off, expected touch
  trajectory  how the thing moves while it is held or pushed: to a point, along a line, about an axis
  finish      what ends it, and whether the hand lets go
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from semcon.perception import Obs, load_obs

BRAIN_SYSTEM = """You are the brain of a robot with one arm and a two-finger hand at a table. You decide what is done. Other \
systems carry it out: a contact model finds where and how the fingers touch, from the thing, the region on it and the \
motion you ask for; a planner moves the arm without collisions; a touch controller regulates the force. They add no \
decisions of their own: what you do not say is not done, and what cannot be carried out is reported back to you.

PICTURES. First the plain view of a fixed camera. Second the same view cut into segments, each with an outline and a number. \
If there is a third, it was taken by the camera on the hand after the last beat, from close by; its directions differ. \
All positions are pixels [x, y] of the first picture, from its upper left corner; its size is given with the task. Things are named by segment numbers; if a \
thing is split into several segments list them all; if no segment fits, give a tight box [x1, y1, x2, y2] instead.
DIRECTIONS are three numbers [right, forward, up] as seen in the first picture: forward points away from the camera, up \
against gravity. Any direction is possible, for example [0.7, -0.7, 0]. The robot stands at the far side, facing the camera. \
While the pictures are taken the arm waits above, outside the view, together with whatever it holds.

HAND. It opens 5 to 90 mm and presses with 1 to 20 N per finger. "two_finger" closes on the region from both sides. \
"fingertip" touches with the closed fingertips: the hand is level for a level motion and points down for a downward one.

You work in beats. One beat is one contact from touching to letting go:
{"seen": "<what matters in the pictures for this task, and what the history shows>",
 "task_status": "in_progress" | "done",
 "beats": [ {
   "why": "<why this contact and this motion>",
   "query": {
     "object": {"name": "...", "numbers": [..], "box": null},
     "region": null | {"name": "...", "box": [x1, y1, x2, y2]},
     "contact": "two_finger" | "fingertip" | "keep",
     "stay_off": [{"name": "...", "numbers": [..], "box": null}],
     "leave_behind": [{"name": "...", "numbers": [..], "box": null}],
     "touch": {"grip_n": .., "max_n": .., "friction": .., "width_mm": .., "load_n": ..} },
   "trajectory": one of
     {"kind": "to_point", "point": [x, y], "shift_cm": [r, f, u], "enter": [r, f, u], "orient": null | {"end": [x, y], "toward": [r, f, u]}}
     {"kind": "line", "direction": [r, f, u], "cm": ..}
     {"kind": "turn", "axis": {"through": [x, y], "direction": [r, f, u]}, "deg": ..},
   "finish": {"hand": "open" | "hold"},
   "expect": "<what the next picture must show if this worked>" } ] }
Answer with this JSON only. Give the beats you still see ahead, at most 5. Only the first is carried out; then you get new \
pictures and are asked again.

FIELDS
- object: the whole thing that moves. region: the part of it the fingers must be on, as a box around that part; null leaves \
the choice to the contact model. contact "keep": the thing is already in the hand.
- stay_off: things the hand must not touch or come close to in this beat. leave_behind: things that could be taken along \
with the object and must stay. Both may be empty. Collisions with everything seen are avoided anyway.
- touch: your estimates. grip_n: force per finger to hold or push with; max_n: the most the thing may take; friction: \
coefficient against rubber pads; width_mm: how far apart the pads will be; load_n: the weight or resistance to be felt.
- to_point: the middle of the object ends above the picture position "point", lowered onto the surface seen there until it \
is carried from below. "shift_cm" moves that place away from the surface point seen at "point", in cm, for places that \
cannot be seen directly; [0, 0, 0] if not needed. "enter" is the direction of the last stretch into the place. "orient" null keeps it standing as it \
is now, free to turn about the vertical; otherwise the end of the object seen at "end" will point "toward". With \
"fingertip" the object is pushed along the table until its middle is there.
- line: the contact moves along the direction by at most "cm". turn: the contact moves about the axis by at most "deg"; \
seen against the axis direction (from its tip looking back) positive is counterclockwise. Both end earlier if the thing \
does not move any further or the contact is lost; what happened is reported.
- The history gives the measurements of every beat and what the inspector saw. Measurements are not judgements.
- "done" only when the pictures show the whole task fulfilled and the hand is empty."""

INSPECT_SYSTEM = """You are the inspector of a robot with one arm. You judge whether an action did what it was meant to do and \
whether the whole task is now fulfilled. The first picture is before the action, the second after it, from the same fixed \
camera; a third, if there is one, was taken after it by the camera on the hand, from close by, in another direction. \
Directions are those of the fixed pictures: forward points away from the camera. The robot stands at the far side. While \
the fixed pictures are taken the arm waits above, outside the view, together with whatever it holds.

You also get what the arm and the fingers measured. These are numbers, not judgements: compare them with the pictures and \
say so when they do not agree. Your own earlier findings are listed; a finding stays open until a picture shows it resolved.

Answer with JSON only:
{"seen": "<what changed, concretely, and where things are now>", "reached": true | false,
 "moved_by_mistake": ["<things that were displaced, knocked over or taken along>"],
 "problem": "<what went wrong and the most likely cause, or empty>",
 "open_findings": ["<earlier or new findings that still stand in the way of the task>"],
 "task_done": true | false}
task_done needs every part of the task to be visible or supported by the measurements, with no open finding."""

#  words that would tell the models what to do with particular things
HINTS = ("knob", "drawer", "bottle", "stove", "microwave", "handle", "mug", "bowl", "plate", "basket", "burner", "lever", "book",
         "rack", "cabinet", "door", "lid", "fin ", "shelf", "button")


def check_prompts() -> list[str]:
    return [w for p in (BRAIN_SYSTEM, INSPECT_SYSTEM) for w in HINTS if w in p.lower()]


class BeatError(ValueError):
    pass


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def num(v, lo, hi, what) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise BeatError(f"{what} must be a number")
    return float(min(hi, max(lo, v)))


@dataclass
class Scene:
    """One picture, its numbered segments and its depth: turns picture references into 3-D points (table frame)."""
    obs: Obs
    masks: list
    sam: Any

    def mask(self, item: dict | None, what: str) -> np.ndarray:
        item = item or {}
        ns = [int(n) for n in item.get("numbers") or [] if isinstance(n, (int, float)) and 0 < int(n) <= len(self.masks)]
        if ns:
            m = np.any([self.masks[n - 1] for n in ns], axis=0)
        elif self._box(item.get("box")):
            m, _ = self.sam.mask(self.obs.rgb, self._box(item["box"]))
        else:
            raise BeatError(f"{what} '{item.get('name')}' has neither a valid segment number nor a box")
        return m

    def _box(self, b):
        if not isinstance(b, (list, tuple)) or len(b) != 4 or not all(isinstance(v, (int, float)) for v in b):
            return None
        H, Wd = self.obs.valid.shape
        px = [int(min(Wd, max(0, b[0]))), int(min(H, max(0, b[1]))), int(min(Wd, max(0, b[2]))), int(min(H, max(0, b[3])))]
        return px if px[2] - px[0] >= 2 and px[3] - px[1] >= 2 else None

    def points(self, m: np.ndarray, what: str, least: int = 20) -> np.ndarray:
        import cv2
        o = self.obs
        inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)      # edge pixels mix two surfaces
        inner = inner if (inner & o.valid).sum() >= least else m
        ok = inner & o.valid if o.self_mask is None else inner & o.valid & ~o.self_mask
        if ok.sum() < least:
            raise BeatError(f"{what}: too little of it is visible to the depth camera")
        return o.Pw[ok]

    def at(self, uv, what: str) -> np.ndarray:
        if not isinstance(uv, (list, tuple)) or len(uv) != 2:
            raise BeatError(f"{what} needs a picture position [x, y]")
        H, Wd = self.obs.valid.shape
        u, v = int(num(uv[0], 0, Wd - 1, what)), int(num(uv[1], 0, H - 1, what))
        s = np.s_[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
        P = self.obs.Pw[s][self.obs.valid[s]]
        if len(P) > 0:
            return np.median(P, axis=0)

        # RealSense stereo depth hole fallback (e.g. bright white container interior or specular spot):
        # find local surface height z from expanding neighborhood rings and intersect exact camera ray (u, v) with z!
        z_est = None
        for rad in (8, 18, 35, 65):
            sr = np.s_[max(0, v - rad):min(H, v + rad + 1), max(0, u - rad):min(Wd, u + rad + 1)]
            Pr = self.obs.Pw[sr][self.obs.valid[sr]]
            if len(Pr) >= 8:
                z_est = float(np.percentile(Pr[:, 2], 40))
                break
        if z_est is None:
            z_est = 0.005  # calibrated table surface fallback in table-shifted frame

        K = self.obs.K
        fx, fy, cx, cy = (
            (float(K["fx"]), float(K["fy"]), float(K["cx"]), float(K["cy"]))
            if isinstance(K, dict)
            else (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        )
        T_tc = np.asarray(self.obs.T_t_cam, dtype=np.float64)
        dc = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        dt = T_tc[:3, :3] @ dc
        if abs(float(dt[2])) > 1e-5:
            t_hit = (z_est - float(T_tc[2, 3])) / float(dt[2])
            if 0.10 < t_hit < 2.0:
                return T_tc[:3, 3] + t_hit * dt
        raise BeatError(f"{what}: no depth is measured at {list(uv)}")

    def shift(self, d, what: str) -> np.ndarray:
        if not d:
            return np.zeros(3)
        if not isinstance(d, (list, tuple)) or len(d) != 3:
            raise BeatError(f"{what} needs [right, forward, up] in cm")
        r, f, u = (num(x, -60, 60, what) / 100 for x in d)
        D = self.obs.dirs
        return r * np.asarray(D["right"]) + f * np.asarray(D["forward"]) + u * np.asarray(D["up"])

    def vec(self, d, what: str) -> np.ndarray:
        if not isinstance(d, (list, tuple)) or len(d) != 3:
            raise BeatError(f"{what} needs a direction [right, forward, up]")
        r, f, u = (num(x, -1e3, 1e3, what) for x in d)
        D = self.obs.dirs
        v = r * D["right"] + f * D["forward"] + u * D["up"]
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            raise BeatError(f"{what}: the direction is zero")
        return v / n


@dataclass
class Beat:
    name: str
    text: str
    contact: str                                   # two_finger | fingertip | keep
    obj: np.ndarray | None                         # points of the whole thing (table frame)
    region: np.ndarray | None                      # points the fingers must be on
    stay_off: list
    leave: list
    touch: dict
    traj: dict                                     # kind, ... in the table frame
    hand: str
    raw: dict


def compile_beat(b: dict, sc: Scene, held) -> Beat:
    """Picture references -> points and vectors. Nothing is added or corrected; what cannot be used goes back to the brain."""
    q, t, fin = b.get("query") or {}, b.get("trajectory") or {}, b.get("finish") or {}
    contact, kind = q.get("contact"), t.get("kind")
    if contact not in ("two_finger", "fingertip", "keep") or kind not in ("to_point", "line", "turn"):
        raise BeatError(f"unknown contact '{contact}' or trajectory '{kind}'")
    if held is not None and contact != "keep":
        raise BeatError(f"the hand still holds '{held.name}'; only contact 'keep' is possible")
    if held is None and contact == "keep":
        raise BeatError("contact 'keep', but the hand is empty")
    o = q.get("object") or {}
    obj = region = None
    if contact != "keep":
        m = sc.mask(o, "object")
        obj = sc.points(m, f"object '{o.get('name')}'")
        region = obj
        if q.get("region"):
            px = sc._box(q["region"].get("box"))
            if px is None:
                raise BeatError("region needs a box")
            cut = np.zeros_like(m, dtype=bool)
            cut[px[1]:px[3], px[0]:px[2]] = True
            if (m & cut).sum() < 12:
                ys, xs = np.nonzero(m)
                raise BeatError(f"the region box {q['region'].get('box')} does not meet the object's segments, which span "
                                f"[{xs.min()}, {ys.min()}, {xs.max()}, {ys.max()}]")
            region = sc.points(m & cut, f"region '{q['region'].get('name')}' of '{o.get('name')}'", 12)
    else:
        obj = held.now(sc.obs)
    side = {k: [(str(x.get("name"))[:60], sc.points(sc.mask(x, k), f"{k} '{x.get('name')}'", 5)) for x in (q.get(k) or [])[:5]]
            for k in ("stay_off", "leave_behind")}
    e = q.get("touch") or {}
    touch = {k: num(e.get(k), lo, hi, f"touch.{k}") for k, lo, hi in
             (("grip_n", 1, 20), ("max_n", 1, 20), ("friction", 0.1, 1.5))}
    touch.update({k: e.get(k) for k in ("width_mm", "load_n")})
    mid = 0.5 * (np.percentile(obj, 1, axis=0) + np.percentile(obj, 99, axis=0))
    if kind == "to_point":
        p = sc.at(t.get("point"), "trajectory.point") + sc.shift(t.get("shift_cm"), "trajectory.shift_cm")
        if contact == "fingertip":
            v = (p - mid) * [1, 1, 0]
            if np.linalg.norm(v) < 0.005:
                raise BeatError("the object's middle is already at that point")
            traj = dict(kind="line", d=v / np.linalg.norm(v), amount=float(np.linalg.norm(v)))
        else:
            ori = t.get("orient")
            end = np.array([0.0, 0.0, 1.0])
            toward = end
            if ori:
                end, toward = sc.at(ori.get("end"), "orient.end") - mid, sc.vec(ori.get("toward"), "orient.toward")
                if np.linalg.norm(end) < 0.005:
                    raise BeatError("orient.end lies at the object's middle")
            traj = dict(kind="to_point", point=p, enter=sc.vec(t.get("enter") or [0, 0, -1], "trajectory.enter"),
                        end_w=end / np.linalg.norm(end), toward=toward)
    elif kind == "line":
        traj = dict(kind="line", d=sc.vec(t.get("direction"), "trajectory.direction"), amount=num(t.get("cm"), 0.1, 80, "cm") / 100)
    else:
        ax = t.get("axis") or {}
        deg = num(t.get("deg"), -360, 360, "deg")
        a = sc.vec(ax.get("direction"), "axis.direction") * (1 if deg >= 0 else -1)
        traj = dict(kind="turn", axis=a, through=sc.at(ax.get("through"), "axis.through"), amount=np.radians(max(3.0, abs(deg))))
    return Beat(str(o.get("name") or (held.name if held else "object"))[:60], short(b), contact, obj, region, side["stay_off"],
                side["leave_behind"], touch, traj, "hold" if fin.get("hand") == "hold" else "open", b)


def short(b: dict) -> str:
    q, t = b.get("query") or {}, b.get("trajectory") or {}
    s = f"{q.get('contact')} on {(q.get('object') or {}).get('name')}"
    if q.get("region"):
        s += f" ({q['region'].get('name')}, box {q['region'].get('box')})"
    ax = t.get("axis") or {}
    s += {"to_point": f", to point {t.get('point')}" + (f" shifted {t['shift_cm']} cm" if any(t.get("shift_cm") or []) else "") + f" entering {t.get('enter')}" +
                      (f", its end at {t['orient'].get('end')} toward {t['orient'].get('toward')}" if t.get("orient") else ""),
          "line": f", line {t.get('direction')} {t.get('cm')} cm",
          "turn": f", turn {t.get('deg')} deg about {ax.get('direction')} through {ax.get('through')}"}.get(t.get("kind"), "")
    return s + f", then {(b.get('finish') or {}).get('hand')}"


@dataclass
class Budget:
    max_beats: int = 8
    max_brain_calls: int = 14


@dataclass
class Result:
    instruction: str
    steps: list[dict] = field(default_factory=list)
    stop_reason: str = ""
    declared_done: bool = False
    n_beats: int = 0
    n_brain_calls: int = 0
    score: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Episode:
    def __init__(self, sim, executor, sam, everything: Callable, draw: Callable, ask: Callable, instruction: str, table_z: float,
                 out_dir, budget: Budget | None = None):
        self.sim, self.ex, self.sam, self.everything, self.draw, self.ask = sim, executor, sam, everything, draw, ask
        self.task, self.table_z, self.out, self.budget = instruction, float(table_z), out_dir, budget or Budget()

    def picture(self, n: int):
        from PIL import Image
        o = load_obs(self.sim.call(dict(cmd="capture", tag=f"s{n:02d}")), self.table_z)
        p = self.out / f"s{n:02d}.jpg"
        Image.fromarray(o.rgb).save(p, quality=92)
        return o, p

    def run(self) -> Result:
        res, bud = Result(self.task), self.budget
        history, findings = [], []
        held, note, bad, n, scene, close = None, "", 0, 0, None, None
        obs, pic = self.picture(0)
        while True:
            if res.n_beats >= bud.max_beats or res.n_brain_calls >= bud.max_brain_calls or bad >= 3:
                res.stop_reason = "three unusable answers in a row" if bad >= 3 else "budget"
                break
            if scene is None:
                masks = self.everything(obs.rgb)
                sp = self.out / f"s{n:02d}_seg.jpg"
                self.draw(obs.rgb, masks).save(sp, quality=92)
                scene = Scene(obs, masks, self.sam)
            t = f"The task: {self.task}\nPicture size: {obs.rgb.shape[1]} x {obs.rgb.shape[0]} pixels\nIn the hand: {held.name if held else 'nothing'}\n"
            t += "History:\n" + "\n".join(f"{k + 1}. {h}" for k, h in enumerate(history)) if history else "History: nothing done yet."
            t += f"\nYour last answer could not be carried out: {note}" if note else ""
            t0 = time.time()
            a = self.ask("brain", BRAIN_SYSTEM, t, [pic, sp] + ([close] if close else []))
            res.n_brain_calls += 1
            plan = parse_json(a.get("text", ""))
            step = dict(n=n, plan=plan, raw=None if plan else a.get("text"), usd=a.get("usd"), brain_s=round(time.time() - t0, 1),
                        held=held.name if held else None)
            res.steps.append(step)
            if plan is None:
                note, bad = "it was not valid JSON", bad + 1
                continue
            beats = plan.get("beats") or []
            if plan.get("task_status") == "done" or not beats:
                res.declared_done, res.stop_reason = True, "brain says done"
                break
            try:
                beat = compile_beat(beats[0], scene, held)
            except (BeatError, AttributeError, TypeError, KeyError) as e:
                note, bad = str(e), bad + 1
                step["compile_error"] = note
                continue
            note, bad = "", 0
            self.sim.call(dict(cmd="set_caption", caption=f"beat {res.n_beats + 1}: {beat.text[:90]}"))
            r = self.ex.run(beat, obs, held, tag=f"{n:02d}")
            res.n_beats += 1
            held, n, scene, before = r.held, n + 1, None, pic
            step.update(exec_log=plain(r.log), outcome=dict(ok=r.ok, kind="success" if r.ok else "failed", detail=r.text))
            obs, pic = self.picture(n)
            close = r.close_up or close
            line = f"{beat.text} -> {'carried out' if r.ok else 'NOT carried out'}: {r.text}"
            if r.touched:
                q = (f"The task: {self.task}\nThe action: {beat.text}\nIts purpose: {beats[0].get('why')}\nExpected: "
                     f"{beats[0].get('expect')}\nMeasured: {'carried out' if r.ok else 'not carried out'}: {r.text}\n"
                     f"In the hand now: {held.name if held else 'nothing'}\nYour open findings so far: "
                     f"{'; '.join(findings) or 'none'}")
                v = parse_json(self.ask("inspector", INSPECT_SYSTEM, q, [before, pic] + ([r.close_up] if r.close_up else []))
                               .get("text", "")) or dict(reached=None, seen="(no usable answer)", task_done=False)
                step["verdict"] = v
                findings = [str(x) for x in v.get("open_findings") or []]
                line += f" | inspector: {'reached' if v.get('reached') else 'NOT reached'}. {v.get('seen', '')}"
                line += f" Moved by mistake: {', '.join(map(str, v['moved_by_mistake']))}." if v.get("moved_by_mistake") else ""
                line += f" Problem: {v['problem']}" if v.get("problem") else ""
                line += f" Still open: {'; '.join(findings)}." if findings else ""
                if v.get("task_done") and held is None:
                    res.declared_done, res.stop_reason = True, "inspector says done"
            history.append(line)
            step["line"] = line
            if res.declared_done:
                break
        res.steps.append(dict(n=n, history=history))
        return res


def plain(o):
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return np.round(o, 4).tolist() if o.size <= 64 else f"<array {o.shape}>"
    if isinstance(o, np.generic):
        return o.item()
    return o if isinstance(o, (str, int, float, bool)) or o is None else str(o)
