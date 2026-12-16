"""Contact Beat (SemCon v1, interface 1.0): the brain's only output.

A beat is one complete contact unit: establish contact, use it, end it (or keep it for the next beat). The brain
emits a chunk = task status + the whole remaining contact chain; the executor runs only the head beat.

Every field below has a consumer listed in FIELD_CONSUMERS; tests/semcon_v1/test_beat.py fails if a schema field has no
consumer or a consumer names a field that is not in the schema (design principle: minimal interface, every field
is consumed).

Direction words are camera-view words (left/right = image left/right, forward = away from the camera), mapped to
the world by perception.view_dirs, exactly as in v0.4.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

SCHEMA_VERSION = "1.0"

DIR_WORDS = ("left", "right", "forward", "backward", "up", "down")
APPROACH = ("from_above", "from_side", "any")
TOPOLOGY = ("grasp", "push", "press", "keep")
MATERIAL = ("ceramic", "glass", "metal", "plastic", "wood", "paper", "fabric", "rubber", "food", "unknown")
FRICTION = ("low", "medium", "high", "unknown")
FRAGILITY = ("rigid", "moderate", "fragile")
TACTILE_GOAL = ("stable_hold", "sliding_contact", "stop_on_resistance")
MOTION = ("place", "push", "pull", "press", "lift", "release")
RELATION = ("in", "on", "beside")
ENTRY = ("from_above", "horizontal_forward", "horizontal_backward", "horizontal_left", "horizontal_right", "any")
HOLDING = ("keep_upright", "axis_along_entry", "any")
DISTANCE = ("small", "medium", "large")
TERMINATE = ("seated", "displacement_reached", "resistance_rise", "none")
POSTCONDITION = ("holding", "placed_in_region", "displaced", "pressed", "contact_released")
DEP_EVENT = ("stable_hold", "beat_done")
CLEARANCE = ("normal", "high")
TASK_STATUS = ("in_progress", "done")
ARMS = ("hand_a", "hand_b")

DISTANCE_M = {"small": 0.05, "medium": 0.12, "large": 0.25}

_BBOX = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1000}, "minItems": 4, "maxItems": 4}


def _enum(values) -> dict:
    return {"type": "string", "enum": list(values)}


SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "semcon_v1.contact_beat_chunk",
    "title": "SemCon v1 ContactBeatChunk",
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "task_status", "beats"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "task_status": _enum(TASK_STATUS),
        "beats": {"type": "array", "maxItems": 8, "items": {"$ref": "#/$defs/beat"}},
    },
    "$defs": {
        "beat": {
            "type": "object",
            "additionalProperties": False,
            "required": ["beat_id", "arm", "intent", "pre_contact", "contacting", "post_contact", "postcondition"],
            "properties": {
                "beat_id": {"type": "integer", "minimum": 0},
                "arm": _enum(ARMS),
                "depends_on": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["beat_id", "event"],
                        "properties": {"beat_id": {"type": "integer", "minimum": 0}, "event": _enum(DEP_EVENT)},
                    },
                },
                "intent": {"type": "string", "minLength": 1, "maxLength": 160},
                "pre_contact": {"$ref": "#/$defs/pre_contact"},
                "contacting": {"$ref": "#/$defs/contacting"},
                "post_contact": {"$ref": "#/$defs/post_contact"},
                "postcondition": _enum(POSTCONDITION),
            },
        },
        "pre_contact": {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_object", "bbox_2d", "contact_part", "approach"],
            "properties": {
                "target_object": {"type": "string", "minLength": 1, "maxLength": 80},
                "bbox_2d": _BBOX,
                "contact_part": {"type": "string", "minLength": 1, "maxLength": 60},
                "keep_clear": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["part", "bbox_2d"],
                        "properties": {"part": {"type": "string", "minLength": 1, "maxLength": 60}, "bbox_2d": _BBOX},
                    },
                },
                "approach": _enum(APPROACH),
                "transport": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "clearance": _enum(CLEARANCE),
                        "avoid": {"type": "array", "maxItems": 3, "items": _BBOX},
                    },
                },
            },
        },
        "contacting": {
            "type": "object",
            "additionalProperties": False,
            "required": ["topology", "tactile_goal"],
            "properties": {
                "topology": _enum(TOPOLOGY),
                "physical": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["mass_g", "material", "fragility"],
                    "properties": {
                        "mass_g": {"type": "array", "items": {"type": "number", "minimum": 1, "maximum": 20000},
                                   "minItems": 2, "maxItems": 2},
                        "material": _enum(MATERIAL),
                        "friction": _enum(FRICTION),
                        "fragility": _enum(FRAGILITY),
                        "contains_liquid": {"type": "boolean"},
                        "offset_com": {"type": "boolean"},
                    },
                },
                "tactile_goal": _enum(TACTILE_GOAL),
            },
        },
        "post_contact": {
            "type": "object",
            "additionalProperties": False,
            "required": ["motion"],
            "properties": {
                "motion": _enum(MOTION),
                "target": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["bbox_2d", "relation"],
                    "properties": {"bbox_2d": _BBOX, "relation": _enum(RELATION),
                                   "region": {"type": "string", "maxLength": 80}},
                },
                "entry": _enum(ENTRY),
                "holding": _enum(HOLDING),
                "direction": _enum(DIR_WORDS),
                "distance": _enum(DISTANCE),
                "terminate": _enum(TERMINATE),
            },
        },
    },
}

# field path -> (consuming module, what it does with the field, what it returns on failure)
FIELD_CONSUMERS: dict[str, tuple[str, str, str]] = {
    "schema_version": ("beat.validate", "rejects chunks of another version", "invalid_plan"),
    "task_status": ("runner", "done ends the episode (deploy termination is the brain's call)", "-"),
    "beats": ("runner", "head beat is executed, the rest feed the lookahead check and the fast path", "-"),
    "beats[].beat_id": ("runner/events", "keys events and dependencies", "invalid_plan on duplicates"),
    "beats[].arm": ("runner", "selects the track; single-arm runs reject hand_b", "invalid_plan"),
    "beats[].depends_on": ("runner (dual-arm)", "event-synchronised start; single-arm requires empty", "invalid_plan"),
    "beats[].depends_on[].beat_id": ("runner (dual-arm)", "beat whose event gates this beat", "invalid_plan"),
    "beats[].depends_on[].event": ("runner (dual-arm)", "which event of that beat gates this beat", "invalid_plan"),
    "beats[].intent": ("events/history", "names the beat in the history shown to the brain and in logs", "-"),
    "beats[].pre_contact": ("executor", "phase 1: ground the contact and reach it", "-"),
    "beats[].contacting": ("executor", "phase 2: establish and regulate the contact", "-"),
    "beats[].post_contact": ("executor", "phase 3: use the contact, then end or keep it", "-"),
    "beats[].pre_contact.target_object": ("runner.lookahead / physics check / history",
                                          "same-object checks across beats; names held object", "-"),
    "beats[].pre_contact.bbox_2d": ("perception.Grounder", "SAM 2 box prompt -> object cloud",
                                    "grounding_failed"),
    "beats[].pre_contact.contact_part": ("perception.part_points", "keeps only part points; TaskGeo pads must lie on them",
                                         "unsatisfiable"),
    "beats[].pre_contact.keep_clear": ("constraints.keep_clear_ok", "rejects candidates whose fingers/body come near",
                                       "unsatisfiable"),
    "beats[].pre_contact.keep_clear[].part": ("events/history", "names the region in rejection reasons", "-"),
    "beats[].pre_contact.keep_clear[].bbox_2d": ("perception.Grounder", "SAM 2 box -> region cloud for the filter",
                                                 "grounding_failed"),
    "beats[].pre_contact.approach": ("constraints.approach_ok", "filters candidates by gripper approach axis",
                                     "unsatisfiable"),
    "beats[].pre_contact.transport": ("executor", "transport options for reaching the contact", "-"),
    "beats[].pre_contact.transport.clearance": ("executor", "high = lift to the transit height before planning", "-"),
    "beats[].pre_contact.transport.avoid": ("executor", "SAM regions added to the planner as inflated obstacles",
                                            "plan_failed"),
    "beats[].contacting.topology": ("executor", "grasp = TaskGeo pads; push/press = TaskGeo fingertip; keep = reuse hold",
                                    "invalid_plan"),
    "beats[].contacting.physical": ("physics.grip_plan", "initial grip force, force cap, transport limits", "-"),
    "beats[].contacting.physical.mass_g": ("physics.grip_plan / physics.check", "initial force; compared with measured load",
                                           "physics_mismatch"),
    "beats[].contacting.physical.material": ("physics.grip_plan", "initial friction coefficient", "-"),
    "beats[].contacting.physical.friction": ("physics.grip_plan", "overrides the material friction prior", "-"),
    "beats[].contacting.physical.fragility": ("physics.grip_plan", "grip force cap", "-"),
    "beats[].contacting.physical.contains_liquid": ("physics.grip_plan", "lower acceleration limit, keep upright", "-"),
    "beats[].contacting.physical.offset_com": ("constraints.rank_by_com", "prefers contacts near the cloud centroid", "-"),
    "beats[].contacting.tactile_goal": ("executor / System 0", "closed-loop mode and stop condition", "-"),
    "beats[].post_contact.motion": ("executor", "selects the post-contact primitive", "invalid_plan"),
    "beats[].post_contact.target": ("executor", "place target", "-"),
    "beats[].post_contact.target.bbox_2d": ("perception.place_target", "receptacle / region cloud -> goal xy and height",
                                            "grounding_failed"),
    "beats[].post_contact.target.relation": ("perception.place_target / verify", "in: cavity interior; on: top surface; "
                                             "beside: free table next to the box", "not_reached"),
    "beats[].post_contact.target.region": ("events/history", "names the region in history and logs", "-"),
    "beats[].post_contact.entry": ("executor.place / lookahead", "place approach direction; checked before grasping",
                                   "unsatisfiable"),
    "beats[].post_contact.holding": ("executor.place / lookahead", "held-object orientation while carrying and placing",
                                     "unsatisfiable"),
    "beats[].post_contact.direction": ("executor.push", "push / pull / lift direction", "invalid_plan"),
    "beats[].post_contact.distance": ("executor.push", "push / pull / lift travel", "-"),
    "beats[].post_contact.terminate": ("System 0 / verify", "stop condition and its post-condition test", "stuck"),
    "beats[].postcondition": ("verify", "which verified post-condition decides success", "not_reached"),
}


def schema_leaf_paths(node: dict | None = None, prefix: str = "") -> set[str]:
    """Every field path in SCHEMA (objects and leaves), in FIELD_CONSUMERS notation."""
    defs = SCHEMA["$defs"]
    node = SCHEMA if node is None else node
    out: set[str] = set()
    if "$ref" in node:
        node = defs[node["$ref"].split("/")[-1]]
    if node.get("type") == "object":
        for k, v in (node.get("properties") or {}).items():
            p = f"{prefix}.{k}" if prefix else k
            out.add(p)
            out |= schema_leaf_paths(v, p)
    elif node.get("type") == "array" and isinstance(node.get("items"), dict):
        it = node["items"]
        if "$ref" in it or it.get("type") == "object":
            out |= schema_leaf_paths(it, prefix + "[]")
    return out


# ---------------------------------------------------------------------------------------------- parsing
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_output(raw: str) -> tuple[str, dict | None, str | None, tuple[int, int] | None]:
    """(think, json object, error, (start, end) char span of the JSON text inside raw)."""
    raw = raw or ""
    m = THINK_RE.search(raw)
    think = m.group(1).strip() if m else ""
    off = m.end() if m else 0
    body = raw[off:]
    f = FENCE_RE.search(body)
    if f:
        a, b = off + f.start(1), off + f.end(1)
        if not m and body[:f.start()].strip():
            think = body[:f.start()].strip()          # analysis written without <think> tags
    else:
        i0, i1 = body.find("{"), body.rfind("}")
        if i0 < 0 or i1 <= i0:
            return think, None, "no JSON object found", None
        a, b = off + i0, off + i1 + 1
    text = raw[a:b]
    # trim whitespace but keep the span exact
    lead = len(text) - len(text.lstrip())
    trail = len(text) - len(text.rstrip())
    a, b = a + lead, b - trail
    try:
        obj = json.loads(raw[a:b])
    except Exception as e:  # noqa: BLE001
        return think, None, f"JSON parse error: {e}", (a, b)
    if not isinstance(obj, dict):
        return think, None, "root JSON is not an object", (a, b)
    return think, obj, None, (a, b)


_SYN = {
    "approach": {"top": "from_above", "above": "from_above", "from_top": "from_above", "side": "from_side",
                 "front": "from_side", "from_front": "from_side", "horizontal": "from_side"},
    "entry": {"down": "from_above", "top": "from_above", "from_top": "from_above", "forward": "horizontal_forward",
              "backward": "horizontal_backward", "left": "horizontal_left", "right": "horizontal_right"},
    "relation": {"inside": "in", "into": "in", "nested_in": "in", "on_top": "on", "onto": "on", "next_to": "beside"},
    "topology": {"opposing": "grasp", "pinch": "grasp", "unilateral": "push"},
}


def normalize(chunk: Any) -> dict:
    """Canonical spelling only: lower-case enums, known synonyms, sequential beat ids, default arm.

    It never invents semantic content (no bbox, no part, no target is filled in)."""
    c = copy.deepcopy(chunk) if isinstance(chunk, dict) else {}
    c["schema_version"] = SCHEMA_VERSION if str(c.get("schema_version", SCHEMA_VERSION)) in ("1.0", "1", "v1", "v1.0") else c.get("schema_version")
    st = str(c.get("task_status", "in_progress")).strip().lower()
    c["task_status"] = {"completed": "done", "complete": "done", "finished": "done"}.get(st, st)
    beats = c.get("beats") if isinstance(c.get("beats"), list) else []
    out = []
    for i, b in enumerate(beats):
        if not isinstance(b, dict):
            out.append(b)
            continue
        b = dict(b)
        b.setdefault("beat_id", i)
        b.setdefault("arm", "hand_a")
        for sec, key in (("pre_contact", "approach"), ("post_contact", "entry"), ("contacting", "topology")):
            s = b.get(sec)
            if isinstance(s, dict) and isinstance(s.get(key), str):
                v = s[key].strip().lower()
                s[key] = _SYN[key].get(v, v)
        pc = b.get("post_contact")
        if isinstance(pc, dict) and isinstance(pc.get("target"), dict) and isinstance(pc["target"].get("relation"), str):
            v = pc["target"]["relation"].strip().lower()
            pc["target"]["relation"] = _SYN["relation"].get(v, v)
        for sec in ("pre_contact", "contacting", "post_contact"):
            s = b.get(sec)
            if isinstance(s, dict):
                for k, v in list(s.items()):
                    if isinstance(v, str) and k not in ("target_object", "contact_part"):
                        s[k] = v.strip().lower() if k != "region" else v
        if isinstance(b.get("postcondition"), str):
            b["postcondition"] = b["postcondition"].strip().lower()
        out.append(b)
    c["beats"] = out
    return c


# ---------------------------------------------------------------------------------------------- validation
_VALIDATOR = None


def _validator():
    global _VALIDATOR
    if _VALIDATOR is None:
        from jsonschema import Draft202012Validator
        _VALIDATOR = Draft202012Validator(SCHEMA)
    return _VALIDATOR


def _bbox_ok(bb) -> bool:
    return isinstance(bb, list) and len(bb) == 4 and bb[2] - bb[0] >= 4 and bb[3] - bb[1] >= 4


EXPECTED_POSTCONDITION = {
    "place": ("placed_in_region",),
    "push": ("displaced",),
    "pull": ("displaced",),
    "press": ("pressed",),
    "lift": ("holding",),
    "release": ("contact_released",),
}


def validate(chunk: dict, *, robot: str = "single_arm", held_object: str | None = None) -> tuple[bool, list[str]]:
    """JSON Schema + semantic rules. Returns (ok, errors). Errors are short and go into the brain's history."""
    errs = [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"[:200]
            for e in sorted(_validator().iter_errors(chunk), key=lambda e: list(e.absolute_path))]
    if errs:
        return False, errs[:8]
    beats = chunk["beats"]
    if chunk["task_status"] == "done" and beats:
        errs.append("task_status=done must have no beats")
    if chunk["task_status"] == "in_progress" and not beats:
        errs.append("task_status=in_progress needs at least one beat")
    ids = [b["beat_id"] for b in beats]
    if len(set(ids)) != len(ids):
        errs.append("duplicate beat_id")
    holding = held_object
    for b in beats:
        tag = f"beat {b['beat_id']}"
        pre, con, post = b["pre_contact"], b["contacting"], b["post_contact"]
        if robot == "single_arm":
            if b["arm"] != "hand_a":
                errs.append(f"{tag}: single-arm robot only has hand_a")
            if b.get("depends_on"):
                errs.append(f"{tag}: depends_on is for dual-arm only")
        else:
            for d in b.get("depends_on") or []:
                if d["beat_id"] not in ids or d["beat_id"] == b["beat_id"]:
                    errs.append(f"{tag}: depends_on names an unknown beat")
        if not _bbox_ok(pre["bbox_2d"]):
            errs.append(f"{tag}: pre_contact.bbox_2d must have x1<x2 and y1<y2")
        for kc in pre.get("keep_clear") or []:
            if not _bbox_ok(kc["bbox_2d"]):
                errs.append(f"{tag}: keep_clear bbox must have x1<x2 and y1<y2")
        topo, motion = con["topology"], post["motion"]
        if topo in ("grasp", "push", "press") and "physical" not in con:
            errs.append(f"{tag}: contacting.physical is required for topology {topo}")
        if "physical" in con:
            lo, hi = con["physical"]["mass_g"]
            if lo > hi:
                errs.append(f"{tag}: mass_g must be [low, high]")
        if topo == "keep":
            if holding is None or holding.lower() != pre["target_object"].lower():
                errs.append(f"{tag}: topology keep needs the target object to be held from the previous beat")
        elif holding is not None:
            errs.append(f"{tag}: hand is still holding '{holding}'; release or keep it first")
        if motion == "place":
            if "target" not in post:
                errs.append(f"{tag}: place needs post_contact.target")
            elif not _bbox_ok(post["target"]["bbox_2d"]):
                errs.append(f"{tag}: post_contact.target.bbox_2d must have x1<x2 and y1<y2")
            if topo not in ("grasp", "keep"):
                errs.append(f"{tag}: place needs a grasp (or a kept grasp)")
        if motion in ("push", "pull") and "direction" not in post:
            errs.append(f"{tag}: {motion} needs post_contact.direction")
        if motion in ("lift", "release") and topo not in ("grasp", "keep"):
            errs.append(f"{tag}: {motion} needs a grasp")
        if motion == "pull" and topo not in ("grasp", "keep"):
            errs.append(f"{tag}: pull needs a grasp")
        if b["postcondition"] not in EXPECTED_POSTCONDITION[motion]:
            errs.append(f"{tag}: postcondition for {motion} must be {EXPECTED_POSTCONDITION[motion][0]}")
        holding = pre["target_object"] if b["postcondition"] == "holding" else None
    return (not errs), errs[:8]


def parse_and_validate(raw: str, *, robot: str = "single_arm", held_object: str | None = None):
    """raw model text -> dict(think, chunk|None, errors, json_span)."""
    think, obj, perr, span = parse_output(raw)
    if obj is None:
        return dict(think=think, chunk=None, errors=[perr], json_span=span)
    chunk = normalize(obj)
    ok, errs = validate(chunk, robot=robot, held_object=held_object)
    return dict(think=think, chunk=chunk if ok else None, raw_chunk=chunk, errors=errs, json_span=span)


def dumps(chunk: dict) -> str:
    """Canonical compact serialization used for training targets (the form the brain should emit)."""
    return json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))


def write_schema(path) -> None:
    from pathlib import Path
    Path(path).write_text(json.dumps(SCHEMA, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------- JSON value spans
class _SpanParser:
    """Minimal JSON parser that records the character span of every value by path (for RL token masks)."""

    def __init__(self, text: str):
        self.s, self.i, self.spans = text, 0, {}

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def value(self, path: tuple):
        self.ws()
        a = self.i
        ch = self.s[self.i]
        if ch == "{":
            self.i += 1
            self.ws()
            if self.s[self.i] == "}":
                self.i += 1
            else:
                while True:
                    self.ws()
                    k = self.string()
                    self.ws()
                    assert self.s[self.i] == ":"
                    self.i += 1
                    self.value(path + (k,))
                    self.ws()
                    if self.s[self.i] == ",":
                        self.i += 1
                        continue
                    assert self.s[self.i] == "}"
                    self.i += 1
                    break
        elif ch == "[":
            self.i += 1
            self.ws()
            if self.s[self.i] == "]":
                self.i += 1
            else:
                n = 0
                while True:
                    self.value(path + (n,))
                    n += 1
                    self.ws()
                    if self.s[self.i] == ",":
                        self.i += 1
                        continue
                    assert self.s[self.i] == "]"
                    self.i += 1
                    break
        elif ch == '"':
            self.string()
        else:
            m = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?|true|false|null").match(self.s, self.i)
            assert m, f"bad token at {self.i}"
            self.i = m.end()
        self.spans[path] = (a, self.i)

    def string(self) -> str:
        assert self.s[self.i] == '"'
        j = self.i + 1
        while True:
            if self.s[j] == "\\":
                j += 2
                continue
            if self.s[j] == '"':
                break
            j += 1
        out = json.loads(self.s[self.i:j + 1])
        self.i = j + 1
        return out


def json_value_spans(text: str) -> dict[tuple, tuple[int, int]]:
    """{path tuple: (start, end)} for every value in a JSON text; path () is the whole document."""
    p = _SpanParser(text)
    p.value(())
    return p.spans


# Fields of not-yet-executed beats that constrain the head beat (they enter the RL gradient; see design doc).
LOOKAHEAD_FIELDS = (
    ("pre_contact", "target_object"),
    ("pre_contact", "bbox_2d"),
    ("pre_contact", "approach"),
    ("post_contact", "target"),
    ("post_contact", "entry"),
    ("post_contact", "holding"),
)


def gradient_spans(json_text: str, chunk: dict) -> list[tuple[int, int]]:
    """Char spans of the chunk text that carry RL gradient: task_status, the whole head beat, and only the
    LOOKAHEAD_FIELDS of later beats."""
    spans = json_value_spans(json_text)
    out = []
    if ("task_status",) in spans:
        out.append(spans[("task_status",)])
    for i, _ in enumerate(chunk.get("beats") or []):
        if i == 0:
            if ("beats", 0) in spans:
                out.append(spans[("beats", 0)])
            continue
        for sec, key in LOOKAHEAD_FIELDS:
            p = ("beats", i, sec, key)
            if p in spans:
                out.append(spans[p])
    return out
