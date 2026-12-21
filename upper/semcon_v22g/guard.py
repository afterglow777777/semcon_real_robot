"""State, spatial references and completion checks. No simulator metadata."""

import re
import numpy as np
from .spatial import need


def norm(s):
    return re.sub(r"\b(the|a|an)\b|[\W_]+", " ", str(s).casefold()).strip().split()


def matches(a, b):
    return bool(norm(a)) and set(norm(a)) == set(norm(b))


# version_g: the Brain sometimes names motions outside its training vocabulary (e.g. pick_up, place).
# Map them onto the kinds the runtime executes; anything else is refused with a usable message.
PLACE = ("place_on", "place_inside", "insert")
EXECUTABLE = "place_on, place_inside, insert, push, pull, slide, wipe, lift, turn, open, close"
_ALIASES = {
    "place_on": "place_on", "place_inside": "place_inside", "insert": "insert",
    "push": "push", "pull": "pull", "slide": "slide", "wipe": "wipe", "drag": "pull",
    "lift": "lift", "pick_up": "lift", "pickup": "lift", "pick": "lift", "grasp": "lift",
    "grab": "lift", "take": "lift", "raise": "lift",
    "turn": "turn", "rotate": "turn", "twist": "turn",
    "open": "open", "close": "close",
}
_GENERIC_PLACE = {"place", "put", "set", "drop", "move", "transfer", "carry", "stack"}
_INSIDE_WORDS = {"compartment", "slot", "opening", "interior", "inside", "into"}


def canonical(kind, destination="", relation=""):
    k = re.sub(r"[^a-z]+", "_", str(kind or "").lower()).strip("_")
    if k in _ALIASES:
        return _ALIASES[k]
    if k in _GENERIC_PLACE or k.startswith(("put_", "place_")):
        inside = (
            str(relation or "").lower() in ("inside", "in", "into")
            or set(norm(destination)) & _INSIDE_WORDS
            or k.endswith(("_in", "_inside", "_into"))
        )
        return "place_inside" if inside else "place_on"
    return None


def beat_kind(b):
    m = b.get("motion") or {}
    rel = (b.get("expected_visual_state") or {}).get("relation", "")
    return canonical(m.get("kind"), m.get("destination") or "", rel)


_ID = re.compile(r"^\s*(?:id)?\s*#?\s*(\d+)\s*$", re.I)
_NONE = {"", "null", "none", "n/a", "na", "not visible", "unknown", "missing"}


def ref_value(v):
    """version_g: gallery references as the model writes them ("ID 4", "4", [4], 4.0, "none")."""
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in _NONE:
            return None
        m = _ID.match(s)
        return int(m[1]) if m else v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list) and len(v) == 1:
        return ref_value(v[0])
    return v


def normalize_item(item):
    if not isinstance(item, dict):
        return item
    for k in ("source", "target", "id"):
        if k in item:
            item[k] = ref_value(item[k])
    if isinstance(item.get("constraints"), dict):
        item["constraints"] = {k: ref_value(v) for k, v in item["constraints"].items()}
    return item


def validate(plan, held):
    bs = plan.get("beats")
    need(isinstance(bs, list), "missing beats")
    if plan.get("task_status") == "done":
        need(not bs and not held, "done requires empty hand and no beats")
        return []
    need(plan.get("task_status") == "in_progress" and 1 <= len(bs) <= 5, "empty/invalid plan")
    take = bs[:2] if len(bs) > 1 and bs[1].get("contact") == "keep" else bs[:1]
    for b in take:
        need(
            b.get("arm", "single") == "single" and isinstance(b.get("object"), str)
            and b["object"].strip() and b.get("motion", {}).get("kind"),
            "invalid beat",
        )
        need(
            beat_kind(b) is not None,
            f"Motion '{b['motion']['kind']}' cannot be executed by this arm. Use one of: {EXECUTABLE}.",
        )
        c = b.get("contact")
        need(c in ("keep", "two_finger", "fingertip"), "invalid contact")
        if held:
            need(
                c == "keep" and matches(b["object"], held),
                f"Hand holds {held}. Use keep on that object only.",
            )
        else:
            need(c != "keep", "Hand empty. Object may have slipped. Reacquire visually, no keep.")
        need(b["finish"]["hand"] in ("open", "hold"), "invalid finish")
        need(c != "fingertip" or b["finish"]["hand"] == "open", "fingertip cannot hold an object")
        need(beat_kind(b) != "lift" or b["finish"]["hand"] == "hold", "lift must end with hold")
        need(c != "fingertip" or beat_kind(b) not in PLACE, "a placement requires a grasp")
        held = b["object"] if b["finish"]["hand"] == "hold" else None
    return take


def query(b, task):
    m = b["motion"]
    q = dict(
        move_object=b["object"],
        grasp_part=b.get("region"),
        contact=b["contact"],
        motion_kind=beat_kind(b) or m["kind"],
        motion_raw=m["kind"],
        destination=m.get("destination") or "",
        direction_hint=m.get("direction_hint"),
        until=b.get("until") or "",
        expected=dict(b.get("expected_visual_state") or {}),
    )
    q["expected"].setdefault("object", b["object"])
    q["expected"].setdefault("reference", q["destination"])
    q["expected"].setdefault("relation", q["motion_kind"])
    if q["motion_kind"] in PLACE:
        need(q["destination"].strip(), "placement needs a destination")
    q["constraints"] = {}
    for k, prefix in [("stay_off", "s"), ("leave_behind", "l")]:
        names = b.get(k) or []
        need(
            isinstance(names, list)
            and len(names) <= 5
            and all(isinstance(x, str) and x.strip() for x in names),
            "invalid " + k,
        )
        for i, name in enumerate(names):
            q["constraints"][prefix + str(i)] = name
    # A relative goal belongs to this effect. Source descriptions and other beats are unrelated.
    if q["motion_kind"] == "place_on":
        relation = "_".join(norm(q["expected"].get("relation", "")))
        match = re.search(r"\b(right of|left of|in front of|behind)\s+(?:the )?(.+?)\s*$",
                          q["destination"], re.I)
        if match:
            relation = match[1].lower().replace(" ", "_")
            q["anchor"] = match[2].strip()
        elif relation in ("left_of", "right_of", "in_front_of", "behind"):
            q["anchor"] = q["expected"].get("reference")
            need(isinstance(q["anchor"], str) and q["anchor"].strip(), "missing placement reference")
        if q.get("anchor"):
            q["relation"] = relation
            q["expected"].update(relation=relation, reference=q["anchor"])
    return q


def completion(held, pending, records, verdict):
    return bool(
        records
        and not held
        and not pending
        and all(r["verified"] for r in records)
        and verdict
        and verdict.get("reached") is True
        and verdict.get("task_done") is True
        and verdict.get("open_findings") == []
        and verdict.get("moved_by_mistake") == []
        and not verdict.get("problem")
        and verdict.get("_valid", True) is True
    )


def motion_check(prev, cur, box):
    if not box:
        return None
    x, y, X, Y = box
    sl = np.s_[y:Y, x:X]
    ok = prev.valid[sl] & cur.valid[sl]
    if ok.sum() < 30:
        return None
    delta = np.abs(prev.depth[sl] - cur.depth[sl])
    return round(float((delta[ok] > 0.008).mean()), 4)


def occupancy(o, zone):
    """Metric, fixed-view support check. A changed area alone cannot certify identity."""
    if not zone:
        return None
    x, y, z, r = zone
    p = o.Pw
    good = o.valid & ((p[:, :, 0] - x) ** 2 + (p[:, :, 1] - y) ** 2 < r * r) & (p[:, :, 2] > z + 0.010)
    if o.self_mask is not None:
        good &= ~o.self_mask
    return int(good.sum())


def evidence(before, after, query, planned, verdict, rec):
    q = planned["query"]
    delta = motion_check(before, after, q["object"].get("box"))
    zone = rec.get("zone")
    c0, c1 = occupancy(before, zone), occupancy(after, zone)
    trace = dict(changed_fraction=delta, zone_before=c0, zone_after=c1)
    problem = ""
    if zone and (c1 < 25 or c1 - c0 < 15):
        problem = "No new visible object above the intended support. Recheck placement."
    elif delta is not None and delta < 0.012 and query["motion_kind"] not in ("turn", "rotate"):
        problem = "Source did not visibly move. Recheck identity and contact."
    # Recheck a slipped placement against measured support edges.
    bounds = rec.get("support_bounds")
    if bounds and zone and not problem:
        xy = after.Pw[:, :, :2]
        close = np.sum((xy - np.asarray(zone[:2])) ** 2, axis=2) < (1.6 * zone[3]) ** 2
        top = after.valid & close & (after.Pw[:, :, 2] > zone[2] + 0.025)
        if top.sum() > 40:
            center = np.median(xy[top], axis=0)
            clearance = float(np.min(np.minimum(center - bounds[0], bounds[1] - center)))
            trace["support_edge_margin_m"] = round(clearance, 4)
            if clearance < 0.40 * zone[3]:
                problem = "Placed object too close to support edge. Reacquire before declaring completion."
    if not verdict or verdict.get("reached") is not True or verdict.get("moved_by_mistake"):
        problem = problem or "Inspector did not confirm the intended relation."
    trace["reason"] = problem
    return trace
