"""Schedule actions by arm and observation. A phase is an indivisible unit of dispatch."""
from collections import defaultdict
from copy import deepcopy

import numpy as np

from .guard import validate
from .spatial import need

ARMS = ("left", "right")

GEMINI = """Plan the remaining manipulation as contact beats. You assign the arms and timing.
Use the fixed overview for directions. An optional second wrist view is supporting evidence only.
Return one JSON object with task_status "in_progress" and beats in execution order (at most 10).
Each beat has this schema:
{"phase":1,"arm":"left","coordination":"independent","object":"unique descriptive name",
"region":null,"contact":"two_finger","stay_off":[],"leave_behind":[],
"motion":{"kind":"place_on","destination":"support name","direction_hint":null},
"finish":{"hand":"open"},"expected_visual_state":{"object":"same name","relation":"place_on",
"reference":"support name","released":true},"until":"observable effect"}
Use English descriptions, never image coordinates or motor commands. Keep object names stable.
Choose left or right. Use preferred_arm when either is suitable. If both are required, plan BOTH
even when the current execution backend only has one arm. Never silently substitute one arm.
Phase numbers start at 1. Actions in the same phase require simultaneous execution. Omitted arms
wait, preserving actual grip. At most one action per arm per phase. Use coordination "coupled" on
both for mechanically linked actions and specify distinct contact regions. Otherwise "independent".
Reobserve before the next phase. A continuous grasp-carry-release is ONE action per arm.
Use two_finger to grasp, fingertip to push, keep ONLY with the same object already held by that arm.
If finish.hand is hold, the next action on that arm must keep. Use open to release.
Allowed motion.kind: place_on, place_inside, insert, push, pull, slide, wipe, lift, turn, open, close.
Lift ends with hold. For relative placements use place_on and specify left_of, right_of, in_front_of
or behind in expected_visual_state.relation and name the reference. Set region to null unless a
particular contact part is required. Keep safety constraints across replans. Return
{"task_status":"done","beats":[]} only with evidence for all effects and both hands empty."""


def schedule(semantic, preferred, hands):
    """Validate the entire hand-state trajectory, including arms waiting across phases."""
    need(preferred in ARMS, "unknown preferred arm")
    beats = semantic.get("beats")
    need(isinstance(beats, list), "missing beats")
    state = dict(hands)
    need(set(state) == set(ARMS), "missing hand state")
    if semantic.get("task_status") == "done":
        need(not beats and not any(state.values()), "done requires empty hands and no beats")
        return []
    need(semantic.get("task_status") == "in_progress" and 1 <= len(beats) <= 10, "invalid schedule")
    phases = []
    for raw in beats:
        b = deepcopy(raw)
        arm = b.get("arm", "single")
        arm = preferred if arm == "single" else arm
        phase = b.get("phase", len(phases) + 1)
        mode = b.get("coordination", "independent")
        need(arm in ARMS and mode in ("coupled", "independent"), "unknown arm or coordination mode")
        need(type(phase) is int and phase >= 1 and phase in (len(phases), len(phases) + 1),
             "phases must be consecutive and ordered")
        if phase > len(phases):
            phases.append(dict(phase=phase, coordination=mode, actions={}, before=dict(state)))
        current = phases[-1]
        need(current["coordination"] == mode and arm not in current["actions"], "conflicting arm schedule")
        validate(dict(task_status="in_progress", beats=[dict(b, arm="single")]), state[arm])
        b.update(arm=arm, phase=phase, coordination=mode)
        current["actions"][arm] = b
        state[arm] = b["object"] if b["finish"]["hand"] == "hold" else None
        current["after"] = dict(state)
    for phase in phases:
        if phase["coordination"] == "coupled":
            need(len(phase["actions"]) == 2, "coupled action needs both arms")
    return phases


def verify_pair(phase, compiled):
    """Reject incompatible resource claims before submitting a joint path for validation."""
    need(set(compiled) == set(phase["actions"]), "partial phase")
    if len(compiled) < 2:
        return
    left, right = (compiled[k] for k in ARMS)
    from scipy.spatial import cKDTree

    def overlap(a, b):
        need(a is not None and b is not None and len(a) and len(b), "missing contact geometry")
        if len(a) > len(b):
            a, b = b, a
        return np.mean(cKDTree(b).query(a)[0] < 0.002) > 0.5

    if phase["coordination"] == "independent":
        need(not overlap(left.obj, right.obj), "two independent actions claim the same instance")
    elif left.region is not None and right.region is not None:
        need(not overlap(left.region, right.region), "coupled actions need distinct contact regions")


class Protections:
    """Monotone constraints across retries of the current action. Re-ground names on each frame."""

    def __init__(self):
        self.names = defaultdict(dict)

    def apply(self, first):
        for arm, beat in first["actions"].items():
            for field in ("leave_behind", "stay_off"):
                labels = beat.get(field) or []
                need(isinstance(labels, list) and all(isinstance(n, str) and n.strip() for n in labels),
                     "invalid protection list")
                known = self.names[arm, field]
                for name in labels:
                    known.setdefault(name.strip().casefold(), name)
                beat[field] = list(known.values())


def confirms(held, expected):
    return held is None if expected is None else getattr(held, "name", None) == expected


def dispatch(backend, phase, compiled, frame_id):
    """Require one validation token for the complete phase and the exact starting observation.

    Both arms are owned by one controller. No per-arm fallback when a backend cannot
    resolve collisions, synchronize the plan, or account for one arm's held object.
    """
    verify_pair(phase, compiled)
    need(set(phase["actions"]) <= set(backend.arms), "arm unavailable")
    ticket = backend.prepare_phase(phase, compiled, frame_id)
    need(ticket.frame_id == frame_id and set(ticket.arms) == set(compiled), "stale or partial trajectory")
    need(ticket.paths_verified is True and ticket.interarm_verified is True, "unverified joint paths")
    if phase["coordination"] == "coupled":
        need(ticket.coupling_verified is True, "unverified coupled motion")
    try:
        receipts = backend.execute_phase(ticket)
        need(set(receipts) == set(compiled), "incomplete arm feedback")
        for arm, receipt in receipts.items():
            need(receipt.ok is True and confirms(receipt.held, phase["after"][arm]),
                 f"{arm} did not confirm the planned hand state")
        return receipts
    except BaseException:
        backend.stop_all()
        raise
