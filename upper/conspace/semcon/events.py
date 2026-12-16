"""Verified events: the only feedback the brain gets from the executor.

Design doc: results are written back as discrete events — success, slip, no contact, stuck, constraint
unsatisfiable, not reached — plus planning-level events (plan failed, grounding failed, invalid plan, lookahead
infeasible). physics_mismatch is informational: the beat may have succeeded, but the measured load disagrees with
the brain's estimate, so the next plan takes the slow path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class EventKind(str, Enum):
    SUCCESS = "success"
    SLIP = "slip"
    NO_CONTACT = "no_contact"
    STUCK = "stuck"
    UNSATISFIABLE = "unsatisfiable"
    NOT_REACHED = "not_reached"
    PLAN_FAILED = "plan_failed"
    GROUNDING_FAILED = "grounding_failed"
    INVALID_PLAN = "invalid_plan"
    LOOKAHEAD_INFEASIBLE = "lookahead_infeasible"
    PHYSICS_MISMATCH = "physics_mismatch"


FAILURES = {
    EventKind.SLIP, EventKind.NO_CONTACT, EventKind.STUCK, EventKind.UNSATISFIABLE, EventKind.NOT_REACHED,
    EventKind.PLAN_FAILED, EventKind.GROUNDING_FAILED, EventKind.INVALID_PLAN, EventKind.LOOKAHEAD_INFEASIBLE,
}
SLOW_PATH_TRIGGERS = FAILURES | {EventKind.PHYSICS_MISMATCH}


@dataclass
class Event:
    kind: EventKind
    phase: str                      # plan | lookahead | pre_contact | contacting | post_contact | verify
    detail: str = ""
    beat_id: int | None = None
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.kind in FAILURES

    def to_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d

    @staticmethod
    def from_dict(d: dict) -> "Event":
        return Event(kind=EventKind(d["kind"]), phase=d["phase"], detail=d.get("detail", ""),
                     beat_id=d.get("beat_id"), data=d.get("data") or {})


@dataclass
class BeatRecord:
    """One executed (or rejected) beat, as the brain and the logs see it."""
    step: int
    intent: str
    target_object: str
    events: list[Event]
    measured: dict[str, Any] = field(default_factory=dict)   # tactile measurements (mass, friction bound, force)
    beat: dict | None = None
    mode: str = "fast"

    @property
    def outcome(self) -> Event:
        fails = [e for e in self.events if e.failed]
        if fails:
            return fails[0]
        succ = [e for e in self.events if e.kind == EventKind.SUCCESS]
        return succ[-1] if succ else Event(EventKind.NOT_REACHED, "verify", "no post-condition verified")

    @property
    def ok(self) -> bool:
        return not self.outcome.failed

    @property
    def needs_slow_path(self) -> bool:
        return any(e.kind in SLOW_PATH_TRIGGERS for e in self.events)

    def render(self) -> str:
        o = self.outcome
        s = f"step {self.step}: {self.intent or self.target_object} -> {o.kind.value}"
        if o.detail:
            s += f" ({o.detail})"
        extra = [e for e in self.events if e.kind == EventKind.PHYSICS_MISMATCH]
        for e in extra:
            s += f"; physics_mismatch ({e.detail})"
        if self.measured.get("mass_g") is not None:
            s += f"; measured load {self.measured['mass_g']:.0f} g"
        return s

    def to_dict(self) -> dict:
        return dict(step=self.step, intent=self.intent, target_object=self.target_object,
                    events=[e.to_dict() for e in self.events], measured=self.measured, beat=self.beat,
                    mode=self.mode, outcome=self.outcome.kind.value)

    @staticmethod
    def from_dict(d: dict) -> "BeatRecord":
        return BeatRecord(step=d["step"], intent=d.get("intent", ""), target_object=d.get("target_object", ""),
                          events=[Event.from_dict(e) for e in d.get("events") or []], measured=d.get("measured") or {},
                          beat=d.get("beat"), mode=d.get("mode", "fast"))


def render_history(records: list[BeatRecord], max_items: int = 10) -> list[str]:
    """History lines for the prompt, latest last. Only verified outcomes are shown."""
    return [r.render() for r in records[-max_items:]]


def success_event(phase: str, detail: str, beat_id: int | None = None, **data) -> Event:
    return Event(EventKind.SUCCESS, phase, detail, beat_id, data)


def fail_event(kind: EventKind, phase: str, detail: str, beat_id: int | None = None, **data) -> Event:
    assert kind in FAILURES
    return Event(kind, phase, detail, beat_id, data)
