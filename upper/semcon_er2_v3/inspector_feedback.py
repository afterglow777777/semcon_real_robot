"""Bounded telemetry for the visual Inspector and validation of its six-field verdict."""

from __future__ import annotations

import json
import math
import re


_RECEIPTS = {
    "blocked": "", "exec_path": "", "approach": "", "transport": "", "move_linear": "", "entry": "",
    "squeeze": "", "lift": "max_ratio", "leave": "", "photo": "",
    "set_down": "holding by load_before_n sigma_n short_of_goal_mm off_mm lowered_mm",
    "follow": "stopped moved unit contact_share force_max_n force_mean_n limit_share apart_mm",
}


def _fields(data, keys):
    """Copy only listed JSON scalars. Zero and False are meaningful measurements."""
    result = {}
    for key in keys.split():
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            result[key] = value.strip()[:150]
        elif isinstance(value, (bool, int)) or (isinstance(value, float) and math.isfinite(value)):
            result[key] = value
    return result


def _numbers(values, size):
    return (isinstance(values, (tuple, list)) and len(values) == size
            and all(type(x) in (int, float) and math.isfinite(x) for x in values))


def physical_feedback(log, tactile_audit=None, monitor=None, *, dry_run=False, held=None, ok=None) -> dict:
    """Summarize one executor receipt. Use the post-beat hand state, separate from pre-release feel."""
    if dry_run:
        return {"source": "dry_run", "flags": ["simulated_only"]}
    log = log if isinstance(log, dict) else {}
    flags = []
    held = getattr(held, "name", held)
    if isinstance(held, str):
        held = held[:150]
    out = dict(source="live", flags=flags, held=held if isinstance(held, (str, bool)) else None)
    if isinstance(ok, bool):
        out["exec_ok"] = ok
        if not ok:
            flags.append("execution_failed")
    requested = _fields(log, "contact trajectory")
    if requested:
        out["requested"] = requested
    common = "ok event why detail arm_contact_n arm_link err_rad pos_err_mm stopped_force_n "
    for name, keys in _RECEIPTS.items():
        receipt = log.get(name)
        if not isinstance(receipt, dict):
            continue
        part = _fields(receipt, common + keys)
        command = _fields(receipt, "grip_n raises asked back_m")
        if command:
            part["command"] = command
        feel = receipt.get("feel", receipt if name == "squeeze" else None)
        if isinstance(feel, dict):
            contact = _fields(feel, "width_mm both shear_n load_n")
            if _numbers(feel.get("pads_n"), 2):
                contact["pads_n"] = list(feel["pads_n"])
            if contact:
                part["feel"] = contact
            if name in ("squeeze", "lift", "set_down") and contact.get("both") is False:
                flags.append(name + "_no_bilateral_contact")
        if part.get("ok") is False or name == "blocked":
            flags.append(name + "_failed" if name != "blocked" else "blocked")
        if name == "set_down":
            # Worker computes (goal_z - current_z) * 1000 before leave().
            if type(part.get("lowered_mm")) in (float, int):
                part["tcp_above_goal_mm"] = -part["lowered_mm"]
            if type(part.get("short_of_goal_mm")) in (float, int) and part["short_of_goal_mm"] > 0:
                flags.append("set_down_stopped_before_goal")
        if name == "follow" and part.get("contact_share") == 0:
            flags.append("follow_no_contact")
        if part or name == "blocked":
            out[name] = part
    tracking = log.get("dynamic_tracking")
    if isinstance(tracking, dict):
        events = tracking.get("track_events")
        if isinstance(events, list) and events and isinstance(events[-1], dict):
            out["tracking"] = dict(updates=len(events))
            shift = events[-1].get("total_shift_mm")
            if _numbers(shift, 3):
                out["tracking"]["last_estimated_shift_mm"] = list(shift)
        elif type(tracking.get("track_updates")) is int:
            out["tracking"] = dict(updates=tracking["track_updates"])
    for name, data, field, keys in (
        ("audit", tactile_audit, "warnings", "status force_not_done"),
        ("monitor", monitor, "reasons", "anomaly depth_changed_frac rgb_mad"),
    ):
        if isinstance(data, dict):
            summary = _fields(data, keys)
            items = data.get(field)
            messages = [s[:140] for s in items[:3] if isinstance(s, str) and s.strip()] if isinstance(items, list) else []
            if messages:
                summary[field] = messages
            if summary:
                out[name] = summary
    return out


def physical_findings(feedback) -> list[str]:
    """Block acceptance on explicit failures. Early support and pose residuals need visual review."""
    if feedback.get("source") == "dry_run":
        return []
    issues = []
    for name in _RECEIPTS:
        part = feedback.get(name) or {}
        event = part.get("event")
        if event in ("stuck", "blocked", "slip", "interrupted", "plan_failed", "not_reached"):
            issues.append(f"{name} reported {event}.")
        elif name == "blocked" and name in feedback:
            issues.append("The arm was blocked.")
        elif part.get("ok") is False:
            reason = part.get("why") or part.get("detail")
            issues.append(f"{name} failed. {reason}" if reason else f"{name} failed.")

    grip_follow = feedback.get("requested", {}).get("contact") in ("two_finger", "keep")
    for name in ("squeeze", "lift", "set_down", "follow"):
        if name == "follow" and not grip_follow:
            continue
        part = feedback.get(name) or {}
        if part.get("holding") is False or part.get("feel", {}).get("both") is False:
            issues.append(f"{name} reported loss or absence of a two-pad grasp.")

    # The worker returns ok=True even when follow ended by interruption or contact loss.
    follow = feedback.get("follow") or {}
    stopped = follow.get("stopped")
    if stopped in ("the contact was lost", "the arm itself met something", "interrupted by Ctrl+C",
                   "it was still moving slowly when the time ran out"):
        issues.append(f"Trajectory ended early ({stopped}).")
    if follow.get("contact_share") == 0:
        issues.append("The reported contact fraction was zero during the trajectory.")
    audit = feedback.get("audit") or {}
    if audit.get("force_not_done") is True or audit.get("status") == "incomplete_stroke":
        issues.append("The tactile audit rejected completion of the stroke.")
    if not issues and (feedback.get("exec_ok") is False or audit.get("status") == "failed"):
        issues.append("The executor reported failure.")
    return issues


def inspector_prompt(feedback) -> str:
    if feedback.get("source") == "dry_run":
        return "\nPreview only. No physical execution was observed. Do not infer real task completion."
    note = (
        "\nCheck the following execution data against the images. Force, load and contact are estimates. "
        "grip_n is a commanded target. Commands and executor success do not prove an effect. "
        "Missing data are unknown. "
        "err_rad is joint error. pos_err_mm is TCP position error. "
        "held is the executor's post-action belief. Verify the object and any unintended movement visually. "
    )
    if "set_down" in feedback:
        note += (
            "set_down describes the hand before release. off_mm is horizontal TCP error. "
            "Positive tcp_above_goal_mm means the tool stopped above its planned height. "
            "short_of_goal_mm is remaining planned travel. Actual drop height is unknown. "
            "Support can stop travel early. Cross-check support, final height and release in the images. "
            "A load change alone cannot establish seating or release. "
        )
    return (note + "If evidence is missing or conflicting, explain it and keep task_done false.\n"
            + json.dumps(feedback, separators=(",", ":"), ensure_ascii=False, allow_nan=False))


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def validate_verdict(raw) -> dict:
    """Accept JSON or a parsed verdict. Invalid output can never certify a step or task."""
    errors = []
    if isinstance(raw, str):
        text = raw.strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
        try:
            raw = json.loads(fence[1] if fence else text, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError) as exc:
            errors.append(f"invalid Inspector JSON: {exc}")
            raw = None
    if not isinstance(raw, dict):
        errors.append("expected an Inspector object")
        raw = {}
    if raw.get("_valid") is False:
        errors.append("previously rejected Inspector verdict")

    result = {}
    for key in ("seen", "problem"):
        value = raw.get(key)
        if not isinstance(value, str) or (key == "seen" and not value.strip()):
            errors.append("missing or invalid " + key)
            value = ""
        result[key] = value.strip()
    for key in ("reached", "task_done"):
        if type(raw.get(key)) is not bool:
            errors.append("missing or invalid " + key)
        result[key] = raw.get(key) is True
    for key in ("moved_by_mistake", "open_findings"):
        values = raw.get(key)
        if not isinstance(values, list) or not all(isinstance(s, str) and s.strip() for s in values):
            errors.append("missing or invalid " + key)
            values = []
        result[key] = values

    if result["moved_by_mistake"]:
        errors.append("unexpected object movement")
    if result["task_done"] and (not result["reached"] or result["problem"] or result["open_findings"]):
        errors.append("completion conflicts with the reported evidence")
    result["_valid"] = not errors
    if errors:
        result["_errors"] = errors
        result["_reported"] = {k: raw[k] for k in ("reached", "task_done") if type(raw.get(k)) is bool}
        result.update(reached=False, task_done=False)
        result["problem"] = result["problem"] or "; ".join(errors)
    return result
