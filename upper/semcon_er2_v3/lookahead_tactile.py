"""Lookahead Constraint Compiler & Plan-Driven Tactile Target Interface for SemCon v3.

100% general, physics-based, zero task/object hardcoding.
Designed to connect:
  Brain multi-beat plan (beats[0], beats[1], ...)
    -> LookaheadConstraintCompiler -> TaskGeo constraints (approach, side-grasp, keep-clear, anti-slip, joint reach)
    -> TactileTargetPlanner        -> TactileTargetSpec (target_mode + estimated tactile values)
    -> Sim / Real Tactile Sensor   -> TactileAudit (predicted vs measured tactile telemetry -> Inspector & Replanning)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-9)


# ---------------------------------------------------------------------------- 1. Tactile Target Spec
@dataclass
class TactileTargetSpec:
    """Plan-driven tactile control target (sensor-agnostic: works for MuJoCo pads & future real tactile arrays)."""
    target_mode: str                   # precision_hold | anti_slip_carry | torque_hold | push_to_stop | press_to_threshold
    grip_n_target: float               # desired normal force per finger (N)
    grip_n_cap: float                  # safety force ceiling per finger (N)
    friction_est: float                # expected friction coefficient mu
    shear_limit_ratio: float           # max |f_t| / (mu * f_n) before slip-recovery / grip boost
    expected_load_n: float | None      # expected lifted weight or pushing resistance (N)
    stop_force_n: float                # contact approach / tip force threshold (N)
    expected_stop_event: str           # seated | end_stop | displacement | force_rise | held
    min_progress_ratio: float          # minimum fraction of planned motion required before trusting completion
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compile_tactile_spec(beat, next_beat=None, *, prefer_side: bool = False) -> TactileTargetSpec:
    """Select tactile target_mode and estimated tactile values from the current beat + lookahead beat."""
    contact = beat.contact
    tr = beat.traj
    kind = tr.get("kind")
    touch = beat.touch
    base_grip = float(touch.get("grip_n", 10.0))
    base_cap = float(touch.get("max_n", 18.0))
    mu = float(touch.get("friction", 0.5))
    load_n = touch.get("load_n")
    load_f = float(load_n) if isinstance(load_n, (int, float)) else None
    reasons: list[str] = []

    has_keep_next = next_beat is not None and next_beat.contact == "keep"
    next_kind = next_beat.traj.get("kind") if has_keep_next else None
    is_horiz_enter = (
        (kind == "to_point" and abs(float(tr["enter"][2])) < 0.75)
        or (has_keep_next and next_kind == "to_point" and abs(float(next_beat.traj["enter"][2])) < 0.75)
        or prefer_side
    )

    if contact == "fingertip":
        if kind == "line" and float(tr["d"][2]) < -0.7:
            return TactileTargetSpec(
                target_mode="press_to_threshold",
                grip_n_target=max(6.0, min(14.0, base_grip)),
                grip_n_cap=max(12.0, min(20.0, base_cap)),
                friction_est=mu,
                shear_limit_ratio=0.8,
                expected_load_n=load_f,
                stop_force_n=2.0,
                expected_stop_event="force_rise",
                min_progress_ratio=0.5,
                reasons=["downward fingertip contact -> press_to_threshold"],
            )
        return TactileTargetSpec(
            target_mode="push_to_stop",
            grip_n_target=max(10.0, min(18.0, base_grip)),
            grip_n_cap=max(16.0, min(20.0, base_cap)),
            friction_est=mu,
            shear_limit_ratio=0.85,
            expected_load_n=load_f,
            stop_force_n=2.5,
            expected_stop_event="end_stop",
            min_progress_ratio=0.88,
            reasons=["horizontal/rotational fingertip contact -> push_to_stop (verify end_stop or >=88% travel)"],
        )

    # two_finger or keep
    if kind == "turn" or next_kind == "turn":
        g = max(14.0, min(20.0, base_grip))
        cap = max(g + 2.0, min(20.0, max(base_cap, 18.0)))
        reasons.append("rotational beat in span -> torque_hold (elevated normal force to prevent rotational slip)")
        return TactileTargetSpec(
            target_mode="torque_hold",
            grip_n_target=g,
            grip_n_cap=cap,
            friction_est=mu,
            shear_limit_ratio=0.70,
            expected_load_n=load_f,
            stop_force_n=8.0,
            expected_stop_event="displacement",
            min_progress_ratio=0.80,
            reasons=reasons,
        )

    if is_horiz_enter or has_keep_next or beat.hand == "hold" or kind == "line":
        g = max(12.0, min(18.0, base_grip))
        cap = max(g + 2.0, min(20.0, max(base_cap, 18.0)))
        if is_horiz_enter:
            reasons.append("horizontal/side cavity entry in span -> anti_slip_carry")
        if has_keep_next or beat.hand == "hold":
            reasons.append("multi-beat maintain grasp -> anti_slip_carry")
        return TactileTargetSpec(
            target_mode="anti_slip_carry",
            grip_n_target=g,
            grip_n_cap=cap,
            friction_est=mu,
            shear_limit_ratio=0.65,
            expected_load_n=load_f,
            stop_force_n=8.0,
            expected_stop_event="held" if beat.hand == "hold" else "seated",
            min_progress_ratio=0.85,
            reasons=reasons,
        )

    return TactileTargetSpec(
        target_mode="precision_hold",
        grip_n_target=max(6.0, min(16.0, base_grip)),
        grip_n_cap=max(12.0, min(20.0, base_cap)),
        friction_est=mu,
        shear_limit_ratio=0.75,
        expected_load_n=load_f,
        stop_force_n=8.0,
        expected_stop_event="seated",
        min_progress_ratio=0.85,
        reasons=["standard top-down pick-and-place -> precision_hold"],
    )


def audit_tactile_execution(spec: TactileTargetSpec, exec_log: dict[str, Any], outcome_ok: bool) -> dict[str, Any]:
    """Compare planned tactile target values against measured tactile sensor telemetry."""
    audit: dict[str, Any] = {
        "target_mode": spec.target_mode,
        "expected_stop_event": spec.expected_stop_event,
        "status": "ok" if outcome_ok else "failed",
        "warnings": [],
        "measured": {},
        "force_not_done": False,
    }
    sq = exec_log.get("squeeze")
    if isinstance(sq, dict):
        pads = sq.get("pads_n") or [0.0, 0.0]
        audit["measured"]["squeeze_pads_n"] = pads
        audit["measured"]["squeeze_width_mm"] = sq.get("width_mm")
        if spec.target_mode in ("anti_slip_carry", "torque_hold") and sq.get("width_mm") is not None:
            if float(sq["width_mm"]) < 14.0:
                audit["warnings"].append(
                    f"thin rim/edge grasp ({sq['width_mm']} mm) under {spec.target_mode}; higher slip risk"
                )
    lf = exec_log.get("lift")
    if isinstance(lf, dict):
        feel = lf.get("feel") or {}
        audit["measured"]["lift_load_n"] = feel.get("load_n")
        audit["measured"]["lift_grip_n"] = lf.get("grip_n")
    fl = exec_log.get("follow")
    if isinstance(fl, dict):
        moved = float(fl.get("moved", 0.0))
        asked = max(1e-6, float(fl.get("asked", 1.0)))
        ratio = moved / asked
        stopped = str(fl.get("stopped", ""))
        audit["measured"]["follow_moved"] = moved
        audit["measured"]["follow_asked"] = asked
        audit["measured"]["follow_ratio"] = round(ratio, 3)
        audit["measured"]["follow_stopped"] = stopped
        audit["measured"]["force_max_n"] = fl.get("force_max_n")
        audit["measured"]["contact_share"] = fl.get("contact_share")

        # Critical tactile check for push_to_stop (e.g. closing drawers/doors):
        # If the arm only pushed part of the requested stroke AND did NOT feel an end-stop resistance,
        # the object is likely still slightly open -> warn Inspector not to terminate prematurely!
        if spec.target_mode == "push_to_stop":
            hit_end_stop = ("did not move any further" in stopped) or ("force" in stopped.lower())
            chosen = exec_log.get("chosen") or {}
            chosen_share = float(chosen.get("share", 1.0))
            if not hit_end_stop and (ratio < spec.min_progress_ratio or chosen_share < 0.90):
                audit["status"] = "incomplete_stroke"
                audit["force_not_done"] = True
                audit["warnings"].append(
                    f"push_to_stop moved {moved:.1f}/{asked:.1f} {fl.get('unit','')} "
                    f"(planned_share={int(100*chosen_share)}%) and did NOT feel hard-stop resistance "
                    f"(stopped='{stopped}'); object may still be slightly open — do a short follow-up push until end_stop"
                )
    return audit


# ---------------------------------------------------------------------------- 2. Lookahead Constraint Compiler
@dataclass
class LookaheadConstraints:
    """Constraints derived automatically from beats[0] + lookahead beats[1] for TaskGeo."""
    prefer_side: bool = False
    enter_vec: np.ndarray | None = None
    extra_keep_clear: list[tuple[str, np.ndarray]] = field(default_factory=list)
    prefer_body_width_m: float = 0.0       # >0 softly penalizes fragile thin rim pinches
    joint_place: dict[str, Any] | None = None
    joint_traj: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)


def compile_lookahead_constraints(beat0, beat1=None, *, table_z: float = 0.0) -> LookaheadConstraints:
    """Backward-propagate physical/geometric constraints from next beat(s) onto current beat's TaskGeo query."""
    lc = LookaheadConstraints()
    has_keep_next = (beat1 is not None) and (beat1.contact == "keep")
    span = [beat0] + ([beat1] if has_keep_next else [])

    # 1. Entry clearance propagation: horizontal/tilted cavity entry in beat0 or beat1 -> require side/low-profile grasp
    for idx, b in enumerate(span):
        tr = b.traj
        if tr.get("kind") == "to_point":
            ent = _unit(tr["enter"])
            if abs(float(ent[2])) < 0.75:
                lc.prefer_side = True
                lc.enter_vec = ent
                lc.prefer_body_width_m = max(lc.prefer_body_width_m, 0.032)
                lc.notes.append(f"beat[{idx}] horizontal enter={np.round(ent,2).tolist()} -> side-grasp & body-width constraint")
                break

    # 2. Functional end keep-clear: if orient.end is specified in beat0 or beat1, keep fingers off that end
    for idx, b in enumerate(span):
        tr = b.traj
        if tr.get("kind") == "to_point" and tr.get("end_w") is not None and b.raw.get("trajectory", {}).get("orient"):
            if beat0.obj is not None and len(beat0.obj) >= 10:
                mid = 0.5 * (np.percentile(beat0.obj, 1, axis=0) + np.percentile(beat0.obj, 99, axis=0))
                end_dir = _unit(tr["end_w"])
                proj = (beat0.obj - mid) @ end_dir
                tip_pts = beat0.obj[proj >= np.percentile(proj, 85)]
                if len(tip_pts) >= 5:
                    lc.extra_keep_clear.append((f"beat{idx}_functional_end", tip_pts))
                    lc.notes.append(f"beat[{idx}] orient.end -> KeepClear on functional end ({len(tip_pts)} pts)")

    # 3. Anti-slip / torque body-width preference for turn / line / multi-beat keep
    for idx, b in enumerate(span):
        if b.traj.get("kind") in ("turn", "line") and beat0.contact == "two_finger":
            lc.prefer_body_width_m = max(lc.prefer_body_width_m, 0.025)
            lc.notes.append(f"beat[{idx}] {b.traj.get('kind')} -> anti-slip body-width preference")

    # 4. Multi-beat joint reachability: if beat0 is hand="hold" and beat1 is contact="keep" with place/traj,
    #    forward beat1's place/traj into beat0's reach() check!
    if has_keep_next and beat0.hand == "hold" and beat0.traj.get("kind") != "to_point":
        t1 = beat1.traj
        if t1.get("kind") == "to_point":
            p_w = (np.asarray(t1["point"], float) + [0.0, 0.0, table_z]).tolist()
            lc.joint_place = dict(
                point=p_w,
                enter=np.asarray(t1["enter"], float).tolist(),
                toward=np.asarray(t1["toward"], float).tolist(),
                end_w=np.asarray(t1["end_w"], float).tolist(),
            )
            lc.notes.append("beat[0]=hold + beat[1]=keep/to_point -> joint reachability check on beat[1] destination")
        elif t1.get("kind") == "line":
            lc.joint_traj = dict(kind="line", d=np.asarray(t1["d"], float).tolist(), amount=float(t1["amount"]))
            lc.notes.append("beat[0]=hold + beat[1]=keep/line -> joint reachability check on beat[1] line")
        elif t1.get("kind") == "turn":
            th_w = (np.asarray(t1["through"], float) + [0.0, 0.0, table_z]).tolist()
            lc.joint_traj = dict(
                kind="turn", axis=np.asarray(t1["axis"], float).tolist(), through=th_w, amount=float(t1["amount"])
            )
            lc.notes.append("beat[0]=hold + beat[1]=keep/turn -> joint reachability check on beat[1] turn")

    return lc


def generate_robust_side_grasps(region: np.ndarray, enter: np.ndarray, limits) -> list[dict]:
    """Generate robust side/shallow-tilted grasps for horizontal cavity entry.
    Uses core-body span (15%-85% percentile + robust width clamping) so protruding handles
    (e.g. mug handles) don't falsely reject the cylindrical body!
    """
    from geo_unlock import tilted_push_rotation

    if len(region) < 10:
        return []
    eh = _unit([float(enter[0]), float(enter[1]), 0.0])
    if np.linalg.norm(eh) < 1e-3:
        eh = np.array([0.0, 1.0, 0.0])

    # Core centroid (median is immune to handle asymmetry!)
    lo_z = float(np.percentile(region[:, 2], 8))
    hi_z = float(np.percentile(region[:, 2], 95))
    mid_xy = np.median(region[:, :2], axis=0)
    mid = np.array([float(mid_xy[0]), float(mid_xy[1]), 0.5 * (lo_z + hi_z)])
    z_levels = [
        float(lo_z + 0.50 * (hi_z - lo_z)),
        float(lo_z + 0.65 * (hi_z - lo_z)),
        float(lo_z + 0.38 * (hi_z - lo_z)),
    ]

    out = []
    # Sweep approach yaw around enter (0, +-20, +-40, +-60 deg) so gripper avoids side protrusions
    for yaw_deg in (0.0, -20.0, 20.0, -40.0, 40.0, -60.0, 60.0):
        ya = math.radians(yaw_deg)
        cy, sy = math.cos(ya), math.sin(ya)
        d = _unit(np.array([cy * eh[0] - sy * eh[1], sy * eh[0] + cy * eh[1], 0.0]))
        x_lat = _unit(np.cross(UP, d))
        proj_x = (region - mid) @ x_lat
        # Core body width (12%..88% ignores thin side handle protrusion!)
        core_w = float(np.percentile(proj_x, 88) - np.percentile(proj_x, 12))
        if core_w < 0.010 or core_w > 0.086:
            continue
        raw_w = max(0.018, min(0.072, core_w))
        # Center laterally on the core body (midpoint of 12%..88%)
        lat_shift = 0.5 * (float(np.percentile(proj_x, 88)) + float(np.percentile(proj_x, 12)))
        c_xy = mid[:2] + lat_shift * x_lat[:2]
        for pitch_deg in (20.0, 35.0, 10.0, 45.0):
            R = tilted_push_rotation(d, pitch_deg)
            for zc in z_levels:
                if zc < 0.025:
                    continue
                if zc < 0.095 and pitch_deg < 18.0:
                    continue
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = np.array([c_xy[0], c_xy[1], zc])
                if limits(T, raw_w)[0]:
                    score = 4.0 - 0.006 * abs(yaw_deg) - 0.010 * abs(pitch_deg - 25.0) - 1.5 * abs(zc - mid[2])
                    out.append(dict(
                        T=T,
                        width=raw_w,
                        src=f"lookahead_side_y{int(yaw_deg)}_p{int(pitch_deg)}",
                        key=(-score,),
                    ))
    out.sort(key=lambda x: x["key"])
    return out[:48]
