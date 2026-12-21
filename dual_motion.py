"""Offline geometric checks for synchronous, piecewise-linear B601 joint references.

The two arms share the calibrated front camera. A passing report covers their
mutual geometry and command limits only. It cannot establish clearance from
the scene, held objects or the table, self-collision, tracking or timing safety.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

from robot_model import ASSETS, HALF_MAX, LINKS, RobotModel, hull


def _config():
    runner = sys.modules.get("run_real")
    if hasattr(runner, "C"):
        return runner.C
    path = os.environ.get("SEMCON_REAL_CONFIG")
    if not path:
        import config
        return config
    spec = importlib.util.spec_from_file_location("real_config", path)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    return cfg


C = _config()
_EPS_M = 1e-7
_EPS_RAD = 1e-10
_SCOPE = "inter-arm convex geometry and command limits only, synchronous linear interpolation"
# Paired commissioning limits. START_ERROR applies only to measured starts (rubber-stop resting tolerance ~1.4 deg).
MAX_SPEED = .25
MAX_ACCEL = 1.2
START_ERROR = .025
JOIN_MAX = .065
JOIN_THRESHOLD = .005


def _profile(side):
    if side not in ("left", "right"):
        raise ValueError("arm must be left or right")
    profiles = getattr(C, "_CELL_PROFILES", None)
    if not isinstance(profiles, dict) or side not in profiles:
        raise ValueError(f"missing _CELL_PROFILES[{side!r}]")
    return profiles[side]


def _front(side, *, table=False):
    profile = _profile(side)
    T = np.array(profile["t_base_front"], dtype=float, copy=True)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError(f"invalid front camera transform for {side}")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or np.linalg.det(R) < 0:
        raise ValueError(f"invalid front camera rotation for {side}")
    if table:
        T[2, 3] -= float(profile["table_z"])
        if not np.isfinite(T[2, 3]):
            raise ValueError(f"invalid table height for {side}")
    return T


def transform_table(points, src: str, dst: str) -> np.ndarray:
    """Transform any [...,3] array of V3 table-relative points (metres), retaining shape."""
    p = np.asarray(points, dtype=float)
    if p.shape[-1:] != (3,):
        raise ValueError("points must be shaped [...,3]")
    a, b = _front(src, table=True), _front(dst, table=True)
    if src == dst:
        return p.copy()
    # The recorded rotations are rounded. Use the true inverse to preserve round trips.
    T = b @ np.linalg.inv(a)
    return p @ T[:3, :3].T + T[:3, 3]


def calibrated_arm_bases_xy(src_frame: str = "left") -> dict[str, list[float]]:
    """Return both arms' base XY origins expressed in `src_frame` table coordinates."""
    return {
        side: transform_table(np.zeros((1, 3), dtype=float), side, src_frame)[0, :2].tolist()
        for side in ("left", "right")
    }


def _points(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


@lru_cache(maxsize=1)
def _geometry(cfg):
    model = RobotModel(cfg.T_LINK6_TCP, cfg.Q_LOWER, cfg.Q_UPPER, cfg.TOOL_BOXES)
    meshes = json.loads((ASSETS / "rebot_hulls.json").read_text())
    # RobotModel.self_hulls contains every moving piece. Include the fixed base on each side too.
    pieces = [hull("base_link", "base_link", v["V"]) for v in meshes["base_link"] if v["collision"]]
    if not pieces or not np.isfinite(model.T_tool).all():
        raise ValueError("invalid robot geometry")
    pieces.extend(model.self_hulls)
    # Upper bounds on each vertex's travel per radian of each joint. Sum the
    # inter-joint offsets along the chain, then add the last joint-to-vertex radius.
    reach = np.zeros((len(pieces), 7))
    offsets = [np.linalg.norm((model.post[i] @ model.pre[i + 1])[:3, 3]) for i in range(5)]
    for k, piece in enumerate(pieces):
        body = piece["body"]
        if body == "base_link":
            continue
        j = LINKS.index(body) if body in LINKS else 5
        T = model.post[j] if body in LINKS else model.post[j] @ model.T_tool
        radius = np.linalg.norm(_points(T, piece["V"]), axis=1).max()
        if body in ("F1", "F2"):
            radius += HALF_MAX
            reach[k, 6] = 0.5  # finger displacement per metre of gap
        reach[k, j] = radius
        for i in range(j - 1, -1, -1):
            reach[k, i] = reach[k, i + 1] + offsets[i]
    return model, pieces, reach, np.array([p["R"] for p in pieces])


def _planes(piece, T):
    # Local half-spaces A x + b <= 0 become N x <= d in the shared frame.
    normals = piece["A"] @ np.linalg.inv(T[:3, :3])
    d = normals @ T[:3, 3] - piece["b"]
    size = np.linalg.norm(normals, axis=1)
    return normals / size[:, None], d / size


def _overlap(a, Ta, b, Tb, travel):
    """Return clear, contact, or refine. Face-normal expansion encloses all moving vertices."""
    va, vb = _points(Ta, a["V"]), _points(Tb, b["V"])
    if np.any(va.min(0) > vb.max(0) + travel) or np.any(vb.min(0) > va.max(0) + travel):
        return "clear"
    # Find the least common outward offset t for which both convex hulls
    # intersect. This also catches edge crossings with no vertex inside.
    A, da = _planes(a, Ta)
    B, db = _planes(b, Tb)
    N = np.vstack((A, B))
    sol = linprog([0., 0., 0., 1.], A_ub=np.c_[N, -np.ones(len(N))], b_ub=np.r_[da, db],
                  bounds=(None, None), method="highs", options={"primal_feasibility_tolerance": 1e-9})
    if not sol.success or not np.isfinite(sol.fun):
        raise RuntimeError("convex intersection test did not converge")
    if sol.fun <= _EPS_M:
        return "contact"
    # A contact anywhere within the interval implies two midpoint points
    # at most 'travel' apart. Their average is in both hulls expanded by travel/2.
    return "clear" if sol.fun > 0.5 * travel else "refine"


def _path_collision(left, right, report, *, live=False, margin_m=0.0):
    model, pieces, reach, radius = _geometry(C)
    T = _front("left") @ np.linalg.inv(_front("right"))
    stretch = np.linalg.norm(T[:3, :3], ord=2)
    # At a live gripper barrier the actual closure is torque-controlled. Enclose
    # the full finger travel on either side, independent of simulated width.
    if live:
        tip = reach[:, 6] > 0
        extra = 0.012 + HALF_MAX * (tip[:, None].astype(float) + stretch * tip[None, :])

    def pose(sample, base):
        F = model.frames(sample[:6], open_w=sample[6])
        F["base_link"] = np.eye(4)
        frames = [base @ F[p["body"]] for p in pieces]
        return frames, np.array([_points(M, p["c"]) for M, p in zip(frames, pieces)])

    def interval(a, b, index, start=0., stop=1., depth=0):
        report["checked_intervals"] += 1
        mid = 0.5 * (a + b)
        L, lc = pose(mid[0], np.eye(4))
        R, rc = pose(mid[1], T)
        move = 0.5 * np.abs(b - a) @ reach.T
        margin = move[0, :, None] + stretch * move[1, None, :] + 2 * _EPS_M
        if live:
            margin += extra
        elif margin_m > 0.0:
            margin += float(margin_m)
        broad = radius[:, None] + stretch * radius[None, :] + margin
        pairs = np.argwhere(np.linalg.norm(lc[:, None] - rc[None, :], axis=2) <= broad)
        for i, j in pairs:
            state = _overlap(pieces[i], L[i], pieces[j], R[j], margin[i, j])
            if state == "clear":
                continue
            half = (start + stop) * 0.5
            if state == "refine" and depth < (5 if live else 16):
                return (interval(a, mid, index, start, half, depth + 1)
                        or interval(mid, b, index, half, stop, depth + 1))
            return dict(reason="inter_arm_contact" if state == "contact" else "unresolved_clearance",
                        left_part=pieces[i]["name"], right_part=pieces[j]["name"],
                        sample=index, fraction=half if len(left) > 1 else 0.)
        return None

    path = np.stack((left, right), axis=1)
    for index in range(max(1, len(path) - 1)):
        hit = interval(path[index], path[min(index + 1, len(path) - 1)], index)
        if hit:
            return hit
    return None


def _calibration(side):
    p = _profile(side)
    signs = np.asarray(C.KIN_SIGN, float)
    zero = np.asarray(p["motor_zero_rad"], float)
    limits = np.asarray(p.get("motor_limits_rad", C.MOTOR_LIMITS_RAD), float)
    joint = np.asarray([C.Q_LOWER, C.Q_UPPER], float).T
    if (signs.shape != (6,) or not np.all(np.abs(signs) == 1) or zero.shape != (6,)
            or not np.isfinite(zero).all() or any(x.shape != (6, 2) or not np.isfinite(x).all()
            or np.any(x[:, 0] >= x[:, 1]) for x in (joint, limits))):
        raise ValueError(f"invalid joint or motor configuration for {side}")
    return signs, zero, limits, joint


def command_bounds(side):
    """Exact intersection of model and encoder intervals in q_kin, without wrapping."""
    signs, zero, limits, joint = _calibration(side)
    kin = (limits - zero[:, None]) * signs[:, None]
    lo = np.maximum(joint[:, 0], kin.min(axis=1))
    hi = np.minimum(joint[:, 1], kin.max(axis=1))
    if np.any(lo >= hi):
        raise ValueError(f"{side} inconsistent joint and motor limits")
    return lo, hi


def measured_start(side, q):
    """Project only a near-boundary reading to a commandable planning start."""
    raw = np.asarray(q, float)
    if raw.shape != (6,) or not np.isfinite(raw).all():
        raise ValueError(f"{side} invalid measured joint state")
    start = np.clip(raw, *command_bounds(side))
    if np.max(np.abs(raw - start)) > START_ERROR + _EPS_RAD:
        raise ValueError(f"{side} measured joint state outside start tolerance")
    return start


def _join_duration(distance):
    # Peak normalized first and second derivatives are 1.875 and 10/sqrt(3).
    # Keep the single-arm 2*distance/velocity lower bound as well.
    speed = min(MAX_SPEED, float(C.JOINT_SPEED_MAX))
    return max(.08, 2 * distance / speed, np.sqrt((10 / np.sqrt(3)) * distance / MAX_ACCEL))


def _min_jerk(first, last, n):
    u = np.linspace(0., 1., n)[:, None]
    q = first + (last - first) * u**3 * (10 + u * (-15 + 6*u))
    q[0], q[-1] = first, last
    return q


def validate_start_join(paths, dt_s):
    """Recheck a paired, monotone, one-time return from the held command.

    Fast numerical checks for the driver. Geometric certification is performed
    during compilation, outside the servo threads and hardware locks.
    """
    dt = float(dt_s)
    if (not np.isfinite(dt) or dt < .002 or dt != float(C.OFFICIAL_TRAJ_DT)
            or set(paths) != {"left", "right"}):
        raise ValueError("invalid paired start timing or sides")
    n, peak = None, 0.
    for side, path in paths.items():
        q = np.asarray(path, float)
        if (q.ndim != 2 or q.shape[1] != 6 or not 2 <= len(q) <= 30000
                or (n is not None and len(q) != n) or not np.isfinite(q).all()):
            raise ValueError(f"{side} invalid start join shape")
        n = len(q)
        measured_start(side, q[0])
        lo, hi = command_bounds(side)
        if np.any(q[-1] < lo) or np.any(q[-1] > hi):
            raise ValueError(f"{side} start join target outside limits")
        peak = max(peak, float(np.max(np.abs(q[-1] - q[0]))))
        delta = np.diff(q, axis=0)
        if (np.any(delta * np.sign(q[-1] - q[0]) < -_EPS_RAD)
                or not np.allclose(q, _min_jerk(q[0], q[-1], n), atol=_EPS_RAD, rtol=0)):
            raise ValueError(f"{side} start join must return monotonically with minimum jerk")
        accel = np.diff(delta, axis=0, prepend=0., append=0.)
        if (np.max(np.abs(delta)) > min(MAX_SPEED, C.JOINT_SPEED_MAX) * dt + _EPS_RAD
                or np.max(np.abs(accel)) > MAX_ACCEL * dt**2 + _EPS_RAD):
            raise ValueError(f"{side} start join exceeds motion limits")
    if not JOIN_THRESHOLD < peak <= JOIN_MAX + _EPS_RAD or (n - 1) * dt < _join_duration(peak) - _EPS_RAD:
        raise ValueError("start join outside distance or duration limits")


def plan_start_join(snapshot, paths, dt):
    """Certify acquisition, held references and phase entry before any gripper event."""
    if not np.isfinite(dt) or dt < .002 or dt != float(C.OFFICIAL_TRAJ_DT):
        raise ValueError("invalid paired start timing")
    sides = ("left", "right")
    cmds, goals, sweep = {}, {}, {}
    peak = 0.
    for s in sides:
        q = np.asarray(snapshot[s]["q"], float)
        cmd = cmds[s] = np.asarray(snapshot[s]["q_cmd"], float)
        goal = goals[s] = paths[s][0, :6]
        projected = measured_start(s, q)
        held = measured_start(s, cmd)
        if not (np.allclose(goal, projected, atol=_EPS_RAD, rtol=0)
                or np.allclose(goal, held, atol=_EPS_RAD, rtol=0)):
            raise ValueError(f"{s} 接入终点与实测或保持位置不符")
        if np.max(np.abs(q - cmd)) > JOIN_MAX + _EPS_RAD:
            raise ValueError(f"{s} 起点测量与保持参考偏差过大")
        peak = max(peak, float(np.max(np.abs(cmd - goal))))
        # Both arms use the same scalar minimum-jerk parameter. Its geometric
        # sweep is exactly the straight segment in paired joint coordinates.
        sweep[s] = np.column_stack(([q, cmd, goal], np.full(3, snapshot[s]["gap_m"])))
    if peak > JOIN_MAX + _EPS_RAD:
        raise ValueError("双臂接入起点偏差过大")
    report = dict(checked_intervals=0, peak_rad=peak, enabled=peak > JOIN_THRESHOLD,
                  samples=0, duration_s=0., target={s: goals[s].tolist() for s in sides})
    try:
        hit = _path_collision(sweep["left"], sweep["right"], report, live=True)
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"双臂起点接入碰撞检查失败 {exc}") from exc
    if hit:
        raise ValueError(f"双臂起点接入碰撞检查未通过 {hit['reason']}")
    if peak <= JOIN_THRESHOLD:
        return None, report
    steps = int(np.ceil(_join_duration(peak) / dt))
    join = {s: _min_jerk(cmds[s], goals[s], steps + 1) for s in sides}
    validate_start_join(join, dt)
    for q in join.values():
        q.flags.writeable = False
    report.update(samples=steps + 1, duration_s=steps * dt)
    return join, report


def _arm_path(side, q, gap, dt, report):
    p = _profile(side)
    signs, zero, limits, joint = _calibration(side)
    motor = q / signs + zero
    command = np.clip(motor, limits[:, 0], limits[:, 1])
    effective = (command - zero) * signs
    for name, vals, bounds in (("joint_limit", q, joint), ("motor_limit", motor, limits),
                               ("joint_limit", effective, joint)):
        bad = (vals < bounds[:, 0] - _EPS_RAD) | (vals > bounds[:, 1] + _EPS_RAD)
        if (name == "motor_limit" and side == "right" and signs[5] == -1
                and abs(zero[5] + np.pi) <= _EPS_RAD and abs(limits[5, 0] + 3.14) <= _EPS_RAD):
            # The official folded pose maps to -pi, while the driver clips at
            # -3.14. Account only for that rounding interval, never wrap J6.
            rounded = bad[:, 5] & (motor[:, 5] >= -np.pi - _EPS_RAD) & (motor[:, 5] < -3.14)
            bad[rounded, 5] = False
            report["right_j6_clipped_samples"] = int(rounded.sum())
            report["right_j6_clip_rad"] = float(np.max(np.abs(command[rounded, 5] - motor[rounded, 5]), initial=0))
        if bad.any():
            i, j = map(int, np.argwhere(bad)[0])
            report.update(reason=name, side=side, sample=i, joint=j + 1,
                          value_rad=float(vals[i, j]), limits_rad=bounds[j].tolist())
            return None
    speed = np.maximum(np.abs(np.diff(q, axis=0)), np.abs(np.diff(command, axis=0))) / dt
    vmax = float(C.JOINT_SPEED_MAX)
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("invalid joint speed limit")
    if np.any(speed > vmax + _EPS_RAD):
        i, j = map(int, np.argwhere(speed > vmax + _EPS_RAD)[0])
        report.update(reason="joint_speed", side=side, sample=i + 1, joint=j + 1,
                      speed_rad_s=float(speed[i, j]), limit_rad_s=vmax)
        return None
    report[f"{side}_peak_rad_s"] = float(speed.max(initial=0))
    gap = np.broadcast_to(np.asarray(gap, float), (len(q),))
    spec = p["gripper"]
    lo, hi = float(spec["min_gap_m"]), float(spec["max_gap_m"])
    if not (0 <= lo < hi <= 2 * HALF_MAX) or not np.isfinite(gap).all():
        raise ValueError("invalid gap or gripper calibration")
    bad = (gap < lo) | (gap > hi)
    if bad.any():
        report.update(reason="gripper_limit", side=side, sample=int(np.argmax(bad)))
        return None
    if np.any(np.diff(gap)):
        table = np.asarray(spec["gap_m_motor_rad"], float)
        if (table.ndim != 2 or table.shape[1] != 2 or len(table) < 2 or not np.isfinite(table).all()
                or not np.all(np.diff(table[:, 0]) > 0) or table[0, 0] > lo or table[-1, 0] < hi):
            raise ValueError("invalid gripper calibration")
        rate = np.abs(np.diff(gap)) / dt
        # A linearly varying gap may cross several intervals of the calibration.
        # Check the fastest part of each move, not only its endpoint average.
        low, high = np.minimum(gap[:-1], gap[1:]), np.maximum(gap[:-1], gap[1:])
        slope = np.abs(np.diff(table[:, 1]) / np.diff(table[:, 0]))
        crosses = (low[:, None] < table[None, 1:, 0]) & (high[:, None] > table[None, :-1, 0])
        peak = rate * (crosses * slope).max(axis=1)
        for name, values, limit in (("finger_speed", rate * 0.5, float(C.FINGER_SPEED_MAX)),
                                    ("gripper_motor_speed", peak, float(spec["max_speed_rad_s"]))):
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError(f"invalid {name} limit")
            if np.any(values > limit + _EPS_RAD):
                report.update(reason=name, side=side, sample=int(np.argmax(values > limit + _EPS_RAD)) + 1)
                return None
    return np.column_stack((effective, gap))


def joint_path_report(left_q, right_q, dt_s, *, left_open_m, right_open_m, live=False) -> dict:
    """Check two synchronous N×6 kinematic radian paths. Openings are scalar or N gaps in metres."""
    report = dict(ok=False, reason="invalid_input", scope=_SCOPE, checked_intervals=0)
    try:
        L, R = np.asarray(left_q, float), np.asarray(right_q, float)
        dt = float(dt_s)
        if (L.ndim != 2 or L.shape[1] != 6 or len(L) == 0 or R.shape != L.shape
                or not np.isfinite(L).all() or not np.isfinite(R).all() or not np.isfinite(dt) or dt <= 0):
            raise ValueError("expected equal finite N×6 paths and positive dt_s")
        report.update(samples=len(L), dt_s=dt)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            left = _arm_path("left", L, left_open_m, dt, report)
            if left is None:
                return report
            right = _arm_path("right", R, right_open_m, dt, report)
            if right is None:
                return report
            hit = _path_collision(left, right, report, live=True) if live else _path_collision(left, right, report)
        if hit:
            report.update(hit)
        else:
            report.update(ok=True, reason="ok")
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        report.update(reason="invalid_input", detail=str(exc))
    except RuntimeError as exc:
        report.update(reason="geometry_error", detail=str(exc))
    return report
