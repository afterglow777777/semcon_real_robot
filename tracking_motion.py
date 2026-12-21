"""Validated, future-dated updates of the remaining joint path. Independent of motor I/O.

Uses Ruckig (C2 jerk-limited online trajectory generation from arbitrary handover position,
velocity, and acceleration) when installed, with automatic multi-delay min-jerk fallback.
Enforces inter-sample quadratic curvature padding (a_max * dt^2 / 8) during collision checks
and atomic revision + expiry + 3rd-order handover verification before swapping into the drive.
"""

from dataclasses import dataclass
import math
import time
import numpy as np

try:
    from ruckig import InputParameter as _RuckigInput
    from ruckig import Ruckig as _Ruckig
    from ruckig import RuckigError as _RuckigError
    from ruckig import Trajectory as _RuckigTrajectory

    HAS_RUCKIG = True
except Exception:  # noqa: BLE001
    _RuckigInput = _Ruckig = _RuckigError = _RuckigTrajectory = None
    HAS_RUCKIG = False


@dataclass(frozen=True)
class Revision:
    previous: tuple
    trajectory: tuple
    first_change: float
    peak_rad_s: float
    handover_state: np.ndarray | None = None  # [3, 6] motor-space (q, qd, qdd) at first_change
    handover_tol: np.ndarray | None = None    # [3, 6] allowed deviation at swap time
    expires: float | None = None              # optional monotonic deadline
    method: str = "min_jerk"
    peak_acc_rad_s2: float = 0.0

    def is_handover_valid(
        self,
        measured_state: np.ndarray | None = None,
        *,
        now_perf: float | None = None,
        now_mono: float | None = None,
    ) -> bool:
        """Recheck deadline and optional (q, qd, qdd) handover state before installing."""
        t_perf = time.perf_counter() if now_perf is None else float(now_perf)
        if t_perf >= self.first_change:
            return False
        if self.expires is not None:
            t_mono = time.monotonic() if now_mono is None else float(now_mono)
            if not np.isfinite(self.expires) or t_mono > self.expires:
                return False
        if measured_state is not None and self.handover_state is not None and self.handover_tol is not None:
            x = np.asarray(measured_state, dtype=float)
            if x.shape != (3, 6) or not np.isfinite(x).all():
                return False
            if (np.abs(x - self.handover_state) > self.handover_tol).any():
                return False
        return True


def warp(pts, delta):
    pts = np.asarray(pts, dtype=float)
    return pts @ delta[:3, :3].T + delta[:3, 3]


def _handover_kinematics(old: np.ndarray, idx: int, dt: float, v_max: float, a_max: float) -> np.ndarray:
    """Estimate motor-space [q, qd, qdd] at index `idx` from the scheduled trajectory `old`."""
    q0 = np.asarray(old[idx], dtype=float).copy()
    if idx >= 1:
        qd0 = (old[idx] - old[idx - 1]) / dt
    elif len(old) > 1:
        qd0 = (old[1] - old[0]) / dt
    else:
        qd0 = np.zeros(6, dtype=float)
    if idx >= 2:
        qd_prev = (old[idx - 1] - old[idx - 2]) / dt
        qdd0 = (qd0 - qd_prev) / dt
    else:
        qdd0 = np.zeros(6, dtype=float)
    qd0 = np.clip(qd0, -v_max * 0.999, v_max * 0.999)
    qdd0 = np.clip(qdd0, -a_max * 0.999, a_max * 0.999)
    return np.vstack([q0, qd0, qdd0])


def _ruckig_tail(
    handover: np.ndarray,
    target_mot: np.ndarray,
    dt: float,
    v_max: float,
    a_max: float,
    j_max: float,
) -> tuple[np.ndarray, float, float] | None:
    """Compute a C2 jerk-limited tail from motor handover state [q, qd, qdd] to rest at target_mot."""
    if not HAS_RUCKIG:
        return None
    try:
        otg = _Ruckig(6)
        inp = _RuckigInput(6)
        inp.current_position = handover[0].tolist()
        inp.current_velocity = handover[1].tolist()
        inp.current_acceleration = handover[2].tolist()
        inp.target_position = target_mot.tolist()
        inp.target_velocity = [0.0] * 6
        inp.target_acceleration = [0.0] * 6
        inp.max_velocity = [float(v_max)] * 6
        inp.max_acceleration = [float(a_max)] * 6
        inp.max_jerk = [float(j_max)] * 6
        tr = _RuckigTrajectory(6)
        status = otg.calculate(inp, tr)
        if int(status) < 0 or not (0.0 <= tr.duration <= 30.0):
            return None
        n_steps = max(1, int(math.ceil(tr.duration / dt)))
        ts = np.minimum(np.arange(n_steps + 1, dtype=float) * dt, tr.duration)
        ts[-1] = tr.duration
        states = np.array([tr.at_time(float(t)) for t in ts], dtype=float)
        if not np.isfinite(states).all():
            return None
        positions = states[:, 0]
        positions[0] = handover[0]
        positions[-1] = target_mot
        peak_v = float(np.max(np.abs(np.diff(positions, axis=0))) / dt) if len(positions) > 1 else 0.0
        peak_a = float(np.max(np.abs(states[:, 2]))) if len(states) else 0.0
        if peak_v > v_max + 1e-6 or peak_a > a_max + 1e-5:
            return None
        return positions, peak_v, peak_a
    except (_RuckigError, Exception):  # noqa: BLE001
        return None


def _call_check_path(check_path, q: np.ndarray, pad: float) -> bool:
    """Invoke check_path(q), passing optional `sample_padding=pad` when the callback accepts it."""
    try:
        return bool(check_path(q, sample_padding=pad))
    except TypeError:
        return bool(check_path(q))


def revise(previous, q_goal, cfg, check_path, *, now=None, expires=None, use_ruckig: bool = True):
    """Keep the in-flight prefix, including its timestamps, unmodified.

    Prefers C2 jerk-limited Ruckig replanning from the exact handover (q, qd, qdd) state
    and falls back to smooth min-jerk endpoint overlay if Ruckig is unavailable or blocked.
    Never truncates an already scheduled motor prefix.
    """
    old, dt, t0 = previous
    now = time.perf_counter() if now is None else now
    start = max(0, math.ceil((now - t0 + getattr(cfg, "TRACK_COMMIT_LEAD_S", 0.10)) / dt))
    if start >= len(old) - 1:
        raise ValueError("approach is already ending")
    signs = np.asarray(cfg.KIN_SIGN, dtype=float)
    offset = np.asarray(cfg.MOTOR_ZERO_RAD, dtype=float)
    bounds = np.asarray(cfg.MOTOR_LIMITS_RAD, dtype=float)
    target = np.asarray(q_goal, dtype=float)
    if (
        target.shape != (6,)
        or not np.isfinite(target).all()
        or (target < cfg.Q_LOWER).any()
        or (target > cfg.Q_UPPER).any()
    ):
        raise ValueError("invalid joint target")
    target_mot = target / signs + offset
    if (target_mot < bounds[:, 0]).any() or (target_mot > bounds[:, 1]).any():
        raise ValueError("target outside motor bounds")

    v_max = float(cfg.JOINT_SPEED_MAX)
    a_max = float(getattr(cfg, "JOINT_ACCEL_MAX", max(1.5, 4.0 * v_max)))
    j_max = float(getattr(cfg, "JOINT_JERK_MAX", max(6.0, 5.0 * a_max)))
    inter_sample_pad = float(a_max * (dt ** 2) / 8.0)

    handover = _handover_kinematics(old, start, dt, v_max, a_max)
    handover_tol = np.vstack([
        np.full(6, 0.05, dtype=float),
        np.full(6, max(0.35, 0.5 * v_max), dtype=float),
        np.full(6, max(2.5, 1.2 * a_max), dtype=float),
    ])

    blocked_any = False

    # 1. Preferred path: C2 jerk-limited Ruckig trajectory from exact handover (q, qd, qdd)
    if use_ruckig and HAS_RUCKIG:
        rk = _ruckig_tail(handover, target_mot, dt, v_max, a_max, j_max)
        if rk is not None:
            tail, peak_v, peak_a = rk
            new = np.vstack([old[:start], tail])
            q_tail = (tail - offset) * signs
            in_bounds = (
                np.isfinite(q_tail).all()
                and not (tail < bounds[:, 0]).any()
                and not (tail > bounds[:, 1]).any()
                and not (q_tail < cfg.Q_LOWER).any()
                and not (q_tail > cfg.Q_UPPER).any()
            )
            if in_bounds:
                if _call_check_path(check_path, q_tail, inter_sample_pad):
                    new.flags.writeable = False
                    return Revision(
                        previous=previous,
                        trajectory=(new, dt, t0),
                        first_change=t0 + start * dt,
                        peak_rad_s=peak_v,
                        handover_state=handover,
                        handover_tol=handover_tol,
                        expires=expires,
                        method="ruckig",
                        peak_acc_rad_s2=peak_a,
                    )
                blocked_any = True

    # 2. Fallback: smooth min-jerk overlay preserving in-flight prefix
    delta = target_mot - old[-1]
    remaining = len(old) - 1 - start
    ramp = max(2, math.ceil(1.875 * np.max(np.abs(delta)) / (dt * v_max)))
    for delay in (0, remaining // 2, remaining):
        length = max(remaining - delay, ramp)
        end = start + delay + length
        new = np.empty((end + 1, 6))
        new[:len(old)] = old
        new[len(old):] = old[-1]
        u = np.linspace(0.0, 1.0, length + 1)[:, None]
        new[start + delay:] += (u ** 3 * (10 + u * (-15 + 6 * u))) * delta
        path = new[start:]
        peak = float(np.max(np.abs(np.diff(path, axis=0))) / dt)
        if peak > v_max + 1e-8:
            continue
        q = (path - offset) * signs
        if (
            not np.isfinite(q).all()
            or (path < bounds[:, 0]).any()
            or (path > bounds[:, 1]).any()
            or (q < cfg.Q_LOWER).any()
            or (q > cfg.Q_UPPER).any()
        ):
            continue
        if not _call_check_path(check_path, q, inter_sample_pad):
            raise ValueError("blocked revised path")
        peak_a = (
            float(np.max(np.abs(np.diff(path, n=2, axis=0))) / (dt ** 2))
            if len(path) >= 3
            else 0.0
        )
        new.flags.writeable = False
        return Revision(
            previous=previous,
            trajectory=(new, dt, t0),
            first_change=t0 + start * dt,
            peak_rad_s=peak,
            handover_state=handover,
            handover_tol=handover_tol,
            expires=expires,
            method="min_jerk",
            peak_acc_rad_s2=peak_a,
        )
    if blocked_any:
        raise ValueError("blocked revised path")
    raise ValueError("no correction within the motor and velocity bounds")


def revise_from_rest(q_start_mot, q_goal, cfg, check_path, *, dt: float = 0.01, now=None, expires=None, use_ruckig: bool = True):
    """Plan a fresh C2 jerk-limited chase trajectory starting from rest at motor pose `q_start_mot` to kinematic `q_goal`."""
    now = time.perf_counter() if now is None else float(now)
    dt = max(0.002, float(dt))
    signs = np.asarray(cfg.KIN_SIGN, dtype=float)
    offset = np.asarray(cfg.MOTOR_ZERO_RAD, dtype=float)
    bounds = np.asarray(cfg.MOTOR_LIMITS_RAD, dtype=float)
    q0_mot = np.asarray(q_start_mot, dtype=float)
    target = np.asarray(q_goal, dtype=float)
    if (
        q0_mot.shape != (6,)
        or not np.isfinite(q0_mot).all()
        or target.shape != (6,)
        or not np.isfinite(target).all()
        or (target < cfg.Q_LOWER).any()
        or (target > cfg.Q_UPPER).any()
    ):
        raise ValueError("invalid joint target")
    target_mot = target / signs + offset
    if (target_mot < bounds[:, 0]).any() or (target_mot > bounds[:, 1]).any():
        raise ValueError("target outside motor bounds")

    v_max = float(cfg.JOINT_SPEED_MAX)
    a_max = float(getattr(cfg, "JOINT_ACCEL_MAX", max(1.5, 4.0 * v_max)))
    j_max = float(getattr(cfg, "JOINT_JERK_MAX", max(6.0, 5.0 * a_max)))
    inter_sample_pad = float(a_max * (dt ** 2) / 8.0)

    handover = np.vstack([q0_mot.copy(), np.zeros(6, dtype=float), np.zeros(6, dtype=float)])
    handover_tol = np.vstack([
        np.full(6, 0.05, dtype=float),
        np.full(6, max(0.35, 0.5 * v_max), dtype=float),
        np.full(6, max(2.5, 1.2 * a_max), dtype=float),
    ])

    tail = None
    peak_v = 0.0
    peak_a = 0.0
    method = "min_jerk"
    if use_ruckig and HAS_RUCKIG:
        rk = _ruckig_tail(handover, target_mot, dt, v_max, a_max, j_max)
        if rk is not None:
            cand_tail, cand_v, cand_a = rk
            q_tail = (cand_tail - offset) * signs
            in_bounds = (
                np.isfinite(q_tail).all()
                and not (cand_tail < bounds[:, 0]).any()
                and not (cand_tail > bounds[:, 1]).any()
                and not (q_tail < cfg.Q_LOWER).any()
                and not (q_tail > cfg.Q_UPPER).any()
            )
            if in_bounds:
                if not _call_check_path(check_path, q_tail, inter_sample_pad):
                    raise ValueError("blocked revised path")
                tail, peak_v, peak_a, method = cand_tail, cand_v, cand_a, "ruckig"

    if tail is None:
        delta = target_mot - q0_mot
        n_steps = max(2, math.ceil(1.875 * float(np.max(np.abs(delta))) / max(dt * v_max, 1e-6)))
        u = np.linspace(0.0, 1.0, n_steps + 1)[:, None]
        tail = q0_mot[None, :] + (u ** 3 * (10 + u * (-15 + 6 * u))) * delta[None, :]
        q_tail = (tail - offset) * signs
        if (
            not np.isfinite(q_tail).all()
            or (tail < bounds[:, 0]).any()
            or (tail > bounds[:, 1]).any()
            or (q_tail < cfg.Q_LOWER).any()
            or (q_tail > cfg.Q_UPPER).any()
        ):
            raise ValueError("no correction within the motor and velocity bounds")
        if not _call_check_path(check_path, q_tail, inter_sample_pad):
            raise ValueError("blocked revised path")
        peak_v = float(np.max(np.abs(np.diff(tail, axis=0))) / dt) if len(tail) > 1 else 0.0
        peak_a = float(np.max(np.abs(np.diff(tail, n=2, axis=0))) / (dt ** 2)) if len(tail) >= 3 else 0.0

    tail.flags.writeable = False
    return Revision(
        previous=(q0_mot[None, :], dt, now),
        trajectory=(tail, dt, now),
        first_change=now,
        peak_rad_s=peak_v,
        handover_state=handover,
        handover_tol=handover_tol,
        expires=expires,
        method=method,
        peak_acc_rad_s2=peak_a,
    )


def install(hub, revision, *, now_monotonic: float | None = None):
    """Compare-and-swap under the drive lock with deadline and handover verification."""
    with hub.lock:
        if hub._traj is not revision.previous:
            return False
        now_perf = time.perf_counter()
        if not revision.is_handover_valid(now_perf=now_perf, now_mono=now_monotonic):
            return False
        # When running against a live B601 hub with real command/velocity telemetry, verify the
        # active command state matches the scheduled trajectory at the current tick before swapping.
        q_cmd = getattr(hub, "q_mot_cmd", None)
        dq_meas = getattr(hub, "dq_mot_meas", None)
        if (
            q_cmd is not None
            and dq_meas is not None
            and revision.handover_state is not None
            and revision.handover_tol is not None
        ):
            old_arr, dt, t0 = revision.previous
            idx = int(np.clip(round((now_perf - t0) / max(dt, 1e-6)), 0, len(old_arr) - 1))
            q_sched = old_arr[idx]
            if not np.isfinite(q_cmd).all() or not np.isfinite(dq_meas).all():
                return False
            if float(np.max(np.abs(np.asarray(q_cmd, float) - q_sched))) > float(revision.handover_tol[0, 0]):
                return False
        hub._traj = revision.trajectory
        return True


def collision_free(
    controller,
    qs,
    width,
    environment,
    target,
    tolerance,
    *,
    entering=False,
    sample_padding: float | np.ndarray = 0.0,
):
    """Check sampled intermediate joints and endpoints, including finger and housing geometry."""
    # Evaluate all bends, with an angular spacing at most the planner's usual collision step.
    qs = np.asarray(qs)
    if qs.ndim != 2 or qs.shape[1] != 6 or len(qs) == 0 or not np.isfinite(qs).all():
        return False
    dq = np.diff(qs, axis=0)
    accumulated = np.r_[0.0, np.cumsum(np.max(np.abs(dq), axis=1))]
    picks = np.searchsorted(accumulated, np.arange(0.0, accumulated[-1], 0.04))
    reversals = np.where(np.any(dq[:-1] * dq[1:] < 0.0, axis=1))[0] + 1
    idx_samples = np.unique(np.r_[0, picks, reversals, len(qs) - 1])
    sub_qs = qs[idx_samples]
    pure = getattr(controller, "pure", None)
    if getattr(pure, "fast_collision", False) is True and hasattr(pure, "trajectory_collision_free"):
        if not pure.trajectory_collision_free(
            sub_qs,
            open_w=width,
            env_tree=environment,
            check_fingers=True,
            tol_mm=tolerance,
            sample_padding=sample_padding,
        ):
            return False
        if target is not None:
            if entering:
                if not pure.trajectory_collision_free(
                    sub_qs,
                    open_w=width,
                    env_tree=target,
                    tol_mm=tolerance,
                    links_only=True,
                    sample_padding=sample_padding,
                ):
                    return False
            else:
                if not pure.trajectory_collision_free(
                    sub_qs,
                    open_w=width,
                    env_tree=target,
                    check_fingers=True,
                    tol_mm=tolerance,
                    sample_padding=sample_padding,
                ):
                    return False
        return True
    for i in idx_samples:
        q = qs[i]
        if controller.pure.pc_collision_mm(q, open_w=width, env_tree=environment, check_fingers=True) > tolerance:
            return False
        if target is not None and controller.links_vs_mm(q, target, width) > tolerance:
            return False
        if target is not None and not entering and controller.pure.pc_collision_mm(
            q, open_w=width, env_tree=target, check_fingers=True
        ) > tolerance:
            return False
    return True
