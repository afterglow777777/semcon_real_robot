"""Offline FK replay of two joint paths, with no camera, motor or planner connection.

Input NPZ keys: left_q, right_q (N×6 radians), dt_s (scalar), left_open_m and
right_open_m (scalar or N gaps), optional coupled (boolean). Output poses use
the left robot's base frame. Example:

    python dual_replay.py phase.npz --save-to replay.npz --coupled
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np
from scipy.spatial.transform import Rotation

import dual_motion as D
from robot_model import LINKS


_FRAMES = ("base_link", *LINKS, "G", "F1", "F2")
_SCOPE = "offline kinematic replay only, no dynamics, payload, scene checks or hardware"


def _read_arm(q, gap):
    q, gap = np.array(q, float, copy=True), np.asarray(gap, float)
    if q.ndim != 2 or q.shape[1] != 6 or not len(q):
        raise ValueError("each arm requires a nonempty N×6 joint path")
    if gap.ndim == 0:
        gap = np.full(len(q), float(gap))
    if gap.shape != (len(q),):
        raise ValueError("each opening must be a scalar or match its own path length")
    return np.column_stack((q, gap))


def _hold(path, n):
    return np.pad(path, ((0, n - len(path)), (0, 0)), mode="edge")


def _poses(model, path, base, keep_links):
    poses = np.empty((len(path), 4, 4))
    links = np.empty((len(path), len(_FRAMES), 4, 4)) if keep_links else None
    for i, row in enumerate(path):
        if keep_links:
            frames = model.frames(row[:6], open_w=row[6])
            frames["base_link"] = np.eye(4)
            links[i] = base @ np.stack([frames[name] for name in _FRAMES])
            poses[i] = links[i, _FRAMES.index("G")]
        else:
            poses[i] = base @ model.fk(row[:6])
    return poses, links


def _check_coupling(model, left, right, base, left_tcp, right_tcp):
    """Check the initial left-TCP-to-right-TCP transform along the interpolated paths."""
    pos_tol = float(getattr(D.C, "DUAL_COUPLED_POS_TOL_M", .003))
    rot_tol = float(getattr(D.C, "DUAL_COUPLED_ROT_TOL_RAD", np.deg2rad(1.)))
    if not np.isfinite([pos_tol, rot_tol]).all() or min(pos_tol, rot_tol) <= 0:
        raise ValueError("coupling tolerances must be finite and positive")
    rel = np.linalg.inv(left_tcp) @ right_tcp
    ref = rel[0]
    report = dict(enabled=True, ok=False, reference="initial left TCP to right TCP",
                  position_tolerance_m=pos_tol, rotation_tolerance_rad=rot_tol,
                  max_position_error_m=0., max_rotation_error_rad=0., checked_poses=0)

    def orientation(T):
        # Remove the slight non-orthogonality of the rounded camera calibration
        # before measuring an angle, while preserving calibrated translations.
        u, _, vt = np.linalg.svd(T[:3, :3])
        return u @ vt

    inverse_ref = orientation(ref).T

    def measure(T, index):
        pos = float(np.linalg.norm(T[:3, 3] - ref[:3, 3]))
        rot = float(Rotation.from_matrix(orientation(T) @ inverse_ref).magnitude())
        report["checked_poses"] += 1
        report["max_position_error_m"] = max(pos, report["max_position_error_m"])
        report["max_rotation_error_rad"] = max(rot, report["max_rotation_error_rad"])
        if pos > pos_tol or rot > rot_tol:
            report.setdefault("failed_at_sample", index)
        return np.array([pos, rot, np.linalg.norm(T[:3, 3])])

    errors = np.array([measure(T, i) for i, T in enumerate(rel)])
    if "failed_at_sample" in report:
        return report

    # Bound TCP travel by summing the offsets along its kinematic chain.
    # When the endpoints alone cannot certify an interval, check its midpoint
    # and subdivide. An unresolved interval is rejected, never assumed clear.
    reach = np.empty(6)
    reach[5] = np.linalg.norm((model.post[5] @ model.T_tool)[:3, 3])
    for j in range(4, -1, -1):
        reach[j] = reach[j + 1] + np.linalg.norm((model.post[j] @ model.pre[j + 1])[:3, 3])
    stretch = np.linalg.norm(base[:3, :3], ord=2)

    def certify(a, b, ea, eb, index, span, depth=0):
        half = np.abs(b - a) * .5
        dleft, dright = half.sum(axis=1)
        pos, rot, distance = np.maximum(ea, eb)
        drift = half[0] @ reach + stretch * (half[1] @ reach) + distance * dleft
        if pos + drift <= pos_tol and rot + dleft + dright <= rot_tol:
            return True
        if depth >= 14:
            report.update(unresolved=True, failed_at_sample=index)
            return False
        mid, step = .5 * (a + b), span * .5
        T = np.linalg.inv(model.fk(mid[0])) @ base @ model.fk(mid[1])
        em = measure(T, index + step)
        return ("failed_at_sample" not in report
                and certify(a, mid, ea, em, index, step, depth + 1)
                and certify(mid, b, em, eb, index + step, step, depth + 1))

    q = np.stack((left[:, :6], right[:, :6]), axis=1)
    report["ok"] = all(certify(q[i], q[i + 1], errors[i], errors[i + 1], i, 1.)
                       for i in range(len(q) - 1))
    return report


def _write_npz(target, arrays, report):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as f:
            tmp = Path(f.name)
            np.savez_compressed(f, **arrays, dt_s=report["dt_s"], coupled=report["coupled"],
                                frame=report["frame"], frame_names=_FRAMES,
                                report_json=json.dumps(report, ensure_ascii=False, allow_nan=False))
        os.replace(tmp, target)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def replay_joint_phase(left_q, right_q, dt_s, *, left_open_m, right_open_m,
                       coupled=False, save_to=None) -> dict:
    """Replay only validated synced trajectories. The shorter arm holds its last joints and gap."""
    report = dict(ok=False, reason="invalid_input", offline=True, scope=_SCOPE, frame="left_base")
    try:
        if not isinstance(coupled, (bool, np.bool_)):
            raise ValueError("coupled must be boolean")
        report.update(coupled=bool(coupled), coupling=dict(enabled=bool(coupled)))
        target = None if save_to is None else Path(save_to)
        if target is not None and target.suffix.lower() != ".npz":
            raise ValueError("save_to must name an .npz file")
        left = _read_arm(left_q, left_open_m)
        right = _read_arm(right_q, right_open_m)
        n = max(len(left), len(right))
        report.update(samples=n, hold_samples=dict(left=n - len(left), right=n - len(right)))
        L, R = _hold(left, n), _hold(right, n)
        if np.ndim(dt_s) != 0 or isinstance(dt_s, (bool, np.bool_)):
            raise ValueError("dt_s must be a positive scalar")
        dt = float(dt_s)
        joint = D.joint_path_report(L[:, :6], R[:, :6], dt, left_open_m=L[:, 6], right_open_m=R[:, 6])
        report["joint_report"] = joint
        if not joint["ok"]:
            report.update(reason=joint["reason"])
            return report
        if not np.isfinite((n - 1) * dt):
            raise ValueError("invalid trajectory duration")
        report.update(dt_s=dt, duration_s=(n - 1) * dt)
        # Reuse the same motor mapping as the checks, including the actual
        # right-J6 command at the rounded end stop.
        a = D._arm_path("left", L[:, :6], L[:, 6], dt, {})
        b = D._arm_path("right", R[:, :6], R[:, 6], dt, {})
        if a is None or b is None:
            raise ValueError("joint mapping changed during validation")
        model = D._geometry(D.C)[0]
        base = D._front("left") @ np.linalg.inv(D._front("right"))
        left_tcp, left_links = _poses(model, a, np.eye(4), target is not None)
        right_tcp, right_links = _poses(model, b, base, target is not None)
        if coupled:
            coupling = _check_coupling(model, a, b, base, left_tcp, right_tcp)
            report["coupling"] = coupling
            if not coupling["ok"]:
                report.update(reason="coupling_unresolved" if coupling.get("unresolved") else "coupling_error")
                return report
        data = dict(time_s=np.arange(n) * dt, left_q=a[:, :6], right_q=b[:, :6],
                    left_open_m=a[:, 6], right_open_m=b[:, 6], left_tcp=left_tcp, right_tcp=right_tcp)
        if target is not None:
            arrays = dict(**data, left_links=left_links, right_links=right_links,
                          left_q_requested=L[:, :6], right_q_requested=R[:, :6],
                          T_left_base_right_base=base)
            _write_npz(target, arrays, dict(report, ok=True, reason="ok"))
            report["save_to"] = str(target)
        report.update(ok=True, reason="ok", trajectory={k: v.tolist() for k, v in data.items()})
    except (TypeError, ValueError, KeyError, ArithmeticError, AttributeError, np.linalg.LinAlgError) as exc:
        report.update(reason="invalid_input", detail=str(exc))
    except (OSError, RuntimeError) as exc:
        report.update(reason="replay_error", detail=str(exc))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate and replay a synchronized dual-arm NPZ offline.")
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--save-to", "--save_to", type=Path, help="write validated FK data to .npz")
    parser.add_argument("--coupled", action="store_true", help="require a constant relative TCP pose")
    args = parser.parse_args(argv)
    try:
        if args.input.suffix.lower() != ".npz":
            raise ValueError("expected an .npz input")
        if args.save_to is not None and args.input.resolve() == args.save_to.resolve():
            raise ValueError("input and output must be different files")
        with np.load(args.input, allow_pickle=False) as f:
            coupled = f["coupled"].item() if "coupled" in f else False
            kwargs = {k: f[k] for k in ("left_q", "right_q", "left_open_m", "right_open_m")}
            dt = f["dt_s"].item()
        result = replay_joint_phase(**kwargs, dt_s=dt, coupled=args.coupled or coupled, save_to=args.save_to)
        result.pop("trajectory", None)
    except (KeyError, ValueError, TypeError, OSError, EOFError, BadZipFile) as exc:
        result = dict(ok=False, offline=True, reason="invalid_input", detail=str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
