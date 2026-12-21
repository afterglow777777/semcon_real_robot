"""Warm, paired timings on synthetic inputs. No driver, GPU, C build or Isaac."""

import argparse
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic

import numpy as np
from robot_model import RobotModel
from scipy.spatial import cKDTree

from .collision_bound import Stats, checked


def fixture():
    spec = spec_from_file_location(
        "semcon_rebot_planner", Path(__file__).resolve().parents[1] / "planner.py"
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    q = np.array([2.2, -1.779, -1.808, 1.346, 0.0, 0.0])
    return mod.PureRGBDController(RobotModel(), 0.05, q), np.array([q, np.zeros(6), np.zeros(6)])


def summary(records):
    p50, p95 = np.percentile(records, [50, 95], axis=0)
    return dict(
        n=len(records),
        old_ms=dict(p50=p50[0], p95=p95[0]),
        new_ms=dict(p50=p50[1], p95=p95[1]),
        speedup_p50=p50[0] / p50[1],
    )


def run(arms, state, mode, seed, n):
    from .single import transport

    arm = arms[0]
    ref = arm.model.fk(state[0])
    rng = np.random.default_rng(seed)
    points = rng.uniform([0.30, 0.05, 0.08], [0.45, 0.20, 0.24], (20000 if mode == "dense" else 400, 3))
    held = rng.uniform(-0.02, 0.02, (128, 3)) if mode == "dense" else None
    tree = cKDTree(points)
    obs = np.eye(4)
    obs[:3, 3] = ref[:3, 3]
    records = []
    for i in range(n):
        new = obs.copy()
        new[:3, 3] += rng.uniform(-0.01, 0.01, 3)
        if mode == "long":
            goal = state[0].copy()
            goal[0] -= rng.uniform(0.45, 0.65)
            new = arm.model.fk(goal) @ np.linalg.inv(ref) @ obs
        row = {}
        plans = []
        for k in (0, 1) if i % 2 else (1, 0):
            t = monotonic()
            tcp = transport(obs, new, ref)
            result = arms[k].replan(
                state,
                tcp,
                revision=("fixture", i, 1),
                expires=t + 2,
                tree=tree,
                open_w=0.04,
                held_pts_tcp=held,
            )
            row[k] = 1000 * (monotonic() - t)
            plans.append(result)
        np.testing.assert_array_equal(plans[0].times, plans[1].times)
        np.testing.assert_array_equal(plans[0].states, plans[1].states)
        records.append([row[0], row[1]])
    return summary(records)


def check_path(checker, state, mode, seed, n, arms):
    q = state[0]
    rng = np.random.default_rng(seed)
    pts = rng.uniform([0.30, 0.05, 0.08], [0.45, 0.20, 0.24], (20000 if mode == "dense" else 400, 3))
    held = rng.uniform(-0.02, 0.02, (128, 3)) if mode == "dense" else None
    base = cKDTree(pts)
    records = []
    allowed = whole = refined = 0
    for i in range(n):
        large = mode in ("long", "mid_hit")
        goal = checker.model.fk(q)
        goal[:3, 3] += rng.uniform(-0.01, 0.01, 3)
        dq = np.zeros(6)
        if large:
            dq[0] = -rng.uniform(0.45, 0.65)
            goal = checker.model.fk(q + dq)
        if arms:
            ref = arms[0].replan(
                state,
                goal,
                revision=("offline", i, 1),
                expires=monotonic() + 3,
                tree=base,
                open_w=0.04,
                held_pts_tcp=held,
            )
            samples = ref.states[:, 0]
            pad = arms[0].limits[1] * np.diff(ref.times).max() ** 2 / 8
        else:
            # A separate portable fixture. It does not measure IK or Ruckig.
            if not large:
                dq = rng.uniform(-0.02, 0.02, 6)
            u = np.linspace(0, 1, 156 if large else 65)
            samples = q + np.outer(u * u * (3 - 2 * u), dq)
            pad = 0.0
        tree = base
        if mode in ("near", "mid_hit"):
            T = checker.model.fk(samples[len(samples) // 2])
            spot = T[:3, 3] + (0.02 if mode == "mid_hit" else 0.037) * T[:3, 0]
            tree = cKDTree(np.vstack([pts, spot]))
        times = {}
        answers = {}
        for depth in [-1, 2] if i % 2 else [2, -1]:
            stats = Stats()
            t = monotonic()
            answers[depth] = checked(
                checker, q, samples, tree, 0.04, held, stats=stats, depth=depth, padding=pad
            )
            times[depth] = 1000 * (monotonic() - t)
            if depth == 2:
                whole += int(stats.certified == 1 and stats.tests == 1)
                refined += stats.fallback_samples
        if answers[-1] != answers[2] or (mode == "mid_hit" and answers[2]):
            raise AssertionError((mode, i, answers))
        allowed += int(answers[2])
        records.append([times[-1], times[2]])
    return dict(summary(records), allowed=allowed, whole=whole, scalar_rechecks=refined)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--collision-only", action="store_true", help="NumPy/SciPy only, synthetic joint curves"
    )
    parser.add_argument("--json", type=Path, help="save the paired statistics")
    opts = parser.parse_args()
    checker, state = fixture()
    arms = []
    if not opts.collision_only:
        try:
            from .single import SingleArm

            arms = [
                SingleArm(checker, np.repeat([[1.0], [2.0], [10.0]], 6, axis=1), fast_collision=use)
                for use in [False, True]
            ]
        except (ImportError, OSError) as exc:
            raise SystemExit(f"{exc} — configure UFCA/Ruckig or use --collision-only") from exc
    modes = ["short", "long", "dense", "near", "mid_hit"]
    for mode in modes:
        check_path(checker, state, mode, 123, 3, arms)
        if arms and mode in modes[:3]:
            run(arms, state, mode, 123, 3)
    print("READY - warmup excluded. Synthetic, cached tree. Timings in ms.", flush=True)
    results = {
        "fixture": "ruckig" if arms else "synthetic_joint_curve",
        "collision": {},
        "single_segment": {},
    }

    def show(kind, mode, row):
        results[kind][mode] = row
        old, new = row["old_ms"], row["new_ms"]
        print(
            f"{kind:14} {mode:8} P50 {old['p50']:7.3f} -> {new['p50']:7.3f}  P95 {old['p95']:7.3f} -> {new['p95']:7.3f}   {row['speedup_p50']:.1f}x",
            flush=True,
        )

    for mode in modes:
        show("collision", mode, check_path(checker, state, mode, 909, 30, arms))
    if arms:
        for mode in modes[:3]:
            show("single_segment", mode, run(arms, state, mode, 909, 30))
    if opts.json:
        opts.json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
