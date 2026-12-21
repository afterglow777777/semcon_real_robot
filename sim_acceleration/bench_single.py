"""Reproducible synthetic benchmark using the repository reBot model. Never imports drivers."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import monotonic

import numpy as np
from robot_model import RobotModel

from .ik import verified_batch
from .single import SingleArm, transport


def setup():
    # The TaskGeo vendor also imports a top-level module named planner.
    spec = spec_from_file_location("semcon_rebot_planner", Path(__file__).resolve().parents[1] / "planner.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = RobotModel()
    q = np.array([2.2, -1.779, -1.808, 1.346, 0.0, 0.0])  # tests/fake_config.py
    checker = mod.PureRGBDController(model, 0.05, q)
    arm = SingleArm(checker, np.repeat([[1.0], [2.0], [10.0]], 6, axis=1))
    state = np.array([q, np.zeros(6), np.zeros(6)])
    pts = np.array([[0.38, 0.15 + 0.002 * i, 0.20 + 0.002 * j] for i in range(20) for j in range(20)])
    tree = checker._build_env_tree(pts.tolist())
    return arm, state, tree


def run(with_taskgeo=False):
    arm, state, _ = setup()
    modes = ("short", "long", "dense_payload")
    if with_taskgeo:
        from . import bench_taskgeo

        geo = bench_taskgeo.gpu()
        bench_taskgeo.warmup(geo)
    model = arm.model
    rng = np.random.default_rng(314)
    samples = rng.uniform(model.q_lo, model.q_hi, (64, 6))
    targets = np.stack([model.fk(q) for q in samples])
    verified_batch(arm.solver, model, targets, state[0])
    for mode in modes:
        profile(arm, state, mode, warmup=True)
    print("READY. Initialization and warmup excluded.")
    times = []
    for _ in range(10):
        t = monotonic()
        answers = verified_batch(arm.solver, model, targets, state[0])
        times.append(1000 * (monotonic() - t))
    print(
        "FK round trips",
        sum(x is not None for x in answers),
        "/64, verified batch p50/p95 ms",
        np.percentile(times, [50, 95]),
    )

    for mode in modes:
        profile(arm, state, mode)
    if with_taskgeo:
        bench_taskgeo.run(geo)


def profile(arm, state, mode, warmup=False):
    ref = arm.model.fk(state[0])
    rng = np.random.default_rng(123 if warmup else 909)
    points = rng.uniform(
        [0.30, 0.05, 0.08], [0.45, 0.20, 0.24], (20000 if mode == "dense_payload" else 400, 3)
    ).tolist()
    held = rng.uniform(-0.02, 0.02, (128, 3)) if mode == "dense_payload" else None
    obs = np.eye(4)
    obs[:3, 3] = ref[:3, 3]
    data = []
    for i in range(2 if warmup else 30):
        start = monotonic()
        tree = arm.checker._build_env_tree(points)
        ready = monotonic()
        new = obs.copy()
        new[:3, 3] += rng.uniform(-0.01, 0.01, 3)
        if mode == "long":
            goal = state[0].copy()
            goal[0] -= rng.uniform(0.45, 0.65)
            new = arm.model.fk(goal) @ np.linalg.inv(ref) @ obs
        t = monotonic()
        tcp = transport(obs, new, ref)
        row = {"build_tree": 1000 * (ready - start), "transport": 1000 * (monotonic() - t)}
        plan = arm.replan(
            state,
            tcp,
            revision=("fixture", i, 1),
            expires=start + 2,
            tree=tree,
            open_w=0.04,
            held_pts_tcp=held,
            timings=row,
        )
        row["total_cached"] = 1000 * (monotonic() - t)
        row["samples"] = len(plan.times)
        row["distance_mm"] = 1000 * np.linalg.norm(tcp[:3, 3] - ref[:3, 3])
        row["motion_s"] = plan.times[-1]
        data.append(row)
        np.testing.assert_allclose(arm.model.fk(plan.states[-1, 0]), tcp, atol=1e-5)
    if warmup:
        return
    print(mode, "n=30 p50/p95 (ms unless labeled)")
    for key in data[0]:
        print(key, np.percentile([x[key] for x in data], [50, 95]).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-taskgeo", action="store_true")
    run(parser.parse_args().with_taskgeo)
