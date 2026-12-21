"""Synthetic differential checks. Only NumPy and SciPy are needed."""

import numpy as np
from scipy.spatial import cKDTree

from .bench_collision import fixture
from .collision_bound import Stats, checked


def check():
    checker, state = fixture()
    rng = np.random.default_rng(738)
    allowed = 0
    certs = 0
    for i in range(300):
        m = checker.model
        q = np.clip(state[0] + rng.normal(0.0, 0.28, 6), m.q_lo, m.q_hi)
        amplitude = rng.uniform(0.01, 0.4)
        path = np.clip(
            q + np.outer(np.linspace(0, 1, 30), rng.uniform(-amplitude, amplitude, 6)), m.q_lo, m.q_hi
        )
        if i % 5 == 0:
            path = path[::3]
        jaw = rng.uniform(0.005, 0.09)
        f = m.frames(path[rng.integers(len(path))], jaw)
        cloud = rng.uniform([0.30, 0.05, 0.08], [0.45, 0.20, 0.24], (60, 3))
        payload = None
        checker.table_z = 0.05
        mode = i % 6
        if mode == 0:
            h = m.link_hulls[rng.integers(len(m.link_hulls))]
            H = f[h["body"]]
            p = h["V"][rng.integers(len(h["V"]))]
            cloud[0] = H[:3, :3] @ p + H[:3, 3] + rng.normal(0.0, 0.006, 3)
        if mode == 1:
            cloud[0] = f["F2"][:3, 3] + rng.normal(0.0, 0.012, 3)
        if mode == 2:
            payload = rng.uniform(-0.06, 0.06, (50, 3))
            cloud[0] = f["G"][:3, :3] @ payload[0] + f["G"][:3, 3] + rng.normal(0.0, 0.01, 3)
        if mode == 3:
            checker.table_z = rng.uniform(0.05, 0.18)
        if mode == 4:
            cloud = f["G"][:3, 3] + rng.normal(0.0, 0.05, (200, 3))
        args = checker, q, path, cKDTree(cloud), jaw, payload
        expected = checked(*args, stats=Stats(), depth=-1)
        s = Stats()
        actual = checked(*args, stats=s)
        if expected != actual:
            raise AssertionError((i, expected, actual))
        allowed += int(actual)
        certs += int(s.certified > 0)
    print(
        "stress matched 300/300, clear",
        allowed,
        "rejected",
        300 - allowed,
        "cases using interval exclusions",
        certs,
    )


if __name__ == "__main__":
    check()
