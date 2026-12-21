"""Alternating full and observed GPU passes on synthetic depth profiles."""

import os
import sys
import time

import numpy as np
import torch
from conspace.sim import grounding as GR


def gpu():
    os.environ["TASKGEO_FROZEN_ROOT"] = str(GR.VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1")
    os.environ["RGI14_GEOMETRY_CONFIG"] = str(GR.VENDOR / "models" / "gripper_cheap" / "gripper.json")
    sys.path.insert(0, str(GR.VENDOR / "taskgeo_backend_pkg"))
    from .taskgeo import ObservedPlanner, building

    with building():
        geo = GR.TaskGeoGrasp()
    if not isinstance(geo.planner, ObservedPlanner):
        raise RuntimeError("unexpected backend")
    return geo


def scenes():
    # Orthogonal depth profiles of upright blocks, cylinders and a partial edge, point-sampled with z-buffering.
    for i in range(12):
        a = 0.4 + (i // 3) * 0.23
        C = np.eye(4)
        C[:3, 3] = [0.52 * np.sin(a), 0, 0.52 * np.cos(a)]
        z = -C[:3, 3] / 0.52
        C[:3, :3] = np.column_stack(([0, -1, 0], np.cross(z, [0, -1, 0]), z))
        x, y = np.meshgrid(np.arange(-0.11, 0.11, 0.002), np.arange(-0.11, 0.11, 0.002))
        table = np.c_[x.ravel(), y.ravel(), 0 * x.ravel()]
        z, h = np.meshgrid(np.linspace(0, 0.085, 74), np.linspace(0, 2 * np.pi, 240, endpoint=False))
        r = np.ones_like(h) if i % 3 == 0 else 1 / np.maximum(abs(np.cos(h)), abs(np.sin(h)))
        obj = np.c_[(0.024 * r * np.cos(h)).ravel(), (0.032 * r * np.sin(h)).ravel(), z.ravel()]
        r, h = np.meshgrid(np.linspace(0.001, 1, 32), np.linspace(0, 2 * np.pi, 200, endpoint=False))
        if i % 3:
            r /= np.maximum(abs(np.cos(h)), abs(np.sin(h)))
        obj = np.r_[
            obj,
            np.c_[(0.024 * r * np.cos(h)).ravel(), (0.032 * r * np.sin(h)).ravel(), np.full(r.size, 0.085)],
        ]
        if i % 3 == 2:
            obj = obj[obj[:, 1] < 0.014]
        rel = (obj - C[:3, 3]) @ C[:3, :3]
        uv = np.round(520 * rel[:, :2] / rel[:, 2:]).astype(int)
        idx = rel[:, 2].argsort()
        obj = obj[idx[np.unique(uv[idx], axis=0, return_index=True)[1]]]
        yield f"proxy_{i}", np.r_[obj, table], C, obj


def warmup(geo):
    _, *first = next(scenes())
    for off in (False, True):
        geo.planner.observed_only = off
        geo.plan(*first, top_down=True)
    torch.cuda.synchronize()


def run(geo=None):
    if geo is None:
        geo = gpu()
        warmup(geo)

    def one(args, off):
        geo.planner.observed_only = off
        torch.cuda.synchronize()
        t = time.perf_counter()
        candidates, _ = geo.plan(*args, top_down=True)
        torch.cuda.synchronize()
        ms = 1e3 * (time.perf_counter() - t)
        return ms, [tuple(x["T"][:3].round(6).ravel()) for x in candidates]

    times = []
    same = top = 0
    for i, (label, *args) in enumerate(scenes()):
        order = [False, True, True, False]
        results = [one(args, off ^ (i % 2 == 1)) for off in order]
        if i % 2:
            results = [results[j] for j in [1, 0, 3, 2]]
        (a, p), (b, q), (c, r), (d, s) = results
        if not p or not q or p != s or q != r:
            raise RuntimeError(f"empty or unstable ranking on {label}")
        times.append([(a + d) / 2, (b + c) / 2])
        same += sorted(p) == sorted(q)
        top += p[0] == q[0]
    geo.planner.observed_only = True
    print(
        "n",
        len(times),
        "full/observed p50,p95 ms",
        np.percentile(times, [50, 95], axis=0),
        "same set",
        same,
        "same top1",
        top,
    )


if __name__ == "__main__":
    run()
