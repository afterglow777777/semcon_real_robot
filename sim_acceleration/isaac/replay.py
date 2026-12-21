"""Offline motion replay from a saved F1 RGB-D frame. Does not load Isaac or any drivers."""

import sys
import time

import numpy as np
import torch

from ..bench_taskgeo import gpu
from ..timing import HZ, NODE, rollout
from . import vision
from .arm import BODY, VMAX, Scene
from .axis import free_cells
from .choose import Choice, contacts, slots
from .follow import Program, join
from .motion import NoPlan, home
from .world import World


def replay(frame, trials=30):
    geo = gpu()
    park = np.stack([home[i] + np.array([1.44 * (-1) ** i, 0, 0, 0, 0, 0]) for i in (0, 1)])
    r = np.random.default_rng(0)
    res, fails, ms = [], {}, []
    times = []
    z = np.load(frame)
    W = World(z["rgb"], z["depth"], park)
    D = W.drawer()
    things = {o["id"]: o for o in W.items}
    sc = Scene(W.solid, D)
    sl = slots(things, D)
    for k, o in things.items():
        sc.boxes[k] = (*o["xy"], o["yaw"], o["w"], o["d"], o["top"])
        sc.boxes["slot", k] = (*sl[k], 0.0, max(o["w"], o["d"]), max(o["w"], o["d"]), D["floor"] + o["top"])
    C = Choice(sc, park, park, rim=D["top"])
    C.add_all(things, {k: contacts(geo, W, o, vision.T)[0] for k, o in things.items()}, sl, D)
    C.link()
    C.maps()
    best, d = C.search(list(things))
    P0 = Program(C, d)
    assert np.array_equal(P0.F, C.grid(C.chain(0, d[0]), C.chain(1, d[1])))
    boxes = dict(sc.boxes)
    for trial in range(-3, trials):
        if trial == 0:
            r = np.random.default_rng(0)
            res, fails, ms, times = [], {}, [], []
            torch.cuda.synchronize()
            print("READY. Initialization and warmup excluded.")
        sc.boxes = dict(boxes)
        i = int(r.integers(2))
        closes = [e for e in P0.events[i] if e["kind"] == "close"]
        e = closes[r.integers(len(closes))]
        k = e["k"]
        o = things[k]
        j = next(a for a, s in enumerate(P0.seg[i]) if s["event"] == ("close", k))
        x = np.zeros(2)
        X, good = rollout(P0.V)
        assert good
        a0 = P0.at[i][j]
        s = a0 + r.uniform(-0.3, 0.6) * (e["start"] - a0)
        t = np.flatnonzero(X[:, i] >= max(0, s))[0]
        x = X[t].copy()
        a, l = r.uniform(0, 2 * np.pi), r.uniform(0.01, 0.06)
        new = dict(
            o, xy=o["xy"] + l * np.array([np.cos(a), np.sin(a)]), yaw=o["yaw"] + r.uniform(-0.44, 0.44)
        )
        ahead = x + 5 * (np.arange(2) == i)
        torch.cuda.synchronize()
        t = time.perf_counter()
        try:
            P = P0.moved(i, ("close", k), new, ahead)
        except NoPlan as z_:
            torch.cuda.synchronize()
            times.append(1e3 * (time.perf_counter() - t))
            c = str(z_).split(" [")[0].split(" -")[0]
            fails[c] = fails.get(c, 0) + 1
            continue
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t))
        ms.append(times[-1])
        T0, T1 = (
            BODY[i].frames(p.q[i][[q["start"] * NODE + 3]])[0, 6]
            for p, q in ((P0, e), (P, next(v for v in P.events[i] if v["k"] == k and v["kind"] == "close")))
        )
        dy = new["yaw"] - o["yaw"]
        c, s_ = np.cos(dy), np.sin(dy)
        Rz = np.array([[c, -s_], [s_, c]])
        pos = np.linalg.norm(Rz.T @ (T1[:2, 3] - new["xy"]) - (T0[:2, 3] - o["xy"])) + abs(
            T1[2, 3] - T0[2, 3]
        )
        rot = np.abs(T1[:2, :2] - Rz @ T0[:2, :2]).max()
        n0 = int(ahead[i]) * NODE
        same = np.abs(P.q[i][:n0] - P0.q[i][:n0]).max() if n0 else 0.0
        speed = (np.abs(np.diff(P.q[i], axis=0)).max(0) * HZ / VMAX).max()
        full = free_cells(join([s["Z"] for s in P.seg[0]]), join([s["Z"] for s in P.seg[1]])).cpu().numpy()
        cut = [0, 0]
        cut[1 - i] = int(x[1 - i])
        diff = int((full != P.F)[cut[0] :, cut[1] :].sum())
        if diff or pos > 1e-5 or rot > 1e-5 or same > 1e-10 or speed > 1.00001:
            raise AssertionError((diff, pos, rot, same, speed))
        res.append((pos, rot, same, speed, diff))
    print("accepted", len(ms), "refused", fails, "all p50/p95 ms", np.percentile(times, [50, 95]))
    if not ms:
        raise RuntimeError("no validated local update")
    print(
        "accepted p50/p95 ms",
        np.percentile(ms, [50, 95]),
        "max errors (m, rotation entry, prefix rad, v/vmax, map diffs)",
        np.max(res, axis=0),
    )


if __name__ == "__main__":
    replay(sys.argv[1])
