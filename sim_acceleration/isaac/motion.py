"""Elfin 3 + PGI cheap pads. World m, rad, s. Pair is always [left, right]."""

import numpy as np
from conspace.sim.collision import ArmModel
from conspace.sim.kin import ROOT, ArmKin
from ruckig import InputParameter, Ruckig, Trajectory
from scipy.interpolate import CubicSpline

assets = ROOT / "assets/robots"
kin = ArmKin(assets / "elfin_kin.json")
base = np.array([[0, 0.25, 0], [0, -0.25, 0]])
home = np.tile(np.deg2rad([0, -3.5, 57.7, 0, 118.8, 90]), (2, 1))
down = np.diag([1.0, -1.0, -1.0])
models = []
for p in base:
    T = np.eye(4)
    T[:3, 3] = p
    models.append(ArmModel(kin, assets / "elfin_collision.json", T))


def fk(q):
    return np.array([m.link_frames(x)[1][:3, 3] for m, x in zip(models, q)])


class NoPlan(Exception):
    pass


from ..ik import algebraic, make

ufca = make(kin)


def solve(i, p, q, R=down):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p - base[i]
    x = algebraic(ufca, kin, T, q)
    if x is None:
        raise NoPlan("UFCA no verified IK")
    return x


def ik(p, q):
    return np.stack([solve(i, p[i], q[i]) for i in range(2)])


vlim = np.tile([1.1] * 3 + [1.45] * 3, (2, 1))


def joint(q0, q1):
    par = InputParameter(12)
    par.current_position = q0.flatten().tolist()
    par.target_position = q1.flatten().tolist()
    par.max_velocity = vlim.flatten().tolist()
    par.max_acceleration = [2.8] * 12
    par.max_jerk = [15.0] * 12
    tr = Trajectory(12)
    Ruckig(12).calculate(par, tr)
    return np.array(
        [tr.at_time(t)[0] for t in np.linspace(0, tr.duration, max(2, int(np.ceil(tr.duration * 120)) + 1))]
    ).reshape(-1, 2, 6)


def smooth(s):
    return s**3 * (10 - 15 * s + 6 * s * s)


def cart(q0, goal, seconds, bow=(0.0, 0.0), delay=0.0, n=28):
    start = fk(q0)
    u = np.linspace(0, 1, n + 1)
    qs = [q0]
    for t in u[1:]:
        s = smooth(np.clip((t - np.maximum([delay, -delay], 0)) / (1 - abs(delay)), 0, 1))
        p = start + (goal - start) * s[:, None]
        p[:, 0] += np.asarray(bow) * 4 * s * (1 - s)
        qs.append(ik(p, qs[-1]))
    spl = CubicSpline(u, qs, bc_type="clamped")
    ts = np.linspace(0, 1, n * 8 + 1)
    span = max(
        seconds,
        np.max(abs(spl(ts, 1)) / vlim),
        np.sqrt(np.max(abs(spl(ts, 2))) / 3.8),
        np.cbrt(np.max(abs(spl(ts, 3))) / 45),
    )
    seq = spl(np.linspace(0, 1, int(np.ceil(120 * span)) + 1))
    if np.any(seq < kin.LOWER) or np.any(seq > kin.UPPER):
        raise NoPlan("joint limits")
    return seq
