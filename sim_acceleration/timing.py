"""Two path progress coordinates. No driver, robot model or GPU required."""

import ctypes as ct
from pathlib import Path

import numpy as np

LIB = ct.CDLL(str(Path(__file__).with_name("libaxis.so")))
_d, _v, _i = ct.c_double, ct.c_void_p, ct.c_int
LIB.axis_value.argtypes, LIB.axis_value.restype = [_v, _i, _i, _v], None
LIB.axis_step.argtypes = [_v, _i, _i, _v, _v, _v, _d, _d, _d]
LIB.axis_rollout.argtypes = [_v, _i, _i, _v, _i, _d, _d, _d]
LIB.axis_profile.argtypes, LIB.axis_profile.restype = [_v, _v, _v, _d, _d, _i, _i, _v], None
_p = lambda a: a.ctypes.data
HZ, NODE = 120, 6  # control ticks per second, ticks per node (0.05 s)
M0 = 0.012  # least gap between the arms (m), as in v1
ACC = 2.5  # change of progress speed per second


def constrain(F, order=()):
    """order: (arm, p, q): `arm` may pass node p only once the other arm is at node q."""
    for arm, p, q in order:
        if arm == 0:
            F[p + 1 :, :q] = False
        else:
            F[:q, p + 1 :] = False
    return F


def value(F):
    """Free = True. V contains the remaining discrete steps, infinity if unreachable."""
    F = np.asarray(F)
    if F.ndim != 2 or F.dtype != np.bool_ or not F.size:
        raise ValueError("expected nonempty 2D bool map")
    F = np.ascontiguousarray(F, np.uint8)
    V = np.empty(F.shape, np.float32)
    LIB.axis_value(_p(F), *F.shape, _p(V))
    return V


def _check(V, dt, acc):
    if (
        not isinstance(V, np.ndarray)
        or V.ndim != 2
        or not V.size
        or V.dtype != np.float32
        or not V.flags.c_contiguous
    ):
        raise ValueError("use the map returned by value()")
    if not (0.0001 <= dt <= 1 and 0.01 <= acc <= 100):
        raise ValueError("invalid timestep or acceleration")


def step(V, x, v, gate, dt=1 / 40, acc=ACC):
    """Update progress and speed in place. False means no admissible step."""
    _check(V, dt, acc)
    for z in (x, v):
        if (
            not isinstance(z, np.ndarray)
            or z.dtype != np.float64
            or z.shape != (2,)
            or not z.flags.c_contiguous
            or not z.flags.writeable
        ):
            raise ValueError("expected writable contiguous double pair")
    gate = np.ascontiguousarray(gate, dtype=float)
    if gate.shape != (2,) or np.isnan(gate).any() or (gate < 0).any() or np.shares_memory(x, v):
        raise ValueError("invalid gate or aliased state")
    if not (
        np.isfinite(x).all()
        and np.isfinite(v).all()
        and (x >= 0).all()
        and (x <= np.array(V.shape) - 1 + 1e-6).all()
        and (v >= 0).all()
        and (v <= HZ / NODE).all()
    ):
        raise ValueError("state outside the map or speed limit")
    if (x > gate + 1e-6).any():
        return False
    return bool(LIB.axis_step(_p(V), *V.shape, _p(x), _p(v), _p(gate), dt, HZ / NODE, acc * HZ / NODE))


def rollout(V, acc=ACC, dt=1 / 40, limit=8000):
    """The motion that `step` produces when nothing unexpected happens: progress at every tick, and whether it arrives."""
    _check(V, dt, acc)
    if not isinstance(limit, int) or not 1 <= limit <= 1000000:
        raise ValueError("invalid rollout length")
    X = np.zeros((limit, 2))
    n = LIB.axis_rollout(_p(V), *V.shape, _p(X), limit, dt, HZ / NODE, acc * HZ / NODE)
    return X[: abs(n)], n > 0


def stretch(q, vmax, *, pad_end=False):
    """Retain each linear edge for at least its joint-speed-limited duration.
    Sample at intervals <= one tick, then align length to progress nodes.
    Recheck the sampled path against the scene after any resampling.
    """
    q = np.asarray(q, float)
    vmax = np.asarray(vmax, float)
    if (
        q.ndim != 2
        or not len(q)
        or vmax.shape != (q.shape[1],)
        or not np.isfinite(q).all()
        or not np.isfinite(vmax).all()
        or (vmax <= 0).any()
    ):
        raise ValueError("invalid path or limits")
    if len(q) == 1:
        return np.repeat(q, NODE if pad_end else 1, axis=0)
    dt = np.maximum(1, (np.abs(np.diff(q, axis=0)) * HZ / vmax).max(1))
    t = np.r_[0, np.cumsum(dt)]
    offset = int(pad_end)
    n = int(np.ceil((t[-1] + offset) / NODE)) * NODE - offset
    if n == len(q) - 1:
        return q
    grid = np.linspace(0, t[-1], n + 1)
    return np.column_stack([np.interp(grid, t, c) for c in q.T])
