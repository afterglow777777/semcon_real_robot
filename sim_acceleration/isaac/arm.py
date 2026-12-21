"""Paths of one arm: hops between two contacts, checked against the observed scene only. The other arm is the map's job."""

from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, uniform_filter1d

from ..timing import HZ, LIB, NODE, _p, stretch
from .axis import Body, spread
from .motion import NoPlan, base, kin, ufca

BODY = [Body(0), Body(1)]
VMAX, AMAX = np.array([1.1] * 3 + [1.45] * 3), 3.0  # rad/s as in v1, rad/s2
DOWN = np.diag([1.0, -1.0, -1.0])
OPEN = 0.038  # half gap of the open hand
CUBE = np.stack(np.meshgrid(*[np.linspace(-1, 1, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
KEEP = 0.003  # gap kept to the scene beyond the voxel model


def pose(p, yaw):
    """Vertical grasp; yaw = angle of the closing axis about world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ DOWN
    T[:3, 3] = p
    return T


class Hand:
    """Links 3 to 6 and the gripper at their true size (surface points), for checks against the scene and the own foot."""

    def __init__(self, i, spacing=0.009):
        from .axis import _cover

        z = np.load(str(Path(__file__).with_name("fine.npz")))
        t, w, z0, z1, _ = z["finger"]
        P, f, r = [], [], []
        for n, l in (
            ("elfin_link3", 2),
            ("elfin_link4", 3),
            ("elfin_link5", 4),
            ("elfin_link6", 5),
            ("gc_body", 6),
        ):
            P.append(z[n])
            f += [l] * len(z[n])
            r += [0.5 * spacing + KEEP] * len(z[n])
        g = np.stack(
            np.meshgrid(
                np.linspace(OPEN, OPEN + t, 2),
                np.linspace(-w / 2, w / 2, 3),
                np.linspace(z0, z1, 7),
                indexing="ij",
            ),
            -1,
        ).reshape(-1, 3)
        F = np.concatenate([g, g * [-1, 1, 1]])
        P.append(F)
        f += [6] * len(F)
        r += [0.002] * len(F)
        self.P, self.f, self.r = np.concatenate(P), np.array(f), np.array(r)
        self.low = np.where(self.r < 0.003, -0.004, 0.008)
        self.i = i
        self.idx, self.mid, self.rho, o = [], [], [], 0
        for p in P:
            for m, c, e in zip(*_cover(p, 0.03)):
                self.idx.append(m + o)
                self.mid.append(c + o)
                self.rho.append(e)
            o += len(p)
        self.mid, self.rho = np.array(self.mid), np.array(self.rho)
        self.foot = [z["elfin_link1"][::2], z["elfin_link2"][::2]]


class Scene:
    """Distance to everything seen that is not a loose object, plus the loose objects as upright boxes."""

    LO, H = np.array([-0.05, -0.75, 0.0]), 0.006

    def __init__(self, pts, D=None, slide=0.0):
        """D: the drawer as first seen. What belongs to it is kept apart and moves with it; slide: how far (m, along x) it is from there now.
        Boxes with a tuple as name stand in the drawer and move with it as well."""
        self.n = (np.array([0.70, 1.5, 0.45]) / self.H).astype(int)
        own = (
            np.zeros(len(pts), bool)
            if D is None
            else (pts[:, 0] > D["front"] - 0.07)
            & (pts[:, 0] < D["rear"] - 0.006)
            & (pts[:, 1] > D["y0"] - 0.03)
            & (pts[:, 1] < D["y1"] + 0.03)
            & (pts[:, 2] < D["top"] + 0.015)
        )
        self.d, self.dd = self.field(pts[~own]), self.field(pts[own]) if own.any() else None
        self.slide = slide
        self.boxes = {}
        self.H2 = [Hand(0), Hand(1)]

    def field(self, pts):
        g = np.ones(self.n, bool)
        k = np.floor((pts - self.LO) / self.H).astype(int)
        k = k[((k >= 0) & (k < self.n)).all(1)]
        g[tuple(k.T)] = False
        return distance_transform_edt(g, sampling=self.H).astype(np.float32)

    def dist(self, P):
        def read(d, P):
            k = np.clip(np.floor((P - self.LO) / self.H).astype(int), 0, self.n - 1)
            return d[k[..., 0], k[..., 1], k[..., 2]] - self.H / 2

        return (
            read(self.d, P)
            if self.dd is None
            else np.minimum(read(self.d, P), read(self.dd, P - [self.slide, 0, 0]))
        )

    def box_dist(self, P, skip=()):
        out = np.full(P.shape[:-1], 1.0)
        for k, (x, y, yaw, w, d, top) in self.boxes.items():
            if k in skip:
                continue
            c, s = np.cos(yaw), np.sin(yaw)
            u, v = P[..., 0] - x - (self.slide if isinstance(k, tuple) else 0.0), P[..., 1] - y
            e = np.stack([abs(c * u + s * v) - w / 2, abs(-s * u + c * v) - d / 2, P[..., 2] - top], -1)
            out = np.minimum(out, np.linalg.norm(np.maximum(e, 0), axis=-1) + np.minimum(e.max(-1), 0))
        return out

    def clear(self, i, q, box, skip=(), detail=False):
        """Least slack (m) of every posture of a path, at most 5 cm: hand, wrist, upper arm and held thing against the scene, the loose things,
        the table and the own foot. Clusters of points that are far from everything are settled by their middle."""
        B = self.H2[i]
        T = BODY[i].frames(q)
        out, at, S = 0.05, None, np.full(len(q), 0.05)
        slack = lambda X, r, low: np.minimum(
            np.minimum(self.dist(X), self.box_dist(X, skip)) - r, X[..., 2] - low
        )
        L = T[:, B.f[B.mid]]
        C = np.einsum("nmij,mj->nmi", L[..., :3, :3], B.P[B.mid]) + L[..., :3, 3]
        near = slack(C, B.r[B.mid], B.low[B.mid]) - B.rho - 2 * self.H < 0
        for c in np.flatnonzero(near.any(0)):
            a = np.flatnonzero(near[:, c])
            k = B.idx[c]
            M = T[a, B.f[k[0]]]
            X = B.P[k] @ M[:, :3, :3].transpose(0, 2, 1) + M[:, None, :3, 3]
            s = slack(X, B.r[k], B.low[k])
            S[a] = np.minimum(S[a], s.min(1))
            j = s.argmin()
            if s.flat[j] < out:
                out = float(s.flat[j])
                at = ("link", int(B.f[k[0]]) + 1, X.reshape(-1, 3)[j])
        h = ~np.isnan(box[:, 0])
        if h.any():
            X = np.einsum("nij,nmj->nmi", T[h, 6, :3, :3], spread(box[h], CUBE)) + T[h, 6][:, None, :3, 3]
            s = slack(X, 0.004, -0.004)
            S[h] = np.minimum(S[h], s.min(1))
            j = s.argmin()
            if s.flat[j] < out:
                out = float(s.flat[j])
                at = ("held", 0, X.reshape(-1, 3)[j])
        tip = T[:, 6, :3, 3]
        a = np.flatnonzero(
            np.hypot(tip[:, 0] - base[i][0], tip[:, 1] - base[i][1]) < 0.30
        )  # the wrist folded back over the own foot
        if len(a):
            m = B.f >= 5
            a = a[::3]
            W = [
                B.P[m & (B.f == l)] @ T[a, l, :3, :3].transpose(0, 2, 1) + T[a, l, None, :3, 3]
                for l in (5, 6)
            ]
            F = [p @ T[a, l, :3, :3].transpose(0, 2, 1) + T[a, l, None, :3, 3] for l, p in enumerate(B.foot)]
            g = (
                torch.cdist(
                    *[
                        torch.as_tensor(np.concatenate(v, 1), device="cuda", dtype=torch.float32)
                        for v in (W, F)
                    ]
                )
                .amin((1, 2))
                .cpu()
                .numpy()
                - 0.012
            )
            S[a] = np.minimum(S[a], g)
            if g.min() < out:
                out, at = float(g.min()), ("foot", 0, None)
        return (S, at) if detail else out


def free(S):
    """A path is free when its slack stays positive. One that begins in a tight place may leave it, never go deeper."""
    k = int(np.argmax(S > 0)) if S[0] <= 0 else 0
    return S[k] > 0 and S[: k + 1].min() >= min(0.0, S[0]) - 0.001 and S[k:].min() > 0


def ik_path(i, Ts, q0=None, all_first=False):
    """Joint path through poses, on one branch."""
    B = np.array(Ts)
    B[:, :3, 3] -= base[i]
    U, _, W = np.linalg.svd(B[:, :3, :3])
    B[:, :3, :3] = U @ W  # the solver returns nothing for a slightly skewed frame
    sols, _ = ufca.ik_batch(B, nthreads=2)
    sols = [s[((s >= kin.LOWER) & (s <= kin.UPPER)).all(1)] for s in sols]
    if any(len(s) == 0 for s in sols):
        raise NoPlan("out of reach")
    starts = [q0] if not all_first else list(sols[0])
    out = []
    for q in starts:
        path, good = [], True
        for s in sols:
            k = np.abs(s - q).max(1).argmin()
            if path and np.abs(s[k] - q).max() > 0.3:
                good = False
                break
            q = s[k]
            path.append(q)
        if good:
            out.append(np.array(path))
    if not out:
        raise NoPlan("branch jump")
    return out if all_first else out[0]


def ik_all(i, Ts):
    """Every joint solution inside the limits, for each pose."""
    if not len(Ts):
        return []
    B = np.array(Ts)
    B[:, :3, 3] -= base[i]
    U, _, W = np.linalg.svd(B[:, :3, :3])
    B[:, :3, :3] = U @ W
    return [s[((s >= kin.LOWER) & (s <= kin.UPPER)).all(1)] for s in ufca.ik_batch(B, nthreads=2)[0]]


def retime(Q, soft=0.10):
    """Fastest motion along a joint path under speed and acceleration limits, from rest to rest, whole nodes long."""
    Q = np.ascontiguousarray(Q, dtype=float)
    if Q.ndim != 2 or len(Q) < 2 or Q.shape[1] not in (6, 12) or not np.isfinite(Q).all():
        raise ValueError("invalid joint path")
    step = np.r_[0, np.cumsum(np.abs(np.diff(Q, axis=0)).max(1))]
    if step[-1] < 1e-4:
        return Q[[0, -1]][[0] * NODE + [1]]
    keep = np.r_[True, np.diff(step) > 1e-7]
    Q, step = Q[keep], step[keep]
    u = np.linspace(0, 1, max(40, int(step[-1] / 0.02)))
    P = np.column_stack([np.interp(u * step[-1], step, c) for c in Q.T])
    h = u[1]
    a, b = np.gradient(P, h, axis=0), None
    b = np.gradient(a, h, axis=0)
    z = np.empty(len(u))
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    vel = np.tile(VMAX, Q.shape[1] // 6)
    LIB.axis_profile(_p(a), _p(b), _p(vel), AMAX, h, len(u), Q.shape[1], _p(z))
    z = np.sqrt(z)
    t = np.r_[0, np.cumsum(2 * h / np.maximum(z[1:] + z[:-1], 1e-6))]
    n = int(np.ceil((t[-1] + soft) * HZ / NODE)) * NODE
    s = np.interp(np.arange(n + 1) / HZ - soft / 2, t, u)
    s = uniform_filter1d(s, int(soft * HZ) | 1, mode="nearest")
    s[0], s[-1] = 0, 1
    return stretch(np.column_stack([np.interp(s, u, c) for c in P.T]), vel)


def _round(P, w):
    """Round the corners of a densely sampled path. The path is mirrored through its ends, so the ends stay exactly put."""
    w = min(w, len(P) - 1)
    X = np.concatenate([2 * P[0] - P[w:0:-1], P, 2 * P[-1] - P[-2 : -w - 2 : -1]])
    return uniform_filter1d(uniform_filter1d(X, w | 1, axis=0), w | 1, axis=0)[w:-w]


def hop(i, q0, T0, T1, z, style, scene, box=None, skip=(), q1=None, lift0=None):
    """From T0 straight to height z, over, down to T1. style: 'line' = straight in space, 'joint' = straight in joints.
    Returns the 120 Hz joint path. box: what the hand holds, in the TCP frame."""
    z = max(z, T1[2, 3])
    step = 0.008

    def vert(T, a, b):
        n = max(2, int(abs(b - a) / step) + 1)
        out = np.repeat(T[None], n, 0)
        out[:, 2, 3] = np.linspace(a, b, n)
        return out

    up, down = vert(T0, T0[2, 3], z), vert(T1, z, T1[2, 3])
    if style == "line":
        n = max(2, int(np.linalg.norm(T1[:2, 3] - T0[:2, 3]) / step) + 1)
        a0, a1 = (np.arctan2(T[1, 0], T[0, 0]) for T in (T0, T1))
        da = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        n = max(n, int(abs(da) / 0.04) + 1)
        mid = np.stack(
            [
                pose(np.r_[T0[:2, 3] + (T1[:2, 3] - T0[:2, 3]) * u, z], a0 + da * u)
                for u in np.linspace(0, 1, n)
            ]
        )
        Ts = np.concatenate([up, mid[1:-1], down])
        w = 9
        Ts[:, :3, 3] = _round(Ts[:, :3, 3], w)
        Q = ik_path(i, Ts, q0)
        ways = [Q]
    else:
        A = ik_path(i, up, q0)
        ways = []
        for B in ik_path(i, down, all_first=True):
            n = max(2, int(np.abs(B[0] - A[-1]).max() / 0.04) + 1)
            ways.append(_round(np.concatenate([A, np.linspace(A[-1], B[0], n)[1:-1], B]), 7))
        ways.sort(key=lambda Q: np.abs(np.diff(Q, axis=0)).max(1).sum())
    if q1 is not None:
        ways = [Q for Q in ways if np.abs(Q[-1] - q1).max() < 0.03]  # the posture the next piece starts from
    worst = (-9.0, None)
    for Q in ways[:3]:
        Q[0] = q0
        if q1 is not None:
            Q[-1] = q1
        seq = retime(Q)
        s = seq[::4]
        bx = np.full((len(s), 9), np.nan) if box is None else np.repeat(np.asarray(box)[None], len(s), 0)
        if np.abs(seq - np.clip(seq, kin.LOWER, kin.UPPER)).max() > 0:
            continue
        g, at = scene.clear(i, s, bx, skip, detail=True)
        if free(g):
            return seq
        worst = max(worst, (float(g.min()), at), key=lambda v: v[0])
    raise NoPlan(f"blocked {1e3 * worst[0]:.0f} mm {worst[1]}")


def away(i, q0, q1, scene, skip=(), z=0.232, box=None):
    """Leave a place: straight up with the hand as it is, then straight in joints, for parking."""
    T = BODY[i].frames(q0[None])[0, 6]
    why = None
    for h in (z, z + 0.05, T[2, 3]):  # the last one is the plain straight way
        n = max(2, int(abs(h - T[2, 3]) / 0.008) + 1)
        up = np.repeat(T[None], n, 0)
        up[:, 2, 3] = np.linspace(T[2, 3], max(h, T[2, 3]), n)
        try:
            A = ik_path(i, up, q0) if h > T[2, 3] + 0.004 else q0[None]
        except NoPlan as e:
            why = why or e
            continue
        m = max(2, int(np.abs(q1 - A[-1]).max() / 0.04) + 1)
        Q = np.concatenate([A, np.linspace(A[-1], q1, m)[1:]])
        Q = _round(Q, 7) if len(A) > 1 else Q
        Q[0], Q[-1] = q0, q1
        seq = retime(Q)
        seq[0], seq[-1] = q0, q1
        S, at = scene.clear(
            i,
            seq[::4],
            np.full((len(seq[::4]), 9), np.nan)
            if box is None
            else np.repeat(np.asarray(box)[None], len(seq[::4]), 0),
            skip,
            detail=True,
        )
        if free(S):
            return seq
        why = NoPlan(f"blocked {1e3 * S.min():.0f} mm {at}")
    raise why
