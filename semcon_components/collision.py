"""Proof that a sampled joint path stays clear of everything the camera saw and of the support plane, for any number of joints.

Every rigid part lies in a ball (c, r). When the joints go from q to q + d, move them one after the other from the base outwards:
joint j turns the ball about an axis at distance rho_j(q), so its middle goes at most 2 sin(|d_j|/2) rho_j(q). Hence over a box of
joint angles around q with half widths h
        |c(q') - c(q)| <= s = sum_j 2 sin(h_j/2) rho_j(q)          (joints that move the part)
and the part stays clear if the nearest seen point is farther from c(q) than r + s + margin. The ball turns into itself, so its
radius does not enter s. A stretch of the path that is not proven is halved; single samples are compared exactly, with the same
planes, margins and signs as segment_collision_mm. Nothing is let through that the old check would stop."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .arm import SerialArm
from .state import inverse


@dataclass(frozen=True)
class Margins:
    hull: float = 0.006              # seen point - link or hand
    tip: float = 0.014               # seen point - fingertip
    held: float = 0.012              # seen point - carried thing
    plane_hull: float = -0.004       # support plane, height that the part must keep
    plane_tool: float = -0.006
    plane_tip: float = 0.003
    plane_held: float = 0.004


@dataclass
class Scene:
    """Seen points as rigid sets: (tree, pose of the set or None). A thing that moves changes its pose, its tree stays."""
    sets: list
    plane_z: float

    @staticmethod
    def of(points, plane_z, *, above=0.014) -> "Scene":
        P = np.asarray(points, float).reshape(-1, 3)
        P = P[np.isfinite(P).all(1) & (P[:, 2] >= plane_z + above)]      # the plane itself is checked as a plane
        return Scene([(cKDTree(P), None)] if len(P) else [], float(plane_z))

    def plus(self, tree, T=None) -> "Scene":
        return Scene([*self.sets, (tree, T)], self.plane_z)

    def nearest(self, C, reach):
        """Distance from each C (m, 3) to the nearest seen point; inf beyond reach."""
        d = np.full(len(C), np.inf)
        for tree, T in self.sets:
            X = C if T is None else (C - T[:3, 3]) @ T[:3, :3]
            d = np.minimum(d, tree.query(X, distance_upper_bound=reach)[0])
        return d

    def around(self, C, r):
        """(index into C, point) of all seen points within r of each C."""
        I, P = [], []
        for tree, T in self.sets:
            X = C if T is None else (C - T[:3, 3]) @ T[:3, :3]
            near = tree.query_ball_point(X, r)
            n = np.fromiter(map(len, near), int, len(near))
            if n.sum():
                Y = tree.data[np.concatenate([np.asarray(a, int) for a in near if len(a)])]
                P.append(Y if T is None else Y @ T[:3, :3].T + T[:3, 3])
                I.append(np.repeat(np.arange(len(C)), n))
        return (np.concatenate(I), np.vstack(P)) if I else (np.empty(0, int), np.empty((0, 3)))


@dataclass
class Report:
    clear: bool
    sample: int | None = None        # first sample known to touch
    part: str | None = None
    stats: dict = field(default_factory=dict)


class PathCheck:
    LEAF = 4                         # samples below which a stretch is compared exactly
    EPS = 1e-7

    def __init__(self, arm: SerialArm, margins=Margins()):
        self.arm, self.m, h = arm, margins, arm.hulls
        self.names = [p.name for p in h] + ["tool", "tip+", "tip-", "held"]
        self.k = np.array([p.joints for p in h] + [arm.n] * 4)
        self.C = np.array([p.c for p in h])
        self.R = np.array([p.r for p in h])
        self.V = np.full((len(h), max(len(p.V) for p in h), 3), np.nan)
        for i, p in enumerate(h):
            self.V[i] = p.c
            self.V[i, :len(p.V)] = p.V
        self.moves = np.arange(arm.n)[None] < self.k[:, None]
        self.need = np.r_[[margins.hull] * len(h), 0.0, margins.tip, margins.tip, margins.held]
        self.keep = np.r_[[margins.plane_hull] * len(h), margins.plane_tool, margins.plane_tip, margins.plane_tip, margins.plane_held]
        self.has_env = np.r_[[True] * len(h), False, True, True, True]

    def _place(self, Q, jaw, held):
        """Balls of all parts at the configurations Q: middles (m, P, 3), joint frames, tool frames."""
        F, G = self.arm.frames(Q)
        X = F[:, self.k[:len(self.C)] - 1]
        c = np.einsum("mpij,pj->mpi", X[..., :3, :3], self.C) + X[..., :3, 3]
        t = self.arm.tips(G, jaw)
        parts = [c, G[:, None, :3, 3], t]
        if held is not None:
            parts.append((G[:, :3, :3] @ held[0] + G[:, :3, 3])[:, None])
        return np.concatenate(parts, 1), F, G

    def _low(self, i, F, G, held):
        """Lowest point of part i at each configuration."""
        nh = len(self.C)
        if i < nh:
            X = F[:, self.k[i] - 1]
            return (X[:, 2, :3] @ self.V[i].T).min(1) + X[:, 2, 3]
        return (G[:, 2, :3] @ held[2].T).min(1) + G[:, 2, 3]

    def path(self, Q, scene: Scene, jaw, *, held=None, fingers=True, pad=0.0) -> Report:
        """Q (m, n): the samples, the first one is where the arm is (not judged). held: points of the carried thing in the tool
        frame. fingers: judge the fingertips against seen points too. pad: how far the true path may leave the straight line
        between two samples, per joint (a_max dt^2 / 8 for a sampled profile)."""
        Q = np.asarray(Q, float)
        if Q.ndim != 2 or len(Q) < 2 or not np.isfinite(Q).all() or not np.isfinite(scene.plane_z):
            raise ValueError("bad path or scene")
        if held is not None:
            H = np.asarray(held, float).reshape(-1, 3)
            c = H.mean(0)
            held = (c, float(np.linalg.norm(H - c, axis=1).max()), H)
        P = len(self.names) if held is not None else len(self.names) - 1
        nh, eps = len(self.C), self.EPS
        R = np.r_[self.R, 0, 0, 0, held[1] if held else 0][:P]
        need, keep, moves = self.need[:P], self.keep[:P] + scene.plane_z, self.moves[:P]
        keep = keep if fingers else np.where(np.isin(np.arange(P), [nh + 1, nh + 2]), scene.plane_z + 0.002, keep)
        env0 = self.has_env[:P].copy()
        if not fingers:
            env0[[nh + 1, nh + 2]] = False
        if not scene.sets:
            env0[:] = False
        lo, hi = np.array([0]), np.array([len(Q) - 1])
        env, floor = env0[None].copy(), np.ones((1, P), bool)
        st = dict(boxes=0, exact=0)
        leaves = []
        while len(lo):
            ix = np.c_[lo, hi].ravel()
            a, b = np.minimum(np.minimum.reduceat(Q, ix)[::2], Q[hi]) - pad, np.maximum(np.maximum.reduceat(Q, ix)[::2], Q[hi]) + pad
            st["boxes"] += len(lo)
            c, F, G = self._place(0.5 * (a + b), jaw, held)
            chord = 2 * np.sin(np.minimum(0.5 * (b - a), np.pi) * 0.5)
            d = c[:, :, None] - F[:, None, :, :3, 3]
            ax = F[:, None, :, :3, 2]
            cr = np.stack([d[..., 1] * ax[..., 2] - d[..., 2] * ax[..., 1], d[..., 2] * ax[..., 0] - d[..., 0] * ax[..., 2],
                           d[..., 0] * ax[..., 1] - d[..., 1] * ax[..., 0]], -1)
            rho = np.sqrt((cr**2).sum(-1)) * moves
            s = np.einsum("mpj,mj->mp", rho, chord)
            up = chord.copy()
            up[:, 0] *= np.linalg.norm(F[:, 0, :2, 2], axis=1)     # the first joint lifts nothing if its axis is upright
            floor &= ~(c[..., 2] - R - np.einsum("mpj,mj->mp", rho, up) > keep + eps)
            for i in np.flatnonzero(floor.any(0)):                 # the ball reaches the plane: ask the lowest corner instead
                if i < nh or i == nh + 3:
                    o = floor[:, i]
                    lift = ((rho[o, i] + R[i] * moves[i]) * up[o]).sum(1)
                    floor[o, i] = ~(self._low(i, F[o], G[o], held) - lift > keep[i] + eps)
            o = np.nonzero(env)
            if len(o[0]):
                want = (R + need + s)[o] + eps
                env[o] = ~(scene.nearest(c[o], float(want.max()) * 1.0001) > want)
            open_ = (env | floor).any(1)
            lo, hi, env, floor = lo[open_], hi[open_], env[open_], floor[open_]
            small = hi - lo <= self.LEAF
            if small.any():
                leaves.append((lo[small], hi[small], env[small], floor[small]))
            lo, hi, env, floor = lo[~small], hi[~small], env[~small], floor[~small]
            mid = (lo + hi) // 2
            lo, hi, env, floor = np.r_[lo, mid], np.r_[mid, hi], np.r_[env, env], np.r_[floor, floor]
        if leaves:
            lo, hi, env, floor = (np.concatenate(x) for x in zip(*leaves))
            o = np.argsort(lo)
            hit = self._exact(Q, lo[o], hi[o], env[o], floor[o], scene, jaw, held, R, need, keep, st)
            if hit is not None:
                return Report(False, *hit, st)
        return Report(True, stats=st)

    def _exact(self, Q, lo, hi, env, floor, scene, jaw, held, R, need, keep, st):
        n = hi - lo
        k = np.repeat(np.arange(len(lo)), n)
        i = np.concatenate([np.arange(a + 1, b + 1) for a, b in zip(lo, hi)])
        env, floor = env[k], floor[k]
        st["exact"] += len(i)
        for a in range(0, len(i), 24):                             # in the order of the path, so a hit ends it early
            s = slice(a, a + 24)
            hit = self._samples(Q[i[s]], env[s], floor[s], scene, jaw, held, R, need, keep)
            if hit is not None:
                return int(i[s][hit[0]]), hit[1]
        return None

    def free(self, Q, scene: Scene, jaw) -> np.ndarray:
        """(m,) which of the single postures Q (m, n) touch nothing: the same comparison as at the samples of a path."""
        Q = np.asarray(Q, float).reshape(-1, self.arm.n)
        P = len(self.names) - 1
        env = np.tile(self.has_env[:P] & bool(scene.sets), (len(Q), 1))
        bad = self._bad(Q, env, np.ones_like(env), scene, jaw, None, np.r_[self.R, 0, 0, 0], self.need[:P], self.keep[:P] + scene.plane_z)
        return ~bad.any(1)

    def _samples(self, *a):
        bad = self._bad(*a)
        if bad.any():
            s = int(np.flatnonzero(bad.any(1))[0])
            return s, self.names[int(np.flatnonzero(bad[s])[0])]
        return None

    def _bad(self, Q, env, floor, scene, jaw, held, R, need, keep):
        """(m, parts) which part touches at which sample."""
        c, F, G = self._place(Q, jaw, held)
        nh, eps = len(self.C), self.EPS
        bad = np.zeros(env.shape, bool)
        for p in np.flatnonzero(floor.any(0)):
            o = floor[:, p]
            z = self._low(p, F[o], G[o], held) if (p < nh or p == nh + 3) else c[o, p, 2]
            bad[o, p] = z < keep[p] + eps
        for p in np.flatnonzero(env.any(0)):
            o = np.flatnonzero(env[:, p])
            if p >= nh and p < nh + 3:
                bad[o, p] |= scene.nearest(c[o, p], need[p] + 2 * eps) < need[p] + eps
            elif p == nh + 3:
                X = np.einsum("mij,kj->mki", G[o, :3, :3], held[2]) + G[o, None, :3, 3]
                bad[o, p] |= (scene.nearest(X.reshape(-1, 3), need[p] + 2 * eps) < need[p] + eps).reshape(len(o), -1).any(1)
            else:
                h = self.arm.hulls[p]
                k, Y = scene.around(c[o, p], R[p] + need[p] + eps)
                if len(k):
                    X = F[o, h.joints - 1]
                    L = np.einsum("ni,nij->nj", Y - X[k, :3, 3], X[k, :3, :3])
                    t = need[p] + eps
                    q = np.flatnonzero((L @ h.A[h.first].T + h.b[h.first]).max(1) < t)
                    for w in range(0, len(q), 2000):
                        u = q[w:w + 2000]
                        in_ = (L[u] @ h.A.T + h.b).max(1) < t
                        bad[o[k[u[in_]]], p] = True
        return bad

    def segment(self, q_a, q_b, scene, jaw, *, held=None, fingers=True, step=0.02) -> Report:
        """A straight joint segment, sampled as segment_collision_mm samples it."""
        n = max(1, int(np.ceil(np.abs(np.subtract(q_b, q_a)).max() / step)))
        return self.path(q_a + np.arange(n + 1)[:, None] / n * np.subtract(q_b, q_a), scene, jaw, held=held, fingers=fingers)
