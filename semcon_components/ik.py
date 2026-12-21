"""All algebraic solutions for many tool poses at once, for 6 joints and for 7.

6 joints: UFCA gives every solution. 7 joints: one joint r is held at 9 angles; each holding leaves a 6-joint arm that UFCA solves
completely. With a lock the 9 angles are spread over what the lock allows around the present angle, the present one included, so
the answer stays on the branch the arm is on; without it over the whole range of the joint."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import reuse
from .arm import SerialArm
from .state import rigid

SWEEP = 9


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


@dataclass(frozen=True)
class IKBatch:
    q: np.ndarray                    # (N, n), nan where nothing was found
    ok: np.ndarray                   # (N,)
    time: np.ndarray                 # (N,) least travel time from the seed at the joint speed limits (s)
    found: np.ndarray                # (N,) number of solutions inside the limits and the lock
    ways: list | None = None         # with apart: per target (k, n), its solutions that differ from each other, nearest first


class BatchIK:
    def __init__(self, arm: SerialArm, *, room=64, threads=3):
        self.arm, self.r = arm, arm.redundant
        if arm.n - (self.r is not None) != 6:
            raise ValueError("6 joints, or 7 with one named redundant")
        U = reuse.ufca()
        keep = [i for i in range(arm.n) if i != self.r]
        self.keep = keep
        lim = list(zip(arm.q_lo[keep], arm.q_hi[keep]))
        k = SWEEP if self.r is not None else 1
        self.solver = [U(*self._links(0.0), limits=lim) for _ in range(k)]
        self.held = [None] * k                                   # angle at which each solver is set now
        self.pool = np.empty((k * room * 16, arm.n))             # candidates of one call, allocated once
        self.who = np.empty(len(self.pool), int)
        self.crew = ThreadPoolExecutor(threads) if k > 1 and threads > 1 else None

    def _links(self, x):
        L = [*self.arm.L, self.arm.end]
        if self.r is not None:
            L[self.r: self.r + 2] = [L[self.r] @ rz(x) @ L[self.r + 1]]
        return np.ascontiguousarray(L[0]), [np.ascontiguousarray(T) for T in L[1:]]

    def angles(self, q, lock):
        lo, hi = self.arm.q_lo[self.r], self.arm.q_hi[self.r]
        if lock is None:
            a = np.linspace(lo + 0.15, hi - 0.15, SWEEP)
            a[np.argmin(abs(a - q[self.r]))] = np.clip(q[self.r], lo, hi)
            return a
        return np.clip(q[self.r] + 0.95 * lock * np.linspace(-1, 1, SWEEP), lo, hi)

    def solve_batch(self, targets, q_seed, *, lock=None, apart=None, tol=1e-6) -> IKBatch:
        """targets (N, 4, 4) tool poses in the arm's base. lock: greatest change of any joint against the seed (rad), or None.
        Of all solutions within limits the one that the arm reaches first is returned, checked by forward kinematics.
        apart: also list, per target, all solutions of which any two differ by more than this in some joint (rad)."""
        T = rigid(np.reshape(targets, (-1, 4, 4)))
        q0 = np.asarray(q_seed, float)
        if q0.shape != (self.arm.n,) or not np.isfinite(q0).all():
            raise ValueError("bad seed")
        N, m = len(T), 0
        ang = self.angles(q0, lock) if self.r is not None else [None]

        def one(k):                                              # one held angle; each has its own solver
            if self.r is not None and self.held[k] != ang[k]:
                self.solver[k].relink(*self._links(ang[k]))
                self.held[k] = ang[k]
            return self.solver[k].ik_batch(T, 1)[0]
        many = self.crew is not None and N >= 4
        for k, S_k in enumerate((self.crew.map if many else map)(one, range(len(ang)))):
            x = ang[k]
            for t, S in enumerate(S_k):
                c = len(S)
                if m + c > len(self.pool):
                    self.pool = np.vstack([self.pool, np.empty_like(self.pool)])
                    self.who = np.r_[self.who, np.empty_like(self.who)]
                self.pool[m:m + c, self.keep] = S
                if self.r is not None:
                    self.pool[m:m + c, self.r] = x
                self.who[m:m + c] = t
                m += c
        P, who = self.pool[:m], self.who[:m]
        d = np.abs(P - q0)
        good = self.arm.inside(P) & np.isfinite(P).all(1)
        if lock is not None:
            good &= d.max(1) < lock
        P, who, cost = P[good], who[good], (d[good] / self.arm.v).max(1)
        q, ok, when = np.full((N, self.arm.n), np.nan), np.zeros(N, bool), np.full(N, np.inf)
        ways = None if apart is None else [np.empty((0, self.arm.n))] * N
        if len(P):
            E = np.abs(self.arm.fk(P) - T[who]).max((1, 2))      # independent check of every candidate
            true = np.flatnonzero(E < tol)
            true = true[np.argsort(cost[true])[::-1]]            # the last write per target is the nearest solution
            q[who[true]], when[who[true]], ok[who[true]] = P[true], cost[true], True
            for t in range(N if apart is not None else 0):
                X, out = P[true[::-1]][who[true[::-1]] == t], []
                while len(X):
                    out.append(X[0])
                    X = X[np.abs(X - X[0]).max(1) > apart]
                ways[t] = np.reshape(out, (-1, self.arm.n))
        return IKBatch(q, ok, when, np.bincount(who, minlength=N), ways)
