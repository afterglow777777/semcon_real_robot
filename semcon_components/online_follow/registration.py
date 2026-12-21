"""Robust rigid registration of one look against the first look. No model of the thing, no colour threshold.

Unknown: X, the motion that carries the points seen now back onto the reference. One least-squares problem, three kinds of
residual, each divided by its own noise (estimated from the residuals themselves):
    surface   n_i . (X y - p_i)                          what the shape tells
    texture   I_i + g_i . (X y - p_i) - I(y) - b         what the picture tells along the surface, where the shape says nothing
    outline   X y_e - p_e                                what the edge of a flat face tells
Every look is registered against the first one, so errors do not add up."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..state import exp, inverse


def thin(P, size):
    """Indices of one point per cell of `size`."""
    return np.unique(np.floor(P / size).astype(np.int64) @ [1, 4000, 16000000], return_index=True)[1]


class Reference:
    def __init__(self, P, I, E, eye, k=16):
        self.P, self.I, self.E = P, I, E
        self.tree, self.edge = cKDTree(P), cKDTree(E) if len(E) >= 12 else None
        self.c = P.mean(0)
        self.r = float(np.linalg.norm(P - self.c, axis=1).max())
        j = self.tree.query(P, k=min(k, len(P)))[1]
        Q = P[j] - P[j].mean(1, keepdims=True)
        ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
        n = V[:, :, 0]
        self.N = np.where(np.einsum("ni,ni->n", n, eye - P)[:, None] < 0, -n, n)
        d = P[j] - P[:, None]                                 # gradient of the brightness along the surface, least squares
        d -= np.einsum("nki,ni->nk", d, self.N)[..., None] * self.N[:, None]
        A = np.einsum("nki,nkj->nij", d, d) + np.einsum("ni,nj->nij", self.N, self.N) * 1e-4 + np.eye(3) * 1e-8
        self.G = np.linalg.solve(A, np.einsum("nki,nk->ni", d, I[j] - I[:, None])[..., None])[..., 0]
        lo, hi = P.min(0), P.max(0)
        self.corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def scale(r, floor):
    r = np.abs(r)
    return max(floor, 1.4826 * float(np.partition(r, len(r) // 2)[len(r) // 2])) if len(r) else floor


def align(ref: Reference, Y, I, E, D, *, iters=12, reach=0.02, tol=2e-5, near_tol=0.006):
    """D: first guess of the motion reference -> now. Returns (motion, rms of the surface residual of the kept points,
    share of the points of now that the reference explains, information matrix about ref.c)."""
    X = inverse(D)
    c = ref.c
    H = np.eye(6)
    for it in range(iters):
        gate = max(0.006, reach * 0.5**it)
        x = Y @ X[:3, :3].T + X[:3, 3]
        dist, i = ref.tree.query(x, distance_upper_bound=gate)
        ok = i < len(ref.P)
        if ok.sum() < 30:
            gate = 4 * reach
            dist, i = ref.tree.query(x)
            ok = dist < np.quantile(dist, 0.8)
        x, i, m = x[ok], i[ok], I[ok]
        d, n, g = x - ref.P[i], ref.N[i], ref.G[i]
        a = x - c
        rs = np.einsum("ij,ij->i", n, d)
        s = scale(rs, 0.0008)
        w = 1 / (s * (1 + (rs / (2.5 * s)) ** 2))              # Cauchy
        J, r = [np.c_[np.cross(a, n), n] * w[:, None]], [rs * w]
        rt = ref.I[i] + np.einsum("ij,ij->i", g, d) - m
        rt -= np.partition(rt, len(rt) // 2)[len(rt) // 2]      # b: the light changed
        st = scale(rt, 0.02)
        wt = 1 / (st * (1 + (rt / (2.0 * st)) ** 2))
        J.append(np.c_[np.cross(a, g), g] * wt[:, None])
        r.append(rt * wt)
        if ref.edge is not None and len(E) >= 12:
            e = E @ X[:3, :3].T + X[:3, 3]
            de, k = ref.edge.query(e, distance_upper_bound=gate)
            o = k < len(ref.E)
            if o.sum() >= 12:
                q, f = e[o] - c, e[o] - ref.E[k[o]]
                se = scale(f.ravel(), 0.002)
                we = 1 / (se * (1 + (np.linalg.norm(f, axis=1) / (2.5 * se)) ** 2))
                Z = np.zeros((len(q), 3, 6))                   # d(X y) = w x q + v
                Z[:, 0, 1], Z[:, 0, 2], Z[:, 1, 0] = q[:, 2], -q[:, 1], -q[:, 2]
                Z[:, 1, 2], Z[:, 2, 0], Z[:, 2, 1] = q[:, 0], q[:, 1], -q[:, 0]
                Z[:, [0, 1, 2], [3, 4, 5]] = 1
                J.append((Z * we[:, None, None]).reshape(-1, 6))
                r.append((f * we[:, None]).ravel())
        J, r = np.vstack(J), np.concatenate(r)
        H = J.T @ J
        # a direction that nothing measures keeps its first guess: 1 rad / 1 m of prior spread over the scaled unknowns
        lam = 1e-3 * np.trace(H[3:, 3:]) / 3
        step = -np.linalg.solve(H + np.diag([lam * ref.r**2] * 3 + [lam] * 3), J.T @ r)
        back = np.eye(4)
        back[:3, 3] = -c
        fwd = np.eye(4)
        fwd[:3, 3] = c
        X = fwd @ exp(step) @ back @ X
        if gate <= 0.0061 and np.linalg.norm(step[3:]) + ref.r * np.linalg.norm(step[:3]) < tol:
            break
    x = Y @ X[:3, :3].T + X[:3, 3]
    dist, i = ref.tree.query(x)
    rs = np.einsum("ij,ij->i", ref.N[i], x - ref.P[i])
    near = dist < near_tol
    rms = float(np.sqrt(np.mean(rs[near] ** 2))) if near.sum() >= 30 else 1.0
    return inverse(X), rms, float(near.mean()), H
