"""One time axis for two arms.

Each arm has its own program, a joint path with contact events on it. Its progress s runs at most at real time.
All that couples the arms is drawn in one map over (s_left, s_right):
    collision   the cell is blocked when the arms would be closer than M0 anywhere inside it
    order       "b may pass p only after a has passed q"

V(s_left, s_right) is the shortest time to finish from that cell. Nothing else is planned: who waits, who goes first
and how long both run in parallel follow from V. `step` drives both arms down V with bounded acceleration and only ever
enters states from which both can still stop inside free cells. A late arm just means another cell, no new plan.

Sampled clearance heuristic, not a continuous certificate: a point of an arm moves at most d between two nodes, so it stays within d/2 of the
nearer one, and the map asks for M0 + (d_left + d_right) / 2 at the nodes.
"""

import numpy as np
import torch
from conspace.sim.collision import R_BODY
from scipy.spatial.transform import Rotation

from ..timing import M0
from .motion import kin, models

BODIES = [(n, i) for i, n in enumerate([f"elfin_link{k}" for k in range(1, 7)])] + [
    ("gc_body", 6),
    ("gc_fingers", 6),
]


def _cover(P, rmax):
    """Greedy cover of P by balls of radius rmax centred on points of P."""
    c, d, own = [0], np.linalg.norm(P - P[0], axis=1), np.zeros(len(P), int)
    while d.max() > rmax:
        k = int(d.argmax())
        e = np.linalg.norm(P - P[k], axis=1)
        m = e < d
        own[m] = len(c)
        d[m] = e[m]
        c.append(k)
    return (
        [np.flatnonzero(own == j) for j in range(len(c))],
        c,
        [float(d[own == j].max()) for j in range(len(c))],
    )


def spread(box, g):
    """Points g (unit cube) of held boxes in the hand frame. box [N,9]: middle, half sizes, turn (rotation vector), nan = empty."""
    R = (
        Rotation.from_rotvec(np.nan_to_num(box[:, 6:9])).as_matrix()
        if box.shape[1] == 9
        else np.repeat(np.eye(3)[None], len(box), 0)
    )
    return box[:, None, :3] + np.einsum("nij,nmj->nmi", R, g[None] * box[:, None, 3:6])


class Body:
    """Voxel centres of one arm (balls of R_BODY) in link frames, grouped in clusters; a held box is one more body."""

    W = 48

    def __init__(self, i):
        self.i = i
        P, f, idx, mid, rho = [], [], [], [], []
        for name, link in BODIES:
            p = models[i].pts[name]
            g, c, r = _cover(p, 0.035)
            o = sum(map(len, P))
            P.append(p)
            f += [link] * len(p)
            for a, b, e in zip(g, c, r):
                for k in range(0, len(a), self.W):
                    idx.append(a[k : k + self.W] + o)
                    mid.append(b + o)
                    rho.append(e)
        self.P, self.f, self.mid, self.rho = np.concatenate(P), np.array(f), np.array(mid), np.array(rho)
        self.idx = np.array([np.resize(a, self.W) for a in idx])

    def frames(self, q):
        """[N,7,4,4]: the six link frames and the TCP."""
        T = np.broadcast_to(models[self.i].T_w_base @ kin.base, (len(q), 4, 4))
        out = []
        for (A, B, _), x in zip(kin.joints, q.T):
            R = np.zeros((len(q), 4, 4))
            c, s = np.cos(x), np.sin(x)
            R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2], R[:, 3, 3] = c, -s, s, c, 1, 1
            T = T @ A @ R @ B
            out.append(T)
        return np.stack(out + [T @ kin.tcp], 1)

    def place(self, q, box):
        """World points [N,M,3] of the arm and what it holds. box [N,6] = centre and half size in the TCP frame, nan = empty."""
        T = self.frames(q)
        L = T[:, self.f]
        X = np.einsum("nmij,mj->nmi", L[..., :3, :3], self.P) + L[..., :3, 3]
        g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 4)] * 3, indexing="ij"), -1).reshape(-1, 3)
        thin = box.copy()
        thin[:, 3:6] = np.maximum(box[:, 3:6] - R_BODY * 0.6, 0.001)
        local = spread(thin, g)
        C = np.einsum("nij,nmj->nmi", T[:, 6, :3, :3], local) + T[:, 6][:, None, :3, 3]
        empty = np.isnan(box[:, 0])
        C[empty] = [0, 0, 50.0 * (1 + self.i)]
        return np.concatenate([X, C], 1), T, empty


def sweep(body, q, box, dev="cuda"):
    """All the map needs to know about one arm's program, at its nodes."""
    X, T, empty = body.place(q, box)
    d = np.linalg.norm(np.diff(X, axis=0), axis=2)
    jump = empty[1:] != empty[:-1]
    d[jump, len(body.P) :] = 0
    d = d.max(1) if len(d) else np.zeros(0)
    reach = np.maximum(np.r_[0, d], np.r_[d, 0])
    n = len(body.P)
    t = lambda a, k=torch.float32: torch.as_tensor(a, device=dev, dtype=k)
    idx = np.concatenate([body.idx, [np.resize(np.arange(k, k + 16), body.W) for k in range(n, n + 64, 16)]])
    X = t(X)
    mid = X[:, t(body.mid, torch.long)]
    cm = torch.stack([X[:, k : k + 16].mean(1) for k in range(n, n + 64, 16)], 1)
    rc = torch.stack(
        [(X[:, k : k + 16] - cm[:, j : j + 1]).norm(dim=2).amax() for j, k in enumerate(range(n, n + 64, 16))]
    )
    cum = np.r_[0, np.cumsum(d)]
    return dict(
        cum=t(cum, torch.float64),
        X=X,
        C=torch.cat([mid, cm], 1),
        rho=torch.cat([t(body.rho), rc]),
        real=len(body.mid),
        idx=t(idx, torch.long),
        reach=t(reach),
        n=len(q),
    )


def gap(A, B, I, J, cap=0.2):
    """True distance (m, at most cap) between the voxel centres of both arms at node pairs I, J."""
    C, D = A["C"], B["C"]
    ka, kb = _near(A, B)
    out = torch.full((len(I),), cap, device=C.device)
    if not len(ka) or not len(kb):
        return out
    real = (ka[:, None] < A["real"]) & (kb[None] < B["real"])
    r = A["rho"][ka][:, None] + B["rho"][kb][None]
    for s in range(0, len(I), n := max(1, int(6e7 / (len(ka) * len(kb))))):
        i, j = I[s : s + n], J[s : s + n]
        g = torch.cdist(C[i][:, ka], D[j][:, kb])
        u = g.masked_fill(~real, cap).flatten(1).amin(1).clamp(max=cap)
        k, a, b = (g - r < u[:, None, None]).nonzero(as_tuple=True)
        for e in range(0, len(k), 60000):
            kk = k[e : e + 60000]
            x = A["X"][i[kk][:, None], A["idx"][ka[a[e : e + 60000]]]]
            y = B["X"][j[kk][:, None], B["idx"][kb[b[e : e + 60000]]]]
            u.scatter_reduce_(0, kk, torch.cdist(x, y).flatten(1).amin(1), "amin")
        out[s : s + n] = u
    return out


def free_map(A, B, m0=M0, skip=None, every=3):
    """The same map as `free_cells`. The gap cannot change faster than the arms move, so its true value at every third node
    settles most cells around it; only the undecided ones are looked at. part: the piece a node belongs to, what is held changes
    only between pieces. skip: cells that no plan can visit, left blocked."""

    def reps(Z):
        n, p, c = len(Z["X"]), Z["part"], Z["cum"]
        e = torch.arange(n, device=p.device)
        first = torch.searchsorted(p, p, right=False)
        last = torch.searchsorted(p, p, right=True) - 1
        r = torch.minimum(first + (e - first) // every * every + every // 2, last)
        return r, (c - c[r]).abs().float()

    (ra, ta), (rb, tb) = reps(A), reps(B)
    ua, ia = ra.unique(return_inverse=True)
    ub, ib = rb.unique(return_inverse=True)
    dev = ra.device
    need = m0 + (A["reach"][:, None] + B["reach"][None]) / 2 + 2 * R_BODY
    go = torch.ones(need.shape, dtype=torch.bool, device=dev) if skip is None else ~skip
    use = torch.zeros((len(ua), len(ub)), dtype=torch.bool, device=dev)
    w = go.nonzero()
    use[ia[w[:, 0]], ib[w[:, 1]]] = True
    G = torch.full(use.shape, 0.2, device=dev)
    w = use.nonzero()
    G[w[:, 0], w[:, 1]] = gap(A, B, ua[w[:, 0]], ub[w[:, 1]])
    G = G[ia][:, ib]
    t = ta[:, None] + tb[None] + 1e-6
    free, shut = G - t >= need, (G + t < need) & (G < 0.2)
    open_ = go & ~free & ~shut
    A["asked"] = int(use.sum()), int(open_.sum()), go.numel()
    return torch.where(open_, free_cells(A, B, m0, open_), free) & go


def _near(A, B):
    """Clusters that ever come near the other arm at all."""
    C, D = A["C"], B["C"]
    ka = ((C - D.reshape(-1, 3).amax(0)).amax(2).amin(0) < A["rho"] + 0.2) & (
        (D.reshape(-1, 3).amin(0) - C).amax(2).amin(0) < A["rho"] + 0.2
    )
    kb = ((D - C.reshape(-1, 3).amax(0)).amax(2).amin(0) < B["rho"] + 0.2) & (
        (C.reshape(-1, 3).amin(0) - D).amax(2).amin(0) < B["rho"] + 0.2
    )
    return ka.nonzero()[:, 0], kb.nonzero()[:, 0]


def free_cells(A, B, m0=M0, only=None):
    """[nA,nB] bool: the gap is at least m0 everywhere in the cell. Exact on the voxel model."""
    C, D = A["C"], B["C"]
    need = m0 + (A["reach"][:, None] + B["reach"][None]) / 2 + 2 * R_BODY
    rho = A["rho"][:, None] + B["rho"][None]
    # 1. boxes around every cluster set, to drop far cells
    la, ha = (C - A["rho"][None, :, None]).amin(1), (C + A["rho"][None, :, None])[:, :].amax(1)
    lb, hb = (D - B["rho"][None, :, None]).amin(1), (D + B["rho"][None, :, None]).amax(1)
    sep = torch.maximum(la[:, None] - hb[None], lb[None] - ha[:, None]).amax(2)
    ok = torch.ones_like(sep, dtype=torch.bool)
    cells = (sep < need if only is None else (sep < need) & only).nonzero()
    ka, kb = _near(A, B)
    if not len(cells) or not len(ka) or not len(kb):
        return ok
    real = (ka[:, None] < A["real"]) & (kb[None] < B["real"])  # centres that are true body points
    r = rho[ka][:, kb]
    for c in cells.split(max(1, int(6e7 / (len(ka) * len(kb))))):
        n = need[c[:, 0], c[:, 1]]
        g = torch.cdist(C[c[:, 0]][:, ka], D[c[:, 1]][:, kb])
        hit = ((g < n[:, None, None]) & real).flatten(1).any(1)
        ok[c[hit, 0], c[hit, 1]] = False
        m = (g - r < n[:, None, None]) & ~hit[:, None, None]
        k, a, b = m.nonzero(as_tuple=True)
        for s in range(0, len(k), 60000):
            kk, aa, bb = k[s : s + 60000], ka[a[s : s + 60000]], kb[b[s : s + 60000]]
            i, j = c[kk, 0], c[kk, 1]
            x = A["X"][i[:, None], A["idx"][aa]]
            y = B["X"][j[:, None], B["idx"][bb]]
            bad = torch.cdist(x, y).flatten(1).amin(1) < n[kk]
            ok[i[bad], j[bad]] = False
    return ok
