"""TaskGeo grasp planning computed on the GPU. Stands in for taskgeo_backend.rgi.FastRGIPlanner, which is not modified: same weights,
same 64 candidates, same formulas and thresholds, same random numbers. Only how it is computed is different:

  candidates          all poses are tested at once on the GPU (double precision), in the original's order
  network             batch normalisation folded into the linear layers, edge convolutions multiplied out (class Net): same function
  neighbour search    one batched search on the GPU instead of a KD-tree per candidate
  contact, collision, occlusion, completion, score     all candidates together instead of one after another on the CPU

Not bit for bit the same: straight-down candidates have a point exactly on the edge of a pad, which the last bit puts inside or outside,
and the network rounds differently in single precision. README.md says how often that changes the first grasp.

On the CPU remain: the random draws (numpy's generator has to be asked in the original order) and the `feasible` function of the caller.
install() makes the running code use it; run_real.py calls that when config.TASKGEO_GPU is true.
"""
import itertools
import math
import time

import numpy as np
import torch

from taskgeo_backend import rgi
from taskgeo_backend.rgi import geo, rigid
from taskgeo_backend.timing import Timer
from graspnet_bench.direct_scorer import FRICTION_LIST
from taskgeo import DEFAULT_SCALE_RULES, _chunk_indices, local_frame_features
import prob_patch as PP

F64 = torch.float64
PCFG = geo.CONFIG["planner"]
ORIGINAL = rgi.FastRGIPlanner
PAIRS = 8                          # poses tried per seed, as in the original proposer
NET_BATCH = 32                     # windows per network pass; smaller needs less memory


def eig3(C):
    """Eigenvalues (ascending) and the eigenvectors of the smallest and largest one, symmetric (...,3,3)."""
    a, b, c = C[..., 0, 0], C[..., 1, 1], C[..., 2, 2]
    d, e, f = C[..., 0, 1], C[..., 1, 2], C[..., 0, 2]
    q = (a + b + c) / 3
    p = torch.sqrt((((a - q) ** 2 + (b - q) ** 2 + (c - q) ** 2) + 2 * (d * d + e * e + f * f)) / 6).clamp_min(1e-300 if C.dtype == F64 else 1e-30)
    A, B, D = (a - q) / p, (b - q) / p, (c - q) / p
    d, e, f = d / p, e / p, f / p
    r = ((A * (B * D - e * e) - d * (d * D - e * f) + f * (d * e - B * f)) / 2).clamp(-1, 1)
    phi = torch.acos(r) / 3
    hi, lo = 2 * torch.cos(phi), 2 * torch.cos(phi + 2 * math.pi / 3)
    vals = torch.stack([q + p * lo, q - p * (hi + lo), q + p * hi], -1)

    def vec(l):
        r0, r1, r2 = torch.stack([A - l, d, f], -1), torch.stack([d, B - l, e], -1), torch.stack([f, e, D - l], -1)
        X = torch.stack([torch.linalg.cross(r0, r1), torch.linalg.cross(r0, r2), torch.linalg.cross(r1, r2)], -2)
        n = (X * X).sum(-1)
        k = n.argmax(-1, keepdim=True)
        v = torch.gather(X, -2, k[..., None].expand(*k.shape, 3))[..., 0, :]
        return v / torch.gather(n, -1, k).sqrt().clamp_min(1e-300 if C.dtype == F64 else 1e-30)
    return vals, vec(lo), vec(hi)


def _gather(feat, idx):
    B, N, Ch = feat.shape
    off = torch.arange(B, device=feat.device).view(B, 1, 1) * N
    return feat.reshape(B * N, Ch)[(idx + off).reshape(-1)].view(*idx.shape, Ch)


def coarse(q, p, k, valid=None):
    """Indices of the k smallest distances between two padded groups of points, chosen on half-precision numbers (topk is three times
    faster on them). Callers ask for a few more than they need and sort those by the exact distance."""
    qq, pp, one = (q * q).sum(-1, keepdim=True), (p * p).sum(-1, keepdim=True), torch.ones(1, 1, 1, dtype=q.dtype, device=q.device)
    s = 1.25e4 / pp.amax().clamp_min(1e-12)                                       # the largest distance still fits into half precision
    d = torch.bmm(torch.cat([-2 * q, qq, one.expand_as(qq)], -1) * s, torch.cat([p, one.expand_as(pp), pp], -1).transpose(1, 2)).half()
    if valid is not None:
        d.masked_fill_(~valid[:, None], float("inf"))
    return d.topk(min(k, p.shape[1]), largest=False, sorted=False).indices


def knn(q, p, k, batch=32):
    """k nearest points of p for every q (B,n,3), nearest first. With torch.cdist, as the original: its rounding in single precision
    decides between neighbours that are almost equally far, and the network notices."""
    return torch.cat([torch.cdist(q[i:i + batch].float(), p[i:i + batch].float()).topk(min(k, p.shape[1]), largest=False).indices
                      for i in range(0, len(q), batch)])


class Net:
    """RichTaskGeoNet with its own weights, the same function computed with less work: batch normalisation folded into the linear
    layers; an edge convolution leaky(BN(W[x_i, x_j - x_i])).max_j is leaky(U x_i + max_j V x_j), because leaky ReLU is monotonic."""

    def __init__(self, m):
        self.m, self.k, self.q_k = m, m.k, m.q_k
        self.stem, self.glob = self.fuse(*m.stem[:2]), self.fuse(*m.global_mlp[:2])
        self.edges = []
        for e in (m.edge1, m.edge2, m.edge3):
            W, b = self.fuse(*e.mlp[:2], single=False)
            n = W.shape[1] // 2
            self.edges.append(((W[:, :n] - W[:, n:]).float(), b.float(), W[:, n:].float()))
        self.lg = [self.fuse(*m.local_geo[0:2]), self.fuse(*m.local_geo[3:5])]
        self.obs = [self.fuse(*m.obs_head[0:2]), self.fuse(*m.obs_head[4:6]), self.fuse(m.obs_head[7])]
        self.proj = self.fuse(*m.point_proj[:2])
        self.ql = [self.fuse(*m.q_local[0:2]), self.fuse(*m.q_local[3:5])]
        self.qh = [self.fuse(*m.q_head[0:2]), self.fuse(*m.q_head[3:5]), self.fuse(m.q_head[6])]
        self.rich = [self.fuse(m.rich_point_head[0]), self.fuse(m.rich_point_head[2])]

    @staticmethod
    def fuse(conv, bn=None, single=True):
        W = conv.weight.detach().flatten(1).double()                                # rounded once, at the end
        b = conv.bias.detach().double() if conv.bias is not None else torch.zeros_like(W[:, 0])
        if bn is not None:
            s = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
            W, b = W * s[:, None], (b - bn.running_mean.double()) * s + bn.bias.detach().double()
        return (W.float(), b.float()) if single else (W, b)

    act = staticmethod(lambda v: torch.nn.functional.leaky_relu_(v, 0.2))
    lin = staticmethod(torch.nn.functional.linear)

    def split(self, layer, parts):
        """One linear layer on concatenated inputs; those that are the same for all points of a window are multiplied once."""
        W, b = layer
        out, i = b, 0
        for v in parts:
            n = v.shape[-1]
            out = out + self.lin(v, W[:, i:i + n])
            i += n
        return out

    def encode(self, x):
        idx = knn(x[..., :3], x[..., :3], self.k + 1)[..., 1:]
        f = self.act(self.lin(x, *self.stem))
        fs = [f]
        for U, b, V in self.edges:
            f = self.act(self.lin(f, U, b) + _gather(self.lin(f, V), idx).amax(2))
            fs.append(f)
        cat = torch.cat(fs, -1)
        return cat, self.act(self.lin(cat, *self.glob).amax(1)), idx

    def heads(self, pos, idx, cat, g, d_max):
        explicit, rel = local_frame_features(pos, idx, d_max)
        e = self.act(self.lin(torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1), *self.lg[0]))
        loc = self.act(self.lin(e, *self.lg[1]).amax(2))
        h = self.act(self.split(self.obs[0], (cat, g[:, None], loc, explicit)))
        h = self.lin(self.act(self.lin(h, *self.obs[1])), *self.obs[2]).float()
        r = self.act(self.split(self.rich[0], (cat, g[:, None], pos / d_max.view(-1, 1, 1))))
        r = self.lin(r, *self.rich[1]).float()
        pooled = torch.cat((g, cat.amax(1), cat.mean(1)), 1)
        return h[..., 0], self.bounded(h[..., 1:], d_max), torch.nn.functional.normalize(r[..., :3], dim=-1, eps=1e-8), r[..., 3:], self.m.rich_candidate_head(pooled).float()

    @staticmethod
    def bounded(z, d_max):
        n = torch.sqrt((z * z).sum(-1, keepdim=True) + 1e-12)
        return z * (d_max.float().view(-1, 1, 1) * torch.tanh(n) / n)

    def query(self, pos, cat, g, queries, d_max):
        idx = knn(queries, pos, self.q_k)
        W, b = self.ql[0]
        F = W.shape[1] - 4
        fp = self.lin(self.act(self.lin(cat, *self.proj)), W[:, :F])
        rel = (_gather(pos.float(), idx) - queries.float().unsqueeze(2)) / d_max.view(-1, 1, 1, 1)
        e = self.act(_gather(fp, idx) + self.lin(torch.cat([rel, rel.norm(dim=-1, keepdim=True)], -1), W[:, F:], b))
        loc = self.act(self.lin(e, *self.ql[1]).amax(2))
        h = self.act(self.split(self.qh[0], (loc, g[:, None], queries)))
        h = self.lin(self.act(self.lin(h, *self.qh[1])), *self.qh[2]).float()
        return h[..., 0], self.bounded(h[..., 1:], d_max)


def neighbours(Q, valid, k):
    """k nearest of each point within its padded group, nearest first, distances in double. Returns distances (G,n,k) and indices."""
    q, ix = Q.float(), []
    step = max(1, int(1.5e8 // Q.shape[1] ** 2))
    for i in range(0, len(Q), step):
        ix.append(coarse(q[i:i + step], q[i:i + step], k + 4, valid[i:i + step]))
    ix = torch.cat(ix)
    e = (_gather(Q, ix) - Q[:, :, None]).square().sum(-1).masked_fill_(~_gather(valid[..., None], ix)[..., 0], 1e6)
    e, o = e.topk(min(k, e.shape[-1]), largest=False)
    return e.sqrt(), torch.gather(ix, 2, o)


def outer(X, w):
    """sum_k w_k x_k x_k^T for many short lists X (N,k,d): (N,d,d)."""
    d = X.shape[-1]
    i, j = torch.triu_indices(d, d, device=X.device)
    v = torch.stack([(X[..., a] * X[..., b] * w).sum(1) for a, b in zip(*(x.tolist() for x in torch.triu_indices(d, d)))], 1)
    M = torch.empty((len(X), d, d), dtype=X.dtype, device=X.device)
    M[:, i, j] = v
    M[:, j, i] = v
    return M


class Grid:
    """Points P sorted into cells over 2 or 3 coordinates; pairs(Q) yields index pairs (q, p) from the same or neighbouring cells."""

    def __init__(self, P, cell, limit=40_000_000):
        D, dev = P.shape[1], P.device
        self.cell, self.limit, self.o = cell, limit, P.amin(0) - 2 * cell
        ip = torch.floor((P - self.o) / cell).long()
        self.n = ip.amax(0) + 3
        self.kp, self.order = torch.sort(self.key(ip))
        sh = torch.tensor([[a] for a in (-1, 0, 1)] if D == 2 else [[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)], device=dev)
        self.sh = torch.cat([sh, torch.zeros((len(sh), 1), dtype=torch.long, device=dev)], 1)

    def key(self, i):
        k = i[..., 0]
        for d in range(1, i.shape[-1]):
            k = k * self.n[d] + i[..., d]
        return k

    def pairs(self, Q):
        iq = torch.floor((Q - self.o) / self.cell).long()
        inside = ((iq >= 1) & (iq < self.n - 1)).all(1)
        base = self.key(iq[:, None] + self.sh[None])                              # middle cell of each row of cells
        lo, hi = torch.searchsorted(self.kp, base - 1), torch.searchsorted(self.kp, base + 1, right=True)
        cnt = (hi - lo) * inside[:, None]
        part = (torch.cumsum(cnt.sum(1), 0) - 1).clamp_min(0) // self.limit
        for s in range(int(part[-1]) + 1 if len(part) else 0):
            rows = (part == s).nonzero()[:, 0]
            c = cnt[rows].reshape(-1)
            tot = torch.cumsum(c, 0)
            at = torch.repeat_interleave(lo[rows].reshape(-1) - (tot - c), c) + torch.arange(int(tot[-1]) if len(tot) else 0, device=Q.device)
            yield torch.repeat_interleave(rows, cnt[rows].sum(1)), self.order[at]


def nearest_other(P):
    """Distance of every point to its nearest neighbour; inf where that is more than 3 typical spacings away."""
    s = P[:: max(1, len(P) // 256)]
    typ = torch.cdist(s.float(), P.float()).topk(2, largest=False).values[:, 1].median().double().clamp_min(1e-5)
    out = torch.full((len(P),), float("inf"), dtype=F64, device=P.device)
    for q, p in Grid(P, 3 * typ).pairs(P):
        m = q != p
        out.scatter_reduce_(0, q[m], (P[q[m]] - P[p[m]]).square().sum(1), "amin")
    return out.sqrt()


def first_per_voxel(X, size, gid=None):
    """Mask of the first point of every occupied voxel (per group)."""
    k = torch.floor(X / size).long()
    k = k - k.amin(0)
    n = k.amax(0) + 1
    key = (k[:, 0] * n[1] + k[:, 1]) * n[2] + k[:, 2]
    if gid is not None:
        key = key + gid * (n[0] * n[1] * n[2])
    _, inv = torch.unique(key, return_inverse=True)
    i = torch.arange(len(X), device=X.device)
    first = torch.full((int(inv.max()) + 1,), len(X), device=X.device, dtype=torch.long).scatter_reduce(0, inv, i, "amin")
    m = torch.zeros(len(X), dtype=torch.bool, device=X.device)
    m[first] = True
    return m


def pad(X, gid, G, fill=0.0):
    """Flat rows, sorted by group -> (G, nmax, ...) and the counts."""
    n = torch.bincount(gid, minlength=G)
    start = torch.cumsum(n, 0) - n
    slot = torch.arange(len(gid), device=gid.device) - start[gid]
    out = torch.full((G, max(1, int(n.max()) if G else 1), *X.shape[1:]), fill, dtype=X.dtype, device=X.device)
    out[gid, slot] = X
    return out, n, slot


class Cands:
    """Candidates as tensors: R columns (x closing, y pad, z approach), tcp, width, depth, jaw span, source."""

    def __init__(self, R, tcp, width, depth, jaw, top):
        self.R, self.tcp, self.width, self.depth, self.jaw, self.top = R, tcp, width, depth, jaw, top

    def __len__(self):
        return len(self.tcp)

    def __getitem__(self, i):
        return Cands(*(getattr(self, k)[i] for k in ("R", "tcp", "width", "depth", "jaw", "top")))

    @staticmethod
    def cat(a, b):
        return Cands(*(torch.cat([getattr(a, k), getattr(b, k)]) for k in ("R", "tcp", "width", "depth", "jaw", "top")))


class GpuPlanner:
    """voxel (m): keep one point per cell of this size before anything else. None = all points, as the original. 0.0015 makes the time
    nearly independent of the camera resolution, but the answers are then no longer the original's."""

    def __init__(self, checkpoint, device="cuda", model_batch=16, *, voxel=None, completion=True, sync_timers=False, **kw):
        self.ref = ORIGINAL(checkpoint, device=device, model_batch=model_batch, **kw)
        self.cfg, self.dev, self.voxel, self.sync = self.ref.cfg, torch.device(device), voxel, sync_timers
        self.completion = bool(completion)
        self.net = Net(self.ref.model)
        self.sign = torch.tensor(self.ref.sign, dtype=F64, device=self.dev)
        self.norm = float(self.cfg["norm_scale"])
        self.n_input = int(self.cfg.get("n_input", 2048))
        self.rules = {**DEFAULT_SCALE_RULES, **self.cfg.get("scale_rules", {})}
        self.sigma_max = self.rules["sigma_max_per_max_gap"] * float(np.float32(geo.MAX_GAP))
        self.d_max = self.rules["d_max_per_sigma_max"] * self.sigma_max
        self.boxes = [(torch.tensor(np.asarray(lo, float), device=self.dev), torch.tensor(np.asarray(hi, float), device=self.dev))
                      for lo, hi in geo.CONFIG.get("body_boxes_m", [])]
        base = geo.query12(0.0).copy()
        base[:9] /= self.norm
        base[10] /= 35.0
        self.q12 = torch.tensor(base, device=self.dev)

    def t(self, x, dtype=F64):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.dev)

    # ------------------------------------------------------------------------------------------------ proposals
    def fit(self, coll, anchor, axes, depths):
        """The proposer's test of a pose: close on the run of points around the axis; are the open fingers and the back bar free?
        axes (P,3,3): rows a (approach), b (closing), h (pad); depths (P,D). Returns ok, width, centre, span as (P,D).
        Single precision only finds the points that can matter; every comparison that decides something is in double."""
        g = self.ref.gripper
        ft, hh, maxw, L = g.finger_thickness, g.finger_height / 2, g.max_width, geo.PHYSICAL_FINGER_LENGTH
        margin, minw, empty, gap = PCFG["width_margin_m"], PCFG["min_width_m"], 10, max(ft, 2.5 * PCFG["voxel_m"])
        reach, dev, out = maxw / 2 + 2 * ft + margin, self.dev, []
        mid = coll.mean(0)
        c32 = (coll - mid).float()
        step = max(64, int(5e7 // max(1, len(coll))))
        for s in range(0, len(anchor), step):
            X, an, dd = axes[s:s + step], anchor[s:s + step], depths[s:s + step]
            o32 = (X @ (an - mid)[:, :, None])[..., 0].float()
            A = X[:, 0].float() @ c32.T - o32[:, 0:1]
            m = (A > float(dd.min()) - L - ft - 1e-5) & (A < float(dd.max()) + 1e-5)
            m &= (X[:, 2].float() @ c32.T - o32[:, 2:3]).abs_() < hh + 1e-5
            m &= (X[:, 1].float() @ c32.T - o32[:, 1:2]).abs_() < reach + 1e-5
            pid, j = m.nonzero(as_tuple=True)
            d3 = coll[j] - an[pid]
            F = X[pid]
            A, B, H = ((d3 * F[:, k]).sum(1) for k in range(3))
            k = (H.abs() < hh).nonzero()[:, 0]
            pid, A, B, n = pid[k], A[k], B[k], len(X)
            key, o = torch.sort(pid.double() + (B + 0.5) * 0.5)                  # by pose, then along the closing axis
            A, B, all_p = A[o], B[o], torch.arange(n, device=dev)
            edge = torch.searchsorted(pid, torch.arange(n + 1, device=dev))       # first point of each pose
            pid = torch.repeat_interleave(all_p, edge[1:] - edge[:-1])

            def count(m, at):                                                     # how many of m in each stretch at[i]:at[i+1]
                cs = torch.nn.functional.pad(torch.cumsum(m, 0), (1, 0))[at]
                return cs[1:] - cs[:-1]
            res = []
            for q in range(dd.shape[1]):
                d = dd[:, q]
                dp = d[pid]
                lo_z = dp - L
                in_z = (A > lo_z) & (A < dp)
                mat = in_z & (B.abs() < maxw / 2 + ft)
                i, cnt = mat.nonzero()[:, 0], count(mat, edge)
                if not len(i):
                    res.append(torch.zeros((n, 4), dtype=F64, device=dev))
                    continue
                g_, b, at = pid[i], B[i], torch.nn.functional.pad(torch.cumsum(cnt, 0), (1, 0))
                new = torch.ones(len(b), dtype=torch.bool, device=dev)
                new[1:] = (g_[1:] != g_[:-1]) | (b[1:] - b[:-1] >= gap)
                run, first = torch.cumsum(new, 0) - 1, torch.nn.functional.pad(new.nonzero()[:, 0], (0, 1), value=len(b))
                # the point nearest to the axis: the last one left of it or the first one right of it
                r = torch.searchsorted(key[i], all_p.double() + 0.25)
                hi, lo = torch.minimum(r, at[1:] - 1).clamp_min(0), torch.maximum(r - 1, at[:-1]).clamp(max=len(b) - 1)
                i0 = torch.where(b[lo].abs() <= b[hi].abs(), lo, hi)
                left, right = b[first[run[i0]]], b[first[run[i0] + 1] - 1]
                span = right - left
                w, c = (span + 2 * margin).clamp_min(minw), 0.5 * (left + right)
                ok = (cnt >= empty) & (b[i0].abs() <= gap) & (span + 2 * margin <= maxw)
                B2, half = (B - c[pid]).abs(), (w / 2)[pid]
                body = B2 < half + ft + 1e-6
                bad = (A > lo_z - 1e-6) & (A < dp + 1e-6) & (B2 > half - 1e-6) & body
                bad |= (A > lo_z - ft - 1e-6) & (A < lo_z + 1e-6) & body
                ok &= (count(bad, edge) == 0) & (count(in_z & (B2 < half), edge) >= empty)
                res.append(torch.stack([ok.double(), w, c, span], 1))
            out.append(torch.stack(res, 1))
        o = torch.cat(out)
        return o[..., 0] > 0, o[..., 1], o[..., 2], o[..., 3]

    @staticmethod
    def perp(n):
        ref = torch.zeros_like(n)
        sw = n[..., 2].abs() > 0.95
        ref[..., 2], ref[..., 1] = (~sw).to(n.dtype), sw.to(n.dtype)
        u = torch.linalg.cross(n, ref)
        return u / u.norm(dim=-1, keepdim=True)

    def propose(self, obj, cam, up, height, top_down):
        """proposer.propose_candidates_single_view and propose_top_down: the same candidates in the same order. All poses are tested on
        the GPU at once; only the random draws stay on the CPU, because numpy's generator has to be asked in the original order."""
        dev, vox, g, cap = self.dev, PCFG["voxel_m"], self.ref.gripper, PCFG["max_candidates"]
        rng = np.random.default_rng(0)
        coll = cam[first_per_voxel(cam, vox)]
        ang = np.linspace(0.0, np.pi, PCFG["n_angles"], endpoint=False)
        ca, sa = self.t(np.cos(ang)), self.t(np.sin(ang))
        # --- along and around the surface normal
        si = first_per_voxel(obj, PCFG["seed_voxel_m"]).nonzero()[:, 0]
        sel = rng.choice(len(si), size=min(PCFG["n_points"], len(obj), len(si)), replace=False)
        seeds = obj[si[self.t(sel, torch.long)]]
        mid = obj.mean(0)
        ix = coarse((seeds - mid).float()[None], (obj - mid).float()[None], 36)[0]
        ix = torch.gather(ix, 1, (obj[ix] - seeds[:, None]).square().sum(-1).topk(min(30, len(obj)), largest=False).indices)
        q = obj[ix]
        q = q - q.mean(1, keepdim=True)
        n = self.t(np.linalg.eigh((q.transpose(1, 2) @ q).cpu().numpy())[1][:, :, 0])
        n = torch.where(((n * -seeds).sum(-1, keepdim=True) < 0), -n, n)
        view = seeds / seeds.norm(dim=-1, keepdim=True)
        a0 = -n
        u0 = self.perp(a0)
        v0 = torch.linalg.cross(a0, u0)
        ct, st, az = math.cos(math.radians(30.0)), math.sin(math.radians(30.0)), np.linspace(0.0, 2 * np.pi, 4, endpoint=False)
        A = torch.stack([a0] + [ct * a0 + st * (math.cos(f) * u0 + math.sin(f) * v0) for f in az], 1)
        good = (A * view[:, None]).sum(-1) > 0
        U = self.perp(A)
        V = torch.linalg.cross(A, U)
        Bv = ca[:, None] * U[:, :, None] + sa[:, None] * V[:, :, None]                      # (S,5,T,3)
        Hv = torch.linalg.cross(A[:, :, None].expand_as(Bv), Bv)
        S, K, T = Bv.shape[:3]
        D = len(PCFG["depths_m"])
        gs, gk = good.nonzero(as_tuple=True)
        sid, kid, tid = gs.repeat_interleave(T), gk.repeat_interleave(T), torch.arange(T, device=dev).repeat(len(gs))
        a, b, h = A[sid, kid], Bv[sid, kid, tid], Hv[sid, kid, tid]
        ok, w, c, span = self.fit(coll, seeds[sid], torch.stack([a, b, h], 1), self.t(PCFG["depths_m"]).expand(len(sid), D))
        okl, nk = ok.cpu().numpy().tolist(), good.sum(1).cpu().numpy().tolist()
        lists, at = [], 0
        for s in range(S):                                                        # 8 of the poses of each seed, in random order
            m = nk[s] * T
            pairs = range(m)
            if m > PAIRS:
                pairs = sorted(rng.choice(m, PAIRS, replace=False).tolist(), key=lambda k: k // T)
            found = [(at + k) * D + e for k in pairs for e in range(D) if okl[at + k][e]]
            if found:
                perm = np.arange(len(found))
                rng.shuffle(perm)
                lists.append([found[k] for k in perm])
            at += m
        pick = self.t(self.turns(lists, cap), torch.long)
        i, e = pick // D, pick % D
        d, c = self.t(PCFG["depths_m"])[e], c[i, e]
        tcp = seeds[sid[i]] + c[:, None] * b[i] + (d - geo.Z_HI)[:, None] * a[i]
        out = Cands(torch.stack([b[i], h[i], a[i]], 2), tcp, w[i, e], d, span[i, e], torch.zeros(len(i), dtype=torch.bool, device=dev))
        out = out[(out.width >= geo.MIN_GAP) & (out.width <= geo.MAX_GAP)]
        if top_down is None:
            return out
        # --- straight down
        a = -up
        u0 = self.perp(a[None])[0]
        v0 = torch.linalg.cross(a, u0)
        seeds = obj[first_per_voxel(obj - (obj @ up)[:, None] * up, PCFG["seed_voxel_m"])]
        S = len(seeds)
        b = (ca[:, None] * u0 + sa[:, None] * v0).repeat(S, 1)
        h = torch.linalg.cross(a.expand_as(b), b)
        p, hc, top = seeds.repeat_interleave(T, 0), coll @ up + height, []
        for s in range(0, len(p), step := max(64, int(5e7 // len(coll)))):
            j = slice(s, s + step)
            col = ((b[j] @ coll.T - (b[j] * p[j]).sum(-1, keepdim=True)).abs_() <= g.max_width / 2 + g.finger_thickness) & \
                  ((h[j] @ coll.T - (h[j] * p[j]).sum(-1, keepdim=True)).abs_() < g.finger_height / 2)
            top.append(torch.where(col, hc[None], torch.full((1, 1), -1e9, dtype=F64, device=dev)).amax(1))
        top = torch.cat(top)
        deepest = top_down.get("max_depth_m")
        deepest = float(geo.Z_HI + geo.PAD_DEPTH / 2 if deepest is None else deepest)
        d = torch.minimum(top - float(top_down["clearance_m"]), torch.full_like(top, deepest))
        live = (top > -1e8) & (d > 0)
        anchor = p + (top - (p @ up + height))[:, None] * up
        ok, w, c, span = (x[:, 0] for x in self.fit(coll, anchor, torch.stack([a.expand_as(b), b, h], 1), d[:, None]))
        ok = (ok & live).view(S, T).cpu().numpy()
        i = self.t(self.turns([(np.flatnonzero(ok[s]) + s * T).tolist() for s in range(S) if ok[s].any()], cap), torch.long)
        tcp = anchor[i] + c[i, None] * b[i] + (d[i, None] - geo.Z_HI) * a
        dn = Cands(torch.stack([b[i], h[i], a.expand(len(i), 3)], 2), tcp, w[i], d[i], span[i], torch.ones(len(i), dtype=torch.bool, device=dev))
        return Cands.cat(out, dn[(dn.width >= geo.MIN_GAP) & (dn.width <= geo.MAX_GAP)])

    @staticmethod
    def turns(lists, cap):
        """The original's cap: one pose of every seed per round."""
        out = [x for r in itertools.zip_longest(*lists) for x in r if x is not None]
        return out if cap is None else out[:cap]

    # ------------------------------------------------------------------------------------------------ choosing
    def local(self, cam, c):
        return (cam[None] - c.tcp[:, None]) @ c.R

    def occupancy(self, cam, c):
        """planner.prefilter: points near the thinner contact side."""
        L = self.local(cam, c)
        m = (L[..., 0].abs() <= c.width[:, None] / 2 + geo.FINGER_THICKNESS) & (L[..., 1].abs() <= geo.PAD_WIDTH / 2) & \
            (L[..., 2] >= geo.Z_LO) & (L[..., 2] <= c.depth[:, None])
        e = 0.006 * geo.SCALE
        left = (m & ((L[..., 0] + c.jaw[:, None] / 2).abs() < e)).sum(1)
        right = (m & ((L[..., 0] - c.jaw[:, None] / 2).abs() < e)).sum(1)
        return torch.minimum(left, right)

    # ------------------------------------------------------------------------------------------------ geometry
    def finger_boxes(self, half):
        n, dev = len(half), self.dev
        y, lo_z, hi_z = geo.PAD_WIDTH / 2, geo.Z_LO, geo.Z_HI
        one = torch.ones(n, dtype=F64, device=dev)
        B = [(torch.stack([-half - geo.FINGER_THICKNESS, -y * one, lo_z * one], 1), torch.stack([-half, y * one, hi_z * one], 1)),
             (torch.stack([half, -y * one, lo_z * one], 1), torch.stack([half + geo.FINGER_THICKNESS, y * one, hi_z * one], 1))]
        return B + [(lo.expand(n, 3), hi.expand(n, 3)) for lo, hi in self.boxes]

    def denoise(self, X, gid, G):
        """denoise.denoise per group: outlier removal, then projection on the local quadric. Groups under 12 points stay."""
        n0 = torch.bincount(gid, minlength=G)
        Q, n, slot = pad(X, gid, G)
        valid = torch.arange(Q.shape[1], device=self.dev)[None] < n[:, None]
        dn, inn = neighbours(Q, valid, 32)
        md = dn[..., 1:21].mean(-1)
        use = (valid & (n[:, None] > 21) & (n0[:, None] >= 12)).double()
        cnt = use.sum(1).clamp_min(1)
        mu = (md * use).sum(1) / cnt
        sd = torch.sqrt((((md - mu[:, None]) ** 2) * use).sum(1) / cnt)
        keep = valid & ((use == 0) | (md <= (mu + 2.0 * sd)[:, None]))
        nk = keep.sum(1)
        do = (nk >= 24) & (n0 >= 12)
        g, s = (keep & do[:, None]).nonzero(as_tuple=True)
        out = Q.clone()
        if len(g):
            dk, ix = dn[g, s], inn[g, s]                                          # the 24 nearest of those that are kept
            ok = keep[g[:, None], ix]
            o = torch.argsort((~ok).to(torch.int8), dim=1, stable=True)[:, :24]
            dk, ix = torch.gather(dk, 1, o), torch.gather(ix, 1, o)
            few = (ok.sum(1) < 24).nonzero()[:, 0]
            if len(few):                                                          # rare: look again among the kept ones only
                e = (Q[g[few]] - Q[g[few], s[few]][:, None]).square().sum(-1).masked_fill(~keep[g[few]], 1e6)
                e, j = e.topk(24, largest=False)
                dk[few], ix[few] = e.sqrt(), j
            N = Q[g[:, None], ix]
            h = dk[:, -1].clamp_min(1e-9)
            w = torch.exp(-(dk / h[:, None]) ** 2)
            ws = w.sum(1, keepdim=True)
            m = (w[..., None] * N).sum(1) / ws
            Nc = N - m[:, None]
            _, nrm, e1 = eig3(outer(Nc, w) / ws[..., None])                       # the axes matter: the ridge below is not the same in all
            e2 = torch.linalg.cross(nrm, e1)
            u, v, t = ((Nc @ e[:, :, None])[..., 0] / h[:, None] for e in (e1, e2, nrm))            # scaled by h: well conditioned
            A = torch.stack([torch.ones_like(u), u, v, u * u, u * v, v * v], -1)
            M, Atb = outer(A, w), (A * (w * t)[..., None]).sum(1)
            # the original adds its ridge to the matrix in metres; here the columns are scaled by 1, h, h, h^2, h^2, h^2
            D2 = torch.stack([torch.ones_like(h), h ** 2, h ** 2, h ** 4, h ** 4, h ** 4], 1)
            ridge = 1e-12 + 1e-9 * (M.diagonal(dim1=1, dim2=2) * D2).sum(-1, keepdim=True)
            M = M + torch.diag_embed(ridge / D2)
            cf = torch.cholesky_solve(Atb[..., None], torch.linalg.cholesky_ex(M).L)[..., 0]
            pc = Q[g, s] - m
            up, vp = (pc * e1).sum(-1) / h, (pc * e2).sum(-1) / h
            tp = (torch.stack([torch.ones_like(up), up, vp, up * up, up * vp, vp * vp], -1) * cf).sum(-1) * h
            out[g, s] = m + (up * h)[:, None] * e1 + (vp * h)[:, None] * e2 + tp[:, None] * nrm
        return out, keep

    def occluded(self, cam, c):
        """visibility.occluded_fraction for all candidates."""
        g = self.ref.gripper
        nx, ny, nz = 3, 3, 6
        cen = lambda lo, hi, n: lo + (hi - lo) * (torch.arange(n, dtype=F64, device=self.dev) + 0.5) / n      # noqa: E731
        fx, fy, fz = (v.reshape(-1) for v in torch.meshgrid(cen(0, 1, nx), cen(-g.finger_height / 2, g.finger_height / 2, ny), cen(0, 1, nz), indexing="ij"))
        x = c.width[:, None] / 2 + fx * g.finger_thickness
        lo = -(c.depth + g.depth_base)[:, None]
        z = lo + (0 - lo) * fz
        R = torch.stack([x, fy.expand_as(x), z], -1)
        S = torch.cat([R * torch.tensor([-1.0, 1, 1], dtype=F64, device=self.dev), R], 1)
        Q = (S @ c.R.transpose(1, 2) + c.tcp[:, None]).reshape(-1, 3)
        rq, rp = Q.norm(dim=1), cam.norm(dim=1)
        th = 2.0 * math.sin(3e-3 / 2.0)
        qd, pd = Q / rq[:, None], cam / rp[:, None]
        front = torch.full((len(Q),), float("inf"), dtype=F64, device=self.dev)
        for q, p in Grid(pd[:, :2], th).pairs(qd[:, :2]):
            m = (qd[q] - pd[p]).square().sum(1) <= th * th
            front.scatter_reduce_(0, q[m], rp[p[m]], "amin")
        return (front < rq - 0.005 * geo.SCALE).view(len(c), -1).double().mean(1)

    # ------------------------------------------------------------------------------------------------ network and score
    def score(self, cam, c, T_):
        dev, G = self.dev, len(c)
        with T_("window"):
            L = self.local(cam, c)
            jaw = c.jaw.clamp(geo.MIN_GAP, geo.MAX_GAP)
            clr = geo.G.get("opening_clearance_mm", 0.5) / 1000
            ow = torch.clamp(jaw + 2 * (geo.FINGER_THICKNESS + clr), max=geo.MAX_GAP)
            loz, hiz = -geo.PAD_DEPTH / 2, geo.APPROACH + geo.FINGER_LENGTH
            cz = (loz + hiz) / 2 * (-1.0 if bool((self.sign == 1).all()) else 1.0)
            hx = (ow / 2 + geo.FINGER_THICKNESS) * 1.6
            z = L[..., 2] * self.sign[2]
            win = (L[..., 0].abs() <= hx[:, None]) & (L[..., 1].abs() <= geo.PAD_WIDTH / 2 * 1.6) & ((z - cz).abs() <= (hiz - loz) / 2 * 1.6)
            act = (win.sum(1) > self.net.k).nonzero()[:, 0]
            if len(act) < G:
                c, L, win, jaw, G = c[act], L[act], win[act], jaw[act], len(act)
            if not G:
                return None
            gid, pid = win.nonzero(as_tuple=True)
            raw = L[gid, pid]
            P = raw * self.sign
            n = torch.bincount(gid, minlength=G)
            off = torch.cumsum(n, 0) - n
            vd = -c.tcp / c.tcp.norm(dim=1, keepdim=True)
            vd = (vd[:, None] @ c.R)[:, 0]                                        # view direction in the grasp frame
            vg = vd * self.sign
            q = self.q12.expand(G, 12).clone()
            q[:, 0] = jaw.float() / self.norm
            x = torch.cat([P.float() / self.norm, q[gid], (vg / vg.norm(dim=1, keepdim=True)).float()[gid]], 1)
            nl = n.tolist()
            rngs = [np.random.default_rng(i) for i in range(G)]
            ch = [_chunk_indices(m, self.n_input, g) for m, g in zip(nl, rngs)]    # the window in random parts of 2048 points
            jobs = self.t(np.concatenate([np.stack(k) + o for k, o in zip(ch, off.tolist())]), torch.long)
            jg = torch.repeat_interleave(torch.arange(G, device=dev), torch.tensor([len(k) for k in ch], device=dev))
            first_job = torch.cumsum(torch.bincount(jg, minlength=G), 0) - torch.bincount(jg, minlength=G)
        with T_("taskgeo"):
            M = len(gid)
            agg, cnt = torch.zeros((M, 9), dtype=F64, device=dev), torch.zeros(M, dtype=F64, device=dev)
            lat = torch.zeros((G, 5), dtype=F64, device=dev)
            enc = []
            for s in range(0, len(jobs), NET_BATCH):
                J = jobs[s:s + NET_BATCH]
                X = x[J]
                dm = torch.full((len(J),), self.d_max / self.norm, device=dev)
                cat, gl, idx = self.net.encode(X)
                kl, oo, nr, cr, lt = self.net.heads(X[..., :3], idx, cat, gl, dm)
                nr = nr * torch.where(nr[..., :1] < 0, -1.0, 1.0)
                v = torch.cat([torch.sigmoid(kl)[..., None], oo * self.norm, nr, torch.sigmoid(cr)], -1).double()
                agg.index_add_(0, J.reshape(-1), v.reshape(-1, 9))
                cnt.index_add_(0, J.reshape(-1), torch.ones(J.numel(), dtype=F64, device=dev))
                lat.index_add_(0, jg[s:s + len(J)], lt.double())
                f = (first_job >= s) & (first_job < s + len(J))
                i = first_job[f] - s
                enc.append((X[i, :, :3], cat[i], gl[i]))
            enc = [torch.cat(e) for e in zip(*enc)]
            agg /= cnt.clamp_min(1)[:, None]
            lat /= torch.bincount(jg, minlength=G)[:, None]
            kp = agg[:, 0].float()
            p = kp.double()
            keep = kp >= 0.7
            C = (P + agg[:, 1:4]).float().double() * self.sign
            N = agg[:, 4:7] / agg[:, 4:7].norm(dim=1, keepdim=True).clamp_min(1e-8) * self.sign
            cw = agg[:, 7:9]
        with T_("analytic"):
            S = lambda v, g=gid: torch.zeros((G, *v.shape[1:]), dtype=F64, device=dev).index_add_(0, g, v)      # noqa: E731
            # how finely the corrected surface is sampled -> capture radius (direct_scorer / graspnet_criterion.point_spacing)
            ki = keep.nonzero()[:, 0]
            ev = ki[first_per_voxel(C[ki], PCFG["evidence_voxel_m"], gid[ki])] if len(ki) else ki
            nev = torch.bincount(gid[ev], minlength=G)
            alive = nev >= 12
            Q, nq, _ = pad(C[ev], gid[ev], G)
            vq = torch.arange(Q.shape[1], device=dev)[None] < nq[:, None]
            d8 = neighbours(Q, vq, 9)[0][..., -1]
            d8 = torch.where(vq, d8, torch.full_like(d8, float("inf"))).sort(1).values
            lo_i, hi_i = ((nq - 1).clamp_min(0) // 2)[:, None], (nq // 2).clamp(max=d8.shape[1] - 1)[:, None]
            med = 0.5 * (d8.gather(1, lo_i) + d8.gather(1, hi_i))[:, 0]
            cap = (1.5 * med * math.sqrt(math.pi / 8)).clamp(geo.CAPTURE_MIN, geo.CAPTURE_MAX)
            # observed points in the sweep of the hand: collision, empty
            half = c.width / 2
            bx = self.finger_boxes(half)
            mg = 0.005 * geo.SCALE
            lo = torch.stack([b[0] for b in bx]).amin(0) - mg
            hi = torch.stack([b[1] for b in bx]).amax(0)
            hi[:, 2] = hi[:, 2].clamp_min(0.01 * geo.SCALE)
            sg, sp = ((L >= lo[:, None]) & (L <= hi[:, None] + mg)).all(-1).nonzero(as_tuple=True)
            W = L[sg, sp]
            if len(W):
                fm = first_per_voxel(W, PCFG["evidence_voxel_m"], sg)
                W, used = self.denoise(W[fm], sg[fm], G)
                hit = torch.zeros(G, dtype=torch.long, device=dev)
                for a, b in bx:
                    hit += (used & ((W > a[:, None] + 1e-6) & (W < b[:, None] - 1e-6)).all(-1)).sum(1)
                inner = (used & (W[..., 0].abs() < half[:, None]) & (W[..., 1].abs() < geo.PAD_WIDTH / 2) & (W[..., 2].abs() < geo.PAD_DEPTH / 2)).sum(1)
            else:
                hit = inner = torch.zeros(G, dtype=torch.long, device=dev)
            collision, empty = hit > 0, inner < 10
            # before the approach: the open hand must be free
            Lz = L[..., 2] + geo.APPROACH
            tol, cntp = PCFG["pregrasp_veto_depth_m"], torch.zeros(G, dtype=torch.long, device=dev)
            for a, b in self.finger_boxes(torch.full((G,), geo.MAX_GAP / 2, dtype=F64, device=dev)):
                cntp += ((L[..., 0] > a[:, None, 0] + tol) & (L[..., 0] < b[:, None, 0] - tol) & (L[..., 1] > a[:, None, 1] + tol) &
                         (L[..., 1] < b[:, None, 1] - tol) & (Lz > a[:, None, 2] + tol) & (Lz < b[:, None, 2] - tol)).sum(1)
            veto = cntp >= PCFG["pregrasp_veto_points"]
            # contacts (rich_contact.contacts_from_predictions)
            inpad = lambda Z: (Z[:, 1].abs() <= geo.PAD_WIDTH / 2) & (Z[:, 2].abs() <= geo.PAD_DEPTH / 2)      # noqa: E731
            el0 = inpad(raw) & keep & (raw[:, 0].abs() <= geo.MAX_GAP / 2)
            cpad, nan = inpad(C), float("nan")
            con, ang = torch.full((G, 2, 3), nan, dtype=F64, device=dev), torch.full((G, 2), nan, dtype=F64, device=dev)
            ar = torch.arange(M, device=dev)
            for j, sg_ in ((0, 1.0), (1, -1.0)):
                el = el0 & (raw[:, 0] * sg_ <= 0)
                v = torch.where(el, raw[:, 0] * sg_, torch.full((1,), float("inf"), dtype=F64, device=dev))
                best = torch.full((G,), float("inf"), dtype=F64, device=dev).scatter_reduce(0, gid, v, "amin")
                has = torch.isfinite(best)
                h = el & (v == best[gid])
                hidx = torch.full((G,), M, device=dev).scatter_reduce(0, gid[h], ar[h], "amin").clamp(max=M - 1)
                con[has, j] = C[hidx[has]]
                cj = torch.nan_to_num(con[:, j], nan=1e3)[gid]
                lay = el & cpad & ((C[:, 0] - cj[:, 0]).abs() <= cap[gid]) & (((C[:, 1:] - cj[:, 1:]) ** 2).sum(1) <= geo.CONTACT_RADIUS ** 2)
                li = lay.nonzero()[:, 0]
                g, w = gid[li], p[li]
                nl_, ws = torch.bincount(g, minlength=G), S(w, g)
                cen = S(w[:, None] * C[li], g) / ws.clamp_min(1e-300)[:, None]
                z = C[li] - cen[g]
                ev3, nmin, _ = eig3(S((w[:, None] * z)[:, :, None] * z[:, None, :], g) / ws.clamp_min(1e-300)[:, None, None])
                ok = (nl_ >= 4) & (ws > 1e-12) & (ev3[:, 1] > 1e-9)
                wt = w * cw[li, j].clamp(0, 1)
                s1, s2 = S(wt, g), S(wt * wt, g)
                rich = (s1 ** 2 / s2.clamp_min(1e-12) >= 4) & (s1 > 1e-9)
                nr = N[li]
                nmax = eig3(S((wt[:, None] * nr)[:, :, None] * nr[:, None, :], g) / s1.clamp_min(1e-300)[:, None, None])[2]
                nx = torch.where(rich, nmax[:, 0], nmin[:, 0]).abs().clamp(max=1.0)
                ang[ok, j] = torch.rad2deg(torch.acos(nx[ok]))
            tan = torch.tan(torch.deg2rad(ang))
            fl = torch.tensor(FRICTION_LIST, dtype=F64, device=dev)
            ge = lambda r: torch.where(fl[None] >= r[:, None] - 1e-9, fl[None], torch.full((1, 1), float("inf"), dtype=F64, device=dev)).amin(1)      # noqa: E731
            both = torch.isfinite(ang).all(1)
            mu = ge(torch.where(both, tan.amax(1), torch.full_like(med, float("inf"))))
            fc = both & torch.isfinite(mu)
            jf = torch.isfinite(con).all(-1)
            seen = torch.stack([-vd[:, 0] > 0, vd[:, 0] > 0], 1)
            mus = torch.full((G,), float("inf"), dtype=F64, device=dev)
            for j in (1, 0):
                one = jf[:, j] & ~jf[:, 1 - j] & ~seen[:, 1 - j] & torch.isfinite(ang[:, j])
                mus = torch.where(one, ge(torch.nan_to_num(tan[:, j], nan=float("inf"))), mus)
            clean = ~collision & ~empty
            t1, t2, t3 = fc & clean, ~fc & torch.isfinite(mus) & clean, fc & ~clean
            score = torch.where(jf.any(1), 0.5, 0.0).double()
            tier = torch.full((G,), 4, device=dev)
            for k, mask, val in ((3, t3, 2.1 - mu), (2, t2, 3.1 - mus), (1, t1, 4.1 - mu)):
                score, tier = torch.where(mask, val, score), torch.where(mask, k, tier)
            occ = self.occluded(cam, c)
        with T_("completion"):
            need = (alive & (tier == 1) & ~veto).nonzero()[:, 0]
            if len(need):
                qual = self.patch(need, c, P, C, gid, keep, p, cw, con, ang, cap, vg, jaw, enc, lat, rngs, cam, pid, S)
                score[need] = 3.0 + qual
        with T_("rank"):
            base = torch.tensor([0.0, 3, 2, 1, 0], dtype=F64, device=dev)[tier]
            dl = score - base
            nb = torch.where((tier == 1) & (occ > 0.2), torch.full_like(base, 2.0), base)
            final = torch.where(tier < 4, nb + dl.clamp(max=0) + dl.clamp(min=0) * (1 - occ), score)
            good = alive & ~veto & torch.isfinite(final)
        return dict(c=c, act=act, score=final, good=good, tier=tier, occ=occ, n_jobs=len(jobs),
                    n_need=len(need) if self.completion else 0)

    def patch(self, need, c, P, C, gid, keep, p, cw, con, ang, cap, vg, jaw, enc, lat, rngs, cam, pid, S):
        """Completion of hidden surface (phase B) and rich_contact.rich_patch_score, for tier 1 candidates.
        When self.completion is False, skips virtual hidden-surface completion queries while keeping the
        full observed-surface IRLS contact-patch fitting, support area, mass, and learned gate score."""
        dev, I = self.dev, len(need)
        G = len(c)
        back = torch.full((G,), -1, device=dev)
        back[need] = torch.arange(I, device=dev)
        sel = back[gid] >= 0
        if not self.completion:
            ks = (sel & keep).nonzero()[:, 0]
            X, g = C[ks], back[gid[ks]]
            rel = (p[ks, None] * cw[ks]).clamp(0, 1)
            SI = lambda v, k: torch.zeros((I, *v.shape[1:]), dtype=F64, device=dev).index_add_(0, k, v)      # noqa: E731
            cn, mid = con[need], con[need][:, :, 0].mean(1)
            box, sig = self.t(PP.BOX_M), self.t(PP.SIGMA_M)
            inp = (X[:, 1].abs() <= geo.PAD_WIDTH / 2) & (X[:, 2].abs() <= geo.PAD_DEPTH / 2)
            sup = []
            for j in (0, 1):
                d = X - cn[g, j]
                use = (
                    (d.abs() <= box).all(1)
                    & inp
                    & (d[:, 0].abs() <= cap[need][g])
                    & ((X[:, 0] <= mid[g]) if j == 0 else (X[:, 0] >= mid[g]))
                )
                k = use.nonzero()[:, 0]
                gk, Pk = g[k], X[k]
                Kw = torch.exp(-0.5 * ((d[k] / sig) ** 2).sum(1))
                w0 = rel[k, j].clamp(0, 1) * Kw
                km, pm, num = SI(Kw, gk), SI(w0, gk), torch.bincount(gk, minlength=I)
                w = w0
                ev = None
                for _ in range(PP.IRLS_ITERS):
                    ws = SI(w, gk).clamp_min(1e-300)
                    m = SI(w[:, None] * Pk, gk) / ws[:, None]
                    zc = Pk - m[gk]
                    ev, nrm, _ = eig3(SI((w[:, None] * zc)[:, :, None] * zc[:, None, :], gk) / ws[:, None, None])
                    w = w0 / (1.0 + ((zc * nrm[gk]).sum(1).abs() / PP.ROBUST_TAU_M) ** 2)
                neff = pm ** 2 / SI(w0 * w0, gk).clamp_min(1e-12)
                s = (
                    pm
                    / km.clamp_min(1e-300)
                    * (km / PP.MASS_REF).clamp(max=1)
                    * (ev[:, 1].clamp_min(0).sqrt() / PP.SPREAD_REF_M).clamp(max=1)
                )
                sup.append(torch.where((num >= 4) & (km >= 1e-9) & (pm >= 1e-9) & (neff >= 4), s, torch.zeros_like(s)))
            mu = torch.tan(torch.deg2rad(ang[need])).amax(1)
            gate_ = torch.sigmoid(lat[need].clamp(-10, 10).amin(1))
            return torch.minimum(*sup) * (1.1 - mu).clamp(0, 0.9) * gate_
        wi = back[gid[sel]]
        # spacing of the observation in each window (nearest neighbour in the whole cloud)
        nn = nearest_other(cam)
        dn, m, _ = pad(nn[pid[sel]], wi, I, float("inf"))
        dn = dn.sort(1).values
        sob = 0.5 * (dn.gather(1, ((m - 1) // 2)[:, None]) + dn.gather(1, (m // 2).clamp(max=dn.shape[1] - 1)[:, None]))[:, 0]
        r = self.rules["r_per_obs_spacing"] * sob
        mm = torch.maximum(self.rules["m_per_r"] * r, torch.full_like(r, self.rules["m_per_sigma_max"] * self.sigma_max))
        O, m, _ = pad(P[sel], wi, I, 0.0)
        z = vg[need]
        z = z / z.norm(dim=1, keepdim=True)
        a = torch.zeros_like(z)
        sw = z[:, 2].abs() < 0.9
        a[:, 2], a[:, 1] = sw.double(), (~sw).double()
        u = torch.linalg.cross(z, a)
        u = u / u.norm(dim=1, keepdim=True)
        Bz = torch.stack([u, torch.linalg.cross(z, u)], 2)
        valid = torch.arange(O.shape[1], device=dev)[None] < m[:, None]
        far = torch.arange(I, dtype=F64, device=dev)                           # each window has its own stretch of the grid
        Ps = P[sel]
        Ob, Od = (Ps[:, None] @ Bz[wi])[:, 0], (Ps * z[wi]).sum(1)
        Ob[:, 0] += far[wi]
        grid = Grid(Ob, r.max())

        def vis(i, Q):
            """0 free, 1 observed, 2 unknown, for flat queries Q of windows i."""
            if not len(i):
                return i
            qb, qd, rr, ml = (Q[:, None] @ Bz[i])[:, 0], (Q * z[i]).sum(1), r[i] ** 2, mm[i]
            qb[:, 0] += far[i]
            fr = torch.full((len(i),), -float("inf"), dtype=F64, device=dev)
            for a, b in grid.pairs(qb):
                k = (qb[a] - Ob[b]).square().sum(1) <= rr[a]
                fr.scatter_reduce_(0, a[k], Od[b[k]], "amax")
            gap = fr - qd
            return torch.where(torch.isfinite(fr), torch.where(gap > ml, 2, torch.where(gap < -ml, 0, 1)), 0)

        mar, half_q = self.rules["core_margin_per_max_gap"] * float(np.float32(geo.MAX_GAP)), 1024
        ms, dr = m.tolist(), []
        for j, k in enumerate(need.tolist()):
            g = rngs[k]
            dr.append((g.random((half_q, 3)), g.integers(0, ms[j], half_q), g.random(half_q), g.standard_normal((half_q, 2))))
        u1, u2, g2 = (self.t(np.stack([d[i] for d in dr])) for i in (0, 2, 3))
        ix = self.t(np.stack([d[1] for d in dr]), torch.long)
        hc = torch.stack([jaw[need].float().double() / 2 + mar, torch.full_like(r, geo.PAD_WIDTH / 2 + mar), torch.full_like(r, geo.PAD_DEPTH / 2 + mar)], 1)
        th = torch.maximum(torch.full_like(mm, float(np.float32(geo.MAX_GAP))), 2 * mm)
        core = -hc[:, None] + 2 * hc[:, None] * u1
        tt = mm[:, None] * torch.exp(u2 * torch.log(th / mm)[:, None])
        Q1 = torch.cat([core, torch.gather(O, 1, ix[..., None].expand(-1, -1, 3)) - tt[..., None] * z[:, None] + g2 * r[:, None, None] @ Bz.transpose(1, 2)], 1)
        inf = torch.full((1, 1, 1), float("inf"), dtype=F64, device=dev)
        lo = torch.minimum(torch.where(valid[..., None], O, inf).amin(1), -hc) - r[:, None]
        hi = torch.maximum(torch.where(valid[..., None], O, -inf).amax(1), hc) + r[:, None]
        Q1 = torch.minimum(torch.maximum(Q1, lo[:, None]), hi[:, None])

        def ask(i, Q):
            pr, of_ = [], []
            for s in range(0, len(i), NET_BATCH):
                k = need[i[s:s + NET_BATCH]]
                sl, qo = self.net.query(enc[0][k], enc[1][k], enc[2][k], (Q[s:s + NET_BATCH] / self.norm).float(),
                                        torch.full((len(k),), self.d_max / self.norm, device=dev))
                pr.append(torch.sigmoid(sl))
                of_.append(qo * self.norm)
            return torch.cat(pr), torch.cat(of_).double()

        def gate(i, Q, pr):                                                # only where the answer can matter
            a, b = (pr >= 0.4).nonzero(as_tuple=True)
            out = torch.zeros_like(pr)
            out[a, b] = torch.where(vis(i[a], Q[a, b]) == 2, pr[a, b], torch.zeros_like(pr[a, b]))
            return out
        w1 = torch.arange(I, device=dev)
        p1, o1 = ask(w1, Q1)
        p1 = gate(w1, Q1, p1)
        rounds = [(w1, Q1, p1, o1)]
        hitn = (p1 >= 0.4).sum(1)
        w2 = (hitn > 0).nonzero()[:, 0]
        if len(w2):
            nd, hn = need.tolist(), hitn.tolist()
            dr = [(rngs[nd[j]].integers(0, hn[j], half_q), rngs[nd[j]].standard_normal((half_q, 3))) for j in w2.tolist()]
            ix, g3 = self.t(np.stack([d[0] for d in dr]), torch.long), self.t(np.stack([d[1] for d in dr]))
            hits, at = (p1 >= 0.4).nonzero()[:, 1], torch.cumsum(hitn, 0) - hitn
            ix = hits[at[w2][:, None] + ix]
            Q2 = torch.gather(Q1[w2], 1, ix[..., None].expand(-1, -1, 3)) + g3 * 0.5 * r[w2][:, None, None]
            p2, o2 = ask(w2, Q2)
            rounds.append((w2, Q2, gate(w2, Q2, p2), o2))
        vi, vv, vc = [], [], []
        for w, Q, pr, o in rounds:
            a, b = (pr >= 0.8).nonzero(as_tuple=True)
            v = Q[a, b] + o[a, b]
            ok = vis(w[a], v) != 0
            vi.append(w[a][ok]); vv.append(v[ok]); vc.append(pr[a, b][ok])      # noqa: E702
        vi, vv, vc = torch.cat(vi), torch.cat(vv).float().double() * self.sign, torch.cat(vc).double()
        if len(vi):                                                        # prob_patch.completion_points
            ks = sel & keep
            K, kn, _ = pad(C[ks], back[gid[ks]], I, 1.0)
            o = torch.argsort(vi, stable=True)
            vi, vv, vc = vi[o], vv[o], vc[o]
            VV, vn, slot = pad(vv, vi, I, -1.0)
            dmin = torch.cat([torch.cdist(VV[s:s + 8].float(), K[s:s + 8].float(), compute_mode="use_mm_for_euclid_dist").amin(-1) for s in range(0, I, 8)])
            near = dmin[vi, slot] <= PP.VIRTUAL_NEAR_M
            vi, vv, vc = vi[near], vv[near], vc[near]
        sumc = torch.zeros(I, dtype=F64, device=dev).index_add_(0, vi, vc)
        sump = S(torch.where(keep, p, torch.zeros_like(p)))[need]
        mass = torch.clamp(PP.VIRTUAL_MASS_CAP * sump / sumc.clamp_min(1e-300), max=1.0)
        Vf, Vg, Vc = vv, vi, vc
        ks = (sel & keep).nonzero()[:, 0]
        X = torch.cat([C[ks], Vf])
        g = torch.cat([back[gid[ks]], Vg])
        mult = torch.cat([torch.ones(len(ks), dtype=F64, device=dev), mass[Vg]])
        rel = torch.cat([(p[ks, None] * cw[ks]).clamp(0, 1), Vc[:, None].expand(-1, 2)])
        SI = lambda v, k: torch.zeros((I, *v.shape[1:]), dtype=F64, device=dev).index_add_(0, k, v)      # noqa: E731
        cn, mid = con[need], con[need][:, :, 0].mean(1)
        box, sig = self.t(PP.BOX_M), self.t(PP.SIGMA_M)
        inp = (X[:, 1].abs() <= geo.PAD_WIDTH / 2) & (X[:, 2].abs() <= geo.PAD_DEPTH / 2)
        sup = []
        for j in (0, 1):
            d = X - cn[g, j]
            use = (d.abs() <= box).all(1) & inp & (d[:, 0].abs() <= cap[need][g]) & ((X[:, 0] <= mid[g]) if j == 0 else (X[:, 0] >= mid[g]))
            k = use.nonzero()[:, 0]
            gk, Pk = g[k], X[k]
            Kw = torch.exp(-0.5 * ((d[k] / sig) ** 2).sum(1)) * mult[k]
            w0 = rel[k, j].clamp(0, 1) * Kw
            km, pm, num = SI(Kw, gk), SI(w0, gk), torch.bincount(gk, minlength=I)
            w = w0
            ev = None
            for _ in range(PP.IRLS_ITERS):
                ws = SI(w, gk).clamp_min(1e-300)
                m = SI(w[:, None] * Pk, gk) / ws[:, None]
                zc = Pk - m[gk]
                ev, nrm, _ = eig3(SI((w[:, None] * zc)[:, :, None] * zc[:, None, :], gk) / ws[:, None, None])
                w = w0 / (1.0 + ((zc * nrm[gk]).sum(1).abs() / PP.ROBUST_TAU_M) ** 2)
            neff = pm ** 2 / SI(w0 * w0, gk).clamp_min(1e-12)
            s = pm / km.clamp_min(1e-300) * (km / PP.MASS_REF).clamp(max=1) * (ev[:, 1].clamp_min(0).sqrt() / PP.SPREAD_REF_M).clamp(max=1)
            sup.append(torch.where((num >= 4) & (km >= 1e-9) & (pm >= 1e-9) & (neff >= 4), s, torch.zeros_like(s)))
        mu = torch.tan(torch.deg2rad(ang[need])).amax(1)
        gate_ = torch.sigmoid(lat[need].clamp(-10, 10).amin(1))
        return torch.minimum(*sup) * (1.1 - mu).clamp(0, 0.9) * gate_

    # ------------------------------------------------------------------------------------------------ plan
    @torch.inference_mode()
    def plan(self, points_base, T_base_camera, *, table_z_m=0.0, roi=None, return_candidates=False, feasible=None, top_down=None,
             return_atg=False):
        """FastRGIPlanner.plan: the same arguments; of its answer, what conspace/sim/grounding.py reads."""
        if return_atg:                                                            # the surface itself is asked for: only the original has it
            return self.ref.plan(points_base, T_base_camera, table_z_m=table_z_m, roi=roi, return_candidates=return_candidates,
                                 feasible=feasible, top_down=top_down, return_atg=True)
        start, T_ = time.perf_counter(), Timer(sync=self.sync)
        T = rigid(T_base_camera)
        diag = {}

        def none(reason):
            diag["acceleration"] = dict(times=dict(T_.times), stats={})
            return dict(no_grasp=True, reason=reason, elapsed_s=time.perf_counter() - start, diagnostics=diag)
        with T_("propose"):
            P = self.t(points_base)
            if P.ndim != 2 or P.shape[1] != 3 or not torch.isfinite(P).all():
                raise ValueError("points must be finite Nx3 metres")
            if roi is not None:
                lo, hi = self.t(roi)
                P = P[((P >= lo) & (P <= hi)).all(1)]
            if self.voxel and len(P):
                P = P[first_per_voxel(P, self.voxel)]
            R, t = self.t(T[:3, :3]), self.t(T[:3, 3])
            cam = (P - t) @ R
            obj = cam[P[:, 2] > table_z_m + PCFG["object_point_margin_m"]]
            diag["input_points"] = len(P)
            if len(obj) < 12:
                return none("insufficient_object_points")
            c = self.propose(obj, cam, R[2], float(T[2, 3] - table_z_m), top_down)
        diag["n_proposed"] = len(c)
        if not len(c):
            return none("no_candidates")
        with T_("feasibility"):
            Tw = np.tile(np.eye(4), (len(c), 1, 1))
            Tw[:, :3, :3], Tw[:, :3, 3], wd = (R @ c.R).cpu().numpy(), (c.tcp @ R.T + t).cpu().numpy(), c.width.cpu().numpy()
            if feasible is not None:
                ok = np.array([feasible(a, float(b))[0] for a, b in zip(Tw, wd)], bool)
                diag["feasibility"] = dict(n_in=len(c), n_kept=int(ok.sum()))
                if not ok.any():
                    return none("no_feasible_candidates")
                i = torch.as_tensor(np.flatnonzero(ok), device=self.dev)
                c, Tw, wd = c[i], Tw[ok], wd[ok]
        with T_("prefilter"):
            order = torch.argsort(self.occupancy(cam, c), descending=True, stable=True)[: PCFG["budget"]]
            c = c[order]
        r = self.score(cam, c, T_)
        if r is None:
            return none("no_resolved_windows")
        s, good = r["score"].cpu().numpy(), r["good"].cpu().numpy()
        order = order[r["act"]].cpu().numpy()
        top = r["c"].top.cpu().numpy()
        diag.update(n_selected=len(s), n_ranked=int(good.sum()), acceleration=dict(times=dict(T_.times), stats=dict(inference_observe_jobs=r["n_jobs"], completion_windows=r["n_need"])))
        if not good.any():
            return none("all_candidates_rejected")
        rank = [i for i in np.lexsort((np.arange(len(s)), -s)) if good[i]]
        rows = [dict(model_rank=k + 1, T_world_grasp=Tw[order[i]], width_m=float(wd[order[i]]), score=float(s[i]), selected_window_index=int(i),
                     proposal_source="top_down" if top[i] else "antipodal") for k, i in enumerate(rank)]
        out = dict(no_grasp=False, **rows[0], elapsed_s=time.perf_counter() - start, diagnostics=diag)
        if return_candidates:
            out["ranked_candidates"] = rows
        return out


def install(voxel=None, *, completion=True):
    """Let conspace/sim/grounding.TaskGeoGrasp, which is not modified, build this planner instead of the original."""
    rgi.FastRGIPlanner = lambda *a, **k: GpuPlanner(*a, voxel=voxel, completion=completion, **dict(k, sync_timers=False))
