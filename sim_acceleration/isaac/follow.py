"""A path that belongs to the things it touches. Near a thing it is fixed to the thing, near the drawer to the drawer; when the
thing moves, that part of the path moves with it and only those rows of the map change.
How long a look stays good decides whether the hand may go where it hides the thing: age at contact <= (rho - E0) / speed."""

import numpy as np
import torch
from conspace.sim.collision import R_BODY

from ..timing import HZ, NODE, constrain, stretch, value
from .arm import BODY, VMAX, free
from .axis import free_map, sweep
from .choose import DWELL, room
from .motion import NoPlan, base, kin, ufca

E0, W0 = 0.003, 0.003  # error of one look (m); speed that something unseen is given credit for (m/s)
CAM = np.array([0.25, 0.0, 1.07])
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def whole(a, o):
    """Is o the known thing a, seen whole? Then its yaw, read the way that is nearest to the old one, else None. Half a thing is no look."""
    if (
        abs(wrap(a["hue"] - o["hue"])) > 0.25
        or abs(o["top"] - o.get("floor", 0.0) - a["top"] + a.get("floor", 0.0)) > 0.006
    ):
        return None
    best = None
    for m in range(-1, 3):  # the same box read with its sides swapped
        w, d = (o["w"], o["d"]) if m % 2 == 0 else (o["d"], o["w"])
        if max(abs(w - a["w"]), abs(d - a["d"])) > 0.002:
            continue
        y = wrap(o["yaw"] + m * np.pi / 2 - a["yaw"])
        if best is None or abs(y) < abs(best):
            best = y
    return None if best is None else float(a["yaw"] + best)


class Sight:
    slide = 0.0  # the drawer, as last seen
    """Where every thing was last seen whole, when, and how fast it was going."""

    def __init__(self, things, t):
        self.o = dict(things)
        self.h = {k: [(t, np.array(o["xy"]))] for k, o in things.items()}

    def age(self, k, t):
        return t - self.h[k][-1][0]

    def speed(self, k):
        h = self.h[k]
        v = [
            max(0.0, np.linalg.norm(b[1] - a[1]) - 0.0015) / (b[0] - a[0])
            for a, b in zip(h[:-1], h[1:])
            if a[0] > h[-1][0] - 0.35
        ]
        return max(v + [W0])

    def update(self, items, t, names, held=None):
        """Only a thing that is seen whole counts as seen: a half covered one would seem to have moved. Every look belongs to one thing, the
        nearest of those it fits; held: where the things in the hands are. So a covered thing is never mistaken for its twin elsewhere."""
        held = held or {}
        got = {}
        for o in items:
            c = [
                (np.linalg.norm(o["xy"] - held.get(k, a["xy"])), k, m)
                for k, a in self.o.items()
                if (m := whole(a, o)) is not None
            ]
            if c:
                r, k, m = min(c, key=lambda v: v[0])
                got[k] = min(got.get(k, (9.0, 0, 0)), (r, m, tuple(o["xy"])), key=lambda v: v[0])
        for k in names:
            if k in got:
                _, m, xy = got[k]
                self.o[k] = dict(self.o[k], xy=np.array(xy), yaw=m)
                self.h[k] = [p for p in self.h[k] if p[0] > t - 1.0] + [(t, np.array(xy))]


class Program:
    """The chosen plan of both arms with its map."""

    def __init__(self, C, d, before=()):
        self.sc, self.before, self.aim, self.slid = C.sc, tuple(before), {}, {}
        self.seg = [[], []]
        for i in (0, 1):
            for name in C.chain(i, d[i]):
                p = C.S[i][name]
                self.seg[i].append(
                    dict(name=name, q=p.q, box=p.box, event=p.event, Z=sweep(BODY[i], p.q[::NODE], p.box))
                )
                if p.event and p.event[0] == "open":
                    self.slid[p.event[1]] = C.sc.slide
                if p.event and p.event[0] == "close":
                    g = C.post[i][p.event[1]]["g"]
                    self.aim[p.event[1]] = g["T"]
        self.F = C.grid(C.chain(0, d[0]), C.chain(1, d[1])).copy()
        self.finish()

    def room(self, k, o):
        """What is left between the open fingers and thing o if the hand closes as planned: the tolerance of this contact now."""
        return room(self.aim[k], o)

    def finish(self):
        self.q, self.events, self.n, self.at = [], [], [], []
        for i in (0, 1):
            e, ev, at = 0, [], []
            for s in self.seg[i]:
                at.append(e)
                e += len(s["box"])
                if s["event"]:
                    ev.append(dict(kind=s["event"][0], k=s["event"][1], start=e - 1 - DWELL, end=e - 1))
            self.q.append(np.concatenate([s["q"] for s in self.seg[i]]))
            self.events.append(ev)
            self.n.append(e)
            self.at.append(at)
        F = self.F.copy()
        pos = [{v["k"]: v for v in self.events[i] if v["kind"] == "open"} for i in (0, 1)]
        for a, b in self.before:
            for i in (0, 1):
                if a in pos[i] and b in pos[1 - i]:
                    F = constrain(F, [(1 - i, pos[1 - i][b]["start"], pos[i][a]["end"])])
        self.V = value(F)
        self.look = {}
        return self

    def brink(self, i, j):
        """Last node at which the hand is still up before it goes down into the drawer at the end of piece j."""
        q = self.seg[i][j]["q"]
        z = BODY[i].frames(q[::4])[:, 6, 2, 3]
        return self.at[i][j] + 4 * int(np.flatnonzero(z > z.min() + 0.9 * (z.max() - z.min()))[-1]) // NODE

    def cover(self, i, j, o):
        """Last node before contact from which the camera still sees the top of thing o past this arm, None if it never does."""
        s = self.seg[i][j]
        n = len(s["box"]) - 1 - DWELL
        X = s["Z"]["X"][: n + 1, torch.as_tensor(np.flatnonzero(BODY[i].f >= 1), device="cuda")]
        c, r = np.cos(o["yaw"]), np.sin(o["yaw"])
        e = np.array([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]]) * [o["w"] / 2, o["d"] / 2]
        R = np.c_[o["xy"] + e @ np.array([[c, r], [-r, c]]), np.full(5, o["top"])]
        R = torch.as_tensor(R, device="cuda", dtype=torch.float32)
        A = torch.as_tensor(CAM, device="cuda", dtype=torch.float32)
        D = R - A
        u = (((X[:, :, None] - A) * D).sum(-1) / (D * D).sum(-1)).clamp(0, 0.97)
        g = (X[:, :, None] - A - u[..., None] * D).norm(dim=-1).amin((1, 2)).cpu().numpy()
        seen = np.flatnonzero(g > R_BODY + 0.004)
        return self.at[i][j] + int(seen[-1]) if len(seen) else None

    def moved(self, i, what, new, x):
        """A new program in which arm i makes its contact `what` where its partner is now: ('close', k) with thing k as seen, ('open', k) with
        the slide of the drawer. x: progress of both arms when it takes over."""
        from copy import copy

        sc, k = copy(self.sc), what[1]
        sc.boxes = dict(self.sc.boxes)
        j = next(a for a, s in enumerate(self.seg[i]) if s["event"] == what)
        A, B = self.seg[i][j], self.seg[i][j + 1]
        take = what[0] == "close"
        was = sc.boxes[k] if take else sc.slide
        if take:
            old = was
            dy = wrap(new["yaw"] - old[2])
            dp = np.array(new["xy"]) - old[:2]
        else:
            old = np.zeros(3)
            dy = 0.0
            dp = np.array([new - self.slid[k], 0.0])

        def shift(T, f):
            c, s = np.cos(f * dy), np.sin(f * dy)
            R = np.zeros((len(f), 3, 3))
            R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1
            out = T.copy()
            out[:, :3, :3] = R @ T[:, :3, :3]
            out[:, :2, 3] = (
                np.einsum("nij,nj->ni", R[:, :2, :2], T[:, :2, 3] - old[:2]) + old[:2] + f[:, None] * dp
            )
            return out

        def bend(q, f):
            h = np.unique(np.r_[np.arange(0, len(q), 3), len(q) - 1])
            T = shift(BODY[i].frames(q[h])[:, 6], f[h])
            B_ = T.copy()
            B_[:, :3, 3] -= base[i]
            U, _, W = np.linalg.svd(B_[:, :3, :3])
            B_[:, :3, :3] = U @ W
            sols, _ = ufca.ik_batch(B_, nthreads=2)
            dq, last = [], np.zeros(6)
            for s, p, w in zip(sols, q[h], f[h]):
                if w == 0:
                    last = np.zeros(6)
                else:
                    s = s[((s >= kin.LOWER) & (s <= kin.UPPER)).all(1)]
                    if not len(s):
                        raise NoPlan("out of reach")
                    c = s[np.abs(s - p - last).max(1).argmin()] - p
                    if np.abs(c - last).max() > (0.3 if dq else 0.8):
                        raise NoPlan("branch jump")  # the carry begins already displaced
                    last = c
                dq.append(last)
            return q + np.column_stack([np.interp(np.arange(len(q)), h, c) for c in np.array(dq).T])

        def pace(q):
            """Same curve, slower where a joint would be too fast; whole nodes long."""
            return stretch(q, VMAX, pad_end=True)

        def high(q):
            """First and last tick at which the hand is up."""
            z = BODY[i].frames(q[::4])[:, 6, 2, 3]
            h = np.flatnonzero(z > z.min() + 0.9 * (z.max() - z.min()))
            return 4 * int(h[0]), 4 * int(h[-1])

        def end(p):
            return len(p["q"]) - (DWELL * NODE if p["event"] else 0)

        def whole_(q, tail, p):
            q = q if len(q) % NODE == 0 else np.concatenate([q, np.repeat(q[-1:], NODE - len(q) % NODE, 0)])
            return np.concatenate([q, np.repeat(tail[-1:], DWELL * NODE, 0)]) if p["event"] else q

        # the way to the contact: bent from now on, complete before the fingers reach the height of the thing, or the hand goes down into the drawer
        a = max(0, int(np.ceil((x[i] - self.at[i][j]) * NODE)))
        e = end(A)
        if take:
            z = BODY[i].frames(A["q"][:e:4])[:, 6, 2, 3]
            h = np.flatnonzero(z > new["top"] + 0.027)
            b = 4 * int(h[-1]) if len(h) else 0
        else:
            b = high(A["q"])[1]
        if b - a < 18:
            raise NoPlan("too late")
        t = np.arange(len(A["q"]))
        Q = bend(A["q"], np.where(t < b, smooth((t - a) / (b - a)), 1.0))
        qa = whole_(np.concatenate([Q[:a], pace(Q[a:e])]), Q, A)
        # the way from it: straight up as it was made, then back onto the old path
        u0, u1 = high(B["q"])
        t = np.arange(len(B["q"]))
        Q = bend(B["q"], np.where(t < u0, 1.0, 1 - smooth((t - u0) / max(1, u1 - u0))))
        qb = whole_(pace(Q[: end(B)]), Q, B)
        P = Program.__new__(Program)
        P.sc, P.before, P.aim, P.slid = sc, self.before, dict(self.aim), dict(self.slid)
        P.seg = [list(self.seg[0]), list(self.seg[1])]
        skips = [tuple(v for n in p["name"] for v in (n, ("slot", n))) for p in (A, B)]
        if take:
            sc.boxes[k] = (*new["xy"], new["yaw"], *old[3:])
            P.aim[k] = shift(self.aim[k][None], np.ones(1))[0]
        else:
            sc.slide = new
            P.slid[k] = new
        try:
            for q, s, skip, cut in ((qa, A, skips[0], a), (qb, B, skips[1], 0)):
                w = q[cut::4]
                S, at = sc.clear(i, w, np.repeat(s["box"][:1], len(w), 0), skip, detail=True)
                if not free(S):
                    raise NoPlan(f"blocked {1e3 * S.min():.0f} mm {at}")
        finally:  # what is true now is put in place by whoever takes the new program
            if take:
                sc.boxes[k] = was
            else:
                sc.slide = was
        for m, q in ((j, qa), (j + 1, qb)):
            s = self.seg[i][m]
            box = np.repeat(s["box"][:1], len(q) // NODE, 0)
            P.seg[i][m] = dict(s, q=q, box=box, Z=sweep(BODY[i], q[::NODE], box))
        # the map: rows of the two changed pieces against whatever the other arm still has to do
        o = 1 - i
        y = int(x[o])
        s0 = self.at[i][j]
        s1 = self.at[i][j + 2] if j + 2 < len(self.seg[i]) else self.n[i]
        Zn, Zo = join([P.seg[i][j]["Z"], P.seg[i][j + 1]["Z"]]), join([s["Z"] for s in self.seg[o]], y)
        N = free_map(*((Zn, Zo) if i == 0 else (Zo, Zn))).cpu().numpy()
        N = N if i == 0 else N.T
        F = self.F if i == 0 else self.F.T
        full = np.zeros((len(N), F.shape[1]), bool)
        full[:, y:] = N
        F = np.concatenate([F[:s0], full, F[s1:]])
        P.F = F if i == 0 else F.T
        P.finish()
        if take:
            sc.boxes[k] = (*new["xy"], new["yaw"], *old[3:])
        else:
            sc.slide = new
        path = P.q[i]
        if not np.isfinite(path).all() or (path < kin.LOWER).any() or (path > kin.UPPER).any():
            raise NoPlan("joint bounds")
        if (np.abs(np.diff(path, axis=0)) * HZ > VMAX + 1e-6).any():
            raise NoPlan("joint speed")
        if np.any(np.ceil(x) >= P.V.shape) or not np.isfinite(P.V[tuple(np.ceil(x).astype(int))]):
            raise NoPlan("no schedule")
        return P


def join(Z, start=0):
    """Sweeps of successive pieces as one, from a node on."""
    out = {k: torch.cat([z[k] for z in Z])[start:] for k in ("X", "C", "reach", "cum")}
    out["part"] = torch.cat([torch.full((z["n"],), j, device="cuda") for j, z in enumerate(Z)])[start:]
    return dict(Z[0], **out, rho=torch.stack([z["rho"] for z in Z]).amax(0), n=len(out["X"]))
