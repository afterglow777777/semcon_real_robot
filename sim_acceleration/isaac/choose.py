"""Who takes what, in which order, with which contact, put down where. Pieces of motion are planned once; every decision is then
timed exactly on the progress map of the two arms, so choosing is a search with a true score."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..timing import HZ, NODE, constrain, value
from .arm import BODY, CUBE, OPEN, away, hop, ik_all, pose
from .axis import free_map, spread, sweep
from .motion import NoPlan

EMPTY = np.full(9, np.nan)
DWELL = 4  # nodes at every contact (0.2 s); the contact itself is confirmed by its event
Z = 0.232
POOL = ThreadPoolExecutor(12)


class Piece:
    """One stretch of motion: 120 Hz joint path, what is in the hand, and the contact at its end."""

    def __init__(self, path, box=EMPTY, event=None):
        n = (len(path) - 1) // NODE + 1 + (DWELL if event else 0)
        self.q = np.concatenate([path, np.repeat(path[-1:], max(0, n * NODE - len(path)), 0)])[: n * NODE]
        self.box = np.repeat(np.asarray(box)[None], n, 0)
        self.n, self.event = n, event


def contacts(geo, W, it, T_cam, top_down=True):
    """TaskGeo's contact set for one thing, as far as the closing axis is level and the hand comes from above: per closing direction and
    lean the pose nearest to the middle and the two ends of the set along the pad axis, with both hand turns. off: distance (m) from the
    middle of the set. rho: room between the open fingers and the thing, the tolerance of this contact. skew: how far from flush."""
    cand, info = geo.plan(W.cloud, T_cam, it["pts"], top_down=top_down)
    groups, out = {}, []
    B = np.eye(4)
    c, s = np.cos(it["yaw"]), np.sin(it["yaw"])
    B[:2, :2] = [[c, -s], [s, c]]
    B[:3, 3] = [*it["xy"], it["top"] / 2]
    for g in cand:
        T = g["T"].copy()
        if T[2, 2] > -0.75 or abs(T[2, 0]) > 0.05:
            continue
        if T[2, 2] < -0.995:
            T = pose(T[:3, 3], np.arctan2(T[1, 0], T[0, 0]))
        a = np.arctan2(T[1, 0], T[0, 0]) % np.pi
        lean = np.degrees(np.arcsin(np.clip(T[2, 1], -1, 1))) * (
            1 if np.arctan2(T[1, 0], T[0, 0]) % (2 * np.pi) < np.pi else -1
        )
        groups.setdefault((int(np.round(a / np.deg2rad(15))) % 12, int(np.round(lean / 15))), []).append(T)
    for v in groups.values():
        u = np.array([(T[:2, 3] - it["xy"]) @ T[:2, 1] for T in v])
        off = np.array(
            [np.linalg.norm(T[:2, 3] - it["xy"]) + 0.5 * abs(T[2, 3] - (it["top"] - 0.015)) for T in v]
        )
        for j in dict.fromkeys(
            [int(off.argmin()), int((u + 0.3 * off).argmin()), int((u - 0.3 * off).argmax())]
        ):
            for f in (1.0, -1.0):
                T = v[j] @ np.diag([f, f, 1.0, 1.0])
                H = np.linalg.inv(T) @ B
                box = np.r_[
                    H[:3, 3],
                    it["w"] / 2,
                    it["d"] / 2,
                    it["top"] / 2,
                    Rotation.from_matrix(H[:3, :3]).as_rotvec(),
                ]
                rho = OPEN - np.abs(spread(box[None], CUBE)[0][:, 0]).max()
                t = (np.arctan2(T[1, 0], T[0, 0]) - it["yaw"]) % (np.pi / 2)
                lack = max(
                    0.0,
                    abs(box[1]) + 0.010 - np.abs(spread(np.r_[0, 0, 0, box[3:]][None], CUBE)[0][:, 1]).max(),
                )  # part of the 20 mm pad that hangs over the edge
                if rho > 0.003:
                    out.append(
                        dict(
                            T=T,
                            box=box,
                            lack=float(lack),
                            rho=float(rho),
                            off=float(off[j]),
                            skew=float(min(t, np.pi / 2 - t)),
                            lean=float(np.arccos(np.clip(-T[2, 2], -1, 1))),
                        )
                    )
    return out, dict(n=len(cand), groups=len(groups), poses=len(out))


def room(T, o):
    """Room (m) between the open fingers of a hand at T and thing o."""
    c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
    e = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * [o["w"] / 2, o["d"] / 2]
    P = np.c_[o["xy"] + e @ np.array([[c, s], [-s, c]]), np.full(4, o["top"] - 0.01)]
    return float(OPEN - np.abs((P - T[:3, 3]) @ T[:3, 0]).max())


def raised(T, h):
    T = T.copy()
    T[2, 3] += h
    return T


def hang(T, box):
    """How far a held thing reaches below the middle of the hand."""
    return 0.0 if np.isnan(box[0]) else float(-(spread(box[None], CUBE)[0] @ T[2, :3]).min())


class Choice:
    def __init__(self, scene, q0, park, held=(None, None), rim=0.0):
        self.rim = rim
        self.sc, self.q0, self.park, self.held = scene, q0, park, held
        self.S = [{}, {}]
        self.post = [{}, {}]
        self.why = {}

    def _best_hop(self, i, q, T, box, skip, q1=None, shapes=(("joint", Z), ("line", Z), ("joint", Z + 0.03))):
        e = None
        lift = (
            0 if np.isnan(box[0]) else hang(T, box) + self.rim + 0.016 - Z
        )  # what hangs below the hand has to pass over the rim
        for st, z in shapes:
            z += max(0, lift)
            try:
                return hop(
                    i,
                    q,
                    BODY[i].frames(q[None])[0, 6],
                    T,
                    z,
                    st,
                    self.sc,
                    None if np.isnan(box[0]) else box,
                    skip,
                    q1,
                )
            except NoPlan as x:
                e = x
        raise NoPlan(str(e))

    def add(self, i, k, it, grasps, slot, D):
        """Plan how arm i takes thing k to its slot. The thing and the hand keep their relative pose, so where the hand puts it down
        follows from how the thing shall stand. All postures are checked in one go, then the cheapest pair that has a path wins."""
        if self.held[1 - i] is not None and self.held[1 - i]["k"] == k:
            return
        mine = self.held[i] is not None and self.held[i]["k"] == k
        takes = []
        if mine:
            takes = [(0.0, dict(self.held[i]["g"], box=self.held[i]["box"]), self.q0[i])]
        elif grasps:
            c = [(g, q) for g, s in zip(grasps, ik_all(i, [g["T"] for g in grasps])) for q in s]
            if c:
                S = self.sc.clear(
                    i, np.array([q for _, q in c]), np.repeat(EMPTY[None], len(c), 0), (k,), detail=True
                )[0]
                takes = [
                    (
                        np.abs(q - self.q0[i]).max()
                        + 10 * g["off"]
                        + 40 * g["lack"]
                        + g["skew"]
                        + 0.5 * g["lean"],
                        g,
                        q,
                    )
                    for (g, q), s in zip(c, S)
                    if s > 0
                ]
            if not takes:
                self.why[i, k] = "contact blocked" if c else "out of reach"
                return
        puts, low = [], D["floor"] + it["height"] / 2 + 0.006
        takes.sort(key=lambda o: o[0])
        for c, g, qg in takes[:10]:
            H = np.eye(4)
            H[:3, :3], H[:3, 3] = Rotation.from_rotvec(g["box"][6:]).as_matrix(), g["box"][:3]
            rel = np.linalg.inv(H)
            a = np.arctan2(rel[1, 0], rel[0, 0])
            for y, extra in [(t * np.pi / 2, 0.0) for t in range(4)] + [
                (np.pi / 2 - a, 0.5),
                (-np.pi / 2 - a, 0.5),
            ]:  # the thing square in the drawer, or else the hand
                T = pose([*slot, low], y) @ np.diag([1.0, -1.0, -1.0, 1.0]) @ rel
                puts.append((c + extra, g, qg, T))
        c = []
        for (cost, g, qg, T), s in zip(puts, ik_all(i, [p[3] for p in puts])):
            c += [(cost + np.abs(q - qg).max(), g, qg, T) for q in s]
        c.sort(key=lambda o: o[0])
        ways, err, n = {}, "no room in the slot" if c else "the slot is out of reach", 0
        for m in range(0, len(c), 8):
            rows = [
                (o, h, q)
                for o in c[m : m + 8]
                for h in np.linspace(0, max(0.0, D["top"] + 0.035 - o[3][2, 3]), 5)
                for q in ik_all(i, [raised(o[3], h)])[0]
                if np.abs(q - o[2]).max() < 3.2
            ]
            if not rows:
                continue
            S = self.sc.clear(
                i,
                np.array([r[2] for r in rows]),
                np.array([r[0][1]["box"] for r in rows]),
                (k, ("slot", k)),
                detail=True,
            )[0]
            done = set()
            for (o, h, q), s in zip(rows, S):  # as low as hand, thing and drawer allow
                if s <= 0 or id(o) in done:
                    continue
                done.add(id(o))
                g, qg = o[1], o[2]
                key = id(g), tuple(qg.round(3))
                Td = o[3].copy()
                Td[2, 3] += h
                n += 1
                if n > 10:
                    break
                try:
                    if not mine:
                        if key not in ways:
                            ways[key] = None
                            try:
                                ways[key] = self._best_hop(i, self.q0[i], g["T"], EMPTY, (k,))
                            except NoPlan as x:
                                err = str(x)
                        if ways[key] is None:
                            continue
                        qg = ways[key][-1]
                    b = self._best_hop(i, qg, Td, g["box"], (k, ("slot", k)))
                except NoPlan as x:
                    err = str(x)
                    continue
                self.S[i]["S", k] = (
                    Piece(np.repeat(self.q0[i][None], 2, 0), g["box"])
                    if mine
                    else Piece(ways[key], EMPTY, ("close", k))
                )
                self.S[i]["c", k] = Piece(b, g["box"], ("open", k))
                self.post[i][k] = dict(qg=qg, qd=b[-1], Tg=g["T"], g=g, box=g["box"])
                return
        self.why[i, k] = err

    def add_all(self, things, G, spot, D):
        list(
            POOL.map(
                lambda a: self.add(a[0], a[1], things[a[1]], G.get(a[1], []), spot[a[1]], D),
                [(i, k) for k in things for i in (0, 1)],
            )
        )

    def link(self):
        """Ways between things, and home."""
        for i in (0, 1):

            def way(ab):
                a, b = ab
                p, r = self.post[i][a], self.post[i][b]
                try:
                    return Piece(
                        self._best_hop(i, p["qd"], r["Tg"], EMPTY, (a, b, ("slot", a)), r["qg"]),
                        EMPTY,
                        ("close", b),
                    )
                except NoPlan:
                    return None

            pairs = [
                (a, b)
                for a in self.post[i]
                for b in self.post[i]
                if a != b and not (self.held[i] is not None and self.held[i]["k"] == b)
            ]
            self.S[i].update({n: p for n, p in zip(pairs, POOL.map(way, pairs)) if p})
            for a, p in self.post[i].items():
                try:
                    self.S[i][a, "H"] = Piece(away(i, p["qd"], self.park[i], self.sc, (a, ("slot", a))))
                except NoPlan as x:
                    self.why[i, a, "H"] = str(x)
            self.S[i]["S", "H"] = Piece(
                np.repeat(self.q0[i][None], 2, 0), EMPTY if self.held[i] is None else self.held[i]["box"]
            )  # with no way out an arm waits where it is
            if self.held[i] is None:
                still = np.abs(self.q0[i] - self.park[i]).max() < 0.02
                try:
                    self.S[i]["S", "H"] = Piece(
                        np.repeat(self.q0[i][None], 2, 0)
                        if still
                        else away(i, self.q0[i], self.park[i], self.sc)
                    )
                except NoPlan as x:
                    self.why[i, "S", "H"] = str(x)

    def maps(self):
        self.at, Zs = [], []
        for i in (0, 1):
            z = [sweep(BODY[i], p.q[::NODE], p.box) for p in self.S[i].values()]
            e = np.cumsum([0] + [q["n"] for q in z])
            self.at.append({k: np.arange(e[j], e[j + 1]) for j, k in enumerate(self.S[i])})
            out = {k: torch.cat([q[k] for q in z]) for k in ("X", "C", "reach", "cum")}
            out["part"] = torch.cat([torch.full((q["n"],), j, device="cuda") for j, q in enumerate(z)])
            Zs.append(dict(z[0], **out, rho=torch.stack([q["rho"] for q in z]).amax(0), n=len(out["X"])))
        own = [
            [{v for v in (n if n[0] != "c" else n[1:]) if v not in ("S", "H")} for n in S] for S in self.S
        ]  # a thing is carried by one arm only, so these pieces never meet
        never = torch.tensor([[bool(a & b) for b in own[1]] for a in own[0]], device="cuda").reshape(
            len(own[0]), len(own[1])
        )
        self.F = free_map(*Zs, skip=never[Zs[0]["part"]][:, Zs[1]["part"]]).cpu().numpy()

    def chain(self, i, seq):
        names, a = [], "S"
        for b in seq:
            names += [(a, b), ("c", b)]
            a = b
        names.append((a, "H"))
        return names if all(n in self.S[i] for n in names) else None

    def grid(self, A, B):
        return self.F[
            np.ix_(np.concatenate([self.at[0][n] for n in A]), np.concatenate([self.at[1][n] for n in B]))
        ]

    def time(self, d, before=()):
        """Exact shortest time of a decision, in seconds, inf if it cannot be done."""
        if d in self.memo:
            return self.memo[d]
        A, B = self.chain(0, d[0]), self.chain(1, d[1])
        t = np.inf
        if A is not None and B is not None:
            t = float(value(self.order(self.grid(A, B), A, B, before))[0, 0]) * NODE / HZ
        self.memo[d] = t
        return t

    def order(self, F, A, B, before):
        """Things that must be put down before others are: a region of the map, whoever carries them."""
        pos = [{}, {}]
        for i, N in enumerate((A, B)):
            e = 0
            for n in N:
                e += self.S[i][n].n
                if n[0] == "c":
                    pos[i][n[1]] = e - 1
        for a, b in before:
            for i in (0, 1):
                if a in pos[i] and b in pos[i] and pos[i][a] > pos[i][b]:
                    F = np.zeros_like(F)
            if a in pos[0] and b in pos[1]:
                F = constrain(F.copy(), [(1, pos[1][b] - DWELL, pos[0][a])])
            if a in pos[1] and b in pos[0]:
                F = constrain(F.copy(), [(0, pos[0][b] - DWELL, pos[1][a])])
        return F

    def search(self, things, hint=None, before=(), limit=600, seed=0):
        """Start from the Brain's proposal and a few random ones, move or swap single things while the exact time improves."""
        self.memo = {}
        r = np.random.default_rng(seed)
        things = [k for k in things if any(("c", k) in self.S[i] for i in (0, 1))]
        first = [self.held[i]["k"] if self.held[i] else None for i in (0, 1)]
        fix = lambda d: tuple(
            tuple(([first[i]] if first[i] in things else []) + [k for k in d[i] if k not in first])
            for i in (0, 1)
        )

        def rand():
            d = [[], []]
            for k in r.permutation(len(things)):
                k = things[k]
                c = [i for i in (0, 1) if ("c", k) in self.S[i]]
                d[c[r.integers(len(c))]].append(k)
            return fix(d)

        best, starts = (np.inf, None), ([fix([[k for k in h if k in things] for h in hint])] if hint else [])
        n = 0
        while len(self.memo) < limit and n < 40:
            d = starts[n] if n < len(starts) else rand()
            n += 1
            t = self.time(d, before)
            go = True
            while go and len(self.memo) < limit:
                go = False
                near = []
                for i in (0, 1):
                    for a in range(len(d[i])):
                        k = d[i][a]
                        rest = [list(d[0]), list(d[1])]
                        rest[i].pop(a)
                        for j in (0, 1):
                            for b in range(len(rest[j]) + 1):
                                e = [list(rest[0]), list(rest[1])]
                                e[j].insert(b, k)
                                near.append(fix(e))
                for a in d[0]:
                    for b in d[1]:
                        near.append(
                            fix([[b if k == a else k for k in d[0]], [a if k == b else k for k in d[1]]])
                        )
                for e in dict.fromkeys(near):
                    u = self.time(e, before)
                    if u < t - 1e-6:
                        d, t, go = e, u, True
            if t < best[0]:
                best = t, d
        return best

    def program(self, d, before=()):
        A, B = self.chain(0, d[0]), self.chain(1, d[1])
        V = value(self.order(self.grid(A, B), A, B, before))
        out = []
        for i, N in enumerate((A, B)):
            q, ev, e = np.concatenate([self.S[i][n].q for n in N]), [], 0
            for n in N:
                p = self.S[i][n]
                e += p.n
                if p.event:
                    ev.append(dict(kind=p.event[0], k=p.event[1], start=e - 1 - DWELL, end=e - 1))
            out.append(dict(q=q, events=ev, n=e, box=np.concatenate([self.S[i][n].box for n in N])))
        return V, out


def slots(things, D, n_max=None):
    """One row along the drawer, things keep their left-to-right order, packed from the sides so that the hands stay apart."""
    y = sorted(things, key=lambda k: things[k]["xy"][1])
    lo, hi = D["y0"] + 0.062, D["y1"] - 0.062
    n = len(y)
    p = min(0.095, (hi - lo) / max(1, n - 1))
    m = sum(things[k]["xy"][1] <= 0 for k in y)
    x = (D["front"] + D["rear"]) / 2
    return {k: (x, lo + p * j if j < m else hi - p * (n - 1 - j)) for j, k in enumerate(y)}
