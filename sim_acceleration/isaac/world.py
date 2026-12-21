"""What one picture says: loose things, the open drawer, everything else as a distance field. The arms are taken out by their own model."""

import cv2
import numpy as np
import torch
from conspace.sim.collision import R_BODY

from . import vision
from .arm import BODY


def fit(rgb, items):
    """Every loose thing as an upright box: middle, yaw, sides, height, colour."""
    out = []
    for o in items:
        p = o["pts"]
        roof = p[p[:, 2] > o["xyz"][2] - 0.003]
        if len(roof) < 40:
            continue
        (x, y), (w, d_), a = cv2.minAreaRect((roof[:, :2] * 1000).astype(np.float32))
        a = np.deg2rad(a)
        a = (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
        c, s = np.cos(a), np.sin(a)
        u = (roof[:, :2] - [x / 1000, y / 1000]) @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(u, [0.5, 99.5], axis=0)
        m = (lo + hi) / 2
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[o["mask"]]
        hue = np.angle(np.exp(1j * hsv[:, 0] * np.pi / 90).mean())
        out.append(
            dict(
                id=o["id"],
                xy=np.array([x / 1000 + c * m[0] - s * m[1], y / 1000 + s * m[0] + c * m[1]]),
                yaw=float(a),
                w=float(hi[0] - lo[0]),
                d=float(hi[1] - lo[1]),
                top=float(o["xyz"][2]),
                height=float(o["xyz"][2]),
                hue=float(hue),
                pts=p,
                uv=o["uv"],
                xyz=o["xyz"],
            )
        )
    return out


def behind(S, h=0.006):
    """What is seen and everything below it. The camera looks from above; what lies under a seen surface was never looked into and does not count as free."""
    k = np.floor(S / h).astype(int)
    _, i = np.unique(k, axis=0, return_index=True)
    A = S[i]
    n = (A[:, 2] / h).astype(int)
    r = np.repeat(np.arange(len(A)), n)
    j = np.arange(len(r)) - np.repeat(np.r_[0, np.cumsum(n)[:-1]], n)
    return np.concatenate([S, np.c_[A[r, :2], (j + 0.5) * h]])


def edge(P, top):
    """Front edge of the open drawer: its x in every centimetre of y, nan where it is hidden."""
    m = np.isfinite(P).all(2) & (abs(P[:, :, 2] - top) < 0.004) & (P[:, :, 0] > 0.05) & (P[:, :, 0] < 0.41)
    x, y = P[m][:, 0], P[m][:, 1]
    k = np.floor((y + 0.40) / 0.01).astype(int)
    ok = (k >= 0) & (k < 90)
    out = np.full(90, np.inf)
    np.minimum.at(out, k[ok], x[ok])
    n = np.bincount(k[ok], minlength=90)
    out[n < 4] = np.nan
    return out


def slid(P, D):
    """How far the drawer is from where it was first seen, None if too little of it is in view."""
    d = edge(P, D["top"]) - D["lip"]
    d = d[np.isfinite(d)]
    if len(d) < 10:
        return None
    m = np.median(d)
    near = d[abs(d - m) < 0.004]
    return float(np.median(near)) if len(near) >= 10 else None


def glance(rgb, depth, D=None):
    """Only the loose things and the drawer, for following them while the arms move (30 Hz and more)."""
    P, items = vision.observe(rgb, depth)
    return fit(rgb, items), None if D is None else slid(P, D)


class World:
    def __init__(self, rgb, depth, q, held=()):
        self.rgb = rgb
        self.P, items = vision.observe(rgb, depth)
        P = self.P
        ok = np.isfinite(P).all(2)
        near = ok & (P[:, :, 2] > 0.004) & (P[:, :, 2] < 0.6)
        R = np.concatenate(
            [BODY[i].place(q[i][None], np.full((1, 6), np.nan))[0][0, : len(BODY[i].P)] for i in (0, 1)]
        )
        X = torch.as_tensor(P[near], device="cuda", dtype=torch.float32)
        R = torch.as_tensor(R, device="cuda", dtype=torch.float32)
        d = torch.cat([torch.cdist(x, R).amin(1) for x in X.split(40000)]).cpu().numpy()
        self.robot = np.zeros(ok.shape, bool)
        self.robot[near] = d < R_BODY + 0.03
        loose = np.zeros(ok.shape, bool)
        for o in items:
            loose |= o["mask"]
        self.items = fit(rgb, items)
        self.loose = cv2.dilate(loose.astype("uint8"), np.ones((9, 9))) > 0
        P = P.copy()
        P[self.robot] = np.nan
        self.S = P
        ok &= ~self.robot
        self.rim = vision.rim(P)
        own = np.zeros(ok.shape, bool)  # the shaded sides of a thing belong to it, not to the scene
        for o in self.items:
            c, s = np.cos(o["yaw"]), np.sin(o["yaw"])
            u, v = P[:, :, 0] - o["xy"][0], P[:, :, 1] - o["xy"][1]
            own |= (
                (abs(c * u + s * v) < o["w"] / 2 + 0.012)
                & (abs(-s * u + c * v) < o["d"] / 2 + 0.012)
                & (P[:, :, 2] < o["top"] + 0.01)
            )
        self.solid = behind(
            P[ok & ~own & ~self.loose & ~self.robot & (P[:, :, 2] > 0.012) & (P[:, :, 2] < 0.5)]
        )
        self.cloud = P[ok & ~self.robot & (P[:, :, 2] > -0.006) & (P[:, :, 2] < 0.31)]

    def drawer(self):
        """Inner space of the drawer: front and rear edge, side walls, floor, rim height."""
        if self.rim is None:
            return None
        P, (front, top) = self.S, self.rim
        z = P[:, :, 2]
        e = (P[:, :, 0] > front + 0.04) & (z > 0.19) & (z < 0.21) & (abs(P[:, :, 1]) < 0.24)
        lip = (P[:, :, 0] > front - 0.002) & (P[:, :, 0] < front + 0.022) & (abs(z - top) < 0.004)
        if e.sum() < 20 or lip.sum() < 20:
            return None
        rear = float(np.percentile(P[:, :, 0][e], 1))
        y0, y1 = np.percentile(P[:, :, 1][lip], [1, 99])
        f = (
            (P[:, :, 0] > front + 0.03)
            & (P[:, :, 0] < rear - 0.03)
            & (P[:, :, 1] > y0 + 0.03)
            & (P[:, :, 1] < y1 - 0.03)
            & ~self.loose
            & (z < top - 0.03)
        )
        return dict(
            lip=edge(P, top),
            front=float(front),
            top=float(top),
            rear=rear,
            y0=float(y0),
            y1=float(y1),
            floor=float(np.median(z[f])) if f.sum() > 200 else float(top - 0.09),
        )

    def inside(self, it, D):
        return (
            D["front"] + 0.01 < it["xy"][0] < D["rear"]
            and D["y0"] < it["xy"][1] < D["y1"]
            and it["top"] > D["floor"] + 0.02
        )
