"""The three numbers that decide whether an old look is still good: how old, how wrong it was, how fast the thing goes.

How far a thing has moved is measured on its surface: how far the points of one pose lie off the surface of the other. That is
what the fingers meet. A turn of a round thing about its own axis, which no camera can see, moves no surface and counts nothing;
the same turn of a box or a handle does."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..state import inverse


class Shape:
    """Points P and normals N of the thing in its own frame. spacing: distance between neighbouring points."""

    def __init__(self, P, N, spacing, n=250):
        self.P, self.N, self.spacing = np.asarray(P, float), np.asarray(N, float), float(spacing)
        self.tree = cKDTree(self.P)
        i = np.random.default_rng(0).permutation(len(self.P))[:n]
        far = [int(np.argmax(self.P @ u)) for u in np.vstack([np.eye(3), -np.eye(3)])]      # its ends always count
        self.probe = self.P[np.unique(np.r_[i, far])]

    def gap(self, T1, T2) -> float:
        """Greatest distance of the thing's points at T1 from its surface at T2 (m)."""
        D = inverse(np.asarray(T2, float)) @ T1
        X = self.probe @ D[:3, :3].T + D[:3, 3]
        i = self.tree.query(X)[1]
        d = X - self.P[i]
        off = np.einsum("ij,ij->i", d, self.N[i])
        along = np.maximum(0.0, np.linalg.norm(d - off[:, None] * self.N[i], axis=1) - self.spacing)      # past its edge
        return float(np.sqrt(off**2 + along**2).max())


class Sight:
    WINDOW = 0.35                    # s of whole looks from which the speed is read
    W0 = 0.003                       # m/s granted to a thing that seems to stand still

    def __init__(self, T, t, shape: Shape, *, eps0=0.003, dead=0.0015):
        """dead: what looks of a thing at rest differ by (m)."""
        self.shape, self.dead = shape, dead
        self.T, self.t, self.eps0 = np.asarray(T, float), float(t), float(eps0)
        self.h = [(self.t, self.T, 0.0)]                           # time, pose, speed since the look before
        self.w = self.W0

    def look(self, T, t, eps0) -> None:
        """Only a look that saw the thing whole may come here."""
        if t <= self.t:
            raise ValueError("looks must come in the order of time")
        T = np.asarray(T, float)
        v = max(0.0, self.shape.gap(self.T, T) - self.dead) / (t - self.t)
        self.T, self.t, self.eps0 = T, float(t), float(eps0)
        self.h = [x for x in self.h if x[0] > t - self.WINDOW] + [(self.t, T, v)]
        self.w = max(self.W0, *(x[2] for x in self.h[1:]), v)
        if len(self.h) > 2:                                      # slow motion hides in the dead band of single steps
            self.w = max(self.w, max(0.0, self.shape.gap(self.h[0][1], T) - self.dead) / (self.t - self.h[0][0]))

    def age(self, now) -> float:
        return max(0.0, now - self.t)

    def speed(self) -> float:
        """Greatest speed of its surface over the last looks."""
        return self.w

    def off(self, H) -> float:
        """How far the thing is from where a plan made for its pose H expects it."""
        if getattr(self, "_for", None) is None or self._for[0] is not self.T or self._for[1] is not H:
            self._for = (self.T, H, 0.0 if H is self.T else self.shape.gap(self.T, H))
        return self._for[2]
