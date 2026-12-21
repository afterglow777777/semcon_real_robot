"""The set of grasps found once on the first look, kept in the frame of the thing. When the thing moves the set moves with it.

rho of a grasp is how far the thing may be from where it is believed and the two pads still close on it:
    across the pads    half of what the open jaw has to spare over the width of the thing
    along the pads     from the middle of the pad to the end of what was seen of the thing between the pads
The smaller one counts, in every direction. It is read from the points of the first look, no box is fitted."""
from __future__ import annotations

import numpy as np

from ..arm import SerialArm
from ..state import inverse, rigid


class GraspBank:
    def __init__(self, arm: SerialArm, T_obj0, rows, cloud, *, spare=0.020, touch=0.001):
        """rows: [{"T": 4x4 tool pose, "width": m, ...}] best first, as TaskGeo returns them (x closes, z approaches).
        cloud: points of the thing in the first look. Both in the frame of T_obj0."""
        g = arm.grip
        T0 = rigid(T_obj0)
        T = rigid(np.array([np.vstack([np.asarray(r["T"], float)[:3], [0, 0, 0, 1]]) for r in rows]))
        width = np.array([float(r["width"]) for r in rows])
        jaw = np.minimum(g["open_max"], width + spare)
        P = np.asarray(cloud, float)
        hand = [(h, inverse(arm.end)) for h in arm.hulls if h.joints == arm.n and h.name.startswith("hand")]
        keep, rho = [], []
        for i, X in enumerate(T):
            L = (P - X[:3, 3]) @ X[:3, :3]
            y, z = np.abs(L[:, 1]) <= g["pad_half_y"], (L[:, 2] >= -g["finger_back"]) & (L[:, 2] <= g["pad_half_z"])
            x = np.abs(L[:, 0]) - jaw[i] / 2
            in_finger = y & z & (x > touch) & (x < g["finger_t"])
            in_hand = np.zeros(len(P), bool)
            for h, E in hand:                                      # hulls are given in the last joint's frame
                M = L @ arm.end[:3, :3].T + arm.end[:3, 3]
                in_hand |= (M @ h.A.T + h.b).max(1) < 0
            held = (np.abs(L[:, 0]) <= width[i] / 2 + 0.003) & (np.abs(L[:, 2]) <= g["pad_half_z"])
            if in_finger.sum() > 2 or in_hand.sum() > 2 or held.sum() < 8:
                continue
            lo, hi = np.percentile(L[held, 1], [2, 98])
            r = min((jaw[i] - width[i]) / 2, max(0.0, min(hi, -lo)))
            keep.append(i)
            rho.append(r)
        self.source = np.array(keep, int)                          # row of the caller's list
        self.rel = inverse(T0) @ T[self.source] if keep else np.empty((0, 4, 4))
        self.width, self.jaw, self.rho = width[self.source], jaw[self.source], np.array(rho)
        self.cloud = (P - T0[:3, 3]) @ T0[:3, :3]

    def __len__(self):
        return len(self.rel)

    def transport(self, T_obj):
        """All grasps at the present pose of the thing."""
        return T_obj @ self.rel

    def order(self, current, eps):
        """Grasps to try: the one in use first, then by rank. One whose rho does not even cover the error of a look is left out."""
        ok = [k for k in range(len(self)) if self.rho[k] > eps]
        return ([current] if current in ok else []) + [k for k in ok if k != current]
