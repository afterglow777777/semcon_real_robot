"""Calibrated downward RGB-D camera. Color segmentation in this controlled scene."""

import cv2
import numpy as np
from conspace.sim.grounding import backproject

K = dict(cx=424, cy=240, fx=424 / np.tan(np.deg2rad(34.5)), fy=424 / np.tan(np.deg2rad(34.5)))
T = np.array([[0.0, -1.0, 0.0, 0.25], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.07], [0.0, 0.0, 0.0, 1.0]])


def observe(rgb, depth):
    P, ok = backproject(depth, K, T)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = (hsv[:, :, 1] > 126) & (hsv[:, :, 2] > 165) & ok & (P[:, :, 2] > 0.005) & (P[:, :, 2] < 0.19)
    n, L, stats, cent = cv2.connectedComponentsWithStats(sat.astype("uint8"), 8)
    items = []
    for i in range(1, n):
        if stats[i, 4] < 130:
            continue
        pts = P[L == i]
        h = np.percentile(pts[:, 2], 90)
        roof = pts[pts[:, 2] > h - 0.002]
        if len(roof) < 65:
            continue
        lo, hi = np.percentile(roof[:, :2], [1, 99], axis=0)
        x, y = (lo + hi) * 0.5
        if min(hi - lo) < 0.012 or max(hi - lo) > 0.105:
            continue
        items.append(
            dict(xyz=np.array([x, y, h]), size=hi - lo, uv=cent[i].astype(int), pts=pts, mask=L == i)
        )
    items.sort(key=lambda o: o["xyz"][1], reverse=True)
    for i, it in enumerate(items):
        it["id"] = i + 1
    return P, items


def rim(P):
    # Horizontal front lip, visible as a long thin raised surface. Start at the near table edge.
    mask = (P[:, :, 0] > 0.10) & (P[:, :, 2] > 0.135) & (P[:, :, 2] < 0.19) & (abs(P[:, :, 1]) < 0.43)
    rows = np.where(mask.sum(axis=1) > 210)[0]
    if not len(rows):
        return None
    sel = mask & (abs(np.arange(len(mask))[:, None] - (rows[-1] - 5)) <= 5)
    body = P[sel]
    return np.percentile(body[:, 0], 2), np.median(body[:, 2])
