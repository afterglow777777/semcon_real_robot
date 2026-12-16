"""Hard filters that turn the brain's qualitative constraints into accept/reject decisions on TaskGeo candidates.

No soft fallback: a candidate that violates a constraint is never executed (v6 executed the least-violating
rejected candidate when none were admissible). Pure numpy; frames are the table frame of perception.py.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

UP = np.array([0.0, 0.0, 1.0])
APPROACH_TOL_DEG = 35.0
KEEP_CLEAR_MARGIN_M = 0.012

# GripperCheap geometry, G frame (x closing, y pad width, z approach, origin pad centre); see gripper_cheap_mj.py
_FINGER_Z = (-0.045, 0.0, 0.015)
_BODY_HALF_X, _RAIL_HALF_Y, _MOTOR_HALF_Y = 0.085, 0.022, 0.030


def gripper_points(T: np.ndarray, width: float) -> np.ndarray:
    """Points covering the fingers, rail seat and motor box of a grasp pose (world/table frame)."""
    hw = max(0.0025, 0.5 * float(width))
    pts = [[sx * (hw + 0.0075), sy, z] for sx in (-1, 1) for z in _FINGER_Z for sy in (-0.01, 0.01)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            pts.append([sx * _BODY_HALF_X, sy * _RAIL_HALF_Y, -0.060])
            pts.append([sx * 0.040, sy * _MOTOR_HALF_Y, -0.130])
    P = np.asarray(pts, float)
    return P @ T[:3, :3].T + T[:3, 3]


def approach_ok(T: np.ndarray, approach: str, dirs: dict, tol_deg: float = APPROACH_TOL_DEG) -> tuple[bool, str]:
    """approach axis z of the gripper (palm -> object) against the beat's approach word."""
    z = np.asarray(T, float)[:3, 2]
    c, s = math.cos(math.radians(tol_deg)), math.sin(math.radians(tol_deg))
    if approach in (None, "any"):
        return True, ""
    if approach == "from_above":
        return (bool(z @ -UP >= c), "approach is not from above")
    if approach == "from_side":
        return (bool(abs(z[2]) <= s), "approach is not horizontal")
    return False, f"unknown approach '{approach}'"


class KeepClear:
    def __init__(self, regions: list[tuple[str, np.ndarray]], margin: float = KEEP_CLEAR_MARGIN_M):
        self.items = [(name, cKDTree(np.asarray(p, float))) for name, p in regions if p is not None and len(p) >= 5]
        self.margin = margin

    def __call__(self, T: np.ndarray, width: float) -> tuple[bool, str]:
        if not self.items:
            return True, ""
        G = gripper_points(np.asarray(T, float), width)
        for name, tree in self.items:
            if float(tree.query(G)[0].min()) < self.margin:
                return False, f"gripper too close to keep-clear region '{name}'"
        return True, ""


class HardFilter:
    """Callable for TaskGeo's feasible hook: (T_table_frame, width) -> (ok, reason). Counts rejections."""

    def __init__(self, approach: str | None, dirs: dict, keep_clear: KeepClear | None = None, enabled: bool = True):
        self.approach, self.dirs, self.keep_clear, self.enabled = approach, dirs, keep_clear, enabled
        self.rejected: Counter = Counter()
        self.accepted = 0

    def __call__(self, T, width):
        if not self.enabled:
            self.accepted += 1
            return True, None
        ok, why = approach_ok(T, self.approach, self.dirs)
        if ok and self.keep_clear is not None:
            ok, why = self.keep_clear(T, width)
        if not ok:
            self.rejected[why] += 1
            return False, why
        self.accepted += 1
        return True, None

    def summary(self) -> dict:
        return dict(accepted=self.accepted, rejected=dict(self.rejected))


def filter_candidates(cands: list[dict], filt: HardFilter) -> list[dict]:
    """Apply the same filter to candidates produced outside TaskGeo's hook (fingertip candidates)."""
    return [c for c in cands if filt(c["T"], c.get("width", 0.0))[0]]


def rank_by_com(cands: list[dict], cluster: np.ndarray, bucket_m: float = 0.015) -> list[dict]:
    """offset_com: stable re-rank so contacts closer (horizontally) to the cloud centroid come first; TaskGeo's own
    order is kept inside each distance bucket."""
    c = np.asarray(cluster, float).mean(0)
    def key(item):
        i, cand = item
        d = float(np.linalg.norm(np.asarray(cand["T"])[:2, 3] - c[:2]))
        return (int(d / bucket_m), i)
    return [cand for _, cand in sorted(enumerate(cands), key=key)]


def forward_tip_candidates(part_pts: np.ndarray, d_push, k: int = 10, standoff_m: float = 0.008) -> list[dict]:
    """Fingertip contacts with the tool pointing along a horizontal push direction: the closed fingertips press the
    face of the part that faces against the push, the hand stays behind that face. TaskGeo's fingertip contacts
    point the tool down, so on a tall face (a door, a cabinet side) the hand meets the top of the object first; the
    executor chooses among both orientations (design doc: the executor optimizes within the constraints)."""
    P = np.asarray(part_pts, float)
    d = np.asarray(d_push, float).copy()
    d[2] = 0.0
    if len(P) < 10 or float(np.linalg.norm(d)) < 0.5:
        return []
    d /= np.linalg.norm(d)
    proj = P @ d
    face = P[proj < float(proj.min()) + 0.012]
    if len(face) < 3:
        return []
    zlo, zhi = np.percentile(face[:, 2], [15, 85])
    face = face[(face[:, 2] >= zlo) & (face[:, 2] <= zhi)] if (face[:, 2] >= zlo).sum() >= 3 else face
    picks = [face[np.argmax(face[:, 2])]]                     # spread over the face, starting high
    while len(picks) < min(k, len(face)):
        dist = np.min(np.linalg.norm(face[:, None, :] - np.asarray(picks)[None], axis=2), axis=1)
        if float(dist.max()) < 0.01:
            break
        picks.append(face[int(np.argmax(dist))])
    up = np.array([0.0, 0.0, 1.0])
    out = []
    for p in picks:
        for x in (up, np.cross(up, d)):
            R = np.stack([x, np.cross(d, x), d], 1)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, p - d * standoff_m
            out.append(dict(T=T.tolist(), symmetric=True, width=0.0, source="forward_tip"))
    return out
