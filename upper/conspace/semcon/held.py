"""Held-object model: the grasped object's shape in the gripper (TCP) frame.

Invariant: the object points and the TCP pose must describe the same instant, before the object moves with the
gripper. The points come from the photo taken before the grasp, so the matching pose is the TCP at contact (the
fingers close without moving the TCP). Pairing them with a pose read after lifting shifts the whole shape down by
the lift height (100-180 mm at transit height), which corrupts every later place plan and collision check.

Grasp-time lookahead (sim_worker.select_grasp_strict) and the actual place (executor -> place_strict) both build
the held shape with this one function, so the lookahead verdict and the executed place use the same model.

Known limit: the shape is rigid from contact on. Fingers centring the object while closing, or a slip that the
monitor tolerates, change the true pose and are not tracked here.
"""
from __future__ import annotations

import numpy as np

N_HELD_POINTS = 24


def fps_points(pts, k: int = N_HELD_POINTS) -> np.ndarray:
    """Deterministic furthest-point subsampling."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) <= k:
        return pts.copy()
    idx = [0]
    d2 = np.sum((pts - pts[0]) ** 2, axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(d2))
        idx.append(nxt)
        d2 = np.minimum(d2, np.sum((pts - pts[nxt]) ** 2, axis=1))
    return pts[idx].copy()


def held_geometry(obj_pts_w, T_contact) -> dict:
    """Shape of the object in the TCP frame, from world points and the TCP pose at the same instant (contact)."""
    T = np.asarray(T_contact, float)
    R, p = T[:3, :3], T[:3, 3]
    P = np.asarray(obj_pts_w, float)
    pts_tcp = (P - p) @ R
    c = P - P.mean(0)
    w, V = np.linalg.eigh(c.T @ c / max(len(P) - 1, 1))
    ax = V[:, 2] if w[2] > 1.5 * w[1] else np.array([0.0, 0.0, 1.0])
    return dict(held_pts_tcp=fps_points(pts_tcp).tolist(),
                obj_offset_local=(R.T @ (P.mean(0) - p)).tolist(),
                obj_up_local=(R.T @ np.array([0.0, 0.0, 1.0])).tolist(),
                obj_axis_local=(R.T @ ax).tolist(),
                frame="tcp_at_contact")
