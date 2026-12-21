"""From the first look of a beat to a running follower: what is the thing, what is around it, how can it be held."""
from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree

from ..arm import ArmKinematicsAdapter
from ..collision import Scene
from ..state import Frame, inverse
from .follower import FollowConfig, OnlineFollower
from .grasp_bank import GraspBank
from .registration import thin
from .tracker import RigidTracker

HALF_TURN = np.diag([-1.0, -1.0, 1.0, 1.0])                        # two equal fingers: the hand turned by 180 degrees holds the same


def points(f: Frame):
    """(H, W, 3) in frame_id, and which pixels were measured and are not the robot."""
    v, u = np.indices(f.depth.shape)
    z = np.nan_to_num(f.depth)
    P = np.stack([(u - f.K[0, 2]) / f.K[0, 0] * z, (v - f.K[1, 2]) / f.K[1, 1] * z, z], -1)
    return P @ f.T_base_cam[:3, :3].T + f.T_base_cam[:3, 3], (z > 0) & (f.robot is None or ~f.robot)


def begin(robot: ArmKinematicsAdapter, taskgeo, masks, f: Frame, mask, plane_z, *, region=None, allowed=None, grasps=None,
          config=FollowConfig(), tracker_config=None, margins=None, reach=1.0, edge=0.008):
    """mask: pixels of the thing. region: points the fingers must be on (default: the whole thing). allowed: (T, width) -> (ok,
    why), the limits of the beat (stay_off), asked inside TaskGeo. grasps: rows {"T", "width"} instead of TaskGeo's.
    plane_z: height of the support in frame_id. edge: seen points closer than this to the thing are its own rim.
    Returns the follower and the times (ms)."""
    ms, t = {}, time.perf_counter()

    def lap(k):
        nonlocal t
        ms[k], t = 1e3 * (time.perf_counter() - t), time.perf_counter()
    P, ok = points(f)
    mask = np.asarray(mask, bool)
    thing = P[mask & ok]
    thing = thing[thin(thing, 0.002)]
    rest = P[ok & ~mask]
    foot = robot.T_fb[:3, 3]
    rest = rest[np.linalg.norm(rest - foot, axis=1) < reach]
    ring = rest[thin(rest, 0.004)]
    tree = cKDTree(thing)
    ring = ring[tree.query(ring, distance_upper_bound=edge)[0] > edge]
    lap("points")
    tracker = RigidTracker(masks, config=tracker_config) if tracker_config is not None else RigidTracker(masks)
    tracker.start(f, mask)
    lap("tracker")
    if grasps is None:                                           # TaskGeo counts heights from the support
        down = np.array([0, 0, plane_z])
        C = f.T_base_cam.copy()
        C[:3, 3] -= down
        limit = None if allowed is None else lambda T, w: allowed(np.block([[T[:3, :3], (T[:3, 3] + down)[:, None]], [np.zeros((1, 3)), 1]]), w)
        rows, info = taskgeo.plan(P[ok] - down, C, (thing if region is None else np.asarray(region)) - down, top_down=True, extra=limit)
        for r in rows:
            r["T"][:3, 3] += down
        ms["reason"] = info.get("reason")
    else:
        rows = grasps
    lap("taskgeo")
    rows = [dict(r, T=r["T"] @ H) for r in rows for H in (np.eye(4), HALF_TURN)]
    bank = GraspBank(robot.arm, tracker.sight.T, rows, thing) if rows else None
    B = inverse(robot.T_fb)
    scene = Scene.of(ring @ B[:3, :3].T + B[:3, 3], plane_z + B[2, 3])
    fol = OnlineFollower(robot, tracker, bank, scene, config=config, margins=margins) if rows and len(bank) else None
    lap("bank")
    ms["proposed"], ms["kept"] = len(rows) // 2, 0 if bank is None else len(bank)
    return fol, ms
