"""General, task-agnostic geometric pose extensions for SemCon v3:

1. Tilted-down fingertip push pitch fan (0, 25, 45, 65 deg):
   Low vertical surfaces (e.g., bottom drawers, tabletop blocks) collide link5/link6 with the
   table under TaskGeoTip's strictly level (0 deg) push pose. Tilting the wrist downward by
   25-65 deg around the lateral axis lifts link5/6 clear of the table while keeping closed
   fingertips pressing along the requested horizontal direction.

2. Side / entry-aligned grasp candidates for horizontal cavity entries (abs(enter.z) < 0.75):
   Top-down grasps make (object + gripper + link7) ~28 cm tall, colliding with low ceilings
   (microwaves, shelves). Allowing top_down=False AND proposing entry-aligned side/tilted
   antipodal grasps from the object point cloud lets the gripper stay behind the object.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial import cKDTree

UP = np.array([0.0, 0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-9)


def tilted_push_rotation(d, pitch_deg: float) -> np.ndarray:
    """Push pose tilted downward by pitch_deg around lateral axis x = UP x d.
    At pitch=0: z = d (level), y = UP.
    At pitch>0: z points along d AND downward (-UP), lifting wrist links UP clear of table.
    """
    d = _unit([d[0], d[1], 0.0])
    x = _unit(np.cross(UP, d))
    p = math.radians(pitch_deg)
    z = math.cos(p) * d - math.sin(p) * UP
    y = math.sin(p) * d + math.cos(p) * UP
    return np.column_stack((x, y, z))


def plan_tilted_tip_push(tip, d, region, normals, scene, view_dir, limits, pitches=(0.0, 25.0, 45.0, 65.0)):
    """Run TaskGeoTip push across a pitch fan, plus geometric fallback sites if TaskGeo's
    horizontal-only sweep rejects tilted poses."""
    from conspace.sim.contact_geometry import surface_normals
    from conspace.sim.taskgeo_tip import APPROACH_M, MAX_CANDIDATES, MU

    d = _unit([d[0], d[1], 0.0])
    # First get TaskGeoTip's native 0-deg candidates
    native_c, info = tip.plan("push", d, region, normals, scene, view_dir)
    out = []
    for x in native_c:
        z = float(x["contact_world"][2]) if x["contact_world"] is not None else 9.0
        if limits(x["T"], 0.0)[0]:
            out.append(dict(
                T=np.asarray(x["T"], float),
                width=0.0,
                src="tip_push_0",
                key=(0, round(z, 3), -float(x["score"])),
            ))

    # Now generate tilted-down push poses (25, 45, 65 deg) on surface sites facing -d
    n = np.asarray(normals, float)
    good = np.flatnonzero(-(n @ d) >= 1.0 / math.sqrt(1.0 + MU ** 2) - 0.22)
    if not len(good):
        # Fallback: take frontmost points along -d (most exposed face facing the push)
        proj = region @ d
        thr = np.percentile(proj, 25)
        good = np.flatnonzero(proj <= thr)
    if len(good):
        # Sample up to 12 spread contact sites across the facing surface
        pts_g = region[good]
        idx = np.linspace(0, len(pts_g) - 1, min(len(pts_g), 12), dtype=int)
        sites = pts_g[idx]
        # Prefer higher z sites slightly less prone to table hit, and moderate tilts first
        for pitch in pitches:
            if pitch <= 1e-3:
                continue
            R = tilted_push_rotation(d, pitch)
            z_ax = R[:, 2]
            for s_idx, site in enumerate(sites):
                T = np.eye(4)
                T[:3, :3] = R
                # TCP at contact site (closed fingertips touch site)
                T[:3, 3] = site - 0.004 * z_ax
                if limits(T, 0.0)[0]:
                    # Rank tilted poses right after native (or higher if native fails IK)
                    out.append(dict(
                        T=T,
                        width=0.0,
                        src=f"tip_push_p{int(pitch)}",
                        key=(1, abs(pitch - 40.0) / 100.0, -float(site[2])),
                    ))
    out.sort(key=lambda x: x["key"])
    return out[:MAX_CANDIDATES * 2], info


def generate_entry_aligned_side_grasps(region: np.ndarray, enter: np.ndarray, limits) -> list[dict]:
    """Generate clean side / shallow-tilted grasps aligned with a horizontal entry vector `enter`
    so the gripper sits BEHIND the object instead of above it (critical for low-ceiling cavities)."""
    if len(region) < 10:
        return []
    eh = _unit([float(enter[0]), float(enter[1]), 0.0])
    if np.linalg.norm(eh) < 1e-3:
        eh = np.array([0.0, 1.0, 0.0])

    # Object bounding box / centroid in table frame
    lo = np.percentile(region, 5, axis=0)
    hi = np.percentile(region, 95, axis=0)
    mid = 0.5 * (lo + hi)
    z_levels = [float(mid[2]), float(lo[2] + 0.65 * (hi[2] - lo[2])), float(lo[2] + 0.35 * (hi[2] - lo[2]))]

    out = []
    # Try approach directions around `enter` (0, +-25, +-50 deg yaw) and shallow downward tilts (0, 15, 30 deg)
    for yaw_deg in (0.0, -25.0, 25.0, -50.0, 50.0):
        ya = math.radians(yaw_deg)
        cy, sy = math.cos(ya), math.sin(ya)
        d = _unit(np.array([cy * eh[0] - sy * eh[1], sy * eh[0] + cy * eh[1], 0.0]))
        x_lat = _unit(np.cross(UP, d))  # finger closing direction (left-right across object)
        # Estimate object width along finger closing axis x_lat
        proj_x = (region - mid) @ x_lat
        obj_w = float(np.percentile(proj_x, 95) - np.percentile(proj_x, 5))
        if obj_w > 0.086 or obj_w < 0.010:
            continue
        open_w = min(0.088, obj_w + 0.018)
        for pitch_deg in (0.0, 15.0, 30.0):
            R = tilted_push_rotation(d, pitch_deg)
            for zc in z_levels:
                if zc < 0.025:
                    continue
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = np.array([mid[0], mid[1], zc])
                if limits(T, open_w)[0]:
                    # Score higher for alignment with enter and small pitch (lowest vertical clearance!)
                    score = 3.2 - 0.005 * abs(yaw_deg) - 0.01 * pitch_deg - 2.0 * abs(zc - mid[2])
                    out.append(dict(
                        T=T,
                        width=open_w,
                        src=f"side_y{int(yaw_deg)}_p{int(pitch_deg)}",
                        key=(-score,),
                    ))
    out.sort(key=lambda x: x["key"])
    return out[:36]
