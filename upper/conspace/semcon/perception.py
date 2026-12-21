"""RGB-D observation, SAM 2 grounding of beat fields, and the cheap vision checks used at beat boundaries.

Frames: "table frame" = world with z shifted so the tabletop is z = 0 (what TaskGeo and the v6 grounding use);
"world" = simulator/robot world. Only the RGB-D image, camera intrinsics/extrinsics and the table height enter here.
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass

import numpy as np

from conspace.sim import grounding as GR
from conspace.sim.contact_geometry import view_dirs

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Obs:
    rgb: np.ndarray
    depth: np.ndarray
    K: dict
    T_t_cam: np.ndarray
    Pw: np.ndarray          # (H, W, 3) table frame
    valid: np.ndarray       # (H, W)
    scene_pts: np.ndarray   # (N, 3) table frame
    table_z: float
    tcp: np.ndarray         # 4x4 world
    tactile: dict
    self_mask: np.ndarray | None = None   # (H, W) pixels of the robot's own moving parts at capture (self-filtering)

    @property
    def dirs(self) -> dict:
        return view_dirs(self.T_t_cam)


def load_obs(cap: dict, table_z: float) -> Obs:
    d = np.load(cap["npz"])
    rgb, depth, Km, T_w_cam = d["rgb"], d["depth"], d["K"], d["T_w_cam"].copy()
    K = dict(fx=float(Km[0, 0]), fy=float(Km[1, 1]), cx=float(Km[0, 2]), cy=float(Km[1, 2]))
    T_t_cam = T_w_cam.copy()
    T_t_cam[2, 3] -= table_z
    Pw, valid = GR.backproject(depth, K, T_t_cam)
    valid = valid & (depth > 0.15) & (depth < 2.2)
    sm = None
    if "self_mask" in d:
        sm = np.asarray(d["self_mask"], dtype=bool)
        if sm.shape != depth.shape:
            raise ValueError("recorded self mask does not match the depth frame")
    d.close()
    if cap.get("self_mask_b64"):
        bits = np.unpackbits(np.frombuffer(base64.b64decode(cap["self_mask_b64"]), np.uint8))
        sm = bits[: depth.size].reshape(depth.shape).astype(bool)
    return Obs(rgb=rgb, depth=depth, K=K, T_t_cam=T_t_cam, Pw=Pw, valid=valid, scene_pts=Pw[valid].reshape(-1, 3),
               table_z=float(table_z), tcp=np.asarray(cap.get("tcp", np.eye(4)), float), tactile=cap.get("tactile") or {},
               self_mask=sm)


SELF_FILTER = os.environ.get("SEMCON_SELF_FILTER", "1") != "0"     # off only for the A/B diagnostic


def entry_vector(entry: str | None, dirs: dict) -> np.ndarray | None:
    """Beat entry word -> world unit vector of the motion INTO the target (None = planner default, from above)."""
    if entry in (None, "any"):
        return None
    if entry == "from_above":
        return -UP.copy()
    word = entry.replace("horizontal_", "")
    v = np.asarray(dirs[word], float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def to_world(pts_t: np.ndarray, table_z: float) -> np.ndarray:
    p = np.asarray(pts_t, float).copy()
    p[..., 2] += table_z
    return p


def env_points_w(obs: Obs, exclude_t: np.ndarray | None = None, max_pts: int = 6000, voxel_m: float = 0.01,
                 exclude_r_m: float = 0.02, focus_xy_t=None, focus_r_m: float = 0.15,
                 focus_voxel_m: float = 0.005) -> list:
    """Observed scene points (world) for the planner, without the target object's own points.

    Only points within exclude_r_m of the target's own points are dropped (its depth-edge fringe included), not
    everything inside its bounding box: a box around an open door or a long handle also swallows the fixture or
    the neighbours the arm must not hit. The rest is voxel-downsampled so surfaces stay dense enough for the arm's
    collision spheres (a fixed point budget over the whole image left gaps a link could pass through).
    The robot's own moving parts at capture (obs.self_mask) are not obstacles: where the arm was is free space once
    it moves, and a hand still holding an object would otherwise collide with its own image."""
    pts = obs.scene_pts if obs.self_mask is None or not SELF_FILTER else obs.Pw[obs.valid & ~obs.self_mask]
    pts = pts[pts[:, 2] >= 0.014]
    if exclude_t is not None and len(exclude_t) >= 5 and len(pts):
        from scipy.spatial import cKDTree
        lo, hi = exclude_t.min(0) - exclude_r_m, exclude_t.max(0) + exclude_r_m
        near = np.all((pts >= lo) & (pts <= hi), axis=1)
        if near.any():
            d, _ = cKDTree(np.asarray(exclude_t, float)).query(pts[near], workers=1)
            drop = np.zeros(len(pts), bool)
            drop[np.flatnonzero(near)[d < exclude_r_m]] = True
            pts = pts[~drop]
    near_f = None
    if focus_xy_t is not None and len(pts):            # where the object goes in: millimetre fits, a finer grid
        near_f = np.linalg.norm(pts[:, :2] - np.asarray(focus_xy_t, float)[:2], axis=1) < focus_r_m
        fine = pts[near_f]
        pts = pts[~near_f]
    if len(pts) and voxel_m > 0:
        _, keep = np.unique(np.floor(pts / voxel_m).astype(np.int64), axis=0, return_index=True)
        pts = pts[np.sort(keep)]
    if len(pts) > max_pts:
        pts = pts[np.linspace(0, len(pts) - 1, max_pts, dtype=int)]
    if near_f is not None and len(fine):
        _, keep = np.unique(np.floor(fine / focus_voxel_m).astype(np.int64), axis=0, return_index=True)
        pts = np.r_[pts, fine[np.sort(keep)]]
    return np.round(to_world(pts, obs.table_z), 4).tolist()


def target_points_w(obs: Obs, cluster_t: np.ndarray | None, max_pts: int = 800) -> list:
    """The target's own points (world): the fingers may touch them, the arm links may not."""
    if cluster_t is None or len(cluster_t) < 5:
        return []
    c = np.asarray(cluster_t, float)
    if len(c) > max_pts:
        c = c[np.linspace(0, len(c) - 1, max_pts, dtype=int)]
    return np.round(to_world(c, obs.table_z), 4).tolist()


class GroundingError(RuntimeError):
    pass


class _BoxCrop:
    """A box-prompt segmenter whose mask is cut to the prompt box."""

    def __init__(self, sam):
        self.sam = sam

    def mask(self, rgb, box_px, *a, **k):
        m, iou = self.sam.mask(rgb, box_px, *a, **k)
        c0, r0, c1, r1 = (int(v) for v in box_px)
        crop = np.zeros_like(m, dtype=bool)
        crop[max(0, r0):r1, max(0, c0):c1] = True
        return (m & crop if (m & crop).sum() >= 20 else m), iou


class Grounder:
    def __init__(self, sam=None):
        self.sam = sam

    @classmethod
    def load(cls, device: str = "cuda") -> "Grounder":
        from conspace.sim.sam_seg import Sam2Box
        return cls(Sam2Box(device=device))

    def object(self, obs: Obs, bbox: list[int], part: str):
        """(part points, object cluster, info) in the table frame."""
        pts, info = GR.part_points(obs.Pw, obs.valid, bbox, part, seg=self.sam, rgb=obs.rgb)
        if pts is None:
            raise GroundingError(info.get("error", "no points"))
        return pts, info["cluster"], {k: v for k, v in info.items() if k != "cluster"}

    def region(self, obs: Obs, bbox: list[int]) -> np.ndarray:
        """Points of a target region. The brain's box delimits the region (one compartment of a caddy, one drawer of
        a cabinet), so the segment is cut to the box: a box prompt on a compartment segments the whole caddy."""
        seg = _BoxCrop(self.sam) if self.sam is not None else None
        pts, info = GR.part_points(obs.Pw, obs.valid, bbox, "whole", seg=seg, rgb=obs.rgb)
        if pts is None:
            raise GroundingError(info.get("error", "no points"))
        return info.get("cluster", pts)

    def place_target(self, obs: Obs, bbox: list[int], relation: str, entry_vec: np.ndarray | None):
        """(xy, surface height above table, receptacle cloud | None, description), table frame."""
        H, W = obs.valid.shape
        c0, r0, c1, r1 = GR.box_px(bbox, (H, W))
        raw = obs.Pw[r0:r1, c0:c1][obs.valid[r0:r1, c0:c1]]
        if len(raw) == 0:
            raise GroundingError("no valid depth inside the target box")
        if relation == "beside":
            flat = raw[raw[:, 2] < 0.012]
            src = flat if len(flat) >= 20 else raw
            return np.median(src[:, :2], 0), 0.0, None, "free table region"
        try:
            rec = self.region(obs, bbox)
        except GroundingError:
            rec = None
        horiz = entry_vec is not None and abs(float(entry_vec[2])) < 0.5
        if relation == "in" and horiz:
            d_xy = np.array([entry_vec[0], entry_vec[1]], float)
            d_xy /= max(float(np.linalg.norm(d_xy)), 1e-9)
            src = rec if rec is not None and len(rec) >= 20 else raw
            z_max = float(np.percentile(src[:, 2], 95))
            band = src[(src[:, 2] > 0.008) & (src[:, 2] < max(0.06, 0.72 * z_max))]
            band = band if len(band) >= 10 else src
            xy = 0.5 * (np.percentile(band[:, :2], 20, axis=0) + np.percentile(band[:, :2], 80, axis=0))
            floor = float(np.clip(np.percentile(band[:, 2], 15), 0.0, 0.25))
            return xy + 0.025 * d_xy, floor, rec, "cavity interior (horizontal entry)"
        if rec is not None and len(rec) >= 20:
            xy = 0.5 * (np.percentile(rec[:, :2], 15, axis=0) + np.percentile(rec[:, :2], 85, axis=0))
            top = max(0.0, float(np.percentile(rec[:, 2], 88)))
            return xy, top, rec, ("receptacle opening" if relation == "in" else "support top surface")
        return np.median(raw[:, :2], 0), max(0.0, float(np.percentile(raw[:, 2], 65))), None, "surface in box"


def depth_change(depth_a: np.ndarray, depth_b: np.ndarray, bbox: list[int], thr_m: float = 0.008,
                 valid_range=(0.15, 2.2), exclude: list[list[int]] | None = None) -> dict:
    """Fraction of pixels in the box that came closer / went farther by more than thr between two captures
    taken from the same camera pose (the arm parked at the photo pose). Pixels inside any `exclude` box are
    ignored (regions an executed beat was expected to change)."""
    H, W = depth_a.shape
    c0, r0, c1, r1 = GR.box_px(bbox, (H, W))
    a, b = depth_a[r0:r1, c0:c1], depth_b[r0:r1, c0:c1]
    ok = (a > valid_range[0]) & (a < valid_range[1]) & (b > valid_range[0]) & (b < valid_range[1])
    for eb in exclude or []:
        e0, s0, e1, s1 = GR.box_px(eb, (H, W))
        ok[max(0, s0 - r0):max(0, s1 - r0), max(0, e0 - c0):max(0, e1 - c0)] = False
    n = int(ok.sum())
    if n == 0:
        return dict(n=0, closer=0.0, farther=0.0)
    diff = (b - a)[ok]
    return dict(n=n, closer=float(np.mean(diff < -thr_m)), farther=float(np.mean(diff > thr_m)))


def project_points(pts_t: np.ndarray, K: dict, T_t_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Table-frame points -> (pixel (u, v), camera depth); the inverse of GR.backproject."""
    P = (np.asarray(pts_t, float) - T_t_cam[:3, 3]) @ T_t_cam[:3, :3]
    z = P[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    uv = np.stack([K["fx"] * P[:, 0] / zs + K["cx"], K["fy"] * P[:, 1] / zs + K["cy"]], 1)
    return np.round(uv), z


def bbox_iou(a: list[int], b: list[int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def bbox_overlap_frac(a: list[int], b: list[int]) -> float:
    """Fraction of box a covered by box b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area
