"""Ground a Contact Beat track in the D435i frame: bbox_2d + aligned depth -> target-part points -> contact pose.

Opposing tracks: TaskGeo Platform-1 RGI planner (gripper_cheap checkpoint) on the scene cloud, restricted by its
`feasible` hook to grasps whose pad centre lies on the target part; candidates come back in network order.
Unilateral tracks: a contact point on the part surface facing the action (top centre for down/rotate).

Object pixels come from a SAM2.1 box-prompt mask (conspace/sim/sam_seg.py) when it is loaded, else from the box;
then: points that stand above the table, largest 3D cluster, then for rim/edge parts the top 15 mm, for cap/lid/top parts the top 25 mm of the cluster
and for body parts everything 30 mm or more below the cluster top. Recorded in every grounding result.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "outputs" / "taskgeo_vendor"
TOP_PARTS = ("cap", "lid", "top", "button", "knob")
RIM_PARTS = ("rim", "lip", "edge", "mouth", "opening", "brim")


def backproject(depth, K, T_w_cam):
    """World points (H, W, 3) and validity mask from depth (m, colour-aligned) and the ROS optical camera pose."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    P = np.stack([(u - K["cx"]) * depth / K["fx"], (v - K["cy"]) * depth / K["fy"], depth], -1)
    Pw = P @ T_w_cam[:3, :3].T + T_w_cam[:3, 3]
    return Pw, depth > 0.05


def box_px(bbox_norm, shape):
    H, W = shape
    x1, y1, x2, y2 = bbox_norm
    c0, c1 = int(np.clip(x1 * W / 1000, 0, W - 1)), int(np.clip(np.ceil(x2 * W / 1000), 1, W))
    r0, r1 = int(np.clip(y1 * H / 1000, 0, H - 1)), int(np.clip(np.ceil(y2 * H / 1000), 1, H))
    return c0, r0, c1, r1


def part_points(Pw, valid, bbox_norm, part, table_z=0.0, seg=None, rgb=None):
    """Target-part points (N, 3) in the world frame plus a description of how they were selected.

    seg (Sam2Box) + rgb: the SAM2 mask of the box selects the pixels; otherwise the depth heuristic (box pixels)."""
    c0, r0, c1, r1 = box_px(bbox_norm, valid.shape)
    if seg is not None and rgb is not None:
        m, iou = seg.mask(rgb, [c0, r0, c1, r1])
        box = Pw[m & valid]
        method = f"SAM2.1 box-prompt mask ({int(m.sum())} px, predicted IoU {iou:.2f})"
    else:
        box = Pw[r0:r1, c0:c1][valid[r0:r1, c0:c1]]
        method = "depth heuristic (no SAM)"
    box = box[box[:, 2] > table_z + 0.004]
    info = dict(box_px=[c0, r0, c1, r1], n_box_points=int(len(box)), method=method)
    if len(box) < 20:
        return None, dict(info, error="fewer than 20 above-table points in bbox_2d")
    tree = cKDTree(box)
    pairs = tree.query_pairs(0.006, output_type="ndarray")
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(box), len(box)))
    n, lab = connected_components(A, directed=False)
    big = np.bincount(lab).argmax()
    obj = box[lab == big]
    top = obj[:, 2].max()
    p = part.lower()
    if any(k in p for k in RIM_PARTS):
        sel, rule = obj[obj[:, 2] > top - 0.015], "top 15 mm of the cluster (rim / edge / opening)"
    elif any(k in p for k in TOP_PARTS):
        sel, rule = _top_segment(obj, top)
    elif any(k in p for k in ("end", "tail", "rear", "back", "tip")):
        c = obj - obj.mean(0)
        _, vecs = np.linalg.eigh(c.T @ c / max(len(obj) - 1, 1))
        ax = vecs[:, 2]
        proj = c @ ax
        span = float(proj.max() - proj.min())
        if span > 0.06:
            if ax[0] > 0:                                    # prefer end closer to robot (-x)
                ax, proj = -ax, -proj
            cut_len = min(0.038, 0.32 * span)
            sel = obj[proj >= proj.max() - cut_len]
            rule = f"outer {1000 * cut_len:.0f} mm end along principal axis (leaves opposite end clear for insertion)"
        else:
            sel, rule = obj, "whole cluster (short object)"
    elif any(k in p for k in ("body", "side", "base", "bottom")) and top > 0.13:
        _, cap_rule = _top_segment(obj, top)
        if "widens" in cap_rule:
            sel, rule = obj[obj[:, 2] < top - 0.025], "tall capped body minus 25 mm cap zone"
        else:
            sel, rule = obj[obj[:, 2] > table_z + 0.010], "full body above 10 mm table clearance"
    elif any(k in p for k in ("body", "side", "handle", "neck")) and top > 0.035:
        sel, rule = obj[obj[:, 2] > table_z + 0.008], "graspable wall/handle above 8 mm table clearance"
    else:
        sel, rule = obj, "whole cluster"
    if len(sel) < 12:
        sel, rule = obj, rule + " (too few points, fell back to whole cluster)"
    info["cluster"] = obj
    return sel, dict(info, n_cluster=int(len(obj)), n_part=int(len(sel)), rule=rule,
                     part_center=np.round(sel.mean(0), 4).tolist(), part_z=[round(float(sel[:, 2].min()), 4), round(top, 4)])


def _top_segment(obj, top, depth=0.025, slab=0.003, jump=1.3):
    """Cap/lid/knob: the top of the cluster down to where it suddenly widens (a cap sits on a wider shoulder)."""
    sel = obj[obj[:, 2] > top - depth]
    widths = []
    for z1 in np.arange(top, top - depth, -slab):
        s = sel[(sel[:, 2] <= z1) & (sel[:, 2] > z1 - slab)]
        if len(s) < 6:
            widths.append(None)
            continue
        q = s[:, :2] - s[:, :2].mean(0)
        widths.append(float(np.ptp(q @ np.linalg.eigh(q.T @ q)[1][:, -1])))   # extent along the slice's major axis
        ref = np.median([w for w in widths[:-1] if w is not None][:3]) if any(w is not None for w in widths[:-1]) else None
        if ref is not None and len(widths) >= 3 and widths[-1] > jump * ref:
            cut = z1
            return sel[sel[:, 2] > cut], f"top of the cluster down to {1000 * (top - cut):.0f} mm, where it widens " \
                                         f"{widths[-1] / ref:.1f}x (cap on a wider shoulder)"
    return sel, f"top {1000 * depth:.0f} mm of the cluster"


class TaskGeoGrasp:
    """In-process TaskGeo RGI planner (Platform 1, gripper_cheap), loaded once."""

    def __init__(self, device="cuda"):
        os.environ["TASKGEO_FROZEN_ROOT"] = str(VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1")
        os.environ["RGI14_GEOMETRY_CONFIG"] = str(VENDOR / "models" / "gripper_cheap" / "gripper.json")
        sys.path.insert(0, str(VENDOR / "taskgeo_backend_pkg"))
        from taskgeo_backend.rgi import FastRGIPlanner
        self.planner = FastRGIPlanner(str(VENDOR / "models" / "gripper_cheap" / "final.pt"), device=device,
                                      model_batch=16, sync_timers=True)

    def plan(self, scene_pts, T_w_cam, part_pts, *, top_down=False, window_half=0.105, pad=0.04, extra=None, return_atg=False):
        """Ranked grasps (world frame, G convention) whose pad centre lies on the target part.

        extra: optional (T_world_grasp, width) -> (ok, reason), applied inside TaskGeo's feasible hook in the world
        frame, so semantic constraints prune candidates before the network ranks them."""
        c = np.array([*part_pts[:, :2].mean(0), 0.0])
        P = scene_pts - c
        P = P[np.all(np.abs(P[:, :2]) <= window_half, axis=1) & (P[:, 2] > -0.02) & (P[:, 2] < 0.30)]
        T_wc = T_w_cam.copy()
        T_wc[:3, 3] -= c
        q = part_pts - c
        lo = np.maximum(q[:, :2].min(0) - pad, -window_half)
        hi = np.minimum(q[:, :2].max(0) + pad, window_half)
        roi = [[lo[0], lo[1], -0.02], [hi[0], hi[1], 0.30]]
        tree, zlo, zhi = cKDTree(q), q[:, 2].min() - 0.005, q[:, 2].max() + 0.005
        ang = np.radians(np.arange(0, 180, 15))
        max_span = float(np.ptp(q[:, :2] @ np.stack([np.cos(ang), np.sin(ang)]), axis=0).max())

        def feasible(Tf, width):
            p = np.asarray(Tf)[:3, 3]
            if not (zlo <= p[2] <= zhi):
                return False, "pad centre outside the part height"
            if tree.query(p)[0] > width / 2 + 0.012:
                return False, "pad centre off the target part"
            if width > max_span + 0.010:                      # visible part's largest horizontal extent
                return False, "closing width exceeds the part (fingers would close on something else)"
            if extra is not None:
                Tw = np.asarray(Tf, float).copy()
                Tw[:3, 3] += c
                return extra(Tw, width)
            return True, None

        kw = dict(feasible=feasible)
        if top_down:
            kw["top_down"] = dict(clearance_m=0.003)
        res = self.planner.plan(P, T_wc, table_z_m=0.0, roi=roi, return_candidates=True, return_atg=return_atg, **kw)
        out = []
        for r in res.get("ranked_candidates") or []:
            T = np.asarray(r["T_world_grasp"], float).copy()
            T[:3, 3] += c
            item = dict(rank=r["model_rank"], T=T, width=float(r["width_m"]), score=float(r["score"]),
                        source=r.get("proposal_source", "antipodal"))
            if "atg" in r:
                item["atg"] = r["atg"]
            out.append(item)
        return out, dict(reason=res.get("reason"), n_ranked=len(out), elapsed_s=round(float(res.get("elapsed_s", 0)), 2),
                         window_center=np.round(c, 4).tolist(), top_down=top_down)


def contact_point(part_pts, direction_w):
    """Unilateral contact: the part point furthest against the action direction (e.g. top centre for 'down')."""
    d = np.asarray(direction_w, float)
    d = d / (np.linalg.norm(d) + 1e-9)
    s = part_pts @ d
    face = part_pts[s < s.min() + 0.004]
    return face.mean(0)
