"""TaskGeo fingertip mode (push / press) for gripper_cheap, with the unified Platform 1 checkpoint.

platform1.pt is one unified model (grasp + fingertip pairs, gripper_cheap). Grasp candidates go through
FastRGIPlanner (grounding.TaskGeoGrasp); this module is the fingertip side:

  tool       closed jaw (5 mm), both finger front faces lead; TaskGeo's own PGI/gripper_cheap design meshes
             (train_pipeline generation.pgi_geometry with platform1/gripper.json), query12 mode 2
  poses      TaskGeo push/press contracts: push = tool z along the horizontal push direction, pad width vertical
             (roll 0); press = fingertips down, yaw 0 / 90 deg
  sites      visible part points whose normal opposes the direction inside the mu = 0.4 cone (TaskGeo nomination)
  stop       sweep of the tool boxes along the direction from 50 mm back: first front-face contact (s_tool) vs
             first palm or table contact (s_other); clearance = s_other - s_tool - 1 mm (TaskGeo raw stop)
  scoring    rich network on the local window (TaskGeo inference.batch.dispatch, mode 2), then TaskGeo's
             contact_patch + decision (local physics + collision + learned margins), global terms not used
  ranking    push: lowest contact first, then score (TaskGeo push solver); press: score

Only the sweep is re-implemented here (TaskGeo's version is bound to the Panda contract); every network, patch and
ranking function is TaskGeo's own code, imported read-only.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
TG = ROOT / "third_party" / "taskgeo"
MERGED = TG / "train_pipeline" / "source" / "merged_pgi14080_20261018"
TASK = TG / "train_pipeline" / "source" / "taskgeo_push_press_physics_20261008_01a101bd"
PUSH_PRESS = TG / "simulation" / "push_press"
VENDOR = ROOT / "outputs" / "taskgeo_vendor"
CKPT = ROOT / "third_party" / "taskgeo_hf" / "platform1" / "platform1.pt"
GRIPPER_JSON = ROOT / "third_party" / "taskgeo_hf" / "platform1" / "gripper.json"
UP = np.array([0.0, 0.0, 1.0])
MU = 0.4
APPROACH_M = 0.05
MAX_CANDIDATES = 48


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def push_rotation(d):
    """TaskGeo push pose, roll 0: x closing = UP x d, y pad width = UP, z approach = d (horizontal)."""
    d = _unit([d[0], d[1], 0.0])
    return np.column_stack((np.cross(UP, d), UP, d))


def press_rotation(yaw_deg):
    """TaskGeo press_down pose: fingertips point down, yaw about the vertical."""
    a = np.radians(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    return np.column_stack((np.array([c, s, 0.0]), np.array([s, -c, 0.0]), -UP))


class TaskGeoTip:
    def __init__(self, device="cuda"):
        os.environ.setdefault("TASKGEO_FROZEN_ROOT", str(VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1"))
        os.environ.setdefault("TASKGEO_SNAPSHOT", str(TASK / "multitask_fullscale_20261011_v1" / "snapshot"))
        for p in (VENDOR / "taskgeo_backend_pkg", PUSH_PRESS, MERGED, TASK / "contract_v2_20261012"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))                 # MERGED before PUSH_PRESS: its `generation` is gripper_cheap's
        from taskgeo_backend._frozen import setup
        from taskgeo_backend.backend import _load_rich_model
        setup()
        import rich_inference
        import taskgeo
        import contract_v2.tools as tools
        from generation.geometry import TipGeometry
        from generation.pgi_geometry import build_tool, load_config
        from inference.batch import dispatch
        from parsers.contact_patch import contact_patch
        from parsers.ranking import decision
        self.model, self.cfg, kind, ident = _load_rich_model(CKPT, device)
        if kind != "unified":
            raise RuntimeError(f"platform1 checkpoint is {kind}, expected the unified grasp+fingertip model")
        cfg = load_config(GRIPPER_JSON)
        self.geo = TipGeometry(build_tool(tools, cfg), tools.load_collision_source())
        self.q12 = self.geo.query12(config=cfg)
        self.api = dict(rich_inference=rich_inference, taskgeo=taskgeo)
        self.dispatch, self.contact_patch, self.decision = dispatch, contact_patch, decision
        self.device = device
        self.bounds = np.asarray(self.geo.window_bounds(), float)
        m = self.geo.tool.meshes
        self.front_z = float(np.max(np.concatenate([m["left_finger"][0], m["right_finger"][0]])[:, 2]))
        self.fingers = [(m[n][0].min(0), m[n][0].max(0)) for n in ("left_finger", "right_finger")]
        self.palm = [(np.asarray(lo), np.asarray(hi)) for lo, hi in cfg["body_boxes_m"]]
        self.tool_vertices = np.concatenate([m[n][0] for n in m])
        self.local_physics = dict(margins={}, known=True, note="framework_local_only_global_is_diagnostic",
                                  hard_margin_names=[], is_estimate=False)

    # ---------------- sweep (re-implemented for the gripper_cheap boxes) ----------------
    def _stop(self, R, tcp_start, d, P, table_z):
        """Tool moving along d from tcp_start: (s_tool, s_other, other) in metres of travel."""
        L = (P - tcp_start) @ R                             # start-pose tool frame, motion along +z
        s_tool = np.inf
        for lo, hi in self.fingers:
            m = (L[:, 0] >= lo[0]) & (L[:, 0] <= hi[0]) & (L[:, 1] >= lo[1]) & (L[:, 1] <= hi[1]) & (L[:, 2] >= hi[2] - 0.002)
            if m.any():
                s_tool = min(s_tool, float((L[m, 2] - hi[2]).min()))
        s_other, other = np.inf, None
        for lo, hi in self.palm:
            m = (L[:, 0] >= lo[0]) & (L[:, 0] <= hi[0]) & (L[:, 1] >= lo[1]) & (L[:, 1] <= hi[1]) & (L[:, 2] >= hi[2] - 0.002)
            if m.any() and float((L[m, 2] - hi[2]).min()) < s_other:
                s_other, other = float((L[m, 2] - hi[2]).min()), "palm"
        V = self.tool_vertices @ R.T + tcp_start            # tool vertices in the world at the start pose
        dz = d[2]
        if dz < -1e-6:                                      # moving down: the table stops the lowest vertex
            s_table = float((V[:, 2].min() - table_z) / -dz)
            if s_table < s_other:
                s_other, other = s_table, "table"
        elif V[:, 2].min() < table_z + 0.001:
            s_other, other = 0.0, "table"
        return s_tool, s_other, other

    # ---------------- candidates ----------------
    def plan(self, task, direction, part_pts, part_normals, scene_pts, view_dir_world, table_z=0.0):
        """Ranked fingertip candidates [dict(T, approach, contact_world, score, ...)] and info."""
        d = _unit(direction)
        if task == "push":
            d = _unit([d[0], d[1], 0.0])
            poses = [(0.0, push_rotation(d))]
        elif task == "press":
            d = -UP
            poses = [(0.0, press_rotation(0.0)), (90.0, press_rotation(90.0))]
        else:
            raise ValueError(task)
        n = np.asarray(part_normals, float)
        good = np.flatnonzero(-(n @ d) >= 1.0 / np.sqrt(1.0 + MU ** 2) - 0.17)   # cone + ~10 deg normal error
        info = dict(task=task, direction=np.round(d, 3).tolist(), n_part=len(part_pts), n_sites=int(len(good)))
        if not len(good):
            return [], dict(info, reason="no part surface faces the direction")
        sites = part_pts[good]
        if len(sites) > MAX_CANDIDATES:                      # spread: farthest-point subsample
            idx = [0]
            dist = np.linalg.norm(sites - sites[0], axis=1)
            for _ in range(MAX_CANDIDATES - 1):
                idx.append(int(dist.argmax()))
                dist = np.minimum(dist, np.linalg.norm(sites - sites[idx[-1]], axis=1))
            sites = sites[idx]
        P = np.asarray(scene_pts, float)
        c0 = part_pts.mean(0)
        P = P[np.linalg.norm(P - c0, axis=1) < 0.35]
        _, keep = np.unique(np.floor(P / 0.0025).astype(np.int64), axis=0, return_index=True)
        P = P[keep]                                          # 2.5 mm voxels around the target
        tree = cKDTree(P)
        normals_scene = _normals(P, view_dir_world)
        face_c = np.asarray(self.geo.tool.face.center, float).copy()
        face_c[2] = self.front_z
        rows, items = [], []
        for site in sites:
            for variant, R in poses:
                tcp_nom = site - R @ face_c
                tcp_start = tcp_nom - APPROACH_M * d
                near = tree.query_ball_point(tcp_nom, 0.25)
                Pn = P[near]
                s_tool, s_other, other = self._stop(R, tcp_start, d, Pn, table_z)
                if not np.isfinite(s_tool):
                    continue
                stop = dict(s_tool=s_tool, s_other=None if not np.isfinite(s_other) else s_other, other=other,
                            m_access=None if not np.isfinite(s_other) else s_other - s_tool - 0.001,
                            status="tool_first" if s_tool < s_other else "nontool_first")
                tcp = tcp_start + s_tool * d
                L = (Pn - tcp) @ R
                inside = np.all((L >= self.bounds[0]) & (L <= self.bounds[1]), axis=1)
                if inside.sum() < 8:
                    continue
                local, nloc = L[inside], normals_scene[np.asarray(near)[inside]] @ R
                rows.append(dict(variant=variant, R=R, tcp=tcp, stop=stop, local=local, normals=nloc, site=site))
                items.append(dict(points_grasp=local, query12=self.q12.copy(), view_dir_grasp=np.asarray(view_dir_world) @ R))
        info["n_queries"] = len(rows)
        if not rows:
            return [], dict(info, reason="no observed front-face contact along the direction")
        preds = self.dispatch(self.model, self.cfg, items, self.device, self.api)
        out, why = [], {}
        for row, pred in zip(rows, preds):
            local = self.contact_patch(row["local"], self.geo, pred, row["normals"])
            dec = self.decision(local, self.local_physics, row["stop"], pred)
            if not dec["rankable"]:
                for k in dec["negative_computed"] or ["no tool contact"]:
                    k = f"{k} ({row['stop']['other']} first)" if k == "collision" else k
                    why[k] = why.get(k, 0) + 1
                continue
            c = local["contact_local"]
            cw = None if c is None else np.asarray(c) @ row["R"].T + row["tcp"]
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = row["R"], row["tcp"]
            out.append(dict(T=T, approach=row["R"][:, 2].copy(), contact_world=cw, score=float(dec["score"]),
                            variant=row["variant"], clearance_m=row["stop"]["m_access"], other=row["stop"]["other"],
                            area_mm2=1e6 * float(local["area_m2"]), quality=float(local["geometric_quality"])))
        info["n_rankable"], info["rejections"] = len(out), why
        if task == "push":                                  # TaskGeo push solver: lowest contact first, then score
            out.sort(key=lambda c: (round(float(c["contact_world"][2]) if c["contact_world"] is not None else 9.0, 3),
                                    -c["score"]))
        else:
            out.sort(key=lambda c: -c["score"])
        return out, info


def _normals(P, view_dir_world, k=16):
    """PCA normals oriented towards the camera (TaskGeo convention: view = object -> camera), batched."""
    idx = cKDTree(P).query(P, k=min(k, len(P)))[1]
    Q = P[idx] - P[idx].mean(1, keepdims=True)
    N = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]
    N[(N @ view_dir_world) < 0] *= -1
    return N
