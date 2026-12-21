#!/usr/bin/env python3
"""Run tasks on the real robot in a persistent resident session (models, cameras, Pinocchio & 500 Hz loop start ONCE).

    .\run_semcon.ps1 --tag t01                                             # boot once, enter interactive multi-task prompt
    .\run_semcon.ps1 --tag t01 --task "put the red cup on the plate"       # boot once, run first task, then stay open for more
    .\run_semcon.ps1 --tag t01 --task "put ..." --dry_run                  # shadow preview (no physical motion)
    .\run_semcon.ps1 --disable                                             # immediately disable all motors on both arms

Upper stack:
  --brain_model gemini-3.8-flash   single-stage Gemini planning (default, matching GitHub V3)
  --brain_model gemini-v22g   two-stage Gemini planning and RGB-D grounding (auto-used in dual-arm mode)
  --brain_model v22g   switchable Qwen LoRA on the server, real RGB-D grounding locally
  fast_v3_er2.py   FastEverything (SAM 2.1 segments), patch_fast_executor, run_lookahead_tactile_episode
  er2_client.py    ER2Client (brain and inspector: supports deepseek-flash & gemini-3.8-flash)
  semcon/v3        prompts, compile_beat, Scene, Executor;   semcon/stack.py  load_models (SAM 2.1, TaskGeo, TaskGeo tip)
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_config():
    import importlib.util
    import config as defaults
    path = os.environ.get("SEMCON_REAL_CONFIG")
    if not path:
        return defaults
    spec = importlib.util.spec_from_file_location("real_config", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # Existing cell files may predate split planning. Preserve explicit model choices and calibration.
    for name in (
        "BRAIN_MODEL", "INSPECTOR_MODEL", "VOICE_TRANSCRIBE_MODEL", "VOICE_GROUND_MODEL",
        "V22G_PROFILE", "V22G_HOST", "V22G_GPUS",
        "OPENAI_KEY_FILE", "OPENAI_BASE_URL", "DASHSCOPE_KEY_FILE", "DASHSCOPE_BASE_URL",
    ):
        if not hasattr(mod, name):
            setattr(mod, name, getattr(defaults, name))
    return mod


C = load_config()
for p in (str(Path(C.CONSPACE) / "scripts" / "semcon_v2"), C.CONSPACE, C.ER2_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)


def _mask_compactness(m: np.ndarray) -> float:
    ys, xs = np.nonzero(m)
    if len(xs) < 25:
        return 0.0
    pts = np.c_[xs.astype(np.float32), ys.astype(np.float32)]
    pts -= pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / max(1, len(pts))
    eig = np.linalg.eigvalsh(cov)
    if eig[1] <= 1e-6:
        return 0.0
    return float(np.sqrt(max(0.0, eig[0]) / eig[1]))


class WorkspaceFastEverything:
    """Accelerated SAM 2.1 tabletop segmenter:
      1. Crops D435i frame to workspace ROI (excluding parked robot arm & off-table wall) and embeds masks back into full 1280x720.
      2. Uses 3D plane-fitted tabletop height (>5.5 mm) + color/brightness safety net to skip empty optical-breadboard screw holes.
      3. Preserves nested & stacked same-color objects (e.g. white plug inside white-rimmed cup) via lv=0 sub-instance scoring + 3D height decoupling.
      4. Runs Hiera-Large encoder & mask decoder under bfloat16 Tensor Core autocast (~0.29s).
    """

    accepts_obs = True

    def __init__(self, sam_wrapper, *, roi=None, depth_guided: bool = True, use_bf16: bool = True,
                 nx: int = 42, ny: int = 28, batch_size: int = 32, max_segs: int = 30):
        self.proc = sam_wrapper.proc
        self.model = sam_wrapper.model
        self.dev = sam_wrapper.device
        self.roi = roi
        self.depth_guided = bool(depth_guided)
        self.use_bf16 = bool(use_bf16)
        self.nx = int(nx)
        self.ny = int(ny)
        self.batch_size = int(batch_size)
        self.max_segs = int(max_segs)

    def _crop_bounds(self, H: int, W: int) -> tuple[int, int, int, int]:
        if not self.roi:
            return 0, 0, W, H
        x0, y0, x1, y1 = (int(v) for v in self.roi)
        x0, y0 = max(0, min(W - 32, x0)), max(0, min(H - 32, y0))
        x1, y1 = max(x0 + 32, min(W, x1)), max(y0 + 32, min(H, y1))
        return x0, y0, x1, y1

    def _foreground_mask(self, rgb_c: np.ndarray, obs, x0: int, y0: int, x1: int, y1: int):
        if obs is None or not self.depth_guided:
            return None, None, None, None
        import cv2
        Pw_c = obs.Pw[y0:y1, x0:x1]
        val_c = obs.valid[y0:y1, x0:x1]
        sm_c = obs.self_mask[y0:y1, x0:x1] if getattr(obs, "self_mask", None) is not None else np.zeros(val_c.shape, dtype=bool)
        from upper.semcon_v22g.spatial import table_height
        dz = table_height(Pw_c, val_c & ~sm_c)
        r_xy = np.hypot(Pw_c[..., 0], Pw_c[..., 1])
        in_reach = (~sm_c) & ((~val_c) | (r_xy < 0.68))
        fg_3d = val_c & in_reach & (dz > 0.0055) & (dz < 0.38)
        rmax = rgb_c.max(axis=-1).astype(np.int16)
        rmin = rgb_c.min(axis=-1).astype(np.int16)
        fg_col = in_reach & ((rmax > 155) | ((rmax - rmin) > 35))
        fg = cv2.dilate((fg_3d | fg_col).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (~sm_c)
        return fg, dz, val_c, sm_c

    def __call__(self, rgb: np.ndarray, obs=None) -> list[np.ndarray]:
        import contextlib
        import cv2
        import torch
        import torch.nn.functional as TF
        from PIL import Image

        H, W = rgb.shape[:2]
        x0, y0, x1, y1 = self._crop_bounds(H, W)
        rgb_c = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        Hc, Wc = rgb_c.shape[:2]

        fg, dz, val_c, sm_c = self._foreground_mask(rgb_c, obs, x0, y0, x1, y1)
        xs = (np.arange(self.nx) + 0.5) * Wc / self.nx
        ys = (np.arange(self.ny) + 0.5) * Hc / self.ny
        gx, gy = np.meshgrid(xs, ys)
        pts = np.c_[gx.ravel(), gy.ravel()].astype(np.float32)

        if fg is not None:
            ix = np.clip(pts[:, 0].astype(int), 0, Wc - 1)
            iy = np.clip(pts[:, 1].astype(int), 0, Hc - 1)
            keep_p = fg[iy, ix]
            if int(keep_p.sum()) >= 6:
                pts = pts[keep_p]
            else:
                # Fallback sparse grid if table only has a dark <5mm flat item
                xs_f = (np.arange(18) + 0.5) * Wc / 18
                ys_f = (np.arange(12) + 0.5) * Hc / 12
                gxf, gyf = np.meshgrid(xs_f, ys_f)
                pts = np.c_[gxf.ravel(), gyf.ravel()].astype(np.float32)

        use_amp = self.use_bf16 and getattr(self.dev, "type", str(self.dev)).startswith("cuda")
        amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
        masks_list, scores_list = [], []

        with torch.inference_mode(), amp_ctx:
            first = self.proc(images=Image.fromarray(rgb_c), return_tensors="pt").to(self.dev)
            px = first["pixel_values"]
            _, _, ph, pw = px.shape
            sx, sy = float(pw) / float(Wc), float(ph) / float(Hc)
            emb = self.model.get_image_embeddings(px)
            pts_scaled = pts.copy()
            pts_scaled[:, 0] *= sx
            pts_scaled[:, 1] *= sy
            pts_t = torch.from_numpy(pts_scaled).to(self.dev)
            for i in range(0, len(pts_t), self.batch_size):
                chunk = pts_t[i : i + self.batch_size]
                n_c = len(chunk)
                ip = chunk.view(1, n_c, 1, 2)
                il = torch.ones((1, n_c, 1), dtype=torch.long, device=self.dev)
                o = self.model(image_embeddings=emb, input_points=ip, input_labels=il, multimask_output=True)
                pm = o.pred_masks[0].float()
                ps = o.iou_scores[0].float()
                lv_idx = torch.arange(3, device=self.dev).view(1, 3).expand(n_c, 3).reshape(-1)
                m = pm.flatten(0, 1)
                s = ps.flatten()
                stab = (m > 1).flatten(1).sum(1) / (m > -1).flatten(1).sum(1).clamp(min=1)
                area = (m > 0).flatten(1).float().mean(1)
                # Keep fine sub-instance masks (lv=0, e.g. white object inside white container rim where s ~ 0.71)
                s_min = torch.where(lv_idx == 0, torch.full_like(s, 0.70), torch.full_like(s, 0.76))
                stab_min = torch.where(lv_idx == 0, torch.full_like(stab, 0.82), torch.full_like(stab, 0.86))
                ok = (s > s_min) & (stab > stab_min) & (area > 0.00085) & (area < 0.35)
                if ok.any():
                    masks_list.append(m[ok])
                    scores_list.append((s * stab)[ok])
            if not masks_list:
                return []
            m = torch.cat(masks_list)
            s = torch.cat(scores_list)
            order = s.argsort(descending=True)
            b = (m[order] > 0).flatten(1).float()
            inter = b @ b.T
            ar = b.sum(1)
            kept: list[int] = []
            for k in range(len(b)):
                if all(inter[k, j] / (ar[k] + ar[j] - inter[k, j]) < 0.72 for j in kept):
                    kept.append(k)
            crop_all = (TF.interpolate(m[order][kept][:, None], size=(Hc, Wc), mode="bilinear", align_corners=False)[:, 0] > 0).cpu().numpy()

            # 3D-depth box + rim-negative split when overexposure fuses a protruding object with a same-color container rim
            extra_crops: list[np.ndarray] = []
            if dz is not None and val_c is not None:
                prompt_pts = []
                prompt_boxes = []
                meta_batches = []
                for cm in crop_all:
                    c_area = int(cm.sum())
                    if c_area < 4500:
                        continue
                    cm_v = cm & val_c & (dz > 0.008)
                    if int(cm_v.sum()) < 2000:
                        continue
                    zs = dz[cm_v]
                    z_p30 = float(np.percentile(zs, 30))
                    z_p92 = float(np.percentile(zs, 92))
                    if z_p92 - z_p30 < 0.022:
                        continue
                    z_cut = max(z_p92 - 0.028, 0.42 * z_p92 + 0.58 * z_p30)
                    hi_raw = cm_v & (dz >= z_cut)
                    hi_open = cv2.morphologyEx(hi_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                    hi_open = cv2.morphologyEx(hi_open, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(hi_open, connectivity=8)
                    if num_lbl <= 1:
                        continue
                    best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                    hi_blob = lbl == best_l
                    hi_area = int(hi_blob.sum())
                    if not (1400 <= hi_area <= int(0.65 * c_area)) or _mask_compactness(hi_blob) < 0.32:
                        continue
                    if any(
                        int(ex.sum()) < int(0.62 * c_area)
                        and float(np.logical_and(ex, hi_blob).sum()) / max(1.0, float(hi_area)) > 0.60
                        for ex in crop_all
                    ):
                        continue
                    hi_dil = cv2.dilate(hi_blob.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                    rim_band = cm_v & (~hi_dil) & (dz >= z_cut - 0.025) & (dz <= z_cut - 0.003)
                    lo_body = cm_v & (~hi_dil) & (dz <= z_cut - 0.006)
                    if int(lo_body.sum()) < 700:
                        continue

                    dt_hi = cv2.distanceTransform(hi_blob.astype(np.uint8), cv2.DIST_L2, 5)
                    py1, px1 = np.unravel_index(int(dt_hi.argmax()), dt_hi.shape)
                    dt_hi2 = dt_hi.copy()
                    cv2.circle(dt_hi2, (int(px1), int(py1)), 16, 0.0, -1)
                    py2, px2 = np.unravel_index(int(dt_hi2.argmax()), dt_hi2.shape) if dt_hi2.max() > 3 else (py1, px1)

                    neg_src1 = rim_band if int(rim_band.sum()) >= 120 else lo_body
                    dt_n1 = cv2.distanceTransform(neg_src1.astype(np.uint8), cv2.DIST_L2, 5)
                    ny1, nx1 = np.unravel_index(int(dt_n1.argmax()), dt_n1.shape)
                    dt_n2 = cv2.distanceTransform(lo_body.astype(np.uint8), cv2.DIST_L2, 5)
                    cv2.circle(dt_n2, (int(nx1), int(ny1)), 22, 0.0, -1)
                    ny2, nx2 = np.unravel_index(int(dt_n2.argmax()), dt_n2.shape) if dt_n2.max() > 2 else (ny1, nx1)

                    ys_h, xs_h = np.nonzero(hi_blob)
                    pad = 8
                    prompt_boxes.append([
                        max(0, int(xs_h.min()) - pad) * sx,
                        max(0, int(ys_h.min()) - pad) * sy,
                        min(Wc - 1, int(xs_h.max()) + pad) * sx,
                        min(Hc - 1, int(ys_h.max()) + pad) * sy,
                    ])
                    prompt_pts.append(np.array([
                        [px1 * sx, py1 * sy],
                        [px2 * sx, py2 * sy],
                        [nx1 * sx, ny1 * sy],
                        [nx2 * sx, ny2 * sy],
                    ], dtype=np.float32))
                    meta_batches.append((cm, hi_blob, c_area))

                if prompt_pts:
                    ip_r = torch.from_numpy(np.stack(prompt_pts, axis=0)).to(self.dev).unsqueeze(0)
                    ib_r = torch.tensor(prompt_boxes, dtype=torch.float32, device=self.dev).unsqueeze(0)
                    il_r = torch.tensor([[1, 1, 0, 0]], dtype=torch.long, device=self.dev).expand(len(prompt_pts), 4).unsqueeze(0)
                    o_r = self.model(image_embeddings=emb, input_points=ip_r, input_labels=il_r, input_boxes=ib_r, multimask_output=True)
                    pm_r = o_r.pred_masks[0].float()
                    ps_r = o_r.iou_scores[0].float()
                    up_r = (TF.interpolate(pm_r.flatten(0, 1)[:, None], size=(Hc, Wc), mode="bilinear", align_corners=False)[:, 0] > 0).cpu().numpy().reshape(len(prompt_pts), 3, Hc, Wc)
                    ps_r_np = ps_r.cpu().numpy()
                    for bi, (cm_parent, hi_blob, c_area) in enumerate(meta_batches):
                        best_cand = None
                        best_val = -1.0
                        for lv in range(3):
                            cand = up_r[bi, lv]
                            ca = int(cand.sum())
                            if not (900 <= ca <= int(0.70 * c_area)):
                                continue
                            iou_hi = float(np.logical_and(cand, hi_blob).sum()) / max(1.0, float(np.logical_or(cand, hi_blob).sum()))
                            inside_parent = float(np.logical_and(cand, cm_parent).sum()) / max(1.0, float(ca))
                            sc = float(ps_r_np[bi, lv])
                            if sc > 0.60 and iou_hi > 0.42 and inside_parent > 0.78 and _mask_compactness(cand) > 0.30:
                                if sc * iou_hi > best_val:
                                    best_val = sc * iou_hi
                                    best_cand = cand
                        if best_cand is not None:
                            if int(best_cand.sum()) < int(0.68 * int(hi_blob.sum())):
                                best_cand = hi_blob
                            if all(float(np.logical_and(best_cand, ex).sum()) / max(1.0, float(np.logical_or(best_cand, ex).sum())) < 0.72 for ex in list(crop_all) + extra_crops):
                                extra_crops.append(best_cand)
                        elif int(hi_blob.sum()) >= 2200:
                            if all(float(np.logical_and(hi_blob, ex).sum()) / max(1.0, float(np.logical_or(hi_blob, ex).sum())) < 0.72 for ex in list(crop_all) + extra_crops):
                                extra_crops.append(hi_blob)

            if extra_crops:
                crop_all = np.concatenate([crop_all, np.stack(extra_crops, axis=0)], axis=0)

            rgb_f = rgb_c.astype(np.float32)
            areas = np.array([int(c.sum()) for c in crop_all], dtype=np.float32)
            parts: set[int] = set()
            for idx_k in range(len(crop_all)):
                ak = areas[idx_k]
                mk = crop_all[idx_k]
                for idx_j in range(len(crop_all)):
                    aj = areas[idx_j]
                    if idx_k == idx_j or aj <= ak or aj >= 45.0 * ak:
                        continue
                    mj = crop_all[idx_j]
                    if float(np.logical_and(mk, mj).sum()) <= 0.82 * ak:
                        continue
                    ring = mj & (~mk)
                    # Preserve interior sub-masks that are real objects inside/on a container (by color OR 3D height step)
                    if ak >= 950 and int(ring.sum()) >= 450 and _mask_compactness(mk) >= 0.25:
                        col_diff = float(np.linalg.norm(rgb_f[mk].mean(axis=0) - rgb_f[ring].mean(axis=0)))
                        if col_diff > 34.0:
                            continue
                        if dz is not None and val_c is not None:
                            zk = dz[mk & val_c]
                            zr = dz[ring & val_c]
                            if len(zk) >= 40 and len(zr) >= 40:
                                med_zk = float(np.median(zk))
                                med_zr = float(np.median(zr))
                                if med_zk > 0.010 and abs(med_zk - med_zr) > 0.009:
                                    continue
                    parts.add(idx_k)
                    break
            keep_idx = [idx_k for idx_k in range(len(crop_all)) if idx_k not in parts]
            keep_idx = sorted(keep_idx, key=lambda idx_k: -float(areas[idx_k]))[: self.max_segs]
            surv = [crop_all[idx_k].copy() for idx_k in keep_idx]

            # Hollow out parent container masks by subtracting preserved interior nested/stacked objects
            # so container masks (leave_behind / stay_off) never include the nested object's 3D points!
            raw_surv = [m.copy() for m in surv]
            raw_areas = [int(m.sum()) for m in raw_surv]
            k3 = np.ones((3, 3), np.uint8)
            for i_parent in range(len(surv)):
                ap = raw_areas[i_parent]
                mp_raw = raw_surv[i_parent]
                for i_child in range(len(surv)):
                    ac = raw_areas[i_child]
                    if i_parent == i_child or ap <= 1.28 * ac:
                        continue
                    mc_raw = raw_surv[i_child]
                    if float(np.logical_and(mc_raw, mp_raw).sum()) > 0.78 * ac:
                        mc_dil = cv2.dilate(mc_raw.astype(np.uint8), k3).astype(bool)
                        surv[i_parent] &= (~mc_dil)

            # Deduplicate container shells after hollowing (e.g. outer box vs inner cavity minus child)
            dedup_bool: list[np.ndarray] = []
            for cand_m in sorted(surv, key=lambda x: -int(x.sum())):
                ca = int(cand_m.sum())
                if ca < 480:
                    continue
                is_dup = False
                for ex_m in dedup_bool:
                    inter_c = float(np.logical_and(cand_m, ex_m).sum())
                    union_c = float(np.logical_or(cand_m, ex_m).sum())
                    if inter_c / max(1.0, union_c) > 0.58 or inter_c / max(1.0, float(ca)) > 0.78:
                        is_dup = True
                        break
                if not is_dup:
                    dedup_bool.append(cand_m)
            crop_bool = dedup_bool

        out_masks: list[np.ndarray] = []
        luma_c = rgb_c.mean(axis=-1)
        chroma_c = rgb_c.max(axis=-1).astype(np.float32) - rgb_c.min(axis=-1).astype(np.float32)
        for cm in crop_bool:
            if int(cm.sum()) < 480:
                continue
            if sm_c is not None and float(sm_c[cm].mean()) > 0.45:
                continue
            if dz is not None and val_c is not None:
                dz_m = dz[cm & val_c]
                if len(dz_m) > 10:
                    med_dz = float(np.median(dz_m))
                    mean_luma = float(luma_c[cm].mean())
                    mean_chr = float(chroma_c[cm].mean())
                    # Reject flat table patches AND dark achromatic cast shadows beside objects (<9mm stereo fringe, dark & gray)
                    if med_dz < 0.0045 and mean_luma < 90.0 and mean_chr < 28.0:
                        continue
                    if med_dz < 0.0095 and mean_luma < 68.0 and mean_chr < 22.0:
                        continue
            full_m = np.zeros((H, W), dtype=bool)
            full_m[y0:y1, x0:x1] = cm
            out_masks.append(full_m)
        return out_masks


def load_models_and_warmup() -> tuple[dict, object]:
    """Load SAM 2.1, TaskGeo, TaskGeoTip onto GPU ONCE and pre-compile SAM & TaskGeo CUDA kernels."""
    from conspace.sim import grounding as GR
    from semcon.stack import load_models as load

    if getattr(C, "TASKGEO_GPU", True):
        os.environ["TASKGEO_FROZEN_ROOT"] = str(GR.VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1")
        os.environ["RGI14_GEOMETRY_CONFIG"] = str(GR.VENDOR / "models" / "gripper_cheap" / "gripper.json")
        if str(GR.VENDOR / "taskgeo_backend_pkg") not in sys.path:
            sys.path.insert(0, str(GR.VENDOR / "taskgeo_backend_pkg"))
        import taskgeo_gpu
        taskgeo_gpu.install(
            getattr(C, "TASKGEO_VOXEL", None),
            completion=bool(getattr(C, "TASKGEO_COMPLETION", False)),
        )

    models = load()
    sam = models["grounder"].sam
    everything = WorkspaceFastEverything(
        sam,
        roi=getattr(C, "SAM_ROI", (0, 65, 925, 700)),
        depth_guided=bool(getattr(C, "SAM_DEPTH_GUIDED", True)),
        use_bf16=bool(getattr(C, "SAM_BFLOAT16", True)),
    )
    # Pre-warm PyTorch / cuDNN / cuSOLVER kernels once during boot so Task #1 SAM & TaskGeo do not pay JIT latency
    dummy = np.zeros((int(C.FRONT["H"]), int(C.FRONT["W"]), 3), dtype=np.uint8)
    try:
        everything(dummy)
    except Exception as exc:
        print(f"[预热] SAM 预热未完成，首次分割时重试 ({type(exc).__name__})", flush=True)
    try:
        rng_w = np.random.default_rng(0)
        obj_w = np.c_[rng_w.uniform(0.32, 0.37, 240), rng_w.uniform(-0.15, -0.10, 240), rng_w.uniform(0.005, 0.045, 240)]
        tab_w = np.c_[rng_w.uniform(0.25, 0.45, 400), rng_w.uniform(-0.22, -0.02, 400), rng_w.uniform(-0.002, 0.002, 400)]
        models["taskgeo"].plan(np.vstack([obj_w, tab_w]), np.asarray(C.T_BASE_FRONT, float), obj_w, top_down=True)
    except Exception as exc:
        print(f"[预热] TaskGeo 预热未完成，首次规划时重试 ({type(exc).__name__})", flush=True)
    return models, everything


def front_camera_key():
    serial = str(getattr(C, "FRONT_SERIAL", "default"))
    return hashlib.sha256(serial.encode()).hexdigest()[:16]


@contextmanager
def resident_lock():
    """Only one resident CLI/UI may own a cell's shared front camera. The OS unlocks on exit."""
    path = Path(tempfile.gettempdir()) / f"semcon-front-{front_camera_key()}.lock"
    with path.open("a+b") as lease:
        lease.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("无法独占当前工作站。请使用已经运行的常驻终端或控制台。") from exc
        yield


def boot_resident(*, boot_dry_run: bool, online_follow: bool | None = None):
    """Warm models and open the worker once in parallel. Clean up a worker if its peer fails."""
    w_kw = dict(boot_dry_run=boot_dry_run)
    if online_follow is not None:
        w_kw["online_follow"] = online_follow
    with ThreadPoolExecutor(max_workers=2) as pool:
        models = pool.submit(load_models_and_warmup)
        worker = pool.submit(PersistentRealSimClient, **w_kw)
        try:
            loaded, everything = models.result()
            return loaded, everything, worker.result()
        except BaseException:
            if not worker.cancel() and worker.exception() is None:
                worker.result().return_origin_and_close()
            raise


class PersistentRealSimClient:
    """Persistent JSON-RPC client to real_worker.py across unlimited tasks without closing cameras or the 500 Hz loop."""

    def __init__(
        self,
        *,
        boot_dry_run: bool = False,
        arm_side: str | None = None,
        skip_front_cam: bool = False,
        stream_port: int | None = None,
        online_follow: bool | None = None,
    ):
        from semcon.simclient import SimClient, egl_env

        class _Inner(SimClient):
            def __init__(inner_self):
                inner_self.mode = "deploy"
                inner_self.arm_side = (arm_side or getattr(C, "ARM_SIDE", "left")).strip().lower()
                inner_self.stream_port = int(stream_port) if stream_port is not None else int(os.environ.get("SEMCON_STREAM_PORT", "0") or "0")
                inner_self.finalized = False
                inner_self.calls = Counter()
                inner_self.priv_log = []
                inner_self.interrupt_file: Path | None = None
                inner_self.interrupted = False
                inner_self.preview_mode = bool(boot_dry_run)
                inner_self.live_pending = False
                inner_self.review_required = False
                inner_self._in_call = False
                inner_self._closing = False
                inner_self._rpc_lock = threading.Lock()
                env = egl_env()
                if arm_side is not None:
                    env["SEMCON_ARM_SIDE"] = inner_self.arm_side
                if skip_front_cam:
                    env["SEMCON_SKIP_FRONT_CAM"] = "1"
                if stream_port is not None:
                    env["SEMCON_STREAM_PORT"] = str(int(stream_port))
                flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) if os.name == "nt" else 0
                inner_self.proc = subprocess.Popen(
                    [str(sys.executable), str(HERE / "real_worker.py")],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=env,
                    creationflags=flags,
                )

            def trigger_interrupt(inner_self) -> None:
                inner_self.interrupted = True
                if inner_self.interrupt_file is not None:
                    try:
                        inner_self.interrupt_file.write_text("1", encoding="utf-8")
                    except OSError as exc:
                        print(f"[停止] 无法写入中断文件，无法确认运动已停止，请检查硬件！{exc}", flush=True)

            def prepare_task(inner_self) -> None:
                """Only an explicit new request may retire a previous, completed task's stop."""
                if inner_self.review_required or inner_self.live_pending:
                    raise RuntimeError("上次实机任务未验收，请先确认夹爪为空。")
                inner_self._reset_stop()

            def _reset_stop(inner_self) -> None:
                if inner_self.interrupt_file is not None:
                    inner_self.interrupt_file.unlink(missing_ok=True)
                inner_self.interrupted = False

            def prepare_manual_open(inner_self) -> None:
                if inner_self.live_pending or inner_self.preview_mode:
                    raise RuntimeError("执行中或预演模式下无法手动张爪。")
                inner_self._reset_stop()

            def manual_open(inner_self, width_m: float) -> None:
                try:
                    r = inner_self.call(dict(cmd="open_gripper", width_m=width_m, seconds=0.5))
                    if not r.get("ok"):
                        raise RuntimeError(r.get("error") or "张爪未完成")
                finally:
                    if inner_self.review_required:
                        inner_self.trigger_interrupt()

            def confirm_empty(inner_self) -> None:
                if not inner_self.review_required or inner_self.live_pending:
                    raise RuntimeError("当前没有待确认的空爪状态。")
                inner_self._reset_stop()
                inner_self.review_required = False

            def recover_to_zero(inner_self) -> dict:
                """Unconditionally lift clear and return the arm to folded zero Q_PHOTO after any error, failure, or stop."""
                if inner_self.preview_mode:
                    inner_self.live_pending = False
                    inner_self.review_required = False
                    return dict(ok=True, ready=True, preview=True)
                inner_self._reset_stop()
                try:
                    with inner_self._rpc_lock:
                        ret = super().call(dict(cmd="retract_ready", open_hand=False, force=True), check=False)
                except Exception as exc:  # noqa: BLE001
                    ret = dict(ok=False, error=str(exc))
                if ret.get("ok") and ret.get("ready"):
                    inner_self.review_required = False
                    inner_self.live_pending = False
                    inner_self.interrupted = False
                else:
                    inner_self.review_required = True
                    inner_self.live_pending = False
                return ret

            def abort_episode(inner_self) -> None:
                auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
                if auto_zero and not inner_self.preview_mode and not inner_self._closing:
                    inner_self.recover_to_zero()
                    return
                if inner_self.live_pending:
                    inner_self.review_required = True
                    inner_self.live_pending = False
                inner_self.trigger_interrupt()

            def finish_episode(inner_self, *, accepted: bool, retract: bool = True) -> None:
                auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
                if inner_self.interrupted:
                    if auto_zero and not inner_self.preview_mode:
                        inner_self.recover_to_zero()
                        return
                    raise KeyboardInterrupt("Ctrl+C")
                if not inner_self.preview_mode:
                    if not accepted:
                        inner_self.abort_episode()
                        return
                    tactile = inner_self.call(dict(cmd="state_public")).get("tactile") or {}
                    if tactile.get("contact_both") is not False or tactile.get("contact_any") is not False:
                        if auto_zero:
                            inner_self.recover_to_zero()
                            return
                        raise RuntimeError("无法确认夹爪已离开物体，已暂停自动回撤。")
                if retract:
                    inner_self.retract_ready(open_hand=False)
                inner_self.live_pending = False

            def call(inner_self, req: dict, *, check: bool = False) -> dict:
                if inner_self.interrupted or inner_self._closing:
                    raise KeyboardInterrupt("Ctrl+C")
                inner_self._in_call = True
                try:
                    with inner_self._rpc_lock:
                        resp = super().call(req, check=check)
                finally:
                    inner_self._in_call = False
                if inner_self.interrupted or resp.get("event") == "interrupted":
                    inner_self.trigger_interrupt()
                    raise KeyboardInterrupt("Ctrl+C")
                return resp

            def begin_episode(inner_self, task: str, out_dir: Path, *, dry_run: bool, record_video: bool) -> dict:
                if inner_self.interrupted:
                    raise KeyboardInterrupt("Ctrl+C")
                if inner_self.review_required or inner_self.live_pending:
                    raise RuntimeError("夹爪状态待确认，禁止自动初始化。")
                inner_self.calls.clear()
                inner_self.priv_log.clear()
                inner_self.finalized = False
                inner_self.interrupt_file = out_dir / ".ctrl_c_interrupt"
                if inner_self.interrupt_file.exists():
                    inner_self.trigger_interrupt()
                    raise KeyboardInterrupt("Ctrl+C")
                inner_self.preview_mode = bool(dry_run)
                inner_self.live_pending = not dry_run
                want_follow = bool(getattr(C, "ONLINE_FOLLOW", False)) if online_follow is None else bool(online_follow)
                r = inner_self.call(
                    dict(
                        cmd="init",
                        out_dir=str(out_dir),
                        language=task,
                        record_video=record_video,
                        dry_run=dry_run,
                        interrupt_file=str(inner_self.interrupt_file),
                        online_follow=bool(want_follow and not dry_run),
                    )
                )
                if not r.get("ok"):
                    raise RuntimeError(f"episode init failed: {r.get('error')}\n{r.get('trace', '')}")
                r["dry_run"] = bool(dry_run)
                return r

            def retract_ready(inner_self, *, open_hand: bool = False, force: bool = False) -> dict:
                if force:
                    return inner_self.recover_to_zero()
                ret = inner_self.call(dict(cmd="retract_ready", open_hand=bool(open_hand)))
                if not ret.get("ok") or not ret.get("ready"):
                    raise RuntimeError(ret.get("error") or "未能确认回到拍照位。")
                return ret

            def return_origin_and_close(inner_self) -> dict | None:
                inner_self._closing = True
                ret_resp = None
                auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
                do_return = (not inner_self.preview_mode) if auto_zero else not (
                    inner_self.interrupted or inner_self.review_required
                    or inner_self.live_pending or inner_self.preview_mode
                )
                if inner_self.proc.poll() is None:
                    if do_return:
                        try:
                            inner_self.proc.stdin.write(json.dumps(dict(cmd="return_origin")) + "\n")
                            inner_self.proc.stdin.flush()
                            line = inner_self.proc.stdout.readline()
                            if line:
                                ret_resp = json.loads(line)
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        # A failed or cancelled return must not be retried by close().
                        inner_self.proc.stdin.write(json.dumps(dict(cmd="close", return_to_origin=False)) + "\n")
                        inner_self.proc.stdin.flush()
                        inner_self.proc.stdout.readline()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        inner_self.proc.wait(timeout=60)
                    except Exception:  # noqa: BLE001
                        inner_self.proc.kill()
                return ret_resp

            def close(inner_self) -> None:
                inner_self.return_origin_and_close()

        self._client = _Inner()
        boot_suffix = f"_{arm_side}" if arm_side else ""
        boot_dir = Path(C.OUT_ROOT) / f"_resident_boot{boot_suffix}"
        boot_dir.mkdir(parents=True, exist_ok=True)
        want_follow = bool(getattr(C, "ONLINE_FOLLOW", False)) if online_follow is None else bool(online_follow)
        r = self._client.call(dict(
            cmd="boot",
            out_dir=str(boot_dir),
            dry_run=bool(boot_dry_run),
            online_follow=bool(want_follow and not boot_dry_run and not skip_front_cam),
        ))
        if not r.get("ok"):
            self._client.close()
            raise RuntimeError(f"hardware worker ({arm_side or C.ARM_SIDE}) boot failed: {r.get('error')}\n{r.get('trace', '')}")
        self.online_follow_ready = bool(r.get("online_follow", False))

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def _try_extract_deepseek_key_from_doc() -> str:
    """Check if user placed sk-... DeepSeek key into ../api.doc (same doc used earlier for Google key)."""
    doc_path = HERE.parent / "api.doc"
    if not doc_path.exists():
        return ""
    try:
        raw = doc_path.read_bytes()
        for enc in ("utf-16le", "latin1"):
            txt = raw.decode(enc, errors="ignore")
            m = re.search(r"\bsk-[A-Za-z0-9_-]{20,}\b", txt)
            if m:
                return m.group(0).strip()
    except Exception:  # noqa: BLE001
        pass
    return ""


def ensure_api_key_for_model(model: str) -> None:
    m_low = (model or "").lower().strip()
    if m_low.startswith(("openai:", "gpt-", "chatgpt-", "o1", "o3", "o4")):
        key_path = Path(getattr(C, "OPENAI_KEY_FILE", str(HERE / ".keys" / ".openai_api_key")))
        if key_path.exists() and key_path.read_text(encoding="utf-8", errors="ignore").strip():
            return
        candidate = (os.environ.get("OPENAI_API_KEY") or "").strip()
        if candidate:
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_text(candidate + "\n", encoding="utf-8")
            return
        raise SystemExit(f"缺少 {model} 所需的 OpenAI API Key 文件: {key_path}")
    if m_low.startswith(("dashscope:", "qwen4", "qwen3-vl-plus", "qwen3.8", "qwen3.5-omni", "glm-", "zhipu/", "kimi", "vanchin/")):
        key_path = Path(getattr(C, "DASHSCOPE_KEY_FILE", str(HERE / ".keys" / ".dashscope_api_key")))
        if key_path.exists() and key_path.read_text(encoding="utf-8", errors="ignore").strip():
            return
        candidate = (os.environ.get("DASHSCOPE_API_KEY") or "").strip()
        if candidate:
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_text(candidate + "\n", encoding="utf-8")
            return
        raise SystemExit(f"缺少 {model} 所需的 DashScope API Key 文件: {key_path}")
    if m_low.startswith("qwen") or m_low in ("local-brain", "local-inspector"):
        tok_path = Path(getattr(C, "REMOTE_VLM_TOKEN_FILE", str(HERE / ".keys" / ".qwen_vlm_token")))
        if not tok_path.exists() or not tok_path.read_text(encoding="utf-8", errors="ignore").strip():
            raise SystemExit(f"缺少远程 Qwen 服务认证 Token 文件: {tok_path}")
        url = getattr(C, "REMOTE_VLM_URL", "http://143.89.47.122:8788").rstrip("/")
        try:
            import requests
            r = requests.get(f"{url}/health", timeout=4.0)
            if r.status_code == 200:
                h = r.json()
                mb = ((h.get("models") or {}).get("brain") or {}).get("id", "qwen3-vl-30b")
                mi = ((h.get("models") or {}).get("inspector") or {}).get("id", "qwen3-vl-8b")
                print(f"[远程大脑已连通] {url} | Brain={mb} (GPU 2) | Inspector={mi} (GPU 1)", flush=True)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"无法连接远程 Qwen VLM 服务器 ({url}/health): {e}") from e
        return
    is_ds = m_low.startswith("deepseek")
    key_path = Path(C.DEEPSEEK_KEY_FILE if is_ds else C.GOOGLE_KEY_FILE)
    if key_path.exists() and key_path.read_text(encoding="utf-8", errors="ignore").strip():
        return
    if is_ds:
        candidate = os.environ.get("DEEPSEEK_API_KEY", "").strip() or _try_extract_deepseek_key_from_doc()
        if not candidate and sys.stdin.isatty():
            print(f"\n[密钥配置] 当前模型包含 {model}，但尚未配置 {key_path}。", flush=True)
            candidate = input("请直接粘贴 DeepSeek API Key (sk-...) 并回车（将自动保存，后续无需再输）: ").strip()
        if candidate:
            key_path.parent.mkdir(parents=True, exist_ok=True)
            key_path.write_text(candidate + "\n", encoding="utf-8")
            print(f"[密钥配置] DeepSeek API Key 已保存至 {key_path}", flush=True)
            return
    raise SystemExit(f"缺少 {model} 所需的 API Key 文件: {key_path}")


SPLIT_MODELS = ("gemini-v22g", "v22g")
BRAIN_HELP = ("gemini-v22g (two-stage Gemini), gemini-3.8-flash (single-stage), "
              "v22g (Qwen via SSH), or another ER2 model. Default: %(default)s")


def split_summary(trace: dict) -> str:
    """Use the same phase and candidate labels in the terminal and the console."""
    parts = [
        f"{label} {trace[key]:.2f}s"
        for key, label in (("semantic_s", "动作意图"), ("ground_s", "目标定位"))
        if isinstance(trace.get(key), (int, float))
    ]
    candidates = trace.get("candidates")
    if isinstance(candidates, (tuple, list)):
        candidates = len(candidates)
    if isinstance(candidates, int):
        parts.append(f"{candidates} 个候选")
    return "，".join(parts)


def api_call_record(kind: str, response: dict) -> dict:
    """Preserve provider metadata and convert split geometry to JSON-compatible values."""
    from semcon.v3.brain import plain
    return plain({k: v for k, v in response.items() if k != "text"}) | dict(kind=kind)


def make_client(brain: str, inspector: str, *, current=None):
    from er2_client import ER2Client
    if inspector in SPLIT_MODELS:
        raise SystemExit("v22g 仅用于 --brain_model，请另选 Inspector 模型")
    model = "gemini-3.8-flash" if brain == "gemini-v22g" else brain
    checked_qwen = False
    for m in {model, inspector}:
        if m == "v22g":
            continue
        if (m or "").lower().startswith("qwen"):
            if not checked_qwen:
                ensure_api_key_for_model(m)
                checked_qwen = True
        else:
            ensure_api_key_for_model(m)
    client = ER2Client(
        google_key_file=C.GOOGLE_KEY_FILE or "/nonexistent",
        deepseek_key_file=C.DEEPSEEK_KEY_FILE or "/nonexistent",
        openai_key_file=getattr(C, "OPENAI_KEY_FILE", str(HERE / ".keys" / ".openai_api_key")) or "/nonexistent",
        openai_base_url=getattr(C, "OPENAI_BASE_URL", "https://api.openai.com/v1"),
        dashscope_key_file=getattr(C, "DASHSCOPE_KEY_FILE", str(HERE / ".keys" / ".dashscope_api_key")) or "/nonexistent",
        dashscope_base_url=getattr(C, "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        remote_vlm_url=getattr(C, "REMOTE_VLM_URL", "http://143.89.47.122:8788"),
        remote_vlm_token_file=getattr(C, "REMOTE_VLM_TOKEN_FILE", str(HERE / ".keys" / ".qwen_vlm_token")),
        project=C.GOOGLE_PROJECT,
        brain_model=model,
        inspector_model=inspector,
        brain_thinking="LOW",
        inspector_effort="low",
        timeout_s=120.0,
    )
    if brain not in SPLIT_MODELS:
        return client
    from upper.semcon_v22g.planner import GeminiBrain, SplitClient
    if brain == "gemini-v22g":
        return SplitClient(GeminiBrain(client), client)
    from upper.semcon_v22g.remote import RemoteBrain
    if isinstance(current, SplitClient) and isinstance(current.remote, RemoteBrain):
        current.remote.start()
        current.inspector = client
        return current
    print(f"[v22g] 正在通过 SSH 加载 Qwen3-VL-30B 和 Brain LoRA，GPU {C.V22G_GPUS}...", flush=True)
    remote = RemoteBrain(C.V22G_HOST, C.V22G_GPUS).start()
    return SplitClient(remote, client)


def close_client(client):
    if hasattr(client, "close"):
        client.close()


def run_episode(sim, info: dict, models: dict, ask, out_dir: Path, *, max_beats: int = 8, max_brain_calls: int = 14,
                top_k_reach: int = 12, adaptive_wrist: bool = True, everything=None, split_brain=False,
                on_scene_precompute=None):
    """fast_v3_er2.main().one() without the simulator's score. ask(kind, system, text, images) -> dict with 'text'."""
    import fast_v3_er2 as F
    from semcon.v3.brain import Budget, check_prompts
    from semcon.v3.executor import Executor
    from which_one import draw
    assert not check_prompts(), f"task words in prompts: {check_prompts()}"
    sam = models["grounder"].sam
    everything = everything or F.FastEverything(sam, nx=32, ny=20)
    os.environ["SEMCON_WRIST_REGRASP_RETRIES"] = "0" if info.get("dry_run") else str(int(getattr(C, "WRIST_REGRASP_RETRIES", 2)))
    ex = Executor(sim, sam, models["taskgeo"], models["tip"], info["table_z"], out_dir)
    ex.preview = bool(info.get("dry_run"))
    ex.online_follow = bool(info.get("online_follow", False) and not info.get("dry_run", False))
    ex.dynamic_track_grasp = bool(getattr(C, "DYNAMIC_TRACK_GRASP", False) and not info.get("dry_run", False))
    ex.fast_clear_view = bool(info.get("fast_clear_view", False) and not info.get("dry_run", False))
    ex.sam_roi = getattr(C, "SAM_ROI", None)
    ex.use_object_cache = bool(getattr(C, "OBJECT_GRASP_CACHE", True))
    ex.scene_precompute = bool(getattr(C, "SCENE_PRECOMPUTE_GRASPS", True))
    ex.scene_precompute_max_objects = int(getattr(C, "SCENE_PRECOMPUTE_MAX_OBJECTS", 12))
    ex._taskgeo_model = models["taskgeo"]
    ex.on_scene_precompute = on_scene_precompute
    F.patch_fast_executor(ex, top_k_reach=top_k_reach, adaptive_wrist=adaptive_wrist)
    planner = None
    if split_brain:
        from upper.semcon_v22g.planner import SplitPlanner
        planner = SplitPlanner(info["language"], out_dir, C.V22G_PROFILE, roi=getattr(C, "SAM_ROI", (0, 65, 925, 700)),
                               preview=bool(info.get("dry_run")), arm=getattr(C, "ARM_SIDE", "left"))
    return F.run_lookahead_tactile_episode(
        sim, ex, sam, everything, draw, ask, info["language"], info["table_z"], out_dir,
        Budget(max_beats=max_beats, max_brain_calls=max_brain_calls), planner=planner,
        preview=bool(info.get("dry_run")),
    )


def disable_all_arms() -> None:
    from motorbridge import Controller
    side_by_ch = {v["can_channel"]: ("左臂" if k == "left" else "右臂") for k, v in C._CELL_PROFILES.items()}
    for ch in ("can0@1000000", "can1@1000000"):
        label = side_by_ch.get(ch, ch)
        ctrl = Controller(ch)
        ms = [ctrl.add_robstride_motor(i + 1, 253, m) for i, m in enumerate(["rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00", "rs-00"])]
        try:
            online = 0
            for m in ms:
                try:
                    m.disable()
                    time.sleep(0.01)
                except Exception:  # noqa: BLE001
                    pass
            for m in ms:
                try:
                    m.robstride_get_param_f32(0x7019, 120)
                    online += 1
                except Exception:  # noqa: BLE001
                    if online == 0:
                        break
            if online == 7:
                print(f"[失能完成] {label} ({ch}): 7/7 在线电机已全部失能。", flush=True)
            else:
                print(f"[提示] {label} ({ch}): 已发送失能帧，但当前总线上无电机回包 ({online}/7 在线，请检查该臂 24V 电源、急停或 CAN 接线)。", flush=True)
        finally:
            for m in ms:
                try:
                    m.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                ctrl.close_bus()
            except Exception:  # noqa: BLE001
                pass
            try:
                ctrl.close()
            except Exception:  # noqa: BLE001
                pass


def _alloc_run_dir(root: Path) -> Path:
    base = time.strftime("%m%d_%H%M%S")
    d = root / base
    idx = 2
    while d.exists():
        d = root / f"{base}_{idx}"
        idx += 1
    d.mkdir(parents=True, exist_ok=True)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disable", action="store_true", help="immediately disable all motors on both arms and exit")
    ap.add_argument("--dual", action="store_true", help="run synchronous dual-arm closed-loop manipulation (both left and right B601-RS arms)")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--task", default="", help="optional initial instruction; session stays open afterwards unless --once is passed")
    ap.add_argument("--once", action="store_true", help="run a single --task and exit (legacy one-shot mode)")
    ap.add_argument("--dry_run", action="store_true", help="shadow preview mode: real pictures, models and planning; no motion")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--brain_model", default=C.BRAIN_MODEL, help=BRAIN_HELP)
    ap.add_argument("--inspector_model", default=C.INSPECTOR_MODEL)
    ap.add_argument("--always_wrist", action="store_true")
    ap.add_argument("--top_k_reach", type=int, default=12)
    ap.add_argument("--max_beats", type=int, default=8)
    ap.add_argument("--max_brain_calls", type=int, default=14)
    ap.add_argument("--online_follow", action=argparse.BooleanOptionalAction,
                    default=bool(getattr(C, "ONLINE_FOLLOW", False)),
                    help="SAM 2.1 streaming video + 6-DOF closed-loop follow on two-finger grasps")
    a = ap.parse_args()

    if a.disable:
        disable_all_arms()
        return
    if a.once and not a.task.strip():
        ap.error("--once requires --task")

    with resident_lock():
        _run_resident(a)


def _run_resident(a):
    dual_mode = bool(getattr(a, "dual", False))
    brain_model = "gemini-v22g" if (dual_mode and a.brain_model not in SPLIT_MODELS) else a.brain_model
    inspector_model = a.inspector_model
    client = make_client(brain_model, inspector_model)
    root = Path(C.OUT_ROOT) / a.tag
    root.mkdir(parents=True, exist_ok=True)

    t_boot0 = time.time()
    print(
        f"[常驻启动] 正在并行初始化 GPU 大模型 (SAM 2.1 + TaskGeo) 与{'左右双臂/三相机' if dual_mode else '机械臂/双相机'}/官方规划器...\n"
        f"           Brain = {brain_model}  |  Inspector = {inspector_model}",
        flush=True,
    )
    try:
        if dual_mode:
            import dual_real as DR
            models, everything, sim = DR.boot_dual_resident(boot_dry_run=a.dry_run)
        else:
            default_follow = bool(getattr(C, "ONLINE_FOLLOW", False))
            if bool(a.online_follow) == default_follow:
                models, everything, sim = boot_resident(boot_dry_run=a.dry_run)
            else:
                models, everything, sim = boot_resident(boot_dry_run=a.dry_run, online_follow=bool(a.online_follow))
    except BaseException:
        close_client(client)
        raise
    follow_flag = getattr(sim, "online_follow_ready", False)
    print(f"[常驻就绪] 一次性启动完成（耗时 {time.time() - t_boot0:.1f}s），Online follow: {follow_flag}，后续任务零冷启动！", flush=True)

    phase = ["idle"]

    def _on_sigint(_signum, _frame):
        if phase[0] in ("task", "score"):
            phase[0] = "interrupting"
            sim.trigger_interrupt()
            print("\n[Ctrl+C] 已请求中止，不自动张爪或回零。请检查实机状态。", flush=True)
            if getattr(sim, "_in_call", False):
                # Let the in-flight worker RPC brake (<50 ms) and flush its JSON line so the pipe stays synchronized
                return
            raise KeyboardInterrupt("Ctrl+C")
        if phase[0] == "idle":
            raise KeyboardInterrupt("Ctrl+C")
        if phase[0] == "returning":
            sim.trigger_interrupt()
        print("\n[Ctrl+C] 正在处理中止或关闭连接，请检查实机状态。", flush=True)

    prev_sigint = signal.signal(signal.SIGINT, _on_sigint)
    pending_task = a.task.strip()
    last_task = pending_task
    last_dry_run = bool(a.dry_run)

    try:
        while True:
            ep_dry_run = bool(a.dry_run)
            if pending_task:
                task_text = pending_task
                pending_task = ""
            else:
                phase[0] = "idle"
                print(
                    "\n" + "=" * 68 + "\n"
                    f"[常驻待命] Brain={brain_model} | Inspector={inspector_model} | 目录=runs/{a.tag}/\n"
                    "  • 直接输入英文指令回车：立即开抓（0 秒冷启动）\n"
                    "  • 输入 r 回车：重跑上一条指令" + (f" ({last_task})" if last_task else "") + "\n"
                    "  • 输入 dry: <指令>：不移动机械臂，仅拍照规划并输出轨迹图\n"
                    "  • 输入 open：张开夹爪   |   输入 brain <模型名>：切换 Brain 模型\n"
                    "  • 未验收时请先检查夹爪，确认空爪后输入 confirm_empty 解锁\n"
                    "  • 输入 q 回车退出，中断或未验收时不自动回原位\n"
                    + "=" * 68,
                    flush=True,
                )
                try:
                    raw_in = input("下一条任务指令 > ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\n[退出] 正在关闭连接...", flush=True)
                    break

                if not raw_in:
                    continue
                low = raw_in.lower()
                if low in ("q", "quit", "exit"):
                    print("[退出] 正在关闭连接...", flush=True)
                    break
                if low in ("r", "retry"):
                    if not last_task:
                        print("[提示] 还没有上一条指令可重跑，请直接输入英文任务指令。", flush=True)
                        continue
                    task_text = last_task
                    ep_dry_run = ep_dry_run or last_dry_run
                elif low in ("open", "zero", "ready", "confirm_empty"):
                    try:
                        if low == "confirm_empty":
                            sim.confirm_empty()
                            print("[确认] 已记录人工确认空爪，未发送运动指令。", flush=True)
                        elif low == "open":
                            sim.prepare_manual_open()
                            phase[0] = "task"
                            sim.manual_open(0.09)
                            print("[完成] 已执行手动张爪。", flush=True)
                        elif sim.review_required or sim.interrupted or sim.preview_mode:
                            print("[暂停] 当前处于预演、中断或待检查状态，未回零。", flush=True)
                        else:
                            phase[0] = "task"
                            sim.retract_ready(open_hand=False)
                            print("[完成] 已回到拍照位。", flush=True)
                    except (KeyboardInterrupt, Exception) as exc:
                        if phase[0] != "idle":
                            sim.abort_episode()
                        print(f"[操作失败] {exc}", flush=True)
                    finally:
                        phase[0] = "idle"
                    continue
                elif low.startswith(("brain ", "inspector ")):
                    new_m = raw_in.split(None, 1)[1].strip()
                    try:
                        pair = (new_m, inspector_model) if low.startswith("brain ") else (brain_model, new_m)
                        next_client = make_client(*pair, current=client)
                        if next_client is not client:
                            close_client(client)
                        client = next_client
                        brain_model, inspector_model = pair
                        print(f"[模型切换] Brain={brain_model} | Inspector={inspector_model}", flush=True)
                    except (SystemExit, RuntimeError, ValueError) as e:
                        print(f"[模型切换失败] {e}", flush=True)
                    continue
                elif low.startswith("dry:"):
                    ep_dry_run = True
                    task_text = raw_in.split(":", 1)[1].strip()
                    if not task_text:
                        print("[提示] dry: 后面请跟英文任务指令，例如 dry: put the white box on the left", flush=True)
                        continue
                else:
                    task_text = raw_in

            if sim.review_required is True:
                print("[暂停] 实机状态待检查，确认空爪后输入 confirm_empty，未启动任务。", flush=True)
                continue
            sim.prepare_task()
            last_task = task_text
            last_dry_run = ep_dry_run
            d = _alloc_run_dir(root)
            calls: list[dict] = []

            def ask(kind, system, text, images, **kwargs):
                if ep_dry_run and kind == "inspector":
                    return dict(
                        text=json.dumps(
                            dict(
                                seen="shadow dry-run complete (physical arm kept stationary)",
                                reached=True,
                                task_done=True,
                                problem="",
                                moved_by_mistake=[],
                                open_findings=[],
                            )
                        )
                    )
                r = client.ask(kind, system, text, images, **kwargs)
                if isinstance(r.get("split"), dict):
                    print(f"[{brain_model}] {split_summary(r['split'])} {r.get('error', '')}", flush=True)
                calls.append(api_call_record(kind, r))
                return r

            row = dict(task=task_text, run=d.name, dry_run=ep_dry_run, brain=brain_model, inspector=inspector_model)
            t0 = time.time()
            phase[0] = "task"
            print(f"\n[开始任务 {d.name}] \"{task_text}\"" + (" (DRY-RUN 仅规划不动臂)" if ep_dry_run else ""), flush=True)

            try:
                info = sim.begin_episode(task_text, d, dry_run=ep_dry_run, record_video=not (a.no_video or ep_dry_run))
                if dual_mode:
                    import dual_real as DR
                    res = DR.run_dual_episode(
                        sim, info, models, ask, d,
                        max_beats=1 if ep_dry_run else max(a.max_beats, 10),
                        max_brain_calls=a.max_brain_calls,
                        top_k_reach=a.top_k_reach,
                        adaptive_wrist=not (a.always_wrist or ep_dry_run),
                        everything=everything,
                    )
                else:
                    res = run_episode(
                        sim, info, models, ask, d,
                        max_beats=1 if ep_dry_run else a.max_beats,
                        max_brain_calls=a.max_brain_calls,
                        top_k_reach=a.top_k_reach,
                        adaptive_wrist=not (a.always_wrist or ep_dry_run),
                        everything=everything,
                        split_brain=brain_model in SPLIT_MODELS,
                    )
                    row["max_pad_force_n"] = sim.call(dict(cmd="state_public")).get("max_pad_force_n")
                if ep_dry_run:
                    sim.finish_episode(accepted=False)
                    for k_img, fname in (("plan_preview", "plan_preview.jpg"), ("grasp_zoom", "grasp_zoom.jpg"), ("plan_summary", "dry_plan_summary.json")):
                        if (d / fname).exists():
                            row[k_img] = str(d / fname)
                if not (a.no_video or ep_dry_run):
                    if dual_mode:
                        sim.save_video(d, filename="video.mp4")
                    else:
                        sim.call(dict(cmd="save_video", filename="video.mp4"))
                row.update(stop=res.stop_reason, done=res.declared_done, beats=res.n_beats, calls=res.n_brain_calls)
                ep_elapsed = round(time.time() - t0, 1)
                if not ep_dry_run:
                    phase[0] = "score"
                    try:
                        ans = input(f"任务是否成功完成？(本集耗时 {ep_elapsed}s) [y/n]: ").strip().lower()
                        row["success"] = ans.startswith("y")
                    except EOFError:
                        row["success"] = None
                    phase[0] = "task"
                res.score = dict(source="operator", success=row.get("success"))
                e = dict(res.to_dict(), **row, api_calls=calls, sim_calls=dict(sim.calls), total_s=ep_elapsed)
                (d / "episode.json").write_text(json.dumps(e, indent=1, default=str), encoding="utf-8")
                if not ep_dry_run:
                    sim.finish_episode(accepted=res.declared_done is True and row.get("success") is not False,
                                       retract=not a.once)
            except KeyboardInterrupt:
                sim.abort_episode()
                row.update(stop="interrupted_ctrl_c", done=False, total_s=round(time.time() - t0, 1))
            except Exception as x:  # noqa: BLE001
                sim.abort_episode()
                row.update(error=f"{type(x).__name__}: {x}"[:600], trace=traceback.format_exc()[-1800:], total_s=round(time.time() - t0, 1))
            finally:
                phase[0] = "idle"
                if sim.review_required is True:
                    print("[待检查] 未自动张爪或回零，请检查实机状态。", flush=True)

            with (root / "episodes.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
            print(json.dumps(row, indent=1, default=str), flush=True)

            if a.once:
                break
    finally:
        phase[0] = "returning"
        try:
            ret = sim.return_origin_and_close()
            if isinstance(ret, dict) and not a.dry_run and ret.get("returned_to_origin"):
                print(f"[安全收尾] 机械臂已平稳回到启动原位 (误差 {ret.get('err_rad', 0.0):.4f} rad) 并保持使能。", flush=True)
        finally:
            signal.signal(signal.SIGINT, prev_sigint)
            close_client(client)


if __name__ == "__main__":
    main()
