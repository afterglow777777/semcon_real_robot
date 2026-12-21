"""Tabletop object-relative grasp poses and RGB-D tracking.

The bank consumes table coordinates. Live tracking uses base coordinates and
holds the actual reach-selected transform T_obj_grasp fixed. The motion worker
must validate and accept a new trajectory before committing a proposed pose.
"""
from __future__ import annotations

import math
import threading
import time
import zlib
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def _project_uv(pts_t: np.ndarray, obs) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Project table-shifted points pts_t back into obs image pixels (u, v)."""
    if obs is None or not hasattr(obs, "rgb") or not hasattr(obs, "K") or not hasattr(obs, "T_t_cam"):
        return None
    H, W = obs.rgb.shape[:2]
    K = obs.K
    fx, fy, cx, cy = (
        (float(K["fx"]), float(K["fy"]), float(K["cx"]), float(K["cy"]))
        if isinstance(K, dict)
        else (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    )
    T_ct = np.linalg.inv(np.asarray(obs.T_t_cam, dtype=np.float64))
    pc = (np.column_stack([pts_t, np.ones(len(pts_t))]) @ T_ct.T)[:, :3]
    ok = pc[:, 2] > 0.05
    u = np.zeros(len(pts_t), dtype=np.int32)
    v = np.zeros(len(pts_t), dtype=np.int32)
    if np.any(ok):
        u[ok] = np.clip(np.round(fx * pc[ok, 0] / pc[ok, 2] + cx).astype(np.int32), 0, W - 1)
        v[ok] = np.clip(np.round(fy * pc[ok, 1] / pc[ok, 2] + cy).astype(np.int32), 0, H - 1)
    return u, v, H, W


def clean_object_cluster(pts_t: np.ndarray, obs=None) -> np.ndarray:
    """Strip 2D SAM boundary depth-bleeding pixels onto adjacent tall objects + keep dominant 3D connected cluster."""
    pts = np.asarray(pts_t, dtype=np.float64)
    if len(pts) < 40:
        return pts

    # 1. Strip 2-3 px 2D silhouette border where stereo depth jumps onto adjacent taller neighbors (e.g. white box next to tin)
    proj = _project_uv(pts, obs)
    if proj is not None:
        u, v, H, W = proj
        m2d = np.zeros((H, W), dtype=np.uint8)
        m2d[v, u] = 255
        m_closed = cv2.morphologyEx(m2d, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        m_eroded = cv2.erode(m_closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)), iterations=1)
        keep_2d = m_eroded[v, u] > 0
        if np.count_nonzero(keep_2d) >= max(35, int(0.45 * len(pts))):
            pts = pts[keep_2d]

    # 2. Dominant 3D Euclidean connected component (15 mm neighbor radius) to drop disconnected depth-veil slivers
    if len(pts) > 45:
        sub_step = max(1, len(pts) // 2500)
        sub = pts[::sub_step]
        tree = cKDTree(sub)
        graph = tree.sparse_distance_matrix(tree, max_distance=0.015, output_type="coo_matrix")
        n_comp, labels = connected_components(graph, directed=False)
        if n_comp > 1:
            counts = np.bincount(labels)
            dom = int(np.argmax(counts))
            if counts[dom] >= max(25, int(0.45 * len(sub))):
                dom_tree = cKDTree(sub[labels == dom])
                d_all, _ = dom_tree.query(pts, k=1)
                keep_3d = d_all <= 0.015
                if np.count_nonzero(keep_3d) >= 35:
                    pts = pts[keep_3d]
    return pts


@dataclass
class ObjectFrameInfo:
    T_obj: np.ndarray          # (4, 4) SE(3) canonical tabletop frame (origin at [cx, cy, z_top], +Z up, +X along L_long)
    L_long: float              # meters
    L_short: float             # meters
    height: float              # meters
    local_pts: np.ndarray      # (M, 3) downsampled canonical local cloud in T_obj frame
    rgb_mean: np.ndarray       # (3,) float64 [0..255]
    rgb_std: np.ndarray        # (3,) float64
    hsv_mean: np.ndarray       # (3,) float64 OpenCV HSV [0..180, 0..255, 0..255]
    area_px: int


def compute_object_frame(pts_t: np.ndarray, obs=None, *, extra_z_offset: float = 0.0) -> ObjectFrameInfo | None:
    """Compute a deterministic, noise-robust 2.5D tabletop SE(3) coordinate frame attached to the object."""
    pts = np.asarray(pts_t, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 25 or not np.isfinite(pts).all():
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    d_xy = np.linalg.norm(pts[:, :2] - med_xy[None, :], axis=1)
    core = pts[d_xy <= np.percentile(d_xy, 98)]
    if len(core) < 20:
        core = pts

    rect = cv2.minAreaRect(core[:, :2].astype(np.float32))
    (cx, cy), (w, h), _ = rect
    box = cv2.boxPoints(rect).astype(np.float64)
    e01 = box[1] - box[0]
    e12 = box[2] - box[1]
    l01 = float(np.linalg.norm(e01))
    l12 = float(np.linalg.norm(e12))
    if min(l01, l12) < 1e-4:
        return None
    if l01 >= l12:
        L_long, L_short = l01, l12
        x_dir = e01 / l01
    else:
        L_long, L_short = l12, l01
        x_dir = e12 / l12
    # Canonical sign convention (+X >= 0, or +Y >= 0 on tie) before symmetry-aware ICP refinement
    if x_dir[0] < -1e-6 or (abs(x_dir[0]) <= 1e-6 and x_dir[1] < 0.0):
        x_dir = -x_dir

    z_top = float(np.percentile(core[:, 2], 92))
    z_low = float(np.percentile(core[:, 2], 8))
    height = max(0.008, z_top - z_low)

    x_ax = np.array([x_dir[0], x_dir[1], 0.0], dtype=np.float64)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-9)
    z_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    y_ax = np.cross(z_ax, x_ax)

    T_obj = np.eye(4, dtype=np.float64)
    T_obj[:3, :3] = np.column_stack([x_ax, y_ax, z_ax])
    T_obj[:3, 3] = [float(cx), float(cy), z_top]
    # Spread samples across the full silhouette, including the final image rows.
    sub = core[np.linspace(0, len(core) - 1, min(len(core), 320), dtype=int)]
    local_pts = (sub - T_obj[:3, 3]) @ T_obj[:3, :3]
    # The table offset belongs only to the base-frame origin, never the template.
    T_obj[2, 3] += float(extra_z_offset)

    rgb_mean = np.array([128.0, 128.0, 128.0], dtype=np.float64)
    rgb_std = np.array([35.0, 35.0, 35.0], dtype=np.float64)
    hsv_mean = np.array([0.0, 0.0, 128.0], dtype=np.float64)
    area_px = len(pts)
    proj = _project_uv(core, obs)
    if proj is not None:
        u, v, _, width_px = proj
        cols = obs.rgb[v, u]
        if len(cols) >= 10:
            rgb_mean = cols.mean(axis=0).astype(np.float64)
            rgb_std = np.maximum(14.0, cols.std(axis=0).astype(np.float64))
            hsv_px = cv2.cvtColor(cols.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3)
            hsv_mean = np.median(hsv_px, axis=0).astype(np.float64)
            # Hue wraps at 180. A red object can have equal numbers of 179 and 1.
            if hsv_mean[1] > 42:
                hue = np.deg2rad(2.0 * hsv_px[:, 0])
                hsv_mean[0] = (math.degrees(math.atan2(np.sin(hue).mean(), np.cos(hue).mean())) / 2) % 180
            area_px = int(len(np.unique(v * width_px + u)))

    return ObjectFrameInfo(
        T_obj=T_obj,
        L_long=float(L_long),
        L_short=float(L_short),
        height=float(height),
        local_pts=local_pts,
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        hsv_mean=hsv_mean,
        area_px=area_px,
    )


def register_pose_25d(
    ref_local_pts: np.ndarray,
    target_pts: np.ndarray,
    ref_L_long: float,
    ref_L_short: float,
    *,
    T_base_frame: np.ndarray | None = None,
    prior_T: np.ndarray | None = None,
) -> tuple[np.ndarray | None, float]:
    """Fit translation and yaw. Prefer continuity when multiple rotations fit equally well."""
    tgt = np.asarray(target_pts, dtype=np.float64)
    if len(tgt) < 25 or not np.isfinite(tgt).all():
        return None, 999.0
    if T_base_frame is None:
        fi = compute_object_frame(tgt)
        if fi is None:
            return None, 999.0
        if (abs(fi.L_long - ref_L_long) > max(0.012, 0.30 * ref_L_long)
                or abs(fi.L_short - ref_L_short) > max(0.012, 0.30 * ref_L_short)):
            return None, 999.0
        T0 = fi.T_obj
    else:
        T0 = np.asarray(T_base_frame, dtype=np.float64).copy()

    tgt_sub = tgt[np.linspace(0, len(tgt) - 1, min(len(tgt), 360), dtype=int)]
    tgt_tree = cKDTree(tgt_sub)
    src = np.asarray(ref_local_pts, dtype=np.float64)
    if len(src) < 15 or not np.isfinite(src).all():
        return None, 999.0
    if len(src) > 260:
        src = src[np.linspace(0, len(src) - 1, 260, dtype=int)]

    is_square = (min(ref_L_short, ref_L_long) / max(ref_L_long, 1e-6)) >= 0.82
    sym_degs = (0.0, 90.0, 180.0, 270.0) if is_square else (0.0, 180.0)

    # Keep the previous yaw for disks and foreshortened cylinders/ellipses (which satisfy
    # (x/a)^2 + (y/b)^2 <= 1, whereas rectangles/squares have corners at sqrt(2) ~= 1.414).
    if prior_T is not None:
        radii = np.linalg.norm(2 * src[:, :2] / [max(ref_L_long, 1e-6), max(ref_L_short, 1e-6)], axis=1)
        if np.percentile(radii, 97) <= 1.10 and (min(ref_L_short, ref_L_long) / max(ref_L_long, 1e-6)) >= 0.55:
            sym_degs = (None,)
    if prior_T is not None and None not in sym_degs:
        sym_degs = (None,) + tuple(sym_degs)
    fits = []
    for deg in sym_degs:
        rad = math.radians(deg or 0)
        c_s, s_s = math.cos(rad), math.sin(rad)
        Rz = np.array([[c_s, -s_s, 0.0], [s_s, c_s, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = T0.copy()
        T[:3, :3] = prior_T[:3, :3] if deg is None else T0[:3, :3] @ Rz

        for _ in range(6):
            pw = (src @ T[:3, :3].T) + T[:3, 3][None, :]
            d, idx = tgt_tree.query(pw, k=1)
            inliers = d < 0.025
            if np.count_nonzero(inliers) < max(15, int(0.30 * len(src))):
                break
            p_in = pw[inliers]
            q_in = tgt_sub[idx[inliers]]
            p_c = p_in[:, :2].mean(axis=0)
            q_c = q_in[:, :2].mean(axis=0)
            P2 = p_in[:, :2] - p_c[None, :]
            Q2 = q_in[:, :2] - q_c[None, :]
            H2 = P2.T @ Q2
            U, _, Vt = np.linalg.svd(H2)
            R2 = Vt.T @ U.T
            if np.linalg.det(R2) < 0.0:
                Vt[-1, :] *= -1.0
                R2 = Vt.T @ U.T
            if deg is None:
                R2 = np.eye(2)
            dR = np.eye(3, dtype=np.float64)
            dR[:2, :2] = R2
            t2 = q_c - (R2 @ p_c)
            dz = float(np.median(q_in[:, 2] - p_in[:, 2]))
            T_new = np.eye(4, dtype=np.float64)
            T_new[:3, :3] = dR @ T[:3, :3]
            T_new[:3, 3] = [
                float(R2[0, 0] * T[0, 3] + R2[0, 1] * T[1, 3] + t2[0]),
                float(R2[1, 0] * T[0, 3] + R2[1, 1] * T[1, 3] + t2[1]),
                float(T[2, 3] + np.clip(dz, -0.012, 0.012)),
            ]
            step_move = float(np.linalg.norm(T_new[:3, 3] - T[:3, 3]))
            T = T_new
            if step_move < 2e-4 and abs(R2[1, 0]) < 0.002:
                break

        pw_f = (src @ T[:3, :3].T) + T[:3, 3][None, :]
        df, _ = tgt_tree.query(pw_f, k=1)
        # A small visible fragment alone cannot validate the template or its reverse fit.
        dr, _ = cKDTree(pw_f).query(tgt_sub, k=1)
        rmse = max(float(np.sqrt(np.mean(np.sort(d)[:int(0.85 * len(d))] ** 2))) for d in (df, dr))
        p95 = max(float(np.percentile(df, 95)), float(np.percentile(dr, 95)))
        similarity = float(T[:2, 0] @ prior_T[:2, 0]) if prior_T is not None else 0.0
        fits.append((rmse, p95, similarity, deg is None, T))
    best = min(f[0] for f in fits)
    best_p95 = min(f[1] for f in fits)
    if prior_T is not None:
        # Keep prior yaw when rotation does not improve core RMSE (r85) and outer boundary (p95),
        # suppressing specular/foreshortening yaw jitter while still tracking >=10 deg turns cleanly.
        locked = [
            f for f in fits
            if f[3] and f[0] <= best + 0.00025 and f[1] <= best_p95 + 0.00045
        ]
        if locked:
            rmse, _, _, _, pose = min(locked, key=lambda f: f[0])
            return pose, rmse
    cand_fits = [f for f in fits if not f[3]] or fits
    best_rot = min(f[0] for f in cand_fits)
    tolerance = 0.0006 if prior_T is not None else 0.0
    rmse, _, _, _, pose = max((f for f in cand_fits if f[0] <= best_rot + tolerance), key=lambda f: (f[2], -f[0]))
    return pose, rmse


@dataclass
class CachedObjectGraspEntry:
    sig: ObjectFrameInfo
    local_grasps: list[dict]   # Each dict: {"T_local": (4,4) ndarray, "width": float, "key": tuple, "src": str}
    created_at: float
    hits: int = 0
    precomputed: bool = False


class ObjectLocalGraspBank:
    """Thread-safe persistent bank of object-relative TaskGeo grasps reused across positions, steps, and episodes."""

    def __init__(self, max_entries: int = 24):
        self._lock = threading.Lock()
        self._entries: list[CachedObjectGraspEntry] = []
        self._max_entries = int(max_entries)

    def _match_entry(self, fi: ObjectFrameInfo, pts_t: np.ndarray) -> tuple[CachedObjectGraspEntry | None, np.ndarray | None, float]:
        with self._lock:
            entries = list(self._entries)
        if not entries:
            return None, None, 999.0

        # Rank shape-compatible entries by color closeness first, so exact same object matches before shape-twin.
        # Reject objects whose visible height changed significantly (e.g. knocked over / tipped onto its side).
        viable: list[tuple[float, CachedObjectGraspEntry]] = []
        for ent in entries:
            if abs(ent.sig.L_long - fi.L_long) > 0.013 or abs(ent.sig.L_short - fi.L_short) > 0.013:
                continue
            max_dh = min(0.015, max(0.008, 0.30 * ent.sig.height))
            col_d = float(np.linalg.norm(ent.sig.rgb_mean - fi.rgb_mean))
            if col_d > 45.0 or abs(ent.sig.height - fi.height) > max_dh:
                continue
            viable.append((col_d, ent))
        viable.sort(key=lambda x: x[0])

        best_ent = None
        best_T = None
        best_score = best_rmse = 999.0
        for col_d, ent in viable[:4]:
            T_aligned, rmse = register_pose_25d(
                ent.sig.local_pts, pts_t, ent.sig.L_long, ent.sig.L_short,
                T_base_frame=fi.T_obj, prior_T=ent.sig.T_obj
            )
            if T_aligned is None or rmse > 0.0068:
                continue
            score = rmse + 0.000015 * col_d
            if score < best_score:
                best_score = score
                best_rmse = rmse
                best_ent = ent
                best_T = T_aligned
        return best_ent, best_T, best_rmse

    def lookup(
        self,
        obj_pts_t: np.ndarray,
        reg_pts_t: np.ndarray | None,
        obs,
        limits_fn=None,
    ) -> tuple[list[dict] | None, dict | None]:
        """Reproject compatible grasps. The caller must recheck reach and collisions."""
        if reg_pts_t is not None and not np.array_equal(reg_pts_t, obj_pts_t):
            # Sub-region constraint specified (e.g. specific side wall): run region-specific planner
            return None, None
        t0 = time.perf_counter()
        fi = compute_object_frame(obj_pts_t, obs)
        if fi is None:
            return None, None
        ent, T_obj_now, rmse = self._match_entry(fi, obj_pts_t)
        if ent is None or T_obj_now is None:
            return None, None

        out_cands: list[dict] = []
        for g in ent.local_grasps:
            T_new = T_obj_now @ g["T_local"]
            w = float(g["width"])
            if limits_fn is not None and not limits_fn(T_new, w)[0]:
                continue
            out_cands.append(
                dict(
                    T=T_new,
                    width=w,
                    key=g["key"],
                    src=g["src"],
                    view="front",
                )
            )
        if not out_cands:
            return None, None
        with self._lock:
            ent.hits += 1
        ms = 1000.0 * (time.perf_counter() - t0)
        return out_cands, dict(
            cache_hit=True,
            precomputed=bool(ent.precomputed),
            elapsed_ms=round(ms, 2),
            rmse_mm=round(rmse * 1000.0, 2),
            n_cands=len(out_cands),
            hits=ent.hits,
            T_t_obj=T_obj_now,
            frame_info=fi,
        )

    def evict(self, obj_pts_t: np.ndarray, obs=None) -> int:
        """Evict cached grasp entries matching this object whenever a physical grasp attempt misses or slips."""
        fi = compute_object_frame(obj_pts_t, obs)
        if fi is None:
            return 0
        removed = 0
        with self._lock:
            kept = []
            for ent in self._entries:
                if (
                    abs(ent.sig.L_long - fi.L_long) < 0.015
                    and abs(ent.sig.L_short - fi.L_short) < 0.015
                    and float(np.linalg.norm(ent.sig.rgb_mean - fi.rgb_mean)) < 32.0
                ):
                    removed += 1
                else:
                    kept.append(ent)
            self._entries = kept
        return removed

    def store(self, obj_pts_t: np.ndarray, reg_pts_t: np.ndarray | None, obs, cands: list[dict], *, precomputed: bool = False) -> ObjectFrameInfo | None:
        """Convert TaskGeo's grasps into object-local relative coordinates T_local = inv(T_obj) @ T_grasp and cache."""
        if not cands:
            return None
        if reg_pts_t is not None and not np.array_equal(reg_pts_t, obj_pts_t):
            return compute_object_frame(obj_pts_t, obs)
        fi = compute_object_frame(obj_pts_t, obs)
        if fi is None:
            return None
        T_inv = np.linalg.inv(fi.T_obj)
        local_grasps: list[dict] = []
        for c in cands[:64]:
            Tw = np.asarray(c["T"], dtype=np.float64)
            local_grasps.append(
                dict(
                    T_local=T_inv @ Tw,
                    width=float(c["width"]),
                    key=tuple(c["key"]) if isinstance(c.get("key"), (list, tuple)) else (-1.0,),
                    src=str(c.get("src", "taskgeo")),
                )
            )
        with self._lock:
            # Update existing close color+shape entry if present, otherwise append
            replaced = False
            for idx, ent in enumerate(self._entries):
                if (
                    abs(ent.sig.L_long - fi.L_long) < 0.008
                    and abs(ent.sig.L_short - fi.L_short) < 0.008
                    and float(np.linalg.norm(ent.sig.rgb_mean - fi.rgb_mean)) < 20.0
                ):
                    self._entries[idx] = CachedObjectGraspEntry(
                        sig=fi, local_grasps=local_grasps, created_at=time.time(), hits=ent.hits,
                        precomputed=bool(precomputed),
                    )
                    replaced = True
                    break
            if not replaced:
                self._entries.append(
                    CachedObjectGraspEntry(
                        sig=fi, local_grasps=local_grasps, created_at=time.time(), precomputed=bool(precomputed)
                    )
                )
                if len(self._entries) > self._max_entries:
                    self._entries.pop(0)
        return fi

    def build_live_tracking_payload(
        self,
        obj_pts_t: np.ndarray,
        obs,
        cands: list[dict],
        selected_rank: int,
        selected_T_con_w: np.ndarray,
        open_w: float,
        back_m: float,
        table_z: float,
        *,
        sam_roi=None,
    ) -> dict | None:
        """Freeze the selected base-frame contact after reach has resolved wrist orientation."""
        fi = compute_object_frame(obj_pts_t, obs, extra_z_offset=float(table_z))
        if fi is None:
            return None
        T_w_obj_0 = fi.T_obj
        T_obj_inv = np.linalg.inv(T_w_obj_0)

        # TaskGeo candidates use table coordinates. Reach already applied table_z
        # and may have flipped or tilted the wrist, so use its exact base pose.
        T_sel_w = np.asarray(selected_T_con_w, dtype=np.float64)
        if (T_sel_w.shape != (4, 4) or not np.isfinite(T_sel_w).all()
                or not np.isfinite(open_w) or open_w <= 0):
            return None
        local_list = [
            dict(
                T_local=(T_obj_inv @ T_sel_w).tolist(),
                open_w=float(open_w),
            )
        ]
        payload = dict(
            T_w_obj_0=T_w_obj_0.tolist(),
            L_long=fi.L_long,
            L_short=fi.L_short,
            height=fi.height,
            local_pts=np.round(fi.local_pts, 4).tolist(),
            rgb_mean=np.round(fi.rgb_mean, 1).tolist(),
            rgb_std=np.round(fi.rgb_std, 1).tolist(),
            hsv_mean=np.round(fi.hsv_mean, 1).tolist(),
            area_px=int(fi.area_px),
            back_m=float(back_m),
            local_grasps=local_list,
        )
        if all(getattr(obs, key, None) is not None for key in ("depth", "rgb", "K", "T_t_cam")):
            K = obs.K
            if isinstance(K, dict):
                K = [[K["fx"], 0., K["cx"]], [0., K["fy"], K["cy"]], [0., 0., 1.]]
            T_wc = np.asarray(obs.T_t_cam, float).copy()
            T_wc[2, 3] += table_z
            source = RealtimeRGBDObjectTracker(payload, K, T_wc, table_z, sam_roi)
            payload["reference"] = source._measure_reference(obs, obj_pts_t)
        return payload


GLOBAL_GRASP_BANK = ObjectLocalGraspBank()


class RealtimeRGBDObjectTracker:
    """Track a single fixed grasp in base coordinates using fresh RGB-D frames."""

    def __init__(self, payload: dict, K: np.ndarray, T_w_cam: np.ndarray, table_z: float, sam_roi=None):
        self.T_w_obj_init = np.asarray(payload["T_w_obj_0"], dtype=np.float64)
        self.T_w_obj_active = self.T_w_obj_init.copy()
        self.T_w_obj_last = self.T_w_obj_init.copy()
        self.L_long = float(payload["L_long"])
        self.L_short = float(payload["L_short"])
        self.height = float(payload["height"])
        self.local_pts = np.asarray(payload["local_pts"], dtype=np.float64)
        self.rgb_mean = np.asarray(payload["rgb_mean"], dtype=np.float64)
        self.rgb_std = np.maximum(16.0, np.asarray(payload["rgb_std"], dtype=np.float64))
        self.hsv_mean = np.asarray(payload["hsv_mean"], dtype=np.float64)
        self.area_px = max(60, int(payload.get("area_px", 400)))
        self.back_m = float(payload.get("back_m", 0.075))
        self.local_grasps = [
            dict(T_local=np.asarray(g["T_local"], dtype=np.float64), open_w=float(g["open_w"]))
            for g in payload["local_grasps"][:1]
        ]
        self.K = np.asarray(K, dtype=np.float64)
        self.T_wc = np.asarray(T_w_cam, dtype=np.float64)
        self.T_cw = np.linalg.inv(self.T_wc)
        self.table_z = float(table_z)
        self.sam_roi = sam_roi
        self.search_win_px = 175
        self._plane: tuple[float, float, float] | None = None
        self._T_tracker_ref: np.ndarray | None = None
        self._pending_T: np.ndarray | None = None
        self._proposal: dict | None = None
        self._last_frame_id: int | None = None
        self._last_digest: int | None = None
        self.needs_reobserve = False
        self.updates_applied = 0
        self.valid_observations = 0
        self.last_valid_frame_id: int | None = None
        self.missed_observations = 0
        self.consecutive_misses = 0
        self.last_miss_frame_id: int | None = None
        self.last_miss_reason: str | None = None
        self.miss_counts: dict[str, int] = {}
        self.reference_error: str | None = None
        self._measurement_to_object = np.eye(4)
        self._measurement_pts = self.local_pts
        self._measurement_size = (self.L_long, self.L_short)
        self._expected_shape = None
        ref = payload.get("reference")
        if ref is not None:
            if ref.get("error"):
                self.reference_error = ref["error"]
            elif not (np.allclose(self.K, ref["K"], atol=1e-4, rtol=0)
                      and np.allclose(self.T_wc, ref["T_wc"], atol=1e-6, rtol=0)):
                self.reference_error = "reference_camera_mismatch"
            else:
                self._expected_shape = tuple(ref["shape"])
                self._plane = tuple(ref["plane"])
                self._T_tracker_ref = np.asarray(ref["pose"], float)
                self._measurement_to_object = np.linalg.inv(self._T_tracker_ref) @ self.T_w_obj_init
                self._measurement_pts = np.asarray(ref["local_pts"], float)
                self._measurement_size = (ref["L_long"], ref["L_short"])

    def _measure_reference(self, obs, obj_pts_t):
        """Measure the tracking surface on the same RGB-D frame used by TaskGeo."""
        u, v, h, w = _project_uv(np.asarray(obj_pts_t, float), obs)
        mask = np.zeros((h, w), np.uint8)
        mask[v, u] = 1
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
        points = self._component(obs.rgb, obs.depth, None, expected_mask=mask)
        if points is None:
            return dict(error=self.last_miss_reason)
        fi = compute_object_frame(points)
        if fi is None:
            return dict(error="degenerate_reference")
        # A visible surface can have a different center and yaw from the full
        # segmented object. Its rigid relation to the original grasp is fixed.
        if np.linalg.norm(fi.T_obj[:3, 3] - self.T_w_obj_init[:3, 3]) > max(0.012, 0.25 * self.L_long):
            return dict(error="reference_center_mismatch")
        pose, rmse = register_pose_25d(fi.local_pts, points, fi.L_long, fi.L_short, prior_T=fi.T_obj)
        if pose is None or not np.isfinite(rmse) or rmse > 0.0075:
            return dict(error="reference_registration_error")
        return dict(K=self.K.tolist(), T_wc=self.T_wc.tolist(), shape=[h, w], plane=list(self._plane),
                    local_pts=fi.local_pts.tolist(), L_long=fi.L_long, L_short=fi.L_short, pose=pose.tolist())

    def _fit_plane_once(self, depth: np.ndarray) -> None:
        if self._plane is not None:
            return
        H, W = depth.shape
        x0, y0, x1, y1 = self.sam_roi if self.sam_roi is not None else (0, 0, W, H)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        ds = depth[y0:y1:6, x0:x1:6]
        us, vs = np.meshgrid(np.arange(x0, x1, 6, dtype=np.float64), np.arange(y0, y1, 6, dtype=np.float64))
        vld = (ds > 0.20) & (ds < 1.35)
        if np.count_nonzero(vld) < 120:
            self._plane = (0.0, 0.0, self.table_z)
            return
        zc = ds[vld]
        xc = (us[vld] - self.K[0, 2]) * zc / self.K[0, 0]
        yc = (vs[vld] - self.K[1, 2]) * zc / self.K[1, 1]
        pw = (np.column_stack([xc, yc, zc]) @ self.T_wc[:3, :3].T) + self.T_wc[:3, 3][None, :]
        near_tbl = np.abs(pw[:, 2] - self.table_z) < 0.025
        if np.count_nonzero(near_tbl) < 80:
            self._plane = (0.0, 0.0, self.table_z)
            return
        pt = pw[near_tbl]
        A = np.column_stack([pt[:, 0], pt[:, 1], np.ones(len(pt))])
        coef, _, _, _ = np.linalg.lstsq(A, pt[:, 2], rcond=None)
        res = pt[:, 2] - (A @ coef)
        inl = np.abs(res) < 0.0045
        if np.count_nonzero(inl) >= 60:
            coef, _, _, _ = np.linalg.lstsq(A[inl], pt[inl, 2], rcond=None)
        self._plane = (float(coef[0]), float(coef[1]), float(coef[2]))

    def _project_point(self, p_w: np.ndarray) -> tuple[int, int]:
        pc = self.T_cw[:3, :3] @ p_w + self.T_cw[:3, 3]
        if pc[2] <= 0.05:
            return 450, 360
        u = int(round(self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2]))
        v = int(round(self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2]))
        return u, v

    @staticmethod
    def _pose_delta(Ta: np.ndarray, Tb: np.ndarray) -> tuple[float, float]:
        dp_m = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]))
        cos_yaw = float(np.clip(Ta[0, 0] * Tb[0, 0] + Ta[1, 0] * Tb[1, 0], -1.0, 1.0))
        dyaw_deg = math.degrees(math.acos(cos_yaw))
        return dp_m, dyaw_deg

    def update(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        arm_guard_pts_w: np.ndarray | None = None,
        *,
        frame_id: int | None = None,
        pos_thresh_m: float = 0.014,
        yaw_thresh_deg: float = 10.0,
        max_step_m: float = 0.05,
        max_step_deg: float = 25.0,
        confirm_pos_m: float = 0.007,
        confirm_yaw_deg: float = 7.0,
    ) -> dict | None:
        """Propose a pose after two distinct, consistent frames. Only commit() changes the active pose."""
        t0 = time.perf_counter()
        if self.needs_reobserve or self.reference_error:
            return None
        if frame_id is not None:
            if self._last_frame_id is not None and frame_id <= self._last_frame_id:
                return None
            self._last_frame_id = frame_id
        else:
            # Offline callers without camera sequence metadata may repeat a snapshot.
            digest = zlib.crc32(np.ascontiguousarray(depth), zlib.crc32(np.ascontiguousarray(rgb)))
            if digest == self._last_digest:
                return None
            self._last_digest = digest
        previous = self._pending_T
        self._proposal = None
        self._pending_T = None
        fit = self._observe(rgb, depth, arm_guard_pts_w)
        if fit is None:
            self.missed_observations += 1
            self.consecutive_misses += 1
            self.last_miss_frame_id = frame_id
            reason = self.last_miss_reason or "no_match"
            self.miss_counts[reason] = self.miss_counts.get(reason, 0) + 1
            return None
        self.valid_observations += 1
        self.last_valid_frame_id = frame_id
        self.consecutive_misses = 0
        T_est_raw, rmse = fit
        if self._T_tracker_ref is None:
            # Only calibrate small SAM versus color-mask offsets. A moved object
            # may already appear in the first frame following a model request.
            dp0, dyaw0 = self._pose_delta(T_est_raw, self.T_w_obj_init)
            if dp0 <= 0.006 and dyaw0 <= 5.0:
                self._T_tracker_ref = T_est_raw.copy()
                self._measurement_to_object = np.linalg.inv(self._T_tracker_ref) @ self.T_w_obj_init
                return None
            self._T_tracker_ref = self.T_w_obj_init.copy()
        T_est = T_est_raw @ self._measurement_to_object
        dp_act, dyaw_act = self._pose_delta(T_est, self.T_w_obj_active)
        if dp_act < pos_thresh_m and dyaw_act < yaw_thresh_deg:
            return None
        self._pending_T = T_est.copy()
        if previous is None:
            return None
        dp_p, dyaw_p = self._pose_delta(T_est, previous)
        if dp_p > confirm_pos_m or dyaw_p > confirm_yaw_deg:
            return None
        old_dp, old_yaw = self._pose_delta(previous, self.T_w_obj_active)
        if dp_act > max_step_m or dyaw_act > max_step_deg:
            self.needs_reobserve = old_dp > max_step_m or old_yaw > max_step_deg
            return None
        if old_dp > max_step_m or old_yaw > max_step_deg:
            return None
        grasp = self.local_grasps[0]
        delta_init = T_est[:3, 3] - self.T_w_obj_init[:3, 3]
        _, yaw_init = self._pose_delta(T_est, self.T_w_obj_init)
        self._proposal = dict(
            T_w_obj=T_est,
            cands_w=[dict(T_con=T_est @ grasp["T_local"], open_w=grasp["open_w"])],
            dp_mm=round(dp_act * 1000.0, 1),
            dyaw_deg=round(dyaw_act, 1),
            total_shift_mm=np.round(delta_init * 1000.0, 1).tolist(),
            total_yaw_deg=round(yaw_init, 1),
            rmse_mm=round(rmse * 1000.0, 2),
            elapsed_ms=round(1000.0 * (time.perf_counter() - t0), 2),
            n_updates=self.updates_applied + 1,
        )
        return self._proposal

    @property
    def motion_unconfirmed(self) -> bool:
        """One frame suggests a move but the active target has not been updated."""
        return self._pending_T is not None

    def commit(self, proposal: dict) -> bool:
        """Call only after the worker has installed this exact target."""
        if proposal is not self._proposal or self._proposal is None or self._pending_T is None:
            return False
        grasp = self.local_grasps[0]
        if (not np.array_equal(proposal["T_w_obj"], self._pending_T)
                or not np.array_equal(proposal["cands_w"][0]["T_con"], self._pending_T @ grasp["T_local"])
                or proposal["cands_w"][0]["open_w"] != grasp["open_w"]):
            return False
        self.T_w_obj_active = self._pending_T.copy()
        self.T_w_obj_last = self.T_w_obj_active.copy()
        self.updates_applied += 1
        self.reject(proposal)
        return True

    def reject(self, proposal: dict) -> None:
        if proposal is self._proposal:
            self._proposal = None
            self._pending_T = None

    def _miss(self, reason: str) -> None:
        self.last_miss_reason = reason
        return None

    def _component(self, rgb, depth, arm_guard_pts_w, expected_mask=None):
        if self._expected_shape is not None and depth.shape != self._expected_shape:
            return self._miss("frame_size_mismatch")
        self._fit_plane_once(depth)
        H, W = depth.shape
        rx0, ry0, rx1, ry1 = self.sam_roi if self.sam_roi is not None else (0, 0, W, H)
        rx0, ry0, rx1, ry1 = max(0, rx0), max(0, ry0), min(W, rx1), min(H, ry1)

        uc, vc = self._project_point(self.T_w_obj_last[:3, 3])
        win = int(getattr(self, "search_win_px", 175))
        x0 = max(rx0, uc - win)
        x1 = min(rx1, uc + win)
        y0 = max(ry0, vc - win)
        y1 = min(ry1, vc + win)
        if x1 - x0 < 30 or y1 - y0 < 30:
            return self._miss("outside_roi")

        d_crop = depth[y0:y1:2, x0:x1:2]
        rgb_crop = rgb[y0:y1:2, x0:x1:2]
        vld = (d_crop > 0.18) & (d_crop < 1.25)
        if np.count_nonzero(vld) < 25:
            return self._miss("invalid_depth")

        uu, vv = np.meshgrid(np.arange(x0, x1, 2, dtype=np.float64), np.arange(y0, y1, 2, dtype=np.float64))
        zc = d_crop[vld]
        xc = (uu[vld] - self.K[0, 2]) * zc / self.K[0, 0]
        yc = (vv[vld] - self.K[1, 2]) * zc / self.K[1, 1]
        pw = (np.column_stack([xc, yc, zc]) @ self.T_wc[:3, :3].T) + self.T_wc[:3, 3][None, :]

        a_p, b_p, c_p = self._plane
        dz = pw[:, 2] - (a_p * pw[:, 0] + b_p * pw[:, 1] + c_p)
        # Anchor foreground height cap to the initial object height so Z can never ratchet upward across frames
        max_z_allow = max(0.065, float(self.T_w_obj_init[2, 3] - self.table_z) + 0.045)
        fg = (dz > 0.0055) & (dz < max_z_allow)

        # Mask out the robot arm & gripper housing/fingers so moving hand never tricks the tracker
        if arm_guard_pts_w is not None and len(arm_guard_pts_w) and np.any(fg):
            fg_idx = np.flatnonzero(fg)
            d_arm, _ = cKDTree(arm_guard_pts_w).query(pw[fg_idx], k=1)
            fg[fg_idx[d_arm < 0.040]] = False
        if np.count_nonzero(fg) < 45:
            return self._miss("insufficient_foreground")

        cols = rgb_crop[vld][fg].astype(np.float64)
        # Normalized RGB Mahalanobis + HSV hue/saturation check
        z_rgb = np.linalg.norm((cols - self.rgb_mean[None, :]) / (self.rgb_std[None, :] + 10.0), axis=1)
        hsv_c = cv2.cvtColor(cols.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float64)
        if self.hsv_mean[1] > 42.0:
            # Chromatic object (e.g. dark teal tin, lime green tin, red cap): hue circular distance is super discriminative!
            dh = np.abs(hsv_c[:, 0] - self.hsv_mean[0])
            dh = np.minimum(dh, 180.0 - dh)
            col_ok = (dh <= 20.0) & (hsv_c[:, 1] >= max(22.0, 0.45 * self.hsv_mean[1])) & (z_rgb < 3.6)
        else:
            # Achromatic object (e.g. white box, white plug): low saturation + high value match
            col_ok = (hsv_c[:, 1] <= 58.0) & (np.abs(hsv_c[:, 2] - self.hsv_mean[2]) <= 65.0) & (z_rgb < 3.2)

        area_ref = max(20, self.area_px // 4)
        if np.count_nonzero(col_ok) < max(16, int(0.24 * area_ref)):
            return self._miss("appearance_mismatch")

        # 2D connected component filtering + 1 px erosion on 2x-subsampled mask to keep crisp interior
        fg_vld_rows, fg_vld_cols = np.where(vld)
        sel_idx = np.flatnonzero(fg)[col_ok]
        rr = fg_vld_rows[sel_idx]
        cc = fg_vld_cols[sel_idx]
        m_crop = np.zeros(d_crop.shape, dtype=np.uint8)
        m_crop[rr, cc] = 255
        m_crop = cv2.morphologyEx(m_crop, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(m_crop)
        if num_l <= 1:
            return self._miss("no_component")

        # Pick component closest to last tracked 3D position with plausible pixel area
        best_lbl = -1
        best_dist = 999.0
        for lb in range(1, num_l):
            area = int(stats[lb, cv2.CC_STAT_AREA])
            if area < max(16, int(0.22 * area_ref)) or area > int(2.8 * area_ref):
                continue
            cu = x0 + 2.0 * (float(stats[lb, cv2.CC_STAT_LEFT]) + 0.5 * float(stats[lb, cv2.CC_STAT_WIDTH]))
            cv_y = y0 + 2.0 * (float(stats[lb, cv2.CC_STAT_TOP]) + 0.5 * float(stats[lb, cv2.CC_STAT_HEIGHT]))
            duv = math.hypot(cu - uc, cv_y - vc)
            if duv < best_dist:
                best_dist = duv
                best_lbl = lb
        if best_lbl < 0:
            return self._miss("area_mismatch")

        comp_mask = (lbls == best_lbl).astype(np.uint8) * 255
        comp_er = cv2.erode(comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        use_m = (comp_er > 0) if np.count_nonzero(comp_er) >= 20 else (comp_mask > 0)
        in_comp = use_m[rr, cc]
        pts_obj_w = pw[sel_idx][in_comp]
        if len(pts_obj_w) < 25:
            return self._miss("insufficient_points")
        if expected_mask is not None:
            inside = expected_mask[y0 + 2 * rr[in_comp], x0 + 2 * cc[in_comp]]
            if np.mean(inside) < 0.75:
                return self._miss("reference_mask_mismatch")
        return pts_obj_w

    def _observe(self, rgb, depth, arm_guard_pts_w):
        pts_obj_w = self._component(rgb, depth, arm_guard_pts_w)
        if pts_obj_w is None:
            return None
        prior = self.T_w_obj_active @ np.linalg.inv(self._measurement_to_object)
        pose, rmse = register_pose_25d(
            self._measurement_pts, pts_obj_w, *self._measurement_size, prior_T=prior
        )
        if pose is None:
            return self._miss("shape_mismatch")
        if not np.isfinite(rmse) or rmse > 0.0075:
            return self._miss("registration_error")
        return pose, rmse
