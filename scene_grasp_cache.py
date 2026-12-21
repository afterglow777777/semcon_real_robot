"""Task-agnostic background precomputation of object-local grasps across the entire initial tabletop scene.

While Gemini performs cloud-side semantic planning on frame 0 (arm cleanly parked at Q_PHOTO with an
unoccluded view of the desk), this worker uses the otherwise-idle local GPU to run observed-only TaskGeo
on every graspable foreground object mask and stores their canonical object-local grasp families
(T_obj -> T_grasp) into ObjectLocalGraspBank.

On every subsequent beat (even if an object was slid or rotated during an earlier step), the executor
aligns the object's latest RGB-D cluster against the bank (~2-5 ms), rejects tipped/reshaped objects,
re-verifies live IK and collisions on fresh point clouds, and enters closed-loop ONLINE_FOLLOW directly.
"""
from __future__ import annotations

import contextlib
import threading
import time
from typing import Any

import numpy as np

GPU_LOCK = threading.RLock()


def _apply_low_object_z_sink(raw_cands: list[dict], obj_pts_t: np.ndarray) -> list[dict]:
    """Mirror fast_v3_er2's tabletop thin-object vertical grasp refinement so precomputed grasps match live TaskGeo."""
    z_sink = 0.0
    z_peak = 0.0
    if obj_pts_t is not None and len(obj_pts_t) >= 30:
        z_lo = float(np.percentile(obj_pts_t[:, 2], 12))
        z_hi = float(np.percentile(obj_pts_t[:, 2], 92))
        z_peak = float(np.percentile(obj_pts_t[:, 2], 99))
        if z_lo < 0.017 and z_hi < 0.036:
            z_sink = 0.0075
    out: list[dict] = []
    for x in raw_cands:
        Tx = np.asarray(x["T"], dtype=np.float64).copy()
        w = float(x["width"])
        score = float(x["score"])
        src = str(x.get("source", "taskgeo"))
        if z_sink > 0.0 and float(Tx[2, 2]) < -0.85:
            Tx_orig = Tx.copy()
            z_floor = max(0.0195, z_peak - 0.0055) if z_peak >= 0.026 else 0.0195
            Tx[2, 3] = max(z_floor, float(Tx[2, 3]) - z_sink)
            out.append(dict(T=Tx, width=w, key=(-score,), src=src, view="front"))
            if float(Tx_orig[2, 3]) > float(Tx[2, 3]) + 0.002:
                out.append(dict(T=Tx_orig, width=w, key=(-score + 0.03,), src=src, view="front"))
        else:
            out.append(dict(T=Tx, width=w, key=(-score,), src=src, view="front"))
    out.sort(key=lambda item: item["key"])
    return out


def _extract_graspable_objects(
    obs,
    masks: list[np.ndarray],
    *,
    sam_roi=None,
    max_gripper_width_m: float = 0.088,
    max_objects: int = 12,
) -> list[tuple[int, np.ndarray, Any]]:
    """Select clean, physically graspable foreground tabletop object point clouds without task-specific rules."""
    import cv2
    import object_tracker as ot

    valid = np.asarray(obs.valid, dtype=bool)
    self_m = getattr(obs, "self_mask", None)
    if self_m is not None:
        valid = valid & ~np.asarray(self_m, dtype=bool)
    H, W = valid.shape
    roi_mask = np.ones((H, W), dtype=bool)
    if sam_roi is not None and len(sam_roi) == 4:
        x0, y0, x1, y1 = (int(v) for v in sam_roi)
        roi_mask[:] = False
        roi_mask[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = True

    k3 = np.ones((3, 3), np.uint8)
    items: list[tuple[float, int, np.ndarray, Any]] = []
    for idx, m in enumerate(masks):
        mb = np.asarray(m, dtype=bool)
        # Match Scene.points(m) verbatim (3x3 1-px edge erosion) so precomputed signatures match beat.obj at lookup.
        inner = cv2.erode(mb.astype(np.uint8), k3).astype(bool)
        sel = (inner if int((inner & valid & roi_mask).sum()) >= 55 else mb) & valid & roi_mask
        if int(sel.sum()) < 55:
            continue
        pts_t = np.asarray(obs.Pw[sel], dtype=np.float64)
        if len(pts_t) < 55 or not np.isfinite(pts_t).all():
            continue
        z_hi = float(np.percentile(pts_t[:, 2], 92))
        if z_hi < 0.008 or z_hi > 0.28:
            continue
        fi = ot.compute_object_frame(pts_t, obs)
        if fi is None:
            continue
        # Skip huge containers/drawers wider than the physical gripper can straddle and tiny noise specks.
        if fi.L_short < 0.008 or fi.L_short > float(max_gripper_width_m) or fi.L_long > 0.24:
            continue
        # Prioritize mid-workspace compact objects first so the most likely targets finish fastest.
        prio = float(np.hypot(fi.T_obj[0, 3] - 0.34, fi.T_obj[1, 3])) + 0.5 * fi.L_short
        items.append((prio, idx, pts_t, fi))
    items.sort(key=lambda row: row[0])
    return [(idx, pts_t, fi) for _, idx, pts_t, fi in items[: max(1, int(max_objects))]]


class SceneGraspPrecomputer:
    """Non-blocking background producer populating ObjectLocalGraspBank for all graspable objects in frame 0."""

    def __init__(self, taskgeo, bank, *, max_objects: int = 12, on_log=None):
        self._taskgeo = taskgeo
        self._bank = bank
        self._max_objects = int(max_objects)
        self._on_log = on_log
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._active = threading.Event()
        self._thread: threading.Thread | None = None
        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = dict(
            started=False,
            done=False,
            n_candidates=0,
            n_computed=0,
            n_skipped_cached=0,
            n_empty=0,
            elapsed_s=0.0,
            errors=[],
        )

    def start(self, obs, masks: list[np.ndarray], *, sam_roi=None, max_gripper_width_m: float = 0.088) -> bool:
        """Launch background precomputation on an immutable snapshot of obs & masks."""
        if self._taskgeo is None or self._bank is None or not masks:
            return False
        self.stop(timeout_s=0.5)
        self._stop.clear()
        self._pause.clear()
        with self._stats_lock:
            self._stats = dict(
                started=True,
                done=False,
                n_candidates=0,
                n_computed=0,
                n_skipped_cached=0,
                n_empty=0,
                elapsed_s=0.0,
                errors=[],
            )
        masks_copy = [np.asarray(m, dtype=bool).copy() for m in masks]
        self._thread = threading.Thread(
            target=self._worker,
            args=(obs, masks_copy, sam_roi, float(max_gripper_width_m)),
            name="scene-grasp-precompute",
            daemon=True,
        )
        self._thread.start()
        return True

    def _worker(self, obs, masks: list[np.ndarray], sam_roi, max_gripper_width_m: float) -> None:
        t_start = time.perf_counter()
        try:
            from semcon.v2.wrist import clean_points

            targets = _extract_graspable_objects(
                obs,
                masks,
                sam_roi=sam_roi,
                max_gripper_width_m=max_gripper_width_m,
                max_objects=self._max_objects,
            )
            with self._stats_lock:
                self._stats["n_candidates"] = len(targets)
            if not targets or self._stop.is_set():
                return
            scene_pts = clean_points(obs)
            T_t_cam = np.asarray(obs.T_t_cam, dtype=np.float64)
            for _idx, pts_t, _fi in targets:
                if self._stop.is_set():
                    break
                while self._pause.is_set() and not self._stop.is_set():
                    time.sleep(0.015)
                if self._stop.is_set():
                    break
                # Skip if already present in the persistent grasp bank from an earlier frame/episode.
                existing, _ = self._bank.lookup(pts_t, None, obs)
                if existing:
                    with self._stats_lock:
                        self._stats["n_skipped_cached"] += 1
                    continue
                self._active.set()
                try:
                    with GPU_LOCK:
                        if self._stop.is_set():
                            break
                        raw, _info = self._taskgeo.plan(scene_pts, T_t_cam, pts_t, top_down=True)
                except Exception as exc:  # noqa: BLE001
                    with self._stats_lock:
                        self._stats["errors"].append(f"{type(exc).__name__}: {exc}")
                    continue
                finally:
                    self._active.clear()
                if self._stop.is_set():
                    break
                cands = _apply_low_object_z_sink(raw or [], pts_t)
                if cands:
                    self._bank.store(pts_t, None, obs, cands, precomputed=True)
                    with self._stats_lock:
                        self._stats["n_computed"] += 1
                else:
                    with self._stats_lock:
                        self._stats["n_empty"] += 1
        except Exception as exc:  # noqa: BLE001
            with self._stats_lock:
                self._stats["errors"].append(f"{type(exc).__name__}: {exc}")
        finally:
            dt = round(time.perf_counter() - t_start, 3)
            with self._stats_lock:
                self._stats["elapsed_s"] = dt
                self._stats["done"] = True
                snap = dict(self._stats)
            if self._on_log is not None and snap["n_computed"] > 0:
                try:
                    self._on_log(snap)
                except Exception:  # noqa: BLE001
                    pass

    @contextlib.contextmanager
    def yield_gpu(self, wait_s: float = 0.4):
        """Pause background precompute so foreground TaskGeo/SAM gets immediate GPU access without racing."""
        self._pause.set()
        deadline = time.perf_counter() + max(0.0, float(wait_s))
        while self._active.is_set() and time.perf_counter() < deadline:
            time.sleep(0.01)
        try:
            with GPU_LOCK:
                yield
        finally:
            self._pause.clear()

    def pause_briefly_and_sync(self, wait_s: float = 0.35) -> None:
        """Let an in-flight single-object TaskGeo finish storing into the bank before foreground lookup."""
        self._pause.set()
        deadline = time.perf_counter() + max(0.0, float(wait_s))
        while self._active.is_set() and time.perf_counter() < deadline:
            time.sleep(0.01)

    def resume(self) -> None:
        self._pause.clear()

    def stop(self, timeout_s: float = 1.0) -> None:
        self._stop.set()
        self._pause.clear()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=max(0.05, float(timeout_s)))
        self._thread = None

    def stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return dict(self._stats)
