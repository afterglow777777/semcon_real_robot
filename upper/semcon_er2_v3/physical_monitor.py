"""Continuous Physical Execution Monitor & Objective Observation-Quality Gate.

Runs in <5 ms with zero API cost and zero task rules:
  1. check_obs_quality(obs): measures objective RGB sharpness (Laplacian variance), contrast,
     and valid depth coverage -> detects degraded/unreliable observations (blur, fog, darkness, occlusion)
     to trigger physical active wrist close-up observation (`wrist_look`).
  2. evaluate_physical_beat(...): continuously monitors execution outcome, force/tactile process telemetry,
     and 3D depth/RGB scene delta -> gates VLM Inspector so clean intermediate beats skip Inspector (0s, 0 tok),
     while anomalies and final task-done sign-off invoke high-reasoning DeepSeek Inspector with close-up views.
"""
from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def check_obs_quality(obs) -> dict[str, Any]:
    """Objective 2D+3D observation reliability check (<3 ms)."""
    gray = cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    mean_luma = float(gray.mean())
    valid_depth_frac = float(obs.valid.mean()) if hasattr(obs, "valid") else 1.0
    reasons: list[str] = []
    if lap_var < 55.0:
        reasons.append(f"low_sharpness(lap={lap_var:.1f})")
    if contrast < 26.0 or mean_luma < 35.0:
        reasons.append(f"low_contrast_or_dark(std={contrast:.1f},luma={mean_luma:.1f})")
    if valid_depth_frac < 0.65:
        reasons.append(f"sparse_depth({valid_depth_frac:.2f})")
    return dict(
        unreliable=len(reasons) > 0,
        reasons=reasons,
        lap_var=round(lap_var, 1),
        contrast=round(contrast, 1),
        mean_luma=round(mean_luma, 1),
        valid_depth_frac=round(valid_depth_frac, 3),
    )


def evaluate_physical_beat(
    *,
    exec_ok: bool,
    exec_log: dict[str, Any],
    tactile_audit: dict[str, Any],
    obs_before,
    obs_after,
) -> dict[str, Any]:
    reasons: list[str] = []

    if not exec_ok:
        reasons.append("execution_failed")

    sq = exec_log.get("squeeze") or {}
    if sq and (not sq.get("ok", True) or not sq.get("both", True)):
        reasons.append("squeeze_contact_anomaly")

    lf = exec_log.get("lift") or {}
    if lf:
        if not lf.get("ok", True):
            reasons.append("lift_failed")
        elif int(lf.get("raises") or 0) >= 2 or float(lf.get("max_ratio") or 0.0) > 0.80:
            reasons.append(f"lift_slip_risk(raises={lf.get('raises')},ratio={lf.get('max_ratio')})")

    sd = exec_log.get("set_down") or {}
    if sd:
        if not sd.get("ok", True):
            reasons.append("set_down_failed")
        elif float(sd.get("off_mm") or 0.0) > 20.0:
            reasons.append(f"set_down_offset({sd.get('off_mm')}mm)")

    fl = exec_log.get("follow") or {}
    if fl:
        asked = float(fl.get("asked") or 0.0)
        moved = float(fl.get("moved") or 0.0)
        ratio = moved / asked if asked > 1e-6 else 1.0
        stopped = str(fl.get("stopped") or "").lower()
        cshare = float(fl.get("contact_share") or 1.0)
        if ratio < 0.80 and ("time ran out" in stopped or "slowly" in stopped):
            reasons.append(f"incomplete_follow({moved:.1f}/{asked:.1f}mm)")
        if cshare < 0.50:
            reasons.append(f"low_contact_share({cshare:.2f})")

    if tactile_audit.get("warnings"):
        reasons.append("tactile_audit_warning")

    depth_chg = 0.0
    rgb_mad = 0.0
    try:
        v_both = obs_before.valid & obs_after.valid
        if v_both.any():
            dz = np.linalg.norm(obs_after.Pw[v_both] - obs_before.Pw[v_both], axis=1)
            depth_chg = float((dz > 0.015).mean())
        rgb_mad = float(np.mean(np.abs(obs_after.rgb.astype(np.float32) - obs_before.rgb.astype(np.float32))))
        if exec_ok and depth_chg < 0.0004 and rgb_mad < 1.2:
            reasons.append(f"no_scene_change(d={depth_chg:.5f},rgb={rgb_mad:.2f})")
    except Exception:
        pass

    return dict(
        anomaly=len(reasons) > 0,
        reasons=reasons,
        depth_changed_frac=round(depth_chg, 5),
        rgb_mad=round(rgb_mad, 2),
    )
