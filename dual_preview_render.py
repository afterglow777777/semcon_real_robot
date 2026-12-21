"""Project a checked, synchronized dual_replay phase onto its captured front RGB frame.

This module reads files only. The scene is a frozen observation and the overlays
use planned forward kinematics. They are not estimates of current hardware poses.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from dual_motion import _front
from robot_model import FINGER, LINKS, RAIL_SEAT
from shadow_viz import project_world_to_px

_COLORS = {"left": "#22d3ee", "right": "#fbbf24"}
_INK = (29, 21, 14)  # BGR
_MAX_FRAMES = 140


def _left_camera(recorded, bridge):
    """Both sets of saved link transforms are already expressed in the left base."""
    left, right = _front("left"), _front("right")
    if (recorded.shape != (4, 4) or bridge.shape != (4, 4)
            or not np.allclose(bridge @ right, left, atol=1e-5, rtol=0)):
        raise ValueError("preview and trajectory calibrations disagree")
    if np.allclose(recorded, left, atol=1e-5, rtol=0):
        return recorded
    if np.allclose(recorded, right, atol=1e-5, rtol=0):
        return bridge @ recorded
    raise ValueError("preview requires the calibrated front camera")


def _project(points, K, camera):
    uv, valid = project_world_to_px(points.reshape(-1, 3), K, camera)
    # A missing vertex breaks the polyline. Never pin a wrist behind the lens
    # to an image edge or connect across a break.
    valid &= np.isfinite(uv).all(axis=1) & (np.abs(uv) < 1e7).all(axis=1)
    return [p if good else None for p, good in zip(np.round(uv, 1).tolist(), valid)]


def _arm(phase, side, K, camera, frames, indices):
    names = phase["frame_names"].tolist()
    links, gap = phase[side + "_links"], phase[side + "_open_m"]
    if (links.shape != (len(gap), len(names), 4, 4) or gap.shape != (len(phase["time_s"]),)
            or not np.isfinite(links).all() or not np.isfinite(gap).all()):
        raise ValueError(f"invalid {side} replay geometry")
    tcp = links[:, names.index("G")]
    xyz = tcp[:, :3, 3]
    # Display the last closing pose after travel, or the endpoint for an arm
    # that only waits, pushes or carries. The startup pre-opening is not a grasp.
    closing = np.flatnonzero(np.diff(gap) < -1e-9) + 1
    mark = int(closing[-1]) if len(closing) and np.linalg.norm(xyz[closing[-1]] - xyz[0]) > .005 else len(xyz)-1
    # Use actual saved finger transforms rather than inferring roll from the
    # projected wrist direction (ambiguous for a vertical grasp).
    rail_z = .5 * (RAIL_SEAT[0][2] + RAIL_SEAT[1][2])
    center = xyz + rail_z * tcp[:, :3, 2]
    joints = links[:, :, :3, 3][:, [names.index(n) for n in ("base_link", *LINKS)]]
    jaw = []
    for name, sign in (("F1", 1.), ("F2", -1.)):
        finger = links[:, names.index(name)]
        axis = finger[:, :3, 2]
        pad = finger[:, :3, 3] + sign * .5 * FINGER[1][0] * finger[:, :3, 0]
        jaw.append((pad + FINGER[1][2] * axis, pad + rail_z * axis))
    outline = np.stack([*jaw[0], *reversed(jaw[1])], axis=1)
    path = _project(xyz, K, camera)
    samples = np.concatenate([joints, center[:, None], outline], axis=1)
    pixels = _project(samples[indices], K, camera)
    width = samples.shape[1]
    for j, (frame, i) in enumerate(zip(frames, indices)):
        pts = pixels[j * width:(j+1) * width]
        frame[side] = dict(joints=pts[:-4], gripper=pts[-4:], tcp=path[i], gap_mm=round(1000*gap[i], 1))
    return path, mark, _project(outline[mark], K, camera), gap[mark]


def _pixel(p):
    return tuple(int(round(x)) for x in p)


def _stroke(img, points, color, thickness):
    segment = []
    for p in [*points, None]:
        if p is not None:
            segment.append(_pixel(p))
        else:
            if len(segment) >= 2:
                line = [np.array(segment, np.int32)]
                cv2.polylines(img, line, False, _INK, thickness + 3, cv2.LINE_AA)
                cv2.polylines(img, line, False, color, thickness, cv2.LINE_AA)
            segment.clear()


def _overlay(img, side, path, mark, gripper, gap):
    h, w = img.shape[:2]
    color = tuple(bytes.fromhex(_COLORS[side][1:])[::-1])
    _stroke(img, path, color, 3)
    # Chevrons use projected distance, so a stationary arm has no arrows.
    origin = None
    for p in path:
        if p is None or not (15 < p[0] < w-15 and 15 < p[1] < h-15):
            origin = None
            continue
        tip = np.array(p)
        if origin is None:
            origin = tip
        distance = np.linalg.norm(tip - origin)
        if distance > 110:
            v = (tip - origin) / distance
            d = np.array([-v[1], v[0]])
            _stroke(img, [tip-10*v+7*d, tip, tip-10*v-7*d], color, 3)
            origin = tip
    _stroke(img, gripper, color, 5)
    end = path[-1]
    if end is not None:
        cv2.circle(img, _pixel(end), 8, _INK, -1, cv2.LINE_AA)
        cv2.circle(img, _pixel(end), 5, color, -1, cv2.LINE_AA)
    if path[mark] is None:
        return
    x, y = _pixel(path[mark])
    if not (0 <= x < w and 0 <= y < h):
        return
    cv2.circle(img, (x, y), 9, _INK, 5, cv2.LINE_AA)
    cv2.circle(img, (x, y), 9, color, 3, cv2.LINE_AA)
    text = f"{side[0].upper()}   {gap*1000:.1f} mm"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .57, 2)
    if w < tw + 40 or h < 90:
        return
    cx = int(np.clip(x + (-90 if side == "left" else 90), tw//2+20, w-tw//2-20))
    cy = y+60 if y+83 < h else y-60
    _stroke(img, [(x, y+11 if cy>y else y-11), (cx, cy)], color, 1)
    for c, thickness in ((_INK, 38), (color, 32)):
        cv2.line(img, (cx-tw//2, cy), (cx+tw//2, cy), c, thickness, cv2.LINE_AA)
    cv2.putText(img, text, (cx-tw//2, cy+th//2), cv2.FONT_HERSHEY_SIMPLEX, .57, _INK, 2, cv2.LINE_AA)


def _jpeg(img):
    ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError("cannot encode preview")
    return data.tobytes()


def render_dual_preview(observation_path, trajectory_path, out_dir) -> dict:
    """Write the still, frozen playback background and timed pixel geometry for the console."""
    with np.load(observation_path, allow_pickle=False) as obs, np.load(trajectory_path, allow_pickle=False) as phase:
        report = json.loads(phase["report_json"].item())
        times = phase["time_s"]
        if (report.get("ok") is not True or report.get("joint_report", {}).get("ok") is not True
                or (report.get("coupled") and report.get("coupling", {}).get("ok") is not True)
                or phase["frame"].item() != "left_base" or times.ndim != 1 or not times.size
                or report.get("samples") != len(times) or not np.isfinite(times).all()
                or times[0] != 0 or np.any(np.diff(times) <= 0)):
            raise ValueError("expected a validated synchronized dual-arm phase")
        camera = _left_camera(obs["T_w_cam"], phase["T_left_base_right_base"])
        rgb, K = obs["rgb"], obs["K"]
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size
                or K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0):
            raise ValueError("invalid front image or camera intrinsics")
        canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        scene = _jpeg(canvas)
        h, w = rgb.shape[:2]
        indices = np.rint(np.linspace(0, len(times)-1, min(_MAX_FRAMES, len(times)))).astype(int)
        frames = [dict(time_s=float(t)) for t in times[indices]]
        for side in _COLORS:
            _overlay(canvas, side, *_arm(phase, side, K, camera, frames, indices))

    size = dict(width=w, height=h, duration_s=float(times[-1]))
    data = json.dumps(dict(**size, colors=_COLORS, frames=frames), separators=(",", ":"), allow_nan=False)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dual_scene.jpg").write_bytes(scene)
    (out / "plan_preview.jpg").write_bytes(_jpeg(canvas))
    (out / "dual_playback.json").write_text(data, encoding="utf-8")
    return dict(**size, frame_count=len(frames), preview="plan_preview.jpg", scene="dual_scene.jpg",
                playback="dual_playback.json")
