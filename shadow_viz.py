"""3D-to-2D projection visualizer for shadow dry-run execution (`--dry_run`).

Projects the segmented object cloud, candidate TaskGeo grasps, chosen 3D parallel-jaw grasp pose
(two finger pads, closing arrows, rail & approach axis), target placement pose + object footprint,
and every phase of the official Seeed Pinocchio trajectory onto the live D435i RGB image.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

# BGR colors for OpenCV drawing
PHASE_STYLE = {
    "0_startup_zero": ((180, 180, 180), "0. Startup Zero (MIN_JERK)"),   # Silver
    "1_approach":    ((255, 225,   0), "1. Approach (MIN_JERK)"),        # Cyan
    "2_grasp_entry": ((  0, 220, 255), "2. Grasp Entry (SE3 CLIK)"),     # Yellow
    "3_lift_off":    ((  0, 140, 255), "3. Lift Off (SE3 CLIK)"),        # Orange
    "4_transport":   (( 80, 235,  60), "4. Transport (MIN_JERK)"),       # Bright Green
    "4_follow":      (( 80, 235,  60), "4. In-Contact Move (CLIK)"),     # Bright Green
    "4_carry_photo": (( 80, 235,  60), "4. Carry to Photo"),             # Bright Green
    "5_place_down":  ((180,  60, 255), "5. Place Down (SE3 CLIK)"),      # Magenta
    "6_leave":       ((255, 160,  90), "6. Release & Back Out"),         # Sky Blue
    "7_retract":     ((200, 130,  80), "7. Retract to Photo Pose"),      # Soft Blue
}


def project_world_to_px(pts_w: np.ndarray, K: np.ndarray, T_w_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project (N, 3) robot base-frame points to (N, 2) pixel coordinates and (N,) valid-in-front mask."""
    P = np.atleast_2d(np.asarray(pts_w, dtype=np.float64))
    T_cam_w = np.linalg.inv(np.asarray(T_w_cam, dtype=np.float64))
    Pc = P @ T_cam_w[:3, :3].T + T_cam_w[:3, 3]
    valid = Pc[:, 2] > 0.05
    uv = np.zeros((len(P), 2), dtype=np.float64)
    z = np.where(valid, Pc[:, 2], 1.0)
    uv[:, 0] = K[0, 0] * (Pc[:, 0] / z) + K[0, 2]
    uv[:, 1] = K[1, 1] * (Pc[:, 1] / z) + K[1, 2]
    return uv, valid


def _in_img(pt, W: int, H: int, margin: int = 800) -> bool:
    return (-margin <= pt[0] <= W + margin) and (-margin <= pt[1] <= H + margin)


def _draw_3d_gripper(
    img: np.ndarray,
    T_g: np.ndarray,
    open_w: float,
    K: np.ndarray,
    T_w_cam: np.ndarray,
    *,
    pad_color=(40, 40, 255),
    rail_color=(255, 255, 255),
    thickness: int = 2,
    draw_closing_arrows: bool = True,
    label: str | None = None,
) -> tuple[int, int] | None:
    """Draw physical gripper_cheap 3D jaw pads, bridge rail, palm stem, and closing arrows in gripper frame G."""
    H, W = img.shape[:2]
    T_g = np.asarray(T_g, dtype=np.float64)
    half = float(np.clip(0.5 * open_w, 0.004, 0.045))

    def to_w(pts_local):
        arr = np.atleast_2d(np.asarray(pts_local, dtype=np.float64))
        return arr @ T_g[:3, :3].T + T_g[:3, 3]

    # Finger inner pad faces in G: x = +/- half, y in [-0.010, +0.010], z in [-0.032, +0.014]
    for sgn in (+1.0, -1.0):
        x_in = sgn * half
        x_out = sgn * (half + 0.009)
        face_in = to_w([
            [x_in, -0.010, -0.032],
            [x_in,  0.010, -0.032],
            [x_in,  0.010,  0.014],
            [x_in, -0.010,  0.014],
        ])
        face_out = to_w([
            [x_out, -0.010, -0.032],
            [x_out,  0.010, -0.032],
            [x_out,  0.010,  0.014],
            [x_out, -0.010,  0.014],
        ])
        uv_in, ok_in = project_world_to_px(face_in, K, T_w_cam)
        uv_out, ok_out = project_world_to_px(face_out, K, T_w_cam)
        if ok_in.all() and ok_out.all():
            poly_in = np.round(uv_in).astype(np.int32)
            poly_out = np.round(uv_out).astype(np.int32)
            overlay = img.copy()
            cv2.fillPoly(overlay, [poly_in], pad_color)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
            cv2.polylines(img, [poly_in], True, pad_color, thickness, cv2.LINE_AA)
            cv2.polylines(img, [poly_out], True, pad_color, max(1, thickness - 1), cv2.LINE_AA)
            for k in range(4):
                cv2.line(img, tuple(poly_in[k]), tuple(poly_out[k]), pad_color, max(1, thickness - 1), cv2.LINE_AA)

    # Cross rail & palm approach stem in G
    skeleton = to_w([
        [ half + 0.004, 0.0, -0.032],
        [ half + 0.004, 0.0, -0.052],
        [-half - 0.004, 0.0, -0.052],
        [-half - 0.004, 0.0, -0.032],
        [0.0,           0.0, -0.052],
        [0.0,           0.0, -0.098],
        [0.0,           0.0,  0.000],  # TCP pad center
    ])
    uv_sk, ok_sk = project_world_to_px(skeleton, K, T_w_cam)
    if ok_sk.all():
        pts = np.round(uv_sk).astype(np.int32)
        cv2.line(img, tuple(pts[0]), tuple(pts[1]), rail_color, thickness, cv2.LINE_AA)
        cv2.line(img, tuple(pts[1]), tuple(pts[2]), rail_color, thickness + 1, cv2.LINE_AA)
        cv2.line(img, tuple(pts[2]), tuple(pts[3]), rail_color, thickness, cv2.LINE_AA)
        cv2.line(img, tuple(pts[4]), tuple(pts[5]), rail_color, thickness + 1, cv2.LINE_AA)

        tcp_px = tuple(int(v) for v in pts[6])
        if _in_img(tcp_px, W, H, 50):
            cv2.circle(img, tcp_px, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, tcp_px, 4, pad_color, -1, cv2.LINE_AA)

        if draw_closing_arrows:
            arr_pts = to_w([
                [ half + 0.022, 0.0, 0.0],
                [ max(0.006, half * 0.35), 0.0, 0.0],
                [-half - 0.022, 0.0, 0.0],
                [-max(0.006, half * 0.35), 0.0, 0.0],
            ])
            uv_ar, ok_ar = project_world_to_px(arr_pts, K, T_w_cam)
            if ok_ar.all():
                pa = np.round(uv_ar).astype(np.int32)
                cv2.arrowedLine(img, tuple(pa[0]), tuple(pa[1]), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)
                cv2.arrowedLine(img, tuple(pa[2]), tuple(pa[3]), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

        if label and _in_img(tcp_px, W, H, 20):
            lx = int(np.clip(tcp_px[0] + 12, 8, W - 250))
            ly = int(np.clip(tcp_px[1] - 14, 24, H - 12))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            cv2.rectangle(img, (lx - 4, ly - th - 5), (lx + tw + 6, ly + 5), (15, 15, 15), -1)
            cv2.rectangle(img, (lx - 4, ly - th - 5), (lx + tw + 6, ly + 5), pad_color, 1)
            cv2.putText(img, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        return tcp_px
    return None


def _draw_polyline_with_arrows(img: np.ndarray, uv: np.ndarray, valid: np.ndarray, color: tuple[int, int, int], thickness: int = 3) -> None:
    H, W = img.shape[:2]
    pts = []
    for p, ok in zip(uv, valid):
        if ok and _in_img(p, W, H, 600):
            pts.append((int(round(p[0])), int(round(p[1]))))
    if len(pts) < 2:
        return
    arr = np.array(pts, dtype=np.int32)
    # Dark halo underneath for high contrast on any surface
    cv2.polylines(img, [arr], False, (15, 15, 15), thickness + 2, cv2.LINE_AA)
    cv2.polylines(img, [arr], False, color, thickness, cv2.LINE_AA)

    # Place directional arrowheads every ~45 px along the 2D curve
    accum = 0.0
    for i in range(1, len(pts)):
        p0, p1 = pts[i - 1], pts[i]
        seg_len = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        accum += seg_len
        if accum >= 50.0 and seg_len >= 3.0 and (10 <= p1[0] < W - 10) and (10 <= p1[1] < H - 10):
            accum = 0.0
            dx, dy = (p1[0] - p0[0]) / seg_len, (p1[1] - p0[1]) / seg_len
            tail = (int(round(p1[0] - 12 * dx)), int(round(p1[1] - 12 * dy)))
            cv2.arrowedLine(img, tail, p1, color, thickness, cv2.LINE_AA, tipLength=0.55)


def _draw_badge(img: np.ndarray, pt: tuple[int, int], text: str, bg_color: tuple[int, int, int]) -> None:
    H, W = img.shape[:2]
    x, y = int(pt[0]), int(pt[1])
    if not (5 <= x < W - 5 and 5 <= y < H - 5):
        return
    cv2.circle(img, (x, y), 10, (15, 15, 15), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 8, bg_color, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x - 4, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)


def render_shadow_preview(out_dir: Path, task: str, caption: str, shadow_log: dict) -> dict[str, str]:
    """Render plan_preview.jpg, grasp_zoom.jpg, and dry_plan_summary.json into out_dir."""
    front_npz = shadow_log.get("front_npz")
    if not front_npz or not Path(front_npz).exists():
        return {}
    z = np.load(front_npz)
    rgb = np.asarray(z["rgb"], dtype=np.uint8)
    K = np.asarray(z["K"], dtype=np.float64)
    T_w_cam = np.asarray(z["T_w_cam"], dtype=np.float64)
    canvas = rgb[..., ::-1].copy()  # BGR
    H, W = canvas.shape[:2]

    focus_uvs: list[np.ndarray] = []

    # 1. Highlight segmented target object 3D cloud projection
    obj_pts = shadow_log.get("obj_pts_w")
    if obj_pts is not None and len(obj_pts) > 0:
        op_arr = np.asarray(obj_pts, dtype=np.float64)
        uv_o, ok_o = project_world_to_px(op_arr[:: max(1, len(op_arr) // 800)], K, T_w_cam)
        uv_valid = uv_o[ok_o]
        if len(uv_valid) >= 4:
            focus_uvs.append(uv_valid)
            hull = cv2.convexHull(np.round(uv_valid).astype(np.int32))
            ov = canvas.copy()
            cv2.fillPoly(ov, [hull], (60, 120, 255))
            cv2.addWeighted(ov, 0.18, canvas, 0.82, 0, canvas)
            cv2.polylines(canvas, [hull], True, (40, 140, 255), 2, cv2.LINE_AA)

    # 2. Draw other candidate TaskGeo grasp axes faintly so candidate distribution is visible
    for cand in (shadow_log.get("candidates") or [])[:10]:
        Tc = np.asarray(cand["T"], dtype=np.float64)
        hw = 0.5 * float(cand.get("open_w", 0.05))
        seg = np.vstack([Tc[:3, 3] - hw * Tc[:3, 0], Tc[:3, 3] + hw * Tc[:3, 0]])
        uv_c, ok_c = project_world_to_px(seg, K, T_w_cam)
        if ok_c.all():
            p0, p1 = tuple(np.round(uv_c[0]).astype(int)), tuple(np.round(uv_c[1]).astype(int))
            cv2.line(canvas, p0, p1, (160, 160, 255), 1, cv2.LINE_AA)

    # 3. Draw target placement point & projected placed-object footprint on destination surface
    place_info = shadow_log.get("place_info")
    place_exec = shadow_log.get("place_executed")
    grasp_sel = shadow_log.get("selected_grasp")
    if place_info is not None and "point" in place_info:
        pt_w = np.asarray(place_info["point"], dtype=np.float64)
        uv_p, ok_p = project_world_to_px(pt_w[None, :], K, T_w_cam)
        if ok_p[0]:
            focus_uvs.append(uv_p)
            px_p = tuple(np.round(uv_p[0]).astype(int))
            cv2.drawMarker(canvas, px_p, (0, 255, 120), cv2.MARKER_TILTED_CROSS, 20, 2, cv2.LINE_AA)
            cv2.circle(canvas, px_p, 13, (0, 255, 120), 2, cv2.LINE_AA)

    if place_exec is not None and obj_pts is not None and grasp_sel is not None:
        T_con = np.asarray(grasp_sel["T_con"], dtype=np.float64)
        T_pl = np.asarray(place_exec["T_goal"], dtype=np.float64)
        op_arr = np.asarray(obj_pts, dtype=np.float64)
        held_local = (op_arr[:: max(1, len(op_arr) // 500)] - T_con[:3, 3]) @ T_con[:3, :3]
        placed_w = held_local @ T_pl[:3, :3].T + T_pl[:3, 3]
        uv_pl, ok_pl = project_world_to_px(placed_w, K, T_w_cam)
        if ok_pl.sum() >= 4:
            focus_uvs.append(uv_pl[ok_pl])
            hull_pl = cv2.convexHull(np.round(uv_pl[ok_pl]).astype(np.int32))
            ov2 = canvas.copy()
            cv2.fillPoly(ov2, [hull_pl], (80, 240, 80))
            cv2.addWeighted(ov2, 0.22, canvas, 0.78, 0, canvas)
            cv2.polylines(canvas, [hull_pl], True, (40, 240, 80), 2, cv2.LINE_AA)
        open_pl = float((shadow_log.get("grasp_executed") or {}).get("closed_w_m", grasp_sel.get("open_w", 0.05)))
        _draw_3d_gripper(
            canvas,
            T_pl,
            open_pl,
            K,
            T_w_cam,
            pad_color=(60, 235, 80),
            rail_color=(210, 255, 210),
            thickness=2,
            draw_closing_arrows=False,
            label="PLACE TARGET",
        )

    # 4. Draw all planned official trajectory segments in order
    badges_to_draw: list[tuple[tuple[int, int], str, tuple[int, int, int]]] = []
    used_phases: list[str] = []
    segments = shadow_log.get("segments") or []
    for idx_s, seg in enumerate(segments):
        ph = seg["phase"]
        if ph not in used_phases:
            used_phases.append(ph)
        color, _ = PHASE_STYLE.get(ph, ((220, 220, 220), ph))
        thick = 2 if ph in ("6_leave", "7_retract") else 3
        tcp_pts = np.array([ np.asarray(T, dtype=np.float64)[:3, 3] for T in seg["tcp_path"] ], dtype=np.float64)
        uv_t, ok_t = project_world_to_px(tcp_pts, K, T_w_cam)
        _draw_polyline_with_arrows(canvas, uv_t, ok_t, color, thickness=thick)
        if ph not in ("0_startup_zero", "1_approach", "7_retract") and ok_t.any():
            in_b = (uv_t[:, 0] >= 0) & (uv_t[:, 0] < W) & (uv_t[:, 1] >= 0) & (uv_t[:, 1] < H) & ok_t
            if in_b.any():
                focus_uvs.append(uv_t[in_b])
        if ok_t[-1]:
            end_px = (int(round(uv_t[-1, 0])), int(round(uv_t[-1, 1])))
            badges_to_draw.append((end_px, str(idx_s + 1), color))

    for pt, num_txt, col in badges_to_draw:
        _draw_badge(canvas, pt, num_txt, col)

    # 5. Draw chosen 3D grasp pose prominently on top
    grasp_summary_txt = "No grasp selected"
    if grasp_sel is not None:
        T_con = np.asarray(grasp_sel["T_con"], dtype=np.float64)
        open_w = float(grasp_sel.get("open_w", 0.06))
        closed_w = float((shadow_log.get("grasp_executed") or {}).get("closed_w_m", open_w))
        lbl = f"GRASP open={open_w*1000:.0f}mm -> hold={closed_w*1000:.0f}mm"
        g_px = _draw_3d_gripper(
            canvas,
            T_con,
            open_w,
            K,
            T_w_cam,
            pad_color=(30, 40, 255),
            rail_color=(255, 255, 255),
            thickness=2,
            draw_closing_arrows=True,
            label=lbl,
        )
        if g_px is not None:
            focus_uvs.append(np.array([[g_px[0], g_px[1]]], dtype=np.float64))
        p_mm = 1000.0 * T_con[:3, 3]
        grasp_summary_txt = (
            f"Grasp base XYZ=({p_mm[0]:.0f}, {p_mm[1]:.0f}, {p_mm[2]:.0f}) mm | "
            f"pre-open={open_w*1000:.0f} mm, object={closed_w*1000:.0f} mm"
        )

    # Save zoomed detail crop before adding top header banner
    zoom_path = out_dir / "grasp_zoom.jpg"
    if focus_uvs:
        all_uv = np.vstack(focus_uvs)
        x0 = int(max(0, math.floor(np.min(all_uv[:, 0])) - 130))
        y0 = int(max(0, math.floor(np.min(all_uv[:, 1])) - 130))
        x1 = int(min(W, math.ceil(np.max(all_uv[:, 0])) + 160))
        y1 = int(min(H, math.ceil(np.max(all_uv[:, 1])) + 130))
        if x1 - x0 >= 120 and y1 - y0 >= 100:
            crop = canvas[y0:y1, x0:x1]
            scale = min(960.0 / crop.shape[1], 720.0 / crop.shape[0])
            if scale > 1.05:
                crop = cv2.resize(crop, (int(round(crop.shape[1] * scale)), int(round(crop.shape[0] * scale))), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(zoom_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(str(zoom_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(str(zoom_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 6. Top header & color-coded trajectory legend bar on full 1280px preview
    hdr_h = 86
    full = np.zeros((H + hdr_h, W, 3), dtype=np.uint8)
    full[:hdr_h, :] = (24, 24, 28)
    full[hdr_h:, :] = canvas
    cv2.line(full, (0, hdr_h - 1), (W, hdr_h - 1), (80, 80, 90), 1)

    title = f"SHADOW DRY-RUN (ARM STATIONARY) | Task: {task}"
    sub = f"{grasp_summary_txt} | Beat: {(caption or '')[:75]}"
    cv2.putText(full, title[:115], (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(full, sub[:130], (14, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (190, 225, 255), 1, cv2.LINE_AA)

    lx = 14
    for ph in used_phases:
        col, desc = PHASE_STYLE.get(ph, ((220, 220, 220), ph))
        cv2.line(full, (lx, 70), (lx + 22, 70), col, 4, cv2.LINE_AA)
        cv2.putText(full, desc, (lx + 28, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(desc, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx += 28 + tw + 18
        if lx > W - 160:
            break

    preview_path = out_dir / "plan_preview.jpg"
    cv2.imwrite(str(preview_path), full, [cv2.IMWRITE_JPEG_QUALITY, 95])

    summary = dict(
        task=task,
        caption=caption,
        arm_moved_physically=False,
        preview_image=str(preview_path),
        zoom_image=str(zoom_path),
        initial_q_kin=shadow_log.get("initial_q"),
        selected_grasp=grasp_sel,
        grasp_executed=shadow_log.get("grasp_executed"),
        place_executed=place_exec,
        segments=[
            dict(
                step=i + 1,
                phase=s["phase"],
                label=PHASE_STYLE.get(s["phase"], (None, s["phase"]))[1],
                n_samples_100hz=s["n_samples"],
                duration_s=s["duration_s"],
                tcp_start_m=np.round(np.asarray(s["tcp_path"][0])[:3, 3], 4).tolist(),
                tcp_end_m=np.round(np.asarray(s["tcp_path"][-1])[:3, 3], 4).tolist(),
            )
            for i, s in enumerate(segments)
        ],
    )
    summary_path = out_dir / "dry_plan_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return dict(preview=str(preview_path), zoom=str(zoom_path), summary=str(summary_path))
