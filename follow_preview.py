"""Camera-only B601 follow preview. Virtual arm, no actuator initialization or calls."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np

from semcon_components.arm import ArmKinematicsAdapter, SerialArm
from semcon_components.state import Frame, rigid
from semcon_components.online_follow.first_look import begin


def box_for(rgb, args):
    if args.box is not None:
        x, y, r, b = args.box
    elif args.demo:
        x, y, r, b = 519, 291, 574, 382
    else:
        x, y, w, h = cv2.selectROI("Target", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.destroyWindow("Target")
        r, b = x+w, y+h
    if not (0 <= x < r <= rgb.shape[1] and 0 <= y < b <= rgb.shape[0]):
        raise ValueError("Select a nonempty box inside the RGB image")
    return x, y, r, b


def draw(frame, goal, jaw, text):
    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    if goal is not None:
        T_cw = np.linalg.inv(frame.T_base_cam)
        T = T_cw @ goal
        if T[2, 3] > 0.05:
            K = frame.K
            h, w = image.shape[:2]

            def proj(p_w):
                pc = T_cw[:3, :3] @ p_w + T_cw[:3, 3]
                if pc[2] <= 0.05:
                    return None
                u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
                v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
                return (u, v) if -w <= u <= 2 * w and -h <= v <= 2 * h else None

            p, xg, zg = goal[:3, 3], goal[:3, 0], goal[:3, 2]
            half_w = 0.5 * float(np.clip(jaw if jaw is not None else 0.06, 0.015, 0.090))
            uv_c, uv_pre = proj(p), proj(p - 0.06 * zg)
            if uv_pre and uv_c:
                cv2.arrowedLine(image, uv_pre, uv_c, (255, 180, 40), 2, cv2.LINE_AA, tipLength=0.22)
            p_l, p_r = p + half_w * xg, p - half_w * xg
            uv_l, uv_r = proj(p_l), proj(p_r)
            uv_lb, uv_lt = proj(p_l - 0.022 * zg), proj(p_l + 0.012 * zg)
            uv_rb, uv_rt = proj(p_r - 0.022 * zg), proj(p_r + 0.012 * zg)
            uv_rl, uv_rr = proj(p_l - 0.032 * zg), proj(p_r - 0.032 * zg)
            if uv_l and uv_r:
                cv2.line(image, uv_l, uv_r, (40, 255, 120), 2, cv2.LINE_AA)
            if uv_rl and uv_rr:
                cv2.line(image, uv_rl, uv_rr, (255, 230, 0), 2, cv2.LINE_AA)
            for a, b, th in ((uv_lb, uv_lt, 3), (uv_rb, uv_rt, 3), (uv_rl, uv_lb, 2), (uv_rr, uv_rb, 2)):
                if a and b:
                    cv2.line(image, a, b, (255, 230, 0), th, cv2.LINE_AA)
            if uv_c:
                cv2.circle(image, uv_c, 7, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.circle(image, uv_c, 7, (40, 255, 120), 2, cv2.LINE_AA)
                cv2.circle(image, uv_c, 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.drawFrameAxes(image, K, np.zeros(5), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], 0.035, 2)
    cv2.putText(image, "PREVIEW ONLY  " + text, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("SemCon", image)
    return cv2.waitKey(1) & 255 in (27, ord("q"))


def run(args, cfg, cam, geo, segment, masks):
    base = rigid(cfg.T_BASE_FRONT)
    K = np.asarray(cam.intrinsics(), float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    changes = {name:value for name,value in (("tool",cfg.T_LINK6_TCP),("q_lo",cfg.Q_LOWER),
               ("q_hi",cfg.Q_UPPER)) if value is not None}
    arm = SerialArm.load("b601", **changes)
    arm.v = np.minimum(arm.v, float(cfg.JOINT_SPEED_MAX))
    robot = ArmKinematicsAdapter(arm)
    q = np.asarray(cfg.Q_PHOTO, float)
    if q.shape != (6,) or not arm.inside(q) or not np.isfinite(cfg.TABLE_Z):
        raise ValueError("Check Q_PHOTO and TABLE_Z")
    state = np.stack([q, q*0, q*0])

    last_seq = [-1]
    cached_robot = [None]

    def read():
        if not args.demo and hasattr(cam, "latest_rgbd_with_seq"):
            deadline = time.monotonic() + 2.0
            while True:
                snap = cam.latest_rgbd_with_seq()
                if snap is not None and snap[2] > last_seq[0]:
                    rgb, depth, seq, recv_t = snap
                    last_seq[0] = int(seq)
                    stamp = float(recv_t) if recv_t is not None else time.monotonic()
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("front camera stream timed out")
                time.sleep(0.004)
        else:
            stamp = time.monotonic()  # lower bound under the Camera.read_rgbd contract
            rgb, depth = cam.read_rgbd()
            if args.demo:  # synthetic scene is frozen during CPU rendering
                stamp = time.monotonic()
        rgb, depth = np.asarray(rgb).copy(), np.asarray(depth, np.float32).copy()
        if rgb.dtype != np.uint8 or rgb.shape != depth.shape+(3,) or depth.ndim != 2:
            raise ValueError("Expected RGB uint8 and registered depth in metres")
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        if not args.demo and cached_robot[0] is None:
            cached_robot[0] = robot.pixels(depth, K, base, q, 0.09, margin=0.06)
        return Frame(rgb, depth, K, base, stamp, robot=cached_robot[0])

    first = read()
    roi = box_for(first.rgb, args)
    mask, score = segment.mask(first.rgb, roi)
    if (mask & (first.depth > 0)).sum() < 50:
        raise ValueError("Target has too few valid depth pixels")
    from semcon_components.collision import Margins
    from semcon_components.online_follow.follower import FollowConfig
    from semcon_components.online_follow.tracker import TrackerConfig

    tcfg = TrackerConfig(
        whole_share=float(getattr(cfg, "ONLINE_FOLLOW_WHOLE_SHARE", 0.50)),
        unexplained=float(getattr(cfg, "ONLINE_FOLLOW_UNEXPLAINED", 0.28)),
        alike=float(getattr(cfg, "ONLINE_FOLLOW_ALIKE", 0.15)),
        tilt_deg=float(getattr(cfg, "ONLINE_FOLLOW_TILT_DEG", 75.0)),
        fit_rms=float(getattr(cfg, "ONLINE_FOLLOW_FIT_RMS", 0.008)),
        depth_tol=float(getattr(cfg, "ONLINE_FOLLOW_DEPTH_TOL", 0.016)),
        near_tol=float(getattr(cfg, "ONLINE_FOLLOW_NEAR_TOL", 0.010)),
        confirm=int(getattr(cfg, "ONLINE_FOLLOW_BAD_CONFIRM", 4)),
        void_on_unsure=False,
        void_on_tilt=False,
    )
    fcfg = FollowConfig(
        standoff=0.05,
        fresh=float(getattr(cfg, "ONLINE_FOLLOW_TTL_S", 0.80)),
        patience=120.0 if not (args.headless or args.demo) else 10.0,
    )
    # Match tabletop fingertip clearance (3 mm) so thin tabletop objects are followable in preview.
    margins = Margins(plane_tip=0.003, tip=0.008)
    follower, info = begin(
        robot, geo, masks, first, mask, plane_z=float(cfg.TABLE_Z),
        config=fcfg, tracker_config=tcfg, margins=margins,
    )
    print("Initial mask", round(score,3), "proposals", info, flush=True)
    if follower is None:
        raise RuntimeError("No grasp survived the first observation")
    start_pose = follower.tracker.sight.T.copy()
    print("PREVIEW READY. Virtual arm only. Move the target now. (Press q in window to quit)", flush=True)
    motion, started = None, time.monotonic()
    last_grasp = None
    origin = cam.w.block["c"].copy() if args.demo else None
    with args.out.open("x", encoding="utf8") as log:
        for i in range(args.frames):
            if args.demo:
                cam.w.block["c"][1] = origin[1] + .035 * min(i/15, 1.)
            frame = read()
            now = time.monotonic()
            if motion is not None:
                state = motion.at(now)
            result = follower.step(now, *state, frame=frame)
            motion = result.motion
            sight = follower.tracker.sight
            shift = (sight.T[:3,3]-start_pose[:3,3])*1000
            fresh = sight.t == frame.timestamp and sight.age(now) <= follower.cfg.fresh
            if result.grasp is not None:
                last_grasp = int(result.grasp)
            active_g = last_grasp if last_grasp is not None else (0 if len(follower.bank) else None)
            goal = (sight.T @ follower.bank.rel[active_g]) if (fresh and active_g is not None) else None
            jaw_draw = float(follower.bank.jaw[active_g]) if (fresh and active_g is not None) else None
            tinfo = getattr(follower, "tracker_info", {}) or {}
            msg = dict(index=i, elapsed_s=now-started, phase=result.phase, reason=result.reason,
                       fresh=bool(fresh), age_s=sight.age(now), shift_mm=shift.round(2).tolist(),
                       candidate_tcp=(sight.T @ follower.bank.rel[0]).tolist() if fresh else None,
                       grasp=None if result.grasp is None else int(result.grasp),
                       T_base_tcp=None if goal is None else goal.tolist(), timing_ms=result.ms,
                       tracker_info={k: round(float(v), 3) for k, v in tinfo.items() if isinstance(v, (int, float))})
            print(json.dumps(msg), file=log, flush=True)
            why_txt = result.reason or (follower.why if result.phase == "wait" else "") or ""
            if not fresh and tinfo:
                why_txt = (
                    f"{why_txt} [rms={tinfo.get('rms_mm', 0):.1f}mm m={tinfo.get('match', 0):.2f} "
                    f"sh={tinfo.get('share', 0):.2f} tex={tinfo.get('alike', 0):.2f} lean={tinfo.get('lean', 0):.1f}deg]"
                ).strip()
            text = f"{result.phase} {'seen' if fresh else 'unconfirmed'}  delta mm {np.rint(shift).astype(int)}"
            print(i, text, why_txt, flush=True)
            if not args.headless and draw(frame, goal, jaw_draw, text):
                break
            if result.phase == "break" and not args.headless and not args.demo:
                # Interactive camera preview: keep running and re-lock when object returns to reachable pose instead of quitting.
                follower.phase = "wait"
                follower.waited = 0.0
                follower.failed.clear()
                follower.asked.clear()
                follower.reason = None
                follower.tracker.void = False
                motion = follower.motion = follower.plan_.stop(state, now)
                continue
            if result.phase == "break" or (result.phase == "contact" and (args.headless or args.demo)):
                break
            if result.phase == "contact" and not args.headless and not args.demo:
                # Interactive camera preview: keep virtual arm parked at standoff without dropping locked grasp
                follower.phase = "wait"
                follower.waited = 0.0
                if follower.pre is not None:
                    q_stand = follower.pre.copy()
                    state = np.stack([q_stand, q_stand * 0, q_stand * 0])
                    motion = follower.motion = follower.plan_.stop(state, now)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="use repository fake RGB-D camera with target displacement")
    p.add_argument("--box", nargs=4, type=int, metavar=("X1","Y1","X2","Y2"))
    p.add_argument("--headless", action="store_true")
    p.add_argument("--frames", type=int, default=1500)
    p.add_argument("--out", type=Path, default=Path("runs")/f"preview-{time.time_ns()}.jsonl")
    args = p.parse_args()
    if args.headless and not (args.demo or args.box):
        p.error("--headless needs --box or --demo")
    if args.frames < 1:
        p.error("--frames must be positive")
    if args.demo:
        os.environ["SEMCON_REAL_CONFIG"] = str(Path(__file__).resolve().parent/"tests/fake_config.py")
    from run_real import C
    if any(getattr(C, k, None) is None for k in ("TABLE_Z", "Q_PHOTO", "T_BASE_FRONT")):
        p.error("Set SEMCON_REAL_CONFIG to the calibrated config.py")
    from semcon_components import reuse
    reuse.need(reuse.CONSPACE)
    from conspace.sim.sam_seg import Sam2Box
    from semcon_components.online_follow.masks import Sam2Weights, Sam2Track
    geo = reuse.taskgeo()
    weights = Sam2Weights()
    segment = Sam2Box(path=reuse.SAM2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print("Preview log", args.out, flush=True)
    cam = importlib.import_module(C.DRIVERS).Camera("front", C)
    try:
        run(args, C, cam, geo, segment, lambda rgb,mask: Sam2Track(weights,rgb,mask))
    finally:
        cam.close()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
