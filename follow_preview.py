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


def draw(frame, goal, text):
    image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    if goal is not None:
        T = np.linalg.inv(frame.T_base_cam) @ goal
        if T[2, 3] > .05:
            cv2.drawFrameAxes(image, frame.K, np.zeros(5), cv2.Rodrigues(T[:3,:3])[0], T[:3,3], .04, 2)
    cv2.putText(image, "PREVIEW ONLY  "+text, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, .8, (0,255,255), 2)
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

    def read():
        stamp = time.monotonic()  # lower bound under the Camera.read_rgbd contract
        rgb, depth = cam.read_rgbd()
        if args.demo:  # synthetic scene is frozen during CPU rendering
            stamp = time.monotonic()
        rgb, depth = np.asarray(rgb).copy(), np.asarray(depth, np.float32).copy()
        if rgb.dtype != np.uint8 or rgb.shape != depth.shape+(3,) or depth.ndim != 2:
            raise ValueError("Expected RGB uint8 and registered depth in metres")
        depth[~np.isfinite(depth) | (depth <= 0)] = 0
        return Frame(rgb, depth, K, base, stamp)

    first = read()
    roi = box_for(first.rgb, args)
    mask, score = segment.mask(first.rgb, roi)
    if (mask & (first.depth > 0)).sum() < 50:
        raise ValueError("Target has too few valid depth pixels")
    follower, info = begin(robot, geo, masks, first, mask, plane_z=float(cfg.TABLE_Z))
    print("Initial mask", round(score,3), "proposals", info, flush=True)
    if follower is None:
        raise RuntimeError("No grasp survived the first observation")
    start_pose = follower.tracker.sight.T.copy()
    print("PREVIEW READY. Virtual arm only. Move the target now.", flush=True)
    motion, started = None, time.monotonic()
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
            goal = None
            if fresh and result.grasp is not None and result.phase in ("follow", "go_in", "contact"):
                goal = sight.T @ follower.bank.rel[result.grasp]
            msg = dict(index=i, elapsed_s=now-started, phase=result.phase, reason=result.reason,
                       fresh=bool(fresh), age_s=sight.age(now), shift_mm=shift.round(2).tolist(),
                       candidate_tcp=(sight.T @ follower.bank.rel[0]).tolist() if fresh else None,
                       grasp=None if result.grasp is None else int(result.grasp),
                       T_base_tcp=None if goal is None else goal.tolist(), timing_ms=result.ms)
            print(json.dumps(msg), file=log, flush=True)
            text = f"{result.phase} {'seen' if fresh else 'unconfirmed'}  delta mm {np.rint(shift).astype(int)}"
            print(i, text, result.reason or "", flush=True)
            if not args.headless and draw(frame, goal, text):
                break
            if result.phase in ("break", "contact"):
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="use repository fake RGB-D camera with target displacement")
    p.add_argument("--box", nargs=4, type=int, metavar=("X1","Y1","X2","Y2"))
    p.add_argument("--headless", action="store_true")
    p.add_argument("--frames", type=int, default=300)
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
