#!/usr/bin/env python3
"""Accelerated SemCon v3 + Gemini 3.8 Flash + Lookahead Constraint Compiler + Plan-Driven Tactile Spec.

100% isolated in /home/xchenkp/semcon_er2_v3 (read-only reuse of /home/xchenkp/conspace).
Key capabilities:
  1. LookaheadConstraintCompiler: backward-propagates next-beat (keep) enter/orient/line/turn/place
     constraints directly into TaskGeo's feasible hook & reach() joint feasibility check.
  2. TactileTargetSpec: selects tactile target_mode (precision_hold / anti_slip_carry / torque_hold /
     push_to_stop / press_to_threshold) + estimated tactile values from the plan, drives the low-level
     force controller, and audits measured vs expected tactile telemetry for Inspector & replanning.
  3. General geometric pose unlock: downward-tilted fingertip push pitch fan (0/25/45/65 deg) +
     robust core-body side grasps for horizontal cavity insertion.
  4. High-speed execution: single-pass 32x20 SAM 2.1, cached front TaskGeo, tiered top-12 reach,
     adaptive wrist look (forced on retries/cavities/articulated), direct Vertex AI pooled client.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as TF
from PIL import Image
from scipy.spatial import cKDTree

CONSPACE = Path("/home/xchenkp/conspace")
HERE = Path(__file__).resolve().parent
for p in (CONSPACE, CONSPACE / "scripts" / "semcon_v2", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from er2_client import ER2Client
from physical_monitor import check_obs_quality, evaluate_physical_beat
from geo_unlock import plan_tilted_tip_push
from lookahead_tactile import (
    audit_tactile_execution,
    compile_lookahead_constraints,
    compile_tactile_spec,
    generate_robust_side_grasps,
)

MAX_SEGS = 45


class FastEverything:
    """Single-pass SAM 2.1 grid segmenter: preprocesses RGB ONCE instead of 15x."""

    def __init__(self, sam_wrapper, nx: int = 32, ny: int = 20, batch_size: int = 64):
        self.proc = sam_wrapper.proc
        self.model = sam_wrapper.model
        self.dev = sam_wrapper.device
        self.nx = nx
        self.ny = ny
        self.batch_size = batch_size

    def __call__(self, rgb: np.ndarray) -> list[np.ndarray]:
        H, W = rgb.shape[:2]
        xs = (np.arange(self.nx) + 0.5) * W / self.nx
        ys = (np.arange(self.ny) + 0.5) * H / self.ny
        pts = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
        masks_list, scores_list = [], []
        with torch.inference_mode():
            first = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.dev)
            px = first["pixel_values"]
            _, _, ph, pw = px.shape
            emb = self.model.get_image_embeddings(px)
            pts_scaled = pts.copy()
            pts_scaled[:, 0] *= float(pw) / float(W)
            pts_scaled[:, 1] *= float(ph) / float(H)
            pts_t = torch.from_numpy(pts_scaled).to(self.dev)
            for i in range(0, len(pts_t), self.batch_size):
                chunk = pts_t[i : i + self.batch_size]
                n_c = len(chunk)
                ip = chunk.view(1, n_c, 1, 2)
                il = torch.ones((1, n_c, 1), dtype=torch.long, device=self.dev)
                o = self.model(
                    image_embeddings=emb,
                    input_points=ip,
                    input_labels=il,
                    multimask_output=True,
                )
                m = o.pred_masks[0].flatten(0, 1).float()
                s = o.iou_scores[0].flatten()
                stab = (m > 1).flatten(1).sum(1) / (m > -1).flatten(1).sum(1).clamp(min=1)
                area = (m > 0).flatten(1).float().mean(1)
                ok = (s > 0.75) & (stab > 0.85) & (area > 0.00015) & (area < 0.25)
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
                if all(inter[k, j] / (ar[k] + ar[j] - inter[k, j]) < 0.7 for j in kept):
                    kept.append(k)
            parts = {
                k for k in kept for j in kept
                if j != k and inter[k, j] > 0.9 * ar[k] and ar[j] < 4 * ar[k] and ar[j] > ar[k]
            }
            kept = [k for k in kept if k not in parts]
            kept = sorted(kept, key=lambda k: -float(ar[k]))[:MAX_SEGS]
            full = TF.interpolate(m[order][kept][:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0
        return [x.cpu().numpy() for x in full]


def patch_fast_executor(ex, *, top_k_reach: int = 12, adaptive_wrist: bool = True):
    """Patch v3 Executor with Lookahead Constraints, Tactile Target Spec, Pitch-Fan Push & Fast Caching."""
    from conspace.sim.contact_geometry import surface_normals
    from semcon.held import fps_points
    from semcon.perception import env_points_w, load_obs, target_points_w, to_world
    from semcon.v2.wrist import Look, clean_points, fuse, predict, viewpoints, voxel
    from semcon.v3.executor import Constraints, Held, LIFT_M, VFOV, VIEW_MIN, opening, where

    orig_usable = ex.usable
    orig_query = ex.query
    orig_end = ex.end
    ex._last_failed = False

    def tracked_end(ok, *ea, **ekw):
        ex._last_failed = not bool(ok)
        return orig_end(ok, *ea, **ekw)

    def unlocked_query(beat, views, limits, *, force_side: bool = False):
        lc = getattr(beat, "_lookahead", None)
        is_horiz_place = (
            (lc is not None and lc.prefer_side)
            or (beat.traj.get("kind") == "to_point" and abs(float(beat.traj["enter"][2])) < 0.75)
        )
        prefer_body_w = float(getattr(lc, "prefer_body_width_m", 0.0) or 0.0)
        enter_v = (
            lc.enter_vec if (lc is not None and lc.enter_vec is not None)
            else (beat.traj["enter"] if beat.traj.get("kind") == "to_point" else np.array([0.0, 1.0, 0.0]))
        )

        out, info = [], {}
        for name, o, region, obj in views:
            scene = clean_points(o)
            if beat.contact == "two_finger":
                use_td = not (is_horiz_place or force_side)
                c, inf = orig_query.grasp.plan(scene, o.T_t_cam, region, top_down=use_td, extra=limits)
                c_list = [
                    dict(T=np.asarray(x["T"], float), width=float(x["width"]), key=(-float(x["score"]),), src=x["source"])
                    for x in c
                ]
                info[name] = dict(n=len(c_list), reason=inf.get("reason"), rejections=inf.get("rejections"))
                out += [dict(x, view=name) for x in c_list]
            else:
                mid, tr = region.mean(0), beat.traj
                d = tr["d"] if tr["kind"] == "line" else np.cross(tr["axis"], mid - tr["through"])
                dn = float(np.linalg.norm(d))
                if dn < 1e-6:
                    c_list, inf = [], dict(reason="the axis goes through the region: pushing there does not turn it")
                else:
                    d = d / dn
                    if d[2] < -0.7:
                        c_list, inf = orig_query._tip(beat, o, scene, region, obj, limits)
                    elif np.linalg.norm(d[:2]) > 0.7:
                        v = o.T_t_cam[:3, 3] - mid
                        c_list, inf = plan_tilted_tip_push(
                            orig_query.tip, d, region, surface_normals(region, obj.mean(0)), scene, v / np.linalg.norm(v), limits
                        )
                    else:
                        c_list, inf = [], dict(reason="TaskGeo's fingertip contacts are for level or downward motions")
                info[name] = dict(n=len(c_list), reason=inf.get("reason"), rejections=inf.get("rejections"))
                out += [dict(x, view=name) for x in c_list]
        return sorted(out, key=lambda x: x["key"]), info

    def tiered_usable(beat, cands, obj, env, place):
        # Lookahead joint reachability: if beat0 is hold and beat1 (keep) has a destination/traj, check it jointly!
        lc = getattr(beat, "_lookahead", None)
        eff_place = place
        if eff_place is None and lc is not None and lc.joint_place is not None:
            eff_place = dict(lc.joint_place, env_pts_w=env)

        if len(cands) <= top_k_reach:
            return orig_usable(beat, cands, obj, env, eff_place)
        r1 = orig_usable(beat, cands[:top_k_reach], obj, env, eff_place)
        if r1.get("ok") and r1.get("selected"):
            if float(r1["selected"][0].get("share", 0.0)) >= 0.999:
                return r1
        r_all = orig_usable(beat, cands, obj, env, eff_place)
        if not r_all.get("ok") and eff_place is not place:
            # If joint lookahead place check rejected all grasps, fall back to beat0-only check
            return orig_usable(beat, cands, obj, env, place)
        return r_all

    def smart_look(beat, obs, cands, sel, obj_w_env, log, tag, *, force_wrist: bool = False):
        t0 = time.time()
        lc = getattr(beat, "_lookahead", None)
        if (
            adaptive_wrist
            and not force_wrist
            and not getattr(ex, "_last_failed", False)
            and not (lc is not None and lc.prefer_side)
            and sel.get("ok")
            and sel.get("selected")
        ):
            best_s = sel["selected"][0]
            best_c = cands[best_s["i"]]
            score = -float(best_c["key"][0]) if len(best_c["key"]) == 1 else -float(best_c["key"][-1])
            n_reg = len(beat.region) if beat.region is not None else len(beat.obj)
            is_cavity_or_artic = (
                beat.traj.get("kind") in ("line", "turn")
                or (beat.traj.get("kind") == "to_point" and abs(float(beat.traj["enter"][2])) < 0.75)
            )
            if (
                not is_cavity_or_artic
                and float(best_s.get("share", 0.0)) >= 0.999
                and score >= 2.8
                and n_reg >= 600
                and len(sel["selected"]) >= 2
            ):
                log["look"] = dict(
                    ok=False,
                    skipped=True,
                    why=f"fast_skip_front_ok(score={score:.2f},n_reg={n_reg},n_sel={len(sel['selected'])})",
                    wrist_s=0.0,
                )
                return None

        order = [np.asarray(s["T_con"], float) for s in sel["selected"][:2]] or [
            np.asarray(ex.up(c["T"]), float) for c in cands[:2]
        ]
        reg_center = beat.region.mean(0)
        size = float(np.max(np.linalg.norm(beat.region - reg_center, axis=1)))
        dist = max(VIEW_MIN, 1.2 * size / math.tan(VFOV / 2))
        views = [
            dict(name=f"approach{k}", eye=(T[:3, 3] - dist * T[:3, 2]).tolist(), look=T[:3, 3].tolist())
            for k, T in enumerate(order)
        ]
        try:
            d_app = order[0][:3, 2] if order else np.array([0.0, 0.0, -1.0])
            d_front = reg_center - obs.T_t_cam[:3, 3]
            d_front = d_front / max(float(np.linalg.norm(d_front)), 1e-6)
            scene_t = obs.Pw[obs.valid]
            if len(scene_t) > 3000:
                scene_t = scene_t[:: len(scene_t) // 3000]
            cand_vp = viewpoints(reg_center, d_app, cavity=(beat.traj.get("kind") != "to_point"))
            scored_vp = sorted(
                cand_vp,
                key=lambda v: predict(v, beat.region, scene_t, d_app, d_front),
                reverse=True,
            )
            for j, vp in enumerate(scored_vp[:2]):
                views.append(dict(
                    name=f"zbuf{j}_{vp['name']}",
                    eye=(np.asarray(vp["eye"]) + [0, 0, ex.tz]).tolist(),
                    look=(np.asarray(vp["look"]) + [0, 0, ex.tz]).tolist(),
                ))
        except Exception:
            pass

        r = ex.call(cmd="wrist_look", views=views, env_pts_w=obj_w_env, tag=f"{tag}_look")
        log["look"] = dict(
            ok=r.get("ok"),
            distance_m=round(dist, 3),
            view=r.get("name"),
            why=r.get("why"),
            wrist_s=round(time.time() - t0, 2),
        )
        if not r.get("ok"):
            return None
        o = load_obs(r, ex.tz)
        own, why = ex.same(o, beat.obj)
        if own is None:
            log["look"]["object"] = why
            return Look("target", r["name"], o, {}, reg_center), None, None
        uses = cKDTree(beat.obj).query(own)[1]
        part = (
            own[cKDTree(beat.region).query(beat.obj[uses])[0] < 1e-6]
            if len(beat.region) < len(beat.obj)
            else own
        )
        log["look"].update(
            n_object=len(own),
            n_region=len(part),
            new_surface=round(float((cKDTree(beat.obj).query(own)[0] > 0.004).mean()), 2),
            wrist_s=round(time.time() - t0, 2),
        )
        return Look("target", r["name"], o, {}, reg_center), part, own

    def fast_contact(beat, obs, place, env, log, tag):
        live = bool(getattr(ex, "online_follow", False) and beat.contact == "two_finger")
        if not live:
            return contact_body(beat, obs, place, env, log, tag, False)
        from semcon_components.online_follow.hardware import start_from_obs
        from semcon_components.online_follow.recovery import Reacquired, fresh_beat
        start_from_obs(ex, beat, obs)
        try:
            try:
                return contact_body(beat, obs, place, env, log, tag, True)
            except Reacquired as change:
                cap = change.result
                log["reacquisition"] = dict(cap, previous={k: log.pop(k) for k in ("chosen", "front", "perf")})
                obs = load_obs(cap, ex.tz)
                beat = fresh_beat(beat, obs, cap["npz"])
                log["query"] = dict(n_object=len(beat.obj), n_region=len(beat.region))
                env = env_points_w(obs, exclude_t=beat.obj, focus_xy_t=None if place is None else beat.traj["point"][:2])
                if place is not None:
                    place = dict(place, env_pts_w=env)
                return contact_body(beat, obs, place, env, log, tag, True, recovered=True)
        finally:
            ex.call(cmd="follow_stop")

    def contact_body(beat, obs, place, env, log, tag, live, recovered=False):
        lim = Constraints(beat)
        t_tg0 = time.time()
        cands_front, info_front = ex.query(beat, [("front", obs, beat.region, beat.obj)], lim)
        tg_s = time.time() - t_tg0
        tgt = target_points_w(obs, beat.obj)
        t_r0 = time.time()
        sel = tiered_usable(beat, cands_front, beat.obj, env, place) if cands_front else dict(ok=False, selected=[], reasons={})
        reach_s = time.time() - t_r0
        log["front"] = dict(taskgeo=info_front, usable=dict(reasons=sel["reasons"], n=len(sel["selected"])))

        cands, info = cands_front, dict(info_front)
        obj = beat.obj
        if cands_front and not live:
            lk = smart_look(beat, obs, cands_front, sel, env + tgt, log, tag)
            if lk is not None:
                f = fuse(obs, [lk[0]])
                obj = beat.obj if lk[2] is None else voxel(np.vstack([beat.obj, lk[2]]), 0.002)
                env = env_points_w(f, exclude_t=obj, focus_xy_t=None if place is None else beat.traj["point"][:2])
                if place is not None:
                    place["env_pts_w"] = env
                tgt = target_points_w(f, obj)
                if lk[1] is not None and len(lk[1]) >= 20:
                    t_tg1 = time.time()
                    cands_w, info_w = ex.query(beat, [("wrist", lk[0].obs, lk[1], lk[2])], lim)
                    tg_s += time.time() - t_tg1
                    info.update(info_w)
                    cands = sorted(cands_front + cands_w, key=lambda x: x["key"])
                    t_r1 = time.time()
                    sel = tiered_usable(beat, cands, obj, env, place) if cands else dict(ok=False, selected=[], reasons={})
                    reach_s += time.time() - t_r1
                    log["both"] = dict(taskgeo=info, usable=dict(reasons=sel["reasons"], n=len(sel["selected"])))

        if not sel["ok"] and beat.contact == "two_finger":
            cands_s, info_s = ex.query(beat, [("front", obs, beat.region, obj)], lim, force_side=True)
            if cands_s:
                sel_s = tiered_usable(beat, cands_s, obj, env, place)
                if sel_s.get("ok"):
                    cands, info, sel = cands_s, info_s, sel_s

        log["perf"] = dict(taskgeo_s=round(tg_s, 2), reach_s=round(reach_s, 2))
        n_by = ", ".join(f"{k} view {v['n']}" for k, v in info.items())
        said = f"TaskGeo proposed {len(cands)} contacts ({n_by})"
        if lim.rejected:
            said += f"; your constraints ruled out {sum(lim.rejected.values())} ({lim.rejected.most_common(1)[0][0]})"
        if recovered and (not cands or not sel["ok"]):
            raise RuntimeError(f"reacquired but no usable grasp: {said}")
        if not cands:
            why = "; ".join(str(v["reason"] or v["rejections"]) for v in info.values() if v["reason"] or v["rejections"])
            return ex.end(False, f"{said}: no contact. {why}", None, log, env, tag, moved=False)
        if not sel["ok"]:
            return ex.end(
                False,
                f"{said}, the arm can use none of them: "
                + "; ".join(f"{k} ({v}x)" for k, v in sel["reasons"].items())
                + where(sel, obs.dirs),
                None, log, env, tag, moved=False,
            )
        for s in sel["selected"]:
            pp = ex.call(
                cmd="plan_path",
                q_goal=s["q_pre"],
                open_w=opening(beat, cands[s["i"]]),
                env_pts_w=env + tgt,
                col_tol_mm=3.0,
            )
            if pp["ok"]:
                break
        else:
            if recovered:
                raise RuntimeError("reacquired but no free approach path")
            return ex.end(False, said + "; the arm finds no free path to the ones it could reach", None, log, env, tag, moved=False)

        c = cands[s["i"]]
        log["chosen"] = dict(
            rank=s["i"], of=len(cands), view=c["view"], source=c["src"], share=s["share"],
            T=np.round(s["T_con"], 3).tolist(),
        )
        z = np.asarray(s["T_con"])[:3, 2]
        D = obs.dirs
        said += f"; used number {s['i'] + 1} in its order ({c['view']} view), hand pointing " \
                f"[{z @ D['right']:.1f}, {z @ D['forward']:.1f}, {z[2]:.1f}]"
        if s["share"] < 0.999:
            said += f"; from no contact can the arm do the whole trajectory, from this one {100 * s['share']:.0f}%"
        # Recovery checks the jaw sweep against the live cloud in the worker.
        opened = dict(ok=True) if recovered else ex.call(cmd="open_gripper", width_m=opening(beat, c))
        if live and not opened.get("ok"):
            if opened.get("event")=="dry_run":
                ex.call(cmd="follow_stop")
                return ex.end(False, "online dry run: planned only", None, log, env, tag, moved=False)
            raise RuntimeError("gripper did not open")

        tspec = getattr(beat, "_tactile_spec", None)
        grasp = beat.contact == "two_finger"
        approach_stop_n = float(tspec.stop_force_n) if tspec is not None else (8.0 if grasp else 1.5)
        if live:
            from semcon_components.online_follow.hardware import approach
            follow = approach(ex, beat, s, pp["path"], env, obj, c["width"], opening(beat,c), approach_stop_n)
            log["online_follow"] = follow
            D = np.asarray(follow["delta"])
            obj = (to_world(obj,ex.tz) @ D[:3,:3].T + D[:3,3]) - [0,0,ex.tz]
            log["chosen"]["T"] = follow["goal"]
        else:
            for req in (
                dict(cmd="exec_path", path=pp["path"], seconds=max(0.8, 0.4 * len(pp["path"]))),
                dict(cmd="move_linear", T=s["T_con"], seconds=0.6, stop_force_n=approach_stop_n),
            ):
                r = ex.call(**req)
                if not r.get("ok", True):
                    log["blocked"] = r
                    ex.call(cmd="leave")
                    return ex.end(False, f"{said}; {r.get('detail')} on the way to it", None, log, env, tag)

        T = np.asarray(ex.call(cmd="state_public")["tcp"], float)
        pts = (to_world(obj, ex.tz) - T[:3, 3]) @ T[:3, :3]
        held = Held(beat.name, fps_points(pts[:: max(1, len(pts) // 3000)], 300), beat.touch["friction"])
        if grasp:
            g = follow["squeeze"] if live else ex.call(cmd="squeeze", f_target=beat.touch["grip_n"], f_cap=beat.touch["max_n"])
            log["squeeze"] = g
            said += f"; closed: pads feel {g['pads_n'][0]} and {g['pads_n'][1]} N, opening {g['width_mm']} mm" + (
                f" (you expected {beat.touch['width_mm']})" if beat.touch.get("width_mm") is not None else ""
            )
            if not g["ok"]:
                ex.call(cmd="leave")
                return ex.end(False, f"{said}; not held: {g['why']}", None, log, env, tag)
            if beat.traj["kind"] == "to_point":
                l = ex.call(cmd="lift_off", up_m=LIFT_M, mu=beat.touch["friction"])
                log["lift"] = l
                said += f"; lifted: carries {l['feel']['load_n']} N" + (
                    f" (you expected {beat.touch['load_n']})" if beat.touch.get("load_n") is not None else ""
                ) + f", grip {l['grip_n']} N"
                if not l["ok"]:
                    ex.call(cmd="leave")
                    return ex.end(False, f"{said}; {l['why']}", None, log, env, tag)
                return ex.move_held(beat, held, place, env, log, tag, said + "; ")
        return ex.trajectory(beat, held if grasp else None, env, log, tag, said + "; ")

    ex.query = unlocked_query
    ex.usable = tiered_usable
    ex.look = smart_look
    ex.end = tracked_end
    ex.contact = fast_contact
    return ex



def _active_wrist_reobserve(sim, obs, table_z: float, uv: list[int] | None, out_dir: Path, tag: str) -> Path | None:
    """Physically move the robot wrist camera to take a close-up inspection frame of pixel uv."""
    from semcon.perception import env_points_w, load_obs

    H, W = obs.rgb.shape[:2]
    if uv is not None and len(uv) == 2:
        u = int(max(4, min(W - 5, int(uv[0]))))
        v = int(max(4, min(H - 5, int(uv[1]))))
    else:
        u, v = W // 2, H // 2
    patch_v = obs.valid[max(0, v - 6):min(H, v + 7), max(0, u - 6):min(W, u + 7)]
    patch_p = obs.Pw[max(0, v - 6):min(H, v + 7), max(0, u - 6):min(W, u + 7)]
    pts = patch_p[patch_v]
    if len(pts) < 3:
        return None
    target_t = np.median(pts, axis=0)
    target_w = target_t + np.array([0.0, 0.0, float(table_z)])
    cam_w = obs.T_t_cam[:3, 3] + np.array([0.0, 0.0, float(table_z)])
    ray = cam_w - target_w
    rn = float(np.linalg.norm(ray))
    ray = ray / max(rn, 1e-6)
    views = []
    for k, (dist, dz) in enumerate(((0.24, 0.16), (0.28, 0.22), (0.22, 0.10), (0.30, 0.26))):
        eye = target_w + dist * ray
        eye[2] = max(float(table_z) + 0.14, target_w[2] + dz)
        views.append(dict(name=f"reobs_{k}", eye=eye.tolist(), look=target_w.tolist()))
    env = env_points_w(obs, exclude_t=np.zeros((0, 3)))
    r = sim.call(dict(cmd="wrist_look", views=views, env_pts_w=env, tag=tag))
    if not r.get("ok"):
        return None
    o = load_obs(r, table_z)
    out_p = out_dir / f"{tag}.jpg"
    Image.fromarray(o.rgb).save(out_p, quality=92)
    return out_p

def run_lookahead_tactile_episode(sim, ex, sam, everything, draw, ask, instruction, table_z, out_dir, budget):
    """Episode loop with Objective Active Observation + Continuous Physical Monitor gating DeepSeek Inspector."""
    from semcon.perception import load_obs
    from semcon.v3.brain import BRAIN_SYSTEM, BeatError, INSPECT_SYSTEM, Result, Scene, compile_beat, parse_json, plain

    def picture(n: int):
        o = load_obs(sim.call(dict(cmd="capture", tag=f"s{n:02d}")), table_z)
        p = out_dir / f"s{n:02d}.jpg"
        Image.fromarray(o.rgb).save(p, quality=92)
        return o, p

    res = Result(instruction)
    history, findings = [], []
    held, note, bad, n, scene, close, n_reobs, final_checks, last_uv = None, "", 0, 0, None, None, 0, 0, None
    obs, pic = picture(0)
    pic0 = pic

    # Objective Active Observation at Step 0: if initial view is blurred/foggy/dark/sparse, take wrist close-up first!
    q0 = check_obs_quality(obs)
    if q0["unreliable"]:
        cp0 = _active_wrist_reobserve(sim, obs, table_z, None, out_dir, "reobs_init")
        n_reobs += 1
        if cp0 is not None:
            close = cp0
            history.append(f"Initial observation quality degraded ({', '.join(q0['reasons'])}); wrist close-up photo captured.")

    while True:
        if res.n_beats >= budget.max_beats or res.n_brain_calls >= budget.max_brain_calls or bad >= 3:
            res.stop_reason = "three unusable answers in a row" if bad >= 3 else "budget"
            break
        if scene is None:
            masks = everything(obs.rgb)
            sp = out_dir / f"s{n:02d}_seg.jpg"
            draw(obs.rgb, masks).save(sp, quality=92)
            scene = Scene(obs, masks, sam)

        t = (
            f"The task: {instruction}\nPicture size: {obs.rgb.shape[1]} x {obs.rgb.shape[0]} pixels\n"
            f"In the hand: {held.name if held else 'nothing'}\n"
        )
        t += "History:\n" + "\n".join(f"{k + 1}. {h}" for k, h in enumerate(history)) if history else "History: nothing done yet."
        t += f"\nYour last answer could not be carried out: {note}" if note else ""
        t0 = time.time()
        a = ask("brain", BRAIN_SYSTEM, t, [pic, sp] + ([close] if close else []))
        res.n_brain_calls += 1
        plan = parse_json(a.get("text", ""))
        step = dict(
            n=n, plan=plan, raw=None if plan else a.get("text"), usd=a.get("usd"),
            brain_s=round(time.time() - t0, 1), held=held.name if held else None,
        )
        res.steps.append(step)
        if plan is None:
            note, bad = "it was not valid JSON", bad + 1
            continue
        beats = plan.get("beats") or []

        # Final done sign-off gate: run ONE strict DeepSeek Inspector verification before exiting!
        if plan.get("task_status") == "done" or not beats:
            if res.n_beats > 0 and final_checks < 2 and held is None:
                final_checks += 1
                verify_close = close
                oq = check_obs_quality(obs)
                if (oq["unreliable"] or verify_close is None) and n_reobs < 3:
                    cp = _active_wrist_reobserve(sim, obs, table_z, last_uv, out_dir, f"reobs_done_{final_checks}")
                    n_reobs += 1
                    step["active_reobs"] = dict(trigger="final_verify", obs_quality=oq, ok=cp is not None)
                    if cp is not None:
                        verify_close = cp
                        close = cp
                q_done = (
                    f"The task: {instruction}\nThe planner believes the entire task is now complete.\n"
                    f"Compare the initial image (before) and the current image (after"
                    + (" + close-up" if verify_close else "")
                    + ").\n"
                    f"History so far:\n" + "\n".join(history[-4:]) + "\n"
                    f"In the hand now: nothing\nVerify strictly whether ALL task goals are truly satisfied."
                )
                v_done = parse_json(
                    ask("inspector", INSPECT_SYSTEM, q_done, [pic0, pic] + ([verify_close] if verify_close else [])).get("text", "")
                ) or dict(reached=True, seen="", task_done=True)
                step["final_verdict"] = v_done
                if not v_done.get("task_done"):
                    findings = [str(x) for x in v_done.get("open_findings") or []]
                    msg = f"Final verification rejected done: {v_done.get('seen', '')}"
                    if v_done.get("problem"):
                        msg += f" Problem: {v_done['problem']}"
                    history.append(msg)
                    step["history"] = list(history)
                    note, bad = "", 0
                    continue
            res.declared_done, res.stop_reason = True, "verified done"
            break

        try:
            beat0 = compile_beat(beats[0], scene, held)
        except (BeatError, AttributeError, TypeError, KeyError) as e:
            note, bad = str(e), bad + 1
            step["compile_error"] = note
            continue

        beat1 = None
        if len(beats) >= 2 and isinstance(beats[1], dict) and (beats[1].get("query") or {}).get("contact") == "keep":
            try:
                class _ProxyHeld:
                    name = beat0.name
                    def now(self, _obs):
                        return beat0.obj
                beat1 = compile_beat(beats[1], scene, _ProxyHeld())
            except Exception:
                beat1 = None

        lc = compile_lookahead_constraints(beat0, beat1, table_z=table_z)
        if lc.extra_keep_clear:
            beat0.stay_off = list(beat0.stay_off) + lc.extra_keep_clear
        beat0._lookahead = lc

        tspec = compile_tactile_spec(beat0, beat1, prefer_side=lc.prefer_side)
        beat0.touch["grip_n"] = tspec.grip_n_target
        beat0.touch["max_n"] = tspec.grip_n_cap
        beat0._tactile_spec = tspec
        step["lookahead_constraints"] = lc.notes
        step["tactile_plan"] = tspec.to_dict()

        note, bad = "", 0
        tr0 = (beats[0].get("trajectory") or {})
        if isinstance(tr0.get("point"), list) and len(tr0["point"]) == 2:
            last_uv = tr0["point"]
        sim.call(dict(cmd="set_caption", caption=f"beat {res.n_beats + 1} [{tspec.target_mode}]: {beat0.text[:75]}"))
        obs_before = obs
        r = ex.run(beat0, obs, held, tag=f"{n:02d}")
        res.n_beats += 1
        held, n, scene, before = r.held, n + 1, None, pic
        step.update(exec_log=plain(r.log), outcome=dict(ok=r.ok, kind="success" if r.ok else "failed", detail=r.text))

        taudit = audit_tactile_execution(tspec, r.log, r.ok)
        step["tactile_audit"] = taudit

        obs, pic = picture(n)
        close = r.close_up or close

        # Continuous Physical Monitor (<5ms, 0 tokens): decide whether VLM Inspector is needed!
        pm = evaluate_physical_beat(
            exec_ok=r.ok,
            exec_log=plain(r.log),
            tactile_audit=taudit,
            obs_before=obs_before,
            obs_after=obs,
        )
        oq = check_obs_quality(obs)
        step["physical_monitor"] = pm
        step["obs_quality"] = oq

        line = f"{beat0.text} [tactile={tspec.target_mode}] -> {'carried out' if r.ok else 'NOT carried out'}: {r.text}"
        if taudit["warnings"]:
            line += " | TACTILE_AUDIT: " + "; ".join(taudit["warnings"])

        # Gate VLM Inspector: ONLY call when physical monitor flags anomaly OR observation quality is unreliable!
        need_inspector = bool(r.touched)  # shadow-audit physical_monitor; always call DeepSeek Inspector to measure exact error taxonomy
        if need_inspector:
            insp_close = r.close_up
            if (oq["unreliable"] or insp_close is None) and n_reobs < 3 and held is None:
                cp = _active_wrist_reobserve(sim, obs, table_z, last_uv, out_dir, f"reobs_anom_{n:02d}")
                n_reobs += 1
                step["active_reobs"] = dict(trigger="anomaly_or_unreliable", reasons=pm["reasons"] + oq["reasons"], ok=cp is not None)
                if cp is not None:
                    insp_close = cp
                    close = cp

            tactile_note = (
                f"\nTactile target mode: {tspec.target_mode} (expected stop: {tspec.expected_stop_event})"
                + (f"\nPhysical monitor flags: {', '.join(pm['reasons'])}" if pm["reasons"] else "")
                + (f"\nTactile audit warning: {'; '.join(taudit['warnings'])}" if taudit["warnings"] else "")
            )
            q = (
                f"The task: {instruction}\nThe action: {beat0.text}\nIts purpose: {beats[0].get('why')}\n"
                f"Expected: {beats[0].get('expect')}\nMeasured: {'carried out' if r.ok else 'not carried out'}: {r.text}"
                f"{tactile_note}\n"
                f"In the hand now: {held.name if held else 'nothing'}\nYour open findings so far: "
                f"{'; '.join(findings) or 'none'}"
            )
            v = parse_json(
                ask("inspector", INSPECT_SYSTEM, q, [before, pic] + ([insp_close] if insp_close else [])).get("text", "")
            ) or dict(reached=None, seen="(no usable answer)", task_done=False)
            step["verdict"] = v
            findings = [str(x) for x in v.get("open_findings") or []]
            line += f" | inspector: {'reached' if v.get('reached') else 'NOT reached'}. {v.get('seen', '')}"
            if v.get("moved_by_mistake"):
                line += f" Moved by mistake: {', '.join(map(str, v['moved_by_mistake']))}."
            if v.get("problem"):
                line += f" Problem: {v['problem']}"
            history.append(line)
            step["history"] = list(history)
            if v.get("task_done") and held is None:
                res.declared_done, res.stop_reason = True, "inspector says done"
                break
        else:
            step["inspector_skipped"] = True
            line += f" | monitor: physically clean (depth_chg={pm['depth_changed_frac']:.4f}, inspector skipped)"
            history.append(line)
            step["history"] = list(history)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_root", default="/home/xchenkp/semcon_er2_v3/runs")
    ap.add_argument("--tasks", nargs="+", required=True, help="suite:task_id[:init_id]")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--brain_model", default="gemini-3.8-flash")
    ap.add_argument("--inspector_model", default="gemini-3.8-flash")
    ap.add_argument("--libero_plus", action="store_true", default=False)
    ap.add_argument("--libero_pro2", action="store_true", default=False)
    ap.add_argument("--video_first_n", type=int, default=999)
    ap.add_argument("--adaptive_wrist", action="store_true", default=True)
    ap.add_argument("--always_wrist", action="store_true", default=False)
    ap.add_argument("--top_k_reach", type=int, default=12)
    ap.add_argument("--max_beats", type=int, default=8)
    ap.add_argument("--max_brain_calls", type=int, default=14)
    args = ap.parse_args()

    if args.libero_plus:
        os.environ["MAGICK_HOME"] = "/home/xchenkp/semcon_er2_v3/magick_prefix"
        os.environ["LD_LIBRARY_PATH"] = (
            "/home/xchenkp/semcon_er2_v3/magick_prefix/lib:" + os.environ.get("LD_LIBRARY_PATH", "")
        )
        os.environ["LIBERO_CONFIG_PATH"] = "/home/xchenkp/semcon_er2_v3/libero_plus_cfg"

    from semcon.scoring import score_episode
    from semcon.stack import load_models, open_task
    from semcon.v3.brain import Budget, check_prompts
    from semcon.v3.executor import Executor
    import live_eval as LE
    from which_one import draw

    assert not check_prompts(), f"task words in prompts: {check_prompts()}"
    out = Path(args.out_root) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    fpath = out / "episodes.jsonl"
    flock = threading.Lock()

    done = set()
    if fpath.exists():
        for line in fpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" not in r:
                done.add((r["suite"], int(r["task_id"]), int(r["init_id"])))

    jobs = []
    for idx_j, spec in enumerate(args.tasks):
        parts = spec.split(":")
        s = parts[0]
        t = int(parts[1])
        i = int(parts[2]) if len(parts) >= 3 else 0
        if (s, t, i) not in done:
            jobs.append((idx_j, s, t, i))

    worker_path = (HERE / "worker_libero_pro2.py") if args.libero_pro2 else ((HERE / "worker_libero_plus.py") if args.libero_plus else (HERE / "worker_std_v3.py"))
    cam_mode = "native"

    print(
        f"[LT-V3] tag={args.tag} jobs={len(jobs)} (done={len(done)}) workers={args.workers} "
        f"model={args.brain_model} libero_plus={args.libero_plus} top_k_reach={args.top_k_reach}",
        flush=True,
    )

    models = load_models()
    sam = models["grounder"].sam
    fast_ev = FastEverything(sam, nx=32, ny=20)
    sam_l = LE.Locked(sam, "mask")
    tg_l = LE.Locked(models["taskgeo"], "plan")
    tip_l = LE.Locked(models["tip"], "plan")

    def everything(rgb):
        with LE.LOCK:
            return fast_ev(rgb)

    client = ER2Client(brain_model=args.brain_model, inspector_model=args.inspector_model, timeout_s=60.0)

    def one(job):
        idx_j, s, t, i = job
        d = out / f"{s}_t{t:04d}" / f"init{i:02d}"
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        sim = None
        rec_vid = idx_j < args.video_first_n
        row: dict[str, Any] = dict(suite=s, task_id=t, init_id=i, video=rec_vid)
        call_log: list[dict[str, Any]] = []
        sam_times: list[float] = []

        def tracked_everything(rgb):
            ts = time.time()
            m = everything(rgb)
            sam_times.append(round(time.time() - ts, 2))
            return m

        def tracked_ask(kind, system, text, images):
            res_a = client.ask(kind, system, text, images)
            call_log.append({
                "kind": kind,
                "elapsed_s": res_a.get("elapsed_s"),
                "replan": res_a.get("replan"),
                "thinking": res_a.get("thinking_level"),
                "usage": res_a.get("usage"),
                "error": res_a.get("error"),
            })
            return res_a

        try:
            t_init0 = time.time()
            with LE.START:
                sim, info = open_task(
                    "deploy", s, t, i, d,
                    record_video=rec_vid,
                    cam_mode=cam_mode,
                    worker=worker_path,
                )
            init_s = round(time.time() - t_init0, 2)
            ex = Executor(sim, sam_l, tg_l, tip_l, info["table_z"], d)
            patch_fast_executor(ex, top_k_reach=args.top_k_reach, adaptive_wrist=(not args.always_wrist))
            bud = Budget(max_beats=args.max_beats, max_brain_calls=args.max_brain_calls)
            res = run_lookahead_tactile_episode(
                sim, ex, sam_l, tracked_everything, draw, tracked_ask, info["language"], info["table_z"], d, bud
            )
            if rec_vid:
                sim.call(dict(cmd="save_video", filename="video.mp4"))
            sim.finalize()
            res.score = score_episode(sim)
            e = res.to_dict()
            brain_calls = [c for c in call_log if c["kind"] == "brain"]
            insp_calls = [c for c in call_log if c["kind"] == "inspector"]
            tmodes = [st.get("tactile_plan", {}).get("target_mode") for st in res.steps if st.get("tactile_plan")]
            timing = {
                "total_s": round(time.time() - t0, 1),
                "init_s": init_s,
                "sam_total_s": round(sum(sam_times), 2),
                "sam_avg_s": round(sum(sam_times) / max(1, len(sam_times)), 2),
                "brain_total_s": round(sum(c["elapsed_s"] or 0 for c in brain_calls), 2),
                "brain_avg_s": round(sum(c["elapsed_s"] or 0 for c in brain_calls) / max(1, len(brain_calls)), 2),
                "insp_total_s": round(sum(c["elapsed_s"] or 0 for c in insp_calls), 2),
                "insp_avg_s": round(sum(c["elapsed_s"] or 0 for c in insp_calls) / max(1, len(insp_calls)), 2),
                "n_replan": sum(1 for c in brain_calls if c.get("replan")),
                "tokens_in": sum((c.get("usage") or {}).get("in", 0) for c in call_log),
                "tokens_out": sum((c.get("usage") or {}).get("out", 0) for c in call_log),
                "tokens_th": sum((c.get("usage") or {}).get("thoughts", 0) for c in call_log),
                "tokens_cache_hit": sum((c.get("usage") or {}).get("cache_hit", 0) for c in call_log),
                "insp_calls": len(insp_calls),
                "insp_skipped": sum(1 for st in res.steps if st.get("inspector_skipped")),
                "active_reobs": sum(1 for st in res.steps if st.get("active_reobs")),
            }
            e.update(row, sim_calls=dict(sim.calls), timing=timing, tactile_modes=tmodes, api_calls=call_log, total_s=timing["total_s"])
            (d / "episode.json").write_text(json.dumps(e, indent=1, default=str), encoding="utf-8")
            row.update(
                task=info["language"],
                task_name=info.get("task_name"),
                official=bool(res.score["success_sim"]),
                success=bool(res.score["success"]),
                progress=res.score["progress"],
                crush=res.score["crush"],
                stop=res.stop_reason,
                done=res.declared_done,
                beats=res.n_beats,
                calls=res.n_brain_calls,
                tactile_modes=tmodes,
                timing=timing,
            )
        except Exception as x:
            row.update(
                official=False,
                success=False,
                error=f"{type(x).__name__}: {x}"[:600],
                trace=traceback.format_exc()[-1800:],
            )
        finally:
            if sim is not None:
                sim.close()

        with flock, fpath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")
        tm = row.get("timing") or {}
        print(
            f"[LT-V3] {s}:{t} i{i} | official={row['official']} strict={row['success']} "
            f"prog={row.get('progress')} beats={row.get('beats')} total={tm.get('total_s')}s "
            f"tmodes={row.get('tactile_modes')} stop={row.get('stop')} {row.get('error') or ''}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, jobs))
    print("[LT-V3] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
