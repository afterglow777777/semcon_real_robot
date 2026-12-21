"""Carries out one beat. Who decides what:

  contact       TaskGeo. The query is the object, the region and the motion the brain asked for; candidates are used in
                TaskGeo's own order. Code only removes what is impossible: the brain's two constraints, no joint solution,
                a collision, or a pose from which the requested trajectory cannot be carried out.
  wrist view    the hand looks along the approach of TaskGeo's best usable contact, TaskGeo is asked again with that picture
                (each view on its own cloud and camera, TaskGeo's scores decide between them).
  place, trajectory, forces, letting go     the brain's numbers.

When nothing is left the beat fails and says why. There is no second way of making a contact.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from semcon.constraints import KeepClear
from semcon.held import fps_points
from semcon.perception import Grounder, env_points_w, load_obs, project_points, target_points_w, to_world
from semcon.v2.wrist import Look, clean_points, fuse, voxel
from semcon.v3.brain import Beat

BACK_M = dict(two_finger=0.08, fingertip=0.05)          # TaskGeo's fingertip contract comes in over 50 mm
LIFT_M = 0.05
VFOV = math.radians(58.0)
VIEW_MIN = 0.20                                        # closest distance at which the wrist camera measures depth well


@dataclass
class Held:
    name: str
    pts: np.ndarray                  # object points in the tool frame
    mu: float

    def now(self, obs) -> np.ndarray:
        T = np.asarray(obs.tcp, float)
        P = self.pts @ T[:3, :3].T + T[:3, 3]
        P[:, 2] -= obs.table_z
        return P


@dataclass
class Outcome:
    ok: bool
    text: str
    held: Held | None
    log: dict = field(default_factory=dict)
    touched: bool = False
    close_up: Any = None


class Constraints:
    """The brain's stay_off and leave_behind as a test on a hand pose (TaskGeo's feasible hook)."""

    def __init__(self, beat: Beat):
        self.off = KeepClear([(n, p) for n, p in beat.stay_off])
        self.leave = beat.leave
        self.rejected: Counter = Counter()

    def __call__(self, T, width):
        T = np.asarray(T, float)
        if not self.off(T, width)[0]:
            self.rejected["too close to something to stay off"] += 1
            return False, "stay_off"
        half_span = min(0.042, max(0.5 * float(width) + 0.005, 0.015))
        z_pad_min = max(0.011, float(T[2, 3]) - 0.011)
        for n, P in self.leave:
            P_hi = P[P[:, 2] >= z_pad_min] if len(P) else P
            if len(P_hi) <= 4:
                continue
            Q = np.abs((P_hi - T[:3, 3]) @ T[:3, :3])
            if int(((Q[:, 0] < half_span) & (Q[:, 1] < 0.010) & (Q[:, 2] < 0.014)).sum()) > 6:
                self.rejected[f"'{n}' would be between the fingers too"] += 1
                return False, "leave_behind"
        return True, None


class TaskGeoQuery:
    """TaskGeo on every view of the thing; the lists are joined by the order TaskGeo itself uses."""

    def __init__(self, grasp, tip):
        self.grasp, self.tip = grasp, tip

    def __call__(self, beat: Beat, views: list, limits: Constraints) -> tuple[list[dict], dict]:
        out, info = [], {}
        for name, o, region, obj in views:
            scene = clean_points(o)
            if beat.contact == "two_finger":
                c, inf = self.grasp.plan(scene, o.T_t_cam, region, top_down=True, extra=limits)
                c = [dict(T=np.asarray(x["T"], float), width=float(x["width"]), key=(-float(x["score"]),), src=x["source"]) for x in c]
            else:
                c, inf = self._tip(beat, o, scene, region, obj, limits)
            info[name] = dict(n=len(c), reason=inf.get("reason"), rejections=inf.get("rejections"))
            out += [dict(x, view=name) for x in c]
        return sorted(out, key=lambda x: x["key"]), info

    def _tip(self, beat, o, scene, region, obj, limits):
        from conspace.sim.contact_geometry import surface_normals
        mid, tr = region.mean(0), beat.traj
        d = tr["d"] if tr["kind"] == "line" else np.cross(tr["axis"], mid - tr["through"])
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            return [], dict(reason="the axis goes through the region: pushing there does not turn it")
        d = d / n
        task = "press" if d[2] < -0.7 else "push" if np.linalg.norm(d[:2]) > 0.7 else None
        if task is None:
            return [], dict(reason="TaskGeo's fingertip contacts are for level or downward motions")
        v = o.T_t_cam[:3, 3] - mid
        c, inf = self.tip.plan(task, d, region, surface_normals(region, obj.mean(0)), scene, v / np.linalg.norm(v))
        keep = []
        for x in c:
            z = float(x["contact_world"][2]) if x["contact_world"] is not None else 9.0
            if limits(x["T"], 0.0)[0]:
                keep.append(dict(T=np.asarray(x["T"], float), width=0.0, src=f"tip_{task}",
                                 key=(round(z, 3), -float(x["score"])) if task == "push" else (-float(x["score"]),)))
        return keep, inf


class Executor:
    def __init__(self, sim, sam, taskgeo, tip, table_z: float, out_dir):
        self.sim, self.gr, self.tz, self.out = sim, Grounder(sam), float(table_z), out_dir
        self.query = TaskGeoQuery(taskgeo, tip)

    def call(self, **req) -> dict:
        r = self.sim.call(req)
        if r.get("trace"):
            raise RuntimeError(f"worker error in {req['cmd']}: {r.get('error')}\n{r['trace']}")
        return r

    def up(self, T) -> list:
        T = np.asarray(T, float).copy()
        T[2, 3] += self.tz
        return T.tolist()

    def world(self, p) -> list:
        return (np.asarray(p, float) + [0, 0, self.tz]).tolist()

    # -------------------------------------------------------------------------------------------- beat
    def run(self, beat: Beat, obs, held: Held | None, tag: str) -> Outcome:
        log: dict[str, Any] = dict(contact=beat.contact, trajectory=beat.traj["kind"], query=dict(
            n_object=len(beat.obj), n_region=len(beat.region) if beat.region is not None else None))
        place, self.dirs = None, obs.dirs
        if beat.traj["kind"] == "to_point":
            t = beat.traj
            place = dict(point=self.world(t["point"]), enter=t["enter"].tolist(), toward=t["toward"].tolist(), end_w=t["end_w"].tolist())
        env = env_points_w(obs, exclude_t=beat.obj, focus_xy_t=None if place is None else beat.traj["point"][:2])
        if place is not None:
            place["env_pts_w"] = env
        if held is not None:
            return self.move_held(beat, held, place, env, log, tag)
        return self.contact(beat, obs, place, env, log, tag)

    def _traj(self, beat) -> dict | None:
        t = beat.traj
        if t["kind"] == "line":
            return dict(kind="line", d=t["d"].tolist(), amount=t["amount"])
        if t["kind"] == "turn":
            return dict(kind="turn", axis=t["axis"].tolist(), through=self.world(t["through"]), amount=t["amount"])
        return None

    def usable(self, beat, cands, obj, env, place) -> dict:
        """The first of TaskGeo's contacts the arm can use (worker `reach`)."""
        grasp = beat.contact == "two_finger"
        if grasp:                                            # the open fingers need room beside what is between them
            near = voxel(obj, 0.002)

            def free(T, w):
                Q = (near - T[:3, 3]) @ T[:3, :3]
                a = np.abs(Q[:, 0])
                return int(((a > w / 2) & (a < w / 2 + 0.015) & (np.abs(Q[:, 1]) < 0.010) & (Q[:, 2] > -0.045) & (Q[:, 2] < 0.015)).sum()) <= 4
            ok = [i for i, c in enumerate(cands) if free(c["T"], opening(beat, c))]
        else:
            ok = list(range(len(cands)))
        sub = obj[np.linspace(0, len(obj) - 1, min(len(obj), 400), dtype=int)]
        r = self.call(cmd="reach", cands_T=[self.up(cands[i]["T"]) for i in ok], symmetric=grasp, open_ws=[opening(beat, cands[i]) for i in ok],
                      back_m=BACK_M[beat.contact], env_pts_w=env, obj_pts_w=np.round(to_world(sub, self.tz), 4).tolist(),
                      traj=self._traj(beat), place=place) if ok else dict(ok=False, selected=[], reasons={})
        if len(ok) < len(cands):
            r["reasons"] = dict(r["reasons"], **{"no room for the open fingers beside it": len(cands) - len(ok)})
        for s in r["selected"]:
            s["i"] = ok[s["i"]]
        return r

    def look(self, beat, obs, cands, sel, obj_w_env, log, tag):
        """One picture along the approach of the contact TaskGeo prefers, from where the whole region fits the picture."""
        order = [np.asarray(s["T_con"], float) for s in sel["selected"]] or [np.asarray(self.up(c["T"]), float) for c in cands[:3]]
        size = float(np.max(np.linalg.norm(beat.region - beat.region.mean(0), axis=1)))
        dist = max(VIEW_MIN, 1.2 * size / math.tan(VFOV / 2))
        views = [dict(name=f"contact{k}", eye=(T[:3, 3] - dist * T[:3, 2]).tolist(), look=T[:3, 3].tolist()) for k, T in enumerate(order)]
        r = self.call(cmd="wrist_look", views=views, env_pts_w=obj_w_env, tag=f"{tag}_look")
        log["look"] = dict(ok=r.get("ok"), distance_m=round(dist, 3), view=r.get("name"), why=r.get("why"))
        if not r.get("ok"):
            return None
        o = load_obs(r, self.tz)
        own, why = self.same(o, beat.obj)
        if own is None:
            log["look"]["object"] = why
            return Look("target", r["name"], o, {}, beat.region.mean(0)), None, None
        uses = cKDTree(beat.obj).query(own)[1]                # a point belongs to the region if the object's nearest seen point does
        part = own[cKDTree(beat.region).query(beat.obj[uses])[0] < 1e-6] if len(beat.region) < len(beat.obj) else own
        log["look"].update(n_object=len(own), n_region=len(part),
                           new_surface=round(float((cKDTree(beat.obj).query(own)[0] > 0.004).mean()), 2))
        return Look("target", r["name"], o, {}, beat.region.mean(0)), part, own

    def same(self, o, pts):
        """The thing in another picture: SAM prompted with where its known points appear there."""
        uv, z = project_points(pts, o.K, o.T_t_cam)
        H, W = o.depth.shape
        px = uv.astype(int)
        ok = (z > 0.05) & (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        px, z = px[ok], z[ok]
        seen = px[np.abs(o.depth[px[:, 1], px[:, 0]] - z) < 0.01] if len(px) else px
        if len(seen) < 20:
            return None, "not visible in the hand picture"
        clicks = fps_points(np.c_[seen[:: max(1, len(seen) // 2000)], np.zeros(len(seen[:: max(1, len(seen) // 2000)]))], 5)[:, :2]
        m, _ = self.gr.sam.mask(o.rgb, [*np.percentile(px, 1, axis=0).astype(int), *np.percentile(px, 99, axis=0).astype(int)],
                                points=clicks.tolist(), labels=[1] * len(clicks))
        share = float(m[seen[:, 1], seen[:, 0]].mean())
        good = m & o.valid if o.self_mask is None else m & o.valid & ~o.self_mask
        if share < 0.5 or good.sum() < 20:
            return None, f"SAM's segment covers {100 * share:.0f}% of its known points"
        return o.Pw[good], ""

    def contact(self, beat, obs, place, env, log, tag) -> Outcome:
        lim = Constraints(beat)
        views = [("front", obs, beat.region, beat.obj)]
        cands, info = self.query(beat, views, lim)
        tgt = target_points_w(obs, beat.obj)
        sel = self.usable(beat, cands, beat.obj, env, place) if cands else dict(ok=False, selected=[], reasons={})
        log["front"] = dict(taskgeo=info, usable=dict(reasons=sel["reasons"], n=len(sel["selected"])))
        obj = beat.obj
        if cands:
            lk = self.look(beat, obs, cands, sel, env + tgt, log, tag)
            if lk is not None:
                f = fuse(obs, [lk[0]])
                obj = beat.obj if lk[2] is None else voxel(np.vstack([beat.obj, lk[2]]), 0.002)
                env = env_points_w(f, exclude_t=obj, focus_xy_t=None if place is None else beat.traj["point"][:2])
                if place is not None:
                    place["env_pts_w"] = env
                tgt = target_points_w(f, obj)
                if lk[1] is not None and len(lk[1]) >= 20:
                    views.append(("wrist", lk[0].obs, lk[1], lk[2]))
                lim = Constraints(beat)
                cands, info = self.query(beat, views, lim)
                sel = self.usable(beat, cands, obj, env, place) if cands else dict(ok=False, selected=[], reasons={})
                log["both"] = dict(taskgeo=info, usable=dict(reasons=sel["reasons"], n=len(sel["selected"])))
        n_by = ", ".join(f"{k} view {v['n']}" for k, v in info.items())
        said = f"TaskGeo proposed {len(cands)} contacts ({n_by})"
        if lim.rejected:
            said += f"; your constraints ruled out {sum(lim.rejected.values())} ({lim.rejected.most_common(1)[0][0]})"
        if not cands:
            why = "; ".join(str(v["reason"] or v["rejections"]) for v in info.values() if v["reason"] or v["rejections"])
            return self.end(False, f"{said}: no contact. {why}", None, log, env, tag, moved=False)
        if not sel["ok"]:
            return self.end(False, f"{said}, the arm can use none of them: " + "; ".join(f"{k} ({v}x)" for k, v in sel["reasons"].items()) + where(sel, obs.dirs),
                            None, log, env, tag, moved=False)
        for s in sel["selected"]:
            pp = self.call(cmd="plan_path", q_goal=s["q_pre"], open_w=opening(beat, cands[s["i"]]), env_pts_w=env + tgt,
                           col_tol_mm=3.0)
            if pp["ok"]:
                break
        else:
            return self.end(False, said + "; the arm finds no free path to the ones it could reach", None, log, env, tag, moved=False)
        c = cands[s["i"]]
        log["chosen"] = dict(rank=s["i"], of=len(cands), view=c["view"], source=c["src"], share=s["share"], T=np.round(s["T_con"], 3).tolist())
        z = np.asarray(s["T_con"])[:3, 2]
        D = obs.dirs
        said += f"; used number {s['i'] + 1} in its order ({c['view']} view), hand pointing " \
                f"[{z @ D['right']:.1f}, {z @ D['forward']:.1f}, {z[2]:.1f}]"
        if s["share"] < 0.999:
            said += f"; from no contact can the arm do the whole trajectory, from this one {100 * s['share']:.0f}%"
        self.call(cmd="open_gripper", width_m=opening(beat, c))
        grasp = beat.contact == "two_finger"
        for req in (dict(cmd="exec_path", path=pp["path"], seconds=max(1.0, 0.5 * len(pp["path"]))),
                    dict(cmd="move_linear", T=s["T_con"], seconds=0.8, stop_force_n=8.0 if grasp else 1.5)):
            r = self.call(**req)
            if not r.get("ok", True):
                log["blocked"] = r
                self.call(cmd="leave")
                return self.end(False, f"{said}; {r.get('detail')} on the way to it", None, log, env, tag)
        T = np.asarray(self.call(cmd="state_public")["tcp"], float)
        pts = (to_world(obj, self.tz) - T[:3, 3]) @ T[:3, :3]
        held = Held(beat.name, fps_points(pts[:: max(1, len(pts) // 3000)], 300), beat.touch["friction"])
        if grasp:
            g = self.call(cmd="squeeze", f_target=beat.touch["grip_n"], f_cap=beat.touch["max_n"])
            log["squeeze"] = g
            said += f"; closed: pads feel {g['pads_n'][0]} and {g['pads_n'][1]} N, opening {g['width_mm']} mm" + \
                (f" (you expected {beat.touch['width_mm']})" if beat.touch.get("width_mm") is not None else "")
            if not g["ok"]:
                self.call(cmd="leave")
                return self.end(False, f"{said}; not held: {g['why']}", None, log, env, tag)
            if beat.traj["kind"] == "to_point":
                l = self.call(cmd="lift_off", up_m=LIFT_M, mu=beat.touch["friction"])
                log["lift"] = l
                said += f"; lifted: carries {l['feel']['load_n']} N" + \
                    (f" (you expected {beat.touch['load_n']})" if beat.touch.get("load_n") is not None else "") + f", grip {l['grip_n']} N"
                if not l["ok"]:
                    self.call(cmd="leave")
                    return self.end(False, f"{said}; {l['why']}", None, log, env, tag)
                return self.move_held(beat, held, place, env, log, tag, said + "; ")
        return self.trajectory(beat, held if grasp else None, env, log, tag, said + "; ")

    # -------------------------------------------------------------------------------------------- moving it
    def move_held(self, beat, held, place, env, log, tag, said="") -> Outcome:
        if place is None:
            return self.trajectory(beat, held, env, log, tag, said)
        T = np.asarray(self.call(cmd="state_public")["tcp"], float)
        r = self.call(cmd="set_down", held_pts_tcp=np.round(held.pts, 4).tolist(), env_pts_w=env, mu=held.mu,
                      place=dict({k: place[k] for k in ("point", "toward", "enter")}, end_local=held_dir(log, T, place)))
        log["set_down"] = r
        if r.get("transport"):
            log["transport"] = r["transport"]
        if r.get("review_required"):
            log["review_required"] = True
            return Outcome(False, r.get("why") or "placement requires review",
                           held if r.get("holding") else None, log, True)
        if not r["ok"]:
            if not r.get("holding"):
                self.call(cmd="leave")
                return self.end(False, f"{said}on the way to the place: {r['why']}", None, log, env, tag)
            return self.end(False, f"{said}still holding it: {r['why']}{where(r, self.dirs)}", held, log, env, tag)
        said += f"brought to the point, lowered until {r['by']}, {r['off_mm']} mm beside the aim"
        if beat.hand == "hold":
            return self.end(True, said + "; still holding it", held, log, env, tag)
        release = log["leave"] = self.call(cmd="leave")
        if not release.get("ok"):
            log["review_required"] = True
            return Outcome(False, "release or retreat not confirmed", None, log, True)
        return self.end(True, said + "; let go", None, log, env, tag)

    def trajectory(self, beat, held, env, log, tag, said) -> Outcome:
        r = self.call(cmd="follow", traj=self._traj(beat), contact="pads" if held else "tip", f_max=beat.touch["grip_n"],
                      mu=beat.touch["friction"])
        log["follow"] = r
        said += f"moved {r['moved']} of {r['asked']} {r['unit']}, {r['stopped']}; in contact {100 * r['contact_share']:.0f}% of the way, " \
                f"force at most {r['force_max_n']} N, opening now {r['feel']['width_mm']} mm"
        if r["limit_share"] > 0.1:                             # what held it back, in the brain's own terms
            said += f"; {100 * r['limit_share']:.0f}% of the time the contact could bear no more: " + \
                (f"gripping with {r['grip_n']:.0f} N (your max_n {beat.touch['max_n']:.0f}) the pads were about to slide or were "
                 f"forced {r['apart_mm']} mm apart" if held else f"pushing with your grip_n of {beat.touch['grip_n']:.0f} N")
        ok = r["stopped"] not in ("the contact was lost", "the arm itself met something")
        if held and beat.hand == "hold" and r["feel"]["both"]:
            return self.end(ok, said + "; still holding it", held, log, env, tag)
        self.call(cmd="leave")
        return self.end(ok, said + "; let go", None, log, env, tag)

    # -------------------------------------------------------------------------------------------- afterwards
    def end(self, ok, text, held, log, env, tag, moved=True) -> Outcome:
        close = None
        if moved and held is None:                            # from where the hand is now, before it goes away
            from PIL import Image
            r = self.call(cmd="wrist_here", tag=f"{tag}_after")
            close = self.out / f"s{tag}_hand.jpg"
            Image.fromarray(np.load(r["npz"])["rgb"]).save(close, quality=90)
        if held is not None:
            log["photo"] = self.call(cmd="carry_photo", env_pts_w=env, held_pts_tcp=held.pts[:60].tolist())
        else:
            r = self.call(cmd="retract_photo", env_pts_w=env)
            log["photo"] = dict(ok=r.get("ok"), why=r.get("detail"))
        return Outcome(bool(ok), text, held, log, moved, close)


def where(r, dirs) -> str:
    """Measured: on which side of the object's middle the space it needs at the place is already taken."""
    w = r.get("where")
    if not w:
        return ""
    v = np.asarray(w["side"], float)
    return "; things seen there already fill part of the space the object needs, centred " + \
        f"[{100 * v @ dirs['right']:.0f}, {100 * v @ dirs['forward']:.0f}, {100 * v[2]:.0f}] cm from its middle"


def opening(beat, c) -> float:
    """How far the hand opens on approach: +18 mm inside tight cavities/sub-parts, +28 mm (min 52 mm for >=20 mm objects) on open tabletop."""
    if beat.contact != "two_finger":
        return 0.010
    src = c.get("src", "")
    w = float(c["width"])
    in_tight = (
        (src == "cavity_obb_top" and bool(getattr(beat, "_clean_cavity_boxes", None)))
        or src in ("center_waist_bridge", "tall_flange_pinch")
    )
    if in_tight:
        return float(min(0.085, w + 0.018))
    return float(min(0.085, max(w + 0.028, 0.052 if w >= 0.020 else w + 0.024)))


def held_dir(log, T_now, place) -> list:
    """`end` in the tool frame. The brain named it in the picture: for a thing grasped in this beat that is the pose at the
    contact, for a thing already in the hand the pose of the photo, which is the present one."""
    R = np.asarray(log["chosen"]["T"], float)[:3, :3] if log.get("chosen") else T_now[:3, :3]
    U, _, Vt = np.linalg.svd(R)
    return ((U @ Vt).T @ np.asarray(place["end_w"], float)).tolist()
