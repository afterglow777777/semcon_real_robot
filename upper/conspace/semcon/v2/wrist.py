"""Active wrist view + fusion for the v1 executor (geometry only, no extra network).

Before a grasp the arm looks at the target, and, when the object goes into or onto something, at that place too: the
front camera sees one side of an object and little of a cavity. Viewpoints come from the idea of the wrist_taskgeo study
(candidate poses around the target, explicit geometric score); two things are different:

  choice  the view is chosen BEFORE moving, from what the front camera already saw: a z-buffer of the observed cloud
          predicts how much of the target each pose would see, and how different its direction is from the front view.
          One motion per thing looked at, a second one only when the picture turns out poor.
  fusion  TaskGeo is a single-view model: surface normals are turned toward, and visibility is computed from, ONE camera.
          A merged cloud with one camera pose gives the other camera's surfaces inverted normals. So each view proposes
          and ranks grasps on its own cloud with its own camera, the two lists are merged, and the merged cloud is used
          where it is valid: obstacles, the place surface, and whether the open fingers come down on a side of the object
          that the proposing view could not see.

The object mask in the wrist image is SAM 2.1 prompted with the front view's object points projected into it; it is used
only if it lands on the same 3D points.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from conspace.sim import grounding as GR
from semcon.executor import BeatExecutor, BeatResult
from semcon.perception import Grounder, GroundingError, Obs, _BoxCrop, entry_vector, env_points_w, load_obs, project_points

MIN_SCORE = 0.55              # a picture below this is worth one more look
FOCUS_R = 0.45                # wrist points farther than this from what was looked at are not used
OPEN_HALF, FINGER_T, FINGER_HALF_W = 0.045, 0.015, 0.010     # GripperCheap: open half gap, finger thickness, half width


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def voxel(pts: np.ndarray, size: float) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0, 3))
    _, k = np.unique(np.floor(pts / size).astype(np.int64), axis=0, return_index=True)
    return pts[np.sort(k)]


# ------------------------------------------------------------------------------------------------ viewpoints
def viewpoints(center: np.ndarray, d_app: np.ndarray, cavity: bool) -> list[dict]:
    """Camera poses around a point (table frame): along the approach direction, and tilted off it on four sides."""
    back = -unit(d_app)
    t1 = unit(np.cross(back, [1.0, 0, 0] if abs(back[0]) < 0.85 else [0, 1.0, 0]))
    t2 = unit(np.cross(back, t1))
    dists = (0.30, 0.38) if cavity else (0.32, 0.26)
    spec = [(f"aligned_{int(100 * d)}cm", d, 0.0, 0.0) for d in dists]
    spec += [(f"tilt{tilt}_{az}", 0.34, tilt, az) for tilt in ((20,) if cavity else (25, 42)) for az in (0, 90, 180, 270)]
    out = []
    for name, dist, tilt, az in spec:
        th, ph = math.radians(tilt), math.radians(az)
        eye = center + dist * unit(math.cos(th) * back + math.sin(th) * (math.cos(ph) * t1 + math.sin(ph) * t2))
        if eye[2] >= 0.14:
            out.append(dict(name=name, eye=eye, look=np.asarray(center, float)))
    return out


def predict(v: dict, pts: np.ndarray, scene: np.ndarray, d_app: np.ndarray, d_front: np.ndarray, hfov=88.8, vfov=58.0) -> float:
    """Expected worth of a pose from the cloud seen so far: share of the target points not hidden behind observed
    points, newness of the direction against the front camera, alignment with the approach."""
    z = unit(v["look"] - v["eye"])
    x = unit(np.cross(z, [1.0, 0, 0] if abs(z[2]) > 0.96 else [0, 0, 1.0]))
    R = np.column_stack([x, np.cross(z, x), z])
    nx, ny = 106, 60
    fx, fy = nx / 2 / math.tan(math.radians(hfov / 2)), ny / 2 / math.tan(math.radians(vfov / 2))

    def proj(P):
        Q = (P - v["eye"]) @ R
        d = np.maximum(Q[:, 2], 1e-6)
        u, w = (fx * Q[:, 0] / d + nx / 2).astype(int), (fy * Q[:, 1] / d + ny / 2).astype(int)
        return u, w, Q[:, 2], (Q[:, 2] > 0.05) & (u >= 0) & (u < nx) & (w >= 0) & (w < ny)
    zb = np.full((ny, nx), 9.0)
    u, w, d, ok = proj(scene)
    np.minimum.at(zb, (w[ok], u[ok]), d[ok])
    u, w, d, ok = proj(pts)
    seen = np.zeros(len(pts), bool)
    seen[ok] = d[ok] <= zb[w[ok], u[ok]] + 0.012
    new = 0.5 * (1.0 - float(z @ d_front))
    return 0.55 * float(seen.mean()) + 0.25 * new + 0.20 * max(0.0, float(z @ unit(d_app)))


def picture_score(o: Obs, pts: np.ndarray, d_app: np.ndarray) -> dict:
    """How good the picture is: share of the target points it really sees, their distance from the image border, the
    distance to the camera, alignment."""
    uv, z = project_points(pts, o.K, o.T_t_cam)
    H, W = o.depth.shape
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    seen = np.zeros(len(pts), bool)
    i = np.flatnonzero(ok)
    d = o.depth[uv[i, 1].astype(int), uv[i, 0].astype(int)]
    seen[i] = (np.abs(d - z[i]) < 0.015) & (o.self_mask is None or ~o.self_mask[uv[i, 1].astype(int), uv[i, 0].astype(int)])
    c = uv[ok].mean(0) if ok.any() else np.zeros(2)
    margin = float(np.clip(min(c[0], W - c[0]) / (W / 2), 0, 1) * np.clip(min(c[1], H - c[1]) / (H / 2), 0, 1))
    med = float(np.median(z)) if len(z) else 0.0
    rng = float(np.clip(1.0 - abs(med - 0.32) / 0.30, 0, 1))
    al = max(0.0, float(unit(pts.mean(0) - o.T_t_cam[:3, 3]) @ unit(d_app)))
    s = 0.45 * seen.mean() + 0.20 * min(1.0, 2 * margin) + 0.15 * rng + 0.20 * al
    return dict(score=round(float(s), 3), seen=round(float(seen.mean()), 3), depth_m=round(med, 3))


# ------------------------------------------------------------------------------------------------ fused observation
@dataclass
class Look:
    kind: str                 # target | place
    name: str
    obs: Obs
    score: dict
    focus: np.ndarray


@dataclass
class FusedObs(Obs):
    looks: list = field(default_factory=list)

    def of(self, kind: str) -> Look | None:
        return next((k for k in self.looks if k.kind == kind), None)


def clean_points(o: Obs) -> np.ndarray:
    return o.Pw[o.valid if o.self_mask is None else o.valid & ~o.self_mask]


def fuse(obs: Obs, looks: list[Look]) -> FusedObs:
    """The front observation with the wrist points added to its cloud. Image-space fields stay the front camera's."""
    parts = [clean_points(obs)]
    for k in looks:
        p = clean_points(k.obs)
        parts.append(p[np.linalg.norm(p - k.focus, axis=1) < FOCUS_R])
    d = {f: getattr(obs, f) for f in ("rgb", "depth", "K", "T_t_cam", "Pw", "valid", "table_z", "tcp", "tactile")}
    return FusedObs(**d, scene_pts=voxel(np.vstack(parts), 0.003), self_mask=None, looks=looks)


def wrist_points(gr: Grounder, o: Obs, ref: np.ndarray, part: str, crop: bool = False):
    """(part points, object points) of the thing whose front-view points are `ref`, from the wrist image; (None, why)
    when the mask does not land on the same thing."""
    uv, z = project_points(ref, o.K, o.T_t_cam)
    H, W = o.depth.shape
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if ok.mean() < 0.5:
        return None, "mostly outside the picture"
    lo, hi = np.percentile(uv[ok], 1, axis=0), np.percentile(uv[ok], 99, axis=0)
    pad = 0.06 * (hi - lo) + 4
    lo, hi = np.maximum(lo - pad, 0), np.minimum(hi + pad, [W - 1, H - 1])
    box = [int(1000 * lo[0] / W), int(1000 * lo[1] / H), int(1000 * hi[0] / W), int(1000 * hi[1] / H)]
    valid = o.valid if o.self_mask is None else o.valid & ~o.self_mask
    pts, info = GR.part_points(o.Pw, valid, box, part, seg=_BoxCrop(gr.sam) if crop else gr.sam, rgb=o.rgb)
    if pts is None:
        return None, info.get("error", "no points")
    cl = info["cluster"]
    i = np.flatnonzero(ok)
    d = o.depth[uv[i, 1].astype(int), uv[i, 0].astype(int)]
    vis = ref[i[np.abs(d - z[i]) < 0.015]]
    if len(vis) < 15:
        return None, "hidden in the picture"
    from scipy.spatial import cKDTree
    same = float((cKDTree(cl).query(vis)[0] < 0.010).mean())
    grow = float(np.max(np.ptp(cl, axis=0) - np.ptp(ref, axis=0)))
    if same < 0.6 or grow > 0.12:
        return None, f"another thing (overlap {same:.2f}, {100 * grow:.0f} cm larger)"
    return pts, cl


class FusedGrounder(Grounder):
    """Grounds in the front image as before, then adds the same thing's points from the wrist picture."""

    def __init__(self, base: Grounder):
        super().__init__(base.sam)
        self.notes: dict[str, Any] = {}
        self.parts: list[tuple[str, Obs, np.ndarray]] = []       # (view, its observation, part points) for TaskGeo
        self._memo: dict = {}

    def front(self, obs: Obs, bbox, part):
        k = (id(obs.depth), tuple(bbox), part)
        if k not in self._memo:
            self._memo = {k: super().object(obs, bbox, part)} | {a: b for a, b in self._memo.items() if a[0] == k[0]}
        return self._memo[k]

    def object(self, obs: Obs, bbox, part):
        pts, cluster, info = self.front(obs, bbox, part)
        self.parts = [("front", obs, pts)]
        look = obs.of("target") if isinstance(obs, FusedObs) else None
        if look is None:
            return pts, cluster, info
        wp, wc = wrist_points(self, look.obs, cluster, part)
        self.notes["target_mask"] = "ok" if wp is not None else wc
        if wp is None:
            return pts, cluster, info
        self.parts.append(("wrist", look.obs, wp))
        return voxel(np.vstack([pts, wp]), 0.003), voxel(np.vstack([cluster, wc]), 0.003), \
            info | dict(n_wrist=int(len(wc)), n_front=int(len(cluster)))

    def place_target(self, obs: Obs, bbox, relation, entry_vec):
        xy, top, rec, desc = super().place_target(obs, bbox, relation, entry_vec)
        look = obs.of("place") if isinstance(obs, FusedObs) else None
        if look is None or rec is None or relation == "beside" or \
                (entry_vec is not None and abs(float(entry_vec[2])) < 0.5):
            return xy, top, rec, desc
        _, wc = wrist_points(self, look.obs, rec, "whole", crop=True)
        if isinstance(wc, str):
            self.notes["place_mask"] = wc
            return xy, top, rec, desc
        both = np.vstack([voxel(rec, 0.004), voxel(wc, 0.004)])
        both = voxel(both, 0.004)
        xy2 = 0.5 * (np.percentile(both[:, :2], 15, axis=0) + np.percentile(both[:, :2], 85, axis=0))
        top2 = max(0.0, float(np.percentile(both[:, 2], 88)))
        self.notes["place_mask"] = "ok"
        self.notes["place_shift_mm"] = [round(1000 * float(v), 1) for v in (*(xy2 - xy), top2 - top)]
        return xy2, top2, both, desc + " (front + wrist)"


class LateFusionTaskGeo:
    """TaskGeo on each view's own cloud and camera; lists merged by TaskGeo's score, grasps whose open fingers would
    come down on fused points go last."""

    def __init__(self, tg, gr: FusedGrounder):
        self.tg, self.gr, self.info = tg, gr, {}

    def __getattr__(self, name):                  # everything else is TaskGeo's own
        return getattr(self.__dict__["tg"], name)

    def plan(self, scene_pts, T_t_cam, part_pts, **kw):
        views = self.gr.parts
        if len(views) < 2:
            return self.tg.plan(scene_pts, T_t_cam, part_pts, **kw)
        out, info, n = [], {}, {}
        for name, o, pts in views:
            c, inf = self.tg.plan(clean_points(o), o.T_t_cam, pts, **kw)
            n[name] = len(c)
            info = inf if c or not info else info
            out += [dict(x, view=name) for x in c]
        near = scene_pts[np.linalg.norm(scene_pts - part_pts.mean(0), axis=1) < 0.20]
        near = near[near[:, 2] > 0.006]
        for x in out:
            Q = (near - x["T"][:3, 3]) @ x["T"][:3, :3]           # closing, width, approach
            a = np.abs(Q[:, 0])
            x["finger_hits"] = int(((a > OPEN_HALF) & (a < OPEN_HALF + FINGER_T) & (np.abs(Q[:, 1]) < FINGER_HALF_W) &
                                    (Q[:, 2] > -0.045) & (Q[:, 2] < 0.015)).sum())
        out.sort(key=lambda x: (x["finger_hits"] > 4, -x["score"]))
        self.info = dict(candidates=n, finger_blocked=sum(x["finger_hits"] > 4 for x in out),
                         first64=dict(Counter(x["view"] for x in out[:64])))
        return out, info


class WristExecutor(BeatExecutor):
    """The v1 executor with a look before each grasp."""

    def __init__(self, sim, grounder, taskgeo, tip, table_z, cfg=None):
        fg = FusedGrounder(grounder)
        super().__init__(sim, fg, LateFusionTaskGeo(taskgeo, fg), tip, table_z, cfg)
        self.n_look = 0

    def _look(self, kind: str, obs: Obs, pts: np.ndarray, d_app: np.ndarray, env_w: list, log: dict) -> Look | None:
        center = 0.5 * (np.percentile(pts, 5, axis=0) + np.percentile(pts, 95, axis=0))
        scene = voxel(clean_points(obs), 0.006)
        sub = voxel(pts, 0.004)
        d_front = unit(center - obs.T_t_cam[:3, 3])
        views = viewpoints(center, d_app, kind == "place")
        for v in views:
            v["worth"] = predict(v, sub, scene, d_app, d_front)
        views.sort(key=lambda v: -v["worth"])
        best, tried = None, []
        for _ in range(2):
            self.n_look += 1
            self._call(cmd="set_caption", caption=f"wrist look at the {kind}")
            up = [dict(name=v["name"], eye=(v["eye"] + [0, 0, self.table_z]).tolist(),
                       look=(v["look"] + [0, 0, self.table_z]).tolist()) for v in views if v["name"] not in tried]
            r = self._call(cmd="wrist_look", views=up, env_pts_w=env_w, tag=f"{self.n_look:02d}_{kind}")
            if not r.get("ok"):
                log.setdefault("failed", {})[kind] = r.get("why")
                break
            o = load_obs(r, self.table_z)
            sc = picture_score(o, sub, d_app)
            log.setdefault("looks", []).append(dict(kind=kind, view=r["name"], npz=r["npz"], **sc))
            if best is None or sc["score"] > best.score["score"]:
                best = Look(kind, r["name"], o, sc, center)
            tried += [v["name"] for v in up[: [v["name"] for v in up].index(r["name"]) + 1]]
            if best.score["score"] >= MIN_SCORE:
                break
        return best

    def run(self, beat: dict, obs: Obs, held) -> BeatResult:
        wlog: dict[str, Any] = {}
        self.gr.notes, self.gr.parts, self.tg.info = {}, [], {}
        post = beat["post_contact"]
        if beat["contacting"]["topology"] == "grasp" and held is None:
            pre, looks = beat["pre_contact"], []
            try:
                entry = entry_vector(post.get("entry"), obs.dirs)
                _, cluster, _ = self.gr.front(obs, pre["bbox_2d"], pre["contact_part"])
                env_w = env_points_w(obs)
                d = np.array([0, 0, -1.0]) if pre["approach"] != "from_side" or entry is None else unit(entry + [0, 0, -0.5])
                looks.append(self._look("target", obs, cluster, d, env_w, wlog))
                if post["motion"] == "place" and post["target"]["relation"] in ("in", "on"):
                    rec = Grounder.place_target(self.gr, obs, post["target"]["bbox_2d"], post["target"]["relation"], entry)[2]
                    if rec is not None:
                        d = np.array([0, 0, -1.0]) if entry is None or abs(entry[2]) > 0.5 else unit(entry + [0, 0, -0.25])
                        looks.append(self._look("place", obs, rec, d, env_w, wlog))
            except GroundingError as e:
                wlog["error"] = str(e)
            looks = [k for k in looks if k is not None]
            if looks:
                obs = fuse(obs, looks)
            self._call(cmd="set_caption", caption=f"{beat.get('intent', '')[:80]}")
        br = super().run(beat, obs, held)
        br.log["wrist"] = wlog | dict(fusion=self.gr.notes, taskgeo=self.tg.info)
        if wlog and br.held is None and br.events[-1].failed:
            # v1 returns "unsatisfiable" without a retract because its arm never left the photo pose
            if not at_photo(self._call(cmd="state_public")["q"]):
                self._retract(env_points_w(obs), br.log)
        return br


Q_PHOTO = np.array([0.0, -0.78, 0.0, -2.35, 0.0, 1.65, 0.785])


def at_photo(q) -> bool:
    return float(np.max(np.abs(np.asarray(q, float) - Q_PHOTO))) < 0.05

