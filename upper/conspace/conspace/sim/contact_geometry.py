"""Contact Beat constraints -> TaskGeo -> contact patches + approach directions (task independent).

The VLM gives semantic constraints only (part bbox, topology, contact_normal, action/rotation directions). This
module turns them into geometric constraints, asks TaskGeo for end-effector candidates and reports, for every
candidate, the contact patches it puts on the part and its approach direction. It never looks at an arm: arm
reachability belongs to arm_planner.

Frames: world, z up. Direction words are camera-view words mapped to the world by `view_dirs`.
TaskGeo grasp frame G: x = closing axis, y = pad width, z = approach (palm -> object), origin = pad centre.
"""

from __future__ import annotations

import json
import math

import numpy as np
from scipy.spatial import cKDTree

UP = np.array([0.0, 0.0, 1.0])
PAD_HALF_W, PAD_HALF_D = 0.010, 0.015          # gripper_cheap pad 20 x 30 mm (gripper.json)
FINGER_FRONT = 0.015                           # finger tip is 15 mm ahead of the pad centre along z
SIDE_HALF_JAW, FINGER_THICK, FINGER_W = 0.0025, 0.015, 0.020   # closed jaw 5 mm, finger 15 mm thick, 20 mm wide
TOL_DEG = 25.0


def view_dirs(T_w_cam):
    """Camera-view direction words as world unit vectors (left/right = image left/right, forward = away from camera)."""
    r = T_w_cam[:3, 0] * [1, 1, 0]
    r /= np.linalg.norm(r)
    f = T_w_cam[:3, 2] * [1, 1, 0]
    f /= np.linalg.norm(f)
    return dict(left=-r, right=r, forward=f, backward=-f, up=UP.copy(), down=-UP, none=np.zeros(3))


def object_axis(cluster):
    """Principal axis of the object cluster (sign: upward); the vertical if the cluster has no clear long axis."""
    c = cluster - cluster.mean(0)
    w, V = np.linalg.eigh(c.T @ c / max(len(c) - 1, 1))
    if w[2] < 1.5 * w[1]:
        return UP.copy(), False
    a = V[:, 2]
    return (a if a[2] >= 0 else -a), True


def surface_normals(pts, centre, k=16):
    """PCA normals, oriented away from `centre` (the object centroid)."""
    k = min(k, len(pts))
    _, idx = cKDTree(pts).query(pts, k)
    nb = pts[idx] - pts[idx].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", nb, nb)
    _, V = np.linalg.eigh(C)
    n = V[:, :, 0]
    flip = np.einsum("ni,ni->n", n, pts - centre) < 0
    n[flip] *= -1
    return n


def normal_constraint(contact_normal, dirs, obj_ax):
    """('face', v) for unilateral, ('axis', v) or ('perp', v) for the closing axis, or None."""
    cn = contact_normal or "any"
    if cn in ("up", "down", "left", "right", "forward", "backward"):
        return ("face", dirs[cn])
    return {"left_right": ("axis", dirs["right"]), "forward_backward": ("axis", dirs["forward"]),
            "vertical": ("axis", UP), "object_axis": ("axis", obj_ax),
            "horizontal": ("perp", UP), "across_object_axis": ("perp", obj_ax)}.get(cn)


def rotation_axis(motion, obj_ax):
    rot = motion.get("rotation") if motion.get("type") == "rotate" else None
    if not isinstance(rot, dict):
        return None
    return obj_ax if rot.get("axis") == "object_axis" else UP.copy()


def _patch(P, n_out, extent_axes):
    if len(P) == 0:
        return dict(observed=False)
    ext = [round(1000 * float(np.ptp(P @ a)), 1) for a in extent_axes]
    return dict(observed=True, centre=np.round(P.mean(0), 4).tolist(), normal=np.round(n_out, 3).tolist(),
                extent_mm=ext, n_points=int(len(P)))


def pad_patches(T, width, part_pts):
    """Patches on the part under each finger pad of grasp T (world, G frame); normals point out of the part."""
    R, t = T[:3, :3], T[:3, 3]
    q = (part_pts - t) @ R
    band = (np.abs(q[:, 1]) <= PAD_HALF_W) & (np.abs(q[:, 2]) <= PAD_HALF_D)
    out = []
    for s in (+1, -1):
        sel = band & (s * q[:, 0] >= width / 2 - 0.006)
        out.append(_patch(part_pts[sel], s * R[:, 0], (R[:, 1], R[:, 2])))
    return out


class ContactGeometry:
    """Translate one Contact Beat track into ranked end-effector candidates with contact patches."""

    def __init__(self, taskgeo, dirs, tip=None):
        self.tg, self.dirs, self.tip = taskgeo, dirs, tip     # tip: TaskGeoTip (platform1 fingertip mode) or None

    def ground(self, track, scene_pts, T_w_cam, part_pts, cluster, *, return_atg=False):
        sp, mg = track["spatial_prior"], track["motion_goal"]
        obj_ax, has_axis = object_axis(cluster)
        cons = normal_constraint(sp.get("contact_normal"), self.dirs, obj_ax)
        rax = rotation_axis(mg, obj_ax)
        info = dict(contact_normal=sp.get("contact_normal"), constraint=None if cons is None else
                    [cons[0], np.round(cons[1], 3).tolist()], object_axis=np.round(obj_ax, 3).tolist(),
                    object_axis_from_shape=has_axis, rotation_axis=None if rax is None else np.round(rax, 3).tolist())
        if sp["contact_topology"] == "opposing":
            return self._opposing(scene_pts, T_w_cam, part_pts, cons, rax, info, return_atg=return_atg)
        return self._unilateral(sp, mg, part_pts, cluster, cons, info, scene_pts, T_w_cam, constraints=track.get('constraints'))

    # ---- two-finger contact: TaskGeo proposes, the constraints filter ----
    def _opposing(self, scene_pts, T_w_cam, part_pts, cons, rax, info, *, return_atg=False):
        c_tol, s_tol = math.cos(math.radians(TOL_DEG)), math.sin(math.radians(TOL_DEG))
        rules = []
        if cons is not None and cons[0] == "axis":
            rules.append("closing axis along " + info["contact_normal"])
        elif cons is not None and cons[0] == "perp":
            rules.append("closing axis perpendicular to the reference axis (" + info["contact_normal"] + ")")
        elif cons is not None and cons[0] == "face":
            rules.append("face word on an opposing contact: closing axis along it")
        if rax is not None:
            rules.append("preferred: approach along the rotation axis, so the turn is a wrist roll; fallback: any grasp, the arm turns it about the axis (derived from rotation)")
        info["derived_rules"] = rules

        def extra(T, width):
            x, z = T[:3, 0], T[:3, 2]
            if cons is not None and cons[0] in ("axis", "face") and abs(x @ cons[1]) < c_tol:
                return False, "closing axis violates contact_normal"
            if cons is not None and cons[0] == "perp" and abs(x @ cons[1]) > s_tol:
                return False, "closing axis violates contact_normal"
            if rax is not None and abs(z @ rax) < c_tol:
                return False, "approach not along the rotation axis"
            return True, None

        top_down = not (cons is not None and cons[0] == "axis" and abs(cons[1][2]) > 0.9)
        cands, tinfo = self.tg.plan(scene_pts, T_w_cam, part_pts, top_down=top_down, extra=extra, return_atg=return_atg)
        info["taskgeo"] = tinfo
        tagged = [(c, "wrist" if rax is not None else None) for c in cands]
        if rax is not None:                                   # fallback: any grasp, the arm turns it about the axis
            wrist_rule = rax

            def extra_arm(T, width):
                nonlocal rax
                rax_saved, rax = rax, None
                try:
                    return extra(T, width)
                finally:
                    rax = rax_saved
            cands2, tinfo2 = self.tg.plan(scene_pts, T_w_cam, part_pts, top_down=top_down, extra=extra_arm)
            info["taskgeo_arm_rotation_fallback"] = tinfo2
            tagged += [(c, "arm") for c in cands2 if abs(c["T"][:3, 2] @ wrist_rule) < math.cos(math.radians(TOL_DEG))]
        if rax is not None:                                   # the arm layer checks 20 of each kind at most
            tagged = [t for t in tagged if t[1] == "wrist"][:20] + [t for t in tagged if t[1] == "arm"][:20]
        out = []
        for c, how in tagged:
            T = c["T"]
            item = dict(kind="opposing", T=T, width=c["width"], approach=T[:3, 2].copy(), score=c["score"],
                        rank=c["rank"], source=c["source"], patches=pad_patches(T, c["width"], part_pts),
                        symmetric=True, rotate_by=how)
            if "atg" in c:
                item["atg"] = c["atg"]
            out.append(item)
        if not out:
            info["error"] = "DIRECTION_UNSATISFIABLE" if tinfo.get("n_ranked", 0) == 0 and cons is not None \
                else (tinfo.get("reason") or "NO_ANTIPODAL_PAIR")
        return out, info

    # ---- one-sided contact: closed fingertips onto the face that contact_normal names ----
    def _unilateral(self, sp, mg, part_pts, cluster, cons, info, scene_pts, T_w_cam, constraints=None):
        # General Exterior Trailing-Face Rule for horizontal pushes (drawers, hinged doors, sliders):
        # Restrict contact region to the outer trailing surface along -d_push so fingertips push the
        # outer front face (never reaching inside an open drawer or behind a door!).
        d_push, _ = self._tip_direction(sp, mg, cons)
        d_push = d_push / max(float(np.linalg.norm(d_push)), 1e-9)
        part_use = part_pts
        if abs(float(d_push[2])) < 0.45 and len(part_pts) >= 20:
            d_xy = np.array([d_push[0], d_push[1], 0.0])
            d_xy /= max(float(np.linalg.norm(d_xy)), 1e-9)
            proj = part_pts @ d_xy
            span = float(np.percentile(proj, 95) - np.percentile(proj, 5))
            if span > 0.055:
                p_trail = float(np.percentile(proj, 8))
                # Keep exterior trailing band (outer ~4.5cm face)
                m_trail = proj <= p_trail + 0.045
                if int(m_trail.sum()) >= 12:
                    part_use = part_pts[m_trail]
                    info["exterior_trailing_face"] = dict(span_m=round(span, 3), kept=int(m_trail.sum()))
            # If wrench asks for maximize_torque around pivot_side (hinged door), prefer outer 55% far from hinge!
            wr = (constraints or {}).get("wrench") or {}
            if wr.get("mode") == "maximize_torque":
                ps = self.dirs.get(wr.get("pivot_side") or "none", np.zeros(3))
                if float(np.linalg.norm(ps)) > 0.5 and len(part_use) >= 16:
                    ps_u = ps / float(np.linalg.norm(ps))
                    p_hinge = part_use @ ps_u
                    p_cut = float(np.percentile(p_hinge, 35))
                    m_far = p_hinge <= p_cut
                    if int(m_far.sum()) >= 10:
                        part_use = part_use[m_far]
                        info["max_torque_far_from_hinge"] = dict(pivot_side=wr.get("pivot_side"), kept=int(m_far.sum()))
        tip_out = []
        if self.tip is not None:
            tip_out = self._tip(sp, mg, part_use, cluster, cons, info, scene_pts, T_w_cam) or []
        if tip_out:
            return tip_out, info
        # Clean horizontal trailing-face fingertip push fallback (ONLY when TaskGeo tip returns no rankable candidate)
        if abs(float(d_push[2])) < 0.45 and len(part_use) >= 8:
            d_xy = np.array([d_push[0], d_push[1], 0.0])
            d_xy /= max(float(np.linalg.norm(d_xy)), 1e-9)
            # Contact center on exterior trailing face, vertically centered on upper-middle of face
            p_c = np.median(part_use, axis=0)
            p_c[2] = float(np.clip(np.percentile(part_use[:, 2], 60), 0.04, 0.25))
            z = d_xy  # fingertips point along +d_push into the face
            out = []
            # Try horizontal AND slightly downward-pitched wrist orientations (reachable even near robot base!)
            for pitch_deg in (0, 15, 30, 45):
                pr = math.radians(pitch_deg)
                z_p = math.cos(pr) * d_xy + math.sin(pr) * np.array([0.0, 0.0, -1.0])
                z_p /= max(float(np.linalg.norm(z_p)), 1e-9)
                ref = np.array([0.0, 0.0, 1.0]) if abs(float(z_p[2])) < 0.92 else np.array([1.0, 0.0, 0.0])
                y0 = np.cross(z_p, ref); y0 /= max(float(np.linalg.norm(y0)), 1e-9)
                x0 = np.cross(y0, z_p)
                for roll_deg in (0, 90, -90, 180):
                    ang = math.radians(roll_deg)
                    x = math.cos(ang) * x0 + math.sin(ang) * y0
                    y = np.cross(z_p, x)
                    T = np.eye(4)
                    T[:3, :3] = np.column_stack([x, y, z_p])
                    T[:3, 3] = p_c - FINGER_FRONT * z_p
                    out.append(dict(kind="unilateral", T=T, width=0.0, approach=z_p.copy(), score=1.0 - 0.01 * pitch_deg,
                                    rank=len(out), source="trailing_face_push", symmetric=False, tip_task="push",
                                    patches=[_patch(part_use[:20], -d_xy, (x, y))]))
            info["fallback"] = "TaskGeo fingertip mode gave no rankable candidate: trailing-face geometric fallback"
            return out, info
        if cons is not None and cons[0] == "face":
            face = cons[1]
        else:
            a = self.dirs.get(sp.get("action_direction") or "none", np.zeros(3))
            face = -a if np.any(a) else UP.copy()
            info["derived_rules"] = ["face normal taken opposite to action_direction"]
        n = surface_normals(part_pts, cluster.mean(0))
        sel = part_pts[n @ face > math.cos(math.radians(35))]
        rule = "points whose surface normal is within 35 deg of the face direction"
        if len(sel) < 8:
            s = part_pts @ face
            sel, rule = part_pts[s > s.max() - 0.004], "extreme points along the face direction (normals too noisy)"
        c0 = sel[cKDTree(sel).query(sel.mean(0))[1]]
        patch_pts = sel[np.linalg.norm(sel - c0, axis=1) <= 0.012]
        p = patch_pts.mean(0)
        z = -face / np.linalg.norm(face)
        info["patch_rule"] = rule
        ref = UP if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
        x0 = np.cross(ref, z)
        x0 /= np.linalg.norm(x0)
        out = []
        for yaw in np.radians(np.arange(0, 360, 30)):
            x = math.cos(yaw) * x0 + math.sin(yaw) * np.cross(z, x0)
            T = np.eye(4)
            T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
            T[:3, 3] = p - FINGER_FRONT * z
            out.append(dict(kind="unilateral", T=T, width=0.0, approach=z, score=None, rank=len(out), source="surface",
                            patches=[_patch(patch_pts, face, (x, np.cross(z, x)))], symmetric=False))
        return out, info

    def _tip_direction(self, sp, mg, cons):
        """Tool motion direction: the action direction, else the motion direction, else into the named face."""
        for key in (sp.get("action_direction"), mg.get("direction")):
            a = self.dirs.get(key or "none")
            if a is not None and np.any(a):
                return np.asarray(a, float), "action_direction" if key == sp.get("action_direction") else "motion direction"
        if cons is not None and cons[0] == "face":
            return -np.asarray(cons[1], float), "into the contact_normal face"
        return -UP, "default press"

    def _tip(self, sp, mg, part_pts, cluster, cons, info, scene_pts, T_w_cam):
        """TaskGeo platform1 fingertip mode: push (horizontal) or press (down) with both closed finger fronts."""
        d, src = self._tip_direction(sp, mg, cons)
        d = d / np.linalg.norm(d)
        if d[2] < -0.7:
            task = "press"
        elif np.linalg.norm(d[:2]) > 0.3:
            task = "push"
        else:
            info["taskgeo_tip"] = dict(skipped=f"direction {np.round(d, 2).tolist()} is neither horizontal nor down")
            return []
        normals = surface_normals(part_pts, cluster.mean(0))
        if cons is not None and cons[0] == "face":                 # contact_normal names the face: keep those sites
            keep = normals @ cons[1] > math.cos(math.radians(45))
            if keep.sum() >= 8:
                part_pts, normals = part_pts[keep], normals[keep]
        cam = T_w_cam[:3, 3]
        view = cam - part_pts.mean(0)
        view /= np.linalg.norm(view)
        cands, tinfo = self.tip.plan(task, d, part_pts, normals, scene_pts, view)
        info["taskgeo_tip"] = dict(tinfo, direction_source=src)
        if task == "push" and not cands:
            return self._side_push(d, part_pts, normals, scene_pts, info)
        info["derived_rules"] = [f"TaskGeo fingertip {task} along {np.round(d, 2).tolist()} ({src}); "
                                 "sites inside the mu=0.4 friction cone, sweep stop, rich-network contact patch"]
        out = []
        for i, c in enumerate(cands[:30]):
            T, z = c["T"], c["T"][:3, 2]
            pc = c["contact_world"] if c["contact_world"] is not None else T[:3, 3] + FINGER_FRONT * z
            near = part_pts[np.linalg.norm(part_pts - pc, axis=1) <= 0.012]
            out.append(dict(kind="unilateral", T=T, width=0.0, approach=z.copy(), score=c["score"], rank=i,
                            source=f"taskgeo_tip_{task}", symmetric=False, tip_task=task,
                            patches=[_patch(near if len(near) else pc[None], -z, (T[:3, 0], T[:3, 1]))],
                            tip=dict(contact_world=np.round(pc, 4).tolist(), clearance_mm=None if c["clearance_m"] is None
                                     else round(1000 * c["clearance_m"], 1), area_mm2=round(c["area_mm2"], 1),
                                     variant=c["variant"])))
        return out

    def _side_push(self, d, part_pts, normals, scene_pts, info):
        """Fingers pointing down, closed, swept sideways along d: the push for objects too low for TaskGeo's
        horizontal front-face pose (gripper_cheap's body is 44 mm tall, so that pose needs ~25 mm of contact height).
        Contact = outer face of the leading finger, fingertip 6 mm above the table, sites on the face that d pushes."""
        d = np.array([d[0], d[1], 0.0])
        d /= np.linalg.norm(d)
        face = normals[:, :2] @ -d[:2] > math.cos(math.radians(45))
        sites = part_pts[face] if face.sum() >= 5 else part_pts[part_pts[:, :2] @ d[:2] < np.percentile(part_pts[:, :2] @ d[:2], 5)]
        c = part_pts.mean(0)
        lat = np.cross(UP, d)
        off = np.abs((sites - c) @ lat)                       # through the centroid line first: least turning
        order = np.argsort(off)
        lead = SIDE_HALF_JAW + FINGER_THICK                   # leading finger's outer face from the TCP along d
        top = float(np.percentile(part_pts[:, 2], 95))
        z_tip = float(np.clip(top - 0.012, 0.003, 0.03))      # low on the side face: a 16 mm T gets a 3 mm fingertip
        out, used = [], []
        for i in order:
            p = sites[i]
            if any(np.linalg.norm((p - q)[:2]) < 0.012 for q in used):
                continue
            used.append(p)
            for name, x in (("closing axis along d", d), ("closing axis across d", lat)):
                T = np.eye(4)
                T[:3, :3] = np.column_stack([x, np.cross(-UP, x), -UP])
                reach = lead if name == "closing axis along d" else FINGER_W / 2
                xy = p[:2] - (reach + 0.004) * d[:2]
                T[:3, 3] = [xy[0], xy[1], z_tip + FINGER_FRONT]
                out.append(dict(kind="unilateral", T=T, width=0.0, approach=-UP.copy(), press_dir=d.copy(), score=None,
                                rank=len(out), source="side_push", symmetric=False, tip_task="push",
                                patches=[_patch(part_pts[np.linalg.norm(part_pts - p, axis=1) <= 0.012], -d, (lat, UP))],
                                tip=dict(contact_world=np.round(p, 4).tolist(), pose=name)))
            if len(used) >= 6:
                break
        info["fallback"] = ("TaskGeo front-face push had no rankable candidate (" + json.dumps(info["taskgeo_tip"].get("rejections"))
                            + "): fingers-down sideways push, fingertip at %.0f mm" % (1000 * z_tip))
        return out
