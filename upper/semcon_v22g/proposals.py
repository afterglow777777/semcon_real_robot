"""RGB-D candidates. All quantities in table frame, metres unless stated."""

import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from .guard import matches, norm, ref_value
from .spatial import GeometryNA, free_pixel, need, pixels, table_height, valid

# version_g: non-placement beats, parts and compartments are grounded on the whole image, not on
# object crops, so a part (knob, handle, drawer front) or an object merged with its neighbours stays reachable.
PROMPT_FULL = """You ground one robot manipulation query in the image. Coordinates are integers in 0..1000 of the image, origin top left; boxes are [left,top,right,bottom]. Return ONLY JSON {"items":[ONE item]}.
Item: {"source":box,"target":box or null,"region_box":box or null,"constraints":{"s0":box or null},"trajectory":{...}}.
source: tight box of the object, or of the articulated part, that the hand moves (a drawer front, a door, a knob, a lid); null for keep. region_box: the small part the fingers touch (handle, knob, edge), null when any grasp on the source works. target: for a placement the opening or support that receives the object (for a compartment only its opening), otherwise null. Return every constraint key with a box, or null if it is not visible.
For slide, push, pull, lift or sliding joints use trajectory={"kind":"line","direction":[right,forward,up]}. For a dial or knob use {"kind":"turn","through":[x,y],"axis_hint":[right,forward,up],"sense":1,"normal_from_face":true}; for a hinge use "normal_from_face":false and "axis_end":[x,y] on the hinge line. For a placement use {"kind":"to_point","point":[x,y],"enter":[right,forward,up]} where point is where the object should end. Directions: right, forward away from the camera, up. No prose."""

# version_g: top-entry container model applies only when the central region shows a floor below the rim.
# Measured on saved frames: open baskets ~0.01, closed tops (microwave body, cabinet) 0.88-1.00,
# a basket holding a tall carton 0.31.
NEAR_TOP_NA = 0.6
MAX_DEPTH_GAP_M = 0.012  # Tolerate small stereo holes near a measured support.


def tabletop(o, visible=None):
    if visible is None:
        visible = valid(o)
    z = o.Pw[:, :, 2]
    sample = z[::4, ::4][visible[::4, ::4]]
    sample = sample[np.abs(sample) < 0.04]
    if len(sample) < 100:
        return 0.0
    levels, counts = np.unique(np.round(sample, 3), return_counts=True)
    return float(levels[counts.argmax()])


class Candidates:
    """Gallery IDs index entries. Entry numbers index the original V3 SAM masks."""

    def __init__(self, o, masks):
        self.o = o
        self.visible = valid(o)
        self.z = tabletop(o, self.visible)
        # Freeze the original ordering before V3 adds any derived constraint masks.
        self.masks = tuple(np.asarray(m, dtype=bool) for m in masks)
        self.covered = np.zeros_like(self.visible)
        entries = []
        for i, m in enumerate(self.masks, 1):
            need(m.shape == self.visible.shape, "SAM mask must cover the full image")
            self.covered |= m
            if np.count_nonzero(m & self.visible) < 20:
                continue
            # Keep the RGB boundary even if stereo depth has holes along the rim.
            x, y, w, h = cv2.boundingRect(m.view(np.uint8))
            entries.append((np.count_nonzero(m), i, [x, y, x + w, y + h]))
        # A depth component can span several touching instances. Retain SAM identities
        # and add uncovered components only. A depth proposal must still pass box SAM.
        largest = sorted(entries, key=lambda e: -e[0])[:16]
        self.components = {}
        if len(largest) < 16:
            dz = table_height(o.Pw, self.visible)
            elevated = self.visible & (dz > 0.0055) & (dz < 0.38)
            h, w = elevated.shape
            _, labels, stats, _ = cv2.connectedComponentsWithStats(elevated.view(np.uint8))
            for i in np.argsort(-stats[:, 4]):
                if not i:
                    continue
                x, y, a, b, count = stats[i].tolist()
                if count < max(80, h * w * 0.00035) or len(largest) >= 16:
                    break
                if a > w * 0.55 or b > h * 0.65 or min(a, b) < 7 or y < 2:
                    continue
                area = np.s_[y:y + b, x:x + a]
                component = labels[area] == i
                if np.count_nonzero(component & self.covered[area]) > 0.10 * count:
                    continue
                box = [x, y, x + a, y + b]
                self.components[tuple(box)] = (area, component)
                largest.append((count, None, box))
        self.entries = sorted(largest, key=lambda e: e[2][0])

    def gallery(self):
        g = Image.new("RGB", (4 * 200, max(1, math.ceil(len(self.entries) / 4)) * 204), "#262b30")
        im = Image.fromarray(self.o.rgb)
        d = ImageDraw.Draw(g)
        for family in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
            try:
                font = ImageFont.truetype(family, 22)
                break
            except OSError:
                continue
        else:
            font = ImageFont.load_default()
        for j, (_, _, b) in enumerate(self.entries):
            x, y, X, Y = b
            c = im.crop((x - 5, y - 5, X + 5, Y + 5))
            c = c.resize(
                tuple(max(1, round(a * 166 / max(c.size))) for a in c.size), Image.Resampling.BICUBIC
            )
            xx, yy = 200 * (j % 4), 204 * (j // 4)
            g.paste(c, (xx + 100 - c.width // 2, yy + 84 - c.height // 2))
            d.text((xx + 68, yy + 170), f"ID {j + 1}", fill="white", font=font)
        return g

    def number(self, v):
        """Return a 1-based Scene mask number, or None for a box/absent reference."""
        v = ref_value(v)
        if v is None or (isinstance(v, (list, tuple)) and len(v) == 4):
            return None
        need(type(v) is int and 1 <= v <= len(self.entries), f"invalid candidate ID {v}")
        return self.entries[v - 1][1]

    def get(self, v):
        v = ref_value(v)
        number = self.number(v)
        if number is not None:
            return self.entries[v - 1][2], self.masks[number - 1] & self.visible
        if type(v) is int:
            b = self.entries[v - 1][2]
            area, component = self.components[tuple(b)]
            mask = np.zeros_like(self.visible)
            mask[area] = component
            return b, mask
        b = pixels(self.o, v, 4)
        x, y, X, Y = b
        mask = np.zeros_like(self.o.valid)
        mask[y:Y, x:X] = True
        return b, mask & self.visible


def extent(p):
    return np.quantile(p, [0.02, 0.98], axis=0)


def resolve_constraints(sc, c, q, g, src, tgt, tm, log):
    result = {"stay_off": [], "leave_behind": []}
    provided = g.get("constraints") or {}
    need(isinstance(provided, dict), "constraints must map ID to reference")
    for key, name in q["constraints"].items():
        kind = "stay_off" if key[0] == "s" else "leave_behind"
        rec = dict(id=key, name=name, status="unresolved")
        log.append(rec)
        parts = set(norm(name))
        # A support can be touched by the payload. Do not forbid the whole destination.
        if kind == "stay_off" and parts and parts <= set("table desk tabletop surface worktop counter".split()):
            rec.update(status="support_surface", z=c.z)
            continue
        if kind == "stay_off" and tgt and matches(name, q.get("anchor") or q["destination"]):
            rec.update(status="reference_clearance" if q.get("anchor") else "support_surface", box=tgt)
            continue
        v = ref_value(provided.get(key))
        if v is None:
            rec.update(status="not_visible")
            raise ValueError(f"constraint {key} ({name}) not visible")
        number = c.number(v)
        b, m = c.get(v)
        # Distinct shell/contents masks may have identical boxes.
        same_source = src == b and number == c.number(g.get("source"))
        same_target = tgt == b and number == c.number(g.get("target"))
        if (
            kind == "stay_off"
            and same_target
            and ("rim" in parts or "edge" in parts)
            and (parts <= {"rim", "edge"} or parts & set(norm(q["destination"])))
        ):
            z = sc.obs.Pw[:, :, 2]
            need(tm.sum() > 20, "rim depth unavailable")
            rim = tm & (z >= np.quantile(z[tm], 0.85))
            need(rim.sum() > 20, "rim unresolved")
            sc.masks.append(rim)
            result[kind].append(dict(name=name, numbers=[len(sc.masks)], box=tgt))
            rec.update(status="rim_mask", box=tgt)
            continue
        if number is None:
            m &= np.asarray(sc.mask(dict(numbers=[], box=b), name), dtype=bool)
            need(m.sum() >= 5, f"constraint {key} ({name}) has no usable depth")
        if same_source and parts == {"body"} and kind == "stay_off":
            need(g.get("part_px") or g.get("region_box"), "body constraint needs a contact part")
            body = m.copy()
            x, y, X, Y = g.get("part_px") or pixels(sc.obs, g.get("region_box"), 4)
            body[y:Y, x:X] = False
            need(body.sum() > 100, "unresolved body")
            sc.masks.append(body)
            result[kind].append(dict(name=name, numbers=[len(sc.masks)], box=src))
            rec.update(status="body_mask", box=src)
            continue
        need(not same_source, "constraint points to moving object: " + name)
        if number is None:
            sc.masks.append(m)
            number = len(sc.masks)
        result[kind].append(dict(name=name, numbers=[number], box=b))
        rec.update(status="v3_mask", number=number, box=b)
    return result


def _footprint(c, tm, lo, hi):
    """Inspect all measured points over the footprint, including carved-out SAM children."""
    p = c.o.Pw
    region = c.visible & (lo[0] <= p[..., 0]) & (p[..., 0] <= hi[0])
    region &= (lo[1] <= p[..., 1]) & (p[..., 1] <= hi[1])
    return p[region], c.covered[region] & ~tm[region]


def slot(center, margin, radius, obs, shared, occupied, obstacles, plane_tree=None, peer_zones=None, arm=None,
         arm_base_xy=None):
    """Prefer the support centre. Reserve a second lateral slot when sharing.
    Once obstacle clearance suffices, never reward pushing toward a far edge.
    """
    need(min(margin) > 0, "no footprint clearance")
    lateral = np.asarray(obs.dirs["right"])[:2]
    offsets = np.mgrid[-1:1:21j, -1:1:21j].reshape(2, -1).T * margin
    options = center + offsets
    ideal = center.copy()
    score = np.zeros(len(options))
    available = np.ones(len(options), dtype=bool)
    if plane_tree is not None:
        available &= plane_tree.query(options)[0] <= MAX_DEPTH_GAP_M
    if arm_base_xy is not None:
        r_opts = np.linalg.norm(options - np.asarray(arm_base_xy, float)[:2][None, :], axis=1)
        available &= r_opts <= 0.505
        score += 0.45 * np.maximum(0.0, r_opts - 0.41)
    for p_xy, p_r in (peer_zones or ()):
        peer_d = np.linalg.norm(options - np.asarray(p_xy, float)[:2], axis=1)
        available &= peer_d >= (float(p_r) + max(radius, 0.026) + 0.004)
    if len(occupied):
        previous = np.asarray(occupied)
        side = np.sign((previous.mean(0) - center) @ lateral)
        ideal -= lateral * (side if side != 0 else (-1.0 if arm == "right" else 1.0)) * radius
        gap = cKDTree(previous).query(options)[0]
        available &= gap >= radius * 1.55
    elif shared:
        arm_sign = -1.0 if arm == "left" else (1.0 if arm == "right" else -1.0)
        ideal += lateral * arm_sign * radius
    if len(obstacles):
        sep = cKDTree(obstacles).query(options)[0]
        available &= sep >= radius
        score += np.maximum(0, radius + 0.008 - sep)
    need(available.any(), "no unoccupied slot with support clearance")
    score += np.linalg.norm(options - ideal, axis=1)
    score[~available] = np.inf
    return options[int(score.argmin())]


def placement(sc, c, q, g, tgt, tm, radius, avoid, notes):
    """Return a measured anchor pixel and metric offset, plus postcondition zone."""
    o = sc.obs
    p = o.Pw
    t = g["trajectory"]
    if not tgt:
        need(
            not q.get("anchor") and q["motion_kind"] not in ("place_inside", "insert") and t.get("free_box"),
            "missing target",
        )
        uv = free_pixel(o, pixels(o, t["free_box"], 4), radius, avoid)
        goal = sc.at(uv, "free space")
    else:
        tm = tm & c.visible
        need(tm.sum() > 100, "target depth unavailable")
        cloud = p[tm]
        low, high = extent(cloud)
        need(np.max(high[:2] - low[:2]) < 0.70, "ambiguous target, localize tighter")
        center = (low + high) / 2
        if q.get("anchor"):
            axis, sign = {"right_of": ("right", 1), "left_of": ("right", -1),
                          "behind": ("forward", 1), "in_front_of": ("forward", -1)}[q["relation"]]
            d = np.array(o.dirs[axis]) * sign
            edge = np.quantile((cloud - center) @ d, 0.985)
            aim = center + d * (edge + radius + 0.022)
            allowed = c.visible & (np.abs(p[:, :, 2] - c.z) < 0.006)
            for x, y, X, Y in avoid:
                allowed[y:Y, x:X] = False
            # Distance field in table coordinates. Unknown grid cells remain blocked.
            from scipy.ndimage import distance_transform_edt

            v, u = np.where(
                allowed & (np.abs(p[:, :, 0] - aim[0]) < 0.18) & (np.abs(p[:, :, 1] - aim[1]) < 0.18)
            )
            need(len(u) > 50, "no visible table beside reference")
            xy = p[v, u, :2]
            ij = np.rint((xy - aim[:2]) / 0.005).astype(int) + 40
            grid = np.zeros((81, 81), bool)
            grid[tuple(ij.T)] = True
            clear = distance_transform_edt(grid)[tuple(ij.T)] * 0.005
            dist = np.linalg.norm(xy - aim[:2], axis=1)
            dist[(clear < radius + 0.009) | ((xy - center[:2]) @ d[:2] < edge + radius + 0.006)] = np.inf
            j = int(dist.argmin())
            need(dist[j] < 0.085, "no free patch next to anchor")
            uv = [int(u[j]), int(v[j])]
            goal = sc.at(uv, "relative placement")
        else:
            inside = q["motion_kind"] in ("place_inside", "insert")
            if inside:
                # Visible top perimeter supplies a metric boundary; do not use the front wall depth as floor.
                # Include lower side/front tray walls when a back lip touches a taller cabinet housing.
                z_low_c = float(np.quantile(cloud[:, 2], 0.15))
                rim_cut = min(float(np.quantile(cloud[:, 2], 0.80)), z_low_c + 0.032)
                rim = cloud[cloud[:, 2] >= rim_cut]
                if len(rim) < 20:
                    rim = cloud[cloud[:, 2] >= np.quantile(cloud[:, 2], 0.80)]
                lo, hi = extent(rim)
                center[:2] = (lo[:2] + hi[:2]) / 2
                footprint, child = _footprint(c, tm, lo, hi)
                middle = (np.abs(footprint[:, :2] - center[:2]) < (hi[:2] - lo[:2]) * 0.42).all(1)
                inner = footprint[middle]
                floor = footprint[middle & ~child]
                # Applicability first (does this look like an opening from above at all), safety second.
                near_top = float(np.mean(inner[:, 2] > hi[2] - 0.018)) if len(inner) else 1.0
                notes["near_top_fraction"] = round(near_top, 3)
                if len(floor) <= 25 or near_top >= NEAR_TOP_NA or np.quantile(floor[:, 2], 0.1) >= hi[2] - 0.018:
                    raise GeometryNA(
                        f"no opening visible from above (near-top fraction {near_top:.2f}); top-entry model not applicable"
                    )
                z = float(np.quantile(floor[:, 2], 0.10))
                margin = (hi[:2] - lo[:2]) / 2 - radius - 0.005
                need(min(margin) > 0, "opening too narrow or occluded")
                offsets = np.mgrid[-1:1:19j, -1:1:19j].reshape(2, -1).T * margin
                options = center[:2] + offsets
                # Tolerate small stereo holes and molded bottom ribs (<= +22 mm on container mask),
                # while keeping all carved-out foreign objects/overhangs (`child`) and tall walls (> +32 mm) blocked.
                base = floor[floor[:, 2] <= z + 0.022, :2]
                available = cKDTree(base).query(options)[0] <= MAX_DEPTH_GAP_M
                r_opts = None
                if q.get("arm_base_xy") is not None:
                    r_opts = np.linalg.norm(options - np.asarray(q["arm_base_xy"], float)[:2][None, :], axis=1)
                    available &= r_opts <= 0.505
                for p_xy, p_r in (q.get("peer_zones") or ()):
                    peer_d = np.linalg.norm(options - np.asarray(p_xy, float)[:2], axis=1)
                    available &= peer_d >= (float(p_r) + max(radius, 0.026) + 0.004)
                occ = footprint[child | (middle & (footprint[:, 2] > z + 0.032)), :2]
                if q.get("occupied_xy"):
                    occ = np.vstack([occ, q["occupied_xy"]])
                score = -np.linalg.norm(offsets, axis=1)
                if len(occ):
                    sep = cKDTree(occ).query(options)[0]
                    available &= sep >= radius
                    score = sep + 0.15 * score
                elif q.get("shared"):
                    ideal = np.zeros(2)
                    ideal[margin.argmax()] = -0.80 * margin.max()
                    score = -np.linalg.norm(offsets - ideal, axis=1)
                if r_opts is not None:
                    score = score - 0.55 * np.maximum(0.0, r_opts - 0.41) - 0.12 * r_opts
                if (q.get("shared") or r_opts is not None) and q.get("arm") in ("left", "right"):
                    lateral = np.asarray(o.dirs["right"])[:2]
                    arm_sign = -1.0 if q["arm"] == "left" else 1.0
                    score = score + 0.28 * (offsets @ (lateral * arm_sign))
                need(available.any(), "container has no visible free slot")
                center[:2] = options[np.argmax(np.where(available, score, -np.inf))]
                # V3 solves IK here, then ease_in lowers until support is felt.
                # Use the local tray wall rim around the chosen slot so a taller cabinet roof behind a half-open
                # drawer does not force an unreachable hover height.
                near_rim = rim[np.linalg.norm(rim[:, :2] - center[:2], axis=1) <= (radius + 0.065)]
                local_rim_z = float(np.quantile(near_rim[:, 2], 0.90)) if len(near_rim) >= 15 else float(hi[2])
                eff_rim_z = float(np.clip(local_rim_z, z + 0.032, float(hi[2])))
                notes["rim_z"] = eff_rim_z
                notes["inside_observed_z"] = z
                goal = np.r_[center[:2], eff_rim_z + 0.006]
            else:
                # Horizontal support (plate, table, or flat top of another object for stacking).
                levels, count = np.unique(np.round(cloud[:, 2], 3), return_counts=True)
                z = levels[count.argmax()]
                plane = cloud[np.abs(cloud[:, 2] - z) < 0.005]
                need(len(plane) > 60, "unresolved support")
                lo, hi = extent(plane)
                span_xy = hi[:2] - lo[:2]
                need(min(span_xy) > 0.018, "small or edge-on support")
                goal = np.r_[(lo[:2] + hi[:2]) / 2, z]
                footprint, child = _footprint(c, tm, lo, hi)
                occ = footprint[child | (footprint[:, 2] > z + 0.03), :2]
                notes["support_bounds"] = [lo[:2].tolist(), hi[:2].tolist()]
                plane_tree = cKDTree(plane[:, :2])
                blind = plane_tree.query(goal[:2])[0] > MAX_DEPTH_GAP_M
                margin = span_xy / 2 - radius - 0.003
                if min(margin) > 0 and (len(occ) or blind or q.get("shared") or q.get("occupied_xy") or q.get("peer_zones") or q.get("arm_base_xy") is not None):
                    goal[:2] = slot(
                        goal[:2], margin, radius, o, q.get("shared"), q.get("occupied_xy", []), occ, plane_tree,
                        peer_zones=q.get("peer_zones"), arm=q.get("arm"), arm_base_xy=q.get("arm_base_xy"),
                    )
            v, u = np.where(tm)
            j = int(np.linalg.norm(cloud - goal, axis=1).argmin())
            uv = [int(u[j]), int(v[j])]
    basis = np.column_stack([o.dirs[k] for k in ("right", "forward", "up")])
    shift = np.linalg.solve(basis, goal - sc.at(uv, "support anchor")) * 100
    need(np.linalg.norm(shift) < 16, "unobserved placement")
    notes["zone"] = [*goal.tolist(), max(0.026, radius * 0.91)]
    notes["anchor_px"] = uv
    if "inside_observed_z" in notes:
        notes["zone"][2] = notes["inside_observed_z"]
    return uv, shift.tolist()
