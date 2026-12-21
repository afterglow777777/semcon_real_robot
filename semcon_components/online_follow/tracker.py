"""Rigid tracking of one thing from its first look. No CAD, no name, no colour threshold, no simulator state.

Every look ends in one of three answers, decided by the same ray test. The reference is placed at the fitted pose and each of
its points that should face the camera is compared with the depth measured at its pixel:
    match      the surface is there
    hidden     something that is not the thing itself is in front of it
    other      the ray ends elsewhere: the surface is not where the pose says
whole          as many points match as in the first look, and they look the same: the pose is new
hidden         not whole, and something nearer stands at the outline or on the rays: the pose is kept, only its age grows
changed        not whole, and nothing is in front: the shape is no longer the one of the first look
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..state import Frame, ObjectState, inverse, rigid
from .registration import Reference, align, thin
from .sight import Shape, Sight


@dataclass(frozen=True)
class TrackerConfig:
    whole_share: float = 0.80        # share of matching points against the first look; less (more than 20 % hidden) does not count
    unexplained: float = 0.05        # share of rays that contradict the pose, beyond those of the first look
    alike: float = 0.5               # correlation of the brightness with the first look, against that of a look at rest
    tilt_deg: float = 15.0           # lean against the first look at which the grasps of the first look are void
    fit_rms: float = 0.004           # m, surface residual of a look that counts
    depth_tol: float = 0.007         # m at 1 m distance, grows with the square of the distance like stereo noise
    jump: float = 0.012              # m, depth step at the outline that counts as something in front
    confirm: int = 2                 # looks in a row that must agree before a shape counts as changed
    eps_floor: float = 0.003         # m, least error admitted for one look
    points: int = 700
    voxel: float = 0.002
    near_tol: float = 0.006          # m, point-to-reference proximity counted in `share`
    void_on_unsure: bool = True      # False on live D435i so transient motion blur / fast pushes hold & re-acquire instead of voiding
    void_on_tilt: bool = True        # False on live D435i so tilted objects are followed in 6-DOF (or paused) instead of permanently voided
    ignore_robot_occlusion: bool = False  # True on live robot so own gripper/wrist self-mask does not blind close-range tracking


@dataclass(frozen=True)
class Track:
    state: ObjectState               # pose of the last whole look, its time, eps0, w
    visible: bool                    # was THIS look whole
    status: str                      # tracking | occluded | lost | unsure | invalidated_tilt
    age_s: float
    info: dict = field(default_factory=dict)


class RigidTracker:
    def __init__(self, masks, *, up=(0, 0, 1.0), parent=None, config=TrackerConfig()):
        """masks: factory (rgb, mask) -> callable(rgb) -> (mask of a crop, its corner, score), e.g. Sam2Track bound to its
        weights. up: direction against which a lean is measured."""
        self.make, self.cfg, self.parent = masks, config, parent
        self.up = np.asarray(up, float) / np.linalg.norm(up)
        self._last_rob_frac = 0.0
        self._last_ext_hidden = 0.0
        self._aux_seg = None
        self._aux_source = None

    # ---------------------------------------------------------------------------------------------- one look
    def _lift(self, f: Frame, m, at):
        """Points (base frame), brightness and outline of the masked pixels, and what stands next to them."""
        x0, y0 = at
        s = np.s_[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        z = np.nan_to_num(f.depth[s]).astype(np.float32)
        rob_near = bool(self.cfg.ignore_robot_occlusion and f.robot is not None and f.robot[s].any())
        if f.robot is not None:
            m = m & ~f.robot[s]
        m = m.astype(np.uint8)
        min_mask_px = 25 if rob_near else 60
        if m.sum() < min_mask_px:
            return None
        n, blob, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 2:                                              # specks of the mask; two halves of a thing stay
            keep = np.flatnonzero(st[1:, 4] >= 0.1 * st[1:, 4].max()) + 1
            m = np.isin(blob, keep).astype(np.uint8)
        k3 = np.ones((3, 3), np.uint8)
        far = np.where(z > 0, z, 9).astype(np.float32)
        smooth = (cv2.dilate(z, k3) - cv2.erode(far, k3)) < 0.02 * np.maximum(z, 0.3)
        inner = cv2.erode(m, k3, borderValue=0)
        ok = (inner > 0) & (z > 0) & smooth
        ring = ok & (cv2.erode(inner, np.ones((5, 5), np.uint8), borderValue=0) == 0)
        # the outline is the thing's own only where what lies outside is not nearer
        border = (m > 0) & (cv2.erode(m, k3, borderValue=1) == 0)
        outside = np.where(m > 0, 9, far).astype(np.float32)
        if f.robot is not None:
            outside[f.robot[s]] = 0
        near = cv2.erode(outside, np.ones((9, 9), np.uint8), borderValue=9)
        own = cv2.dilate(np.where(ok, z, 0).astype(np.float32), np.ones((7, 7), np.uint8))
        front = near < own - self.cfg.jump
        nb = int(border.sum())
        cut = float((border & front & (own > 0)).sum() / max(nb, 1))
        ys, xs = np.nonzero(border)
        H, W = f.depth.shape
        edge = float(np.mean((xs + x0 <= 1) | (ys + y0 <= 1) | (xs + x0 >= W - 2) | (ys + y0 >= H - 2))) if nb else 0.0
        ring &= ~(cv2.dilate(front.astype(np.uint8), k3) > 0)
        gray = self._gray(f.rgb[s])

        def points(sel):
            v, u = np.nonzero(sel)
            d = z[v, u].astype(float)
            P = np.c_[(u + x0 - f.K[0, 2]) * d / f.K[0, 0], (v + y0 - f.K[1, 2]) * d / f.K[1, 1], d]
            return P @ f.T_base_cam[:3, :3].T + f.T_base_cam[:3, 3], gray[v, u]
        P, I = points(ok)
        min_pts = 16 if rob_near else 40
        if len(P) < min_pts:
            return None
        E, _ = points(ring)
        return dict(P=P, I=I, E=E, cut=cut, edge=edge, mask=m, near=near)

    @staticmethod
    def _gray(rgb):
        g = cv2.GaussianBlur(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY), (5, 5), 1.0)
        return g.astype(np.float64) / 255

    def _some(self, P, n):
        return self.rng.choice(len(P), n, replace=False) if len(P) > n else np.arange(len(P))

    # ---------------------------------------------------------------------------------------------- first look
    def start(self, f: Frame, mask, T_obj0=None) -> Track:
        """mask: pixels of the thing in the first look (from the caller's grounding). T_obj0: its frame, or None for the middle
        of what is seen, axes along the base."""
        self.rng = np.random.default_rng(0)
        mask = np.asarray(mask, bool)
        self.seg = self.make(f.rgb, mask)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        x, y = max(0, x - 12), max(0, y - 12)
        look = self._lift(f, mask[y:y + h + 24, x:x + w + 24], (x, y))
        if look is None:
            raise ValueError("too little of the thing is measured in the first look")
        P, I = look["P"], look["I"]
        d = np.linalg.norm(P - np.median(P, axis=0), axis=1)     # stray depth far from everything else of the thing
        keep = d < 3 * np.quantile(d, 0.8)
        P, I = P[keep], I[keep]
        size = self.cfg.voxel
        while len(i := thin(P, size)) > 4000:
            size *= 1.25
        E = look["E"]
        E = E[thin(E, size)] if len(E) else E
        self.ref = Reference(P[i], I[i], E, f.T_base_cam[:3, 3])
        self.cut0 = look["cut"]
        self.D, self.prev = np.eye(4), None
        T = np.eye(4)
        T[:3, 3] = self.ref.c
        self.T0 = rigid(T if T_obj0 is None else T_obj0)
        B = inverse(self.T0)
        shape = Shape(self.ref.P @ B[:3, :3].T + B[:3, 3], self.ref.N @ B[:3, :3].T, size)
        self.sight = Sight(self.T0, f.timestamp, shape, eps0=self.cfg.eps_floor)
        self.bad, self.void, self.seen, self.frame_id = 0, False, True, f.frame_id
        self.match0, _, self.other0, _, self.tex0 = self._rays(f, self.D, look, (x, y))
        self.textured = float(np.std(self.ref.I)) > 0.05         # else brightness says nothing and is not asked
        area = float((f.depth[mask] ** 2).sum() / (f.K[0, 0] * f.K[1, 1]))
        self.first = dict(points=len(self.ref.P), outline=len(E), area_m2=area, height_m=float(np.ptp(P @ self.up)), match=self.match0, alike=self.tex0)
        return Track(self._state(), True, "tracking", 0.0, dict(self.first))

    def _state(self) -> ObjectState:
        s = self.sight
        return ObjectState(self.frame_id, s.t, s.T, s.eps0, s.speed(), self.parent)

    # ---------------------------------------------------------------------------------------------- every later look
    def _rays(self, f: Frame, D, look, at):
        """The reference at pose D against the measured depth. Shares of the points that should be seen: match, hidden, other;
        how many could be judged; correlation of their brightness with the first look."""
        P, N = self.ref.P @ D[:3, :3].T + D[:3, 3], self.ref.N @ D[:3, :3].T
        eye = f.T_base_cam[:3, 3] - P
        eye /= np.linalg.norm(eye, axis=1, keepdims=True)
        face = np.einsum("ij,ij->i", eye, N) > 0.35
        P, I = P[face], self.ref.I[face]
        n = len(P)
        if n < 30:
            self._last_rob_frac, self._last_ext_hidden = 0.0, 0.0
            return 0.0, 0.0, 0.0, 0.0, 0.0
        C = (P - f.T_base_cam[:3, 3]) @ f.T_base_cam[:3, :3]
        u = np.round(C[:, 0] / C[:, 2] * f.K[0, 0] + f.K[0, 2]).astype(int)
        v = np.round(C[:, 1] / C[:, 2] * f.K[1, 1] + f.K[1, 2]).astype(int)
        H, W = f.depth.shape
        ins = (u >= 0) & (v >= 0) & (u < W) & (v < H) & (C[:, 2] > 0)
        u, v, z, I = u[ins], v[ins], C[ins, 2], I[ins]
        if len(u) < 30:
            self._last_rob_frac, self._last_ext_hidden = 0.0, 0.0
            return 0.0, 1.0, 0.0, 0.0, 0.0
        d = np.nan_to_num(f.depth[v, u])
        tol = self.cfg.depth_tol * max(0.5, float(np.median(z))) ** 2
        rob = f.robot[v, u] if f.robot is not None else np.zeros(len(u), bool)
        own = np.zeros(len(u), bool)
        if look is not None:
            m, a, b = look["mask"], u - at[0], v - at[1]
            o = (a >= 0) & (b >= 0) & (a < m.shape[1]) & (b < m.shape[0])
            own[o] = m[b[o], a[o]] > 0
        known = (d > 0) | rob
        unblocked = (d > 0) & ~rob
        match = unblocked & (np.abs(d - z) <= tol)
        ext_hid = unblocked & ~match & ((d < z) & ~own)
        hid = known & ~match & (rob | ((d < z) & ~own))
        k_all = max(1, int(known.sum()) + (n - len(u)))          # out of the picture counts as not seen
        k_unblocked = max(1, int(unblocked.sum()) + (n - len(u)))
        self._last_rob_frac = float(rob.sum() / max(len(u), 1))
        self._last_ext_hidden = float(ext_hid.sum() / k_unblocked)
        # When own gripper/wrist self-mask covers part of a small object, evaluate match/other over unobstructed rays
        # so our own fingers approaching to grasp do not blind the tracker (external hands still reduce match via ext_hid).
        if self.cfg.ignore_robot_occlusion and rob.any() and int(unblocked.sum()) >= 20:
            k_eval = k_unblocked
            other_mask = unblocked & ~ext_hid & ~match
        else:
            k_eval = k_all
            other_mask = known & ~hid & ~match
        tex = 1.0
        if match.sum() >= 30:
            g = self._gray_at(f.rgb, u[match], v[match])
            tex = float(np.corrcoef(g, I[match])[0, 1]) if min(np.std(g), np.std(I[match])) > 1e-6 else 0.0
        return float(match.sum() / k_eval), float(hid.sum() / k_all), float(other_mask.sum() / k_eval), float(known.sum() / n), tex

    def _gray_at(self, rgb, u, v):
        x, y = u.min(), v.min()
        return self._gray(rgb[y:v.max() + 1, x:u.max() + 1])[v - y, u - x]

    def _guesses(self, Y):
        """Where to start: the last pose; the last pose moved by the shift of the middle of what is seen; the last motion again."""
        a = self.D
        c = a[:3, :3] @ self.ref.c + a[:3, 3]
        b = a.copy()
        b[:3, 3] += np.median(Y, axis=0) - (a[:3, :3] @ np.median(self.ref.P, axis=0) + a[:3, 3])
        out = [a, b]
        if self.seen and self.prev is not None:
            out.append(self.D @ inverse(self.prev) @ self.D)
        if not self.seen:                                      # it may have turned while it was hidden
            c = c + b[:3, 3] - a[:3, 3]
            for deg in (-35, 35, -70, 70, -110, 110, 180):
                k, s, co = self.up, np.sin(np.radians(deg)), np.cos(np.radians(deg))
                X = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                R = np.eye(4)
                R[:3, :3] = np.eye(3) + s * X + (1 - co) * X @ X
                R[:3, 3] = c - R[:3, :3] @ c
                out.append(R @ b)
        return out

    def update(self, f: Frame) -> Track:
        t0 = time.perf_counter()
        if f.frame_id != self.frame_id:
            raise ValueError("the look is in another frame than the first one")
        m, at, score = self.seg(f.rgb)
        t1 = time.perf_counter()
        info = dict(score=round(score, 2), mask_ms=1e3 * (t1 - t0))
        if self.void:
            return self._answer(f, False, "invalidated_tilt", info, t0)
        look = self._lift(f, m, at) if score > 0 else None
        if look is None:
            self.seen, self.bad = False, 0
            hid = self._rays(f, self.D, None, at)[1]
            rob_occ = bool(self._last_rob_frac >= 0.35 and self._last_ext_hidden < 0.15)
            return self._answer(
                f,
                False,
                "occluded" if hid > 0.1 else "lost",
                dict(info, hidden=hid, rob_frac=round(self._last_rob_frac, 3), rob_occluded=rob_occ),
                t0,
            )
        i = self._some(look["P"], self.cfg.points)
        e = self._some(look["E"], 160)
        Y, I, E = look["P"][i], look["I"][i], look["E"][e]
        g = self._guesses(Y)
        near = self.ref.tree.query(np.concatenate([(Y[:200] - a[:3, 3]) @ a[:3, :3] for a in g]))[0].reshape(len(g), -1)
        g = [g[k] for k in np.argsort(np.minimum(near, 0.03).mean(1))]
        c = self.cfg
        if self.seen:
            fit = align(self.ref, Y, I, E, g[0], iters=14, reach=0.02, near_tol=c.near_tol)
            rays = self._rays(f, fit[0], look, at)
        # A pose that leaves rays unexplained is not taken before other starts were tried: a thing that repeats itself fits in
        # several places, and one that was hidden may be anywhere near.
        if not self.seen or rays[2] > self.other0 + c.unexplained:
            tries = [align(self.ref, Y[:250], I[:250], E[:80], a, iters=6, reach=0.04, near_tol=c.near_tol) for a in g[:5]]
            tries = [(self._rays(f, a[0], look, at), a) for a in tries]
            best = max(tries, key=lambda a: a[0][0] - a[0][2] - 25 * a[1][1])
            if not self.seen or best[0][0] - best[0][2] > rays[0] - rays[2] + 0.03:
                fit = align(self.ref, Y, I, E, best[1][0], iters=10, reach=0.015, near_tol=c.near_tol)
                rays = self._rays(f, fit[0], look, at)
        (D, rms, share, H), (match, hidden, other, known, tex) = fit, rays
        D = rigid(D)                                              # products of poses drift off the rotations, threefold per look
        up = D[:3, :3] @ self.up
        lean = float(np.degrees(np.arccos(np.clip(up @ self.up, -1, 1))))
        rob_occ = bool(self._last_rob_frac >= 0.35 and self._last_ext_hidden < 0.15)
        info.update(
            rms_mm=1e3 * rms,
            share=share,
            match=match,
            hidden=hidden,
            other=other,
            alike=tex,
            cut=look["cut"],
            lean=lean,
            rob_frac=round(self._last_rob_frac, 3),
            rob_occluded=rob_occ,
        )
        front = hidden > 0.10 or look["cut"] > self.cut0 + 0.06 or look["edge"] > 0.02      # something stands before it
        # both ways: the first look is seen again (match), and what is seen belongs to the first look (share). A jump of the
        # outline or of the height fails one of the two.
        whole = (match >= c.whole_share * self.match0 and share > c.whole_share and rms < c.fit_rms and known > 0.5
                 and (not self.textured or tex > c.alike * self.tex0))
        # While it was seen all along, the last pose says which of several like places it is in. After a break nothing does, so
        # the pose must explain every ray by itself: something in front excuses a missing point, seeing past it does not.
        whole = whole and (self.seen or other <= self.other0 + c.unexplained)
        if whole:
            self.bad = 0
            if lean > c.tilt_deg:
                if c.void_on_tilt:
                    self.void = True
                    return self._answer(f, False, "invalidated_tilt", info, t0)
                self.seen = False
                return self._answer(f, False, "unsure", info, t0)
            self.prev, self.D, self.seen = self.D if self.seen else None, D, True
            self.sight.look(D @ self.T0, f.timestamp, max(c.eps_floor, 2 * rms))
            return self._answer(f, True, "tracking", info, t0)
        self.seen = False
        if front:
            self.bad = 0
            return self._answer(f, False, "occluded", info, t0)
        self.bad += 1
        if c.void_on_unsure and self.bad >= c.confirm:
            self.void = True
            return self._answer(f, False, "invalidated_tilt", info, t0)
        return self._answer(f, False, "unsure", info, t0)

    def _answer(self, f, visible, status, info, t0):
        info["total_ms"] = 1e3 * (time.perf_counter() - t0)
        return Track(self._state(), visible, status, self.sight.age(f.timestamp), info)

    # ---------------------------------------------------------------------------------------------- dual-view (wrist handoff)
    def reset_aux(self) -> None:
        """Release any auxiliary (wrist) SAM 2.1 tracking session so the next handoff re-seeds at the live close-range scale."""
        self._aux_seg = None
        self._aux_source = None

    def _seed_mask_from_pose(self, f: Frame, D, *, depth_gate_m: float = 0.035) -> np.ndarray | None:
        """Project the global 3D object reference at pose D into an auxiliary calibrated camera (e.g. wrist D405)
        and gate with valid non-robot depth to build an immediate pixel-accurate seed mask."""
        H, W = f.depth.shape
        P_w = self.ref.P @ D[:3, :3].T + D[:3, 3]
        T_cw = inverse(f.T_base_cam)
        C = P_w @ T_cw[:3, :3].T + T_cw[:3, 3]
        z = C[:, 2]
        ok_z = (z >= 0.06) & (z <= 0.70)
        if int(ok_z.sum()) < 25:
            return None
        C_ok, z_ok = C[ok_z], z[ok_z]
        u = np.round(C_ok[:, 0] / z_ok * f.K[0, 0] + f.K[0, 2]).astype(int)
        v = np.round(C_ok[:, 1] / z_ok * f.K[1, 1] + f.K[1, 2]).astype(int)
        ins = (u >= 2) & (v >= 2) & (u < W - 2) & (v < H - 2)
        if int(ins.sum()) < 25:
            return None
        u_i, v_i, z_i = u[ins], v[ins], z_ok[ins]
        # Build projected object footprint + tight z band from the known 3D surface
        proj_mask = np.zeros((H, W), np.uint8)
        proj_mask[v_i, u_i] = 1
        pts_2d = np.column_stack([u_i, v_i]).astype(np.int32)
        if len(pts_2d) >= 5:
            hull = cv2.convexHull(pts_2d)
            cv2.fillConvexPoly(proj_mask, hull, 1)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        band = cv2.dilate(proj_mask, k_dil) > 0
        z_lo = max(0.055, float(np.percentile(z_i, 5)) - depth_gate_m)
        z_hi = float(np.percentile(z_i, 95)) + depth_gate_m
        d = np.nan_to_num(f.depth).astype(np.float32)
        rob = f.robot if f.robot is not None else np.zeros((H, W), bool)
        seed = band & ~rob & (d >= z_lo) & (d <= z_hi)
        # Keep the connected component overlapping the projected center so neighboring table clutter is excluded
        if int(seed.sum()) < 30:
            return None
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
        if n_cc > 2:
            hit_labels = labels[v_i, u_i]
            hit_labels = hit_labels[hit_labels > 0]
            if len(hit_labels):
                keep = np.unique(hit_labels)
                seed = np.isin(labels, keep)
        return seed if int(seed.sum()) >= 30 else None

    def update_aux(self, f: Frame, *, source: str = "wrist") -> Track | None:
        """Track the SAME global object reference (`self.ref`, `self.D`) from a second calibrated camera (e.g. wrist D405).
        Returns a visible Track when the auxiliary camera locks onto the object in world frame, or None if not in view."""
        t0 = time.perf_counter()
        if f.frame_id != self.frame_id or self.void:
            return None
        if self._aux_source != source:
            self._aux_seg = None
            self._aux_source = source
        # 1. Seed or propagate SAM 2.1 mask in the auxiliary camera using the global 3D object pose self.D
        look = None
        score = -1.0
        at = (0, 0)
        reseeded = False
        if self._aux_seg is None:
            seed = self._seed_mask_from_pose(f, self.D)
            if seed is None:
                return None
            self._aux_seg = self.make(f.rgb, seed)
            reseeded = True
        m, at, score = self._aux_seg(f.rgb)
        if score > 0:
            look = self._lift(f, m, at)
        if look is None and not reseeded:
            # Camera scale/angle changed significantly: re-project from global 3D pose self.D once
            seed = self._seed_mask_from_pose(f, self.D)
            if seed is not None:
                self._aux_seg = self.make(f.rgb, seed)
                m, at, score = self._aux_seg(f.rgb)
                if score > 0:
                    look = self._lift(f, m, at)
        if look is None:
            self._aux_seg = None
            return None

        # 2. Align lifted world-frame 3D surface against the SAME global reference `self.ref`
        i = self._some(look["P"], self.cfg.points)
        e = self._some(look["E"], 160)
        Y, I, E = look["P"][i], look["I"][i], look["E"][e]
        g = self._guesses(Y)
        near = self.ref.tree.query(np.concatenate([(Y[:200] - a[:3, 3]) @ a[:3, :3] for a in g]))[0].reshape(len(g), -1)
        g = [g[k] for k in np.argsort(np.minimum(near, 0.03).mean(1))]
        c = self.cfg
        fit = align(self.ref, Y, I, E, g[0], iters=14, reach=0.025, near_tol=max(c.near_tol, 0.010))
        rays = self._rays(f, fit[0], look, at)
        if not self.seen or rays[2] > self.other0 + c.unexplained:
            tries = [align(self.ref, Y[:250], I[:250], E[:80], a, iters=6, reach=0.04, near_tol=max(c.near_tol, 0.010)) for a in g[:4]]
            tries = [(self._rays(f, a[0], look, at), a) for a in tries]
            best = max(tries, key=lambda a: a[0][0] - a[0][2] - 25 * a[1][1])
            if best[0][0] - best[0][2] > rays[0] - rays[2] + 0.03:
                fit = align(self.ref, Y, I, E, best[1][0], iters=10, reach=0.015, near_tol=max(c.near_tol, 0.010))
                rays = self._rays(f, fit[0], look, at)
        (D, rms, share, H), (match, hidden, other, known, tex) = fit, rays
        D = rigid(D)
        up = D[:3, :3] @ self.up
        lean = float(np.degrees(np.arccos(np.clip(up @ self.up, -1, 1))))
        info = dict(
            view=source,
            score=round(float(score), 2),
            rms_mm=1e3 * rms,
            share=share,
            match=match,
            hidden=hidden,
            other=other,
            alike=tex,
            cut=look["cut"],
            lean=lean,
            rob_frac=round(self._last_rob_frac, 3),
            rob_occluded=False,
        )
        # Cross-camera acceptance: rely on 3D surface geometry (rms, share, ray match, unexplained rays),
        # not cross-sensor exposure brightness correlation (D405 vs D435i have independent AE/AWB).
        fit_rms_cap = max(c.fit_rms, 0.009)
        share_min = min(c.whole_share, 0.40)
        match_min = min(c.whole_share, 0.45) * max(self.match0, 0.5)
        whole = (
            rms < fit_rms_cap
            and share >= share_min
            and match >= match_min
            and known > 0.35
            and other <= self.other0 + max(c.unexplained, 0.25)
            and lean <= c.tilt_deg
        )
        if not whole:
            return None
        self.bad = 0
        self.prev, self.D, self.seen = (self.D if self.seen else None), D, True
        self.sight.look(D @ self.T0, f.timestamp, max(c.eps_floor, 2 * rms))
        return self._answer(f, True, "tracking", info, t0)
