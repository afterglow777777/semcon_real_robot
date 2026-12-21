"""Offline experiment on reBot 6R. No hardware commands. See README for assumptions."""

from dataclasses import dataclass

import numpy as np
from robot_model import LINKS, rotz


@dataclass
class Stats:
    tests: int = 0
    certified: int = 0
    fallback_samples: int = 0
    batch_samples: int = 0


def unresolved(checker, tree, jaw, payload, low, high):
    """Return the parts without a whole-interval exclusion proof.

    Each row corresponds to one bounding ball. The cloud test uses the swept
    ball. The table test starts at the actual minimum vertex height.
    """
    model = checker.model
    ref = (low + high) * 0.5
    chord = 2 * np.sin(np.minimum((high - low) * 0.5, np.pi) * 0.5)
    T = np.eye(4)
    axes, origins, frames = [], [], {}
    for link, A, B, q in zip(LINKS, model.pre, model.post, ref):
        J = T @ A
        axes.append(J[:3, 2])
        origins.append(J[:3, 3])
        T = J @ rotz(float(q)) @ B
        frames[link] = T
    frames["G"] = T @ model.T_tool
    centers, radii, dof, floors, margins = [], [], [], [], []
    z = checker.table_z

    def add(c, r, k, floor_gap, margin):
        centers.append(c)
        radii.append(r)
        dof.append(k)
        floors.append(floor_gap)
        margins.append(margin)

    for h in model.link_hulls:
        F = frames[h["body"]]
        R, p = F[:3, :3], F[:3, 3]
        depth = 6 if h["body"] == "G" else LINKS.index(h["body"]) + 1
        bottom = (h["V"] @ R[2]).min() + p[2]
        add(p + R @ h["c"], h["R"], depth, bottom - (z - 0.004), 0.006)

    R, p = frames["G"][:3, :3], frames["G"][:3, 3]
    # Also conservatively gate the TCP against the point cloud.
    add(p, 0.0, 6, p[2] - (z - 0.006), 0.0)
    for s in (-0.5, 0.5):
        tip = p + s * jaw * R[:, 0]
        add(tip, 0.0, 6, tip[2] - (z + 0.008), 0.014)
    if payload is not None:
        c = payload.mean(axis=0)
        r = np.linalg.norm(payload - c, axis=1).max()
        add(p + R @ c, r, 6, (payload @ R[2]).min() + p[2] - (z + 0.004), 0.012)

    centers = np.asarray(centers)
    r = np.array(radii)
    axis = np.asarray(axes)
    d = centers[:, None, :] - np.asarray(origins)
    radial = np.linalg.norm(np.cross(d, axis), axis=2)
    weights = (radial + r[:, None]) * (np.arange(6) < np.array(dof)[:, None])
    # A rotation about joint 1 can only change height by the horizontal
    # component of the first axis times the chord. Later joints use norm.
    vertical = chord.copy()
    vertical[0] *= np.linalg.norm(axis[0, :2])
    eps = 1.0e-7
    distances = tree.query(centers, k=1, eps=0.0, workers=1)[0]
    env_ok = distances > r + np.asarray(margins) + weights @ chord + eps
    floor_ok = np.asarray(floors) > weights @ vertical + eps
    return np.flatnonzero(~(floor_ok & env_ok))


def pending_rows(checker, tree, jaw, payload, Q, parts):
    """Batch only the parts not excluded by the interval test.
    False = the sampled state cleared. True = recheck with the old backend.
    """
    model = checker.model
    n = len(Q)
    T = np.broadcast_to(np.eye(4), (n, 4, 4))
    Z = T.copy()
    frames = {}
    for link, A, B, q in zip(LINKS, model.pre, model.post, Q.T):
        Z[:, 0, 0] = Z[:, 1, 1] = np.cos(q)
        Z[:, 1, 0] = np.sin(q)
        Z[:, 0, 1] = -Z[:, 1, 0]
        T = T @ A @ Z @ B
        frames[link] = T
    frames["G"] = T @ model.T_tool
    G = frames["G"]
    z = checker.table_z
    retry = np.zeros(n, dtype=bool)
    eps = 1.0e-7
    for i in parts:
        j = i - len(model.link_hulls)
        if j < 0:
            h = model.link_hulls[i]
            F = frames[h["body"]]
            R, p = F[:, :3, :3], F[:, :3, 3]
            retry |= (R[:, 2] @ h["V"].T).min(axis=1) + p[:, 2] <= z - 0.004 + eps
            center = p + R @ h["c"]
            ball = h["R"] + 0.006 + eps
            idx = np.flatnonzero(tree.query(center)[0] <= ball)
            if len(idx):
                # Narrow phase for sparse neighborhoods. Cap temporary memory.
                if len(idx) * len(h["A"]) > 200000:
                    retry[idx] = True
                    continue
                counts = tree.query_ball_point(center[idx], ball, return_length=True)
                if counts.sum() * len(h["A"]) > 200000:
                    retry[idx] = True
                    continue
                near = tree.query_ball_point(center[idx], ball)
                ids = np.repeat(idx, counts)
                if len(ids):
                    pts = tree.data[np.concatenate(near).astype(int)]
                    local = np.einsum("ni,nij->nj", pts - p[ids], R[ids])
                    sd = (local @ h["A"].T + h["b"]).max(axis=1)
                    retry[ids[sd <= 0.006 + eps]] = True
        elif j == 0:
            retry |= G[:, 2, 3] <= z - 0.006 + eps
        elif j <= 2:
            pts = G[:, :3, 3] + (j - 1.5) * jaw * G[:, :3, 0]
            retry |= (pts[:, 2] <= z + 0.008 + eps) | (tree.query(pts)[0] <= 0.014 + eps)
        else:
            if n * len(payload) > 50000:
                return np.ones(n, dtype=bool)
            pts = payload @ G[:, :3, :3].transpose(0, 2, 1) + G[:, None, :3, 3]
            retry |= (pts[:, :, 2].min(1) <= z + 0.004 + eps) | (
                tree.query(pts)[0].min(1) <= 0.012 + eps
            )
    return retry


def checked(
    checker, start, positions, tree, jaw, payload, *, stats, deadline=lambda: None, padding=0.0, depth=2
):
    """Return True iff pass; leaves use the exact old sampled checks.
    Assumes validated reBot inputs, rigid payload, constant jaw and immutable static cKDTree.
    """
    Q = np.vstack([start, positions])
    if (
        Q.ndim != 2
        or Q.shape[1] != 6
        or len(Q) < 2
        or not np.isfinite(Q).all()
        or not 0.005 <= jaw <= 0.09
        or tree is None
        or tree.m != 3
        or tree.n < 5
        or not np.isfinite(checker.table_z)
        or not np.all(np.isfinite(padding))
        or np.any(np.asarray(padding) < 0)
    ):
        raise ValueError("invalid scene, trajectory or aperture")
    if payload is not None:
        payload = np.asarray(payload, float)
        if (
            payload.ndim != 2
            or payload.shape[1] != 3
            or not len(payload)
            or not np.isfinite(payload).all()
        ):
            raise ValueError("invalid payload")

    def interval(l, r, level):
        deadline()
        if level >= 0 and r - l >= 6:
            seg = Q[l : r + 1]
            stats.tests += 1
            parts = unresolved(checker, tree, jaw, payload, seg.min(0) - padding, seg.max(0) + padding)
            if len(parts) == 0:
                stats.certified += 1
                return True
            if len(seg) <= 512 and np.max(np.abs(np.diff(seg, axis=0))) <= 0.02:
                # Each original segment has exactly one sample, its endpoint.
                stats.batch_samples += r - l
                mask = pending_rows(checker, tree, jaw, payload, seg[1:], parts)
                for j in np.flatnonzero(mask):
                    if not interval(l + j, l + j + 1, -1):
                        return False
                return True
            if level:
                mid = (l + r) // 2
                return interval(l, mid, level - 1) and interval(mid, r, level - 1)
        for i in range(l, r):
            deadline()
            stats.fallback_samples += 1
            pen = checker.segment_collision_mm(
                Q[i],
                Q[i + 1],
                open_w=jaw,
                env_tree=tree,
                held_pts_tcp=payload,
                check_fingers=True,
                step_rad=0.02,
                early_stop_mm=0.0,
            )
            if not np.isfinite(pen) or pen > 0:
                return False
        return True

    result = interval(0, len(positions), depth)
    deadline()
    return result
