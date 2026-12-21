"""Rebuild a grasp from stable visible surfaces after the original fit becomes unusable."""

from __future__ import annotations

import copy

import cv2
import numpy as np
from scipy.spatial import cKDTree


class Reacquired(Exception):
    """A fresh observation for the parent V3 executor. Never a successful grasp."""

    def __init__(self, result):
        super().__init__(result["reason"])
        self.result = result


def can_reseed(beat):
    # A named subregion, axis or orientation would need new semantic grounding.
    return (
        beat.raw["query"].get("region") is None
        and np.array_equal(beat.obj, beat.region)
        and not beat.raw["trajectory"].get("orient")
        and beat.traj["kind"] in ("to_point", "line")
        and not (beat.stay_off or beat.leave)
    )


def fresh_beat(beat, obs, path):
    if not can_reseed(beat):
        raise RuntimeError("changed target requires fresh semantic grounding")
    with np.load(path, allow_pickle=False) as a:
        mask = a["mask"] & obs.valid
    if mask.sum() < 60:
        raise RuntimeError("too few fresh target points")
    new = copy.copy(beat)
    new.obj = new.region = obs.Pw[mask]
    return new


def colour(rgb):
    # Median chromaticity is insensitive to moderate changes in illumination.
    v = np.median(rgb, axis=0)
    return v / max(30.0, v.sum())


class StableTarget:
    """Keep the SAM video identity. Test new geometry against itself, never the old orientation."""

    def __init__(self, seed, mask, tracker, table):
        self.table = table
        self.centre = tracker.ref.c.copy()
        self.reference = colour(seed.rgb[mask])
        self.area = tracker.first["area_m2"]
        self.clear("waiting")

    def clear(self, reason):
        self.anchor = None
        self.count = 0
        self.reason = reason

    def observe(self, tracker, frame):
        m, (x, y), score = tracker.last_segment
        if not np.isfinite(score) or score <= 0 or m.sum() < 80:
            return self.clear("unseen")
        if m[:2].any() or m[-2:].any() or m[:, :2].any() or m[:, -2:].any():
            return self.clear("clipped")
        n, _, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        if n < 2 or max(stats[1:, 4]) < 0.97 * m.sum():
            return self.clear("fragmented")
        look = tracker._lift(frame, m, (x, y))
        if look is None or look["cut"] > 0.05 or look["edge"] > 0:
            return self.clear("occluded")
        roi = np.s_[y : y + m.shape[0], x : x + m.shape[1]]
        z = frame.depth[roi]
        if (frame.robot is not None and frame.robot[roi][m].any()) or (z[m] > 0).mean() < 0.90:
            return self.clear("incomplete depth")
        ratio = (z[m] ** 2).sum() / (frame.K[0, 0] * frame.K[1, 1] * self.area)
        if not 0.4 <= ratio <= 2.5 or np.linalg.norm(colour(frame.rgb[roi][m]) - self.reference) > 0.16:
            return self.clear("identity uncertain")
        P = look["P"]
        c = np.median(P, axis=0)
        if np.linalg.norm(c - self.centre) > 0.15 or np.quantile(P[:, 2], 0.1) < self.table + 0.003:
            return self.clear("outside local workspace")
        # Keep interior measured pixels only. Never graft old surfaces onto a new view.
        inside = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (z > 0)
        if inside.sum() < 60:
            return self.clear("insufficient interior")
        t = frame.timestamp
        p = P[:: max(1, len(P) // 1200)]
        tree = cKDTree(p)
        if self.anchor is not None:
            q, ref, centre = self.anchor
            if (
                not 0 < t - self.last <= 0.20
                or np.linalg.norm(c - centre) > 0.003
                or np.quantile(ref.query(p)[0], 0.95) > 0.005
                or np.quantile(tree.query(q)[0], 0.95) > 0.005
            ):
                self.clear("moving")
        if self.anchor is None:
            self.anchor = p, tree, c
            self.first = t
        self.last = t
        self.count += 1
        self.reason = "settling"
        if self.count >= 4 and t - self.first >= 0.25:
            mask = np.zeros(frame.depth.shape, bool)
            mask[roi] = inside
            return mask
