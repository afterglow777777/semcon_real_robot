"""Optional reBot worker acceleration. No hardware I/O or control loop here."""
from collections import Counter
import math

import numpy as np

from .collision_bound import unresolved
from .ik import make, verified_batch


class RealFast:
    def __init__(self, checker):
        from semcon_components import reuse
        reuse.need(reuse.UFCA)
        self.checker = checker
        self.model = checker.model
        self.solver = make(self.model)
        self.stats = Counter()
        self.original = checker.segment_collision_mm
        checker.segment_collision_mm = self.segment

    def near(self, targets, seed, pos_tol, rot_tol):
        # Only accept a nearby branch and verify it with the calibrated robot's FK.
        rows = verified_batch(self.solver, self.model, targets, seed)
        best = None
        for q, target in zip(rows, targets):
            if q is None or np.max(abs(q - seed)) > 0.35:
                continue
            actual = self.model.fk(q)
            pe = float(np.linalg.norm(actual[:3, 3] - target[:3, 3]))
            re = math.acos(float(np.clip((np.trace(actual[:3, :3].T @ target[:3, :3])-1)/2, -1, 1)))
            cost = np.linalg.norm(q-seed) + 2*pe
            if pe < pos_tol and re < rot_tol and (best is None or cost < best[0]):
                best = (cost, q, pe, re)
        self.stats["ik_hit" if best is not None else "ik_fallback"] += 1
        return None if best is None else best[1:]

    def follow_room(self, pre, con, qp, qc):
        """Rank already admissible grasps by local IK room in the tabletop plane.
        Probes are never executed. The actual segments still need collision checks.
        """
        angles = np.arange(8)*np.pi/4
        offsets = np.outer([.02, .04], np.ones(8)).reshape(-1, 1) * np.tile(
            np.column_stack([np.cos(angles), np.sin(angles)]), (2, 1))
        feasible = np.ones(len(offsets), dtype=bool)
        for pose, seed in ((pre, qp), (con, qc)):
            goals = np.repeat(pose[None], len(offsets), axis=0)
            goals[:, :2, 3] += offsets
            choices = verified_batch(self.solver, self.model, goals, seed)
            feasible &= [q is not None and np.max(abs(q-seed)) < .55 for q in choices]
        return int(feasible.sum())

    def segment(self, q_a, q_b, open_w=0.04, env_tree=None, held_pts_tcp=None,
                check_fingers=True, step_rad=0.10, early_stop_mm=1e9):
        # Only omit a segment if the entire interval is clear. No tolerance changes.
        if (env_tree is not None and env_tree.n >= 5 and check_fingers and
                0.005 <= open_w <= 0.09 and np.max(np.abs(q_b-q_a)) > 2*step_rad and
                np.isfinite([q_a, q_b]).all()):
            payload = None if held_pts_tcp is None or not len(held_pts_tcp) else np.asarray(held_pts_tcp)
            if payload is None or np.isfinite(payload).all():
                parts = unresolved(self.checker, env_tree, open_w, payload,
                                   np.minimum(q_a,q_b), np.maximum(q_a,q_b))
                if len(parts) == 0:
                    self.stats["segment_clear"] += 1
                    return 0.0
        self.stats["segment_original"] += 1
        return self.original(q_a, q_b, open_w, env_tree, held_pts_tcp, check_fingers, step_rad, early_stop_mm)
