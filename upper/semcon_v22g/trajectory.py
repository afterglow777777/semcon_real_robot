"""Compile v22g native motion hints into the V3 table frame, using a local motion profile."""

import numpy as np

from .guard import beat_kind
from .spatial import need, pixels, unit


def trajectory_runtime(sc, t, sem_b, cfg, avoid, notes):
    kind = beat_kind(sem_b)
    if kind == "lift":
        need(sem_b["finish"]["hand"] == "hold", "lift requires finish.hand=hold")
        notes.append("lift_up_line")
        return dict(kind="line", direction=[0.0, 0.0, 1.0], cm=cfg["lift_cm"])

    o = sc.obs
    basis = np.column_stack([o.dirs[k] for k in ("right", "forward", "up")])

    def local(d):
        return unit(np.linalg.solve(basis, d)).tolist()

    def px(k):
        return pixels(o, t[k])

    if kind in ("push", "pull", "slide", "wipe"):
        need(t["kind"] == "line", "translation requires a line")
    if kind == "turn":
        need(t["kind"] == "turn", "rotation requires an axis")

    if t["kind"] == "line":
        if "start" in t or "end" in t:
            delta = sc.at(px("end"), "end") - sc.at(px("start"), "start")
            cm = float(np.linalg.norm(delta) * 100)
            direction = local(delta)
        else:
            cm = cfg["line_cm"]
            direction = unit(t["direction"]).tolist()
        need(1 <= cm <= cfg["max_line_cm"], "line exceeds configured range")
        return dict(kind="line", direction=direction, cm=cm)

    need(t["kind"] == "turn", "expected a line or a turn")
    uv = px("through")
    p = sc.at(uv, "axis")
    hint = unit(basis @ unit(t["axis_hint"]))
    if t.get("normal_from_face") is True:
        x, y = uv
        sl = np.s_[max(0, y - 6):y + 7, max(0, x - 6):x + 7]
        pts = o.Pw[sl][o.valid[sl]]
        pts = pts[np.linalg.norm(pts - p, axis=1) < 0.025]
        need(len(pts) >= 16, "insufficient face points")
        _, s, V = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
        need(s[1] > 0.003 and s[2] < 0.25 * s[1], "nonplanar face")
        axis = V[-1]
    else:
        axis = unit(sc.at(px("axis_end"), "axis_end") - p)
    need(abs(axis @ hint) > 0.7, "measured axis disagrees with hint")
    if axis @ hint < 0:
        axis = -axis
    sense = t["sense"]
    need(type(sense) is int and sense in (-1, 1), "invalid turn sense")
    return dict(kind="turn", axis=dict(through=uv, direction=local(axis)), deg=sense * cfg["turn_deg"])
