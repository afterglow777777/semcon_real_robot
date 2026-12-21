"""An advisory TCP cost, not a collision sensor. Inputs are calibrated world metres."""

import numpy as np


def choices(start, end, hints):
    if not hints:
        return [(0.0, 0.0)]
    u = np.linspace(0.0, 1.0, 51)
    grid = np.arange(-0.08, 0.081, 0.01)
    path = start[None, None] + (end - start)[None, None] * u[None, :, None, None]
    path = np.repeat(path, len(grid), axis=0)
    path[:, :, :, 0] += grid[:, None, None] * (4 * u * (1 - u))[None, :, None]
    cost = np.tile((grid[:, None] / 0.08) ** 2, (1, 2))
    for hint in hints:
        if hint.get("frame") != "world":
            raise ValueError("calibrate guide in world frame")
        center = np.asarray(hint["center_m"], float)
        r = float(hint["radius_m"])
        assert 0.001 <= r <= 0.5 and center.shape == (3,) and np.all(np.isfinite(center))
        arm = hint["arm"]
        if arm not in ["left", "right"]:
            raise ValueError("unknown arm")
        i = int(arm == "right")
        gap = np.linalg.norm(path[:, :, i] - center, axis=-1)
        cost[:, i] += float(hint.get("weight", 15)) * np.maximum(1 - gap / r, 0).max(1) ** 2
    values = cost[:, 0, None] + cost[None, :, 1]
    idx = np.unravel_index(values.argsort(axis=None), values.shape)
    ranked = [tuple(float(x) for x in np.round(grid[[a, b]], 4)) for a, b in zip(*idx)]
    return ranked[:5] + [(0.0, 0.0)]
