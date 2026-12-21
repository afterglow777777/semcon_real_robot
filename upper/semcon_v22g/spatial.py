"""Convert v22g proposals to full-frame pixels and measure free tabletop space."""

import numpy as np


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


class GeometryNA(ValueError):
    """version_g: the measured geometry model does not describe this destination.
    Distinct from a ValueError that says the model applies and the action is unsafe."""


def vec(x, n=3):
    if isinstance(x, (list, tuple)):
        need(not any(isinstance(a, bool) for a in x), "bad vector")
    v = np.asarray(x)
    need(v.shape == (n,) and v.dtype.kind in "iuf" and np.isfinite(v).all(), "bad vector")
    return v.astype(float, copy=False)


def unit(x):
    v = vec(x)
    length = np.linalg.norm(v)
    need(np.isfinite(length) and length > 1e-6, "invalid direction")
    return v / length


def pixels(obs, coords, n=2):
    h, w = obs.rgb.shape[:2]
    a = vec(coords, n)
    need(((a >= 0) & (a <= 1000)).all(), "expect 0..1000")
    out = np.rint(a * np.tile([w, h], n // 2) / 1000).astype(int)
    # A box ends at an exclusive slice bound. A point must index an actual pixel.
    out[:2] = np.minimum(out[:2], [w - 1, h - 1])
    if n == 4:
        need(np.all(out[2:] - out[:2] >= 2), "invalid box")
    return out.tolist()


def valid(obs):
    ok = obs.valid & np.isfinite(obs.Pw).all(axis=2)
    if obs.self_mask is not None:
        ok &= ~obs.self_mask
    return ok


def table_height(p, visible):
    """Signed height over the robust local tabletop. Keep original points for IK."""
    sub = p[::6, ::6]
    pts = sub[visible[::6, ::6] & (np.abs(sub[..., 2]) < 0.030)]
    if len(pts) < 40:
        return p[..., 2]
    a = np.c_[pts[:, :2], np.ones(len(pts))]
    coef = np.linalg.lstsq(a, pts[:, 2], rcond=None)[0]
    for _ in range(2):
        inlier = np.abs(pts[:, 2] - a @ coef) < 0.0045
        if inlier.sum() >= 30:
            coef = np.linalg.lstsq(a[inlier], pts[inlier, 2], rcond=None)[0]
    return p[..., 2] - (coef[0] * p[..., 0] + coef[1] * p[..., 1] + coef[2])


def free_pixel(obs, box, radius, avoid):
    """Erode observed table support in metric space. Unseen cells stay blocked."""
    from scipy.ndimage import distance_transform_edt

    x, y, X, Y = box
    p = obs.Pw
    visible = valid(obs)
    ok = np.zeros_like(visible)
    ok[y:Y, x:X] = True
    for a, b, c, d in avoid:
        ok[b:d, a:c] = False
    dz = table_height(p, visible)
    v, u = np.where(ok & visible & (abs(dz) <= 0.008))
    need(len(u) > 10 and 0.005 <= radius <= 0.5, "no observed table or invalid object radius")
    xy = p[v, u, :2]
    cell = 0.006
    origin = xy.min(0)
    ids = np.floor((xy - origin) / cell).astype(int) + 1
    shape = ids.max(0) + 2
    need(max(shape) < 2000, "check depth units")
    grid = np.zeros(shape, bool)
    grid[tuple(ids.T)] = True
    obstacles = p[visible & (dz > 0.008), :2]
    ij = np.floor((obstacles - origin) / cell).astype(int) + 1
    ij = ij[((ij >= 0) & (ij < shape)).all(1)]
    grid[tuple(ij.T)] = False
    clear = distance_transform_edt(grid)[tuple(ids.T)] * cell
    j = int(clear.argmax())
    need(clear[j] >= radius + 0.025 + cell, "no observed support patch with clearance")
    return [int(u[j]), int(v[j])]
