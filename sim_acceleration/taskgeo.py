"""Observed contact patches for the repo GPU backend. Load after TaskGeo paths are set."""

from contextlib import contextmanager

from taskgeo_gpu import F64, PP, GpuPlanner, eig3, geo, rgi, torch


class ObservedPlanner(GpuPlanner):
    observed_only = True

    def patch(self, need, c, P, C, gid, keep, p, cw, con, ang, cap, vg, jaw, enc, lat, rngs, cam, pid, S):
        """Observed part of GpuPlanner.patch. Virtual sample set is empty."""
        if not self.observed_only:
            return super().patch(
                need, c, P, C, gid, keep, p, cw, con, ang, cap, vg, jaw, enc, lat, rngs, cam, pid, S
            )
        dev, I = self.dev, len(need)
        G = len(c)
        back = torch.full((G,), -1, device=dev)
        back[need] = torch.arange(I, device=dev)
        sel = back[gid] >= 0

        ks = (sel & keep).nonzero()[:, 0]
        X, g = C[ks], back[gid[ks]]
        rel = (p[ks, None] * cw[ks]).clamp(0, 1)
        SI = lambda v, k: torch.zeros((I, *v.shape[1:]), dtype=F64, device=dev).index_add_(0, k, v)  # noqa: E731
        cn, mid = con[need], con[need][:, :, 0].mean(1)
        box, sig = self.t(PP.BOX_M), self.t(PP.SIGMA_M)
        inp = (X[:, 1].abs() <= geo.PAD_WIDTH / 2) & (X[:, 2].abs() <= geo.PAD_DEPTH / 2)
        sup = []
        for j in (0, 1):
            d = X - cn[g, j]
            use = (
                (d.abs() <= box).all(1)
                & inp
                & (d[:, 0].abs() <= cap[need][g])
                & ((X[:, 0] <= mid[g]) if j == 0 else (X[:, 0] >= mid[g]))
            )
            k = use.nonzero()[:, 0]
            gk, Pk = g[k], X[k]
            Kw = torch.exp(-0.5 * ((d[k] / sig) ** 2).sum(1))
            w0 = rel[k, j].clamp(0, 1) * Kw
            km, pm, num = SI(Kw, gk), SI(w0, gk), torch.bincount(gk, minlength=I)
            w = w0
            ev = None
            for _ in range(PP.IRLS_ITERS):
                ws = SI(w, gk).clamp_min(1e-300)
                m = SI(w[:, None] * Pk, gk) / ws[:, None]
                zc = Pk - m[gk]
                ev, nrm, _ = eig3(SI((w[:, None] * zc)[:, :, None] * zc[:, None, :], gk) / ws[:, None, None])
                w = w0 / (1.0 + ((zc * nrm[gk]).sum(1).abs() / PP.ROBUST_TAU_M) ** 2)
            neff = pm**2 / SI(w0 * w0, gk).clamp_min(1e-12)
            s = (
                pm
                / km.clamp_min(1e-300)
                * (km / PP.MASS_REF).clamp(max=1)
                * (ev[:, 1].clamp_min(0).sqrt() / PP.SPREAD_REF_M).clamp(max=1)
            )
            sup.append(
                torch.where((num >= 4) & (km >= 1e-9) & (pm >= 1e-9) & (neff >= 4), s, torch.zeros_like(s))
            )
        mu = torch.tan(torch.deg2rad(ang[need])).amax(1)
        gate_ = torch.sigmoid(lat[need].clamp(-10, 10).amin(1))
        return torch.minimum(*sup) * (1.1 - mu).clamp(0, 0.9) * gate_


@contextmanager
def building(voxel=None, *, completion=False):
    """Only around synchronous stack construction, before starting any worker threads."""
    old = rgi.FastRGIPlanner

    def build(*a, **kw):
        kw.update(voxel=voxel, sync_timers=False)
        planner = ObservedPlanner(*a, **kw)
        planner.observed_only = not completion
        return planner

    try:
        rgi.FastRGIPlanner = build
        yield
    finally:
        rgi.FastRGIPlanner = old
