"""Single producer for same-observation segmentation. No robot calls on the worker."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

_vision = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sam-frame")


class Frame:
    def __init__(self, obs, n, segment, draw, folder, *, on_ready=None):
        self.obs, self.n = obs, n
        self.path = folder / f"s{n:02d}_seg.jpg"
        self.future = _vision.submit(self._prepare, segment, draw, on_ready)

    def _prepare(self, segment, draw, on_ready):
        start = perf_counter()
        kwargs = {"obs": self.obs} if getattr(segment, "accepts_obs", False) else {}
        try:
            from scene_grasp_cache import GPU_LOCK
        except Exception:  # noqa: BLE001
            GPU_LOCK = None
        if GPU_LOCK is not None:
            with GPU_LOCK:
                masks = segment(self.obs.rgb, **kwargs)
        else:
            masks = segment(self.obs.rgb, **kwargs)
        ready = perf_counter()
        draw(self.obs.rgb, masks).save(self.path, quality=92)
        if on_ready is not None:
            try:
                on_ready(self.obs, masks)
            except Exception:  # noqa: BLE001
                pass
        return masks, dict(segment_s=round(ready - start, 4), draw_s=round(perf_counter() - ready, 4))

    def resolve(self, scene, n, trace):
        if self.obs.rgb is not scene.obs.rgb or n != self.n:
            raise ValueError("segmentation belongs to a different observation")
        t = perf_counter()
        masks, timing = self.future.result()
        trace.update(timing, segment_wait_s=round(perf_counter() - t, 4))
        scene.masks[:] = [m & scene.workspace for m in masks]
