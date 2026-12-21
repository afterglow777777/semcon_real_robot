"""Camera-only acquisition for the dual-arm preview console."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import threading
import time

import cv2
import numpy as np


class PreviewCamera:
    """Share one aligned D435i stream between the browser, voice input and planner."""

    MAX_AGE_S = 0.5  # Allow the camera driver's 5 fps fallback, reject a stalled stream.

    def __init__(self, cfg, camera_factory=None):
        if camera_factory is None:
            from drivers import Camera
            camera_factory = Camera
        self._T = np.array(cfg.T_BASE_FRONT, dtype=float)
        if (self._T.shape != (4, 4) or not np.isfinite(self._T).all()
                or not np.allclose(self._T[3], [0, 0, 0, 1])):
            raise ValueError("前置相机外参无效")
        self._closed = threading.Event()
        self._capture_lock = threading.Lock()
        self._camera = camera_factory("front", cfg)

    def _frame(self):
        frame = None if self._closed.is_set() else self._camera.latest_rgbd_with_seq()
        if frame is None:
            raise RuntimeError("前置相机已断开或无可用 RGB-D 帧")
        rgb, depth, seq, stamp = frame
        if not 0 <= time.monotonic() - stamp <= self.MAX_AGE_S:
            raise RuntimeError("前置相机画面已过期，请检查视频流")
        return rgb, depth, seq, stamp

    def healthy(self) -> bool:
        try:
            self._frame()
            return True
        except (RuntimeError, OSError):
            return False

    def capture(self, path) -> dict:
        """Save a new RGB-D pair. Timing is based on host receipt before alignment."""
        path = Path(path)
        rgb, depth, K, metadata = self.new_observation()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(stream, rgb=rgb, depth=depth, K=K, T_w_cam=self._T, **metadata)
        return dict(npz=str(path), **metadata)

    def new_observation(self):
        """One fresh aligned frame, also used for live pre-dispatch comparison."""
        with self._capture_lock:
            before = self._frame()[2]
            started = time.monotonic()
            # The driver's blocking read waits for two arrivals after the call.
            # Fetch pixels and metadata together in case the camera advanced again.
            self._camera.read_rgbd()
            rgb, depth, seq, stamp = self._frame()
            if seq <= before or stamp < started:
                raise RuntimeError("前置相机未产生新帧，已取消本次规划")
            age = time.monotonic() - stamp
            captured = datetime.now(timezone.utc) - timedelta(seconds=age)
            K = np.asarray(self._camera.intrinsics(), dtype=float)
            if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
                raise ValueError("前置相机内参无效")
            if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
                raise ValueError("前置相机 RGB 与深度画面未对齐")
            # drivers.Camera already converts sensor units to metres.
            if depth.dtype.kind != "f" or not np.isfinite(depth).all() or not ((depth > .15) & (depth < 2.2)).any():
                raise ValueError("前置相机未提供有效的米制深度")
            metadata = dict(seq=int(seq), captured_at=captured.isoformat(timespec="milliseconds"),
                            age_ms=round(age * 1000., 2))
            return rgb, depth, K, metadata

    @staticmethod
    def _jpeg(rgb, small):
        if small and rgb.shape[1] > 480:
            size = (480, max(1, round(480 * rgb.shape[0] / rgb.shape[1])))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                [cv2.IMWRITE_JPEG_QUALITY, 75 if small else 85])
        if not ok:
            raise RuntimeError("前置相机画面编码失败")
        return data.tobytes()

    def snapshot(self, small=False) -> bytes:
        return self._jpeg(self._frame()[0], small)

    def mjpeg(self):
        last_seq = None
        while not self._closed.is_set():
            try:
                rgb, _, seq, _ = self._frame()
            except (RuntimeError, OSError):
                return
            if seq != last_seq:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + self._jpeg(rgb, False) + b"\r\n"
            self._closed.wait(1 / 15)

    def close(self):
        with self._capture_lock:
            if not self._closed.is_set():
                self._closed.set()
                self._camera.close()
