"""What one look gives and what is known about one thing. Lengths in m, angles in rad, times in s, poses are 4x4 in `frame_id`."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


def rigid(T) -> np.ndarray:
    """A finite rigid transform (or a stack of them), rotation projected back onto SO(3)."""
    T = np.array(T, float, copy=True)
    if T.shape[-2:] != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[..., 3, :], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("not a transform")
    U, s, V = np.linalg.svd(T[..., :3, :3])
    if np.any(abs(s - 1) > 1e-3) or np.any(np.linalg.det(U @ V) < 0):
        raise ValueError("not a rotation")
    T[..., :3, :3] = U @ V
    return T


def inverse(T) -> np.ndarray:
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3], out[..., 3, 3] = R, 1
    out[..., :3, 3] = -np.einsum("...ij,...j", R, T[..., :3, 3])
    return out


def exp(xi) -> np.ndarray:
    """Twist (rotation vector, translation) -> 4x4, rotation about the origin, then translation."""
    w, a = np.asarray(xi[:3], float), float(np.linalg.norm(xi[:3]))
    X = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    T = np.eye(4)
    if a > 1e-12:
        T[:3, :3] += np.sin(a) / a * X + (1 - np.cos(a)) / a**2 * X @ X
    T[:3, 3] = xi[3:]
    return T


def moved(T1, T2, corners) -> float:
    """Distance between two poses of the same body: the farthest that any of its points went. Rotation is included, in metres."""
    X = np.asarray(corners)
    return float(np.linalg.norm(X @ (T1[:3, :3] - T2[:3, :3]).T + T1[:3, 3] - T2[:3, 3], axis=1).max())


@dataclass(frozen=True)
class ObjectState:
    """One thing. The six fields are the contract with every other module; nothing may leave one out.
    frame_id   frame of T_O; "base" for a fixed arm, "odom"/"map" once the base drives
    timestamp  capture time of the last look that saw the thing whole
    T_O        pose of the thing in frame_id
    eps0       bound on the error of that look (m)
    w          bound on the speed of the thing's surface since then (m/s)
    parent     what it is fixed to or carried by: None (free), a support, or the hand"""
    frame_id: str
    timestamp: float
    T_O: np.ndarray
    eps0: float
    w: float
    parent: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "T_O", rigid(self.T_O))
        if not (self.eps0 >= 0 and self.w >= 0 and np.isfinite([self.eps0, self.w, self.timestamp]).all()):
            raise ValueError("eps0, w and timestamp must be finite, eps0 and w not negative")

    def age(self, now: float) -> float:
        return now - self.timestamp

    def error(self, now: float) -> float:
        """How far any point of the thing may be from where T_O puts it."""
        return self.eps0 + self.w * max(0.0, self.age(now))

    def expressed_in(self, frame_id: str, T_new_old, eps: float = 0.0) -> "ObjectState":
        """The same thing in another frame, for a base or a camera that moves. eps: error of T_new_old at the thing."""
        return replace(self, frame_id=frame_id, T_O=rigid(T_new_old) @ self.T_O, eps0=self.eps0 + eps)


@dataclass(frozen=True)
class Frame:
    """One RGB-D look. T_base_cam is the camera (x right, y down, z forward) in frame_id AT `timestamp`: from calibration for a
    fixed camera, from the joint angles at that time for one on the hand. robot: pixels covered by the robot itself, or None."""
    rgb: np.ndarray
    depth: np.ndarray            # m, 0 or nan = not measured
    K: np.ndarray                # 3x3
    T_base_cam: np.ndarray
    timestamp: float
    robot: np.ndarray | None = None
    frame_id: str = "base"
