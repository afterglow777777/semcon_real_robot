"""One serial arm of any number of revolute joints, as numbers. The 7-joint simulator arm and the 6-joint real one are two files."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from .state import inverse, rigid

ASSETS = Path(__file__).resolve().parent / "assets"


class Hull:
    """Convex part fixed to the frame of one joint: half spaces A p + b <= 0, vertices V, ball (c, r)."""

    def __init__(self, name, joints, V):
        h = ConvexHull(V)
        self.name, self.joints = name, joints                    # joints: how many joints move it
        self.V = h.points[h.vertices]
        _, i = np.unique(np.round(h.equations, 9), axis=0, return_index=True)      # coplanar triangles share a plane
        E = h.equations[np.sort(i)]
        self.A, self.b = E[:, :3], E[:, 3]
        self.c = self.V.mean(0)
        self.r = float(np.linalg.norm(self.V - self.c, axis=1).max())
        axes = np.vstack([np.eye(3), -np.eye(3)])
        self.first = np.unique((self.A @ axes.T).argmax(0))      # few planes that already exclude most points


class SerialArm:
    def __init__(self, d: dict):
        self.name = d["name"]
        pre, post = np.asarray(d["pre"], float), np.asarray(d["post"], float)
        self.n = len(pre)
        # T(q) = L0 Rz(q0) L1 Rz(q1) ... L(n-1) Rz(q(n-1)) Ln:   frame i sits on joint i, z is its axis
        self.L = rigid(np.array([pre[0], *(post[:-1] @ pre[1:])]))
        self.end = rigid(post[-1] @ np.asarray(d["tool"], float))
        self.q_lo, self.q_hi = np.asarray(d["q_lo"], float), np.asarray(d["q_hi"], float)
        self.v, self.a, self.j = (np.asarray(d[k], float) for k in "vaj")
        self.redundant = d["redundant"]
        self.grip = d["grip"]

        def part(h):
            P = post[h["joints"] - 1]
            return Hull(h["name"], h["joints"], np.asarray(h["V"], float) @ P[:3, :3].T + P[:3, 3])
        self.hulls = [part(h) for h in d["hulls"]]
        self.shape = [part(h) for h in d["shape"]]

    @classmethod
    def load(cls, name: str, **changes) -> "SerialArm":
        """changes: measured values that replace the file's (tool, q_lo, q_hi, v, a, j)."""
        return cls({**json.loads((ASSETS / f"arm_{name}.json").read_text()), **changes})

    def frames(self, Q) -> tuple[np.ndarray, np.ndarray]:
        """Q (m, n) -> joint frames (m, n, 4, 4) after their own turn, tool frame (m, 4, 4)."""
        Q = np.atleast_2d(np.asarray(Q, float))
        F = np.empty((len(Q), self.n, 4, 4))
        T = np.broadcast_to(np.eye(4), (len(Q), 4, 4))
        c, s = np.cos(Q), np.sin(Q)
        for i in range(self.n):
            A = T @ self.L[i]
            x = A[:, :, 0] * c[:, i, None] + A[:, :, 1] * s[:, i, None]
            A[:, :, 1] = A[:, :, 1] * c[:, i, None] - A[:, :, 0] * s[:, i, None]
            A[:, :, 0] = x
            F[:, i] = T = A
        return F, T @ self.end

    def fk(self, q) -> np.ndarray:
        G = self.frames(q)[1]
        return G[0] if np.ndim(q) == 1 else G

    def inside(self, Q) -> np.ndarray:
        return ((Q >= self.q_lo) & (Q <= self.q_hi)).all(-1)

    def tips(self, G, jaw):
        """The two fingertip points for tool poses G (m, 4, 4)."""
        h = float(np.clip(0.5 * jaw, 0.5 * self.grip["open_min"], 0.5 * self.grip["open_max"]))
        return np.stack([G[:, :3, 3] + h * G[:, :3, 0], G[:, :3, 3] - h * G[:, :3, 0]], 1)


class ArmKinematicsAdapter:
    """What the follower needs of an arm. T_frame_base: pose of the arm's base in the frame of the looks (identity for a fixed
    base; the odometry at that time once the base drives). T_tool_cam: hand camera in the tool frame, or None."""

    def __init__(self, arm: SerialArm, *, T_frame_base=None, T_tool_cam=None):
        self.arm = arm
        self.T_fb = np.eye(4) if T_frame_base is None else rigid(T_frame_base)
        self.T_tc = None if T_tool_cam is None else rigid(T_tool_cam)

    def tool(self, q) -> np.ndarray:
        return self.T_fb @ self.arm.fk(q)

    def to_base(self, T) -> np.ndarray:
        return inverse(self.T_fb) @ T

    def camera(self, q_at_exposure) -> np.ndarray:
        """T_base_cam(t) of a camera on the hand, from the joint angles at the time of the exposure."""
        if self.T_tc is None:
            raise ValueError("no camera on this hand")
        return self.tool(q_at_exposure) @ self.T_tc

    def pixels(self, depth, K, T_base_cam, q, jaw, margin=0.012) -> np.ndarray:
        """Pixels covered by the robot itself, from its joint angles: outline of every convex part, kept where the depth agrees."""
        F, G = self.arm.frames(q)
        C = inverse(rigid(T_base_cam)) @ self.T_fb
        H, W = depth.shape
        out = np.zeros((H, W), bool)
        h, g = 0.5 * jaw, self.arm.grip
        box = np.array([[x, y, z] for x in (0, g["finger_t"]) for y in (-g["pad_half_y"], g["pad_half_y"]) for z in (-g["finger_back"], g["pad_half_z"])])
        parts = [(F[0, p.joints - 1], p.V) for p in self.arm.shape] + [(G[0], box + [h, 0, 0]), (G[0], box * [-1, 1, 1] - [h, 0, 0])]
        for T, V in parts:
            X = C @ T
            P = V @ X[:3, :3].T + X[:3, 3]
            if P[:, 2].min() < 0.03:
                if P[:, 2].max() < 0.03:
                    continue
                P = P[P[:, 2] > 0.03]
            uv = P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
            uv = np.clip(uv, -4 * W, 4 * W).astype(np.float32)
            x, y, w, k = cv2.boundingRect(uv)
            grow = int(np.ceil(margin * K[0, 0] / P[:, 2].min()))
            x0, y0, x1, y1 = max(0, x - grow), max(0, y - grow), min(W, x + w + grow), min(H, y + k + grow)
            if x1 <= x0 or y1 <= y0:
                continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillConvexPoly(m, np.round(cv2.convexHull(uv)[:, 0] - [x0, y0]).astype(np.int32), 1)
            m = cv2.dilate(m, np.ones((2 * grow // 2 * 2 + 1,) * 2, np.uint8)) if grow else m
            z = depth[y0:y1, x0:x1]
            out[y0:y1, x0:x1] |= (m > 0) & (z <= P[:, 2].max() + margin)      # unmeasured pixels inside the outline are its own too
        return out
