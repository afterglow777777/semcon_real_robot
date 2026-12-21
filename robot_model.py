"""The robot as geometry: reBot B601-RS + gripper_cheap. Forward kinematics, Jacobian, inverse kinematics and the convex
hulls of every link. It replaces what the running worker reads from its MuJoCo model; nothing here talks to hardware.

Frames: base = robot base_link = the "world" of the whole stack. G = gripper frame: origin between the pads, x closing,
y pad width, z from the palm to the object (the TCP of TaskGeo and of every pose in the protocol).

Sources: assets/rebot_kin.json and assets/rebot_hulls.json come from the project's USD (rebot_b601_gripper_cheap.usda);
the gripper boxes are those of conspace/libero/gripper_cheap_mj.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).resolve().parent / "assets"
LINKS = ["link1", "link2", "link3", "link4", "link5", "link6"]
HALF_MIN, HALF_MAX = 0.0025, 0.045
# gripper_cheap in G (lo, hi), metres; the fingers are given for the pad face at x = 0 and shift with the opening
MOTOR_BOX = ((-0.040, -0.030, -0.130), (0.040, 0.030, -0.075))
RAIL_SEAT = ((-0.085, -0.022, -0.075), (0.085, 0.022, -0.045))
FINGER = ((0.000, -0.010, -0.045), (0.015, 0.010, 0.015))


def T_from(p, q_wxyz) -> np.ndarray:
    T = np.eye(4)
    w, x, y, z = q_wxyz
    T[:3, :3], T[:3, 3] = Rotation.from_quat([x, y, z, w]).as_matrix(), p
    return T


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def box(lo, hi) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)


def hull(frame: str, name: str, V) -> dict:
    """Half spaces A p + b <= 0, vertices V, bounding sphere (c, R), in the frame's own coordinates."""
    H = ConvexHull(np.asarray(V, float))
    Vh = H.points[H.vertices]
    c = Vh.mean(0)
    dof = 0 if frame == "base_link" else (int(frame[4]) if frame.startswith("link") and frame[4:].isdigit() else 6)
    return dict(body=frame, name=name, dof=dof, A=H.equations[:, :3], b=H.equations[:, 3], V=Vh, c=c,
                R=float(np.linalg.norm(Vh - c, axis=1).max()))


class RobotModel:
    def __init__(self, T_link6_tcp=None, q_lower=None, q_upper=None, tool_boxes=()):
        """T_link6_tcp, q_lower, q_upper: measured values, None keeps those of the USD. tool_boxes: extra solid boxes fixed
        to the hand in G, [(lo, hi), ...] (the wrist camera and its bracket)."""
        k = json.loads((ASSETS / "rebot_kin.json").read_text())
        assert all(j["axis"] == "Z" for j in k["chain"])
        self.pre = [T_from(j["localPos0"], j["localRot0"]) for j in k["chain"]]
        self.post = [np.linalg.inv(T_from(j["localPos1"], j["localRot1"])) for j in k["chain"]]
        m = k["tcp_mount"]
        self.T_tool = np.asarray(T_link6_tcp, float) if T_link6_tcp is not None else \
            T_from(m["localPos0"], m["localRot0"]) @ np.linalg.inv(T_from(m["localPos1"], m["localRot1"]))
        self.dof = len(self.pre)
        self.q_lo = np.asarray(q_lower, float) if q_lower is not None else np.radians([j["lower_deg"] for j in k["chain"]])
        self.q_hi = np.asarray(q_upper, float) if q_upper is not None else np.radians([j["upper_deg"] for j in k["chain"]])

        meshes = json.loads((ASSETS / "rebot_hulls.json").read_text())
        solid = {l: [hull(l, l, h["V"]) for h in meshes[l] if h["collision"]] for l in meshes}
        hand = [hull("G", "gripper:motor_box", box(*MOTOR_BOX)), hull("G", "gripper:rail_seat", box(*RAIL_SEAT))] + \
               [hull("G", f"gripper:tool_box{i}", box(*b)) for i, b in enumerate(tool_boxes)]
        # planner: links 2-6 and the hand, as in the running worker (links 2-7 of its 7-joint arm); fingers are checked apart
        self.link_hulls = [h for l in LINKS[1:] for h in solid[l]] + hand
        # self filter: everything a joint moves, link 1 and the fingers included; only the base stays in the cloud
        lo, hi = np.array(FINGER[0]), np.array(FINGER[1])
        self.self_hulls = [h for l in LINKS for h in solid[l]] + hand + \
            [hull("F1", "finger1", box(lo, hi)), hull("F2", "finger2", box(lo * [-1, 1, 1], hi * [-1, 1, 1]))]

    # ------------------------------------------------------------------------------------------ kinematics
    def frames(self, q, open_w: float = 0.04) -> dict[str, np.ndarray]:
        """Pose of every link, of G and of the two fingers, in the base frame."""
        T, out = np.eye(4), {}
        for name, A, B, qi in zip(LINKS, self.pre, self.post, q):
            T = T @ A @ rotz(float(qi)) @ B
            out[name] = T
        G = T @ self.T_tool
        half = float(np.clip(0.5 * open_w, HALF_MIN, HALF_MAX))
        F1, F2 = G.copy(), G.copy()
        F1[:3, 3] += half * G[:3, 0]
        F2[:3, 3] -= half * G[:3, 0]
        return dict(out, G=G, F1=F1, F2=F2)

    def frames_and_joints(self, q, open_w: float = 0.04) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Return (frames dict, 6x3 joint axis origins O, 6x3 joint unit Z-axes Z) in base frame."""
        T, out = np.eye(4), {}
        O = np.empty((len(LINKS), 3), dtype=float)
        Z = np.empty((len(LINKS), 3), dtype=float)
        for idx, (name, A, B, qi) in enumerate(zip(LINKS, self.pre, self.post, q)):
            J = T @ A
            O[idx] = J[:3, 3]
            Z[idx] = J[:3, 2]
            T = J @ rotz(float(qi)) @ B
            out[name] = T
        G = T @ self.T_tool
        half = float(np.clip(0.5 * open_w, HALF_MIN, HALF_MAX))
        F1, F2 = G.copy(), G.copy()
        F1[:3, 3] += half * G[:3, 0]
        F2[:3, 3] -= half * G[:3, 0]
        out.update(G=G, F1=F1, F2=F2)
        return out, O, Z

    def fk(self, q) -> np.ndarray:
        T = np.eye(4)
        for A, B, qi in zip(self.pre, self.post, q):
            T = T @ A @ rotz(float(qi)) @ B
        return T @ self.T_tool

    def jacobian(self, q) -> tuple[np.ndarray, np.ndarray]:
        """(TCP pose, 6 x dof geometric Jacobian of the TCP in the base frame: linear rows, then angular)."""
        T, ax, org = np.eye(4), [], []
        for A, B, qi in zip(self.pre, self.post, q):
            J = T @ A
            ax.append(J[:3, 2])
            org.append(J[:3, 3])
            T = J @ rotz(float(qi)) @ B
        G = T @ self.T_tool
        Z, O = np.array(ax), np.array(org)
        return G, np.vstack([np.cross(Z, G[:3, 3] - O).T, Z.T])

    @staticmethod
    def clean_se3(T_in) -> np.ndarray:
        """Project rotation block onto exact SO(3) (det=+1) and enforce homogeneous bottom row."""
        T = np.array(T_in, dtype=np.float64, copy=True)
        R = T[..., :3, :3]
        U, _, Vt = np.linalg.svd(R)
        R_so3 = U @ Vt
        if R_so3.ndim == 2:
            if np.linalg.det(R_so3) < 0.0:
                U[:, -1] *= -1.0
                R_so3 = U @ Vt
        else:
            neg = np.linalg.det(R_so3) < 0.0
            if np.any(neg):
                U[neg, :, -1] *= -1.0
                R_so3 = U @ Vt
        T[..., :3, :3] = R_so3
        T[..., 3, :] = [0.0, 0.0, 0.0, 1.0]
        return np.ascontiguousarray(T)

    def build_ufca_solver(self, ufca_cls=None):
        """Construct UfcaIKC directly from this RobotModel (single source of truth in q_kin coordinates)."""
        if ufca_cls is None:
            from ufca_ik import UfcaIKC as ufca_cls
        B = self.clean_se3(self.pre[0])
        Fs = [self.clean_se3(b @ a) for b, a in zip(self.post, [*self.pre[1:], self.T_tool])]
        solver = ufca_cls(B, Fs)
        solver.settle()
        return solver
