"""Invented hardware behind the interface of drivers.py: a table, a red block, a blue pad, a hand that can hold the block.
Just enough physics to exercise the protocol (grip force, weight, support, pushing); it proves nothing about real grasping."""
import json
import os

import numpy as np

from robot_model import HALF_MIN, RobotModel

M = RobotModel()
W_OBJ = 1.5                                                 # N


class World:
    def __init__(self, cfg):
        self.cfg, self.tz = cfg, cfg.TABLE_Z
        self.q, self.half, self.h_cmd = np.array(cfg.Q_PHOTO, float), 0.03, 0.03
        self.block = dict(c=np.array([0.36, -0.10, self.tz + 0.04]), R=np.eye(3), s=np.array([0.04, 0.04, 0.08]), rgb=(200, 30, 30))
        self.pad = dict(c=np.array([0.36, 0.12, self.tz + 0.01]), R=np.eye(3), s=np.array([0.12, 0.12, 0.02]), rgb=(30, 30, 200))
        self.grasp, self.tip = None, np.zeros(3)

    def G(self):
        return M.fk(self.q)

    def floor(self):
        over = np.all(np.abs(self.block["c"][:2] - self.pad["c"][:2]) < 0.07)
        return self.tz + (0.02 if over else 0.0)

    def bottom(self):
        b = self.block
        return b["c"][2] - 0.5 * float(np.abs(b["R"][2]) @ b["s"])

    def between(self):
        """Half width of the block along the closing axis if it is between the pads."""
        T, b = self.G(), self.block
        d = T[:3, :3].T @ (b["c"] - T[:3, 3])
        ext = 0.5 * np.abs(T[:3, :3].T @ b["R"]) @ b["s"]
        return float(ext[0]) if abs(d[0]) < 0.02 and abs(d[1]) < ext[1] and abs(d[2]) < ext[2] + 0.01 else None

    def move_fingers(self):
        w = self.between()
        stop = w if w is not None and self.half >= w - 1e-6 else HALF_MIN
        self.half = max(stop, self.half + np.clip(self.h_cmd - self.half, -0.003, 0.003))
        pressed = w is not None and abs(self.half - w) < 1e-6 and self.h_cmd < w
        if pressed and self.grasp is None:
            self.grasp = np.linalg.inv(self.G()) @ np.block([[self.block["R"], self.block["c"][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
        if not pressed and self.grasp is not None:
            self.grasp = None
            self.block["c"][2] += self.floor() - self.bottom()

    def move_arm(self, q):
        self.q = self.q + 0.8 * (np.asarray(q, float) - self.q)
        T, b = self.G(), self.block
        self.tip = np.zeros(3)
        if self.grasp is not None:
            P = T @ self.grasp
            b["R"], b["c"] = P[:3, :3], P[:3, 3].copy()
        elif self.half < 0.007:                             # closed fingertips push the block ahead of them
            d = T[:3, 3] + 0.015 * T[:3, 2] - b["c"]
            e = 0.5 * np.abs(b["R"]) @ b["s"]
            if np.all(np.abs(d) < e):
                k = int(np.argmin(e[:2] - np.abs(d[:2])))
                s = np.sign(d[k])
                b["c"][k] -= s * (e[k] - abs(d[k]))
                f = np.zeros(3)
                f[k] = 2.0 * s
                self.tip = T[:3, :3].T @ f

    def forces(self):
        F, T = np.zeros((3, 3)), self.G()
        if self.grasp is not None:
            n = float(np.clip(self.cfg.KP_FINGER * (self.half - self.h_cmd), 0, 20))
            F[0, 0], F[1, 0] = n, -n
            over = self.bottom() - self.floor()
            load = W_OBJ if over > 0.001 else W_OBJ - min(6.0, 1500 * (0.001 - over))
            F[:2] += 0.5 * (T[:3, :3].T @ [0, 0, -load])
        F[2] = self.tip
        return F

    def render(self, T, K, W, H):
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        D = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ T[:3, :3].T
        o = T[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (self.tz - o[2]) / D[..., 2]
            P = o + t[..., None] * D
            ok = (t > 0) & (P[..., 0] > 0.1) & (P[..., 0] < 0.9) & (np.abs(P[..., 1]) < 0.6)
            depth, rgb = np.where(ok, t, 0.0), np.full((H, W, 3), 60, np.uint8)
            rgb[ok] = 150 + 30 * ((np.floor(P[ok][:, 0] / 0.05) + np.floor(P[ok][:, 1] / 0.05)) % 2)[:, None].astype(np.uint8)
            for b in (self.block, self.pad, *getattr(self, "posts", ())):
                # A static post costs a third full raycast on the simulated CPU camera.
                # Cache its ray depths only. Each exposure still resolves occlusions.
                post = b is not self.block and b is not self.pad
                if post:
                    key = (W, H, T.tobytes(), K.tobytes(), b["R"].tobytes(), b["s"].tobytes(), b["c"].tobytes())
                if post and getattr(self, "post_layer", (None,))[0] == key:
                    _, n, f = self.post_layer
                else:
                    oo, dd = b["R"].T @ (o - b["c"]), D @ b["R"]
                    t1, t2 = (-0.5 * b["s"] - oo) / dd, (0.5 * b["s"] - oo) / dd
                    n, f = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
                    if post:
                        self.post_layer = key, n, f
                hit = (f > n) & (n > 0) & ((n < depth) | (depth == 0))
                depth[hit], rgb[hit] = n[hit], b["rgb"]
        return rgb, depth.astype(np.float32)


_w = None


def world(cfg):
    global _w
    _w = _w or World(cfg)
    return _w


class Arm:
    def __init__(self, cfg): self.w = world(cfg)
    def read_q(self): return self.w.q.copy()
    def send_q(self, q): self.w.move_arm(q)
    def external_force(self): return self.w.G()[:3, :3] @ self.w.forces().sum(0)
    def close(self):
        if os.environ.get("FAKE_STATE"):
            json.dump(dict(block=self.w.block["c"].tolist(), held=self.w.grasp is not None, q=self.w.q.tolist()), open(os.environ["FAKE_STATE"], "w"))


class Gripper:
    def __init__(self, cfg): self.w = world(cfg)
    def read_width(self): return 2 * self.w.half
    def send_half_gap(self, h):
        self.w.h_cmd = float(h)
        self.w.move_fingers()
    def close(self): pass


class Touch:
    def __init__(self, cfg): self.w = world(cfg)
    def tare(self): pass
    def read(self): return self.w.forces()
    def close(self): pass


class Camera:
    def __init__(self, name, cfg):
        self.w, self.name, self.cfg = world(cfg), name, cfg
        s = cfg.FRONT if name == "front" else cfg.WRIST
        self.W, self.H = s["W"], s["H"]
        f = self.H / 2 / np.tan(np.radians(42.5 if name == "front" else 58.0) / 2)
        self.K = np.array([[f, 0, self.W / 2], [0, f, self.H / 2], [0, 0, 1.0]])

    def pose(self): return np.asarray(self.cfg.T_BASE_FRONT) if self.name == "front" else self.w.G() @ self.cfg.T_TCP_WRIST
    def intrinsics(self): return self.K
    def read_rgbd(self):
        if (self.name=="front" and getattr(self.cfg,"FAKE_OBSTACLE",False) and self.w.G()[0,3] > .02):
            self.w.posts = [dict(c=np.array([.31,.205,self.w.tz+.080]), R=np.eye(3),
                                 s=np.array([.045,.045,.16]), rgb=(30,180,40))]
        if (self.name=="front" and getattr(self.cfg,"FAKE_TIP",False) and self.w.grasp is None
                and not getattr(self, "tipped", False)
                and np.linalg.norm(self.w.G()[:3,3]-self.w.block["c"])<.18):
            self.tipped = True
            self.w.block["R"] = np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
            self.w.block["c"][2] += self.w.floor()-self.w.bottom()
        if (self.name=="front" and getattr(self.cfg,"FAKE_DRIFT",False) and self.w.grasp is None
                and np.linalg.norm(self.w.G()[:3,3]-self.w.block["c"])<.145):
            self.w.block["c"][1] = min(-.065,self.w.block["c"][1]+.0015)
        return self.w.render(self.pose(), self.K, self.W, self.H)
    def latest_rgb(self):
        k = 4.0
        K = self.K / k
        K[2, 2] = 1
        return self.w.render(self.pose(), K, int(self.W / k), int(self.H / k))[0]
    def close(self): pass
