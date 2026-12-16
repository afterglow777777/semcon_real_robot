"""config.py of the invented cell used by check_interface.py. No number here is a measurement."""

import sys
from pathlib import Path

import numpy as np

exec(compile((Path(__file__).resolve().parents[1] / "config.py").read_text(encoding="utf-8"), "config.py", "exec"))


def look_at(eye, target):
    z = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, np.cross(z, x), z]), eye
    return T


TABLE_Z = 0.05
Q_PHOTO = [2.2, -1.779, -1.808, 1.346, 0.0, 0.0]          # hand 15 deg off straight down, turned to the side
T_BASE_FRONT = look_at([1.14, 0.0, TABLE_Z + 0.66], [0.40, 0.0, TABLE_Z + 0.04])
a = np.radians(8.0)                                        # the wrist mount of the simulator: 62 mm beside the hand, 8 deg in
fwd, pos = np.array([0, -np.sin(a), np.cos(a)]), np.array([0, 0.062, 0.055 - 0.130])
x = np.cross(fwd, [0, 1.0, 0])
x /= np.linalg.norm(x)
T_TCP_WRIST = np.eye(4)
T_TCP_WRIST[:3, :3], T_TCP_WRIST[:3, 3] = np.column_stack([x, np.cross(fwd, x), fwd]), pos
KP_FINGER = 1500.0
JOINT_SPEED_MAX, FINGER_SPEED_MAX = 1.5, 0.04
DRIVERS = "fake_drivers"
sys.path.insert(0, str(Path(__file__).resolve().parent))
