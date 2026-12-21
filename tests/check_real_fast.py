"""Compare opt-in worker shortcuts against original calibrated FK and sampled collisions."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planner import PureRGBDController
from robot_model import RobotModel
from sim_acceleration.real_fast import RealFast

def main():
    robot = RobotModel()
    q = np.array([2.2, -1.779, -1.808, 1.346, 0., 0.])
    checker = PureRGBDController(robot, 0.05, q)
    fast = RealFast(checker)
    target = robot.fk(q)
    answer = fast.near([target], q, 1e-3, .01)
    assert answer is not None and np.max(np.abs(robot.fk(answer[0])-target)) < 1e-5
    wrong = target.copy()
    wrong[0, 3] += 10
    assert fast.near([wrong], q, 1e-3, .01) is None
    rng = np.random.default_rng(51)
    for i in range(120):
        a = np.clip(q + rng.normal(size=6)*.12, robot.q_lo, robot.q_hi)
        b = a.copy()
        b[0] -= .29
        jaw = rng.uniform(.01,.09)
        center = robot.fk((a+b)/2)[:3,3] if i%2 else np.array([2,2,2])
        tree = cKDTree(center+rng.normal(size=(100,3))*.04)
        payload = None if i%3 else rng.normal(size=(24,3))*.02
        args = (a,b,jaw,tree,payload,i%5!=0,.05,6.)
        assert checker.segment_collision_mm(*args) == fast.original(*args)
    assert fast.stats["segment_clear"] and fast.stats["segment_original"]
    print(dict(fast.stats))

if __name__ == "__main__":
    main()
