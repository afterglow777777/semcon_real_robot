"""Deterministic two-cuboid depth fixture for TaskGeo and both offline arms. No image or cloud model."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
from dual_shadow import OfflinePair
from dual_motion import transform_table
from semcon.perception import Obs
from semcon.v3.brain import compile_beat, plain
from upper.semcon_v22g.coordination import schedule
from upper.semcon_v22g.planner import SplitPlanner


def depth_fixture(x, offset, span):
    """Back-project first ray hits on the table and two boxes. Labels are known test inputs."""
    cfg = RR.C._CELL_PROFILES["left"]
    T = np.array(cfg["t_base_front"])
    T[2, 3] -= cfg["table_z"]
    k = dict(fx=650., fy=650., cx=640., cy=360.)
    v, u = np.indices((720, 1280))
    rays = np.stack([(u-k["cx"])/k["fx"], (v-k["cy"])/k["fy"], np.ones_like(u)], -1) @ T[:3, :3].T
    eye = T[:3, 3]
    depth = -eye[2] / rays[:, :, 2]
    labels = np.zeros_like(v)
    half = np.array([*span, .032]) * [.5, .5, 1.]
    for i, side in enumerate(("left", "right")):
        center = transform_table([x, (2*i-1)*offset, .032], side, "left")
        near, far = (center-half-eye)/rays, (center+half-eye)/rays
        a, b = np.minimum(near, far).max(axis=2), np.maximum(near, far).min(axis=2)
        hit = (a <= b) & (a > 0.) & (a < depth)
        depth[hit] = a[hit]
        labels[hit] = i + 1
    points = eye + rays * depth[:, :, None]
    valid = (depth > .15) & (depth < 2.2)
    obs = Obs(np.zeros_like(points, dtype=np.uint8), depth, k, T, points, valid, points[valid],
              cfg["table_z"], np.eye(4), {})
    return obs, [labels == 1, labels == 2]


def replay(models, x, offset, span):
    out = RR._alloc_run_dir(Path(RR.C.OUT_ROOT)/"dual_replay")
    out.mkdir(exist_ok=True)
    obs, masks = depth_fixture(x, offset, span)
    sc = SplitPlanner("Lift both blocks", out, RR.C.V22G_PROFILE, preview=True).scene(
        obs, masks, models["grounder"].sam)
    actions, compiled = [], {}
    for i, side in enumerate(("left", "right")):
        name = f"{side} block"
        action = dict(phase=1, arm=side, object=name, contact="two_finger", motion=dict(kind="lift"),
                      finish=dict(hand="hold"), coordination="independent")
        actions.append(action)
        query = dict(object=dict(name=name, numbers=[i+1]), contact=action["contact"],
                     touch=RR.C.V22G_PROFILE["touch"])
        b = dict(query=query, finish=action["finish"], trajectory=dict(kind="line", direction=[0, 0, 1], cm=12))
        compiled[side] = compile_beat(b, sc, None)
    phase = schedule(dict(task_status="in_progress", beats=actions), "left", dict(left=None, right=None))[0]
    with OfflinePair(models, out, "left") as pair:
        report = pair.run(phase, compiled, obs, 0)
        if not report["ok"]:
            assert all(np.array_equal(w.q(), w._shadow_initial_q) for w in pair.workers.values())
            assert all(h is None for h in pair.held.values())
        report.update(fixture="synthetic cuboids", x=x, offset=offset, span=span, actions=actions)
        (out / "fixture.json").write_text(json.dumps(plain(report), indent=2, allow_nan=False), encoding="utf8")
        print(out, report["ok"], report["reason"], flush=True)
        for arm in report["arms"].values():
            print(arm["detail"][:240], flush=True)
        return report


if __name__ == "__main__":
    models, _ = RR.load_models_and_warmup()
    raise SystemExit(0 if replay(models, .34, .075, [.04, .06])["ok"] else 1)
