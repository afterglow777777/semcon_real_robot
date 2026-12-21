#!/usr/bin/env python3
"""Does the running upper stack work on top of real_worker.py? Invented hardware, the real code above it:
fast_v3_er2.run_lookahead_tactile_episode, its patched Executor, compile_beat and SimClient, imported unchanged.

    python tests/check_interface.py                                        the copy in upper/; brain, SAM, TaskGeo are stand-ins
    python tests/check_interface.py --conspace <conspace> --real_models    SAM 2.1 and TaskGeo are the real ones

Scripted brain answers go through each kind of beat. The last lines say what the models were given and what each beat returned.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
UP = Path(__file__).resolve().parents[1] / "upper"
ap.add_argument("--er2", default=str(UP / "semcon_er2_v3"))
ap.add_argument("--conspace", default=str(UP / "conspace"))
ap.add_argument("--real_models", action="store_true")
ap.add_argument("--accelerated", action="store_true")
ap.add_argument("--online_follow", action="store_true")
ap.add_argument("--only", nargs="*")
ap.add_argument("--out", default="")
ap.add_argument("--drift", action="store_true", help="move the fake block during the approach")
ap.add_argument("--tip-over", action="store_true", help="tip the block 90 degrees during approach")
ap.add_argument("--obstacle", action="store_true", help="put a post in the initial path during transit")
a = ap.parse_args()
a.accelerated = a.accelerated or a.online_follow
HERE = Path(__file__).resolve().parent
tmp = Path(a.out or tempfile.mkdtemp())
cfg = tmp / "cfg.py"
tmp.mkdir(parents=True, exist_ok=True)
cfg.write_text((HERE / "fake_config.py").read_text(encoding="utf-8").replace("__file__", repr(str(HERE / "fake_config.py")))
               + f"\nER2_DIR, CONSPACE = {a.er2!r}, {a.conspace!r}\n", encoding="utf-8")
if a.online_follow:
    with cfg.open("a") as cfg_file:
        print("FRONT=dict(W=640,H=360,fps=30)",file=cfg_file)
        print("FAKE_TIP="+repr(a.tip_over),file=cfg_file)
        print("FAKE_OBSTACLE="+repr(a.obstacle),file=cfg_file)
        print("FAKE_DRIFT="+repr(a.drift),file=cfg_file)
os.environ["SEMCON_REAL_CONFIG"] = str(cfg)
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

import run_real as RR  # noqa: E402
from semcon.perception import project_points  # noqa: E402

RED, BLUE = (200, 30, 30), (30, 30, 200)


class ColourSam:
    """Stand-in for Sam2Box: the pixels of the colour that is most frequent in the box."""

    def mask(self, rgb, box_px, points=None, labels=None):
        c0, r0, c1, r1 = (int(v) for v in box_px)
        ms = [np.all(rgb == c, -1) for c in (RED, BLUE)]
        m = max(ms, key=lambda m: m[max(0, r0):r1, max(0, c0):c1].sum())
        return m, 1.0


class TopDown:
    """Stand-in for TaskGeoGrasp.plan, same arguments and answer: contacts from above (and leaning) on the middle of the part."""

    def plan(self, scene_pts, T_w_cam, part_pts, *, top_down=False, extra=None, **kw):
        assert scene_pts.ndim == 2 and T_w_cam.shape == (4, 4) and part_pts.shape[1] == 3
        lo, hi, out = part_pts.min(0), part_pts.max(0), []
        for lean in (0, 25, 40):
            s, c = np.sin(np.radians(lean)), np.cos(np.radians(lean))
            T = np.eye(4)
            z = np.array([s, 0, -c])
            T[:3, :3] = np.column_stack([[0, 1.0, 0], np.cross(z, [0, 1.0, 0]), z])
            T[:3, 3] = [*(0.5 * (lo + hi))[:2], hi[2] - 0.02]
            if extra is None or extra(T, 0.04)[0]:
                out.append(dict(rank=len(out), T=T, width=0.04, score=3.0 - 0.01 * lean, source="stand-in"))
        return out, dict(reason=None, n_ranked=len(out))


class Tip:
    def plan(self, task, direction, part_pts, part_normals, scene_pts, view_dir_world, table_z=0.0):
        return [], dict(task=task, reason="stand-in: no native contact")


def beat(numbers, contact, traj, hand, why="test"):
    return dict(seen="", task_status="in_progress", beats=[dict(
        why=why, query=dict(object=dict(name="thing", numbers=numbers, box=None), region=None, contact=contact, stay_off=[], leave_behind=[],
                            touch=dict(grip_n=8, max_n=16, friction=0.8, width_mm=40, load_n=1.5)),
        trajectory=traj, finish=dict(hand=hand), expect="")])


def episode(name, answers):
    """answers: functions (segment number of red, of blue, pixel of a table-frame point) -> brain answer."""
    d = tmp / name
    os.environ["FAKE_STATE"] = str(tmp / f"{name}_state.json")
    d.mkdir(exist_ok=True)
    seen, log, todo = {}, [], list(answers)

    def everything(rgb):
        ms = ev(rgb)
        share = [[(np.all(rgb == c, -1) & m).sum() / max(1, (np.all(rgb == c, -1) | m).sum()) for m in ms] for c in (RED, BLUE)]
        seen["n"] = [int(np.argmax(s)) + 1 if len(s) else 0 for s in share]
        seen["iou"] = [round(float(max(s)), 2) if len(s) else 0 for s in share]
        return ms

    def ask(kind, system, text, images):
        assert all(Path(p).exists() for p in images) and len(images) >= 2
        log.append((kind, len(images), text))
        if kind == "inspector":
            return dict(text=json.dumps(dict(seen="", reached=True, task_done=False, open_findings=[])))
        r = dict(seen="", task_status="done", beats=[]) if not todo else todo.pop(0)(*seen["n"], px)
        return dict(text=json.dumps(r))

    sim, info = RR.open_real("test", d, dry_run=name == "dry", record_video=name != "dry", accelerated=a.accelerated, online_follow=a.online_follow)

    def px(p):
        z = np.load(d / sorted(f.name for f in d.glob("obs_s*.npz"))[-1])
        K = dict(fx=z["K"][0, 0], fy=z["K"][1, 1], cx=z["K"][0, 2], cy=z["K"][1, 2])
        T = z["T_w_cam"].copy()
        T[2, 3] -= info["table_z"]
        return [int(v) for v in project_points(np.array([p], float), K, T)[0][0]]
    try:
        res = RR.run_episode(sim, info, models, ask, d, max_beats=max(1, len(answers)), everything=everything)
        if name != "dry":
            sim.call(dict(cmd="save_video", filename="video.mp4"))
        calls = dict(sim.calls)
    finally:
        sim.close()
    st = json.loads(Path(os.environ["FAKE_STATE"]).read_text())
    print(f"\n=== {name}: stop={res.stop_reason}  red/blue segment IoU {seen.get('iou')}\n    worker calls {calls}")
    for s in res.steps:
        if s.get("outcome"):
            print("    beat ok =", s["outcome"]["ok"], "|", s["outcome"]["detail"])
            print("      tactile:", s["tactile_plan"]["target_mode"], "| look:", s["exec_log"].get("look"), "| perf:", s["exec_log"].get("perf"))
        elif s.get("compile_error"):
            print("    compile error:", s["compile_error"])
    print("    block now at", np.round(st["block"], 3).tolist(), "held", st["held"], "| models asked:", [(k, n) for k, n, _ in log])
    (d / "episode.json").write_text(json.dumps(res.to_dict(), indent=1, default=str), encoding="utf-8")
    if name == "place" and a.online_follow and (a.tip_over or a.obstacle or a.drift):
        events = [json.loads(line) for line in (d / "follow.jsonl").read_text().splitlines()]
        assert any(step.get("outcome", {}).get("ok") for step in res.steps if step.get("outcome"))
        assert not st["held"] and np.linalg.norm(np.array(st["block"][:2]) - [.36, .12]) < .05
        if a.tip_over:
            assert calls["follow_grasp"] == 2 and calls["plan_path"] >= 2
            assert any(row["phase"] == "reseed" and row["stable_s"] >= .25 for row in events)
        if a.obstacle:
            assert any(row["phase"] == "reroute" and row["via"] > 0 for row in events)
        if a.drift:
            assert any(row.get("updates", 0) > 0 for row in events)
    return res, st


if a.real_models:
    import fast_v3_er2 as F
    models = RR.load_models(accelerated=a.accelerated)
    ev = F.FastEverything(models["grounder"].sam, nx=32, ny=20)
else:
    from types import SimpleNamespace
    models = dict(grounder=SimpleNamespace(sam=ColourSam()), taskgeo=TopDown(), tip=Tip())

    def ev(rgb):
        return [m for m in (np.all(rgb == c, -1) for c in (RED, BLUE)) if m.sum() > 50]

to = lambda p, u: dict(kind="to_point", point=u(p), shift_cm=[0, 0, 0], enter=[0, 0, -1], orient=None)      # noqa: E731
CASES = dict(
    dry=[lambda r, b, u: beat([r], "two_finger", to([0.36, 0.12, 0.02], u), "open")],
    place=[lambda r, b, u: beat([r], "two_finger", to([0.36, 0.12, 0.02], u), "open")],
    hold_then_place=[lambda r, b, u: beat([r], "two_finger", dict(kind="line", direction=[0, 0, 1], cm=6), "hold"),
                     lambda r, b, u: beat([], "keep", to([0.36, 0.12, 0.02], u), "open")],
    turn=[lambda r, b, u: beat([r], "two_finger", dict(kind="turn", axis=dict(through=u([0.36, -0.10, 0.08]), direction=[0, 0, 1]), deg=40), "open")],
    push=[lambda r, b, u: beat([r], "fingertip", dict(kind="line", direction=[-1, 0, 0], cm=6), "open")],
)
for name in a.only or CASES:
    episode(name, CASES[name])
print("\nfiles in", tmp)
