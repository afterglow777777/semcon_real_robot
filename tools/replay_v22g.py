"""Inspect a saved RGB-D observation without constructing a robot worker or executor."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
from conspace.sim.sam_seg import Sam2Box
from semcon.perception import load_obs
from semcon.v3.brain import compile_beat, plain
from upper.semcon_v22g.planner import SplitPlanner
from upper.semcon_v22g.proposals import Candidates
from which_one import draw


class Replay:
    def __init__(self, path):
        self.responses = iter(json.loads(path.read_text(encoding="utf-8")))

    def ask(self, system, user, images, *, native, limit):
        item = next(self.responses, None)
        if item is None or item["native"] is not native:
            raise ValueError("Missing or out-of-order recorded response")
        return item["answer"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("npz", type=Path, help="Saved front-camera obs_s00.npz with an empty gripper")
    ap.add_argument("--task", help="English instruction for an empty hand")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--responses", type=Path, help="Replay JSON answers locally without a model API")
    mode.add_argument("--brain_model", choices=RR.SPLIT_MODELS, help="Send RGB views to the selected model")
    args = ap.parse_args()
    if (args.responses or args.brain_model) and not args.task:
        ap.error("--task is required when planning")
    obs = load_obs(dict(npz=args.npz), RR.C.TABLE_Z)
    out = RR._alloc_run_dir(Path(RR.C.OUT_ROOT) / "v22g_replay")
    print(out, flush=True)
    planner = SplitPlanner(args.task, out, RR.C.V22G_PROFILE, roi=RR.C.SAM_ROI, preview=True)
    sam = Sam2Box()
    segment = RR.WorkspaceFastEverything(sam, roi=RR.C.SAM_ROI, depth_guided=RR.C.SAM_DEPTH_GUIDED,
                                         use_bf16=RR.C.SAM_BFLOAT16)
    masks = segment(obs.rgb, obs=obs)
    draw(obs.rgb, masks).save(out / "s00_seg.jpg", quality=92)
    scene = planner.scene(obs, masks, sam)
    if not (args.responses or args.brain_model):
        gallery = Candidates(scene.obs, scene.masks)
        gallery.gallery().save(out / "candidates_00.jpg")
        print("Gallery ID -> SAM number:", [e[1] for e in gallery.entries])
        return
    context = dict(scene=scene, held=None, note="", findings=[], n=0)
    if args.responses:
        result = planner.plan(Replay(args.responses), **context)
    else:
        client = RR.make_client(args.brain_model, RR.C.INSPECTOR_MODEL)
        try:
            result = client.ask("brain", "", "", [], planner=planner, **context)
        finally:
            RR.close_client(client)
    log = dict(source=str(args.npz), task=args.task, backend=args.brain_model or "recorded",
               split=result["split"], error=result.get("error"))
    try:
        if log["error"]:
            raise SystemExit(log["error"])
        log["plan"] = json.loads(result["text"])
        first = compile_beat(log["plan"]["beats"][0], scene, None)
        log["compiled"] = dict(object=first.name, points=len(first.obj), trajectory=plain(first.traj))
        print(json.dumps(log["compiled"], ensure_ascii=False))
    except Exception as exc:
        log["error"] = str(exc)
        raise
    finally:
        (out / "replay.json").write_text(json.dumps(plain(log), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
