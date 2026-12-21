"""Camera-free Gemini/recorded schedule -> TaskGeo -> two offline kinematic arms.
Supply a fresh recorded scene for every successive phase. No driver or live execution option.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_real as RR
from tools.replay_v22g import Replay
from dual_motion import calibrated_arm_bases_xy
from dual_shadow import OfflinePair
from semcon.v3.brain import plain
from dual_planning import source_of, plan_observation, rejected_phase
from upper.semcon_v22g.planner import SplitPlanner


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("observations", type=Path, nargs="+", help="One recorded front-camera frame per phase")
    ap.add_argument("--task", required=True)
    ap.add_argument("--replans", type=int, choices=range(4), default=0,
                    help="Extra semantic attempts on the unchanged frame after a rejected phase (0-3)")
    ap.add_argument("--recorded-at-photo", action="store_true",
                    help="Reconstruct self masks only for captures taken with BOTH arms parked at q_photo")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--responses", type=Path)
    mode.add_argument("--gemini", action="store_true", help="Send the recorded views and task to Gemini")
    args = ap.parse_args()
    if len({p.resolve() for p in args.observations}) < len(args.observations):
        ap.error("each phase requires a fresh recording")
    out = RR._alloc_run_dir(Path(RR.C.OUT_ROOT) / "dual_replay")
    print(out, flush=True)
    src = source_of(args.observations[0])
    if any(source_of(file) != src for file in args.observations[1:]):
        ap.error("recordings must share a calibrated source frame")
    log = dict(offline=True, task=args.task, source_frame=src, backend="gemini" if args.gemini else "script",
               phases=[], task_verified=False, assumed_photo_pose=args.recorded_at_photo)
    models, segment = RR.load_models_and_warmup()
    planner = SplitPlanner(args.task, out, RR.C.V22G_PROFILE, roi=RR.C.SAM_ROI, preview=True, arm=src,
                           dual_arm=True, arm_bases_xy=calibrated_arm_bases_xy(src))
    client = RR.make_client("gemini-v22g", RR.C.INSPECTOR_MODEL) if args.gemini else None
    model = client.remote if client is not None else Replay(args.responses)
    try:
        with OfflinePair(models, out, src) as pair:
            for n, file in enumerate(args.observations):
                ok = plan_observation(file, pair=pair, planner=planner, model=model, segment=segment, log=log,
                                      n=n, assume_photo=args.recorded_at_photo, replans=args.replans)
                item = log["phases"][-1]
                report = item.get("replay", {})
                print(json.dumps(dict(frame=n, ok=ok, reason=report.get("reason", item.get("feedback")),
                                      arms=list(report.get("arms", {}))), ensure_ascii=False), flush=True)
                if not ok:
                    return 1
        return 0
    except Exception as exc:
        log["error"] = str(exc)
        raise
    finally:
        RR.close_client(client)
        (out / "replay.json").write_text(json.dumps(plain(log), indent=2, ensure_ascii=False,
                                                   allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
