#!/usr/bin/env python3
"""Recognition after segmentation: SAM 2.1 cuts the whole first frame into numbered segments (no simulator boxes, no
names), then a VLM says which number is the thing the brain named. The same questions for every VLM.

Questions come from the gold arm of a brain_eval run: its first plan holds the simulator box of every goal object and
place in the first frame (the answer key). The name asked is the one the frozen brain used for it.

  segment --tag p01                          (GPU)  numbered images, candidates.json, questions.jsonl
  qwen    --tag p01                          (GPU)  base Qwen3-VL-8B picks numbers
  gpt     --tag p01 --key_file <path>        (no GPU, where api.openai.com is reachable)
  score   --tag p01
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

EVAL = ROOT / "outputs" / "semcon_v2" / "brain_eval"
OUT = ROOT / "outputs" / "semcon_v2" / "which_one"
MAX_SEGS = 45
HIT_IOU = 0.4
SYSTEM = ("You help a robot find things. The first image is the camera view. The second is the same view cut into "
          "segments: each has a coloured outline and a number. Judge from the first image what each thing is, then "
          "answer with the number of the segment that covers the whole thing asked for, not a part of it. "
          'Output only JSON: {"number": <int>}, or {"number": null} if no segment covers it.')


def box_iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


# ---------------------------------------------------------------------------------------------- segmentation
class Everything:
    """SAM 2.1 prompted with a grid of single points; duplicates and near-duplicates merged, the table dropped."""

    def __init__(self, device="cuda"):
        from conspace.sim.sam_seg import Sam2Box
        s = Sam2Box(device=device)
        self.proc, self.model, self.dev = s.proc, s.model, device

    def __call__(self, rgb: np.ndarray, nx=40, ny=24) -> list[np.ndarray]:
        import torch
        import torch.nn.functional as TF
        from PIL import Image
        H, W = rgb.shape[:2]
        xs, ys = (np.arange(nx) + 0.5) * W / nx, (np.arange(ny) + 0.5) * H / ny
        pts = [[float(x), float(y)] for y in ys for x in xs]
        masks, scores = [], []
        with torch.inference_mode():
            first = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.dev)
            emb = self.model.get_image_embeddings(first["pixel_values"])
            for i in range(0, len(pts), 64):
                p = pts[i:i + 64]
                inp = self.proc(images=Image.fromarray(rgb), input_points=[[[q] for q in p]],
                                input_labels=[[[1]] * len(p)], return_tensors="pt").to(self.dev)
                o = self.model(image_embeddings=emb, input_points=inp["input_points"],
                               input_labels=inp["input_labels"], multimask_output=True)
                m, s = o.pred_masks[0].flatten(0, 1).float(), o.iou_scores[0].flatten()
                stab = (m > 1).flatten(1).sum(1) / (m > -1).flatten(1).sum(1).clamp(min=1)
                area = (m > 0).flatten(1).float().mean(1)
                ok = (s > 0.75) & (stab > 0.85) & (area > 0.0004) & (area < 0.25)
                masks.append(m[ok])
                scores.append((s * stab)[ok])
            m, s = torch.cat(masks), torch.cat(scores)
            order = s.argsort(descending=True)
            b = (m[order] > 0).flatten(1).float()
            inter = b @ b.T
            ar = b.sum(1)
            kept: list[int] = []
            for k in range(len(b)):
                if all(inter[k, j] / (ar[k] + ar[j] - inter[k, j]) < 0.7 for j in kept):
                    kept.append(k)
            # a big share of a segment that lies inside another one is a part of it (a bowl's inside, a plate's ring)
            parts = {k for k in kept for j in kept if j != k and inter[k, j] > 0.9 * ar[k] and ar[j] < 4 * ar[k]
                     and ar[j] > ar[k]}
            kept = [k for k in kept if k not in parts]
            kept = sorted(kept, key=lambda k: -float(ar[k]))[:MAX_SEGS]
            full = TF.interpolate(m[order][kept][:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0
        return [x.cpu().numpy() for x in full]


def draw(rgb: np.ndarray, masks: list[np.ndarray]):
    import colorsys
    import cv2
    from PIL import Image
    im = rgb.copy()
    cols = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb((k * 0.618) % 1, 0.9, 1.0)) for k in range(len(masks))]
    for m, c in zip(masks, cols):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, c, 2)
    for k, (m, c) in enumerate(zip(masks, cols)):
        own = m.copy()                                   # the label sits where no smaller segment covers this one
        for j, o in enumerate(masks):
            if j != k and o.sum() < m.sum():
                own &= ~o
        d = cv2.distanceTransform((own if own.sum() > 60 else m).astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(int(d.argmax()), d.shape)
        t = str(k + 1)
        (w, h), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(im, (x - w // 2 - 3, y - h // 2 - 3), (x + w // 2 + 3, y + h // 2 + 4), (0, 0, 0), -1)
        cv2.putText(im, t, (x - w // 2, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2, cv2.LINE_AA)
    return Image.fromarray(im)


def segment(tag: str) -> None:
    from PIL import Image
    from semcon.beatdata import libero_bench as LB
    from semcon.oracle import goal_supported, order_goals, task_meta
    out = OUT / tag
    (out / "images").mkdir(parents=True, exist_ok=True)
    seg, cands, qs = Everything(), {}, []
    brain = {}
    for p in sorted((EVAL / tag).glob("episodes_s*.jsonl")):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            if r["arm"] == "brain":
                brain[(r["suite"], r["task_id"], r["init_id"])] = r
    for (s, t, i), br in sorted(brain.items()):
        d = EVAL / tag / "gold" / f"{s}_t{t:02d}" / f"init{i:02d}"
        key, meta = f"{s}_t{t:02d}_i{i:02d}", task_meta(s, t)
        rgb = np.load(d / "obs_init.npz")["rgb"]
        masks = seg(rgb)
        Image.fromarray(rgb).save(out / "images" / f"{key}.jpg", quality=93)
        draw(rgb, masks).save(out / "images" / f"{key}_seg.jpg", quality=93)
        H, W = rgb.shape[:2]
        bx = []
        for m in masks:
            ys, xs = np.nonzero(m)
            bx.append([int(1000 * xs.min() / W), int(1000 * ys.min() / H), int(1000 * xs.max() / W),
                       int(1000 * ys.max() / H)])
        cands[key] = bx
        gold = json.loads(json.loads((d / "episode.json").read_text(encoding="utf-8"))["plans"][0]["raw"])["beats"]
        goals = order_goals([g for g in meta["goal"] if goal_supported(g)])
        plan = (br["brain"][0].get("plan") or [])
        for k, (b, g) in enumerate(zip(gold, goals)):
            if b["post_contact"]["motion"] != "place":
                continue
            mine = next((x for x in plan if LB.names_match(x.get("target", ""), g[1], ())), {})
            q = dict(key=key, suite=s, task_id=t, init_id=i, language=meta["language"])
            qs.append(q | dict(id=f"{key}:{k}:target", role="target", item=g[1], box=b["pre_contact"]["bbox_2d"],
                               name=mine.get("target") or LB.category(g[1])))
            ref = mine.get("reference")
            if ref and "right" not in ref and "left" not in ref:
                qs.append(q | dict(id=f"{key}:{k}:place", role="place", item=g[2], name=ref,
                                   box=b["post_contact"]["target"]["bbox_2d"]))
        print(key, len(masks), "segments", flush=True)
    (out / "candidates.json").write_text(json.dumps(cands), encoding="utf-8")
    with open(out / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(len(qs), "questions on", len(cands), "frames")


# ---------------------------------------------------------------------------------------------- asking
def jobs(tag: str) -> list[dict]:
    out = OUT / tag
    js = []
    for q in map(json.loads, open(out / "questions.jsonl", encoding="utf-8")):
        what = (f"the {q['name']} that the robot must pick up or move" if q["role"] == "target"
                else f"the {q['name']} where the thing must end up")
        js.append(dict(id=q["id"], system=SYSTEM, text=f"The robot's task: {q['language']}\nWhich number is {what}?",
                       images=[str(out / "images" / f"{q['key']}.jpg"), str(out / "images" / f"{q['key']}_seg.jpg")]))
    return js


def ask_qwen(tag: str, batch: int = 6) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from semcon.brain import DEFAULT_MODEL
    proc = AutoProcessor.from_pretrained(str(DEFAULT_MODEL))
    proc.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(str(DEFAULT_MODEL), dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to("cuda").eval()
    js = jobs(tag)
    with open(OUT / tag / "answers_qwen.jsonl", "w", encoding="utf-8") as f:
        for i in range(0, len(js), batch):
            ch = js[i:i + batch]
            ims = [[Image.open(p).convert("RGB") for p in j["images"]] for j in ch]
            msgs = [[{"role": "system", "content": [{"type": "text", "text": j["system"]}]},
                     {"role": "user", "content": [{"type": "image", "image": x} for x in im] +
                      [{"type": "text", "text": j["text"]}]}] for j, im in zip(ch, ims)]
            tx = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            enc = proc(text=tx, images=[x for im in ims for x in im], padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=40, do_sample=False)
            for j, s in zip(ch, proc.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                f.write(json.dumps(dict(id=j["id"], text=s)) + "\n")
    print("qwen done", len(js))


def score(tag: str) -> dict:
    out = OUT / tag
    cands = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    qs = [json.loads(l) for l in open(out / "questions.jsonl", encoding="utf-8")]
    rep, rows = {}, defaultdict(dict)
    for q in qs:
        q["best_iou"] = round(max((box_iou(b, q["box"]) for b in cands[q["key"]]), default=0.0), 3)
    for p in sorted(out.glob("answers_*.jsonl")):
        who = p.stem.split("_", 1)[1]
        ans = {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8")) if "error" not in r}
        agg = defaultdict(lambda: [0, 0, 0])
        for q in qs:
            if q["id"] not in ans:
                continue
            m = re.search(r'"number"\s*:\s*(\d+)', ans[q["id"]].get("text", ""))
            n = int(m.group(1)) if m else None
            v = box_iou(cands[q["key"]][n - 1], q["box"]) if n and n <= len(cands[q["key"]]) else 0.0
            rows[q["id"]][who] = dict(number=n, iou=round(v, 3), hit=v >= HIT_IOU)
            for g in (q["role"], f"{q['role']}:{q['suite']}"):
                a = agg[g]
                a[0] += 1
                a[1] += q["best_iou"] >= HIT_IOU
                a[2] += v >= HIT_IOU
        rep[who] = {g: dict(n=a[0], segment_exists=a[1], right=a[2]) for g, a in sorted(agg.items())}
    (out / "summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    with open(out / "scored.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q | dict(answers=rows[q["id"]]), ensure_ascii=False) + "\n")
    print(json.dumps(rep, indent=1))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("segment", "qwen", "gpt", "score"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--key_file")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max_usd", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "segment":
        segment(a.tag)
    elif a.cmd == "qwen":
        ask_qwen(a.tag)
    elif a.cmd == "gpt":
        from semcon.v2.gpt import Client
        js = jobs(a.tag)
        Client(a.key_file, effort=a.effort, max_usd=a.max_usd).run(js[:a.n] if a.n else js,
                                                                   OUT / a.tag / "answers_gpt.jsonl")
    else:
        score(a.tag)


if __name__ == "__main__":
    main()
