"""SAM2.1 (hiera-large, transformers) box-prompt segmentation for target grounding.

The VLM says WHICH object / part (a box); SAM2 says exactly WHICH PIXELS inside that box belong to it. The mask
replaces the old depth heuristic (above-table points in the box, largest 3D cluster). Weights in
third_party/models/sam2.1-hiera-large (downloaded from facebook/sam2.1-hiera-large, no package installed).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SAM_DIR = ROOT / "third_party" / "models" / "sam2.1-hiera-large"


class Sam2Box:
    def __init__(self, device="cuda", path=SAM_DIR):
        from transformers import Sam2Model, Sam2Processor
        self.proc = Sam2Processor.from_pretrained(path)
        self.model = Sam2Model.from_pretrained(path).to(device).eval()
        self.device = device

    def mask(self, rgb, box_px, points=None, labels=None):
        """rgb (H, W, 3) uint8, box_px [x1, y1, x2, y2] pixels -> (bool mask (H, W), predicted IoU).

        points / labels: optional extra clicks [(x, y), ...] with 1 = on the object, 0 = not the object."""
        from PIL import Image
        kw = dict(input_boxes=[[list(map(int, box_px))]])
        if points:
            kw.update(input_points=[[[[float(x), float(y)] for x, y in points]]], input_labels=[[[int(l) for l in labels]]])
        inp = self.proc(images=Image.fromarray(rgb), return_tensors="pt", **kw).to(self.device)
        with torch.inference_mode():
            o = self.model(**inp, multimask_output=False)
        m = self.proc.post_process_masks(o.pred_masks.cpu(), inp["original_sizes"])[0][0, 0].numpy() > 0
        return m, float(o.iou_scores.flatten()[0])
