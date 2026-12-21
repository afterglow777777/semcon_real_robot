"""Which pixels are the thing: SAM 2.1 with its own memory, on a square crop around the thing.

The weights are those of conspace.sim.sam_seg.Sam2Box; here they are run as the streaming video model. The crop is 512 x 512
instead of the whole picture at 1024 x 1024: a quarter of the work, and the thing covers more of the mask's grid."""
from __future__ import annotations

import warnings

import cv2
import numpy as np
import torch

from .. import reuse

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        o = self.model.get_image_features(x, return_dict=True)
        return (*o.fpn_hidden_states, *o.fpn_position_encoding)


class Sam2Weights:
    """Load once per process, share between trackers."""

    def __init__(self, path=reuse.SAM2, device="cuda", size=512):
        from transformers import Sam2VideoConfig, Sam2VideoModel
        c = Sam2VideoConfig.from_pretrained(path)
        c.image_size = c.prompt_encoder_config.image_size = size
        c.vision_config.backbone_config.image_size = [size, size]
        c.vision_config.backbone_feature_sizes = [[size // k] * 2 for k in (4, 8, 16)]
        c.memory_attention_rope_feat_sizes = [size // 16] * 2
        self.size, self.device = size, device
        self.model = Sam2VideoModel.from_pretrained(path, config=c, dtype=torch.bfloat16).to(device).eval()
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        with torch.inference_mode(), warnings.catch_warnings():    # same numbers bit for bit, without the Python between the layers
            warnings.simplefilter("ignore")
            x = torch.zeros(1, 3, size, size, device=device, dtype=torch.bfloat16)
            self.traced = torch.jit.trace(_Encoder(self.model).eval(), x, check_trace=False, strict=False)
            for _ in range(3):
                self.encode(x)

    def encode(self, x):
        with torch.jit.optimized_execution(False):                 # as recorded: no half minute of compiling at the start
            return self.traced(x)


class Sam2Track:
    KEEP = 16                                                # looks the model can attend to (object pointers)

    def __init__(self, weights: Sam2Weights, rgb, mask, *, zoom=3.0):
        from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession
        self.w, self.zoom = weights, zoom
        n, dev = weights.size, weights.device
        self.s = Sam2VideoInferenceSession(None, n, n, dev, dev, dev, torch.bfloat16)
        self.side, self.at, self.k = None, None, 0
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        self.side = int(np.clip(zoom * max(w, h), 224, min(rgb.shape[:2])))
        self._aim((x + w / 2, y + h / 2), rgb.shape)
        i = self.s.obj_id_to_idx(1)
        m = torch.from_numpy(self._cut(mask).astype(np.float32)).to(dev)[None, None]
        self.s.add_mask_inputs(i, 0, (torch.nn.functional.interpolate(m, size=(n, n), mode="area") > 0.5).float())
        self.s.obj_with_new_inputs = [1]
        self(rgb)

    def _aim(self, c, shape):
        s = self.side
        self.at = (int(np.clip(c[0] - s / 2, 0, shape[1] - s)), int(np.clip(c[1] - s / 2, 0, shape[0] - s)))

    def _cut(self, a):
        x, y = self.at
        return a[y:y + self.side, x:x + self.side]

    @torch.inference_mode()
    def __call__(self, rgb):
        """(mask of the crop, (x, y) of the crop, score). score < 0: the model does not see the thing."""
        w, n = self.w, self.w.size
        x = torch.from_numpy(np.ascontiguousarray(self._cut(rgb))).to(w.device).permute(2, 0, 1)[None].float() / 255
        x = torch.nn.functional.interpolate(x, size=(n, n), mode="bilinear", antialias=self.side > n, align_corners=False)
        x = ((x - w.mean) / w.std).to(torch.bfloat16)
        z = w.encode(x)
        self.s.cache.cache_vision_features(self.k, dict(vision_feats=list(z[:3]), vision_pos_embeds=list(z[3:])))
        o = w.model(inference_session=self.s, frame=x, frame_idx=self.k)
        up = torch.nn.functional.interpolate(o.pred_masks.float(), size=(self.side,) * 2, mode="bilinear", align_corners=False)
        m, score, at = (up[0, 0] > 0).cpu().numpy(), float(o.object_score_logits.float().flatten()[0]), self.at
        self.s.processed_frames.pop(self.k, None)
        for d in self.s.output_dict_per_obj.values():
            d["non_cond_frame_outputs"].pop(self.k - self.KEEP, None)
        self.k += 1
        if score > 0 and m.any():
            bx, by, bw, bh = cv2.boundingRect(m.astype(np.uint8))
            c = (bx + bw / 2 - self.side / 2, by + bh / 2 - self.side / 2)
            if max(map(abs, c)) > 0.15 * self.side:            # the thing nears the edge of the crop
                self._aim((at[0] + bx + bw / 2, at[1] + by + bh / 2), rgb.shape)
        return m, at, score
