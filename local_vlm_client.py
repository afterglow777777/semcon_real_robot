"""Drop-in Local VLM client for Real-Robot SemCon (connects to server Qwen3-VL-30B Brain + Qwen3-VL-8B Inspector).

Works both:
  1. Directly over campus/LAN: base_url="http://143.89.47.122:8788/v1"
  2. Via SSH tunnel:           base_url="http://127.0.0.1:8788/v1"
     (run: ssh -N -L 8788:127.0.0.1:8788 xchenkp@143.89.47.122)

Fully compatible with OpenAI Chat Completions format AND existing SemCon real_worker.py / ER2Client interface!
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

DEFAULT_BASE_URL = os.environ.get("SEMCON_VLM_URL", "http://143.89.47.122:8788/v1")
DEFAULT_TOKEN_FILE = Path(__file__).resolve().parent / ".local_vlm_token"


def encode_image_jpeg(path_or_img: Any, max_w: int = 640, max_h: int = 480, quality: int = 85) -> tuple[str, tuple[int, int] | None]:
    if Image is None:
        raw = Path(path_or_img).read_bytes()
        return base64.b64encode(raw).decode("ascii"), None
    if isinstance(path_or_img, Image.Image):
        im = path_or_img
    else:
        im = Image.open(path_or_img)
    orig_size = im.size  # (W, H)
    rgb = im.convert("RGB")
    if max_w > 0 and max_h > 0 and (rgb.width > max_w or rgb.height > max_h):
        rgb = rgb.resize((max_w, max_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii"), orig_size


class SemConLocalVLMClient:
    """Thread-safe client for the laboratory 72GB-GPU Qwen3-VL-30B (Brain) + Qwen3-VL-8B (Inspector) server."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_token: str | None = None,
        token_file: str | Path = DEFAULT_TOKEN_FILE,
        brain_model: str = "qwen3-vl-30b",
        inspector_model: str = "qwen3-vl-8b",
        img_w: int = 640,
        img_h: int = 480,
        timeout_s: float = 90.0,
    ):
        self.base_url = base_url.rstrip("/")
        if api_token:
            self.token = api_token.strip()
        elif os.environ.get("SEMCON_VLM_TOKEN"):
            self.token = os.environ["SEMCON_VLM_TOKEN"].strip()
        elif Path(token_file).exists():
            self.token = Path(token_file).read_text(encoding="utf-8").strip()
        else:
            self.token = ""
        self.brain_model = brain_model
        self.inspector_model = inspector_model
        self.img_w = img_w
        self.img_h = img_h
        self.timeout_s = timeout_s

    def health(self) -> dict[str, Any]:
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        with urllib.request.urlopen(f"{root}/health", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))

    def ask(
        self,
        kind: str,
        system_prompt: str,
        user_text: str,
        images: list[Any],
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Call Brain ('brain' -> Qwen3-VL-30B) or Inspector ('inspector' -> Qwen3-VL-8B)."""
        model = self.inspector_model if kind == "inspector" else self.brain_model
        if max_tokens is None:
            max_tokens = 320 if kind == "inspector" else 768

        content: list[dict[str, Any]] = []
        orig_wh = None
        for im in images:
            b64, wh = encode_image_jpeg(im, max_w=self.img_w, max_h=self.img_h)
            if orig_wh is None:
                orig_wh = wh
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": user_text})

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        t0 = time.time()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            data = json.loads(r.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        return {
            "text": text,
            "model": data.get("model", model),
            "elapsed_s": data.get("elapsed_s", round(time.time() - t0, 3)),
            "usage": data.get("usage", {}),
            "orig_wh": orig_wh,
        }

    def ask_json(
        self,
        kind: str,
        system_prompt: str,
        user_text: str,
        images: list[Any],
        **kw,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        res = self.ask(kind, system_prompt, user_text, images, **kw)
        m = re.search(r"\{.*\}", res["text"] or "", re.S)
        parsed = json.loads(m.group(0)) if m else {}
        return parsed, res


if __name__ == "__main__":
    c = SemConLocalVLMClient()
    print("Health:", json.dumps(c.health(), indent=2, ensure_ascii=False))
