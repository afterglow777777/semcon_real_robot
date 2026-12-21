"""Unified fast multimodal client for SemCon v3 (Vertex AI Gemini + DeepSeek-V4.1-Flash).

Key features:
  1. Compressed API transmission (default 480x270 JPEG ~12KB) while returning original (W, H)
     image dimensions so 0..1000 normalized coordinates map deterministically to exact 1280x720 pixels.
  2. Supports mixing providers cleanly: e.g. Brain=gemini-3.8-flash (LOW) + Inspector=deepseek-flash (effort=low).
  3. Pure stock BRAIN_SYSTEM & INSPECT_SYSTEM (only 0..1000 coordinate serialization note; zero task hints).
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

DEFAULT_GOOGLE_KEY_FILE = "/home/xchenkp/semcon_api_annot/.google_api_key"
DEFAULT_DEEPSEEK_KEY_FILE = "/home/xchenkp/semcon_er2_v3/.deepseek_api_key"
DEFAULT_OPENAI_KEY_FILE = "/home/xchenkp/semcon_er2_v3/.openai_api_key"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_DASHSCOPE_KEY_FILE = "/home/xchenkp/semcon_er2_v3/.dashscope_api_key"
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_REMOTE_VLM_URL = "http://143.89.47.122:8788"
DEFAULT_REMOTE_VLM_TOKEN_FILE = "/home/xchenkp/semcon_local_vlm/.api_token"
DEFAULT_PROJECT = "first-hearth-442707-f0"
DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_INSPECTOR_MODEL = "deepseek-flash"


def _normalize_qwen_brain_json(raw_text: str, user_text: str) -> str:
    """Guard 1-beat to_point deliveries against non-thinking VLM schema slips (enter=[0,0,0] or trailing hand='hold')."""
    m = re.search(r"\{.*\}", raw_text or "", re.S)
    if not m:
        return raw_text
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return raw_text
    beats = obj.get("beats")
    if not isinstance(beats, list) or not beats:
        return raw_text
    for b in beats:
        if not isinstance(b, dict):
            continue
        tr = b.get("trajectory")
        if isinstance(tr, dict) and tr.get("kind") == "to_point":
            ent = tr.get("enter")
            if isinstance(ent, list) and len(ent) == 3 and all(float(x) == 0.0 for x in ent if isinstance(x, (int, float))):
                tr["enter"] = [0, 0, -1]
    if len(beats) == 1 and isinstance(beats[0], dict):
        b0 = beats[0]
        q0 = b0.get("query") or {}
        tr0 = b0.get("trajectory") or {}
        fin0 = b0.get("finish")
        task_line = (user_text or "").splitlines()[0]
        wants_hold = bool(re.search(r"\b(hold|keep|carry|lift only|just pick|just lift)\b", task_line, re.I))
        if q0.get("contact") == "two_finger" and tr0.get("kind") == "to_point" and isinstance(fin0, dict) and not wants_hold:
            fin0["hand"] = "open"
    return json.dumps(obj, ensure_ascii=False)


def _is_dashscope_model(model: str) -> bool:
    m = (model or "").lower().strip()
    return (
        m.startswith("dashscope:")
        or m.startswith(("qwen4", "qwen3-vl-plus", "qwen3.8", "qwen3.5-omni", "glm-", "zhipu/", "kimi", "vanchin/"))
    )


def _is_openai_model(model: str) -> bool:
    m = (model or "").lower().strip()
    return m.startswith(("openai:", "gpt-", "chatgpt-", "o1", "o3", "o4"))


def _is_qwen_model(model: str) -> bool:
    m = (model or "").lower().strip()
    if _is_dashscope_model(m):
        return False
    return m.startswith("qwen") or m in ("local-brain", "local-inspector")


def _canon_qwen_model(model: str, kind: str) -> str:
    m = (model or "").lower().strip()
    if "8b" in m or m == "local-inspector":
        return "qwen3-vl-8b"
    if "30b" in m or m == "local-brain":
        return "qwen3-vl-30b"
    return "qwen3-vl-8b" if kind == "inspector" else "qwen3-vl-30b"

COORD_ADAPTER_NOTE = (
    "\n\nCOORDINATE FORMAT (IMPORTANT): Output ALL positions [x, y] and boxes [x1, y1, x2, y2] "
    "in normalized 0..1000 integers where x=0 is left edge, x=1000 is right edge, y=0 is top edge, "
    "y=1000 is bottom edge. Always use [x, y] (horizontal first, vertical second)."
)

QWEN_BRAIN_FORMAT_NOTE = (
    "\n\nEXECUTOR API SEMANTICS (CRITICAL):\n"
    "1. In a 'two_finger' beat, the executor AUTOMATICALLY approaches `query.object`, grasps it, and lifts it FIRST. "
    "NEVER set `trajectory.point` to `query.object`'s own current position.\n"
    "2. `trajectory` specifies ONLY where to carry `query.object` AFTER it has already been grasped and lifted:\n"
    "   - In `to_point`, `point: [x, y]` (in 0..1000) MUST be the center of the TARGET DESTINATION container/surface where "
    "`query.object` should be placed (for example, the center of the target box/area, NOT the object being picked up!), "
    "and `enter` MUST be a non-zero direction vector (e.g. `[0, 0, -1]` to lower from above, NEVER `[0, 0, 0]`).\n"
    "   - At the end of `to_point`, `finish` MUST be `{\"hand\": \"open\"}` whenever the object is meant to be placed/left at "
    "that destination (do NOT use `\"hold\"` for pick-and-place; use `\"hold\"` ONLY when a subsequent `line` or `turn` beat "
    "must keep holding the same object).\n"
    "3. Therefore, picking up an object and putting it into/onto a target is ONE SINGLE COMPLETE BEAT with `contact: \"two_finger\"`, "
    "`trajectory.point` = target destination `[x, y]`, `enter: [0, 0, -1]`, and `finish: {\"hand\": \"open\"}`. "
    "If `In the hand` is already holding an object, set `query.contact` to `'keep'`. "
    "Keep `seen`, `why`, and `expect` to 1 short sentence each."
)


def _encode_jpeg_and_orig_size(
    path: str | Path, *, max_w: int = 480, max_h: int = 270, quality: int = 75
) -> tuple[str, tuple[int, int]]:
    p = Path(path)
    with Image.open(p) as im:
        orig_size = im.size  # (W, H)
        rgb = im.convert("RGB")
        if max_w > 0 and max_h > 0 and (rgb.width > max_w or rgb.height > max_h):
            rgb = rgb.resize((max_w, max_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=False)
        return base64.b64encode(buf.getvalue()).decode("ascii"), orig_size


def _is_step0(text: str) -> bool:
    return "History: nothing done yet." in (text or "")


def _is_replan(text: str) -> bool:
    if not text:
        return False
    if "Your last answer could not be carried out:" in text:
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    hist = [ln for ln in lines if ln and ln[0].isdigit() and ". " in ln[:4]]
    if not hist:
        return False
    last = hist[-1]
    return ("NOT carried out" in last) or ("NOT reached" in last) or ("Problem:" in last) or ("ANOMALY" in last)


def _scale_pt(pt: Any, W: int, H: int) -> Any:
    if isinstance(pt, (list, tuple)) and len(pt) == 2 and all(isinstance(v, (int, float)) for v in pt):
        x, y = float(pt[0]), float(pt[1])
        return [
            int(round(min(1000.0, max(0.0, x)) * W / 1000.0)),
            int(round(min(1000.0, max(0.0, y)) * H / 1000.0)),
        ]
    return pt


def _scale_box(box: Any, W: int, H: int) -> Any:
    if isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
        x1, y1, x2, y2 = (float(v) for v in box)
        return [
            int(round(min(1000.0, max(0.0, min(x1, x2))) * W / 1000.0)),
            int(round(min(1000.0, max(0.0, min(y1, y2))) * H / 1000.0)),
            int(round(min(1000.0, max(0.0, max(x1, x2))) * W / 1000.0)),
            int(round(min(1000.0, max(0.0, max(y1, y2))) * H / 1000.0)),
        ]
    return box


def _convert_brain_coords_0_1000_to_px(raw_text: str, W: int, H: int) -> str:
    m = re.search(r"\{.*\}", raw_text or "", re.S)
    if not m:
        return raw_text
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return raw_text
    beats = obj.get("beats")
    if not isinstance(beats, list):
        return raw_text
    for b in beats:
        if not isinstance(b, dict):
            continue
        q = b.get("query")
        if isinstance(q, dict):
            if isinstance(q.get("object"), dict) and q["object"].get("box") is not None:
                q["object"]["box"] = _scale_box(q["object"]["box"], W, H)
            if isinstance(q.get("region"), dict) and q["region"].get("box") is not None:
                q["region"]["box"] = _scale_box(q["region"]["box"], W, H)
            for k in ("stay_off", "leave_behind"):
                if isinstance(q.get(k), list):
                    for item in q[k]:
                        if isinstance(item, dict) and item.get("box") is not None:
                            item["box"] = _scale_box(item["box"], W, H)
        tr = b.get("trajectory")
        if isinstance(tr, dict):
            if tr.get("point") is not None:
                tr["point"] = _scale_pt(tr["point"], W, H)
            if isinstance(tr.get("orient"), dict) and tr["orient"].get("end") is not None:
                tr["orient"]["end"] = _scale_pt(tr["orient"]["end"], W, H)
            if isinstance(tr.get("axis"), dict) and tr["axis"].get("through") is not None:
                tr["axis"]["through"] = _scale_pt(tr["axis"]["through"], W, H)
    return json.dumps(obj, ensure_ascii=False)


class ER2Client:
    """Thread-safe pooled HTTPS client supporting both Vertex AI Gemini & DeepSeek APIs."""

    def __init__(
        self,
        *,
        google_key_file: str = DEFAULT_GOOGLE_KEY_FILE,
        deepseek_key_file: str = DEFAULT_DEEPSEEK_KEY_FILE,
        openai_key_file: str = DEFAULT_OPENAI_KEY_FILE,
        openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
        dashscope_key_file: str = DEFAULT_DASHSCOPE_KEY_FILE,
        dashscope_base_url: str = DEFAULT_DASHSCOPE_BASE_URL,
        remote_vlm_url: str = DEFAULT_REMOTE_VLM_URL,
        remote_vlm_token_file: str = DEFAULT_REMOTE_VLM_TOKEN_FILE,
        project: str = DEFAULT_PROJECT,
        brain_model: str = DEFAULT_MODEL,
        inspector_model: str = DEFAULT_INSPECTOR_MODEL,
        brain_thinking: str = "LOW",
        inspector_effort: str = "low",
        img_w: int = 480,
        img_h: int = 270,
        qwen_img_w: int = 960,
        qwen_img_h: int = 540,
        timeout_s: float = 120.0,
    ):
        self.google_key = Path(google_key_file).read_text().strip() if Path(google_key_file).exists() else ""
        self.deepseek_key = Path(deepseek_key_file).read_text().strip() if Path(deepseek_key_file).exists() else ""
        self.openai_key = Path(openai_key_file).read_text().strip() if Path(openai_key_file).exists() else ""
        self.openai_base_url = (openai_base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self.dashscope_key = Path(dashscope_key_file).read_text().strip() if Path(dashscope_key_file).exists() else ""
        self.dashscope_base_url = (dashscope_base_url or DEFAULT_DASHSCOPE_BASE_URL).rstrip("/")
        self.remote_vlm_url = (remote_vlm_url or DEFAULT_REMOTE_VLM_URL).rstrip("/")
        self.remote_vlm_token = (
            Path(remote_vlm_token_file).read_text().strip() if Path(remote_vlm_token_file).exists() else ""
        )
        self.project = project
        self.brain_model = brain_model
        self.inspector_model = inspector_model
        self.brain_thinking = brain_thinking
        self.inspector_effort = inspector_effort
        self.img_w = img_w
        self.img_h = img_h
        self.qwen_img_w = qwen_img_w
        self.qwen_img_h = qwen_img_h
        self.timeout_s = timeout_s
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        s = getattr(self._tls, "session", None)
        if s is None:
            s = requests.Session()
            self._tls.session = s
        return s

    def _ask_deepseek(
        self, kind: str, model: str, sys_prompt: str, user_text: str, encoded_imgs: list[str], orig_wh: tuple[int, int] | None, replan: bool
    ) -> dict[str, Any]:
        t0 = time.time()
        effort = self.inspector_effort if kind == "inspector" else "low"
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for b64 in encoded_imgs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": 2048 if kind == "inspector" else 8192,
        }
        if effort == "disabled":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["reasoning_effort"] = effort
        headers = {"Authorization": f"Bearer {self.deepseek_key}", "Content-Type": "application/json"}
        last_err = None
        for attempt in range(3):
            try:
                resp = self._session().post(
                    "https://api.deepseek.com/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    out_text = msg.get("content") or ""
                    if kind == "brain" and out_text and orig_wh is not None:
                        out_text = _convert_brain_coords_0_1000_to_px(out_text, orig_wh[0], orig_wh[1])
                    u = data.get("usage") or {}
                    rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                    return {
                        "text": out_text,
                        "model": model,
                        "thinking_level": effort,
                        "replan": replan,
                        "elapsed_s": round(time.time() - t0, 2),
                        "usage": {
                            "in": int(u.get("prompt_tokens", 0)),
                            "out": int(u.get("completion_tokens", 0)),
                            "thoughts": int(rtok),
                            "cache_hit": int(u.get("prompt_cache_hit_tokens", 0)),
                        },
                        "usd": 0.0,
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))
        return {"text": "", "error": last_err, "model": model, "thinking_level": effort, "replan": replan, "elapsed_s": round(time.time() - t0, 2), "usd": 0.0}

    def _ask_gemini(
        self, kind: str, model: str, sys_prompt: str, user_text: str, encoded_imgs: list[str], orig_wh: tuple[int, int] | None, replan: bool
    ) -> dict[str, Any]:
        t0 = time.time()
        tlevel = self.brain_thinking if kind == "brain" else "LOW"
        parts: list[dict[str, Any]] = [{"text": user_text}]
        for b64 in encoded_imgs:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": b64}})
        url = (
            f"https://aiplatform.googleapis.com/v1beta1/projects/{self.project}"
            f"/locations/global/publishers/google/models/{model}:generateContent?key={self.google_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": sys_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096 if kind == "brain" else 2048,
                "thinkingConfig": {"thinkingLevel": tlevel},
            },
        }
        last_err = None
        for attempt in range(3):
            try:
                resp = self._session().post(url, json=payload, timeout=self.timeout_s)
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    out_text = ""
                    if cands:
                        cparts = (cands[0].get("content") or {}).get("parts") or []
                        for p in reversed(cparts):
                            if "text" in p and not p.get("thought"):
                                out_text = p["text"]
                                break
                    if kind == "brain" and out_text and orig_wh is not None:
                        out_text = _convert_brain_coords_0_1000_to_px(out_text, orig_wh[0], orig_wh[1])
                    u = data.get("usageMetadata") or {}
                    return {
                        "text": out_text,
                        "model": model,
                        "thinking_level": tlevel,
                        "replan": replan,
                        "elapsed_s": round(time.time() - t0, 2),
                        "usage": {
                            "in": int(u.get("promptTokenCount", 0)),
                            "out": int(u.get("candidatesTokenCount", 0)),
                            "thoughts": int(u.get("thoughtsTokenCount", 0)),
                            "cache_hit": int(u.get("cachedContentTokenCount", 0)),
                        },
                        "usd": 0.0,
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))
        return {"text": "", "error": last_err, "model": model, "thinking_level": tlevel, "replan": replan, "elapsed_s": round(time.time() - t0, 2), "usd": 0.0}

    def _ask_qwen_remote(
        self, kind: str, model: str, sys_prompt: str, user_text: str, encoded_imgs: list[str], orig_wh: tuple[int, int] | None, replan: bool
    ) -> dict[str, Any]:
        t0 = time.time()
        canon = _canon_qwen_model(model, kind)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.remote_vlm_token:
            headers["Authorization"] = f"Bearer {self.remote_vlm_token}"
        qwen_sys = sys_prompt + (QWEN_BRAIN_FORMAT_NOTE if kind == "brain" else "")
        payload = {
            "role": canon,
            "sys_prompt": qwen_sys,
            "user_text": user_text,
            "images": encoded_imgs,
            "max_new_tokens": 320 if kind == "inspector" else 1536,
            "temperature": 0.0,
        }
        url = f"{self.remote_vlm_url}/semcon/ask"
        last_err = None
        for attempt in range(3):
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=self.timeout_s)
                if resp.status_code == 200:
                    data = resp.json()
                    out_text = data.get("text") or ""
                    if kind == "brain" and out_text and orig_wh is not None:
                        out_text = _convert_brain_coords_0_1000_to_px(out_text, orig_wh[0], orig_wh[1])
                    u = data.get("usage") or {}
                    return {
                        "text": out_text,
                        "model": data.get("model", canon),
                        "thinking_level": "remote_blackwell",
                        "replan": replan,
                        "elapsed_s": round(time.time() - t0, 2),
                        "server_elapsed_s": data.get("elapsed_s"),
                        "usage": {
                            "in": int(u.get("prompt_tokens", u.get("in", 0))),
                            "out": int(u.get("completion_tokens", u.get("out", 0))),
                            "thoughts": 0,
                            "cache_hit": 0,
                        },
                        "usd": 0.0,
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.0 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.0 * (attempt + 1))
        return {"text": "", "error": last_err, "model": canon, "thinking_level": "remote_blackwell", "replan": replan, "elapsed_s": round(time.time() - t0, 2), "usd": 0.0}

    def ask(self, kind: str, system: str, text: str, images: list[str | Path]) -> dict[str, Any]:
        replan = (kind == "brain") and _is_replan(text)
        model = self.inspector_model if kind == "inspector" else self.brain_model
        use_qwen = _is_qwen_model(model)
        use_openai = _is_openai_model(model)
        sys_prompt = system + (COORD_ADAPTER_NOTE if kind == "brain" else "")
        user_text = text
        if kind == "brain":
            user_text = re.sub(
                r"Picture size:\s*\d+\s*x\s*\d+\s*pixels",
                "Coordinates: normalized 0..1000 [x, y] (x=left..right, y=top..bottom)",
                user_text,
            )
        if use_qwen:
            mw, mh, q_jpeg = self.qwen_img_w, self.qwen_img_h, 85
        elif use_openai and kind == "brain":
            mw, mh, q_jpeg = max(self.img_w, 640), max(self.img_h, 360), 82
        else:
            mw, mh, q_jpeg = self.img_w, self.img_h, 75
        encoded_imgs: list[str] = []
        orig_wh: tuple[int, int] | None = None
        for im_p in images or []:
            b64, wh = _encode_jpeg_and_orig_size(im_p, max_w=mw, max_h=mh, quality=q_jpeg)
            if orig_wh is None:
                orig_wh = wh
            encoded_imgs.append(b64)

        if use_qwen:
            return self._ask_qwen_remote(kind, model, sys_prompt, user_text, encoded_imgs, orig_wh, replan)
        if _is_openai_model(model):
            raw_m = model.split(":", 1)[1] if model.lower().startswith("openai:") else model
            return self._ask_openai_compat(
                kind, raw_m, sys_prompt, user_text, encoded_imgs, orig_wh, replan,
                base_url=self.openai_base_url, api_key=self.openai_key, use_max_completion=True,
            )
        if _is_dashscope_model(model):
            raw_m = model.split(":", 1)[1] if model.lower().startswith("dashscope:") else model
            return self._ask_openai_compat(
                kind, raw_m, sys_prompt, user_text, encoded_imgs, orig_wh, replan,
                base_url=self.dashscope_base_url, api_key=self.dashscope_key, use_max_completion=False,
            )
        if model.startswith("deepseek"):
            return self._ask_deepseek(kind, model, sys_prompt, user_text, encoded_imgs, orig_wh, replan)
        return self._ask_gemini(kind, model, sys_prompt, user_text, encoded_imgs, orig_wh, replan)

    def _ask_openai_compat(
        self,
        kind: str,
        model: str,
        sys_prompt: str,
        user_text: str,
        encoded_imgs: list[str],
        orig_wh: tuple[int, int] | None,
        replan: bool,
        *,
        base_url: str,
        api_key: str,
        use_max_completion: bool = True,
    ) -> dict[str, Any]:
        t0 = time.time()
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for b64 in encoded_imgs:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": 0.0,
        }
        tok_cap = 2048 if kind == "inspector" else 4096
        if use_max_completion:
            payload["max_completion_tokens"] = tok_cap
            if model.lower().startswith(("gpt-5", "o1", "o3", "o4")):
                payload.pop("temperature", None)
                payload["reasoning_effort"] = "low"
        else:
            payload["max_tokens"] = tok_cap
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        url = f"{base_url.rstrip('/')}/chat/completions"
        last_err = None
        for attempt in range(3):
            try:
                resp = self._session().post(url, headers=headers, json=payload, timeout=self.timeout_s)
                if resp.status_code == 200:
                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    out_text = msg.get("content") or ""
                    if isinstance(out_text, list):
                        out_text = "".join(p.get("text", "") for p in out_text if isinstance(p, dict))
                    if kind == "brain" and out_text and orig_wh is not None:
                        out_text = _convert_brain_coords_0_1000_to_px(out_text, orig_wh[0], orig_wh[1])
                    u = data.get("usage") or {}
                    rtok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
                    return {
                        "text": out_text,
                        "model": model,
                        "thinking_level": payload.get("reasoning_effort", "none"),
                        "replan": replan,
                        "elapsed_s": round(time.time() - t0, 2),
                        "usage": {
                            "in": int(u.get("prompt_tokens", 0)),
                            "out": int(u.get("completion_tokens", 0)),
                            "thoughts": int(rtok),
                            "cache_hit": int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
                        },
                        "usd": 0.0,
                    }
                last_err = f"HTTP {resp.status_code}: {resp.text[:240]}"
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(1.5 * (attempt + 1))
        return {"text": "", "error": last_err, "model": model, "thinking_level": "none", "replan": replan, "elapsed_s": round(time.time() - t0, 2), "usd": 0.0}
