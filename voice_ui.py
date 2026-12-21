#!/usr/bin/env python3
"""Visual Camera, Bilingual Voice Input (ZH/EN), and Live Task Progress Console for SemCon Real Robot.

Architecture:
- --dual_live enables the explicit two-stage connection and per-phase confirmation flow.
- --dual_preview opens only the D435i and an offline kinematic pair. No motor, wrist or CAN worker.
- Persistent resident backend: loads SAM 2.1 + TaskGeo + UfcaIKC + 500 Hz B601-RS worker once at startup.
- Dedicated non-blocking dual-camera MJPEG + telemetry server inside real_worker (`127.0.0.1:8766`), so live 15 FPS
  D435i (front) & D405 (wrist) video streams stay smooth even while the arm is moving.
- Multimodal Voice & Text Grounding (`gemini-3.8-flash`): accepts spoken Chinese, English, or mixed ZH/EN audio (16 kHz WAV)
  together with the current live D435i snapshot, returning both the exact speech transcript and a scene-grounded English
  manipulation instruction aligned with the actual objects on the table.
- Real-time 6-stage task progress pipeline, beat-by-beat plan & Inspector cards, SAM/preview image gallery, and smooth stop.
"""
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

STREAM_PORT = int(os.environ.get("SEMCON_STREAM_PORT", "8766"))
os.environ["SEMCON_STREAM_PORT"] = str(STREAM_PORT)

import run_real as RR  # noqa: E402

C = RR.C  # Use the same cell configuration and model defaults as the command-line runner.


def _has_chinese(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _extract_json_obj(raw: str) -> dict | None:
    if not raw:
        return None
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:  # noqa: BLE001
            pass
    return None


class _ConsoleBase:
    """Thread-safe orchestrator managing resident GPU models, robot worker, voice grounding, and live task state."""

    dual_preview = False
    dual_live = False
    dual_sync = False

    def __init__(self, *, tag: str = "ui_run", ui_port: int = 8765, stream_port: int = 8766,
                 right_stream_port: int = 0, dry_boot: bool = False, brain_model: str = C.BRAIN_MODEL,
                 inspector_model: str | None = None):
        self.tag = tag
        self.ui_port = int(ui_port)
        self.stream_port = int(stream_port)
        self.right_stream_port = int(right_stream_port or (self.stream_port + 1))
        self.dry_boot = bool(dry_boot)
        self.root_out = Path(C.OUT_ROOT) / self.tag
        self.root_out.mkdir(parents=True, exist_ok=True)

        self.brain_model = brain_model
        self.inspector_model = inspector_model or C.INSPECTOR_MODEL
        g_path = Path(C.GOOGLE_KEY_FILE)
        self.google_key = g_path.read_text(encoding="utf-8").strip() if g_path.exists() else ""
        self.google_project = C.GOOGLE_PROJECT
        o_path = Path(getattr(C, "OPENAI_KEY_FILE", str(HERE / ".keys" / ".openai_api_key")))
        self.openai_key = o_path.read_text(encoding="utf-8").strip() if o_path.exists() else (os.environ.get("OPENAI_API_KEY") or "").strip()
        self.openai_base_url = getattr(C, "OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.voice_transcribe_model = getattr(C, "VOICE_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
        self.voice_ground_model = getattr(C, "VOICE_GROUND_MODEL", "gpt-5.4-mini")

        self.lock = threading.Lock()
        self.models: dict | None = None
        self.everything = None
        self.sim = None
        self.client = None
        self.booting = True
        self.boot_error: str | None = None
        self.shutting_down = False
        self.task_thread = None
        self._live_log_path: Path | None = None

        # Live task progress state polled by the web UI
        self.state: dict[str, Any] = dict(
            status="booting",          # booting | idle | running | stopping | stopped | review | error | shutdown
            stage_idx=0,               # 0=待命, 1=拍照分割, 2=Brain规划, 3=抓取/缓存与逆解, 4=机械臂执行&动态追踪, 5=Inspector核验, 6=完成
            stage_label="正在初始化 SAM 2.1 + TaskGeo + 双相机与机械臂...",
            dry_run=False,
            run_id="",
            user_input="",
            english_task="",
            zh_summary="",
            task_started_at=0.0,
            beat_idx=0,
            max_beats=8,
            brain_calls=0,
            current_beat=None,         # {why, object, expect, seen, tactile_mode, cache_hit, cache_ms}
            last_verdict=None,         # {reached, task_done, seen}
            last_outcome=None,         # {ok, stop_reason, total_s}
            images=dict(seg="", preview="", zoom="", hand=""),
            logs=[],
        )

    def _append_live_event(self, record: dict) -> None:
        lp = self._live_log_path
        if lp is None:
            return
        try:
            with open(lp, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
        except OSError:
            pass

    def add_log(self, msg: str, level: str = "info") -> None:
        ts = time.strftime("%H:%M:%S")
        entry = dict(ts=ts, msg=str(msg), level=level)
        with self.lock:
            self.state["logs"].append(entry)
            if len(self.state["logs"]) > 160:
                self.state["logs"] = self.state["logs"][-160:]
        self._append_live_event(dict(t=round(time.time(), 3), ts=ts, kind="log", level=level, msg=str(msg)))
        print(f"[{ts}] {msg}", flush=True)

    def set_stage(self, idx: int, label: str, **updates) -> None:
        with self.lock:
            if self.state["status"] == "stopping" and updates.get("status") not in ("stopped", "review"):
                raise KeyboardInterrupt("task stopped")
            self.state["stage_idx"] = int(idx)
            self.state["stage_label"] = str(label)
            for k, v in updates.items():
                self.state[k] = v

    def _close_client(self) -> None:
        with self.lock:
            client, self.client = self.client, None
        RR.close_client(client)

    def fetch_front_snapshot_small(self) -> bytes | None:
        """Grab current live D435i frame from worker stream server and resize to 480x270 JPEG (~12 KB) for fast VLM grounding."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.stream_port}/snap/front.jpg", timeout=1.5) as resp:
                raw = resp.read()
            arr = np.frombuffer(raw, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                return raw
            small = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            return enc.tobytes() if ok else raw
        except Exception:  # noqa: BLE001
            return None

    def _use_openai_voice(self) -> bool:
        m = (self.voice_ground_model or "").lower().strip()
        return bool(self.openai_key) and m.startswith(("openai:", "gpt-", "chatgpt-", "o1", "o3", "o4"))

    def _call_openai_transcribe(self, wav_bytes: bytes) -> str:
        import requests
        model = self.voice_transcribe_model or "gpt-4o-mini-transcribe"
        url = f"{self.openai_base_url}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.openai_key}"}
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    data={"model": model},
                    files={"file": ("voice.wav", wav_bytes, "audio/wav")},
                    timeout=35,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    return str(data.get("text") or "").strip()
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < 2:
                    self.add_log(f"⚠️ OpenAI 语音识别抖动 ({type(e).__name__})，正在自动第 {attempt + 2}/3 次重试...", "warn")
                    time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"OpenAI 语音识别失败 ({last_err})") from None

    def _call_openai_grounding(self, prompt_text: str, snap_jpeg: bytes | None) -> dict:
        import requests
        raw_m = self.voice_ground_model.split(":", 1)[1] if self.voice_ground_model.lower().startswith("openai:") else self.voice_ground_model
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        if snap_jpeg:
            b64 = base64.b64encode(snap_jpeg).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        payload: dict[str, Any] = {
            "model": raw_m,
            "messages": [{"role": "user", "content": content}],
            "max_completion_tokens": 512,
        }
        if raw_m.lower().startswith(("gpt-5", "o1", "o3", "o4")):
            payload["reasoning_effort"] = "low"
        else:
            payload["temperature"] = 0.0
        headers = {"Authorization": f"Bearer {self.openai_key}", "Content-Type": "application/json"}
        url = f"{self.openai_base_url}/chat/completions"
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=35)
                if resp.status_code == 200:
                    data = resp.json()
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    txt = msg.get("content") or ""
                    if isinstance(txt, list):
                        txt = "".join(p.get("text", "") for p in txt if isinstance(p, dict))
                    parsed = _extract_json_obj(txt)
                    if not parsed:
                        raise RuntimeError(f"Could not parse OpenAI JSON: {txt[:200]}")
                    return parsed
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    self.add_log(f"⚠️ OpenAI 云端网络抖动 (HTTP {resp.status_code})，正在自动第 {attempt + 2}/3 次重试...", "warn")
                    time.sleep(0.8 * (attempt + 1))
                    continue
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < 2:
                    self.add_log(f"⚠️ OpenAI 云端网络抖动 ({type(e).__name__})，正在自动第 {attempt + 2}/3 次重试...", "warn")
                    time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"OpenAI 云端请求超时或中断 ({last_err})") from None

    def _call_gemini_grounding(self, parts: list[dict]) -> dict:
        url = (
            f"https://aiplatform.googleapis.com/v1beta1/projects/{self.google_project}"
            f"/locations/global/publishers/google/models/gemini-3.8-flash:generateContent?key={self.google_key}"
        )
        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 512,
                "thinkingConfig": {"thinkingLevel": "LOW"},
            },
        }
        payload = json.dumps(body).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    url,
                    data=payload,
                    headers={"Content-Type": "application/json", "Connection": "close"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=35) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                cands = data.get("candidates") or []
                if not cands:
                    raise RuntimeError("Gemini returned empty candidates")
                txt = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
                parsed = _extract_json_obj(txt)
                if not parsed:
                    raise RuntimeError(f"Could not parse Gemini JSON: {txt[:200]}")
                return parsed
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < 2:
                    self.add_log(f"⚠️ Gemini 云端网络抖动 ({type(e).__name__})，正在自动第 {attempt + 2}/3 次重试...", "warn")
                    time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Gemini 云端请求超时或中断 ({type(last_err).__name__})") from None

    def transcribe_and_ground_voice(self, wav_bytes: bytes) -> dict:
        """Transcribe spoken Chinese/English/mixed audio and ground it to the live D435i tabletop scene."""
        t0 = time.time()
        snap = self.fetch_front_snapshot_small()
        if self._use_openai_voice():
            transcript = self._call_openai_transcribe(wav_bytes)
            if not transcript:
                return dict(transcript="", lang="zh", zh_summary="", english_task="", elapsed_s=round(time.time() - t0, 2))
            prompt = (
                f"You are the voice interface for a tabletop robot manipulation system.\n"
                f"Spoken user transcript: {transcript}\n"
                "1. Look at the current tabletop camera image (from left to right, note the exact colors, types, and positions of objects, "
                "e.g. 'open cardboard box on the left', 'green mint tin in the middle', etc.).\n"
                "2. Convert the spoken command into a clear, unambiguous English robot manipulation instruction (`english_task`) that "
                "precisely names the objects and relative positions visible in the image.\n"
                "   - Preserve explicitly requested arms, simultaneous or sequential actions, holds and constraints. "
                "Do not invent an arm assignment or an action order. Leave planning to the planner.\n"
                "Reply ONLY with a valid JSON object (no markdown fences):\n"
                "{\"transcript\": \"exact spoken transcript\", "
                "\"lang\": \"zh\" or \"en\" or \"mixed\", "
                "\"zh_summary\": \"一句话中文确认将要执行的动作\", "
                "\"english_task\": \"precise English task instruction grounded to the visible objects\"}"
            )
            res = self._call_openai_grounding(prompt, snap)
            res.setdefault("transcript", transcript)
            res.setdefault("lang", "zh" if _has_chinese(transcript) else "en")
            res["elapsed_s"] = round(time.time() - t0, 2)
            return res
        parts: list[dict] = []
        if snap:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(snap).decode("ascii")}})
        parts.append({"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav_bytes).decode("ascii")}})
        parts.append(
            {
                "text": (
                    "You are the voice interface for a tabletop robot manipulation system.\n"
                    "1. Listen to the user's audio command (which may be in Chinese, English, or mixed Chinese-English).\n"
                    "2. Look at the current tabletop camera image (from left to right, note the exact colors, types, and positions of objects, "
                    "e.g. 'open white box on the left', 'dark teal mints tin in the middle', 'light green mints tin on the right', etc.).\n"
                    "3. Convert the spoken command into a clear, unambiguous English robot manipulation instruction (`english_task`) that "
                    "precisely names the objects and relative positions visible in the image.\n"
                    "   - Preserve explicitly requested arms, simultaneous or sequential actions, holds and constraints. "
                    "Do not invent an arm assignment or an action order. Leave planning to the planner.\n"
                    "   - If the audio is completely silent or unintelligible noise, set `transcript` to \"\" and `english_task` to \"\".\n"
                    "Reply ONLY with a valid JSON object (no markdown fences):\n"
                    "{\"transcript\": \"exact words spoken in original language\", "
                    "\"lang\": \"zh\" or \"en\" or \"mixed\", "
                    "\"zh_summary\": \"一句话中文确认将要执行的动作\", "
                    "\"english_task\": \"precise English task instruction grounded to the visible objects\"}"
                )
            }
        )
        res = self._call_gemini_grounding(parts)
        res["elapsed_s"] = round(time.time() - t0, 2)
        return res

    def ground_text_instruction(self, raw_text: str) -> dict:
        """If user typed Chinese (or mixed ZH/EN), ground & translate to precise English against live D435i snapshot."""
        txt = (raw_text or "").strip()
        if not txt:
            return dict(transcript="", lang="en", zh_summary="", english_task="")
        if not _has_chinese(txt):
            return dict(transcript=txt, lang="en", zh_summary=txt, english_task=txt, elapsed_s=0.0)
        t0 = time.time()
        snap = self.fetch_front_snapshot_small()
        prompt = (
            f"User's robot task instruction: {txt}\n"
            "Look at the current tabletop camera image and translate the user's Chinese instruction into a clear, "
            "unambiguous English robot task instruction (`english_task`) naming the exact colors, object types, and "
            "left/middle/right positions visible on the table.\n"
            "Preserve all explicit arm assignments, action timing, holds and constraints. Do not add steps.\n"
            "Reply ONLY with valid JSON (no markdown):\n"
            "{\"zh_summary\": \"一句话中文动作确认\", \"english_task\": \"...\"}"
        )
        if self._use_openai_voice():
            res = self._call_openai_grounding(prompt, snap)
        else:
            parts: list[dict] = []
            if snap:
                parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(snap).decode("ascii")}})
            parts.append({"text": prompt})
            res = self._call_gemini_grounding(parts)
        return dict(
            transcript=txt,
            lang="zh",
            zh_summary=res.get("zh_summary") or txt,
            english_task=res.get("english_task") or txt,
            elapsed_s=round(time.time() - t0, 2),
        )

    def _refresh_run_images(self, out_dir: Path, run_id: str) -> None:
        imgs = dict(seg="", preview="", zoom="", hand="")
        segs = sorted(out_dir.glob("s*_seg.jpg"))
        hands = sorted(out_dir.glob("s*_hand.jpg"))
        ts = int(time.time() * 1000)
        if segs:
            imgs["seg"] = f"/api/run_image/{run_id}/{segs[-1].name}?t={ts}"
            frame = segs[-1].stem.removeprefix("s").removesuffix("_seg")
            gallery = out_dir / f"candidates_{frame}.jpg"
            if gallery.exists():
                imgs["candidates"] = f"/api/run_image/{run_id}/{gallery.name}?t={ts}"
        if (out_dir / "plan_preview.jpg").exists():
            imgs["preview"] = f"/api/run_image/{run_id}/plan_preview.jpg?t={ts}"
        if (out_dir / "grasp_zoom.jpg").exists():
            imgs["zoom"] = f"/api/run_image/{run_id}/grasp_zoom.jpg?t={ts}"
        if hands:
            imgs["hand"] = f"/api/run_image/{run_id}/{hands[-1].name}?t={ts}"
        with self.lock:
            self.state["images"] = imgs


class RobotConsoleEngine(_ConsoleBase):
    """Existing single-arm live and shadow modes."""

    def boot(self) -> None:
        t0 = time.time()
        self.add_log(f"正在并行加载 GPU 模型 (SAM 2.1 + TaskGeo) 与机械臂硬件 (Brain={self.brain_model})...")
        try:
            self.client = RR.make_client(self.brain_model, self.inspector_model)
            self.models, self.everything, self.sim = RR.boot_resident(boot_dry_run=self.dry_boot)
            dt = time.time() - t0
            self.booting = False
            follow_tag = " + SAM2 6-DOF 实时跟抓" if getattr(self.sim, "online_follow_ready", False) else ""
            self.set_stage(0, "常驻就绪 — 请点击麦克风语音输入或输入中/英文任务指令", status="idle")
            self.add_log(f"常驻系统启动完成（耗时 {dt:.1f}s），双相机实时画面、500 Hz 控制环{follow_tag}已就绪！", "success")
        except (Exception, SystemExit) as e:
            self._close_client()
            self.booting = False
            self.boot_error = f"{type(e).__name__}: {e}"
            self.set_stage(0, f"启动失败: {self.boot_error}", status="error")
            self.add_log(f"启动失败: {self.boot_error}\n{traceback.format_exc()}", "error")

    def start_task(self, user_input: str, english_task: str = "", zh_summary: str = "", *, dry_run: bool = False) -> tuple[bool, str]:
        with self.lock:
            if self.dry_boot and not dry_run:
                return False, "当前控制台仅供预演，未启动实机执行。"
            if self.shutting_down:
                return False, "控制台正在退出"
            if self.booting or self.sim is None or self.models is None:
                return False, "系统仍在启动初始化中，请稍候几秒"
            if self.state["status"] == "review":
                return False, "实机状态待检查。请确认夹爪为空后再启动任务。"
            if self.state["status"] not in ("idle", "stopped"):
                return False, "当前已有任务正在执行中，请先等待完成或点击「紧急刹停」"
            self.sim.prepare_task()
            self.state["status"] = "running"
            self.state["dry_run"] = bool(dry_run)
            self.state["user_input"] = user_input.strip()
            self.state["english_task"] = english_task.strip()
            self.state["zh_summary"] = zh_summary.strip()
            self.state["task_started_at"] = time.time()
            self.state["beat_idx"] = 0
            self.state["brain_calls"] = 0
            self.state["current_beat"] = None
            self.state["last_verdict"] = None
            self.state["last_outcome"] = None
            self.state["images"] = dict(seg="", preview="", zoom="", hand="")
            self.state["stage_idx"] = 1
            self.state["stage_label"] = "准备任务环境..."

            self.task_thread = threading.Thread(
                target=self._execute_task_worker,
                args=(user_input.strip(), english_task.strip(), zh_summary.strip(), bool(dry_run)),
                name="task_runner", daemon=True,
            )
            self.task_thread.start()
        return True, "started"

    def _execute_task_worker(self, user_input: str, english_task: str, zh_summary: str, dry_run: bool) -> None:
        t_ep0 = time.time()
        try:
            if not english_task or (_has_chinese(english_task) and not _has_chinese(user_input)):
                english_task = user_input
            if _has_chinese(english_task):
                self.set_stage(1, "正在结合当前相机画面将中文指令转换为精确英文任务...")
                self.add_log(f"🗣️ 收到中文指令：「{english_task}」，正在对齐当前视觉场景...")
                g = self.ground_text_instruction(english_task)
                english_task = g["english_task"]
                zh_summary = g.get("zh_summary") or zh_summary or user_input
                self.set_stage(1, "指令视觉对齐完成，开始拍照分割...", english_task=english_task, zh_summary=zh_summary)
                self.add_log(f"🎯 视觉对齐英文指令: \"{english_task}\" ({g.get('elapsed_s', 0)}s)")

            out_dir = RR._alloc_run_dir(self.root_out)
            run_id = out_dir.name
            self._live_log_path = out_dir / "live_events.jsonl"
            mode_str = "🧪 零动作预演 (DRY-RUN)" if dry_run else "▶️ 实机闭环执行"
            self.set_stage(1, f"{mode_str}: 正在拍摄 D435i RGB-D 画面...", run_id=run_id)
            self.add_log(f"🚀 开始任务 [{run_id}] ({mode_str}): \"{english_task}\"")

            info = self.sim.begin_episode(english_task, out_dir, dry_run=dry_run, record_video=not dry_run)
            api_calls: list[dict] = []
            engine = self

            class _SimProxy:
                def __init__(self, inner):
                    self._inner = inner

                def __getattr__(self, name):
                    return getattr(self._inner, name)

                def call(self, req: dict, **kw):
                    cmd = req.get("cmd", "")
                    if cmd == "capture":
                        engine.set_stage(1, f"正在拍摄桌面 RGB-D 画面 ({req.get('tag', '')})...")
                    elif cmd == "reach":
                        engine.set_stage(3, f"UfcaIKC 解析逆解与碰撞筛选 ({len(req.get('cands_T', []))} 个候选)...")
                    elif cmd == "follow_begin":
                        engine.set_stage(3, "启动 SAM 2.1 视频记忆 + 6-DOF 实时目标锁定...")
                    elif cmd == "follow_grasp":
                        engine.set_stage(4, "SAM 2.1 + 6-DOF 实时闭环跟抓中（物体移动自动跟随，稳定后闭爪）...")
                    elif cmd in ("dynamic_grasp_approach", "exec_path"):
                        engine.set_stage(4, "机械臂正在接近目标并检查跟踪反馈..." if cmd == "dynamic_grasp_approach" else "机械臂正在沿官方 MIN_JERK 轨迹运动...")
                    elif cmd == "squeeze":
                        engine.set_stage(4, "夹爪力矩斜坡闭合夹持中...")
                    elif cmd == "lift_off":
                        engine.set_stage(4, "正在垂直平稳抬起目标物体...")
                    elif cmd == "set_down":
                        engine.set_stage(4, "正在搬运至目标位并柔顺下降放置...")
                    elif cmd in ("retract_photo", "leave", "clear_view"):
                        engine.set_stage(4, "检查桌面视野净空并衔接下一拍..." if cmd == "clear_view" else "松开夹爪并平稳退回拍照零位...")

                    resp = self._inner.call(req, **kw)
                    if cmd not in ("state_public", "set_caption", "set_grasp_overlay"):
                        engine._append_live_event(dict(
                            t=round(time.time(), 3),
                            ts=time.strftime("%H:%M:%S"),
                            kind="rpc",
                            cmd=cmd,
                            ok=resp.get("ok"),
                            event=resp.get("event"),
                            detail=str(resp.get("detail") or resp.get("why") or resp.get("error") or "")[:200],
                            track_updates=resp.get("track_updates") if "track_updates" in resp else resp.get("updates"),
                            shift_mm=resp.get("shift_mm"),
                            frames=resp.get("frames"),
                            err_rad=resp.get("err_rad"),
                            pos_err_mm=resp.get("pos_err_mm"),
                            width_mm=resp.get("width_mm"),
                        ))
                    if cmd == "reach":
                        n_sel = len(resp.get("selected") or [])
                        engine.add_log(f"📐 逆解与碰撞校验完成：筛出 {n_sel} 组无碰撞可行轨迹")
                        engine._refresh_run_images(out_dir, run_id)
                    elif cmd == "follow_begin":
                        if resp.get("ok"):
                            engine.add_log("🎯 SAM 2.1 + 6-DOF 实时目标追踪已锁定（后台持续跟帧中）")
                    elif cmd == "follow_grasp":
                        if resp.get("ok"):
                            sq = resp.get("squeeze") or {}
                            engine.add_log(
                                f"🎯 SAM 2.1 跟抓完成：跟踪 {resp.get('frames', 0)} 帧，实时修正 {resp.get('updates', 0)} 次，"
                                f"累计跟随 {resp.get('shift_mm', 0)} mm，闭爪开口 {sq.get('width_mm', '--')} mm",
                                "success",
                            )
                        else:
                            engine.add_log(f"⚠️ SAM 2.1 实时跟抓已安全中止：{resp.get('error', '')}", "warn")
                    elif cmd == "dynamic_grasp_approach":
                        n_upd = int(resp.get("track_updates") or 0)
                        if n_upd > 0:
                            engine.add_log(f"🎯 途中实时视觉追踪自动平滑修正轨迹 {n_upd} 次！", "success")
                    elif cmd == "squeeze" and resp.get("ok"):
                        engine.add_log(f"🤏 夹爪已稳固夹持：开口 {resp.get('width_mm')} mm，双指力 {resp.get('pads_n')} N")
                    elif cmd == "set_down":
                        if resp.get("ok"):
                            engine.add_log(f"📦 放置落座成功（偏差 {resp.get('off_mm', 0)} mm）", "success")
                        else:
                            engine.add_log(f"⚠️ 放置未到位：{resp.get('why', '')}", "warn")
                        engine._refresh_run_images(out_dir, run_id)
                    elif cmd == "clear_view":
                        occ_pct = round(100.0 * float(resp.get("occlusion", 0.0)), 1)
                        if resp.get("skipped_retract"):
                            engine.add_log(
                                f"🚀 全局相机视野净空（遮挡 {occ_pct}%，mode={resp.get('mode')}），免回拍照零位直接衔接下一拍！",
                                "success",
                            )
                        else:
                            engine.add_log(f"🔄 机械臂遮挡视野（{occ_pct}%），已平稳退回拍照零位")
                        engine._refresh_run_images(out_dir, run_id)
                    elif cmd in ("wrist_here", "retract_photo"):
                        engine._refresh_run_images(out_dir, run_id)
                    return resp

            def _tracked_everything(*args, **kwargs):
                t_s = time.time()
                # Semantic planning may already be running in parallel with SAM.
                with engine.lock:
                    if engine.state["stage_idx"] == 1 and engine.state["status"] == "running":
                        engine.state["stage_label"] = "SAM 2.1 正在分割桌面目标区域..."
                segs = engine.everything(*args, **kwargs)
                dt_s = time.time() - t_s
                engine.add_log(f"🧩 SAM 2.1 分割完成：提取 {len(segs)} 个前景目标（耗时 {dt_s:.2f}s）")
                return segs

            _tracked_everything.accepts_obs = getattr(engine.everything, "accepts_obs", False)

            def _tracked_ask(kind: str, system: str, text: str, images: list, **kwargs):
                engine._refresh_run_images(out_dir, run_id)
                if dry_run and kind == "inspector":
                    v_dry = dict(
                        seen="零动作预演完成（物理机械臂保持静止，3D 抓取框与轨迹已生成）",
                        reached=True,
                        task_done=True,
                        problem="",
                        moved_by_mistake=[],
                        open_findings=[],
                    )
                    engine.set_stage(5, "预演核验完成", last_verdict=v_dry)
                    return dict(text=json.dumps(v_dry, ensure_ascii=False))

                if kind == "brain":
                    with engine.lock:
                        engine.state["brain_calls"] += 1
                        b_num = engine.state["brain_calls"]
                    phase = "动作意图与目标定位" if engine.brain_model in RR.SPLIT_MODELS else "视觉规划"
                    engine.set_stage(2, f"Brain ({engine.brain_model}) 第 {b_num} 次{phase}中...")
                    engine.add_log(f"🧠 Brain ({engine.brain_model}) 正在规划下一步动作...")
                else:
                    engine.set_stage(5, f"Inspector ({engine.inspector_model}) 正在对比前后图像核验本步结果...")
                    engine.add_log(f"🔍 Inspector 正在闭环核验执行结果...")

                t_a = time.time()
                r = engine.client.ask(kind, system, text, images, **kwargs)
                dt_a = time.time() - t_a
                api_calls.append(RR.api_call_record(kind, r))

                parsed = _extract_json_obj(r.get("text", "")) or {}
                if kind == "brain":
                    beats = parsed.get("beats") or []
                    b0 = beats[0] if isinstance(beats, list) and beats and isinstance(beats[0], dict) else {}
                    query = b0.get("query")
                    seen = parsed.get("seen", "")
                    t_stat = parsed.get("task_status", "")
                    split = r.get("split")
                    if isinstance(split, dict):
                        engine._refresh_run_images(out_dir, run_id)
                        summary = RR.split_summary(split)
                        if summary:
                            engine.add_log(f"{engine.brain_model} {summary}")
                    if r.get("error"):
                        engine.add_log(f"⚠️ Brain 规划失败 ({dt_a:.1f}s) — {r['error']}", "warn")
                    elif t_stat == "done":
                        engine.add_log(f"Brain 请求核验任务完成情况 ({dt_a:.1f}s) {seen}")
                    elif not isinstance(query, dict) or not query or not isinstance(b0.get("trajectory"), dict):
                        engine.add_log(f"⚠️ Brain 未返回有效动作 ({dt_a:.1f}s)", "warn")
                    else:
                        obj_info = query["object"] if isinstance(query.get("object"), dict) else {}
                        obj_label = str(obj_info.get("name") or "?")
                        if isinstance(split, dict):
                            items = (split.get("ground") or {}).get("items") or []
                            source = items[0].get("source") if items else None
                            if isinstance(source, int):
                                obj_label += f" · 图册 ID {source}"
                        if obj_info.get("numbers"):
                            obj_label += f" · SAM {obj_info['numbers']}"
                        with engine.lock:
                            engine.state["beat_idx"] += 1
                            b_idx = engine.state["beat_idx"]
                        beat_card = dict(
                            beat_num=b_idx,
                            seen=seen,
                            object=obj_label,
                            why=b0.get("why", ""),
                            expect=b0.get("expect", ""),
                        )
                        engine.set_stage(3, f"第 {b_idx} 步：正在为「{obj_label}」生成抓取与轨迹...", current_beat=beat_card)
                        engine.add_log(f"📋 第 {b_idx} 步规划 ({dt_a:.1f}s) -> 目标: {obj_label} | {b0.get('why', '')}")
                else:
                    verdict_card = dict(
                        reached=bool(parsed.get("reached")),
                        task_done=bool(parsed.get("task_done")),
                        seen=parsed.get("seen", ""),
                    )
                    with engine.lock:
                        engine.state["last_verdict"] = verdict_card
                    tag_v = "✅ 本步到位" if verdict_card["reached"] else "🔄 本步未到位，准备自动重规划"
                    engine.add_log(f"🔍 Inspector 结论 ({dt_a:.1f}s): {tag_v} | {verdict_card['seen']}", "success" if verdict_card["reached"] else "warn")
                return r

            def _on_precomp(st: dict):
                engine.add_log(
                    f"⚡ 后台已预建全桌面 {st.get('n_computed', 0)}/{st.get('n_candidates', 0)} 个物体局部抓姿库"
                    f"（耗时 {st.get('elapsed_s', 0)}s，跨步自动复用到新位姿！）",
                    "success",
                )

            res = RR.run_episode(
                _SimProxy(self.sim),
                info,
                self.models,
                _tracked_ask,
                out_dir,
                max_beats=1 if dry_run else 8,
                adaptive_wrist=not dry_run,
                everything=_tracked_everything,
                split_brain=self.brain_model in RR.SPLIT_MODELS,
                on_scene_precompute=_on_precomp,
            )
            if dry_run:
                self.sim.finish_episode(accepted=False)
            self._refresh_run_images(out_dir, run_id)
            if not dry_run:
                self.sim.call(dict(cmd="save_video"))
            total_s = round(time.time() - t_ep0, 1)

            rec = dict(
                task=english_task,
                run=run_id,
                dry_run=dry_run,
                brain=self.brain_model,
                inspector=self.inspector_model,
                stop=res.stop_reason,
                done=res.declared_done,
                beats=res.n_beats,
                calls=res.n_brain_calls,
                total_s=total_s,
            )
            ep_dict = res.to_dict() | dict(
                task=english_task,
                run=run_id,
                dry_run=dry_run,
                brain=self.brain_model,
                inspector=self.inspector_model,
                api_calls=api_calls,
                total_s=total_s,
            )
            (out_dir / "episode.json").write_text(json.dumps(ep_dict, indent=1, ensure_ascii=False), encoding="utf-8")
            with open(self.root_out / "episodes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ok_done = res.declared_done is True
            if not dry_run:
                self.sim.finish_episode(accepted=ok_done)
            auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
            review = not dry_run and bool(self.sim.review_required)
            done_msg = (
                f"预演完成（共 {total_s}s）— 请查看左下方 3D 抓取框与规划轨迹图"
                if dry_run and ok_done and res.n_beats
                else (f"任务执行完成！（共 {res.n_beats} 步，耗时 {total_s}s）" if ok_done else f"任务结束：{res.stop_reason}（耗时 {total_s}s）")
            )
            suffix = (
                "。未自动张爪或回零，请检查实机并确认空爪。"
                if review
                else ("，已自动先回零位。" if (not dry_run and not ok_done and auto_zero) else "")
            )
            self.set_stage(
                6 if ok_done else 0,
                done_msg + suffix,
                status="review" if review else "idle",
                last_outcome=dict(ok=ok_done, stop_reason=res.stop_reason, total_s=total_s, dry_run=dry_run),
            )
            self.add_log(f"🏁 {done_msg}{suffix}", "success" if ok_done else "warn")

        except (KeyboardInterrupt, Exception) as exc:
            auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
            if not dry_run and auto_zero:
                self.add_log("↩️ 检测到异常/中断，正在自动先回零位...", "warn")
            self.sim.abort_episode()
            review = self.sim.review_required is True
            stopped = isinstance(exc, KeyboardInterrupt)
            reason = "手动停止" if stopped else f"执行出错 {type(exc).__name__} {exc}"
            if review:
                label = reason + "。未自动张爪或回零，请检查实机并确认空爪。"
                end_status = "review"
            elif not dry_run and auto_zero:
                label = reason + "。已自动先回零位。"
                end_status = "idle"
            else:
                label = reason + "。任务已中止。"
                end_status = "stopped"
            self.add_log(label if stopped else label + "\n" + traceback.format_exc(), "warn" if stopped else "error")
            self.set_stage(0, label, status=end_status,
                           last_outcome=dict(ok=False, stop_reason=reason,
                                             total_s=round(time.time() - t_ep0, 1), dry_run=dry_run))

    def emergency_stop(self) -> tuple[bool, str]:
        if self.sim is None:
            return False, "尚未就绪"
        with self.lock:
            if self.state["status"] != "running":
                return False, "当前没有正在运行的任务"
            self.state["status"] = "stopping"
            auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
            self.state["stage_label"] = (
                "已请求停止，中断当前动作后将自动先回零位..."
                if auto_zero
                else "已请求停止，不自动张爪或回零。请检查实机状态。"
            )
            self.sim.trigger_interrupt()
        self.add_log("🛑 触发平滑刹停 (不失能)，正在中断当前轨迹...", "warn")
        return True, "stopping"

    def quick_action(self, act: str) -> tuple[bool, str]:
        if self.sim is None or self.booting:
            return False, "系统尚未初始化完成"
        with self.lock:
            status = self.state["status"]
            if self.shutting_down or status not in ("idle", "review", "stopped"):
                return False, "任务运行中无法执行此快捷操作，请先刹停或等待任务完成"
            if act == "confirm_empty":
                if status != "review":
                    return False, "当前没有待确认的任务。"
                self.sim.confirm_empty()
                self.state.update(status="idle", stage_label="已记录人工确认空爪，未发送运动指令。")
                return True, "已确认空爪"
            if act == "shutdown":
                self.shutting_down = True
            elif act in ("open", "zero"):
                auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
                if self.sim.preview_mode or (act == "zero" and status != "idle" and not auto_zero):
                    return False, "当前处于预演或待检查状态，未执行操作。"
                if act == "open":
                    self.sim.prepare_manual_open()
                self.state.update(status="running", stage_label="正在执行手动操作", task_started_at=time.time())
                self.task_thread = threading.current_thread()
        if act in ("open", "zero"):
            try:
                if act == "open":
                    self.sim.manual_open(0.081)
                    msg = "已执行手动张爪。"
                    next_status = status
                else:
                    if hasattr(self.sim, "recover_to_zero") and bool(getattr(C, "AUTO_ZERO_ON_ERROR", True)):
                        ret = self.sim.recover_to_zero()
                        if not ret.get("ok"):
                            raise RuntimeError(ret.get("error") or "未能回到零位")
                        next_status = "idle"
                    else:
                        self.sim.retract_ready(open_hand=False)
                        next_status = status
                    msg = "已回拍照零位。"
                if next_status == "stopped":
                    self.sim.trigger_interrupt()
                self.set_stage(0, msg + ("请确认空爪。" if next_status == "review" else ""), status=next_status)
                return True, msg
            except (Exception, KeyboardInterrupt) as exc:
                self.sim.abort_episode()
                self.set_stage(0, f"手动操作中止 {exc}", status="review" if status == "review" else "stopped")
                return False, "手动操作中止，请检查实机。"
        if act == "shutdown":
            self.set_stage(0, "正在关闭连接，中断或待检查时不自动回原位。", status="shutdown")

            def _do_quit():
                try:
                    self.sim.return_origin_and_close()
                finally:
                    try:
                        self._close_client()
                    finally:
                        os._exit(0)

            threading.Thread(target=_do_quit, daemon=True).start()
            return True, "正在退出"
        return False, f"未知动作: {act}"


class DualRobotConsoleEngine(RobotConsoleEngine):
    """Autonomous closed-loop synchronous dual-arm engine built directly on paired resident `real_worker.py` processes."""

    dual_sync = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.brain_model not in RR.SPLIT_MODELS:
            self.brain_model = "gemini-v22g"
        self.state["max_beats"] = 10
        self.state["stage_label"] = "正在并行初始化 SAM 2.1 + TaskGeo + 三路相机与左右双臂 500 Hz 控制环..."

    def boot(self) -> None:
        import dual_real as DR

        t0 = time.time()
        self.add_log(
            f"正在并行加载 GPU 模型 (SAM 2.1 + TaskGeo) 与左右双臂常驻硬件 "
            f"(左臂 {C._CELL_PROFILES['left']['can_channel']} + 右臂 {C._CELL_PROFILES['right']['can_channel']}, Brain={self.brain_model})..."
        )
        try:
            self.client = RR.make_client(self.brain_model, self.inspector_model)
            self.models, self.everything, self.sim = DR.boot_dual_resident(
                boot_dry_run=self.dry_boot,
                left_stream_port=self.stream_port,
                right_stream_port=self.right_stream_port,
            )
            dt = time.time() - t0
            self.booting = False
            self.set_stage(0, "双臂分时交替常驻就绪（每次仅单臂运动，空闲臂停靠防碰）— 请语音或输入任务指令", status="idle")
            self.add_log(
                f"双臂常驻系统启动完成（耗时 {dt:.1f}s），前置 D435i + 左右双腕 D405 实时流与双臂 500 Hz 控制环已就绪！",
                "success",
            )
        except (Exception, SystemExit) as e:
            self._close_client()
            self.booting = False
            self.boot_error = f"{type(e).__name__}: {e}"
            self.set_stage(0, f"双臂启动失败: {self.boot_error}", status="error")
            self.add_log(f"双臂启动失败: {self.boot_error}\n{traceback.format_exc()}", "error")

    def _execute_task_worker(self, user_input: str, english_task: str, zh_summary: str, dry_run: bool) -> None:
        import dual_real as DR

        t_ep0 = time.time()
        try:
            if not english_task or (_has_chinese(english_task) and not _has_chinese(user_input)):
                english_task = user_input
            if _has_chinese(english_task):
                self.set_stage(1, "正在结合当前前置相机画面将中文指令对齐为双臂协同任务...")
                self.add_log(f"🗣️ 收到中文指令：「{english_task}」，正在对齐当前视觉场景...")
                g = self.ground_text_instruction(english_task)
                english_task = g["english_task"]
                zh_summary = g.get("zh_summary") or zh_summary or user_input
                self.set_stage(1, "指令视觉对齐完成，开始双臂掩膜与拍照分割...", english_task=english_task, zh_summary=zh_summary)
                self.add_log(f"🎯 视觉对齐双臂指令: \"{english_task}\" ({g.get('elapsed_s', 0)}s)")

            out_dir = RR._alloc_run_dir(self.root_out)
            run_id = out_dir.name
            self._live_log_path = out_dir / "live_events.jsonl"
            mode_str = "🧪 双臂零动作预演 (DRY-RUN)" if dry_run else "▶️ 双臂分时交替闭环执行（单拍单臂）"
            self.set_stage(1, f"{mode_str}: 正在拍摄 D435i RGB-D 并掩膜左右双臂...", run_id=run_id)
            self.add_log(f"🚀 开始双臂任务 [{run_id}] ({mode_str}): \"{english_task}\"")

            info = self.sim.begin_episode(english_task, out_dir, dry_run=dry_run, record_video=not dry_run)
            api_calls: list[dict] = []
            engine = self
            arm_zh = {"left": "左臂", "right": "右臂"}

            def _on_rpc(side: str, phase_ev: str, cmd: str, payload: dict):
                tag_arm = f"[{arm_zh.get(side, side)}]"
                if phase_ev in ("pipelined_wait", "collision_blocked"):
                    lvl = "info" if phase_ev == "pipelined_wait" else "warn"
                    engine.add_log(f"🛡️ {payload.get('detail', '')}", lvl)
                    return
                if phase_ev == "before":
                    if cmd == "reach":
                        engine.set_stage(3, f"{tag_arm} UfcaIKC 解析逆解与双臂防碰筛选 ({len(payload.get('cands_T', []))} 个候选)...")
                    elif cmd in ("dynamic_grasp_approach", "exec_path"):
                        engine.set_stage(4, f"{tag_arm} 正在沿官方 Pinocchio MIN_JERK 轨迹同步运动...")
                    elif cmd == "squeeze":
                        engine.set_stage(4, f"{tag_arm} 夹爪力矩斜坡闭合夹持中...")
                    elif cmd == "lift_off":
                        engine.set_stage(4, f"{tag_arm} 正在平稳抬起目标物体...")
                    elif cmd == "set_down":
                        engine.set_stage(4, f"{tag_arm} 正在搬运至目标槽位并柔顺放置...")
                    elif cmd == "follow":
                        engine.set_stage(4, f"{tag_arm} 正在执行接触推进/关抽屉轨迹...")
                    elif cmd in ("retract_photo", "leave", "carry_photo"):
                        engine.set_stage(4, f"{tag_arm} 动作完成，平稳退回拍照等待位...")
                elif phase_ev == "after":
                    if cmd == "reach":
                        n_sel = len(payload.get("selected") or [])
                        engine.add_log(f"{tag_arm} 📐 逆解与碰撞校验完成：筛出 {n_sel} 组可行轨迹")
                        engine._refresh_run_images(out_dir, run_id)
                    elif cmd == "dynamic_grasp_approach":
                        n_upd = int(payload.get("track_updates") or 0)
                        if n_upd > 0:
                            engine.add_log(f"{tag_arm} 🎯 途中实时视觉追踪平滑修正轨迹 {n_upd} 次！", "success")
                    elif cmd == "squeeze" and payload.get("ok"):
                        engine.add_log(f"{tag_arm} 🤏 已稳固夹持：开口 {payload.get('width_mm')} mm，双指力 {payload.get('pads_n')} N")
                    elif cmd == "set_down":
                        if payload.get("ok"):
                            engine.add_log(f"{tag_arm} 📦 放置落座成功（偏差 {payload.get('off_mm', 0)} mm）", "success")
                        else:
                            engine.add_log(f"{tag_arm} ⚠️ 放置未到位：{payload.get('why', '')}", "warn")
                        engine._refresh_run_images(out_dir, run_id)
                    elif cmd == "clear_view":
                        occ_pct = round(100.0 * float(resp.get("occlusion", 0.0)), 1)
                        if resp.get("skipped_retract"):
                            engine.add_log(
                                f"🚀 全局相机视野净空（遮挡 {occ_pct}%，mode={resp.get('mode')}），免回拍照零位直接衔接下一拍！",
                                "success",
                            )
                        else:
                            engine.add_log(f"🔄 机械臂遮挡视野（{occ_pct}%），已平稳退回拍照零位")
                        engine._refresh_run_images(out_dir, run_id)
                    elif cmd in ("wrist_here", "retract_photo"):
                        engine._refresh_run_images(out_dir, run_id)

            def _tracked_everything(*args, **kwargs):
                t_s = time.time()
                with engine.lock:
                    if engine.state["stage_idx"] == 1 and engine.state["status"] == "running":
                        engine.state["stage_label"] = "SAM 2.1 正在分割桌面目标区域..."
                segs = engine.everything(*args, **kwargs)
                dt_s = time.time() - t_s
                engine.add_log(f"🧩 SAM 2.1 分割完成：提取 {len(segs)} 个前景目标（耗时 {dt_s:.2f}s）")
                return segs

            _tracked_everything.accepts_obs = getattr(engine.everything, "accepts_obs", False)

            def _tracked_ask(kind: str, system: str, text: str, images: list, **kwargs):
                engine._refresh_run_images(out_dir, run_id)
                if dry_run and kind == "inspector":
                    v_dry = dict(
                        seen="双臂零动作预演完成（物理双臂保持静止，双臂 3D 抓取框与轨迹已生成）",
                        reached=True,
                        task_done=True,
                        problem="",
                        moved_by_mistake=[],
                        open_findings=[],
                    )
                    engine.set_stage(5, "双臂预演核验完成", last_verdict=v_dry)
                    return dict(text=json.dumps(v_dry, ensure_ascii=False))

                if kind == "brain":
                    from upper.semcon_v22g.planner import detect_single_arm_directive
                    single_dir = detect_single_arm_directive(english_task) or detect_single_arm_directive(user_input)
                    plan_scope = (
                        "左臂单臂" if single_dir == "left"
                        else ("右臂单臂" if single_dir == "right" else "双臂并行")
                    )
                    with engine.lock:
                        engine.state["brain_calls"] += 1
                        b_num = engine.state["brain_calls"]
                    engine.set_stage(2, f"Brain ({engine.brain_model}) 第 {b_num} 次{plan_scope}节拍编排与目标定位中...")
                    engine.add_log(f"🧠 Brain ({engine.brain_model}) 正在规划{plan_scope}动作节拍...")
                else:
                    engine.set_stage(5, f"Inspector ({engine.inspector_model}) 正在结合前后画面与双臂物理反馈闭环核验...")
                    engine.add_log("🔍 Inspector 正在闭环核验双臂执行结果...")

                t_a = time.time()
                r = engine.client.ask(kind, system, text, images, **kwargs)
                dt_a = time.time() - t_a
                api_calls.append(RR.api_call_record(kind, r))

                parsed = _extract_json_obj(r.get("text", "")) or {}
                if kind == "brain":
                    beats = [b for b in (parsed.get("beats") or []) if isinstance(b, dict)]
                    t_stat = parsed.get("task_status", "")
                    split = r.get("split")
                    if isinstance(split, dict):
                        engine._refresh_run_images(out_dir, run_id)
                        summary = RR.split_summary(split)
                        if summary:
                            engine.add_log(f"{engine.brain_model} {summary}")
                    if r.get("error"):
                        engine.add_log(f"⚠️ Brain 双臂规划重试 ({dt_a:.1f}s) — {r['error']}", "warn")
                    elif t_stat == "done":
                        engine.add_log(f"Brain 请求最终核验全部任务目标完成 ({dt_a:.1f}s)")
                    elif not beats:
                        engine.add_log(f"⚠️ Brain 未返回有效双臂动作 ({dt_a:.1f}s)", "warn")
                    else:
                        obj_parts = []
                        why_parts = []
                        for b_item in beats:
                            side = b_item.get("arm", "left")
                            s_lbl = arm_zh.get(side, side)
                            q_item = b_item.get("query") or {}
                            o_info = q_item.get("object") if isinstance(q_item.get("object"), dict) else {}
                            o_name = str(o_info.get("name") or "?")
                            if o_info.get("numbers"):
                                o_name += f" {o_info['numbers']}"
                            obj_parts.append(f"[{s_lbl}] {o_name}")
                            why_parts.append(f"[{s_lbl}] {b_item.get('why', '')}")
                        obj_str = " ＋ ".join(obj_parts)
                        why_str = " ｜ ".join(why_parts)
                        with engine.lock:
                            engine.state["beat_idx"] += 1
                            b_idx = engine.state["beat_idx"]
                        beat_card = dict(
                            beat_num=b_idx,
                            seen=f"{'双臂并行同步' if len(beats) == 2 else '双臂分时·单臂精确执行'}（本拍仅 {len(beats)} 条臂运动，对侧臂停靠安全位）",
                            object=obj_str,
                            why=why_str,
                            expect=" ; ".join(str(b_item.get("expect") or "") for b_item in beats),
                        )
                        engine.set_stage(3, f"第 {b_idx} 拍：{obj_str} 抓取与轨迹求解中（对侧臂停靠）...", current_beat=beat_card)
                        engine.add_log(f"📋 第 {b_idx} 拍规划 ({dt_a:.1f}s) -> {obj_str} | {why_str}", "success" if len(beats) == 2 else "info")
                else:
                    verdict_card = dict(
                        reached=bool(parsed.get("reached")),
                        task_done=bool(parsed.get("task_done")),
                        seen=parsed.get("seen", ""),
                    )
                    with engine.lock:
                        engine.state["last_verdict"] = verdict_card
                    tag_v = "✅ 本拍到位" if verdict_card["reached"] else "🔄 本拍未完全到位，自动重规划补抓"
                    engine.add_log(f"🔍 Inspector 结论 ({dt_a:.1f}s): {tag_v} | {verdict_card['seen']}", "success" if verdict_card["reached"] else "warn")
                return r

            res = DR.run_dual_episode(
                self.sim,
                info,
                self.models,
                _tracked_ask,
                out_dir,
                max_beats=1 if dry_run else 10,
                adaptive_wrist=not dry_run,
                everything=_tracked_everything,
                on_rpc=_on_rpc,
            )
            if dry_run:
                self.sim.finish_episode(accepted=False)
            self._refresh_run_images(out_dir, run_id)
            if not dry_run:
                self.sim.save_video(out_dir)
            total_s = round(time.time() - t_ep0, 1)

            rec = dict(
                task=english_task,
                run=run_id,
                dual=True,
                dry_run=dry_run,
                brain=self.brain_model,
                inspector=self.inspector_model,
                stop=res.stop_reason,
                done=res.declared_done,
                beats=res.n_beats,
                calls=res.n_brain_calls,
                simultaneous_segments=self.sim.coord.simultaneous_count,
                pipelined_waits=self.sim.coord.pipelined_waits,
                total_s=total_s,
            )
            ep_dict = res.to_dict() | rec | dict(api_calls=api_calls)
            (out_dir / "episode.json").write_text(json.dumps(ep_dict, indent=1, ensure_ascii=False), encoding="utf-8")
            with open(self.root_out / "episodes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            ok_done = res.declared_done is True
            held_final = getattr(res, "held_final", None)
            if not dry_run:
                self.sim.finish_episode(accepted=ok_done, held_map=held_final)
            auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
            review = not dry_run and bool(self.sim.review_required)
            done_msg = (
                f"双臂预演完成（共 {total_s}s）— 请查看左下方双臂 3D 抓取框与规划轨迹图"
                if dry_run and ok_done
                else (
                    f"双臂任务执行完成！（共 {res.n_beats} 拍，耗时 {total_s}s）"
                    if ok_done
                    else f"双臂任务结束：{res.stop_reason}（耗时 {total_s}s）"
                )
            )
            suffix = (
                "。未自动张爪或回零，请检查现场并确认双臂空爪。"
                if review
                else ("，已自动先回零位。" if (not dry_run and not ok_done and auto_zero) else "")
            )
            self.set_stage(
                6 if ok_done else 0,
                done_msg + suffix,
                status="review" if review else "idle",
                last_outcome=dict(ok=ok_done, stop_reason=res.stop_reason, total_s=total_s, dry_run=dry_run),
            )
            self.add_log(f"🏁 {done_msg}{suffix}", "success" if ok_done else "warn")

        except (KeyboardInterrupt, Exception) as exc:
            auto_zero = bool(getattr(C, "AUTO_ZERO_ON_ERROR", True))
            if not dry_run and auto_zero:
                self.add_log("↩️ 检测到双臂异常/中断，正在依次自动先回零位...", "warn")
            self.sim.abort_episode()
            review = self.sim.review_required is True
            stopped = isinstance(exc, KeyboardInterrupt)
            reason = "手动停止" if stopped else f"双臂执行出错 {type(exc).__name__} {exc}"
            if review:
                label = reason + "。未自动张爪或回零，请检查实机并确认空爪。"
                end_status = "review"
            elif not dry_run and auto_zero:
                label = reason + "。双臂已自动先回零位。"
                end_status = "idle"
            else:
                label = reason + "。任务已中止。"
                end_status = "stopped"
            self.add_log(label if stopped else label + "\n" + traceback.format_exc(), "warn" if stopped else "error")
            self.set_stage(
                0,
                label,
                status=end_status,
                last_outcome=dict(ok=False, stop_reason=reason, total_s=round(time.time() - t_ep0, 1), dry_run=dry_run),
            )


class DualPreviewEngine(_ConsoleBase):
    """Two-arm planning server, camera-only unless the operator explicitly opts into live hardware."""
    dual_preview = True

    def __init__(self, *, replans=1, dual_live=False, **kwargs):
        super().__init__(dry_boot=not dual_live, **kwargs)
        self.dual_live = dual_live
        self.live = None
        if dual_live:
            from dual_live import LiveSession
            self.live = LiveSession(self)
        if self.brain_model != "gemini-v22g":
            raise ValueError("双臂预演需要 gemini-v22g")
        self.replans = replans
        self.camera = self.pair = None
        self.stop_server = None
        self.state.update(dry_run=True, dual=None, stage_label="正在启动前置相机与双臂预演模型…")

    def boot(self):
        from contextlib import ExitStack
        from concurrent.futures import ThreadPoolExecutor
        started = time.monotonic()
        self.resources = ExitStack()
        self.add_log("双臂实机模式启动中。现场确认接通前不会使能电机。" if self.dual_live else
                     "双臂预演仅连接前置相机，不读取电机状态，不启动机械臂。")
        try:
            from preview_camera import PreviewCamera
            from dual_shadow import OfflinePair

            self.client = RR.make_client(self.brain_model, self.inspector_model)
            self.resources.callback(self._close_client)
            self.camera = PreviewCamera(C)
            self.resources.callback(self.camera.close)
            self.set_stage(0, "前置相机已连接，正在加载 SAM、TaskGeo 和双臂运动学模型…")
            with ThreadPoolExecutor(max_workers=1) as pool:
                models = pool.submit(RR.load_models_and_warmup)
                self.pair = self.resources.enter_context(OfflinePair(None, self.root_out, C.ARM_SIDE))
                self.models, self.everything = models.result()
                self.pair.models = self.models
            if not self.camera.healthy():
                raise RuntimeError("前置相机未持续返回新画面")
            self.booting = False
            self.set_stage(0, "请核对现场接线和标定，再连接双臂" if self.dual_live else
                           "双臂预演就绪，请说出任务或输入文字", status="idle")
            self.add_log(f"双臂规划资源已就绪，用时 {time.monotonic() - started:.1f} 秒。", "success")
        except (Exception, SystemExit) as exc:
            self.resources.close()
            self.boot_error = f"{type(exc).__name__} {exc}"
            self.booting = False
            self.set_stage(0, f"启动失败，{self.boot_error}", status="error")
            self.add_log(self.boot_error, "error")

    def fetch_front_snapshot_small(self):
        if self.camera is None or self.shutting_down:
            raise RuntimeError("前置相机尚未就绪")
        return self.camera.snapshot(small=True)

    def start_task(self, user_input, english_task="", zh_summary="", *, dry_run=False, assume_photo=False):
        if dry_run is not True or type(assume_photo) is not bool:
            return False, "双臂模式只接受预演请求"
        with self.lock:
            if self.shutting_down or self.booting or self.state["status"] not in ("idle", "stopped"):
                return False, "请等待预演系统就绪或当前任务结束"
            if self.camera is None or not self.camera.healthy() or self.pair is None:
                return False, "前置相机或规划器未就绪，未使用历史画面"
            if self.live and (not self.live.connected or self.live.fault or assume_photo):
                return False, "需要双臂连接正常且从实测姿态规划"
            # Gemini understands Chinese directly. Plan against the new RGB-D frame
            # without a second translation request referring to a different moment.
            task = english_task.strip() or user_input.strip()
            if not task:
                return False, "任务不能为空"
            if self.live:
                self.live.pending = None
            self.state.update(status="running", user_input=user_input.strip(), english_task=english_task,
                              zh_summary=zh_summary, task_started_at=time.time(), run_id="", images={}, dry_run=True,
                              stage_idx=1, stage_label="等待前置相机的最新 RGB-D 帧…", beat_idx=0,
                              brain_calls=0, last_outcome=None, dual=None)
            self.task_thread = threading.Thread(target=self._preview, args=(task, assume_photo),
                                                name="camera_dual_preview", daemon=True)
            self.task_thread.start()
        return True, "started"

    def _preview(self, task, assume_photo):
        started = time.monotonic()
        folder = None
        candidate = None
        log = dict(task=task, offline=True, live_camera=True, backend=self.brain_model, source_frame=C.ARM_SIDE,
                   assumed_photo_pose=assume_photo, simulated_start="q_photo", phases=[],
                   task_verified=False, motion_sent=False)
        dual = dict(phases=[], ok=None, reason="", attempt=1, joint={}, assume_photo=assume_photo)
        images = {}
        ok, reason = False, "预演未完成"
        try:
            from semcon.v3.brain import plain
            from dual_motion import calibrated_arm_bases_xy
            from dual_planning import plan_observation
            from dual_preview_render import render_dual_preview
            from upper.semcon_v22g.planner import SplitPlanner

            folder = RR._alloc_run_dir(self.root_out)
            self.set_stage(1, "采集前置相机 RGB-D 画面", run_id=folder.name)
            file = folder / "obs_s00.npz"
            cap = log["capture"] = self.camera.capture(file)
            dual.update(captured_at=cap["captured_at"], seq=cap["seq"])
            self.add_log(f"已锁定第 {cap['seq']} 帧，采集时帧龄 {cap['age_ms']:.1f} ms。")
            planner = SplitPlanner(task, folder, C.V22G_PROFILE, roi=C.SAM_ROI,
                                   preview=not self.dual_live, arm=C.ARM_SIDE,
                                   dual_arm=True, arm_bases_xy=calibrated_arm_bases_xy(C.ARM_SIDE),
                                   sequential_dual=bool(getattr(C, "DUAL_SEQUENTIAL_ONLY", True)))
            planning = {}
            if self.live:
                pair, candidate = self.live.prepare(folder, file, task, planner, log)
                planning.update(execution_filter=candidate.validate,
                                initial_note="Use independent arms only. No shared load or handoff. "
                                             "Never split a mechanically coupled action into independent actions. ")
            else:
                pair = self.pair.preview_session(folder, self.set_stage)

            def progress(event, item, phases=None):
                if event == "semantic":
                    attempt = item["attempt"] + 1
                    dual.update(attempt=attempt, phases=[], joint={}, reason="", ok=None)
                    self.set_stage(2, f"Gemini 编排左右臂动作与节拍，第 {attempt} 次规划",
                                   brain_calls=attempt, dual=plain(dual))
                elif event == "schedule":
                    dual["phases"] = phases
                    self.set_stage(2, "按当前画面定位目标并计算三维位置", dual=plain(dual),
                                   beat_idx=1, max_beats=len(phases))
                elif event == "grounded":
                    self._refresh_run_images(folder, folder.name)
                    self.set_stage(2, "检查预演动作与目标几何")
                    self.add_log(RR.split_summary(item["split"]) or "本次没有可用的目标几何")
                elif event == "validated":
                    joint = item["replay"].get("joint", {})
                    dual["joint"] = {**joint.get("joint_report", {}),
                                     "duration_s": joint.get("duration_s")}
                    self.set_stage(4 if joint else 3, "汇总两臂运动学检查结果", dual=plain(dual))
                elif event == "rejected":
                    feedback = item["feedback"]
                    problem = feedback["reason"]
                    if problem == "inter_arm_contact":
                        j = feedback["joint"]
                        problem = f"双臂碰撞，左侧 {j['left_part']} 与右侧 {j['right_part']}，采样点 {j['sample']}"
                    elif feedback.get("rejected"):
                        failures = []
                        for arm, detail in feedback["rejected"].items():
                            label = {"left": "左臂", "right": "右臂"}.get(arm, arm)
                            arm_log = item["replay"]["arms"][arm].get("log") or {}
                            front = arm_log.get("front") or {}
                            usable = front.get("usable") or {}
                            proposed = ((front.get("taskgeo") or {}).get("front") or {}).get("n")
                            if usable.get("n") == 0 and proposed:
                                detail = f"前置相机的 {proposed} 个候选抓姿均未通过可行性检查"
                            failures.append(f"{label} {detail}")
                        problem = " / ".join(failures)
                    dual["reason"] = problem
                    replay = item.get("replay", {})
                    stage = 4 if replay.get("joint") else 3 if replay else 2
                    self.set_stage(stage, "当前方案未通过检查", dual=plain(dual))
                    self.add_log(f"第 {dual['attempt']} 次方案被拒绝，{problem}", "warn")

            passed = plan_observation(file, pair=pair, planner=planner, model=self.client.remote,
                                      segment=self.everything, log=log, assume_photo=assume_photo or self.dual_live,
                                      replans=self.replans, progress=progress, **planning)
            if passed:
                self.set_stage(5, "根据双臂正运动学生成同步轨迹回放", dual=plain(dual))
                log["render"] = render_dual_preview(file, folder / "phase_00.npz", folder)
                images = {k: f"/api/run_image/{folder.name}/{log['render'][k]}"
                          for k in ("scene", "preview", "playback")}
                reason = "首拍联合检查通过，已生成模拟轨迹"
                if candidate:
                    self.live.guard()
                    from dual_execution import same_start, EXPIRY
                    same_start(candidate.snapshot, self.live.still_snapshot(),
                               {k for k, v in self.live.held.items() if v is not None})
                    dual["joint"]["live_joint_s"] = candidate.program.checks["joint_time_s"]
                    reason += f"，{EXPIRY:.0f} 秒内确认有效，实机另有降速和反馈等待"
                if log["pending_phases"]:
                    reason += f"，后续 {log['pending_phases']} 拍需新观测"
                ok = True
            else:
                reason = dual["reason"] or "未找到可通过联合检查的轨迹"
        except (KeyboardInterrupt, Exception, SystemExit) as exc:
            reason = "预演已取消" if isinstance(exc, KeyboardInterrupt) else f"预演失败，{type(exc).__name__} {exc}"
        finally:
            elapsed = round(time.monotonic() - started, 2)
            with self.lock:
                cancelled = self.state["status"] == "stopping" or self.shutting_down
                if cancelled:
                    ok, reason = False, "预演已取消"
                if folder:
                    try:
                        log.update(preview_ok=ok, reason=reason, total_s=elapsed)
                        (folder / "replay.json").write_text(json.dumps(plain(log), ensure_ascii=False,
                                                                      indent=2, allow_nan=False), encoding="utf-8")
                    except (OSError, ValueError, TypeError) as exc:
                        ok, reason = False, f"预演记录保存失败，{exc}"
                if ok:
                    self.state["images"].update(images)
                    if candidate:
                        self.live.publish(candidate)
                dual.update(ok=ok, reason=reason)
                self.state.update(status="stopped" if cancelled else "idle",
                                  stage_idx=6 if ok else self.state["stage_idx"],
                                  stage_label=reason, dual=dual,
                                  last_outcome=dict(ok=ok, dry_run=True, stop_reason=reason, total_s=elapsed))
            self.add_log(f"{reason}，耗时 {elapsed:.2f} 秒。未发送运动指令。", "success" if ok else "warn")

    def emergency_stop(self):
        with self.lock:
            if self.live and (self.live.connecting or self.live.executing):
                self.state.update(status="stopping", stage_label="正在请求两臂停止并保持")
                self.live.latch("操作员停止")
                return True, "已请求双臂停止"
            if self.state["status"] != "running":
                if self.live and self.live.connected:
                    self.live.latch("操作员停止")
                    self.state.update(status="error", stage_label="已请求双臂停止，请核查现场")
                    return True, "已请求双臂停止"
                return False, "没有进行中的预演"
            self.state.update(status="stopping", stage_label="取消中，等待当前推理或计算结束…")
        return True, "stopping"

    def quick_action(self, act):
        if act != "shutdown":
            return False, "双臂预演模式已禁用全部机械臂操作"
        with self.lock:
            if self.shutting_down or self.state["status"] in ("running", "stopping"):
                return False, "请先结束当前预演"
            self.shutting_down = True
            self.state.update(status="shutdown", stage_label="正在关闭双臂控制台")
        if self.stop_server:
            threading.Thread(target=self.stop_server, daemon=True).start()
        return True, "正在退出预演"

    def close(self):
        with self.lock:
            self.shutting_down = True
            task = self.task_thread
        self.emergency_stop()
        if task is not None and task.is_alive():
            task.join()
        if self.live:
            self.live.close()
        if hasattr(self, "resources"):
            self.resources.close()


def create_app(engine: _ConsoleBase) -> Flask:
    app = Flask(__name__)
    html_path = HERE / "voice_ui_page.html"

    @app.get("/")
    def index():
        page = html_path.read_text(encoding="utf-8")
        if engine.dual_sync:
            page = page.replace("const DUAL_SYNC = false;", "const DUAL_SYNC = true;")
        if engine.dual_preview:
            page = page.replace("const DUAL_PREVIEW = false;", "const DUAL_PREVIEW = true;")
        if engine.dual_live:
            page = page.replace("const DUAL_LIVE = false;", "const DUAL_LIVE = true;")
        return Response(page, mimetype="text/html",
                        headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})

    @app.before_request
    def check_console_mode():
        # A tab still open after a restart must never operate a different backend.
        if engine.dual_live:
            # Reject requests from foreign web origins and stale tabs.
            origin = request.headers.get("Origin")
            if (request.host.split(":")[0] not in ("127.0.0.1", "localhost")
                    or (origin and origin != request.host_url.rstrip("/"))):
                return jsonify(ok=False, message="请从本机控制台操作"), 403
        if request.endpoint in ("api_run", "api_stop", "api_action", "api_dual_command"):
            data = request.get_json(silent=True) or {}
            if (not isinstance(data, dict) or data.get("dual_preview", False) is not engine.dual_preview
                    or data.get("dual_live", False) is not engine.dual_live):
                return jsonify(ok=False, message="控制台模式已变更，请刷新页面。"), 409
            if engine.dual_live and request.endpoint == "api_action" and data.get("session") != engine.live.session:
                return jsonify(ok=False, message="实机会话已变更"), 409

    @app.post("/api/dual/<operation>")
    def api_dual_command(operation):
        if not engine.dual_live:
            return jsonify(ok=False, message="未启用双臂实机入口"), 409
        ok, message = engine.live.command(operation, request.get_json())
        return jsonify(ok=ok, message=message), (200 if ok else 409)

    @app.get("/api/dual/front.mjpg")
    def api_dual_front():
        if not engine.dual_preview:
            return Response(status=404)
        if engine.shutting_down or engine.camera is None or not engine.camera.healthy():
            return Response(status=503)
        return Response(engine.camera.mjpeg(), content_type="multipart/x-mixed-replace; boundary=frame",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def api_status():
        with engine.lock:
            live = engine.live.status() if engine.dual_live else None
            st = json.loads(json.dumps(engine.state, ensure_ascii=False))
            st["dual_live"] = engine.dual_live
            if live:
                st["live"] = live
        now = time.time()
        st["elapsed_s"] = round(now - st["task_started_at"], 1) if st["status"] in ("running", "stopping") and st["task_started_at"] > 0 else 0.0
        st["stream_port"] = engine.stream_port
        st["right_stream_port"] = engine.right_stream_port
        st["dual_sync"] = engine.dual_sync
        st["dry_boot"] = engine.dry_boot
        st["dual_preview"] = engine.dual_preview
        if engine.dual_preview:
            st["camera_ready"] = engine.camera is not None and engine.camera.healthy()
        st["brain_model"] = engine.brain_model
        st["inspector_model"] = engine.inspector_model
        return jsonify(st)

    @app.get("/api/resident")
    def api_resident():
        with engine.lock:
            status = engine.state["status"]
        if engine.dual_preview:
            worker_alive = (engine.camera is not None and engine.camera.healthy() and engine.pair is not None
                            and len(engine.pair.workers) == 2
                            and all(w.official._proc.poll() is None for w in engine.pair.workers.values()))
        elif engine.dual_sync:
            worker_alive = engine.sim is not None and engine.sim.workers_alive()
        else:
            worker_alive = engine.sim is not None and engine.sim.proc.poll() is None
        return jsonify(**_identity(engine.ui_port, engine.stream_port, engine.dry_boot, engine.brain_model, engine.tag,
                                   engine.dual_preview, getattr(engine, "replans", 0), engine.dual_live, engine.dual_sync),
                       status=status, worker_alive=worker_alive)

    @app.post("/api/voice")
    def api_voice():
        f = request.files.get("audio")
        if f is None:
            return jsonify(ok=False, error="未收到音频数据"), 400
        wav_bytes = f.read()
        if len(wav_bytes) < 400:
            return jsonify(ok=False, error="录音时间太短，请按住或点击说话至少 1 秒"), 400
        try:
            res = engine.transcribe_and_ground_voice(wav_bytes)
            transcript = (res.get("transcript") or "").strip()
            en_task = (res.get("english_task") or "").strip()
            zh_sum = (res.get("zh_summary") or "").strip()
            if not transcript and not en_task:
                return jsonify(ok=False, error="未识别到清晰语音指令，请靠近麦克风重试")
            engine.add_log(f"🎙️ 语音识别 ({res.get('elapsed_s')}s): 「{transcript}」 -> \"{en_task}\"")
            return jsonify(
                ok=True,
                transcript=transcript,
                lang=res.get("lang", "zh"),
                zh_summary=zh_sum,
                english_task=en_task,
                elapsed_s=res.get("elapsed_s", 0.0),
            )
        except Exception as e:  # noqa: BLE001
            engine.add_log(f"❌ 语音识别失败: {e}", "error")
            return jsonify(ok=False, error=f"语音识别失败: {e}"), 500

    @app.post("/api/run")
    def api_run():
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict) or any(not isinstance(data.get(k, ""), str)
                                              for k in ("text", "english_task", "zh_summary")):
            return jsonify(ok=False, error="任务参数格式有误"), 400
        raw_text = (data.get("text") or "").strip()
        en_task = (data.get("english_task") or "").strip()
        zh_sum = (data.get("zh_summary") or "").strip()
        dry_run = data.get("dry_run", False)
        if type(dry_run) is not bool:
            return jsonify(ok=False, error="无效的预演标志"), 400
        if not raw_text and not en_task:
            return jsonify(ok=False, error="任务指令不能为空"), 400
        options = dict(assume_photo=data.get("assume_photo", False)) if engine.dual_preview else {}
        ok, msg = engine.start_task(raw_text or en_task, en_task, zh_sum, dry_run=dry_run, **options)
        return jsonify(ok=ok, message=msg), (200 if ok else 409)

    @app.post("/api/stop")
    def api_stop():
        ok, msg = engine.emergency_stop()
        return jsonify(ok=ok, message=msg)

    @app.post("/api/action/<act>")
    def api_action(act: str):
        ok, msg = engine.quick_action(act)
        return jsonify(ok=ok, message=msg), (200 if ok else 409)

    @app.get("/api/run_image/<run_id>/<filename>")
    def api_run_image(run_id: str, filename: str):
        root = engine.root_out.resolve()
        p = (root / run_id / filename).resolve()
        playback = engine.dual_preview and filename == "dual_playback.json"
        if (p.parent.parent != root or p.name != filename or not p.is_file()
                or (not playback and p.suffix.lower() not in (".jpg", ".jpeg"))):
            return Response("Not found", status=404)
        return send_file(p, mimetype="application/json" if playback else "image/jpeg")

    return app


def _identity(port, stream_port, dry_boot, brain, tag, dual_preview=False, replans=0, dual_live=False, dual_sync=False, inspector=None):
    return dict(service="semcon-voice-v1", ui_port=port, stream_port=stream_port, dry_boot=dry_boot,
                dual_preview=dual_preview, dual_live=dual_live, dual_sync=dual_sync,
                replans=replans if dual_preview else 0,
                arm_side="dual" if dual_sync else getattr(C, "ARM_SIDE", "left"),
                drivers=C.DRIVERS, camera=RR.front_camera_key(),
                brain_model=brain, inspector_model=inspector or C.INSPECTOR_MODEL, tag=tag)


def _reuse_console(expected: dict) -> bool:
    """A refused connection is the only signal to attempt a new server. Never reset another session."""
    port = expected["ui_port"]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        try:
            conn.connect()
        except ConnectionRefusedError:
            return False
        conn.request("GET", "/api/resident")
        response = conn.getresponse()
        if response.status != 200:
            raise SystemExit(f"端口 {port} 已被占用，无法确认常驻控制台版本。旧服务保持不变。")
        actual = json.loads(response.read(8192))
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise SystemExit(f"无法确认端口 {port} 的常驻服务状态，未启动新实例。{exc}") from exc
    finally:
        conn.close()
    if not isinstance(actual, dict) or actual.get("service") != expected["service"]:
        raise SystemExit(f"端口 {port} 上的服务不是兼容的 SemCon 控制台。")
    mismatches = [k for k, v in expected.items() if actual.get(k) != v]
    if mismatches:
        if (actual.get("dual_preview") and not actual.get("dual_live")
                and (not expected.get("dual_preview") or expected.get("dual_live"))):
            raise SystemExit(f"端口 {port} 正在运行双臂预演。请在 http://127.0.0.1:{port} 点击“退出”释放相机，"
                             "再运行所需模式。双臂实机入口为 .\\run_voice_ui.ps1 --dual_live。")
        if actual.get("dual_live"):
            raise SystemExit(f"端口 {port} 正在运行双臂实机控制台，请回到 http://127.0.0.1:{port} "
                             "查看夹持与运动状态。未重新连接或中断实机。")
        raise SystemExit(f"端口 {port} 上的常驻控制台配置不同（{', '.join(mismatches)}），未更改原有会话。")
    if actual.get("status") == "booting":
        return True
    allowed_statuses = ("idle", "running", "stopping", "review", "stopped", *(["error"] if actual.get("dual_live") else []))
    if actual.get("status") not in allowed_statuses or actual.get("worker_alive") is not True:
        raise SystemExit(f"端口 {port} 上的控制台未正常就绪，请检查现有服务。")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="SemCon Real-Robot Visual Voice & Live Task Console")
    ap.add_argument("--tag", default="voice_ui")
    ap.add_argument("--brain_model", default=None, help=RR.BRAIN_HELP)
    ap.add_argument("--inspector_model", default=C.INSPECTOR_MODEL, help="Inspector VLM model (default: %(default)s)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--stream_port", type=int, default=8766)
    ap.add_argument("--right_stream_port", type=int, default=0)
    ap.add_argument("--dry_boot", action="store_true", help="boot worker(s) in shadow dry-run mode (no motor motion)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dual", "--dual_live", "--dual-live", dest="dual_sync", action="store_true",
                      help="autonomous synchronous dual-arm closed-loop console (default)")
    mode.add_argument("--single", dest="single_arm", action="store_true",
                      help="single-arm console using SEMCON_ARM_SIDE / config.ARM_SIDE")
    mode.add_argument("--dual_preview", "--dual-preview", action="store_true",
                      help="camera-only dual-arm simulation. No robot worker or CAN connection")
    ap.add_argument("--replans", type=int, choices=range(4), default=1,
                    help="extra Gemini attempts per rejected dual preview (default 1)")
    ap.add_argument("--no_browser", action="store_true", help="do not auto-open browser tab")
    a = ap.parse_args()

    a.dual_live = False
    if not a.single_arm and not a.dual_preview:
        a.dual_sync = True
    right_port = int(a.right_stream_port or (a.stream_port + 1))
    if a.dual_sync and (not a.brain_model or a.brain_model not in RR.SPLIT_MODELS):
        a.brain_model = "gemini-v22g"
    if a.dual_preview:
        a.dry_boot = True
        if not a.brain_model:
            a.brain_model = "gemini-v22g"
        elif a.brain_model != "gemini-v22g":
            ap.error("dual modes require --brain_model gemini-v22g")
    if not a.brain_model:
        a.brain_model = C.BRAIN_MODEL
    if a.port == a.stream_port or not all(1 <= p <= 65535 for p in (a.port, a.stream_port, right_port)):
        ap.error("--port and --stream_port must be distinct ports in 1..65535")
    if a.dual_sync and len({a.port, a.stream_port, right_port}) < 3:
        ap.error("--port, --stream_port, and --right_stream_port must be 3 distinct ports")
    a.right_stream_port = right_port
    url = f"http://127.0.0.1:{a.port}"
    if _reuse_console(_identity(a.port, a.stream_port, a.dry_boot, a.brain_model, a.tag,
                                a.dual_preview, a.replans, a.dual_live, a.dual_sync, a.inspector_model)):
        print(f"[常驻复用] 已有匹配的控制台，保留当前任务与模型。{url}", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        return
    with RR.resident_lock():
        _serve_console(a, url)


def _serve_console(a, url: str) -> None:
    from werkzeug.serving import make_server
    opts = dict(tag=a.tag, ui_port=a.port, stream_port=a.stream_port,
                right_stream_port=a.right_stream_port, brain_model=a.brain_model,
                inspector_model=a.inspector_model)
    if a.dual_preview:
        engine = DualPreviewEngine(**opts, replans=a.replans, dual_live=False)
    elif a.dual_sync:
        for p_chk in (a.stream_port, a.right_stream_port):
            try:
                with socket.socket() as probe:
                    probe.bind(("127.0.0.1", p_chk))
            except OSError as exc:
                raise SystemExit(f"相机流端口 {p_chk} 不可用，未启动硬件。") from exc
        engine = DualRobotConsoleEngine(**opts, dry_boot=a.dry_boot)
    else:
        try:
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", a.stream_port))
        except OSError as exc:
            raise SystemExit(f"相机流端口 {a.stream_port} 不可用，未启动硬件。") from exc
        os.environ["SEMCON_STREAM_PORT"] = str(a.stream_port)
        engine = RobotConsoleEngine(**opts, dry_boot=a.dry_boot)
    # Bind the UI before the first call which can initialize hardware.
    server = make_server("127.0.0.1", a.port, create_app(engine), threaded=True)
    if a.dual_preview:
        engine.stop_server = server.shutdown
    boot = threading.Thread(target=engine.boot, name="engine_boot", daemon=True)
    boot.start()
    print(f"\n============================================================", flush=True)
    print(f"  SemCon 可视化语音操控与任务进程控制台已启动: {url}", flush=True)
    if a.dual_sync:
        print(f"  双臂分时交替闭环模式（单拍单臂防碰） | 左臂+前视流: 127.0.0.1:{a.stream_port} | 右腕流: 127.0.0.1:{a.right_stream_port}", flush=True)
    elif a.dual_preview:
        print("  双臂预演模式，仅连接 D435i，不连接机械臂或 CAN。", flush=True)
    else:
        print(f"  双相机实时流服务端口: http://127.0.0.1:{a.stream_port}", flush=True)
    print(f"============================================================\n", flush=True)
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    finally:
        server.server_close()
        boot.join()
        if a.dual_preview:
            engine.close()
        elif not engine.shutting_down and engine.sim is not None:
            print("\n[退出] 正在关闭相机/CAN 连接...", flush=True)
            try:
                with engine.lock:
                    engine.shutting_down = True
                    task = engine.task_thread
                engine.emergency_stop()
                if task is not None and task.is_alive():
                    task.join()
                engine.sim.return_origin_and_close()
            except Exception:  # noqa: BLE001
                pass
        if not engine.shutting_down:
            engine._close_client()


if __name__ == "__main__":
    main()
