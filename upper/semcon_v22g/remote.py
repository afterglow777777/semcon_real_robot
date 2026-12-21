"""Lossless v22g Brain RPC over one private SSH session per client."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import queue
import re
import shlex
import subprocess
import threading

from PIL import Image


def _png(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=2)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class RemoteBrain:
    def __init__(self, host="isaac-xchenkp", gpus="0,1", *, timeout_s=120, startup_timeout_s=300):
        if not re.fullmatch(r"[\w.][\w.@-]*", host):
            raise ValueError("Expected an SSH alias or user@host")
        if not re.fullmatch(r"[0-9]+(,[0-9]+)?", gpus) or len(set(gpus.split(","))) != len(gpus.split(",")):
            raise ValueError("Select one or two distinct GPU indices, e.g. 0 or 0,1")
        self.host, self.gpus = host, gpus
        self.timeout_s, self.startup_timeout_s = timeout_s, startup_timeout_s
        self._proc = None
        self._lock = threading.RLock()

    def _spawn(self, mode):
        source = Path(__file__).with_name("remote_worker.py").read_text(encoding="utf-8")
        command = ("cd ~/semcon_open_v22g && exec ~/envs/xchenkp/bin/python -B -u -c "
                   f"{shlex.quote(source)} {self.gpus} {mode}")
        try:
            return subprocess.Popen(
                ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                 "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=10",
                 "-o", "ServerAliveCountMax=3", self.host, command],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot launch SSH for v22g: {exc}") from exc

    @staticmethod
    def _exchange(proc, timeout, request=None):
        # Bound both writing a large frame and waiting for its reply on Windows pipes.
        response = queue.Queue()

        def transfer():
            try:
                if request is not None:
                    proc.stdin.write(json.dumps(request).encode("ascii") + b"\n")
                    proc.stdin.flush()
                response.put(proc.stdout.readline())
            except (OSError, TypeError, ValueError) as exc:
                response.put(exc)

        threading.Thread(target=transfer, daemon=True).start()
        try:
            line = response.get(timeout=timeout)
        except queue.Empty:
            proc.kill()
            raise RuntimeError(f"v22g SSH request timed out after {timeout}s") from None
        if isinstance(line, Exception):
            raise RuntimeError(f"v22g SSH transfer failed: {line}") from line
        if not line:
            raise RuntimeError("v22g SSH disconnected. Check SSH configuration and remote model environment.")
        try:
            reply = json.loads(line)
        except ValueError as exc:
            raise RuntimeError("Unexpected v22g SSH response") from exc
        if not isinstance(reply, dict):
            raise RuntimeError("Unexpected v22g SSH response")
        if "invalid" in reply:
            raise ValueError(reply["invalid"])
        if "error" in reply:
            raise RuntimeError(f'v22g: {reply["error"]}')
        if not isinstance(reply.get("result"), dict):
            raise RuntimeError("Expected v22g object response")
        return reply["result"]

    def probe(self) -> dict:
        """Check SSH, server modules, model files and GPU space without loading weights."""
        with self._spawn("probe") as proc:
            return self._exchange(proc, 30)

    def start(self) -> RemoteBrain:
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self.close()
            if self._proc is None:
                self._proc = self._spawn("serve")
                try:
                    if self._exchange(self._proc, self.startup_timeout_s).get("ready") is not True:
                        raise RuntimeError("v22g Brain failed to start")
                except BaseException:
                    self.close()
                    raise
            return self

    def ask(self, system, user, images, *, native=False, limit=1024) -> dict:
        request = dict(system=system, user=user, images=[_png(v) for v in images], native=native, limit=limit)
        with self._lock:
            if self._proc is None:
                raise RuntimeError("Start the v22g Brain before asking it")
            try:
                return self._exchange(self._proc, self.timeout_s, request)
            except KeyboardInterrupt:
                # The pipe worker may still be reading this answer. Never reuse its stream.
                self._proc.kill()
                self.close()
                raise
            except RuntimeError:
                self.close()
                raise

    def close(self):
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is not None:
                try:
                    proc.stdin.close()
                    proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait()
                finally:
                    proc.stdout.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check v22g over SSH without loading any weights")
    parser.add_argument("--probe", action="store_true", required=True)
    parser.add_argument("--host", default="isaac-xchenkp")
    parser.add_argument("--gpus", default="0,1")
    args = parser.parse_args()
    report = RemoteBrain(args.host, args.gpus).probe()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["enough_memory"] else 1)
