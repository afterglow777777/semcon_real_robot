#!/usr/bin/env python3
"""The real robot behind the JSON protocol of the running evaluation's simulator worker (one JSON object per line on stdin
and stdout). The upper stack cannot tell the difference: same commands, same arguments, same answers.

The method bodies are those of the running code; each section names its source:
  base   conspace/libero/sim_worker.py            v1     semcon/sim_worker.py
  wrist  semcon/v2/sim_worker_wrist.py            v3     semcon/v3/worker.py
  fix    semcon_er2_v3/ease_in_fix.py
Only what touches MuJoCo is new: section 1 (state, setpoints, time), section 2 (cameras), `tactile`, `arm_contact`,
`finger_force_w` and the kinematics under the inverse kinematics. World frame = robot base frame.

Commands the upper stack uses: init capture set_caption state_public open_gripper plan_path exec_path move_linear wrist_look
wrist_here reach squeeze lift_off follow set_down leave carry_photo retract_photo save_video close
"""
from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

_TRACKING_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rgbd-track")
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    _RPC_FD = os.dup(1)  # Keep SDK output out of the worker protocol.
    os.dup2(2, 1)
    RPC_OUT = os.fdopen(_RPC_FD, "w", buffering=1)
else:
    # Offline kinematics imports this module without launching a worker.
    from io import StringIO
    RPC_OUT = StringIO()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from official_planner import OfficialSeeedPlanner, joint_bounds  # noqa: E402
from object_tracker import RealtimeRGBDObjectTracker  # noqa: E402
# TaskGeo's vendor package imports its own top-level "planner". Offline replay
# hosts both in one Python process, so use a private module name here.
_ctrl_spec = importlib.util.spec_from_file_location("semcon_cell_planner", HERE / "planner.py")
_ctrl = importlib.util.module_from_spec(_ctrl_spec)
_ctrl_spec.loader.exec_module(_ctrl)
PureRGBDController = _ctrl.PureRGBDController
from robot_model import RobotModel  # noqa: E402
from shadow_viz import render_shadow_preview  # noqa: E402
from ufca_ik import UfcaIK, UfcaIKC  # noqa: E402


def load_config():
    """config.py, or the file named by SEMCON_REAL_CONFIG."""
    spec = importlib.util.spec_from_file_location("real_config", os.environ.get("SEMCON_REAL_CONFIG", str(HERE / "config.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load_config()
MODEL = RobotModel(C.T_LINK6_TCP, C.Q_LOWER, C.Q_UPPER, C.TOOL_BOXES)
Q_LO, Q_HI = MODEL.q_lo, MODEL.q_hi
Q_PHOTO = None if C.Q_PHOTO is None else np.asarray(C.Q_PHOTO, float)

# ---- constants of the running code (v1, v3); none was changed
UP = np.array([0.0, 0.0, 1.0])
_MAX_HALF = 0.5 * float(getattr(C, "GRIPPER_SPEC", {}).get("max_gap_m", 0.081))
CTRL_LO, CTRL_HI = -0.012, _MAX_HALF
HALF_MIN, HALF_MAX = 0.0025, _MAX_HALF
F_RATED = 20.0
CONTACT_N = 0.3             # pad in contact above this normal force
ARM_BLOCK_N = 25.0          # force on the arm, the fingers not counted, at which a motion is stopped
JPOS_LEAD = 0.20            # rad: a setpoint is never further than this from the measured joint (base: _jpos_scale)
W_SLIP = 0.8                # share of the estimated friction the tangential force may use
DT = 0.05                   # control period
SPEED_SCALE = max(0.25, float(getattr(C, "MOTION_SPEED_SCALE", max(0.25, float(getattr(C, "JOINT_SPEED_MAX", 0.5)) / 0.5))))
V_LIN, V_ROT = round(0.06 * SPEED_SCALE, 4), round(0.30 * SPEED_SCALE, 4)   # nominal speed along a contact trajectory, m/s and rad/s
LEAD_LIN, LEAD_ROT = 0.045, 0.30      # the setpoint is never further ahead of the hand than this
COL_MM = 2.0                # tolerated overlap with observed points on the way
PLACE_MM = 6.0              # the same where an object goes in: touching its surroundings is expected there
BACKOFFS = (0.20, 0.15, 0.10, 0.06, 0.03)
PANEL = (640, 360)          # one camera in the review video


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def rot_between(a, b) -> np.ndarray:
    ax, c = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    n = float(np.linalg.norm(ax))
    if n < 1e-6:
        if c > 0:
            return np.eye(3)
        ax = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        n = float(np.linalg.norm(ax))
    return Rotation.from_rotvec(ax / n * math.acos(c)).as_matrix()


def angle(R) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))


def along(T0, tr: dict, u: float) -> np.ndarray:
    """Pose after u (metres or radians) of the trajectory."""
    T = np.asarray(T0, float).copy()
    if tr["kind"] == "line":
        T[:3, 3] += u * unit(tr["d"])
        return T
    R, p = Rotation.from_rotvec(u * unit(tr["axis"])).as_matrix(), np.asarray(tr["through"], float)
    T[:3, :3], T[:3, 3] = R @ T[:3, :3], p + R @ (T[:3, 3] - p)
    return T


def denoise_depth(stack: list, z_min: float, z_max: float = 2.2) -> np.ndarray:
    """Temporal median and edge-preserving filter (real_worker.py template). Pixels without a measurement stay 0."""
    arr = np.stack([np.where((d > z_min) & (d < z_max), d, np.nan) for d in stack])
    ok = np.isfinite(arr).any(0)
    med = np.zeros(arr.shape[1:], np.float32)
    med[ok] = np.nanmedian(arr[:, ok], axis=0)
    return np.where(ok, cv2.bilateralFilter(med, d=5, sigmaColor=0.025, sigmaSpace=5.0), 0.0).astype(np.float32)


class SessionReal:
    def __init__(self, out_dir: str, language: str, record_video: bool = True, dry_run: bool = False, seed: int = 0,
                 online_follow: bool = False):
        missing = [k for k in C.NEEDED if getattr(C, k) is None]
        if missing:
            raise RuntimeError(f"config.py is not filled in: {', '.join(missing)}")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        int_env = os.environ.get("SEMCON_INTERRUPT_FILE", "").strip()
        self._interrupt_file: Path | None = Path(int_env) if int_env else None
        self._returning_origin = False
        self._did_return_origin = False
        self.language, self.dry_run, self.record_video = language, bool(dry_run), bool(record_video)
        self._planning_state(C, seed)
        self.live = None
        self.front_stamp = 0.0
        self.force_target: float | None = None
        self.force_cap: float = F_RATED
        self._f_int = 0.0
        self.monitor: dict | None = None
        self.max_pad_force = 0.0
        self.arm_peak: tuple[float, str] = (0.0, "")
        self.arm_base = 0.0
        self.grip_cmd = -1.0                  # argument of the old simulator controller, kept so that the bodies stay the same
        self.video_caption, self.frames = "", []
        self._video_thread: threading.Thread | None = None
        self._video_output: Path | None = None
        self._video_count = 0

        if self.dry_run:
            setattr(C, "SHADOW_DRY_RUN", True)
        self._hardware_live = not bool(getattr(C, "SHADOW_DRY_RUN", False))
        D = importlib.import_module(C.DRIVERS)
        self.arm, self.grip_dev, self.touch = D.Arm(C), D.Gripper(C), D.Touch(C)
        skip_front = os.environ.get("SEMCON_SKIP_FRONT_CAM", "").strip().lower() in ("1", "true", "yes")
        if skip_front:
            self.cams = dict(wrist=D.Camera("wrist", C))
        else:
            # Open front D435i then wrist D405 sequentially to avoid simultaneous UVC stream bursts on one USB 3.2 hub
            self.cams = dict(front=D.Camera("front", C), wrist=D.Camera("wrist", C))
        self.hw = threading.RLock()
        self._tick_t, self._stop, self._hold_error = time.monotonic(), False, None
        self.step_s = DT
        q_init = np.asarray(self.arm.read_q(), float).copy()
        self.origin_q = np.asarray(self.arm.origin_q(), float).copy() if hasattr(self.arm, "origin_q") else q_init.copy()
        self._write_origin_json()
        self._init_shadow_state(q_init)
        self.q_cmd = self.q_target = self.q()
        self.half_cmd: float | None = None
        self._live_phase: str = "初始化回零位"
        self._live_track_msg: str = ""
        self._grasp_overlay: dict | None = None
        self._stream_srv = None
        stream_port = int(os.environ.get("SEMCON_STREAM_PORT", "0") or "0")
        if stream_port > 0:
            self._start_stream_server(stream_port)

        # Single-arm startup_zero procedure (ported from taskgeo_dual/task_session.py):
        # keep current gripper opening, smoothly move from passive origin_q -> [0,0,0,0,0,0] (Q_PHOTO) via official MIN_JERK,
        # while NEVER flipping J6 by >90 deg if wrist camera is already upright on top.
        self._ensure_photo_zero(phase="0_startup_zero")

        if self._hardware_live:
            self._keeper = threading.Thread(target=self._keep_holding, daemon=True)
            self._keeper.start()
        if not self.dry_run:
            self.open_gripper(2 * HALF_MAX, seconds=0.8)
            self.touch.tare()
        else:
            self._shadow_w = float(2 * HALF_MAX)
        self._init_online_follow(bool(online_follow))
        self._live_phase = "常驻就绪"

    def _init_online_follow(self, enabled: bool) -> None:
        if not enabled or self.dry_run or self.live is not None:
            return
        if "front" not in getattr(self, "cams", {}):
            return
        for p in (str(getattr(C, "CONSPACE", "")), str(HERE / "upper" / "conspace")):
            if p and p not in sys.path:
                sys.path.append(p)
        from semcon_components.online_follow.hardware import LiveApproach

        self._live_phase = "加载 SAM 2.1 实时跟抓模型"
        self.live = LiveApproach(C, MODEL, DT)

    def _planning_state(self, C, seed):
        """Kinematics only. No motor or camera handles."""
        self.table_z = float(C.TABLE_Z)
        self.T_front, self.T_tcp_wrist = np.asarray(C.T_BASE_FRONT, float), np.asarray(C.T_TCP_WRIST, float)
        self.T_wrist_tcp = np.linalg.inv(self.T_tcp_wrist)
        self.width_limit = float(getattr(C, "GRIPPER_SPEC", {}).get("max_gap_m", 2 * HALF_MAX))
        self.pure = PureRGBDController(MODEL, self.table_z, C.Q_PHOTO, seed=seed)
        self.pure.q_lo, self.pure.q_hi = joint_bounds(C)
        self.official = OfficialSeeedPlanner(C, MODEL.T_tool)
        self.ufca = MODEL.build_ufca_solver(UfcaIKC)
        self._kin_sign = np.asarray(C.KIN_SIGN, dtype=np.float64)
        self._q_mid = 0.5 * (Q_LO + Q_HI)

    def _start_stream_server(self, port: int) -> None:
        """Non-blocking background MJPEG + live telemetry HTTP server on 127.0.0.1:port (never acquires self.hw)."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        sess_ref = self

        class _StreamHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # noqa: ANN001
                return

            def do_GET(self):  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/mjpeg/front", "/mjpeg/wrist"):
                    which = "front" if "front" in path else "wrist"
                    cam = sess_ref.cams.get(which)
                    if cam is None:
                        self.send_error(404)
                        return
                    self.send_response(200)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while not sess_ref._stop:
                            rgb = cam.latest_rgb()
                            if rgb is not None and rgb.size > 0:
                                h, w = rgb.shape[:2]
                                if w > 768:
                                    rgb_s = cv2.resize(rgb, (640, int(round(640 * h / w))), interpolation=cv2.INTER_AREA)
                                else:
                                    rgb_s = rgb
                                bgr = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2BGR)
                                sess_ref._draw_grasp_overlay(bgr, w, h, which=which)
                                ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                                if ok:
                                    data = enc.tobytes()
                                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                                    self.wfile.flush()
                            time.sleep(0.065)  # ~15 FPS
                    except Exception:  # noqa: BLE001
                        return
                    return

                if path in ("/snap/front.jpg", "/snap/wrist.jpg"):
                    which = "front" if "front" in path else "wrist"
                    cam = sess_ref.cams.get(which)
                    if cam is None:
                        self.send_error(404)
                        return
                    rgb = cam.latest_rgb()
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                    if not ok:
                        self.send_error(500)
                        return
                    data = enc.tobytes()
                    self.send_response(200)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == "/telemetry.json":
                    try:
                        q_cur = np.asarray(sess_ref.arm.read_q(), float) if not sess_ref.dry_run else sess_ref._shadow_q
                        w_cur = float(sess_ref.grip_dev.read_width()) if not sess_ref.dry_run else float(sess_ref._shadow_w)
                        T_cur = MODEL.fk(q_cur)
                        payload = dict(
                            ok=True,
                            live_phase=sess_ref._live_phase,
                            track_msg=sess_ref._live_track_msg,
                            caption=sess_ref.video_caption,
                            tcp_mm=(np.round(T_cur[:3, 3] * 1000.0, 1)).tolist(),
                            gripper_mm=round(w_cur * 1000.0, 1),
                            gap_m=round(float(w_cur), 5),
                            q_rad=[round(float(x), 6) for x in q_cur],
                            q_deg=(np.round(np.rad2deg(q_cur), 1)).tolist(),
                            max_pad_force_n=round(float(sess_ref.max_pad_force), 1),
                            dry_run=bool(sess_ref.dry_run),
                        )
                    except Exception as e:  # noqa: BLE001
                        payload = dict(ok=False, error=str(e), live_phase=sess_ref._live_phase)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_error(404)

        try:
            srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _StreamHandler)
            srv.daemon_threads = True
            self._stream_srv = srv
            threading.Thread(target=srv.serve_forever, name="mjpeg_stream", daemon=True).start()
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"[stream] failed to bind 127.0.0.1:{port}: {e}\n")
            sys.stderr.flush()

    def set_grasp_overlay(
        self,
        T_con=None,
        T_pre=None,
        open_w: float = 0.06,
        label: str = "",
        kind: str = "grasp",
        tracked: bool = False,
        clear: bool = False,
    ) -> dict:
        """Update or clear the live 3D grasp/place pose marker rendered on the operator front video feed."""
        if clear or T_con is None:
            self._grasp_overlay = None
            return dict(ok=True, cleared=True)
        try:
            Tc = np.asarray(T_con, dtype=np.float64).reshape(4, 4).copy()
            Tp = np.asarray(T_pre, dtype=np.float64).reshape(4, 4).copy() if T_pre is not None else None
            if not np.isfinite(Tc).all() or (Tp is not None and not np.isfinite(Tp).all()):
                return dict(ok=False, error="non-finite overlay pose")
            self._grasp_overlay = dict(
                T_con=Tc,
                T_pre=Tp,
                open_w=float(np.clip(open_w, 0.005, 0.090)),
                label=str(label or ""),
                kind=str(kind or "grasp"),
                tracked=bool(tracked),
                updated_at=time.monotonic(),
            )
            return dict(ok=True)
        except Exception as exc:  # noqa: BLE001
            return dict(ok=False, error=str(exc))

    def _draw_grasp_overlay(self, bgr: np.ndarray, src_w: int, src_h: int, which: str = "front") -> None:
        """Project active 3D grasp/place TCP, parallel jaw pads, and approach arrow onto live operator front or wrist BGR image."""
        ov = getattr(self, "_grasp_overlay", None)
        if not ov:
            return
        cam = getattr(self, "cams", {}).get(which)
        if cam is None:
            return
        if which == "front":
            T_wc = getattr(self, "T_front", None)
        elif which == "wrist":
            T_tw = getattr(self, "T_tcp_wrist", None)
            if T_tw is None:
                return
            try:
                if getattr(self, "dry_run", False):
                    q_cur = np.asarray(self._shadow_q, dtype=np.float64)
                else:
                    q_cur = np.asarray(self.arm.read_q(), dtype=np.float64)
                T_wc = MODEL.fk(q_cur) @ np.asarray(T_tw, dtype=np.float64)
            except Exception:  # noqa: BLE001
                return
        else:
            return
        if T_wc is None:
            return
        try:
            K = np.asarray(cam.intrinsics(), dtype=np.float64)
            T_cw = np.linalg.inv(np.asarray(T_wc, dtype=np.float64))
            R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
            dst_h, dst_w = bgr.shape[:2]
            sx = float(dst_w) / float(max(1, src_w))
            sy = float(dst_h) / float(max(1, src_h))
            z_near = 0.03 if which == "wrist" else 0.05

            def proj(p_w: np.ndarray) -> tuple[int, int] | None:
                pc = R_cw @ p_w + t_cw
                if pc[2] <= z_near:
                    return None
                u = (K[0, 0] * pc[0] / pc[2] + K[0, 2]) * sx
                v = (K[1, 1] * pc[1] / pc[2] + K[1, 2]) * sy
                if not (np.isfinite(u) and np.isfinite(v)):
                    return None
                if u < -dst_w or u > 2 * dst_w or v < -dst_h or v > 2 * dst_h:
                    return None
                return int(round(u)), int(round(v))

            Tc = ov["T_con"]
            p = Tc[:3, 3]
            xg, zg = Tc[:3, 0], Tc[:3, 2]
            half_w = 0.5 * float(ov["open_w"])
            kind = ov.get("kind", "grasp")
            # Bright green/cyan for grasp, warm orange for place
            c_main = (40, 255, 120) if kind == "grasp" else (0, 175, 255)
            c_jaw = (255, 230, 0) if kind == "grasp" else (0, 215, 255)
            c_arrow = (255, 180, 40) if kind == "grasp" else (0, 140, 255)

            uv_c = proj(p)
            if uv_c is None:
                return

            # 1. Approach arrow from pre-grasp (T_pre or 6.5 cm back along -Z_g) -> TCP
            Tp = ov.get("T_pre")
            p_pre = Tp[:3, 3] if Tp is not None else (p - 0.065 * zg)
            uv_pre = proj(p_pre)
            if uv_pre is not None:
                cv2.arrowedLine(bgr, uv_pre, uv_c, c_arrow, 2, cv2.LINE_AA, tipLength=0.22)
                cv2.circle(bgr, uv_pre, 3, c_arrow, -1, cv2.LINE_AA)

            # 2. Parallel jaw bridge + two fingertip pad segments showing exact opening width & orientation
            p_l = p + half_w * xg
            p_r = p - half_w * xg
            p_l_back, p_l_tip = p_l - 0.022 * zg, p_l + 0.012 * zg
            p_r_back, p_r_tip = p_r - 0.022 * zg, p_r + 0.012 * zg
            p_rail_l, p_rail_r = p_l - 0.032 * zg, p_r - 0.032 * zg
            uv_l, uv_r = proj(p_l), proj(p_r)
            uv_lb, uv_lt = proj(p_l_back), proj(p_l_tip)
            uv_rb, uv_rt = proj(p_r_back), proj(p_r_tip)
            uv_rl, uv_rr = proj(p_rail_l), proj(p_rail_r)
            if uv_l and uv_r:
                cv2.line(bgr, uv_l, uv_r, c_main, 2, cv2.LINE_AA)
            if uv_rl and uv_rr:
                cv2.line(bgr, uv_rl, uv_rr, c_jaw, 2, cv2.LINE_AA)
            if uv_lb and uv_lt:
                cv2.line(bgr, uv_lb, uv_lt, c_jaw, 3, cv2.LINE_AA)
            if uv_rb and uv_rt:
                cv2.line(bgr, uv_rb, uv_rt, c_jaw, 3, cv2.LINE_AA)
            if uv_rl and uv_lb:
                cv2.line(bgr, uv_rl, uv_lb, c_jaw, 2, cv2.LINE_AA)
            if uv_rr and uv_rb:
                cv2.line(bgr, uv_rr, uv_rb, c_jaw, 2, cv2.LINE_AA)

            # 3. Crisp TCP target ring + crosshair
            cv2.circle(bgr, uv_c, 7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.circle(bgr, uv_c, 7, c_main, 2, cv2.LINE_AA)
            cv2.circle(bgr, uv_c, 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.line(bgr, (uv_c[0] - 11, uv_c[1]), (uv_c[0] - 4, uv_c[1]), c_main, 1, cv2.LINE_AA)
            cv2.line(bgr, (uv_c[0] + 4, uv_c[1]), (uv_c[0] + 11, uv_c[1]), c_main, 1, cv2.LINE_AA)
            cv2.line(bgr, (uv_c[0], uv_c[1] - 11), (uv_c[0], uv_c[1] - 4), c_main, 1, cv2.LINE_AA)
            cv2.line(bgr, (uv_c[0], uv_c[1] + 4), (uv_c[0], uv_c[1] + 11), c_main, 1, cv2.LINE_AA)

            # 4. Compact ASCII HUD badge next to target (OpenCV putText renders ASCII cleanly)
            tag_prefix = "PLACE" if kind == "place" else ("GRASP*" if ov.get("tracked") else "GRASP")
            w_mm = int(round(float(ov["open_w"]) * 1000.0))
            raw_lbl = "".join(ch for ch in ov.get("label", "") if 32 <= ord(ch) < 127).strip()
            text = f"{tag_prefix} {w_mm}mm" if not raw_lbl else f"{tag_prefix} {w_mm}mm | {raw_lbl[:22]}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            tx = int(np.clip(uv_c[0] + 12, 6, max(6, dst_w - tw - 12)))
            ty = int(np.clip(uv_c[1] - 10, th + 8, max(th + 8, dst_h - 8)))
            cv2.rectangle(bgr, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), (15, 20, 28), -1)
            cv2.rectangle(bgr, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 4), c_main, 1)
            cv2.putText(bgr, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (245, 250, 255), 1, cv2.LINE_AA)
        except Exception:  # noqa: BLE001
            return

    def _write_origin_json(self) -> None:
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "origin.json").write_text(
                json.dumps(dict(arm_side=getattr(C, "ARM_SIDE", "left"), origin_q_kin=self.origin_q.tolist(), observed_at=time.time()), indent=2),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001
            pass

    def _init_shadow_state(self, q_init: np.ndarray, initial_width=None) -> None:
        self._shadow_initial_q = q_init.copy()
        self._shadow_q = q_init.copy()
        self._shadow_w = (float(initial_width) if initial_width is not None else
                          float(self.grip_dev.read_width()) if self.dry_run else float(2 * HALF_MAX))
        self._shadow_holding = False
        self._shadow_pad_n = 0.0
        self._shadow_load_n = 0.0
        self._shadow_tip_n = 0.0
        self._shadow_phase: str | None = None
        self.shadow_log: dict = dict(
            initial_q=q_init.tolist(),
            initial_tcp=MODEL.fk(q_init).tolist(),
            segments=[],
            candidates=[],
            selected_grasp=None,
            obj_pts_w=None,
            place_info=None,
            front_npz=None,
            grasp_executed=None,
            place_executed=None,
        )

    def _ensure_photo_zero(self, phase: str = "0_startup_zero") -> None:
        if not self.dry_run and bool(getattr(C, "STARTUP_TO_ZERO", False)) and Q_PHOTO is not None and hasattr(self.arm, "start_trajectory"):
            q_zero = np.clip(Q_PHOTO.copy(), Q_LO, Q_HI)
            q_now0 = np.clip(self.q(), Q_LO, Q_HI)
            # Ensure target zero pose keeps the D405 wrist camera above TCP (never flipped underneath)
            cam_zero_z = float((MODEL.fk(q_zero) @ self.T_tcp_wrist)[2, 3] - MODEL.fk(q_zero)[2, 3])
            if cam_zero_z < 0.0:
                q_zero[5] = float(np.clip(q_now0[5], Q_LO[5], Q_HI[5]))
            if float(np.max(np.abs(q_now0 - q_zero))) > 0.015:
                ret_v = float(getattr(C, "RETURN_JOINT_SPEED_MAX", C.JOINT_SPEED_MAX))
                q_traj0, dt0 = self.official.plan_joint_waypoints_traj(
                    [q_now0, q_zero], duration_s=max(0.45, 1.5 / SPEED_SCALE), max_joint_vel=ret_v
                )
                status, _ = self._run_official_traj(q_traj0, dt0, phase=phase)
                if status != "done":
                    raise RuntimeError(f"startup motion stopped ({status})")

    def reset_episode(self, out_dir: str, language: str, record_video: bool = True, dry_run: bool = False,
                      interrupt_file: str | None = None, online_follow: bool | None = None) -> dict:
        """Hot-reset per-task state without closing cameras, Pinocchio planner, or the 500 Hz motor loop."""
        if not dry_run and not self._hardware_live:
            raise RuntimeError("Worker was booted with --dry_run (SHADOW_DRY_RUN); restart without --dry_run for live motion.")
        live = getattr(self, "live", None)
        if live is not None:
            try:
                live.close()
            except Exception:  # noqa: BLE001
                pass
        self._wait_for_video(interrupt_file)
        self._video_output, self._video_count = None, 0
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if interrupt_file is not None:
            self._interrupt_file = Path(interrupt_file) if str(interrupt_file).strip() else None
        # Only the client may retire the stop for a previous episode.
        if self._interrupted():
            return dict(ok=False, event="interrupted")
        self._returning_origin = False
        self._did_return_origin = False
        self.language = str(language)
        self.dry_run = bool(dry_run)
        self.record_video = bool(record_video)
        with self.hw:
            self.force_target = None
            self.force_cap = F_RATED
            self._f_int = 0.0
            self.monitor = None
            self.max_pad_force = 0.0
            self.arm_peak = (0.0, "")
            self.arm_base = 0.0
            self.grip_cmd = -1.0
            self.half_cmd = None
            self.video_caption = ""
            self._grasp_overlay = None
            self.frames = []
            self.n_dry = 0
            q_live = np.asarray(self.arm.read_q(), float).copy()
        self._write_origin_json()
        self._init_shadow_state(q_live)
        self.q_cmd = self.q_target = self.q()
        if not self.dry_run:
            if self._interrupted():
                return dict(ok=False, event="interrupted")
            self._ensure_photo_zero(phase="0_startup_zero")
            if self._interrupted():
                return dict(ok=False, event="interrupted")
            if self.gripper_width() < 2 * HALF_MAX - 0.005:
                self.open_gripper(2 * HALF_MAX, seconds=0.5)
            self.touch.tare()
        else:
            self._shadow_w = float(2 * HALF_MAX)
        if online_follow is True and not self.dry_run:
            self._init_online_follow(True)
        return dict(
            ok=True,
            online_follow=bool(getattr(self, "live", None) is not None and not self.dry_run and (online_follow is not False)),
            fast_clear_view=bool(getattr(C, "FAST_CLEAR_VIEW", True) and not self.dry_run),
            task_name=self.language,
            language=self.language,
            table_z=self.table_z,
            tcp=self.tcp_w().tolist(),
            camera=dict(name="d435i_720", W=C.FRONT["W"], H=C.FRONT["H"]),
        )

    def _render_shadow(self) -> None:
        if self.dry_run:
            try:
                render_shadow_preview(self.out_dir, self.language, self.video_caption, self.shadow_log)
            except Exception:  # noqa: BLE001
                pass

    # ============================================================ 1. state, setpoints and time (new: replaces MuJoCo)
    def q(self) -> np.ndarray:
        if self.dry_run:
            return self._shadow_q.copy()
        with self.hw:
            return np.asarray(self.arm.read_q(), float).copy()

    def gripper_width(self) -> float:
        if self.dry_run:
            return float(self._shadow_w)
        with self.hw:
            return float(self.grip_dev.read_width())

    def tcp_w(self) -> np.ndarray:
        return MODEL.fk(self.q())

    def set_override(self, half: float) -> None:
        """Position setpoint of each finger (the simulator's ctrl_half_override)."""
        self.half_cmd = float(np.clip(half, CTRL_LO, CTRL_HI))

    def _send(self, q_sub) -> None:
        q = self.q()
        self.arm.send_q(q + np.clip(np.asarray(q_sub, float) - q, -JPOS_LEAD, JPOS_LEAD))
        if self.half_cmd is not None:
            self.grip_dev.send_half_gap(self.half_cmd)

    def _wait_period(self) -> None:
        if self._hold_error is not None:
            raise RuntimeError(f"hardware error while holding still: {self._hold_error}")
        now, due = time.monotonic(), self._tick_t + DT
        if due > now:
            time.sleep(due - now)
        self._tick_t = max(due, now)

    def _keep_holding(self) -> None:
        """The simulator stands still while the models think and the planner plans; the real world does not. Between motions
        this repeats the last setpoint and lets the force controller go on, so a held object stays held."""
        while not self._stop:
            time.sleep(DT / 2)
            with self.hw:
                if self._stop or time.monotonic() - self._tick_t < 2 * DT:
                    continue
                if hasattr(self.arm, "trajectory_done") and not self.arm.trajectory_done():
                    continue
                try:
                    if self.force_target is not None:
                        self._regulate(self.tactile())
                    if not hasattr(self.arm, "start_trajectory"):
                        self._send(self.q_cmd)
                    self._tick_t = time.monotonic()
                except Exception:  # noqa: BLE001  (never exit hold thread or disable motors)
                    pass

    def _step_ctrl(self, q_des, grip_cmd, record: bool = True) -> None:
        """One control step, v3 over v1 over base: force regulation, setpoint, then read touch, arm force and the slip monitor.
        A step that would need more than JOINT_SPEED_MAX is divided into several periods."""
        t0 = time.monotonic()
        self.q_target, self.grip_cmd = np.clip(np.asarray(q_des, float), Q_LO, Q_HI), grip_cmd
        q0 = np.asarray(self.q_cmd, float).copy()
        n = max(1, int(math.ceil(float(np.max(np.abs(self.q_target - q0))) / (C.JOINT_SPEED_MAX * DT))))
        for k in range(1, n + 1):
            if self._interrupted():
                if hasattr(self.arm, "stop_trajectory_and_hold"):
                    self.arm.stop_trajectory_and_hold()
                self.q_cmd = self.q_target = self.q()
                return
            with self.hw:
                if self.force_target is not None:
                    self._regulate(self.tactile())
                self.q_cmd = q0 + k / n * (self.q_target - q0)
                self._send(self.q_cmd)
            self._wait_period()
            live = getattr(self, "live", None)
            if record and self.record_video and not (live and live.stream):
                self._record()
            self._after_step()
            if self._aborted() or self._arm_blocked():
                break
        self.step_s = max(DT, time.monotonic() - t0)

    def _after_step(self) -> None:
        t = self.tactile()
        fa, link = self.arm_contact()
        if fa > self.arm_peak[0]:
            self.arm_peak = (fa, link)
        self.max_pad_force = max(self.max_pad_force, t["pad1_n"], t["pad2_n"])
        hold = self.monitor                                     # from here on: v3 `_step_ctrl`
        if hold is None or hold.get("slipped"):
            return
        if not t["contact_both"]:
            hold["lost"] = hold.get("lost", 0) + 1
            hold["slipped"] = hold["lost"] >= 3
            return
        hold["lost"] = 0
        hold["max_ratio"] = max(hold.get("max_ratio", 0.0), t["shear_ratio"])
        if self.force_target is not None and t["shear_ratio"] > W_SLIP * hold["mu"] and self.force_target < self.force_cap - 1e-6:
            self.force_target = min(self.force_cap, 1.1 * self.force_target + 0.1)     # close to the friction limit: hold tighter
            hold["raises"] = hold.get("raises", 0) + 1

    def tactile(self) -> dict:
        """The touch reading in the fields the running code uses (v1 `tactile`), from the forces in G."""
        if self.dry_run:
            fn0 = float(self._shadow_pad_n if self._shadow_holding else 0.0)
            ft0 = float(0.5 * abs(self._shadow_load_n) if self._shadow_holding else 0.0)
            ratio = (ft0 / fn0) if fn0 > CONTACT_N else 0.0
            tip_tot = 2.0 * math.hypot(fn0, ft0) + float(self._shadow_tip_n)
            return dict(
                pad1_n=round(fn0, 3), pad2_n=round(fn0, 3), pad1_t=round(ft0, 3), pad2_t=round(ft0, 3),
                shear_ratio=round(ratio, 4), load_up_n=round(float(self._shadow_load_n), 4),
                tip_total_n=round(tip_tot, 3),
                contact_both=bool(fn0 > CONTACT_N),
                contact_any=bool(fn0 > CONTACT_N or self._shadow_tip_n > CONTACT_N),
                width_mm=round(1000.0 * float(self._shadow_w), 2), force_target=self.force_target,
            )
        with self.hw:
            F = np.asarray(self.touch.read(), float).reshape(3, 3)
            q, w = self.q(), self.gripper_width()
        fn, ft = [abs(float(F[k, 0])) for k in (0, 1)], [float(np.hypot(F[k, 1], F[k, 2])) for k in (0, 1)]
        ratio = max((ft[k] / fn[k]) if fn[k] > CONTACT_N else 0.0 for k in (0, 1))
        load_up = -float((MODEL.fk(q)[:3, :3] @ (F[0] + F[1]))[2])          # upward force of the pads on the object
        return dict(pad1_n=round(fn[0], 3), pad2_n=round(fn[1], 3), pad1_t=round(ft[0], 3), pad2_t=round(ft[1], 3),
                    shear_ratio=round(ratio, 4), load_up_n=round(load_up, 4),
                    tip_total_n=round(float(np.linalg.norm(F, axis=1).sum()), 3),
                    contact_both=bool(fn[0] > CONTACT_N and fn[1] > CONTACT_N),
                    contact_any=bool(fn[0] > CONTACT_N or fn[1] > CONTACT_N),
                    width_mm=round(1000.0 * w, 2), force_target=self.force_target)

    def tactile_public(self) -> dict:
        return self.tactile()

    def finger_force_w(self) -> np.ndarray:
        """Net force the scene exerts on the fingers and pads, base frame."""
        if self.dry_run:
            return np.array([0.0, 0.0, -float(self._shadow_load_n)]) if self._shadow_holding else np.zeros(3)
        with self.hw:
            return self.tcp_w()[:3, :3] @ np.asarray(self.touch.read(), float).reshape(3, 3).sum(0)

    def arm_contact(self) -> tuple[float, str]:
        """Force on the arm, that on the fingers not counted. The simulator names the link; motor torques do not."""
        if self.dry_run:
            return 0.0, "the arm"
        with self.hw:
            return float(np.linalg.norm(np.asarray(self.arm.external_force(), float) - self.finger_force_w())), "the arm"

    # ============================================================ 2. cameras (new)
    def _picture(self, cam: str, T_w_cam: np.ndarray, path: Path, n: int, z_min: float) -> dict:
        dev = self.cams[cam]
        shots = [dev.read_rgbd() for _ in range(max(1, int(n)))]
        rgb, depth = np.asarray(shots[-1][0], np.uint8), denoise_depth([np.asarray(d, np.float32) for _, d in shots], z_min)
        K = np.asarray(dev.intrinsics(), float)
        mask = self.self_mask(depth, K, T_w_cam)
        np.savez_compressed(path, rgb=rgb, depth=depth, K=K, T_w_cam=T_w_cam, self_mask=mask)
        return dict(npz=str(path), tcp=self.tcp_w().tolist(), H=int(rgb.shape[0]), W=int(rgb.shape[1]),
                    self_mask_b64=base64.b64encode(np.packbits(mask.ravel())).decode(), self_mask_px=int(mask.sum()))

    def capture_v1(self, tag: str) -> dict:
        """The front camera: colour, depth aligned to it, K, camera pose, and where the robot itself is in the picture."""
        self.front_stamp = time.monotonic()
        out = dict(self._picture("front", self.T_front, self.out_dir / f"obs_{tag}.npz", C.N_DEPTH_FRONT, 0.15), table_z=self.table_z)
        if self.dry_run and self.shadow_log.get("front_npz") is None:
            self.shadow_log["front_npz"] = out["npz"]
        return out

    def wrist_capture(self, tag: str) -> dict:
        q_cam = self._shadow_initial_q if self.dry_run else self.q()
        T = MODEL.fk(q_cam) @ self.T_tcp_wrist
        return dict(self._picture("wrist", T, self.out_dir / f"wrist_{tag}.npz", C.N_DEPTH_WRIST, 0.07), T_w_cam=T.tolist())

    def self_mask(self, depth, Km, T_w_cam, margin_m: float = 0.015, include_cable: bool = True) -> np.ndarray:
        """Pixels whose depth point lies inside, or within margin_m of, the robot's moving parts as they are now (v1)."""
        valid = (depth > 0.05) & np.isfinite(depth)
        mask = np.zeros(valid.shape, bool)
        vy, ux = np.nonzero(valid)
        if not len(vy):
            return mask
        T = np.asarray(T_w_cam, float)
        q_mask = self._shadow_initial_q if self.dry_run else self.q()
        w_mask = self.width_limit if self.dry_run else self.gripper_width()
        F = MODEL.frames(q_mask, open_w=w_mask)

        # Compute union 3D AABB across all self hulls (+ optional cable halo) first to cull ~90% of pixels in 1 pass
        hull_specs = []
        lo_all = np.array([1e9, 1e9, 1e9], dtype=float)
        hi_all = np.array([-1e9, -1e9, -1e9], dtype=float)
        for h in MODEL.self_hulls:
            Rb, pb = F[h["body"]][:3, :3], F[h["body"]][:3, 3]
            cw = Rb @ h["c"] + pb
            has_cable = bool(include_cable) and (h["body"] not in ("F1", "F2"))
            rad_max = h["R"] + (max(margin_m, 0.11) if has_cable else margin_m)
            lo_all = np.minimum(lo_all, cw - rad_max)
            hi_all = np.maximum(hi_all, cw + rad_max)
            hull_specs.append((h, Rb, pb, cw, has_cable))

        z = depth[vy, ux].astype(np.float64, copy=False)
        xc = (ux.astype(np.float64) - float(Km[0][2])) * (z / float(Km[0][0]))
        yc = (vy.astype(np.float64) - float(Km[1][2])) * (z / float(Km[1][1]))
        R_wc, t_wc = T[:3, :3], T[:3, 3]
        px = xc * R_wc[0, 0] + yc * R_wc[0, 1] + z * R_wc[0, 2] + t_wc[0]
        in_x = (px >= lo_all[0]) & (px <= hi_all[0])
        if not np.any(in_x):
            return mask
        sub0 = np.flatnonzero(in_x)
        xc0, yc0, z0 = xc[sub0], yc[sub0], z[sub0]
        py0 = xc0 * R_wc[1, 0] + yc0 * R_wc[1, 1] + z0 * R_wc[1, 2] + t_wc[1]
        pz0 = xc0 * R_wc[2, 0] + yc0 * R_wc[2, 1] + z0 * R_wc[2, 2] + t_wc[2]
        in_yz = (py0 >= lo_all[1]) & (py0 <= hi_all[1]) & (pz0 >= lo_all[2]) & (pz0 <= hi_all[2])
        if not np.any(in_yz):
            return mask
        sub = sub0[in_yz]
        P = np.column_stack([px[sub], py0[in_yz], pz0[in_yz]])
        vy_s, ux_s = vy[sub], ux[sub]
        hit = np.zeros(len(P), dtype=bool)

        for h, Rb, pb, cw, has_cable in hull_specs:
            rad = h["R"] + margin_m
            b_near = (
                (np.abs(P[:, 0] - cw[0]) <= rad)
                & (np.abs(P[:, 1] - cw[1]) <= rad)
                & (np.abs(P[:, 2] - cw[2]) <= rad)
            )
            near0 = np.flatnonzero(b_near)
            if len(near0):
                d = P[near0] - cw
                near = near0[np.einsum("ij,ij->i", d, d) <= rad * rad]
                if len(near):
                    inside = np.max((P[near] - pb) @ (Rb @ h["A"].T) + h["b"], axis=1) <= margin_m
                    hit[near[inside]] = True
            if has_cable:
                rc = h["R"] + 0.11
                b_cab = (
                    (P[:, 2] > 0.065)
                    & (np.abs(P[:, 0] - cw[0]) <= rc)
                    & (np.abs(P[:, 1] - cw[1]) <= rc)
                    & (np.abs(P[:, 2] - cw[2]) <= rc)
                )
                cab0 = np.flatnonzero(b_cab)
                if len(cab0):
                    dc = P[cab0] - cw
                    hi_air = cab0[np.einsum("ij,ij->i", dc, dc) <= rc * rc]
                    if len(hi_air):
                        in_cable = np.max((P[hi_air] - pb) @ (Rb @ h["A"].T) + h["b"], axis=1) <= 0.11
                        hit[hi_air[in_cable]] = True

        mask[vy_s[hit], ux_s[hit]] = True
        return mask

    def _record(self) -> None:
        """Front view left (with live grasp overlay), wrist view right, the beat on top; JPEG in memory."""
        w, h = PANEL
        panels = []
        for c in ("front", "wrist"):
            if c not in self.cams:
                continue
            raw_rgb = np.asarray(self.cams[c].latest_rgb())
            src_h, src_w = raw_rgb.shape[:2]
            p_bgr = cv2.cvtColor(cv2.resize(raw_rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
            self._draw_grasp_overlay(p_bgr, src_w, src_h, which=c)
            panels.append(p_bgr)
        if not panels:
            return
        both = np.ascontiguousarray(np.hstack(panels))
        cv2.rectangle(both, (0, 0), (both.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(both, (self.video_caption or "")[:110], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        self.frames.append(cv2.imencode(".jpg", both, [cv2.IMWRITE_JPEG_QUALITY, 88])[1])

    @staticmethod
    def _video_error(out: Path, count: int, exc: Exception) -> None:
        error = dict(video=out.name, n_frames=count, error=f"{type(exc).__name__}: {exc}")
        try:
            (out.parent / "video_error.json").write_text(json.dumps(error, ensure_ascii=False), encoding="utf-8")
        except OSError:
            print(f"[video] {error}", file=sys.stderr, flush=True)

    @staticmethod
    def _encode_video(out: Path, frames: list) -> None:
        """Own the detached JPEG batch. Never access the session, cameras, or hardware lock."""
        tmp = None
        try:
            import imageio

            with tempfile.NamedTemporaryFile(dir=out.parent, suffix=out.suffix, delete=False) as f:
                tmp = Path(f.name)
            with imageio.get_writer(str(tmp), fps=int(round(1 / DT)), output_params=["-threads", "2"]) as wr:
                for i, jpeg in enumerate(frames):
                    frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
                    if frame is None:
                        raise ValueError(f"Cannot decode frame {i}")
                    wr.append_data(frame[..., ::-1])
                    frames[i] = None  # Release compressed frames progressively, in chronological order.
            if not tmp.stat().st_size:
                raise OSError("Video encoder produced no output")
            tmp.replace(out)
        except Exception as exc:
            SessionReal._video_error(out, len(frames), exc)
        finally:
            frames.clear()
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError as exc:
                    print(f"[video] Could not clean up {tmp}: {exc}", file=sys.stderr, flush=True)

    def _wait_for_video(self, interrupt_file: str | None = None) -> None:
        """Allow one outstanding export. Wait at the episode boundary or after hardware shutdown only."""
        writer = self._video_thread
        if writer is None:
            return
        while writer.is_alive():
            if interrupt_file and Path(interrupt_file).exists():
                raise InterruptedError("Interrupted before the next recording")
            writer.join(timeout=0.05)
        self._video_thread = None

    def save_video(self, filename: str = "video.mp4") -> str:
        out = self.out_dir / filename
        if self._video_output is not None:
            if self._video_output != out:
                raise ValueError("This episode already has a video export")
            return str(out)
        self._video_count = len(self.frames)
        if self.frames:
            self.record_video = False
            frames, self.frames = self.frames, []
            self._video_output = out
            self._video_thread = threading.Thread(
                target=self._encode_video, args=(out, frames), name="episode_video", daemon=False)
            try:
                self._video_thread.start()
            except RuntimeError as exc:
                self._video_thread = None
                self._video_output = None
                self.frames = frames
                self._video_error(out, self._video_count, exc)
                raise
        return str(out)

    # ============================================================ 3. inverse kinematics (UfcaIKC from RobotModel + FK check + Pinocchio fallback)
    @staticmethod
    def _clean_se3(T_in) -> np.ndarray:
        """Project 3x3 rotation block onto exact SO(3) (1e-16) so JSON/float32-rounded matrices pass UfcaIKC's residual check."""
        return RobotModel.clean_se3(T_in)

    def _filter_ufca_solutions(self, Q_u: np.ndarray, q_ref: np.ndarray, T_target: np.ndarray | None = None) -> np.ndarray:
        """Wrap algebraic q_kin solutions from RobotModel->UfcaIKC, enforce limits + 1e-5 FK verification, sort closest to q_ref."""
        if Q_u is None or len(Q_u) == 0:
            return np.zeros((0, 6), dtype=np.float64)
        Q_k = np.asarray(Q_u, dtype=np.float64)
        mid = self._q_mid[None, :]
        Q_w = mid + ((Q_k - mid + math.pi) % (2.0 * math.pi) - math.pi)
        in_lim = ((Q_w >= Q_LO[None, :] - 1.5e-3) & (Q_w <= Q_HI[None, :] + 1.5e-3)).all(axis=1)
        if not in_lim.any():
            return np.zeros((0, 6), dtype=np.float64)
        Q_ok = np.clip(Q_w[in_lim], Q_LO[None, :], Q_HI[None, :])
        Q_ok = Q_ok[((Q_ok >= self.pure.q_lo) & (Q_ok <= self.pure.q_hi)).all(axis=1)]
        if len(Q_ok) == 0:
            return Q_ok
        if T_target is not None:
            T_ref = np.asarray(T_target, dtype=np.float64)
            fk_good = [i for i, x in enumerate(Q_ok) if float(np.max(np.abs(MODEL.fk(x) - T_ref))) <= 1.0e-5]
            if not fk_good:
                return np.zeros((0, 6), dtype=np.float64)
            Q_ok = Q_ok[fk_good]
        order = np.argsort(np.linalg.norm(Q_ok - q_ref[None, :], axis=1))
        return Q_ok[order]

    def solve_ik_all(self, T_target, q_seed=None) -> np.ndarray:
        """Return all valid in-limit, FK-verified 6R IK solutions (sorted closest to q_seed first) via RobotModel->UfcaIKC."""
        T = self._clean_se3(T_target)
        q0 = np.clip(self.q() if q_seed is None else np.asarray(q_seed, dtype=np.float64), Q_LO, Q_HI)
        info: dict = {}
        Q_u = self.ufca.ik(T, info)
        Q_ok = self._filter_ufca_solutions(Q_u, q0, T_target=T)
        if len(Q_ok) == 0 and not info.get("regular", True):
            q_fb, _, _ = self._solve_ik_single(T, q0, max_iters=120, pos_tol=1.5e-3, rot_tol=0.015)
            if q_fb is not None:
                return np.asarray([q_fb], dtype=np.float64)
        return Q_ok

    def _solve_ik_single(self, T_target, q_seed, max_iters=200, pos_tol=1.5e-3, rot_tol=0.015):
        """Official Seeed reBotArm_control_py.kinematics.solve_ik (Pinocchio ReBot_Arm_RS.urdf) fallback for loose/singular tracking."""
        q0 = np.clip(np.asarray(q_seed, float).copy(), Q_LO, Q_HI)
        return self.official.solve_ik(
            [np.asarray(T_target, float)],
            [q0],
            q0,
            max_iters=max(80, int(max_iters)),
            pos_tol=pos_tol,
            rot_tol=rot_tol,
            stop_first=True,
            allow_loose=True,
        )

    def solve_ik(self, T_target, q_seed=None, max_iters=200, pos_tol=1.5e-3, rot_tol=0.015, symmetric_z=False, multi_seed=False):
        """Fast & complete algebraic 6R IK (UfcaIKC, ~39 us) with optional symmetric jaw flip and official Pinocchio fallback."""
        T = self._clean_se3(T_target)
        q0 = np.clip(self.q() if q_seed is None else np.asarray(q_seed, dtype=np.float64), Q_LO, Q_HI)
        Ts = [T, T @ np.diag([-1.0, -1.0, 1.0, 1.0])] if symmetric_z else [T]
        best_q = None
        best_cost = 1e18
        any_irregular = False
        for Tc in Ts:
            info: dict = {}
            Q_u = self.ufca.ik(Tc, info)
            if not info.get("regular", True):
                any_irregular = True
            Q_ok = self._filter_ufca_solutions(Q_u, q0, T_target=Tc)
            if len(Q_ok):
                q_cand = Q_ok[0]
                cost = float(np.linalg.norm(q_cand - q0))
                if cost < best_cost:
                    best_cost = cost
                    best_q = q_cand
        if best_q is not None:
            T_fk = MODEL.fk(best_q)
            pe = float(np.linalg.norm(T[:3, 3] - T_fk[:3, 3]))
            return best_q, pe, 0.0
        # Fallback to official Pinocchio only on singular continuum or loose tolerances (> 3 mm)
        if any_irregular or pos_tol > 3.0e-3:
            return self.official.solve_ik(
                Ts,
                [q0],
                q0,
                max_iters=max(80, int(max_iters)),
                pos_tol=pos_tol,
                rot_tol=rot_tol,
                stop_first=True,
                use_retry=bool(multi_seed),
                allow_loose=True,
            )
        return None, 1e9, 1e9

    def track(self, T, q):
        """Algebraic IK branch closest to current q; falls back to official Pinocchio damped-least-squares near boundary."""
        Q_ok = self.solve_ik_all(T, q_seed=q)
        if len(Q_ok):
            for cand in Q_ok:
                if float(np.max(np.abs(cand - q))) < 0.8:
                    return cand
        r, _, _ = self._solve_ik_single(np.asarray(T, float), q, max_iters=80, pos_tol=0.035, rot_tol=0.35)
        return q if r is None else r

    # ============================================================ 4. touch and grip (calibrated torque_ramp_hold + sim fallback)
    def half_gap(self) -> float:
        return 0.5 * self.gripper_width()

    def _regulate(self, tac: dict) -> None:
        if hasattr(self.grip_dev, "in_torque_hold") and self.grip_dev.in_torque_hold():
            # Hardware motor 7 is already regulating calibrated hold_torque_nm = 1.2 N*m at 500 Hz (kp=0.0, kd=1.2)
            return
        cap = min(self.force_cap, F_RATED)
        f_t = min(self.force_target, cap)
        f_meas = 0.5 * (tac["pad1_n"] + tac["pad2_n"]) if tac["contact_both"] else 0.0
        self._f_int = float(np.clip(self._f_int + 0.35 * (f_t - f_meas), -8.0, 8.0))
        f_cmd = float(np.clip(f_t + self._f_int, 0.0, cap))        # the commanded force never exceeds the cap
        self.set_override(self.half_gap() - f_cmd / float(C.KP_FINGER))

    def feel(self) -> dict:
        t = self.tactile_public()
        return dict(pads_n=[round(t["pad1_n"], 1), round(t["pad2_n"], 1)], shear_n=round(t["pad1_t"] + t["pad2_t"], 1),
                    load_n=round(t["load_up_n"], 2), width_mm=round(t["width_mm"], 1), both=t["contact_both"])

    def squeeze(self, f_target: float, f_cap: float) -> dict:
        """Close until both pads touch, then hold. Uses calibrated torque_ramp_hold (1.0 -> 1.2 N*m, kp=0, kd=1.2) on hardware."""
        if self._interrupted():
            return dict(ok=False, event="interrupted", why="interrupted by Ctrl+C", **self.feel())
        self.force_cap = float(min(f_cap, F_RATED))
        if self.dry_run:
            T_con = self.tcp_w()
            pre_w = float(self._shadow_w)
            obj_pts = self.shadow_log.get("obj_pts_w")
            if obj_pts is not None and len(obj_pts) >= 5:
                pts = np.asarray(obj_pts, dtype=np.float64)
                local = (pts - T_con[:3, 3]) @ T_con[:3, :3]
                near = local[
                    (np.abs(local[:, 0]) <= 0.5 * pre_w + 0.004)
                    & (np.abs(local[:, 1]) < 0.03)
                    & (local[:, 2] > -0.045)
                    & (local[:, 2] < 0.03)
                ]
                src = near if len(near) >= 5 else local
                span = float(np.percentile(src[:, 0], 95) - np.percentile(src[:, 0], 5))
                closed_w = float(np.clip(span, 0.012, max(0.015, pre_w - 0.004)))
            else:
                closed_w = max(0.025, 0.65 * pre_w)
            self._shadow_w = closed_w
            self._shadow_holding = True
            self._shadow_pad_n = float(min(f_target, self.force_cap))
            self._shadow_load_n = 1.5
            self.force_target, self._f_int = self._shadow_pad_n, 0.0
            self.max_pad_force = max(self.max_pad_force, self._shadow_pad_n)
            self.shadow_log["grasp_executed"] = dict(
                T_grasp=T_con.tolist(),
                q_grasp=self._shadow_q.tolist(),
                pre_open_w_m=round(pre_w, 4),
                closed_w_m=round(closed_w, 4),
                f_target_n=self._shadow_pad_n,
            )
            self._render_shadow()
            return dict(ok=True, why="", **self.feel())
        if hasattr(self.grip_dev, "start_torque_hold"):
            with self.hw:
                self.half_cmd = None
                self.grip_dev.start_torque_hold()
            settle_s = float(getattr(C, "GRIPPER_SETTLE_S", 0.15))
            vel_settle = max(0.06, float(getattr(C, "GRIPPER_SETTLE_VEL_RAD_S", 0.02)) * 3.0)
            contact_since: float | None = None
            contact_gap_lo: float | None = None
            contact_gap_hi: float | None = None
            deadline = time.monotonic() + 7.5
            while time.monotonic() < deadline:
                if self._interrupted():
                    return dict(ok=False, event="interrupted", why="interrupted by Ctrl+C", **self.feel())
                time.sleep(DT)
                self._tick_t = time.monotonic()
                if self.record_video:
                    self._record()
                self._after_step()
                st = self.grip_dev.status()
                if st["empty_closed"] and st["elapsed_s"] >= 0.35:
                    self.force_target = None
                    return dict(ok=False, why="the fingers closed and the two pads never both touched something", **self.feel())
                gap_now = float(st.get("gap_m", 0.0))
                vel_now = abs(float(st.get("vel_rad_s", 0.0)))
                if st["in_contact"] and vel_now <= vel_settle:
                    if contact_since is None:
                        contact_since = time.monotonic()
                        contact_gap_lo = contact_gap_hi = gap_now
                    else:
                        contact_gap_lo = min(contact_gap_lo, gap_now)
                        contact_gap_hi = max(contact_gap_hi, gap_now)
                        if contact_gap_hi - contact_gap_lo > 0.0015:
                            contact_since = time.monotonic()
                            contact_gap_lo = contact_gap_hi = gap_now
                        elif time.monotonic() - contact_since >= settle_s:
                            break
                else:
                    contact_since = None
                    contact_gap_lo = contact_gap_hi = None
            else:
                st_end = self.grip_dev.status()
                if (
                    st_end["empty_closed"]
                    or not st_end["in_contact"]
                    or abs(float(st_end.get("vel_rad_s", 0.0))) > vel_settle
                ):
                    self.force_target = None
                    return dict(ok=False, why="the fingers closed and the two pads never both touched something", **self.feel())
            self.force_target, self._f_int = float(min(f_target, self.force_cap)), 0.0
            for _ in range(4):
                time.sleep(DT)
                self._tick_t = time.monotonic()
                if self.record_video:
                    self._record()
                self._after_step()
            s = self.feel()
            return dict(ok=bool(s["both"]), why="" if s["both"] else "touched, then lost while the force was built up", **s)

        q, h = self.q(), self.half_gap()
        for _ in range(60):
            h = max(h - min(0.003, C.FINGER_SPEED_MAX * DT), HALF_MIN - 0.004)
            self.set_override(h)
            self._step_ctrl(q, self.grip_cmd)
            if self.tactile()["contact_both"]:
                break
        else:
            self.force_target = None
            return dict(ok=False, why="the fingers closed and the two pads never both touched something", **self.feel())
        self.force_target, self._f_int = float(min(f_target, self.force_cap)), 0.0
        for _ in range(24):
            self._step_ctrl(q, self.grip_cmd)
        s = self.feel()
        return dict(ok=bool(s["both"]), why="" if s["both"] else "touched, then lost while the force was built up", **s)

    def open_gripper(self, width_m: float, seconds: float = 0.4) -> dict:
        """Position jaws with calibrated MIN_JERK (kp=50.0, kd=4.0, max_speed=2.0 rad/s, max_accel=4.0 rad/s^2) on hardware."""
        if self.dry_run:
            self.force_target = None
            self.monitor = None
            self.half_cmd = None
            self._shadow_holding = False
            self._shadow_pad_n = 0.0
            self._shadow_load_n = 0.0
            self._shadow_tip_n = 0.0
            self._shadow_w = float(np.clip(width_m, 2 * HALF_MIN, self.width_limit))
            return self.tactile_public()
        if hasattr(self.grip_dev, "set_position_gap"):
            with self.hw:
                self.force_target = None
                self.monitor = None
                self.half_cmd = None
                dur = float(self.grip_dev.set_position_gap(float(width_m)))
            wait_s = max(float(seconds), dur + 0.12)
            n = max(2, int(math.ceil(wait_s / DT)))
            for _ in range(n):
                if self._interrupted():
                    break
                time.sleep(DT)
                self._tick_t = time.monotonic()
                if self.record_video:
                    self._record()
                self._after_step()
            return self.tactile_public()

        half = float(np.clip(0.5 * width_m, HALF_MIN, HALF_MAX))
        n = max(4, int(round(seconds * 20)), int(math.ceil(abs(half - self.half_gap()) / (C.FINGER_SPEED_MAX * DT))))
        with self.hw:                                        # at once, or the holding thread could close the hand again
            self.force_target = None
            self.monitor = None
            self.set_override(half)
        q = self.q()
        for _ in range(n):
            self._step_ctrl(q, self.grip_cmd)
        return self.tactile_public()

    # ============================================================ 5. blocked arm (disabled by default: no torque-abort trips)
    def _arm_reset(self) -> None:
        """Start of a motion: a contact already present (e.g. after a push) may be backed out of, not pressed into."""
        self.arm_base = self.arm_contact()[0]
        self.arm_peak = (0.0, "")

    def _arm_blocked(self) -> bool:
        if not bool(getattr(C, "ARM_BLOCK_ENABLED", False)):
            return False
        return self.arm_peak[0] > max(ARM_BLOCK_N, self.arm_base + 5.0)

    def _blocked_result(self, what: str, peak: tuple | None = None, **extra) -> dict:
        f, link = peak or self.arm_peak
        q = self.q()
        if hasattr(self.arm, "stop_trajectory_and_hold"):
            self.arm.stop_trajectory_and_hold()
            self.q_cmd = self.q_target = self.q()
        else:
            for _ in range(6):                               # stop where the arm is; do not keep pressing
                with self.hw:
                    self.q_cmd = q
                    self._send(q)
                self._wait_period()
        return dict(ok=False, event="stuck", detail=f"the arm is blocked {what} ({f:.0f} N on {link})",
                    arm_contact_n=round(f, 1), arm_link=link, **extra)

    # ============================================================ 6. motion (official Seeed RebotArmEndPose trajectories)
    def _interrupted(self) -> bool:
        return bool(self._interrupt_file is not None and self._interrupt_file.exists())

    def _aborted(self) -> bool:
        return bool(self.monitor and self.monitor.get("slipped"))

    def motor_faults(self) -> list[dict]:
        arm = getattr(self, "arm", None)
        if self.dry_run or arm is None or not hasattr(arm, "motor_faults"):
            return []
        try:
            return list(arm.motor_faults() or [])
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _format_motor_faults(faults: list[dict]) -> str:
        return ", ".join(
            f"J{int(f.get('joint', 0))}(fault={f.get('fault_code', 0)}, raw=0x{int(f.get('fault_raw', 0)):08X}: {f.get('detail', '')})"
            for f in faults
        )

    def _run_official_traj(self, q_traj: np.ndarray, dt_s: float, stop_force_n: float | None = None,
                           phase: str | None = None, ignore_interrupt: bool = False) -> tuple[str, float | None]:
        """Execute an official 100 Hz (dt=0.01s) trajectory via 500 Hz hardware streaming (or shadow virtual advance in dry_run)."""
        if not ignore_interrupt and self._interrupted():
            if hasattr(self.arm, "stop_trajectory_and_hold"):
                self.arm.stop_trajectory_and_hold()
            self.q_cmd = self.q_target = self.q()
            return "interrupted", None
        faults0 = self.motor_faults()
        if faults0:
            if hasattr(self.arm, "stop_trajectory_and_hold"):
                self.arm.stop_trajectory_and_hold()
            self.q_cmd = self.q_target = self.q()
            self._live_phase = f"电机硬件故障: {self._format_motor_faults(faults0)}"
            return "fault", None
        q_goal = np.clip(np.asarray(q_traj[-1], float), Q_LO, Q_HI)
        if self.dry_run:
            ph = phase or self._shadow_phase
            if not ph:
                ph = "4_transport" if self._shadow_holding else ("7_retract" if self.shadow_log.get("grasp_executed") else "1_approach")
            self._shadow_phase = None
            self.shadow_log["segments"].append(dict(
                phase=ph,
                n_samples=int(len(q_traj)),
                dt_s=float(dt_s),
                duration_s=round(max(0.0, (len(q_traj) - 1) * float(dt_s)), 3),
                q_start=np.asarray(q_traj[0], float).tolist(),
                q_end=q_goal.tolist(),
                tcp_path=[MODEL.fk(q).tolist() for q in q_traj],
            ))
            self._shadow_q = q_goal.copy()
            self.q_cmd = self.q_target = q_goal.copy()
            self._render_shadow()
            return "done", None
        _PHASE_ZH = {
            "0_startup_zero": "启动平稳回零位",
            "1_approach": "接近预抓取位",
            "2_grasp_entry": "垂直下降进入抓取位",
            "3_lift_off": "夹持垂直抬起",
            "4_transport": "搬运至目标上方",
            "4_carry_photo": "持物回拍照位复核",
            "5_place_down": "下降放置落座",
            "6_leave": "松开夹爪安全退出",
            "7_retract": "平稳退回拍照零位",
        }
        ph_tag = phase or self._shadow_phase or ""
        if ph_tag:
            self._live_phase = _PHASE_ZH.get(ph_tag, ph_tag)
        if hasattr(self.arm, "start_trajectory"):
            with self.hw:
                self.arm.start_trajectory(q_traj, dt_s)
            stopped_force = None
            while not self.arm.trajectory_done():
                if not ignore_interrupt and self._interrupted():
                    self.arm.stop_trajectory_and_hold()
                    self.q_cmd = self.q_target = self.q()
                    return "interrupted", None
                time.sleep(DT)
                self._tick_t = time.monotonic()
                if self.record_video:
                    self._record()
                self._after_step()
                self.q_cmd = self.q()
                if self._aborted():
                    self.arm.stop_trajectory_and_hold()
                    self.q_cmd = self.q_target = self.q()
                    return "slip", None
                if self._arm_blocked():
                    self.arm.stop_trajectory_and_hold()
                    self.q_cmd = self.q_target = self.q()
                    return "blocked", None
                faults_now = self.motor_faults()
                if faults_now:
                    self.arm.stop_trajectory_and_hold()
                    self.q_cmd = self.q_target = self.q()
                    self._live_phase = f"电机硬件故障: {self._format_motor_faults(faults_now)}"
                    return "fault", None
                if stop_force_n is not None and self.tactile()["tip_total_n"] >= stop_force_n:
                    stopped_force = round(self.tactile()["tip_total_n"], 2)
                    self.arm.stop_trajectory_and_hold()
                    self.q_cmd = self.q_target = self.q()
                    return "force", stopped_force
            for _ in range(6):
                if float(np.max(np.abs(self.q() - q_goal))) < 0.005:
                    break
                time.sleep(DT)
                self._tick_t = time.monotonic()
                if self.record_video:
                    self._record()
                self._after_step()
            self.q_cmd = self.q_target = q_goal.copy()
            return "done", stopped_force

        # Stand-in fake_drivers execution along the exact official trajectory points
        stride = max(1, int(round(DT / max(dt_s, 1e-4))))
        idxs = list(range(stride, len(q_traj), stride))
        if not idxs or idxs[-1] != len(q_traj) - 1:
            idxs.append(len(q_traj) - 1)
        stopped_force = None
        for idx in idxs:
            if not ignore_interrupt and self._interrupted():
                return "interrupted", None
            self._step_ctrl(q_traj[idx], self.grip_cmd)
            if self._aborted():
                return "slip", None
            if self._arm_blocked():
                return "blocked", None
            if stop_force_n is not None and self.tactile()["tip_total_n"] >= stop_force_n:
                stopped_force = round(self.tactile()["tip_total_n"], 2)
                return "force", stopped_force
        for _ in range(15):
            self._step_ctrl(q_goal, self.grip_cmd)
            if self._arm_blocked():
                return "blocked", None
            if float(np.max(np.abs(self.q() - q_goal))) < 0.005:
                break
        return "done", stopped_force

    def _arm_guard_pts_w(self, q_now: np.ndarray) -> np.ndarray:
        """Fast 3D sample points on current robot wrist, housing, and fingers so moving hand is masked out of live tracking."""
        T_tcp = MODEL.fk(q_now)
        p0 = T_tcp[:3, 3]
        R = T_tcp[:3, :3]
        local_offsets = np.array(
            [
                [0.0, 0.0, 0.01],
                [0.0, 0.0, -0.04],
                [0.0, 0.0, -0.09],
                [0.0, 0.0, -0.15],
                [0.0, -0.05, -0.08],
                [0.0, 0.05, -0.08],
                [0.04, 0.0, -0.02],
                [-0.04, 0.0, -0.02],
                [0.04, 0.0, -0.08],
                [-0.04, 0.0, -0.08],
            ],
            dtype=np.float64,
        )
        return (local_offsets @ R.T) + p0[None, :]

    def _tracking_revision(
        self,
        update,
        previous,
        payload,
        tree,
        *,
        expires: float | None = None,
        from_rest_q_mot: np.ndarray | None = None,
        dt_s: float = 0.01,
    ):
        """Work on immutable observations. Publishing to the drive belongs to the control thread."""
        from tracking_motion import revise, revise_from_rest, warp, collision_free

        pose = np.asarray(update["T_w_obj"], float)
        T_w_obj_0 = np.asarray(payload["T_w_obj_0"], float)
        if abs(float(pose[2, 3]) - float(T_w_obj_0[2, 3])) > 0.055:
            raise ValueError("tracked object height jumped unexpectedly")
        delta = pose @ np.linalg.inv(T_w_obj_0)
        local = payload["local_grasps"][0]
        tc_base = pose @ np.asarray(local["T_local"], float)
        width = float(local["open_w"])
        back_m = float(payload["back_m"])
        points = warp(payload["local_pts"], pose)
        target = self.env_tree(points.tolist())
        q_ref_mot = from_rest_q_mot if from_rest_q_mot is not None else previous[0][-1]
        q_ref = (np.asarray(q_ref_mot, float) - np.asarray(C.MOTOR_ZERO_RAD)) * np.asarray(C.KIN_SIGN)

        # Evaluate nominal pose first; only test 180-deg symmetric jaw flip if nominal has no
        # continuous IK branch or crosses the J6 +/-180 deg seam (prevents ~300 deg wrist jumps).
        best_pair = None
        for flip in (False, True):
            tc_cand = tc_base.copy()
            if flip:
                tc_cand[:3, :3] = tc_cand[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
            if float(-tc_cand[2, 1]) < -0.08:
                continue
            tp_cand = tc_cand.copy()
            tp_cand[:3, 3] -= back_m * tc_cand[:3, 2]
            pre_sols = self.solve_ik_all(tp_cand, q_seed=q_ref)
            if not len(pre_sols):
                continue
            qp_cand = pre_sols[0]
            max_dq = float(np.max(np.abs(qp_cand - q_ref)))
            j6_dq = abs(float(qp_cand[5] - q_ref[5]))
            if max_dq > 1.35 or j6_dq > 2.2:
                continue
            cost = float(np.linalg.norm(qp_cand - q_ref)) + (0.02 if flip else 0.0)
            if best_pair is None or cost < best_pair[0]:
                best_pair = (cost, tc_cand, tp_cand, qp_cand)
            if not flip and max_dq <= 0.70 and j6_dq <= 1.2:
                break
        if best_pair is None:
            raise ValueError("tracked pre-grasp unreachable on continuous IK branch")
        _, tc, tp, qp = best_pair
        contact = self.solve_ik_all(tc, q_seed=qp)
        if not len(contact) or np.max(np.abs(contact[0] - qp)) > 1.6:
            raise ValueError("tracked contact unreachable on this branch")
        qc = contact[0]
        if self.pure.segment_collision_mm(qp, qc, open_w=width, env_tree=tree, check_fingers=True,
                                           step_rad=0.04, early_stop_mm=COL_MM) > COL_MM:
            raise ValueError("tracked entry intersects a protected surface")
        if self.links_vs_mm(qc, target, width) > COL_MM:
            raise ValueError("tracked contact intersects the arm")
        goal = payload.get("place")
        if goal:
            end_local = tc[:3, :3].T @ delta[:3, :3] @ np.asarray(goal["end_w"])
            place_budget = min(0.045, 0.5 * float(getattr(C, "TRACK_COMMIT_LEAD_S", 0.10)))
            goals, _ = self.goals(tc[:3, :3], self.held_pts(points, tc), dict(goal, end_local=end_local),
                                  tree, qp, n_want=1, t_max=place_budget)
            if not goals:
                raise ValueError("tracked grasp cannot reach the requested placement")
        if payload.get("traj") and self.share(qc, tc, payload["traj"], width, tree) < 0.999:
            raise ValueError("tracked grasp would truncate the requested motion")

        # Keep revised trajectory below a conservative overhead ceiling so tracking can never lift skyward
        z_start_ref = float(MODEL.fk(q_ref)[2, 3])
        z_ceiling = max(z_start_ref, float(tp[2, 3]), 0.26) + 0.10

        def _safe_check(q_arr, sample_padding=0.0):
            if not collision_free(self, q_arr, width, tree, target, COL_MM, sample_padding=sample_padding):
                return False
            stride = max(1, len(q_arr) // 16)
            for qk in q_arr[::stride]:
                if float(MODEL.fk(qk)[2, 3]) > z_ceiling:
                    return False
            return True

        if from_rest_q_mot is not None:
            revision = revise_from_rest(
                from_rest_q_mot,
                qp,
                C,
                _safe_check,
                dt=dt_s,
                expires=expires,
            )
        else:
            revision = revise(
                previous,
                qp,
                C,
                _safe_check,
                expires=expires,
            )
        return revision, tc, qp, delta

    def _arm_occludes_target(
        self,
        q_arm,
        target_xyz: np.ndarray,
        obj_radius_m: float,
        T_wc: np.ndarray,
    ) -> bool:
        """True when the approaching arm/gripper enters close 3D proximity or its projected 2D hulls cross the object in camera view."""
        q_arr = np.asarray(q_arm, dtype=np.float64)
        if q_arr.shape != (6,) or not np.isfinite(q_arr).all():
            return False
        F = MODEL.frames(q_arr, open_w=float(getattr(self, "width_limit", 2 * HALF_MAX)))
        tcp_p = F["G"][:3, 3]
        tgt = np.asarray(target_xyz, dtype=np.float64)
        # Inside 10.5 cm of contact TCP, the gripper fingers & cast shadows directly cover the object;
        # farther out, exact 2D hull projection below catches any camera sightline overlap.
        if float(np.linalg.norm(tcp_p - tgt)) <= 0.105:
            return True
        T = np.asarray(T_wc, dtype=np.float64)
        R_wc, p_cam = T[:3, :3], T[:3, 3]
        obj_c = (tgt - p_cam) @ R_wc
        z_o = float(obj_c[2])
        if z_o < 0.08:
            return False
        r_obj = float(max(0.025, obj_radius_m))
        u_o, v_o = float(obj_c[0]) / z_o, float(obj_c[1]) / z_o
        # Tight angular half-box around the object (object radius + 22 mm shadow/edge margin)
        pad_o = (r_obj + 0.022) / z_o
        for h in MODEL.self_hulls:
            Fb = F[h["body"]]
            Vw = h["V"] @ Fb[:3, :3].T + Fb[:3, 3]
            Vc = (Vw - p_cam) @ R_wc
            z_min = float(Vc[:, 2].min())
            z_max = float(Vc[:, 2].max())
            if z_max <= 0.08 or z_min >= z_o + r_obj + 0.03:
                continue
            pos = Vc[Vc[:, 2] > 0.08]
            uv = pos[:, :2] / pos[:, 2:3]
            pad_h = 0.020 / max(z_min, 0.10)
            if (
                float(uv[:, 0].min()) - pad_h <= u_o + pad_o
                and float(uv[:, 0].max()) + pad_h >= u_o - pad_o
                and float(uv[:, 1].min()) - pad_h <= v_o + pad_o
                and float(uv[:, 1].max()) + pad_h >= v_o - pad_o
            ):
                return True
        return False

    def dynamic_grasp_approach(
        self,
        path: list,
        approach_seconds: float,
        T_con,
        entry_seconds: float = 0.6,
        stop_force_n: float | None = 8.0,
        track_payload: dict | None = None,
        env_pts_w=None,
    ) -> dict:
        """Execute approach + grasp entry while tracking the object from fresh D435i frames during the approach."""
        T_con_active = np.asarray(T_con, dtype=np.float64).copy()
        can_live_track = (
            not self.dry_run
            and self._hardware_live
            and bool(getattr(C, "DYNAMIC_TRACK_GRASP", True))
            and track_payload is not None
            and hasattr(self.arm, "install_revision")
            and hasattr(self.cams.get("front"), "latest_rgbd_with_seq")
        )
        if not can_live_track:
            r1 = self.exec_path(path, approach_seconds)
            if not r1.get("ok", True):
                return r1
            r2 = self.move_linear(T_con_active, seconds=entry_seconds, stop_force_n=stop_force_n)
            return dict(r2, T_con_final=T_con_active.tolist(), track_updates=0, track_events=[])

        tracker = RealtimeRGBDObjectTracker(
            track_payload,
            self.cams["front"].intrinsics(),
            np.asarray(C.T_BASE_FRONT, dtype=np.float64),
            self.table_z,
            getattr(C, "SAM_ROI", None),
        )
        tracker.search_win_px = int(getattr(C, "TRACK_SEARCH_WIN_PX", 240))
        if getattr(tracker, "reference_error", None):
            return dict(ok=False, event="reobserve", detail=tracker.reference_error,
                        track_updates=0, track_events=[], review_required=True)
        env_tree = self.env_tree(env_pts_w) if env_pts_w else None
        from tracking_motion import collision_free
        object_delta = np.eye(4)
        track_events: list[dict] = []

        qs = [np.clip(np.asarray(q, float), Q_LO, Q_HI) for q in path]
        if len(qs) == 1:
            qs = [self.q(), qs[0]]
        self._arm_reset()
        self._live_phase = "接近预抓取位（异步视觉追踪）"
        self._live_track_msg = ""
        q_traj, dt_s = self.official.plan_joint_waypoints_traj(
            qs, duration_s=max(0.25, float(approach_seconds) / SPEED_SCALE), max_joint_vel=C.JOINT_SPEED_MAX
        )
        q_goal = q_traj[-1].copy()
        started = time.monotonic()
        last_frame, frames, pending = -1, 0, None
        last_record = started
        last_received = last_registered = started
        camera = self.cams["front"]
        frame_period = 1.0 / float(C.FRONT["fps"])
        max_age = float(getattr(C, "TRACK_MAX_FRAME_AGE_S", 0.22))
        reg_grace_s = float(getattr(C, "TRACK_HAND_OCCLUSION_GRACE_S", max(max_age, 0.75)))
        follow_pos_m = float(getattr(C, "TRACK_FOLLOW_POS_THRESH_M", 0.010))
        follow_yaw_deg = float(getattr(C, "TRACK_FOLLOW_YAW_THRESH_DEG", 8.5))
        follow_max_m = float(getattr(C, "TRACK_FOLLOW_MAX_STEP_M", 0.18))
        follow_max_deg = float(getattr(C, "TRACK_FOLLOW_MAX_STEP_DEG", 75.0))
        follow_conf_m = float(getattr(C, "TRACK_FOLLOW_CONFIRM_POS_M", 0.016))
        follow_conf_deg = float(getattr(C, "TRACK_FOLLOW_CONFIRM_YAW_DEG", 9.0))

        def statistics():
            duration = time.monotonic() - started
            return dict(frames=frames, seconds=round(duration, 4),
                        observed_hz=round(frames/max(duration, 1e-6), 2),
                        corrections_hz=round(len(track_events)/max(duration, 1e-6), 2),
                        valid_observations=tracker.valid_observations,
                        last_valid_frame_id=tracker.last_valid_frame_id, misses=dict(tracker.miss_counts))

        def stop(reason, event="reobserve"):
            self.arm.stop_trajectory_and_hold()
            self.q_cmd = self.q_target = self.q()
            # Only unexpected physical/hardware/reference faults require manual physical review.
            # An empty-hand mid-air reobserve (e.g. object jumped >5 cm before contact) can safely retract & replan.
            need_review = event != "reobserve"
            return dict(ok=False, event=event, detail=reason, track_events=track_events,
                        review_required=need_review, track_stats=statistics())

        def propose(snap, guard):
            rgb, depth, seq, stamp = snap
            update = tracker.update(
                rgb,
                depth,
                arm_guard_pts_w=guard,
                frame_id=seq,
                pos_thresh_m=follow_pos_m,
                yaw_thresh_deg=follow_yaw_deg,
                max_step_m=follow_max_m,
                max_step_deg=follow_max_deg,
                confirm_pos_m=follow_conf_m,
                confirm_yaw_deg=follow_conf_deg,
            )
            if tracker.needs_reobserve:
                raise ValueError("discontinuous object motion, fresh observation required")
            if update is None:
                return None
            previous = self.arm.snapshot_trajectory()
            lead_s = float(getattr(C, "TRACK_COMMIT_LEAD_S", 0.10))
            if previous is None:
                # Approach just finished as object moved: plan a fresh C2 chase from current rest q
                q_now_mot = (np.asarray(self.q(), float) / np.asarray(C.KIN_SIGN)) + np.asarray(C.MOTOR_ZERO_RAD)
                try:
                    rev, tc, qp, delta = self._tracking_revision(
                        update, None, track_payload, env_tree, expires=stamp + max_age,
                        from_rest_q_mot=q_now_mot, dt_s=dt_s,
                    )
                    return stamp, update, (rev, tc, qp, delta, True)
                except ValueError:
                    raise ValueError("object moved at the end of approach")
            old_arr, old_dt, old_t0 = previous
            est_start = max(0, math.ceil((time.perf_counter() - old_t0 + lead_s) / max(float(old_dt), 1e-6)))
            if est_start >= len(old_arr) - 1:
                q_end_mot = np.asarray(old_arr[-1], float)
                rev, tc, qp, delta = self._tracking_revision(
                    update, None, track_payload, env_tree, expires=stamp + max_age,
                    from_rest_q_mot=q_end_mot, dt_s=dt_s,
                )
                return stamp, update, (rev, tc, qp, delta, True)
            try:
                rev, tc, qp, delta = self._tracking_revision(update, previous, track_payload, env_tree, expires=stamp + max_age)
                return stamp, update, (rev, tc, qp, delta, False)
            except ValueError as exc:
                if "already ending" in str(exc):
                    q_end_mot = np.asarray(old_arr[-1], float)
                    rev, tc, qp, delta = self._tracking_revision(
                        update, None, track_payload, env_tree, expires=stamp + max_age,
                        from_rest_q_mot=q_end_mot, dt_s=dt_s,
                    )
                    return stamp, update, (rev, tc, qp, delta, True)
                raise

        T_wc_front = np.asarray(getattr(self, "T_front", C.T_BASE_FRONT), dtype=np.float64)
        obj_rad_track = 0.5 * float(track_payload.get("L_long", 0.06))
        paused_by_self_occlusion = False
        occlusion_since: float | None = None
        last_obj_speed_m_s = 0.0
        last_update_mono: float | None = None
        pending_q_now = None
        # Ensure live operator feed displays active grasp pose + width throughout approach
        try:
            ov_cur = getattr(self, "_grasp_overlay", None)
            ov_w = float((track_payload.get("local_grasps") or [{}])[0].get("open_w", 0.06))
            ov_back = float(track_payload.get("back_m", 0.08))
            Tp_ov = T_con_active.copy()
            Tp_ov[:3, 3] -= ov_back * Tp_ov[:3, 2]
            self.set_grasp_overlay(
                T_con=T_con_active,
                T_pre=Tp_ov,
                open_w=ov_w,
                label=(ov_cur or {}).get("label", ""),
                kind="grasp",
                tracked=False,
            )
        except Exception:  # noqa: BLE001
            pass
        if self._interrupted():
            return stop("interrupted", "interrupted")
        self.arm.start_trajectory(q_traj, dt_s=dt_s)
        try:
            while pending is not None or not self.arm.trajectory_done():
                if self._interrupted():
                    return stop("interrupted", "interrupted")
                now = time.monotonic()
                if now - last_record >= DT:
                    self._tick_t = last_record = now
                    if self.record_video:
                        self._record()
                    self._after_step()
                    if self._arm_blocked() or self._aborted():
                        return stop("blocked or slipped on tracked approach", "blocked")
                if pending is not None and pending.done():
                    q_chk = self.q()
                    occluded_now = self._arm_occludes_target(q_chk, tracker.T_w_obj_active[:3, 3], obj_rad_track, T_wc_front)
                    if occluded_now:
                        # Discard in-flight tracking result captured as our own gripper crossed the camera sightline.
                        try:
                            pending.result()
                        except Exception:
                            pass
                        pending = None
                        if not paused_by_self_occlusion:
                            occlusion_since = now
                        paused_by_self_occlusion = True
                        tracker.needs_reobserve = False
                        tracker._pending_T = None
                        tracker._proposal = None
                        tracker.consecutive_misses = 0
                    else:
                        proposal = pending.result()
                        pending = None
                        if tracker.last_valid_frame_id == last_frame:
                            last_registered = last_received
                        elif now - last_registered > reg_grace_s:
                            return stop("target registration lost during approach")
                        if proposal is not None:
                            stamp, upd, rev_pack = proposal
                            if len(rev_pack) == 5:
                                revision, tc, qp, delta, is_chase = rev_pack
                            else:
                                revision, tc, qp, delta = rev_pack
                                is_chase = False
                            age = time.monotonic() - stamp
                            if self._interrupted() or age > max_age:
                                tracker.reject(upd)
                                return stop("tracking update expired, reobserve before another approach")
                            if is_chase:
                                # Smoothly cross-fade / start a fresh C2 chase segment when object moved near approach end
                                q_chase_kin = (revision.trajectory[0] - np.asarray(C.MOTOR_ZERO_RAD)) * np.asarray(C.KIN_SIGN)
                                if hasattr(self.arm, "blend_trajectory") and not self.arm.trajectory_done():
                                    self.arm.blend_trajectory(q_chase_kin, dt_s=revision.trajectory[1], blend_s=0.10)
                                else:
                                    self.arm.start_trajectory(q_chase_kin, dt_s=revision.trajectory[1])
                                installed = True
                            else:
                                installed = bool(self.arm.install_revision(revision))
                            if not installed:
                                tracker.reject(upd)
                                return stop("tracking update expired, reobserve before another approach")
                            if not tracker.commit(upd):
                                return stop("tracking state changed before commit")
                            T_con_active, q_goal, object_delta = tc, qp, delta
                            dp_m = float(upd.get("dp_mm", 0.0)) / 1000.0
                            if last_update_mono is not None and (now - last_update_mono) > 0.02:
                                last_obj_speed_m_s = max(last_obj_speed_m_s * 0.5, dp_m / max(now - last_update_mono, 0.05))
                            last_update_mono = now
                            try:
                                ov_cur = getattr(self, "_grasp_overlay", None)
                                ov_w = float((track_payload.get("local_grasps") or [{}])[0].get("open_w", 0.06))
                                ov_back = float(track_payload.get("back_m", 0.08))
                                Tp_ov = T_con_active.copy()
                                Tp_ov[:3, 3] -= ov_back * Tp_ov[:3, 2]
                                self.set_grasp_overlay(
                                    T_con=T_con_active,
                                    T_pre=Tp_ov,
                                    open_w=ov_w,
                                    label=(ov_cur or {}).get("label", ""),
                                    kind="grasp",
                                    tracked=True,
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            ev = {k: upd[k] for k in ("dp_mm", "dyaw_deg", "total_shift_mm", "elapsed_ms", "rmse_mm")}
                            ev.update(frame_seq=last_frame, age_ms=round(age * 1000, 2),
                                      peak_rad_s=round(revision.peak_rad_s, 5), method=getattr(revision, "method", "min_jerk"))
                            track_events.append(ev)
                            self._live_track_msg = f"物体系更新 {len(track_events)} 次 ({getattr(revision, 'method', 'min_jerk')})，帧龄 {age*1000:.0f} ms"
                if pending is None and not self.arm.trajectory_done():
                    q_now = self.q()
                    self.q_cmd = q_now
                    # Decay tracked object speed once the object has stopped moving for >0.25 s
                    if last_update_mono is not None and (now - last_update_mono) > 0.25:
                        last_obj_speed_m_s = 0.0
                    # Pause front-camera tracking once our own arm/gripper enters close proximity or crosses the camera sightline.
                    if self._arm_occludes_target(q_now, tracker.T_w_obj_active[:3, 3], obj_rad_track, T_wc_front):
                        if not paused_by_self_occlusion:
                            occlusion_since = now
                        paused_by_self_occlusion = True
                        # Blind-age budget (from follow.py): only abort if the object was STILL actively moving right as occlusion began
                        if (
                            occlusion_since is not None
                            and last_update_mono is not None
                            and (occlusion_since - last_update_mono) < 0.35
                            and last_obj_speed_m_s > 0.015
                            and last_obj_speed_m_s * (now - occlusion_since) > 0.015
                        ):
                            return stop("moving object occluded too long before contact")
                    elif not paused_by_self_occlusion:
                        snap = camera.latest_rgbd_with_seq()
                        if snap is not None and snap[2] > last_frame and now - snap[3] <= max_age:
                            last_frame, last_received = snap[2], snap[3]
                            frames += 1
                            pending = _TRACKING_POOL.submit(propose, snap, self._arm_guard_pts_w(q_now))
                        elif now - last_received > max_age:
                            return stop("no fresh tracking frame")
                time.sleep(min(dt_s, frame_period / 3))
        except Exception as exc:
            return stop(f"tracking validation failed: {exc}")
        finally:
            if pending is not None:
                # No background result can touch the drive. Drain before reusing the IK context.
                if not pending.cancel():
                    try:
                        pending.exception()
                    except Exception:
                        pass
        stats = statistics()
        if frames and not paused_by_self_occlusion and (
            not tracker.valid_observations or tracker.consecutive_misses or tracker.motion_unconfirmed
        ):
            return stop("target pose unconfirmed at the end of tracking")
        if frames and paused_by_self_occlusion and not tracker.valid_observations:
            return stop("target pose unconfirmed before arm occlusion")
        for _ in range(6):
            if self._interrupted():
                return stop("interrupted", "interrupted")
            if float(np.max(np.abs(self.q() - q_goal))) < 0.005:
                break
            time.sleep(DT)
            self._tick_t = time.monotonic()
            self._after_step()
        err = float(np.max(np.abs(self.q() - q_goal)))
        if not np.isfinite(err) or err >= 0.045:
            return dict(stop("tracked pre-grasp not reached", "not_reached"), err_rad=err)
        self.q_cmd = self.q_target = q_goal.copy()
        entry_guard = None
        if track_events:
            width = track_payload["local_grasps"][0]["open_w"]
            from tracking_motion import warp
            target = self.env_tree(warp(track_payload["local_pts"], tracker.T_w_obj_active).tolist())
            entry_guard = lambda qs: collision_free(self, qs, width, env_tree, target, COL_MM, entering=True)
        r2 = self.move_linear(T_con_active, seconds=entry_seconds, stop_force_n=stop_force_n, path_check=entry_guard)
        return dict(r2, T_con_final=T_con_active.tolist(), track_updates=len(track_events), track_events=track_events,
                    track_stats=stats, object_delta=object_delta.tolist(), err_rad=round(err, 5))

    def exec_path(self, qs: list, seconds: float) -> dict:
        qs = [np.clip(np.asarray(q, float), Q_LO, Q_HI) for q in qs]
        if len(qs) == 1:
            qs = [self.q(), qs[0]]
        self._arm_reset()
        eff_s = max(0.20, float(seconds) / SPEED_SCALE)
        q_traj, dt_s = self.official.plan_joint_waypoints_traj(qs, duration_s=eff_s, max_joint_vel=C.JOINT_SPEED_MAX)
        ph = self._shadow_phase or ("4_transport" if self._shadow_holding else ("7_retract" if self.shadow_log.get("grasp_executed") else "1_approach"))
        status, _ = self._run_official_traj(q_traj, dt_s, phase=ph)
        if status == "interrupted":
            return dict(ok=False, event="interrupted", detail="interrupted by Ctrl+C")
        if status == "slip":
            return dict(ok=False, event="slip", detail="pads lost the object during transport")
        if status == "blocked":
            return self._blocked_result("on the planned path")
        if status == "fault":
            return dict(ok=False, event="motor_fault", detail=f"motor hardware fault: {self._format_motor_faults(self.motor_faults())}")
        err = float(np.max(np.abs(self.q() - qs[-1])))
        if not np.isfinite(err) or err >= 0.045:
            return dict(ok=False, event="not_reached", err_rad=round(err, 5), detail="joint target not reached")
        return dict(ok=True, event=None, err_rad=round(err, 5))

    def move_linear(self, T_goal, seconds: float = 1.0, stop_force_n: float | None = None, *, path_check=None) -> dict:
        T1 = np.asarray(T_goal, float)
        p1 = T1[:3, 3]
        self._arm_reset()
        eff_s = max(0.18, float(seconds) / SPEED_SCALE)
        q_traj, dt_s = self.official.plan_cartesian_traj(self.q(), T1, duration_s=eff_s, max_joint_vel=C.JOINT_SPEED_MAX)
        if path_check is not None and not path_check(q_traj):
            return dict(ok=False, event="blocked", detail="revised Cartesian entry fails collision check")
        ph = self._shadow_phase or ("3_lift_off" if self._shadow_holding else ("6_leave" if self.shadow_log.get("grasp_executed") else "2_grasp_entry"))
        status, stopped = self._run_official_traj(q_traj, dt_s, stop_force_n=stop_force_n, phase=ph)
        if status == "interrupted":
            return dict(ok=False, event="interrupted", detail="interrupted by Ctrl+C")
        if status == "slip":
            return dict(ok=False, event="slip", detail="pads lost the object during a linear move")
        if status == "blocked":
            return self._blocked_result("on a straight move")
        if status == "fault":
            return dict(ok=False, event="motor_fault", detail=f"motor hardware fault: {self._format_motor_faults(self.motor_faults())}")
        err = 1000.0 * float(np.linalg.norm(self.tcp_w()[:3, 3] - p1))
        if status != "force" and (not np.isfinite(err) or err > 14.0):
            return dict(ok=False, event="not_reached", detail="Cartesian position not reached", pos_err_mm=round(err, 1))
        return dict(ok=True, event="force" if status == "force" else None, pos_err_mm=round(err, 1), stopped_force_n=stopped)

    def env_tree(self, env_pts_w, avoid_pts_w=None):
        pts = list(env_pts_w or [])
        if avoid_pts_w:
            A = np.asarray(avoid_pts_w, float)
            offs = np.array([[dx, dy, dz] for dx in (-0.02, 0, 0.02) for dy in (-0.02, 0, 0.02) for dz in (0, 0.03)])
            pts += (A[:, None, :] + offs[None]).reshape(-1, 3).tolist()
        return self.pure._build_env_tree(pts)

    def plan_path(self, q_goal, open_w: float, env_pts_w, held_pts_tcp=None, avoid_pts_w=None,
                  col_tol_mm: float = 6.0) -> dict:
        if not np.all((np.asarray(q_goal) >= self.pure.q_lo) & (np.asarray(q_goal) <= self.pure.q_hi)):
            return dict(ok=False, event="plan_failed", detail="goal outside calibrated joint limits", path=None)
        tree = self.env_tree(env_pts_w, avoid_pts_w)
        h = np.asarray(held_pts_tcp, float) if held_pts_tcp else None
        path, ok = self.pure.plan_rrt_connect(self.q(), np.asarray(q_goal, float), open_w=open_w, env_tree=tree,
                                              held_pts_tcp=h, col_tol_mm=col_tol_mm)
        if not ok:
            return dict(ok=False, event="plan_failed", detail="RRT-Connect found no collision-free path", path=None)
        return dict(ok=True, event=None, path=[np.asarray(q).tolist() for q in path])

    def links_vs_mm(self, q, tree, open_w: float) -> float:
        """Penetration (mm) of the arm links and gripper housing (not the fingers) into the given points."""
        if tree is None:
            return 0.0
        self.pure._fk(np.asarray(q, float), open_w=open_w)
        return float(max(0.0, self.pure.hull_pen_mm(tree, table=False)[0]))

    def collision_part(self, q, open_w, tree, check_fingers=True) -> str:
        return self.pure.collision_part(q, open_w, tree, check_fingers)

    def _roi_occlusion_frac(self) -> float:
        """Fraction of SAM_ROI workspace pixels currently covered by the arm's calibrated self_mask."""
        cam = self.cams.get("front")
        if cam is None:
            return 1.0
        snap = cam.latest_rgbd() if hasattr(cam, "latest_rgbd") else None
        if snap is None:
            try:
                snap = cam.read_rgbd()
            except Exception:  # noqa: BLE001
                return 1.0
        depth = np.asarray(snap[1], dtype=np.float32)
        K = np.asarray(cam.intrinsics(), dtype=np.float64)
        # Downsample 2x for fast (<3 ms) self_mask check
        K2 = K.copy()
        K2[:2] *= 0.5
        d2 = depth[::2, ::2]
        sm = self.self_mask(d2, K2, self.T_front, margin_m=0.025)
        H, W = sm.shape
        roi = getattr(C, "SAM_ROI", None)
        if roi is not None and len(roi) == 4:
            x0, y0, x1, y1 = (int(round(v * 0.5)) for v in roi)
            sub = sm[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
            if sub.size > 0:
                return float(sub.mean())
        return float(sm.mean()) if sm.size else 1.0

    def clear_view(self, env_pts_w, open_w: float = 0.09, max_occlusion: float | None = None) -> dict:
        """Fast inter-beat view clearance: skip full retract_photo when the arm does not occlude the front workspace."""
        max_occ = float(
            getattr(C, "FAST_CLEAR_VIEW_MAX_OCCLUSION", 0.08) if max_occlusion is None else max_occlusion
        )
        if self.dry_run:
            return self.retract_photo(env_pts_w, open_w)
        # Safety gate: never skip full retract if gripper still senses contact.
        tac = self.tactile()
        if tac.get("contact_both") or tac.get("contact_any"):
            r = self.retract_photo(env_pts_w, open_w)
            return dict(r, skipped_retract=False, mode="contact_present_retract")
        if self.gripper_width() < self.width_limit - 0.012:
            self.open_gripper(min(self.width_limit, float(open_w)), seconds=0.35)
        tcp = self.tcp_w()
        occ0 = self._roi_occlusion_frac()
        if float(tcp[2, 3]) >= float(self.table_z) + 0.14 and occ0 <= max_occ:
            return dict(ok=True, skipped_retract=True, mode="already_clear", occlusion=round(occ0, 4))
        # Try a short (~1 s) vertical lift above the workspace before falling back to full Q_PHOTO retract.
        T_up = tcp.copy()
        T_up[2, 3] = max(float(tcp[2, 3]) + 0.08, float(self.table_z) + 0.22)
        q_now = self.q()
        q_up, _, _ = self.solve_ik(T_up, q_seed=q_now, multi_seed=False)
        if q_up is not None and float(np.max(np.abs(q_up - q_now))) <= 1.2:
            tree = self.env_tree(env_pts_w)
            pen = self.pure.segment_collision_mm(q_now, q_up, open_w=min(self.width_limit, open_w), env_tree=tree,
                                                 check_fingers=True, early_stop_mm=COL_MM)
            if np.isfinite(pen) and pen <= COL_MM:
                mv = self.exec_path([q_now, q_up], seconds=1.0)
                if mv.get("ok"):
                    occ1 = self._roi_occlusion_frac()
                    if occ1 <= max_occ:
                        return dict(ok=True, skipped_retract=True, mode="short_lift", occlusion=round(occ1, 4))
        r = self.retract_photo(env_pts_w, open_w)
        return dict(r, skipped_retract=False, mode="full_retract", occlusion=round(occ0, 4))

    def retract_photo(self, env_pts_w, open_w: float = 0.09) -> dict:
        for attempt in range(2):
            pp = self.plan_path(Q_PHOTO, open_w, env_pts_w)
            if not pp["ok"]:
                return dict(ok=False, event="plan_failed", detail="no collision-free retract path to the photo pose")
            self._shadow_phase = "7_retract"
            r = self.exec_path(pp["path"], seconds=max(1.0, 0.5 * len(pp["path"])))
            if r.get("ok") or attempt:
                if r.get("ok") and not self.dry_run and self.gripper_width() < self.width_limit - 0.010:
                    self.open_gripper(self.width_limit, seconds=0.4)
                return r
            T = self.tcp_w()                              # blocked: back out along the tool axis, then re-plan
            T[:3, 3] -= 0.05 * T[:3, 2]
            T[2, 3] += 0.03
            self.move_linear(T, seconds=0.6)
        return r

    # ============================================================ 7. looking with the hand (wrist)
    def wrist_look(self, views: list, env_pts_w: list, tag: str, col_tol_mm: float = 4.0, open_w: float = 0.09) -> dict:
        """views: [{name, eye, look}] in order of preference (world). The first one the arm can reach is taken."""
        if self.dry_run:
            return dict(ok=False, moved=False, why={"dry_run": "shadow dry_run keeps physical arm stationary; planning on live D435i RGB-D"})
        tree, why = self.env_tree(env_pts_w), {}
        for v in views:
            eye, look = np.asarray(v["eye"], float), np.asarray(v["look"], float)
            z = (look - eye) / np.linalg.norm(look - eye)
            up = np.array([1.0, 0.0, 0.0]) if abs(z[2]) > 0.96 else np.array([0.0, 0.0, 1.0])
            x = np.cross(z, up)
            x /= np.linalg.norm(x)
            R = np.column_stack([x, np.cross(z, x), z])
            best = None
            for roll in (0, 180, 90, -90):              # the image may be turned: the wrist joint decides
                T = np.eye(4)
                T[:3, :3] = R @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
                T[:3, 3] = eye
                q, _, _ = self.solve_ik(T @ self.T_wrist_tcp, q_seed=Q_PHOTO, multi_seed=True)
                if q is None:
                    why[v["name"]] = why.get(v["name"], "ik")
                    continue
                col = self.pure.pc_collision_mm(q, open_w=open_w, env_tree=tree, check_fingers=True)
                if col > col_tol_mm:
                    why[v["name"]] = f"collision {col:.0f} mm"
                    continue
                c = float(np.linalg.norm(q - self.q()))
                if best is None or c < best[0]:
                    best = (c, q)
            if best is None:
                continue
            pp = self.plan_path(best[1], open_w, env_pts_w)
            if not pp["ok"]:
                why[v["name"]] = "no path"
                continue
            mv = self.exec_path(pp["path"], seconds=max(1.0, 0.4 * len(pp["path"])))
            if not mv.get("ok"):
                return dict(ok=False, moved=True, why=why | {v["name"]: mv.get("detail")})
            for _ in range(4):
                self._step_ctrl(self.q_target, self.grip_cmd)
            return dict(ok=True, moved=True, name=v["name"], why=why, **self.wrist_capture(tag))
        return dict(ok=False, moved=False, why=why)

    def follow_room(self, pre: np.ndarray, con: np.ndarray, qp: np.ndarray, qc: np.ndarray) -> int:
        """Rank admissible grasps by local continuous IK workspace across 16 planar tabletop shifts (2 cm / 4 cm)."""
        angles = np.arange(8, dtype=np.float64) * (math.pi / 4.0)
        offsets = np.outer([0.02, 0.04], np.ones(8)).reshape(-1, 1) * np.tile(
            np.column_stack([np.cos(angles), np.sin(angles)]), (2, 1)
        )
        feasible = np.ones(len(offsets), dtype=bool)
        for pose, seed in ((pre, qp), (con, qc)):
            base = self._clean_se3(pose)
            seed_arr = np.asarray(seed, dtype=np.float64)
            for idx, dxy in enumerate(offsets):
                if not feasible[idx]:
                    continue
                shifted = base.copy()
                shifted[:2, 3] += dxy
                Q_ok = self.solve_ik_all(shifted, q_seed=seed_arr)
                if len(Q_ok) == 0 or float(np.max(np.abs(Q_ok[0] - seed_arr))) >= 0.55:
                    feasible[idx] = False
        return int(feasible.sum())

    # ============================================================ 8. which contact can be used (v3)
    def reach(self, cands_T, symmetric: bool, open_ws: list, back_m: float, env_pts_w, obj_pts_w, traj: dict | None = None,
              place: dict | None = None, max_out: int = 3, t_max: float = 60.0) -> dict:
        tree, ttree = self.env_tree(env_pts_w), self.pure._build_env_tree(list(obj_pts_w))
        why, full, part, t0 = Counter(), [], [], time.time()
        ptree, where = self.env_tree(place["env_pts_w"]) if place else None, None
        ranking = bool(symmetric and getattr(self, "live", None) is not None and not self.dry_run)
        limit_full = 2 * max_out if ranking else max_out
        for ci, T in enumerate(cands_T):
            if len(full) >= limit_full or time.time() - t0 > t_max:
                why["not tried"] += len(cands_T) - ci
                break
            reason, open_w = None, min(float(open_ws[ci]), self.width_limit)
            cam_reason = ik_reason = col_reason = place_reason = None
            best_flip = None
            q_ref_now = self.q()
            for fl in ((False, True) if symmetric else (False,)):
                Tc_base = np.asarray(T, float).copy()
                if fl:
                    Tc_base[:3, :3] = Tc_base[:3, :3] @ np.diag([-1.0, -1.0, 1.0])
                r_xy_c = float(np.linalg.norm(Tc_base[:2, 3]))
                if r_xy_c > 0.36 and float(Tc_base[2, 2]) < -0.96:
                    rad_c = Tc_base[:2, 3] / r_xy_c
                    pax_c = np.array([-rad_c[1], rad_c[0], 0.0], dtype=np.float64)
                    tilt_degs = (0.0, -12.0, -20.0, -28.0)
                else:
                    pax_c = None
                    tilt_degs = (0.0,)
                for tilt_d in tilt_degs:
                    Tc = Tc_base.copy()
                    if tilt_d != 0.0 and pax_c is not None:
                        Tc[:3, :3] = Rotation.from_rotvec(math.radians(tilt_d) * pax_c).as_matrix() @ Tc_base[:3, :3]
                    # Keep D405 wrist camera (-Y_G bracket direction) on the upper side of the hand so it never flips underneath
                    cam_up = float(-Tc[2, 1])
                    if symmetric and cam_up < -0.08:
                        cam_reason = cam_reason or "wrist camera would face underneath"
                        continue
                    Tp = Tc.copy()
                    Tp[:3, 3] -= back_m * Tc[:3, 2]
                    Q_pre = self.solve_ik_all(Tp, q_seed=q_ref_now)
                    if len(Q_pre) == 0:
                        ik_reason = ik_reason or "the arm has no joint solution"
                        continue
                    qp_ok = qc_ok = None
                    use_open_w = open_w
                    hit = None
                    open_trials = [open_w]
                    # Only try slightly tightened pre-openings when open_w wasn't already clamped at physical width_limit
                    if open_w > 0.058 and float(open_ws[ci]) <= self.width_limit + 1e-4:
                        for dw in (0.006,):
                            cand_w = round(max(0.048, open_w - dw), 4)
                            if cand_w < open_trials[-1] - 0.004:
                                open_trials.append(cand_w)
                    for ow_try in open_trials:
                        for qp in Q_pre:
                            Q_con = self.solve_ik_all(Tc, q_seed=qp)
                            qc = next((q_c for q_c in Q_con if float(np.max(np.abs(q_c - qp))) <= 1.6), None)
                            if qc is None:
                                continue
                            # If using a tightened pre-open width, ensure open fingers still clear the target object itself!
                            if ow_try < open_w - 1e-4:
                                if self.pure.pc_collision_mm(qp, open_w=ow_try, env_tree=ttree, check_fingers=True) > COL_MM:
                                    continue
                                if self.pure.pc_collision_mm(qc, open_w=ow_try, env_tree=ttree, check_fingers=True) > COL_MM + 2.5:
                                    continue
                            branch_hit = None
                            for q, fingers in ((qp, True), (qc, False)):
                                if self.pure.pc_collision_mm(q, open_w=ow_try, env_tree=tree, check_fingers=fingers) > COL_MM:
                                    branch_hit = "the " + self.collision_part(q, ow_try, tree, fingers).replace("cloud:", "").replace(":", " ") + \
                                        " would hit the scene"
                                    break
                                if self.links_vs_mm(q, ttree, ow_try) > COL_MM:
                                    branch_hit = "the arm would run into the object itself"
                                    break
                            if branch_hit is None and self.pure.segment_collision_mm(qp, qc, open_w=ow_try, env_tree=tree, check_fingers=False,
                                                                                     early_stop_mm=COL_MM) > COL_MM:
                                branch_hit = "the straight way in is blocked"
                            if branch_hit is None:
                                qp_ok, qc_ok, use_open_w, hit = qp, qc, ow_try, None
                                break
                            hit = hit or branch_hit
                        if qp_ok is not None:
                            break
                    if qp_ok is None:
                        if hit:
                            col_reason = col_reason or hit
                        else:
                            ik_reason = ik_reason or "the arm has no joint solution"
                        continue
                    qp, qc = qp_ok, qc_ok
                    it = dict(i=ci, T_con=Tc.tolist(), T_pre=Tp.tolist(), q_pre=qp.tolist(), open_w=float(use_open_w), share=1.0)
                    if place is not None:
                        g = self.goals(Tc[:3, :3], self.held_pts(obj_pts_w, Tc),
                                       dict(place, end_local=(Tc[:3, :3].T @ np.asarray(place["end_w"], float)).tolist()),
                                       ptree, qp, n_want=1, t_max=5.0)
                        if not g[0]:
                            where = where or getattr(g[1], "where", None)
                            place_reason = place_reason or ("it could be held there, but not brought to the place: " + (g[1].most_common(1) or [("?", 0)])[0][0])
                            continue
                    if traj is not None:
                        it["share"] = self.share(qc, Tc, traj, open_w, tree)
                    if ranking:
                        it["follow_room"] = self.follow_room(Tp, Tc, qp, qc)
                    travel = float(np.linalg.norm(qp - q_ref_now))
                    if best_flip is None or (-it["share"], -it.get("follow_room", 0), travel) < (
                        -best_flip[0]["share"], -best_flip[0].get("follow_room", 0), best_flip[1]
                    ):
                        best_flip = (it, travel)
                    break
            if best_flip is not None:
                chosen_it = best_flip[0]
                (full if chosen_it["share"] >= 0.999 else part).append(chosen_it)
                reason = None
            else:
                reason = place_reason or col_reason or ik_reason or cam_reason
            if reason:
                why[reason] += 1
        if ranking:
            full.sort(key=lambda item: -item.get("follow_room", 0))
        out = (full + sorted(part, key=lambda x: -x["share"]))[:max_out]
        if self.dry_run:
            self.shadow_log["obj_pts_w"] = list(obj_pts_w) if obj_pts_w is not None else None
            self.shadow_log["candidates"] = [
                dict(T=np.asarray(T, float).tolist(), open_w=float(open_ws[i])) for i, T in enumerate(cands_T[:16])
            ]
            if place is not None:
                self.shadow_log["place_info"] = {k: place[k] for k in ("point", "toward", "enter") if k in place}
            if out:
                self.shadow_log["selected_grasp"] = dict(out[0], open_w=float(open_ws[out[0]["i"]]))
            self._render_shadow()
        return dict(ok=bool(out), selected=out, reasons=dict(why.most_common(6)), n_full=len(full), n_part=len(part), where=where,
                    seconds=round(time.time() - t0, 1))

    def share(self, qc, Tc, traj, open_w, tree, n: int = 8) -> float:
        """Share of the trajectory the arm can follow from this contact."""
        q = np.asarray(qc, float)
        for k in range(1, n + 1):
            q2, _, _ = self.solve_ik(along(Tc, traj, traj["amount"] * k / n), q_seed=q, max_iters=60)
            if q2 is None or float(np.max(np.abs(q2 - q))) > 0.9 or \
                    self.pure.pc_collision_mm(q2, open_w=open_w, env_tree=tree, check_fingers=False) > COL_MM:
                return round((k - 1) / n, 3)
            q = q2
        return 1.0

    # ============================================================ 9. trajectory in contact (v3)
    def follow(self, traj: dict, contact: str, f_max: float, mu: float) -> dict:
        """The setpoint runs ahead of the measured hand only as far as the contact can bear: for pads, while the force along
        the motion stays inside the friction cone and the pads are not forced apart (a turn); for fingertips, below f_max.
        Known fault (2026-12-15): in a turn it can stall, the pads a little over the limit apart and the lead gone to zero."""
        T0, q, line = self.tcp_w(), self.q(), traj["kind"] == "line"
        goal, vmax, cap = float(traj["amount"]), (V_LIN if line else V_ROT), (LEAD_LIN if line else LEAD_ROT)
        if self.dry_run:
            n_steps = 30
            qs = [q.copy()]
            for k_step in range(1, n_steps + 1):
                Tk = along(T0, traj, goal * k_step / n_steps)
                q = self.track(Tk, q)
                actual = MODEL.fk(q)
                offset = np.linalg.norm(actual[:3, 3] - Tk[:3, 3])
                rotation = Rotation.from_matrix(actual[:3, :3].T @ Tk[:3, :3]).magnitude()
                if not (offset <= 0.005 and rotation <= 0.035):
                    raise ValueError("offline follow cannot reach the requested contact trajectory")
                qs.append(q.copy())
            q_arr = np.asarray(qs, float)
            self._run_official_traj(q_arr, DT, phase="4_follow")
            k_unit = 1000.0 if line else 180.0 / math.pi
            sim_f = 2.0 if contact != "pads" else 1.5
            return dict(
                ok=True, stopped="the whole amount was done", unit="mm" if line else "deg",
                moved=round(k_unit * goal, 1), asked=round(k_unit * goal, 1),
                contact_share=1.0, force_max_n=sim_f, force_mean_n=sim_f, limit_share=0.0,
                apart_mm=0.0, grip_n=self.force_target, arm_contact_n=0.0, arm_link="",
                steps=n_steps, feel=self.feel(), steps_log=[],
            )
        ax = unit(traj["d"] if line else traj["axis"])
        tol = 0.002 if line else 0.02
        still = 0.003 if line else 0.015

        def progress() -> float:
            T = self.tcp_w()
            return float((T[:3, 3] - T0[:3, 3]) @ ax) if line else \
                float(Rotation.from_matrix(T[:3, :3] @ T0[:3, :3].T).as_rotvec() @ ax)
        w0, lead, hist, forces, touched, away, stopped, n = float(self.gripper_width()), 0.02 * cap, [0.0], [], 0, 0, "it was still moving slowly when the time ran out", 0
        pushing = at_limit = 0
        apart, trace = 0.0, []                              # trace: step, moved, lead, load, pad forces, pads apart (mm)
        self._arm_reset()
        for n in range(1, int(min(1200, 80 + 10.0 * goal / (vmax * DT))) + 1):
            if self._interrupted():
                if hasattr(self.arm, "stop_trajectory_and_hold"):
                    self.arm.stop_trajectory_and_hold()
                stopped = "interrupted by Ctrl+C"
                break
            act = progress()
            des = min(goal + tol, act + lead)
            Tk, Ta, T = along(T0, traj, des), along(T0, traj, act), self.tcp_w()
            Tk[:3, 3] += 0.65 * (T[:3, 3] - Ta[:3, 3])            # yields sideways: the thing may guide the hand
            q = self.track(Tk, q)
            self._step_ctrl(q, self.grip_cmd)
            t = self.tactile()
            if contact == "pads":
                on = t["contact_both"]
                f = abs(float(self.finger_force_w() @ ax)) if line else t["pad1_t"] + t["pad2_t"]
                load = f / max(W_SLIP * mu * (t["pad1_n"] + t["pad2_n"]), 0.1) if line else 0.0
                spread = 1000.0 * (float(self.gripper_width()) - w0)
                apart, load = max(apart, spread), max(load, spread / 1.0)
                if load > 1.0 and self.force_target is not None and self.force_target < self.force_cap - 1e-6:
                    self.force_target = min(self.force_cap, 1.1 * self.force_target + 0.1)     # hold tighter, as while carrying
            else:
                f = t["tip_total_n"]
                on, load = f > 0.8, f / f_max
            forces.append(f)
            touched += int(on)
            away = 0 if on else away + 1
            hist.append(progress())
            speed = (hist[-1] - hist[-2]) / self.step_s
            at_limit += int(load > 0.9)
            if n % 4 == 1:
                trace.append([n, round(hist[-1], 4), round(lead, 4), round(load, 2), round(t["pad1_n"], 1), round(t["pad2_n"], 1),
                              round(1000.0 * (float(self.gripper_width()) - w0), 2)])
            lead = float(np.clip(lead + 0.03 * cap * float(np.clip(1.0 - max(load, speed / vmax), -4.0, 1.0)), -0.05 * cap, cap))
            if self._arm_blocked():
                stopped = "the arm itself met something"
                break
            if hist[-1] >= goal - tol:
                stopped = "the whole amount was done"
                break
            if touched and away > (4 if contact == "pads" else 15) or not touched and contact == "pads" and away > 4:
                stopped = "the contact was lost"
                break
            pushing = pushing + 1 if lead > 0.9 * cap or load > 0.9 else 0          # as hard as it may, and nothing gives
            if pushing > 40 and hist[-1] - hist[-41] < still and (touched or n > 120):
                stopped = "it did not move any further"
                break
        done = hist[-1]
        k = 1000.0 if line else 180.0 / math.pi
        return dict(ok=True, stopped=stopped, unit="mm" if line else "deg", moved=round(k * done, 1), asked=round(k * goal, 1),
                    contact_share=round(touched / max(1, n), 2), force_max_n=round(max(forces), 1),
                    force_mean_n=round(float(np.mean(forces)), 1), limit_share=round(at_limit / max(1, n), 2),
                    apart_mm=round(apart, 1), grip_n=self.force_target, arm_contact_n=round(self.arm_peak[0], 1),
                    arm_link=self.arm_peak[1], steps=n, feel=self.feel(), steps_log=trace[:150])

    def leave(self, back_m: float = 0.07) -> dict:
        """Open clearly wider than what was held (at least 58 mm) and back out along the tool."""
        self.open_gripper(min(self.width_limit, max(0.058, float(self.gripper_width()) + 0.028)))
        T = self.tcp_w()
        T[:3, 3] -= back_m * T[:3, 2]
        self._shadow_phase = "6_leave"
        r = self.move_linear(T, seconds=0.7)
        return dict(ok=bool(r.get("ok")), detail=r.get("detail"))

    # ============================================================ 10. bring to a point (v3, fix)
    def held_pts(self, obj_pts_w, T) -> np.ndarray:
        T, P = np.asarray(T, float), np.asarray(obj_pts_w, float)
        return (P - T[:3, 3]) @ T[:3, :3]

    def goals(self, R0, h_pts, place, tree, q_seed, n_want: int = 4, t_max: float = 20.0):
        """Poses that put the object over the point with its lowest side just above it, `end` (a direction fixed to the
        object) pointing `toward`; free to turn about that direction, the smallest turn of the hand first."""
        R0, why, t0, out = np.asarray(R0, float), Counter(), time.time(), []
        carry_width = self.gripper_width() if getattr(self, "measured_start", False) else 0.04
        p, toward, enter = (np.asarray(place[k], float) for k in ("point", "toward", "enter"))
        base = rot_between(unit(R0 @ np.asarray(place["end_local"], float)), unit(toward)) @ R0
        Rs_0 = [Rotation.from_rotvec(math.radians(a) * unit(toward)).as_matrix() @ base for a in range(0, 360, 15)]
        Rs_0.sort(key=lambda R: (1 if float(-R[2, 1]) < -0.08 else 0, angle(R @ R0.T)))
        Rs = list(Rs_0)
        # For outer-workspace targets (r_xy > 0.36 m), pure 0-deg vertical tool Z caps out around r_xy=0.395 m when
        # lifting +8..20 cm for vertical entry; adding gentle 12-deg and 22-deg radial outward wrist pitch shifts link6
        # inward toward the shoulder and unlocks clean top-down placement out to r_xy=0.535 m!
        r_xy_p = float(np.linalg.norm(p[:2]))
        if r_xy_p > 0.36 and abs(float(unit(toward)[2])) > 0.85:
            rad_dir = p[:2] / r_xy_p
            pitch_ax = np.array([-rad_dir[1], rad_dir[0], 0.0], dtype=np.float64)
            for tilt_deg in (-12.0, -22.0, -28.0):
                R_tilt = Rotation.from_rotvec(math.radians(tilt_deg) * pitch_ax).as_matrix()
                Rs_t = [R_tilt @ R for R in Rs_0]
                Rs_t.sort(key=lambda R: (1 if float(-R[2, 1]) < -0.08 else 0, angle(R @ R0.T)))
                Rs.extend(Rs_t)
        # Batch-solve all 24 yaw orientations in a single C++ UfcaIKC call (~0.45 ms total!)
        q_ref = np.clip(np.asarray(q_seed, dtype=np.float64), Q_LO, Q_HI)
        Ts_batch = []
        Hs_list = []
        for R in Rs:
            H = h_pts @ R.T
            T = np.eye(4)
            T[:3, :3] = R
            T[:2, 3] = p[:2] - 0.5 * (H[:, :2].min(0) + H[:, :2].max(0))
            T[2, 3] = p[2] - float(H[:, 2].min()) + 0.008
            Ts_batch.append(T)
            Hs_list.append(H)
        Q_batch_u, _ = self.ufca.ik_batch(self._clean_se3(np.stack(Ts_batch, axis=0)))
        ent_u = unit(enter)
        for idx_r, R in enumerate(Rs):
            if len(out) >= n_want or time.time() - t0 > t_max:
                break
            T = Ts_batch[idx_r]
            H = Hs_list[idx_r]
            Q_g_all = self._filter_ufca_solutions(Q_batch_u[idx_r], q_ref)
            if len(Q_g_all) == 0:
                why["the arm has no joint solution"] += 1
                continue
            placed_branch = False
            saw_col = False
            saw_no_way = False
            for qg in Q_g_all:
                if self.pure.pc_collision_mm(qg, open_w=carry_width, env_tree=tree, held_pts_tcp=h_pts, allow_support_z=p[2] + 0.03) > PLACE_MM:
                    saw_col = True
                    if not hasattr(why, "where"):
                        why.where = self.overlap(H + T[:3, 3], tree, p[2] + 0.03)
                    continue
                for b in BACKOFFS:
                    Te = T.copy()
                    Te[:3, 3] -= b * ent_u
                    Q_e_all = self.solve_ik_all(Te, q_seed=qg)
                    qe = next((q_e for q_e in Q_e_all if float(np.max(np.abs(q_e - qg))) <= 1.6), None)
                    if qe is None:
                        continue
                    if self.pure.pc_collision_mm(qe, open_w=carry_width, env_tree=tree, held_pts_tcp=h_pts) > PLACE_MM:
                        continue
                    out.append(dict(T=T.tolist(), T_before=Te.tolist(), q_before=qe.tolist(), back_m=b))
                    placed_branch = True
                    break
                if placed_branch:
                    break
                saw_no_way = True
            if not placed_branch:
                if saw_no_way:
                    why["no free way in along that direction"] += 1
                elif saw_col:
                    why["the hand, the arm or the object would hit something there"] += 1
        return out, why

    def overlap(self, O, tree, z0) -> dict | None:
        """What was seen inside the space (box) the object would take up there: where, from its middle."""
        if tree is None:
            return None
        E = np.asarray(tree.data)
        lo, hi = O.min(0), O.max(0)
        E = E[np.all((E > lo) & (E < hi), axis=1) & (E[:, 2] > z0)]
        if len(E) < 5:
            return None
        return dict(side=(E.mean(0) - 0.5 * (lo + hi)).tolist(), n=len(E))

    def set_down(self, held_pts_tcp, place: dict, env_pts_w, mu: float) -> dict:
        h, tree = np.asarray(held_pts_tcp, float), self.env_tree(env_pts_w)
        gs, why = self.goals(self.tcp_w()[:3, :3], h, place, tree, self.q(), n_want=4, t_max=40.0)
        if not gs:
            return dict(ok=False, holding=True, where=getattr(why, "where", None),
                        why="no pose of the object at that point works: " + "; ".join(f"{k} ({v}x)" for k, v in why.most_common(3)))
        few = h[np.linspace(0, len(h) - 1, min(len(h), 60), dtype=int)].tolist()
        carry_width = self.gripper_width() if getattr(self, "measured_start", False) else 0.04
        for g in gs:
            pp = self.plan_path(g["q_before"], carry_width, env_pts_w, held_pts_tcp=few, col_tol_mm=PLACE_MM)
            if pp["ok"]:
                break
        else:
            return dict(ok=False, holding=True, why="no collision-free path to the place was found")
        self.monitor = dict(mu=mu)
        self._shadow_phase = "4_transport"
        try:
            Tg_ov = np.asarray(g["T"], dtype=np.float64)
            Tp_ov = Tg_ov.copy()
            Tp_ov[:3, 3] += float(g.get("back_m", 0.06)) * np.array([0.0, 0.0, 1.0])
            self.set_grasp_overlay(T_con=Tg_ov, T_pre=Tp_ov, open_w=carry_width, label="place", kind="place")
        except Exception:  # noqa: BLE001
            pass
        r = self.exec_path(pp["path"], seconds=max(1.2, 0.55 * len(pp["path"])))
        if not r.get("ok"):
            ok = self.tactile()["contact_both"]
            self.monitor = None
            return dict(ok=False, holding=bool(ok), why=r.get("detail") or "stopped on the way", feel=self.feel(),
                        transport=r, review_required=True)
        transport = r
        r = self.ease_in(np.asarray(g["T"]))
        r["transport"] = transport
        self.monitor = None
        T, G = self.tcp_w(), np.asarray(g["T"])
        r.update(off_mm=round(1000 * float(np.linalg.norm((T - G)[:2, 3])), 1), lowered_mm=round(1000 * float((G - T)[2, 3]), 1),
                 back_m=g["back_m"], feel=self.feel())
        if not r.get("ok"):
            r["review_required"] = True
        return r

    def weigh(self, n: int = 12) -> float:
        """Vertical load on the pads, the hand at rest (median: single readings of the contact solver jump)."""
        if self.dry_run:
            return float(self._shadow_load_n)
        out = []
        for _ in range(n):
            self._step_ctrl(self.q_target, self.grip_cmd)
            out.append(float(self.tactile()["load_up_n"]))
        return float(np.median(out[n // 3:]))

    def _weigh_stats(self, n: int = 12) -> tuple[float, float]:
        if self.dry_run:
            return float(self._shadow_load_n), 0.02
        out = []
        for _ in range(n):
            self._step_ctrl(self.q_target, self.grip_cmd)
            out.append(float(self.tactile()["load_up_n"]))
        arr = np.asarray(out[n // 3:], float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sigma = max(1.4826 * mad, 0.02)
        return med, sigma

    def ease_in(self, T_goal) -> dict:
        if self.dry_run:
            T1 = np.asarray(T_goal, float)
            q_traj, dt_s = self.official.plan_cartesian_traj(self.q(), T1, duration_s=0.8, max_joint_vel=C.JOINT_SPEED_MAX)
            self._run_official_traj(q_traj, dt_s, phase="5_place_down")
            self._shadow_load_n = 0.05
            self.shadow_log["place_executed"] = dict(
                T_place=self.tcp_w().tolist(),
                T_goal=T1.tolist(),
                q_place=self._shadow_q.tolist(),
            )
            self._render_shadow()
            return dict(ok=True, holding=True, by="something carries it from below", load_before_n=1.5, sigma_n=0.02, short_of_goal_mm=0.0)
        motor_est = getattr(getattr(self, "touch", None), "mode", None) == "motor_estimate"
        load0, sigma0 = self._weigh_stats()
        T0, q, last = self.tcp_w(), self.q(), []
        gone = max(0.5 * load0, 5.0 * sigma0) if load0 >= 0.0 else max(0.25 * abs(load0), 5.0 * sigma0)
        step_m = 0.004 * min(1.5, max(1.0, SPEED_SCALE))
        n = max(4, int(math.ceil(float(np.linalg.norm(T_goal[:3, 3] - T0[:3, 3])) / step_m)))
        dR = Rotation.from_matrix(T0[:3, :3].T @ T_goal[:3, :3]).as_rotvec()
        self._arm_reset()
        # Without physical fingertip tactile pads (TOUCH_MODE="motor_estimate"), joint-torque load_up_n
        # fluctuates by +-1-2 N during free-air descent. Descend smoothly to the single-shot s00 depth
        # goal T_goal (object bottom 8 mm above support) and ease down gently <=6 mm onto the support.
        max_k = (n + max(1, int(math.ceil(0.006 / step_m)))) if motor_est else (n + 150)
        for k in range(1, max_k + 1):
            if self._interrupted():
                if hasattr(self.arm, "stop_trajectory_and_hold"):
                    self.arm.stop_trajectory_and_hold()
                return dict(ok=False, event="interrupted", holding=self.tactile()["contact_both"], why="interrupted by Ctrl+C")
            faults = self.motor_faults()
            if faults:
                return dict(ok=False, event="motor_fault", holding=self.tactile()["contact_both"],
                            why=f"motor hardware fault during set_down: {self._format_motor_faults(faults)}")
            T = np.asarray(T_goal, float).copy()
            if k <= n:
                T[:3, :3] = T0[:3, :3] @ Rotation.from_rotvec(k / n * dR).as_matrix()
                T[:3, 3] = T0[:3, 3] + k / n * (T_goal[:3, 3] - T0[:3, 3])
            else:
                T[2, 3] -= step_m * (k - n)
                if T[2, 3] < float(self.table_z) + 0.015:
                    if motor_est:
                        return dict(ok=True, holding=True, by="reached calibrated table height",
                                    load_before_n=round(load0, 2), sigma_n=round(sigma0, 3), short_of_goal_mm=0.0)
                    break
            q = self.track(T, q)
            self._step_ctrl(q, self.grip_cmd)
            t = self.tactile()
            lag = float(np.linalg.norm(self.tcp_w()[:3, 3] - T[:3, 3]))
            base = dict(load_before_n=round(load0, 2), sigma_n=round(sigma0, 3), short_of_goal_mm=round(1000 * step_m * max(0, n - k), 0))
            if not t["contact_both"]:
                return dict(ok=False, holding=False, why="the pads lost the object on the last stretch", **base)
            if self._interrupted() or self._aborted() or not np.isfinite(lag) or lag > 0.035 or self._arm_blocked():
                return dict(
                    ok=False,
                    holding=True,
                    why=f"it met resistance before anything carried it ({self.arm_peak[0]:.0f} N on the arm, hand {1000 * lag:.0f} mm behind)",
                    **base,
                )
            if motor_est:
                if k < n:
                    continue
                if k == n:
                    last = []
                    load0 = float(t["load_up_n"])
                    gone = max(0.5 * abs(load0), 5.0 * sigma0, 0.8)
                    continue
                last = (last + [float(t["load_up_n"])])[-3:]
                if len(last) == 3 and (load0 - float(np.median(last))) > gone:
                    return dict(ok=True, holding=True, by="something carries it from below", **base)
                continue
            last = (last + [float(t["load_up_n"])])[-3:]
            if len(last) == 3:
                med = float(np.median(last))
                unload = load0 - med if load0 >= 0.0 else abs(med - load0)
                if unload > gone:
                    # The IK goal is above the intended support. Earlier unloading can mean
                    # contact with an obstacle or slip. A load drop alone never permits early release.
                    measured = self.tcp_w()[:3, 3]
                    if k < n or not np.isfinite(measured).all() or measured[2] > T_goal[2, 3] + step_m:
                        return dict(ok=False, holding=True, event="early_contact", review_required=True,
                                    why="load changed before reaching the support approach", **base)
                    return dict(ok=True, holding=True, by="something carries it from below", **base)
        if motor_est:
            return dict(ok=True, holding=True, by="reached single-shot support height",
                        load_before_n=round(load0, 2), sigma_n=round(sigma0, 3), short_of_goal_mm=0.0)
        return dict(ok=False, holding=True, why="no support was felt below that point", load_before_n=round(load0, 2))

    def carry_photo(self, env_pts_w, held_pts_tcp) -> dict:
        pp = self.plan_path(Q_PHOTO, 0.04, env_pts_w, held_pts_tcp=held_pts_tcp)
        if not pp["ok"]:
            return dict(ok=False, why="no free path to the photo pose with the object")
        self._shadow_phase = "4_carry_photo"
        r = self.exec_path(pp["path"], seconds=max(1.2, 0.6 * len(pp["path"])))
        return dict(ok=bool(r.get("ok")), why=r.get("detail"))

    def lift_off(self, up_m: float, mu: float) -> dict:
        """Straight up with what the pads hold."""
        self.monitor = dict(mu=mu)
        T = self.tcp_w()
        T[2, 3] += up_m
        self._shadow_phase = "3_lift_off"
        r = self.move_linear(T, seconds=1.0)
        load = self.weigh()
        s, m = dict(self.feel(), load_n=round(load, 2)), dict(self.monitor or {})
        self.monitor = None
        ok = bool(r.get("ok")) and s["both"]
        return dict(ok=ok, why="" if ok else (r.get("detail") if s["both"] else "the pads lost it while lifting"), feel=s,
                    grip_n=self.force_target, raises=m.get("raises", 0), max_ratio=round(m.get("max_ratio", 0.0), 2))

    # ============================================================ 11. dry run and the end
    def not_moved(self, req: dict) -> dict:
        """dry_run: everything up to the first motion is real; the motion is written down and reported as not done."""
        self.n_dry = getattr(self, "n_dry", 0) + 1
        rec = {k: v for k, v in req.items() if k not in ("env_pts_w", "held_pts_tcp")}
        if req["cmd"] == "exec_path":
            rec["tcp"] = [MODEL.fk(q).tolist() for q in req["path"]]
        (self.out_dir / f"dry_{self.n_dry:02d}_{req['cmd']}.json").write_text(json.dumps(_np(rec), indent=1), encoding="utf-8")
        return dict(ok=False, event="dry_run", moved=False, why="dry run: not moved", detail="dry run: the motion was planned, not carried out")

    def _return_segment(self, qs, dt_s, phase, *, ignore_interrupt: bool = False):
        status, _ = self._run_official_traj(qs, dt_s, phase=phase, ignore_interrupt=ignore_interrupt)
        if status != "done" or (not ignore_interrupt and self._interrupted()):
            raise RuntimeError(f"return motion stopped ({status})")

    def retract_ready(self, open_hand: bool = False, force: bool = False) -> dict:
        """Brake smoothly and retract to folded photo zero Q_PHOTO (force=True bypasses stale interrupt markers on error recovery)."""
        self._grasp_overlay = None
        if not force and self._interrupted():
            return dict(ok=False, event="interrupted")
        if self.dry_run or not self._hardware_live:
            self._render_shadow()
            return dict(ok=True, dry_run=True, ready=True)
        faults = self.motor_faults()
        if faults:
            if hasattr(self.arm, "stop_trajectory_and_hold"):
                self.arm.stop_trajectory_and_hold()
            msg = f"检测到电机硬件故障，已跳过自动回零：{self._format_motor_faults(faults)}"
            self._live_phase = msg
            return dict(ok=False, event="motor_fault", error=msg)
        self._returning_origin = True
        try:
            if hasattr(self.arm, "stop_trajectory_and_hold"):
                self.arm.stop_trajectory_and_hold()
            self.monitor = None
            ret_v = float(getattr(C, "RETURN_JOINT_SPEED_MAX", C.JOINT_SPEED_MAX))
            T_now = self.tcp_w()
            clear_z = float(self.table_z) + 0.12
            if float(T_now[2, 3]) < float(self.table_z) + 0.095:
                T_up = T_now.copy()
                T_up[2, 3] = clear_z
                try:
                    q_up, dt_up = self.official.plan_cartesian_traj(
                        self.q(), T_up, duration_s=max(0.35, 1.0 / SPEED_SCALE), max_joint_vel=ret_v
                    )
                    self._return_segment(q_up, dt_up, phase="6_leave", ignore_interrupt=force)
                except Exception as exc:
                    if not force:
                        return dict(ok=False, error=str(exc))
            q_cur = np.clip(self.q(), Q_LO, Q_HI)
            q_zero = np.clip(np.asarray(Q_PHOTO if Q_PHOTO is not None else np.zeros(6), float), Q_LO, Q_HI)
            cam_zero_z = float((MODEL.fk(q_zero) @ self.T_tcp_wrist)[2, 3] - MODEL.fk(q_zero)[2, 3])
            if cam_zero_z < 0.0:
                q_zero[5] = float(np.clip(q_cur[5], Q_LO[5], Q_HI[5]))
            if float(np.max(np.abs(q_cur - q_zero))) > 0.015:
                q_ret, dt_ret = self.official.plan_joint_waypoints_traj(
                    [q_cur, q_zero], duration_s=max(0.45, 1.5 / SPEED_SCALE), max_joint_vel=ret_v
                )
                self._return_segment(q_ret, dt_ret, phase="7_retract", ignore_interrupt=force)
            if not force and self._interrupted():
                return dict(ok=False, event="interrupted")
            should_open = bool(open_hand)
            if force and not should_open:
                try:
                    # Reopen only if not holding an object so forced zero-return never drops a held item mid-air
                    should_open = not bool(self.tactile().get("contact_both", False))
                except Exception:  # noqa: BLE001
                    should_open = False
            if should_open:
                self.force_target = None
                if self.gripper_width() < 2 * HALF_MAX - 0.005:
                    self.open_gripper(2 * HALF_MAX, seconds=0.5)
            err = float(np.max(np.abs(self.q() - q_zero)))
            return dict(ok=True, ready=True, err_rad=round(err, 4), target_q=q_zero.tolist())
        finally:
            self._returning_origin = False

    def return_origin(self) -> dict:
        """Brake smoothly and return the arm back to its recorded startup origin_q (routed safely via folded zero)."""
        if self._interrupted():
            return dict(ok=False, event="interrupted")
        if self.dry_run:
            return dict(ok=True, dry_run=True, returned_to_origin=True)
        if self._did_return_origin:
            return dict(ok=True, returned_to_origin=True, already=True)
        faults = self.motor_faults()
        if faults:
            if hasattr(self.arm, "stop_trajectory_and_hold"):
                self.arm.stop_trajectory_and_hold()
            msg = f"检测到电机硬件故障，已跳过自动回零：{self._format_motor_faults(faults)}"
            self._live_phase = msg
            return dict(ok=False, event="motor_fault", error=msg)
        self._returning_origin = True
        try:
            if hasattr(self.arm, "stop_trajectory_and_hold"):
                self.arm.stop_trajectory_and_hold()
            self.monitor = None
            ret_v = float(getattr(C, "RETURN_JOINT_SPEED_MAX", C.JOINT_SPEED_MAX))

            # 1. If hand is low near the table, lift straight up in +Z first so it clears tabletop objects cleanly
            T_now = self.tcp_w()
            clear_z = float(self.table_z) + 0.12
            if float(T_now[2, 3]) < float(self.table_z) + 0.095:
                T_up = T_now.copy()
                T_up[2, 3] = clear_z
                try:
                    q_up, dt_up = self.official.plan_cartesian_traj(
                        self.q(), T_up, duration_s=max(0.35, 1.0 / SPEED_SCALE), max_joint_vel=ret_v
                    )
                    self._return_segment(q_up, dt_up, phase="6_leave")
                except Exception as exc:
                    return dict(ok=False, error=str(exc))

            # 2. Route via folded zero Q_PHOTO ([0,0,0,0,0,0]) -> startup origin_q via official MIN_JERK
            q_cur = np.clip(self.q(), Q_LO, Q_HI)
            q_zero = np.clip(np.asarray(Q_PHOTO if Q_PHOTO is not None else np.zeros(6), float), Q_LO, Q_HI)
            ret_goal = self.origin_q if getattr(C, "RETURN_TARGET", "origin") == "origin" else q_zero
            ret_goal = np.clip(np.asarray(ret_goal, float), Q_LO, Q_HI)

            waypoints = [q_cur]
            if float(np.max(np.abs(q_cur - q_zero))) > 0.025 and float(np.max(np.abs(ret_goal - q_zero))) > 0.025:
                waypoints.append(q_zero)
            if float(np.max(np.abs(waypoints[-1] - ret_goal))) > 0.015:
                waypoints.append(ret_goal)

            if len(waypoints) >= 2:
                q_ret, dt_ret = self.official.plan_joint_waypoints_traj(
                    waypoints, duration_s=max(0.55, 1.8 / SPEED_SCALE), max_joint_vel=ret_v
                )
                self._return_segment(q_ret, dt_ret, phase="7_retract")

            err = float(np.max(np.abs(self.q() - ret_goal)))
            self._did_return_origin = True
            return dict(ok=True, returned_to_origin=True, err_rad=round(err, 4), target_q=ret_goal.tolist())
        finally:
            self._returning_origin = False

    def close(self, *, return_to_origin: bool = True) -> None:
        # Safe single-arm return to startup origin before closing PCAN (ported from task_session.py)
        if (return_to_origin and not self._interrupted() and not self.dry_run
                and hasattr(self.arm, "start_trajectory") and not self._did_return_origin):
            try:
                self.return_origin()
            except Exception:  # noqa: BLE001
                pass
        if self.dry_run:
            self._render_shadow()
        self._stop = True
        if getattr(self, "live", None) is not None:
            try:
                self.live.close()
            except Exception:  # noqa: BLE001
                pass
            self.live.planner = None
        with self.hw:
            for d in (self.arm, self.grip_dev, self.touch, *self.cams.values(), self.official):
                try:
                    d.close()
                except Exception:  # noqa: BLE001
                    pass
        self._wait_for_video()


def _np(o):
    if isinstance(o, dict):
        return {k: _np(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_np(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


V3_CMDS = ("reach", "follow", "set_down", "carry_photo", "lift_off", "squeeze", "leave")
MOVES = ("open_gripper", "exec_path", "move_linear", "dynamic_grasp_approach", "follow_grasp", "wrist_look", "squeeze",
         "lift_off", "follow", "set_down", "leave", "carry_photo", "retract_photo", "clear_view")


def handle(S: SessionReal | None, req: dict):
    """Command names, arguments, defaults and answers: v1, wrist and v3 `handle`."""
    cmd = req["cmd"]
    if cmd == "boot":
        if S is None:
            boot_dir = req.get("out_dir") or str(Path(C.OUT_ROOT) / "_resident_boot")
            want_follow = bool(req.get("online_follow", getattr(C, "ONLINE_FOLLOW", False)))
            S = SessionReal(
                boot_dir, "", False, bool(req.get("dry_run", False)), int(req.get("seed", 0)),
                online_follow=want_follow,
            )
        return S, dict(ok=True, booted=True, online_follow=S.live is not None,
                       fast_clear_view=bool(getattr(C, "FAST_CLEAR_VIEW", True) and not S.dry_run),
                       table_z=S.table_z, tcp=S.tcp_w().tolist(),
                       camera=dict(name="d435i_720", W=C.FRONT["W"], H=C.FRONT["H"]))
    if cmd == "init":
        want_follow = req.get("online_follow", getattr(C, "ONLINE_FOLLOW", False))
        if S is None:
            if req.get("interrupt_file"):
                os.environ["SEMCON_INTERRUPT_FILE"] = str(req["interrupt_file"])
            s = SessionReal(
                req["out_dir"], req["language"], req.get("record_video", True), req.get("dry_run", False),
                int(req.get("seed", 0)), online_follow=bool(want_follow),
            )
            return s, dict(ok=True, online_follow=bool(s.live is not None and not s.dry_run and want_follow),
                           fast_clear_view=bool(getattr(C, "FAST_CLEAR_VIEW", True) and not s.dry_run),
                           task_name=s.language, language=s.language, table_z=s.table_z, tcp=s.tcp_w().tolist(),
                           camera=dict(name="d435i_720", W=C.FRONT["W"], H=C.FRONT["H"]))
        return S, S.reset_episode(
            req["out_dir"],
            req["language"],
            req.get("record_video", True),
            req.get("dry_run", False),
            req.get("interrupt_file"),
            online_follow=None if "online_follow" not in req else bool(want_follow),
        )
    if S is None:
        return S, dict(ok=False, error="session not initialised")
    if cmd == "follow_begin":
        if S.live is None:
            return S, dict(ok=False, error="online_follow is not enabled on this worker")
        return S, S.live.begin(S)
    if cmd == "follow_stop":
        if S.live is not None:
            S.live.close()
        return S, dict(ok=True)
    if cmd == "follow_grasp":
        if S.dry_run:
            return S, S.not_moved(req)
        if S.live is None:
            return S, dict(ok=False, error="online_follow is not enabled on this worker")
        return S, S.live.execute(S, **{k: v for k, v in req.items() if k != "cmd"})
    if cmd in V3_CMDS:
        return S, getattr(S, cmd)(**{k: v for k, v in req.items() if k != "cmd"})
    table = {
        "capture": lambda: dict(ok=True, **S.capture_v1(req.get("tag", "frame")), tactile=S.tactile_public()),
        "set_caption": lambda: (setattr(S, "video_caption", str(req.get("caption", ""))), S._render_shadow(), dict(ok=True))[2],
        "set_grasp_overlay": lambda: S.set_grasp_overlay(
            T_con=req.get("T_con"),
            T_pre=req.get("T_pre"),
            open_w=float(req.get("open_w", 0.06)),
            label=str(req.get("label", "")),
            kind=str(req.get("kind", "grasp")),
            tracked=bool(req.get("tracked", False)),
            clear=bool(req.get("clear", False)),
        ),
        "state_public": lambda: dict(ok=True, tcp=S.tcp_w().tolist(), q=S.q().tolist(), gap_m=float(S.gripper_width()),
                                     tactile=S.tactile_public(), max_pad_force_n=S.max_pad_force),
        "open_gripper": lambda: dict(ok=True, tactile=S.open_gripper(float(req.get("width_m", 0.09)), float(req.get("seconds", 0.4)))),
        "plan_path": lambda: S.plan_path(req["q_goal"], float(req.get("open_w", 0.09)), req.get("env_pts_w"),
                                         req.get("held_pts_tcp"), req.get("avoid_pts_w"), float(req.get("col_tol_mm", 6.0))),
        "exec_path": lambda: S.exec_path(req["path"], float(req.get("seconds", 1.2))),
        "move_linear": lambda: S.move_linear(np.asarray(req["T"], float), float(req.get("seconds", 1.0)), req.get("stop_force_n")),
        "dynamic_grasp_approach": lambda: S.dynamic_grasp_approach(
            req["path"],
            float(req.get("approach_seconds", 1.2)),
            req["T_con"],
            float(req.get("entry_seconds", 0.6)),
            req.get("stop_force_n"),
            req.get("track_payload"),
            req.get("env_pts_w"),
        ),
        "wrist_look": lambda: S.wrist_look(req["views"], req.get("env_pts_w"), str(req.get("tag", "look"))),
        "wrist_here": lambda: dict(ok=True, **S.wrist_capture(str(req["tag"]))),
        "retract_photo": lambda: S.retract_photo(req.get("env_pts_w"), float(req.get("open_w", 0.09))),
        "clear_view": lambda: S.clear_view(req.get("env_pts_w"), float(req.get("open_w", 0.09)), req.get("max_occlusion")),
        "retract_ready": lambda: S.retract_ready(bool(req.get("open_hand", False)), bool(req.get("force", False))),
        "return_origin": lambda: S.return_origin(),
        "save_video": lambda: dict(ok=True, video=S.save_video(req.get("filename", "video.mp4")),
                                   n_frames=S._video_count, pending=S._video_thread is not None and S._video_thread.is_alive()),
    }
    if cmd not in table:
        return S, dict(ok=False, error=f"unknown cmd: {cmd}")
    return S, table[cmd]()


def main() -> None:
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (AttributeError, ValueError):
        pass
    sess = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            if req["cmd"] == "close":
                if sess is not None:
                    sess.close(return_to_origin=req.get("return_to_origin", True))
                RPC_OUT.write(json.dumps(dict(ok=True)) + "\n")
                RPC_OUT.flush()
                break
            sess, resp = handle(sess, req)
        except Exception as e:  # noqa: BLE001
            resp = dict(ok=False, error=str(e), trace=traceback.format_exc()[-1500:])
        RPC_OUT.write(json.dumps(_np(resp)) + "\n")
        RPC_OUT.flush()


if __name__ == "__main__":
    main()
