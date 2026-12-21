"""Hardware drivers for reBot B601-RS (MotorBridge PCAN-USB) + gripper_cheap (J7 rs-00) + RealSense D435i & D405.

Design principles (matching Seeed's official RebotArmEndPose + RebotArm):
- 500 Hz single-thread MIT + generalized gravity loop (`vel=0.0`, `kp=[50,150,150,50,50,50]`, `kd=[3,10,10,5,4,4]`, `tau=g(q)`).
- Official 100 Hz (`dt=0.01s`) MIN_JERK trajectories streamed by continuous wall-clock interpolation inside the 500 Hz loop.
- Calibrated two-mode gripper control (`robot.local.json` & `E:\\robot\\calibration\\grippers\\20261205_214330_f10bfc`):
  * Position/opening mode: `kp=50.0, kd=4.0, vel=0.0, tau=0.0` along MIN_JERK (`max_speed=2.0 rad/s, max_accel=4.0 rad/s^2`).
  * Closing/holding mode (`torque_ramp_hold`): `kp=0.0, kd=1.2, pos=g_rad_meas, vel=0.0`, MIN_JERK torque ramp `1.0 -> 1.2 N*m`
    over `0.3s` (`contact_torque=1.2 N*m`, `contact_release_torque=0.92 N*m`), dropping `tau=0.0` only at empty closed stop.
- ZERO software torque limits, ZERO fault-code loop exits, ZERO tracking-error trips, and ZERO `disable()` calls anywhere:
  nothing in software can ever cause sudden motor disable (失能).
"""
from __future__ import annotations

import atexit
import ctypes
import math
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot_model import RobotModel

TWO_PI = 2.0 * math.pi
MIT_POS_LIMIT_RAD = 12.5
_WIN_TIMER_1MS = False


def _min_jerk(u: float) -> float:
    u = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _boost_realtime_thread() -> None:
    global _WIN_TIMER_1MS
    try:
        if sys.getswitchinterval() > 0.001:
            sys.setswitchinterval(0.001)
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        try:
            if not _WIN_TIMER_1MS:
                winmm = ctypes.windll.winmm
                if winmm.timeBeginPeriod(1) == 0:
                    _WIN_TIMER_1MS = True
                    atexit.register(winmm.timeEndPeriod, 1)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentThread.restype = ctypes.c_void_p
            k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
            k32.SetThreadPriority(k32.GetCurrentThread(), 2)  # THREAD_PRIORITY_HIGHEST
        except Exception:  # noqa: BLE001
            pass


def decode_robstride_fault(fault_code: int, fault_raw: int = 0) -> str:
    """Decode RobStride Type-2 6-bit fault_code and/or 32-bit Type-21 fault_raw into readable Chinese/English."""
    fc = int(fault_code or 0)
    raw = int(fault_raw or 0)
    tags: list[str] = []
    if raw:
        raw_map = (
            (1 << 0, "电机过温"),
            (1 << 1, "驱动芯片故障"),
            (1 << 2, "欠压"),
            (1 << 3, "过压"),
            (1 << 4, "B相过流"),
            (1 << 5, "C相过流"),
            (1 << 7, "编码器未标定"),
            (1 << 8, "硬件识别故障"),
            (1 << 9, "位置初始化故障"),
            (1 << 14, "堵转/过载保护"),
            (1 << 16, "A相过流"),
        )
        for mask, label in raw_map:
            if raw & mask:
                tags.append(label)
    if not tags and fc:
        fc_map = (
            (1 << 0, "欠压"),
            (1 << 1, "驱动/过流故障"),
            (1 << 2, "过温"),
            (1 << 3, "磁编码故障"),
            (1 << 4, "堵转/过载保护"),
            (1 << 5, "未标定"),
        )
        for mask, label in fc_map:
            if fc & mask:
                tags.append(label)
    return " + ".join(tags) if tags else (f"fault={fc}" if fc else "正常")


def _motor_snapshot(motor):
    """Atomic MotorBridge 0.6 snapshot preserving C-ABI fields without ever raising into the control loop."""
    from motorbridge import Motor

    if not isinstance(motor, Motor):
        return motor.get_state_snapshot()
    from motorbridge.abi import CState, CStateMetadata
    from motorbridge.models import MotorState, MotorStateSnapshot

    state, meta = CState(), CStateMetadata()
    code = motor._abi.lib.motor_handle_get_state_snapshot(
        motor._require_open(), ctypes.byref(state), ctypes.byref(meta)
    )
    if code or not state.has_value:
        return None
    fields = {
        k: getattr(state, k)
        for k in ("can_id", "arbitration_id", "status_code", "pos", "vel", "torq", "t_mos", "t_rotor", "fault_code")
    }
    return MotorStateSnapshot(
        state=MotorState(**fields),
        feedback_age_s=int(meta.feedback_age_ns) / 1e9,
        feedback_sequence=int(meta.feedback_sequence),
    )


class _UrdfGravity:
    """Exact pure-NumPy RNEA static gravity torque g(q_motor) for ReBot_Arm_RS.urdf (matches Pinocchio to 1e-14 N*m)."""

    def __init__(self, urdf_path: str | Path, wrist_cam_mass_kg: float = 0.072):
        root = ET.parse(str(urdf_path)).getroot()
        self.links: dict[str, tuple[float, np.ndarray]] = {}
        for lk in root.findall("link"):
            inert = lk.find("inertial")
            if inert is not None:
                m = float(inert.find("mass").attrib["value"])
                org = inert.find("origin")
                xyz = [float(x) for x in org.attrib.get("xyz", "0 0 0").split()] if org is not None else [0.0, 0.0, 0.0]
                self.links[lk.attrib["name"]] = (m, np.array(xyz, float))
            else:
                self.links[lk.attrib["name"]] = (0.0, np.zeros(3))
        if wrist_cam_mass_kg > 0 and "gripper_end" in self.links:
            m0, c0 = self.links["gripper_end"]
            c_cam = np.array([-0.11, 0.04, 0.05], float)
            m1 = m0 + wrist_cam_mass_kg
            self.links["gripper_end"] = (m1, (m0 * c0 + wrist_cam_mass_kg * c_cam) / m1)

        self.joints = []
        for jt in root.findall("joint"):
            org = jt.find("origin")
            xyz = np.array([float(x) for x in org.attrib.get("xyz", "0 0 0").split()], float)
            rpy = [float(x) for x in org.attrib.get("rpy", "0 0 0").split()]
            R = Rotation.from_euler("xyz", rpy).as_matrix()
            ax_el = jt.find("axis")
            ax = np.array([float(x) for x in ax_el.attrib["xyz"].split()], float) if ax_el is not None else np.zeros(3)
            self.joints.append((jt.attrib["type"], jt.find("parent").attrib["link"], jt.find("child").attrib["link"], R, xyz, ax))
        self.order = ["link1", "link2", "link3", "link4", "link5", "link6", "gripper_end", "gripper_left", "gripper_right"]

    def __call__(self, q_motor: np.ndarray, g_base: np.ndarray = np.array([0.0, 0.0, -9.81])) -> np.ndarray:
        T = {"base_link": np.eye(4)}
        j_pos, j_ax = [], []
        qi = 0
        for jtype, par, child, R, xyz, ax in self.joints:
            Tp = T[par]
            Tj = np.eye(4)
            Tj[:3, :3], Tj[:3, 3] = R, xyz
            T0 = Tp @ Tj
            if jtype == "revolute":
                ang = float(q_motor[qi])
                qi += 1
                j_pos.append(T0[:3, 3].copy())
                j_ax.append(T0[:3, :3] @ ax)
                Jr = np.eye(4)
                Jr[:3, :3] = Rotation.from_rotvec(ax * ang).as_matrix()
                T[child] = T0 @ Jr
            else:
                T[child] = T0
        tau = np.zeros(6)
        for j in range(6):
            oj, aj = j_pos[j], j_ax[j]
            for lk in self.order[j:]:
                m, com_local = self.links[lk]
                if m > 0:
                    com_w = T[lk][:3, :3] @ com_local + T[lk][:3, 3]
                    tau[j] -= float(np.dot(np.cross(com_w - oj, m * g_base), aj))
        return tau


class _GripperMap:
    """Calibrated monotonic piecewise-linear [gap_m, motor_rad] mapping (no out-of-range exceptions)."""

    def __init__(self, table_gap_rad, motor_offset_rad: float = 0.0):
        tbl = np.asarray(table_gap_rad, float)
        if tbl.ndim != 2 or tbl.shape[1] != 2 or len(tbl) < 2:
            raise ValueError("GRIPPER_GAP_RAD_TABLE must be [[gap_m, motor_rad], ...]")
        order_g = np.argsort(tbl[:, 0])
        self.gaps = tbl[order_g, 0].copy()
        self.rads = tbl[order_g, 1].copy()
        order_r = np.argsort(self.rads)
        self._r_sorted = self.rads[order_r].copy()
        self._g_sorted = self.gaps[order_r].copy()
        self.min_gap = float(self.gaps[0])
        self.max_gap = float(self.gaps[-1])
        self.offset = float(motor_offset_rad)
        d_rad = float(self.rads[-1] - self.rads[0])
        d_gap = float(self.gaps[-1] - self.gaps[0])
        self.closing_sign = -float(np.sign(d_rad))       # -1.0 when motor angle increases with opening
        self.r_pinion = 0.5 * abs(d_gap / d_rad)         # m of single-finger travel per motor rad (~0.00845 m/rad)

    @classmethod
    def bind_live(cls, table_gap_rad, raw_angle_rad: float) -> "_GripperMap":
        """Resolve single-turn (-2*pi, 0, +2*pi) power-on encoder wrap smoothly without refusing slight overshoot."""
        base = cls(table_gap_rad, 0.0)
        span = float(base._r_sorted[-1] - base._r_sorted[0])
        r_lo, r_hi = float(base._r_sorted[0]), float(base._r_sorted[-1])
        candidates = []
        for turns in (0, -1, 1):
            off = float(turns * TWO_PI)
            if turns != 0 and span >= TWO_PI - 0.25:
                continue
            if r_lo + off < -MIT_POS_LIMIT_RAD or r_hi + off > MIT_POS_LIMIT_RAD:
                continue
            unw = float(raw_angle_rad) - off
            dist = 0.0 if (r_lo <= unw <= r_hi) else min(abs(unw - r_lo), abs(unw - r_hi))
            candidates.append((dist, abs(turns), off))
        best_off = min(candidates)[2] if candidates else 0.0
        return cls(table_gap_rad, best_off)

    def width_from_rad(self, raw_rad: float) -> float:
        unw = float(raw_rad) - self.offset
        return float(np.interp(unw, self._r_sorted, self._g_sorted))

    def rad_from_gap(self, gap_m: float) -> float:
        clamped = float(np.clip(gap_m, self.min_gap, self.max_gap))
        unw = float(np.interp(clamped, self.gaps, self.rads))
        return float(np.clip(unw + self.offset, -MIT_POS_LIMIT_RAD, MIT_POS_LIMIT_RAD))


class _B601Hub:
    """Shared 500 Hz MotorBridge MIT loop for one reBot B601-RS arm (motors 1..6) + gripper_cheap (motor 7).

    Never calls disable() and never exits the 500 Hz loop on torque/velocity/tracking/fault checks.
    """

    _instances: dict[str, "_B601Hub"] = {}
    _guard = threading.Lock()

    @classmethod
    def acquire(cls, cfg) -> "_B601Hub":
        ch = str(cfg.CAN_CHANNEL)
        with cls._guard:
            # A staged dual connection must never attach to a running single-arm
            # loop (or vice versa), including a different bitrate on the same bus.
            for name, existing in cls._instances.items():
                if (not existing.closed and name.partition("@")[0].casefold() == ch.partition("@")[0].casefold()
                        and (getattr(cfg, "_dual", None) is not None or existing._dual is not None)):
                    raise RuntimeError(f"CAN {name} already in use")
            hub = cls._instances.get(ch)
            if hub is None or hub.closed:
                hub = cls(cfg)
                cls._instances[ch] = hub
            hub.refs += 1
            return hub

    def __init__(self, cfg):
        from motorbridge import Controller

        self.cfg = cfg
        self._dual = getattr(cfg, "_dual", None)
        self.refs = 0
        self.closed = False
        self.lock = threading.RLock()
        self.kin_sign = np.asarray(getattr(cfg, "KIN_SIGN", [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]), float)
        self.motor_zero = np.asarray(getattr(cfg, "MOTOR_ZERO_RAD", np.zeros(6)), float)
        self.kp = np.asarray(getattr(cfg, "ARM_MIT_KP", [50.0, 150.0, 150.0, 50.0, 50.0, 50.0]), float)
        self.kd = np.asarray(getattr(cfg, "ARM_MIT_KD", [3.0, 10.0, 10.0, 5.0, 4.0, 4.0]), float)
        self.mot_bounds = np.asarray(
            getattr(cfg, "MOTOR_LIMITS_RAD", [[-2.8, 2.8], [0.0, 3.14], [0.0, 3.14], [-1.57, 1.57], [-1.57, 1.57], [-3.14, 3.14]]),
            float,
        )

        self.rm = RobotModel(cfg.T_LINK6_TCP, cfg.Q_LOWER, cfg.Q_UPPER, cfg.TOOL_BOXES)
        self.gravity = _UrdfGravity(cfg.URDF_PATH, float(getattr(cfg, "WRIST_CAM_MASS_KG", 0.072)))
        if self._dual is not None:
            # URDF joint axes use motor direction but reference the model zero.
            # In particular right J6 has a -pi encoder offset.
            gravity, zero = self.gravity, self.motor_zero.copy()
            self.gravity = lambda motor_q: gravity(motor_q - zero)

        # Calibrated gripper parameters (from robot.local.json)
        self.grip_kp = float(getattr(cfg, "GRIPPER_MIT_KP", 50.0))
        self.grip_kd = float(getattr(cfg, "GRIPPER_MIT_KD", 4.0))
        self.grip_closing_kd = float(getattr(cfg, "GRIPPER_CLOSING_KD", 1.2))
        self.grip_startup_tau = float(getattr(cfg, "GRIPPER_STARTUP_TORQUE_NM", 1.0))
        self.grip_contact_tau = float(getattr(cfg, "GRIPPER_CONTACT_TORQUE_NM", 1.2))
        self.grip_hold_tau = float(getattr(cfg, "GRIPPER_HOLD_TORQUE_NM", 1.2))
        self.grip_release_tau = float(getattr(cfg, "GRIPPER_CONTACT_RELEASE_TORQUE_NM", 0.92))
        self.grip_torque_ramp_s = max(0.02, float(getattr(cfg, "GRIPPER_TORQUE_RAMP_S", 0.3)))
        self.grip_max_speed = max(0.2, float(getattr(cfg, "GRIPPER_MAX_SPEED_RAD_S", 2.0)))
        self.grip_max_accel = max(0.5, float(getattr(cfg, "GRIPPER_MAX_ACCEL_RAD_S2", 4.0)))
        self.grip_gap_tol = float(getattr(cfg, "GRIPPER_GAP_TOLERANCE_M", 0.002))

        self.passive = bool(getattr(cfg, "PASSIVE_READ_ONLY", False))
        self.shadow = bool(getattr(cfg, "SHADOW_DRY_RUN", False))
        self.ctrl = None
        self.motors = []

        if self.shadow:
            # Shadow dry-run: NEVER enable motors or send MIT frames. Try a quick passive read of current pose if 24V is on;
            # otherwise fall back cleanly to Q_PHOTO so the full planning & visualization pipeline runs even with 24V off.
            q_mot0 = None
            g_rad0 = None
            try:
                ctrl_tmp = Controller(str(cfg.CAN_CHANNEL))
                models_tmp = ["rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00", "rs-00"]
                host_id_tmp = int(getattr(cfg, "CAN_HOST_ID", 253))
                m_tmp = [ctrl_tmp.add_robstride_motor(mid, host_id_tmp, mod) for mid, mod in enumerate(models_tmp, 1)]
                try:
                    raw_tmp = [float(m.robstride_get_param_f32(0x7019, 120)) for m in m_tmp]
                    q_mot0 = np.array(raw_tmp[:6], float)
                    g_rad0 = float(raw_tmp[6])
                finally:
                    for m in m_tmp:
                        try:
                            m.close()
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        ctrl_tmp.close_bus()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        ctrl_tmp.close()
                    except Exception:  # noqa: BLE001
                        pass
            except Exception:  # noqa: BLE001
                pass

            if q_mot0 is None:
                q_photo = np.asarray(getattr(cfg, "Q_PHOTO", np.zeros(6)), float)
                q_mot0 = self.kin_to_mot(q_photo)
            self.gmap = _GripperMap.bind_live(
                cfg.GRIPPER_GAP_RAD_TABLE,
                g_rad0 if g_rad0 is not None else float(np.asarray(cfg.GRIPPER_GAP_RAD_TABLE, float)[-1, 1]),
            )
            if g_rad0 is None:
                g_rad0 = self.gmap.rad_from_gap(self.gmap.max_gap)

            self.origin_q_mot = q_mot0.copy()
            self.origin_g_rad = float(g_rad0)
            self.q_mot_meas = q_mot0.copy()
            self.dq_mot_meas = np.zeros(6)
            self.tau_mot_meas = self.gravity(q_mot0)
            self.last_tau_g = self.tau_mot_meas.copy()
            self.tau_delta_ema = np.zeros(6)
            self.tau_tare = np.zeros(6)
            self.g_rad_meas = float(g_rad0)
            self.g_vel_meas = 0.0
            self.g_tau_meas = 0.0
            self.g_tau_ema = 0.0
            self.g_tau_tare = 0.0
            self.fault_codes = np.zeros(7, dtype=int)
            self.q_mot_target = q_mot0.copy()
            self.q_mot_cmd = q_mot0.copy()
            self._traj = None
            self._grip_mode = "position"
            self._grip_pos_traj = None
            self.g_rad_cmd = float(g_rad0)
            self._grip_t0 = time.perf_counter()
            self._grip_empty_closed = False
            self._grip_in_contact = False
            self._stop = False
            self._thread = None
            return

        self.ctrl = Controller(str(cfg.CAN_CHANNEL))
        models = ["rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00", "rs-00"]
        host_id = int(getattr(cfg, "CAN_HOST_ID", 253))
        self.motors = []
        self.active_report_during_mit = False
        try:
            for mid, mod in enumerate(models, 1):
                self.motors.append(self.ctrl.add_robstride_motor(mid, host_id, mod))

            if self._dual is None:
                self._warm_reports()
            # The paired owner first identifies both buses with read-only queries.
            # After that it uses these same initialization methods on each hub.
            self._init_hold_state(self._read_angles(use_feedback=self._dual is None))
            if not self.passive and self._dual is None:
                self._clear_latched_faults()
                self._prepare_mit()
                self._sample_hold()
                self._enable_hold()
                self._select_reporting()
                self._verify_no_active_faults()
                self._thread = threading.Thread(target=self._control_loop, name="b601_mit_500hz", daemon=True)
                self._thread.start()
        except Exception:
            self._force_close()
            raise

    def _drain_rx(self, rounds: int = 4) -> None:
        if hasattr(self.ctrl, "poll_feedback_once"):
            for _ in range(max(1, int(rounds))):
                try:
                    self.ctrl.poll_feedback_once()
                except Exception:  # noqa: BLE001
                    if self._dual is not None:
                        raise

    def _warm_reports(self):
        for m in self.motors:
            if self._dual is not None:
                self._dual.require_running()
            if hasattr(m, "robstride_set_active_report"):
                try:
                    m.robstride_set_active_report(True)
                except Exception:  # noqa: BLE001
                    if self._dual is not None:
                        raise
            time.sleep(0.004)
            self._drain_rx(2)
        t_warm = time.perf_counter() + 0.25
        while time.perf_counter() < t_warm:
            self._drain_rx(4)
            time.sleep(0.004)

    def _read_angles(self, *, use_feedback=True):
        """The original 0.02 rad comparison selects the source. It is not a rejection limit."""
        raw_pos = []
        self._startup_readings = []
        timeouts = (500, 800, 1000) if use_feedback else (350, 700)
        side = getattr(self.cfg, "ARM_SIDE", "")
        side_label = "左臂 " if side == "left" else ("右臂 " if side == "right" else "")
        for mid, m in enumerate(self.motors, 1):
            last_err = None
            mech = None
            for attempt, timeout_ms in enumerate(timeouts):
                if use_feedback:
                    self._drain_rx(4 if attempt == 0 else 8)
                elif attempt > 0:
                    self._drain_rx(4)
                try:
                    mech = float(m.robstride_get_param_f32(0x7019, timeout_ms))
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    # Fail faster on motor 1 if the entire arm bus is unpowered / in E-stop.
                    if mid == 1 and not use_feedback and attempt >= 1:
                        break
                    time.sleep(0.012)
            if mech is None:
                raise RuntimeError(
                    f"{side_label}CAN {self.cfg.CAN_CHANNEL} motor {mid} did not answer mechPos (0x7019). "
                    f"Check 24V power, E-stop, and CAN wiring: {last_err}"
                ) from last_err
            if use_feedback:
                self._drain_rx(2)
            sn = _motor_snapshot(m) if use_feedback else None
            pos = float(sn.state.pos) if sn is not None and np.isfinite(sn.state.pos) else None
            use_report = pos is not None and abs(pos - mech) <= 0.02
            raw_pos.append(pos if use_report else mech)
            self._startup_readings.append(dict(joint=mid, mech_rad=mech, report_rad=pos,
                                               source="report" if use_report else "mechPos"))

        return raw_pos

    def _init_hold_state(self, raw_pos):
        q_mot0 = np.array(raw_pos[:6], float)
        self.origin_q_mot = q_mot0.copy()
        self.origin_g_rad = float(raw_pos[6])
        self.gmap = _GripperMap.bind_live(self.cfg.GRIPPER_GAP_RAD_TABLE, raw_pos[6])

        self.q_mot_meas = q_mot0.copy()
        self.dq_mot_meas = np.zeros(6)
        self.tau_mot_meas = self.gravity(q_mot0)
        self.last_tau_g = self.tau_mot_meas.copy()
        self.tau_delta_ema = np.zeros(6)
        self.tau_tare = np.zeros(6)

        self.g_rad_meas = float(raw_pos[6])
        self.g_vel_meas = 0.0
        self.g_tau_meas = 0.0
        self.g_tau_ema = 0.0
        self.g_tau_tare = 0.0
        self.fault_codes = np.zeros(7, dtype=int)

        # Hold exact current posture on enable (zero startup jump even if resting slightly outside nominal limit)
        self.q_mot_target = q_mot0.copy()
        self.q_mot_cmd = q_mot0.copy()
        self._traj: tuple[np.ndarray, float, float] | None = None  # (q_mot_traj, dt_s, t_start)

        # Gripper state machine ("position" vs "torque_ramp_hold") — keep current jaw opening on enable
        self._grip_mode = "position"
        self._grip_pos_traj: tuple[float, float, float, float] | None = None  # (start_rad, delta_rad, dur_s, t0)
        self.g_rad_cmd = float(raw_pos[6])
        self._grip_t0 = time.perf_counter()
        self._grip_empty_closed = False
        self._grip_in_contact = False

        self._stop = False
        self._thread: threading.Thread | None = None

    def _clear_latched_faults(self) -> None:
        """Single-arm pre-enable check: clear any stale latched RobStride fault before MIT enable (never calls disable())."""
        side = getattr(self.cfg, "ARM_SIDE", "")
        side_label = "左臂 " if side == "left" else ("右臂 " if side == "right" else "")
        cleared = False
        for mid, m in enumerate(self.motors, 1):
            sn = _motor_snapshot(m)
            fc = int(getattr(sn.state, "fault_code", 0) or 0) if sn is not None else 0
            if fc != 0:
                raw = 0
                if hasattr(m, "robstride_get_fault_report"):
                    try:
                        raw = int(m.robstride_get_fault_report()[0])
                    except Exception:  # noqa: BLE001
                        raw = 0
                detail = decode_robstride_fault(fc, raw)
                print(
                    f"[B601] 检测到 {side_label}J{mid} 锁存硬件故障 (fault={fc}, raw=0x{raw:08X}: {detail})，"
                    f"正在使能前执行 clear_error() 尝试清除...",
                    file=sys.stderr,
                    flush=True,
                )
                if hasattr(m, "clear_error"):
                    try:
                        m.clear_error()
                        cleared = True
                    except Exception as exc:  # noqa: BLE001
                        print(f"[B601] {side_label}J{mid} clear_error 失败: {exc}", file=sys.stderr, flush=True)
                time.sleep(0.02)
        if cleared:
            time.sleep(0.05)
            self._drain_rx(8)

    def _verify_no_active_faults(self) -> None:
        """Confirm all 6 arm joints are fault-free after enable so the arm never runs silently with a dead/fault-locked joint."""
        side = getattr(self.cfg, "ARM_SIDE", "")
        side_label = "左臂 " if side == "left" else ("右臂 " if side == "right" else "")
        for _ in range(4):
            self._drain_rx(4)
            time.sleep(0.01)
        bad: list[str] = []
        for idx, m in enumerate(self.motors):
            sn = _motor_snapshot(m)
            fc = int(getattr(sn.state, "fault_code", 0) or 0) if sn is not None else 0
            self.fault_codes[idx] = fc
            if idx < 6 and fc != 0:
                raw = 0
                if hasattr(m, "robstride_get_fault_report"):
                    try:
                        raw = int(m.robstride_get_fault_report()[0])
                    except Exception:  # noqa: BLE001
                        raw = 0
                detail = decode_robstride_fault(fc, raw)
                bad.append(f"J{idx + 1}(fault={fc}, raw=0x{raw:08X}: {detail})")
        if bad:
            raise RuntimeError(
                f"{side_label}存在未清除的电机硬件故障，无法正常出力：{', '.join(bad)}。"
                f"已阻止带病运行，请给机械臂断电重启并检查对应关节电机与供电。"
            )

    def motor_faults(self) -> list[dict]:
        """Non-blocking snapshot of any active hardware fault on arm joints J1..J6."""
        if self.shadow or self.passive:
            return []
        with self.lock:
            fcs = self.fault_codes[:6].copy()
        out: list[dict] = []
        for idx in range(6):
            fc = int(fcs[idx])
            if fc != 0:
                raw = 0
                if idx < len(self.motors) and hasattr(self.motors[idx], "robstride_get_fault_report"):
                    try:
                        raw = int(self.motors[idx].robstride_get_fault_report()[0])
                    except Exception:  # noqa: BLE001
                        raw = 0
                out.append(dict(joint=idx + 1, fault_code=fc, fault_raw=raw, detail=decode_robstride_fault(fc, raw)))
        return out

    def _prepare_mit(self):
        from motorbridge import Mode
        for m in self.motors:
            if self._dual is not None:
                self._dual.require_running()
            try:
                m.ensure_mode(Mode.MIT, 1000)
            except Exception:  # noqa: BLE001
                if self._dual is not None:
                    raise
            time.sleep(0.02)
        time.sleep(0.04)
        if hasattr(self.ctrl, "poll_feedback_once"):
            try:
                self.ctrl.poll_feedback_once()
            except Exception:  # noqa: BLE001
                if self._dual is not None:
                    raise

    def _sample_hold(self, samples=None):
        q_mot0 = self.origin_q_mot.copy()
        # Re-sample passive angle right before enable
        for i in range(6):
            sn = samples[i] if samples is not None else _motor_snapshot(self.motors[i])
            if sn is not None and np.isfinite(sn.state.pos):
                q_mot0[i] = float(sn.state.pos)
        gsn0 = samples[6] if samples is not None else _motor_snapshot(self.motors[6])
        g_hold0 = float(gsn0.state.pos) if (gsn0 is not None and np.isfinite(gsn0.state.pos)) else self.origin_g_rad
        self.q_mot_meas = q_mot0.copy()
        self.q_mot_target = q_mot0.copy()
        self.q_mot_cmd = q_mot0.copy()
        self.g_rad_meas = g_hold0
        self.g_rad_cmd = g_hold0

        self.last_tau_g = self.gravity(q_mot0)

    def _enable_hold(self):
        """Keep the measured joints and J7 opening. No home or open command here."""
        args = [(self.q_mot_cmd[i], 0., self.kp[i], self.kd[i], self.last_tau_g[i]) for i in range(6)]
        args.append((self.g_rad_cmd, 0., self.grip_kp, self.grip_kd, 0.))
        for i, (motor, command) in enumerate(zip(self.motors, args, strict=True)):
            if self._dual is not None:
                self._dual.before_enable(self, i)
            if motor.enable() is False:
                raise RuntimeError(f"{self.cfg.ARM_SIDE} J{i+1} 使能失败")
            if motor.send_mit(*map(float, command)) is False:
                raise RuntimeError(f"{self.cfg.ARM_SIDE} J{i+1} 保持失败")

    def _select_reporting(self):
        q_mot0, tau0, g_hold0 = self.q_mot_cmd, self.last_tau_g, self.g_rad_cmd
        # 2. Official RobStride MIT active-report handshake (from live_pour_session.py:activate):
        #    turn unsolicited 0x18 reporting OFF if MIT command->reply frames update feedback_sequence;
        #    otherwise re-enable active reporting so feedback never stalls.
        if all(hasattr(m, "robstride_set_active_report") for m in self.motors):
            for i in range(6):
                try:
                    self.motors[i].robstride_set_active_report(False)
                    self.motors[i].send_mit(float(q_mot0[i]), 0.0, float(self.kp[i]), float(self.kd[i]), float(tau0[i]))
                except Exception:  # noqa: BLE001
                    pass
            try:
                self.motors[6].robstride_set_active_report(False)
                self.motors[6].send_mit(g_hold0, 0.0, float(self.grip_kp), float(self.grip_kd), 0.0)
            except Exception:  # noqa: BLE001
                pass
            if hasattr(self.ctrl, "poll_feedback_once"):
                try:
                    self.ctrl.poll_feedback_once()
                except Exception:  # noqa: BLE001
                    pass
            seq_before = [getattr(_motor_snapshot(m), "feedback_sequence", 0) for m in self.motors]
            for _ in range(2):
                for i in range(6):
                    try:
                        self.motors[i].send_mit(float(q_mot0[i]), 0.0, float(self.kp[i]), float(self.kd[i]), float(tau0[i]))
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    self.motors[6].send_mit(g_hold0, 0.0, float(self.grip_kp), float(self.grip_kd), 0.0)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.002)
                if hasattr(self.ctrl, "poll_feedback_once"):
                    try:
                        self.ctrl.poll_feedback_once()
                    except Exception:  # noqa: BLE001
                        pass
            seq_after = [getattr(_motor_snapshot(m), "feedback_sequence", 0) for m in self.motors]
            if all(a > b for a, b in zip(seq_after, seq_before)):
                self.active_report_during_mit = False
            else:
                for m in self.motors:
                    try:
                        m.robstride_set_active_report(True)
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(0.015)
                if hasattr(self.ctrl, "poll_feedback_once"):
                    try:
                        self.ctrl.poll_feedback_once()
                    except Exception:  # noqa: BLE001
                        pass
                self.active_report_during_mit = True

    def mot_to_kin(self, q_mot: np.ndarray) -> np.ndarray:
        return self.kin_sign * (np.asarray(q_mot, float) - self.motor_zero)

    def kin_to_mot(self, q_kin: np.ndarray) -> np.ndarray:
        return (np.asarray(q_kin, float) / self.kin_sign) + self.motor_zero

    def _control_loop(self) -> None:
        """Continuous 500 Hz MIT + gravity loop matching Seeed RebotArmEndPose._loop_cb.
        Never exits and never disables motors on any transient bus/feedback/torque event."""
        _boost_realtime_thread()
        dual = self._dual
        rate_hz = max(100.0, float(getattr(self.cfg, "CONTROL_HZ", 500.0)))
        dt = 1.0 / rate_hz
        max_step_direct = max(0.3, float(getattr(self.cfg, "JOINT_SPEED_MAX", 0.3)) * 2.0) * dt
        next_t = time.perf_counter()

        while not self._stop:
            next_t += dt
            now = time.perf_counter()
            try:
                if hasattr(self.ctrl, "poll_feedback_once"):
                    try:
                        self.ctrl.poll_feedback_once()
                    except Exception as exc:
                        if dual is not None:
                            dual.trip(f"{self.cfg.ARM_SIDE} CAN poll: {exc}")

                with self.lock:
                    if dual is not None:
                        try:
                            samples = dual.feedback(self)
                        except Exception as exc:
                            dual.trip(str(exc))
                            samples = (None,) * 7
                    for i in range(6):
                        try:
                            sn = samples[i] if dual is not None else _motor_snapshot(self.motors[i])
                            if sn is not None and np.isfinite([sn.state.pos, sn.state.vel, sn.state.torq]).all():
                                self.q_mot_meas[i] = float(sn.state.pos)
                                self.dq_mot_meas[i] = float(sn.state.vel)
                                self.tau_mot_meas[i] = float(sn.state.torq)
                                self.fault_codes[i] = int(getattr(sn.state, "fault_code", 0) or 0)
                        except Exception:  # noqa: BLE001
                            pass

                    try:
                        gsn = samples[6] if dual is not None else _motor_snapshot(self.motors[6])
                        if gsn is not None and np.isfinite([gsn.state.pos, gsn.state.vel, gsn.state.torq]).all():
                            self.g_rad_meas = float(gsn.state.pos)
                            self.g_vel_meas = float(gsn.state.vel)
                            self.g_tau_meas = float(gsn.state.torq)
                            self.g_tau_ema = 0.85 * self.g_tau_ema + 0.15 * self.g_tau_meas
                            self.fault_codes[6] = int(getattr(gsn.state, "fault_code", 0) or 0)
                    except Exception:  # noqa: BLE001
                        pass

                    try:
                        tau_g = self.gravity(self.q_mot_meas)
                        if np.isfinite(tau_g).all():
                            self.last_tau_g = tau_g
                        else:
                            if dual is not None:
                                dual.trip(f"{self.cfg.ARM_SIDE} invalid gravity")
                            tau_g = self.last_tau_g
                    except Exception as exc:
                        if dual is not None:
                            dual.trip(f"{self.cfg.ARM_SIDE} gravity: {exc}")
                        tau_g = self.last_tau_g

                    self.tau_delta_ema = 0.88 * self.tau_delta_ema + 0.12 * (self.tau_mot_meas - tau_g)

                    # ---- 1. 6-DOF arm reference (official trajectory interpolation or smooth hold/step)
                    if dual is not None:
                        now = time.perf_counter()
                        dual.watch(self, now)
                    if self._traj is not None:
                        q_arr, traj_dt, t0 = self._traj
                        dur = (len(q_arr) - 1) * traj_dt
                        elapsed = max(0.0, now - t0)
                        if dual is not None and now < t0:
                            pass  # Retain the previous reference until the common release time.
                        elif elapsed >= dur or len(q_arr) <= 1:
                            self.q_mot_target = q_arr[-1].copy()
                            self.q_mot_cmd = self.q_mot_target.copy()
                            self._traj = None
                        else:
                            pf = elapsed / traj_dt
                            k = min(len(q_arr) - 2, int(pf))
                            frac = max(0.0, min(1.0, pf - k))
                            self.q_mot_cmd = (1.0 - frac) * q_arr[k] + frac * q_arr[k + 1]
                            self.q_mot_target = self.q_mot_cmd.copy()
                    else:
                        dq = np.clip(self.q_mot_target - self.q_mot_cmd, -max_step_direct, max_step_direct)
                        self.q_mot_cmd = self.q_mot_cmd + dq

                    q_send = self.q_mot_cmd.copy()
                    tau_send = tau_g.copy()

                    # ---- 2. Motor 7 gripper reference (calibrated position MIN_JERK vs torque_ramp_hold)
                    if self._grip_mode == "torque_ramp_hold":
                        u = min(1.0, max(0.0, (now - self._grip_t0) / self.grip_torque_ramp_s))
                        tau_mag = self.grip_startup_tau + (self.grip_hold_tau - self.grip_startup_tau) * _min_jerk(u)
                        gap_now = self.gmap.width_from_rad(self.g_rad_meas)
                        if gap_now <= self.gmap.min_gap + 0.003:
                            self._grip_empty_closed = True
                        elif gap_now > self.gmap.min_gap + 0.005:
                            self._grip_empty_closed = False

                        g_pos_send = float(self.g_rad_meas)
                        self.g_rad_cmd = g_pos_send
                        g_kp_send = 0.0
                        g_kd_send = self.grip_closing_kd
                        g_tau_send = 0.0 if self._grip_empty_closed else float(self.gmap.closing_sign * tau_mag)

                        closing_effort = self.gmap.closing_sign * self.g_tau_ema
                        ramp_done = (now - self._grip_t0) >= self.grip_torque_ramp_s
                        thresh = self.grip_release_tau if (self._grip_in_contact or ramp_done) else self.grip_contact_tau
                        self._grip_in_contact = (
                            (not self._grip_empty_closed)
                            and (gap_now > self.gmap.min_gap + max(self.grip_gap_tol, 0.004))
                            and (closing_effort >= thresh)
                            and (abs(self.g_vel_meas) <= 0.25)
                        )
                    else:
                        if self._grip_pos_traj is not None:
                            g0, dg, gdur, gt0 = self._grip_pos_traj
                            gu = (now - gt0) / max(gdur, 1e-4)
                            if gu >= 1.0:
                                self.g_rad_cmd = g0 + dg
                                self._grip_pos_traj = None
                            else:
                                self.g_rad_cmd = g0 + dg * _min_jerk(gu)
                        g_pos_send = float(self.g_rad_cmd)
                        g_kp_send = self.grip_kp
                        g_kd_send = self.grip_kd
                        g_tau_send = 0.0
                        self._grip_in_contact = False

                if dual is not None:
                    dual.transmit(self, q_send, tau_send, (g_pos_send, 0.0, g_kp_send, g_kd_send, g_tau_send))
                else:
                    for i in range(6):
                        try:
                            self.motors[i].send_mit(
                                float(q_send[i]), 0.0, float(self.kp[i]), float(self.kd[i]), float(tau_send[i])
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    try:
                        self.motors[6].send_mit(g_pos_send, 0.0, float(g_kp_send), float(g_kd_send), float(g_tau_send))
                    except Exception:  # noqa: BLE001
                        pass
            except Exception as exc:
                if dual is not None:
                    dual.trip(f"{self.cfg.ARM_SIDE} control loop: {exc}")

            rem = next_t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            elif rem < -0.02:
                next_t = time.perf_counter()

    # ------------------------------------------------------------------ arm trajectory & state API
    def read_q_kin(self) -> np.ndarray:
        if self.passive:
            pos = [float(self.motors[i].robstride_get_param_f32(0x7019, 200)) for i in range(6)]
            return self.mot_to_kin(np.array(pos, float))
        with self.lock:
            return self.mot_to_kin(self.q_mot_meas.copy())

    def send_q_kin(self, q_kin: np.ndarray) -> None:
        q_mot = np.clip(self.kin_to_mot(q_kin), self.mot_bounds[:, 0], self.mot_bounds[:, 1])
        with self.lock:
            self._traj = None
            self.q_mot_target = q_mot

    def start_trajectory(self, q_kin_traj: np.ndarray, dt_s: float = 0.01) -> None:
        arr_kin = np.atleast_2d(np.asarray(q_kin_traj, dtype=np.float64))
        q_mot_arr = np.clip(
            (arr_kin / self.kin_sign[None, :]) + self.motor_zero[None, :],
            self.mot_bounds[:, 0][None, :],
            self.mot_bounds[:, 1][None, :],
        )
        dt = max(0.002, float(dt_s))
        with self.lock:
            cur = self.q_mot_cmd.copy()
            lead_diff = float(np.max(np.abs(q_mot_arr[0] - cur)))
            if lead_diff > 0.005:
                max_vel = max(0.1, float(getattr(self.cfg, "JOINT_SPEED_MAX", 0.3)))
                t_join = max(0.08, 2.0 * lead_diff / max_vel)
                n_join = max(2, int(math.ceil(t_join / dt)))
                u = np.linspace(0.0, 1.0, n_join + 1)[:-1]
                s = np.array([_min_jerk(float(uk)) for uk in u], dtype=np.float64)
                join_q = cur[None, :] + s[:, None] * (q_mot_arr[0] - cur)[None, :]
                q_mot_arr = np.vstack([join_q, q_mot_arr])
            self._traj = (q_mot_arr, dt, time.perf_counter())

    def read_q_cmd_kin(self) -> np.ndarray:
        if self.passive:
            return self.read_q_kin()
        with self.lock:
            return self.mot_to_kin(self.q_mot_cmd.copy())

    def blend_trajectory(self, q_kin_traj: np.ndarray, dt_s: float = 0.01, blend_s: float = 0.18) -> None:
        """C2-continuous min-jerk cross-fade from any active trajectory onto a newly planned official MIN_JERK trajectory."""
        arr_kin = np.atleast_2d(np.asarray(q_kin_traj, dtype=np.float64))
        q_mot_new = np.clip(
            (arr_kin / self.kin_sign[None, :]) + self.motor_zero[None, :],
            self.mot_bounds[:, 0][None, :],
            self.mot_bounds[:, 1][None, :],
        )
        dt = max(0.002, float(dt_s))
        with self.lock:
            now = time.perf_counter()
            if self._traj is None:
                cur = self.q_mot_cmd.copy()
                lead_diff = float(np.max(np.abs(q_mot_new[0] - cur)))
                if lead_diff > 0.005:
                    max_vel = max(0.1, float(getattr(self.cfg, "JOINT_SPEED_MAX", 0.3)))
                    n_join = max(2, int(math.ceil(max(0.08, 2.0 * lead_diff / max_vel) / dt)))
                    u = np.linspace(0.0, 1.0, n_join + 1)[:-1]
                    s = np.array([_min_jerk(float(uk)) for uk in u], dtype=np.float64)
                    q_mot_new = np.vstack([cur[None, :] + s[:, None] * (q_mot_new[0] - cur)[None, :], q_mot_new])
                self._traj = (q_mot_new, dt, now)
                return

            old_arr, old_dt, old_t0 = self._traj
            n_blend = min(len(q_mot_new), max(4, int(round(float(blend_s) / dt))))
            blended = q_mot_new.copy()
            old_dur = max(0.0, (len(old_arr) - 1) * old_dt)
            for k in range(n_blend):
                tk = (now - old_t0) + k * dt
                if tk >= old_dur or len(old_arr) <= 1:
                    q_old_k = old_arr[-1]
                else:
                    pf = tk / old_dt
                    idx = min(len(old_arr) - 2, max(0, int(pf)))
                    frac = max(0.0, min(1.0, pf - idx))
                    q_old_k = (1.0 - frac) * old_arr[idx] + frac * old_arr[idx + 1]
                wk = _min_jerk(float(k) / float(max(1, n_blend - 1)))
                blended[k] = (1.0 - wk) * q_old_k + wk * q_mot_new[k]
            self._traj = (blended, dt, now)

    def trajectory_done(self) -> bool:
        with self.lock:
            return self._traj is None

    def stop_trajectory_and_hold(self) -> None:
        """Stop active trajectory and hold current posture under 500 Hz MIT + gravity (never disables motors)."""
        with self.lock:
            self._traj = None
            self.q_mot_target = self.q_mot_meas.copy()
            self.q_mot_cmd = self.q_mot_meas.copy()

    # ------------------------------------------------------------------ calibrated gripper API
    def read_width(self) -> float:
        if self.passive:
            r7 = float(self.motors[6].robstride_get_param_f32(0x7019, 200))
            return float(np.clip(self.gmap.width_from_rad(r7), 0.0, 0.090))
        with self.lock:
            return float(np.clip(self.gmap.width_from_rad(self.g_rad_meas), 0.0, 0.090))

    def set_gripper_position(self, gap_m: float) -> float:
        """Move jaws to calibrated gap_m using official MIN_JERK profile (kp=50.0, kd=4.0). Returns duration_s."""
        goal_rad = self.gmap.rad_from_gap(float(gap_m))
        with self.lock:
            start_rad = float(self.g_rad_meas if self._grip_mode != "position" else self.g_rad_cmd)
            delta = goal_rad - start_rad
            dur = max(
                0.02,
                1.875 * abs(delta) / self.grip_max_speed,
                math.sqrt(5.774 * abs(delta) / self.grip_max_accel),
            )
            self._grip_mode = "position"
            self._grip_empty_closed = False
            self._grip_in_contact = False
            self.g_rad_cmd = start_rad
            self._grip_pos_traj = (start_rad, delta, dur, time.perf_counter())
            return dur

    def start_gripper_torque_hold(self) -> None:
        """Close and hold with calibrated torque_ramp_hold (kp=0.0, kd=1.2, 1.0 -> 1.2 N*m MIN_JERK over 0.3s)."""
        with self.lock:
            self._grip_pos_traj = None
            self._grip_mode = "torque_ramp_hold"
            self._grip_t0 = time.perf_counter()
            self._grip_empty_closed = False
            self._grip_in_contact = False

    def in_torque_hold(self) -> bool:
        with self.lock:
            return self._grip_mode == "torque_ramp_hold"

    def gripper_status(self) -> dict:
        with self.lock:
            gap = self.gmap.width_from_rad(self.g_rad_meas)
            closing_tau = self.gmap.closing_sign * self.g_tau_ema
            return dict(
                mode=self._grip_mode,
                gap_m=float(gap),
                closing_torque_nm=float(closing_tau),
                in_contact=bool(self._grip_in_contact),
                empty_closed=bool(self._grip_empty_closed),
                vel_rad_s=float(self.g_vel_meas),
                elapsed_s=float(time.perf_counter() - self._grip_t0),
            )

    def send_half_gap(self, h: float) -> None:
        with self.lock:
            if self._grip_mode == "torque_ramp_hold":
                return
        self.set_gripper_position(2.0 * float(h))

    # ------------------------------------------------------------------ force / tactile estimation
    def tare(self) -> None:
        time.sleep(0.08)
        with self.lock:
            self.tau_tare = self.tau_delta_ema.copy()
            self.g_tau_tare = float(self.g_tau_ema)

    def external_force_base(self) -> np.ndarray:
        """(3,) force the outside world exerts on the arm at TCP, N, base frame."""
        with self.lock:
            q_kin = self.mot_to_kin(self.q_mot_meas.copy())
            dtau = (self.tau_delta_ema - self.tau_tare).copy()
        _, J = self.rm.jacobian(q_kin)
        Jv_mot = J[:3, :] * self.kin_sign[None, :]
        rhs = -dtau
        lam = 0.08
        return np.linalg.solve(Jv_mot @ Jv_mot.T + (lam ** 2) * np.eye(3), Jv_mot @ rhs)

    def estimated_touch_G(self) -> np.ndarray:
        """(3, 3) finger force estimate in G from calibrated motor 7 torque_ramp_hold + tared arm force."""
        with self.lock:
            q_kin = self.mot_to_kin(self.q_mot_meas.copy())
            mode = self._grip_mode
            in_contact = self._grip_in_contact
            empty_closed = self._grip_empty_closed
            closing_tau = self.gmap.closing_sign * self.g_tau_ema
            tau_close_tared = self.gmap.closing_sign * (self.g_tau_ema - self.g_tau_tare)
            width = self.gmap.width_from_rad(self.g_rad_meas)

        f_ext_w = self.external_force_base()
        R_G = self.rm.fk(q_kin)[:3, :3]
        f_G = R_G.T @ f_ext_w
        F = np.zeros((3, 3), float)

        if mode == "torque_ramp_hold":
            if in_contact and not empty_closed:
                # ~25% rack-and-pinion efficiency maps 1.2 N*m motor hold torque -> ~12 N balanced pad normal force
                f_pad = float(np.clip(closing_tau * 10.0, 2.0, 18.0))
                F[0, 0], F[1, 0] = f_pad, -f_pad
                tang = np.clip(f_G[1:3], -10.0, 10.0)
                F[0, 1:3] = 0.5 * tang
                F[1, 1:3] = 0.5 * tang
        else:
            if width < 0.016:
                # Closed-jaw fingertip push / press
                F[2, :] = np.clip(f_G, -15.0, 15.0)
            else:
                deadband = float(getattr(self.cfg, "GRIPPER_FRICTION_DEADBAND_NM", 0.35))
                f_pad = max(0.0, (tau_close_tared - deadband) * 10.0)
                if f_pad > 0.5:
                    f_pad = min(f_pad, 18.0)
                    F[0, 0], F[1, 0] = f_pad, -f_pad
                    tang = np.clip(f_G[1:3], -10.0, 10.0)
                    F[0, 1:3] = 0.5 * tang
                    F[1, 1:3] = 0.5 * tang
        return F

    def release(self) -> None:
        with self._guard:
            self.refs -= 1
            if self.refs > 0 or self.closed:
                return
            self.closed = True
        self._force_close()

    def _force_close(self) -> None:
        """Stop the host loop and close the PCAN handle WITHOUT sending disable(), so motors hold their last MIT command."""
        self._stop = True
        t = getattr(self, "_thread", None)
        if t is not None and t.is_alive():
            t.join(timeout=0.5)
        for m in getattr(self, "motors", []):
            try:
                m.close()
            except Exception:  # noqa: BLE001
                pass
        ctrl = getattr(self, "ctrl", None)
        if ctrl is not None:
            try:
                ctrl.close_bus()
            except Exception:  # noqa: BLE001
                pass
            try:
                ctrl.close()
            except Exception:  # noqa: BLE001
                pass


class Arm:
    """reBot B601-RS."""

    def __init__(self, cfg):
        self.hub = _B601Hub.acquire(cfg)

    def origin_q(self) -> np.ndarray:
        return self.hub.mot_to_kin(self.hub.origin_q_mot.copy())

    def read_q(self) -> np.ndarray:
        return self.hub.read_q_kin()

    def send_q(self, q: np.ndarray) -> None:
        self.hub.send_q_kin(q)

    def read_q_cmd(self) -> np.ndarray:
        return self.hub.read_q_cmd_kin()

    def snapshot_trajectory(self):
        # Scheduled arrays are immutable after publication.
        with self.hub.lock:
            return self.hub._traj

    def install_revision(self, revision):
        from tracking_motion import install
        return install(self.hub, revision)

    def start_trajectory(self, q_kin_traj: np.ndarray, dt_s: float = 0.01) -> None:
        self.hub.start_trajectory(q_kin_traj, dt_s)

    def blend_trajectory(self, q_kin_traj: np.ndarray, dt_s: float = 0.01, blend_s: float = 0.18) -> None:
        self.hub.blend_trajectory(q_kin_traj, dt_s=dt_s, blend_s=blend_s)

    def trajectory_done(self) -> bool:
        return self.hub.trajectory_done()

    def stop_trajectory_and_hold(self) -> None:
        self.hub.stop_trajectory_and_hold()

    def motor_faults(self) -> list[dict]:
        return self.hub.motor_faults()

    def external_force(self) -> np.ndarray:
        return self.hub.external_force_base()

    def close(self) -> None:
        self.hub.release()


class Gripper:
    """gripper_cheap, driven by RobStride motor 7 on the same PCAN bus."""

    def __init__(self, cfg):
        self.hub = _B601Hub.acquire(cfg)

    def read_width(self) -> float:
        return self.hub.read_width()

    def set_position_gap(self, gap_m: float) -> float:
        return self.hub.set_gripper_position(gap_m)

    def start_torque_hold(self) -> None:
        self.hub.start_gripper_torque_hold()

    def in_torque_hold(self) -> bool:
        return self.hub.in_torque_hold()

    def status(self) -> dict:
        return self.hub.gripper_status()

    def send_half_gap(self, h: float) -> None:
        self.hub.send_half_gap(h)

    def close(self) -> None:
        self.hub.release()


class Touch:
    """Finger tactile feedback: supports dedicated 3-axis pad sensor or motor-torque estimation fallback."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.mode = getattr(cfg, "TOUCH_MODE", None)
        if self.mode not in ("motor_estimate", "sensor"):
            raise RuntimeError("TOUCH_MODE in config.py must be 'sensor' or 'motor_estimate'")
        self.hub = _B601Hub.acquire(cfg)
        self._sensor = None
        if self.mode == "sensor":
            factory = getattr(cfg, "TOUCH_SENSOR_FACTORY", None)
            if factory is None:
                raise RuntimeError("TOUCH_MODE='sensor' requires TOUCH_SENSOR_FACTORY in config.py")
            self._sensor = factory(cfg)

    def tare(self) -> None:
        self.hub.tare()
        if self._sensor is not None and hasattr(self._sensor, "tare"):
            self._sensor.tare()

    def read(self) -> np.ndarray:
        if self._sensor is not None:
            return np.asarray(self._sensor.read(), float).reshape(3, 3)
        return self.hub.estimated_touch_G()

    def close(self) -> None:
        if self._sensor is not None and hasattr(self._sensor, "close"):
            self._sensor.close()
        self.hub.release()


class Camera:
    """Intel RealSense camera ("front" = D435i, "wrist" = D405) selected unambiguously by serial number."""

    @staticmethod
    @contextmanager
    def _uvc_open_lock():
        """Serialize Windows UVC pipeline.start() across dual-arm worker processes to avoid MediaFoundation startup races."""
        import tempfile
        lock_path = Path(tempfile.gettempdir()) / "semcon-realsense-uvc-open.lock"
        with lock_path.open("a+b") as fh:
            deadline = time.monotonic() + 20.0
            locked = False
            while time.monotonic() < deadline:
                try:
                    fh.seek(0)
                    if os.name == "nt":
                        import msvcrt
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    time.sleep(0.08)
            try:
                yield
            finally:
                if locked:
                    try:
                        fh.seek(0)
                        if os.name == "nt":
                            import msvcrt
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass

    def __init__(self, name: str, cfg):
        import pyrealsense2 as rs

        if name not in ("front", "wrist"):
            raise ValueError(f"Unknown camera name: {name!r}")
        self.name = name
        spec = cfg.FRONT if name == "front" else cfg.WRIST
        serial = str(cfg.FRONT_SERIAL if name == "front" else cfg.WRIST_SERIAL or "").strip()
        if not serial:
            raise RuntimeError(f"Missing {'FRONT_SERIAL' if name == 'front' else 'WRIST_SERIAL'} in config.py")

        self.W, self.H, self.fps = int(spec["W"]), int(spec["H"]), int(spec["fps"])
        self._rs = rs
        self.pipe = rs.pipeline()
        profile = None
        last_err = None
        with self._uvc_open_lock():
            for fps_try in dict.fromkeys((self.fps, 15, 10, 6)):
                try:
                    rs_cfg = rs.config()
                    rs_cfg.enable_device(serial)
                    rs_cfg.enable_stream(rs.stream.color, self.W, self.H, rs.format.rgb8, int(fps_try))
                    rs_cfg.enable_stream(rs.stream.depth, self.W, self.H, rs.format.z16, int(fps_try))
                    profile = self.pipe.start(rs_cfg)
                    # Confirm first hardware frame arrives before releasing the UVC startup lock
                    self.pipe.wait_for_frames(5000)
                    self.fps = int(fps_try)
                    break
                except RuntimeError as e:
                    last_err = e
                    try:
                        self.pipe.stop()
                    except Exception:  # noqa: BLE001
                        pass
                    self.pipe = rs.pipeline()
        if profile is None:
            raise RuntimeError(f"Could not start RealSense '{name}' ({serial}) at {self.W}x{self.H}: {last_err}")
        self.align = rs.align(rs.stream.color)
        self.depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self._K = np.array([[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]], float)

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._seq = 0
        self._received_monotonic_s = 0.0
        self._rgb: np.ndarray | None = None
        self._depth: np.ndarray | None = None
        self._stop = False
        self._err: str | None = None
        self._thread = threading.Thread(target=self._grab_loop, name=f"rs_{name}", daemon=True)
        self._thread.start()

        # Warm up auto-exposure across the first few frames
        for _ in range(5):
            self.read_rgbd()

    def _grab_loop(self) -> None:
        timeouts = 0
        while not self._stop:
            try:
                frames = self.pipe.wait_for_frames(5000)
                timeouts = 0
                received = time.monotonic()
                aligned = self.align.process(frames)
                cf, df = aligned.get_color_frame(), aligned.get_depth_frame()
                if not cf or not df:
                    continue
                rgb = np.asanyarray(cf.get_data()).copy()
                raw_d = np.asanyarray(df.get_data()).astype(np.float32) * self.depth_scale
                raw_d[~np.isfinite(raw_d) | (raw_d <= 0.0)] = 0.0
                with self._cond:
                    self._rgb = rgb
                    self._depth = raw_d
                    self._seq += 1
                    self._received_monotonic_s = received
                    self._cond.notify_all()
            except Exception as e:  # noqa: BLE001
                if self._stop:
                    return
                timeouts += 1
                if timeouts < 3 and "Frame didn't arrive" in str(e):
                    continue
                with self._cond:
                    self._err = f"{type(e).__name__}: {e}"
                    self._cond.notify_all()
                return

    def intrinsics(self) -> np.ndarray:
        return self._K.copy()

    def read_rgbd(self) -> tuple[np.ndarray, np.ndarray]:
        """Wait for a frame exposed strictly after this call began (at least 2 new frame arrivals so rolling shutter is post-stop)."""
        with self._cond:
            target_seq = self._seq + 2
            deadline = time.monotonic() + 6.0
            while self._seq < target_seq and self._err is None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"RealSense '{self.name}' timed out waiting for fresh RGB-D frame")
                self._cond.wait(rem)
            if self._err is not None:
                raise RuntimeError(f"RealSense '{self.name}' error: {self._err}")
            return self._rgb.copy(), self._depth.copy()

    def latest_rgbd_with_seq(self) -> tuple[np.ndarray, np.ndarray, int, float] | None:
        """Atomic snapshot with host arrival time. Never serve a failed stream's last frame."""
        with self._cond:
            if self._stop or self._err is not None or self._rgb is None or self._depth is None:
                return None
            return self._rgb.copy(), self._depth.copy(), self._seq, self._received_monotonic_s

    def latest_rgbd(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Non-blocking snapshot of the latest aligned RGB-D frame (~0.05 ms) for 20-30 Hz live object tracking."""
        with self._lock:
            if self._rgb is None or self._depth is None:
                return None
            return self._rgb.copy(), self._depth.copy()

    def latest_rgb(self) -> np.ndarray:
        with self._lock:
            if self._rgb is None:
                return np.zeros((self.H, self.W, 3), np.uint8)
            return self._rgb.copy()

    def close(self) -> None:
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self.pipe.stop()
        except Exception:  # noqa: BLE001
            pass
