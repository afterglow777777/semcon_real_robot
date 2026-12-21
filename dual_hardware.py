"""Opt-in paired B601 driver. Construction never opens a CAN device.

The two servo threads share a latched software stop. Holding depends on working
power, motors and buses. This cannot substitute for an independent emergency stop.
"""
from contextlib import contextmanager
from copy import deepcopy
import threading
import time
from types import SimpleNamespace
import warnings

import numpy as np

import drivers
from dual_motion import JOIN_MAX, JOIN_THRESHOLD, START_ERROR, validate_start_join


SIDES = ("left", "right")
_CHANNELS = {"left": "can1@1000000", "right": "can0@1000000"}
_MAX_AGE = .100  # seconds, also bounds a stalled servo thread or sequence


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _side_config(cfg, side, guard):
    profile = deepcopy(cfg._CELL_PROFILES[side])
    _require(profile["can_channel"] == _CHANNELS[side], f"{side} 与现场确认的 CAN 映射不符")
    arm = SimpleNamespace(**vars(cfg))
    arm.ARM_SIDE, arm._P, arm._dual = side, profile, guard
    for k, v in profile.items():
        if k != "gripper":
            setattr(arm, k.upper(), v)
    arm._G = arm.GRIPPER_SPEC = profile["gripper"]
    names = {"kp": "MIT_KP", "kd": "MIT_KD", "gap_m_motor_rad": "GAP_RAD_TABLE",
             "settle_velocity_rad_s": "SETTLE_VEL_RAD_S"}
    for k, v in arm._G.items():
        setattr(arm, "GRIPPER_" + names.get(k, k.upper()), v)
    return arm


def _bounds(h, mot, tolerance=0.):
    kin = h.mot_to_kin(mot)
    return (np.isfinite(mot).all() and np.isfinite(kin).all()
            and (mot >= h.mot_bounds[:, 0] - tolerance).all()
            and (mot <= h.mot_bounds[:, 1] + tolerance).all()
            and (kin >= np.asarray(h.cfg.Q_LOWER) - tolerance).all()
            and (kin <= np.asarray(h.cfg.Q_UPPER) + tolerance).all())


def _probe(h, raw):
    side = h.cfg.ARM_SIDE
    _require(np.isfinite(raw).all(), f"{side} J{int(np.argmax(~np.isfinite(raw)))+1} 位置无效")
    if not _bounds(h, raw[:6], START_ERROR):
        kin = h.mot_to_kin(raw[:6])
        for axis, motor in enumerate(raw[:6]):
            lo, hi = h.mot_bounds[axis]
            qlo, qhi = h.cfg.Q_LOWER[axis], h.cfg.Q_UPPER[axis]
            if not (lo-START_ERROR <= motor <= hi+START_ERROR and qlo-START_ERROR <= kin[axis] <= qhi+START_ERROR):
                raise RuntimeError(f"{side} J{axis+1} 位置越界，电机角 {motor:.5f} rad，标定范围 [{lo}, {hi}]，"
                                   f"模型角 {kin[axis]:.5f} rad，范围 [{qlo}, {qhi}]，请核对通道和零位")
    angle = raw[6] - h.gmap.offset
    _require(min(h.gmap.rads) - .1 <= angle <= max(h.gmap.rads) + .1
             and abs(raw[6]) <= drivers.MIT_POS_LIMIT_RAD,
             f"{side} J7 夹爪角度 {raw[6]:.5f} rad 超出标定范围")


class _Interlock:
    """No servo thread ever takes a peer's lock."""

    def __init__(self):
        self.hubs = {}
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.reason = ""
        self.monitor = False
        self.activation_started = False

    def trip(self, reason):
        with self.lock:
            if not self.stopped.is_set():
                self.reason = str(reason) or "双臂联停"
                self.stopped.set()

    def require_running(self):
        _require(not self.stopped.is_set(), self.reason)

    def before_enable(self, h, index):
        self.require_running()
        side = h.cfg.ARM_SIDE
        if index > 0 and time.perf_counter() - h._advanced[index] >= 0.5 * _MAX_AGE:
            if hasattr(h.ctrl, "poll_feedback_once"):
                for _ in range(4):
                    h.ctrl.poll_feedback_once()
            self.feedback(h)
        _require(time.perf_counter() - h._advanced[index] < _MAX_AGE,
                 f"{side} J{index+1} 使能前反馈过期")
        self.activation_started = True

    def feedback(self, h):
        """Check every motor, including J7, before using this cycle's feedback."""
        samples = tuple(drivers._motor_snapshot(m) for m in h.motors)
        now = time.perf_counter()
        for i, sn in enumerate(samples):
            label = f"{h.cfg.ARM_SIDE} J{i+1}"
            _require(sn is not None, f"{label} 无反馈")
            state = sn.state
            age, seq = float(sn.feedback_age_s), int(sn.feedback_sequence)
            _require(state.fault_code == 0, f"{label} 故障 {state.fault_code}")
            _require(np.isfinite([state.pos, state.vel, state.torq]).all()
                     and abs(state.pos) <= drivers.MIT_POS_LIMIT_RAD, f"{label} 反馈无效")
            _require(0 <= age < _MAX_AGE and seq > 0 and seq >= h._seq[i],
                     f"{label} 反馈过期或序号回退")
            if seq != h._seq[i]:
                h._seq[i] = seq
                h._advanced[i] = now - age
            _require(now - h._advanced[i] < _MAX_AGE, f"{label} 反馈序号停滞")
        return samples

    def check_threads(self, now):
        for side, h in self.hubs.items():
            _require(not h.closed and not h._stop and h._thread.is_alive()
                     and now - h._heartbeat < _MAX_AGE, f"{side} 控制线程停止或超时")

    def watch(self, h, now):
        if self.monitor and not self.stopped.is_set():
            try:
                self.check_threads(now)
            except Exception as exc:
                self.trip(exc)
        if self.stopped.is_set():
            self.freeze(h)

    @staticmethod
    def freeze(h):
        with h.lock:
            if not h._frozen:
                h.stop_trajectory_and_hold()
                h._grip_pos_traj = None
                h._frozen = True
                if h._grip_mode == "position":
                    h.g_rad_cmd = h.g_rad_meas
            if h._grip_mode == "torque_ramp_hold" and (not h._grip_in_contact or h._grip_empty_closed):
                h._grip_mode = "position"
                h.g_rad_cmd = h.g_rad_meas

    def transmit(self, h, q, tau, grip):
        """Check the shared latch between CAN frames, including a mid-cycle trip."""
        holding = self.stopped.is_set()
        success = True
        for i, motor in enumerate(h.motors):
            if time.perf_counter() - h._heartbeat >= _MAX_AGE:
                self.trip(f"{h.cfg.ARM_SIDE} CAN 发送超时")
            if self.stopped.is_set():
                self.freeze(h)
                q = h.q_mot_cmd
                if h._grip_mode == "position":
                    grip = (h.g_rad_cmd, 0., h.grip_kp, h.grip_kd, 0.)
            args = (q[i], 0., h.kp[i], h.kd[i], tau[i]) if i < 6 else grip
            try:
                _require(motor.send_mit(*map(float, args)) is not False, "send_mit failed")
            except Exception as exc:
                self.trip(f"{h.cfg.ARM_SIDE} J{i+1} CAN 发送失败 {exc}")
                success = False
        if success:
            h._heartbeat = time.perf_counter()
            if holding:
                h._hold_sent.set()
            elif not h._ready.is_set() and all(a > b for a, b in zip(h._seq, h._probe_seq)):
                h._ready.set()


class DualHardware:
    def __init__(self, cfg):
        self.cfg = cfg
        self.guard = _Interlock()
        self.hubs = self.guard.hubs
        self._actions = threading.RLock()
        self._connected = False
        self.startup = {}

    def _read_hold(self, h):
        """Resample at the current angle using the same handover as the single-arm driver."""
        self.guard.require_running()
        for _ in range(8):
            h.ctrl.poll_feedback_once()
        samples = self.guard.feedback(h)
        h._sample_hold(samples)
        side = h.cfg.ARM_SIDE
        raw = np.r_[h.q_mot_cmd, h.g_rad_cmd]
        # Use the same encoder-wrap binding also for the final J7 sample.
        h.gmap = drivers._GripperMap.bind_live(h.cfg.GRIPPER_GAP_RAD_TABLE, h.g_rad_cmd)
        self.startup[side].update(hold_rad=raw.tolist(),
                                  velocity_rad_s=[float(sn.state.vel) for sn in samples])
        _probe(h, raw)
        _require(np.isfinite(np.r_[h.last_tau_g, h.kp, h.kd, h.grip_kp, h.grip_kd]).all(),
                 f"{side} 重力补偿或增益无效")

    def connect(self):
        with self._actions:
            self.guard.require_running()
            _require(not self._connected, "双臂已连接")
            _require(getattr(self.cfg, "DUAL_CAN_CONFIRMED", False) is True,
                     "须现场确认左 can1 右 can0 后才能接通双臂")
            _require(not getattr(self.cfg, "SHADOW_DRY_RUN", False)
                     and not getattr(self.cfg, "PASSIVE_READ_ONLY", False), "当前配置禁止使能")
            drivers._boost_realtime_thread()
            configs = {s: _side_config(self.cfg, s, self.guard) for s in SIDES}
            try:
                # Keep the probed handles for the entire session, never reopen
                # after validation or auto-swap devices based on a guessed pose.
                poses = {}
                for side, cfg in configs.items():
                    self.guard.require_running()
                    h = self.hubs[side] = drivers._B601Hub.acquire(cfg)
                    h._frozen = False
                    h._hold_sent = threading.Event()
                    h._ready = threading.Event()
                    h._seq = [0] * 7
                    h._advanced = [0.] * 7
                    raw = poses[side] = np.r_[h.origin_q_mot, h.origin_g_rad]
                    self.startup[side] = dict(channel=cfg.CAN_CHANNEL, probe_rad=raw.tolist())
                    _probe(h, raw)
                _require(not np.allclose(poses["left"], poses["right"], atol=1e-5, rtol=0),
                         "两通道返回相同位置，需排查重复 CAN 设备")
                # The folded wrists have distinct encoder zeros. A reversed
                # signature is grounds to refuse, never to remap automatically.
                _require(not (abs(poses["left"][5] - configs["right"].MOTOR_ZERO_RAD[5]) < .1 and
                              abs(poses["right"][5] - configs["left"].MOTOR_ZERO_RAD[5]) < .1),
                         "腕部零位疑似左右相反，请现场核对 CAN 通道")

                # Reuse the same report warm-up, angle selection, mode timing,
                # instantaneous hold and MIT reply selection as one arm.
                for side, h in self.hubs.items():
                    h._warm_reports()
                    h._init_hold_state(h._read_angles())
                    self.startup[side]["readings"] = h._startup_readings
                    h._prepare_mit()
                # Both buses must be healthy before the first enable. Sample each
                # again at handover, never compare to the earlier bus probe.
                for h in self.hubs.values():
                    self._read_hold(h)
                for side, h in self.hubs.items():
                    self._read_hold(h)
                    h._enable_hold()
                    h._select_reporting()
                    self.startup[side]["active_report_during_mit"] = h.active_report_during_mit
                    h.ctrl.poll_feedback_once()
                    self.guard.feedback(h)
                    h._probe_seq = tuple(h._seq)
                    h._heartbeat = time.perf_counter()
                    h._thread = threading.Thread(target=h._control_loop, name=f"dual_mit_{side}", daemon=True)
                    h._thread.start()
                self.guard.monitor = True
                wait_ready_s = max(_MAX_AGE, 0.25)
                for side, h in self.hubs.items():
                    if not h._ready.wait(wait_ready_s):
                        self.guard.require_running()
                        raise RuntimeError(f"{side} 使能后无完整反馈")
                self._connected = True
                with self._pair():
                    pass
            except BaseException as exc:
                self.stop(str(exc))
                self.close()
                if self.guard.activation_started:
                    raise RuntimeError(f"已尝试使能部分或全部电机，请核查现场。{exc}") from exc
                raise

    @contextmanager
    def _pair(self, read_only=False):
        with self._actions:
            _require(self._connected, "双臂尚未接通")
            try:
                with self.hubs["left"].lock, self.hubs["right"].lock:
                    self.guard.check_threads(time.perf_counter())
                    for h in self.hubs.values():
                        samples = self.guard.feedback(h)
                        for i, sn in enumerate(samples[:6]):
                            h.q_mot_meas[i] = sn.state.pos
                            h.dq_mot_meas[i] = sn.state.vel
                            h.tau_mot_meas[i] = sn.state.torq
                        gripper = samples[6].state
                        h.g_rad_meas, h.g_vel_meas, h.g_tau_meas = gripper.pos, gripper.vel, gripper.torq
                    if not read_only:
                        self.guard.require_running()
                    yield
            except BaseException as exc:
                self.stop(str(exc))
                raise

    def snapshot(self):
        with self._pair(read_only=True):
            result = {}
            for side, h in self.hubs.items():
                row = h.gripper_status()
                q, cmd = h.mot_to_kin(h.q_mot_meas), h.mot_to_kin(h.q_mot_cmd)
                dq, force = h.kin_sign * h.dq_mot_meas, h.external_force_base()
                _require(np.isfinite(np.r_[q, cmd, dq, force, row["gap_m"], row["vel_rad_s"],
                                          row["closing_torque_nm"]]).all(), f"{side} 实测状态无效")
                row.update(q=q.tolist(), q_cmd=cmd.tolist(), dq=dq.tolist(), external_force_n=force.tolist(),
                           position_done=h._grip_pos_traj is None,
                           stopped=self.guard.stopped.is_set(), stop_reason=self.guard.reason)
                result[side] = row
            return result

    def start(self, paths, dt_s):
        return self._start(paths, dt_s, join=False)

    def join_start(self, paths, dt_s):
        """Only a checked, synchronized lead-in from the exact held command."""
        return self._start(paths, dt_s, join=True)

    def _start(self, paths, dt_s, *, join):
        with self._pair():
            dt = float(dt_s)
            _require(np.isfinite(dt) and dt >= .002 and set(paths) == set(SIDES), "双臂采样参数无效")
            if join:
                validate_start_join(paths, dt)
            trajectories = {}
            for side, h in self.hubs.items():
                q = np.asarray(paths[side], dtype=float)
                _require(q.ndim == 2 and q.shape[1] == 6 and len(q) >= 2, f"{side} 轨迹形状无效")
                _require(h._traj is None and h._grip_pos_traj is None, f"{side} 上一指令未完成")
                _require(h._grip_mode == "position" or (h._grip_in_contact and not h._grip_empty_closed),
                         f"{side} 夹持尚未确认")
                mot = h.kin_to_mot(q)
                if join:
                    _require(np.max(np.abs(h.q_mot_cmd - mot[0])) <= 1e-9,
                             f"{side} 接入起点与保持位置不符")
                    _require(_bounds(h, mot[-1], 1e-10), f"{side} 接入终点超出关节或电机范围")
                else:
                    _require(_bounds(h, mot), f"{side} 轨迹超出关节或电机范围")
                _require(np.max(np.abs(np.diff(q, axis=0))) <= h.cfg.JOINT_SPEED_MAX * dt + 1e-10,
                         f"{side} 轨迹速度超限")
                _require(np.max(np.abs(h.q_mot_cmd - mot[0])) <= JOIN_THRESHOLD + 1e-10
                         and np.max(np.abs(h.q_mot_meas - mot[0])) <= JOIN_MAX + 1e-10, f"{side} 轨迹起点已过期")
                trajectories[side] = mot
            _require(len(trajectories["left"]) == len(trajectories["right"]), "双臂采样数不一致")
            self.guard.check_threads(time.perf_counter())
            self.guard.require_running()
            t0 = time.perf_counter() + .020
            for side, h in self.hubs.items():
                h._traj = (trajectories[side], dt, t0)
            return t0

    def done(self):
        with self._pair():
            return all(h.trajectory_done() for h in self.hubs.values())

    def grip(self, side, mode, width=None):
        with self._pair():
            _require(all(h._traj is None for h in self.hubs.values()), "运动中禁止切换夹爪")
            h = self.hubs[side]
            _require(h._grip_pos_traj is None, f"{side} 夹爪尚未停止")
            if mode == "squeeze":
                _require(h._grip_mode == "position", f"{side} 不能重复发出夹紧指令")
                h.start_gripper_torque_hold()
            else:
                _require(mode == "position" and h.gmap.min_gap <= float(width) <= h.gmap.max_gap,
                         f"{side} 夹爪指令无效")
                return h.set_gripper_position(float(width))

    def stop(self, reason):
        self.guard.trip(reason)
        for h in tuple(self.hubs.values()):
            # A wedged CAN read must not block stopping its peer. A busy servo
            # also observes the latch before the next frame it can transmit.
            if h._thread is not None and h.lock.acquire(timeout=.01):
                try:
                    self.guard.freeze(h)
                finally:
                    h.lock.release()

    def close(self):
        self.stop("双臂连接关闭")
        with self._actions:
            self._connected = self.guard.monitor = False
            for h in self.hubs.values():
                if h._thread is not None and h._thread.is_alive():
                    if not h._hold_sent.wait(_MAX_AGE):
                        warnings.warn(f"{h.cfg.ARM_SIDE} 未确认发送保持指令，请检查现场", RuntimeWarning)
                h.release()
            self.hubs.clear()
