"""Resident two-arm console. An uploaded trajectory or a replay file can never trigger motion."""
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import secrets
import threading
import time

import numpy as np

from run_real import C
from dual_execution import (EXPIRY, SIDES, PhaseRunner, check, compile_program, require_same_scene,
                            same_start, validate_snapshot)
from semcon.v3.brain import plain


@dataclass
class Candidate:
    folder: Path
    reference: tuple
    snapshot: dict
    task: str
    program: object = None
    token: str = ""
    expires: float = 0

    def validate(self, pair, phase):
        self.program = compile_program(pair, phase, self.snapshot)
        return self.program.checks


class LiveSession:
    def __init__(self, engine):
        self.engine = engine
        self.hw = None
        self.session = secrets.token_urlsafe(24)
        self.channels = {s: C._CELL_PROFILES[s]["can_channel"] for s in SIDES}
        self.connected = self.connecting = self.executing = False
        self.cancel = threading.Event()
        self.closed = threading.Event()
        self.watcher = None
        self.pending = None
        self.fault = ""
        self.connect_error = ""
        self.probe = {}
        self.feedback = {}
        self.held = dict.fromkeys(SIDES)
        self.history = []
        self.last_seen = 0.

    def status(self):
        # Caller holds engine.lock. A status read can never connect to hardware.
        self.last_seen = time.monotonic()
        if self.pending and self.last_seen > self.pending.expires:
            self.pending = None
            self.engine.state["stage_label"] = "本拍确认已过期，请重新规划"
        return dict(session=self.session, channels=self.channels, connected=self.connected,
                    connecting=self.connecting, executing=self.executing, fault=self.fault,
                    connect_error=self.connect_error, probe=plain(self.probe),
                    ticket=self.pending.token if self.pending and not self.fault else "",
                    held={s: getattr(o, "name", None) for s, o in self.held.items()},
                    feedback=plain(self.feedback))

    def guard(self):
        check(not self.cancel.is_set() and not self.closed.is_set() and not self.fault, "双臂已停止")
        check(time.monotonic() - self.last_seen < 4., "控制台心跳中断")
        check(self.engine.camera and self.engine.camera.healthy(), "前置相机已断开")

    def latch(self, reason):
        self.cancel.set()
        self.fault = self.fault or str(reason) or "双臂停止"
        self.pending = None
        if self.hw is not None:
            try:
                self.hw.stop(self.fault)
            except Exception as exc:
                self.fault += f"，软件停止未确认，请使用硬件急停。{exc}"

    def _watch(self):
        while not self.closed.wait(.1):
            if self.fault:
                return
            if self.executing:
                continue
            try:
                snapshot = self.hw.snapshot()
                with self.engine.lock:
                    if self.executing or self.closed.is_set():
                        continue
                    validate_snapshot(snapshot, {s for s in SIDES if self.held[s] is not None})
                    self.feedback = snapshot
            except Exception as exc:
                self.latch(str(exc))
                self.engine.add_log(f"双臂监控异常，{self.fault}", "error")
                return

    def probe_buses(self):
        """Read-only 0x7019 bus check on both arms (never enables, sets mode, or moves motors)."""
        from motorbridge import Controller
        import drivers
        models = ["rs-06", "rs-06", "rs-06", "rs-00", "rs-00", "rs-00", "rs-00"]
        host_id = int(getattr(C, "CAN_HOST_ID", 253))
        names = {"left": "左臂", "right": "右臂"}
        out = {}
        for side in SIDES:
            ch = self.channels[side]
            spec = C._CELL_PROFILES[side]
            vals = {}
            ctrl = None
            motors = []
            open_err = ""
            try:
                ctrl = Controller(ch)
                motors = [ctrl.add_robstride_motor(i, host_id, mod) for i, mod in enumerate(models, 1)]
                for i, m in enumerate(motors, 1):
                    try:
                        vals[i] = float(m.robstride_get_param_f32(0x7019, 180))
                    except Exception:
                        if i == 1 and len(vals) == 0:
                            # Quick check on motor 2; if also silent, whole arm bus has no reply.
                            try:
                                vals[2] = float(motors[1].robstride_get_param_f32(0x7019, 150))
                            except Exception:
                                break
            except Exception as exc:
                open_err = str(exc)
            finally:
                for m in motors:
                    try:
                        m.close()
                    except Exception:
                        pass
                if ctrl is not None:
                    try:
                        ctrl.close_bus()
                    except Exception:
                        pass
                    try:
                        ctrl.close()
                    except Exception:
                        pass
            cnt = len(vals)
            if cnt == 7:
                j6_deg = round(float(np.rad2deg(vals[6])), 1)
                gmap = drivers._GripperMap.bind_live(spec["gripper"]["gap_m_motor_rad"], vals[7])
                gap_mm = round(gmap.width_from_rad(vals[7]) * 1000.0, 1)
                summary = f"✅ 在线 (7/7) · J6={j6_deg}° · 开口 {gap_mm} mm"
                out[side] = dict(online=True, count=7, channel=ch, j6_rad=vals[6], j6_deg=j6_deg,
                                 gap_mm=gap_mm, raw=[round(vals[i], 5) for i in range(1, 8)], summary=summary)
            elif cnt > 0:
                missing = [i for i in range(1, 8) if i not in vals]
                summary = f"⚠️ 部分在线 ({cnt}/7，缺电机 {missing})"
                out[side] = dict(online=False, count=cnt, channel=ch, missing=missing, summary=summary)
            else:
                reason = f"PCAN打开失败({open_err})" if open_err else "0/7 电机回包（请检查该臂24V电源、急停旋钮或CAN线插头）"
                summary = f"❌ 无响应 · {reason}"
                out[side] = dict(online=False, count=0, channel=ch, summary=summary)
        if out["left"]["online"] and out["right"]["online"]:
            if abs(out["left"]["j6_rad"] + np.pi) < 0.35 and abs(out["right"]["j6_rad"]) < 0.35:
                out["swapped_hint"] = "检测到两个 PCAN-USB 枚举顺序与配置相反（can1 当前是右臂 J6≈-180°，can0 当前是左臂 J6≈0°），请对调两个 PCAN 的 USB 口或更新通道映射。"
        with self.engine.lock:
            self.probe = out
        return out

    def command(self, operation, data):
        e = self.engine
        if operation == "probe":
            with e.lock:
                if (not isinstance(data, dict) or data.get("session") != self.session
                        or e.shutting_down or e.booting or self.connecting or self.executing
                        or self.connected):
                    return False, "当前已连接或正在忙碌，无需只读探测"
            info = self.probe_buses()
            both_ok = info["left"]["online"] and info["right"]["online"]
            msg = f"CAN 只读检测：左臂({self.channels['left']}) {info['left']['summary']} ｜ 右臂({self.channels['right']}) {info['right']['summary']}"
            if info.get("swapped_hint"):
                msg += " ｜ ⚠️ " + info["swapped_hint"]
            with e.lock:
                if not self.fault:
                    self.connect_error = "" if both_ok else msg
                    e.state["stage_label"] = "双臂 CAN 均在线，可点击「连接并使能双臂」" if both_ok else msg
            e.add_log(msg, "success" if both_ok else "warn")
            return True, msg
        if operation == "reset_fault":
            with e.lock:
                if (not isinstance(data, dict) or data.get("session") != self.session
                        or data.get("confirm") is not True or e.shutting_down or e.booting
                        or self.connecting or self.executing
                        or e.state["status"] in ("running", "stopping")
                        or not (self.fault or self.connect_error)):
                    return False, "当前无法解除锁定，请确认未在运行中且会话有效"
                hw, watcher = self.hw, self.watcher
                self.closed.set()
                self.hw = None
                self.watcher = None
                self.connected = False
                self.pending = None
                self.fault = ""
                self.connect_error = ""
                self.feedback = {}
                self.held = dict.fromkeys(SIDES)
                self.cancel = threading.Event()
                self.closed = threading.Event()
                self.last_seen = time.monotonic()
                msg = "已人工核查现场并解除故障锁定（电机未使能），请核对接线与电源后重新连接双臂。"
                e.state.update(status="idle", stage_idx=0, stage_label=msg)
            if watcher is not None:
                watcher.join(timeout=0.5)
            if hw is not None:
                try:
                    hw.close()
                except Exception:
                    pass
            e.add_log(msg, "warn")
            return True, msg
        with e.lock:
            if (data.get("session") != self.session or data.get("confirm") is not True
                    or e.shutting_down or e.booting or self.fault or self.cancel.is_set()
                    or e.state["status"] not in ("idle", "stopped") or self.connecting or self.executing):
                return False, "确认已失效、服务忙或故障锁定"
            if e.camera is None or not e.camera.healthy():
                return False, "前置相机未就绪"
            if operation == "connect":
                if self.hw is not None or self.connected or data.get("channels") != self.channels:
                    return False, "已接入或通道与当前标定不符"
                self.connect_error = ""
                self.connecting = True
                label, action, args = "双臂正在接通，保持当前位姿", self._connect, ()
            elif operation == "execute":
                candidate = self.pending
                if (not self.connected or not candidate or data.get("ticket") != candidate.token
                        or not candidate.token or candidate.expires < time.monotonic()
                        or e.state["run_id"] != candidate.folder.name):
                    return False, "本拍未通过、过期或已被消费，请重新规划"
                self.pending = None  # Consume before dispatch; retries never repeat a motion.
                self.executing = True
                label, action, args = "正在复核双臂起点与当前画面", self._execute, (candidate,)
            else:
                return False, "不支持的操作"
            self.last_seen = time.monotonic()
            e.state.update(status="running", dry_run=False, stage_label=label, task_started_at=time.time())
            e.task_thread = threading.Thread(target=action, args=args, name="dual_"+operation, daemon=True)
            e.task_thread.start()
            return True, "已受理"

    def _connect(self):
        e = self.engine
        hw = None
        activation_started = False
        try:
            from dual_hardware import DualHardware
            config = SimpleNamespace(**vars(C))
            config.DUAL_CAN_CONFIRMED = True  # Unreachable without matching UI session, mapping and explicit confirmation.
            hw = self.hw = DualHardware(config)
            self.guard()
            hw.connect()
            for h in getattr(hw, "hubs", {}).values():
                if hasattr(h, "tare"):
                    h.tare()
            self.guard()
            snapshot = hw.snapshot()
            # Standstill is an execution/planning requirement, not a gate on
            # an instantaneous sensor sample during the single-arm handshake.
            validate_snapshot(snapshot, set())
            self.feedback = snapshot
            self.connect_error = ""
            self.connected = True
            self.watcher = threading.Thread(target=self._watch, name="dual-feedback", daemon=True)
            self.watcher.start()
        except BaseException as exc:
            activation_started = bool(hw is not None and hw.guard.activation_started)
            if activation_started or self.connected:
                self.latch(f"双臂接通中止，{exc}")
            else:
                # Pre-enable check failed before any motor was enabled; keep console retryable
                # and probe both buses so the operator sees exact Chinese status for BOTH arms.
                if hw is not None:
                    try:
                        hw.close()
                    except Exception:
                        pass
                self.hw = None
                self.connected = False
                detail = str(exc)
                try:
                    info = self.probe_buses()
                    if not (info["left"]["online"] and info["right"]["online"]):
                        detail = (f"左臂({self.channels['left']}) {info['left']['summary']} ｜ "
                                  f"右臂({self.channels['right']}) {info['right']['summary']}")
                    elif info.get("swapped_hint"):
                        detail = info["swapped_hint"]
                except Exception:
                    pass
                self.connect_error = f"双臂接通未完成（未使能任何电机）：{detail}"
        finally:
            if hw is not None:
                try:
                    out = e.root_out / "connections"
                    out.mkdir(exist_ok=True, parents=True)
                    path = out / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}.json"
                    record = dict(channels=self.channels, startup=hw.startup,
                                  activation_started=hw.guard.activation_started,
                                  connected=self.connected, fault=self.fault or self.connect_error,
                                  feedback=self.feedback)
                    path.write_text(json.dumps(plain(record), ensure_ascii=False, indent=2, allow_nan=False),
                                    encoding="utf8")
                    e.add_log(f"双臂接通记录已保存到 connections/{path.name}")
                except Exception as exc:
                    e.add_log(f"接通记录写入失败，{exc}", "warn")
            with e.lock:
                self.connecting = False
                msg = self.fault or self.connect_error or "双臂已接通，保持当前姿态。请先规划并预演。"
                e.state.update(status="error" if self.fault else "idle", stage_label=msg)
            e.add_log(msg, "error" if self.fault else ("warn" if self.connect_error else "success"))

    def still_snapshot(self, timeout=0.35):
        """Sample a validated standstill snapshot, absorbing rare single-packet encoder velocity spikes."""
        holding = {s for s in SIDES if self.held[s] is not None}
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            self.guard()
            snap = self.hw.snapshot()
            try:
                validate_snapshot(snap, holding, check_still=True)
                return snap
            except ValueError as exc:
                if "尚未静止" not in str(exc) or time.monotonic() >= deadline:
                    raise
                time.sleep(0.012)

    def prepare(self, folder, file, task, planner, log):
        e = self.engine
        snapshot = self.still_snapshot()
        log.update(measured_start=snapshot, assumed_photo_pose=False,
                   simulated_start="measured", dual_live=True)
        with np.load(file, allow_pickle=False) as z:
            ref = z["rgb"], z["depth"], z["K"], int(z["seq"])
        candidate = Candidate(folder, ref, snapshot, task)
        pair = e.pair.live_session(folder, e.set_stage, snapshot, self.held)
        planner.history.extend(self.history[-5:])
        return pair, candidate

    def publish(self, candidate):
        if self.fault or self.cancel.is_set() or candidate.program is None:
            return
        candidate.token = secrets.token_urlsafe(24)
        candidate.expires = time.monotonic()+EXPIRY
        self.pending = candidate

    def _update_feedback(self, measurement):
        self.feedback = measurement

    def _execute(self, candidate):
        e = self.engine
        t0 = time.monotonic()
        dispatched = ok = False
        journal = dict(task=candidate.task, phase=candidate.program.phase, completed=False,
                       task_verified=False, dispatch_started=False, measurements=[])
        message = "执行中止"
        try:
            self.guard()
            path = candidate.folder / "execution.json"
            path.write_text(json.dumps(plain(journal), ensure_ascii=False), encoding="utf8")
            journal["capture"] = require_same_scene(candidate.reference, e.camera)
            measured = self.still_snapshot()
            same_start(candidate.snapshot, measured, {s for s in SIDES if self.held[s] is not None})
            check(time.monotonic() <= candidate.expires, "本拍过期，请重新规划")
            journal["before"] = measured
            self.guard()
            e.set_stage(4, "双臂正在执行已确认的本拍，监测关节与夹爪反馈")
            runner = PhaseRunner(self.hw, candidate.program, self.guard, self._update_feedback,
                                 journal["measurements"])
            journal["dispatch_started"] = dispatched = True
            final = runner.run()
            journal.update(after=final, completed=True)
            self.held = candidate.program.held_after
            self.history.append(plain(dict(task=candidate.task, phase=candidate.program.phase,
                                           robot_feedback=final, motion_completed=True,
                                           outcome_visually_verified=False)))
            ok = True
            message = "本拍已到位，请核对现场。下一拍需要重新规划并确认。"
        except BaseException as exc:
            message = str(exc) or type(exc).__name__
            if dispatched:
                self.latch(message)
            message = ("已请求双臂停止，请核查现场。" if dispatched else "未下发运动。") + message
        finally:
            elapsed = round(time.monotonic()-t0, 2)
            journal.update(message=message, elapsed_s=elapsed)
            try:
                (candidate.folder / "execution.json").write_text(
                    json.dumps(plain(journal), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
            except Exception as err:
                message += f" 执行记录写入失败，{err}"
            with e.lock:
                self.executing = False
                if self.fault:
                    ok = False
                    message = "已请求双臂停止，请核查现场。" + self.fault
                e.state.update(status="error" if self.fault else "idle", stage_label=message,
                               stage_idx=6 if ok else 4, dry_run=False,
                               last_outcome=dict(ok=ok, dry_run=False, dispatched=dispatched,
                                                 stop_reason=message, total_s=elapsed))
            e.add_log(message, "success" if ok else "error")

    def close(self):
        self.closed.set()
        if self.watcher:
            self.watcher.join(timeout=1.)
        if self.hw:
            try:
                self.hw.stop("服务结束")
            finally:
                self.hw.close()
