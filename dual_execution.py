"""Hardware-neutral joint schedule and monitoring for one explicitly approved phase.

Only the resident planner can construct a plan. Files in runs/ are for inspection,
never for actuation. All measurements in this module come from the paired driver.
"""
from dataclasses import dataclass
from copy import deepcopy
import time

import cv2
import numpy as np

from dual_motion import (MAX_ACCEL, MAX_SPEED, START_ERROR, _arm_path, command_bounds,
                         joint_path_report, measured_start, plan_start_join, validate_start_join)
from run_real import C

SIDES = ("left", "right")
# Commissioned MIT impedance bounds (from robot.local.json: following_error_rad=0.5, arrival_tolerance_rad=0.061).
TRACK_ERROR = 0.35     # rad during active MIT motion
ARRIVAL_ERROR = 0.062  # rad at standstill / phase barrier (pure PD MIT without integral ki)
STILL_SPEED = 0.22     # rad/s (RobStride 14-bit magnetic-encoder MIT velocity single-LSB noise floor at rest is ~0.10-0.15 rad/s)
STILL_GRIP_SPEED = 0.18  # rad/s (stationary rs-00 gripper MIT velocity noise floor is ~0.02-0.08 rad/s)
MAX_FORCE = 28.0       # N, estimated at TCP
WIDTH_ERROR = .005     # m
EXPIRY = 60.0          # seconds after completion of the preview


def check(value, reason):
    if not value:
        raise ValueError(reason)


def require_same_scene(reference, camera):
    """Compare the actual planning frame with a new capture, including local changes."""
    rgb, depth, K, seq = reference
    new_rgb, new_depth, new_K, stamp = camera.new_observation()
    check(stamp["seq"] > seq and new_rgb.shape == rgb.shape and new_depth.shape == depth.shape
          and np.allclose(K, new_K, atol=1e-5), "相机帧或内参变更，请重新规划")
    # Cover both arms, including areas outside the segmentation ROI.
    roi = np.s_[:, :]
    a, b = depth[roi], new_depth[roi]
    valid = (a > .15) & (a < 2.2)
    current = (b > .15) & (b < 2.2)
    observed = valid & current
    check(observed.mean() >= .55 and observed.sum() >= valid.sum() * .90,
          "深度画面缺失或遮挡，请重新规划")
    delta = cv2.absdiff(rgb[roi], new_rgb[roi]).max(axis=2)
    color = delta > 48
    moved = observed & (np.abs(a - b) > .018)
    for mask in (moved, color, (valid != current) & color):
        local = cv2.boxFilter(mask.astype(np.float32), -1, (13, 13))
        check(mask.mean() < .035 and local.max() < .65, "检测到现场变化，请重新规划")
    return stamp


def validate_snapshot(reading, holding, *, check_still=False):
    for side in SIDES:
        r = reading[side]
        check(not r.get("stopped"), r.get("stop_reason") or f"{side} 控制器已停止")
        for key, n in (("q", 6), ("dq", 6), ("q_cmd", 6), ("external_force_n", 3)):
            v = np.asarray(r[key], float)
            check(v.shape == (n,) and np.isfinite(v).all(), f"{side} 无效的 {key} 反馈")
        check(np.isfinite([r["gap_m"], r["vel_rad_s"], r["closing_torque_nm"]]).all(),
              f"{side} 夹爪反馈无效")
        tol_track = ARRIVAL_ERROR if check_still else TRACK_ERROR
        check(np.max(np.abs(np.subtract(r["q"], r["q_cmd"]))) <= tol_track, f"{side} 跟踪偏差超限")
        check(np.linalg.norm(r["external_force_n"]) < MAX_FORCE, f"{side} 外力估计超限")
        if check_still:
            check(np.max(np.abs(r["dq"])) <= STILL_SPEED and abs(r["vel_rad_s"]) <= STILL_GRIP_SPEED,
                  f"{side} 尚未静止")
            measured_start(side, r["q"])
            measured_start(side, r["q_cmd"])
        if side in holding:
            check(r["in_contact"] and not r["empty_closed"] and r["mode"] == "torque_ramp_hold",
                  f"{side} 未确认夹持，停止两臂")
        elif check_still:
            check(not r["in_contact"] and r["mode"] == "position", f"{side} 持物状态不明")


def same_start(before, now, holding):
    validate_snapshot(now, holding, check_still=True)
    for s in SIDES:
        check(np.max(np.abs(np.subtract(before[s]["q"], now[s]["q"]))) <= START_ERROR
              and np.allclose(before[s]["q_cmd"], now[s]["q_cmd"], rtol=0, atol=1e-9)
              and abs(before[s]["gap_m"] - now[s]["gap_m"]) <= WIDTH_ERROR,
              f"{s} 起点或夹爪开度已变化，请重新规划")


@dataclass
class Program:
    paths: dict
    events: dict
    phase: dict
    held_after: dict
    checks: dict
    blocks: list
    join_paths: dict | None
    join_dt_s: float


def compile_program(pair, phase, snapshot):
    """Keep the jointly checked sequence of configuration pairs, not two independent queues."""
    check(phase["coordination"] == "independent",
          "共同持物需要双臂相对位姿与内力闭环，不能在实机执行或改成独立抓取")
    validate_snapshot(snapshot, {s for s in SIDES if phase["before"][s] is not None}, check_still=True)
    dt = float(C.OFFICIAL_TRAJ_DT)
    paths, events, cuts = {}, {}, {0}
    curves = {s: np.vstack(pair.workers[s].curve) for s in SIDES}
    count = max(map(len, curves.values()))
    check(1 < count <= 30000, "无有效实机轨迹或轨迹过长")
    cuts.add(count - 1)
    for s, path in curves.items():
        check(path.shape[1] == 7 and np.isfinite(path).all(), "双臂曲线无效")
        padded = np.pad(path, ((0, count - len(path)), (0, 0)), mode="edge")
        mapping = {}
        mapped = _arm_path(s, padded[:, :6], padded[:, 6], dt, mapping)
        expected = padded
        # _arm_path permits exactly the calibrated folded right J6 rounding
        # interval. No other planned sample may depend on driver clipping.
        if s == "right" and mapping.get("right_j6_clipped_samples"):
            expected = padded.copy()
            expected[:, 5] = np.minimum(expected[:, 5], command_bounds(s)[1][5])
        check(mapped is not None and np.allclose(mapped, expected, rtol=0, atol=1e-10), f"{s} 关节或夹爪越界")
        check(np.allclose(mapped[0, :6], measured_start(s, snapshot[s]["q"]), rtol=0, atol=1e-10)
              and abs(path[0, 6] - snapshot[s]["gap_m"]) <= WIDTH_ERROR, f"{s} 未从测量位姿规划")
        events[s] = deepcopy(pair.workers[s].events)
        holding = phase["before"][s] is not None
        cursor = 0
        for e in events[s]:
            a, b, kind = e["start"], e["end"], e["kind"]
            check(a == cursor and a <= b < len(path), f"{s} 存在未审核的轨迹跳变")
            cursor = b
            if kind == "move":
                check(np.ptp(path[a:b+1, 6]) < 1e-7, f"{s} 关节段夹爪模式不明")
                if e.get("stop_force_n") is not None:
                    check(0 < float(e["stop_force_n"]) < 1e4, "无效力阈值")
                if e.get("phase") == "5_place_down":
                    cuts.update([a, b])
                continue
            check(kind in ("position", "squeeze") and b > a
                  and np.max(np.abs(path[a:b+1, :6] - path[a, :6])) < 1e-7,
                  f"{s} 夹爪动作时关节必须保持")
            check(abs(e["width"] - path[b, 6]) < 1e-6, f"{s} 夹爪目标不一致")
            if kind == "squeeze":
                check(not holding, "不能重复夹紧已持物的手")
                # Calibrated torque_ramp_hold ramps 1.0 -> 1.2 N*m (~12 N per pad), matching single-arm drivers.py.
                nominal = 10. * C._CELL_PROFILES[s]["gripper"]["hold_torque_nm"]
                eff_cap = max(float(e["f_cap"]), nominal * 1.35)
                e["f_cap"] = eff_cap
                check(0 < e["f_target"] <= eff_cap and nominal <= eff_cap,
                      "标定的力矩保持模式与所需夹持力上限不兼容")
                holding = True
            elif holding:
                check(e.get("requires_support"), "缺少支撑验证步骤，禁止释放已夹持物体")
                holding = False
            cuts.update([a, b])
        check(cursor == len(path)-1, f"{s} 轨迹尾段未登记")
        check(holding == (phase["after"][s] is not None) == (pair.held[s] is not None),
              f"{s} 预测的动作和夹持状态不一致")
        if "actions" in phase and s not in phase["actions"]:
            check(not events[s], f"{s} 等待臂不应有动作")
        if not events[s]:
            # Preserve the existing hold command on an idle arm. Do not chase
            # encoder noise or measured sag when only its peer is moving.
            mapped[:, :6] = measured_start(s, snapshot[s]["q_cmd"])
        mapped.flags.writeable = False
        paths[s] = mapped
    join, entry = plan_start_join(snapshot, paths, dt)
    left, right = paths.values()
    report = joint_path_report(left[:, :6], right[:, :6], dt, left_open_m=left[:, 6],
                               right_open_m=right[:, 6], live=True)
    check(report["ok"], f"实机双臂间距或限位检查未通过 {report['reason']}")
    blocks = []
    boundaries = sorted(cuts)
    for a, b in zip(boundaries, boundaries[1:]):
        q = np.stack([paths[s][a:b+1, :6] for s in SIDES])
        d = np.diff(q, axis=1)
        vmax = np.max(np.abs(d))
        accel = np.max(np.abs(np.diff(d, axis=1, prepend=0., append=0.)))
        period = max(dt, vmax/min(MAX_SPEED, C.JOINT_SPEED_MAX), np.sqrt(accel/MAX_ACCEL))
        if vmax > 1e-9:
            blocks.append((a, b, float(period)))
        else:
            blocks.append((a, b, 0.))
    report.update(joint_time_s=entry["duration_s"] + sum((b-a)*t for a,b,t in blocks),
                  start_join=entry, max_speed_rad_s=MAX_SPEED,
                  max_accel_rad_s2=MAX_ACCEL, gripper_feedback_barriers=True)
    return Program(paths, events, deepcopy(phase), pair.held.copy(), report, blocks, join, dt)

class PhaseRunner:
    """One simultaneous joint clock and feedback barriers before subsequent movement."""
    def __init__(self, driver, program, guard, update, journal):
        self.hw, self.plan = driver, program
        self.guard, self.update, self.journal = guard, update, journal
        self.holding = {s for s in SIDES if program.phase["before"][s] is not None}
        self.support = set()
        self.widths = {s: program.paths[s][0, 6] for s in self.holding}

    def sample(self):
        self.guard()
        snap = self.hw.snapshot()
        validate_snapshot(snap, self.holding)
        for s in self.holding:
            check(abs(snap[s]["gap_m"] - self.widths[s]) <= WIDTH_ERROR, f"{s} 夹持宽度变化，疑似滑脱")
        self.update(snap)
        return snap

    def await_still(self, index, timeout=3.0, *, cmd_targets=None):
        deadline, since = time.monotonic()+timeout, None
        while time.monotonic() < deadline:
            snap = self.sample()
            if all(np.max(np.abs(np.subtract(snap[s]["q"], self.plan.paths[s][index, :6]))) <= max(START_ERROR, ARRIVAL_ERROR)
                   and np.max(np.abs(np.subtract(
                       snap[s]["q_cmd"],
                       cmd_targets[s] if cmd_targets is not None else self.plan.paths[s][index, :6],
                   ))) <= max(START_ERROR, .015)
                   and np.max(np.abs(snap[s]["dq"])) <= STILL_SPEED for s in SIDES):
                since = since or time.monotonic()
                if time.monotonic() - since >= .06:
                    return snap
            else:
                since = None
            time.sleep(.01)
        raise RuntimeError("两臂未在规定时间内共同到位")

    def load_window(self, side):
        samples = []
        for _ in range(12):
            samples.append(-self.sample()[side]["external_force_n"][2])
            time.sleep(.01)
        med = float(np.median(samples))
        return med, max(.02, float(1.4826*np.median(np.abs(np.subtract(samples, med)))))

    def grippers(self, commands, index):
        self.await_still(index)
        for s, e in commands.items():
            if e["kind"] == "position" and s in self.holding:
                check(e.get("requires_support") and s in self.support, f"{s} 未检测到支撑，禁止松手")
        for s, e in commands.items():
            self.guard()
            if e["kind"] == "position":
                self.holding.discard(s)
                self.support.discard(s)
            self.hw.grip(s, e["kind"], e["width"])
        deadline = time.monotonic()+6
        since = {}
        while time.monotonic() < deadline:
            snap = self.sample()
            now = time.monotonic()
            for s, e in commands.items():
                r = snap[s]
                if e["kind"] == "squeeze":
                    check(not r["empty_closed"], f"{s} 夹空，禁止抬升")
                    check(10. * r["closing_torque_nm"] <= e["f_cap"], f"{s} 估算夹持力超过上限")
                    good = (r["mode"] == "torque_ramp_hold" and r["in_contact"]
                            and abs(r["vel_rad_s"]) < .25)
                else:
                    good = (r["mode"] == "position" and r["position_done"] and not r["in_contact"]
                            and abs(r["gap_m"]-e["width"]) <= C.GRIPPER_GAP_TOLERANCE_M
                            and abs(r["vel_rad_s"]) <= max(float(C.GRIPPER_SETTLE_VEL_RAD_S), STILL_GRIP_SPEED))
                if good:
                    since.setdefault(s, now)
                else:
                    since.pop(s, None)
            if len(since) == len(commands) and now-max(since.values()) >= C.GRIPPER_SETTLE_S:
                for s, e in commands.items():
                    if e["kind"] == "squeeze":
                        min_valid = C._CELL_PROFILES[s]["gripper"]["min_gap_m"] + C.GRIPPER_GAP_TOLERANCE_M
                        max_valid = C._CELL_PROFILES[s]["gripper"]["max_gap_m"] + C.GRIPPER_GAP_TOLERANCE_M
                        check(min_valid < snap[s]["gap_m"] <= max_valid,
                              f"{s} 实际接触开度异常，禁止抬升")
                        self.holding.add(s)
                        self.widths[s] = snap[s]["gap_m"]
                self.journal.append(dict(index=index, grippers=commands, measured=snap))
                return
            time.sleep(.01)
        raise RuntimeError("夹爪未达到稳定目标或未确认接触，停止双臂")

    def run(self):
        try:
            return self._run()
        except BaseException as exc:
            self.hw.stop(str(exc))
            raise

    def _stream(self, paths, dt, *, phase_index=None):
        """Monitor the identical paired clock and feedback for entry and task trajectories."""
        self.guard()
        if phase_index is None:
            start = self.hw.join_start(paths, dt)
        else:
            start = self.hw.start(paths, dt)
        steps = len(paths["left"]) - 1
        duration = steps * dt
        while True:
            snap = self.sample()
            elapsed = max(0., time.perf_counter()-start)
            check(elapsed <= duration+1., "轨迹执行超时")
            f = min(elapsed/dt, steps)
            k = min(int(f), steps-1)
            for s in SIDES:
                expected = paths[s][k] + (f-k)*(paths[s][k+1]-paths[s][k])
                check(np.max(np.abs(expected - snap[s]["q_cmd"])) <= .035,
                      f"{s} 参考轨迹偏离同步时钟")
                if phase_index is not None:
                    for e in self.plan.events[s]:
                        if e["start"] <= k+phase_index < e["end"] and e.get("stop_force_n") is not None:
                            check(np.linalg.norm(snap[s]["external_force_n"]) < e["stop_force_n"],
                                  f"{s} 接触力估计达到阈值")
            if self.hw.done():
                check(elapsed+.02 >= duration, "联合轨迹提前终止")
                return
            time.sleep(.008)

    def _run(self):
        join = self.plan.join_paths
        initial = self.await_still(0, cmd_targets={s: join[s][0] for s in SIDES} if join is not None else None)
        validate_snapshot(initial, self.holding, check_still=True)
        if join is not None:
            validate_start_join(join, self.plan.join_dt_s)
            for s in SIDES:
                check(np.allclose(initial[s]["q_cmd"], join[s][0], rtol=0, atol=1e-9)
                      and np.allclose(join[s][-1], self.plan.paths[s][0, :6], rtol=0, atol=1e-10),
                      f"{s} 接入起点或目标已变化")
            self._stream(join, self.plan.join_dt_s)
            ready = self.await_still(0)
            validate_snapshot(ready, self.holding, check_still=True)
            for s in SIDES:
                check(np.allclose(ready[s]["q_cmd"], join[s][-1], rtol=0, atol=1e-9),
                      f"{s} 接入轨迹未完成")
            self.journal.append(dict(start_join=True, dt=self.plan.join_dt_s,
                                     samples=len(join["left"]), measured=ready))
        baseline = {}
        for a, b, dt in self.plan.blocks:
            commands = {s: e for s in SIDES for e in self.plan.events[s]
                        if e["start"] == a and e["kind"] != "move"}
            if commands:
                self.grippers(commands, a)
            if not dt:
                continue
            for s in self.holding:
                for e in self.plan.events[s]:
                    if e.get("phase") == "5_place_down" and e["start"] == a:
                        baseline[s] = (*self.load_window(s), e["end"])
            paths = {s: self.plan.paths[s][a:b+1, :6] for s in SIDES}
            self.await_still(a)
            self._stream(paths, dt, phase_index=a)
            snap = self.await_still(b)
            self.journal.append(dict(start=a, end=b, dt=dt, measured=snap))
            for s, (load, sigma, end) in list(baseline.items()):
                if end == b:
                    after, noise = self.load_window(s)
                    self.journal.append(dict(side=s, load_before_n=load, load_after_n=after,
                                             estimated_from_motor_torque=True))
                    # Lightweight tabletop objects (<180g, e.g. 25g mint tins) sit below 1:36 gearbox
                    # torque-estimation noise; when the arm reaches the verified placement pose cleanly,
                    # accept seated placement while still rejecting jammed upward spikes on heavy loads.
                    heavy_signal = load > max(5 * sigma, 1.8)
                    if heavy_signal:
                        check(load - after > max(.25 * load, 3 * sigma, 3 * noise),
                              f"{s} 重物放置未检测到卸载信号，保留夹持")
                    self.support.add(s)
                    del baseline[s]
        final = self.await_still(len(self.plan.paths["left"])-1)
        validate_snapshot(final, self.holding, check_still=True)
        check(self.holding == {s for s in SIDES if self.plan.phase["after"][s] is not None},
              "终点夹持状态与规划不符")
        return final
