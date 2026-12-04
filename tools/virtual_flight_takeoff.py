"""Bounded open-loop simulator takeoff and initial yaw using Mode 2 keys.

This controller sends no hardware commands. A completed sequence is NOT proof
of lift-off, a measured height, or a measured heading. Timing uses the watchdog;
there are no blocking sleeps, and policy output is suppressed until handoff.
"""
from dataclasses import dataclass
import math

from method_a_virtual_flight import OutputController
from virtual_flight_key_probe import KEYS


@dataclass(frozen=True)
class TakeoffConfig:
    climb_s: float = 1.0
    auto_takeoff: bool = True
    initial_yaw_deg: float = 0.0  # Relative to starting heading; positive is right.
    yaw_rate_dps: float = 60.0  # Uncalibrated timing estimate, not measured telemetry.

    def __post_init__(self):
        if not math.isfinite(self.climb_s) or not .2 <= self.climb_s <= 2.0:
            raise ValueError("起飞上升时间须为 0.2–2.0 秒；它不代表目标高度。")
        if not math.isfinite(self.initial_yaw_deg) or not -90 <= self.initial_yaw_deg <= 90:
            raise ValueError("初始偏航须为 -90–90 度；正数向右，负数向左，0 跳过。")
        if not math.isfinite(self.yaw_rate_dps) or not 15 <= self.yaw_rate_dps <= 360:
            raise ValueError("偏航速度估计须为 15–360 度/秒；默认值尚未标定。")
        if self.initial_yaw_deg and not .02 <= self.yaw_hold_s <= 2.0:
            raise ValueError("角度 ÷ 速度估计得到的转向按键时长须为 0.02–2.0 秒。")

    @property
    def yaw_hold_s(self):
        return abs(self.initial_yaw_deg)/self.yaw_rate_dps

    @property
    def yaw_key(self):
        return ("D" if self.initial_yaw_deg > 0 else "A") if self.initial_yaw_deg else None

    @property
    def yaw_metadata(self):
        return dict(requested_relative_deg=self.initial_yaw_deg, estimated_rate_dps=self.yaw_rate_dps,
                    planned_hold_s=self.yaw_hold_s, key=self.yaw_key,
                    control_mode="open_loop_timed_key", rate_calibrated=False,
                    actual_relative_deg=None, heading_verified=False)

    @property
    def phases(self):
        # Inner-bottom CSC: left stick back/right, right stick back/left.
        if not self.auto_takeoff and not self.initial_yaw_deg:
            return ()
        phases = [("countdown", 2.0, (), "初始化倒计时 2 秒；F10 可停止")]
        if self.auto_takeoff:
            phases.extend((
            ("csc", 1.0, ("S","D","End","Delete"), "内八起桨 1 秒"),
            ("neutral", .4, (), "松开四个起桨键，等待 0.4 秒"),
            ("climb", self.climb_s, ("W",), f"按 W 上升 {self.climb_s:g} 秒（无高度反馈）"),
            ("settle", 1.0, (), "起飞后松杆等待 1 秒（未核实离地）"),
            ))
        if self.initial_yaw_deg:
            direction = "右" if self.initial_yaw_deg > 0 else "左"
            phases.extend((
                ("initial_yaw", self.yaw_hold_s, (self.yaw_key,),
                 f"初始向{direction}转：按 {self.yaw_key} {self.yaw_hold_s:.3f} 秒；目标约 {abs(self.initial_yaw_deg):g}°，未测量角度"),
                # 11-frame history spans at most 1.5 s at the accepted cadence.
                ("yaw_settle", 1.8, (), "转向后松杆等待 1.8 秒，刷新图像历史，再交给模型"),
            ))
        return tuple(phases)

    @property
    def total_s(self):
        return sum(phase[1] for phase in self.phases)


class TakeoffController(OutputController):
    def __init__(self, backend, target, *, takeoff=None, **kwargs):
        super().__init__(backend,target,**kwargs)
        self.takeoff = takeoff or TakeoffConfig()
        self.phase = "waiting"
        self.phase_index = -1
        self.phase_until = 0.0
        self.takeoff_held = set()
        self.released_at = {}
        self.used = False
        self.sequence_completed = False
        self.takeoff_completed = False
        self.yaw_completed = False

    def snapshot(self):
        with self.lock:
            state = super().snapshot()
            state.update(takeoff_phase=self.phase,
                         held_keys=sorted(self.takeoff_held | ({self.key} if self.key else set())),
                         initialization_completed=self.sequence_completed,
                         takeoff_sequence_completed=self.takeoff_completed,
                         initial_yaw_sequence_completed=self.yaw_completed,
                         initial_yaw=self.takeoff.yaw_metadata,
                         airborne_verified=False, heading_verified=False)
            return state

    def arm(self):
        with self.lock:
            if not self.enabled:
                return super().arm()
            if self.used:
                self.reason = "本次初始化已启动过；请新建测试，不能重复起桨或转向"
                return False
            # Do not mix the CSC sequence with keys already held by the user.
            if any(self.backend.down(KEYS[key].vk) for key in ("W","A","S","D","Home","End","Delete","Page Down")):
                self.reason = "请先松开全部摇杆操纵键，再按 F9"
                return False
            if not super().arm():
                return False
            self.used = True
            self._enter_phase(0)
            return True

    def _release_takeoff(self):
        failed = []
        for key in sorted(self.takeoff_held):
            for _ in range(3):
                try:
                    self.backend.send(KEYS[key],"scan",up=True)
                    self.takeoff_held.remove(key)
                    self.released_at[KEYS[key].vk] = self.clock()
                    self._event("key_up",key=key,action=self._phase_action(),phase=self.phase)
                    break
                except Exception as exc:
                    self.error = str(exc)
            else:
                failed.append(key)
        if failed:
            raise RuntimeError("初始化按键释放失败："+", ".join(failed))

    def _phase_action(self):
        return "INITIAL_YAW" if self.phase in ("initial_yaw","yaw_settle") else "TAKEOFF"

    def _release(self):
        # Attempt all releases even if one key-up fails.
        try:
            self._release_takeoff()
        finally:
            super()._release()

    def stop(self, reason="已停止输出"):
        with self.lock:
            aborting = self.phase not in ("waiting","model","aborted")
            if aborting:
                self._event("takeoff_aborted",phase=self.phase,reason=reason)
            try:
                super().stop(reason)
            finally:
                if aborting:
                    self.phase = "aborted"

    def _enter_phase(self, index):
        self._release_takeoff()
        if self.error:
            self.stop("初始化按键释放异常，停止后续阶段")
            return
        if self.phase == "settle":
            self.takeoff_completed = True
            self._event("takeoff_sequence_completed",airborne_verified=False)
        elif self.phase == "initial_yaw":
            self.yaw_completed = True
            self._event("initial_yaw_sequence_completed",**self.takeoff.yaw_metadata)
        self.phase_index = index
        if index == len(self.takeoff.phases):
            self.phase = "model"
            self.sequence_completed = True
            self.epoch += 1  # Reject inference started before the handoff.
            self.reason = "初始化时序已完成，模型接管（未核实高度和转角）"
            self._event("initialization_completed",airborne_verified=False,heading_verified=False)
            return
        name, seconds, keys, reason = self.takeoff.phases[index]
        self.phase, self.reason = name, reason
        self.phase_until = self.clock()+seconds
        self._event("takeoff_phase",phase=name,duration_s=seconds,keys=list(keys))
        for key in keys:
            # Recheck identity/focus before EACH injected key in the chord.
            if not self.backend.focused(self.target) or self.backend.modifiers():
                self.stop("初始化按键前窗口失焦或检测到组合键")
                return
            self.takeoff_held.add(key)  # Ambiguous key-down failure still needs release.
            try:
                self.backend.send(KEYS[key],"scan")
                self.press_count += 1
                self._event("key_down",key=key,action=self._phase_action(),phase=name)
            except Exception as exc:
                self.error = str(exc)
                self.stop("初始化按键输入失败")
                raise

    def tick(self):
        with self.lock:
            super().tick()  # Focus, fresh frames, timeout and ordinary key leases.
            if not self.armed or self.phase in ("waiting","model","aborted"):
                return
            now = self.clock()
            if now > self.phase_until+.15:
                self.stop("初始化时序超时，已释放按键；不会跳过阶段继续")
            elif now >= self.phase_until:
                self._enter_phase(self.phase_index+1)

    def submit(self, action, frame_at, epoch):
        with self.lock:
            self.tick()
            if self.phase != "model":
                return None
            return super().submit(action,frame_at,epoch)

    def manual_stop_keys(self, down):
        with self.lock:
            # GetAsyncKeyState also sees our own S/D/W/A. Ignore only owned keys,
            # plus a short release race; F10/Esc/F12 always bypass this filter.
            owned = {KEYS[key].vk for key in self.takeoff_held}
            recent = {vk for vk,stamp in self.released_at.items() if self.clock()-stamp <= .05}
            return super().manual_stop_keys(down)-owned-recent
