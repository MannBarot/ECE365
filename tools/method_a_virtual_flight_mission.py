"""Record a bounded Method A course attempt in DJI Virtual Flight.

The current FreeFly course exposes no checkpoint counter. F6/F7/F8 are human
observations, never automatic navigation evidence. This baseline retains the
demo goal/state and three translation actions; it is NOT a route planner.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np

from method_a_virtual_flight import (
    ACTION_KEYS, App, Runner, SimulatorWindow, enable_dpi_awareness, parse_crop, utc_now,
)
from virtual_flight_key_probe import ROOT, SIM_EXE
from virtual_flight_takeoff import TakeoffConfig, TakeoffController

OUTPUT_ROOT = ROOT / "autonomy" / "logs" / "method_a_virtual_flight_mission"
STATUS_ZH = {
    "waiting": "尚未开始模型控制", "running": "任务进行中",
    "completed_human_report": "人工报告通过全部检查点并到达终点（待录像复核）",
    "finish_unverified": "人工报告到达终点，但全部检查点未核实",
    "collision_human_report": "人工报告碰撞，本次结束",
    "time_limit": "达到时限，未核实通关", "interrupted": "控制中断，本次结束",
    "not_started": "未开始控制（仅观察/取消）", "error": "运行错误",
}


def play_startup_sound(kind):
    """Called only by a GUI audio thread, never by inference or the watchdog."""
    import winsound
    tones = {"ready": ((1200,120),(1600,120)), "rejected": ((400,300),),
             "accepted": ((1800,220),)}
    try:
        for index, (frequency,duration) in enumerate(tones[kind]):
            if index:
                time.sleep(.08)
            winsound.Beep(frequency,duration)
    except RuntimeError:
        pass  # Text status remains available if the audio device cannot beep.


@dataclass(frozen=True)
class MissionConfig:
    expected_checkpoints: int = 0  # zero explicitly means unknown, never guess
    duration_s: float = 180.0
    track_name: str = "停车场立柱 / 当前路线"
    auto_takeoff: bool = True
    climb_s: float = 1.0
    initial_yaw_deg: float = 0.0
    yaw_rate_dps: float = 60.0

    def __post_init__(self):
        if type(self.expected_checkpoints) is not int or not 0 <= self.expected_checkpoints <= 500:
            raise ValueError("检查点总数须为 0–500 的整数；0 表示未知。")
        initialization = self.initialization
        minimum = max(10 if self.auto_takeoff else 5, math.ceil(initialization.total_s+1))
        if not math.isfinite(self.duration_s) or not minimum <= self.duration_s <= 300:
            raise ValueError(f"任务时限须为 {minimum}–300 秒（包含起飞和初始转向）。")
        if not self.track_name.strip():
            raise ValueError("请填写赛道名称。")

    @property
    def initialization(self):
        return TakeoffConfig(climb_s=self.climb_s,auto_takeoff=self.auto_takeoff,
                             initial_yaw_deg=self.initial_yaw_deg,yaw_rate_dps=self.yaw_rate_dps)


class MissionProgress:
    """Thread-safe event ledger. Success requires explicit human evidence.

    Repeated F6 presses are debounced, but cannot establish geometric order.
    A recorded checkpoint means the observer asserted the NEXT checkpoint.
    """
    def __init__(self, config, clock=time.perf_counter):
        self.config, self.clock = config, clock
        self.lock = threading.RLock()
        self.status = "waiting"
        self.start_at = self.end_at = None
        self.checkpoints = 0
        self.last_marker_at = -math.inf
        self.events = []
        self.reason = ""

    def _event(self, kind, now, **extra):
        event = dict(event_id=len(self.events), utc=utc_now(), monotonic_s=now,
                     elapsed_s=None if self.start_at is None else now-self.start_at,
                     kind=kind, **extra)
        self.events.append(event)
        return event

    def start(self):
        with self.lock:
            if self.status != "waiting":
                return None
            self.start_at = self.clock()
            self.status = "running"
            return self._event("attempt_started", self.start_at, source="F9_attempt")

    def record(self, kind, **extra):
        with self.lock:
            return self._event(kind,self.clock(),**extra)

    def end(self, status, reason):
        with self.lock:
            if self.status not in ("waiting", "running"):
                return None
            self.status, self.end_at, self.reason = status, self.clock(), reason
            return self._event("attempt_ended", self.end_at, status=status, reason=reason)

    def mark(self, kind):
        with self.lock:
            now = self.clock()
            if self.status != "running":
                return self._event("marker_rejected", now, requested=kind, reason="attempt_not_running")
            if kind == "checkpoint":
                if now-self.last_marker_at < 1.0:
                    return self._event("marker_rejected", now, requested=kind, reason="one_second_debounce")
                if self.config.expected_checkpoints and self.checkpoints >= self.config.expected_checkpoints:
                    return self._event("marker_rejected", now, requested=kind, reason="declared_total_reached")
                self.checkpoints += 1
                self.last_marker_at = now
                return self._event("checkpoint_human_report", now, checkpoint=self.checkpoints,
                                   source="F6", order_verified_automatically=False)
            if kind == "collision":
                self._event("collision_human_report", now, source="F7")
                return self.end("collision_human_report", "观察者按 F7 报告碰撞")
            if kind == "finish":
                self._event("finish_human_report", now, source="F8")
                complete = self.config.expected_checkpoints > 0 and self.checkpoints == self.config.expected_checkpoints
                return self.end("completed_human_report" if complete else "finish_unverified",
                                "观察者按 F8 报告终点；未自动识别终点或检查点")
            raise ValueError("Unknown mission marker")

    def snapshot(self):
        with self.lock:
            end = self.clock() if self.end_at is None else self.end_at
            elapsed = 0.0 if self.start_at is None else end-self.start_at
            return dict(status=self.status, status_zh=STATUS_ZH[self.status], reason=self.reason,
                        elapsed_s=elapsed, checkpoints_reported=self.checkpoints,
                        expected_checkpoints=self.config.expected_checkpoints or None,
                        automated_success_verified=False, progress_source="human_hotkeys",
                        order_verified_automatically=False)


class EvidenceWriter:
    """Bounded background encoding so disk/PNG/video work cannot stall inference.

    5 fps AVI uses a wall-clock grid. Gap frames repeat the last known frame;
    video_frames.jsonl identifies those repeats and the original capture time.
    """
    def __init__(self, folder):
        cv2.setNumThreads(1)  # Video resizing must not fan out over all 16 CPU threads.
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.queue = queue.Queue(maxsize=16)
        self.error = None
        self.dropped = 0
        self.video_frames = 0
        self.evidence_saved = []
        self.worker = threading.Thread(target=self._run, name="mission-evidence", daemon=False)
        self.worker.start()

    def offer(self, frame, info, evidence_name=None):
        # Caller owns immutable capture arrays; keeping the reference avoids a full copy.
        try:
            self.queue.put_nowait((frame, dict(info), evidence_name))
            return True
        except queue.Full:
            self.dropped += 1
            return False

    def _run(self):
        writer = None
        origin = None
        last = None
        try:
            with (self.folder/"video_frames.jsonl").open("w", encoding="utf-8") as index:
                while True:
                    item = self.queue.get()
                    if item is None:
                        break
                    frame, info, name = item
                    if name:
                        # PIL avoids OpenCV's Unicode path limitations on Windows.
                        from PIL import Image
                        Image.fromarray(frame).save(self.folder/name, quality=90)
                        self.evidence_saved.append(name)
                    if not info.get("video", False):
                        continue
                    stamp = info["capture_monotonic_s"]
                    if origin is None:
                        origin = stamp
                        writer = cv2.VideoWriter(str(self.folder/"flight.avi"),
                                                 cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (960, 580))
                        if not writer.isOpened():
                            raise RuntimeError("无法创建 flight.avi")
                    image = np.zeros((580, 960, 3), np.uint8)
                    h, w = frame.shape[:2]
                    factor = min(960/w, 540/h)
                    out_w, out_h = round(w*factor), round(h*factor)
                    x, y = (960-out_w)//2, (540-out_h)//2
                    image[y:y+out_h,x:x+out_w] = cv2.resize(frame[:,:,::-1], (out_w,out_h))
                    label = (f"{stamp-origin:.1f}s  frame={info['frame']}  {info.get('action','')}  "
                             f"key={info.get('key') or '-'}  CP(human)={info.get('checkpoints',0)}  "
                             f"{info.get('status','')}")
                    cv2.putText(image, label, (8,565), cv2.FONT_HERSHEY_SIMPLEX, .43, (255,255,255), 1)
                    desired_index = round((stamp-origin)*5)
                    while self.video_frames <= desired_index:
                        repeat = self.video_frames < desired_index and last is not None
                        rendered, source = last if repeat else (image,info)
                        writer.write(rendered)
                        index.write(json.dumps(dict(video_frame=self.video_frames,
                            video_seconds=self.video_frames/5, repeated=repeat,
                            source_frame=source['frame'], source_capture_monotonic_s=source['capture_monotonic_s']))+'\n')
                        self.video_frames += 1
                    last = image, info
                    index.flush()
        except Exception as exc:
            self.error = str(exc)
        finally:
            if writer is not None:
                writer.release()

    def close(self):
        # No UI/control lock is held here. Key release precedes recorder shutdown.
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except queue.Full:
                pass
        self.worker.join()
        return dict(video_frames=self.video_frames, queue_drops=self.dropped,
                    evidence_saved=list(self.evidence_saved), error=self.error,
                    video_fps=5, video_size=[960,580])


class MissionSession:
    def __init__(self, backend, target, config, *, crop=(0,0,1,1), device="auto",
                 observe=False, max_frames=0, output=None, callback=lambda kind,value:None):
        self.config, self.callback = config, callback
        name = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
        self.output = Path(output) if output else OUTPUT_ROOT/name
        self.output.mkdir(parents=True, exist_ok=True)
        self.progress = MissionProgress(config)
        self.writer = None
        self.latest = None
        self.event_cursor = 0
        self.next_video = 0.0
        self.summary = None
        self.lock = threading.RLock()
        self.last_takeoff_phase = "waiting"
        self.last_start_request = 0
        self.ready_announced = False
        self.runner = Runner(backend,target,crop=crop,device=device,control_enabled=not observe,
            max_frames=max_frames,max_seconds=config.duration_s+120,output=self.output,
            burst_s=config.duration_s,callback=self._callback,frame_callback=self._frame,
            hotkey_callback=self._hotkey,control_callback=self._control)
        if config.initialization.phases:
            self.runner.controller = TakeoffController(backend,target,enabled=not observe,
                burst_s=config.duration_s,takeoff=config.initialization)
        self.runner.controller.start_only = True

    def _control(self, state):
        with self.lock:
            request = state.get('last_start_result')
            if request and request['request_id'] != self.last_start_request:
                self.last_start_request = request['request_id']
                accepted = request['accepted']
                if not accepted:
                    self.ready_announced = False
                feedback = dict(kind="accepted" if accepted else "rejected",
                    message=("F9 已接受，控制流程已启动；F10 停止。" if accepted else
                             "F9 未启动："+request['reason']+"。本次按键不会排队自动执行，需要重新按 F9。"))
                self.progress.record("start_feedback",**request)
                self.callback("startup",feedback)
            phase = state.get('takeoff_phase')
            if phase and phase != self.last_takeoff_phase:
                self.progress.record("takeoff_phase",phase=phase,airborne_verified=False,heading_verified=False)
                self.last_takeoff_phase = phase
            status = self.progress.snapshot()['status']
            if status == "waiting" and state['armed']:
                self.progress.start()
            elif status == "running" and not state['armed']:
                timed_out = self.progress.snapshot()['elapsed_s'] >= self.config.duration_s
                self.progress.end("time_limit" if timed_out else "interrupted", state['reason'])
                self._stop_output()
            elif status not in ("waiting", "running"):
                self._stop_output()

    def _stop_output(self):
        self.runner.controller.enabled = False
        self.runner.controller.stop("任务已结束，不能续接；重新启动一次测试")
        self.runner.stop_event.set()

    def _hotkey(self, vk):
        with self.lock:
            if vk == 0x75 and self.runner.controller.snapshot().get('takeoff_phase','model') != 'model':
                self.progress.record('marker_rejected',requested='checkpoint',reason='initialization_not_finished')
                return
            self.progress.mark({0x75:"checkpoint",0x76:"collision",0x77:"finish"}[vk])
            if self.progress.snapshot()['status'] not in ("waiting", "running"):
                self._stop_output()

    def _frame(self, frame, stamp, number):
        with self.lock:
            self.latest = (frame, stamp, number)
            if self.writer.error:
                raise RuntimeError("录像写入失败："+self.writer.error)
            self._flush_events()

    def _flush_events(self):
        # Called by the inference thread, including after the watcher has joined.
        with self.progress.lock:
            pending = self.progress.events[self.event_cursor:]
        if not pending:
            return
        with (self.output/"mission_events.jsonl").open("a",encoding="utf-8") as log:
            for event in pending:
                row = dict(event)
                row['evidence_image'] = None
                if self.latest:
                    frame, stamp, number = self.latest
                    info = dict(frame=number,capture_monotonic_s=stamp)
                    row['evidence_capture_monotonic_s'] = stamp
                    row['evidence_time_offset_s'] = stamp-event['monotonic_s']
                    name = f"event_{event['event_id']:04d}_{event['kind']}.jpg"
                    if self.writer.offer(frame,info,name):
                        row['evidence_image'] = name
                log.write(json.dumps(row,ensure_ascii=False)+'\n')
                self.event_cursor += 1

    def _callback(self, kind, value):
        if kind == "decision":
            with self.lock:
                progress = self.progress.snapshot()
                if value['history_frames'] < 11:
                    self.ready_announced = False
                if (progress['status'] == 'waiting' and self.runner.controller.enabled
                        and value['output']['fresh_history_ready'] and not value['output']['armed']
                        and not self.ready_announced and self.runner.backend.focused(self.runner.target)):
                    self.ready_announced = True
                    self.progress.record("start_ready",history_frames=value['history_frames'])
                    self.callback("startup",dict(kind="ready",message="已收到11帧有效推理，可以按 F9 启动；此前被拒绝的 F9 需要重新按。"))
                if self.latest and self.latest[1] >= self.next_video:
                    frame,stamp,number = self.latest
                    self.writer.offer(frame, dict(video=True,frame=number,capture_monotonic_s=stamp,
                        action=value['action_name'], key=value['requested_key'],
                        status=progress['status'],checkpoints=progress['checkpoints_reported']))
                    self.next_video = stamp+.19
                self._flush_events()
                self.callback("progress", progress)
        # MissionSession writes the final report after Runner releases all keys.
        if kind != "done":
            self.callback(kind,value)

    def run(self):
        (self.output/'mission_config.json').write_text(json.dumps(dict(
            schema="method_a.virtual_flight.mission.v1", track_name=self.config.track_name,
            expected_checkpoints=self.config.expected_checkpoints or None,
            duration_s=self.config.duration_s, progress_source="human_hotkeys",
            auto_takeoff=self.config.auto_takeoff,
            takeoff_start="current_ground_start_point" if self.config.auto_takeoff else "user_prepared_hover",
            takeoff_climb_s=self.config.climb_s, takeoff_phases=self.config.initialization.phases,
            initial_yaw=self.config.initialization.yaw_metadata,
            takeoff_height_source=None, airborne_verified=False,
            route_planner=False, automatic_checkpoint_detector=False,
            automatic_finish_detector=False, automatic_collision_detector=False,
            demo_telemetry=True, external_controller_input_monitored=False),
            ensure_ascii=False,indent=2),encoding='utf-8')
        self.writer = EvidenceWriter(self.output)
        try:
            self.runner.run()
        finally:
            # Runner cleanup always precedes encoding/reporting cleanup.
            base = self.runner.summary or {}
            if base.get('error'):
                self.progress.end("error",base['error'])
            elif self.progress.snapshot()['status'] in ("waiting","running"):
                status = "not_started" if self.progress.start_at is None else "interrupted"
                request = base.get('final_output',{}).get('last_start_result')
                reason = ("F9 未启动控制："+request['reason']
                          if status == 'not_started' and request and not request['accepted'] else "推理会话结束")
                self.progress.end(status,reason)
            self._flush_events()
            recording = self.writer.close()
            self.summary = dict(**self.progress.snapshot(), track_name=self.config.track_name,
                inference=base, recording=recording, demo_telemetry=True,
                takeoff=dict(enabled=self.config.auto_takeoff,climb_s=self.config.climb_s,
                    sequence_completed=base.get('final_output',{}).get('takeoff_sequence_completed',False),
                    airborne_verified=False),
                initial_yaw=dict(**self.config.initialization.yaw_metadata,
                    sequence_completed=base.get('final_output',{}).get('initial_yaw_sequence_completed',False)),
                route_planner=False, external_controller_input_monitored=False,
                hardware_output=False, output_dir=str(self.output))
            (self.output/'mission_summary.json').write_text(json.dumps(self.summary,ensure_ascii=False,indent=2),encoding='utf-8')
            total = self.config.expected_checkpoints or '未知'
            report = (f"Method A / DJI Virtual Flight 任务测试\n赛道：{self.config.track_name}\n"
                      f"结果：{self.summary['status_zh']}\n原因：{self.summary['reason']}\n"
                      f"人工报告检查点：{self.progress.checkpoints}/{total}\n"
                      f"任务时长（包含起飞和初始转向）：{self.summary['elapsed_s']:.1f} 秒\n"
                      f"自动起飞：{self.config.auto_takeoff}；指令时序完成：{self.summary['takeoff']['sequence_completed']}\n"
                      "离地和高度自动验证：无；上升是定时按键，不是高度闭环。\n"
                      f"初始偏航目标：{self.config.initial_yaw_deg:+g}°（正右/负左）；速度估计 {self.config.yaw_rate_dps:g}°/秒（未标定）\n"
                      f"转向键：{self.config.initialization.yaw_key or '跳过'}；计划按住 {self.config.initialization.yaw_hold_s:.3f} 秒；时序完成：{self.summary['initial_yaw']['sequence_completed']}\n"
                      "实际转角和航向自动验证：无；目标角度不作为真实状态输入模型。\n"
                      f"自动核实通关：否\n推理帧数：{base.get('frames',0)}\n"
                      f"按键按下次数：{base.get('key_down_events',0)}\n"
                      f"录像错误：{recording['error']}；录像队列丢帧：{recording['queue_drops']}\n\n"
                      "检查点顺序、碰撞和终点由观察者标记，不是视觉自动判断。\n"
                      "即使人工报告完成，也需复核 flight.avi 和 event_*.jpg。\n"
                      "模型仍使用固定演示目标/状态，无赛道定位、转向或高度规划。\n"
                      "因此这是该接口的基线试飞结果，不代表模型在正确遥测输入下的能力。\n"
                      "实体遥控器输入未监测；本报告不能独立证明无人介入。\n")
            (self.output/'report.txt').write_text(report,encoding='utf-8-sig')
            self.callback("done",self.summary)


class MissionApp(App):
    """Reuse the established simulator picker and visual crop editor."""
    def __init__(self, root, backend, device="auto"):
        self.root, self.backend, self.device = root, backend, device
        self.targets, self.runner, self.worker, self.session = [], None, None, None
        self.events = queue.Queue()
        self.preview_busy = False
        self.startup_audio = None
        self.pending_startup_sound = None
        root.title("Method A · Virtual Flight 赛道任务测试")
        root.geometry("1030x950")
        root.option_add("*Font", "{Microsoft YaHei UI} 10")
        panel = ttk.Frame(root,padding=14); panel.pack(fill='both',expand=True)
        ttk.Label(panel,text="当前路线 / 立柱穿越测试",font=("Microsoft YaHei UI",15,"bold")).pack(anchor='w')
        ttk.Label(panel,text="基线实验：模型只控制前进/左移/右移，没有赛道跟踪、偏航或升降规划。\n使用固定演示目标与状态；本场景无进度计数，任务结果须人工标记并复核录像。",foreground='#805000',wraplength=970).pack(anchor='w',pady=6)
        row = ttk.Frame(panel); row.pack(fill='x')
        self.window = ttk.Combobox(row,state='readonly',width=65); self.window.pack(side='left',fill='x',expand=True)
        ttk.Button(row,text="刷新窗口",command=self.refresh).pack(side='left',padx=6)
        row = ttk.Frame(panel); row.pack(fill='x',pady=6)
        ttk.Label(row,text="赛道名").pack(side='left')
        self.track = tk.StringVar(value="停车场立柱 / 当前路线")
        ttk.Entry(row,textvariable=self.track,width=36).pack(side='left',padx=5)
        ttk.Label(row,text="总检查点（0=未知）").pack(side='left')
        self.total = tk.StringVar(value="0")
        ttk.Entry(row,textvariable=self.total,width=5).pack(side='left',padx=5)
        ttk.Label(row,text="时限/秒").pack(side='left')
        self.duration = tk.StringVar(value="180")
        ttk.Entry(row,textvariable=self.duration,width=6).pack(side='left',padx=5)
        row = ttk.Frame(panel); row.pack(fill='x',pady=5)
        ttk.Label(row,text="画面裁剪").pack(side='left')
        self.crop = tk.StringVar(value="0,0,1,1")
        self.crop_entry = ttk.Entry(row,textvariable=self.crop,width=25); self.crop_entry.pack(side='left',padx=5)
        self.preview_button = ttk.Button(row,text="预览并框选",command=self.preview); self.preview_button.pack(side='left')
        self.observe = tk.BooleanVar(value=False)
        ttk.Checkbutton(row,text="仅观察录像（禁止按键输出）",variable=self.observe).pack(side='left',padx=10)
        row = ttk.Frame(panel); row.pack(fill='x',pady=5)
        self.auto_takeoff = tk.BooleanVar(value=True)
        ttk.Checkbutton(row,text="从地面起点自动起飞",variable=self.auto_takeoff).pack(side='left')
        ttk.Label(row,text="上升时间/秒").pack(side='left',padx=8)
        self.climb = tk.StringVar(value="1.0")
        ttk.Entry(row,textvariable=self.climb,width=6).pack(side='left')
        ttk.Label(row,text="先内八起桨，再上升、松杆等待；无高度反馈。",foreground='#805000').pack(side='left',padx=8)
        row = ttk.Frame(panel); row.pack(fill='x',pady=5)
        ttk.Label(row,text="初始偏航/°（+右 −左）").pack(side='left')
        self.initial_yaw = tk.StringVar(value="30")
        ttk.Entry(row,textvariable=self.initial_yaw,width=6).pack(side='left',padx=5)
        ttk.Label(row,text="速度估计/°每秒（未标定）").pack(side='left')
        self.yaw_rate = tk.StringVar(value="60")
        ttk.Entry(row,textvariable=self.yaw_rate,width=6).pack(side='left',padx=5)
        self.yaw_preview = tk.StringVar()
        ttk.Label(panel,textvariable=self.yaw_preview,foreground='#805000',wraplength=970).pack(anchor='w')
        self.initial_yaw.trace_add('write',self.update_yaw_preview)
        self.yaw_rate.trace_add('write',self.update_yaw_preview)
        self.update_yaw_preview()
        row = ttk.Frame(panel); row.pack(fill='x',pady=6)
        self.start_button = ttk.Button(row,text="准备测试（先加载模型，不发按键）",command=self.start); self.start_button.pack(side='left')
        ttk.Button(row,text="停止本次测试",command=self.stop).pack(side='left',padx=8)
        ttk.Button(row,text="打开本次记录",command=self.open_logs).pack(side='left')
        ttk.Label(panel,text="美国手 / N 档：F9 → 自动起飞（可取消）→ 初始转向 → 松杆等待 1.8 秒 → 模型接管。\n已经悬停请取消自动起飞；偏航填 0 跳过转向。F9 只启动。F6 标记光圈；F7 碰撞；F8 终点。\nF10 / Esc / F12 全阶段可停止；失焦也会停止。中断后请回到起点重开测试。",wraplength=970).pack(anchor='w',pady=6)
        self.status = tk.StringVar(value="准备后切回模拟器；听到两声高音再按 F9，低长音表示启动被拒绝，须重按。")
        ttk.Label(panel,textvariable=self.status,foreground='#174b7a',wraplength=970).pack(fill='x')
        self.progress_label = tk.StringVar(value="检查点：尚未开始；自动通关验证：无")
        ttk.Label(panel,textvariable=self.progress_label,font=("Microsoft YaHei UI",12)).pack(anchor='w',pady=4)
        self.result = tk.StringVar(value="尚未推理")
        ttk.Label(panel,textvariable=self.result).pack(anchor='w')
        self.output_status = tk.StringVar(value="输出关闭")
        ttk.Label(panel,textvariable=self.output_status,wraplength=970).pack(anchor='w')
        self.image_label = ttk.Label(panel,text="模型输入预览",anchor='center'); self.image_label.pack(pady=8)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh(); root.after(80,self.poll)

    def update_yaw_preview(self, *_):
        try:
            config = TakeoffConfig(initial_yaw_deg=float(self.initial_yaw.get()),yaw_rate_dps=float(self.yaw_rate.get()))
            text = (f"定时转向：按 {config.yaw_key} {config.yaw_hold_s:.3f} 秒；角度只是估计值。模型仍控制前进/左右平移。"
                    if config.yaw_key else "初始转向已跳过；模型沿当前机头方向前进。")
        except ValueError as exc:
            text = f"请检查偏航参数：{exc}"
        self.yaw_preview.set(text)

    def start(self):
        if self.preview_busy or (self.worker and self.worker.is_alive()):
            return
        try:
            config = MissionConfig(int(self.total.get()),float(self.duration.get()),self.track.get(),
                                   auto_takeoff=self.auto_takeoff.get(),climb_s=float(self.climb.get()),
                                   initial_yaw_deg=float(self.initial_yaw.get()),yaw_rate_dps=float(self.yaw_rate.get()))
            self.session = MissionSession(self.backend,self.selected(),config,crop=parse_crop(self.crop.get()),
                device=self.device,observe=self.observe.get(),callback=lambda k,v:self.events.put((k,v)))
        except (ValueError, OSError) as exc:
            messagebox.showerror("不能开始",str(exc),parent=self.root); return
        self.runner = self.session.runner
        self.pending_startup_sound = None
        for widget in (self.start_button,self.preview_button,self.crop_entry):
            widget['state'] = 'disabled'
        self.worker = threading.Thread(target=self.session.run,daemon=False); self.worker.start()

    def poll(self):
        while True:
            try:
                kind,value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'status': self.status.set(value)
            elif kind == 'startup':
                self.status.set(value['message'])
                self.pending_startup_sound = value['kind']
            elif kind == 'image': self.show_image(value)
            elif kind == 'decision':
                p = value['probabilities']
                if not self.runner.controller.enabled:
                    ready = '按键输出已禁用'
                elif value['output']['armed']:
                    ready = '控制已启动；F10 停止'
                else:
                    ready = '可按 F9 启动' if value['output']['fresh_history_ready'] else f"等待稳定画面 {value['history_frames']}/11"
                self.result.set(f"{ready} | {value['action_name']} | 左 {p[0]:.2f} 前 {p[1]:.2f} 右 {p[2]:.2f} | {value['capture_to_decision_ms']:.1f} ms")
            elif kind in ('progress','done'):
                self.progress_label.set(f"{value['status_zh']} | 人工检查点 {value['checkpoints_reported']}/{value['expected_checkpoints'] or '未知'} | {value['elapsed_s']:.1f}s")
                if kind == 'done':
                    self.status.set("本次已结束。查看 report.txt、flight.avi 和对应标记截图。")
                    for widget in (self.start_button,self.preview_button,self.crop_entry): widget['state'] = 'normal'
            elif kind in ('crop_preview','preview_error'):
                self.preview_busy = False; self.start_button['state'] = 'normal'
                if kind == 'crop_preview': self.crop_dialog(value)
                else: self.status.set(value)
        if self.runner:
            state = self.runner.controller.snapshot()
            self.output_status.set(('输出中：' if state['armed'] else '输出关闭：')+state['reason'])
            if self.pending_startup_sound and (self.startup_audio is None or not self.startup_audio.is_alive()):
                sound = self.pending_startup_sound
                self.pending_startup_sound = None
                # Never play a queued ready cue after a stop, focus loss or actual start.
                current = (not self.runner.stop_event.is_set() and
                           (sound != 'ready' or
                            (state['fresh_history_ready'] and not state['armed']
                             and self.runner.controller.enabled and self.backend.focused(self.runner.target))))
                if current:
                    self.startup_audio = threading.Thread(target=play_startup_sound,args=(sound,),daemon=True)
                    self.startup_audio.start()
        self.root.after(80,self.poll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--observe',action='store_true',help='CLI capture/inference/video; output disabled')
    modes.add_argument('--self-check',action='store_true',help='Build GUI only; no input or capture')
    parser.add_argument('--device',choices=['auto','cuda','cpu'],default='auto')
    parser.add_argument('--frames',type=int,default=60)
    parser.add_argument('--duration',type=float,default=180)
    parser.add_argument('--checkpoints',type=int,default=0)
    parser.add_argument('--no-auto-takeoff',action='store_true',help='Already hovering; skip takeoff but retain initial yaw')
    parser.add_argument('--climb-seconds',type=float,default=1.0)
    parser.add_argument('--initial-yaw-deg',type=float,default=30.0,help='Estimated relative yaw: positive right, negative left, 0 skip')
    parser.add_argument('--yaw-rate-dps',type=float,default=60.0,help='Uncalibrated yaw rate estimate used to calculate key hold time')
    parser.add_argument('--crop',default='0,0,1,1')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--sim-exe',type=Path,default=SIM_EXE)
    args = parser.parse_args()
    if args.frames < 1: parser.error('--frames must be positive')
    config = MissionConfig(args.checkpoints,args.duration,auto_takeoff=not args.no_auto_takeoff,climb_s=args.climb_seconds,
                           initial_yaw_deg=args.initial_yaw_deg,yaw_rate_dps=args.yaw_rate_dps)
    enable_dpi_awareness()
    backend = SimulatorWindow(args.sim_exe)
    if args.observe:
        targets = backend.windows()
        if len(targets) != 1: parser.error(f'Expected one simulator window, found {len(targets)}')
        session = MissionSession(backend,targets[0],config,device=args.device,crop=parse_crop(args.crop),
                                 observe=True,max_frames=args.frames,output=args.output)
        session.run()
        print(json.dumps(session.summary,ensure_ascii=False,indent=2))
        if session.summary['inference'].get('error') or session.summary['recording']['error'] or not session.summary['inference'].get('frames'):
            raise SystemExit(1)
        return
    root = tk.Tk(); app = MissionApp(root,backend,device=args.device)
    app.auto_takeoff.set(config.auto_takeoff); app.climb.set(str(config.climb_s))
    app.initial_yaw.set(str(config.initial_yaw_deg)); app.yaw_rate.set(str(config.yaw_rate_dps))
    app.duration.set(str(config.duration_s)); app.total.set(str(config.expected_checkpoints))
    if args.self_check:
        root.update_idletasks()
        print(json.dumps(dict(windows=len(app.targets), requested_size=[root.winfo_reqwidth(),root.winfo_reqheight()],
            keyboard_events_sent=0,auto_takeoff=app.auto_takeoff.get(),checkpoints=app.total.get(),climb_s=app.climb.get(),
            initial_yaw=config.initialization.yaw_metadata,yaw_preview=app.yaw_preview.get())))
        root.destroy()
    else: root.mainloop()


if __name__ == '__main__':
    main()
