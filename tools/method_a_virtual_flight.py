"""Method A -> DJI Virtual Flight keyboard demo; never opens a hardware port.

GUI starts with output disengaged. F9 enables at most 10 seconds of pulses;
F10/Esc stops, F12 exits inference. Demo telemetry and uncalibrated camera
preprocessing are explicitly outside the trained model's validated contract.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from ctypes import wintypes as wt
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import cv2
from PIL import Image, ImageTk

from virtual_flight_key_probe import WindowsInput, SIM_EXE, KEYS

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "autonomy" / "method_a"
OUTPUT_ROOT = ROOT / "autonomy" / "logs" / "method_a_virtual_flight"
ACTION_KEYS = {"LEFT": "Delete", "STRAIGHT": "Home", "RIGHT": "Page Down"}
DEMO_GOAL = [20.0, 0.0]
DEMO_STATE = [0.0, 0.0, 0.0, 0.0, 1.5]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def enable_dpi_awareness():
    if os.name == "nt":
        user = ct.WinDLL("user32", use_last_error=True)
        try:
            user.SetProcessDpiAwarenessContext.argtypes = [ct.c_void_p]
            user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
        except AttributeError:
            user.SetProcessDPIAware()


def parse_crop(value):
    parts = tuple(float(item.strip()) for item in value.split(","))
    if len(parts) != 4 or not all(math.isfinite(item) for item in parts):
        raise ValueError("裁剪需要四个比例：左,上,右,下")
    left, top, right, bottom = parts
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("裁剪比例必须在 0–1 之间，且左小于右、上小于下。")
    return parts


def prepare_rgb(frame, crop):
    """Diagnostic crop/resize only. This does NOT claim camera rectification."""
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected RGB uint8 frame")
    height, width = frame.shape[:2]
    left, top, right, bottom = crop
    x0, y0, x1, y1 = round(left*width), round(top*height), round(right*width), round(bottom*height)
    if x1-x0 < 32 or y1-y0 < 18:
        raise ValueError("裁剪区域太小。")
    # Keep aspect ratio rather than stretch the scene. FOV remains uncalibrated.
    target = 224 / 126
    if (x1-x0) / (y1-y0) > target:
        new_width = round((y1-y0)*target)
        x0 += ((x1-x0)-new_width)//2
        x1 = x0+new_width
    else:
        new_height = round((x1-x0)/target)
        y0 += ((y1-y0)-new_height)//2
        y1 = y0+new_height
    image = Image.fromarray(np.ascontiguousarray(frame[y0:y1, x0:x1]))
    return np.asarray(image.resize((224,126), Image.Resampling.BILINEAR)).copy(), (x0,y0,x1,y1)


class SimulatorWindow(WindowsInput):
    def __init__(self, exe):
        super().__init__(exe)
        cv2.setNumThreads(1)
        self.user.GetClientRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
        self.user.GetClientRect.restype = wt.BOOL
        self.user.ClientToScreen.argtypes = [wt.HWND, ct.POINTER(wt.POINT)]
        self.user.ClientToScreen.restype = wt.BOOL

    def capture(self, target, screen):
        if not self.focused(target):
            raise InterruptedError("模拟器不在前台，停止输出并等待。")
        rect, origin = wt.RECT(), wt.POINT(0,0)
        if not self.user.GetClientRect(target.hwnd, ct.byref(rect)) or not self.user.ClientToScreen(target.hwnd, ct.byref(origin)):
            raise RuntimeError("无法读取模拟器窗口区域。")
        width, height = rect.right-rect.left, rect.bottom-rect.top
        if width < 224 or height < 126 or self.user.IsIconic(target.hwnd):
            raise InterruptedError("模拟器窗口已最小化或太小。")
        box = dict(left=origin.x, top=origin.y, width=width, height=height)
        started = time.perf_counter()
        frame = cv2.cvtColor(np.asarray(screen.grab(box)), cv2.COLOR_BGRA2RGB)
        if not self.focused(target):
            raise InterruptedError("采集期间焦点改变，已丢弃此帧。")
        return frame, started, box


class OutputController:
    """Independent short key leases. Epoch rejects results from before a stop/rearm."""
    def __init__(self, backend, target, enabled=True, pulse_s=0.06, burst_s=10.0,
                 clock=time.perf_counter, auto_start=False):
        if not 0.02 <= pulse_s <= 0.08 or (burst_s is not None and not 1 <= burst_s <= 300):
            raise ValueError("Invalid pulse/burst duration")
        self.backend, self.target, self.enabled = backend, target, enabled
        self.pulse_s, self.burst_s, self.clock = pulse_s, burst_s, clock
        self.auto_start, self.auto_paused = auto_start, False
        self.lock = threading.RLock()
        self.armed = False
        self.epoch = 0
        self.ready_until = 0.0
        self.burst_until = 0.0
        self.key = None
        self.key_until = 0.0
        self.error = None
        self.press_count = 0
        self.events = queue.Queue()
        self.reason = "观察模式，未开启按键输出"
        self.start_only = False
        self.start_requests = 0
        self.last_start_result = None

    def _event(self, kind, **extra):
        self.events.put(dict(utc=utc_now(), monotonic_s=self.clock(), kind=kind, **extra))

    def _release(self):
        if self.key is None:
            return
        key = self.key
        for _ in range(3):
            try:
                self.backend.send(KEYS[key], "scan", up=True)
                self.key = None
                self._event("key_up", key=key)
                return
            except Exception as exc:
                self.error = str(exc)
        raise RuntimeError(f"释放 {key} 失败：{self.error}")

    def stop(self, reason="已停止输出"):
        with self.lock:
            if self.armed or self.key is not None:
                self.epoch += 1
                self._event("disarm", reason=reason)
            self.armed = False
            self.reason = reason
            self._release()

    def mark_ready(self, frame_at, ready):
        with self.lock:
            self.ready_until = frame_at + 0.25 if ready else 0.0
            if not ready and self.armed:
                self.stop("时间序列或画面无效，已停止输出")

            if ready and self.auto_start and not self.auto_paused and not self.armed:
                self.arm()

    def arm(self):
        with self.lock:
            now = self.clock()
            if not self.enabled:
                self.reason = "本次为只观察运行，按键输出禁用"
                return False
            if self.error:
                self.reason = "控制器已有错误，请结束本次测试后重新准备："+str(self.error)
                return False
            if not self.backend.focused(self.target):
                self.reason = "模拟器不在前台；请切回游戏后再按 F9"
                return False
            if self.backend.modifiers():
                self.reason = "请松开 Shift/Ctrl/Alt/Win 后再按 F9"
                return False
            if not 0 < now <= self.ready_until:
                self.reason = "模型/11帧画面历史尚未就绪或已过期；等就绪提示后重新按 F9"
                return False
            self._release()
            self.epoch += 1
            self.armed = True
            self.burst_until = now+self.burst_s if self.burst_s is not None else math.inf
            self.reason = (f"按键输出已启用，最多 {self.burst_s:g} 秒"
                           if self.burst_s is not None else "按键输出已启用，持续至手动停止")
            self._event("arm", burst_s=self.burst_s)
            return True

    def snapshot(self):
        with self.lock:
            return dict(armed=self.armed, epoch=self.epoch, held_key=self.key,
                        press_count=self.press_count, reason=self.reason, error=self.error,
                        last_start_result=self.last_start_result,
                        fresh_history_ready=0 < self.clock() <= self.ready_until)

    def request_start(self):
        with self.lock:
            self.start_requests += 1
            self._event("start_hotkey",key="F9")
            if self.armed:
                if self.start_only:
                    self._event("start_ignored",reason="already_running")
                else:
                    self.auto_paused = self.auto_start
                    self.stop("F9：手动停止")
                return False
            self.auto_paused = False
            started = self.arm()
            self.last_start_result = dict(request_id=self.start_requests,
                                          accepted=started,reason=self.reason)
            if not started:
                self._event("arm_rejected",reason=self.reason,
                            fresh_history_ready=self.snapshot()['fresh_history_ready'])
            return started

    def manual_stop(self, reason):
        with self.lock:
            self.auto_paused = self.auto_start
            self.stop(reason)

    def manual_stop_keys(self, down):
        return down & {0x57,0x41,0x53,0x44}

    def tick(self):
        with self.lock:
            now = self.clock()
            if self.armed:
                if not self.backend.focused(self.target) or self.backend.modifiers():
                    self.stop("模拟器失焦或检测到组合键，已停止输出")
                elif now >= self.burst_until:
                    self.stop("限时控制结束；需要再次按 F9 才会继续")
                elif now > self.ready_until:
                    self.stop("模型结果超时，已停止输出")
            if self.key is not None and now >= self.key_until:
                self._release()

    def submit(self, action, frame_at, epoch):
        with self.lock:
            self.tick()
            now = self.clock()
            if not self.enabled or not self.armed or epoch != self.epoch:
                return None
            if not 0 <= now-frame_at <= 0.15:
                self.stop("图像到控制超过 150 ms，已丢弃结果")
                return None
            if action not in ACTION_KEYS:
                self.stop("模型返回未知动作")
                raise ValueError("Unknown Method A action")
            desired = ACTION_KEYS[action]
            if self.key != desired:
                self._release()
                # Focus is rechecked immediately before every key-down.
                if not self.backend.focused(self.target):
                    self.stop("按键前焦点改变")
                    return None
                self.key = desired  # Even an ambiguous failure must attempt key-up.
                try:
                    self.backend.send(KEYS[desired], "scan")
                except Exception as exc:
                    self.error = str(exc)
                    self.stop("按键输入失败")
                    raise
                self.press_count += 1
                self._event("key_down", key=desired, action=action)
            self.key_until = min(now+self.pulse_s, frame_at+0.15, self.burst_until)
            return desired


def watch_controls(controller, stop_event, hotkey_callback=None, control_callback=None):
    previous = set()
    backend = controller.backend
    try:
        while not stop_event.is_set():
            watched = (0x78,0x79,0x7B,0x1B,0x4F,0x37,0x57,0x41,0x53,0x44)
            if hotkey_callback:
                watched += (0x75,0x76,0x77)  # F6/F7/F8: mission observations only
            down = {vk for vk in watched if backend.down(vk)}
            if 0x7B in down:  # F12
                controller.stop("F12：结束推理")
                stop_event.set()
                break
            if down & {0x79,0x1B,0x4F,0x37} or controller.manual_stop_keys(down):
                # F10/Esc, pause, controller change, or manual left-stick keys.
                controller.manual_stop("停止键、暂停键、控制器切换或手动操纵")
            elif 0x78 in down-previous:
                controller.request_start()
            controller.tick()
            if control_callback:
                control_callback(controller.snapshot())
            if hotkey_callback and backend.focused(controller.target):
                for vk in sorted((down-previous) & {0x75,0x76,0x77}):
                    hotkey_callback(vk)
            previous = down
            stop_event.wait(0.005)
    except Exception as exc:
        controller.error = str(exc)
        stop_event.set()
    finally:
        try:
            controller.stop("控制监视器退出")
        except Exception as exc:
            controller.error = str(exc)


def load_pipeline(device):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if str(BUNDLE) not in sys.path:
        sys.path.insert(0, str(BUNDLE))
    import torch
    from afn_local.runtime import Pipeline
    torch.set_num_threads(2)
    pipeline = Pipeline(device=device)
    pipeline.warmup()
    pipeline.reset()
    return pipeline


def new_log_dir():
    name = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f") + "_UTC"
    folder = OUTPUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def save_first_images(folder, frame, rgb):
    Image.fromarray(frame).save(folder/'first_simulator_frame.png')
    Image.fromarray(rgb).save(folder/'first_model_rgb.png')


class Runner:
    def __init__(self, backend, target, crop=(0,0,1,1), device="auto", control_enabled=True,
                 max_frames=0, max_seconds=300, callback=lambda kind, value: None, output=None,
                 burst_s=10.0, frame_callback=None, hotkey_callback=None, control_callback=None,
                 auto_start=False):
        self.backend, self.target, self.crop, self.device = backend, target, crop, device
        self.max_frames, self.max_seconds, self.callback = max_frames, max_seconds, callback
        self.output = Path(output) if output else new_log_dir()
        self.output.mkdir(parents=True, exist_ok=True)
        self.stop_event = threading.Event()
        self.controller = OutputController(backend, target, enabled=control_enabled,
                                           burst_s=burst_s, auto_start=auto_start)
        self.frame_callback = frame_callback
        self.hotkey_callback, self.control_callback = hotkey_callback, control_callback
        self.summary = None

    def run(self):
        import mss
        count, good_frames, resets = 0, 0, 0
        latencies, actions = [], {name:0 for name in ACTION_KEYS}
        error = None
        metadata = dict(schema="method_a.virtual_flight.demo.v1", started_utc=utc_now(),
                        simulator_version="1.4.0", controller="FPV Remote Controller 2 / Mode 2 / N",
                        target_exe=self.target.exe, crop=self.crop, action_keys=ACTION_KEYS,
                        telemetry_source="fixed_demo_constants", goal=DEMO_GOAL, state=DEMO_STATE,
                        clock_source="time.perf_counter / QueryPerformanceCounter on Windows",
                        camera_calibrated=False, hardware_output=False,
                        keyboard_control_available=self.controller.enabled, target_hz=10,
                        pulse_s=self.controller.pulse_s, max_burst_s=self.controller.burst_s)
        (self.output/'session.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
        watcher = threading.Thread(target=watch_controls, args=(self.controller,self.stop_event,
                                   self.hotkey_callback,self.control_callback), daemon=False)
        watcher.start()
        image_writer = ThreadPoolExecutor(max_workers=1)
        first_images = None
        started = None
        try:
            self.callback("status", "正在加载 Method A 和深度模型…按键输出尚未启用。")
            pipeline = load_pipeline(self.device)
            if self.stop_event.is_set():
                return
            self.backend.activate(self.target)
            mode_message = (
                "模型就绪后自动持续控制；F10/Esc 暂停，F9 恢复，F12 结束。"
                if self.controller.auto_start else
                "先观察推理，F9 才开启限时控制。" if self.controller.enabled else
                "本次只观察，按键输出已禁用。"
            )
            self.callback("status", "模型已就绪。请保持模拟器前台；" + mode_message)
            started = time.perf_counter()
            last_frame, last_shape = None, None
            next_tick, next_preview, last_notice = started, started, 0.0
            with mss.MSS() as screen, (self.output/'decisions.jsonl').open('w',encoding='utf-8') as log, (self.output/'key_events.jsonl').open('w',encoding='utf-8') as key_log:
                while not self.stop_event.is_set() and (self.max_seconds is None or time.perf_counter()-started < self.max_seconds):
                    wait = next_tick-time.perf_counter()
                    if wait > 0 and self.stop_event.wait(wait):
                        break
                    epoch = self.controller.snapshot()["epoch"]
                    try:
                        frame, frame_at, box = self.backend.capture(self.target,screen)
                    except InterruptedError as exc:
                        self.controller.stop(str(exc))
                        self.controller.mark_ready(0,False)
                        pipeline.reset()
                        good_frames, last_frame = 0, None
                        if time.perf_counter()-last_notice > 2:
                            self.callback("status", str(exc))
                            last_notice = time.perf_counter()
                        next_tick = time.perf_counter()+0.1
                        continue
                    shape = frame.shape
                    captured_at = time.perf_counter()
                    if self.frame_callback:
                        self.frame_callback(frame, frame_at, count)
                    if self.stop_event.is_set():
                        break
                    if last_frame is not None and (not 0.05 <= frame_at-last_frame <= 0.15 or shape != last_shape):
                        pipeline.reset()
                        good_frames = 0
                        resets += 1
                        self.controller.stop("采样间隔或画面尺寸改变，重建 11 帧历史")
                    last_frame, last_shape = frame_at, shape
                    rgb, actual_roi = prepare_rgb(frame,self.crop)
                    if count == 0:
                        # PNG compression must not block the 10 Hz inference loop.
                        first_images = image_writer.submit(save_first_images,self.output,frame,rgb)
                    inference_started = time.perf_counter()
                    result = pipeline.step(rgb,DEMO_GOAL,DEMO_STATE,frame_at,frame_at)
                    elapsed_ms = (time.perf_counter()-frame_at)*1000
                    good_frames += 1
                    fresh = elapsed_ms <= 150 and float(rgb.std()) > 1
                    self.controller.mark_ready(frame_at, good_frames >= 11 and fresh)
                    sent = self.controller.submit(result['action_name'],frame_at,epoch)
                    state = self.controller.snapshot()
                    row = dict(utc=utc_now(), frame=count, demo_telemetry=True,
                               goal=DEMO_GOAL, state=DEMO_STATE, camera_rect=box, crop_pixels=actual_roi,
                               history_frames=min(good_frames,11), capture_to_decision_ms=elapsed_ms,
                               capture_ms=(captured_at-frame_at)*1000,
                               preprocess_ms=(inference_started-captured_at)*1000,
                               requested_key=sent, output=state, **result)
                    log.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                    log.flush()
                    self._flush_key_events(key_log)
                    latencies.append(elapsed_ms)
                    actions[result['action_name']] += 1
                    count += 1
                    self.callback("decision", row)
                    if time.perf_counter() >= next_preview:
                        self.callback("image",rgb.copy())
                        next_preview = time.perf_counter()+0.5
                    if state['error']:
                        raise RuntimeError(state['error'])
                    if self.max_frames and count >= self.max_frames:
                        break
                    next_tick = frame_at+0.1  # Never queue stale frames to catch up.
                self.controller.stop("本次推理结束")
                self._flush_key_events(key_log)
        except Exception as exc:
            error = str(exc)
            self.callback("status", "测试停止："+error)
        finally:
            self.stop_event.set()
            try:
                self.controller.stop("测试结束，释放按键")
            except Exception as exc:
                error = str(exc)
            watcher.join(timeout=2)
            if watcher.is_alive():
                error = "控制线程未按时退出"
            error = error or self.controller.error
            image_writer.shutdown(wait=True)
            if first_images is not None:
                try:
                    first_images.result()
                except Exception as exc:
                    error = error or f"首帧图片保存失败：{exc}"
            # Include final cleanup events even if capture/model/log writing failed.
            with (self.output/'key_events.jsonl').open('a',encoding='utf-8') as key_log:
                self._flush_key_events(key_log)
            self.summary = dict(frames=count, actions=actions, history_resets=resets,
                                elapsed_s=time.perf_counter()-started if started else None,
                                mean_ms=float(np.mean(latencies)) if latencies else None,
                                p95_ms=float(np.percentile(latencies,95)) if latencies else None,
                                max_ms=max(latencies) if latencies else None,
                                over_100ms=sum(value>100 for value in latencies),
                                key_down_events=self.controller.press_count,
                                final_output=self.controller.snapshot(), error=error,
                                demo_telemetry=True, camera_calibrated=False,
                                validated_navigation=False, hardware_output=False,
                                output_dir=str(self.output))
            (self.output/'summary.json').write_text(json.dumps(self.summary,ensure_ascii=False,indent=2),encoding='utf-8')
            self.callback("done",self.summary)

    def _flush_key_events(self, file):
        while True:
            try:
                event = self.controller.events.get_nowait()
            except queue.Empty:
                break
            file.write(json.dumps(event,ensure_ascii=False)+'\n')
        file.flush()


class App:
    def __init__(self, root, backend, device="auto"):
        self.root, self.backend = root, backend
        self.device = device
        self.targets, self.runner, self.worker = [], None, None
        self.events = queue.Queue()
        self.preview_busy = False
        root.title("Method A · Virtual Flight 演示测试")
        root.geometry("1020x920")
        root.minsize(1000,860)
        root.option_add("*Font", "{Microsoft YaHei UI} 10")
        panel = ttk.Frame(root,padding=14)
        panel.pack(fill='both',expand=True)
        ttk.Label(panel,text="实时画面 → Method A → Delete / Home / Page Down",font=("Microsoft YaHei UI",14,"bold")).pack(anchor='w')
        ttk.Label(panel,text="演示输入：目标始终在机头前方 20 m；速度 0、航向 0、高度 1.5 m。\n当前没有真实遥测，画面裁剪也未经相机标定；本工具用于连通性测试。",wraplength=850,foreground='#805000').pack(anchor='w',pady=8)
        row = ttk.Frame(panel); row.pack(fill='x')
        self.window = ttk.Combobox(row,state='readonly',width=65)
        self.window.pack(side='left',fill='x',expand=True)
        ttk.Button(row,text="刷新窗口",command=self.refresh).pack(side='left',padx=6)
        row = ttk.Frame(panel); row.pack(fill='x',pady=8)
        ttk.Label(row,text="裁剪 左,上,右,下：").pack(side='left')
        self.crop = tk.StringVar(value="0,0,1,1")
        self.crop_entry = ttk.Entry(row,textvariable=self.crop,width=25)
        self.crop_entry.pack(side='left')
        self.preview_button = ttk.Button(row,text="截取画面并框选裁剪",command=self.preview)
        self.preview_button.pack(side='left',padx=8)
        row = ttk.Frame(panel); row.pack(fill='x',pady=6)
        self.start_button = ttk.Button(row,text="启动推理（先观察，不发按键）",command=self.start)
        self.start_button.pack(side='left')
        ttk.Button(row,text="停止按键输出",command=self.disarm).pack(side='left',padx=6)
        ttk.Button(row,text="结束推理",command=self.stop).pack(side='left')
        ttk.Label(panel,text="保持 FPV Remote Controller 2 / 美国手 / N 档。手动起飞并悬停后再按 F9。\nF9：最多 10 秒控制；F10 / Esc：停止输出；F12：结束推理。失焦也会停止。",wraplength=850).pack(anchor='w',pady=8)
        self.status = tk.StringVar(value="先预览裁剪，确认模型看到飞行场景，然后启动推理。")
        ttk.Label(panel,textvariable=self.status,foreground='#174b7a',wraplength=850).pack(fill='x')
        self.result = tk.StringVar(value="尚未推理")
        ttk.Label(panel,textvariable=self.result,font=("Microsoft YaHei UI",12),wraplength=850).pack(anchor='w',pady=6)
        self.output_status = tk.StringVar(value="按键输出：关闭")
        ttk.Label(panel,textvariable=self.output_status,wraplength=850).pack(anchor='w')
        image_box = ttk.Frame(panel,width=448,height=252)
        image_box.pack(pady=8)
        image_box.pack_propagate(False)
        self.image_label = ttk.Label(image_box,text="模型收到的 224×126 RGB（放大显示）",anchor='center')
        self.image_label.pack(fill='both',expand=True)
        ttk.Button(panel,text="打开本次日志",command=self.open_logs).pack(anchor='w')
        ttk.Label(panel,text="只控制模拟器右摇杆；起飞、升降、偏航由你操作。先关闭键位测试工具及旧硬件键盘转发脚本。",wraplength=850).pack(anchor='w',pady=6)
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh()
        root.after(80,self.poll)

    def refresh(self):
        try:
            self.targets = self.backend.windows()
            self.window['values'] = [f'{target.title} (PID {target.pid})' for target in self.targets]
            if self.targets:
                self.window.current(0)
            else:
                self.window.set('')
                self.status.set("没有找到模拟器窗口，请打开 Virtual Flight 后刷新。")
        except Exception as exc:
            self.status.set(str(exc))

    def selected(self):
        index = self.window.current()
        if index < 0 or index >= len(self.targets):
            raise ValueError("请先打开模拟器并刷新窗口。")
        return self.targets[index]

    def show_image(self, rgb):
        self.photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((448,252)))
        self.image_label.configure(image=self.photo,text='')

    def preview(self):
        if self.preview_busy or (self.worker and self.worker.is_alive()):
            return
        try:
            target = self.selected()
        except ValueError as exc:
            messagebox.showerror("未选择窗口",str(exc),parent=self.root); return
        self.preview_busy = True
        self.start_button['state'] = 'disabled'
        self.status.set("切到模拟器截取一帧；随后回到本工具框选。")
        def capture():
            try:
                import mss
                self.backend.activate(target)
                deadline = time.perf_counter()+12
                while not self.backend.focused(target):
                    if time.perf_counter()>deadline:
                        raise RuntimeError("请手动将模拟器切到前台再重试。")
                    time.sleep(0.05)
                time.sleep(0.3)
                with mss.MSS() as screen:
                    frame,_,_ = self.backend.capture(target,screen)
                self.events.put(("crop_preview",frame))
            except Exception as exc:
                self.events.put(("preview_error",str(exc)))
        threading.Thread(target=capture,daemon=True).start()

    def crop_dialog(self, frame):
        dialog = tk.Toplevel(self.root)
        dialog.title("框选飞行场景：尽量避开菜单、虚拟遥控器和 HUD")
        factor = min(840/frame.shape[1],480/frame.shape[0])
        width,height = round(frame.shape[1]*factor),round(frame.shape[0]*factor)
        photo = ImageTk.PhotoImage(Image.fromarray(frame).resize((width,height)))
        canvas = tk.Canvas(dialog,width=width,height=height,highlightthickness=0)
        canvas.pack()
        canvas.create_image(0,0,image=photo,anchor='nw')
        canvas.image = photo
        selected = [0,0,width,height]
        rectangle = canvas.create_rectangle(*selected,outline='yellow',width=2)
        def press(event):
            selected[:] = [event.x,event.y,event.x,event.y]
        def drag(event):
            selected[2:] = [max(0,min(width,event.x)),max(0,min(height,event.y))]
            canvas.coords(rectangle,*selected)
        def apply():
            x0,x1 = sorted([selected[0],selected[2]])
            y0,y1 = sorted([selected[1],selected[3]])
            crop = (x0/width,y0/height,x1/width,y1/height)
            try:
                rgb,_ = prepare_rgb(frame,crop)
            except ValueError as exc:
                messagebox.showerror("裁剪区域",str(exc),parent=dialog); return
            self.crop.set(','.join(f'{value:.4f}' for value in crop))
            self.show_image(rgb)
            self.status.set("裁剪已设置。模型输入会在框内进一步居中取 16:9。")
            dialog.destroy()
        canvas.bind('<ButtonPress-1>',press)
        canvas.bind('<B1-Motion>',drag)
        ttk.Label(dialog,text="拖动框选，或直接保留整幅画面；裁剪只用于演示，并非相机标定。").pack(pady=5)
        ttk.Button(dialog,text="使用这个区域",command=apply).pack(pady=5)
        dialog.lift()
        dialog.focus_force()

    def start(self):
        if self.preview_busy or (self.worker and self.worker.is_alive()):
            return
        try:
            target,crop = self.selected(),parse_crop(self.crop.get())
        except ValueError as exc:
            messagebox.showerror("不能启动",str(exc),parent=self.root); return
        self.runner = Runner(self.backend,target,crop=crop,device=self.device,callback=lambda kind,value:self.events.put((kind,value)))
        self.start_button['state'] = 'disabled'
        self.preview_button['state'] = 'disabled'
        self.crop_entry['state'] = 'disabled'
        self.worker = threading.Thread(target=self.runner.run,daemon=False)
        self.worker.start()

    def disarm(self):
        if self.runner:
            try:
                self.runner.controller.stop("用户点击停止输出")
            except Exception as exc:
                self.status.set(str(exc))

    def stop(self):
        if self.runner:
            self.disarm()
            self.runner.stop_event.set()

    def open_logs(self):
        folder = self.runner.output if self.runner else OUTPUT_ROOT
        folder.mkdir(parents=True,exist_ok=True)
        os.startfile(folder)

    def poll(self):
        while True:
            try:
                kind,value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'status':
                self.status.set(value)
            elif kind == 'image':
                self.show_image(value)
            elif kind == 'decision':
                probs = value['probabilities']
                self.result.set(f"{value['action_name']} → {ACTION_KEYS[value['action_name']]} | 左 {probs[0]:.2f} 前 {probs[1]:.2f} 右 {probs[2]:.2f} | {value['capture_to_decision_ms']:.1f} ms")
            elif kind == 'done':
                self.status.set(f"本次结束：{value['frames']} 帧，实际按下 {value['key_down_events']} 次。" + (f" 错误：{value['error']}" if value['error'] else ''))
                for widget in (self.start_button,self.preview_button,self.crop_entry):
                    widget['state'] = 'normal'
            elif kind in ('crop_preview','preview_error'):
                self.preview_busy = False
                self.start_button['state'] = 'normal'
                if kind == 'crop_preview':
                    self.crop_dialog(value)
                else:
                    self.status.set(value)
        if self.runner:
            state = self.runner.controller.snapshot()
            self.output_status.set(('输出中：' if state['armed'] else '输出关闭：')+state['reason'])
        self.root.after(80,self.poll)

    def close(self):
        self.stop()
        if self.worker and self.worker.is_alive():
            self.status.set("正在结束推理并释放按键…")
            self.root.after(50,self.close)
        else:
            self.root.destroy()


def smoke_test(device, frames, output):
    pipeline = load_pipeline(device)
    frame = np.asarray(Image.open(BUNDLE/'examples'/'rectified_rgb.png').convert('RGB')).copy()
    rows = [pipeline.step(frame,DEMO_GOAL,DEMO_STATE,i*0.1,i*0.1) for i in range(frames)]
    report = dict(frames=len(rows), last_result=rows[-1], keyboard_events_sent=0,
                  source='bundled_rectified_image', demo_telemetry=True,
                  mean_processing_ms=float(np.mean([row['processing_ms'] for row in rows])))
    output.mkdir(parents=True,exist_ok=True)
    (output/'smoke_test.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke-test',action='store_true')
    modes.add_argument('--observe',action='store_true',help='capture/infer only; keyboard output structurally disabled')
    modes.add_argument('--continuous',action='store_true',help='run Method A until F12/Ctrl+C; F10/Esc pauses output')
    modes.add_argument('--self-check',action='store_true',help='build GUI only; no capture or input')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--sim-exe',type=Path,default=SIM_EXE)
    parser.add_argument('--crop',default='0,0,1,1')
    parser.add_argument('--frames',type=int,default=30)
    parser.add_argument('--seconds',type=float,default=30)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.frames<1 or not math.isfinite(args.seconds) or args.seconds<=0:
        parser.error('--frames and --seconds must be positive')
    if args.smoke_test:
        smoke_test(args.device,args.frames,args.output or new_log_dir())
        return
    enable_dpi_awareness()
    backend = SimulatorWindow(args.sim_exe)
    if args.observe:
        targets = backend.windows()
        if len(targets)!=1:
            parser.error(f'Expected one Virtual Flight window, found {len(targets)}')
        runner = Runner(backend,targets[0],crop=parse_crop(args.crop),device=args.device,
                        control_enabled=False,max_frames=args.frames,max_seconds=args.seconds,
                        output=args.output,callback=lambda kind,value: print(value,flush=True) if kind=='status' else None)
        runner.run()
        print(json.dumps(runner.summary,ensure_ascii=False,indent=2))
        if runner.summary['error'] or runner.summary['frames'] == 0:
            raise SystemExit(1)
        return
    if args.continuous:
        targets = backend.windows()
        if len(targets)!=1:
            parser.error(f'Expected one Virtual Flight window, found {len(targets)}')
        runner = Runner(backend, targets[0], crop=parse_crop(args.crop), device=args.device,
                        control_enabled=True, max_frames=0, max_seconds=None,
                        burst_s=None, auto_start=True, output=args.output,
                        callback=lambda kind,value: print(value,flush=True) if kind=='status' else None)
        try:
            runner.run()
        except KeyboardInterrupt:
            pass
        if runner.summary is not None:
            print(json.dumps(runner.summary,ensure_ascii=False,indent=2))
            if runner.summary['error']:
                raise SystemExit(1)
        return
    root = tk.Tk()
    app = App(root,backend,device=args.device)
    if args.self_check:
        root.update_idletasks()
        print(json.dumps(dict(windows=len(app.targets),requested_size=[root.winfo_reqwidth(),root.winfo_reqheight()],keyboard_events_sent=0)))
        root.destroy()
    else:
        root.mainloop()


if __name__ == '__main__':
    main()
