"""Interactive, one-key-at-a-time DJI Virtual Flight keyboard mapping probe.

Windows/Python standard library only. No serial, firmware, model, or HID writes.
Run without arguments for the GUI; --self-check builds it without sending input.
"""
from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as wt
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

ROOT = Path(__file__).resolve().parents[1]
SIM_EXE = Path(r"D:\Dowload\WindowsNoEditor\DFSM\Binaries\Win64\DFSM-Win64-Shipping.exe")
LOG_DIR = ROOT / "autonomy" / "logs" / "virtual_flight_key_probe"


@dataclass(frozen=True)
class Key:
    name: str
    vk: int
    scan: int
    extended: bool = False


# Set-1 scan codes: navigation cluster has E0; numeric keypad usually does not.
# Fn is implemented by laptop firmware: inject its resulting key, not Fn itself.
KEYS = {key.name: key for key in [
    Key("Delete", 0x2E, 0x53, True), Key("Home", 0x24, 0x47, True),
    Key("End", 0x23, 0x4F, True), Key("Page Up", 0x21, 0x49, True),
    Key("Page Down", 0x22, 0x51, True), Key("Insert", 0x2D, 0x52, True),
    Key("Up", 0x26, 0x48, True), Key("Down", 0x28, 0x50, True),
    Key("Left", 0x25, 0x4B, True), Key("Right", 0x27, 0x4D, True),
    Key("Space", 0x20, 0x39), Key("Enter", 0x0D, 0x1C),
    Key("Tab", 0x09, 0x0F), Key("Backspace", 0x08, 0x0E),
    Key("Numpad Enter", 0x0D, 0x1C, True),
    Key("Numpad Decimal", 0x6E, 0x53), Key("Numpad +", 0x6B, 0x4E),
    Key("Numpad -", 0x6D, 0x4A), Key("Numpad *", 0x6A, 0x37),
    Key("Numpad /", 0x6F, 0x35, True),
]}
for letter, scan in zip("QWERTYUIOPASDFGHJKLZXCVBNM",
                        [16,17,18,19,20,21,22,23,24,25,30,31,32,33,34,35,36,37,38,44,45,46,47,48,49,50]):
    KEYS[letter] = Key(letter, ord(letter), scan)
for digit, scan in zip("1234567890", range(2, 12)):
    KEYS[digit] = Key(digit, ord(digit), scan)
for number, scan in enumerate([0x52,0x4F,0x50,0x51,0x4B,0x4C,0x4D,0x47,0x48,0x49]):
    name = f"Numpad {number}"
    KEYS[name] = Key(name, 0x60 + number, scan)
for number, scan in enumerate([0x3B,0x3C,0x3D,0x3E,0x3F,0x40,0x41,0x42,0x43,0x44,0x57], 1):
    KEYS[f"F{number}"] = Key(f"F{number}", 0x6F + number, scan)

OBSERVATIONS = {
    "未确认": None,
    "右摇杆向前": "right_forward", "右摇杆向后": "right_backward",
    "右摇杆向左": "right_left", "右摇杆向右": "right_right",
    "左摇杆向前": "left_forward", "左摇杆向后": "left_backward",
    "左摇杆向左": "left_left", "左摇杆向右": "left_right",
    "暂停／恢复": "pause", "视角上调": "view_up", "视角下调": "view_down",
    "切换控制器": "switch_controller", "没有看到变化": "no_visible_change",
    "其他操作（填写备注）": "other",
}
MODE2_NORMAL_ACTIONS = {
    "right_forward": "前进（俯仰轴）", "right_backward": "后退（俯仰轴）",
    "right_left": "向左平移（横滚轴）", "right_right": "向右平移（横滚轴）",
    "left_forward": "上升（油门／升降轴）", "left_backward": "下降（油门／升降轴）",
    "left_left": "机头左转（偏航）", "left_right": "机头右转（偏航）",
}


class KEYBDINPUT(ct.Structure):
    _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD), ("dwFlags", wt.DWORD),
                ("time", wt.DWORD), ("dwExtraInfo", ct.c_size_t)]


class MOUSEINPUT(ct.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ct.c_size_t)]


class HARDWAREINPUT(ct.Structure):
    _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD), ("wParamH", wt.WORD)]


class INPUT_UNION(ct.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ct.Structure):
    _fields_ = [("type", wt.DWORD), ("data", INPUT_UNION)]


def make_event(key: Key, mode: str, up: bool) -> INPUT:
    if mode not in ("scan", "vk"):
        raise ValueError("Unknown injection mode")
    flags = (1 if key.extended else 0) | (2 if up else 0) | (8 if mode == "scan" else 0)
    event = INPUT()
    event.type = 1
    event.data.ki = KEYBDINPUT(0 if mode == "scan" else key.vk, key.scan, flags, 0, 0)
    return event


@dataclass(frozen=True)
class Target:
    hwnd: int
    pid: int
    title: str
    exe: str


class WindowsInput:
    """Bind input to an enumerated, exact-executable DFSM window."""
    def __init__(self, exe: Path):
        if os.name != "nt":
            raise RuntimeError("This tool needs Windows.")
        self.exe = os.path.normcase(os.path.abspath(exe))
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.callback_type = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        signatures = [
            (self.user.EnumWindows, [self.callback_type, wt.LPARAM], wt.BOOL),
            (self.user.IsWindowVisible, [wt.HWND], wt.BOOL),
            (self.user.IsWindow, [wt.HWND], wt.BOOL),
            (self.user.IsIconic, [wt.HWND], wt.BOOL),
            (self.user.GetWindowTextW, [wt.HWND, wt.LPWSTR, ct.c_int], ct.c_int),
            (self.user.GetWindowThreadProcessId, [wt.HWND, ct.POINTER(wt.DWORD)], wt.DWORD),
            (self.user.GetForegroundWindow, [], wt.HWND),
            (self.user.SetForegroundWindow, [wt.HWND], wt.BOOL),
            (self.user.ShowWindow, [wt.HWND, ct.c_int], wt.BOOL),
            (self.user.GetAsyncKeyState, [ct.c_int], wt.SHORT),
            (self.user.GetKeyState, [ct.c_int], wt.SHORT),
            (self.user.SendInput, [wt.UINT, ct.POINTER(INPUT), ct.c_int], wt.UINT),
            (self.kernel.OpenProcess, [wt.DWORD, wt.BOOL, wt.DWORD], wt.HANDLE),
            (self.kernel.CloseHandle, [wt.HANDLE], wt.BOOL),
            (self.kernel.QueryFullProcessImageNameW, [wt.HANDLE, wt.DWORD, wt.LPWSTR, ct.POINTER(wt.DWORD)], wt.BOOL),
        ]
        for function, args, result in signatures:
            function.argtypes, function.restype = args, result

    def identity(self, hwnd):
        pid = wt.DWORD()
        self.user.GetWindowThreadProcessId(hwnd, ct.byref(pid))
        handle = self.kernel.OpenProcess(0x1000, False, pid.value)
        if not handle:
            return pid.value, ""
        try:
            text, size = ct.create_unicode_buffer(32768), wt.DWORD(32768)
            ok = self.kernel.QueryFullProcessImageNameW(handle, 0, text, ct.byref(size))
            return pid.value, os.path.normcase(text.value) if ok else ""
        finally:
            self.kernel.CloseHandle(handle)

    def windows(self):
        found = []
        @self.callback_type
        def visit(hwnd, _):
            if self.user.IsWindowVisible(hwnd):
                pid, exe = self.identity(hwnd)
                if exe == self.exe:
                    title = ct.create_unicode_buffer(512)
                    self.user.GetWindowTextW(hwnd, title, len(title))
                    found.append(Target(int(hwnd), pid, title.value or "DFSM", exe))
            return True
        if not self.user.EnumWindows(visit, 0):
            raise ct.WinError(ct.get_last_error())
        return found

    def valid(self, target):
        return bool(self.user.IsWindow(target.hwnd)) and self.identity(target.hwnd) == (target.pid, target.exe)

    def focused(self, target):
        return self.user.GetForegroundWindow() == target.hwnd and self.valid(target)

    def activate(self, target):
        if not self.valid(target):
            raise RuntimeError("模拟器窗口已经关闭或更换，请刷新窗口列表。")
        if self.user.IsIconic(target.hwnd):
            self.user.ShowWindow(target.hwnd, 9)
        self.user.SetForegroundWindow(target.hwnd)  # May be refused; never bypass Windows focus rules.

    def down(self, vk):
        return bool(self.user.GetAsyncKeyState(vk) & 0x8000)

    def cancelled(self):
        return self.down(0x7B) or self.down(0x1B)  # F12 / Esc

    def modifiers(self):
        return any(self.down(key) for key in (0x10, 0x11, 0x12, 0x5B, 0x5C))

    def numlock(self):
        return bool(self.user.GetKeyState(0x90) & 1)

    def send(self, key, mode, up=False):
        event = make_event(key, mode, up)
        ct.set_last_error(0)
        if self.user.SendInput(1, ct.byref(event), ct.sizeof(INPUT)) != 1:
            raise RuntimeError(f"SendInput 未接受按键（错误 {ct.get_last_error()}）。检查工具与模拟器的权限级别。")


class Cancelled(Exception):
    pass


def pulse(backend, target, key, mode, duration, cancel, status, clock=time.monotonic, sleep=time.sleep):
    """One bounded pulse, always followed by key-up, including on focus loss."""
    if not math.isfinite(duration) or not 0.1 <= duration <= 1.5:
        raise ValueError("按住时间必须在 0.1–1.5 秒之间。")
    make_event(key, mode, False)  # Validate before activation.
    result = {"key": key.name, "input_mode": mode, "hold_s": duration,
              "key_down_accepted": False, "key_up_accepted": False, "status": "cancelled"}
    attempted = False
    def check():
        if cancel.is_set() or backend.cancelled():
            raise Cancelled("已取消")
    try:
        check()
        backend.activate(target)
        deadline, stable_since = clock() + 12, None
        status("请切到 Virtual Flight；等待窗口稳定后倒数 2 秒。F12 可取消。")
        while clock() < deadline:
            check()
            if backend.focused(target) and not backend.modifiers():
                if stable_since is None:
                    stable_since = clock()
                if clock() - stable_since >= 2:
                    break
            else:
                stable_since = None
            sleep(0.02)
        else:
            raise Cancelled("未获得模拟器焦点，没有发送按键。")
        check()
        if not backend.focused(target) or backend.modifiers() or backend.down(key.vk):
            raise Cancelled("焦点变化或实体键仍被按住，没有发送按键。")
        result["num_lock"] = backend.numlock()
        status(f"正在测试 {key.name}，按住 {duration:.2f} 秒…")
        attempted = True
        backend.send(key, mode)
        result["key_down_accepted"] = True
        started = clock()
        while clock() - started < duration:
            check()
            if not backend.focused(target) or backend.modifiers():
                raise Cancelled("已失去焦点或检测到组合键，提前释放。")
            sleep(0.01)
        result["status"] = "completed"
    except Cancelled as exc:
        result["message"] = str(exc)
    except Exception as exc:
        result.update(status="error", message=str(exc))
    finally:
        if attempted:
            # Send key-up even after focus loss or an ambiguous key-down error.
            for attempt in range(3):
                try:
                    backend.send(key, mode, up=True)
                    result["key_up_accepted"] = True
                    break
                except Exception as exc:
                    result.update(status="error", message=f"释放按键失败：{exc}")
                    sleep(0.01)
            if not result["key_up_accepted"]:
                result["message"] += "；请手动按下并松开该键，或退出模拟器。"
    return result


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Recorder:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.records = []
        path = self.folder / "observations.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(json.loads(line))

    def append(self, filename, row):
        self.folder.mkdir(parents=True, exist_ok=True)
        with (self.folder / filename).open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def save(self, trial, observed_label, release_label, notes):
        observation = OBSERVATIONS[observed_label]
        if trial["status"] != "completed" or not trial["key_up_accepted"]:
            raise ValueError("请先完成一次按键测试再记录。")
        if observation is None:
            raise ValueError("请选择实际观察到的结果。")
        if observation == "other" and not notes.strip():
            raise ValueError("其他操作需要填写备注。")
        action = MODE2_NORMAL_ACTIONS.get(observation, "")
        if trial["controller_mode"] != "FPV Remote Controller 2 / Mode 2 / N":
            action = "当前模式未套用 Mode 2 / N 动作解释"
        row = {**trial, "recorded_utc": utc_now(), "observed": observation,
               "observed_label": observed_label, "mode2_n_expected_action": action,
               "released_to_center": {"未观察": None, "是": True, "否": False}[release_label],
               "notes": notes.strip(), "evidence": "user_visual_observation"}
        self.append("observations.jsonl", row)
        self.records.append(row)
        self.export()
        return row

    def export(self):
        lines = ["DJI Virtual Flight 键位测试结果", "电脑：ASUS ROG Zephyrus G14 GA401QE",
                 "软件：DJI Virtual Flight Windows 1.4.0", "时间戳采用 UTC。",
                 "记录为用户视觉观察；无变化不能证明该键没有绑定。",
                 "机体动作解释仅适用于 FPV Remote Controller 2 / Mode 2 / N。", ""]
        for row in self.records:
            lines.append(f"{row['recorded_utc']} | {row['key']} | {row['input_mode']} | {row['observed_label']}")
            lines.append(f"  模式：{row['controller_mode']}；实体遥控器：{row['physical_controller']}；NumLock：{row.get('num_lock')}")
            lines.append(f"  Mode 2 / N 动作解释：{row['mode2_n_expected_action'] or '不适用'}；松开后回中：{row['released_to_center']}")
            if row["notes"]:
                lines.append("  备注：" + row["notes"])
        temp = self.folder / "keymap.txt.tmp"
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
        temp.replace(self.folder / "keymap.txt")


class ProbeApp:
    def __init__(self, root, backend, recorder):
        self.root, self.backend, self.recorder = root, backend, recorder
        self.events, self.cancel = queue.Queue(), threading.Event()
        self.worker = None
        self.last_trial = None
        self.targets = []
        root.title("Virtual Flight 键位测试 — 单键输入")
        root.geometry("880x700")
        root.minsize(820, 660)
        root.option_add("*Font", "{Microsoft YaHei UI} 10")
        outer = ttk.Frame(root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="1. 选择键 → 2. 测试并观察摇杆 → 3. 切回工具记录结果", font=("Microsoft YaHei UI", 13, "bold")).pack(anchor="w")
        ttk.Label(outer, text="每次仅发送一个键。F12 / Esc 取消；切离模拟器立即释放。\n先用已知 Delete 检查输入，再测试翻页／导航键。请关闭旧 keyboard_control.py。", wraplength=820).pack(anchor="w", pady=(6, 10))

        window_row = ttk.Frame(outer)
        window_row.pack(fill="x")
        self.window_choice = ttk.Combobox(window_row, state="readonly")
        self.window_choice.pack(side="left", fill="x", expand=True)
        ttk.Button(window_row, text="刷新模拟器窗口", command=self.refresh).pack(side="left", padx=(8, 0))
        context = ttk.Frame(outer)
        context.pack(fill="x", pady=8)
        self.controller_mode = tk.StringVar(value="FPV Remote Controller 2 / Mode 2 / N")
        ttk.Combobox(context, textvariable=self.controller_mode, state="readonly", width=43,
                     values=["FPV Remote Controller 2 / Mode 2 / N", "其他模式（请在备注中说明）"]).pack(side="left")
        self.physical = tk.StringVar(value="已连接实体遥控器")
        ttk.Combobox(context, textvariable=self.physical, state="readonly", width=21,
                     values=["已连接实体遥控器", "未连接实体遥控器", "不确定"]).pack(side="left", padx=8)

        chooser = ttk.LabelFrame(outer, text="选择要测试的键（下方按钮只选择，不会立即发送）", padding=8)
        chooser.pack(fill="x")
        row = ttk.Frame(chooser)
        row.pack(fill="x", pady=(0, 8))
        self.key = tk.StringVar(value="Delete")
        ttk.Combobox(row, textvariable=self.key, values=list(KEYS), state="readonly", width=20).pack(side="left")
        self.mode = tk.StringVar(value="扫描码（推荐）")
        ttk.Combobox(row, textvariable=self.mode, values=["扫描码（推荐）", "虚拟键码"], state="readonly", width=18).pack(side="left", padx=8)
        ttk.Label(row, text="按住秒数").pack(side="left")
        self.duration = tk.StringVar(value="0.40")
        ttk.Spinbox(row, textvariable=self.duration, from_=0.1, to=1.5, increment=0.1, width=6).pack(side="left", padx=6)
        for names in [["Insert", "Home", "Page Up", "Delete", "End", "Page Down"],
                      ["Up", "Down", "Left", "Right", "Numpad 8", "Numpad 2"],
                      ["W", "A", "S", "D", "Numpad 4", "Numpad 6"]]:
            row = ttk.Frame(chooser)
            row.pack(fill="x", pady=2)
            for name in names:
                ttk.Button(row, text=name, width=15, command=lambda value=name: self.key.set(value)).pack(side="left", padx=2)

        row = ttk.Frame(outer)
        row.pack(fill="x", pady=10)
        self.test_button = ttk.Button(row, text="测试选中键（等待 2 秒后短按）", command=self.start)
        self.test_button.pack(side="left")
        ttk.Button(row, text="取消 / 释放", command=self.cancel.set).pack(side="left", padx=8)
        self.status = tk.StringVar(value="就绪；启动工具不会发送任何按键。")
        ttk.Label(outer, textvariable=self.status, wraplength=820, foreground="#174b7a").pack(fill="x", pady=(0, 8))
        record = ttk.LabelFrame(outer, text="记录刚才那一次测试（不会自动推断动作）", padding=8)
        record.pack(fill="x")
        self.trial_label = tk.StringVar(value="尚未完成测试")
        ttk.Label(record, textvariable=self.trial_label).pack(anchor="w")
        row = ttk.Frame(record)
        row.pack(fill="x", pady=6)
        self.observed = tk.StringVar(value="未确认")
        ttk.Combobox(row, textvariable=self.observed, values=list(OBSERVATIONS), state="readonly", width=25).pack(side="left")
        ttk.Label(row, text="松开后摇杆回中？").pack(side="left", padx=(12, 4))
        self.released = tk.StringVar(value="未观察")
        ttk.Combobox(row, textvariable=self.released, values=["未观察", "是", "否"], state="readonly", width=10).pack(side="left")
        self.notes = tk.StringVar()
        ttk.Entry(record, textvariable=self.notes).pack(fill="x", pady=4)
        self.save_button = ttk.Button(record, text="保存这次观察", command=self.save, state="disabled")
        self.save_button.pack(anchor="w")
        ttk.Label(outer, text="结果自动保存为 observations.jsonl 和 keymap.txt；可重复测试同一键。", wraplength=820).pack(anchor="w", pady=(8, 0))
        ttk.Button(outer, text="打开结果文件夹", command=self.open_results).pack(anchor="w", pady=4)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        root.after(50, self.poll)

    def refresh(self):
        try:
            self.targets = self.backend.windows()
            self.window_choice["values"] = [f"{item.title}  (PID {item.pid})" for item in self.targets]
            if self.targets:
                self.window_choice.current(0)
                self.status.set("找到模拟器。先核对控制器模式，再点击测试。")
            else:
                self.window_choice.set("")
                self.status.set("未找到运行中的 Virtual Flight。请先打开模拟器，再点刷新窗口。")
        except Exception as exc:
            self.status.set(str(exc))

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            index = self.window_choice.current()
            if index < 0 or index >= len(self.targets):
                raise ValueError("请先打开 Virtual Flight 并刷新窗口列表。")
            duration = float(self.duration.get())
            if not math.isfinite(duration) or not 0.1 <= duration <= 1.5:
                raise ValueError("按住时间必须在 0.1–1.5 秒之间。")
            key = KEYS[self.key.get()]
            target = self.targets[index]
        except (ValueError, KeyError) as exc:
            messagebox.showerror("无法开始", str(exc), parent=self.root)
            return
        self.last_trial = None
        self.save_button["state"] = "disabled"
        self.test_button["state"] = "disabled"
        self.observed.set("未确认")
        self.released.set("未观察")
        self.notes.set("")
        self.trial_label.set(f"正在测试：{key.name}")
        self.cancel.clear()
        mode = "scan" if self.mode.get().startswith("扫描") else "vk"
        context = {"started_utc": utc_now(), "controller_mode": self.controller_mode.get(),
                   "physical_controller": self.physical.get(), "simulator_version": "1.4.0",
                   "target_exe": target.exe, "target_pid": target.pid}
        def run():
            result = pulse(self.backend, target, key, mode, duration, self.cancel,
                           lambda text: self.events.put(("status", text)))
            self.events.put(("done", {**context, **result, "finished_utc": utc_now()}))
        self.worker = threading.Thread(target=run, daemon=False)
        self.worker.start()

    def poll(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                self.status.set(value)
            else:
                self.last_trial = value
                try:
                    self.recorder.append("trials.jsonl", value)
                except OSError as exc:
                    self.status.set(f"测试结束，但日志写入失败：{exc}")
                else:
                    if value["status"] == "completed":
                        self.status.set(f"{value['key']} 已发送并释放。请根据画面选择结果；系统接受按键不代表游戏已响应。")
                    else:
                        self.status.set(value.get("message", "测试取消"))
                self.trial_label.set(f"本次：{value['key']} / {value['input_mode']} / {value['status']}")
                self.test_button["state"] = "normal"
                if value["status"] == "completed" and value["key_up_accepted"]:
                    self.save_button["state"] = "normal"
        self.root.after(50, self.poll)

    def save(self):
        try:
            self.recorder.save(self.last_trial, self.observed.get(), self.released.get(), self.notes.get())
        except (ValueError, OSError) as exc:
            messagebox.showerror("未保存", str(exc), parent=self.root)
            return
        self.save_button["state"] = "disabled"
        self.status.set(f"已保存 {self.last_trial['key']} → {self.observed.get()}。可以选择下一个键。")

    def open_results(self):
        self.recorder.folder.mkdir(parents=True, exist_ok=True)
        os.startfile(self.recorder.folder)

    def close(self):
        self.cancel.set()
        if self.worker and self.worker.is_alive():
            self.status.set("正在释放按键后退出…")
            self.root.after(30, self.close)
        else:
            self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-exe", type=Path, default=SIM_EXE)
    parser.add_argument("--output-dir", type=Path, default=LOG_DIR)
    parser.add_argument("--self-check", action="store_true", help="build/check UI without sending input")
    args = parser.parse_args()
    backend = WindowsInput(args.sim_exe)
    recorder = Recorder(args.output_dir)
    root = tk.Tk()
    app = ProbeApp(root, backend, recorder)
    if args.self_check:
        root.update_idletasks()
        print(json.dumps({"input_struct_bytes": ct.sizeof(INPUT), "key_count": len(KEYS),
                          "simulator_windows": len(app.targets), "requested_size": [root.winfo_reqwidth(), root.winfo_reqheight()],
                          "keyboard_events_sent": False}))
        root.destroy()
    else:
        root.mainloop()


if __name__ == "__main__":
    main()
