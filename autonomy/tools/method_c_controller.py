"""Method C -> Arduino test firmware -> DJI controller in Virtual Flight.

The model never sends Windows motion keys. F9 resumes output, F10/Esc pauses,
and F12/Ctrl+C exits. The currently flashed incremental firmware is centered
after every bounded pulse; this adapter is for the simulator only.
"""
from __future__ import annotations

import argparse
import ctypes as ct
from ctypes import wintypes as wt
import csv
import math
from pathlib import Path
import threading
import time

import numpy as np

from autonomy_bridge import to_model_rgb, MethodCInterface, MethodCSelector, ACTION_NAMES

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {"LEFT": b"j", "STRAIGHT": b"i", "RIGHT": b"l"}
CHANNEL_NUDGES = ((b"w", b"s"), (b"d", b"a"), (b"i", b"k"), (b"l", b"j"))
PULSE_UNIT_US = 50  # --steps counts 50 us units, the firmware's step after reset
# The calibration halves the firmware step down to 1 us. Doubling can never
# return to 50 us (1, 2, 4, ... 32, 64), so it restores 32 us and the sender
# scales the number of nudges to keep each pulse close to the requested size.
CALIBRATED_STEP_US = 32


def center_offset_commands(offsets):
    """Build v4 firmware commands to set and save four exact center offsets."""
    if len(offsets) != 4 or any(not isinstance(x, int) or abs(x) > 100 for x in offsets):
        raise ValueError("center offsets must be four integers from -100 to 100 us")
    if not any(offsets):
        return b""
    remaining = [abs(x) for x in offsets]
    commands = bytearray()
    step = 50
    while True:
        for channel, offset in enumerate(offsets):
            count, remaining[channel] = divmod(remaining[channel], step)
            commands.extend(CHANNEL_NUDGES[channel][0 if offset > 0 else 1] * count)
        if step == 1:
            break
        commands.extend(b"-")
        step //= 2
    commands.extend(b"+" * 5)  # 1 us -> 32 us; otherwise every pulse is 1 us per nudge
    commands.extend(b"xc")
    return bytes(commands)


def crop_letterbox(rgb: np.ndarray) -> np.ndarray:
    """Remove LonelyScreen's large black bars before the model's 16:9 crop."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB window frame")
    visible = (rgb.max(axis=2) > 12).mean(axis=1) > 0.20
    edges = np.diff(np.pad(visible.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if not len(starts):
        raise RuntimeError("LonelyScreen has no visible video frame")
    index = int(np.argmax(ends - starts))
    top, bottom = int(starts[index]), int(ends[index])
    if bottom - top < 126:
        raise RuntimeError("LonelyScreen video region is too small")
    return rgb[top:bottom]


def enable_dpi_awareness():
    user = ct.windll.user32
    try:
        user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
    except (AttributeError, OSError):
        user.SetProcessDPIAware()


class WindowFrameSource:
    """Capture visible pixels from the named window (GPU PrintWindow is black)."""

    def __init__(self, title: str):
        import mss
        self.title = title
        self.user = ct.windll.user32
        self.user.GetForegroundWindow.restype = wt.HWND
        self.user.GetClientRect.argtypes = [wt.HWND, ct.POINTER(wt.RECT)]
        self.user.ClientToScreen.argtypes = [wt.HWND, ct.POINTER(wt.POINT)]
        self.screen = mss.MSS()

    def window(self):
        callback_type = ct.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        matches = []

        @callback_type
        def check(hwnd, _):
            if not self.user.IsWindowVisible(hwnd):
                return True
            name = ct.create_unicode_buffer(512)
            self.user.GetWindowTextW(hwnd, name, len(name))
            if name.value == self.title:
                rect = wt.RECT()
                if self.user.GetWindowRect(hwnd, ct.byref(rect)):
                    area = max(0, rect.right - rect.left) * max(0, rect.bottom - rect.top)
                    matches.append((area, hwnd))
            return True

        self.user.EnumWindows(check, 0)
        if not matches:
            raise RuntimeError(f"Window not found: {self.title}")
        return max(matches)[1]

    def foreground(self):
        try:
            hwnd = self.window()
        except RuntimeError:
            return False
        return bool(self.user.GetForegroundWindow() == hwnd and not self.user.IsIconic(hwnd))

    def maximize(self):
        hwnd = self.window()
        self.user.ShowWindow(hwnd, 3)
        self.user.SetForegroundWindow(hwnd)
        if not self.foreground():
            raise RuntimeError(f"Could not focus {self.title}")

    def read(self):
        hwnd = self.window()
        rect, origin = wt.RECT(), wt.POINT(0, 0)
        if not self.user.GetClientRect(hwnd, ct.byref(rect)) or not self.user.ClientToScreen(hwnd, ct.byref(origin)):
            raise RuntimeError("Cannot locate LonelyScreen client area")
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if width < 224 or height < 126:
            raise RuntimeError("LonelyScreen window is too small")
        shot = np.asarray(self.screen.grab(dict(left=origin.x, top=origin.y,
                                                width=width, height=height)))
        return crop_letterbox(shot[:, :, 2::-1])

    def close(self):
        self.screen.close()


class FrameFileSource:
    """Read atomic frames written by the interactive desktop relay."""

    def __init__(self, path: Path, max_age_s: float = 1.5):
        self.path = path.resolve()
        self.control = self.path.with_suffix(".control")
        self.max_age_s = max_age_s

    def _control_state(self):
        try:
            return self.control.read_text(encoding="ascii").strip()
        except OSError:
            return "pause"

    def foreground(self):
        try:
            return (self._control_state() == "run"
                    and time.time() - self.path.stat().st_mtime <= self.max_age_s)
        except OSError:
            return False

    def stop_requested(self):
        return self._control_state() == "stop"

    def maximize(self):
        pass  # the interactive relay owns the LonelyScreen window

    def read(self):
        from PIL import Image
        with Image.open(self.path) as frame:
            return np.asarray(frame.convert("RGB"))

    def close(self):
        pass


class ControllerSender:
    """One short stick deflection per selected action, then a centered gap."""

    def __init__(self, port: str, *, steps=3, on_s=0.10, off_s=0.30,
                 center_offsets=(0, 0, 0, 0),
                 serial_factory=None, clock=time.monotonic, reset_s=2.2):
        if not 1 <= steps <= 6 or not 0.02 <= on_s <= 0.25 or not 0.10 <= off_s <= 2:
            raise ValueError("Invalid pulse size or timing")
        calibration = center_offset_commands(center_offsets)
        if serial_factory is None:
            import serial
            serial_factory = serial.Serial
        self.serial = serial_factory(port, 115200, timeout=0)
        self.clock, self.steps, self.on_s, self.off_s = clock, steps, on_s, off_s
        self.step_us = CALIBRATED_STEP_US if calibration else PULSE_UNIT_US
        self.nudges = max(1, round(steps * PULSE_UNIT_US / self.step_us))
        self.lock = threading.RLock()
        self.wake = threading.Event()
        self.running = True
        self.engaged = False
        self.pending = None
        self.active = False
        self.release_at = 0.0
        self.next_at = 0.0
        self.pulses = 0
        self.error = None
        try:
            time.sleep(reset_s)  # opening a Uno serial port resets the sketch
            banner = self.serial.read(4096).decode(errors="replace")
            if "Ready v4." not in banner:
                raise RuntimeError(f"COM port is not running stick_pwm_test v4: {banner!r}")
            if calibration:
                calibration_reply = ""
                for command in calibration:
                    self.serial.write(bytes((command,)))
                    self.serial.flush()
                    time.sleep(0.02)
                    calibration_reply = self.serial.read(4096).decode(errors="replace")
                print(f"Saved center offsets (A,B,C,D): {tuple(center_offsets)} us; "
                      f"Arduino: {calibration_reply.strip()}", flush=True)
            self._center()
            print(banner.strip(), flush=True)
            print(f"Pulse: {self.nudges} x {self.step_us} us = {self.nudges * self.step_us} us "
                  f"for {on_s:.2f} s, then centered for {off_s:.2f} s", flush=True)
            self.thread = threading.Thread(target=self._run, name="arduino-pulse", daemon=False)
            self.thread.start()
        except BaseException:
            self.serial.close()
            raise

    def _center(self):
        self.serial.write(b"c")
        self.serial.flush()

    def submit(self, action: str):
        if action not in COMMANDS:
            raise ValueError(f"Unknown Method C action: {action}")
        with self.lock:
            if self.engaged:
                self.pending = action
                self.wake.set()

    def resume(self):
        with self.lock:
            self.engaged = True
            self.next_at = self.clock()
            self.wake.set()

    def pause(self):
        with self.lock:
            self.engaged = False
            self.pending = None
            self.active = False
            self._center()
            self.wake.set()

    def _tick(self):
        with self.lock:
            now = self.clock()
            if self.active and (not self.engaged or now >= self.release_at):
                self._center()
                self.active = False
                self.next_at = now + self.off_s
            if self.engaged and not self.active and self.pending and now >= self.next_at:
                action = self.pending
                self.pending = None
                self._center()
                self.serial.write(COMMANDS[action] * self.nudges)
                self.serial.flush()
                self.active = True
                self.release_at = now + self.on_s
                self.pulses += 1

    def _run(self):
        try:
            while self.running:
                self._tick()
                self.wake.wait(0.01)
                self.wake.clear()
        except Exception as exc:
            self.error = exc
            self.running = False
        finally:
            try:
                with self.lock:
                    self._center()
                    self.active = False
            except Exception as exc:
                self.error = self.error or exc

    def close(self):
        self.pause()
        self.running = False
        self.wake.set()
        self.thread.join(timeout=2)
        try:
            self._center()
        finally:
            self.serial.close()
        if self.thread.is_alive():
            raise RuntimeError("Arduino pulse worker did not stop")
        if self.error:
            raise RuntimeError("Arduino pulse worker failed") from self.error


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--window-title", default="LonelyScreen AirPlay Receiver")
    ap.add_argument("--frame-file", type=Path,
                    help="fresh frame from the interactive LonelyScreen relay")
    ap.add_argument("--steps", type=int, default=3, help="50 us increments per pulse (1..6)")
    ap.add_argument("--pulse-on", type=float, default=0.10)
    ap.add_argument("--pulse-off", type=float, default=0.30)
    ap.add_argument("--center-offsets", default="0,90,50,0",
                    help="four signed microsecond offsets for A,B,C,D centers (local hover calibration)")
    ap.add_argument("--rate-hz", type=float, default=10.0)
    ap.add_argument("--goal-distance-m", type=float, default=20.0)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = continue until F12/Ctrl+C")
    ap.add_argument("--log", type=Path, default=ROOT / "logs" / time.strftime("controller_%Y%m%d_%H%M%S.csv"))
    args = ap.parse_args()
    try:
        center_offsets = tuple(int(x.strip()) for x in args.center_offsets.split(","))
        center_offset_commands(center_offsets)
    except ValueError as exc:
        ap.error(str(exc))
    if not 1 <= args.steps <= 6 or not 0.02 <= args.pulse_on <= 0.25 or not 0.10 <= args.pulse_off <= 2:
        ap.error("invalid pulse size or timing")
    if not 1 <= args.rate_hz <= 20 or not math.isfinite(args.goal_distance_m) or args.goal_distance_m <= 0:
        ap.error("invalid rate or goal distance")
    if args.max_steps < 0:
        ap.error("--max-steps must be nonnegative")
    import keyboard  # hotkeys only; motion goes exclusively to Arduino serial

    print("Loading Method C and depth model; controller stays centered.", flush=True)
    enable_dpi_awareness()
    policy = MethodCInterface()
    policy.warmup()
    policy.reset()
    selector = MethodCSelector(policy.progress_scores, 0.10, 0.10, 0.05)
    source = FrameFileSource(args.frame_file) if args.frame_file else WindowFrameSource(args.window_title)
    source.maximize()
    sender = ControllerSender(args.port, steps=args.steps, on_s=args.pulse_on,
                              off_s=args.pulse_off, center_offsets=center_offsets)
    lock = threading.RLock()
    state = {"manual_pause": False, "quit": False, "active": False}

    def pause():
        with lock:
            state["manual_pause"] = True
            state["active"] = False
            sender.pause()
            print(">>> PAUSED: Arduino centered; F9 resumes", flush=True)

    def resume():
        with lock:
            state["manual_pause"] = False
            print(">>> RESUME requested", flush=True)

    def quit_():
        with lock:
            state["quit"] = True
            state["manual_pause"] = True
            sender.pause()

    hotkeys = []
    try:
        if not args.frame_file:
            hotkeys = [keyboard.add_hotkey("f9", resume), keyboard.add_hotkey("f10", pause),
                       keyboard.add_hotkey("esc", pause), keyboard.add_hotkey("f12", quit_)]
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("w", newline="", encoding="utf-8") as file:
            log = csv.writer(file)
            log.writerow(["time", "action", "selected", "all_high", "risk_left",
                          "risk_straight", "risk_right", "latency_ms", "pulses", "engaged"])
            print(f"Method C -> {args.port} -> controller. F10/Esc pause, F9 resume, F12 stop. No simulator motion keys.", flush=True)
            period = 1 / args.rate_hz
            n = 0
            while True:
                started = time.perf_counter()
                with lock:
                    if state["quit"] or (args.frame_file and source.stop_requested()):
                        break
                    active = not state["manual_pause"] and source.foreground()
                    if active != state["active"]:
                        sender.pause()
                        policy.reset()
                        selector.reset()
                        if active:
                            sender.resume()
                            print(f">>> {args.window_title} foreground: controller engaged", flush=True)
                        else:
                            print(">>> Video window not foreground or manually paused: controller centered", flush=True)
                        state["active"] = active
                if not active:
                    time.sleep(0.1)
                    continue
                rgb = to_model_rgb(source.read())
                out = policy.step_rgb(rgb, goal_distance_m=args.goal_distance_m,
                                      goal_bearing_rad=0.0, body_velocity_mps=(0.0, 0.0, 0.0),
                                      heading_rad=0.0, altitude_agl_m=1.5)
                selected, all_high = selector.choose(out.risks)
                action = ACTION_NAMES[selected]
                latency_ms = (time.perf_counter() - started) * 1000
                with lock:
                    if not state["quit"] and not state["manual_pause"] and source.foreground():
                        sender.submit(action)
                log.writerow([time.time(), out.action, action, int(all_high), *out.risks,
                              round(latency_ms, 1), sender.pulses, int(state["active"])])
                file.flush()
                n += 1
                if n % 10 == 0:
                    print(f"{n} {action} risk={tuple(round(r, 3) for r in out.risks)} pulses={sender.pulses}", flush=True)
                if args.max_steps and n >= args.max_steps:
                    break
                time.sleep(max(0, period - (time.perf_counter() - started)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            for handle in hotkeys:
                try:
                    keyboard.remove_hotkey(handle)
                except KeyError:
                    pass  # keyboard 0.13.5 indexes duplicate pause callbacks once
        finally:
            try:
                sender.close()
            finally:
                source.close()
        print(f"Controller centered; COM port closed. Pulses: {sender.pulses}. Log: {args.log}", flush=True)


if __name__ == "__main__":
    main()
