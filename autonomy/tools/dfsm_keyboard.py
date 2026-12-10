"""Keyboard output for the DFSM simulator's right-stick motion controls.

The model's three actions become forward, left, and right translations.
Releasing every key leaves the simulator hovering in place.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import threading
import time


ACTION_KEYS = {"LEFT": "delete", "STRAIGHT": "home", "RIGHT": "page down"}


def dfsm_is_foreground() -> bool:
    """Avoid sending motion keys to another application after focus changes."""
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    window = user32.GetForegroundWindow()
    title = ctypes.create_unicode_buffer(256)
    user32.GetWindowTextW(window, title, len(title))
    return title.value.strip().upper() == "DFSM"


class DFSMKeyboardSender:
    """Hold at most one motion key; release on expiry, focus loss, or close."""

    def __init__(self, keyboard_api=None, foreground=dfsm_is_foreground):
        if keyboard_api is None:
            import keyboard as keyboard_api

        self.keyboard = keyboard_api
        self.foreground = foreground
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.action: str | None = None
        self.expires = 0.0
        self.pressed: str | None = None
        self.press_count = 0
        self.next_pulse_at = 0.0
        self.running = True
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set(self, action: str | None, ttl: float) -> None:
        if action is not None and action not in ACTION_KEYS:
            raise ValueError(f"unknown DFSM action: {action}")
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        if self.error is not None:
            raise RuntimeError("DFSM keyboard sender failed") from self.error
        with self.lock:
            self.action = action
            self.expires = time.monotonic() + ttl
        self.wake.set()

    def center(self) -> None:
        """Release all motion keys so DFSM hovers in place."""
        with self.lock:
            self.action = None
            self.expires = 0.0
            self.next_pulse_at = 0.0
        self.wake.set()

    def pulse(self, action: str | None, on_s: float, off_s: float) -> None:
        """Send one decision as a short press followed by a centered gap."""
        if on_s <= 0 or off_s <= 0:
            raise ValueError("pulse on/off durations must be positive")
        self.set(action, on_s)
        try:
            time.sleep(on_s)
        finally:
            self.center()
        time.sleep(off_s)

    def try_pulse(self, action: str | None, on_s: float, off_s: float) -> bool:
        """Schedule a short press without blocking image inference.

        Decisions may arrive faster than the key can be pulsed. In that case
        the newest decision is used at the next eligible pulse, while every
        repeated key press still has a centered gap.
        """
        if on_s <= 0 or off_s <= 0:
            raise ValueError("pulse on/off durations must be positive")
        if action is None:
            self.center()
            return False
        now = time.monotonic()
        if now < self.next_pulse_at:
            return False
        self.set(action, on_s)
        self.next_pulse_at = now + on_s + off_s + 0.02  # allow worker to release
        return True

    def _run(self) -> None:
        try:
            while self.running:
                with self.lock:
                    action = self.action if time.monotonic() < self.expires else None
                if not self.foreground():
                    with self.lock:
                        self.action = None
                        self.expires = 0.0
                    action = None
                desired = ACTION_KEYS[action] if action is not None else None
                if desired != self.pressed:
                    if self.pressed is not None:
                        self.keyboard.release(self.pressed)
                        self.pressed = None
                    if desired is not None:
                        self.keyboard.press(desired)
                        self.pressed = desired
                        self.press_count += 1
                self.wake.wait(0.02)
                self.wake.clear()
        except Exception as exc:
            self.error = exc
        finally:
            if self.pressed is not None:
                self.keyboard.release(self.pressed)
                self.pressed = None

    def close(self) -> None:
        self.center()
        self.running = False
        self.wake.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("DFSM keyboard sender did not stop")
        if self.error is not None:
            raise RuntimeError("DFSM keyboard sender failed") from self.error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-action", choices=("LEFT", "STRAIGHT", "RIGHT"), required=True)
    parser.add_argument("--duration", type=float, default=0.75)
    parser.add_argument("--wait-focus", type=float, default=10.0)
    parser.add_argument("--capture", type=Path, help="optional screenshot while the key is held")
    parser.add_argument("--capture-region", help="left,top,width,height for --capture")
    args = parser.parse_args()
    if not 0 < args.duration <= 2:
        parser.error("--duration must be in (0, 2] seconds")
    if args.capture and not args.capture_region:
        parser.error("--capture needs --capture-region")
    deadline = time.monotonic() + args.wait_focus
    print("Waiting for the DFSM window to be foreground; only motion keys are sent.", flush=True)
    while not dfsm_is_foreground():
        if time.monotonic() >= deadline:
            parser.error("DFSM was not foreground; no key was sent")
        time.sleep(0.05)
    sender = DFSMKeyboardSender()
    try:
        sender.set(args.test_action, args.duration)
        time.sleep(args.duration / 2)
        if args.capture:
            import mss
            from PIL import Image

            left, top, width, height = (int(v) for v in args.capture_region.split(","))
            with mss.MSS() as screen:
                shot = screen.grab({"left": left, "top": top,
                                    "width": width, "height": height})
            args.capture.parent.mkdir(parents=True, exist_ok=True)
            Image.frombytes("RGB", shot.size, shot.rgb).save(args.capture)
            print(f"Captured key indicator at {args.capture}")
        time.sleep(args.duration / 2 + 0.15)
    finally:
        sender.close()
    if sender.press_count == 0:
        parser.error("focus was lost before a motion key could be sent")
    print(f"Tested {args.test_action}; all motion keys released.")


if __name__ == "__main__":
    main()
