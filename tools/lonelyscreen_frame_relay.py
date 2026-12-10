"""Capture LonelyScreen from the interactive Windows desktop for Method C.

Run this from the user's VS Code terminal. F9 allows model output, F10/Esc
pauses it, and F12 stops the relay. Frames and control state are shared through
the workspace; this process never opens COM3 or sends flight commands.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import keyboard
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "autonomy" / "tools"))
from method_c_controller import WindowFrameSource, enable_dpi_awareness  # noqa: E402


def atomic_text(path: Path, value: str) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(value, encoding="ascii")
    os.replace(temp, path)


def publish_frame(temp: Path, target: Path) -> None:
    """Windows may briefly lock the current JPEG while the model reads it."""
    for _ in range(20):
        try:
            os.replace(temp, target)
            return
        except PermissionError:
            time.sleep(0.01)
    temp.unlink(missing_ok=True)  # drop this frame; keep the relay alive


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame-file", type=Path,
                    default=ROOT / ".runtime" / "lonelyscreen.jpg")
    ap.add_argument("--window-title", default="LonelyScreen AirPlay Receiver")
    ap.add_argument("--fps", type=float, default=8.0)
    args = ap.parse_args()
    if not 1 <= args.fps <= 15:
        ap.error("--fps must be 1..15")
    frame_file = args.frame_file.resolve()
    frame_file.parent.mkdir(parents=True, exist_ok=True)
    control_file = frame_file.with_suffix(".control")
    atomic_text(control_file, "pause")
    enable_dpi_awareness()
    source = WindowFrameSource(args.window_title)
    source.window()  # fail clearly if the receiver is not open
    try:
        source.maximize()
    except RuntimeError as exc:
        print(f"{exc}. Click or Alt+Tab to LonelyScreen to start capture.", flush=True)
    state = {"running": True, "permission": "pause"}

    def set_permission(value: str) -> None:
        state["permission"] = value
        atomic_text(control_file, value)
        print(f"Controller {value}", flush=True)

    keyboard.add_hotkey("f9", lambda: set_permission("run"))
    keyboard.add_hotkey("f10", lambda: set_permission("pause"))
    keyboard.add_hotkey("esc", lambda: set_permission("pause"))
    keyboard.add_hotkey("f12", lambda: state.update(running=False))
    print(f"Capturing {args.window_title} to {frame_file}", flush=True)
    print("F9 run, F10/Esc pause, F12 stop. Starts paused.", flush=True)
    period = 1.0 / args.fps
    try:
        while state["running"]:
            started = time.monotonic()
            if source.foreground():
                rgb = source.read()
                temp = frame_file.with_suffix(".tmp.jpg")
                Image.fromarray(rgb).save(temp, quality=85)
                publish_frame(temp, frame_file)
            time.sleep(max(0, period - (time.monotonic() - started)))
    finally:
        atomic_text(control_file, "stop")
        source.close()
        keyboard.unhook_all_hotkeys()
        print("Capture stopped; controller output disabled.", flush=True)


if __name__ == "__main__":
    main()
