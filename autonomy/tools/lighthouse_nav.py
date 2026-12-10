"""Experimental DFSM visual homing to the red-white tower, with Method C risk logging.

Uses only the simulator's Home/Delete/PageDown motion keys. The tower's red
stripes provide an image bearing and rough apparent size; these are not real
vehicle telemetry. When Method C marks every action high risk, visual homing
chooses the action because its threshold is outside this simulator's domain.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import time
from pathlib import Path

import mss
import numpy as np
from PIL import Image

from autonomy_bridge import to_model_rgb
from dfsm_keyboard import DFSMKeyboardSender, dfsm_is_foreground
from method_c_interface import MethodCInterface


GAME_BOX = {"left": 960, "top": 40, "width": 960, "height": 980}
MODEL_BOX = (40, 120, 880, 592)  # simulator scene, without most HUD elements
CENTER_X = GAME_BOX["width"] / 2


def find_tower(frame: np.ndarray, previous_x: int | None = None):
    """Return (screen x, red vertical span, strength), or None if not found."""
    # The tower stripes are above the skyline. Restricting the search here
    # excludes red-brown buildings and ground clutter that fooled the first run.
    rgb = frame[130:420, 35:880, :3]
    red = (rgb[:, :, 0] > 95) & (rgb[:, :, 0] > rgb[:, :, 1] * 1.22) & (
        rgb[:, :, 0] > rgb[:, :, 2] * 1.18
    )
    column_counts = red.sum(axis=0)
    scores = np.convolve(column_counts, np.ones(5), mode="same")
    if previous_x is not None:
        left = max(0, previous_x - 35 - 70)
        right = min(len(scores), previous_x - 35 + 71)
        local = scores[left:right]
        if not local.size or local.max() < 30:
            return None
        peak = int(np.argmax(local)) + left
    else:
        peak = int(np.argmax(scores))
    if scores[peak] < 30:
        return None
    lo, hi = max(0, peak - 12), min(red.shape[1], peak + 13)
    ys, xs = np.nonzero(red[:, lo:hi])
    if len(ys) < 20:
        return None
    x = int(np.median(xs + lo)) + 35
    y_span = int(np.percentile(ys, 98) - np.percentile(ys, 2))
    if y_span < 45:
        return None
    return x, y_span, int(scores[peak])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-seconds", type=float, default=180)
    ap.add_argument("--arrival-span", type=int, default=200)
    ap.add_argument("--log-dir", type=Path, default=Path("autonomy/logs/lighthouse_nav"))
    args = ap.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)

    policy = MethodCInterface()
    policy.warmup()
    policy.reset()
    # Model warmup can take long enough for the IDE to regain focus.
    user32 = ctypes.windll.user32
    game = user32.FindWindowW(None, "DFSM")
    if game:
        user32.SetForegroundWindow(game)
        time.sleep(0.3)
    if not dfsm_is_foreground():
        ap.error("DFSM must be foreground after model warmup")

    sender = DFSMKeyboardSender()
    stop = {"requested": False}
    import keyboard

    keyboard.add_hotkey("f10", lambda: stop.__setitem__("requested", True))
    keyboard.add_hotkey("esc", lambda: stop.__setitem__("requested", True))
    print("Lighthouse navigation engaged. F10/Esc stops.", flush=True)

    started = time.monotonic()
    next_snapshot = 0.0
    previous_x = None
    previous_span = None
    lost = 0
    status = "running"
    with mss.MSS() as screen, (args.log_dir / "decisions.csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(("elapsed_s", "tower_x", "tower_red_span", "image_bearing_rad",
                      "estimated_goal_distance_m", "model_action", "risk_left",
                      "risk_straight", "risk_right", "all_high", "sent_action"))
        try:
            while time.monotonic() - started < args.max_seconds:
                if stop["requested"]:
                    status = "stopped_by_user"
                    break
                if not dfsm_is_foreground():
                    status = "focus_lost"
                    break
                frame = np.asarray(screen.grab(GAME_BOX))[:, :, 2::-1].copy()
                found = find_tower(frame, previous_x)
                if found is not None and previous_span is not None:
                    if found[1] < previous_span * 0.6:
                        found = None
                if found is None:
                    lost += 1
                    sender.center()
                    if lost == 1:
                        Image.fromarray(frame).save(args.log_dir / "tower_lost_frame.png")
                    if lost >= 3:
                        status = "tower_lost"
                        break
                    time.sleep(0.1)
                    continue
                lost = 0
                x, span, strength = found
                previous_x = x
                previous_span = span
                offset = x - CENTER_X
                bearing = math.atan(offset / CENTER_X)
                # Approximate distance from apparent height of a ~40 m tower.
                distance = float(np.clip(19200 / max(span, 1), 5, 300))
                if span >= args.arrival_span and abs(offset) <= 70:
                    status = "tower_visually_near"
                    sender.center()
                    Image.fromarray(frame).save(args.log_dir / "arrival.png")
                    break

                model_rgb = to_model_rgb(frame[MODEL_BOX[1]:MODEL_BOX[3],
                                               MODEL_BOX[0]:MODEL_BOX[2]])
                output = policy.step_rgb(
                    model_rgb, goal_distance_m=distance, goal_bearing_rad=bearing,
                    body_velocity_mps=(0.0, 0.0, 0.0), heading_rad=0.0,
                    altitude_agl_m=23.7,
                )
                if offset > 45:
                    goal_action = "RIGHT"
                elif offset < -45:
                    goal_action = "LEFT"
                else:
                    goal_action = "STRAIGHT"
                # Simulator risks are outside the checkpoint's calibrated
                # threshold; use image homing for control and log model advice.
                action = goal_action
                sender.set(action, 0.4)

                elapsed = time.monotonic() - started
                log.writerow((f"{elapsed:.2f}", x, span, f"{bearing:.4f}",
                              f"{distance:.1f}", output.action,
                              *(f"{r:.4f}" for r in output.risks),
                              int(output.all_high), action))
                if elapsed >= next_snapshot:
                    Image.fromarray(frame).save(args.log_dir / f"frame_{int(elapsed):03d}.png")
                    print(f"{elapsed:5.1f}s tower x={x} span={span} score={strength} "
                          f"goal={goal_action} model={output.action} "
                          f"all_high={output.all_high} sent={action}", flush=True)
                    next_snapshot = elapsed + 2
                time.sleep(0.08)
            else:
                status = "time_limit"
        finally:
            sender.close()
            keyboard.unhook_all_hotkeys()
            file.flush()
            print(f"Navigation ended: {status}. Motion keys released.", flush=True)
    if status != "tower_visually_near":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
