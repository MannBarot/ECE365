"""Method C screen/model bridge for Arduino or the DFSM simulator (Windows).

Captures frames (screen region, capture card/webcam, or a still image), runs the
Method C model. The serial output uses absolute stick offsets for
firmware/stick_pwm_autonomy. Optional DFSM output sends Home/Delete/PageDown
for forward/left/right movement. Nothing is sent until ENGAGE.

    python tools\\autonomy_bridge.py --dry-run --source screen --fake-telemetry
    python tools\\autonomy_bridge.py --port COM3 --source screen --fake-telemetry
    python tools\\autonomy_bridge.py --output dfsm-keyboard --source screen \\
        --region 700,145,1080,608 --fake-telemetry --max-steps 100

Keys (global, work while the sim window has focus):
    F9     toggle ENGAGE (enable model output)
    F10    STOP: disengage and release output (also Esc)
    F12    quit (release output first)

Safety layers:
  * Disengaged/expired -> centered sticks for serial, released motion keys for
    DFSM. Every DFSM decision is a short press followed by a centered gap.
    all_high also hovers unless --allow-all-high is used with DFSM.
  * Serial output sends centered heartbeats; its firmware centers all sticks if
    no heartbeat arrives for 300 ms, clamps offsets, and locks throttle/yaw.

DFSM output uses the simulator's right-stick motion-controller keys: Home is
forward, Delete is left translation, and PageDown is right translation. Releasing
the keys makes the simulator hover. This script never presses start, takeoff,
altitude, or pause keys.

Telemetry: DJI Virtual Flight exposes none, and this script has no GPS/IMU feed
yet. --fake-telemetry feeds fixed values (goal straight ahead, 20 m, zero
velocity). That is outside the model's validated inputs: OK for simulator and
inference-only tests, NOT for real flight.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from method_c_interface import ACTION_NAMES, MethodCInterface  # noqa: E402
from method_c_selector import MethodCSelector  # noqa: E402
from dfsm_keyboard import ACTION_KEYS, DFSMKeyboardSender, dfsm_is_foreground

IMAGE_HW = (126, 224)
# Channel order matches the firmware: A throttle, B yaw, C pitch, D roll (Mode 2).
CH_PITCH, CH_ROLL = 2, 3


# ---------------------------------------------------------------- frame sources
class ScreenSource:
    """Grabs a screen region, e.g. the DJI Virtual Flight or goggles-mirror window."""

    def __init__(self, region: str | None, monitor: int):
        import mss
        self.sct = mss.mss()
        self.follow_dfsm = region == "dfsm-window"
        if self.follow_dfsm:
            self.box = None
        elif region:
            left, top, width, height = (int(v) for v in region.split(","))
            self.box = {"left": left, "top": top, "width": width, "height": height}
        else:
            self.box = self.sct.monitors[monitor]

    @staticmethod
    def dfsm_box() -> dict[str, int]:
        """Follow the DFSM client area and crop its center to the model's 16:9 view."""
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        window = user32.FindWindowW(None, "DFSM  ")
        if not window:
            raise RuntimeError("DFSM window not found")
        client = wintypes.RECT()
        origin = wintypes.POINT()
        if not user32.GetClientRect(window, ctypes.byref(client)):
            raise RuntimeError("Could not read DFSM client area")
        if not user32.ClientToScreen(window, ctypes.byref(origin)):
            raise RuntimeError("Could not locate DFSM client area")
        width, height = client.right, client.bottom
        if width <= 0 or height <= 0:
            raise RuntimeError("DFSM client area has zero size")
        crop_w = min(width, int(height * 16 / 9))
        crop_h = min(height, int(crop_w * 9 / 16))
        return {"left": origin.x + (width - crop_w) // 2,
                "top": origin.y + (height - crop_h) // 2,
                "width": crop_w, "height": crop_h}

    def read(self) -> np.ndarray:
        box = self.dfsm_box() if self.follow_dfsm else self.box
        shot = np.asarray(self.sct.grab(box))  # BGRA
        return shot[:, :, 2::-1]  # -> RGB


class CameraSource:
    """A capture card or webcam via OpenCV (pip install opencv-python)."""

    def __init__(self, index: int):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")

    def read(self) -> np.ndarray:
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera frame grab failed")
        return self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)


class ImageSource:
    """One still image, repeated. For bench tests."""

    def __init__(self, path: str):
        from PIL import Image
        self.frame = np.asarray(Image.open(path).convert("RGB"))

    def read(self) -> np.ndarray:
        return self.frame


def to_model_rgb(frame: np.ndarray) -> np.ndarray:
    """Center-crop to 16:9, then resize to 126x224 RGB uint8."""
    from PIL import Image
    h, w = frame.shape[:2]
    target = IMAGE_HW[1] / IMAGE_HW[0]
    if w / h > target:
        new_w = int(round(h * target))
        x0 = (w - new_w) // 2
        frame = frame[:, x0:x0 + new_w]
    else:
        new_h = int(round(w / target))
        y0 = (h - new_h) // 2
        frame = frame[y0:y0 + new_h]
    img = Image.fromarray(np.ascontiguousarray(frame)).resize(
        (IMAGE_HW[1], IMAGE_HW[0]), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------- stick output
class StickSender:
    """Sends 'S dA dB dC dD' at a fixed rate from a background thread.

    The main loop sets a target with an expiry time; once it expires, or while
    disengaged, the sender transmits zeros (centered sticks).
    """

    def __init__(self, port: str | None, rate_hz: float):
        self.serial = None
        if port:
            import serial
            self.serial = serial.Serial(port, 115200, timeout=0)
            time.sleep(2)  # Uno resets when the port opens
            print(self.serial.read(1000).decode(errors="replace"), end="")
        self.period = 1.0 / rate_hz
        self.lock = threading.Lock()
        self.offsets = (0, 0, 0, 0)
        self.expires = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def set(self, offsets, ttl: float):
        with self.lock:
            self.offsets = tuple(int(v) for v in offsets)
            self.expires = time.monotonic() + ttl

    def center(self):
        with self.lock:
            self.offsets = (0, 0, 0, 0)
            self.expires = 0.0

    def current(self):
        with self.lock:
            return self.offsets if time.monotonic() < self.expires else (0, 0, 0, 0)

    def _run(self):
        while self.running:
            out = self.current()
            if self.serial:
                self.serial.write(("S %d %d %d %d\n" % out).encode())
                data = self.serial.read(1000)
                if data:
                    print("[arduino]", data.decode(errors="replace").strip())
            time.sleep(self.period)

    def close(self):
        self.center()
        time.sleep(self.period * 2)
        self.running = False
        self.thread.join(timeout=1)
        if self.serial:
            self.serial.write(b"C\n")
            time.sleep(0.05)
            self.serial.close()


def action_to_offsets(output, deflect_us: int, pitch_sign: int, roll_sign: int):
    """LEFT/RIGHT = sideways (roll), STRAIGHT = forward (pitch). Never yaw or throttle."""
    offsets = [0, 0, 0, 0]
    if output.all_high:
        return offsets  # hover rather than take the least-bad risky move
    if output.action == "STRAIGHT":
        offsets[CH_PITCH] = pitch_sign * deflect_us
    elif output.action == "LEFT":
        offsets[CH_ROLL] = -roll_sign * deflect_us
    elif output.action == "RIGHT":
        offsets[CH_ROLL] = roll_sign * deflect_us
    return offsets


def select_dfsm_action(output, allow_all_high: bool,
                       forward_risk_margin: float = 0.0) -> str | None:
    """Prefer forward only when its model risk is close to the safest action."""
    if output.all_high and not allow_all_high:
        return None
    if (output.all_high and forward_risk_margin > 0
            and output.risks[1] <= min(output.risks) + forward_risk_margin):
        return "STRAIGHT"
    return output.action


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="Arduino COM port, e.g. COM3")
    ap.add_argument("--output", choices=("serial", "dfsm-keyboard"), default="serial",
                    help="serial Arduino output or DFSM simulator motion keys")
    ap.add_argument("--dry-run", action="store_true", help="no control output; print decisions only")
    ap.add_argument("--allow-all-high", action="store_true",
                    help="DFSM only: permit motion when all risks exceed the model threshold")
    ap.add_argument("--forward-risk-margin", type=float, default=0.05,
                    help="DFSM only: prefer forward if its risk is within this margin of the minimum (default: 0.05; 0 = model output)")
    ap.add_argument("--dfsm-selector", choices=("legacy", "val-thr010-fwd-hyst"),
                    default="legacy", help="DFSM selector: existing behavior or DCC validation-only threshold 0.10, forward bonus 0.10, hysteresis 0.05")
    ap.add_argument("--start-engaged", action="store_true",
                    help="DFSM only: engage immediately when its window is foreground")
    ap.add_argument("--source", choices=["screen", "camera", "image"], default="screen")
    ap.add_argument("--region", help="screen region left,top,width,height or dfsm-window (default: whole monitor)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--image", help="still image path for --source image")
    ap.add_argument("--fake-telemetry", action="store_true",
                    help="use fixed telemetry (sim/bench only); required until a real feed exists")
    ap.add_argument("--goal-distance-m", type=float, default=20.0,
                    help="fixed model input: planar goal distance in metres (default: 20)")
    ap.add_argument("--goal-bearing-deg", type=float, default=0.0,
                    help="fixed model input: goal bearing relative to heading in degrees (default: 0 = ahead)")
    ap.add_argument("--deflect-us", type=int, default=150,
                    help="stick offset per action in us (firmware clamps to 300)")
    ap.add_argument("--pitch-sign", type=int, choices=[1, -1], default=1,
                    help="-1 if positive offset on channel C pitches backward")
    ap.add_argument("--roll-sign", type=int, choices=[1, -1], default=1,
                    help="-1 if positive offset on channel D rolls left")
    ap.add_argument("--command-ttl", type=float, default=0.4,
                    help="seconds a decision is held before sticks re-center")
    ap.add_argument("--pulse-on", type=float, default=0.10,
                    help="DFSM only: seconds to press each model-selected motion key")
    ap.add_argument("--pulse-off", type=float, default=0.30,
                    help="DFSM only: centered seconds after each press, even if the next decision is identical")
    ap.add_argument("--rate-hz", type=float, default=10.0, help="target model rate")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N decisions (0 = run forever)")
    ap.add_argument("--log", default=str(ROOT / "logs" / time.strftime("run_%Y%m%d_%H%M%S.csv")))
    args = ap.parse_args()

    if not args.dry_run and args.output == "serial" and not args.port:
        ap.error("serial output needs --port COMx; otherwise use --dry-run")
    if args.output == "dfsm-keyboard":
        if args.port:
            ap.error("DFSM keyboard output cannot use --port")
        if not args.dry_run and args.source != "screen":
            ap.error("DFSM keyboard output requires --source screen")
        if args.command_ttl <= 0:
            ap.error("DFSM keyboard output requires a positive --command-ttl")
        if not 0 < args.pulse_on <= 0.25 or not 0.10 <= args.pulse_off <= 2.0:
            ap.error("DFSM pulse requires 0 < --pulse-on <= 0.25 and 0.10 <= --pulse-off <= 2")
    elif args.dfsm_selector != "legacy":
        ap.error("--dfsm-selector requires --output dfsm-keyboard")
    elif args.allow_all_high or args.start_engaged:
        ap.error("--allow-all-high and --start-engaged require --output dfsm-keyboard")
    if not args.fake_telemetry:
        ap.error("no real telemetry feed exists yet; pass --fake-telemetry for sim/bench tests")
    if not math.isfinite(args.forward_risk_margin) or not 0 <= args.forward_risk_margin <= 1:
        ap.error("--forward-risk-margin must be finite and between 0 and 1")
    if not math.isfinite(args.goal_distance_m) or args.goal_distance_m < 0:
        ap.error("--goal-distance-m must be finite and nonnegative")
    if not math.isfinite(args.goal_bearing_deg) or not -180 <= args.goal_bearing_deg <= 180:
        ap.error("--goal-bearing-deg must be finite and between -180 and 180")

    if args.source == "screen":
        source = ScreenSource(args.region, args.monitor)
    elif args.source == "camera":
        source = CameraSource(args.camera_index)
    else:
        if not args.image:
            ap.error("--source image needs --image PATH")
        source = ImageSource(args.image)

    print("Loading Method C + Depth Anything (first run downloads ~100 MB)...")
    policy = MethodCInterface()
    t0 = time.perf_counter()
    policy.warmup()
    print(f"Warmup done in {time.perf_counter() - t0:.1f}s on {policy.depth_device}.")
    policy.reset()
    val_selector = (MethodCSelector(policy.progress_scores, 0.10, 0.10, 0.05)
                    if args.dfsm_selector == "val-thr010-fwd-hyst" else None)

    if args.start_engaged and not dfsm_is_foreground():
        ap.error("--start-engaged requires the DFSM window to be foreground")

    if args.output == "dfsm-keyboard" and not args.dry_run:
        sender = DFSMKeyboardSender()
        print(f"DFSM: LEFT=Delete, STRAIGHT=Home, RIGHT=PageDown; "
              f"each press {args.pulse_on:.2f}s, centered gap {args.pulse_off:.2f}s.")
    else:
        sender = StickSender(None if args.dry_run else args.port, rate_hz=20.0)
    state = {"engaged": args.start_engaged, "quit": False}

    try:
        import keyboard

        def toggle():
            if not state["engaged"] and args.output == "dfsm-keyboard" and not dfsm_is_foreground():
                print(">>> DFSM is not foreground; ENGAGE ignored")
                return
            state["engaged"] = not state["engaged"]
            if not state["engaged"]:
                sender.center()
            print(">>> ENGAGED" if state["engaged"] else ">>> DISENGAGED, centered")

        def stop():
            state["engaged"] = False
            sender.center()
            print(">>> STOP, centered")

        def quit_():
            stop()
            state["quit"] = True

        keyboard.add_hotkey("f9", toggle)
        keyboard.add_hotkey("f10", stop)
        keyboard.add_hotkey("esc", stop)
        keyboard.add_hotkey("f12", quit_)
        print("F9 engage/disengage, F10 or Esc stop, F12 quit. "
              + ("Starting ENGAGED." if state["engaged"] else "Starting DISENGAGED."))
    except ImportError:
        if args.output == "dfsm-keyboard" and not args.dry_run:
            sender.close()
            ap.error("DFSM keyboard output needs the 'keyboard' package for stop hotkeys")
        print("keyboard module missing: hotkeys disabled, cannot engage. Ctrl+C quits.")

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["t", "engaged", "action", "risk_left", "risk_straight", "risk_right",
                  "all_high", "dA", "dB", "dC", "dD", "latency_ms", "output_mode",
                  "dfsm_key_requested", "commanded_action", "dfsm_selector",
                  "selector_all_high", "selected_action"])
    print(f"Logging to {args.log}")

    telemetry = dict(goal_distance_m=args.goal_distance_m,
                     goal_bearing_rad=math.radians(args.goal_bearing_deg),
                     body_velocity_mps=(0.0, 0.0, 0.0), heading_rad=0.0, altitude_agl_m=1.5)
    print(f"Fixed model goal input: {args.goal_distance_m:.1f} m, "
          f"{args.goal_bearing_deg:+.1f} deg relative to heading; no live goal updates.")
    if val_selector is not None:
        print("DFSM validation selector: threshold 0.10, forward bonus 0.10, "
              "hysteresis 0.05; unchanged model risks; all-high still chooses an action.")
    if args.output == "dfsm-keyboard" and args.goal_bearing_deg != 0:
        print("WARNING: DFSM keys move in the body frame, not the model's goal frame; "
              "a nonzero goal bearing is for input experiments, not reliable navigation.")
    period = 1.0 / args.rate_hz
    steps = 0
    was_focus_paused = False
    was_active = False
    try:
        while not state["quit"]:
            start = time.perf_counter()
            needs_dfsm_frame = (args.output == "dfsm-keyboard" and args.source == "screen"
                                and args.region == "dfsm-window")
            dfsm_focused = dfsm_is_foreground() if args.output == "dfsm-keyboard" else True
            focus_paused = ((state["engaged"] or needs_dfsm_frame) and not dfsm_focused)
            if focus_paused:
                sender.center()
                if was_active:
                    policy.reset()  # do not bridge a gap in the depth history
                if not was_focus_paused:
                    print(">>> PAUSED: DFSM lost focus, motion keys released")
                was_focus_paused = True
                was_active = False
                time.sleep(0.2)
                continue
            if was_focus_paused:
                print(">>> RESUMED: DFSM foreground")
            was_focus_paused = False
            active = state["engaged"]
            if active != was_active:
                policy.reset()
                if val_selector is not None:
                    val_selector.reset()
            was_active = active
            rgb = to_model_rgb(source.read())
            out = policy.step_rgb(rgb, **telemetry)
            latency = (time.perf_counter() - start) * 1000
            offsets = action_to_offsets(out, args.deflect_us, args.pitch_sign, args.roll_sign)
            if val_selector is not None:
                chosen, selector_all_high = val_selector.choose(out.risks, remember=active)
                dfsm_action = ACTION_NAMES[chosen]
            else:
                selector_all_high = out.all_high
                dfsm_action = select_dfsm_action(
                    out, args.allow_all_high,
                    args.forward_risk_margin if args.output == "dfsm-keyboard" else 0.0)
            dfsm_key = ACTION_KEYS[dfsm_action] if dfsm_action else None
            sent_key = ""
            if active:
                if args.output == "dfsm-keyboard" and not args.dry_run:
                    if sender.try_pulse(dfsm_action, args.pulse_on, args.pulse_off):
                        sent_key = dfsm_key or ""
                else:
                    sender.set(offsets, args.command_ttl)
            r = out.risks
            flag = (" ALL_HIGH" if (args.allow_all_high or val_selector is not None)
                    else " ALL_HIGH->hover") if selector_all_high else ""
            if args.output == "dfsm-keyboard" and dfsm_action != out.action:
                flag += f" ->command {dfsm_action or 'HOVER'}"
            print(f"{'ENG' if active else 'PAUSE' if focus_paused else 'off'} {out.action:8s} "
                  f"risk L{r[0]:.2f} S{r[1]:.2f} R{r[2]:.2f}{flag}  "
                  f"{latency:5.0f} ms{'  (slower than ' + str(args.rate_hz) + ' Hz)' if latency > period * 1000 else ''}")
            log.writerow([f"{time.time():.3f}", int(active), out.action,
                          *(f"{x:.4f}" for x in r), int(out.all_high), *offsets,
                          f"{latency:.0f}", args.output, sent_key,
                          dfsm_action if (active and not args.dry_run
                                          and (args.output != "dfsm-keyboard" or sent_key)) else "",
                          args.dfsm_selector, int(selector_all_high), dfsm_action or ""])
            steps += 1
            if args.max_steps and steps >= args.max_steps:
                break
            time.sleep(max(0.0, period - (time.perf_counter() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sender.close()
        finally:
            log_file.close()
        print("Output released and port closed. DFSM motion keys released.")


if __name__ == "__main__":
    main()
