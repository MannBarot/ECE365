"""Method C screen/model bridge for Arduino or the DFSM simulator (Windows).

Captures frames (screen region, capture card/webcam, or a still image), runs the
Method C model. The serial output uses absolute stick offsets for
firmware/stick_pwm_autonomy. Optional DFSM output turns LEFT/RIGHT into yaw
keypresses; STRAIGHT releases the turn key. Nothing is sent until ENGAGE.

    python tools\\autonomy_bridge.py --dry-run --source screen --fake-telemetry
    python tools\\autonomy_bridge.py --port COM3 --source screen --fake-telemetry
    python tools\\autonomy_bridge.py --output dfsm-keyboard --source screen \\
        --region 700,145,1080,608 --fake-telemetry --max-steps 100

Keys (global, work while the sim window has focus):
    F9     toggle ENGAGE (enable model output)
    F10    STOP: disengage and release output (also Esc)
    F12    quit (release output first)

Safety layers:
  * Disengaged/expired/all_high -> centered sticks for serial, released turn keys
    for DFSM. DFSM may continue moving at its stored forward speed.
  * Serial output sends centered heartbeats; its firmware centers all sticks if
    no heartbeat arrives for 300 ms, clamps offsets, and locks throttle/yaw.

DFSM output is a simulator-only approximation: model LEFT/RIGHT mean lateral
translation, but the DFSM motion-controller keys Delete/PageDown are yaw turns.
The simulator maintains its manually selected forward speed even after keys are
released, on all_high, or after this program exits. Set speed to zero manually
before and after a test. This script never presses start, takeoff, speed, or
pause keys.

Telemetry: DJI Virtual Flight exposes none, and this script has no GPS/IMU feed
yet. --fake-telemetry feeds fixed values (goal straight ahead, 20 m, zero
velocity). That is outside the model's validated inputs: OK for simulator and
inference-only tests, NOT for real flight.
"""
from __future__ import annotations

import argparse
import csv
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
from method_c_interface import MethodCInterface  # noqa: E402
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
        if region:
            left, top, width, height = (int(v) for v in region.split(","))
            self.box = {"left": left, "top": top, "width": width, "height": height}
        else:
            self.box = self.sct.monitors[monitor]

    def read(self) -> np.ndarray:
        shot = np.asarray(self.sct.grab(self.box))  # BGRA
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


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="Arduino COM port, e.g. COM3")
    ap.add_argument("--output", choices=("serial", "dfsm-keyboard"), default="serial",
                    help="serial Arduino output or DFSM simulator yaw keys")
    ap.add_argument("--dry-run", action="store_true", help="no control output; print decisions only")
    ap.add_argument("--source", choices=["screen", "camera", "image"], default="screen")
    ap.add_argument("--region", help="screen region left,top,width,height (default: whole monitor)")
    ap.add_argument("--monitor", type=int, default=1)
    ap.add_argument("--camera-index", type=int, default=0)
    ap.add_argument("--image", help="still image path for --source image")
    ap.add_argument("--fake-telemetry", action="store_true",
                    help="use fixed telemetry (sim/bench only); required until a real feed exists")
    ap.add_argument("--deflect-us", type=int, default=150,
                    help="stick offset per action in us (firmware clamps to 300)")
    ap.add_argument("--pitch-sign", type=int, choices=[1, -1], default=1,
                    help="-1 if positive offset on channel C pitches backward")
    ap.add_argument("--roll-sign", type=int, choices=[1, -1], default=1,
                    help="-1 if positive offset on channel D rolls left")
    ap.add_argument("--command-ttl", type=float, default=0.4,
                    help="seconds a decision is held before sticks re-center")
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
        if not args.dry_run and args.max_steps < 1:
            ap.error("DFSM keyboard output requires a positive --max-steps")
        if args.command_ttl <= 0:
            ap.error("DFSM keyboard output requires a positive --command-ttl")
    if not args.fake_telemetry:
        ap.error("no real telemetry feed exists yet; pass --fake-telemetry for sim/bench tests")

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

    if args.output == "dfsm-keyboard" and not args.dry_run:
        sender = DFSMKeyboardSender()
        print("DFSM: LEFT=Delete yaw, RIGHT=PageDown yaw, STRAIGHT=no turn key.")
        print("DFSM keeps its manually set speed even on STOP/all_high; set it to zero yourself.")
    else:
        sender = StickSender(None if args.dry_run else args.port, rate_hz=20.0)
    state = {"engaged": False, "quit": False}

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
        print("F9 engage/disengage, F10 or Esc stop, F12 quit. Starting DISENGAGED.")
    except ImportError:
        if args.output == "dfsm-keyboard" and not args.dry_run:
            sender.close()
            ap.error("DFSM keyboard output needs the 'keyboard' package for stop hotkeys")
        print("keyboard module missing: hotkeys disabled, cannot engage. Ctrl+C quits.")

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log_file = open(args.log, "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["t", "engaged", "action", "risk_left", "risk_straight", "risk_right",
                  "all_high", "dA", "dB", "dC", "dD", "latency_ms", "output_mode", "dfsm_key_requested"])
    print(f"Logging to {args.log}")

    telemetry = dict(goal_distance_m=20.0, goal_bearing_rad=0.0,
                     body_velocity_mps=(0.0, 0.0, 0.0), heading_rad=0.0, altitude_agl_m=1.5)
    period = 1.0 / args.rate_hz
    steps = 0
    try:
        while not state["quit"]:
            start = time.perf_counter()
            if args.output == "dfsm-keyboard" and state["engaged"] and not dfsm_is_foreground():
                stop()
            rgb = to_model_rgb(source.read())
            out = policy.step_rgb(rgb, **telemetry)
            latency = (time.perf_counter() - start) * 1000
            offsets = action_to_offsets(out, args.deflect_us, args.pitch_sign, args.roll_sign)
            dfsm_action = None if out.all_high else out.action
            dfsm_key = ACTION_KEYS[dfsm_action] if dfsm_action else None
            sent_key = ""
            if state["engaged"]:
                if args.output == "dfsm-keyboard" and not args.dry_run:
                    sender.set(dfsm_action, args.command_ttl)
                    sent_key = dfsm_key or ""
                else:
                    sender.set(offsets, args.command_ttl)
            r = out.risks
            flag = (" ALL_HIGH->release-turn" if args.output == "dfsm-keyboard"
                    else " ALL_HIGH->hover") if out.all_high else ""
            print(f"{'ENG' if state['engaged'] else 'off'} {out.action:8s} "
                  f"risk L{r[0]:.2f} S{r[1]:.2f} R{r[2]:.2f}{flag}  "
                  f"{latency:5.0f} ms{'  (slower than ' + str(args.rate_hz) + ' Hz)' if latency > period * 1000 else ''}")
            log.writerow([f"{time.time():.3f}", int(state["engaged"]), out.action,
                          *(f"{x:.4f}" for x in r), int(out.all_high), *offsets,
                          f"{latency:.0f}", args.output, sent_key])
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
        print("Output released and port closed. DFSM may retain its forward speed.")


if __name__ == "__main__":
    main()
