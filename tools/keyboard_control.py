"""Live keyboard control of the stick PWM Arduino (Windows).

Usage:  pip install pyserial keyboard
        python tools/keyboard_control.py COM3

Keys are read globally, so they work while the simulator window has focus.
Keys: arrow keys right stick, N/M left stick horizontal (n left, m right),
Z/X left vertical pending wiring check, c center both sticks,
+/- step size, ? print, q quit.
Holding a stick key repeats it every REPEAT_S seconds.
"""
import argparse
import time
from pathlib import Path

import keyboard
import serial
import serial.tools.list_ports

REPEAT_S = 0.03  # how often a held stick key resends its command

# Physical key -> firmware command. On this controller, channel A moves the
# left stick horizontally; channel B has not produced a visible response yet.
# Firmware: w/s = channel A, a/d = channel B, ijkl = right stick.
STICK_KEYS = {
    "up": "i", "left": "j", "down": "k", "right": "l",  # right stick
    "z": "d", "x": "a",  # left vertical: channel B, pending wiring check
    "n": "s", "m": "w",  # left horizontal: verified channel A
}
# Sent once per press, not repeated while held.
ONESHOT_KEYS = {
    "c": "c",
    "=": "+", "+": "+", "-": "-", "/": "?",
}
QUIT_KEY = "q"


def run_sequence_test(port, step_count, hold_s, capture_region, capture_dir):
    """Exercise the existing Arduino serial protocol without OS key events."""
    if not 1 <= step_count <= 6:
        raise ValueError("step_count must be 1..6")
    if not 0 < hold_s <= 2:
        raise ValueError("hold_s must be in (0, 2]")
    box = None
    if capture_region:
        left, top, width, height = (int(v) for v in capture_region.split(","))
        box = {"left": left, "top": top, "width": width, "height": height}
        capture_dir.mkdir(parents=True, exist_ok=True)

    def capture(name):
        if box is None:
            return
        import mss
        from PIL import Image

        with mss.MSS() as screen:
            shot = screen.grab(box)
        Image.frombytes("RGB", shot.size, shot.rgb).save(capture_dir / name)

    sequence = (("FORWARD", "up"), ("LEFT", "left"), ("RIGHT", "right")) * 2
    try:
        port.write(b"c")
        time.sleep(0.2)
        capture("00_centered.png")
        for index, (action, key) in enumerate(sequence, 1):
            command = STICK_KEYS[key].encode()
            port.write(command * step_count)
            port.flush()
            time.sleep(hold_s / 2)
            capture(f"{index:02d}_{action.lower()}_held.png")
            time.sleep(hold_s / 2)
            print(f"{index}/6 {action}: {command.decode()} x{step_count}", flush=True)
            print(port.read(1000).decode(errors="replace"), end="", flush=True)
            port.write(b"c")
            time.sleep(0.2)
            capture(f"{index:02d}_{action.lower()}_centered.png")
    finally:
        port.write(b"c")
        port.flush()
        print("Sequence finished; all Arduino channels centered.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Arduino serial port, e.g. COM3")
    parser.add_argument("--sequence-test", action="store_true",
                        help="send FORWARD, LEFT, RIGHT twice through Arduino, then center")
    parser.add_argument("--step-count", type=int, default=6,
                        help="50 us increments per motion in sequence test (1..6)")
    parser.add_argument("--hold-s", type=float, default=0.8,
                        help="seconds per motion in sequence test (0..2]")
    parser.add_argument("--capture-region", help="screen left,top,width,height")
    parser.add_argument("--capture-dir", type=Path)
    args = parser.parse_args()
    if args.capture_region and not args.capture_dir:
        parser.error("--capture-region requires --capture-dir")
    if args.capture_dir and not args.capture_region:
        parser.error("--capture-dir requires --capture-region")
    if args.sequence_test and not 1 <= args.step_count <= 6:
        parser.error("--step-count must be 1..6")
    if args.sequence_test and not 0 < args.hold_s <= 2:
        parser.error("--hold-s must be in (0, 2]")
    try:
        port = serial.Serial(args.port, 115200, timeout=0)
    except serial.SerialException as e:
        if "Access is denied" in str(e) or "PermissionError" in str(e):
            print(f"{args.port} is busy: close the Arduino Serial Monitor/Plotter "
                  "(or the whole Arduino IDE) and any other script using it, then retry.")
        else:
            print(f"Could not open {args.port}: {e}")
            print("Available ports:", [p.device for p in serial.tools.list_ports.comports()])
        raise SystemExit(1)
    time.sleep(2)  # Uno resets when the port opens
    print(port.read(1000).decode(errors="replace"), end="")
    if args.sequence_test:
        try:
            run_sequence_test(port, args.step_count, args.hold_s,
                              args.capture_region, args.capture_dir)
        finally:
            port.close()
        return 0
    print("Right stick: arrow keys   Left stick: N left, M right; Z/X vertical pending wiring check")
    print("c center both sticks, +/- step, ? print, q quit")
    print("Keys work even when this window is not focused.")

    was_down = set()
    next_repeat = {}
    try:
        while True:
            now = time.monotonic()
            if keyboard.is_pressed(QUIT_KEY):
                port.write(b"c")  # center before quitting
                break
            for key, cmd in STICK_KEYS.items():
                if keyboard.is_pressed(key):
                    if now >= next_repeat.get(key, 0):
                        port.write(cmd.encode())
                        next_repeat[key] = now + REPEAT_S
                else:
                    next_repeat.pop(key, None)
            for key, cmd in ONESHOT_KEYS.items():
                down = keyboard.is_pressed(key)
                if down and key not in was_down:
                    port.write(cmd.encode())
                    was_down.add(key)
                elif not down:
                    was_down.discard(key)
            data = port.read(1000)
            if data:
                print(data.decode(errors="replace"), end="", flush=True)
            time.sleep(0.005)
    finally:
        port.write(b"c")  # release every stick even on Ctrl+C or an input error
        port.flush()
        time.sleep(0.1)
        print(port.read(1000).decode(errors="replace"), end="")
        port.close()


if __name__ == "__main__":
    main()
