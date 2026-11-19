"""Live keyboard control of the stick PWM Arduino (Windows).

Usage:  pip install pyserial keyboard
        python tools/keyboard_control.py COM3

Keys are read globally, so they work while the simulator window has focus.
Keys: arrow keys right stick, Z/X/N/M left stick (z up, x down, n left,
m right), c center, v save current values as center, b sweep test,
+/- step size, ? print, q quit.
Holding a stick key repeats it every REPEAT_S seconds.
"""
import sys
import time

import keyboard
import serial
import serial.tools.list_ports

REPEAT_S = 0.03  # how often a held stick key resends its command

# Physical key -> firmware command. Firmware: wasd = left stick,
# ijkl = right stick, x = save center, z = sweep.
STICK_KEYS = {
    "up": "i", "left": "j", "down": "k", "right": "l",  # right stick
    "z": "w", "x": "s", "n": "a", "m": "d",               # left stick
}
# Sent once per press, not repeated while held.
ONESHOT_KEYS = {
    "c": "c", "v": "x", "b": "z",
    "=": "+", "+": "+", "-": "-", "/": "?",
}
QUIT_KEY = "q"


def main():
    if len(sys.argv) < 2:
        print("usage: python keyboard_control.py COMx")
        sys.exit(1)
    try:
        port = serial.Serial(sys.argv[1], 115200, timeout=0)
    except serial.SerialException as e:
        if "Access is denied" in str(e) or "PermissionError" in str(e):
            print(f"{sys.argv[1]} is busy: close the Arduino Serial Monitor/Plotter "
                  "(or the whole Arduino IDE) and any other script using it, then retry.")
        else:
            print(f"Could not open {sys.argv[1]}: {e}")
            print("Available ports:", [p.device for p in serial.tools.list_ports.comports()])
        sys.exit(1)
    time.sleep(2)  # Uno resets when the port opens
    print(port.read(1000).decode(errors="replace"), end="")
    print("Right stick: arrow keys   Left stick: Z up, X down, N left, M right")
    print("c center, v save current as center, b sweep test, +/- step, ? print, q quit")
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
        time.sleep(0.1)
        print(port.read(1000).decode(errors="replace"), end="")
        port.close()


if __name__ == "__main__":
    main()
