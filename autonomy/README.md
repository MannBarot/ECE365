# Autonomy (Method C model → Arduino stick injection)

This is a working copy. The original `firmware/` and `tools/` folders are unchanged.

```
autonomy/
  firmware/stick_pwm_test/        copy of the bench sketch (keep using it for the z sweep test)
  firmware/stick_pwm_autonomy/    NEW: absolute setpoints + 300 ms watchdog + offset clamps
  tools/keyboard_control.py       copy of the manual keyboard tool (works with stick_pwm_test only)
  tools/autonomy_bridge.py        NEW: frame capture → model → stick offsets → serial
  model/                          the Method C handoff (model.pt, interface, smoke test)
  logs/                           CSV log for every bridge run
  .venv/                          Python 3.11 environment (Python 3.6 is too old for the model)
```

## What changed versus the bench setup

| | `stick_pwm_test` (old) | `stick_pwm_autonomy` (new) |
|---|---|---|
| Command | one key adds or subtracts 50 µs | `S dA dB dC dD` sets an offset from center |
| Repeated command | deflection keeps growing | same command, same stick position |
| PC stops sending | sticks stay where they were | all sticks center after 300 ms |
| Limits | only PW_MIN/PW_MAX | throttle and yaw locked at center; pitch/roll at most ±300 µs |

The bridge maps the model's decisions to sticks (Mode 2):

- `STRAIGHT` → right stick forward (channel C, D6)
- `LEFT` / `RIGHT` → right stick sideways (channel D, D7). That's a sideways slide, not a yaw turn.
- `all_high` → centered sticks (hover)
- Each decision is held for 0.4 s, then the sticks re-center unless a new decision arrives.

## Setup

```bash
cd autonomy
.venv\Scripts\python model\smoke_test.py
```

## Test ladder (do not skip steps)

1. **Dry run on the sim picture, no Arduino.** Open DJI Virtual Flight and fly it by hand.
   ```bash
   .venv\Scripts\python tools\autonomy_bridge.py --dry-run --source screen --fake-telemetry
   ```
   Watch the decisions and the latency. Use `--region left,top,width,height` to capture only the sim view.
2. **Prove the controller reads the Uno.** Flash `stick_pwm_test`, unplug the PC keyboard path from the
   test (don't press keys), press `z` once from the Serial Monitor, and check that the sim sticks sweep.
3. **Calibrate.** Measure every axis's real center/min/max and put them in `centerUs[]`, `PW_MIN_US`
   and `PW_MAX_US` in `stick_pwm_autonomy.ino`. Throttle (channel A) must hover at its center.
4. **Closed loop in DJI Virtual Flight.** Flash `stick_pwm_autonomy`, then:
   ```bash
   .venv\Scripts\python tools\autonomy_bridge.py --port COM3 --source screen --fake-telemetry
   ```
   Take off by hand, press **F9** to engage, and **F10/Esc** to stop. If forward or sideways is reversed,
   rerun with `--pitch-sign -1` or `--roll-sign -1`.
5. Only after that: props-off bench test with the real Avata, then the field steps in `model/README_method_c.md`.

## Known gaps before real flight

- **No telemetry feed.** The model wants goal distance/bearing, velocity, heading and altitude.
  `--fake-telemetry` feeds constants, which is fine for the sim and not for flight.
- **No GPU on this laptop.** Measured: about 850 ms per decision on the CPU (about 1.2 Hz), not 10 Hz.
  The model's 3-frame history then spans about 9 s instead of 1 s, so its inputs are out of
  distribution. With the default 0.4 s hold, the sticks also spend about half of each cycle centered.
  An NVIDIA GPU laptop or a Jetson-class computer is needed for meaningful closed-loop tests.
- **The throttle center is wrong** (left stick reads top center at 1435 µs). Fix it before step 4.
- **Manual takeover switch** (CONTEXT.md) still needs to be built for real flights.
