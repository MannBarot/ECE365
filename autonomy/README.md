# Autonomy (Method C model, Arduino bridge, and DFSM simulator adapter)

This is a working copy. The original firmware remains unchanged; the tools now
include a separate DFSM simulator adapter.

The Windows Method C inference setup and tests are documented in ../LOCAL_SETUP.md.
The Arduino bridge and hardware instructions below are historical prototype notes.
The DFSM keyboard output is a separate simulator-only adapter.

```
autonomy/
  firmware/stick_pwm_test/        copy of the bench sketch (keep using it for the z sweep test)
  firmware/stick_pwm_autonomy/    NEW: absolute setpoints + 300 ms watchdog + offset clamps
  tools/keyboard_control.py       copy of the manual keyboard tool (works with stick_pwm_test only)
  tools/autonomy_bridge.py        frame capture → model → serial or DFSM keyboard output
  tools/dfsm_keyboard.py          DFSM keyboard yaw output and isolated key test
  tools/inspect_dfsm_input.py     capture RGB/depth diagnostics without control output
  model/                          the Method C handoff (model.pt, interface, smoke test)
  logs/                           CSV log for every bridge run
  .venv/                          legacy prototype environment; not used by current inference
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

## Current local inference check

From the repository root:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\model\smoke_test.py
conda run -n ECE534-drone-methodC python -B autonomy\model\rgb_inference_test.py --samples 30
~~~

## DFSM simulator keyboard output

The DFSM motion-controller layout observed on this Windows computer uses
Delete for a left yaw turn and PageDown for a right yaw turn. STRAIGHT releases
both keys while DFSM continues at its manually set speed. Model LEFT/RIGHT
mean **lateral translation**, so this turn mapping is only a simulator wiring
approximation and does not preserve the training action semantics. The adapter
does not press start, takeoff, speed, altitude, or pause keys. Releasing keys,
including on `all_high`, does **not** stop DFSM's persistent forward motion.

Install the two simulator-only dependencies in the tested Conda environment:

~~~powershell
conda run -n ECE534-drone-methodC python -m pip install -r autonomy\tools\requirements-dfsm.txt
~~~

First test a short turn key while the DFSM window is foreground and the
simulator is paused. No key is sent if another window is foreground:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\tools\dfsm_keyboard.py --test-action LEFT --duration 0.75
~~~

The bridge has an optional `--output dfsm-keyboard` mode. It starts disengaged;
F9 engages, F10/Esc releases turn keys, and F12 exits. It requires a positive
`--max-steps`, screen input, and `--fake-telemetry` until telemetry is integrated.
For example, from the repository root:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\tools\autonomy_bridge.py --output dfsm-keyboard --source screen --region '700,145,1080,608' --fake-telemetry --max-steps 100
~~~

The example region matches one 1920×1080 two-window layout and must be checked
again if the windows move. Set DFSM speed to zero manually before/after a test.
This path has no real telemetry and is not a validated navigation controller.
On the tested DFSM water scene, every model decision was `all_high`, so the
bridge requested no turn keys. Do not use this example for unattended flight.

To inspect exactly what reaches the model, capture one frame without control
output. RGB, normalized depth, and risk reports go under the ignored `logs/`
directory:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\tools\inspect_dfsm_input.py --region '700,145,1080,608' --output-dir autonomy\logs\dfsm_input
~~~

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
  `--fake-telemetry` feeds constants for inference-only simulator tests; it does
  not validate autonomous control.
- **Earlier CPU-only laptop measurement.** About 850 ms per decision (about 1.2 Hz) was measured on another laptop; there, the 3-frame history spanned about 9 s instead of 1 s. On the current RTX 2070 Windows computer, synthetic RGB-to-action inference averaged 19.93 ms (p95 25.61 ms). Camera, telemetry, scheduling, and control I/O are still unmeasured.
- **The throttle center is wrong** (left stick reads top center at 1435 µs). Fix it before step 4.
- **Manual takeover switch** (CONTEXT.md) still needs to be built for real flights.
