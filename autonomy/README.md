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
  tools/dfsm_keyboard.py          DFSM right-stick output and isolated key test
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

The DFSM right-stick motion layout uses Home for forward, Delete for left
translation, and PageDown for right translation. Releasing all three keys makes
the drone hover in place, including on STOP. By default, `all_high` also hovers;
`--allow-all-high` makes the DFSM adapter send the model's lowest-risk action
even when all three risks exceed its threshold. The adapter does not press
start, takeoff, altitude, or pause keys.

For the current forward goal, the simulator adapter prefers Home only when its
model risk is within `--forward-risk-margin 0.05` of the safest direction. Set
the margin to `0` to send the model action unchanged. The CSV logs both the
model `action` and the `commanded_action` sent when engaged. Each command is a
short press followed by a centered gap, including repeated Home commands.
Inference continues between pulses, so a 0.10 s press and 0.30 s centered gap
do not stretch the model's 10 Hz depth history. `dfsm_key_requested` is filled
only when a pulse actually starts.

`--dfsm-selector val-thr010-fwd-hyst` enables the DCC validation selector:
threshold 0.10; if all three risks exceed it, subtract 0.10 from STRAIGHT's
risk and keep the previous action unless another score is more than 0.05 lower.
It uses unchanged model weights and selects an action even when all three risks
are high. The default `legacy` profile preserves the earlier DFSM behavior and
`--forward-risk-margin` setting. The reported 83.0% validation success and 17%
collision rate are not test-set or DJI Virtual Flight results.
`--goal-distance-m` and `--goal-bearing-deg` change the
fixed goal inputs supplied to the model (defaults: 20 m, 0° straight ahead).
These values do not update as the drone moves. For an off-axis destination,
the DFSM body-frame keys also need a goal-frame motion adapter; the current
bridge cannot navigate to an arbitrary point from these fixed values alone.

Install the two simulator-only dependencies in the tested Conda environment:

~~~powershell
conda run -n ECE534-drone-methodC python -m pip install -r autonomy\tools\requirements-dfsm.txt
~~~

First test a short motion key while the DFSM window is foreground. No key is
sent if another window is foreground:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\tools\dfsm_keyboard.py --test-action LEFT --duration 0.75
~~~

The bridge has an optional `--output dfsm-keyboard` mode. It starts disengaged;
F9 engages, F10/Esc releases motion keys, and F12 exits. It requires screen
input and `--fake-telemetry` until telemetry is integrated. `--max-steps 0`
runs continuously until stopped. `--start-engaged` begins only when DFSM is
foreground. If DFSM loses focus, the bridge releases motion keys and resumes
automatically when DFSM returns to the foreground. Inference pauses while the
DFSM window is minimized or behind another app, and its depth history resets
on resume.
For example, from the repository root:

~~~powershell
conda run -n ECE534-drone-methodC python -B autonomy\tools\autonomy_bridge.py --output dfsm-keyboard --source screen --region dfsm-window --fake-telemetry --goal-distance-m 20 --goal-bearing-deg 0 --allow-all-high --forward-risk-margin 0.05 --start-engaged --pulse-on 0.10 --pulse-off 0.30 --max-steps 0
~~~

To try the validation selector in DFSM, replace `--forward-risk-margin 0.05`
with `--dfsm-selector val-thr010-fwd-hyst` and use `--rate-hz 10`.

The `dfsm-window` region follows the DFSM client area when the window moves or
resizes and crops its center to 16:9.
This path has no real telemetry and is not a validated navigation controller.
In a bounded 80-step DFSM run on 2026-12-03 using `--allow-all-high`, all 80
decisions were `all_high` and `LEFT`. The adapter requested Delete throughout;
the simulator's distance readout changed from 87.3 m to 186.8 m while the drone
slid left over the water. This confirms the keyboard output moves the simulated
drone, but it does not demonstrate obstacle avoidance: the bridge still uses
fixed fake telemetry instead of live goal and velocity data.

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
