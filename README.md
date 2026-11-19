# Method C final hardware inference interface

This directory is the self-contained handoff for the selected Method C model.
The checkpoint is the best validation checkpoint at **epoch 59**. The public
name is simply `model.pt`; it is not the terminal epoch-85 state.

The interface stops at a semantic decision:

```text
LEFT | STRAIGHT | RIGHT + three risk scores + all_high
```

It does **not** open a serial port, arm a vehicle, or generate PWM/voltage/RC
commands. The hardware group owns that adapter and all flight-safety logic.

## Files

| File | Purpose |
|---|---|
| `model.pt` | Final Method C ActionRiskNetwork weights and selector metadata |
| `model_config.json` | Input, history, action, and integrity contract |
| `method_c_interface.py` | Self-contained RGB/depth inference API |
| `example_adapter.py` | Minimal hardware integration shape |
| `smoke_test.py` | CPU-only checkpoint/interface test; sends no commands |
| `requirements.txt` | Python runtime dependencies |

## Install and verify

Use Python 3.10+ in a new environment. Do not install into the AFN shared DCC
environment when using this handoff on another computer.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

`step_rgb()` loads `depth-anything/Depth-Anything-V2-Small-hf`. Download/cache
that Hugging Face model before field use. A CUDA GPU is strongly recommended
for Depth Anything; the small risk network itself runs on CPU. Call `warmup()`
before arming so model loading and first-inference latency occur on the ground.

## API

```python
from method_c_interface import MethodCInterface

policy = MethodCInterface()       # model.pt and config beside the module
policy.warmup()                   # before arming
policy.reset()                    # before every flight

output = policy.step_rgb(
    rgb,                          # RGB uint8, shape (126, 224, 3)
    goal_distance_m=12.4,
    goal_bearing_rad=-0.18,
    body_velocity_mps=(0.3, 0.0, 0.0),
    heading_rad=1.57,
    altitude_agl_m=1.5,
)

print(output.action)              # LEFT / STRAIGHT / RIGHT
print(output.action_id)           # 0 / 1 / 2
print(output.risks)               # ordered LEFT, STRAIGHT, RIGHT
print(output.all_high)            # all candidates exceeded the risk threshold
```

The object is stateful. Use one object per vehicle and never call it
concurrently from multiple threads.

## Input contract

The model was validated with a 10 Hz control loop. It uses three predicted-depth
frames sampled from an 11-step history at indices `[0, 5, 10]` (oldest first),
covering about one second. `reset()` clears this history; the first frame is
repeated during startup, matching training and evaluation.

The camera adapter must supply:

- rectified `RGB`, not OpenCV `BGR`;
- `uint8` image with shape `(126, 224, 3)`;
- camera crop/FOV/intrinsics made as close as practical to the trained camera;
- one fresh frame and telemetry sample at approximately 10 Hz.

Telemetry semantics and units are exact:

- `goal_distance_m`: nonnegative planar distance to the navigation goal;
- `goal_bearing_rad`: signed goal bearing relative to the vehicle body heading;
- `body_velocity_mps`: body-frame `(vx, vy, vz)` in metres/second;
- `heading_rad`: world yaw/heading in radians;
- `altitude_agl_m`: altitude above ground in metres.

Missing telemetry must not be silently replaced with zeros during flight. Doing
so is outside the validated input distribution.

`step_depth()` is provided for a bench test or an upstream depth process. Its
array must be Method C's per-frame min-max-normalized inverse depth in `[0,1]`,
where larger means closer. Raw metric depth is not accepted.

## Action semantics and the current Arduino prototype

| ID | Action | Training/evaluation meaning |
|---:|---|---|
| 0 | `LEFT` | Goal-frame lateral motion left |
| 1 | `STRAIGHT` | Motion toward the current goal |
| 2 | `RIGHT` | Goal-frame lateral motion right |

`LEFT` and `RIGHT` are lateral translations, not yaw turns. The benchmark used
0.5 m/s commands with heading held fixed. The real hardware adapter must decide
safe stick magnitude/hold behavior and document any change from these semantics.

The supplied hardware prototype `keyboard_control.py` sends characters to
`stick_pwm_test.ino`, whose `j/i/l/...` commands **increment** the current PWM.
Do not send one incremental character for every 10 Hz model decision: a repeated
action would accumulate stick deflection. The hardware adapter should implement
bounded absolute setpoints or an equivalent controlled hold, plus centering and
command expiry. Those changes belong to the hardware code, not this interface.

## Safety boundary

`all_high=True` means every candidate exceeded the learned threshold. The
published selector still returns the least-risk candidate; that is not a claim
that it is safe. The hardware layer should own an independently reviewed policy
for `all_high`, stale frames, missed deadlines, invalid telemetry, lost serial
connection, manual override, hover/land, and emergency stop.

The model was trained and evaluated in AirSim. Camera, dynamics, lighting,
latency, and vegetation domain shift remain unvalidated on the physical drone.
Start with inference-only logs, then restrained/prop-safe tests, then tethered
low-speed trials with a safety pilot. Do not begin with autonomous forest flight.

## Published checkpoint identity

```text
model.pt SHA256:
068b6de2329d73fbc5433dc51250013f8a4e98b6c8150b9b41155ff7a38ce850
```

The checkpoint produced 70.3% success on formal validation and 69.3% on the
later formal test evaluation. These simulation results do not certify real-world
flight safety.
