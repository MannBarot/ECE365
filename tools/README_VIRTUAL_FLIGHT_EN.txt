METHOD A / DJI VIRTUAL FLIGHT: WINDOWS TEST GUIDE
Recorded configuration and observations: 2026-12-03 (America/New_York).
Run commands below from the repository root in PowerShell.

Purpose and current status
--------------------------
These tools connect simulator screenshots to the unchanged Method A inference
bundle, then optionally inject bounded Windows keyboard events. They provide
keyboard mapping diagnostics, a short inference/control demo, and a longer
recorded mission trial. They do not open serial ports or control drone hardware.
Method C remains separate and is not loaded by these tools.

This is an interface diagnostic, not a validated navigation benchmark:
- goal=[20.0, 0.0] and state=[0.0, 0.0, 0.0, 0.0, 1.5] are fixed demo values,
  not measured goal distance, velocity, heading, or height.
- Screenshot crop/resize is not the calibrated camera projection used in training.
- Digital key pulses are not calibrated 0.5 m/s velocity commands.
- The mission tool has no route planner, automatic checkpoint/collision/finish
  detector, or altitude feedback. After timed startup it only sends horizontal
  right-stick commands. It cannot plan to fly over/under a wall.
- User trials reported avoidance of some parking-area pillars and repeated wall
  collisions. These are qualitative observations, not a measured success rate.
  Actual altitude, yaw angle, and hands-off operation were not verified.

Tested computer and simulator
-----------------------------
Laptop: ASUS ROG Zephyrus G14 GA401QE (GA401QE_GA401QE)
CPU: AMD Ryzen 9 5900HS, 8 cores / 16 threads
RAM: 40 GB (8+32 GB), 3200 MT/s
GPU: NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB VRAM
Recorded NVIDIA driver: 621.47
OS: Windows 11 Home China, version 10.0.26300
Simulator: DJI Virtual Flight for Windows, installed-app version 1.4.0
Controller selection: FPV Remote Controller 2; Mode 2 / American stick layout
Flight mode: N / Normal; laptop built-in keyboard

The executable that owns the game window on this installation is:
  D:\Dowload\WindowsNoEditor\DFSM\Binaries\Win64\DFSM-Win64-Shipping.exe
The top-level DFSM.exe launcher is not that window-owning executable.
All three tools accept --sim-exe to bind to a different installation's exact
window-owning executable. Window PID, executable path, and HWND are checked.
The older Method C setup in LOCAL_SETUP.md describes a different RTX 2070 PC.

Environment and installation
----------------------------
The current local environment is rainforest-method-a, with Python 3.12.16,
torch 2.9.1+cu128 and torchvision 0.24.1. Method A's pinned dependencies and
local depth-model weights are already supplied in autonomy/method_a.

On another compatible Windows NVIDIA machine, create a separate environment:

  conda create -n rainforest-method-a python=3.12 -y
  conda run -n rainforest-method-a python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
  conda run -n rainforest-method-a python -m pip install -r autonomy\method_a\requirements.txt
  conda run -n rainforest-method-a python -m pip install -r tools\requirements-method-a-virtual-flight.txt
  conda run -n rainforest-method-a python -X utf8 -B autonomy\method_a\verify_bundle.py

The simulator extra is mss==10.2.0. The GUIs also use Tkinter (included in the
tested Conda Python), Pillow and headless OpenCV from the Method A requirements.
Installation requires network access; inference loads the bundled models offline.
Use --device cpu for a loading check if CUDA is unavailable; this does not imply
CPU inference can meet the control deadline. Do not modify the frozen model bundle.

Double-click launchers:
  start_virtual_flight_key_probe.cmd
  start_method_a_virtual_flight.cmd
  start_method_a_virtual_flight_mission.cmd

The launchers retain the tested laptop's Python path as a convenience, then fall
back to python on PATH. Explicit MODEL_PYTHON (model launchers) or PROBE_PYTHON
(key probe) takes precedence. For example, after conda activate rainforest-method-a:

  $env:MODEL_PYTHON = Join-Path $env:CONDA_PREFIX 'python.exe'
  $env:PROBE_PYTHON = $env:MODEL_PYTHON
  .\start_method_a_virtual_flight_mission.cmd --sim-exe 'C:\DJI\WindowsNoEditor\DFSM\Binaries\Win64\DFSM-Win64-Shipping.exe'

Launcher arguments are forwarded to Python. Direct conda run commands below
avoid relying on any laptop-specific Python path. The GUIs and human-readable
reports currently use Chinese; the principal buttons are translated below.

Confirmed keyboard mapping
--------------------------
Key          Stick/simulator input       Mode 2 / N interpretation
W            Left stick forward          Ascend
S            Left stick backward         Descend
A            Left stick left             Yaw left
D            Left stick right            Yaw right
Home         Right stick forward         Move forward
End          Right stick backward        Move backward
Delete       Right stick left            Translate left
Page Down    Right stick right           Translate right
O (letter)   Pause                       Resume behavior not confirmed
R / F        View up / view down         Camera/view adjustment, not altitude
7            Switch controller           Recheck mode and mapping afterwards

Stick directions were observed by the user. Aircraft-motion descriptions follow
Mode 2 / N axis semantics; they do not mean every motion was separately measured.
Home, End and Page Down were confirmed with 0.4 s scan-code pulses and observed
return to center. Delete and WASD directions were confirmed earlier; their return
to center was not separately recorded in this probe session. The physical RC was
connected during the mapping trial; this is not evidence of PWM injection working.
Insert, Page Up, arrows and Numpad 8 showed no visible change in that session;
this does not establish their bindings in every simulator mode.

Navigation-cluster keys differ from numpad keys. Injection preserves their
extended scan-code flags. Fn itself is laptop firmware behavior; inject the
resulting Home/End/Page Down event instead. Fn+F9/F10/F12 may be necessary when
the laptop intercepts function keys for system shortcuts.

One-key probe
-------------
  conda run --no-capture-output -n rainforest-method-a python -X utf8 -B tools\virtual_flight_key_probe.py

This probe itself uses only Python's standard library and Windows SendInput.
Close keyboard-to-Arduino forwarding programs before testing. In the simulator,
choose FPV Remote Controller 2 / Mode 2 / N and a view with visible stick inputs.
Click refresh window (刷新模拟器窗口), select a key and hold time, then test
(测试选中键). After the game has continuous focus for 2 seconds, the probe sends
one bounded pulse and releases it. Observe the virtual stick and save the actual
direction and return-to-center result. Start with the known Delete mapping.

F12 or Esc cancels; focus loss cancels and releases. This is one key at a time,
not an automatic sweep. If scan-code mode has no visible effect, compare virtual-
key mode with the known key. SendInput acceptance only confirms Windows accepted
the event, not that the game used it. Prefer running both programs without
administrator privileges; a privilege mismatch can block input.

Records: autonomy/logs/virtual_flight_key_probe/{trials.jsonl,observations.jsonl,
keymap.txt}. Sending events and user observations are recorded separately.

Short model demo
----------------
  conda run --no-capture-output -n rainforest-method-a python -X utf8 -B tools\method_a_virtual_flight.py

1. Open a first-person flying scene. Refresh the window (刷新窗口), capture and
   select a crop (截取画面并框选裁剪), avoiding HUD, menus and virtual controllers.
   The selected region is center-cropped to 16:9 and resized to 224x126 RGB.
2. Start inference (启动推理). Model loading and warmup happen first. Inference
   starts in observe-only state; do not confuse model loading with output enabled.
3. Manually take off and hover for this short demo. Keep the game in the foreground.
   After at least 11 valid fresh frames, F9 enables up to 10 seconds of output.
   Each action produces a nominal 60 ms pulse: LEFT=Delete, STRAIGHT=Home,
   RIGHT=Page Down. The fixed demo bearing assumes goal direction equals heading.
4. F10/Esc stops output; F9 toggles output off in this short-demo tool. F12 ends
   inference. The session itself lasts at most 5 minutes. Output never renews
   automatically after a stop or a 10-second burst.

The demo sends no takeoff, yaw, climb, landing or pause commands. Action
probabilities are probabilities, not collision-risk scores.

Continuous Method A simulator control
------------------------------------
  conda run --no-capture-output -n ECE534-drone-methodC python -X utf8 -B tools\method_a_virtual_flight.py --continuous --device cuda --sim-exe 'E:\DJI Virtual Flight\WindowsNoEditor\DFSM\Binaries\Win64\DFSM-Win64-Shipping.exe'

This command uses the same Method A model, crop, fixed demo goal/state and
Delete/Home/Page Down mapping as the short demo. After 11 fresh frames it starts
automatically and keeps running until F12 or Ctrl+C. Each decision is a short
press followed by release; repeated STRAIGHT decisions never form one long hold.
If the game loses focus, output releases immediately. When focus and 11 fresh
frames return, control resumes. F10/Esc pauses output until F9 is pressed;
F12 ends the process. No video is recorded. Logs go to
autonomy/logs/method_a_virtual_flight/.

Read-only checks (no keyboard output):
  conda run --no-capture-output -n rainforest-method-a python -X utf8 -B tools\method_a_virtual_flight.py --smoke-test --frames 12
  conda run --no-capture-output -n rainforest-method-a python -X utf8 -B tools\method_a_virtual_flight.py --observe --frames 60 --seconds 30

The smoke test uses bundled images and does not capture a window. Observe mode
captures the simulator but structurally disables control. --crop accepts relative
left,top,right,bottom coordinates, e.g. --crop 0.1,0.1,0.9,0.8 (example only).

Recorded mission trial: timed takeoff and initial yaw
----------------------------------------------------
  conda run --no-capture-output -n rainforest-method-a python -X utf8 -B tools\method_a_virtual_flight_mission.py --initial-yaw-deg 30 --yaw-rate-dps 60

Prepare a fresh unpaused ground start with motors not yet armed when automatic
takeoff is enabled. Set crop, checkpoint total and duration in the GUI, then
start inference and return to the game. Default checkpoint total 0 means UNKNOWN,
not a verified course with no gates. The track-name field is a label only.

Wait for the ready message/two high tones (11 fresh inference frames), then F9.
An early/rejected F9 gives a low tone and records a reason; it is not queued.
After fixing focus/modifiers/readiness, press F9 again. An accepted start gives
a high confirmation tone. Repeated F9 while a mission runs is ignored; use F10
to stop. The default mission duration is 180 seconds, including startup, with
a maximum of 300 seconds.

Default sequence after accepted F9:
  2.0 s countdown
  1.0 s inner-bottom CSC: S + D + End + Delete
  0.4 s all keys released
  1.0 s W climb (configurable 0.2-2.0 s)
  1.0 s all keys released
  0.5 s D yaw for requested +30 degrees at an ESTIMATED 60 degrees/s
  1.8 s all keys released to refresh image history
  Hand off to fresh Method A decisions

Positive yaw requests turn right with D; negative requests turn left with A;
zero skips yaw. Yaw duration is abs(angle)/estimated_rate, not measured rotation.
Allowed angle is -90 to +90 degrees, rate 15-360 degrees/s, and a nonzero turn
must produce 0.02-2.0 s of key hold. The default rate is uncalibrated.

Use --no-auto-takeoff only from an already prepared hover; initial yaw still runs
unless --initial-yaw-deg 0 is also set. There is no automatic landing/reset/retry.
Sequence-completed flags mean only that timed commands finished:
airborne_verified=false, heading_verified=false, actual_relative_deg=null.
The requested angle is not substituted for measured model telemetry.

During initialization the model cannot send motion keys. The handoff rejects
inference begun before its new control epoch. Delayed timing phases (>150 ms
overdue) abort rather than skipping stages. Once a mission ends it cannot resume;
prepare a new trial. F10/Esc/F12 remain available during the entire startup.

Human event markers (game must be foreground):
  F6 = report the next checkpoint, once per passage; at least 1 s between marks.
  F7 = report a collision and end the trial.
  F8 = report FINISH and end the trial.

These are human labels and do not influence policy decisions. A known checkpoint
total plus all manual markers can yield completed_human_report. Unknown total 0
or missing markers yields finish_unverified. automated_success_verified always
remains false. Review video and event images; an elapsed timer or FINISH sign
alone does not prove all gates were passed in order.

Read-only mission capture and recording:
  conda run --no-capture-output -n rainforest-method-a python -X utf8 -B tools\method_a_virtual_flight_mission.py --observe --frames 60 --device cuda

Stops, timing and practical limits
---------------------------------
All output stops on focus loss, held Shift/Ctrl/Alt/Win, O pause, 7 controller
switch, manual WASD, F10/Esc, expiry, invalid history, or a control error.
F12 also ends inference. The startup sequence filters its own WASD events; it
cannot distinguish a simultaneous human press of the same key. External physical
RC input is not monitored. Releasing keys does not instantly stop vehicle motion.

Inference targets 10 Hz with 11-frame history (samples 0,5,10). A sampling interval
outside 50-150 ms or a window-size change resets history and stops output. Results
older than 150 ms are rejected; no fresh result for 250 ms stops output. A separate
watchdog attempts key release independently of inference. Whole-process/OS failure
can still prevent release. Use these tools only for attended simulator trials;
their window and timing checks do not identify every menu/crash screen or mode.

Logs and interpretation
-----------------------
Demo: autonomy/logs/method_a_virtual_flight/<UTC timestamp>/
Mission: autonomy/logs/method_a_virtual_flight_mission/<UTC timestamp>/
These directories are ignored by Git; local records are not uploaded with code.

Common records: session.json, first_simulator_frame.png, first_model_rgb.png,
decisions.jsonl, key_events.jsonl, summary.json. Inspect action probabilities,
capture_to_decision_ms, history resets, requested_key, actual key events, and
final output/error state together. A decision alone is not proof it was applied.

Mission adds mission_config.json, mission_summary.json, mission_events.jsonl,
event_*.jpg, report.txt, flight.avi (960x580 MJPEG, nominal 5 fps), and
video_frames.jsonl with capture times and dropped/repeated-frame information.
Encoding runs in a separate bounded queue. Check recording.error and queue_drops,
as well as inference.error; video is evidence, not a guaranteed complete replay.
Possible outcomes: completed_human_report, finish_unverified,
collision_human_report, time_limit, interrupted, not_started, error.

Verification and recorded measurements
-------------------------------------
Offline tests use fake input backends, not real keystrokes or drone hardware:
  conda run -n rainforest-method-a python -X utf8 -B -m unittest discover -s tools -p 'test_*virtual_flight*.py'
  conda run -n rainforest-method-a python -X utf8 -B autonomy\method_a\verify_bundle.py

Pre-push verification on 2026-12-03: 70 tests passed; all 76 model-bundle manifest
files verified. Coverage includes scan-code flags, focus/release behavior, stale
results, startup timing/arbitration, early F9 rejection, human mission markers,
and recording. It does not certify simulator flight performance.

Earlier local measurements recorded in the Chinese notes (logs remain local):
- Simulator rendering plus 600 inferences on bundled RGB/demo telemetry over
  about 60 s: model mean 35.75 ms, p95 44.45 ms, max 57.40 ms, no >100 ms calls;
  system VRAM peak 1809/4096 MiB. Simulator FPS was not measured in that test.
- Live simulator observe-only run, 60 frames: capture-to-decision mean 87.75 ms,
  p95 94.00 ms, max 109.00 ms, two >100 ms frames, zero history resets. All actions
  were LEFT and no keys were sent. This was not an obstacle-avoidance flight.

For original Chinese details see the three tools/*VirtualFlight*说明.txt files
and root DJI_Virtual_Flight_键位与电脑配置.txt. For hardware test status see
CONTROLLER_PWM_TEST_NOTES_EN.txt. For the next Linux simulator deployment use
SERVER_CODEX_FLIGHTFORGE_PROMPT_EN.txt; no FlightForge runtime is included here.
