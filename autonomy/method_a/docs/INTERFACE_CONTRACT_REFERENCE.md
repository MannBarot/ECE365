# AFN benchmark: interface contract v1

**Status: v1-frozen, 2026-10-27** (errata E1, E2, 2026-11-01). Owner: Shuai (benchmark lead). Env 0.3.1, config hash
`cf4e44b0175185c6d14a2a624343e696f6c4b67f3f5da48d2dd9f7e1f6596506`; file and scene-cache hashes in
`releases/v1_manifest.json`. Formal results must carry this config hash. Any change from here on is v2
(change process at the end).

This contract defines what every method (A: modular RL, C: collision prediction, optional B: end-to-end RL)
receives from and sends to the shared benchmark environment, how scenes are generated and ended, and
what is recorded. A and C must import the same environment and configuration; nothing here is
method-specific.

Each item is tagged:

- **[FIXED]**: already true in the current code (`ue_airsim_drone_rl/train_dcc`) and kept.
- **[PROPOSED]**: default for v1. Build against it now; it becomes binding at the freeze unless changed.
- **[TBD]**: decided at the freeze (owner and input listed in section 11).

Every value also has a **kind**, so that nobody mistakes a design choice for a measurement:
*spec* (manufacturer), *calibrated* (measured in sim), *fitted* (from forest data), *design* (team choice).

**Changes from v1-draft-6:** trunk tilt (5, 6.1, 7.1; env 0.3.1, Skye's suggestion); Avata camera profile adopted (2, 4; env 0.3.0); action set N = 3 with
the heading fixed (3.2); evaluator, metrics and reference policies (9.2); job tooling; schedule (10).

**Changes from v1-draft-5:** forest model `duke-summary-v1` adopted (7.1), val/test scenes regenerated;
env 0.2.1 paces state reads Δt apart (3.1, 3.3 step-0 rule).

**Changes from v1-draft-4 (Sheron's third review):** t_cmd = send time; label edge rules (ties,
terminal and in-event origins, padded history); three-modality recording mode; schedule to formal data
(section 10). Pilot data from env v0.1.x is not formal data.

**Changes from v1-draft-3:** sim body scaled to 0.25 (r_phys 0.126–0.152 m, about the Avata size;
collision passthrough was tested and does not work); velocity gain kp 0.5; label model `kin-lag-v1`
(τ 0.25 s, dead 0.20 s, ε 0.04 m); H = 10; spawn offset measured after the drone settles.
v1-draft-3 added the M0/C3 split, label time semantics, per-label rules and section 0 (Sheron's review).

## 0. Implementation status (afn_benchmark v0.2, 2026-10-22)

v0.2 simulator check passed (job 59296359, `runs/sh853/scene_check_v02b/`): horizon sweep nearest obstacle 77.7 m (table: 76.9 m); 12 test scenes (9–123 trunks) with trunk actors within 0.03 mm of `privileged`; three modalities aligned, 0 empty frames; 0 overruns, step period p50 0.102–0.105 s, p95 ≤ 0.123 s with recording on; reset 3–7 s; privileged oracle: 0 collisions, 4 successes, the other 8 stopped at the check's 400-step cap after ~20 m. Known issue: with recording on the effective rate is ~9.6 Hz instead of 10 Hz (pacing under-estimates the observation cost); to be tightened before 10-27.

Code: `projects/afn_benchmark/` (`afn_benchmark/env.py`, `motion.py`, `scenes.py`, `config.py`, `configs/task_v1.yaml`,
`dcc/settings.json`, `dcc/bench.sbatch`).

| Item | Status |
|---|---|
| `ForestNavEnv`, Gymnasium `reset` / `step`, `step_named` (test-only names such as HOVER) | Implemented |
| Actions 0/1/2, goal frame from the pose at t_state, one command per step, 0.5 s expiry, heading fixed at reset | Implemented |
| Observation keys `rgb`, `depth_est` / `depth_gt`, `goal`, `state`, `step`, `t`, `frame_idx` (shared index) | Implemented |
| Timestamps, overrun flag, per-step log | Implemented |
| Trunks from `reset(options={"trunks": ...})`, swept geometric clearance, termination order | Implemented |
| `kin-ideal-v1` / `kin-lag-v1` rollout (`motion.predict`: command history, optional dense timestamps), `label_timing` | Implemented; parameters from M0 |
| Spawn world (0, −210), config hash, metadata in `info` | Implemented (fixed obstacles not exported yet) |
| Body scale 0.25, velocity gains, settled spawn-offset measurement, `physical_collision_terminates` switch | Implemented (v0.1.1) |
| Scenes from a scene ID (seed derivation, splits, profiles), corridor forest, corridor bounds; val/test scene cache (`scenes/`, 1200 scenes) | Implemented (v0.2) |
| Evaluator (`afn_benchmark/evaluate.py`, `scripts/evaluate.py`, `submit_eval.py`, `merge_eval.py`), reference policies (`baselines.py`), comparison (`scripts/compare_methods.py`) | Implemented and checked: job 60222025 (oracle 9/9 formal + 9/9 learn10, straight 1/9 formal) |
| Calibrated camera (`configs/camera/avata1_jpg_brown4_rectified_v1.json`, `afn_benchmark/camera.py`) and trunk tilt | Implemented and checked: job 60222473 (projection ≤ 0.62 px, no body in view, tilt direction correct, period p50 0.101 s, 0 overruns) |
| Method templates (`rl.py`, `examples/sb3_policy.py`, `scripts/collect_shards.py`) | Checked end to end: job 60224772 |
| Several simulator instances per GPU | **Not viable**: 3 per 2080 Ti crash (memory), 2 per GPU slow both to ~4 Hz (jobs 60224286, 60228101/2). One instance per GPU job |
| Job tooling: `shared/scripts/afn_sbatch.sh` + `bad_nodes.txt`, startup health check, `dcc/run_env.sbatch` | Implemented; health check verified on a bad node (job 60218155) |
| Label generator, C dataset writer | **Method C owner** (personal tools under `runs/yx318/method_c/`) |
| `coverage` + `bounds` polygons, fixed-obstacle table and coverage check at reset, recording mode (three modalities, `info["record"]`), `env.label_origin()` | Implemented (v0.2). Explicit-trunk resets (checks) still give `coverage = None`; their data cannot give safe negatives |
| Adapter for the old `image` / `privileged` keys | **Proposal only** |

## 1. Frames and units

| Item | Definition | Tag |
|---|---|---|
| World frame | AirSim NED: x forward (north), y right (east), z down. Origin = map PlayerStart | [FIXED] |
| Units | Metres, seconds, m/s, radians (the env converts AirSim's degree APIs) | [PROPOSED] |
| Heading (yaw) | Angle from +x toward +y (clockwise seen from above), wrapped to [−π, π) | [PROPOSED] |
| Body frame | x forward, y right, z down, origin at the vehicle centre | [FIXED] |
| Goal frame G | Horizontal frame with x_G pointing from the current position to the goal, recomputed every control step | [PROPOSED] |
| Positions in env/privileged data | Always world NED. The env adds the spawn offset (x, y, z) to AirSim's spawn-relative kinematics, measured in every reset once the drone is still on the ground (an early reading gave a 1.06 m z error); checked at a non-zero spawn and non-zero heading (C5) | [FIXED] offset, check [PROPOSED] |
| Altitude | Height above ground (AGL), positive up, in metres | [PROPOSED] |

## 2. Vehicle

| Item | Value | Kind | Tag |
|---|---|---|---|
| Target vehicle | DJI Avata (1st gen): 180 × 180 × 80 mm, ~410 g. Real footage is recorded with it | spec | [PROPOSED] |
| Sim body in v1 | **SimpleFlight default body and dynamics** of the packaged Cosys-AirSim 3.5.0 Blocks (`VehicleType: SimpleFlight`, FastPhysicsEngine, ClockSpeed 1.0), **actor scaled by 0.25** (`vehicle.body_scale`) so its collision body is about Avata-sized. Scale changes the mesh, collision body and camera mount, not the dynamics (M0). No Avata asset in v1 (needs the UE editor). `collision_geometry_id = simpleflight-default-scale0.25@cosys-airsim-3.5.0-blocks` | design | [PROPOSED] |
| r_design | 0.12728 m = half the diagonal of 180 × 180 mm (level flight). Used only for the virtual-Avata clearance, margin labels and metrics, never as the sim body | spec-derived | [PROPOSED] |
| r_phys | C1 at scale 0.25 (8 directions × 2 headings × 2 reps, 32/32 hits): **0.126 m** along body axes, **0.152 m** on diagonals (body-fixed, square-like). Labels use a disc of the maximum, 0.152 m. Unscaled body: 0.50 / 0.61 m. Evidence: `runs/sh853/c1_scale0.25/`, `c1_2080/` | calibrated | [PROPOSED] |
| Velocity controller | `setVelocityControllerGains` x/y kp = 0.5 (Cosys default 0.2: 63 % rise 1.0 s, stop 1.9 s / 0.44 m). At kp 0.5 + scale 0.25: 63 % rise 0.49 s, stop 0.75 s / 0.22 m, no overshoot. kp 1.0 / 2.0 overshoot 16 % / 30 %. Not calibrated to Avata | design | [PROPOSED] |
| Speeds | v_fwd = v_lat = 0.5 m/s, a low-speed working point (not an Avata limit; Avata's 8 m/s Normal-mode max is not a forest speed) | design | [PROPOSED] |
| Camera | Avata 1 profile (Skye, 2026-10-27): rectified pinhole 224 × 126, effective FOV 105.8° × 73.4° (section 4) | calibrated (preliminary) | [PROPOSED] |

With the scaled body, physical contact and the virtual-Avata test nearly coincide (0.126–0.152 m vs
0.127 m); on diagonal approaches the physical event comes up to 2.5 cm earlier and ends the episode
(section 7.2). `EnableCollisionPassthrough` was tested and does **not** stop spawned trunks from
blocking the body (`runs/sh853/pt_2080/`), so the virtual test cannot replace physical contact.

Two different checks, not to be confused:

| Check | What it verifies | When |
|---|---|---|
| **M0: SimpleFlight motion check** | That the label motion model reproduces how the **sim** body responds (initial velocity, command switches, stopping) | v1, before labels are produced |
| **C3: Avata dynamics calibration** | That the sim responds like the **real** Avata | Later version (needs real flight logs) |

## 3. Actions and timing

### 3.1 Execution rules

| Item | Definition | Tag |
|---|---|---|
| `control_mode` | `realtime` in v1: sim runs continuously, decisions paced at wall-clock Δt. `lockstep` (sim paused during inference) is reserved for v1.1. Every result file records the mode; modes are never mixed in one table | [PROPOSED] |
| Decision period | Δt = 0.1 s (10 Hz). Policy decision, GPS/goal update and observation capture all happen once per step | [FIXED] |
| Command | **One** world-frame velocity per step, sent at t_cmd, computed from the action and the goal frame G built from the position at **t_state** of the observation the policy saw. No re-sends (the reference code's 3 re-sends with recomputation are dropped) | [FIXED] in v0.1 |
| Command expiry | Each command expires 0.5 s after it is sent; then AirSim hovers | [FIXED] |
| Inference overrun | If `act()` returns late, the previous command keeps running until it expires, then the drone hovers. The step is logged with its actual period; `overrun = true` if the period > 1.5 Δt. No step is skipped or repeated | [FIXED] in v0.1 |
| Altitude | Held by a P-controller outside the action space (target 1.5 m AGL) | [FIXED] (target value [PROPOSED]) |
| Disturbances | Artificial delay and random action replacement are **off** in v1. Real latency is still measured (C4) | [PROPOSED] |

Step timeline (step k):

| Time | Event |
|---|---|
| t_capture(k) | Image(s) for obs k captured (end of step k−1) |
| t_state(k) | State for obs k read, right after the image; **origin of every label for step k** |
| t_state(k) → t_cmd(k) | Policy inference; the previous command a_{k−1} keeps running. d_k = t_cmd(k) − t_state(k) |
| t_cmd(k) | One command for a_k sent (G from the position at t_state(k)) |
| t_state(k) + Δt − lead | Next capture (lead = running estimate of capture → state read), so that t_state(k+1) = t_state(k) + Δt; if the policy runs past that, the capture starts right after t_cmd (overrun) |

**Time base: sim seconds** for everything a label or replay uses. `t_capture` and `t_state` are
AirSim's sim timestamps. AirSim does not timestamp received commands, so
t_cmd(k) = t_state(k) + (wall time from the state read until the velocity RPC has been sent); with
ClockSpeed 1.0 (M0: sim/wall 0.997–1.000) the conversion error is < 0.1 ms. The step entry time is
logged as `t_step_entry` (entry → send: p50 0.09 ms, max 0.17 ms); server-side receipt is not observable. Wall-clock fields (`tw_*`) are kept
for diagnosis only. Each step logs `t_cmd`, `d_k = t_cmd − t_state` and `cmd_history` (the last 8
commands as [send time − t_state, vx, vy]). d_k includes depth estimation of obs k and policy inference.

### 3.2 Action set

The action space is `Discrete(N)`. Action IDs are stable integers; their meaning never changes after the freeze.

| ID | Name | Command in goal frame G | Status |
|---|---|---|---|
| 0 | LEFT | lateral −v_lat, forward 0 | [FIXED] semantics |
| 1 | STRAIGHT | lateral 0, forward v_fwd | [FIXED] semantics |
| 2 | RIGHT | lateral +v_lat, forward 0 | [FIXED] semantics |
| 3 | YAW_LEFT (candidate) | yaw rate −ω, translation as STRAIGHT | [TBD] |
| 4 | YAW_RIGHT or HOVER (candidate) | yaw rate +ω, or zero velocity | [TBD] |

- Lateral moves are translation, not turning. Only IDs 3–4 change heading. The heading rule (fixed at
  reset, or yaw toward the goal) is [TBD].
- Final N (3 or 5), IDs 3–4, ω and the heading rule are decided by the feasibility test (section 10).
- **F result (2026-10-27, offline, `scripts/feasibility_test.py`, 50 val scenes per density, both forest models):**
  LEFT / STRAIGHT / RIGHT is enough. A privileged oracle reached the goal in 98–100 % of scenes with 0
  collisions; every failure was a timeout of the greedy oracle in a scene that has a safe no-backward
  path only 3–7 % longer than the straight line (checked with a forward/sideways-only planner).
  Visibility with the heading fixed at reset (successful episodes, Duke forest): the trunk that limits a
  sideways move was **outside the camera's horizontal FOV in 21–24 % of decisions at 62°, 4–9 % at
  100°, 3–7 % at 120°**. **Proposed: N = 3, heading fixed at reset, no yaw or hover actions**, provided
  the calibrated Avata FOV is ≥ ~100°; with a narrow FOV, yaw actions (IDs 3–4) are reconsidered.
- **v1 action set: N = 3 (0 LEFT, 1 STRAIGHT, 2 RIGHT), heading fixed at reset.** The calibrated FOV is
  105.8° (≥ 100°), where about 4–9 % of sideways decisions are triggered by a trunk outside the view;
  the 3-frame stack partly covers these. IDs 3–4 stay unused in v1.

### 3.3 Method C prediction horizon

| Item | Definition | Tag |
|---|---|---|
| Hold semantics | A candidate action = **the same action ID held for H steps**, with x_G recomputed every step (what happens if the policy keeps choosing that ID). Labels use the same rule | [PROPOSED] |
| Horizon | **H counts control steps**; nominal span H·Δt. **H = 10** (1.0 s): covers d (~0.02 s) + dead time 0.2 s + stop 0.75 s at kp 0.5 | [PROPOSED] |

Label time semantics (realtime mode):

| Item | Rule | Tag |
|---|---|---|
| Origin | Position and velocity at t_state(k) of the sample | [PROPOSED] |
| Old command | From t_state(k) to t_state(k) + d, the previous command a_{k−1} (with its age) runs; **this motion is part of the label path** | [PROPOSED] |
| Then | Action held for H steps; step j's command is computed from the predicted position at t_state(k) + j·Δt and sent d later | [PROPOSED] |
| d and Δt in labels | Nominal d_nom = 0.02 s (C4 env latency p50 12–17 ms, plus margin for inference), Δt = 0.1 s. Stored in the config (`labels.d_nom_s`), so labels can be recomputed | [PROPOSED] |
| Command expiry inside the horizon | If a command would be older than 0.5 s, the model uses zero velocity (as AirSim does) | [PROPOSED] |
| Step 0 timing | Step 0 uses the sample's actual d_k. Since env v0.2.1 the env paces state reads Δt apart, so step 0 lasts Δt, or d_k + lead if d_k runs past it; later steps use Δt and d_nom (`motion.label_timing`). A latency is never clipped; `predict` rejects d ≥ period | [PROPOSED] |
| Late samples | Δt < d_k ≤ 2 Δt: valid, with the longer step 0 above. d_k > 2 Δt: `label_valid = 0`, reason `latency_overrun` | [PROPOSED] |
| Command history (lag model) | The model applies the command sent dead_s earlier, so it needs commands sent before t_state(k): `cmd_history` covering at least [−(dead_s + 0.5 s), 0]. Before the oldest entry, the oldest entry is assumed. 8 entries (0.8 s) cover dead_s ≤ 0.3 s | [PROPOSED] |

Motion model for labels:

| Model | Status | Rule |
|---|---|---|
| `kin-ideal-v1` | Failed M0 (p95 0.40 m at H = 10) | Velocity = command instantly |
| `kin-lag-v1` | **Used in v1**: τ = 0.25 s, dead = 0.20 s, ε = 0.04 m | Dead time + first-order lag towards the command |

M0 for the v1 setup (kp 0.5, scale 0.25, 0.5 m/s, `runs/sh853/m0_kp0.5_scale0.25/`): `kin-lag-v1`
random-sequence p95 0.035 m at H = 10 and 0.040 m at H = 15 (max 0.048 / 0.061 m); passes the 0.05 m
acceptance. For the default gain (kp 0.2) the fit was τ = 0.8 s, dead = 0.2 s, kept for reference.

- Acceptance (M0): on the policy-like random sequences, p95 of the maximum position error over H
  ≤ 0.5 · m_safe (0.05 m). The first model that passes is used; its p95 error ε is recorded.
- If neither passes, labels are marked `approximate` in the metadata and m_safe must be ≥ ε.
- Changing the model never needs new data: samples store state, actions, timing and full trunk
  geometry, and labels are recomputed offline with the new `motion_model_id`.

## 4. Runtime observation (what policies may use)

`obs` is a dict. Policies may read **only** these keys.

| Key | Type, shape | Content | Tag |
|---|---|---|---|
| `rgb` | uint8 (K, 126, 224, 3) | Forward camera, RGB channel order | [FIXED] (stack [PROPOSED]) |
| `depth_est` | float32 (K, 126, 224) | Depth Anything V2 Small, relative inverse depth, per-frame min–max normalised to [0, 1], **larger = closer** | [FIXED] |
| `goal` | float32 (2,) | [distance to goal (m), bearing to goal relative to current heading (rad)] from ideal GPS | [PROPOSED] |
| `state` | float32 (5,) | [v_x, v_y, v_z body frame (m/s), heading (rad), altitude AGL (m)] | [PROPOSED] |
| `step` | int | Control step index in the episode | [PROPOSED] |
| `t` | float | Sim time stamp (s) of the newest frame | [PROPOSED] |
| `frame_idx` | int (K,) | Step indices of the stacked frames, oldest first | [PROPOSED] |

| Item | Definition | Tag |
|---|---|---|
| Frame stack | K = 3 frames every 5 steps (t, t−5, t−10; oldest first), ~1 s span. Ablation: K = 1. **All modalities (`rgb`, `depth_est`, `depth_gt`) use the same `frame_idx`** | [FIXED] K, stride; shared index [PROPOSED] |
| History at reset | The buffer is filled with the first frame of the episode | [FIXED] |
| Camera | `front_center`, pitch 0. The sim renders a pinhole 256 × 144 image at 110° (Scene and DepthPlanar, `dcc/settings.json`); `afn_benchmark/camera.py` projects both with the same rays to the profile's K at 224 × 126 (RGB bilinear, depth nearest). K = [[84.698, 0, 115.686], [0, 84.408, 60.134], [0, 0, 1]], effective FOV 105.8° × 73.4°. The env refuses to run if the sim settings differ from the profile. Mount (0.25, 0, −0.20) m in `settings.json`, effective (0.0625, 0, −0.05) m after the body scale | [PROPOSED] |
| Camera profile | `configs/camera/avata1_jpg_brown4_rectified_v1.json` = Skye's `runs/ld331/camera_avata_20261027/camera_profile.json` (identical): Avata 1 JPG stills 4000 × 2250, Brown model, RMS 2.08 px (held-out 2.13 px, ≈ 0.12 px at the 224 px input). Real frames: `AvataCamera.from_real` undistorts a full 16:9 frame to the same K. **Status preliminary:** intrinsics from stills; video mode, stabilisation, gimbal pitch and the camera mount were not measured. Real videos must use the same crop and processing as the stills, or be calibrated from video frames | calibrated (preliminary) |
| Image sizes | Raw capture size and model input size are separate config keys; model input stays 224 × 126 | [PROPOSED] |
| Camera jitter | Disabled in v1 (the reference repo uses ±2° in training) | [PROPOSED] |
| Not available at runtime | Absolute position, trunk positions, ground-truth depth, collision state | [PROPOSED] |

**Ground-truth depth reference condition (Q2 only):** with `depth_source: gt`, the env also returns
`depth_gt` float32 (K, 126, 224), AirSim `DepthPlanar` in metres, captured **in the same `simGetImages`
call** as `rgb` and stacked with the same `frame_idx`. Diagnostic only, never presented as deployable.
Collecting GT depth for datasets (section 9.1) does not make it a policy input.

**Recording mode (`perception.record_all: true`, env v0.2):** every step requests `Scene` and
`DepthPlanar` in **one** `simGetImages` call and computes `depth_est` from that same RGB frame. `obs`
still exposes only the policy's modality (`depth_source`); `info["record"]` carries `rgb`, `depth_est`
and `depth_gt` stacks with one shared `frame_idx`, the image time stamp and the depth model/preprocessing
IDs. So one collection run serves all three Q2 conditions; the condition is chosen at training time.

**Image time stamps (erratum E1, 2026-11-01).** Within one `simGetImages` call the `Scene` and `DepthPlanar`
response time stamps are equal or differ by **one simulator tick (≈ 3 ms)** (yx318 pilot 60543500: 81/90 equal,
9/90 one tick apart). Images are captured before the state is read, so `t_capture ≤ t_state` (observed gap
0–6 ms). Consumers check these with **two separate tolerances of 5 ms**: |t_capture − t_capture_gt| ≤ 5 ms and
t_capture ≤ t_state + 5 ms. Equalities of IDs, frame indices and copied state stay exact.

## 5. Privileged information (training, labels and evaluation only)

`reset()` and `step()` return `info["privileged"]`. Policies at runtime must not read it; training code
(critic, labels, experts) and the evaluator may. Existing code that uses `image` / `privileged` keys goes
through an adapter; critic ground truth enters through a training wrapper, never through `Policy.act`.

| Key | Content |
|---|---|
| `trunks` | Every trunk: `tree_id` (stable within a scene), `x`, `y` = **axis position at the flight height** `xy_height_m` (1.5 m AGL, world NED), `radius_m`, `diameter_m`, `tilt_deg`, `tilt_azimuth_rad` (direction it leans towards), `base_x`, `base_y` (axis at the ground), `z_top`, `z_bottom`. Labels, termination and the planner use (x, y): the drone flies at that height and the cross-section of a ≤ 5° trunk is a circle within 0.4 % |
| `fixed_obstacles` | Static map obstacles within region radius + 30 m (`configs/scene_map_blocks.json`): `obstacle_id`, `name`, `x`, `y`, `z`, `scale`, `radius_bound` |
| `bounds` | Polygon the drone must stay in (out_of_bounds otherwise) |
| `coverage` | Polygon in which `trunks` + `fixed_obstacles` are guaranteed complete (= the planting corridor, section 7.1). Reset refuses a scene if any fixed obstacle comes within 5 m of it |
| `pose`, `velocity` | Vehicle world position, heading; world velocity; yaw rate and heading target if turning actions exist |
| `start`, `goal` | World positions |
| `collision` | Physical AirSim event since the last step: `has_collided`, `object_name`, `time_stamp` |
| `scene_id`, `config_hash`, `collision_geometry_id`, `motion_model_id` | Provenance (section 8) |

The list is complete inside `coverage`. A method may truncate it (e.g. the critic's nearest 20 trunks)
only inside its own wrapper and must state the limit in its config; the env, labels and evaluator
always use the full list.

## 6. Geometry and labels

### 6.1 Geometry

| Item | Definition | Kind | Tag |
|---|---|---|---|
| Trunks | Spawned cylinders, radius = DBH / 2, 8 m long, **tilted** by U(0°, 5°) towards a uniform random direction (separate random stream, so positions at the flight height and diameters are unchanged); trunks never touch between ground and top (a trunk that cannot get a free tilt in 20 draws stays vertical: 14 of 67 948 in the v1 cache). Truncated trunk segments, not tree heights. No taper, root flare or branches. Tilt is an **assumption** (no tilt data; the reference repo used ±5°) | design / assumption | [PROPOSED] |
| Asset scale | Derived from `radius_m` and the asset size inside the env; never stored as a forest parameter | — | [PROPOSED] |
| Fixed obstacles | `configs/scene_map_blocks.json`: 172 Blocks objects (simListSceneObjects + pose + scale), radius bound 0.5·hypot(scale_x, scale_y)·1 m. Nearest to the region centre: 76.9 m (clearance); corridors reach at most 45.7 m. Checked by a camera horizon sweep (section 10) | — | [PROPOSED] |

### 6.2 Distances and label types

For a trunk of radius r and a horizontal distance d from the drone centre to the trunk axis, the two
labels use **different radii** and neither implies the other:

| Label | Clearance | Event | Radius source |
|---|---|---|---|
| `physical_overlap` | c_phys = d − r − r_phys | c_phys ≤ 0 | Calibrated sim body (C1): disc of 0.152 m, the maximum over directions |
| `margin_violation` | c_design = d − r − r_design | c_design ≤ m_safe (m_safe = 0.10 m, design, configurable) | Avata design size |

- Tangency counts as an event (≤).
- Paths are checked **continuously**: minimum point-to-segment distance between consecutive dense
  samples (`motion.predict` returns them), not only at step ends.
- **C trains on `margin_violation` by default.** `min_clearance_phys` and `min_clearance_design` are
  stored, so a new m_safe or r_phys re-derives labels without new data.
- Physical AirSim collision events are stored separately; they are not labels for unexecuted actions.
- Dynamic infeasibility (cannot stop in time) is a separate concept, not labelled in v1.

## 7. Episodes

### 7.1 Scene generation: `reset(seed)`

| Item | Definition | Tag |
|---|---|---|
| Determinism | The scene is a pure function of `(scene seed, config)` via `numpy.random.Generator(PCG64(seed))` (`scenes.generate_scene`). val/test scenes are stored as JSON in `scenes/` and always loaded from there, so a numpy update cannot change them; train scenes are generated on the fly | [FIXED] in v0.2 |
| Task profiles | `learn10`: goal 10 m straight ahead (learning start). `formal`: L ~ U(20, 40) m, bearing uniform in [0, 2π). Reported separately, never mixed | [PROPOSED] |
| Start | Spawn point, heading pointing at the goal | [PROPOSED] |
| Planting corridor | Rectangle along start→goal: along-track [−5, L + 5] m, half-width 8 m. Trees only here | [PROPOSED] |
| Bounds | Along-track [−5, L + 5] m, half-width 6 m (2 m inside the corridor so the edge is never empty) | [PROPOSED] |
| Trunk count | N ~ Poisson(ρ · A / 10 000), ρ in stems/ha, A = corridor area (m²). Example: L = 40 m, ρ = 1500 → ~120 trees | [PROPOSED] |
| Spatial model | Complete spatial randomness with non-overlap only (centre distance ≥ r_i + r_j). **No imposed nearest-neighbour bounds.** Labelled "spatial approximation" until stem-map data exist | [FIXED] in v1 |
| Start/goal clearance | No trunk surface within 1.0 m of start or goal | [PROPOSED] |
| Feasibility | Privileged grid A* on trunks inflated by r_design + m_safe must find a path; otherwise resample with a derived seed. Log original seed, derived seed, resample count; report rejection rate per density | [PROPOSED] |
| Task region | Spawn at world (0, −210); every corridor fits in the disc R = 55 m, which has no fixed obstacle (nearest 76.8 m, to re-verify). Requires moving the spawn in `settings` from (0, −170) | [PROPOSED] |

Forest model (`forest` in config): **`duke-summary-v1`**, adopted 2026-10-27 (proposal
`notes/duke_summary_v1_proposal.md`; data `data/forest/`).

| Item | v1 value | Kind | Decided by |
|---|---|---|---|
| Source | Song et al. 2010, Table 2(b): 21 plots near the Blackwood Division, 2005, DBH > 6.4 cm | data | — |
| Excluded plots | 9 and 11 (regenerating stands; the paper excludes them too) | design | Skye |
| Density levels | Tertiles of the 19 plots: sparse 19, 5, 8, 14, 12, 2 (495–806 /ha); medium 10, 13, 17, 20, 16, 18, 21 (905–1203 /ha); dense 6, 7, 4, 15, 1, 3 (1500–2080 /ha). A scene draws one plot of its level; ρ and mean DBH come from that plot | fitted | Skye |
| DBH within a scene | Lognormal truncated to 6.4–80 cm, mean above 6.4 cm = the plot's mean DBH, **CV 0.4** | assumption (configurable) | Skye |
| Positions | Uniform random (CSR), no overlap | assumption: no stem maps | Shuai (Skye informed) |
| Tilt | U(0°, 5°), lean direction uniform; no touching trunks | assumption: no tilt data | Skye (suggestion), Shuai |

Report label: "Duke Forest summary-statistics model (Song et al. 2010, 19 plots); within-plot DBH spread,
stem positions and trunk tilt assumed". Tree-level data requested from the Duke Forest office would give a v2
forest model and a new scene cache; v1 results stay valid as v1. The placeholder model
(`placeholder-csr-v1`: 400 / 800 / 1500 /ha, diameter U(0.25, 0.40) m) is retired; its trunks were too thick.

Scene cache statistics (val + test, 200 scenes per row; `scenes/stats.json`, regenerated 2026-10-27):

| Profile | Density | Trees mean (min–max) | DBH p10–p90 (cm) | Resampled scenes | Placement failures | Planner path / L, max |
|---|---|---|---|---|---|---|
| learn10 | sparse | 20 (7–38) | 14–41 | 0 | 0 | 1.050 |
| learn10 | medium | 35 (18–51) | 12–34 | 0 | 0 | 1.050 |
| learn10 | dense | 59 (33–86) | 10–27 | 0 | 0 | 1.050 |
| formal | sparse | 40 (20–70) | 14–39 | 0 | 0 | 1.024 |
| formal | medium | 68 (35–100) | 12–34 | 0 | 0 | 1.036 |
| formal | dense | 119 (55–178) | 10–27 | 0 | 0 | 1.032 |

Every scene is feasible at the first draw and the privileged planner's path is at most 5 % longer than the
straight line: for an Avata-sized drone the difficulty is perception and reaction (trunks down to ~10 cm),
not geometry.

### 7.2 Termination

| Reason | Condition | Gymnasium | Counts as |
|---|---|---|---|
| `collision_tree` | c_design ≤ 0 to any trunk (virtual Avata, swept between steps), **or** AirSim collision with a trunk actor | terminated | failure |
| `collision_other` | AirSim collision with ground or any other object | terminated | failure |
| `out_of_bounds` | Outside the bounds (section 7.1) | terminated | failure (separate from collision) |
| `success` | Horizontal distance to goal ≤ 0.5 m | terminated | success |
| `timeout` | Steps ≥ T_max = ceil(3 · L / (v_fwd · Δt)) (task budget, not a physical value) | truncated | failure |

- Check order within a step: collision → out_of_bounds → success → timeout. Collision and success in the
  same step count as collision.
- Collisions log `collision_source`: `geometric`, `physical` or `both`.
- Rewards are method-specific and not part of this contract.

### 7.3 Label validity at boundaries and early ends

Predicted rollouts are geometric: they pass through trunks and **never stop at an overlap**, so one
label's event never cuts the other label's horizon. Each of the two labels is decided **on its own**:

| Case (first one that applies, checked along the path) | That label |
|---|---|
| Its own event occurs before the path is cut | 1, valid |
| Path covers all H steps inside `coverage` and the bounds without its event | 0, valid |
| Path reaches the success radius first | Rollout stops there: 0, valid; `reaches_goal = 1` |
| Path leaves `coverage` or the bounds first | Invalid, reason `out_of_region` (never "safe") |
| Episode timeout falls inside the horizon | Invalid, reason `truncated` |
| Turning action without a yaw model | Invalid, reason `no_motion_model` |
| Actual d_k > 2 Δt | Invalid, reason `latency_overrun` |

So a sample can have a valid `margin_violation = 1` and an invalid `physical_overlap` (the path left
the region before reaching the body radius). Invalid labels are excluded from training and metrics,
never counted as negatives.

Executed-path labels (the action actually taken, checked against the logged trajectory) follow the
same rules; a real collision, out-of-bounds or timeout before H cuts the path.

Edge cases:

| Case | Rule |
|---|---|
| A label's event and a cut (success, leaving the region, truncation) at the same path sample | The event wins: label 1, valid (same priority as termination, section 7.2) |
| No label event; success and a cut at the same sample | **success > timeout**: reaching the goal on the last step counts as success (label 0, valid, `reaches_goal = 1`), as in the env (7.2: timeout only if not terminated). Success vs out_of_bounds cannot coincide in scene-ID episodes: the 0.5 m success disc lies ≥ 4.5 m inside the bounds; if it ever happens (explicit check scenes), out_of_bounds wins, as in 7.2 |
| Origin already inside the success radius | Terminal state: no labels; sample excluded, reason `terminal_state` |
| Origin already in a label's event (c ≤ threshold at t_state) | Label 1, valid, flag `event_at_origin` = 1 (unavoidable; trainers may drop or weight these) |
| Frame history after reset | Valid; first frame repeated (section 4); `history_padded` = number of repeated frames |
| Command history after reset | Starts with the zero (hover) command the env sends at reset, already expired; valid |

### 7.4 Episode summary

`info["episode"]` at termination: `reason`, `collision_source`, `steps`, `sim_time_s`, `path_length_m`,
`straight_line_m`, `min_clearance_m` (body clearance c), `n_overrun`, `latency_ms_p50/p95`, `scene_id`,
`config_hash`.

## 8. Configuration, seeds and provenance

| Item | Definition | Tag |
|---|---|---|
| Config file | One YAML per task version (`configs/task_v1.yaml`): every value in sections 2–7 | [PROPOSED] |
| Config hash | SHA-256 of the canonical (sorted-key, compact) JSON of the parsed YAML after overrides; written into every dataset shard, checkpoint and evaluation file | [FIXED] in v0.1 |
| Scene ID | `v1/<profile>/<density>/<split>/<index>` | [PROPOSED] |
| Scene seed | First 8 bytes of SHA-256(scene ID) as an unsigned little-endian integer; resample k uses SHA-256(scene ID + "#k"). Seeds are namespaced by task version, so old integer seeds (e.g. Skye's validation 1 000 000–1 000 019) never collide | [PROPOSED] |
| Splits | `train`: any index. `val`: 0–99 per profile and density. **`test`: 0–99 per profile and density, never used in training or tuning** | [FIXED] in v0.2 |

Metadata in every run, dataset and evaluation file (config or run log, never actor input):

| Group | Fields |
|---|---|
| Vehicle | `vehicle_model`, `vehicle_version`, `collision_geometry_id`, `calibration_id`, `r_design`, `r_phys` |
| Camera and perception | `camera_intrinsics`, `fov`, `mount`, `raw_size`, `input_size`, `camera_version`, `depth_model_id`, `depth_preproc_version`, `stack_K`, `stack_stride`, actual history span (s) |
| Control | `control_mode`, `motion_model_id`, measured latency distribution |
| Forest | `forest_model`, `forest_source_id`, survey year, stand, DBH threshold, area basis, fit version |
| Scene | `scene_id`, original seed, derived seed, `resample_count`, `conditioning_flags` (e.g. feasibility-filtered) |
| Assets | `config_hash`, simulator build and map version, data/model checksums |

## 9. Python API

```python
from afn_benchmark.env import ForestNavEnv          # the single shared environment

env = ForestNavEnv(config="configs/task_v1.yaml", profile="formal", density="medium")
obs, info = env.reset(options={"scene_id": "v1/formal/medium/test/0"})   # info["privileged"], info["camera"]
# checks only: env.reset(options={"goal_world": (x, y), "trunks": [dict(x=, y=, radius_m=)], "heading_rad": h})
obs, reward, terminated, truncated, info = env.step(action_id)  # Gymnasium API; reward = 0 unless a method wraps it

class Policy:                                          # what every method implements for evaluation
    def reset(self) -> None: ...
    def act(self, obs: dict) -> int: ...               # must not read info["privileged"]
```

### 9.2 Evaluation

| Item | Rule |
|---|---|
| Formal evaluation set | `test` split, profile `formal`, indices 0–99 per density (300 episodes); `learn10` optional and reported separately |
| Runner | `scripts/evaluate.py --policy module:Class --method NAME --out DIR` inside `dcc/run_env.sbatch`. The class is built as `Class(env=env, **kwargs)`; only `obs` reaches `act`. Episodes are appended to `episodes.csv` and flushed; a resubmitted job skips scenes already done |
| Per-episode fields | method, scene ID, reason, success, collision (+ source), steps, sim time, straight-line and path length, time ratio, path efficiency, min clearance (c_design), overruns, act latency mean / p95, trunk count, config hash, env version |
| Metrics | success rate with 95 % Wilson interval (primary); collision, timeout and out-of-bounds rates; time ratio = steps · Δt / (L / v_fwd) and path efficiency = L / path length, on successful episodes; min clearance p5 / median; act latency p95 |
| Comparing methods | Same scenes for every method, so differences are tested **paired**: exact McNemar on per-scene success (`scripts/compare_methods.py`). Results with different config hashes are never pooled |
| Reference policies | `StraightPolicy` (always STRAIGHT, lower bound) and `OraclePolicy` (**privileged**: trunk list + motion model; upper reference, never reported as a method) |

### 9.1 Method C dataset record

One sample per visited state, in `.npz` shards, split **by scene**, never by sample:

| Field | Shape / type | Note |
|---|---|---|
| `episode_id`, `scene_id`, `step` | str, str, int | |
| `frame_idx` | int (K,) | Shared by all image modalities |
| `t_rgb`, `t_depth_gt`, `t_state` | float (K,), (K,), scalar | Sim time stamps |
| `rgb`, `depth_est`, `depth_gt` | (K, 126, 224, 3), (K, 126, 224), (K, 126, 224) | **All three saved**, so the 3 perception conditions use the same samples |
| `goal`, `state` | (2,), (5,) | As in section 4 |
| `action_ids` | int (N,) | Order of the per-action arrays below |
| `physical_overlap`, `margin_violation` | int8 (N,) | Section 6.2 |
| `min_clearance_phys`, `min_clearance_design` | float32 (N,) | Along each predicted path |
| `valid_phys`, `valid_margin` | int8 (N,) | Per label, section 7.3 |
| `invalid_reason_phys`, `invalid_reason_margin` | str (N,) | Empty when valid |
| `reaches_goal` | int8 (N,) | |
| `cmd_history`, `d_k` | float32 (8, 3) [send time − t_state, vx, vy], float | Needed to recompute labels (section 3.3) |
| `event_at_origin_phys`, `event_at_origin_margin`, `history_padded` | int8, int8, int8 | Section 7.3 edge cases |
| `frame_padded`, `frame_empty_rgb`, `frame_empty_gt` | int8 (K,) each | Per stacked frame: copy made at reset; sim returned an empty image and the previous one was reused (`depth_est` of an `empty_rgb` frame comes from the reused RGB). From `info["record"]["frame_flags"]` |
| `config_hash`, `motion_model_id`, `collision_geometry_id` | str | |

## 10. Calibration and freeze checklist

| # | Check | Output | Owner | Status |
|---|---|---|---|---|
| M0 | SimpleFlight motion check: scripted step / switch / stop / policy-like sequences in the empty area; replay with `kin-ideal-v1` and fitted `kin-lag-v1` (`scripts/motion_check.py`, `analyze_motion.py`) | Model choice, ε, rise and stop times | Shuai | Done: default gain (59059301/02), gains 0.2–2.0 (59061467–70), v1 setup kp 0.5 + scale 0.25 (59062663) |
| C4 | Timing, from the same runs | Period, d, overrun and depth-time distributions per GPU type | Shuai | Done: period p50 0.100 s, d_k p50 12–17 ms |
| C1 | Collision radius: one trunk, 8 approach directions × 2 headings × 2 reps (`scripts/collision_calib.py`) | r_phys per direction, conservative bound | Shuai | Done: scale 0.25 → 0.126 / 0.152 m (59062661); passthrough not usable (59061466) |
| C2-lite | Camera from Avata calibration → intrinsics, distortion, effective FOV → sim render + projection | Camera profile, projection check | Skye (calibration), Shuai (integration) | Calibration done 10-27 (stills); integrated in 0.3.0; sim check 60222473 pending |
| C5 | Frames: non-zero spawn, non-zero heading, known ground points | Offset and AGL checks pass | Shuai | v0.2 |
| C6 | Capacity: tree pool, FPS and step time at dense ρ, longest corridor | Throughput; confirm no trunk outside `privileged` | Shuai | v0.2 |
| F | Action feasibility: privileged planner × candidate sets × 3 densities × 50 val scenes. **Plus camera visibility**: share of trunks hit by planned moves that were outside the camera FOV at decision time | Choose N, IDs 3–4, heading rule | Shuai | Done offline 10-27: N = 3 proposed (section 3.2), final with the camera FOV |
| H | Label sanity: H covers latency + stopping response; labels match executed rollouts | H value | Method C owner | After M0 |
| D | Enter Song et al. Table 2(b) values → `duke-summary-v1` | ρ and DBH per level | Skye | Done 10-27 (section 7.1) |

Schedule to formal data (each step gets a WORKLOG entry and, when values change, a config hash bump):

| Date | Deliverable | Unblocks |
|---|---|---|
| 10-24 (delivered 10-22) | **env v0.2**: scenes from scene ID (seed derivation, splits), corridor forest, bounds, `coverage` polygon, fixed obstacles exported and checked, recording mode with all three modalities. **Semantics freeze (v1-frozen)** | C label/collection code against the real interface |
| 10-27 (planned 10-25) | F: feasibility + camera-visibility test → N = 3, heading fixed | Action space for A and C |
| 10-27 (planned 10-26) | Evaluator, metrics, reference policies; camera profile integrated (env 0.3.0) | Unified evaluation |
| 10-27 (done) | Camera check + evaluator test passed → **v1-frozen** | — |
| 10-28 / 10-29 | **Formal collection and training start** (A: Skye, C: Sheron) | A/C formal runs |

Data collected before the frozen config is pilot data and is never mixed into formal results.

## 11. Open decisions

| Item | Options | Owner | Input |
|---|---|---|---|
| Speeds | 0.5 / 0.5 m/s (proposed) or other | Team | C3 later; feasibility test |
| m_safe | 0.10 m (proposed) or 0.20 m; data stay valid either way (labels re-derived from `min_clearance`) | Team | — |
| Prediction horizon H | 10 steps proposed; confirm with the label sanity check | Method C owner | Labels vs executed rollouts |
| Success radius | 0.5 m (proposed) or 1.5 m | Team | — |
| Real-video camera settings | Same crop/processing as the calibration stills, or a video-frame calibration | Skye | Recording settings, gimbal pitch (needed for real-video tests, not for sim training) |

## 12. Later versions (not in v1)

| Item | Needs |
|---|---|
| `lockstep` control mode | Pause/resume around inference; separate result tables |
| Avata camera intrinsics, distortion, extrinsics, effective FOV (C2) | Real Avata images with a calibration board |
| Dynamics, braking and latency matched to Avata (C3) | Real flight logs; stop margin v·τ + v²/(2·a_brake) along the motion direction only |
| Avata body and collision asset in Unreal | UE editor build |
| Real DBH distribution, stem-map spatial model, joint density–DBH (F1–F7) | Stem or plot data with coordinates |
| Delay / action-replacement robustness test | v1 baseline results |
| End-plane success criterion ("fly through L metres") | New task version |

## 13. References

- Skye, Avata + Duke Forest diff and calibration checklist (C1–C6, F1–F7):
  `projects/ue_airsim_drone_rl/runs/ld331/project_summary_20261018/AVATA-DUKE-FOREST-CONTRACT-DIFF-zh.txt`
- Sheron, review of label types, timing, C record, privileged data, boundary labels, temporal
  alignment and the camera visibility check (team chat, 2026-10-18); second review of the motion
  check, label time semantics, v1 body, per-label rules and implementation status (2026-10-20).
- DJI Avata specs: https://www.dji.com/support/product/avata
- Song et al. (2010), Table 2(b), Duke Forest: https://research.fs.usda.gov/download/treesearch/38701.pdf

## Change process

After the freeze, any change bumps the version (v1 → v2), updates the YAML and its hash, gets a
`WORKLOG.md` entry, and names which datasets, checkpoints and results it invalidates. A correction of the
text, or of the job startup scripts, that does not change the env, the config or recorded data is a
**v1 erratum** (listed below, config hash unchanged; `releases/v1_manifest.json` records the new file hashes).

| Erratum | Date | Correction | Effect |
|---|---|---|---|
| E1 | 2026-11-01 | Scene / DepthPlanar time stamps from one call may differ by one tick (≈ 3 ms); tolerances 5 ms for RGB vs GT and image vs state (section 4). Raised by yx318 | Text only; env and data unchanged |
| E2 | 2026-11-01 | `shared/scripts/start_blocks.sh`: one Unreal startup at a time per node (lock from launch to the end of the health check), after simultaneous starts failed (yx318 array 60860559). sha256 c6d96eaf… → d2c8ac90… | Job startup only; env, config, scenes and recorded data unchanged |

Experiments that are already running keep their old config; the current 10 m / 20 m runs stay as a
pre-v1 baseline.
