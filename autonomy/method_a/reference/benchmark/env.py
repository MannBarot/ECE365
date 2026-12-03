"""ForestNavEnv v0.2: the shared AFN benchmark environment (contract v1-draft-5).

reset(options={"scene_id": "v1/<profile>/<density>/<split>/<index>"}) builds a seeded corridor forest
(afn_benchmark/scenes.py; val/test scenes come from the scene cache). Explicit scenes for checks are
still possible with options goal_world / trunks / heading_rad (then coverage is None).
With perception.record_all, every step also captures rgb + depth_gt and computes depth_est
(info["record"], one shared frame_idx).

Time base (contract section 3.1): sim seconds. Images and states carry AirSim sim timestamps;
AirSim does not timestamp received commands, so t_cmd(k) = t_state(k) + (wall time from the
state read until the velocity RPC has been sent). The step entry time is logged too (entry->send
p50 0.09 ms, max 0.17 ms in M0). ClockSpeed is 1.0 (M0 measured sim/wall 0.997-1.000).

Step timeline (contract section 3.1), for step k:
  obs k is captured at the end of step k-1: image (t_capture), then state (t_state).
  step(a_k) is called at t_cmd. Between t_state and t_cmd the previous command keeps running.
  The env builds the goal frame from the position at t_state, sends ONE velocity command
  (expires after cmd_expiry_s), then starts the next capture so that the next state read lands at
  t_state(k) + dt (if the policy took longer, immediately: an overrun).
"""

import collections
import json
import math
import os
import time

import cosysairsim as airsim
import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .camera import AvataCamera
from .config import load_config  # noqa: F401  (re-exported)
from .motion import command_velocity, label_timing  # noqa: F401  (label_timing re-exported)
from .scenes import load_or_generate, to_local

CYL_ASSET = "Cylinder"          # Blocks basic shape: 1 m diameter, 1 m tall, pivot at centre
CYL_BASE_DIAM_M = 1.0
CYL_BASE_H_M = 1.0
TRUNK_PREFIX = "AFNBTrunk_"
HIDE_POSE = airsim.Pose(airsim.Vector3r(0, 0, 500), airsim.Quaternionr(0, 0, 0, 1))


def _yaw_from_quat(q):
    return math.atan2(2.0 * (q.w_val * q.z_val + q.x_val * q.y_val),
                      1.0 - 2.0 * (q.y_val ** 2 + q.z_val ** 2))


def _seg_point_dist(a, b, p):
    """Distance from point p to segment ab (2D)."""
    ab = b - a
    L2 = float(ab @ ab)
    s = 0.0 if L2 < 1e-12 else min(1.0, max(0.0, float((p - a) @ ab) / L2))
    return float(np.linalg.norm(a + s * ab - p))


class ForestNavEnv(gym.Env):
    _depth = None   # Depth Anything model, shared by env instances in one process

    def __init__(self, config="configs/task_v1.yaml", profile="formal", density=None,
                 port=None, vehicle="Drone1", overrides=None):
        super().__init__()
        self.cfg = load_config(config, overrides)
        self.profile, self.density, self.vehicle = profile, density, vehicle
        c = self.cfg
        self.dt = float(c["control"]["dt_s"])
        self.expiry = float(c["control"]["cmd_expiry_s"])
        self.v_fwd = float(c["speeds"]["v_fwd_mps"])
        self.v_lat = float(c["speeds"]["v_lat_mps"])
        self.actions = {int(k): v for k, v in c["actions"].items()}
        self.r_design = float(c["vehicle"]["r_design_m"])
        self.K = int(c["perception"]["stack_K"])
        self.stride = int(c["perception"]["stack_stride"])
        self.depth_source = c["perception"]["depth_source"]
        self.record_all = bool(c["perception"].get("record_all", False))
        self.in_w, self.in_h = c["camera"]["input_size"]
        self.root = os.path.dirname(os.path.dirname(os.path.abspath(config)))   # project dir (configs/..)
        self.fixed_obstacles = self._load_fixed_obstacles()

        port = int(port or os.environ.get("AIRSIM_PORT", 41451))
        self.client = airsim.MultirotorClient(port=port, timeout_value=120)
        self.client.confirmConnection()
        self.client.reset()
        time.sleep(0.5)
        g = self.client.simGetObjectPose("Ground").position
        self.ground_z = 0.0 if np.isnan(g.z_val) else g.z_val
        self.offset = self._measure_offset()

        cam = c["camera"]["name"]
        self.camera = None
        if c["camera"].get("profile"):        # calibrated camera: render raw, project to the profile's K
            self.camera = AvataCamera(os.path.join(self.root, c["camera"]["profile"]))
            self._check_camera(cam)
        self._img_req = [airsim.ImageRequest(cam, airsim.ImageType.Scene, False, False)]
        self._want_gt = self.depth_source == "gt" or self.record_all
        self._want_est = self.depth_source == "est" or self.record_all
        if self._want_gt:   # same simGetImages call as the RGB frame
            self._img_req.append(airsim.ImageRequest(cam, airsim.ImageType.DepthPlanar, True, False))
        if self._want_est:
            self._load_depth_model()

        self.action_space = spaces.Discrete(len(self.actions))
        K, H, W = self.K, self.in_h, self.in_w
        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(0, 255, (K, H, W, 3), np.uint8),
            "depth_est": spaces.Box(0.0, 1.0, (K, H, W), np.float32),
            "goal": spaces.Box(-np.inf, np.inf, (2,), np.float32),
            "state": spaces.Box(-np.inf, np.inf, (5,), np.float32),
        })
        self._trunk_actors = []
        self._state_lead = 0.02    # running estimate of capture start -> state read (s), for pacing

    def _check_camera(self, cam):
        """The running sim must render what the profile expects (size, FOV) for Scene and DepthPlanar."""
        sim = self.camera.profile["simulator"]
        c = self.cfg["camera"]
        if list(c["raw_size"]) != list(sim["raw_size"]) or abs(c["fov_deg"] - sim["fov_deg"]) > 1e-6 \
                or list(c["input_size"]) != list(self.camera.size):
            raise ValueError("configs camera raw_size / fov_deg / input_size do not match the camera profile")
        settings = json.loads(self.client.getSettingsString())
        caps = {s["ImageType"]: s for s in settings["Vehicles"][self.vehicle]["Cameras"][cam]["CaptureSettings"]}
        for kind in (0, 1):
            s = caps.get(kind)
            if s is None or [s["Width"], s["Height"]] != list(sim["raw_size"]) or abs(s["FOV_Degrees"] - sim["fov_deg"]) > 1e-6:
                raise ValueError(f"sim settings ImageType {kind} is not {sim['raw_size']} at {sim['fov_deg']} deg: "
                                 f"launch Blocks with dcc/settings.json")

    def _load_fixed_obstacles(self):
        """Static map obstacles within the region radius + 30 m (configs/scene_map_blocks.json)."""
        p = os.path.join(self.root, self.cfg["task"]["fixed_obstacles"])
        with open(p) as f:
            objs = json.load(f)["objects"]
        reach = self.cfg["task"]["region_radius_m"] + 30.0
        return [o for o in objs if o["dist_from_region_center"] - o["radius_bound"] <= reach]

    def _measure_offset(self, tries=20):
        """World minus spawn-relative position of the vehicle (kinematics are spawn-relative, object
        poses are world NED). Read only once the vehicle is still: two readings 0.1 s apart must agree
        within 1 cm (a reading during the drop after spawn gave a 1.06 m z error)."""
        prev = None
        for _ in range(tries):
            world = self.client.simGetObjectPose(self.vehicle).position
            k = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated
            off = np.array([world.x_val - k.position.x_val, world.y_val - k.position.y_val,
                            world.z_val - k.position.z_val])
            still = np.linalg.norm([k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val]) < 0.02
            if not np.isnan(off).any() and still and prev is not None and np.abs(off - prev).max() < 0.01:
                return off
            prev = off
            time.sleep(0.1)
        raise RuntimeError(f"spawn offset did not settle (last {prev})")

    # ── perception ────────────────────────────────────────────────────────────
    def _load_depth_model(self):
        if ForestNavEnv._depth is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        mid = self.cfg["perception"]["depth_model_id"]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        proc = AutoImageProcessor.from_pretrained(mid)
        model = AutoModelForDepthEstimation.from_pretrained(mid).to(device=dev, dtype=dtype).eval()
        probe = proc(images=np.zeros((self.in_h, self.in_w, 3), np.uint8), return_tensors="pt")
        ForestNavEnv._depth = dict(
            torch=torch, model=model, dev=dev, dtype=dtype, hw=tuple(probe["pixel_values"].shape[-2:]),
            mean=torch.tensor(proc.image_mean, device=dev).view(1, 3, 1, 1),
            std=torch.tensor(proc.image_std, device=dev).view(1, 3, 1, 1))
        for _ in range(3):   # warm-up: the first CUDA inference takes 1-8 s
            self._estimate_depth(np.zeros((self.in_h, self.in_w, 3), np.uint8))

    def _estimate_depth(self, rgb):
        d = ForestNavEnv._depth
        torch, F = d["torch"], d["torch"].nn.functional
        x = torch.from_numpy(rgb).to(d["dev"]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        x = F.interpolate(x, size=d["hw"], mode="bicubic", align_corners=False)
        x = ((x - d["mean"]) / d["std"]).to(d["dtype"])
        with torch.no_grad():
            pred = d["model"](pixel_values=x).predicted_depth
            pred = F.interpolate(pred.unsqueeze(1), size=(self.in_h, self.in_w), mode="bilinear",
                                 align_corners=False).squeeze().float().cpu().numpy()
        lo, hi = pred.min(), pred.max()
        return np.clip((pred - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)   # larger = closer

    # ── sim I/O ───────────────────────────────────────────────────────────────
    def _observe(self):
        """Capture image(s), then state and collision. Returns the raw sample dict."""
        tw0 = time.perf_counter()
        resp = self.client.simGetImages(self._img_req, vehicle_name=self.vehicle)
        tw_cap = time.perf_counter()
        st = self.client.getMultirotorState(vehicle_name=self.vehicle)
        tw_state = time.perf_counter()
        col = self.client.simGetCollisionInfo(vehicle_name=self.vehicle)

        r = resp[0]
        img = np.frombuffer(r.image_data_uint8, np.uint8)
        if r.height == 0 or img.size == 0:
            rgb = self._last_rgb.copy() if getattr(self, "_last_rgb", None) is not None \
                else np.zeros((self.in_h, self.in_w, 3), np.uint8)
            empty = True
        else:
            img = img.reshape(r.height, r.width, -1)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
            if self.camera is not None:
                rgb = self.camera.from_sim(rgb)            # pinhole render -> calibrated K, input size
            else:
                rgb = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
            empty = False
        self._last_rgb = rgb
        depth_gt, empty_gt = None, False
        if self._want_gt:
            g = resp[1]
            if g.height == 0 or len(g.image_data_float) == 0:   # reuse the previous depth, flagged
                empty_gt = True
                depth_gt = self._last_gt.copy() if getattr(self, "_last_gt", None) is not None \
                    else np.zeros((self.in_h, self.in_w), np.float32)
            else:
                depth_gt = np.array(g.image_data_float, np.float32).reshape(g.height, g.width)
                if self.camera is not None:                # same rays as the RGB frame, nearest neighbour
                    depth_gt = self.camera.from_sim(depth_gt, depth=True)
                else:
                    depth_gt = cv2.resize(depth_gt, (self.in_w, self.in_h), interpolation=cv2.INTER_NEAREST)
            self._last_gt = depth_gt
        t_inf = 0.0
        depth_est = None
        if self._want_est:
            t0 = time.perf_counter()
            depth_est = self._estimate_depth(rgb)
            t_inf = time.perf_counter() - t0

        k = st.kinematics_estimated
        pos = np.array([k.position.x_val, k.position.y_val, k.position.z_val]) + self.offset
        vel = np.array([k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val])
        tw_end = time.perf_counter()
        return dict(rgb=rgb, depth_est=depth_est, depth_gt=depth_gt, empty_frame=empty, empty_gt=empty_gt,
                    pos=pos, vel=vel, yaw=_yaw_from_quat(k.orientation),
                    t_capture=r.time_stamp * 1e-9, t_state=st.timestamp * 1e-9,
                    t_capture_gt=resp[1].time_stamp * 1e-9 if self._want_gt else None,
                    tw_capture_start=tw0, tw_capture=tw_cap, tw_state=tw_state, tw_obs_end=tw_end,
                    depth_ms=t_inf * 1000.0, collision=col)

    def _push(self, s):
        """Append a sample to the frame history (filled with the first frame at reset)."""
        n = (self.K - 1) * self.stride + 1
        if self.step_count == 0:
            self._hist = [(0, s)] * n
        else:
            self._hist = self._hist[1:] + [(self.step_count, s)]
        self._cur = s

    def _obs(self):
        picks = [self._hist[i * self.stride] for i in range(self.K)]   # oldest first
        s = self._cur
        dx, dy = self.goal[0] - s["pos"][0], self.goal[1] - s["pos"][1]
        bearing = (math.atan2(dy, dx) - s["yaw"] + math.pi) % (2 * math.pi) - math.pi
        c, sn = math.cos(s["yaw"]), math.sin(s["yaw"])
        vb = np.array([c * s["vel"][0] + sn * s["vel"][1], -sn * s["vel"][0] + c * s["vel"][1], s["vel"][2]])
        obs = {
            "rgb": np.stack([p["rgb"] for _, p in picks]),
            "goal": np.array([math.hypot(dx, dy), bearing], np.float32),
            "state": np.array([vb[0], vb[1], vb[2], s["yaw"], self.ground_z - s["pos"][2]], np.float32),
            "step": self.step_count,
            "t": s["t_capture"],
            "frame_idx": np.array([i for i, _ in picks], np.int64),
        }
        if self.depth_source == "est":
            obs["depth_est"] = np.stack([p["depth_est"] for _, p in picks])
        if self.depth_source == "gt":
            obs["depth_gt"] = np.stack([p["depth_gt"] for _, p in picks])
        return obs

    def _record(self):
        """All three modalities for datasets (recording mode); never part of obs."""
        picks = [self._hist[i * self.stride] for i in range(self.K)]
        idx = np.array([i for i, _ in picks], np.int64)
        seen = set()
        padded = []
        for i in idx.tolist():          # a repeated index is a copy of an earlier frame (reset padding)
            padded.append(i in seen)
            seen.add(i)
        return {
            "frame_idx": idx,
            "history_padded": int(sum(padded)),
            # per frame: padded = copy made at reset; empty_rgb / empty_gt = the sim returned an empty image
            # and the previous one was reused (depth_est of an empty_rgb frame is computed from that reused RGB)
            "frame_flags": {
                "padded": np.array(padded),
                "empty_rgb": np.array([p["empty_frame"] for _, p in picks]),
                "empty_gt": np.array([p["empty_gt"] for _, p in picks]),
            },
            "t_capture": np.array([p["t_capture"] for _, p in picks]),
            "t_capture_gt": np.array([p["t_capture_gt"] for _, p in picks]),
            "rgb": np.stack([p["rgb"] for _, p in picks]),
            "depth_est": np.stack([p["depth_est"] for _, p in picks]),
            "depth_gt": np.stack([p["depth_gt"] for _, p in picks]),
            "depth_model_id": self.cfg["perception"]["depth_model_id"],
            "depth_preproc_version": self.cfg["perception"]["depth_preproc_version"],
        }

    def label_origin(self):
        """Inputs a label rollout needs at the current sample (contract 3.3): origin state at
        t_state, command history relative to t_state, goal and nominal timing."""
        s, lb = self._cur, self.cfg["labels"]
        return dict(p0=s["pos"][:2].copy(), v0=s["vel"][:2].copy(), t_state=s["t_state"], goal=self.goal.copy(),
                    cmd_history=[(tc - s["t_state"], (vx, vy)) for tc, vx, vy in self.cmd_sent],
                    speeds=(self.v_fwd, self.v_lat), dt=self.dt, d_nom=lb["d_nom_s"],
                    model=lb["motion_model_id"], tau_s=lb["tau_s"], dead_s=lb["dead_s"],
                    horizon=lb["horizon_steps"], cmd_expiry_s=self.expiry)

    def _place_trunks(self, trunks):
        """Show one cylinder per trunk dict, hide the rest of the pool. (x, y) is the axis at the flight height
        (xy_height_m, default the altitude target); optional tilt_deg / tilt_azimuth_rad lean the trunk
        (azimuth = world NED direction it leans towards), pivoting so the axis still passes through (x, y)."""
        existing = set(self.client.simListSceneObjects(TRUNK_PREFIX + ".*"))
        self._trunk_actors = [a for a in self._trunk_actors if a in existing]
        while len(self._trunk_actors) < len(trunks):
            name = f"{TRUNK_PREFIX}{len(self._trunk_actors)}"
            if name not in existing:
                name = self.client.simSpawnObject(name, CYL_ASSET, HIDE_POSE,
                                                  airsim.Vector3r(1, 1, 1), physics_enabled=False)
            self._trunk_actors.append(name)
        h = float(self.cfg["forest"]["trunk_height_m"])
        h_ref_default = float(self.cfg["control"]["altitude_agl_m"])
        placed = []
        for i, name in enumerate(self._trunk_actors):
            if i < len(trunks):
                t = trunks[i]
                th = math.radians(t.get("tilt_deg", 0.0))
                phi = t.get("tilt_azimuth_rad", 0.0)
                h_ref = t.get("xy_height_m", h_ref_default)
                u = np.array([math.cos(phi), math.sin(phi)])
                base = np.array([t["x"], t["y"]]) - h_ref * math.tan(th) * u
                centre = base + 0.5 * h * math.sin(th) * u                   # cylinder pivot = its centre
                # rotate the cylinder axis (NED up = (0, 0, -1)) by th about (sin phi, -cos phi, 0): leans towards u
                q = airsim.Quaternionr(math.sin(phi) * math.sin(th / 2), -math.cos(phi) * math.sin(th / 2), 0.0,
                                       math.cos(th / 2))
                s = 2.0 * t["radius_m"] / CYL_BASE_DIAM_M
                self.client.simSetObjectScale(name, airsim.Vector3r(s, s, h / CYL_BASE_H_M))
                self.client.simSetObjectPose(name, airsim.Pose(
                    airsim.Vector3r(float(centre[0]), float(centre[1]), self.ground_z - 0.5 * h * math.cos(th)), q),
                    teleport=True)
                placed.append(dict(t, tree_id=t.get("tree_id", i), actor=name, diameter_m=2.0 * t["radius_m"],
                                   base_x=float(base[0]), base_y=float(base[1]), xy_height_m=h_ref,
                                   z_top=self.ground_z - h * math.cos(th), z_bottom=self.ground_z))
            else:
                self.client.simSetObjectPose(name, HIDE_POSE, teleport=True)
        self.trunks = placed

    # ── Gymnasium API ─────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        """options: scene_id (formal use), or for checks goal_world (x, y), heading_rad (default:
        toward the goal), trunks [list of dict(x, y, radius_m, tree_id?)]. The start is the spawn."""
        super().reset(seed=seed)
        options = dict(options or {})
        self.scene = None
        if options.get("scene_id") is not None:
            self.scene = load_or_generate(self.cfg, self.root, options["scene_id"])
            options["goal_world"] = self.scene["goal"]
            options["trunks"] = self.scene["trunks"]
            self._check_scene(self.scene)
        c = self.cfg["control"]
        try:
            self.client.cancelLastTask(vehicle_name=self.vehicle)   # avoids the reset deadlock
        except Exception:
            pass
        time.sleep(0.6)
        self.client.reset()
        time.sleep(0.5)
        scale = self.cfg["vehicle"].get("body_scale")
        if scale:
            self.client.simSetObjectScale(self.vehicle, airsim.Vector3r(scale, scale, scale))
            time.sleep(0.3)
        off = self._measure_offset()
        if np.abs(off[:2] - self.offset[:2]).max() > 0.05:
            raise RuntimeError(f"spawn offset changed: {self.offset} -> {off}")
        self.offset = off
        k = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated.position
        self.rest_world_z = k.z_val + self.offset[2]     # vehicle at rest on the ground (C5 evidence)
        self.client.enableApiControl(True, self.vehicle)
        self.client.armDisarm(True, self.vehicle)
        self.client.simSetWind(airsim.Vector3r(0, 0, 0))
        g = c.get("velocity_gains_xy")   # None = Cosys-AirSim defaults (kp 0.2, ki 0, kd 0)
        if g:
            pid = lambda: airsim.PIDGains(float(g["kp"]), float(g.get("ki", 0.0)), float(g.get("kd", 0.0)))
            self.client.setVelocityControllerGains(
                airsim.VelocityControllerGains(x_gains=pid(), y_gains=pid(), z_gains=airsim.PIDGains(2.0, 2.0, 0)),
                vehicle_name=self.vehicle)
        self.z_target_local = self.ground_z - float(c["altitude_agl_m"]) - self.offset[2]
        for _ in range(25):   # velocity ascent (takeoffAsync is flaky)
            z = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated.position.z_val
            if z < self.z_target_local + 0.3:
                break
            self.client.moveByVelocityAsync(0, 0, -2.0, 0.2, vehicle_name=self.vehicle)
            time.sleep(0.1)
        self.client.moveToZAsync(self.z_target_local, 2.0, vehicle_name=self.vehicle).join()

        self._place_trunks(options.get("trunks", []))
        st = self.client.getMultirotorState(vehicle_name=self.vehicle).kinematics_estimated
        start = np.array([st.position.x_val, st.position.y_val, st.position.z_val]) + self.offset
        if self.scene is not None and np.linalg.norm(start[:2] - np.array(self.scene["start"])) > 0.5:
            raise RuntimeError(f"drone at {start[:2]} but scene start is {self.scene['start']}: spawn must be "
                               f"the region centre (dcc/settings.json)")
        self.start = start
        self.goal = np.array(options["goal_world"], float)[:2]
        L = float(np.linalg.norm(self.goal - start[:2]))
        self.L = L
        heading = options.get("heading_rad")
        if heading is None:
            heading = math.atan2(self.goal[1] - start[1], self.goal[0] - start[0])
        self.yaw_deg = math.degrees(heading)
        self.client.rotateToYawAsync(self.yaw_deg, timeout_sec=3.0, vehicle_name=self.vehicle).join()
        self.client.moveByVelocityAsync(0, 0, 0, self.expiry, drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                        yaw_mode=airsim.YawMode(False, self.yaw_deg), vehicle_name=self.vehicle)
        time.sleep(0.5)
        self._col_t0 = self.client.simGetCollisionInfo(vehicle_name=self.vehicle).time_stamp

        tm = self.cfg["task"]
        self.max_steps = math.ceil(tm["timeout_factor"] * L / (self.v_fwd * self.dt)) if L > 0 else 10 ** 9
        self.step_count = 0
        self.prev_cmd = np.zeros(3)
        self.tw_cmd_prev = None
        self.cmd_sent = collections.deque(maxlen=8)   # (t_cmd sim, vx, vy) of recent commands
        self.path_len = 0.0
        self.min_clear = math.inf
        self.n_overrun = 0
        self.collision_source = self.collision_object = None
        self._push(self._observe())
        self._prev_pos = self._cur["pos"].copy()
        # history starts with the zero (hover) command sent above, already expired by now
        self.cmd_sent.append((self._cur["t_state"] - 1.0, 0.0, 0.0))
        return self._obs(), self._info(None)

    def step(self, action):
        return self.step_named(self.actions[int(action)], action_id=int(action))

    def step_named(self, name, action_id=None):
        """Execute one control step with an action name (test-only names allowed, e.g. HOVER)."""
        tw_cmd = time.perf_counter()
        s = self._cur
        period = None if self.tw_cmd_prev is None else tw_cmd - self.tw_cmd_prev
        overrun = period is not None and period > self.cfg["control"]["overrun_factor"] * self.dt
        self.n_overrun += int(overrun)
        vxy = command_velocity(name, s["pos"][:2], self.goal, self.v_fwd, self.v_lat)
        c = self.cfg["control"]
        z_local = s["pos"][2] - self.offset[2]
        vz = float(np.clip(c["altitude_kp"] * (self.z_target_local - z_local), -c["max_vz_mps"], c["max_vz_mps"]))
        self.client.moveByVelocityAsync(float(vxy[0]), float(vxy[1]), vz, self.expiry,
                                        drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,
                                        yaw_mode=airsim.YawMode(False, self.yaw_deg), vehicle_name=self.vehicle)
        tw_sent = time.perf_counter()
        cmd = np.array([vxy[0], vxy[1], vz])
        t_cmd = s["t_state"] + (tw_sent - s["tw_state"])         # sim time the command was sent
        history = [[tc - s["t_state"], vx, vy] for tc, vx, vy in self.cmd_sent]   # before t_state

        # Pace on the state reads: start the next capture so that t_state(k+1) = t_state(k) + dt. Time spent
        # after the previous state read (depth, record, policy) no longer stretches the period.
        wait = s["tw_state"] + self.dt - self._state_lead - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self.step_count += 1
        new = self._observe()
        self._state_lead = 0.8 * self._state_lead + 0.2 * (new["tw_state"] - new["tw_capture_start"])
        self._push(new)

        # termination: collision -> out_of_bounds -> success -> timeout
        pos = new["pos"]
        self.path_len += float(np.linalg.norm(pos[:2] - self._prev_pos[:2]))
        clear = math.inf
        for t in self.trunks:
            d = _seg_point_dist(self._prev_pos[:2], pos[:2], np.array([t["x"], t["y"]]))
            clear = min(clear, d - t["radius_m"] - self.r_design)
        self.min_clear = min(self.min_clear, clear)
        col = new["collision"]
        phys_event = bool(col.has_collided and col.time_stamp > self._col_t0)
        phys = phys_event and self.cfg["task"].get("physical_collision_terminates", True)
        geo = clear <= 0.0
        reason = None
        if phys or geo:
            hit_trunk = phys and col.object_name.startswith(TRUNK_PREFIX)
            reason = "collision_tree" if (geo or hit_trunk) else "collision_other"
            self.collision_source = "both" if (phys and geo) else ("physical" if phys else "geometric")
            self.collision_object = col.object_name if phys else None
        elif self._out_of_bounds(pos):
            reason = "out_of_bounds"
        elif np.linalg.norm(pos[:2] - self.goal) <= self.cfg["task"]["success_radius_m"]:
            reason = "success"
        terminated = reason is not None
        truncated = not terminated and self.step_count >= self.max_steps
        if truncated:
            reason = "timeout"

        log = dict(step=self.step_count, action=name, action_id=action_id,
                   cmd=cmd.tolist(), prev_cmd=self.prev_cmd.tolist(),
                   origin_pos=s["pos"].tolist(), origin_vel=s["vel"].tolist(),
                   t_state_origin=s["t_state"], tw_state_origin=s["tw_state"],
                   t_cmd=t_cmd, t_step_entry=s["t_state"] + (tw_cmd - s["tw_state"]),
                   d_k=t_cmd - s["t_state"], cmd_history=history,
                   tw_cmd=tw_cmd, tw_cmd_sent=tw_sent, period=period, overrun=overrun,
                   latency_state_to_cmd=tw_cmd - s["tw_state"],
                   pos=pos.tolist(), vel=new["vel"].tolist(), yaw=new["yaw"],
                   t_capture=new["t_capture"], t_state=new["t_state"],
                   tw_capture=new["tw_capture"], tw_state=new["tw_state"], tw_obs_end=new["tw_obs_end"],
                   depth_ms=new["depth_ms"], empty_frame=new["empty_frame"], empty_gt=new["empty_gt"],
                   collision_phys=phys_event, collision_object=col.object_name if phys_event else "",
                   clearance=clear)
        self.prev_cmd = cmd
        self.tw_cmd_prev = tw_cmd
        self.cmd_sent.append((t_cmd, float(vxy[0]), float(vxy[1])))
        self._prev_pos = pos.copy()
        return self._obs(), 0.0, terminated, truncated, self._info(reason, log)

    def _check_scene(self, sc):
        """Coverage completeness: no fixed obstacle may come within 5 m of the coverage rectangle."""
        for o in self.fixed_obstacles:
            s, cr = to_local(sc, (o["x"], o["y"]))
            s0, s1 = sc["corridor"]["s_range"]
            ds = max(s0 - s, 0.0, s - s1)
            dc = max(abs(cr) - sc["corridor"]["half_width_plant_m"], 0.0)
            if math.hypot(ds, dc) - o["radius_bound"] < 5.0:
                raise RuntimeError(f"{sc['scene_id']}: fixed obstacle {o['name']} too close to the coverage area")

    def _out_of_bounds(self, pos):
        if self.scene is None:
            return np.linalg.norm(pos[:2] - np.array(self.cfg["task"]["region_center_world"])) > \
                self.cfg["task"]["region_radius_m"]
        s, c = to_local(self.scene, pos)
        s0, s1 = self.scene["corridor"]["s_range"]
        return s < s0 or s > s1 or abs(c) > self.scene["corridor"]["half_width_bounds_m"]

    def _info(self, reason, log=None):
        s = self._cur
        sc = self.scene
        info = {
            "privileged": {
                "trunks": self.trunks, "fixed_obstacles": self.fixed_obstacles,
                # trunks + fixed_obstacles are complete inside this polygon (None for explicit scenes)
                "coverage": sc["coverage"] if sc else None,
                "bounds": sc["bounds"] if sc else None,
                "pose": {"pos": s["pos"].tolist(), "yaw": s["yaw"]}, "velocity": s["vel"].tolist(),
                "start": self.start.tolist(), "goal": self.goal.tolist(),
                "collision": {"has_collided": bool(s["collision"].has_collided),
                              "object_name": s["collision"].object_name,
                              "time_stamp": s["collision"].time_stamp},
                "config_hash": self.cfg["_hash"],
                "collision_geometry_id": self.cfg["vehicle"]["collision_geometry_id"],
                "motion_model_id": self.cfg["labels"]["motion_model_id"],
                "scene_id": sc["scene_id"] if sc else None,
            },
            "scene": None if sc is None else {k: sc[k] for k in (
                "scene_id", "profile", "density", "split", "index", "seed", "used_seed", "resample_count",
                "length_m", "bearing_rad", "n_planned", "placement_failures", "forest_model", "stems_per_ha",
                "conditioning_flags")},
            "timestamps": {k: s[k] for k in ("t_capture", "t_state", "tw_capture", "tw_state")},
            "frames": {"offset": self.offset.tolist(), "ground_z": self.ground_z, "rest_world_z": self.rest_world_z},
            "camera": None if self.camera is None else {
                "profile_id": self.camera.profile["profile_id"],
                "calibration_sha256": self.camera.profile["calibration_sha256"],
                "K": self.camera.K.tolist(), "image_space": self.camera.profile["image_space"],
                "calibration_status": self.camera.profile["calibration_status"]},
        }
        if self.record_all:
            info["record"] = self._record()
        if log is not None:
            info["log"] = log
        if reason is not None:
            info["episode"] = dict(
                reason=reason, collision_source=getattr(self, "collision_source", None) if reason.startswith("collision") else None,
                collision_object=getattr(self, "collision_object", None) if reason.startswith("collision") else None,
                steps=self.step_count, path_length_m=self.path_len, straight_line_m=self.L,
                min_clearance_m=self.min_clear, n_overrun=self.n_overrun, config_hash=self.cfg["_hash"],
                scene_id=sc["scene_id"] if sc else None,
                control_mode=self.cfg["control"]["control_mode"])
        return info

    def close(self):
        try:
            self.client.cancelLastTask(vehicle_name=self.vehicle)
            self.client.enableApiControl(False, self.vehicle)
        except Exception:
            pass
