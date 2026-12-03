"""RL training wrapper for ForestNavEnv (Method A template; Skye owns the reward and the training setup).

    from afn_benchmark.env import ForestNavEnv
    from afn_benchmark.rl import TrainEnv
    env = TrainEnv(ForestNavEnv("configs/task_v1.yaml"), profile="formal", worker=0, n_workers=1)
    model = stable_baselines3.PPO("MultiInputPolicy", env, ...)

- Scenes: train split only, v1/<profile>/<density>/train/<index>, densities in turn, index = worker,
  worker + n_workers, ... so parallel workers never share a scene (val/test are never touched).
- Observation (Dict of Boxes, SB3-ready): the actor keys of contract section 4 (default depth_est, goal,
  state) and, with critic_trunks > 0, a "privileged" vector for an asymmetric critic built from
  info["privileged"]. The actor must not read "privileged": evaluation (actor_obs) fills it with zeros.
- Reward: reward_fn(prev_info, info, terminated, truncated) -> float. default_reward is a placeholder.
"""

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces


def actor_obs(obs, keys=("depth_est", "goal", "state"), critic_dim=0):
    """Env obs -> the Dict the policy network sees. Used by TrainEnv and at evaluation time."""
    out = {k: np.asarray(obs[k], np.uint8 if k == "rgb" else np.float32) for k in keys}
    if critic_dim:
        out["privileged"] = np.zeros(critic_dim, np.float32)
    return out


def privileged_vector(info, n_trunks=20, reach_m=8.0):
    """Critic-only features in the goal frame at the current pose: [dist to goal, bearing, v_fwd, v_lat]
    + n_trunks x [forward, lateral, radius] of the nearest trunks ahead within reach (zero padded)."""
    pv = info["privileged"]
    p = np.array(pv["pose"]["pos"][:2])
    g = np.array(pv["goal"])
    d = g - p
    dist = float(np.linalg.norm(d))
    ux = d / max(dist, 1e-6)
    uy = np.array([-ux[1], ux[0]])
    v = np.array(pv["velocity"][:2])
    yaw = pv["pose"]["yaw"]
    head = (math.atan2(d[1], d[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
    feats = [dist, head, float(v @ ux), float(v @ uy)]
    rows = []
    for t in pv["trunks"]:
        rel = np.array([t["x"], t["y"]]) - p
        f, l = float(rel @ ux), float(rel @ uy)
        if f > -1.0 and math.hypot(f, l) < reach_m:
            rows.append((math.hypot(f, l), f, l, t["radius_m"]))
    rows.sort()
    trunk = np.zeros((n_trunks, 3), np.float32)
    for i, (_, f, l, r) in enumerate(rows[:n_trunks]):
        trunk[i] = (f / reach_m, l / reach_m, r)
    return np.concatenate([np.array(feats, np.float32), trunk.ravel()])


def default_reward(prev_info, info, terminated, truncated):
    """PLACEHOLDER (replace with Method A's reward): progress to the goal, small step cost, terminal terms."""
    p0 = np.array(prev_info["privileged"]["pose"]["pos"][:2])
    p1 = np.array(info["privileged"]["pose"]["pos"][:2])
    g = np.array(info["privileged"]["goal"])
    r = 2.0 * (np.linalg.norm(g - p0) - np.linalg.norm(g - p1)) - 0.01
    reason = info.get("episode", {}).get("reason")
    r += {"success": 20.0, "collision_tree": -20.0, "collision_other": -20.0, "out_of_bounds": -10.0}.get(reason, 0.0)
    return float(r)


class TrainEnv(gym.Wrapper):
    def __init__(self, env, profile="formal", densities=("sparse", "medium", "dense"), worker=0, n_workers=1,
                 start_index=0, obs_keys=("depth_est", "goal", "state"), critic_trunks=20, reward_fn=default_reward):
        super().__init__(env)
        self.profile, self.densities = profile, list(densities)
        self.next_index = start_index + worker
        self.n_workers = n_workers
        self.obs_keys, self.critic_trunks, self.reward_fn = tuple(obs_keys), critic_trunks, reward_fn
        self.critic_dim = 4 + 3 * critic_trunks if critic_trunks else 0
        base = env.observation_space.spaces
        sp = {k: base[k] for k in obs_keys if k in base}
        if "depth_gt" in obs_keys:
            sp["depth_gt"] = spaces.Box(0.0, np.inf, base["depth_est"].shape, np.float32)
        if self.critic_dim:
            sp["privileged"] = spaces.Box(-np.inf, np.inf, (self.critic_dim,), np.float32)
        self.observation_space = spaces.Dict(sp)
        self.action_space = env.action_space
        self._episodes = 0
        self._info = None

    def _obs(self, obs, info):
        out = actor_obs(obs, self.obs_keys)
        if self.critic_dim:
            out["privileged"] = privileged_vector(info, self.critic_trunks)
        return out

    def reset(self, *, seed=None, options=None):
        density = self.densities[self._episodes % len(self.densities)]
        sid = f"v1/{self.profile}/{density}/train/{self.next_index}"
        self._episodes += 1
        self.next_index += self.n_workers
        obs, info = self.env.reset(options={"scene_id": sid})
        self._info = info
        return self._obs(obs, info), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        r = self.reward_fn(self._info, info, terminated, truncated)
        self._info = info
        return self._obs(obs, info), r, terminated, truncated, info
