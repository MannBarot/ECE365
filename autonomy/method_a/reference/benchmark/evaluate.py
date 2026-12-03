"""Evaluator (contract section 9): runs a Policy on fixed scenes and writes one CSV row per episode plus
a JSON summary per profile and density.

Policy interface (what every method implements):
    class Policy:
        def reset(self) -> None: ...
        def act(self, obs: dict) -> int: ...          # gets obs only, never info["privileged"]

The CSV is appended and flushed after every episode, and scenes already in it are skipped, so a
preempted job resumes where it stopped.
"""

import csv
import datetime
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

from . import __version__
from .scenes import parse_scene_id

FIELDS = ["method", "policy_id", "privileged", "scene_id", "profile", "density", "split", "index", "reason",
          "success", "collision", "collision_source", "steps", "sim_time_s", "straight_line_m", "path_length_m",
          "time_ratio", "path_efficiency", "min_clearance_m", "n_overrun", "act_latency_ms_mean",
          "act_latency_ms_p95", "n_trunks", "config_hash", "env_version", "finished_at"]


def scene_ids(profile, densities, split, indices):
    return [f"v1/{profile}/{d}/{split}/{i}" for d in densities for i in indices]


def _done(csv_path, method):
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path) as f:
        return {r["scene_id"] for r in csv.DictReader(f) if r["method"] == method}


def run_episode(env, policy, scene_id):
    obs, info = env.reset(options={"scene_id": scene_id})
    policy.reset()
    t_start = info["timestamps"]["t_state"]
    lat = []
    while True:
        t0 = time.perf_counter()
        a = int(policy.act(obs))
        lat.append((time.perf_counter() - t0) * 1000.0)
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    ep = info["episode"]
    v_fwd = env.v_fwd
    straight = ep["straight_line_m"]
    success = ep["reason"] == "success"
    return dict(
        reason=ep["reason"], success=int(success), collision=int(ep["reason"].startswith("collision")),
        collision_source=ep["collision_source"] or "", steps=ep["steps"],
        sim_time_s=round(info["timestamps"]["t_state"] - t_start, 3), straight_line_m=round(straight, 3),
        path_length_m=round(ep["path_length_m"], 3),
        time_ratio=round(ep["steps"] * env.dt / (straight / v_fwd), 4) if straight > 0 else "",
        path_efficiency=round(straight / ep["path_length_m"], 4) if success and ep["path_length_m"] > 0 else "",
        min_clearance_m=round(ep["min_clearance_m"], 4), n_overrun=ep["n_overrun"],
        act_latency_ms_mean=round(float(np.mean(lat)), 3), act_latency_ms_p95=round(float(np.percentile(lat, 95)), 3),
        n_trunks=len(env.trunks), config_hash=ep["config_hash"])


def evaluate(env, policy, ids, out_dir, method, policy_id="", privileged=False, log=print):
    """Evaluate `policy` on scene IDs; returns the path of the summary JSON."""
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "episodes.csv")
    done = _done(csv_path, method)
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for sid in ids:
            if sid in done:
                continue
            profile, density, split, index = parse_scene_id(sid)
            r = run_episode(env, policy, sid)
            r.update(method=method, policy_id=policy_id, privileged=int(privileged), scene_id=sid, profile=profile,
                     density=density, split=split, index=index, env_version=__version__,
                     finished_at=datetime.datetime.now().isoformat(timespec="seconds"))
            w.writerow(r)
            f.flush()
            log(f"[eval] {method} {sid}: {r['reason']} steps {r['steps']} min_clear {r['min_clearance_m']}")
    return summarize(csv_path, out_dir)


def wilson(k, n, z=1.96):
    """95 % Wilson interval for a proportion."""
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def summarize(csv_path, out_dir=None):
    """Summary per method, profile and density (and 'all' densities) from an episodes CSV."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["profile"], r["density"])].append(r)
        groups[(r["method"], r["profile"], "all")].append(r)
    out = {"csv": csv_path, "config_hashes": sorted({r["config_hash"] for r in rows}), "groups": []}
    for (m, pf, d), rs in sorted(groups.items()):
        n = len(rs)
        cnt = defaultdict(int)
        for r in rs:
            cnt[r["reason"]] += 1
        k_succ = cnt["success"]
        k_col = sum(v for k, v in cnt.items() if k.startswith("collision"))
        num = lambda key, sel=rs: [float(r[key]) for r in sel if r[key] != ""]
        succ_rows = [r for r in rs if r["success"] == "1"]
        out["groups"].append(dict(
            method=m, profile=pf, density=d, episodes=n,
            success_rate=round(k_succ / n, 4), success_ci95=wilson(k_succ, n),
            collision_rate=round(k_col / n, 4), collision_ci95=wilson(k_col, n),
            collision_tree=cnt["collision_tree"], collision_other=cnt["collision_other"],
            timeout_rate=round(cnt["timeout"] / n, 4), out_of_bounds_rate=round(cnt["out_of_bounds"] / n, 4),
            time_ratio_median_success=float(np.median(num("time_ratio", succ_rows))) if succ_rows else None,
            path_efficiency_mean_success=float(np.mean(num("path_efficiency", succ_rows))) if succ_rows else None,
            min_clearance_p5=float(np.percentile(num("min_clearance_m"), 5)),
            min_clearance_median=float(np.median(num("min_clearance_m"))),
            act_latency_ms_p95_max=float(np.max(num("act_latency_ms_p95"))),
            overrun_steps=int(sum(num("n_overrun"))),
            privileged=bool(int(rs[0]["privileged"]))))
    if out_dir:
        p = os.path.join(out_dir, "summary.json")
        with open(p, "w") as f:
            json.dump(out, f, indent=1)
        return p
    return out
