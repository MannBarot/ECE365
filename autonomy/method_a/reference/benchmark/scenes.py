"""Scene generation from a scene ID (contract sections 7.1 and 8). Pure numpy, no simulator.

Scene ID: v1/<profile>/<density>/<split>/<index>, e.g. v1/formal/medium/test/0.
Scene seed: first 8 bytes of SHA-256(scene ID), little-endian. Resample k uses SHA-256(ID + "#k").

A scene is a corridor along the start->goal line. Along-track s is measured from the start, cross-track
c to the right of the line (NED: right of x is +y). Trees are planted in s in [-back, L + front],
|c| <= half_width_plant (= coverage); the drone must stay within |c| <= half_width_bounds.
Positions in the returned dict are world NED (the start is the region centre = spawn).
"""

import csv
import hashlib
import heapq
import json
import math
import os

import numpy as np

TASK_VERSION = "v1"


def parse_scene_id(scene_id):
    parts = scene_id.split("/")
    if len(parts) != 5:
        raise ValueError(f"scene ID must be v1/<profile>/<density>/<split>/<index>: {scene_id}")
    version, profile, density, split, index = parts
    if version != TASK_VERSION:
        raise ValueError(f"scene ID is for task {version}, this code generates {TASK_VERSION}")
    return profile, density, split, int(index)


def seed_of(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def check_split(cfg, split, index):
    rng = cfg["task"]["splits"].get(split)
    if split == "train":
        return
    if rng is None:
        raise ValueError(f"unknown split {split}")
    if not rng[0] <= index <= rng[1]:
        raise ValueError(f"{split} index {index} outside {rng}")


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def lognormal_mu_for_truncated_mean(mean, cv, lo):
    """mu of a lognormal (sigma from cv) whose mean above the truncation point lo equals `mean`."""
    sig = math.sqrt(math.log(1.0 + cv * cv))

    def tmean(mu):
        return math.exp(mu + sig * sig / 2) * _phi((mu + sig * sig - math.log(lo)) / sig) / max(
            _phi((mu - math.log(lo)) / sig), 1e-300)

    a, b = math.log(lo) - 10 * sig, math.log(mean) + 2 * sig
    for _ in range(200):
        m = 0.5 * (a + b)
        if tmean(m) < mean:
            a = m
        else:
            b = m
    return 0.5 * (a + b), sig


def _load_plots(root, forest):
    with open(os.path.join(root, forest["plots_file"])) as f:
        return {int(r["plot_id"]): r for r in csv.DictReader(f)}


def _forest_level(rng, forest, density, root):
    """(stems_per_ha, dbh sampler, provenance) for one scene."""
    if forest["model"] == "duke-summary-v1":
        plots = _load_plots(root, forest)
        pid = int(rng.choice(forest["levels"][density]))
        p = plots[pid]
        rho, mean_cm = float(p["stem_density_trees_per_ha"]), float(p["mean_dbh_cm"])
        dd = forest["dbh_distribution"]
        mu, sig = lognormal_mu_for_truncated_mean(mean_cm, dd["cv"], dd["min_cm"])

        def draw():
            while True:
                x = math.exp(mu + sig * rng.standard_normal())
                if dd["min_cm"] < x <= dd["max_cm"]:
                    return x / 100.0                      # diameter in metres
        return rho, draw, {"plot_id": pid, "plot_mean_dbh_cm": mean_cm, "plot_stems_per_ha": rho}
    d_lo, d_hi = forest["diameter_m"]
    return float(forest["stems_per_ha"][density]), lambda: rng.uniform(d_lo, d_hi), {}


def _seg_seg_dist(p1, q1, p2, q2):
    """Minimum distance between 3D segments p1-q1 and p2-q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    c, b = d1 @ r, d1 @ d2
    den = a * e - b * b
    s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-12 else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t, s = 1.0, np.clip((b - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def _tilts(scene_seed_text, trunks_xy_r, forest, h_ref):
    """Tilt (deg) and azimuth (rad, world NED, direction the trunk leans towards) per trunk.

    Drawn from a separate random stream, so positions and diameters are identical to the untilted scene.
    The axis passes through the trunk's (x, y) at the flight height h_ref; trunks must not touch anywhere
    between the ground and their top. A trunk that cannot get a non-touching tilt in 20 draws stays vertical.
    """
    tl = forest.get("tilt") or {}
    max_deg = float(tl.get("max_deg", 0.0))
    n = len(trunks_xy_r)
    tilt, az = np.zeros(n), np.zeros(n)
    if max_deg <= 0 or n == 0:
        return tilt, az, 0
    rng = np.random.Generator(np.random.PCG64(seed_of(scene_seed_text + "#tilt")))
    H = float(forest["trunk_height_m"])
    xy = np.array([[x, y] for x, y, _ in trunks_xy_r])
    rad = np.array([r for _, _, r in trunks_xy_r])

    def axis(i):
        u = np.array([math.cos(az[i]), math.sin(az[i])]) * math.tan(math.radians(tilt[i]))
        base = np.r_[xy[i] - h_ref * u, 0.0]
        top = np.r_[xy[i] + (H - h_ref) * u, H]
        return base, top

    vertical = 0
    reach = 2 * H * math.tan(math.radians(max_deg))
    for i in range(n):
        near = [j for j in range(i) if np.linalg.norm(xy[i] - xy[j]) < rad[i] + rad[j] + reach]
        for _ in range(20):
            tilt[i] = rng.uniform(0.0, max_deg)
            az[i] = rng.uniform(0.0, 2 * math.pi)
            bi, ti = axis(i)
            if all(_seg_seg_dist(bi, ti, *axis(j)) >= rad[i] + rad[j] for j in near):
                break
        else:
            tilt[i], vertical = 0.0, vertical + 1
    return tilt, az, vertical


def _plan(trunks_sc, L, cor, inflate, grid):
    """8-connected A* on the bounds rectangle in (s, c). trunks_sc: (n, 3) [s, c, r].
    A cell is blocked if its centre is within r + inflate of a trunk axis. Returns path length or None."""
    s0, s1 = -cor["back_m"], L + cor["front_m"]
    hw = cor["half_width_bounds_m"]
    ns, nc = int(round((s1 - s0) / grid)) + 1, int(round(2 * hw / grid)) + 1
    ss = s0 + np.arange(ns) * grid
    cc = -hw + np.arange(nc) * grid
    free = np.ones((ns, nc), bool)
    for s, c, r in trunks_sc:
        R = r + inflate
        i0, i1 = max(0, int((s - R - s0) / grid)), min(ns - 1, int((s + R - s0) / grid) + 1)
        j0, j1 = max(0, int((c - R + hw) / grid)), min(nc - 1, int((c + R + hw) / grid) + 1)
        if i0 > i1 or j0 > j1:
            continue
        S, C = np.meshgrid(ss[i0:i1 + 1], cc[j0:j1 + 1], indexing="ij")
        free[i0:i1 + 1, j0:j1 + 1] &= (S - s) ** 2 + (C - c) ** 2 > R * R
    start = (int(round(-s0 / grid)), int(round(hw / grid)))
    goal = (int(round((L - s0) / grid)), start[1])
    if not free[start] or not free[goal]:
        return None
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    g = {start: 0.0}
    pq = [(abs(goal[0] - start[0]), start)]
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == goal:
            return g[cur] * grid
        gc = g[cur]
        for di, dj, w in moves:
            n = (cur[0] + di, cur[1] + dj)
            if 0 <= n[0] < ns and 0 <= n[1] < nc and free[n]:
                ng = gc + w
                if ng < g.get(n, math.inf):
                    g[n] = ng
                    h = math.hypot(goal[0] - n[0], goal[1] - n[1])
                    heapq.heappush(pq, (ng + h, n))
    return None


def generate_scene(cfg, scene_id, root="."):
    profile, density, split, index = parse_scene_id(scene_id)
    check_split(cfg, split, index)
    task, forest = cfg["task"], cfg["forest"]
    prof = task["profiles"][profile]
    cor = task["corridor"]
    clear = task["start_goal_clearance_m"]
    inflate = cfg["vehicle"]["r_design_m"] + cfg["labels"]["m_safe_m"]
    center = np.array(task["region_center_world"], float)
    seed0 = seed_of(scene_id)

    for k in range(task["feasibility"]["max_resamples"] + 1):
        seed = seed0 if k == 0 else seed_of(f"{scene_id}#{k}")
        rng = np.random.Generator(np.random.PCG64(seed))
        L = float(rng.uniform(*prof["length_m"]))
        bearing = float(prof["bearing_rad"]) if prof["bearing"] == "fixed" else float(rng.uniform(0, 2 * math.pi))
        rho, draw_diameter, provenance = _forest_level(rng, forest, density, root)
        s_lo, s_hi = -cor["back_m"], L + cor["front_m"]
        hw = cor["half_width_plant_m"]
        area = (s_hi - s_lo) * 2 * hw
        n_planned = int(rng.poisson(rho * area / 10000.0))
        trunks, failures = [], 0
        for _ in range(n_planned):
            for _ in range(forest["placement_attempts"]):
                s, c = rng.uniform(s_lo, s_hi), rng.uniform(-hw, hw)
                r = draw_diameter() / 2.0
                if math.hypot(s, c) - r < clear or math.hypot(s - L, c) - r < clear:
                    continue
                if any(math.hypot(s - t[0], c - t[1]) < r + t[2] for t in trunks):
                    continue
                trunks.append((s, c, r))
                break
            else:
                failures += 1
        path = _plan(np.array(trunks).reshape(-1, 3), L, cor, inflate, task["feasibility"]["grid_m"])
        if path is not None:
            break
    else:
        raise RuntimeError(f"{scene_id}: no feasible layout after {k} resamples")

    u = np.array([math.cos(bearing), math.sin(bearing)])
    pr = np.array([-u[1], u[0]])                       # right of u in NED

    def world(s, c):
        return center + s * u + c * pr

    def rect(hw_):
        return [world(s_, c_).round(4).tolist() for s_, c_ in ((s_lo, -hw_), (s_hi, -hw_), (s_hi, hw_), (s_lo, hw_))]

    h_ref = float(cfg["control"]["altitude_agl_m"])
    xyr = [(*world(s, c), r) for s, c, r in trunks]
    tilt, az, n_vertical = _tilts(f"{scene_id}#k{k}", xyr, forest, h_ref)

    def trunk(i, s, c, r):
        x, y = world(s, c)
        lean = np.array([math.cos(az[i]), math.sin(az[i])]) * h_ref * math.tan(math.radians(tilt[i]))
        return dict(tree_id=i, x=float(x), y=float(y), radius_m=float(r), diameter_m=float(2 * r), s=float(s), c=float(c),
                    tilt_deg=float(tilt[i]), tilt_azimuth_rad=float(az[i]),
                    base_x=float(x - lean[0]), base_y=float(y - lean[1]), xy_height_m=h_ref)

    return {
        "scene_id": scene_id, "task_version": TASK_VERSION, "profile": profile, "density": density,
        "split": split, "index": index,
        "seed": seed0, "used_seed": seed, "resample_count": k,
        "length_m": L, "bearing_rad": bearing,
        "start": center.round(4).tolist(), "goal": world(L, 0.0).round(4).tolist(),
        "corridor": {"s_range": [s_lo, s_hi], "half_width_plant_m": hw,
                     "half_width_bounds_m": cor["half_width_bounds_m"]},
        "coverage": rect(hw), "bounds": rect(cor["half_width_bounds_m"]),
        # (x, y) = trunk axis at the flight height xy_height_m; base_x/base_y = axis at the ground
        "trunks": [trunk(i, s, c, r) for i, (s, c, r) in enumerate(trunks)],
        "n_planned": n_planned, "placement_failures": failures, "tilt_forced_vertical": n_vertical,
        "planner_path_m": path,
        "forest_model": forest["model"], "stems_per_ha": rho, "forest_provenance": provenance,
        "conditioning_flags": [f"feasible_inflate_{inflate:.3f}m", f"start_goal_clear_{clear}m"],
        "numpy_version": np.__version__,
    }


def cache_path(cfg, root, scene_id):
    return os.path.join(root, cfg["task"]["scene_cache"], scene_id + ".json")


def load_or_generate(cfg, root, scene_id):
    """val/test scenes come from the stored JSON (so they never change with numpy versions);
    train scenes are generated on the fly."""
    p = cache_path(cfg, root, scene_id)
    if os.path.exists(p):
        with open(p) as f:
            sc = json.load(f)
        if sc["scene_id"] != scene_id:
            raise ValueError(f"{p} holds {sc['scene_id']}")
        return sc
    _, _, split, _ = parse_scene_id(scene_id)
    if split in ("val", "test"):
        raise FileNotFoundError(f"{split} scene {scene_id} is not in the cache {p}; run scripts/make_scenes.py")
    return generate_scene(cfg, scene_id, root)


def to_local(scene, xy):
    """(s, c) of a world point in the scene's corridor frame."""
    u = np.array([math.cos(scene["bearing_rad"]), math.sin(scene["bearing_rad"])])
    d = np.asarray(xy, float)[:2] - np.array(scene["start"])
    return float(d @ u), float(d @ np.array([-u[1], u[0]]))
