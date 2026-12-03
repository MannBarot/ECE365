"""Command rule and horizontal motion models shared by the env, labels and M0 analysis.

Everything is horizontal world NED (x north, y east), metres and seconds.

Command rule (contract section 3.1): for step j the env builds the goal frame G from the
position at t_state(j) (x_G toward the goal, y_G = right of x_G), and sends one world-frame
velocity at t_cmd(j) = t_state(j) + d_j. Until then the previous command keeps running.

Motion models (contract section 3.3):
  kin-ideal-v1  velocity equals the commanded velocity instantly.
  kin-lag-v1    a command takes effect `dead_s` after it is sent, then the velocity approaches
                it exponentially with time constant `tau_s`. Fitted by M0.
Both use a zero command once the active command is older than `cmd_expiry_s`, as AirSim does.
"""

import math

import numpy as np

# Translation of each action name in the goal frame: (forward sign, lateral sign).
ACTION_AXES = {
    "LEFT":     (0.0, -1.0),
    "STRAIGHT": (1.0,  0.0),
    "RIGHT":    (0.0, +1.0),
    "HOVER":    (0.0,  0.0),   # test-only (M0 stop response); not in the v1 action set
}


def goal_frame(pos_xy, goal_xy):
    """Unit vectors (x_G, y_G) at pos_xy. y_G is to the right of x_G (NED, z down)."""
    dx, dy = goal_xy[0] - pos_xy[0], goal_xy[1] - pos_xy[1]
    n = max(math.hypot(dx, dy), 0.01)
    ux, uy = dx / n, dy / n
    return np.array([ux, uy]), np.array([-uy, ux])


def command_velocity(action, pos_xy, goal_xy, v_fwd, v_lat):
    """World-frame horizontal velocity the env sends for `action` (name) at pos_xy."""
    fwd, lat = ACTION_AXES[action]
    xg, yg = goal_frame(pos_xy, goal_xy)
    return fwd * v_fwd * xg + lat * v_lat * yg


def label_timing(H, d_first, dt=0.1, d_nom=0.02, lead=0.02):
    """Nominal (periods, latencies) for a label rollout (contract section 3.3).

    The env paces state reads dt apart (env v0.2.1), so step 0 lasts dt unless the sample's measured
    latency d_first runs past it; then the next capture starts at once and the state read follows
    `lead` later: period max(dt, d_first + lead). Later steps use the nominal dt and d_nom.
    """
    if not 0.0 <= d_nom < dt:
        raise ValueError("d_nom must be in [0, dt)")
    return [max(dt, d_first + lead)] + [dt] * (H - 1), [d_first] + [d_nom] * (H - 1)


def predict(p0, v0, goal_xy, actions, speeds, prev_cmd=None, prev_age=0.0, cmd_history=None,
            dt=0.1, latency=0.0, periods=None, latencies=None, model="kin-ideal-v1", tau_s=0.3,
            dead_s=0.0, cmd_expiry_s=0.5, sub_dt=0.005, return_times=False):
    """Roll a horizontal motion model forward. Time base: sim seconds, t_state(0) = 0.

    p0, v0       position and velocity at t_state(0).
    actions      action names for steps 0..H-1 (a held action = the same name H times).
    speeds       (v_fwd, v_lat).
    cmd_history  commands sent before t_state(0): list of (send_time_s <= 0, (vx, vy)), oldest
                 first. The lag model looks back dead_s, so give at least the commands sent in
                 [-(dead_s + cmd_expiry_s), 0]; before the oldest entry, the oldest entry is
                 assumed. Shorthand: prev_cmd + prev_age = a one-entry history.
    periods      t_state(j+1) - t_state(j) per step (default dt); latencies d_j = t_cmd(j) -
                 t_state(j) (default latency). Each d_j must be < periods[j]; for nominal label
                 timing use label_timing().
    Returns (state_xy (H, 2): positions at t_state(1..H), dense_xy (M, 2): the path from p0
    sampled every <= sub_dt, for swept clearance checks), plus dense_t (M,) if return_times.
    """
    H = len(actions)
    periods = [dt] * H if periods is None else list(periods)
    latencies = [latency] * H if latencies is None else list(latencies)
    if model not in ("kin-ideal-v1", "kin-lag-v1"):
        raise ValueError(f"unknown motion model {model}")
    for j, (d, per) in enumerate(zip(latencies, periods)):
        if not 0.0 <= d < per:
            raise ValueError(f"step {j}: latency {d:.3f} s must be in [0, period {per:.3f} s)")
    lag = model == "kin-lag-v1"
    p = np.asarray(p0, float)[:2].copy()
    v = np.asarray(v0, float)[:2].copy()
    if cmd_history is None:
        cmd_history = [(-prev_age, np.zeros(2) if prev_cmd is None else prev_cmd)]
    sent = [(float(ts), np.asarray(c, float)[:2].copy()) for ts, c in cmd_history]
    if any(ts > 0 for ts, _ in sent):
        raise ValueError("cmd_history send times must be <= 0 (before t_state(0))")
    t = 0.0
    dense, dense_t, at_state = [p.copy()], [0.0], []

    def active(tq):
        ts, c = sent[0]
        for s_t, s_c in sent:
            if s_t <= tq:
                ts, c = s_t, s_c
        return c if tq - ts <= cmd_expiry_s else np.zeros(2)

    def advance(t_end):
        nonlocal p, v, t
        n = max(1, int(math.ceil((t_end - t) / sub_dt - 1e-9)))
        h = (t_end - t) / n
        for _ in range(n):
            if lag:
                c = active(t - dead_s)
                v = c + (v - c) * math.exp(-h / tau_s)
            else:
                v = active(t)
            p = p + v * h
            t += h
            dense.append(p.copy())
            dense_t.append(t)

    for j in range(H):
        t_j = t
        cmd = command_velocity(actions[j], p, goal_xy, *speeds)   # G from the position at t_state(j)
        d = latencies[j]
        if d > 0:
            advance(t_j + d)
        sent.append((t_j + d, cmd))
        advance(t_j + periods[j])
        at_state.append(p.copy())
    if return_times:
        return np.array(at_state), np.array(dense), np.array(dense_t)
    return np.array(at_state), np.array(dense)
