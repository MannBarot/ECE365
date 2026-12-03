"""Reference policies for the evaluator. Neither is a method in the comparison.

StraightPolicy  always STRAIGHT: lower bound (how far the forest alone lets a blind drone get).
OraclePolicy    PRIVILEGED upper reference: reads the env's trunk list and motion model, never deployable.
                Keeps STRAIGHT unless its 1 s path keeps less than m_safe + 0.05 m margin, then commits to
                the sideways action with the larger margin until STRAIGHT has m_safe + 0.10 m again
                (same oracle as scripts/feasibility_test.py).
"""

import math

import numpy as np

from .motion import label_timing, predict
from .scenes import to_local


class StraightPolicy:
    privileged = False

    def __init__(self, env=None, **_):
        self.straight = 1

    def reset(self):
        pass

    def act(self, obs):
        return self.straight


class OraclePolicy:
    privileged = True

    def __init__(self, env, **_):
        self.env = env
        self.ids = {name: i for i, name in env.actions.items()}
        self.committed = None

    def reset(self):
        self.committed = None

    def _margins(self):
        env = self.env
        o = env.label_origin()
        per, lat = label_timing(o["horizon"], o["d_nom"], o["dt"], o["d_nom"])
        trunks = np.array([[t["x"], t["y"], t["radius_m"]] for t in env.trunks]).reshape(-1, 3)
        near = trunks[np.linalg.norm(trunks[:, :2] - o["p0"], axis=1) < 8.0] if len(trunks) else trunks
        m = {}
        for name in ("LEFT", "STRAIGHT", "RIGHT"):
            _, dense = predict(o["p0"], o["v0"], o["goal"], [name] * o["horizon"], o["speeds"],
                               cmd_history=o["cmd_history"], periods=per, latencies=lat, model=o["model"],
                               tau_s=o["tau_s"], dead_s=o["dead_s"], cmd_expiry_s=o["cmd_expiry_s"], sub_dt=0.02)
            if len(near):
                d = np.linalg.norm(dense[:, None, :] - near[None, :, :2], axis=2) - near[None, :, 2]
                m[name] = float(d.min()) - env.r_design
            else:
                m[name] = math.inf
        return m, o["p0"]

    def act(self, obs):
        m_safe = self.env.cfg["labels"]["m_safe_m"]
        m, p = self._margins()
        if self.committed is not None:
            if m["STRAIGHT"] > m_safe + 0.10:
                a, self.committed = "STRAIGHT", None
            elif m[self.committed] > m_safe:
                a = self.committed
            else:
                a = max(m, key=m.get)
                self.committed = None if a == "STRAIGHT" else a
        elif m["STRAIGHT"] > m_safe + 0.05:
            a = "STRAIGHT"
        else:
            sc = self.env.scene
            c_now = to_local(sc, p)[1] if sc else 0.0
            towards_centre = "LEFT" if c_now > 0 else "RIGHT"
            a = max(["LEFT", "RIGHT"], key=lambda x: (round(m[x], 2), x == towards_centre))
            if m[a] < m["STRAIGHT"]:
                a = "STRAIGHT"
            self.committed = a if a != "STRAIGHT" else None
        return self.ids[a]
