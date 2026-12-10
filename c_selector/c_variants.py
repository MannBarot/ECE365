"""Method C selector variants (sh853, val-only experiment; never run on test).

Loads Sheron's frozen final.pt through her MethodCPolicy (same checks, same network, same risks) and only
changes how the three risks become an action:
  threshold   risk below this counts as "safe" (deployed: 0.00035, from a 5 % val false-negative cap)
  fwd_bonus   when all three are above the threshold, STRAIGHT's risk is reduced by this before the argmin
  hysteresis  when all three are above the threshold, keep the previous action unless another is lower
              by more than this (stops left/right flip-flopping)
Defaults reproduce the deployed selector exactly.
"""
import os
import sys

import torch

YX = "/hpc/group/coursesf26ece365/afn_autonomous_forest_flight_navigation/projects/ue_airsim_drone_rl/runs/yx318"
sys.path.insert(0, YX)
from method_c.benchmark_policy import MethodCPolicy  # noqa: E402
from method_c.risk_baseline import encode_observation  # noqa: E402


def choose(risks, progress, threshold, fwd_bonus, hysteresis, prev):
    """Index of the chosen action. Same order rules as method_c.risk_baseline.select_action."""
    n = len(risks)
    low = [i for i in range(n) if risks[i] < threshold]
    if low:
        return min(low, key=lambda i: (-progress[i], risks[i], i))
    score = [risks[i] - (fwd_bonus if progress[i] > 0 else 0.0) for i in range(n)]
    best = min(range(n), key=lambda i: (score[i], -progress[i], i))
    if hysteresis > 0 and prev is not None and score[prev] <= score[best] + hysteresis:
        return prev
    return best


class CVariant(MethodCPolicy):
    def __init__(self, env, checkpoint, settings, threshold=None, fwd_bonus=0.0, hysteresis=0.0,
                 diagnostics_jsonl=None):
        super().__init__(env, checkpoint, settings, diagnostics_jsonl=None)
        self.threshold = self.policy.threshold if threshold is None else float(threshold)
        assert 0 < self.threshold < 1
        self.fwd_bonus, self.hysteresis = float(fwd_bonus), float(hysteresis)
        self.prev = None

    def reset(self):
        super().reset()
        self.prev = None

    def act(self, obs):
        p = self.policy
        depth, state = encode_observation(obs, p.spec)
        dev = next(p.model.parameters()).device
        with torch.inference_mode():
            logits = p.model(depth.to(dev), state.to(dev))
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite predicted logits")
            risks = torch.sigmoid(logits)[0].cpu().tolist()
        i = choose(risks, p.progress_scores, self.threshold, self.fwd_bonus, self.hysteresis, self.prev)
        self.prev = i
        return p.spec.action_ids[i]
