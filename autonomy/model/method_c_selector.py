"""Optional Method C risk selector from the DCC validation-only experiment.

The model and its three risk scores remain unchanged. The deployed selector is
the default; the validation variant changes only threshold, forward bonus, and
all-high hysteresis. This module has no simulator or hardware dependencies.
"""

from __future__ import annotations

from math import isfinite
from typing import Sequence


class MethodCSelector:
    def __init__(self, progress_scores: Sequence[float], threshold: float,
                 forward_bonus: float = 0.0, hysteresis: float = 0.0):
        if len(progress_scores) != 3 or not all(isfinite(x) for x in progress_scores):
            raise ValueError("progress_scores must contain three finite values")
        if not all(isfinite(x) for x in (threshold, forward_bonus, hysteresis)):
            raise ValueError("selector parameters must be finite")
        if not 0 < threshold < 1 or forward_bonus < 0 or hysteresis < 0:
            raise ValueError("invalid selector parameters")
        self.progress_scores = tuple(progress_scores)
        self.threshold = threshold
        self.forward_bonus = forward_bonus
        self.hysteresis = hysteresis
        self.prev: int | None = None

    def reset(self) -> None:
        self.prev = None

    def choose(self, risks: Sequence[float], *, remember: bool = True) -> tuple[int, bool]:
        """Return (action index, all_high) with the DCC c_variants.py rules."""
        if len(risks) != 3 or not all(isfinite(x) for x in risks):
            raise ValueError("risks must contain three finite values")
        progress = self.progress_scores
        low = [i for i in range(3) if risks[i] < self.threshold]
        if low:
            chosen = min(low, key=lambda i: (-progress[i], risks[i], i))
        else:
            score = [risks[i] - (self.forward_bonus if progress[i] > 0 else 0.0)
                     for i in range(3)]
            best = min(range(3), key=lambda i: (score[i], -progress[i], i))
            if (self.hysteresis > 0 and self.prev is not None
                    and score[self.prev] <= score[best] + self.hysteresis):
                chosen = self.prev
            else:
                chosen = best
        if remember:
            self.prev = chosen
        return chosen, not low
