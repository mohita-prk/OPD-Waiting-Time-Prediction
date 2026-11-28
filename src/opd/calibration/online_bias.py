"""Online bias correction per wing: adapt within days, without retraining.

After a patient's real wait is known, the error of the model's median (actual - predicted) is
folded into a running correction for that wing. The next prediction for that wing is shifted by
the correction. This is how the system follows a shift such as the New Wing jump from ~74 to
~140 minutes between June and July, long before a retrain.

    weight  = max(lambda, 1 / (n + 1))          first outcomes count more (running mean)
    bias    = clip((1 - weight) x bias + weight x error, -cap, +cap)
"""

from __future__ import annotations


def next_bias(bias: float, n: int, error: float, lam: float, cap: float) -> float:
    """One update step. ``n`` is the number of outcomes seen so far for this wing."""
    weight = max(lam, 1.0 / (n + 1))
    updated = (1.0 - weight) * bias + weight * error
    return max(-cap, min(cap, updated))


class OnlineBias:
    """In-memory per-wing corrections (used by the backtest; the API keeps them in the database)."""

    def __init__(self, lam: float = 0.1, cap: float = 60.0):
        self.lam = lam
        self.cap = cap
        self._bias: dict[str, float] = {}
        self._n: dict[str, int] = {}

    def get(self, wing: str) -> float:
        return self._bias.get(wing, 0.0)

    def update(self, wing: str, error: float) -> float:
        n = self._n.get(wing, 0)
        self._bias[wing] = next_bias(self.get(wing), n, error, self.lam, self.cap)
        self._n[wing] = n + 1
        return self._bias[wing]
