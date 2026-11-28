"""Turn the model's raw quantiles into what the patient sees (one definition, used everywhere).

    shifted  = raw quantile + per-wing online bias
    range    = [shifted p10 - q_hat, shifted p90 + q_hat]          (conformal margin)
    estimate = p50 + blend x (range high - p50)                    (a little above the median)

``blend`` > 0 deliberately nudges the headline number upward: telling a patient 40 minutes when
the wait is 70 is worse than the reverse, so the headline leans towards the cautious side.
"""

from __future__ import annotations

import numpy as np


def combine(p10, p50, p90, *, bias=0.0, q_hat=0.0, blend=0.25, minimum: float = 1.0):
    """Return ``(low, median, high, estimate)`` as arrays (or floats for float input)."""
    shifted_low = np.asarray(p10, dtype=float) + bias
    shifted_mid = np.asarray(p50, dtype=float) + bias
    shifted_high = np.asarray(p90, dtype=float) + bias
    low = np.maximum(shifted_low - q_hat, minimum)
    high = np.maximum(shifted_high + q_hat, low)
    mid = np.minimum(np.maximum(shifted_mid, low), high)
    estimate = np.minimum(mid + blend * (high - mid), high)
    return low, mid, high, estimate
