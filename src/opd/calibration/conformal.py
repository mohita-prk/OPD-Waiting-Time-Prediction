"""Conformalised quantile regression (CQR) on a rolling window.

The model's own 10th-90th percentile range covered only ~68% of real waits in the backtest
instead of the promised 80%. CQR fixes that without trusting the model's quantile heads: on
recent data it measures how far real waits fall outside the predicted range (the *score*), and
widens (or narrows) every future range by the score quantile that gives the target coverage.

    score_i = max(p10_i - y_i, y_i - p90_i)       (negative when y_i is comfortably inside)
    q_hat   = the ceil((n + 1)(1 - alpha))/n quantile of the last ``window`` scores
    range   = [p10 - q_hat, p90 + q_hat]

With exchangeable data this guarantees coverage of at least ``1 - alpha``; a rolling window
keeps it honest when the data drift, because old scores fall out.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


def conformity_scores(low: np.ndarray, high: np.ndarray, actual: np.ndarray) -> np.ndarray:
    low, high, actual = (np.asarray(a, dtype=float) for a in (low, high, actual))
    return np.maximum(low - actual, actual - high)


class ConformalCQR:
    def __init__(self, alpha: float = 0.2, window: int = 300):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.window = window
        self.scores: deque[float] = deque(maxlen=window)

    def fit(self, low, high, actual) -> ConformalCQR:
        """Start from a calibration set (replaces any scores held so far)."""
        self.scores = deque((float(s) for s in conformity_scores(low, high, actual)),
                            maxlen=self.window)
        return self

    def add_scores(self, scores) -> None:
        """Append already-computed scores (oldest first); the window drops the oldest."""
        self.scores.extend(float(s) for s in np.atleast_1d(scores))

    def update(self, low: float, high: float, actual: float) -> None:
        self.scores.append(float(conformity_scores(low, high, actual)))

    @property
    def n(self) -> int:
        return len(self.scores)

    def q_hat_at(self, alpha: float) -> float:
        """Margin (minutes) for a working miscoverage level ``alpha`` (adaptive conformal inference).

        ``alpha`` <= 0 gives the largest recent score and ``alpha`` >= 1 the smallest. Gibbs and Candes allow an
        infinite set below 0 and an empty one above 1; an interval of infinite width is useless to a patient,
        so the widest and narrowest margins seen in the window are used instead.
        """
        n = self.n
        if n == 0:
            return 0.0
        scores = np.fromiter(self.scores, dtype=float)
        if alpha <= 0:
            return float(scores.max())
        if alpha >= 1:
            return float(scores.min())
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(scores, level, method="higher"))

    @property
    def q_hat(self) -> float:
        """Margin (minutes) added to each side of the range; 0 until there are scores."""
        return self.q_hat_at(self.alpha)

    def adjust(self, low, high, minimum: float = 1.0):
        """Calibrated range, never below ``minimum`` and never inverted."""
        margin = self.q_hat
        new_low = np.maximum(np.asarray(low, dtype=float) - margin, minimum)
        new_high = np.maximum(np.asarray(high, dtype=float) + margin, new_low)
        return new_low, new_high


def aci_update(alpha_t: float, alpha: float, gamma: float, missed: bool) -> float:
    """Adaptive conformal inference, Gibbs and Candes (2021) eq. 2: alpha_{t+1} = alpha_t + gamma (alpha - err_t).

    ``missed`` is err_t: True when the real value fell outside the range that was shown. A miss lowers the
    working level (wider ranges next time); a hit raises it by gamma * alpha (slightly narrower).
    """
    return alpha_t + gamma * (alpha - float(missed))
