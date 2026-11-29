"""V4 calibration: multiplicative (log-scale), group-conditional conformal ranges and bounded ACI.

V3 shows ONE symmetric additive margin in minutes to every patient (``conformal.py`` and ``combine.py``). On real
waits (NHAMCS 2019, US emergency departments) that margin is far too small for long waits and its coverage varies a lot
by group. This module changes three things and reuses ``ConformalCQR`` and ``aci_update`` unchanged, by composition:

1. ``LogCQR``: the CQR score is computed on g(y) = log(y + offset) (offset 1, so a wait of 0 is fine):

       score = max(g(p10) - g(y), g(y) - g(p90))            range = [g^-1(g(p10) - q), g^-1(g(p90) + q)]

   g is increasing, so ``y in range`` on the minute scale is the very same event as ``g(y) in [g(p10) - q, g(p90) + q]``
   on the log scale: the split-conformal guarantee is kept, and the margin is multiplicative (a long wait gets a wide
   range, a short wait a narrow one). The lower bound is clipped at 0 minutes, NOT at 1.0 minute as V3 does.
2. ``MondrianCQR``: one ``LogCQR`` per pre-defined group plus a pooled one. A group with fewer than ``min_group_n``
   calibration scores, and a group never seen, uses the pooled margin; the path used is reported per request.
3. ``bounded_aci_update``: ``aci_update`` with alpha_t kept in [alpha_t_min, alpha_t_max]; it says when it hit a bound.

What this can and cannot promise. Under exchangeability a group with enough scores gets coverage >= 1 - alpha
*averaged over that group*, and the pooled margin gives it marginally. Nothing here can guarantee coverage for patients
whose wait turns out long (conditioning on the outcome): that is impossible without assumptions (Barber et al.). The
groups must be defined from information known at request time (triage level, department and wing), never from the wait.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import yaml

from opd.calibration.conformal import ConformalCQR, aci_update, conformity_scores

POOLED = "pooled"
GROUP = "group"
POOLED_GROUP = "__pooled__"          # key used for the pooled level in stored state


# ------------------------------------------------------------------------------------------------------ constants
def v4_calibration_config(root: Path | None = None) -> dict:
    """The V4 calibration constants (``config/v4/calibration.yaml``); read-only, never edited by code."""
    if root is None:
        from opd.config import project_root

        root = project_root()
    with (Path(root) / "config" / "v4" / "calibration.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ------------------------------------------------------------------------------------------------------ groups
def triage_group(level) -> str:
    """NHAMCS group: the triage level as a string ('unknown' when blank)."""
    try:
        if level is None or (isinstance(level, float) and math.isnan(level)):
            return "unknown"
        return str(int(float(level)))
    except (TypeError, ValueError):
        return "unknown"


def clinic_group(department: str, wing: str) -> str:
    """Clinic group: ``department|wing``."""
    return f"{department}|{wing}"


# ------------------------------------------------------------------------------------------------------ LogCQR
class LogCQR:
    """CQR on g(y) = log(y + offset); the score window and the ACI working level work as in ``ConformalCQR``."""

    def __init__(self, alpha: float = 0.2, window: int = 300, offset: float = 1.0):
        if offset <= 0:
            raise ValueError("offset must be positive")
        self.alpha = alpha
        self.window = window
        self.offset = float(offset)
        self._cqr = ConformalCQR(alpha, window)           # composition: it holds the log-scale scores

    # transform ------------------------------------------------------------------------------------------------
    def g(self, minutes):
        """log(y + offset); negative predictions are clipped at 0 first."""
        return np.log(np.maximum(np.asarray(minutes, dtype=float), 0.0) + self.offset)

    def g_inv(self, z):
        """Inverse of g, never below 0 minutes (``expm1`` when the offset is 1)."""
        return np.maximum(np.exp(np.asarray(z, dtype=float)) - self.offset, 0.0)

    def scores(self, low, high, actual) -> np.ndarray:
        """Log-scale scores of minute-scale quantiles ``low`` (p10) and ``high`` (p90)."""
        return conformity_scores(self.g(low), self.g(high), self.g(actual))

    # state ----------------------------------------------------------------------------------------------------
    def fit(self, low, high, actual) -> LogCQR:
        self._cqr.scores.clear()
        self._cqr.add_scores(self.scores(low, high, actual))
        return self

    def add_scores(self, scores) -> None:
        """Append already-computed log-scale scores (oldest first)."""
        self._cqr.add_scores(scores)

    def update(self, low: float, high: float, actual: float) -> None:
        self._cqr.add_scores(self.scores(low, high, actual))

    @property
    def n(self) -> int:
        return self._cqr.n

    def q_hat_at(self, alpha: float | None = None) -> float:
        """Log-scale margin for a working miscoverage level (default: the fixed ``alpha``); 0 with no scores."""
        return self._cqr.q_hat if alpha is None else self._cqr.q_hat_at(alpha)

    @property
    def q_hat(self) -> float:
        return self.q_hat_at(None)

    # range ----------------------------------------------------------------------------------------------------
    def interval(self, low, high, alpha_t: float | None = None):
        """Calibrated minute-scale range ``(low, high)``: lower bound >= 0 and high >= low.

        If a negative margin (very conservative model) would invert the log-scale range it collapses to its
        log-scale midpoint, so ``high >= low`` always holds.
        """
        return self.interval_at_margin(low, high, self.q_hat_at(alpha_t))

    def interval_at_margin(self, low, high, q: float):
        """``interval`` for a given log-scale margin ``q`` (the one place the log-scale +-q, inversion collapse and g^-1 live)."""
        g_low, g_high = self.g(low) - q, self.g(high) + q
        inverted = g_low > g_high
        mid = (g_low + g_high) / 2.0
        g_low, g_high = np.where(inverted, mid, g_low), np.where(inverted, mid, g_high)
        return self.g_inv(g_low), self.g_inv(g_high)


# ------------------------------------------------------------------------------------------------------ Mondrian
class MondrianCQR:
    """A ``LogCQR`` per group plus a pooled one; small or unseen groups use the pooled margin."""

    def __init__(self, alpha: float = 0.2, window: int = 300, offset: float = 1.0, min_group_n: int = 100):
        self.alpha, self.window, self.offset, self.min_group_n = alpha, window, offset, int(min_group_n)
        self.pooled = LogCQR(alpha, window, offset)
        self.groups: dict[str, LogCQR] = {}

    def _group(self, key: str) -> LogCQR:
        if key not in self.groups:
            self.groups[key] = LogCQR(self.alpha, self.window, self.offset)
        return self.groups[key]

    # state ----------------------------------------------------------------------------------------------------
    def fit(self, low, high, actual, groups: Sequence[str]) -> MondrianCQR:
        """Start from a calibration set (replaces all scores); ``groups`` is one key per row."""
        self.pooled = LogCQR(self.alpha, self.window, self.offset)
        self.groups = {}
        self.add_scores(self.pooled.scores(low, high, actual), groups)
        return self

    def add_scores(self, scores, groups: Sequence[str] | None) -> None:
        """Append log-scale scores (oldest first) to the pooled window and, when ``groups`` is given, to each row's group.

        ``groups`` None adds to the pooled level only (a calibration set whose rows cannot be mapped to a group).
        """
        scores = np.atleast_1d(np.asarray(scores, dtype=float))
        self.pooled.add_scores(scores)
        if groups is None:
            return
        keys = [str(k) for k in groups]
        if len(keys) != len(scores):
            raise ValueError("one group key per score is required")
        for key in dict.fromkeys(keys):
            self._group(key).add_scores(scores[[k == key for k in keys]])

    def update(self, low: float, high: float, actual: float, group: str) -> None:
        score = float(self.pooled.scores(low, high, actual))
        self.add_scores([score], [group])

    def n_group(self, group: str) -> int:
        return self.groups[group].n if group in self.groups else 0

    def path(self, group: str) -> str:
        """'group' when the group has at least ``min_group_n`` scores, else 'pooled' (also for an unseen group)."""
        return GROUP if self.n_group(group) >= self.min_group_n else POOLED

    # range ----------------------------------------------------------------------------------------------------
    def margin(self, group: str, alpha_group: float | None = None, alpha_pooled: float | None = None
               ) -> tuple[float, str]:
        """Log-scale margin for ``group`` and the path used. ``alpha_*`` are the ACI working levels (None = fixed)."""
        if self.path(group) == GROUP:
            return self.groups[group].q_hat_at(alpha_group), GROUP
        return self.pooled.q_hat_at(alpha_pooled), POOLED

    def add_score_chain(self, keys: Sequence[str], score: float) -> None:
        """Append ONE log-scale score to every level of a scale chain (``POOLED_GROUP`` is the pooled window)."""
        for key in keys:
            (self.pooled if key == POOLED_GROUP else self._group(key)).add_scores([float(score)])

    def margin_chain(self, keys: Sequence[str], alpha_t: float | None = None, kappa_s: float = 25.0,
                     q_max: float | None = None) -> tuple[float, str]:
        """Blended log-scale margin of a scale chain ``keys`` (fine to coarse, last = ``POOLED_GROUP``) and a path label.

        Every level uses the SAME working level ``alpha_t`` (None = the fixed alpha); a key with no scores counts as an empty
        window (n = 0, weight 0), so it inherits its parent exactly. The blend is ``hierarchy.blended_margin`` with
        ``kappa_s`` (config ``hierarchy.kappa_s``). The label is 'group' when the FINEST level has at least
        ``min_group_n`` scores, else 'pooled' (a label only; the margin is always the blend).

        ``q_max`` (None = no cap, exactly the behaviour without it) bounds the influence of one extreme outcome: each
        level's log-scale quantile becomes ``min(q_l, q_max)`` BEFORE blending. This equals winsorizing the scores at
        ``q_max``, because a quantile of scores clipped at ``q_max`` is the clipped quantile. The blend is a convex
        combination, so the result is never above ``q_max`` and a level with n = 0 returns its parent's (capped) q.
        """
        from opd.calibration.hierarchy import blended_margin

        levels = [self.pooled if k == POOLED_GROUP else self.groups.get(k) for k in keys]
        qs = [0.0 if lvl is None else lvl.q_hat_at(alpha_t) for lvl in levels]
        if q_max is not None:
            qs = [min(q, float(q_max)) for q in qs]
        ns = [0 if lvl is None else lvl.n for lvl in levels]
        path = GROUP if ns[0] >= self.min_group_n else POOLED
        return blended_margin(qs, ns, kappa_s), path

    def interval(self, low, high, groups, *, alpha_groups: Mapping[str, float] | None = None,
                 alpha_pooled: float | None = None):
        """``(low, high, paths)`` for arrays of quantiles and one group key per row (a single key broadcasts)."""
        low, high = np.atleast_1d(np.asarray(low, dtype=float)), np.atleast_1d(np.asarray(high, dtype=float))
        keys = [str(groups)] * len(low) if isinstance(groups, str) else [str(k) for k in groups]
        out_low, out_high, paths = np.empty(len(low)), np.empty(len(low)), [""] * len(low)
        for key in dict.fromkeys(keys):
            mask = np.array([k == key for k in keys])
            q, path = self.margin(key, (alpha_groups or {}).get(key), alpha_pooled)
            out_low[mask], out_high[mask] = self.pooled.interval_at_margin(low[mask], high[mask], q)
            for i in np.flatnonzero(mask):
                paths[i] = path
        return out_low, out_high, paths


# ------------------------------------------------------------------------------------------------------ bounded ACI
def bounded_aci_update(alpha_t: float, alpha: float, gamma: float, missed: bool, *,
                       alpha_t_min: float = 0.02, alpha_t_max: float = 0.5) -> tuple[float, bool]:
    """``aci_update`` with alpha_t clipped to [alpha_t_min, alpha_t_max].

    Returns ``(new_alpha_t, hit_bound)``; ``hit_bound`` is True when the unbounded update fell outside the bounds
    and was clipped. Unbounded, a run of misses drives alpha_t to 0 or below (an infinite range) and a long run of
    hits drives it to 1 (an empty range); the bounds keep every range finite and non-trivial.
    """
    if not 0 < alpha_t_min < alpha_t_max < 1:
        raise ValueError("need 0 < alpha_t_min < alpha_t_max < 1")
    raw = aci_update(alpha_t, alpha, gamma, missed)
    bounded = min(max(raw, alpha_t_min), alpha_t_max)
    return bounded, bool(bounded != raw)
