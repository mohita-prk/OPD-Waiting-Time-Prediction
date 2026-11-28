"""V4 unit effects (S4): a shrunk per-unit offset on the log scale, and the cold-start rule. Pure functions only.

Everything is on g(y) = log(y + 1) (the scale of ``mondrian.LogCQR``). For a unit u (a hospital in NHAMCS, ``site|wing|dept``
in the clinic) with n_u outcomes seen so far:

    residual      r_i  = g(actual_i) - g(median_prediction_without_offset_i)
    m_u           = EWMA of the unit's residuals (``ewma_update``; weight max(lambda, 1/(n+1)) as in V3's ``online_bias``)
    k_u           = n_u r / (n_u r + 1)            ``shrinkage_factor``; r = tau^2 / sigma^2
    offset_u      = k_u m_u                         added to all three log quantiles (``apply_offset``)

A unit with n_u = 0 has k = 0, so its offset is exactly 0 (the pooled margin and a cold-start warning follow in serving).
No cap on the offset is pre-registered and none is added here: a unit whose first outcomes are extreme can move its range
by a lot (k grows with n and m is a mean of raw residuals). That risk is documented in the V4 README, not capped.

Variance components (``estimate_r``). Let the residuals be y_ij = mu + a_i + e_ij with unit effects a_i ~ (0, tau^2) and
noise e_ij ~ (0, sigma^2), units i = 1..K with n_i residuals, N = sum n_i (unbalanced one-way random-effects model; method
of moments / ANOVA estimator):

    MSW    = sum_i sum_j (y_ij - ybar_i)^2 / (N - K)          estimates sigma^2
    MSB    = sum_i n_i (ybar_i - ybar)^2   / (K - 1)          estimates sigma^2 + n0 tau^2
    n0     = (N - sum_i n_i^2 / N) / (K - 1)                  the unbalanced-groups correction (n0 = n when all n_i = n)
    tau^2  = max((MSB - MSW) / n0, 0)        sigma^2 = MSW        r = tau^2 / sigma^2   (floored at 0)

r must come from development data only and is then frozen (``results/v4/shrinkage_r.json`` plus a ledger event).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

LOG_OFFSET = 1.0                      # g(y) = log(y + 1); the same constant as config/v4/calibration.yaml log_transform.offset


# ------------------------------------------------------------------------------------------------------- unit keys
def hospital_unit(hospital) -> str:
    """NHAMCS unit: the hospital key (``year:HOSPCODE`` in the loader, or any stable id)."""
    return str(hospital)


def clinic_unit(site: str | None, wing: str, department: str, default_site: str = "default") -> str:
    """Clinic unit: ``site|wing|dept``. The ONE definition: serving (predict and feedback) and the store use this."""
    return f"{site or default_site}|{wing}|{department}"


# ---------------------------------------------------------------------------------------------------- the transform
def to_log(minutes):
    """g(y) = log(y + 1); negative minutes are clipped at 0 first (as ``LogCQR.g`` does)."""
    return np.log(np.maximum(np.asarray(minutes, dtype=float), 0.0) + LOG_OFFSET)


def from_log(z):
    """Inverse of ``to_log``, never below 0 minutes."""
    return np.maximum(np.expm1(np.asarray(z, dtype=float)), 0.0)


def log_residual(actual, median_prediction):
    """r = g(actual) - g(median prediction WITHOUT the unit offset)."""
    return to_log(actual) - to_log(median_prediction)


# ------------------------------------------------------------------------------------------------------ shrinkage
def shrinkage_factor(n: int | float, r: float) -> float:
    """k = n r / (n r + 1): 0 for n = 0 or r = 0, rising towards 1 as n grows."""
    if n < 0 or r < 0 or not math.isfinite(r):
        raise ValueError("need n >= 0 and a finite r >= 0")
    nr = float(n) * float(r)
    return nr / (nr + 1.0)


def ewma_update(value: float, n: int, residual: float, lam: float) -> float:
    """One EWMA step. ``n`` is the number of residuals folded in so far; the first outcomes count more
    (weight max(lam, 1 / (n + 1)), so the first is the residual itself), as in V3's ``online_bias.next_bias`` but uncapped."""
    weight = max(lam, 1.0 / (n + 1))
    return (1.0 - weight) * value + weight * float(residual)


def unit_offset(ewma: float, n: int, r: float) -> float:
    """offset_u = k_u m_u (exactly 0.0 for an unseen unit or r = 0)."""
    if n <= 0 or r <= 0:
        return 0.0
    return shrinkage_factor(n, r) * float(ewma)


def apply_offset(log_quantiles, offset: float):
    """Add the offset to log quantiles (all three together, so the order is kept; an array of offsets broadcasts). On the minute scale this multiplies
    (q + 1) by exp(offset). The result is clipped at 0 (g >= 0, i.e. minutes >= 0), as the margin step does."""
    return np.maximum(np.asarray(log_quantiles, dtype=float) + np.asarray(offset, dtype=float), 0.0)


def apply_offset_minutes(quantiles, offset: float):
    """``apply_offset`` for minute-scale quantiles: back-transform of g^-1(g(q) + offset)."""
    return from_log(apply_offset(to_log(quantiles), offset))


# -------------------------------------------------------------------------------------------- variance components
def variance_components(unit_ids: Sequence, log_residuals: Sequence[float]) -> dict:
    """One-way random-effects method of moments (see the module docstring). Returns the pieces, ``r`` floored at 0."""
    ids = np.asarray(unit_ids)
    y = np.asarray(log_residuals, dtype=float)
    if len(ids) != len(y):
        raise ValueError("one unit id per residual is required")
    keep = np.isfinite(y)
    ids, y = ids[keep], y[keep]
    codes, uniques = _factorize(ids)
    k, total = len(uniques), len(y)
    if k < 2 or total <= k:
        raise ValueError("need at least 2 units and more residuals than units to estimate variance components")
    n_i = np.bincount(codes, minlength=k).astype(float)
    sums = np.bincount(codes, weights=y, minlength=k)
    means = sums / n_i
    grand = float(y.mean())
    ssw = float(np.sum((y - means[codes]) ** 2))
    ssb = float(np.sum(n_i * (means - grand) ** 2))
    msw, msb = ssw / (total - k), ssb / (k - 1)
    n0 = (total - float(np.sum(n_i ** 2)) / total) / (k - 1)
    sigma2 = msw
    tau2 = max((msb - msw) / n0, 0.0)
    r = tau2 / sigma2 if sigma2 > 0 else 0.0
    return {"n_units": int(k), "n_residuals": int(total), "n0": float(n0), "msw": msw, "msb": msb, "sigma2": sigma2,
            "tau2": tau2, "r": float(max(r, 0.0)), "rows_per_unit_median": float(np.median(n_i)),
            "method": "one-way random effects, method of moments, unbalanced n0 correction, r floored at 0"}


def estimate_r(unit_ids: Sequence, log_residuals: Sequence[float]) -> float:
    """r = tau^2 / sigma^2 from the units' log residuals (floored at 0). Development data only; then frozen."""
    return float(variance_components(unit_ids, log_residuals)["r"])


def _factorize(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniques, codes = np.unique(ids, return_inverse=True)
    return codes, uniques
