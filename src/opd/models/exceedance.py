"""Exceedance probabilities: P(wait > t) for a few fixed thresholds (V4, S3).

The 80% range cannot promise anything about the patients whose wait turns out long (no distribution-free method can,
see ``docs/EVALUATION_PROTOCOL_V4.md`` section 1). The honest way to communicate the tail is a probability the patient
and the front desk can read: "about 1 in 5 chance of waiting more than 2 hours". This module gives it.

    one HistGradientBoostingClassifier per threshold, target (wait > t), the SAME feature matrix as the hybrid
    -> isotonic calibration (``CalibratedClassifierCV(method='isotonic')`` on a frozen, already fitted classifier)
    -> clamping so the probabilities agree with the range that is shown

Calibration rows. The isotonic map is fitted on rows that the classifier did NOT see: the model's own calibration fold,
passed to ``fit`` (the hybrid's held-out month in the clinic pipeline; the held-back hospitals in the NHAMCS check).
``fit`` refuses calibration rows whose ids overlap the fitting rows when ids are given.

Clamping, exactly (per request, ``low`` and ``high`` are the shown range in minutes):

    t <= low  ->  p = max(p, 0.9)        (the range says the wait is very probably above ``low``)
    t >= high ->  p = min(p, 0.1)        (and very probably below ``high``)
    then p must not increase with t: p_i = max(p_i, p_(i+1)) walking down from the largest threshold, which raises a
    lower threshold's probability to that of a higher one and never lowers any probability, so it cannot undo the two
    clamps above (a threshold at or above ``high`` only has thresholds at or above ``high`` after it).

Raw and clamped values are both returned so that the Brier score before and after the clamp can be reported.
If the clamps conflict (``low == high`` equal to a threshold) the second rule wins; that range has no width anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator

CLAMP_UP = 0.9          # p >= 0.9 when the threshold is at or below the range's low end
CLAMP_DOWN = 0.1        # p <= 0.1 when the threshold is at or above the range's high end
HGB_KEYS = ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization")


def threshold_key(threshold: float) -> str:
    """Column / response key of a threshold: 60 -> ``gt_60``."""
    return f"gt_{int(threshold)}" if float(threshold).is_integer() else f"gt_{threshold:g}"


# ------------------------------------------------------------------------------------------------------ constants
def exceedance_settings(root: Path | None = None) -> dict:
    """``{"thresholds": [...], "hgb": {...}}`` read from ``config/v4/serving.yaml`` and ``config/v4/candidates.yaml``.
    Read-only: nothing here is chosen in code."""
    if root is None:
        from opd.config import project_root

        root = project_root()
    root = Path(root)
    serving = yaml.safe_load((root / "config" / "v4" / "serving.yaml").read_text(encoding="utf-8"))
    candidates = yaml.safe_load((root / "config" / "v4" / "candidates.yaml").read_text(encoding="utf-8"))
    spec = candidates["exceedance_classifier"]
    return {"thresholds": [float(t) for t in serving["exceedance_thresholds_minutes"]],
            "hgb": {k: spec[k] for k in HGB_KEYS}, "calibration": spec["calibration"],
            "seed": int(candidates["random_seed"])}


# ------------------------------------------------------------------------------------------------------ clamping
def clamp_exceedance(raw, thresholds, low, high) -> np.ndarray:
    """Clamp raw probabilities (n rows x k thresholds) for consistency with the shown range, then enforce that the
    probability does not increase with the threshold. ``low`` and ``high`` are scalars or length-n arrays. Pure."""
    p = np.array(raw, dtype=float, copy=True)
    if p.ndim == 1:
        p = p[None, :]
    t = np.asarray(thresholds, dtype=float)[None, :]
    lo = np.broadcast_to(np.asarray(low, dtype=float), (p.shape[0],)).reshape(-1, 1)
    hi = np.broadcast_to(np.asarray(high, dtype=float), (p.shape[0],)).reshape(-1, 1)
    p = np.where(t <= lo, np.maximum(p, CLAMP_UP), p)
    p = np.where(t >= hi, np.minimum(p, CLAMP_DOWN), p)
    order = np.argsort(np.asarray(thresholds, dtype=float), kind="stable")
    sorted_p = p[:, order]
    sorted_p = np.maximum.accumulate(sorted_p[:, ::-1], axis=1)[:, ::-1]      # non-increasing in t
    out = np.empty_like(p)
    out[:, order] = sorted_p
    return out


@dataclass(frozen=True)
class ExceedanceResult:
    """Probabilities as ``DataFrame`` (one column per threshold, ``gt_<t>``): as the classifiers gave them and clamped."""

    raw: pd.DataFrame
    clamped: pd.DataFrame


# ------------------------------------------------------------------------------------------------------ one threshold
class _Head:
    """One threshold: a classifier plus its isotonic calibration. ``kind`` says what was possible with the data given:
    'calibrated' (normal), 'uncalibrated' (the calibration rows had one class only, so no map could be fitted) or
    'constant' (the fitting rows had one class only; the base rate of the fitting rows is returned)."""

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self.kind = "calibrated"
        self.constant = float("nan")
        self.model = None

    def fit(self, x_fit, z_fit, x_cal, z_cal, params: dict, seed: int) -> _Head:
        if len(np.unique(z_fit)) < 2:
            self.kind, self.constant = "constant", float(np.mean(z_fit))
            return self
        classifier = HistGradientBoostingClassifier(
            loss="log_loss", early_stopping=False, random_state=seed,
            **{k: params[k] for k in HGB_KEYS}).fit(x_fit, z_fit)
        if len(z_cal) == 0 or len(np.unique(z_cal)) < 2:
            self.kind, self.model = "uncalibrated", classifier
            return self
        self.model = CalibratedClassifierCV(FrozenEstimator(classifier), method="isotonic").fit(x_cal, z_cal)
        return self

    def predict(self, x) -> np.ndarray:
        if self.kind == "constant":
            return np.full(len(x), self.constant)
        return self.model.predict_proba(x)[:, 1]


# ------------------------------------------------------------------------------------------------------ the model
class ExceedanceModel:
    """P(wait > t) for each threshold. ``use_calendar`` (not None) means the model takes the hybrid's engineered feature
    frame (``predict_from_features``); with None it takes a plain numeric matrix (the NHAMCS check)."""

    kind = "exceedance"

    def __init__(self, thresholds, hgb_params: dict, *, seed: int = 20261128, use_calendar: bool | None = None):
        self.thresholds = [float(t) for t in thresholds]
        if sorted(self.thresholds) != self.thresholds or len(set(self.thresholds)) != len(self.thresholds):
            raise ValueError("thresholds must be strictly increasing")
        self.hgb_params = {k: hgb_params[k] for k in HGB_KEYS}
        self.seed = int(seed)
        self.use_calendar = use_calendar
        self.heads_: list[_Head] = []

    @property
    def keys(self) -> list[str]:
        return [threshold_key(t) for t in self.thresholds]

    # -- fitting ---------------------------------------------------------------------------------------------
    def fit(self, x_fit, y_fit, x_cal, y_cal, *, fit_ids=None, cal_ids=None) -> ExceedanceModel:
        """Fit the classifiers on (x_fit, y_fit) and the isotonic maps on (x_cal, y_cal). ``y`` are waits in minutes.

        ``fit_ids`` / ``cal_ids`` (row ids; hospital ids for a hospital-safe split) are optional but, when both are given,
        any shared id is an error: calibration rows must never be fitting rows."""
        if fit_ids is not None and cal_ids is not None:
            shared = set(np.asarray(fit_ids).tolist()) & set(np.asarray(cal_ids).tolist())
            if shared:
                raise ValueError(f"{len(shared)} id(s) are in both the fitting rows and the calibration rows")
        x_fit, x_cal = _matrix(x_fit), _matrix(x_cal)
        y_fit, y_cal = np.asarray(y_fit, dtype=float), np.asarray(y_cal, dtype=float)
        if len(x_fit) != len(y_fit) or len(x_cal) != len(y_cal):
            raise ValueError("rows and targets differ in length")
        self.heads_ = [_Head(t).fit(x_fit, (y_fit > t).astype(int), x_cal, (y_cal > t).astype(int),
                                   self.hgb_params, self.seed) for t in self.thresholds]
        self.base_rates_ = {threshold_key(t): float(np.mean(y_fit > t)) for t in self.thresholds}
        return self

    def fit_from_features(self, feat_fit: pd.DataFrame, y_fit, feat_cal: pd.DataFrame, y_cal, *,
                          fit_ids=None, cal_ids=None) -> ExceedanceModel:
        """Same as ``fit`` on the hybrid's engineered feature frames (``use_calendar`` must be set)."""
        return self.fit(self.matrix(feat_fit), y_fit, self.matrix(feat_cal), y_cal, fit_ids=fit_ids, cal_ids=cal_ids)

    def matrix(self, features: pd.DataFrame) -> np.ndarray:
        """The hybrid's own GBM feature matrix (``opd.models.hybrid.gbm_array``)."""
        if self.use_calendar is None:
            raise ValueError("this model was built for plain matrices (use_calendar is None)")
        from opd.models.hybrid import gbm_array

        return gbm_array(features, self.use_calendar)

    # -- prediction ------------------------------------------------------------------------------------------
    def predict_raw(self, x) -> pd.DataFrame:
        """Calibrated probabilities as the classifiers give them, before the range clamp (columns ``gt_<t>``)."""
        x = _matrix(x)
        return pd.DataFrame(np.column_stack([h.predict(x) for h in self.heads_]), columns=self.keys)

    def predict(self, x, low=None, high=None) -> ExceedanceResult:
        """Raw and clamped probabilities. Without a range only the monotone step is applied (``low=-inf, high=inf``)."""
        raw = self.predict_raw(x)
        n = len(raw)
        lo = -np.inf if low is None else low
        hi = np.inf if high is None else high
        clamped = clamp_exceedance(raw.to_numpy(), self.thresholds, np.broadcast_to(np.asarray(lo, float), (n,)),
                                   np.broadcast_to(np.asarray(hi, float), (n,)))
        return ExceedanceResult(raw, pd.DataFrame(clamped, columns=self.keys))

    def predict_proba(self, x, low=None, high=None) -> pd.DataFrame:
        """P(wait > t) for each threshold, clamped to agree with the range ``[low, high]`` (see the module docstring)."""
        return self.predict(x, low, high).clamped

    def predict_from_features(self, features: pd.DataFrame, low=None, high=None) -> ExceedanceResult:
        return self.predict(self.matrix(features), low, high)

    def head_kinds(self) -> dict[str, str]:
        return {threshold_key(h.threshold): h.kind for h in self.heads_}


def _matrix(x) -> np.ndarray:
    return np.asarray(x, dtype=float)
