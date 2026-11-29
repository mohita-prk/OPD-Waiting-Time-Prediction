"""The hybrid model: linear baseline + quantile gradient boosting on its residual.

    wait_q(x) = baseline(x) + residual_q(x)        for q in {0.1, 0.5, 0.9}

The residual heads are HistGradientBoosting models with the *quantile* loss, so the 10th, 50th
and 90th percentile heads give an 80% range directly. Monotonic constraints force the residual
to be non-decreasing in patients (and in the pressure features derived from it) and
non-increasing in doctors; together with the sign-guarded baseline this guarantees the final
prediction never falls when a patient is added or rises when a doctor is added.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from opd.data.schema import CATEGORICAL_FEATURES, CATEGORIES
from opd.features.engineering import CALENDAR_COLUMNS
from opd.interfaces import QUANTILE_COLUMNS, QUANTILES
from opd.models.linear_baseline import SignConstrainedLinear

GBM_NUMERIC: tuple[str, ...] = (
    "patients_ahead",
    "doctors_on_duty",
    "avg_consult_min",
    "lab_tests_pending",
    "distance_km",
    "arrival_hour",
    "patients_per_doctor",
    "queue_load",
    "lab_pressure",
)
# +1: residual may only grow with the feature; -1: may only shrink. Every feature that is a
# function of patients or doctors is constrained in the matching direction.
MONOTONE: dict[str, int] = {
    "patients_ahead": 1,
    "patients_per_doctor": 1,
    "queue_load": 1,
    "lab_pressure": 1,
    "doctors_on_duty": -1,
}
MIN_WAIT_MIN = 1.0


def gbm_columns(use_calendar: bool = True) -> list[str]:
    """Names of the columns the residual heads see, in order."""
    names = list(GBM_NUMERIC) + (list(CALENDAR_COLUMNS) if use_calendar else [])
    return names + [f"{c}={level}" for c in CATEGORICAL_FEATURES for level in CATEGORIES[c]]


def gbm_array(features: pd.DataFrame, use_calendar: bool = True) -> np.ndarray:
    """Feature matrix as a plain array (fast to build and to predict on).

    Categories become 0/1 columns; a level never seen is all zeros.
    """
    numeric = list(GBM_NUMERIC) + (list(CALENDAR_COLUMNS) if use_calendar else [])
    parts = [features[numeric].to_numpy(dtype=float)]
    for column in CATEGORICAL_FEATURES:
        values = features[column].to_numpy()
        parts.extend((values == level).astype(float)[:, None] for level in CATEGORIES[column])
    return np.hstack(parts)


def monotone_constraints(columns: list[str]) -> list[int]:
    return [MONOTONE.get(c, 0) for c in columns]


def _hgb(params: dict, quantile: float, columns: list[str], seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=params["max_iter"],
        learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"],
        min_samples_leaf=params["min_samples_leaf"],
        l2_regularization=params["l2_regularization"],
        monotonic_cst=monotone_constraints(columns),
        random_state=seed,
    )


class HybridModel:
    kind = "hybrid"

    def __init__(self, params: dict, *, use_calendar: bool = True, seed: int = 42):
        self.params = dict(params)
        self.use_calendar = use_calendar
        self.seed = seed

    def fit(self, features: pd.DataFrame, target: pd.Series) -> HybridModel:
        y = target.astype(float)
        self.baseline_ = SignConstrainedLinear().fit(features, y)
        residual = y - self.baseline_.predict(features)
        matrix = gbm_array(features, self.use_calendar)
        self.columns_ = gbm_columns(self.use_calendar)
        self.heads_ = {
            col: _hgb(self.params, q, self.columns_, self.seed).fit(matrix, residual)
            for col, q in zip(QUANTILE_COLUMNS, QUANTILES, strict=True)
        }
        self.reference_ = _reference_inputs(features)
        return self

    def base_minutes(self, features: pd.DataFrame) -> pd.Series:
        return self.baseline_.predict(features)

    def predict_median(self, features: pd.DataFrame) -> pd.Series:
        """Baseline plus the median residual head (used by the explanation)."""
        matrix = gbm_array(features, self.use_calendar)
        value = self.base_minutes(features) + self.heads_["p50"].predict(matrix)
        return value.clip(lower=MIN_WAIT_MIN)

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        matrix = gbm_array(features, self.use_calendar)
        base = self.base_minutes(features).to_numpy()
        raw = np.column_stack([base + self.heads_[c].predict(matrix) for c in QUANTILE_COLUMNS])
        ordered = np.sort(np.clip(raw, MIN_WAIT_MIN, None), axis=1)   # quantiles never cross
        return pd.DataFrame(ordered, columns=list(QUANTILE_COLUMNS), index=features.index)


def _reference_inputs(features: pd.DataFrame) -> dict:
    """A 'typical visit' (medians and modes of the training data), used to explain predictions."""
    reference: dict = {}
    for column in ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
                   "lab_tests_pending", "distance_km"):
        reference[column] = float(features[column].median())
    for column in ("department", "wing"):
        reference[column] = str(features[column].mode().iloc[0])
    reference["day_of_week"] = float(features["day_of_week"].median())
    reference["is_holiday"] = 0.0
    return reference
