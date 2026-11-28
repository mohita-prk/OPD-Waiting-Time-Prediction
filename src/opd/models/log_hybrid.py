"""V4 candidates C2, C3 and C4: quantile models on the log scale, g(y) = log(y + 1).

Why the log scale. Waits are right-skewed and their spread grows with their level, so an additive
range is too narrow for long waits and too wide for short ones. On g(y) the same range becomes
multiplicative (docs/EVALUATION_PROTOCOL_V4.md sections 4.2 and 4.3).

Why no smearing correction. ``g`` is strictly increasing, so for every level q

    quantile_q(g(Y)) = g(quantile_q(Y))      and therefore      quantile_q(Y) = exp(quantile_q(g(Y))) - 1

holds exactly. A quantile (in particular the median) back-transforms by plain inversion. Duan's
smearing factor is only needed to recover the conditional MEAN of Y from a log-scale mean model;
none of these models predicts a mean, so no correction is applied (and one would bias the median).
``log1p`` rather than ``log`` keeps a wait of 0 minutes legal (g(0) = 0).

Candidates (all share one interface)::

    fit(X, y)                      y in minutes, >= 0
    predict_quantiles(X)           DataFrame p10, p50, p90 in minutes, >= 0, p10 <= p50 <= p90
    predict_log_quantiles(X)       the same on the log scale (what the S2 log calibration consumes)

* ``LogHybrid``      (C2) linear part on g(y) + HistGradientBoosting quantile heads on the log residual.
* ``LogQuantileGBM`` (C3) plain HistGradientBoosting quantile regression on g(y), no linear part.
* ``EqualAverageEnsemble`` (C4) equal-weight mean of the C2 and C3 LOG quantiles, then back-transform.

Two feature schemas, selected by ``sign_constraints``:

* ``True``  (clinic / synth_v2): ``X`` comes from ``build_features``. The linear part is the
  sign-guarded ``SignConstrainedLinear`` (more patients never shorten, more doctors never lengthen the
  wait; the guard is applied on the log scale) and the boosting heads use the same monotone constraints
  as ``hybrid.py``. A monotone map of a monotone function stays monotone, so the guarantee carries over
  to minutes.
* ``False`` (NHAMCS, no queue columns): ``X`` is the native frame of ``nhamcs_native.make_features``. The
  linear part is a ridge regression and nothing is constrained. The preprocessing (median imputation and
  scaling for ``numeric``, constant imputation and one-hot for ``categorical``) is fit on the training
  rows inside ``fit`` only. If ``numeric`` and ``categorical`` are both None every column is numeric.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from opd.interfaces import QUANTILE_COLUMNS, QUANTILES
from opd.models.hybrid import gbm_array, gbm_columns, monotone_constraints
from opd.models.linear_baseline import SignConstrainedLinear

SEED = 20261128                      # registered seed (protocol sections 3.1 and 6)
DEFAULT_RIDGE_ALPHA = 10.0           # as config/nhamcs_native.yaml models.ridge_alpha


def to_log(minutes) -> np.ndarray:
    """g(y) = log(y + 1)."""
    return np.log1p(np.asarray(minutes, dtype=float))


def from_log(z) -> np.ndarray:
    """Inverse of g: exp(z) - 1."""
    return np.expm1(np.asarray(z, dtype=float))


def _check_target(y) -> np.ndarray:
    values = np.asarray(y, dtype=float)
    if values.ndim != 1:
        raise ValueError("y must be one-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("y must be finite")
    if (values < 0).any():
        raise ValueError("y (minutes) must be >= 0")
    return values


def _hgb(params: dict, quantile: float, seed: int, monotonic_cst, early_stopping) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=quantile,
        max_iter=params["max_iter"], learning_rate=params["learning_rate"],
        max_leaf_nodes=params["max_leaf_nodes"], min_samples_leaf=params["min_samples_leaf"],
        l2_regularization=params["l2_regularization"],
        monotonic_cst=monotonic_cst, early_stopping=early_stopping, random_state=seed,
    )


def _preprocessor(numeric: Sequence[str], categorical: Sequence[str]) -> ColumnTransformer:
    parts = []
    if numeric:
        parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                       ("scale", StandardScaler())]), list(numeric)))
    if categorical:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=-1.0)),
                                       ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      list(categorical)))
    return ColumnTransformer(parts)


class _LogQuantileModel:
    """Shared plumbing: input checks, log-quantile ordering and the back-transform to minutes."""

    def __init__(self, params: dict, *, sign_constraints: bool = True, numeric: Sequence[str] | None = None,
                 categorical: Sequence[str] | None = None, use_calendar: bool = True, seed: int = SEED,
                 early_stopping: bool | str = False):
        self.params = dict(params)
        self.sign_constraints = sign_constraints
        self.numeric = None if numeric is None else list(numeric)
        self.categorical = None if categorical is None else list(categorical)
        self.use_calendar = use_calendar
        self.seed = seed
        self.early_stopping = early_stopping

    # -- schema handling ------------------------------------------------------------------------------
    def _fit_schema(self, features: pd.DataFrame) -> None:
        """Choose the feature matrix builder (clinic arrays or a training-fit preprocessor)."""
        if self.sign_constraints:
            self.columns_ = gbm_columns(self.use_calendar)
            self.constraints_ = monotone_constraints(self.columns_)
            self.prep_ = None
        else:
            if not isinstance(features, pd.DataFrame):
                raise TypeError("features must be a DataFrame")
            numeric = self.numeric if self.numeric is not None else (
                [] if self.categorical is not None else list(features.columns))
            categorical = self.categorical or []
            self.prep_ = _preprocessor(numeric, categorical).fit(features)
            self.constraints_ = None

    def _matrix(self, features: pd.DataFrame) -> np.ndarray:
        if self.sign_constraints:
            return gbm_array(features, self.use_calendar)
        return np.asarray(self.prep_.transform(features), dtype=float)

    # -- prediction -----------------------------------------------------------------------------------
    def _raw_log(self, features: pd.DataFrame) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    def predict_log_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        """p10, p50, p90 of g(y): clipped at 0 (a wait cannot be negative) and sorted (no crossing)."""
        ordered = np.sort(np.clip(self._raw_log(features), 0.0, None), axis=1)
        return pd.DataFrame(ordered, columns=list(QUANTILE_COLUMNS), index=features.index)

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        """p10, p50, p90 in minutes: the exact inverse of ``predict_log_quantiles``."""
        log_q = self.predict_log_quantiles(features)
        return pd.DataFrame(from_log(log_q.to_numpy()), columns=list(QUANTILE_COLUMNS), index=features.index)


class LogHybrid(_LogQuantileModel):
    """C2: linear part on g(y) plus boosted quantile heads on the log-scale residual.

        z_q(x) = linear(x) + residual_q(x)          for q in {0.1, 0.5, 0.9},   z = g(y)

    ``ridge_alpha`` only matters with ``sign_constraints=False`` (the clinic linear part is plain OLS with
    the sign guard, exactly as in ``HybridModel``).
    """

    kind = "log_hybrid"

    def __init__(self, params: dict, *, sign_constraints: bool = True, numeric: Sequence[str] | None = None,
                 categorical: Sequence[str] | None = None, ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
                 use_calendar: bool = True, seed: int = SEED, early_stopping: bool | str = False):
        super().__init__(params, sign_constraints=sign_constraints, numeric=numeric, categorical=categorical,
                         use_calendar=use_calendar, seed=seed, early_stopping=early_stopping)
        self.ridge_alpha = ridge_alpha

    def fit(self, features: pd.DataFrame, target) -> LogHybrid:
        z = to_log(_check_target(target))
        self._fit_schema(features)
        if self.sign_constraints:
            self.baseline_ = SignConstrainedLinear().fit(features, pd.Series(z, index=features.index))
            base = self.baseline_.predict(features).to_numpy()
        else:
            self.baseline_ = Ridge(alpha=self.ridge_alpha).fit(self._matrix(features), z)
            base = self.baseline_.predict(self._matrix(features))
        matrix = self._matrix(features)
        residual = z - base
        self.heads_ = {col: _hgb(self.params, q, self.seed, self.constraints_, self.early_stopping).fit(matrix, residual)
                       for col, q in zip(QUANTILE_COLUMNS, QUANTILES, strict=True)}
        return self

    def base_log(self, features: pd.DataFrame) -> np.ndarray:
        """The linear part on the log scale."""
        if self.sign_constraints:
            return self.baseline_.predict(features).to_numpy()
        return self.baseline_.predict(self._matrix(features))

    def _raw_log(self, features: pd.DataFrame) -> np.ndarray:
        matrix = self._matrix(features)
        base = self.base_log(features)
        return np.column_stack([base + self.heads_[c].predict(matrix) for c in QUANTILE_COLUMNS])


class LogQuantileGBM(_LogQuantileModel):
    """C3: plain quantile HistGradientBoosting on g(y); heads 0.1, 0.5, 0.9; no linear part."""

    kind = "log_quantile_gbm"

    def fit(self, features: pd.DataFrame, target) -> LogQuantileGBM:
        z = to_log(_check_target(target))
        self._fit_schema(features)
        matrix = self._matrix(features)
        self.heads_ = {col: _hgb(self.params, q, self.seed, self.constraints_, self.early_stopping).fit(matrix, z)
                       for col, q in zip(QUANTILE_COLUMNS, QUANTILES, strict=True)}
        return self

    def _raw_log(self, features: pd.DataFrame) -> np.ndarray:
        matrix = self._matrix(features)
        return np.column_stack([self.heads_[c].predict(matrix) for c in QUANTILE_COLUMNS])


class EqualAverageEnsemble:
    """C4: quantile-by-quantile equal-weight mean of the C2 and C3 LOG quantiles, then back-transform.

    Each member's log quantiles are already clipped and sorted, so their mean is too (a mean of sorted
    vectors is sorted); the final sort is kept as a guard.
    """

    kind = "ensemble_C2_C3"

    def __init__(self, params: dict, *, sign_constraints: bool = True, numeric: Sequence[str] | None = None,
                 categorical: Sequence[str] | None = None, ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
                 use_calendar: bool = True, seed: int = SEED, early_stopping: bool | str = False):
        shared = dict(sign_constraints=sign_constraints, numeric=numeric, categorical=categorical,
                      use_calendar=use_calendar, seed=seed, early_stopping=early_stopping)
        self.params = dict(params)
        self.members = (LogHybrid(params, ridge_alpha=ridge_alpha, **shared), LogQuantileGBM(params, **shared))

    def fit(self, features: pd.DataFrame, target) -> EqualAverageEnsemble:
        for member in self.members:
            member.fit(features, target)
        return self

    def predict_log_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        mean = np.mean([m.predict_log_quantiles(features).to_numpy() for m in self.members], axis=0)
        return pd.DataFrame(np.sort(mean, axis=1), columns=list(QUANTILE_COLUMNS), index=features.index)

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        log_q = self.predict_log_quantiles(features)
        return pd.DataFrame(from_log(log_q.to_numpy()), columns=list(QUANTILE_COLUMNS), index=features.index)
