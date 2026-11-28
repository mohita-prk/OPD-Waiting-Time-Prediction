"""Gamma GLM fallback: simple, robust and always available.

A Gamma regression with a log link on the same columns as the linear baseline. It extrapolates,
needs no tuning and has no failure modes beyond bad input. Its range comes from the spread of
actual/predicted ratios on the training data. The API drops to it automatically if the main model
cannot be loaded or returns something unusable (see ``GuardedModel``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor

from opd.interfaces import QUANTILE_COLUMNS, QUANTILES, QuantileModel
from opd.models.linear_baseline import design_matrix

MIN_WAIT_MIN = 1.0


class GammaGLMFallback:
    kind = "glm_fallback"

    def __init__(self, alpha: float = 0.001, max_iter: int = 500):
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, features: pd.DataFrame, target: pd.Series) -> GammaGLMFallback:
        y = target.astype(float).clip(lower=MIN_WAIT_MIN)
        self.fill_ = {c: float(features[c].median()) for c in ("avg_consult_min", "lab_tests_pending")}
        matrix = design_matrix(features, self.fill_)
        self.model_ = GammaRegressor(alpha=self.alpha, max_iter=self.max_iter).fit(matrix, y)
        ratio = np.log(y.to_numpy() / self.model_.predict(matrix))
        self.log_ratio_quantiles_ = [float(np.quantile(ratio, q)) for q in QUANTILES]
        return self

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        mean = self.model_.predict(design_matrix(features, self.fill_))
        raw = np.column_stack([mean * np.exp(r) for r in self.log_ratio_quantiles_])
        ordered = np.sort(np.clip(raw, MIN_WAIT_MIN, None), axis=1)
        return pd.DataFrame(ordered, columns=list(QUANTILE_COLUMNS), index=features.index)


class GuardedModel:
    """Use ``primary``; if it raises or returns non-finite or non-positive values, use ``fallback``.

    ``last_kind`` says which model produced the latest answer, so the API can report it.
    """

    def __init__(self, primary: QuantileModel, fallback: QuantileModel):
        self.primary = primary
        self.fallback = fallback
        self.last_kind = getattr(primary, "kind", "primary")

    def fit(self, features: pd.DataFrame, target: pd.Series) -> GuardedModel:
        self.primary.fit(features, target)
        self.fallback.fit(features, target)
        return self

    def predict_with_kind(self, features: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        """Quantiles plus the kind of model that produced them (safe to call from many threads)."""
        try:
            out = self.primary.predict_quantiles(features)
            values = out.to_numpy(dtype=float)
            if np.isfinite(values).all() and (values > 0).all():
                return out, getattr(self.primary, "kind", "primary")
        except Exception:  # noqa: BLE001 - any failure of the main model means "use the fallback"
            pass
        return (self.fallback.predict_quantiles(features), getattr(self.fallback, "kind", "fallback"))

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        out, self.last_kind = self.predict_with_kind(features)
        return out
