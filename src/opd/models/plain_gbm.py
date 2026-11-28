"""Plain quantile GBM: the machine-learning-only challenger (no linear baseline).

It predicts the wait directly. It is what runs in shadow mode next to the hybrid champion: if the
hybrid's structure ever stops helping, the shadow report will show this model winning.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from opd.interfaces import QUANTILE_COLUMNS, QUANTILES
from opd.models.hybrid import MIN_WAIT_MIN, gbm_array, gbm_columns, monotone_constraints


class PlainQuantileGBM:
    kind = "plain_gbm"

    def __init__(self, params: dict, *, use_calendar: bool = True, seed: int = 42):
        self.params = dict(params)
        self.use_calendar = use_calendar
        self.seed = seed

    def fit(self, features: pd.DataFrame, target: pd.Series) -> PlainQuantileGBM:
        matrix = gbm_array(features, self.use_calendar)
        self.columns_ = gbm_columns(self.use_calendar)
        self.heads_ = {}
        for col, q in zip(QUANTILE_COLUMNS, QUANTILES, strict=True):
            self.heads_[col] = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=self.params["max_iter"],
                learning_rate=self.params["learning_rate"],
                max_leaf_nodes=self.params["max_leaf_nodes"],
                min_samples_leaf=self.params["min_samples_leaf"],
                l2_regularization=self.params["l2_regularization"],
                monotonic_cst=monotone_constraints(self.columns_),
                random_state=self.seed,
            ).fit(matrix, target.astype(float))
        return self

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        matrix = gbm_array(features, self.use_calendar)
        raw = np.column_stack([self.heads_[c].predict(matrix) for c in QUANTILE_COLUMNS])
        ordered = np.sort(np.clip(raw, MIN_WAIT_MIN, None), axis=1)
        return pd.DataFrame(ordered, columns=list(QUANTILE_COLUMNS), index=features.index)
