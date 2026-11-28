"""Calibrated linear baseline: the part of the model that keeps working outside the training range.

Tree models cannot predict beyond the largest value they saw (the old Random Forest could not
see past 80 patients while July had 113). A linear model keeps going, so it carries the scale
and the trees only learn what is left over. The textbook queue formula (patients x consult time /
doctors) was tried first and fits this hospital badly (see results/README.md), so the slope is
learned from data instead.

The fit is ordinary least squares with a sign guard: more patients may never *shorten* the wait
and more doctors may never *lengthen* it. If the data pushes a coefficient the wrong way it is
removed and the model is refitted, which makes the monotonicity guarantee hold by construction.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

from opd.data.schema import NUMERIC_FEATURES

LINEAR_NUMERIC: tuple[str, ...] = NUMERIC_FEATURES
SIGN_RULES: dict[str, int] = {"patients_ahead": +1, "doctors_on_duty": -1}
DUMMY_LEVELS: dict[str, tuple[str, ...]] = {
    "department": ("Orthopaedics", "Paediatrics"),
    "wing": ("New Wing", "Annexe"),
}


def design_matrix(features: pd.DataFrame, fill: dict[str, float]) -> pd.DataFrame:
    """Numeric columns (missing values filled with training medians) plus 0/1 category columns."""
    matrix = features[list(LINEAR_NUMERIC)].astype(float).copy()
    for column, value in fill.items():
        matrix[column] = matrix[column].fillna(value)
    for column, levels in DUMMY_LEVELS.items():
        for level in levels:
            matrix[f"{column}={level}"] = (features[column] == level).astype(float)
    return matrix


class SignConstrainedLinear:
    def __init__(self) -> None:
        self.columns_: list[str] = []
        self.dropped_: list[str] = []

    def fit(self, features: pd.DataFrame, target: pd.Series) -> SignConstrainedLinear:
        self.fill_ = {c: float(features[c].median()) for c in ("avg_consult_min", "lab_tests_pending")}
        matrix = design_matrix(features, self.fill_)
        active = list(matrix.columns)
        for _ in range(len(SIGN_RULES) + 1):
            model = LinearRegression().fit(matrix[active], target.astype(float))
            coefficients = dict(zip(active, model.coef_, strict=True))
            violated = [c for c, sign in SIGN_RULES.items()
                        if c in coefficients and coefficients[c] * sign < 0]
            if not violated:
                break
            active = [c for c in active if c not in violated]
            self.dropped_ += violated
        self.model_ = model
        self.columns_ = active
        self.matrix_columns_ = list(matrix.columns)
        return self

    @property
    def coefficients_(self) -> dict[str, float]:
        return {"intercept": float(self.model_.intercept_),
                **dict(zip(self.columns_, map(float, self.model_.coef_), strict=True))}

    def predict(self, features: pd.DataFrame) -> pd.Series:
        matrix = design_matrix(features, self.fill_)[self.columns_]
        return pd.Series(self.model_.predict(matrix), index=features.index, name="linear_base")
