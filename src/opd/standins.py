"""Stand-ins so each track can be built and tested before the others land.

``ConstantSpreadModel`` answers "baseline x 1.0" with a fixed spread. It is what the API served
while the real model was still being built, and it is a handy fallback in tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_CONSULT_MIN = 12.5


class ConstantSpreadModel:
    """p50 = queue formula, p10 = 0.7 x, p90 = 1.4 x. Needs raw columns, not engineered ones."""

    kind = "standin"

    def fit(self, features: pd.DataFrame, target: pd.Series) -> ConstantSpreadModel:
        return self

    def predict_quantiles(self, features: pd.DataFrame) -> pd.DataFrame:
        consult = features["avg_consult_min"].fillna(DEFAULT_CONSULT_MIN).astype(float)
        doctors = features["doctors_on_duty"].astype(float).clip(lower=1.0)
        patients = features["patients_ahead"].astype(float).clip(lower=1.0)
        base = (patients * consult / doctors).clip(lower=1.0)
        return pd.DataFrame(
            {"p10": np.maximum(0.7 * base, 0.5), "p50": base, "p90": 1.4 * base},
            index=features.index,
        )
