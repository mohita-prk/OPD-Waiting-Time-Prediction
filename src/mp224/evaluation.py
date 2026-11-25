"""MAE and wing-level evaluation helpers."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import mean_absolute_error


def calculate_mae(y_true: pd.Series, y_pred: pd.Series | list[float]) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def calculate_wing_mae(
    wings: pd.Series,
    y_true: pd.Series,
    y_pred,
) -> dict[str, float]:
    prediction = pd.Series(y_pred, index=y_true.index)
    results: dict[str, float] = {}
    for wing in ["Old Wing", "New Wing", "Annexe"]:
        mask = wings.eq(wing)
        if mask.any():
            results[wing] = calculate_mae(y_true.loc[mask], prediction.loc[mask])
        else:
            results[wing] = float("nan")
    return results
