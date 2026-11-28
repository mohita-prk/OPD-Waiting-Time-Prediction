"""Metrics: point accuracy, interval quality, pinball loss and per-group error."""

from __future__ import annotations

import numpy as np
import pandas as pd

from opd.interfaces import QUANTILE_COLUMNS, QUANTILES


def pinball_loss(y: np.ndarray, pred: np.ndarray, quantile: float) -> float:
    """Average pinball (quantile) loss. Under-prediction is weighted by ``quantile``."""
    diff = np.asarray(y, dtype=float) - np.asarray(pred, dtype=float)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def group_mae(groups: pd.Series, y: pd.Series, pred: pd.Series) -> dict[str, float]:
    result: dict[str, float] = {}
    for name in sorted(groups.dropna().unique()):
        mask = (groups == name).to_numpy()
        result[str(name)] = float(np.mean(np.abs(y.to_numpy()[mask] - pred.to_numpy()[mask])))
    return result


def summarise(frame: pd.DataFrame, y: pd.Series, quantiles: pd.DataFrame, *,
              has_interval: bool, margin: float = 15.0, high_wait: float = 140.0) -> dict:
    """Metrics for one candidate on one set of rows.

    ``estimate`` (if present) is the headline number shown to patients; otherwise p50.
    """
    y = y.astype(float)
    estimate = quantiles["estimate"] if "estimate" in quantiles else quantiles["p50"]
    estimate = estimate.astype(float)
    error = estimate.to_numpy() - y.to_numpy()
    high = (y > high_wait).to_numpy()
    out: dict = {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(np.mean(error)),  # predicted minus actual; negative = too short
        "underestimation_rate": float(np.mean(error < -margin)),
        "high_wait_mae": float(np.mean(np.abs(error[high]))) if high.any() else float("nan"),
        "high_wait_n": int(high.sum()),
        "wing_mae": group_mae(frame["wing"], y, estimate),
        "department_mae": group_mae(frame["department"], y, estimate),
    }
    if "estimate" in quantiles:
        p50_error = quantiles["p50"].to_numpy() - y.to_numpy()
        out["mae_p50"] = float(np.mean(np.abs(p50_error)))
        out["underestimation_rate_p50"] = float(np.mean(p50_error < -margin))
    if has_interval:
        low, high_q = quantiles["p10"].to_numpy(), quantiles["p90"].to_numpy()
        inside = (y.to_numpy() >= low) & (y.to_numpy() <= high_q)
        out["coverage"] = float(np.mean(inside))
        out["mean_width_min"] = float(np.mean(high_q - low))
        out["pinball"] = float(
            np.mean([pinball_loss(y.to_numpy(), quantiles[c].to_numpy(), q)
                     for c, q in zip(QUANTILE_COLUMNS, QUANTILES, strict=True)])
        )
    return out
