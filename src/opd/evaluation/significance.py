"""Confidence intervals and verdicts for model comparisons (pre-registered in docs/EVALUATION_PROTOCOL.md, 2.3).

Rows served on the same day share conditions (the queue, the roster), so they are not independent. The
interval therefore comes from a **circular block bootstrap over calendar days**: whole runs of consecutive days
are resampled together, which keeps the dependence between neighbouring days that an iid bootstrap ignores.
Block length 3 days is a project convention, not an industry value, so ``sensitivity`` re-runs the comparison at
other lengths and the verdict is reported as not robust if it changes.

For two models A and B on the same rows the loss difference is ``d_i = |error_A,i| - |error_B,i|``: negative
means A is better. The bootstrap resamples days, recomputes the row-weighted mean of ``d``, and takes the 2.5th
and 97.5th percentiles. numpy only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BETTER, WORSE, NO_DIFFERENCE = "BETTER", "WORSE", "NO DETECTABLE DIFFERENCE"


def _daily(values: np.ndarray, dates) -> tuple[np.ndarray, np.ndarray]:
    """Per calendar day: the sum of the values and the number of rows."""
    day = pd.to_datetime(pd.Series(np.asarray(dates))).dt.normalize()
    grouped = pd.Series(np.asarray(values, dtype=float)).groupby(day.to_numpy(), sort=True)
    return grouped.sum().to_numpy(), grouped.size().to_numpy().astype(float)


def day_block_bootstrap(values, dates, *, block_days: int = 3, reps: int = 10_000, seed: int = 20261126) -> dict:
    """Mean of ``values`` with a 95% interval from a circular block bootstrap over calendar days."""
    values = np.asarray(values, dtype=float)
    sums, counts = _daily(values, dates)
    n_days, n_rows = len(sums), int(counts.sum())
    mean = float(sums.sum() / counts.sum())
    block = max(1, min(int(block_days), n_days))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, size=(reps, n_blocks))
    index = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n_days).reshape(reps, -1)[:, :n_days]
    means = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": mean, "ci_low": float(low), "ci_high": float(high), "n_rows": n_rows, "n_days": n_days}


def _settings(cfg: dict, block_days: int | None = None) -> dict:
    boot = cfg["evaluation"]["bootstrap"]
    return {"block_days": boot["block_days"] if block_days is None else block_days,
            "reps": boot["reps"], "seed": boot["seed"]}


def verdict(ci_low: float, ci_high: float, relative_improvement: float, min_improvement: float) -> str:
    """BETTER needs the whole interval below zero AND a relative gain of at least ``min_improvement``."""
    if ci_high < 0 and relative_improvement >= min_improvement:
        return BETTER
    if ci_low > 0:
        return WORSE
    return NO_DIFFERENCE


def compare(pred_a, pred_b, actual, dates, cfg: dict, *, block_days: int | None = None) -> dict:
    """A versus B on identical rows: MAEs, mean loss difference with its interval, and the verdict."""
    actual = np.asarray(actual, dtype=float)
    error_a, error_b = np.abs(np.asarray(pred_a, dtype=float) - actual), np.abs(np.asarray(pred_b, dtype=float) - actual)
    diff = day_block_bootstrap(error_a - error_b, dates, **_settings(cfg, block_days))
    mae_a, mae_b = float(error_a.mean()), float(error_b.mean())
    relative = (mae_b - mae_a) / mae_b if mae_b else 0.0
    return {"mae_a": mae_a, "mae_b": mae_b, "delta": diff["mean"], "ci_low": diff["ci_low"], "ci_high": diff["ci_high"],
            "ci_half_width": (diff["ci_high"] - diff["ci_low"]) / 2, "relative_improvement": relative,
            "verdict": verdict(diff["ci_low"], diff["ci_high"], relative, cfg["gates"]["min_mae_improvement"]),
            "n_rows": diff["n_rows"], "n_days": diff["n_days"], "block_days": _settings(cfg, block_days)["block_days"]}


def coverage_ci(inside, dates, cfg: dict, *, block_days: int | None = None) -> dict:
    """Share of rows inside the range, with a day-block interval."""
    out = day_block_bootstrap(np.asarray(inside, dtype=float), dates, **_settings(cfg, block_days))
    return {"coverage": out["mean"], "ci_low": out["ci_low"], "ci_high": out["ci_high"],
            "n_rows": out["n_rows"], "n_days": out["n_days"]}


def sensitivity(pred_a, pred_b, actual, dates, cfg: dict, lengths=(1, 3, 7)) -> dict:
    """The same comparison at several block lengths; ``robust`` is False when the verdict changes."""
    runs = {int(length): compare(pred_a, pred_b, actual, dates, cfg, block_days=length) for length in lengths}
    return {"runs": {k: {"ci_low": v["ci_low"], "ci_high": v["ci_high"], "verdict": v["verdict"]} for k, v in runs.items()},
            "robust": len({v["verdict"] for v in runs.values()}) == 1}


def point_forecast(rows: pd.DataFrame) -> pd.Series:
    """The number a patient sees: ``estimate`` when the candidate has one, otherwise the median."""
    if "estimate" in rows:
        return rows["estimate"].where(rows["estimate"].notna(), rows["p50"])
    return rows["p50"]


def compare_in_report(predictions: pd.DataFrame, a: str, b: str, cfg: dict, *, windows=None,
                      block_days: int | None = None) -> dict:
    """``compare`` for two candidates of one backtest, on the rows both scored (matched by record_id)."""
    rows = predictions if windows is None else predictions[predictions["window"].isin(list(windows))]
    ra = rows[rows["candidate"] == a].set_index("record_id")
    rb = rows[rows["candidate"] == b].set_index("record_id")
    common = ra.index.intersection(rb.index)
    if not len(common):
        raise ValueError(f"candidates {a!r} and {b!r} share no scored rows")
    ra, rb = ra.loc[common], rb.loc[common]
    return compare(point_forecast(ra).to_numpy(), point_forecast(rb).to_numpy(), ra["actual"].to_numpy(),
                   ra["date"].to_numpy(), cfg, block_days=block_days)
