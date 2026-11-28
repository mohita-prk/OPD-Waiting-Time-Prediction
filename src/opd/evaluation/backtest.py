"""Rolling-origin backtest.

For each test month ``m`` the candidate trains on the months before ``m - 1`` and receives month
``m - 1`` as a calibration set (used by interval/conformal candidates; point models simply merge
it into their training data, so every candidate sees the same history). Nothing from month ``m``
reaches a candidate before it predicts. Random splits are never used.

A second, "legacy" window reproduces the old project's protocol (train file + first 70% of the
later file, test on the last 30%) so v2 numbers can be compared with the published v1/v2 ones.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from opd.data.schema import TARGET
from opd.evaluation.metrics import summarise
from opd.interfaces import Candidate


class ProtocolError(RuntimeError):
    """A decision tried to read data the evaluation protocol reserves for the final test."""


CandidateFactory = Callable[[], Candidate]
LEGACY_WINDOW = "legacy_last30"
LEGACY_CALIBRATION_ROWS = 60


@dataclass(frozen=True)
class Window:
    name: str
    train: pd.Index
    calibration: pd.Index
    test: pd.Index


@dataclass
class BacktestReport:
    windows: pd.DataFrame                       # one row per (candidate, window)
    pooled: dict[str, dict]                     # candidate -> metrics pooled over month windows
    periods: dict[str, dict[str, dict]]         # candidate -> {"stable": ..., "drift": ...}
    legacy: dict[str, dict]                     # candidate -> metrics on the legacy window
    predictions: pd.DataFrame                   # row-level predictions of every candidate
    settings: dict = field(default_factory=dict)


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort chronologically and add the calendar month."""
    out = frame.copy()
    out["_date"] = pd.to_datetime(out["date"])
    out = out.sort_values(["_date", "record_id"], kind="stable").reset_index(drop=True)
    out["_month"] = out["_date"].dt.month
    return out


def month_windows(frame: pd.DataFrame, first: int, last: int) -> list[Window]:
    windows = []
    for month in range(first, last + 1):
        test = frame.index[frame["_month"] == month]
        calibration = frame.index[frame["_month"] == month - 1]
        train = frame.index[frame["_month"] < month - 1]
        if len(test) and len(calibration) and len(train):
            year = int(frame.loc[test, "_date"].dt.year.iloc[0])
            windows.append(Window(f"{year}-{month:02d}", train, calibration, test))
    return windows


def assert_window_order(frame: pd.DataFrame, window: Window, *, strict: bool = True) -> None:
    """Training data must end before the calibration data, which must end before the test data.

    ``strict=False`` allows the boundary to share a calendar day (the legacy window cuts the file by rows).
    Rows in the three parts must also be distinct. Raises ``ProtocolError`` on any violation.
    """
    train, calibration, test = (frame.loc[window.train, "_date"], frame.loc[window.calibration, "_date"],
                                frame.loc[window.test, "_date"])
    if set(window.train) & set(window.calibration) or set(window.train) & set(window.test)             or set(window.calibration) & set(window.test):
        raise ProtocolError(f"window {window.name}: train, calibration and test rows overlap")
    ordered = (train.max() < calibration.min() <= calibration.max() < test.min()) if strict else         (train.max() <= calibration.min() <= calibration.max() <= test.min())
    if not ordered:
        raise ProtocolError(f"window {window.name}: data is not in time order "
                            f"(train ends {train.max().date()}, calibration {calibration.min().date()}"
                            f"-{calibration.max().date()}, test starts {test.min().date()})")


def legacy_window(frame: pd.DataFrame, fraction: float) -> Window | None:
    """Train file + first ``fraction`` of the later file; test on the rest of the later file."""
    if "source" not in frame:
        return None
    later = frame.index[frame["source"] == "later"]
    split = int(len(later) * fraction)
    if split <= 0 or split >= len(later):
        return None
    train_pool = frame.index[frame["source"] == "train"].append(later[:split])
    calibration = train_pool[-LEGACY_CALIBRATION_ROWS:]
    return Window(LEGACY_WINDOW, train_pool[:-LEGACY_CALIBRATION_ROWS], calibration, later[split:])


def _features_only(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop(columns=[c for c in (TARGET, "wait_min_original") if c in frame],
                      errors="ignore")


def _score_window(name: str, factory: CandidateFactory, frame: pd.DataFrame, window: Window,
                  margin: float, high_wait: float) -> tuple[dict, pd.DataFrame]:
    train, calibration, test = (frame.loc[window.train], frame.loc[window.calibration],
                                frame.loc[window.test])
    model = factory()
    start = time.perf_counter()
    model.fit(train, calibration)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    if hasattr(model, "predict_with_feedback"):
        # Online candidates replay the month in order and learn from each outcome *after*
        # predicting it. Only they may read the actual waits, and only that way.
        quantiles = model.predict_with_feedback(_features_only(test), test[TARGET])
    else:
        quantiles = model.predict(_features_only(test))
    predict_seconds = time.perf_counter() - start
    metrics = summarise(test, test[TARGET], quantiles, has_interval=model.has_interval,
                        margin=margin, high_wait=high_wait)
    metrics.update({"candidate": name, "window": window.name,
                    "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
    rows = pd.DataFrame(
        {
            "candidate": name,
            "window": window.name,
            "record_id": test["record_id"].to_numpy(),
            "date": test["date"].to_numpy(),
            "wing": test["wing"].to_numpy(),
            "department": test["department"].to_numpy(),
            "patients_ahead": test["patients_ahead"].to_numpy(),
            "doctors_on_duty": test["doctors_on_duty"].to_numpy(),
            "actual": test[TARGET].to_numpy(),
        }
    )
    for column in quantiles.columns:
        rows[column] = quantiles[column].to_numpy()
    return metrics, rows


def run_backtest(factories: dict[str, CandidateFactory], frame: pd.DataFrame, cfg: dict, *,
                 first_month: int | None = None, last_month: int | None = None,
                 include_legacy: bool = True) -> BacktestReport:
    """Score every candidate on every window. ``frame`` must be cleaned and labelled."""
    ev = cfg["evaluation"]
    first = first_month or ev["first_test_month"]
    last = last_month or ev["last_test_month"]
    data = prepare_frame(frame)
    margin, high_wait = ev["underestimate_margin_min"], ev["high_wait_min"]

    windows = month_windows(data, first, last)
    if not windows:
        raise ValueError("No usable backtest windows: need data before and during test months")
    legacy = legacy_window(data, ev["legacy_later_fraction"]) if include_legacy else None
    for window in windows:
        assert_window_order(data, window)
    if legacy is not None:
        assert_window_order(data, legacy, strict=False)

    metric_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    legacy_metrics: dict[str, dict] = {}
    for name, factory in factories.items():
        for window in windows:
            metrics, rows = _score_window(name, factory, data, window, margin, high_wait)
            metric_rows.append(metrics)
            prediction_frames.append(rows)
        if legacy is not None:
            metrics, rows = _score_window(name, factory, data, legacy, margin, high_wait)
            legacy_metrics[name] = metrics
            prediction_frames.append(rows)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    window_table = pd.DataFrame(
        [{k: v for k, v in row.items() if not isinstance(v, dict)} for row in metric_rows]
    )

    pooled: dict[str, dict] = {}
    periods: dict[str, dict[str, dict]] = {}
    month_names = {w.name for w in windows}
    cutoff = ev["tune_until_month"]
    for name, factory in factories.items():
        has_interval = factory().has_interval
        rows = predictions[(predictions["candidate"] == name)
                           & predictions["window"].isin(month_names)]
        pooled[name] = _pooled(rows, data, has_interval, margin, high_wait)
        months = rows["window"].str[-2:].astype(int)
        periods[name] = {
            "stable": _pooled(rows[months <= cutoff], data, has_interval, margin, high_wait),
            "drift": _pooled(rows[months > cutoff], data, has_interval, margin, high_wait),
        }
    return BacktestReport(
        windows=window_table, pooled=pooled, periods=periods, legacy=legacy_metrics,
        predictions=predictions,
        settings={"first_month": first, "last_month": last, "tune_until_month": cutoff,
                  "windows": [w.name for w in windows],
                  "legacy_window": legacy is not None},
    )


def decision_backtest(factories: dict[str, CandidateFactory], frame: pd.DataFrame, cfg: dict, *,
                      first_month: int | None = None, last_month: int | None = None) -> BacktestReport:
    """The only backtest that may drive a decision (calendar choice, incumbent, promotion gate).

    It reads test windows up to ``evaluation.select_until_month`` and refuses anything at or after
    ``evaluation.final_test_month``. The legacy window is never included: its test rows are the last 30% of
    the later file, which falls in the final month. The final month is read once, by the final-test command.
    """
    ev = cfg["evaluation"]
    last = ev["select_until_month"] if last_month is None else last_month
    if last >= ev["final_test_month"]:
        raise ProtocolError(f"a decision may not read test month {last}: months from "
                            f"{ev['final_test_month']} on are reserved for the final test "
                            f"(docs/EVALUATION_PROTOCOL.md)")
    return run_backtest(factories, frame, cfg, first_month=first_month, last_month=last, include_legacy=False)


def _pooled(rows: pd.DataFrame, data: pd.DataFrame, has_interval: bool, margin: float,
            high_wait: float) -> dict:
    if rows.empty:
        return {}
    quantile_columns = [c for c in ("p10", "p50", "p90", "estimate") if c in rows]
    # 'estimate' exists only for candidates that produce one; others carry an all-empty column
    quantiles = rows[quantile_columns].dropna(axis=1, how="all").reset_index(drop=True)
    frame = rows[["wing", "department"]].reset_index(drop=True)
    return summarise(frame, rows["actual"].reset_index(drop=True), quantiles,
                     has_interval=has_interval, margin=margin, high_wait=high_wait)
