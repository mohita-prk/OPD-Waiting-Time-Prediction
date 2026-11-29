"""Cleaning rules as scikit-learn transformers.

Each rule is general (no row numbers, no fixed counts) and is reported through ``n_changed_``.
The same stateless transformers run during training and inside the API, so a distance sent in
metres is fixed the same way in both places. Imputation is *not* done here: missing values stay
missing and are filled inside the model pipeline, fitted on training data only.

Two actions exist for the target and the distance. ``fix`` (the V3 default, config/data.yaml) rescales the value.
``flag`` (the V4 profile, config/v4/data.yaml) never changes a value: ``TargetFlagger`` and ``DistanceFlagger`` mark
the row with a reason code and send it to quarantine with its original values. Every other value change (a sentinel
or a stuck run set to missing, a unit fix) is recorded with a reason code in ``CleaningReport.changes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

REASON_TARGET_OUT_OF_RANGE = "target_out_of_range"
REASON_DISTANCE_IMPLAUSIBLE = "distance_implausible"
REASON_UNIT_MISMATCH = "unit_mismatch"
REASON_SENTINEL = "sentinel_value"
REASON_STUCK = "stuck_sensor"
REASON_TARGET_TYPO_FIXED = "target_typo_fixed"

CHANGE_COLUMNS = ("row", "column", "original_value", "new_value", "reason_code")


def _empty_changes() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype="object") for name in CHANGE_COLUMNS})


def _change_rows(column: str, before: pd.Series, after: pd.Series, mask: pd.Series, reason: str) -> pd.DataFrame:
    """One row per value that changed: the row label, the column, the old and new value and the reason code."""
    if not bool(mask.any()):
        return _empty_changes()
    return pd.DataFrame({"row": before.index[mask], "column": column,
                         "original_value": before[mask].to_numpy(), "new_value": after[mask].to_numpy(),
                         "reason_code": reason})


def _concat_changes(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else _empty_changes()


def fix_distance_units(series: pd.Series, threshold: float, divisor: float) -> tuple[pd.Series, int]:
    """Values above ``threshold`` km were recorded in metres: divide them by ``divisor``."""
    out = series.astype(float).copy()
    mask = out.gt(threshold)
    out.loc[mask] = out.loc[mask] / divisor
    return out, int(mask.sum())


def replace_sentinels(series: pd.Series, sentinels: list[float]) -> tuple[pd.Series, int]:
    """Replace placeholder values (for example -999) with NaN."""
    out = series.astype(float).copy()
    mask = out.isin([float(s) for s in sentinels])
    out.loc[mask] = np.nan
    return out, int(mask.sum())


def mark_stuck_runs(series: pd.Series, min_run: int) -> tuple[pd.Series, int]:
    """A sensor stuck on one value shows up as a long run of identical readings: set them NaN.

    The rule looks at *runs* of consecutive equal values (in the order recorded), not at fixed
    row positions, so it works on any new batch.
    """
    out = series.astype(float).copy()
    run_id = out.ne(out.shift()).cumsum()
    run_length = out.groupby(run_id).transform("size")
    mask = run_length.ge(min_run) & out.notna()
    out.loc[mask] = np.nan
    return out, int(mask.sum())


def fix_target_typos(target: pd.Series, threshold: float, divisor: float) -> tuple[pd.Series, int]:
    """Waits above ``threshold`` minutes are 10x typos: divide them by ``divisor``."""
    out = target.astype(float).copy()
    mask = out.gt(threshold)
    out.loc[mask] = out.loc[mask] / divisor
    return out, int(mask.sum())


class _Step(BaseEstimator, TransformerMixin):
    """Base for stateless DataFrame-in, DataFrame-out cleaning steps.

    After ``transform``: ``n_changed_`` counts values changed (or rows flagged), ``changes_`` lists each changed value
    with its reason code, and ``flags_`` (flaggers only) maps the label of each flagged row to its reason code.
    """

    n_changed_: int = 0
    changes_: pd.DataFrame = _empty_changes()
    flags_: pd.Series = pd.Series(dtype="object")

    def fit(self, X: pd.DataFrame, y: Any = None) -> _Step:
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True  # stateless: nothing is learned, so the pipeline is always ready to use

    def get_feature_names_out(self, input_features: Any = None) -> Any:  # pragma: no cover
        return input_features


class UnitFixer(_Step):
    def __init__(self, column: str = "distance_km", threshold: float = 100, divisor: float = 1000):
        self.column = column
        self.threshold = threshold
        self.divisor = divisor

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        self.changes_ = _empty_changes()
        if self.column in out:
            before = out[self.column].astype(float)
            out[self.column], self.n_changed_ = fix_distance_units(
                out[self.column], self.threshold, self.divisor
            )
            self.changes_ = _change_rows(self.column, before, out[self.column], before.gt(self.threshold),
                                         REASON_UNIT_MISMATCH)
        return out


class SentinelRemover(_Step):
    def __init__(self, columns: tuple[str, ...] = ("avg_consult_min",), sentinels: tuple = (-999,)):
        self.columns = columns
        self.sentinels = sentinels

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        self.n_changed_ = 0
        parts: list[pd.DataFrame] = []
        for column in self.columns:
            if column in out:
                before = out[column].astype(float)
                out[column], n = replace_sentinels(out[column], list(self.sentinels))
                self.n_changed_ += n
                parts.append(_change_rows(column, before, out[column],
                                          before.isin([float(v) for v in self.sentinels]), REASON_SENTINEL))
        self.changes_ = _concat_changes(parts)
        return out


class StuckRunMarker(_Step):
    """Batch-only: needs rows in recorded order. A single request can never form a run."""

    def __init__(self, columns: tuple[str, ...] = ("lab_tests_pending",), min_run: int = 8):
        self.columns = columns
        self.min_run = min_run

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        self.n_changed_ = 0
        parts: list[pd.DataFrame] = []
        for column in self.columns:
            if column in out:
                before = out[column].astype(float)
                out[column], n = mark_stuck_runs(out[column], self.min_run)
                self.n_changed_ += n
                parts.append(_change_rows(column, before, out[column], before.notna() & out[column].isna(),
                                          REASON_STUCK))
        self.changes_ = _concat_changes(parts)
        return out


class TargetTypoFixer(_Step):
    """Training data only."""

    def __init__(self, column: str = "wait_min", threshold: float = 200, divisor: float = 10):
        self.column = column
        self.threshold = threshold
        self.divisor = divisor

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        self.changes_ = _empty_changes()
        if self.column in out:
            before = out[self.column].astype(float)
            out[self.column], self.n_changed_ = fix_target_typos(
                out[self.column], self.threshold, self.divisor
            )
            self.changes_ = _change_rows(self.column, before, out[self.column], before.gt(self.threshold),
                                         REASON_TARGET_TYPO_FIXED)
        return out


class _Flagger(_Step):
    """Flag rows whose ``column`` lies outside ``[low, high]``. A flagger NEVER changes a value.

    ``flags_`` maps the label of each flagged row to its reason code and ``n_changed_`` is the number flagged. With
    ``drop=True`` (batch use) the flagged rows are removed from the output so they cannot reach training; ``clean``
    writes them to quarantine with their original values. With ``drop=False`` (a single API request) the rows are
    returned untouched. Missing values are not flagged: the validation suite reports those.
    """

    reason_code = "implausible_value"

    def __init__(self, column: str, low: float | None, high: float | None, drop: bool = True):
        self.column = column
        self.low = low
        self.high = high
        self.drop = drop

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self.flags_ = pd.Series(dtype="object")
        self.n_changed_ = 0
        if self.column not in X:
            return X.copy()
        values = pd.to_numeric(X[self.column], errors="coerce")
        outside = pd.Series(False, index=X.index)
        if self.low is not None:
            outside |= values.lt(self.low)
        if self.high is not None:
            outside |= values.gt(self.high)
        self.flags_ = pd.Series(self.reason_code, index=X.index[outside], dtype="object")
        self.n_changed_ = int(outside.sum())
        return X.loc[~outside].copy() if self.drop else X.copy()


class TargetFlagger(_Flagger):
    """V4 counterpart of ``TargetTypoFixer``: a wait outside ``[low, high]`` minutes is flagged, never divided."""

    reason_code = REASON_TARGET_OUT_OF_RANGE

    def __init__(self, column: str = "wait_min", low: float | None = 0.0, high: float | None = 1440.0,
                 drop: bool = True):
        super().__init__(column, low, high, drop)


class DistanceFlagger(_Flagger):
    """V4 counterpart of ``UnitFixer``: a distance above ``high`` km (or below 0) is flagged, never divided."""

    reason_code = REASON_DISTANCE_IMPLAUSIBLE

    def __init__(self, column: str = "distance_km", low: float | None = 0.0, high: float | None = 100.0,
                 drop: bool = True):
        super().__init__(column, low, high, drop)


class DuplicateDropper(_Step):
    """Drop rows that are exact copies of an earlier row (including the record id)."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        before = len(X)
        out = X.drop_duplicates().reset_index(drop=True)
        self.n_changed_ = before - len(out)
        return out


@dataclass
class CleaningReport:
    steps: dict[str, int] = field(default_factory=dict)
    rows_before: int = 0
    rows_after: int = 0
    # rows a flagger sent to quarantine: the ORIGINAL row plus ``flagged_column`` and ``reason_code`` (empty in V3)
    quarantine: pd.DataFrame = field(default_factory=pd.DataFrame)
    # every value a step changed, with its reason code (CHANGE_COLUMNS); quarantined rows are not changed
    changes: pd.DataFrame = field(default_factory=_empty_changes)

    def as_dict(self) -> dict[str, Any]:
        return {"rows_before": self.rows_before, "rows_after": self.rows_after, **self.steps}


def build_cleaning_pipeline(cfg: dict, *, batch: bool = True, labelled: bool = False) -> Pipeline:
    """Cleaning pipeline from the config.

    ``batch=False`` is the API version (only stateless per-row fixes). ``batch=True`` adds the
    stuck-sensor rule and duplicate removal; ``labelled=True`` also handles the target.

    ``cleaning.distance_action`` / ``cleaning.target_action`` choose ``fix`` (default, V3: rescale the value) or
    ``flag`` (V4: never change the value, flag the row). ``cleaning.typo_rule_enabled: false`` skips the target-typo fix.
    """
    c = cfg["cleaning"]
    ranges = cfg.get("ranges", {})
    distance_flag = c.get("distance_action", "fix") == "flag"
    target_flag = c.get("target_action", "fix") == "flag"
    steps: list[tuple[str, _Step]] = [
        ("units", DistanceFlagger("distance_km", 0.0, float(ranges.get("distance_km_api_max", c["distance_unit_threshold"])),
                                  drop=batch)
         if distance_flag else
         UnitFixer("distance_km", c["distance_unit_threshold"], c["distance_unit_divisor"])),
        ("sentinels", SentinelRemover(tuple(c["sentinel_columns"]), tuple(c["sentinel_values"]))),
    ]
    if batch:
        steps.append(("stuck", StuckRunMarker(tuple(c["stuck_columns"]), c["stuck_min_run"])))
    if labelled:
        if target_flag:
            low, high = ranges.get("wait_min", (0.0, 1440.0))
            steps.append(("target", TargetFlagger(c["target_column"], float(low), float(high), drop=batch)))
        elif c.get("typo_rule_enabled", True):
            steps.append(
                ("target", TargetTypoFixer(c["target_column"], c["target_typo_threshold"],
                                           c["target_typo_divisor"]))
            )
    if batch:
        steps.append(("duplicates", DuplicateDropper()))
    return Pipeline(steps)


def clean(frame: pd.DataFrame, cfg: dict, *, labelled: bool = False,
          batch: bool = True) -> tuple[pd.DataFrame, CleaningReport]:
    """Run the cleaning pipeline and report what each rule changed.

    The report also carries ``quarantine`` (rows a flagger removed, with their original values and reason code) and
    ``changes`` (each changed value with its reason code), so no value changes without a recorded reason.
    """
    pipeline = build_cleaning_pipeline(cfg, batch=batch, labelled=labelled)
    flaggers = [step for _, step in pipeline.steps if isinstance(step, _Flagger)]
    if flaggers and not frame.index.is_unique:
        raise ValueError("flagging needs a unique row index so quarantined rows can be traced")
    out = pipeline.transform(frame)
    quarantined = []
    for step in flaggers:
        if len(step.flags_):
            rows = frame.loc[step.flags_.index].copy()      # the original values, before any step ran
            rows["flagged_column"] = step.column
            rows["reason_code"] = step.flags_.to_numpy()
            quarantined.append(rows)
    changes = [step.changes_ for _, step in pipeline.steps if len(step.changes_)]
    report = CleaningReport(
        steps={name: int(step.n_changed_) for name, step in pipeline.steps},
        rows_before=len(frame),
        rows_after=len(out),
        quarantine=pd.concat(quarantined) if quarantined else pd.DataFrame(),
        changes=_concat_changes(changes),
    )
    return out, report
