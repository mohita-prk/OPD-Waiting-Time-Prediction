"""Data validation suite: schema, ranges and categories.

Used in three places: the ``prepare`` pipeline stage, CI, and (for single requests) the API.
Rules are general: no hard-coded row counts.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from opd.data.schema import (
    CATEGORIES,
    HARD_RANGES,
    ID_COLUMN,
    NULLABLE_FEATURES,
    NUMERIC_FEATURES,
    RAW_FEATURES,
    TARGET,
)


@dataclass(frozen=True)
class Issue:
    column: str
    rule: str
    detail: str
    rows: int = 0

    def __str__(self) -> str:
        suffix = f" ({self.rows} rows)" if self.rows else ""
        return f"{self.column}: {self.rule} - {self.detail}{suffix}"


class DataValidationError(ValueError):
    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("Data validation failed:\n  " + "\n  ".join(str(i) for i in issues))


StuckRule = tuple[tuple[str, ...], int]      # (columns to check, shortest run that counts as stuck)


def longest_identical_run(values: pd.Series) -> int:
    """Longest block of consecutive equal non-missing values, in row order."""
    if not values.notna().any():
        return 0
    group = (values != values.shift()).cumsum()
    sizes = values.groupby(group).transform("size")
    return int(sizes[values.notna()].max())


def validate_frame(frame: pd.DataFrame, *, labelled: bool = False, unique_ids: bool = False,
                   stuck: StuckRule | None = None,
                   wait_range: tuple[float, float] | None = None) -> list[Issue]:
    """Return every problem found (empty list means valid).

    ``wait_range`` overrides the target's (low, high) limits (for example ``TARGET_RANGE_BY_DATASET["clinic"]``);
    the default keeps the original ``HARD_RANGES`` wait limits.

    ``stuck`` turns on the repeated-value rule: a numeric column with ``min_run`` or more identical
    values in a row (in the frame's row order, so sort by date first) is reported. Leave it off to
    validate data before the cleaning step, which is what marks such runs as missing.
    """
    issues: list[Issue] = []
    required = list(RAW_FEATURES) + ([TARGET] if labelled else [])
    if unique_ids and ID_COLUMN not in frame.columns:
        required.append(ID_COLUMN)
    missing_columns = [c for c in required if c not in frame.columns]
    if missing_columns:
        return [Issue(c, "missing_column", "required column is absent") for c in missing_columns]
    if frame.empty:
        return [Issue("*", "empty", "frame has no rows")]

    for column in NUMERIC_FEATURES + ((TARGET,) if labelled else ()):
        values = pd.to_numeric(frame[column], errors="coerce")
        bad_type = int((values.isna() & frame[column].notna()).sum())
        if bad_type:
            issues.append(Issue(column, "not_numeric", "non-numeric values present", bad_type))
        n_missing = int(values.isna().sum()) - bad_type
        if n_missing and (column not in NULLABLE_FEATURES):
            issues.append(Issue(column, "missing_values", "column must be complete", n_missing))
        low, high = wait_range if (column == TARGET and wait_range is not None) else HARD_RANGES[column]
        outside = int(((values < low) | (values > high)).sum())
        if outside:
            issues.append(Issue(column, "out_of_range", f"outside [{low}, {high}]", outside))

    for column, allowed in CATEGORIES.items():
        unknown = frame[column].notna() & ~frame[column].isin(allowed)
        if unknown.any():
            seen = sorted(map(str, frame.loc[unknown, column].unique()))[:5]
            issues.append(Issue(column, "unknown_category", f"not in {list(allowed)}: {seen}",
                                int(unknown.sum())))
        if frame[column].isna().any():
            issues.append(Issue(column, "missing_values", "column must be complete",
                                int(frame[column].isna().sum())))

    if unique_ids and ID_COLUMN in frame and frame[ID_COLUMN].duplicated().any():
        issues.append(Issue(ID_COLUMN, "duplicate_ids", "record ids must be unique",
                            int(frame[ID_COLUMN].duplicated().sum())))

    if stuck is not None:
        columns, min_run = stuck
        for column in columns:
            if column in frame.columns:
                run = longest_identical_run(pd.to_numeric(frame[column], errors="coerce"))
                if run >= min_run:
                    issues.append(Issue(column, "stuck_run",
                                        f"{run} identical values in a row (limit {min_run - 1})", run))
    return issues


def assert_valid(frame: pd.DataFrame, *, labelled: bool = False, unique_ids: bool = False,
                 stuck: StuckRule | None = None, wait_range: tuple[float, float] | None = None) -> None:
    issues = validate_frame(frame, labelled=labelled, unique_ids=unique_ids, stuck=stuck, wait_range=wait_range)
    if issues:
        raise DataValidationError(issues)
