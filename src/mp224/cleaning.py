"""Reusable, deterministic cleaning operations for OPD Pulse datasets."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.impute import SimpleImputer


@dataclass
class CleaningStats:
    duplicate_rows_removed: int = 0
    target_values_corrected: int = 0
    distance_values_converted: int = 0
    sentinel_values_replaced: int = 0
    stuck_sensor_values_marked_missing: int = 0


def normalize_distance(distance: pd.Series, threshold_km: float = 100, divisor: float = 1000) -> tuple[pd.Series, int]:
    """Convert metre-like values above the threshold to kilometres."""
    result = distance.astype(float).copy()
    mask = result.gt(threshold_km)
    result.loc[mask] = result.loc[mask] / divisor
    return result, int(mask.sum())


def replace_target_typos(target: pd.Series, threshold: float = 200, divisor: float = 10) -> tuple[pd.Series, int]:
    """Correct target values identified as 10x typos."""
    result = target.astype(float).copy()
    mask = result.gt(threshold)
    result.loc[mask] = result.loc[mask] / divisor
    return result, int(mask.sum())


def clean_train(train: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, CleaningStats]:
    """Clean training data while preserving identifiers and the original target."""
    cleaning = config["cleaning"]
    stats = CleaningStats()
    cleaned = train.copy()

    if "record_id" in cleaned:
        cleaned["record_id"] = cleaned["record_id"].astype(str)

    cleaned["distance_km"], stats.distance_values_converted = normalize_distance(
        cleaned["distance_km"],
        cleaning["distance_metre_threshold_km"],
        cleaning["distance_metre_divisor"],
    )

    if cleaning["target_column"] in cleaned:
        cleaned["wait_min_original"] = cleaned[cleaning["target_column"]].copy()
        cleaned[cleaning["target_column"]], stats.target_values_corrected = replace_target_typos(
            cleaned[cleaning["target_column"]],
            cleaning["target_typo_threshold"],
            cleaning["target_correction_divisor"],
        )

    sentinel_mask = cleaned[cleaning["sentinel_column"]].eq(cleaning["sentinel_value"])
    stats.sentinel_values_replaced = int(sentinel_mask.sum())
    cleaned.loc[sentinel_mask, cleaning["sentinel_column"]] = float("nan")

    start = cleaning["stuck_sensor_start_index"]
    end = cleaning["stuck_sensor_end_index"]
    stuck_mask = pd.Series(False, index=cleaned.index)
    stuck_mask.iloc[start:end + 1] = cleaned.iloc[start:end + 1][cleaning["stuck_sensor_column"]].eq(
        cleaning["stuck_sensor_value"]
    ).values
    stats.stuck_sensor_values_marked_missing = int(stuck_mask.sum())
    cleaned.loc[stuck_mask, cleaning["stuck_sensor_column"]] = pd.NA

    before_duplicate_count = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    stats.duplicate_rows_removed = before_duplicate_count - len(cleaned)
    return cleaned, stats


def clean_unlabeled(
    frame: pd.DataFrame,
    config: dict,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply repeatable distance and missing-value markers to later or holdout data."""
    cleaning = config["cleaning"]
    cleaned = frame.copy()
    counts: dict[str, int] = {}

    cleaned["distance_km"], counts["distance_values_converted"] = normalize_distance(
        cleaned["distance_km"],
        cleaning["distance_metre_threshold_km"],
        cleaning["distance_metre_divisor"],
    )

    sentinel_mask = cleaned[cleaning["sentinel_column"]].eq(cleaning["sentinel_value"])
    counts["sentinel_values_replaced"] = int(sentinel_mask.sum())
    cleaned.loc[sentinel_mask, cleaning["sentinel_column"]] = float("nan")

    if cleaning["target_column"] in cleaned:
        cleaned["wait_min_original"] = cleaned[cleaning["target_column"]].copy()
        counts["target_values_corrected"] = 0

    return cleaned, counts


class MedianPreprocessor:
    """Fit median imputation on training data and reuse it for later/holdout."""

    def __init__(self, columns: list[str]):
        self.columns = columns
        self.imputer = SimpleImputer(strategy="median")
        self.fitted = False

    def fit(self, frame: pd.DataFrame) -> "MedianPreprocessor":
        self.imputer.fit(frame[self.columns])
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("MedianPreprocessor must be fitted before transform")
        transformed = frame.copy()
        transformed[self.columns] = self.imputer.transform(transformed[self.columns])
        return transformed
