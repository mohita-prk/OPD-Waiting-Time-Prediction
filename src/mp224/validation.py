"""Validation helpers for cleaned OPD Pulse datasets."""

from __future__ import annotations

import pandas as pd


def validate_cleaned_distance(distance: pd.Series) -> None:
    if (distance > 100).any():
        raise ValueError("distance_km contains values above 100 after normalization")
    if distance.lt(0).any():
        raise ValueError("distance_km contains negative values")


def validate_no_missing_model_inputs(frame: pd.DataFrame, model_columns: list[str]) -> None:
    missing = frame[model_columns].isna().sum()
    if missing.any():
        raise ValueError(f"Missing model inputs remain: {missing[missing.gt(0)].to_dict()}")


def validate_target_corrections(
    original: pd.Series,
    corrected: pd.Series,
    threshold: float,
    divisor: float,
) -> None:
    suspicious = original.loc[original.gt(threshold)]
    if len(suspicious) != 12:
        raise ValueError(
            f"Expected 12 training target corrections, found {len(suspicious)}"
        )

    for idx in original.index:
        if original.loc[idx] > threshold:
            expected = original.loc[idx] / divisor
            if abs(corrected.loc[idx] - expected) > 1e-9:
                raise ValueError(f"Incorrect target correction at index {idx}")

    if corrected.gt(threshold).any():
        raise ValueError("A corrected training target remains above 200")
