"""Orchestrate read-only cleaning of OPD Pulse raw CSV datasets."""

from __future__ import annotations

from pathlib import Path
from collections import Counter

import pandas as pd
import yaml

from mp224.cleaning import MedianPreprocessor, clean_train, clean_unlabeled
from mp224.validation import (
    validate_cleaned_distance,
    validate_no_missing_model_inputs,
    validate_target_corrections,
)


def load_params(project_root: Path) -> dict:
    with (project_root / "params.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def get_project_root() -> Path:
    """Resolve the repository root independently of the current working directory."""
    return Path(__file__).resolve().parents[2]


def run(project_root: Path) -> dict:
    params = load_params(project_root)
    raw_dir = project_root / params["data"]["raw_dir"]
    processed_dir = project_root / params["data"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(raw_dir / params["data"]["train_file"])
    later = pd.read_csv(raw_dir / params["data"]["later_file"])
    holdout = pd.read_csv(raw_dir / params["data"]["holdout_file"])

    train_before = len(train)
    later_before = len(later)
    holdout_before = len(holdout)

    train_clean, train_stats = clean_train(train, params)
    later_clean, later_counts = clean_unlabeled(later, params)
    holdout_clean, holdout_counts = clean_unlabeled(holdout, params)

    imputation_columns = [
        params["cleaning"]["sentinel_column"],
        params["cleaning"]["stuck_sensor_column"],
    ]
    preprocessor = MedianPreprocessor(imputation_columns).fit(train_clean)
    imputation_medians = {
        column: float(value)
        for column, value in zip(imputation_columns, preprocessor.imputer.statistics_)
    }
    train_clean = preprocessor.transform(train_clean)
    later_clean = preprocessor.transform(later_clean)
    holdout_clean = preprocessor.transform(holdout_clean)

    model_columns = params["model"]["feature_columns"]

    validate_cleaned_distance(train_clean["distance_km"])
    validate_cleaned_distance(later_clean["distance_km"])
    validate_cleaned_distance(holdout_clean["distance_km"])
    validate_no_missing_model_inputs(train_clean, model_columns)
    validate_no_missing_model_inputs(later_clean, model_columns)
    validate_no_missing_model_inputs(holdout_clean, model_columns)

    if "wait_min_original" in train_clean:
        validate_target_corrections(
            train_clean["wait_min_original"],
            train_clean["wait_min"],
            params["cleaning"]["target_typo_threshold"],
            params["cleaning"]["target_correction_divisor"],
        )

    train_clean.to_csv(processed_dir / "train_cleaned.csv", index=False)
    later_clean.to_csv(processed_dir / "later_cleaned.csv", index=False)
    holdout_clean.to_csv(processed_dir / "holdout_features_cleaned.csv", index=False)

    stuck_rows = train.iloc[360:470].loc[
        train.iloc[360:470]["lab_tests_pending"].eq(
            params["cleaning"]["stuck_sensor_value"]
        )
    ]
    stuck_id_counts = Counter(stuck_rows["record_id"].tolist())
    stuck_duplicate_ids = {
        str(record_id): int(count)
        for record_id, count in sorted(stuck_id_counts.items())
        if count > 1
    }

    summary = {
        "before": {
            "train_rows": train_before,
            "later_rows": later_before,
            "holdout_rows": holdout_before,
        },
        "after": {
            "train_rows": len(train_clean),
            "later_rows": len(later_clean),
            "holdout_rows": len(holdout_clean),
        },
        "issues": {
            "record_id": "excluded from model features; identifier preserved in cleaned datasets",
            "duplicate_rows_removed": train_stats.duplicate_rows_removed,
            "target_values_corrected": train_stats.target_values_corrected,
            "distance_values_converted": train_stats.distance_values_converted,
            "sentinel_values_replaced": train_stats.sentinel_values_replaced,
            "stuck_sensor_values_marked_missing": train_stats.stuck_sensor_values_marked_missing,
            "later_target_values_corrected": later_counts["target_values_corrected"],
            "spelling_variants": "absent in train, later, and holdout",
            "stuck_positions": list(range(360, 470)),
            "stuck_indices": "360-469 inclusive",
            "stuck_row_count": 110,
            "stuck_record_ids": [
                str(value)
                for value in sorted(stuck_id_counts)
            ],
            "stuck_unique_record_id_count": len(stuck_id_counts),
            "stuck_duplicate_record_ids": stuck_duplicate_ids,
            "imputation": "median fitted only on cleaned training data",
            "imputation_columns": imputation_columns,
            "imputation_medians": imputation_medians,
        },
    }

    with (project_root / "reports" / "cleaning_summary.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(summary, handle, sort_keys=False)

    return summary


if __name__ == "__main__":
    project_root = get_project_root()
    print(yaml.safe_dump(run(project_root), sort_keys=False))
