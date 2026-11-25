from pathlib import Path

import pandas as pd
import yaml

from mp224.cleaning import MedianPreprocessor, clean_train, clean_unlabeled
from mp224.pipeline import get_project_root
from mp224.validation import validate_target_corrections


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_params() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "params.yaml").read_text(encoding="utf-8"))


def make_training_frame(row_count: int = 470) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": [f"S{index:04d}" for index in range(row_count)],
            "date": pd.date_range("2025-01-01", periods=row_count).astype(str),
            "patients_ahead": [10] * row_count,
            "doctors_on_duty": [4] * row_count,
            "arrival_hour": [9] * row_count,
            "avg_consult_min": [12.5] * row_count,
            "lab_tests_pending": [20] * row_count,
            "distance_km": [10.0] * row_count,
            "department": ["General"] * row_count,
            "wing": ["Old Wing"] * row_count,
            "wait_min": [60.0] * row_count,
        }
    )


def make_unlabeled_frame(include_target: bool = True) -> pd.DataFrame:
    data = {
        "record_id": ["L0001", "L0002"],
        "date": ["2025-03-01", "2025-03-02"],
        "patients_ahead": [10, 12],
        "doctors_on_duty": [4, 3],
        "arrival_hour": [9, 10],
        "avg_consult_min": [-999.0, 15.0],
        "lab_tests_pending": [None, 20.0],
        "distance_km": [2500.0, 12.0],
        "department": ["General", "Cardiology"],
        "wing": ["Old Wing", "New Wing"],
    }
    if include_target:
        data["wait_min"] = [216.0, 207.0]
    return pd.DataFrame(data)


def test_project_root_is_independent_of_working_directory():
    assert get_project_root() == PROJECT_ROOT


def test_cleaning_transforms_generated_data():
    params = load_params()
    train = make_training_frame()
    train.loc[1] = train.loc[0]
    train.loc[2, "avg_consult_min"] = -999.0
    train.loc[3, "distance_km"] = 2500.0
    train.loc[10:21, "wait_min"] = [250.0 + 10 * index for index in range(12)]
    train.loc[360:469, "lab_tests_pending"] = 27.0

    cleaned, stats = clean_train(train, params)
    original_targets = cleaned["wait_min_original"]

    assert stats.duplicate_rows_removed == 1
    assert len(cleaned) == len(train) - 1
    assert stats.distance_values_converted == 1
    assert cleaned.loc[cleaned["record_id"].eq("S0003"), "distance_km"].item() == 2.5
    assert stats.sentinel_values_replaced == 1
    assert cleaned.loc[cleaned["record_id"].eq("S0002"), "avg_consult_min"].isna().all()
    assert stats.stuck_sensor_values_marked_missing == 110
    stuck_rows = cleaned.loc[
        cleaned["record_id"].str.slice(1).astype(int).between(360, 469)
    ]
    assert len(stuck_rows) == 110
    assert stuck_rows["lab_tests_pending"].isna().all()
    assert stats.target_values_corrected == 12
    validate_target_corrections(
        original_targets,
        cleaned["wait_min"],
        params["cleaning"]["target_typo_threshold"],
        params["cleaning"]["target_correction_divisor"],
    )

    later = make_unlabeled_frame()
    cleaned_later, counts = clean_unlabeled(later, params)
    assert counts["target_values_corrected"] == 0
    assert cleaned_later["wait_min"].tolist() == later["wait_min"].tolist()


def test_train_fitted_medians_are_reused_for_generated_frames():
    params = load_params()
    train = make_training_frame()
    train.loc[2, "avg_consult_min"] = -999.0
    train.loc[0, "lab_tests_pending"] = None
    train_cleaned, _ = clean_train(train, params)
    later_cleaned, _ = clean_unlabeled(make_unlabeled_frame(), params)
    holdout_cleaned, _ = clean_unlabeled(
        make_unlabeled_frame(include_target=False), params
    )

    preprocessor = MedianPreprocessor(
        ["avg_consult_min", "lab_tests_pending"]
    ).fit(train_cleaned)

    assert preprocessor.imputer.statistics_.tolist() == [12.5, 20.0]
    later_transformed = preprocessor.transform(later_cleaned)
    holdout_transformed = preprocessor.transform(holdout_cleaned)
    assert later_transformed["avg_consult_min"].isna().sum() == 0
    assert later_transformed["lab_tests_pending"].isna().sum() == 0
    assert holdout_transformed["avg_consult_min"].isna().sum() == 0
    assert holdout_transformed["lab_tests_pending"].isna().sum() == 0


def test_deterministic_in_memory_rerun():
    params = load_params()
    train = make_training_frame()
    train.loc[1] = train.loc[0]
    train.loc[2, "avg_consult_min"] = -999.0
    train.loc[3, "distance_km"] = 2500.0
    train.loc[10:21, "wait_min"] = [250.0 + 10 * index for index in range(12)]
    train.loc[360:469, "lab_tests_pending"] = 27.0
    later = make_unlabeled_frame()
    holdout = make_unlabeled_frame(include_target=False)

    first_train, first_stats = clean_train(train, params)
    first_later, first_later_counts = clean_unlabeled(later, params)
    first_holdout, first_holdout_counts = clean_unlabeled(holdout, params)
    second_train, second_stats = clean_train(train, params)
    second_later, second_later_counts = clean_unlabeled(later, params)
    second_holdout, second_holdout_counts = clean_unlabeled(holdout, params)

    assert first_train.equals(second_train)
    assert first_later.equals(second_later)
    assert first_holdout.equals(second_holdout)
    assert first_stats == second_stats
    assert first_later_counts == second_later_counts
    assert first_holdout_counts == second_holdout_counts
