import pandas as pd
import pytest

from mp224.features import PERMITTED_FEATURES, build_preprocessor, validate_features


def test_exact_eight_feature_contract():
    assert PERMITTED_FEATURES == [
        "patients_ahead",
        "doctors_on_duty",
        "arrival_hour",
        "avg_consult_min",
        "lab_tests_pending",
        "distance_km",
        "department",
        "wing",
    ]


def test_forbidden_columns_are_rejected():
    frame = pd.DataFrame(columns=["record_id"] + PERMITTED_FEATURES)
    with pytest.raises(ValueError, match="Forbidden model columns"):
        validate_features(frame)


def test_missing_features_are_rejected():
    frame = pd.DataFrame({"patients_ahead": [1]})
    with pytest.raises(ValueError, match="Missing prediction features"):
        validate_features(frame)


def test_preprocessor_fits_only_supplied_training_rows():
    train = pd.DataFrame(
        {
            "patients_ahead": [10, 20, None],
            "doctors_on_duty": [2, 3, 4],
            "arrival_hour": [9, 10, 11],
            "avg_consult_min": [10.0, 12.0, 14.0],
            "lab_tests_pending": [5, 10, 15],
            "distance_km": [1.0, 2.0, 3.0],
            "department": ["General", "Paediatrics", "Orthopaedics"],
            "wing": ["Old Wing", "New Wing", "Annexe"],
        }
    )
    transformed = build_preprocessor().fit_transform(train)
    assert transformed.shape[0] == 3
