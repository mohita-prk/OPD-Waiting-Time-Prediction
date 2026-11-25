import pandas as pd
import pytest

from mp224.cleaning import MedianPreprocessor, normalize_distance, replace_target_typos
from mp224.validation import validate_cleaned_distance, validate_no_missing_model_inputs


def test_normal_distance_is_unchanged():
    result, count = normalize_distance(pd.Series([0.5, 40.0, 39.9]), 100, 1000)
    assert result.tolist() == [0.5, 40.0, 39.9]
    assert count == 0


def test_distance_threshold_exact_boundary_is_unchanged():
    result, count = normalize_distance(pd.Series([100.0, 100.1, 1000.0]), 100, 1000)
    assert result.tolist() == [100.0, 0.1001, 1.0]
    assert count == 2


def test_converted_distance_matches_kilometres():
    result, count = normalize_distance(pd.Series([500.0, 7800.0, 39900.0]), 100, 1000)
    assert result.tolist() == [0.5, 7.8, 39.9]
    assert count == 3


def test_distance_validation_rejects_negative_and_unconverted_values():
    with pytest.raises(ValueError):
        validate_cleaned_distance(pd.Series([-1.0, 10.0]))
    with pytest.raises(ValueError):
        validate_cleaned_distance(pd.Series([20.0, 500.0]))


def test_target_correction_for_twelve_sized_rule():
    original = pd.Series([540, 73, 300, 920])
    corrected, count = replace_target_typos(original, 200, 10)
    assert corrected.tolist() == [54.0, 73.0, 30.0, 92.0]
    assert count == 3


def test_median_imputer_is_fitted_only_on_train():
    train = pd.DataFrame({"avg_consult_min": [10.0, 12.0, None, 20.0]})
    later = pd.DataFrame({"avg_consult_min": [100.0, None]})
    preprocessor = MedianPreprocessor(["avg_consult_min"]).fit(train)
    result = preprocessor.transform(later)
    assert result["avg_consult_min"].tolist() == [100.0, 12.0]
    assert later["avg_consult_min"].isna().sum() == 1


def test_missing_model_input_validation():
    frame = pd.DataFrame({"patients_ahead": [1], "lab_tests_pending": [None]})
    with pytest.raises(ValueError):
        validate_no_missing_model_inputs(frame, ["patients_ahead", "lab_tests_pending"])
