"""Validation suite (Mohita)."""

import numpy as np
import pandas as pd
import pytest

from opd.config import load_config
from opd.data.cleaning import clean
from opd.data.validation import DataValidationError, assert_valid, validate_frame


def rules(issues):
    return {(i.column, i.rule) for i in issues}


def test_valid_frame_has_no_issues(synthetic_frame):
    assert validate_frame(synthetic_frame, labelled=True) == []


def test_distance_in_metres_is_caught(synthetic_frame):
    frame = synthetic_frame.copy()
    frame.loc[0, "distance_km"] = 12400
    assert ("distance_km", "out_of_range") in rules(validate_frame(frame, labelled=True))


def test_zero_doctors_and_bad_hour_are_caught(synthetic_frame):
    frame = synthetic_frame.copy()
    frame.loc[0, "doctors_on_duty"] = 0
    frame.loc[1, "arrival_hour"] = 25
    found = rules(validate_frame(frame, labelled=True))
    assert ("doctors_on_duty", "out_of_range") in found
    assert ("arrival_hour", "out_of_range") in found


def test_unknown_category_missing_column_and_non_numeric(synthetic_frame):
    frame = synthetic_frame.copy()
    frame.loc[0, "wing"] = "Basement"
    frame["patients_ahead"] = frame["patients_ahead"].astype(object)
    frame.loc[1, "patients_ahead"] = "many"
    found = rules(validate_frame(frame, labelled=True))
    assert ("wing", "unknown_category") in found
    assert ("patients_ahead", "not_numeric") in found
    assert ("department", "missing_column") in rules(
        validate_frame(frame.drop(columns="department"), labelled=True))


def test_only_imputable_columns_may_be_missing(synthetic_frame):
    frame = synthetic_frame.copy()
    frame.loc[0, "avg_consult_min"] = np.nan
    frame.loc[1, "lab_tests_pending"] = np.nan
    assert validate_frame(frame, labelled=True) == []
    frame.loc[2, "patients_ahead"] = np.nan
    assert ("patients_ahead", "missing_values") in rules(validate_frame(frame, labelled=True))


def test_duplicate_ids_only_checked_when_asked(synthetic_frame):
    frame = pd.concat([synthetic_frame, synthetic_frame.iloc[[0]]], ignore_index=True)
    assert validate_frame(frame, labelled=True) == []
    assert ("record_id", "duplicate_ids") in rules(
        validate_frame(frame, labelled=True, unique_ids=True))


def test_assert_valid_raises_with_all_messages(synthetic_frame):
    frame = synthetic_frame.copy()
    frame.loc[0, "wait_min"] = 99999
    frame.loc[1, "wing"] = "Basement"
    with pytest.raises(DataValidationError) as error:
        assert_valid(frame, labelled=True)
    assert len(error.value.issues) == 2


def test_target_not_required_for_unlabelled(synthetic_frame):
    assert validate_frame(synthetic_frame.drop(columns="wait_min"), labelled=False) == []


def test_real_project_data_passes_validation():
    cfg = load_config()
    root = cfg["paths"]
    from opd.config import project_root

    base = project_root()
    for name in root["labelled_files"]:
        frame = pd.read_csv(base / root["processed_dir"] / name)
        assert_valid(frame, labelled=True, unique_ids=True)
    holdout = pd.read_csv(base / root["holdout_raw"])
    cleaned, _ = clean(holdout, cfg, labelled=False)
    assert_valid(cleaned, labelled=False, unique_ids=True)


def test_stuck_run_is_reported(synthetic_frame):
    """A block of identical readings is an issue once the rule is switched on, and only then."""
    frame = synthetic_frame.copy()
    frame["lab_tests_pending"] = (frame["lab_tests_pending"] % 20).astype(float)   # no natural long runs
    frame.loc[frame.index[40:52], "lab_tests_pending"] = 20.0                      # 12 in a row
    rule = (("lab_tests_pending",), 8)
    found = validate_frame(frame, labelled=True, stuck=rule)
    assert ("lab_tests_pending", "stuck_run") in rules(found)
    assert [i.rows for i in found if i.rule == "stuck_run"] == [12]
    assert validate_frame(frame, labelled=True) == []                              # off by default
    frame.loc[frame.index[40:52], "lab_tests_pending"] = np.nan                    # what cleaning does
    assert validate_frame(frame, labelled=True, stuck=rule) == []


def test_short_runs_and_gaps_are_not_stuck(synthetic_frame):
    frame = synthetic_frame.copy()
    frame["lab_tests_pending"] = (frame["lab_tests_pending"] % 20).astype(float)
    frame.loc[frame.index[10:17], "lab_tests_pending"] = 5.0                       # 7 in a row: allowed
    frame.loc[[frame.index[9], frame.index[17]], "lab_tests_pending"] = 6.0        # neighbours differ
    frame.loc[frame.index[30:50], "lab_tests_pending"] = np.nan                    # missing is not a run
    assert validate_frame(frame, labelled=True, stuck=(("lab_tests_pending",), 8)) == []


def test_missing_id_column_is_reported(synthetic_frame):
    frame = synthetic_frame.drop(columns="record_id")
    assert ("record_id", "missing_column") in rules(
        validate_frame(frame, labelled=True, unique_ids=True))
    assert validate_frame(frame, labelled=True) == []                              # not required otherwise
