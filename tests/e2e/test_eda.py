"""EDA command (Mohita): runs on the real labelled files and finds what the data review found."""

import json

import numpy as np
import pandas as pd
import pytest

from opd.cli import eda


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    out = tmp_path_factory.mktemp("eda")
    result = eda.run(out)
    return out, result


def test_report_files_and_keys_exist(report):
    out, result = report
    for name in ("eda.json", "eda.md", "target_by_month.png", "missingness.png", "feature_shift.png"):
        assert (out / name).stat().st_size > 0, name
    on_disk = json.loads((out / "eda.json").read_text(encoding="utf-8"))
    for view in ("raw", "labelled"):
        for key in ("rows", "exact_duplicate_rows", "record_id_unique", "missing_rate", "longest_run",
                    "equal_to_train_median", "distinct_values", "target", "shift_jan_jun_vs_jul_aug"):
            assert key in on_disk[view], (view, key)
    assert {row["column"] for row in on_disk["leakage_table"]} >= {"wait_min", "wait_min_original", "source"}


def test_finds_the_imputation_footprints_in_the_real_data(report):
    """A 108-row block of lab_tests_pending equal to the column median, and 66 rows of avg_consult_min at 12.5."""
    _, result = report
    raw = result["raw"]
    assert raw["longest_run"]["lab_tests_pending"] == 108
    assert raw["equal_to_train_median"]["avg_consult_min"] == 66
    assert raw["median"]["lab_tests_pending"] == 20.0
    assert raw["rows"] == 1300 and raw["record_id_unique"] and raw["exact_duplicate_rows"] == 0


def test_the_july_shift_is_in_the_queue_not_the_other_inputs(report):
    _, result = report
    shift = result["raw"]["shift_jan_jun_vs_jul_aug"]
    assert shift["patients_ahead"]["ks_statistic"] > 0.4
    assert shift["patients_ahead"]["max_jul_aug"] > shift["patients_ahead"]["max_jan_jun"]
    for column in ("doctors_on_duty", "arrival_hour", "avg_consult_min", "distance_km"):
        assert shift[column]["ks_statistic"] < 0.1, column


def test_longest_identical_run_counts_blocks_and_nan_breaks_them():
    assert eda.longest_identical_run(pd.Series([1, 1, 1, 2, 2, 3])) == 3
    assert eda.longest_identical_run(pd.Series([5, 5, np.nan, 5, 5])) == 2
    assert eda.longest_identical_run(pd.Series([], dtype=float)) == 0
    assert eda.longest_identical_run(pd.Series([7.0])) == 1
