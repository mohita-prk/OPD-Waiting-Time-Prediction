"""Pipeline stages on the real project data (Mohita): prepare, drift, retraining decision."""

import json

import pandas as pd
import pytest

from opd.cli import drift as drift_cli
from opd.cli.prepare import prepare
from opd.config import load_config, project_root
from opd.data.validation import assert_valid


@pytest.fixture(scope="module")
def prepared():
    return prepare()


def test_prepare_builds_the_labelled_table_in_date_order(prepared):
    work = project_root() / load_config()["paths"]["work_dir"]
    labelled = pd.read_csv(work / "labelled.csv")
    assert prepared["labelled_rows"] == len(labelled) == 1300
    assert prepared["labelled_by_source"] == {"train": 1000, "later": 300}
    assert labelled["date"].is_monotonic_increasing
    assert_valid(labelled, labelled=True, unique_ids=True)
    assert {"train", "later"} == set(labelled["source"])


def test_labelled_has_no_stuck_runs(prepared):
    """The 108-row block of lab_tests_pending (equal to the median) must not reach training."""
    work = project_root() / load_config()["paths"]["work_dir"]
    labelled = pd.read_csv(work / "labelled.csv")
    lab = labelled["lab_tests_pending"]
    run_id = lab.ne(lab.shift()).cumsum()
    run_length = lab.groupby(run_id).transform("size")
    assert prepared["labelled_cleaning"]["stuck"] == 108
    assert int(lab.isna().sum()) == 108
    assert run_length[lab.notna()].max() < load_config()["cleaning"]["stuck_min_run"]
    assert len(labelled) == 1300                                     # marked missing, nothing dropped


def test_waits_above_the_threshold_are_quarantined_not_changed(prepared):
    work = project_root() / load_config()["paths"]["work_dir"]
    quarantine = pd.read_csv(work / "quarantine.csv")
    labelled = pd.read_csv(work / "labelled.csv").set_index("record_id")
    assert prepared["quarantine_rows"] == len(quarantine) == 2
    assert set(quarantine["record_id"]) == {"R20005", "R20126"}
    assert (quarantine["reason"] == "wait_above_typo_threshold").all()
    assert (labelled.loc[quarantine["record_id"], "wait_min"].to_numpy() == quarantine["wait_min"].to_numpy()).all()


def test_prepare_is_deterministic(prepared):
    again = prepare()
    assert again["labelled_sha256"] == prepared["labelled_sha256"]
    assert again["holdout_sha256"] == prepared["holdout_sha256"]


def test_prepare_cleans_the_holdout_without_losing_rows(prepared):
    assert prepared["holdout_rows"] == prepared["holdout_cleaning"]["rows_after"] == 250


def test_drift_detector_flags_sep_vs_jan_jun(prepared, tmp_path):
    """Specification change (S8): the default reference is now Jul-Aug; this keeps the old check
    by passing the Jan-Jun reference explicitly."""
    result = drift_cli.run("holdout", tmp_path, reference_months=[1, 2, 3, 4, 5, 6])
    assert result["drift"]["status"] == "alert"
    assert "patients_ahead" in result["drift"]["alert_features"]
    assert result["drift"]["features"]["patients_ahead"]["out_of_range"] > 0.4
    assert result["decision"]["retrain"] is True
    saved = json.loads((tmp_path / "drift_report.json").read_text())
    assert saved["decision"]["retrain"] is True


def test_default_reference_is_jul_aug(prepared, tmp_path):
    months = load_config()["monitoring"]["reference_months"]
    assert months == [7, 8]
    result = drift_cli.run("holdout", tmp_path)
    assert result["reference"]["months"] == [7, 8]
    assert result["reference"]["n_rows"] == 300         # the 141 July + 159 August labelled rows


def test_drift_is_quiet_for_features_that_did_not_move(prepared, tmp_path):
    features = drift_cli.run("holdout", tmp_path)["drift"]["features"]
    assert features["doctors_on_duty"]["status"] == "stable"
    assert features["avg_consult_min"]["status"] == "stable"
