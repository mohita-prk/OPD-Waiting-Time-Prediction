"""Paired challenger-versus-champion report (plan S6): day-block CI, the protocol verdict vocabulary, the minimum-n refusal."""

import numpy as np
import pandas as pd
import pytest

from opd.config import load_config
from opd.serving.shadow_report import (
    INSUFFICIENT_EVIDENCE,
    MIN_PAIRED_OUTCOMES,
    paired_report,
    shadow_report_v4,
)
from opd.serving.store import Store


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="v4")


def paired(n, champion_error, challenger_error, *, days=20, champion_width=20.0, challenger_width=30.0,
           actual_outcomes=None):
    """``n`` requests spread over ``days`` days. Errors are signed offsets of each arm's median from the actual wait."""
    actual = np.full(n, 50.0)
    champion_error = np.broadcast_to(np.asarray(champion_error, dtype=float), n)
    challenger_error = np.broadcast_to(np.asarray(challenger_error, dtype=float), n)
    day = np.arange(n) % days + 1
    frame = pd.DataFrame({
        "request_id": [f"r{i:05d}" for i in range(n)],
        "created_at": [f"2026-11-{d:02d}T10:00:00Z" for d in day],
        "p10": 50.0 + champion_error - champion_width / 2, "p50": 50.0 + champion_error,
        "p90": 50.0 + champion_error + champion_width / 2, "estimate": 50.0 + champion_error,
        "champion_version": "c1",
        "challenger_p10": 50.0 + challenger_error - challenger_width / 2, "challenger_p50": 50.0 + challenger_error,
        "challenger_p90": 50.0 + challenger_error + challenger_width / 2, "challenger_estimate": 50.0 + challenger_error,
        "challenger_version": "n1", "actual_wait_min": actual})
    if actual_outcomes is not None:
        frame.loc[actual_outcomes:, "actual_wait_min"] = np.nan
    return frame


def test_minimum_paired_outcomes_is_100():
    assert MIN_PAIRED_OUTCOMES == 100


def test_fewer_than_100_paired_outcomes_gives_no_verdict(cfg):
    result = paired_report(paired(99, 10.0, 1.0), cfg)
    assert result["verdict"] is None and result["status"] == "insufficient_evidence"
    assert INSUFFICIENT_EVIDENCE in result["message"] and result["n_paired"] == 99
    assert "ci_low" not in result                                          # no interval is offered either
    assert "champion_coverage" in result and result["width_ratio"] == pytest.approx(1.5)   # descriptive numbers still shown


def test_exactly_100_paired_outcomes_gives_a_verdict(cfg):
    assert paired_report(paired(100, 10.0, 1.0), cfg)["verdict"] == "BETTER"


def test_unpaired_rows_do_not_count(cfg):
    result = paired_report(paired(150, 10.0, 1.0, actual_outcomes=99), cfg)       # 150 shadowed, only 99 with an outcome
    assert result["n_shadow"] == 150 and result["n_paired"] == 99 and result["verdict"] is None


def test_no_rows_at_all(cfg):
    result = paired_report(paired(0, 0.0, 0.0), cfg)
    assert result["verdict"] is None and result["n_paired"] == 0 and INSUFFICIENT_EVIDENCE in result["message"]


def test_better_when_the_whole_interval_is_below_zero_and_the_gain_is_at_least_5_percent(cfg):
    result = paired_report(paired(200, 10.0, 5.0), cfg)
    assert result["verdict"] == "BETTER" and result["ci_high"] < 0
    assert result["delta_mae"] == pytest.approx(-5.0) and result["relative_improvement"] == pytest.approx(0.5)
    assert result["champion_mae"] == pytest.approx(10.0) and result["challenger_mae"] == pytest.approx(5.0)


def test_a_significant_gain_below_5_percent_is_not_better(cfg):
    result = paired_report(paired(200, 10.0, 9.8), cfg)               # CI entirely below 0 but only a 2% gain
    assert result["ci_high"] < 0 and result["relative_improvement"] == pytest.approx(0.02)
    assert result["verdict"] == "NO DETECTABLE DIFFERENCE"
    assert "cannot be detected" in result["message"]


def test_worse_when_the_interval_is_above_zero(cfg):
    result = paired_report(paired(200, 5.0, 10.0), cfg)
    assert result["verdict"] == "WORSE" and result["ci_low"] > 0


def test_no_detectable_difference_when_the_interval_contains_zero(cfg):
    errors = np.where(np.arange(200) % 2 == 0, 10.0, 8.0)               # challenger +-2 around the champion: paired diff mean 0
    swing = np.where(np.arange(200) % 4 < 2, 2.0, -2.0)
    result = paired_report(paired(200, errors, errors + swing), cfg)
    assert result["ci_low"] <= 0 <= result["ci_high"] and result["verdict"] == "NO DETECTABLE DIFFERENCE"


def test_coverage_of_each_arm_and_the_width_ratio(cfg):
    n = 200
    frame = paired(n, 0.0, 0.0, champion_width=20.0, challenger_width=40.0)
    frame.loc[:49, ["challenger_p10", "challenger_p90"]] = [[60.0, 70.0]] * 50       # 50 of 200 challenger ranges miss
    result = paired_report(frame, cfg)
    assert result["champion_coverage"] == 1.0 and result["challenger_coverage"] == pytest.approx(0.75)
    expected_ratio = ((150 * 40.0 + 50 * 10.0) / 200) / 20.0
    assert result["width_ratio"] == pytest.approx(expected_ratio)


def test_the_interval_is_a_day_block_bootstrap_not_an_iid_one(cfg):
    """Two days only: the bootstrap resamples whole days, so identical days give a zero-width interval, not a shrinking one."""
    frame = paired(200, 10.0, 5.0, days=2)
    result = paired_report(frame, cfg)
    assert result["n_days"] == 2 and result["ci_low"] == pytest.approx(-5.0) and result["ci_high"] == pytest.approx(-5.0)


def test_report_over_the_database(cfg, tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 's.db').as_posix()}")
    for i in range(3):
        rid = f"req-{i:05d}"
        store.log_prediction({
            "request_id": rid, "created_at": "2026-11-27T10:00:00Z", "inputs": {}, "wing": "Old Wing",
            "p10": 40.0, "p50": 50.0, "p90": 60.0, "estimate": 52.0, "p10_raw": 40.0, "p50_raw": 50.0, "p90_raw": 60.0,
            "bias_minutes": 0.0, "model_version": "c1", "model_kind": "hybrid"})
        store.log_challenger_v4(rid, "n1", "hybrid", 41.0, 49.0, 70.0, 55.0)
        store.record_outcome(rid, 50.0)
    result = shadow_report_v4(store, cfg)
    assert result["n_shadow"] == 3 and result["n_paired"] == 3 and result["verdict"] is None
    assert result["champion_version"] == "c1" and result["challenger_version"] == "n1"
    assert result["width_ratio"] == pytest.approx(29.0 / 20.0)
