"""cli/v4_exceedance_check.py: year refusal, statistics helpers and a full run on a tiny hand-made frame.
The test that needs the CDC files skips when they are absent."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from opd.cli import nhamcs_native as nn
from opd.cli import v4_exceedance_check as check
from opd.config import project_root
from opd.data import nhamcs


def fake_visits(n_hospitals=40, per=30, seed=0) -> pd.DataFrame:
    """Invented rows in the column layout of ``nhamcs.load_visits`` (no CDC data; the wait depends a little on triage)."""
    rng = np.random.default_rng(seed)
    hospital = np.repeat(np.arange(1, n_hospitals + 1), per)
    n = len(hospital)
    triage = rng.integers(1, 6, n).astype(float)
    effect = rng.normal(0, 0.4, n_hospitals)[hospital - 1]
    wait = np.round(np.exp(3.4 + 0.25 * (triage - 3) + effect + rng.normal(0, 0.9, n)))
    return pd.DataFrame({
        "record_id": [f"N{i:06d}" for i in range(n)], "hospital": hospital, "hospital_key": [f"2019:{h}" for h in hospital],
        "region": (hospital % 4 + 1).astype(float), "metro": rng.integers(1, 3, n).astype(float),
        "month": rng.integers(1, 13, n).astype(float), "weekday": rng.integers(1, 8, n).astype(float),
        "arrival_hour": rng.integers(0, 24, n).astype(float), "age": rng.integers(1, 90, n).astype(float),
        "sex": rng.integers(1, 3, n).astype(float), "ambulance": rng.integers(1, 3, n).astype(float),
        "triage": triage, "injury": rng.integers(0, 2, n).astype(float), "weight": 1000.0, check.TARGET: wait})


def small_settings(reps=60):
    settings = check.load_settings()
    settings.update(n_splits=3, bootstrap={"reps": reps, "seed": settings["seed"]})
    settings["hgb"] = {**settings["hgb"], "max_iter": 30}
    return settings


# ------------------------------------------------------------------------------------------ refusal
@pytest.mark.parametrize("year", [2020, 2021, 2022, 2018, 0])
def test_other_years_are_refused_before_any_file_is_opened(year, monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("a file was touched")

    monkeypatch.setattr(nhamcs, "load_visits", boom)
    monkeypatch.setattr(nhamcs, "load_raw", boom)
    monkeypatch.setattr(nhamcs, "available", boom)
    assert check.main(["--year", str(year)]) == 2
    assert "REFUSED" in capsys.readouterr().err
    with pytest.raises(check.Refused) as caught:
        check.require_development_year(year)
    assert caught.value.code == 2


def test_year_2019_is_the_development_year():
    assert check.require_development_year(2019) == 2019


# ------------------------------------------------------------------------------------------ statistics
def test_weighted_auc_matches_scikit_learn_with_ties_and_with_weights():
    rng = np.random.default_rng(0)
    score = np.round(rng.uniform(size=300), 1)                # many ties
    y = (rng.uniform(size=300) < 0.3 + 0.4 * score).astype(float)
    _, inverse = np.unique(score, return_inverse=True)
    n_unique = int(inverse.max()) + 1
    assert check.weighted_auc(inverse, n_unique, y, np.ones(300)) == pytest.approx(roc_auc_score(y, score))
    w = rng.integers(0, 4, 300).astype(float)
    assert check.weighted_auc(inverse, n_unique, y, w) == pytest.approx(roc_auc_score(y, score, sample_weight=w))
    assert np.isnan(check.weighted_auc(inverse, n_unique, np.zeros(300), np.ones(300)))


def test_cluster_bootstrap_ci_for_the_auc_contains_the_point_value_for_an_informative_score():
    rng = np.random.default_rng(1)
    hospital = np.repeat(np.arange(30), 40)
    score = rng.uniform(size=len(hospital))
    y = (rng.uniform(size=len(hospital)) < score).astype(float)
    boot = nn.ClusterBootstrap(hospital, 200, 20261128)
    result = check.auc_with_ci(score, y, boot)
    assert result["ci_low"] <= result["value"] <= result["ci_high"] and result["value"] == pytest.approx(roc_auc_score(y, score))
    assert result["value"] > 0.6


def test_ratio_and_skill_helpers():
    hospital = np.repeat(np.arange(20), 10)
    boot = nn.ClusterBootstrap(hospital, 100, 1)
    hit = np.zeros(200)
    hit[::2] = 1
    out = check.ratio_with_ci(hit, np.ones(200), boot)
    assert out["value"] == 0.5 and out["numerator"] == 100 and out["denominator"] == 200
    assert check.ratio_with_ci(hit, np.zeros(200), boot)["value"] is None
    skill = check.skill_with_ci(np.full(200, 0.5), np.full(200, 1.0), boot)
    assert skill["value"] == pytest.approx(0.5) and skill["ci_low"] == pytest.approx(0.5)


def test_reliability_has_ten_bins_with_counts_that_sum_to_n():
    rng = np.random.default_rng(2)
    p = rng.uniform(size=500)
    rel = check.reliability(p, (rng.uniform(size=500) < p).astype(float))
    assert len(rel) == 10 and sum(r["n"] for r in rel) == 500
    assert [r["decile"] for r in rel] == list(range(1, 11))
    assert all(r["mean_predicted"] <= nxt["mean_predicted"] for r, nxt in zip(rel, rel[1:], strict=False))


# ------------------------------------------------------------------------------------------ a full small run
@pytest.fixture(scope="module")
def result():
    return check.run(fake_visits(), small_settings())


def test_run_reports_every_threshold_with_the_required_fields(result):
    assert set(result["thresholds"]) == {"gt_60", "gt_120", "gt_200"}
    assert result["thresholds"]["gt_200"]["configured"] is False and result["thresholds"]["gt_60"]["configured"] is True
    for m in result["thresholds"].values():
        assert 0 <= m["base_rate"] <= 1 and m["n"] == result["n_rows"] == 1200
        assert {"value", "ci_low", "ci_high"} <= set(m["auc_clamped"])
        assert set(m["brier"]) == {"raw", "clamped", "reference_train_base_rate"}
        assert {"value", "ci_low", "ci_high"} <= set(m["brier_skill_clamped"])
        assert len(m["reliability_clamped"]) == 10 and sum(r["n"] for r in m["reliability_clamped"]) == m["n"]


def test_run_scores_every_row_once_from_models_that_did_not_see_its_hospital(result):
    assert result["n_hospitals"] == 40 and sum(f["n_test_rows"] for f in result["folds"]) == 1200
    for fold in result["folds"]:
        assert fold["n_calibration_hospitals"] >= 1 and fold["n_fit_hospitals"] >= 1
        assert fold["n_fit_hospitals"] + fold["n_calibration_hospitals"] + fold["n_test_hospitals"] == 40


def test_warning_counts_are_consistent(result):
    w = result["long_wait_warning"]
    assert w["probability_threshold"] == 0.2 and w["threshold_minutes"] == 120
    rate = w["warning_rate"]
    assert rate["numerator"] == w["n_flagged"] and rate["value"] == pytest.approx(w["n_flagged"] / w["n"])
    for entry in w["by_true_wait"].values():
        assert entry["n_true_positive"] + entry["n_missed"] == entry["n_true_long"]
        assert entry["n_true_positive"] + entry["n_false_alarm"] == entry["n_flagged"] == w["n_flagged"]
        if entry["sensitivity"]["value"] is not None:
            assert entry["sensitivity"]["value"] == pytest.approx(entry["n_true_positive"] / entry["n_true_long"])
        if entry["ppv"]["value"] is not None:
            assert entry["ppv"]["value"] == pytest.approx(entry["n_true_positive"] / entry["n_flagged"])


def test_clamped_probabilities_do_not_increase_with_the_threshold(result):
    rate = [result["thresholds"][k]["mean_predicted_clamped"] for k in ("gt_60", "gt_120", "gt_200")]
    assert rate[0] >= rate[1] >= rate[2]


def test_the_readme_is_generated_from_the_json_and_carries_the_labels(result):
    text = check.render_md(json.loads(json.dumps(check._plain(result))))
    assert "REAL DATA" in text and "NHAMCS 2019" in text and "development data" in text
    assert "NO queue columns" in text and check.CI_LABEL in text
    for t in ("60", "120", "200 (extra)"):
        assert f"| {t}" in text
    assert "Warning rate" in text and "Sensitivity" in text


def test_the_fixed_values_come_from_the_config_files():
    s = check.load_settings()
    assert s["long_wait"] == {"threshold_minutes": 120.0, "probability_threshold": 0.2}
    assert s["thresholds"] == [60.0, 120.0, 200.0] and s["bootstrap"] == {"reps": 10000, "seed": 20261128}
    assert s["seed"] == 20261128 and s["n_splits"] == 5 and s["calibration_hospital_share"] == 0.25
    assert s["hgb"]["max_leaf_nodes"] == 4


# ------------------------------------------------------------------------------------------ the saved result (skips until it exists)
def test_the_saved_report_matches_its_json_when_present():
    json_path = project_root() / check.OUT_JSON
    md_path = project_root() / check.OUT_MD
    if not (json_path.is_file() and md_path.is_file()):
        pytest.skip("the exceedance check has not been run yet")
    assert md_path.read_text(encoding="utf-8") == check.render_md(json.loads(json_path.read_text(encoding="utf-8")))
