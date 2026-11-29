"""Drift monitoring and retraining policy (Mohita)."""

import numpy as np
import pandas as pd
import pytest

from opd.config import load_config
from opd.monitoring.drift import calculate_psi, chi2_drift, drift_report, ks_drift
from opd.monitoring.retrain_policy import should_retrain


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def frame(seed, shift=0.0, n=400):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "patients_ahead": rng.integers(0, 80, n) + shift,
        "doctors_on_duty": rng.integers(1, 11, n),
        "arrival_hour": rng.integers(8, 18, n),
        "avg_consult_min": rng.uniform(4, 20, n),
        "lab_tests_pending": rng.integers(0, 40, n),
        "distance_km": rng.uniform(0.5, 40, n),
    })


def test_same_distribution_is_stable():
    result = calculate_psi(frame(1)["patients_ahead"], frame(2)["patients_ahead"])
    assert result["psi"] < 0.1 and result["out_of_range"] < 0.05


def test_shifted_distribution_is_an_alert_and_reports_out_of_range():
    result = calculate_psi(frame(1)["patients_ahead"], frame(2, shift=40)["patients_ahead"])
    assert result["psi"] > 0.25
    assert result["out_of_range"] > 0.4          # many values above anything seen in training


def test_psi_rejects_empty_input():
    with pytest.raises(ValueError):
        calculate_psi(pd.Series([], dtype=float), pd.Series([1.0]))


def test_report_flags_only_the_drifted_feature(cfg):
    report = drift_report(frame(1), frame(2, shift=40), cfg)
    assert report["status"] == "alert"
    assert report["alert_features"] == ["patients_ahead"]
    assert report["features"]["doctors_on_duty"]["status"] == "stable"


def test_report_with_too_few_rows_is_insufficient(cfg):
    assert drift_report(frame(1), frame(2, n=5), cfg)["status"] == "insufficient_data"


def test_same_distribution_is_not_drift():
    result = ks_drift(frame(1)["patients_ahead"], frame(2)["patients_ahead"])
    assert result["method"] == "ks_2samp" and result["status"] == "stable"
    assert not result["drifted"] and result["p_value"] > 0.05


def test_shifted_distribution_is_drift():
    result = ks_drift(frame(1)["patients_ahead"], frame(2, shift=40)["patients_ahead"])
    assert result["drifted"] and result["status"] == "alert" and result["p_value"] <= 0.05


def test_fewer_than_30_rows_is_insufficient_not_drift():
    shifted = frame(2, shift=40, n=29)["patients_ahead"]
    result = ks_drift(frame(1)["patients_ahead"], shifted)
    assert result["status"] == "insufficient" and not result["drifted"]
    assert ks_drift(shifted, frame(1)["patients_ahead"])["status"] == "insufficient"
    cats = pd.Series(["Old Wing"] * 29)
    assert chi2_drift(pd.Series(["New Wing"] * 400), cats)["status"] == "insufficient"


def test_categorical_shift_is_detected_and_same_mix_is_not():
    rng = np.random.default_rng(3)
    names = ["Old Wing", "New Wing", "Annexe"]
    ref = pd.Series(rng.choice(names, 400, p=[0.4, 0.4, 0.2]))
    same = pd.Series(rng.choice(names, 400, p=[0.4, 0.4, 0.2]))
    shifted = pd.Series(rng.choice(names, 400, p=[0.1, 0.3, 0.6]))
    assert not chi2_drift(ref, same)["drifted"]
    result = chi2_drift(ref, shifted)
    assert result["drifted"] and result["method"] == "chi2_contingency" and result["p_value"] <= 0.05


def test_report_flags_a_categorical_shift(cfg):
    rng = np.random.default_rng(4)
    names = ["Old Wing", "New Wing", "Annexe"]
    ref = frame(1).assign(wing=rng.choice(names, 400, p=[0.4, 0.4, 0.2]))
    cur = frame(1).assign(wing=rng.choice(names, 400, p=[0.1, 0.3, 0.6]))
    report = drift_report(ref, cur, cfg)
    assert "wing" in report["alert_features"]


def test_large_reference_uses_the_normalised_wasserstein_rule():
    big = frame(1, n=1500)["patients_ahead"]
    same = ks_drift(big, frame(2, n=400)["patients_ahead"])
    assert same["method"] == "wasserstein_normalised" and same["p_value"] is None
    assert same["statistic"] < 0.1 and not same["drifted"]
    shifted = ks_drift(big, frame(2, shift=40, n=400)["patients_ahead"])
    assert shifted["statistic"] >= 0.1 and shifted["drifted"]
    # the threshold is relative to the reference spread: a 5-unit shift on std ~23 is below 0.1
    small_shift = ks_drift(big, frame(2, shift=2, n=400)["patients_ahead"])
    assert not small_shift["drifted"]


def test_psi_is_kept_as_a_secondary_field(cfg):
    report = drift_report(frame(1), frame(2, shift=40), cfg)
    feature = report["features"]["patients_ahead"]
    assert feature["psi"] > 0.25 and feature["out_of_range"] > 0.4
    assert feature["psi_status"] == "alert" and report["max_psi"] == feature["psi"]
    assert report["psi_alert_features"] == ["patients_ahead"]


def test_policy_retrains_on_drift(cfg):
    drift = drift_report(frame(1), frame(2, shift=40), cfg)
    decision = should_retrain(drift, None, cfg)
    assert decision.retrain and "patients_ahead" in decision.reasons[0]


def test_policy_retrains_when_live_coverage_collapses(cfg):
    stable = drift_report(frame(1), frame(2), cfg)
    assert not should_retrain(stable, {"n_feedback": 100, "coverage": 0.8}, cfg).retrain
    assert should_retrain(stable, {"n_feedback": 100, "coverage": 0.5}, cfg).retrain


def test_policy_ignores_live_metrics_with_too_little_feedback(cfg):
    stable = drift_report(frame(1), frame(2), cfg)
    assert not should_retrain(stable, {"n_feedback": 3, "coverage": 0.0}, cfg).retrain
    assert not should_retrain(None, None, cfg).retrain


def test_cli_database_path_feeds_live_metrics(cfg, tmp_path, monkeypatch):
    """--source database passes live coverage to the policy, so the coverage rule is reachable."""
    from opd.cli import drift as drift_cli
    from opd.serving.store import Store

    url = f"sqlite:///{(tmp_path / 'live.db').as_posix()}"
    store = Store(url)
    inputs = frame(7, n=30)
    inputs["department"] = "General"
    inputs["wing"] = "New Wing"
    for i, row in enumerate(inputs.to_dict("records")):
        request_id = f"req-{i:04d}"
        store.log_prediction({
            "request_id": request_id, "created_at": "2026-11-26T00:00:00Z", "inputs": row,
            "wing": "New Wing", "p10": 40.0, "p50": 60.0, "p90": 80.0, "estimate": 60.0,
            "p10_raw": 40.0, "p50_raw": 60.0, "p90_raw": 80.0, "bias_minutes": 0.0,
            "model_version": "t", "model_kind": "hybrid"})
        store.record_outcome(request_id, 60.0 if i % 2 == 0 else 200.0)   # 15 inside, 15 outside
    store.engine.dispose()

    monkeypatch.setattr(drift_cli, "load_reference", lambda _cfg, _months: frame(1))
    result = drift_cli.run("database", tmp_path / "out", database_url=url)

    assert result["live_metrics"]["n_feedback"] == 30
    assert result["live_metrics"]["coverage"] == pytest.approx(0.5)
    assert result["decision"]["retrain"] is True
    assert any("coverage" in reason for reason in result["decision"]["reasons"])
    assert (tmp_path / "out" / "drift_report.json").exists()


# ----------------------------------------------------------------------- multiple testing (Holm-Bonferroni)
def test_holm_adjustment_matches_the_textbook_values():
    from opd.monitoring.drift import holm_adjust

    assert holm_adjust([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])      # step-down, then running max
    assert holm_adjust([0.5, 0.9]) == pytest.approx([1.0, 1.0])                      # capped at 1
    assert holm_adjust([0.0004]) == [0.0004] and holm_adjust([]) == []


def _null_report_flags(method: str, trials: int = 150) -> float:
    """Share of drift checks that flag at least one feature when NOTHING has changed (same distribution)."""
    import copy

    from opd.config import load_config
    from opd.monitoring.drift import drift_report

    cfg = copy.deepcopy(load_config())
    cfg["monitoring"]["multiple_testing"] = method
    rng = np.random.default_rng(11)
    flagged = 0
    for _ in range(trials):
        frames = [pd.DataFrame({f: rng.normal(50, 10, 300) for f in cfg["monitoring"]["features"]}) for _ in range(2)]
        for frame in frames:
            frame["wing"] = rng.choice(["Old Wing", "New Wing", "Annexe"], 300)
            frame["department"] = rng.choice(["General", "Paediatrics"], 300)
        flagged += bool(drift_report(frames[0], frames[1], cfg)["drifted_features"])
    return flagged / trials


def test_correction_removes_the_chance_flags_that_eight_tests_produce():
    uncorrected, corrected = _null_report_flags("none"), _null_report_flags("holm")
    assert uncorrected > 0.20                      # about 1 - 0.95**8 = 0.34 with no real drift: the problem is real
    assert corrected < 0.10                        # Holm keeps the family-wise false-alarm rate near 5%


def test_a_real_shift_survives_the_correction():
    from opd.config import load_config
    from opd.monitoring.drift import drift_report

    cfg = load_config()
    rng = np.random.default_rng(3)
    names = cfg["monitoring"]["features"]
    reference = pd.DataFrame({f: rng.normal(50, 10, 300) for f in names})
    current = pd.DataFrame({f: rng.normal(50, 10, 250) for f in names})
    current["patients_ahead"] += 15                                                  # a real shift in one feature
    for frame in (reference, current):
        frame["wing"], frame["department"] = "Old Wing", "General"
    report = drift_report(reference, current, cfg)
    assert report["drifted_features"] == ["patients_ahead"]
    feature = report["features"]["patients_ahead"]
    assert feature["p_adjusted"] >= feature["p_value"] and feature["drifted"] is True


def test_unknown_multiple_testing_method_is_rejected():
    from opd.monitoring.drift import apply_multiple_testing

    with pytest.raises(ValueError, match="unknown multiple_testing"):
        apply_multiple_testing({"a": {"p_value": 0.01, "drifted": True, "status": "alert"}}, "bonferroni-ish")


def test_the_replay_summary_handles_numeric_and_categorical_features():
    """Regression: opd.cli.simulate crashed because categorical features have no PSI. It must not."""
    from opd.cli.simulate import drift_summary
    from opd.config import load_config
    from opd.monitoring.drift import drift_report

    cfg = load_config()
    rng = np.random.default_rng(2)
    frames = []
    for _ in range(2):
        frame = pd.DataFrame({f: rng.normal(50, 10, 120) for f in cfg["monitoring"]["features"]})
        frame["wing"], frame["department"] = rng.choice(["Old Wing", "New Wing"], 120), rng.choice(["General", "Paediatrics"], 120)
        frames.append(frame)
    summary = drift_summary(drift_report(frames[0], frames[1], cfg))
    assert {"status", "alert_features", "drifted_features", "p_adjusted", "psi", "out_of_range"} <= set(summary)
    assert "wing" in summary["p_adjusted"] and "wing" not in summary["psi"]
    assert set(summary["psi"]) == set(cfg["monitoring"]["features"])
