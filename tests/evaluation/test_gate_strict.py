"""Strict promotion gate (Mohita): silence is not a pass, and the verdict needs a confidence interval."""

import numpy as np
import pandas as pd
import pytest

from opd.config import load_config
from opd.evaluation import significance as sig
from opd.evaluation.gates import evaluate_promotion


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def metrics(mae, *, coverage=None, wings=None, departments=None, under=0.10):
    out = {"mae": mae, "underestimation_rate": under,
           "wing_mae": wings if wings is not None else {"Old Wing": mae, "New Wing": mae},
           "department_mae": departments if departments is not None else {"General": mae, "Paediatrics": mae}}
    if coverage is not None:
        out["coverage"] = coverage
    return out


def test_missing_group_fails(cfg):
    champion = metrics(10.0)
    lacking = metrics(7.0, coverage=0.8, wings={"Old Wing": 7.0})                 # New Wing missing
    decision = evaluate_promotion(lacking, champion, cfg)
    assert not decision.promote and decision.checks["no_wing_mae_regression"] is False
    assert any("missing for candidate" in r for r in decision.reasons)


def test_no_comparable_group_fails(cfg):
    decision = evaluate_promotion(metrics(7.0, coverage=0.8, departments={}), metrics(10.0), cfg)
    assert not decision.promote and decision.checks["no_department_mae_regression"] is False
    assert any("no comparable group" in r for r in decision.reasons)


def test_missing_coverage_fails(cfg):
    decision = evaluate_promotion(metrics(7.0), metrics(10.0), cfg)                # interval model reporting no coverage
    assert not decision.promote and decision.checks["coverage_in_band"] is False
    assert any("coverage not reported" in r for r in decision.reasons)
    assert evaluate_promotion(metrics(7.0), metrics(10.0), cfg, check_coverage=False).promote   # explicit opt-out


def _verdict(cfg, gap):
    dates = pd.to_datetime(np.repeat(pd.date_range("2026-04-01", periods=40).to_numpy(), 5))
    truth = np.random.default_rng(0).normal(80, 20, len(dates))
    return sig.compare(truth + 1, truth + 1 + gap, truth, dates, cfg)


def test_gate_uses_ci(cfg):
    good = metrics(7.0, coverage=0.8)
    better = _verdict(cfg, gap=4.0)                                                # clearly BETTER
    assert better["verdict"] == "BETTER"
    assert evaluate_promotion(good, metrics(10.0), cfg, significance=better).promote

    same = _verdict(cfg, gap=0.0)                                                  # NO DETECTABLE DIFFERENCE, delta 0
    assert same["verdict"] == sig.NO_DIFFERENCE and same["delta"] <= 0
    assert evaluate_promotion(good, metrics(10.0), cfg, significance=same).promote  # non-inferiority

    worse = dict(better, verdict="WORSE", delta=2.0, ci_low=1.0, ci_high=3.0)
    blocked = evaluate_promotion(good, metrics(10.0), cfg, significance=worse)
    assert not blocked.promote and blocked.checks["mae_ci"] is False

    unresolved = dict(better, verdict=sig.NO_DIFFERENCE, delta=0.4, ci_low=-1.0, ci_high=1.8)
    assert not evaluate_promotion(good, metrics(10.0), cfg, significance=unresolved).promote   # not shown non-inferior


def test_a_missing_significance_result_fails_when_required(cfg):
    decision = evaluate_promotion(metrics(7.0, coverage=0.8), metrics(10.0), cfg, require_significance=True)
    assert not decision.promote and decision.checks["mae_ci"] is False
    assert evaluate_promotion(metrics(7.0, coverage=0.8), metrics(10.0), cfg).promote          # default unchanged


def test_compare_in_report_matches_rows_by_record_id_and_uses_the_estimate(cfg):
    dates = pd.date_range("2026-04-01", periods=60).strftime("%Y-%m-%d").tolist()
    actual = np.random.default_rng(1).normal(80, 15, 60)

    def rows(name, p50, estimate=None):
        frame = pd.DataFrame({"candidate": name, "window": "2026-04", "record_id": [f"R{i}" for i in range(60)],
                              "date": dates, "actual": actual, "p10": p50, "p50": p50, "p90": p50})
        frame["estimate"] = estimate if estimate is not None else np.nan
        return frame

    predictions = pd.concat([rows("a", actual + 50, estimate=actual + 1), rows("b", actual + 5)], ignore_index=True)
    out = sig.compare_in_report(predictions, "a", "b", cfg)
    assert out["mae_a"] == pytest.approx(1.0) and out["mae_b"] == pytest.approx(5.0)   # a's estimate, not its p50
    with pytest.raises(ValueError, match="share no scored rows"):
        sig.compare_in_report(predictions, "a", "missing", cfg)
