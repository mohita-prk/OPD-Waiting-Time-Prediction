"""Confidence intervals and verdicts (Mohita)."""

import numpy as np
import pandas as pd
import pytest

from opd.config import load_config
from opd.evaluation import significance as sig


@pytest.fixture(scope="module")
def cfg():
    config = load_config()
    config["evaluation"]["bootstrap"] = {"block_days": 3, "reps": 2000, "seed": 7}    # fewer reps: faster tests
    return config


def days(n_days=40, per_day=5):
    return pd.to_datetime(np.repeat(pd.date_range("2026-04-01", periods=n_days).to_numpy(), per_day))


def test_identical_predictions_give_a_zero_interval_and_no_detectable_difference(cfg):
    dates = days()
    truth = np.random.default_rng(0).normal(80, 20, len(dates))
    out = sig.compare(truth + 3, truth + 3, truth, dates, cfg)
    assert out["ci_low"] == out["ci_high"] == out["delta"] == 0.0
    assert out["verdict"] == sig.NO_DIFFERENCE


def test_a_clear_gap_is_better_and_the_reverse_is_worse(cfg):
    dates = days()
    truth = np.random.default_rng(1).normal(80, 20, len(dates))
    close, far = truth + 1, truth + 5                      # A is off by 1, B by 5
    better = sig.compare(close, far, truth, dates, cfg)
    assert better["verdict"] == sig.BETTER and better["delta"] == pytest.approx(-4.0) and better["ci_high"] < 0
    assert better["relative_improvement"] == pytest.approx(0.8)
    assert sig.compare(far, close, truth, dates, cfg)["verdict"] == sig.WORSE


def test_a_significant_but_small_gain_is_not_called_better(cfg):
    """BETTER also needs the 5% relative gain from the gate: 1% cannot pass however tight the interval."""
    dates = days()
    truth = np.random.default_rng(2).normal(80, 20, len(dates))
    out = sig.compare(truth + 9.9, truth + 10.0, truth, dates, cfg)
    assert out["ci_high"] < 0 and out["relative_improvement"] < 0.05 and out["verdict"] == sig.NO_DIFFERENCE


def test_the_same_seed_gives_identical_output_and_another_seed_does_not(cfg):
    dates = days()
    values = np.random.default_rng(3).normal(0, 5, len(dates))
    first = sig.day_block_bootstrap(values, dates, block_days=3, reps=500, seed=11)
    assert first == sig.day_block_bootstrap(values, dates, block_days=3, reps=500, seed=11)
    assert first["ci_low"] != sig.day_block_bootstrap(values, dates, block_days=3, reps=500, seed=12)["ci_low"]


def test_block_length_one_is_an_iid_bootstrap_over_days():
    dates = days(n_days=30, per_day=4)
    values = np.random.default_rng(4).normal(0, 5, len(dates))
    out = sig.day_block_bootstrap(values, dates, block_days=1, reps=4000, seed=5)
    sums, counts = sig._daily(values, dates)
    rng = np.random.default_rng(5)
    draws = rng.integers(0, len(sums), size=(4000, len(sums)))
    manual = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    assert out["ci_low"] == pytest.approx(np.percentile(manual, 2.5))
    assert out["ci_high"] == pytest.approx(np.percentile(manual, 97.5))


def test_autocorrelated_days_widen_the_block_interval_relative_to_iid():
    """Positive day-to-day dependence is what the block bootstrap is for: L = 7 must not be narrower than L = 1."""
    n_days = 90
    rng = np.random.default_rng(6)
    level = np.cumsum(rng.normal(0, 1, n_days))              # a slowly wandering daily mean
    dates = days(n_days=n_days, per_day=1)
    values = level + rng.normal(0, 0.3, n_days)
    narrow = sig.day_block_bootstrap(values, dates, block_days=1, reps=3000, seed=1)
    wide = sig.day_block_bootstrap(values, dates, block_days=7, reps=3000, seed=1)
    assert (wide["ci_high"] - wide["ci_low"]) > (narrow["ci_high"] - narrow["ci_low"])


def test_row_weighted_mean_and_counts():
    dates = pd.to_datetime(["2026-04-01"] * 3 + ["2026-04-02"])
    out = sig.day_block_bootstrap([1.0, 1.0, 1.0, 9.0], dates, block_days=1, reps=100, seed=0)
    assert out["mean"] == pytest.approx(3.0) and out["n_rows"] == 4 and out["n_days"] == 2


def test_coverage_interval_and_sensitivity(cfg):
    dates = days()
    inside = np.random.default_rng(8).random(len(dates)) < 0.8
    cov = sig.coverage_ci(inside, dates, cfg)
    assert cov["ci_low"] <= cov["coverage"] <= cov["ci_high"] and 0.7 < cov["coverage"] < 0.9
    truth = np.random.default_rng(9).normal(80, 20, len(dates))
    result = sig.sensitivity(truth + 1, truth + 5, truth, dates, cfg)
    assert set(result["runs"]) == {1, 3, 7} and result["robust"] is True
