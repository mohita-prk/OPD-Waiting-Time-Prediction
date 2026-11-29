"""Conformal calibration, online bias correction and the full candidates (Rohan)."""

import copy

import numpy as np
import pandas as pd
import pytest
from helpers import linear_frame

from opd.calibration.combine import combine
from opd.calibration.conformal import ConformalCQR, conformity_scores
from opd.calibration.online_bias import OnlineBias, next_bias
from opd.config import load_config
from opd.evaluation.backtest import run_backtest
from opd.models.candidates import HybridCandidate
from opd.serving.candidates import ConformalCandidate, OnlineCandidate

SMALL = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
         "l2_regularization": 1.0}


def overconfident_intervals(n, seed, width=6.0, noise=10.0):
    """Truth ~ N(100, noise); the 'model' claims a much narrower range than it should."""
    rng = np.random.default_rng(seed)
    y = rng.normal(100, noise, n)
    return np.full(n, 100 - width), np.full(n, 100 + width), y


def test_conformal_restores_the_target_coverage_that_the_model_lacks():
    """The guarantee is on average over calibration sets (a single unlucky draw can fall short)."""
    low, high, y = overconfident_intervals(500, 1)
    assert np.mean((y >= low) & (y <= high)) < 0.6          # the raw range is overconfident

    coverages = []
    for seed in range(40):
        cal_low, cal_high, cal_y = overconfident_intervals(300, 100 + seed)
        conformal = ConformalCQR(alpha=0.2, window=300).fit(cal_low, cal_high, cal_y)
        test_low, test_high, test_y = overconfident_intervals(3000, 500 + seed)
        new_low, new_high = conformal.adjust(test_low, test_high)
        coverages.append(np.mean((test_y >= new_low) & (test_y <= new_high)))
    assert 0.79 <= np.mean(coverages) <= 0.84


def test_conformal_shrinks_an_overly_wide_range_but_never_inverts_it():
    rng = np.random.default_rng(0)
    y = rng.normal(100, 2, 300)
    conformal = ConformalCQR(0.2, 300).fit(np.full(300, 50.0), np.full(300, 150.0), y)
    assert conformal.q_hat < 0
    low, high = conformal.adjust(np.array([50.0]), np.array([150.0]))
    assert 1.0 <= low[0] <= high[0] < 150


def test_conformal_without_scores_changes_nothing_and_window_forgets_old_scores():
    conformal = ConformalCQR(0.2, window=50)
    assert conformal.q_hat == 0.0
    conformal.add_scores([100.0] * 50)
    assert conformal.q_hat == 100.0
    conformal.add_scores([-5.0] * 50)                       # the old scores fall out of the window
    assert conformal.q_hat == -5.0 and conformal.n == 50


def test_conformal_scores_are_negative_inside_and_positive_outside():
    scores = conformity_scores([50, 50, 50], [100, 100, 100], [75, 120, 30])
    assert scores[0] < 0 < scores[1] and scores[2] > 0
    assert scores[1] == pytest.approx(20) and scores[2] == pytest.approx(20)


def test_conformal_rejects_a_bad_alpha():
    with pytest.raises(ValueError):
        ConformalCQR(alpha=1.5)


def test_first_outcomes_count_fully_then_the_weight_settles_at_lambda():
    assert next_bias(0.0, 0, 30.0, lam=0.1, cap=60) == 30.0           # first outcome: full weight
    assert next_bias(30.0, 1, 30.0, lam=0.1, cap=60) == pytest.approx(30.0)
    assert next_bias(0.0, 50, 100.0, lam=0.1, cap=60) == pytest.approx(10.0)   # steady state: 10%


def test_bias_is_capped():
    assert next_bias(55.0, 100, 500.0, lam=0.5, cap=60) == 60.0
    assert next_bias(-55.0, 100, -500.0, lam=0.5, cap=60) == -60.0


def test_bias_tracks_a_wing_shift_and_leaves_other_wings_alone():
    bias = OnlineBias(lam=0.1, cap=60)
    for _ in range(40):
        bias.update("New Wing", 45.0)
        bias.update("Old Wing", 0.0)
    assert bias.get("New Wing") == pytest.approx(45.0, abs=1.0)
    assert bias.get("Old Wing") == pytest.approx(0.0, abs=1e-9)
    assert bias.get("Annexe") == 0.0


def test_combine_orders_the_range_and_leans_the_headline_upward():
    low, mid, high, estimate = combine([40, 40], [60, 60], [90, 90], bias=[0, 10], q_hat=5, blend=0.25)
    assert (low <= mid).all() and (mid <= estimate).all() and (estimate <= high).all()
    assert low[0] == 35 and high[0] == 95 and mid[1] == 70
    assert estimate[0] == pytest.approx(60 + 0.25 * 35)


def test_combine_never_goes_below_the_minimum_and_never_inverts():
    low, mid, high, estimate = combine(2.0, 3.0, 4.0, q_hat=-10.0, minimum=1.0)
    assert low >= 1.0 and low <= mid <= high and estimate <= high


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    cfg["model"]["hgb"].update(SMALL)
    cfg["features"]["use_calendar"] = False
    return cfg


def shifted_frame():
    """Linear world where the New Wing jumps by 40 minutes from July onwards (like the real data)."""
    frame = linear_frame(n=900, seed=3, months=8)
    july = pd.to_datetime(frame["date"]).dt.month >= 7
    frame.loc[july & (frame["wing"] == "New Wing"), "wait_min"] += 40
    return frame


def test_calibrated_pipeline_covers_close_to_the_target_even_after_a_shift(cfg):
    factories = {"raw": lambda: HybridCandidate(cfg), "conformal": lambda: ConformalCandidate(cfg),
                 "online": lambda: OnlineCandidate(cfg)}
    report = run_backtest(factories, shifted_frame(), cfg, first_month=5, last_month=8,
                          include_legacy=False)
    assert report.pooled["conformal"]["coverage"] > report.pooled["raw"]["coverage"] - 0.02
    assert report.pooled["online"]["coverage"] > 0.7


def test_online_correction_cuts_the_error_on_the_shifted_wing(cfg):
    factories = {"conformal": lambda: ConformalCandidate(cfg), "online": lambda: OnlineCandidate(cfg)}
    report = run_backtest(factories, shifted_frame(), cfg, first_month=7, last_month=8,
                          include_legacy=False)
    static = report.pooled["conformal"]["wing_mae"]["New Wing"]
    online = report.pooled["online"]["wing_mae"]["New Wing"]
    assert online < 0.75 * static


def test_online_candidate_does_not_change_the_fitted_calibration(cfg):
    frame = shifted_frame()
    candidate = OnlineCandidate(cfg)
    month = pd.to_datetime(frame["date"]).dt.month
    candidate.fit(frame[month < 6], frame[month == 6])
    before = copy.deepcopy(candidate.conformal_.q_hat)
    test = frame[month == 7].drop(columns="wait_min")
    candidate.predict_with_feedback(test, frame.loc[test.index, "wait_min"])
    assert candidate.conformal_.q_hat == before
