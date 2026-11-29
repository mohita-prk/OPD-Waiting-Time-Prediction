"""Refit-after-calibration and adaptive conformal inference (Rohan). Checks the mechanics and the direction of
the update; whether either helps on the project's data is decided by the selection run, not by these tests."""

import copy
from collections import deque

import numpy as np
import pandas as pd
import pytest
from helpers import linear_frame

from opd.calibration.combine import combine
from opd.calibration.conformal import ConformalCQR, aci_update, conformity_scores
from opd.calibration.online_bias import OnlineBias
from opd.config import load_config
from opd.models.hybrid import HybridModel
from opd.serving import candidates
from opd.serving.candidates import ConformalCandidate, OnlineCandidate

SMALL = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
         "l2_regularization": 1.0}


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    cfg["model"]["hgb"].update(SMALL)
    cfg["features"]["use_calendar"] = False
    return cfg


@pytest.fixture(scope="module")
def split():
    frame = linear_frame(n=900, seed=3, months=8)
    month = pd.to_datetime(frame["date"]).dt.month
    return frame[month < 6], frame[month == 6], frame[month == 7]


# ---------------------------------------------------------------------------------------------- refit
def test_refit_trains_on_train_plus_calibration_but_keeps_the_honest_scores(cfg, split, monkeypatch):
    train, calibration, _ = split
    fits: list[int] = []
    original = HybridModel.fit

    def spy(self, features, target):
        fits.append(len(features))
        return original(self, features, target)

    monkeypatch.setattr(candidates.HybridModel, "fit", spy)
    candidate = ConformalCandidate(cfg, refit=True)
    candidate.fit(train, calibration)
    assert fits == [len(train), len(train) + len(calibration)]
    assert candidate.conformal_.n == len(calibration)

    fits.clear()
    ConformalCandidate(cfg, refit=False).fit(train, calibration)
    assert fits == [len(train)]                                         # default behaviour unchanged


def test_refit_scores_come_from_the_model_that_did_not_see_the_calibration_month(cfg, split):
    train, calibration, _ = split
    plain, refit = ConformalCandidate(cfg), ConformalCandidate(cfg, refit=True)
    plain.fit(train, calibration)
    refit.fit(train, calibration)
    assert list(plain.conformal_.scores) == pytest.approx(list(refit.conformal_.scores))
    assert plain.conformal_.q_hat == pytest.approx(refit.conformal_.q_hat)


# ------------------------------------------------------------------------------------------------ ACI
def test_q_hat_at_the_nominal_level_equals_q_hat_and_the_extremes_are_the_window_ends():
    conformal = ConformalCQR(alpha=0.2, window=100)
    conformal.add_scores(np.arange(-10, 40, dtype=float))
    assert conformal.q_hat_at(0.2) == conformal.q_hat
    assert conformal.q_hat_at(0.0) == conformal.q_hat_at(-0.5) == max(conformal.scores)
    assert conformal.q_hat_at(1.0) == conformal.q_hat_at(1.5) == min(conformal.scores)
    assert conformal.q_hat_at(0.1) >= conformal.q_hat_at(0.2) >= conformal.q_hat_at(0.4)   # lower alpha, wider


def test_aci_miss_widens_the_interval_and_a_hit_narrows_it_slightly():
    alpha, gamma = 0.2, 0.05
    after_miss = aci_update(alpha, alpha, gamma, missed=True)
    after_hit = aci_update(alpha, alpha, gamma, missed=False)
    assert after_miss == pytest.approx(alpha - gamma * (1 - alpha)) and after_miss < alpha
    assert after_hit == pytest.approx(alpha + gamma * alpha) and after_hit > alpha
    conformal = ConformalCQR(alpha, 200)
    conformal.add_scores(np.random.default_rng(0).normal(0, 8, 150))
    assert conformal.q_hat_at(after_miss) >= conformal.q_hat >= conformal.q_hat_at(after_hit)


def test_aci_long_run_miss_rate_is_alpha_even_when_the_model_is_badly_wrong():
    """Gibbs and Candes, Proposition 4.1: |mean(err) - alpha| <= (max(alpha_1, 1 - alpha_1) + gamma) / (T gamma)."""
    rng = np.random.default_rng(1)
    alpha, gamma, horizon = 0.2, 0.02, 4000
    conformal = ConformalCQR(alpha, 300)
    conformal.add_scores(rng.normal(0, 5, 300))
    alpha_t, misses = alpha, 0
    for t in range(horizon):
        scale = 5 if t < 1000 else 25                                   # the world gets 5x noisier at t = 1000
        y_error = rng.normal(0, scale)
        margin = conformal.q_hat_at(alpha_t)
        missed = y_error > margin                                       # an interval [-inf, +margin] on the error
        misses += missed
        alpha_t = aci_update(alpha_t, alpha, gamma, missed)
        conformal.add_scores([y_error])
    bound = (max(alpha, 1 - alpha) + gamma) / (horizon * gamma)
    assert abs(misses / horizon - alpha) <= bound + 1e-9


def _reference_online(candidate: OnlineCandidate, frame: pd.DataFrame, actuals: pd.Series) -> pd.DataFrame:
    """The online replay as it was before ACI existed (conformal.q_hat, no alpha_t)."""
    raw = candidate._raw(frame)
    conformal = copy.deepcopy(candidate.conformal_)
    serving = candidate.serving
    bias = OnlineBias(serving["bias_lambda"], serving["bias_cap_minutes"])
    wings, y = frame["wing"].to_numpy(), actuals.to_numpy(dtype=float)
    p10, p50, p90 = (raw[c].to_numpy() for c in ("p10", "p50", "p90"))
    out, pending = np.zeros((len(frame), 4)), deque()
    for i in range(len(frame)):
        while pending and pending[0][0] <= i - candidate.feedback_delay:
            j, applied = pending.popleft()
            bias.update(wings[j], y[j] - p50[j])
            conformal.add_scores(conformity_scores(p10[j] + applied, p90[j] + applied, y[j]))
        b = bias.get(wings[i])
        out[i] = combine(p10[i], p50[i], p90[i], bias=b, q_hat=conformal.q_hat, blend=serving["headline_blend"])
        pending.append((i, b))
    return pd.DataFrame(out, columns=["p10", "p50", "p90", "estimate"], index=frame.index)


def test_aci_gamma_zero_is_unchanged(cfg, split):
    train, calibration, test = split
    candidate = OnlineCandidate(cfg, aci_gamma=0.0)
    candidate.fit(train, calibration)
    features = test.drop(columns="wait_min")
    new = candidate.predict_with_feedback(features, test["wait_min"])
    old = _reference_online(candidate, features, test["wait_min"])
    np.testing.assert_allclose(new.to_numpy(), old.to_numpy(), atol=1e-9)


def test_aci_improves_coverage_after_a_shift_the_calibration_never_saw(cfg, split):
    train, calibration, test = split
    shifted = test.copy().reset_index(drop=True)
    shift_at = 30
    assert len(shifted) > shift_at + 30                                 # enough rows after the shift to measure
    shifted.loc[shift_at:, "wait_min"] += 40                            # a +40 minute shift part-way through the month

    def coverage(gamma: float) -> tuple[float, float]:
        candidate = OnlineCandidate(cfg, aci_gamma=gamma)
        candidate.fit(train, calibration)
        out = candidate.predict_with_feedback(shifted.drop(columns="wait_min"), shifted["wait_min"])
        after = slice(shift_at, None)
        actual = shifted["wait_min"].iloc[after]
        inside = (actual >= out["p10"].iloc[after]) & (actual <= out["p90"].iloc[after])
        return float(inside.mean()), float((out["p90"] - out["p10"]).iloc[after].mean())

    plain_cov, plain_width = coverage(0.0)
    aci_cov, aci_width = coverage(0.05)
    assert aci_cov > plain_cov
    assert aci_width > plain_width                                      # the price: wider intervals
