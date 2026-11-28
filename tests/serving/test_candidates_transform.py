"""The ``transform`` option of the serving candidates: identity is the V3 path, log1p calibrates on g(y)."""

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
from opd.data.schema import TARGET
from opd.features.engineering import build_features
from opd.models.hybrid import HybridModel
from opd.models.log_hybrid import LogHybrid
from opd.serving.candidates import IDENTITY, LOG1P, ConformalCandidate, OnlineCandidate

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


def _features(cfg, frame):
    return build_features(frame, baseline_kind=cfg["baseline"]["kind"],
                          default_consult_min=cfg["features"]["default_avg_consult_min"])


def _reference_conformal(cfg, train, calibration, test):
    """V3 pipeline written out by hand, with no reference to ``transform``."""
    model = HybridModel(cfg["model"]["hgb"], use_calendar=False, seed=cfg["model"]["random_state"])
    model.fit(_features(cfg, train), train[TARGET].astype(float))
    raw = model.predict_quantiles(_features(cfg, calibration))
    conformal = ConformalCQR(cfg["serving"]["alpha"], cfg["serving"]["conformal_window"])
    conformal.fit(raw["p10"], raw["p90"], calibration[TARGET])
    out = model.predict_quantiles(_features(cfg, test))
    return np.column_stack(combine(out["p10"], out["p50"], out["p90"], q_hat=conformal.q_hat,
                                   blend=cfg["serving"]["headline_blend"]))


def test_default_and_explicit_identity_are_byte_identical_to_the_hand_written_v3_path(cfg, split):
    train, calibration, test = split
    reference = _reference_conformal(cfg, train, calibration, test)
    for kwargs in ({}, {"transform": IDENTITY}, {"transform": None}):
        candidate = ConformalCandidate(cfg, **kwargs)
        candidate.fit(train, calibration)
        got = candidate.predict(test)
        np.testing.assert_array_equal(got[["p10", "p50", "p90", "estimate"]].to_numpy(), reference)
        assert got.index.equals(test.index)


def _reference_online(cfg, candidate, frame, actuals, aci_gamma, delay):
    """The V3 online replay, written out by hand (additive, in minutes)."""
    raw = candidate._raw(frame)
    conformal = copy.deepcopy(candidate.conformal_)
    serving = cfg["serving"]
    bias = OnlineBias(serving["bias_lambda"], serving["bias_cap_minutes"])
    wings, y = frame["wing"].to_numpy(), actuals.to_numpy(dtype=float)
    p10, p50, p90 = (raw[c].to_numpy() for c in ("p10", "p50", "p90"))
    out, pending, alpha_t = np.zeros((len(frame), 4)), deque(), serving["alpha"]
    for i in range(len(frame)):
        while pending and pending[0][0] <= i - delay:
            j, applied = pending.popleft()
            bias.update(wings[j], y[j] - p50[j])
            conformal.add_scores(conformity_scores(p10[j] + applied, p90[j] + applied, y[j]))
            if aci_gamma:
                alpha_t = aci_update(alpha_t, serving["alpha"], aci_gamma, bool(y[j] < out[j, 0] or y[j] > out[j, 2]))
        b = bias.get(wings[i])
        out[i] = combine(p10[i], p50[i], p90[i], bias=b, q_hat=conformal.q_hat_at(alpha_t),
                         blend=serving["headline_blend"])
        pending.append((i, b))
    return out


@pytest.mark.parametrize("gamma", [0.0, 0.05])
def test_online_identity_is_byte_identical_to_the_hand_written_v3_replay(cfg, split, gamma):
    train, calibration, test = split
    candidate = OnlineCandidate(cfg, aci_gamma=gamma, transform=IDENTITY)
    candidate.fit(train, calibration)
    features, y = test.drop(columns=TARGET), test[TARGET]
    got = candidate.predict_with_feedback(features, y)
    np.testing.assert_array_equal(got.to_numpy(),
                                  _reference_online(cfg, candidate, features, y, gamma, candidate.feedback_delay))
    default = OnlineCandidate(cfg, aci_gamma=gamma)               # no transform argument at all
    default.fit(train, calibration)
    np.testing.assert_array_equal(default.predict_with_feedback(features, y).to_numpy(), got.to_numpy())


def test_log1p_calibrates_on_the_log_scale(cfg, split):
    train, calibration, test = split
    factory = lambda: LogHybrid(cfg["model"]["hgb"], use_calendar=False, seed=cfg["model"]["random_state"])  # noqa: E731
    candidate = ConformalCandidate(cfg, transform=LOG1P, model_factory=factory)
    candidate.fit(train, calibration)
    assert isinstance(candidate.model_, LogHybrid)

    raw = candidate.model_.predict_quantiles(_features(cfg, calibration))
    scores = conformity_scores(np.log1p(raw["p10"]), np.log1p(raw["p90"]), np.log1p(calibration[TARGET]))
    np.testing.assert_allclose(list(candidate.conformal_.scores), scores)
    assert abs(candidate.conformal_.q_hat) < 5                    # log units, not minutes

    got = candidate.predict(test)
    out = candidate.model_.predict_quantiles(_features(cfg, test))
    q = candidate.conformal_.q_hat
    low = np.expm1(np.log1p(out["p10"]) - q)
    high = np.expm1(np.log1p(out["p90"]) + q)
    expected = np.column_stack(combine(low, out["p50"], high, blend=cfg["serving"]["headline_blend"]))
    np.testing.assert_allclose(got[["p10", "p50", "p90", "estimate"]].to_numpy(), expected, rtol=1e-9)
    assert (got["p10"] <= got["p50"]).all() and (got["p50"] <= got["p90"]).all()
    assert (got["p10"] >= 1.0).all()


def test_log1p_online_replay_runs_and_needs_a_log_scale_bias_cap(cfg, split):
    train, calibration, test = split
    factory = lambda: LogHybrid(cfg["model"]["hgb"], use_calendar=False, seed=cfg["model"]["random_state"])  # noqa: E731
    features, y = test.drop(columns=TARGET), test[TARGET]

    candidate = OnlineCandidate(cfg, transform=LOG1P, model_factory=factory, aci_gamma=0.05, bias_cap=0.5)
    candidate.fit(train, calibration)
    out = candidate.predict_with_feedback(features, y)
    assert out.shape == (len(test), 4) and np.isfinite(out.to_numpy()).all()
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()

    uncapped = OnlineCandidate(cfg, transform=LOG1P, model_factory=factory)
    uncapped.fit(train, calibration)
    with pytest.raises(ValueError, match="bias_cap"):
        uncapped.predict_with_feedback(features, y)


def test_log1p_margin_is_multiplicative_in_minutes(cfg, split):
    train, calibration, _ = split
    candidate = ConformalCandidate(cfg, transform=LOG1P,
                                   model_factory=lambda: LogHybrid(cfg["model"]["hgb"], use_calendar=False))
    candidate.fit(train, calibration)
    q = 0.3                                                       # a margin of 0.3 log units
    low = candidate._shifted_range(np.log1p(10.0), np.log1p(20.0), np.log1p(30.0), q_hat=q)
    high = candidate._shifted_range(np.log1p(100.0), np.log1p(200.0), np.log1p(300.0), q_hat=q)
    assert low[1] == pytest.approx(20.0) and high[1] == pytest.approx(200.0)        # the median is not moved
    assert (high[2] + 1) / 301.0 == pytest.approx(np.exp(q)) == pytest.approx((low[2] + 1) / 31.0)
    assert (high[2] - 300.0) > 5 * (low[2] - 30.0)                                  # a long wait gets more minutes
