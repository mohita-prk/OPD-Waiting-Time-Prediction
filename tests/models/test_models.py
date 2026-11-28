"""Hybrid model, fallback and challenger (Harsh)."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.config import load_config
from opd.evaluation.backtest import run_backtest
from opd.features.engineering import build_features
from opd.interfaces import QUANTILE_COLUMNS, QuantileModel
from opd.models.candidates import GLMCandidate, HybridCandidate, PlainGBMCandidate
from opd.models.glm_fallback import GammaGLMFallback, GuardedModel
from opd.models.hybrid import HybridModel
from opd.models.linear_baseline import SignConstrainedLinear
from opd.models.plain_gbm import PlainQuantileGBM

SMALL = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
         "l2_regularization": 1.0}


def linear_world(n=500, seed=0, doctor_effect=-3.0):
    """Waits that really are linear in the inputs, with patients limited to 0-80."""
    frame = make_synthetic_frame(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    frame["wait_min"] = (20 + 0.8 * frame["patients_ahead"] + doctor_effect * frame["doctors_on_duty"]
                         + rng.normal(0, 3, n)).clip(1)
    return frame


@pytest.fixture(scope="module")
def world():
    frame = linear_world()
    return frame, build_features(frame)


@pytest.fixture(scope="module")
def hybrid(world):
    frame, features = world
    return HybridModel(SMALL, use_calendar=False).fit(features, frame["wait_min"])


def test_linear_baseline_recovers_the_slopes(world):
    frame, features = world
    model = SignConstrainedLinear().fit(features, frame["wait_min"])
    assert model.coefficients_["patients_ahead"] == pytest.approx(0.8, abs=0.05)
    assert model.coefficients_["doctors_on_duty"] == pytest.approx(-3.0, abs=0.3)
    assert model.dropped_ == []


def test_sign_guard_removes_a_coefficient_that_would_break_monotonicity():
    frame = linear_world(doctor_effect=+3.0)          # more doctors -> longer waits (nonsense)
    model = SignConstrainedLinear().fit(build_features(frame), frame["wait_min"])
    assert "doctors_on_duty" in model.dropped_
    assert "doctors_on_duty" not in model.coefficients_


def test_quantiles_have_the_contract_shape(hybrid, world):
    out = hybrid.predict_quantiles(world[1])
    assert isinstance(hybrid, QuantileModel)
    assert list(out.columns) == list(QUANTILE_COLUMNS)
    assert (out > 0).all().all()
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()


def test_the_range_is_roughly_calibrated_in_sample(hybrid, world):
    frame, features = world
    out = hybrid.predict_quantiles(features)
    inside = ((frame["wait_min"] >= out["p10"]) & (frame["wait_min"] <= out["p90"])).mean()
    assert 0.6 < inside < 0.95


def test_more_patients_never_shorten_the_wait_and_more_doctors_never_lengthen_it(hybrid, world):
    """Property test over many starting points, including far beyond the training range."""
    frame, _ = world
    rows = frame.sample(40, random_state=1)
    for _, row in rows.iterrows():
        sweep = pd.DataFrame([row] * 151).reset_index(drop=True)
        sweep["patients_ahead"] = np.arange(0, 151)
        q = hybrid.predict_quantiles(build_features(sweep))
        assert (np.diff(q.to_numpy(), axis=0) >= -1e-9).all()

        doctors = pd.DataFrame([row] * 10).reset_index(drop=True)
        doctors["doctors_on_duty"] = np.arange(1, 11)
        q = hybrid.predict_quantiles(build_features(doctors))
        assert (np.diff(q.to_numpy(), axis=0) <= 1e-9).all()


def test_predictions_keep_growing_beyond_the_training_range(hybrid, world):
    """Trees alone flatten at the largest value seen (80); the linear baseline does not."""
    frame, _ = world
    row = frame.iloc[[0]].copy()
    at = {}
    for patients in (80, 160):
        row["patients_ahead"] = patients
        at[patients] = float(hybrid.predict_quantiles(build_features(row))["p50"].iloc[0])
    assert at[160] - at[80] > 0.5 * 0.8 * 80


def test_reference_visit_is_a_valid_typical_input(hybrid):
    reference = hybrid.reference_
    assert reference["wing"] in ("Old Wing", "New Wing", "Annexe")
    assert 0 <= reference["patients_ahead"] <= 80


def test_median_head_matches_the_p50_quantile_in_almost_every_row(hybrid, world):
    features = world[1]
    p50 = hybrid.predict_quantiles(features)["p50"]
    median = hybrid.predict_median(features)
    assert (np.abs(p50 - median) < 1e-6).mean() > 0.9


def test_glm_fallback_and_plain_gbm_satisfy_the_contract(world):
    frame, features = world
    for model in (GammaGLMFallback().fit(features, frame["wait_min"]),
                  PlainQuantileGBM(SMALL).fit(features, frame["wait_min"])):
        out = model.predict_quantiles(features)
        assert isinstance(model, QuantileModel)
        assert (out > 0).all().all() and (out["p10"] <= out["p90"]).all()


def test_glm_fallback_extrapolates(world):
    frame, features = world
    glm = GammaGLMFallback().fit(features, frame["wait_min"])
    row = frame.iloc[[0]].copy()
    row["patients_ahead"] = 80
    low = float(glm.predict_quantiles(build_features(row))["p50"].iloc[0])
    row["patients_ahead"] = 160
    assert float(glm.predict_quantiles(build_features(row))["p50"].iloc[0]) > low


class Broken:
    kind = "broken"

    def predict_quantiles(self, features):
        raise RuntimeError("model file corrupted")


class NotANumber:
    kind = "nan"

    def predict_quantiles(self, features):
        return pd.DataFrame({"p10": np.nan, "p50": np.nan, "p90": np.nan}, index=features.index)


def test_guarded_model_falls_back_on_failure_and_on_bad_output(world, hybrid):
    frame, features = world
    glm = GammaGLMFallback().fit(features, frame["wait_min"])
    for bad in (Broken(), NotANumber()):
        guarded = GuardedModel(bad, glm)
        out = guarded.predict_quantiles(features.head(5))
        assert (out > 0).all().all() and guarded.last_kind == "glm_fallback"
    healthy = GuardedModel(hybrid, glm)
    healthy.predict_quantiles(features.head(5))
    assert healthy.last_kind == "hybrid"


def test_candidates_run_inside_the_backtest():
    cfg = load_config()
    cfg["model"]["hgb"].update(SMALL)
    frame = make_synthetic_frame(n=500, seed=2, months=8)
    factories = {"hybrid": lambda: HybridCandidate(cfg), "glm": lambda: GLMCandidate(cfg),
                 "plain": lambda: PlainGBMCandidate(cfg)}
    report = run_backtest(factories, frame, cfg, first_month=6, last_month=8, include_legacy=False)
    for name in factories:
        pooled = report.pooled[name]
        assert pooled["n"] > 50 and 0 < pooled["coverage"] <= 1
