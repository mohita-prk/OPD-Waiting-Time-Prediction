"""V4 candidates C2, C3, C4: quantile models on g(y) = log(y + 1), predicting minutes."""

import joblib
import numpy as np
import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.features.engineering import build_features
from opd.interfaces import QUANTILE_COLUMNS
from opd.models.log_hybrid import (
    EqualAverageEnsemble,
    LogHybrid,
    LogQuantileGBM,
    from_log,
    to_log,
)

SMALL = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
         "l2_regularization": 1.0}


def log_linear_clinic(n=700, seed=0):
    """Wait = exp(2 + 0.02 patients - 0.08 doctors + noise) - 1: a multiplicative (log-linear) signal."""
    frame = make_synthetic_frame(n=n, seed=seed)
    rng = np.random.default_rng(seed + 1)
    mu = 2.0 + 0.02 * frame["patients_ahead"] - 0.08 * frame["doctors_on_duty"]
    frame["wait_min"] = np.expm1(mu + rng.normal(0, 0.15, n))
    frame["true_median"] = np.expm1(mu)
    return frame


def native_frame(n=600, seed=0):
    """NHAMCS-like frame: numeric age/hour and a coded categorical triage; no queue columns."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"age": rng.uniform(1, 90, n), "arrival_hour": rng.integers(0, 24, n).astype(float),
                      "triage": rng.integers(1, 6, n).astype(float)})
    mu = 1.5 + 0.02 * x["age"] + 0.35 * x["triage"]
    y = np.expm1(mu + rng.normal(0, 0.2, n))
    return x, y, np.expm1(mu)


@pytest.fixture(scope="module")
def clinic():
    frame = log_linear_clinic()
    return frame, build_features(frame)


@pytest.fixture(scope="module")
def clinic_models(clinic):
    frame, features = clinic
    y = frame["wait_min"]
    return (LogHybrid(SMALL, use_calendar=False).fit(features, y),
            LogQuantileGBM(SMALL, use_calendar=False).fit(features, y),
            EqualAverageEnsemble(SMALL, use_calendar=False).fit(features, y))


# ------------------------------------------------------------------------------------------ shape and order
def test_transform_pair_is_an_exact_inverse_and_zero_is_legal():
    y = np.array([0.0, 1.0, 17.5, 600.0])
    assert to_log(0.0) == 0.0
    np.testing.assert_allclose(from_log(to_log(y)), y, atol=1e-12)


def test_shapes_order_and_non_negativity(clinic, clinic_models):
    _, features = clinic
    for model in clinic_models:
        out = model.predict_quantiles(features)
        assert list(out.columns) == list(QUANTILE_COLUMNS) and len(out) == len(features)
        assert out.index.equals(features.index)
        assert (out >= 0).all().all() and np.isfinite(out.to_numpy()).all()
        assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
        log_q = model.predict_log_quantiles(features)
        np.testing.assert_allclose(from_log(log_q.to_numpy()), out.to_numpy())    # exact inverse


def test_native_schema_shapes_order_and_non_negativity():
    x, y, _ = native_frame()
    for model in (LogHybrid(SMALL, sign_constraints=False, numeric=["age", "arrival_hour"], categorical=["triage"]),
                  LogQuantileGBM(SMALL, sign_constraints=False, numeric=["age", "arrival_hour"], categorical=["triage"]),
                  EqualAverageEnsemble(SMALL, sign_constraints=False, numeric=["age", "arrival_hour"],
                                       categorical=["triage"])):
        out = model.fit(x, y).predict_quantiles(x)
        assert out.shape == (len(x), 3) and (out >= 0).all().all()
        assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()


def test_all_columns_numeric_when_no_lists_are_given():
    x, y, _ = native_frame()
    out = LogHybrid(SMALL, sign_constraints=False).fit(x, y).predict_quantiles(x)
    assert out.shape == (len(x), 3)


# ------------------------------------------------------------------------------------- C4 is the mean of C2, C3
def test_ensemble_is_the_equal_mean_of_c2_and_c3_log_quantiles(clinic, clinic_models):
    frame, features = clinic
    c2, c3, c4 = clinic_models
    expected = (c2.predict_log_quantiles(features).to_numpy() + c3.predict_log_quantiles(features).to_numpy()) / 2
    np.testing.assert_allclose(c4.predict_log_quantiles(features).to_numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(c4.predict_quantiles(features).to_numpy(), from_log(expected), atol=1e-9)
    # and the members inside the ensemble are the stand-alone C2 and C3 (same seed, same data)
    np.testing.assert_allclose(c4.members[0].predict_log_quantiles(features).to_numpy(),
                               c2.predict_log_quantiles(features).to_numpy(), atol=1e-12)
    np.testing.assert_allclose(c4.members[1].predict_log_quantiles(features).to_numpy(),
                               c3.predict_log_quantiles(features).to_numpy(), atol=1e-12)


def test_ensemble_native_schema_is_the_mean_too():
    x, y, _ = native_frame()
    kw = dict(sign_constraints=False, numeric=["age", "arrival_hour"], categorical=["triage"])
    c4 = EqualAverageEnsemble(SMALL, **kw).fit(x, y)
    c2, c3 = LogHybrid(SMALL, **kw).fit(x, y), LogQuantileGBM(SMALL, **kw).fit(x, y)
    expected = (c2.predict_log_quantiles(x).to_numpy() + c3.predict_log_quantiles(x).to_numpy()) / 2
    np.testing.assert_allclose(c4.predict_log_quantiles(x).to_numpy(), expected, atol=1e-12)


# ---------------------------------------------------------------------------------- determinism and pickling
def test_deterministic_given_the_seed_and_pickle_round_trips(clinic, clinic_models, tmp_path):
    frame, features = clinic
    for model, cls in zip(clinic_models, (LogHybrid, LogQuantileGBM, EqualAverageEnsemble), strict=True):
        again = cls(SMALL, use_calendar=False).fit(features, frame["wait_min"])
        np.testing.assert_array_equal(model.predict_quantiles(features).to_numpy(),
                                      again.predict_quantiles(features).to_numpy())
        path = tmp_path / f"{cls.__name__}.joblib"
        joblib.dump(model, path)
        np.testing.assert_array_equal(joblib.load(path).predict_quantiles(features).to_numpy(),
                                      model.predict_quantiles(features).to_numpy())


def test_native_pickle_round_trip_and_seed_default(tmp_path):
    x, y, _ = native_frame()
    model = LogHybrid(SMALL, sign_constraints=False, numeric=["age"], categorical=["triage"]).fit(x, y)
    assert model.seed == 20261128
    joblib.dump(model, tmp_path / "m.joblib")
    np.testing.assert_array_equal(joblib.load(tmp_path / "m.joblib").predict_quantiles(x).to_numpy(),
                                  model.predict_quantiles(x).to_numpy())


# ------------------------------------------------------------------------------------------ sign constraints
def tempting_frame(n=600, seed=5):
    """In the data the wait FALLS with patients_ahead (a confound), so plain OLS would take a negative slope."""
    frame = make_synthetic_frame(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    frame["wait_min"] = np.expm1(4.0 - 0.02 * frame["patients_ahead"] + rng.normal(0, 0.1, n))
    return frame


def test_sign_guard_holds_on_the_log_scale_when_the_data_tempt_the_wrong_sign():
    frame = tempting_frame()
    features = build_features(frame)
    model = LogHybrid(SMALL, use_calendar=False, sign_constraints=True).fit(features, frame["wait_min"])
    assert "patients_ahead" in model.baseline_.dropped_                     # slope would have been negative
    assert model.baseline_.coefficients_.get("patients_ahead", 0.0) >= 0.0

    # the whole prediction (linear part + residual heads) never falls when a patient is added
    grid = pd.concat([frame.iloc[[0]].assign(patients_ahead=p) for p in range(0, 81, 4)], ignore_index=True)
    for model_ in (model, LogQuantileGBM(SMALL, use_calendar=False).fit(features, frame["wait_min"])):
        out = model_.predict_quantiles(build_features(grid))
        assert (np.diff(out.to_numpy(), axis=0) >= -1e-9).all()


def test_more_doctors_never_lengthen_the_prediction(clinic):
    frame, features = clinic
    model = LogHybrid(SMALL, use_calendar=False).fit(features, frame["wait_min"])
    grid = pd.concat([frame.iloc[[3]].assign(doctors_on_duty=d) for d in range(1, 11)], ignore_index=True)
    out = model.predict_quantiles(build_features(grid))
    assert (np.diff(out.to_numpy(), axis=0) <= 1e-9).all()


# --------------------------------------------------------------------------------------------------- recovery
def test_recovers_a_multiplicative_signal_on_held_out_rows(clinic_models):
    test = log_linear_clinic(n=300, seed=11)
    features = build_features(test)
    truth = to_log(test["true_median"])
    for model in clinic_models:
        median = to_log(model.predict_quantiles(features)["p50"])
        assert np.median(np.abs(median - truth)) < 0.12                      # 0.12 log units ~ 12% error


def test_recovers_the_native_signal_and_the_range_is_wider_than_zero():
    x, y, _ = native_frame(n=900)
    x_test, _, truth = native_frame(n=300, seed=9)
    model = LogHybrid(SMALL, sign_constraints=False, numeric=["age", "arrival_hour"], categorical=["triage"]).fit(x, y)
    out = model.predict_quantiles(x_test)
    assert np.median(np.abs(to_log(out["p50"]) - to_log(truth))) < 0.12
    assert (out["p90"] > out["p10"]).mean() > 0.95


def test_range_roughly_covers_in_log_space():
    x, y, _ = native_frame(n=1500)
    x_test, y_test, _ = native_frame(n=1500, seed=21)
    out = LogQuantileGBM(SMALL, sign_constraints=False, numeric=["age", "arrival_hour"],
                         categorical=["triage"]).fit(x, y).predict_quantiles(x_test)
    inside = ((y_test >= out["p10"]) & (y_test <= out["p90"])).mean()
    assert 0.70 <= inside <= 0.90


# ------------------------------------------------------------------------------------- zero waits and edge cases
def test_zero_waits_are_handled_by_log1p(clinic):
    frame, features = clinic
    y = frame["wait_min"].copy()
    y.iloc[::5] = 0.0
    for model in (LogHybrid(SMALL, use_calendar=False), LogQuantileGBM(SMALL, use_calendar=False),
                  EqualAverageEnsemble(SMALL, use_calendar=False)):
        out = model.fit(features, y).predict_quantiles(features)
        assert np.isfinite(out.to_numpy()).all() and (out >= 0).all().all()
        assert (out["p10"] <= out["p50"]).all()
    only_zero = LogQuantileGBM(SMALL, sign_constraints=False).fit(features[["patients_ahead"]], pd.Series(0.0, index=features.index))
    assert (only_zero.predict_quantiles(features[["patients_ahead"]]) == 0).all().all()


def test_negative_or_non_finite_targets_are_rejected(clinic):
    _, features = clinic
    bad = pd.Series(np.ones(len(features)), index=features.index)
    bad.iloc[0] = -1.0
    with pytest.raises(ValueError, match=">= 0"):
        LogHybrid(SMALL, use_calendar=False).fit(features, bad)
    bad.iloc[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        LogQuantileGBM(SMALL, use_calendar=False).fit(features, bad)


def test_constant_feature_column_does_not_crash(clinic):
    frame, _ = clinic
    constant = frame.assign(doctors_on_duty=5, lab_tests_pending=10)
    features = build_features(constant)
    out = LogHybrid(SMALL, use_calendar=False).fit(features, frame["wait_min"]).predict_quantiles(features)
    assert np.isfinite(out.to_numpy()).all()

    x, y, _ = native_frame()
    x["const"] = 3.0
    x["const_cat"] = 1.0
    model = EqualAverageEnsemble(SMALL, sign_constraints=False, numeric=["age", "const"], categorical=["triage", "const_cat"])
    assert np.isfinite(model.fit(x, y).predict_quantiles(x).to_numpy()).all()


def test_missing_values_are_handled_and_the_imputer_uses_training_rows_only():
    x, y, _ = native_frame()
    x.loc[x.index[::7], "age"] = np.nan
    x.loc[x.index[::11], "triage"] = np.nan
    kw = dict(sign_constraints=False, numeric=["age", "arrival_hour"], categorical=["triage"])
    model = EqualAverageEnsemble(SMALL, **kw).fit(x, y)
    assert np.isfinite(model.predict_quantiles(x).to_numpy()).all()
    # the age fill is the TRAINING median, not that of whatever is scored later
    fill = model.members[0].prep_.named_transformers_["num"].named_steps["impute"].statistics_[0]
    assert fill == pytest.approx(x["age"].median())
    # scoring a frame that is entirely NaN in age must not change what was learned
    shifted = x.head(5).assign(age=np.nan)
    again = model.predict_quantiles(shifted)
    assert model.members[0].prep_.named_transformers_["num"].named_steps["impute"].statistics_[0] == fill
    assert np.isfinite(again.to_numpy()).all()


def test_clinic_schema_handles_nan_in_the_filled_columns(clinic):
    frame, _ = clinic
    features = build_features(frame)
    features.loc[features.index[::9], "avg_consult_min"] = np.nan
    features.loc[features.index[::13], "lab_tests_pending"] = np.nan
    out = EqualAverageEnsemble(SMALL, use_calendar=False).fit(features, frame["wait_min"]).predict_quantiles(features)
    assert np.isfinite(out.to_numpy()).all()
