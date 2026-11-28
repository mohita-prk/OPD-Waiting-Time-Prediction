"""Naive baselines and the scaled Ridge comparator (Mohita): hand-checkable values, no leakage."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.config import load_config
from opd.evaluation.candidates import PrevMonthWingMean, RidgeScaledCandidate, TrainMedian, legacy_factories


def _frame(waits, wings):
    base = make_synthetic_frame(n=len(waits), seed=1).iloc[: len(waits)].copy()
    base["wait_min"] = waits
    base["wing"] = wings
    return base


def test_prev_month_wing_mean_uses_the_calibration_month_per_wing():
    train = _frame([10.0, 10.0, 10.0], ["Old Wing"] * 3)                 # must be ignored
    calibration = _frame([60.0, 80.0, 100.0], ["Old Wing", "Old Wing", "New Wing"])
    model = PrevMonthWingMean()
    model.fit(train, calibration)
    test = _frame([0.0, 0.0, 0.0], ["Old Wing", "New Wing", "Annexe"])
    out = model.predict(test)
    assert out["p50"].tolist() == [70.0, 100.0, pytest.approx(80.0)]      # Annexe not seen: overall mean (60+80+100)/3
    assert (out["p10"] == out["p50"]).all() and (out["p90"] == out["p50"]).all() and not model.has_interval


def test_train_median_ignores_the_inputs():
    train = _frame([10.0, 20.0, 30.0], ["Old Wing"] * 3)
    calibration = _frame([100.0], ["Old Wing"])
    model = TrainMedian()
    model.fit(train, calibration)
    assert model.predict(make_synthetic_frame(n=5, seed=9))["p50"].tolist() == [25.0] * 5   # median of 10,20,30,100


def test_the_scaler_is_fitted_on_training_rows_only():
    cfg = load_config()
    train = make_synthetic_frame(n=200, seed=3)
    test = make_synthetic_frame(n=50, seed=4)
    test["patients_ahead"] = test["patients_ahead"] * 50                  # wildly different scale
    model = RidgeScaledCandidate()
    model.fit(train.iloc[:150], train.iloc[150:])
    scaler = model.pipeline_.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]
    seen = pd.concat([train.iloc[:150], train.iloc[150:]])["patients_ahead"]
    assert scaler.mean_[0] == pytest.approx(seen.mean())                  # statistics come from the training data
    model.predict(test)
    assert scaler.mean_[0] == pytest.approx(seen.mean())                  # predicting does not change them
    assert set(legacy_factories(cfg)) >= {"prev_month_wing_mean", "train_median", "ridge_scaled"}


def test_ridge_beats_the_median_on_structured_data():
    train, test = make_synthetic_frame(n=400, seed=5), make_synthetic_frame(n=100, seed=6)
    ridge, median = RidgeScaledCandidate(), TrainMedian()
    for model in (ridge, median):
        model.fit(train, None)
    error = lambda m: float(np.mean(np.abs(m.predict(test)["p50"].to_numpy() - test["wait_min"].to_numpy())))  # noqa: E731
    assert error(ridge) < error(median)
