"""Tests taken from Google's ML Test Score rubric (Breck et al.), each tagged with the item it implements.

Items already covered elsewhere are listed in docs/ML_TEST_SCORE.md with the test that covers them. These add the ones
that were missing: reproducibility (Infra 1), data invariants (Data 5 / Monitoring 2), a baseline gate (Model 5),
numerical stability (Monitoring 5) and an ordering invariant of the output.
"""

import numpy as np
import pandas as pd
import pytest
from helpers import SMALL_HGB, linear_frame

from opd.data.schema import HARD_RANGES, NUMERIC_FEATURES
from opd.evaluation.candidates import TrainMedian
from opd.features.engineering import build_features
from opd.models.hybrid import HybridModel
from opd.registry import manifest as manifest_io


@pytest.fixture(scope="module")
def fitted():
    frame = linear_frame(n=800, seed=31, months=8)
    month = pd.to_datetime(frame["date"]).dt.month
    train, test = frame[month < 7], frame[month >= 7]
    model = HybridModel(SMALL_HGB, use_calendar=False, seed=0).fit(build_features(train), train["wait_min"])
    return model, train, test


def test_training_is_reproducible(fitted):
    """Infra 1: the same data and the same seed give bit-identical predictions."""
    _, train, test = fitted
    again = HybridModel(SMALL_HGB, use_calendar=False, seed=0).fit(build_features(train), train["wait_min"])
    first = fitted[0].predict_quantiles(build_features(test))
    pd.testing.assert_frame_equal(first, again.predict_quantiles(build_features(test)))


def test_manifest_ranges_are_the_real_training_ranges(tmp_path, fitted):
    """Data 5 / Monitoring 2: the recorded input ranges (used for out-of-range warnings) match the training data."""
    _, train, _ = fitted
    ranges = manifest_io.feature_ranges(train, list(NUMERIC_FEATURES))
    for column, (low, high) in ranges.items():
        assert low == float(train[column].min()) and high == float(train[column].max())
        assert HARD_RANGES[column][0] <= low and high <= HARD_RANGES[column][1]      # inside the contract


def test_the_model_must_beat_the_naive_baseline_before_it_is_accepted(fitted):
    """Model 5 / Infra 4: 'a simpler model is not better'. The median baseline is the floor."""
    model, train, test = fitted
    naive = TrainMedian()
    naive.fit(train, None)
    model_mae = float(np.mean(np.abs(model.predict_quantiles(build_features(test))["p50"] - test["wait_min"])))
    naive_mae = float(np.mean(np.abs(naive.predict(test)["p50"] - test["wait_min"])))
    assert model_mae < 0.5 * naive_mae, (model_mae, naive_mae)


def test_extreme_inputs_give_finite_ordered_answers(fitted):
    """Monitoring 5: no NaN or inf, and p10 <= p50 <= p90, at the corners of the input contract and beyond the
    training range (the surge reached 113 patients; a request may ask for far more)."""
    model, _, _ = fitted
    corners = []
    for patients in (0, 80, 150, 400):
        for doctors in (1, 10):
            for consult in (4.0, 20.0):
                corners.append({"date": "2026-08-01", "patients_ahead": patients, "doctors_on_duty": doctors,
                                "arrival_hour": 8, "avg_consult_min": consult, "lab_tests_pending": 0.0,
                                "distance_km": 0.5, "department": "General", "wing": "New Wing"})
    out = model.predict_quantiles(build_features(pd.DataFrame(corners)))
    assert np.isfinite(out.to_numpy()).all()
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
    assert (out["p50"] > 0).all()


def test_quantiles_are_ordered_on_random_inputs(fitted):
    """The range shown to a patient must never be inverted, whatever the input."""
    model, _, _ = fitted
    rng = np.random.default_rng(5)
    n = 300
    frame = pd.DataFrame({
        "date": "2026-07-15", "patients_ahead": rng.integers(0, 130, n), "doctors_on_duty": rng.integers(1, 11, n),
        "arrival_hour": rng.integers(8, 18, n), "avg_consult_min": rng.uniform(4, 20, n).round(1),
        "lab_tests_pending": rng.integers(0, 41, n).astype(float), "distance_km": rng.uniform(0.5, 40, n).round(1),
        "department": rng.choice(["General", "Orthopaedics", "Paediatrics"], n),
        "wing": rng.choice(["Old Wing", "New Wing", "Annexe"], n)})
    out = model.predict_quantiles(build_features(frame))
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
