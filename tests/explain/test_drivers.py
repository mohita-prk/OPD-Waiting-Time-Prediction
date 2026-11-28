"""Explanations (Rohan): exact Shapley split of the model's median into minutes per input group."""

import pytest
from helpers import SMALL_HGB, linear_frame

from opd.explain.drivers import GROUPS, explain_median
from opd.features.engineering import build_features
from opd.models.hybrid import HybridModel

KWARGS = {"baseline_kind": "simple", "default_consult_min": 12.5}


@pytest.fixture(scope="module")
def fitted():
    frame = linear_frame(n=500, seed=1)
    features = build_features(frame)
    model = HybridModel(SMALL_HGB, use_calendar=False).fit(features, frame["wait_min"])
    return model, frame, features


def test_typical_visit_plus_group_minutes_equals_the_median_exactly(fitted):
    model, frame, features = fitted
    for position in (0, 7, 50, 200, 399):
        explained = explain_median(model, frame.iloc[position], features.iloc[position], KWARGS)
        total = explained["reference_minutes"] + sum(g["minutes"] for g in explained["groups"])
        assert total == pytest.approx(explained["median_minutes"], abs=1e-9)
        assert explained["median_minutes"] == pytest.approx(
            float(model.predict_median(features.iloc[[position]]).iloc[0]), abs=1e-6)


def test_a_typical_patient_has_nothing_to_explain(fitted):
    model, frame, features = fitted
    typical = frame.iloc[[0]].copy()
    for column, value in model.reference_.items():
        if column in typical:
            typical[column] = value
    typical_features = build_features(typical, **KWARGS)
    typical_features["day_of_week"] = model.reference_["day_of_week"]
    typical_features["is_holiday"] = 0.0
    explained = explain_median(model, typical.iloc[0], typical_features.iloc[0], KWARGS)
    assert all(abs(g["minutes"]) < 1e-6 for g in explained["groups"])


def test_more_patients_ahead_adds_minutes_to_the_queue_group(fitted):
    model, frame, features = fitted
    row = frame.iloc[[0]].copy()
    row["patients_ahead"] = 5
    low = explain_median(model, row.iloc[0], build_features(row).iloc[0], KWARGS)
    row["patients_ahead"] = 75
    high = explain_median(model, row.iloc[0], build_features(row).iloc[0], KWARGS)
    queue = lambda e: next(g["minutes"] for g in e["groups"] if g["key"] == "queue")  # noqa: E731
    assert queue(high) > queue(low) + 20


def test_every_group_is_reported_with_a_readable_label(fitted):
    model, frame, features = fitted
    explained = explain_median(model, frame.iloc[0], features.iloc[0], KWARGS)
    assert [g["key"] for g in explained["groups"]] == list(GROUPS)
    assert all(len(g["factor"]) > 3 for g in explained["groups"])
