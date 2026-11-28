"""Feedback checks in the V4 profile (age, impossible wait, clock skew) and the unchanged V3 behaviour."""

from datetime import UTC, datetime, timedelta, timezone

import pytest

from opd.config import load_config
from opd.serving.pipeline import FeedbackError, ServingPipeline
from opd.serving.store import Store, now_iso, parse_iso

REQUEST = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
           "lab_tests_pending": 8, "distance_km": 12.0, "department": "General",
           "wing": "New Wing", "visit_date": None}


@pytest.fixture()
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'fb.db').as_posix()}")


def make_pipeline(store, deployed_model, profile):
    pipe = ServingPipeline(load_config(profile=profile), store, deployed_model / "champion",
                           deployed_model / "challenger")
    pipe.load()
    return pipe


@pytest.fixture()
def v4(store, deployed_model):
    return make_pipeline(store, deployed_model, "v4")


@pytest.fixture()
def v3(store, deployed_model):
    return make_pipeline(store, deployed_model, "v3")


def predict_and_clock(pipe, request_id="req-fb-000001"):
    """Predict, then return the prediction's stored creation time (the clock is moved relative to it)."""
    pipe.predict(REQUEST, request_id)
    return parse_iso(pipe.store.get_prediction(request_id)["created_at"])


def state(store):
    """Everything feedback may write: outcomes, wing corrections, conformal scores, the adaptive level."""
    return (store.counts(), store.bias_map(), store.recent_conformal_scores(1000), store.alpha_state(0.2))


def reject(pipe, request_id, actual, code):
    before = state(pipe.store)
    with pytest.raises(FeedbackError) as raised:
        pipe.feedback(request_id, actual)
    assert raised.value.code == code
    assert state(pipe.store) == before                                       # atomicity: nothing was written
    assert not pipe.store.has_outcome(request_id)
    return raised.value


# ---------------------------------------------------------------------------------------------- accepted
def test_v4_accepts_plausible_feedback_and_writes_everything(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created + timedelta(minutes=40)
    result = v4.feedback("req-fb-000001", 35.0)
    assert result["recorded"] is True and v4.store.has_outcome("req-fb-000001")
    assert v4.store.counts()["outcomes"] == 1 and len(v4.store.recent_conformal_scores(10)) == 1


def test_v4_boundaries_are_inclusive(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created + timedelta(hours=24)                         # exactly max_feedback_age_h
    assert v4.feedback("req-fb-000001", 0.0)["recorded"] is True             # a wait of 0 is real
    created = predict_and_clock(v4, "req-fb-000002")
    v4.clock = lambda: created + timedelta(minutes=30)
    assert v4.feedback("req-fb-000002", 35.0)["recorded"] is True            # 30 min elapsed + 5 min tolerance


# ---------------------------------------------------------------------------------------------- rejected
def test_v4_rejects_feedback_older_than_the_limit(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created + timedelta(hours=24, seconds=1)
    error = reject(v4, "req-fb-000001", 30.0, 422)
    assert "24" in str(error)


def test_v4_rejects_a_wait_longer_than_the_time_that_has_passed(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created + timedelta(minutes=30)
    reject(v4, "req-fb-000001", 35.5, 422)                                   # 30 + 5 tolerance = 35
    v4.clock = lambda: created + timedelta(seconds=10)
    reject(v4, "req-fb-000001", 120.0, 422)


def test_v4_rejects_a_prediction_created_in_the_future(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created - timedelta(minutes=2)                        # the clock runs behind the stored time
    error = reject(v4, "req-fb-000001", 0.0, 409)
    assert "clock" in str(error)


def test_v4_rejects_waits_outside_0_1440(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created + timedelta(hours=23, minutes=58)
    reject(v4, "req-fb-000001", 1441.0, 422)
    reject(v4, "req-fb-000001", -0.5, 422)


def test_a_rejected_feedback_does_not_poison_a_later_valid_one(v4):
    created = predict_and_clock(v4)
    v4.clock = lambda: created + timedelta(minutes=20)
    reject(v4, "req-fb-000001", 90.0, 422)
    assert v4.feedback("req-fb-000001", 18.0)["recorded"] is True
    with pytest.raises(FeedbackError) as raised:
        v4.feedback("req-fb-000001", 19.0)
    assert raised.value.code == 409                                          # duplicate handling is unchanged
    assert v4.store.counts()["outcomes"] == 1


def test_unknown_request_is_still_404_in_v4(v4):
    with pytest.raises(FeedbackError) as raised:
        v4.feedback("never-seen-id", 10.0)
    assert raised.value.code == 404


# ---------------------------------------------------------------------------------------------- V3 unchanged
def test_v3_has_no_age_or_clock_checks(v3):
    created = predict_and_clock(v3)
    v3.clock = lambda: created - timedelta(days=3)                           # even a future prediction time
    assert v3.feedback("req-fb-000001", 500.0)["recorded"] is True           # a long wait right after: accepted in V3
    created = predict_and_clock(v3, "req-fb-000002")
    v3.clock = lambda: created + timedelta(days=30)
    assert v3.feedback("req-fb-000002", 20.0)["recorded"] is True


# ---------------------------------------------------------------------------------------------- UTC storage
def test_stored_timestamps_are_timezone_aware_utc(v4):
    created = predict_and_clock(v4)
    assert created.tzinfo is not None and created.utcoffset() == timedelta(0)
    assert now_iso().endswith("Z")
    assert abs((datetime.now(UTC) - parse_iso(now_iso())).total_seconds()) < 5


def test_parse_iso_handles_z_offsets_and_naive_values():
    assert parse_iso("2026-11-28T10:00:00Z") == datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
    assert parse_iso("2026-11-28T15:30:00+05:30") == datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
    naive = parse_iso("2026-11-28T10:00:00")
    assert naive.tzinfo is not None and naive == datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)


def test_pipeline_uses_the_configured_clinic_timezone(store, deployed_model):
    cfg = load_config(profile="v4")
    cfg["serving"]["clinic_timezone"] = "Pacific/Auckland"
    pipe = ServingPipeline(cfg, store, deployed_model / "champion")
    assert pipe.timezone == "Pacific/Auckland"
    assert make_pipeline(store, deployed_model, "v3").timezone == "Asia/Kolkata"
