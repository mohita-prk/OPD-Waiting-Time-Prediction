"""HTTP API under the V4 profile (OPD_PROFILE=v4) and the V3 contract it must not disturb."""

import hashlib
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.schemas import FeedbackRequest, PredictionRequest
from opd.serving.store import parse_iso

API_KEY = "test-staff-key"
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}


def _client(deployed_model, tmp_path, monkeypatch, profile):
    if profile:
        monkeypatch.setenv("OPD_PROFILE", profile)
    else:
        monkeypatch.delenv("OPD_PROFILE", raising=False)
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    return TestClient(app, headers={"X-API-Key": API_KEY})


@pytest.fixture()
def v4(deployed_model, tmp_path, monkeypatch):
    with _client(deployed_model, tmp_path, monkeypatch, "v4") as client:
        yield client


@pytest.fixture()
def v3(deployed_model, tmp_path, monkeypatch):
    with _client(deployed_model, tmp_path, monkeypatch, None) as client:
        yield client


def today():
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()


def set_clock_after_prediction(client, request_id, minutes):
    """Make the pipeline's clock read ``minutes`` after the stored creation time of the prediction."""
    pipeline = client.app.state.pipeline
    created = parse_iso(pipeline.store.get_prediction(request_id)["created_at"])
    pipeline.clock = lambda: created + timedelta(minutes=minutes)


# ----------------------------------------------------------------------------------------------- distance
@pytest.mark.parametrize("distance, status", [(0, 200), (12.4, 200), (100, 200), (100.5, 422), (150, 422),
                                              (12400, 422), (-1, 422)])
def test_v4_distance_over_100_km_is_rejected_never_rescaled(v4, distance, status):
    assert v4.post("/predict", json={**BODY, "distance_km": distance}).status_code == status


def test_v3_keeps_the_schema_limit_of_200_km(v3):
    assert v3.post("/predict", json={**BODY, "distance_km": 150}).status_code == 200      # V3: units fixer, as before
    assert v3.post("/predict", json={**BODY, "distance_km": 201}).status_code == 422


# ----------------------------------------------------------------------------------------------- visit date
def test_v4_visit_date_must_be_within_one_day_of_today_in_the_clinic_zone(v4):
    for offset, status in [(0, 200), (-1, 200), (1, 200), (-2, 422), (2, 422), (400, 422)]:
        visit = (today() + timedelta(days=offset)).isoformat()
        assert v4.post("/predict", json={**BODY, "visit_date": visit}).status_code == status, offset
    assert v4.post("/predict", json=BODY).status_code == 200                              # no date: today


def test_v3_accepts_any_visit_date(v3):
    assert v3.post("/predict", json={**BODY, "visit_date": "2026-01-26"}).status_code == 200


def test_visit_date_window_follows_the_clinic_timezone_not_utc():
    from opd.features.engineering import today_local

    assert today_local("Asia/Kolkata").date() == datetime.now(ZoneInfo("Asia/Kolkata")).date()
    for zone in ("Pacific/Kiritimati", "Pacific/Pago_Pago", "UTC"):
        assert today_local(zone).date() == datetime.now(ZoneInfo(zone)).date()


# ----------------------------------------------------------------------------------------------- site
@pytest.mark.parametrize("site, status", [("clinic_A.1-north", 200), ("a" * 40, 200), ("a" * 41, 422),
                                          ("bad site", 422), ("", 422), ("x;drop", 422)])
def test_site_pattern(v4, site, status):
    assert v4.post("/predict", json={**BODY, "site": site}).status_code == status


def test_site_is_stored_in_the_logged_inputs_in_v4(v4):
    first = v4.post("/predict", json={**BODY, "site": "north-clinic"}).json()["request_id"]
    second = v4.post("/predict", json=BODY).json()["request_id"]
    store = v4.app.state.pipeline.store
    import json

    assert json.loads(store.get_prediction(first)["inputs"])["site"] == "north-clinic"
    assert json.loads(store.get_prediction(second)["inputs"])["site"] == "default"


def test_v3_logs_no_site_unless_one_was_given(v3):
    import json

    plain = v3.post("/predict", json=BODY).json()["request_id"]
    named = v3.post("/predict", json={**BODY, "site": "north"}).json()["request_id"]
    store = v3.app.state.pipeline.store
    assert "site" not in json.loads(store.get_prediction(plain)["inputs"])
    assert json.loads(store.get_prediction(named)["inputs"])["site"] == "north"


# ----------------------------------------------------------------------------------------------- feedback range
@pytest.mark.parametrize("actual, status", [(0, 200), (1, 200), (-1, 422), (1441, 422), (5000, 422)])
def test_v4_feedback_range_over_http(v4, actual, status):
    shown = v4.post("/predict", json=BODY).json()
    if actual == 1:
        set_clock_after_prediction(v4, shown["request_id"], 10)                  # 1 minute is possible after 10
    reply = v4.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": actual})
    assert reply.status_code == status


def test_v4_accepts_1440_minutes_when_that_much_time_has_passed(v4):
    shown = v4.post("/predict", json=BODY).json()
    set_clock_after_prediction(v4, shown["request_id"], 1438)                     # inside 24 h, within tolerance
    reply = v4.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 1440})
    assert reply.status_code == 200 and reply.json()["recorded"] is True


def test_v4_rejects_a_wait_longer_than_the_time_since_the_prediction_over_http(v4):
    shown = v4.post("/predict", json=BODY).json()
    reply = v4.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 90})
    assert reply.status_code == 422
    assert v4.app.state.pipeline.store.counts()["outcomes"] == 0


def test_v3_feedback_range_is_unchanged(v3):
    shown = v3.post("/predict", json=BODY).json()
    for actual in (0, 0.4, 601, 1000):
        reply = v3.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": actual})
        assert reply.status_code == 422, actual
    assert v3.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 600}).status_code == 200


# --------------------------------------------------------------------------------------- schema objects
def test_schema_objects_follow_the_profile(monkeypatch):
    monkeypatch.setenv("OPD_PROFILE", "v4")
    assert FeedbackRequest(request_id="abcdefgh", actual_wait_min=1440).actual_wait_min == 1440
    with pytest.raises(ValueError):
        PredictionRequest(**BODY, visit_date=datetime.now(UTC).date() + timedelta(days=30))
    monkeypatch.setenv("OPD_PROFILE", "v3")
    assert FeedbackRequest(request_id="abcdefgh", actual_wait_min=600).actual_wait_min == 600
    with pytest.raises(ValueError):
        FeedbackRequest(request_id="abcdefgh", actual_wait_min=0)
    assert PredictionRequest(**BODY, visit_date=datetime.now(UTC).date() + timedelta(days=30)).site == "default"
