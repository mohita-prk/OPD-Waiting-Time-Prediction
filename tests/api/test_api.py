"""HTTP API (Rohan): contract, validation, feedback loop, readiness and logging."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from app.api.main import app

API_KEY = "test-staff-key"

BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}


@pytest.fixture()
def client(deployed_model, tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    with TestClient(app, headers={"X-API-Key": API_KEY}) as test_client:     # staff client; /predict is public
        yield test_client


def test_health_is_always_ok_and_ready_reports_model_and_database(client):
    assert client.get("/health").json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "model_version": "test-1", "database": "ok"}


def test_ready_is_503_when_no_model_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'x.db').as_posix()}")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200          # alive, but not ready
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=BODY).status_code == 503


def test_predict_returns_estimate_range_drivers_and_a_request_id(client):
    response = client.post("/predict", json=BODY)
    assert response.status_code == 200
    data = response.json()
    assert data["range"]["low"] <= data["estimate"] <= data["range"]["high"]
    assert data["range"]["confidence"] == pytest.approx(0.8)
    assert data["model_version"] == "test-1" and len(data["drivers"]) >= 6
    assert response.headers["X-Request-ID"] == data["request_id"]


def test_request_id_from_the_caller_is_kept(client):
    response = client.post("/predict", json=BODY, headers={"X-Request-ID": "trace-abc-123"})
    assert response.json()["request_id"] == "trace-abc-123"


@pytest.mark.parametrize("change", [
    {"distance_km": 12400},              # a distance in metres
    {"doctors_on_duty": 0},
    {"patients_ahead": -1},
    {"arrival_hour": 24},
    {"wing": "Basement"},
    {"department": "Cardiology"},
    {"unexpected": 1},
    {"avg_consult_min": 0},
])
def test_invalid_input_is_rejected_with_422(client, change):
    assert client.post("/predict", json={**BODY, **change}).status_code == 422


def test_missing_field_is_rejected(client):
    incomplete = {k: v for k, v in BODY.items() if k != "wing"}
    assert client.post("/predict", json=incomplete).status_code == 422


def test_visit_date_is_accepted(client):
    assert client.post("/predict", json={**BODY, "visit_date": "2026-01-26"}).status_code == 200
    assert client.post("/predict", json={**BODY, "visit_date": "not-a-date"}).status_code == 422


def test_feedback_loop_end_to_end(client):
    shown = client.post("/predict", json=BODY).json()
    feedback = client.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 88})
    assert feedback.status_code == 200 and feedback.json()["recorded"] is True
    assert client.post("/feedback", json={"request_id": shown["request_id"],
                                          "actual_wait_min": 90}).status_code == 409
    assert client.post("/feedback", json={"request_id": "unknown-request-id",
                                          "actual_wait_min": 60}).status_code == 404
    assert client.post("/feedback", json={"request_id": shown["request_id"],
                                          "actual_wait_min": 5000}).status_code == 422
    metrics = client.get("/metrics").json()
    assert metrics["n_feedback"] == 1 and metrics["n_predictions"] == 1


def test_model_and_shadow_endpoints(client):
    info = client.get("/model").json()
    assert info["version"] == "test-1" and info["shadow"] == "test-1"
    assert "patients_ahead" in info["feature_ranges"]
    assert client.get("/shadow").json()["status"] == "no_shadow_data"
    client.post("/predict", json=BODY)
    assert client.get("/shadow").json()["status"] == "waiting_for_outcomes"


def test_cors_allows_the_local_frontend_only(client):
    ok = client.options("/predict", headers={"Origin": "http://localhost:5173",
                                             "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options("/predict", headers={"Origin": "https://evil.example",
                                              "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_requests_are_logged_as_json_with_a_request_id(client):
    import io
    import logging

    from app.api.logging_config import JsonFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("opd-pulse-api")
    logger.addHandler(handler)
    try:
        client.post("/predict", json=BODY, headers={"X-Request-ID": "log-check-0001"})
    finally:
        logger.removeHandler(handler)
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    request_lines = [line for line in lines if line.get("request_id") == "log-check-0001"]
    http_line = next(line for line in request_lines if line["message"] == "request")
    assert {"method", "path", "status_code", "duration_ms"} <= set(http_line)
    assert http_line["path"] == "/predict" and http_line["status_code"] == 200
    assert any(line.get("model_version") == "test-1" for line in request_lines)
    assert "patients_ahead" not in stream.getvalue()            # request inputs stay out of the logs


def test_api_recovers_when_the_database_comes_up_after_it(deployed_model, tmp_path, monkeypatch):
    """Found on a real cluster: Postgres took 45 s to start, the API gave up after 20 s and stayed
    unavailable forever. v3 changes the contract on purpose: the API is READY on the model alone and keeps
    predicting; the background supervisor connects the database when it appears."""
    import app.api.main as api_main

    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'late.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_AUTH_DISABLED", "1")
    real_connect = api_main._connect_store
    database_is_up = {"value": False}
    monkeypatch.setattr(api_main, "_connect_store", lambda url: real_connect(url) if database_is_up["value"] else None)
    with TestClient(app) as client:
        assert client.get("/ready").json()["database"] == "unavailable" and client.get("/ready").status_code == 200
        assert client.post("/predict", json=BODY).status_code == 200            # served without a database
        assert client.post("/feedback", json={"request_id": "whatever-12345", "actual_wait_min": 50}).status_code == 503
        database_is_up["value"] = True
        api_main.supervise_once(client.app)
        assert client.get("/ready").json()["database"] == "ok"
        shown = client.post("/predict", json=BODY).json()
        assert client.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 80}).status_code == 200
