"""Log hygiene (T11.2): what the API writes to its log is structured, allow-listed and free of request data.

Every line the app emits while serving /predict, /feedback, a rejected key and a forced 500 must
  * parse as JSON,
  * use only the keys in the allow-list (the formatter's own keys plus EXTRA_KEYS),
  * contain none of the request values, the actual wait or the staff key, nor any request field name.
The capture approach is the one in tests/api/test_api.py: a second handler with the app's own JsonFormatter is
attached to the "opd-pulse-api" logger (every module of the app logs through that logger).
"""

import hashlib
import io
import json
import logging
import re

import pytest
from fastapi.testclient import TestClient

from app.api.logging_config import EXTRA_KEYS, JsonFormatter
from app.api.main import app

STAFF_KEY = "staff-key-Zq83-unusual-7731"
WRONG_KEY = "wrong-key-Yx55-unusual-4409"
ALLOWED_KEYS = {"time", "level", "logger", "message", "exception"} | set(EXTRA_KEYS)

# Unusual values, so that a match in the log text cannot be a coincidence.
REQUEST = {"patients_ahead": 37, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 14.6,
           "lab_tests_pending": 23, "distance_km": 17.3, "department": "Paediatrics", "wing": "Annexe"}
ACTUAL_WAIT = 143.7

NUMERIC_FIELDS = ("patients_ahead", "lab_tests_pending", "distance_km", "avg_consult_min")
FIELD_NAMES = ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min", "lab_tests_pending",
               "distance_km", "visit_date", "actual_wait_min")
# Numbers the app legitimately logs and that could equal a request value by chance (a duration of 17.3 ms).
LEGITIMATE_NUMERIC_KEYS = ("time", "duration_ms", "estimate")


@pytest.fixture()
def log_stream():
    """Capture everything the app logs, from before start-up."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("opd-pulse-api")
    logger.addHandler(handler)
    try:
        yield stream
    finally:
        logger.removeHandler(handler)


@pytest.fixture()
def client(deployed_model, tmp_path, monkeypatch, log_stream):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(STAFF_KEY.encode()).hexdigest())
    with TestClient(app) as test_client:                   # no default key: each call says what it sends
        yield test_client


def logged_records(stream: io.StringIO) -> list[dict]:
    """Every emitted line, parsed. A line that is not JSON fails here."""
    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert lines, "the app logged nothing"
    return [json.loads(line) for line in lines]


def assert_clean(records: list[dict]) -> None:
    for record in records:
        extra = set(record) - ALLOWED_KEYS
        assert not extra, f"keys outside the allow-list: {sorted(extra)} in {record}"
    scanned = "\n".join(
        json.dumps({key: value for key, value in record.items() if key not in LEGITIMATE_NUMERIC_KEYS})
        for record in records)
    for secret in (STAFF_KEY, WRONG_KEY, "Paediatrics", "Annexe", "17.3", "14.6", "143.7"):
        assert secret not in scanned, f"{secret!r} appears in the log"
    for name in FIELD_NAMES:
        assert name not in scanned, f"request field name {name!r} appears in the log"
    for name in NUMERIC_FIELDS:                      # the key with its value, in JSON, repr or key=value form
        pattern = rf"{name}\W+{re.escape(str(REQUEST[name]))}(?!\d)"
        assert not re.search(pattern, scanned), f"{name} and its value appear together in the log"
    assert not re.search(r"actual_wait_min\W+143\.7", scanned)


def boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_every_log_line_is_allow_listed_json_without_request_values(client, log_stream, monkeypatch):
    shown = client.post("/predict", json=REQUEST, headers={"X-Request-ID": "log-hygiene-0001"})
    assert shown.status_code == 200

    feedback = client.post("/feedback", headers={"X-API-Key": STAFF_KEY},
                           json={"request_id": shown.json()["request_id"], "actual_wait_min": ACTUAL_WAIT})
    assert feedback.status_code == 200

    rejected = client.get("/metrics", headers={"X-API-Key": WRONG_KEY})
    assert rejected.status_code == 401

    monkeypatch.setattr(app.state.pipeline, "predict", boom)
    failed = client.post("/predict", json=REQUEST, headers={"X-Request-ID": "log-hygiene-0002"})
    assert failed.status_code == 500

    records = logged_records(log_stream)
    assert any(record["message"] == "request" and record.get("path") == "/predict" for record in records)
    assert any(record["message"] == "request" and record.get("path") == "/feedback" for record in records)
    assert_clean(records)


def test_a_forced_500_logs_the_exception_without_the_request_body(client, log_stream, monkeypatch):
    monkeypatch.setattr(app.state.pipeline, "predict", boom)
    response = client.post("/predict", json=REQUEST, headers={"X-Request-ID": "boom-check-0001"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Prediction failed"}

    records = logged_records(log_stream)
    failures = [record for record in records if record["message"] == "prediction failed"]
    assert len(failures) == 1
    failure = failures[0]
    assert failure["level"] == "error" and failure["request_id"] == "boom-check-0001"
    assert "RuntimeError: boom" in failure["exception"]
    http_line = next(record for record in records
                     if record["message"] == "request" and record.get("request_id") == "boom-check-0001")
    assert http_line["status_code"] == 500 and http_line["path"] == "/predict"
    assert_clean(records)
