import importlib
import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.api.logging_config import configure_json_logging


class DummyChampion:
    pipeline = None
    version = 2


class DummyPipeline:
    def predict(self, frame):
        assert frame.columns.tolist() == [
            "patients_ahead",
            "doctors_on_duty",
            "arrival_hour",
            "avg_consult_min",
            "lab_tests_pending",
            "distance_km",
            "department",
            "wing",
        ]
        return [91.25]


@pytest.fixture
def client(monkeypatch):
    main = importlib.import_module("app.api.main")
    monkeypatch.setattr(main, "load_champion", lambda root: DummyChampion())
    DummyChampion.pipeline = DummyPipeline()
    with TestClient(main.app) as test_client:
        yield test_client


def valid_payload():
    return {
        "patients_ahead": 20,
        "doctors_on_duty": 4,
        "arrival_hour": 10,
        "avg_consult_min": 12.5,
        "lab_tests_pending": 8,
        "distance_km": 12.4,
        "department": "General",
        "wing": "Old Wing",
    }


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_prediction(client):
    response = client.post("/predict", json=valid_payload())
    assert response.status_code == 200
    assert response.json() == {"prediction": 91.25}


def test_patients_ahead_above_limit(client):
    payload = valid_payload()
    payload["patients_ahead"] = 151
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_negative_lab_tests_pending(client):
    payload = valid_payload()
    payload["lab_tests_pending"] = -1
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_missing_fields(client):
    payload = valid_payload()
    del payload["wing"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "field,value",
    [
        ("department", "Unknown Department"),
        ("wing", "East Wing"),
    ],
)
def test_invalid_categorical_inputs(client, field, value):
    payload = valid_payload()
    payload[field] = value
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_extra_fields_rejected(client):
    payload = valid_payload()
    payload["record_id"] = "R50001"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_model_loading_failure(monkeypatch):
    main = importlib.import_module("app.api.main")

    def fail_load(root):
        raise RuntimeError("champion model unavailable")

    monkeypatch.setattr(main, "load_champion", fail_load)
    with pytest.raises(RuntimeError, match="champion model"):
        main.startup_load_champion()


def test_prediction_json_logging_writes_to_stdout(capsys):
    logger = logging.getLogger("opd-pulse-api")
    original_handlers = logger.handlers[:]
    for handler in original_handlers:
        logger.removeHandler(handler)

    try:
        configure_json_logging().info(
            "Prediction completed",
            extra={
                "outcome": "success",
                "status_code": 200,
                "champion_version": 2,
                "prediction": 91.25,
                "record_id": "R50001",
                "patients_ahead": 20,
            },
        )

        captured = capsys.readouterr()
        assert captured.err == ""
        assert json.loads(captured.out) == {
            "level": "info",
            "logger": "opd-pulse-api",
            "message": "Prediction completed",
            "outcome": "success",
            "status_code": 200,
            "champion_version": 2,
            "prediction": 91.25,
        }
    finally:
        for handler in logger.handlers[:]:
            logger.removeHandler(handler)
        for handler in original_handlers:
            logger.addHandler(handler)
