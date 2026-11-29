"""The API without its database: predictions keep working, the log is kept in the outbox (Rohan)."""

import hashlib
import json
import sqlite3

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

import app.api.main as api_main
from app.api.main import app
from opd.serving.pipeline import DEGRADED_WARNING

BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}
KEY = "degraded-test-key"


@pytest.fixture()
def environment(deployed_model, tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(KEY.encode()).hexdigest())
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    return tmp_path


def test_unreachable_database_still_gives_predictions(environment, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@127.0.0.1:1/x")          # nothing listens on port 1
    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200 and ready.json()["database"] == "unavailable"
        shown = client.post("/predict", json=BODY)
        assert shown.status_code == 200 and DEGRADED_WARNING in shown.json()["warnings"]
        assert shown.json()["range"]["low"] <= shown.json()["estimate"] <= shown.json()["range"]["high"]
        staff = {"X-API-Key": KEY}
        assert client.post("/feedback", json={"request_id": shown.json()["request_id"], "actual_wait_min": 60},
                           headers=staff).status_code == 503
        assert client.get("/metrics", headers=staff).status_code == 503
        assert client.get("/shadow", headers=staff).status_code == 503
        assert client.get("/model", headers=staff).status_code == 200                     # no database needed
        assert client.get("/health").status_code == 200


def test_a_database_failure_in_the_middle_does_not_stop_predictions(environment, monkeypatch):
    with TestClient(app) as client:
        assert client.post("/predict", json=BODY).status_code == 200
        store = client.app.state.pipeline.store

        def broken(*args, **kwargs):
            raise OperationalError("select", {}, Exception("connection lost"))

        for name in ("log_prediction", "recent_conformal_scores", "bias_map", "get_prediction", "log_shadow"):
            monkeypatch.setattr(store, name, broken)
        client.app.state.pipeline._state = None                       # force the next call to read the database
        degraded = client.post("/predict", json=BODY)
        assert degraded.status_code == 200 and DEGRADED_WARNING in degraded.json()["warnings"]
        assert client.get("/ready").json()["database"] == "unavailable"       # the failure is visible, not fatal
        assert client.post("/predict", json=BODY).status_code == 200


def test_the_last_good_state_is_used_when_the_database_goes_away(environment, monkeypatch):
    with TestClient(app) as client:
        shown = client.post("/predict", json=BODY).json()
        client.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 120},
                    headers={"X-API-Key": KEY})                          # teaches the Old Wing a correction
        pipeline = client.app.state.pipeline
        before = client.post("/predict", json=BODY).json()
        pipeline.db_ok = False                                           # the database has gone away
        fresh = client.post("/predict", json=BODY).json()
        assert DEGRADED_WARNING not in fresh["warnings"]                 # inside the cache window the state is still fresh
        pipeline._state = (0.0, *pipeline._state[1:])                    # let the cache expire: now only the last good state is left
        after = client.post("/predict", json=BODY).json()
        assert after["estimate"] == pytest.approx(before["estimate"], abs=0.05)    # cached correction still applied
        assert DEGRADED_WARNING in after["warnings"]


def _outbox_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _rows(db_path):
    with sqlite3.connect(db_path) as connection:
        return connection.execute("select count(*) from prediction_log").fetchone()[0]


def test_outbox_replays_after_reconnect(environment, monkeypatch):
    real_connect = api_main._connect_store
    state = {"up": False}
    monkeypatch.setattr(api_main, "_connect_store", lambda url: real_connect(url) if state["up"] else None)
    outbox = environment / "outbox.jsonl"
    with TestClient(app) as client:
        ids = [client.post("/predict", json=BODY).json()["request_id"] for _ in range(3)]
        assert [r["request_id"] for r in _outbox_lines(outbox)] == ids                    # 3 predictions, 3 outbox lines
        state["up"] = True
        api_main.supervise_once(client.app)
        assert _rows(environment / "api.db") == 3 and _outbox_lines(outbox) == []         # replayed, outbox emptied
        api_main.supervise_once(client.app)
        assert _rows(environment / "api.db") == 3                                          # a second pass adds nothing
        shown = client.post("/predict", json=BODY).json()
        assert client.post("/feedback", json={"request_id": ids[0], "actual_wait_min": 70},
                           headers={"X-API-Key": KEY}).status_code == 200                  # replayed rows are usable
        assert shown["request_id"]


def test_a_replay_is_idempotent_even_if_it_is_interrupted(environment, monkeypatch):
    """Insert-ignore on request_id: replaying records that were already stored adds no rows."""
    with TestClient(app) as client:
        shown = client.post("/predict", json=BODY).json()
        pipeline = client.app.state.pipeline
        record = pipeline.store.get_prediction(shown["request_id"])
        record["inputs"] = json.loads(record["inputs"])
        pipeline.outbox.append(record)                                  # the same record, "left over" from a crash
        assert pipeline.replay_outbox() == 1
        assert _rows(environment / "api.db") == 1
