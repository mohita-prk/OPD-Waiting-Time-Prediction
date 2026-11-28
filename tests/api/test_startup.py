"""Startup, supervisor and request hygiene of the API (Rohan)."""

import hashlib
import shutil
import time

import pytest
from fastapi.testclient import TestClient

import app.api.main as api_main
from app.api.main import app, create_app
from opd.serving.store import engine_options

BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}
KEY = "startup-test-key"


@pytest.fixture()
def environment(deployed_model, tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(KEY.encode()).hexdigest())
    return tmp_path


def test_model_appears_after_startup(environment, deployed_model, monkeypatch):
    """The model is retried on its own: a model directory that is created after the API started is picked up."""
    later = environment / "model_arrives_later"
    monkeypatch.setenv("OPD_MODEL_DIR", str(later))
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 503
        shutil.copytree(deployed_model / "champion", later)
        api_main.supervise_once(client.app)
        ready = client.get("/ready")
        assert ready.status_code == 200 and ready.json()["model_version"] == "test-1"
        assert client.post("/predict", json=BODY).status_code == 200


def test_requests_never_take_a_lock_or_run_the_supervisor(environment, monkeypatch):
    """Once ready, /ready and /predict only read flags: no start lock exists and the supervisor is not run
    from a request (the old design took a global lock on every request)."""
    calls = {"supervise": 0}
    original = api_main.supervise_once

    def counting(application):
        calls["supervise"] += 1
        return original(application)

    monkeypatch.setattr(api_main, "supervise_once", counting)
    monkeypatch.setattr(api_main, "RETRY_SECONDS", 3600.0)           # the thread will not fire during the test
    with TestClient(app) as client:
        assert not hasattr(client.app.state, "start_lock")
        for _ in range(20):
            assert client.get("/ready").status_code == 200
            assert client.post("/predict", json=BODY).status_code == 200
    assert calls["supervise"] == 0


def test_the_supervisor_thread_reconnects_the_database_by_itself(environment, monkeypatch):
    real_connect = api_main._connect_store
    state = {"up": False}
    monkeypatch.setattr(api_main, "_connect_store", lambda url: real_connect(url) if state["up"] else None)
    monkeypatch.setattr(api_main, "RETRY_SECONDS", 0.05)
    with TestClient(app) as client:
        assert client.get("/ready").json()["database"] == "unavailable"
        state["up"] = True
        deadline = time.time() + 5
        while time.time() < deadline and client.get("/ready").json()["database"] != "ok":
            time.sleep(0.05)
        assert client.get("/ready").json()["database"] == "ok"
    assert not client.app.state.supervisor.is_alive()                # stopped with the app


def test_engine_options_have_timeouts():
    postgres = engine_options("postgresql+psycopg://u:p@db:5432/x")
    assert postgres["connect_args"]["connect_timeout"] <= 5 and postgres["pool_timeout"] <= 10
    assert engine_options("sqlite:///x.db")["connect_args"]["timeout"] > 0


# ------------------------------------------------------------------------------------- request hygiene
def test_bad_request_id_replaced(environment):
    with TestClient(app) as client:
        long_id = client.post("/predict", json=BODY, headers={"X-Request-ID": "a" * 200}).json()["request_id"]
        assert len(long_id) == 32 and all(c in "0123456789abcdef" for c in long_id)
        for bad in ("short", "has space in it", "semi;colon-1234", "../../etc/passwd"):
            replaced = client.post("/predict", json=BODY, headers={"X-Request-ID": bad}).json()["request_id"]
            assert replaced != bad and len(replaced) == 32
        kept = client.post("/predict", json=BODY, headers={"X-Request-ID": "trace_ID-12345"}).json()["request_id"]
        assert kept == "trace_ID-12345"


def test_docs_disabled_by_default(environment):
    with TestClient(app) as client:
        assert client.get("/docs").status_code == 404 and client.get("/openapi.json").status_code == 404


def test_docs_can_be_enabled_explicitly(environment, monkeypatch):
    monkeypatch.setenv("OPD_ENABLE_DOCS", "1")
    with TestClient(create_app()) as client:
        assert client.get("/docs").status_code == 200 and client.get("/openapi.json").status_code == 200


# -------------------------------------------------------------------------------------------------- auth
@pytest.mark.parametrize("method,path,body", [("post", "/feedback", {"request_id": "abc-12345", "actual_wait_min": 50}),
                                              ("get", "/metrics", None), ("get", "/shadow", None), ("get", "/model", None)])
def test_staff_endpoints_need_the_key(environment, method, path, body):
    with TestClient(app) as client:
        send = lambda headers: getattr(client, method)(path, headers=headers, **({"json": body} if body else {}))  # noqa: E731
        assert send({}).status_code == 401
        assert send({"X-API-Key": "wrong-key"}).status_code == 401
        assert send({"X-API-Key": KEY}).status_code != 401


def test_feedback_requires_key(environment):
    with TestClient(app) as client:
        shown = client.post("/predict", json=BODY).json()
        payload = {"request_id": shown["request_id"], "actual_wait_min": 70}
        assert client.post("/feedback", json=payload).status_code == 401
        assert client.post("/feedback", json=payload, headers={"X-API-Key": KEY}).status_code == 200


def test_public_endpoints_need_no_key(environment):
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200 and client.get("/ready").status_code == 200
        assert client.post("/predict", json=BODY).status_code == 200


def test_no_configured_key_means_staff_endpoints_are_closed_unless_explicitly_disabled(environment, monkeypatch):
    monkeypatch.delenv("OPD_API_KEY_SHA256")
    with TestClient(app) as client:
        assert client.get("/metrics", headers={"X-API-Key": KEY}).status_code == 401        # fail closed
        monkeypatch.setenv("OPD_AUTH_DISABLED", "1")
        assert client.get("/metrics").status_code == 200                                       # explicit local-dev switch


def test_several_keys_can_be_configured(environment, monkeypatch):
    second = hashlib.sha256(b"second-key").hexdigest()
    monkeypatch.setenv("OPD_API_KEY_SHA256", f"{hashlib.sha256(KEY.encode()).hexdigest()}, {second}")
    with TestClient(app) as client:
        assert client.get("/metrics", headers={"X-API-Key": "second-key"}).status_code == 200
        assert client.get("/metrics", headers={"X-API-Key": KEY}).status_code == 200
