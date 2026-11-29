"""GET /monitor (V4, staff key) and the canary / pointer wiring of the API process (plan S6)."""

import dataclasses
import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from ops_helpers import copy_model_dir

from app.api import main as api_main
from app.api.main import app, auto_rollback_pass, supervise_once
from opd.registry import rollback

API_KEY = "test-staff-key"
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}


def client_for(model_dir, shadow_dir, tmp_path, monkeypatch, profile, **env):
    if profile:
        monkeypatch.setenv("OPD_PROFILE", profile)
    else:
        monkeypatch.delenv("OPD_PROFILE", raising=False)
    for name in ("OPD_ACTIVE_POINTER", "OPD_CHALLENGER_DIR", "OPD_CHALLENGER_MODE", "OPD_CANARY_PERCENT", "OPD_AUTO_ROLLBACK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPD_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(shadow_dir))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    return TestClient(app, headers={"X-API-Key": API_KEY})


@pytest.fixture()
def v4(deployed_model, tmp_path, monkeypatch):
    with client_for(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, "v4") as client:
        yield client


@pytest.fixture()
def v3(deployed_model, tmp_path, monkeypatch):
    with client_for(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, None) as client:
        yield client


def test_monitor_requires_the_staff_key(v4):
    anonymous = TestClient(app)                                  # no X-API-Key header
    assert anonymous.get("/monitor").status_code == 401
    assert v4.get("/monitor", headers={"X-API-Key": "wrong-key"}).status_code == 401
    assert v4.get("/monitor").status_code == 200


def test_monitor_is_a_v4_endpoint(v3):
    assert v3.get("/monitor").status_code == 404
    assert TestClient(app).get("/monitor").status_code == 401            # V3 or not, the key check comes first
    assert v3.get("/metrics").status_code == 200                          # the V3 endpoints are unchanged


def test_monitor_returns_metrics_alerts_and_no_identifiers(v4):
    ids = []
    for i in range(3):
        response = v4.post("/predict", json=BODY, headers={"X-Request-ID": f"monitor-request-{i:04d}"})
        assert response.status_code == 200
        ids.append(response.json()["request_id"])
    pipeline = v4.app.state.pipeline
    pipeline.clock = lambda: datetime.now(UTC) + timedelta(minutes=40)
    assert v4.post("/feedback", json={"request_id": ids[0], "actual_wait_min": 30.0}).status_code == 200
    result = v4.get("/monitor").json()
    assert result["profile"] == "v4" and result["thresholds"]["window_outcomes"] == 200
    (entry,) = result["versions"]
    assert entry["model_version"] == "test-1" and entry["arm"] == "champion" and entry["path"] == "primary"
    assert entry["n"] == 1 and entry["status"] == "insufficient evidence" and entry["coverage"] is None
    assert entry["n_served"] == 3 and entry["n_with_outcome"] == 1
    assert entry["groups"][0]["group"] == "General|Old Wing" and entry["units"][0]["unit"] == "default|Old Wing|General"
    assert result["models"][0]["model_version"] == "test-1" and result["models"][0]["stale"] is False
    text = json.dumps(result)
    assert not any(request_id in text for request_id in ids) and "patients_ahead" not in text
    assert result["alerts"] == []                                          # 3 served predictions: nothing to judge yet


def test_monitor_reports_a_stale_model(v4):
    old = (datetime.now(UTC) - timedelta(days=91)).strftime("%Y-%m-%dT%H:%M:%SZ")
    loaded = v4.app.state.pipeline.loaded
    loaded.manifest = dataclasses.replace(loaded.manifest, created_at=old)
    alerts = v4.get("/monitor").json()["alerts"]
    assert [a["code"] for a in alerts] == ["stale_model"] and alerts[0]["slice"]["model_version"] == "test-1"


def test_monitor_is_unavailable_without_the_database(v4):
    v4.app.state.pipeline.db_ok = False
    assert v4.get("/monitor").status_code == 503


def test_v4_shadow_endpoint_adds_the_paired_report(v4):
    body = v4.get("/shadow").json()
    assert body["paired"]["verdict"] is None and body["paired"]["n_paired"] == 0


# ---------------------------------------------------------------------------------- environment wiring of the process
def test_api_canary_from_the_environment(deployed_model, tmp_path, monkeypatch):
    challenger = copy_model_dir(deployed_model / "challenger", tmp_path / "challenger2", "chall-9")
    with client_for(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, "v4",
                    OPD_CHALLENGER_DIR=challenger, OPD_CANARY_PERCENT=100) as client:
        pipeline = client.app.state.pipeline
        assert pipeline.challenger is not None and pipeline.canary_percent == 100.0
        assert client.post("/predict", json=BODY).json()["model_version"] == "chall-9"
    with client_for(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, "v4",
                    OPD_CHALLENGER_DIR=challenger, OPD_CHALLENGER_MODE="shadow") as client:
        assert client.post("/predict", json=BODY).json()["model_version"] == "test-1"
    with client_for(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, "v4",
                    OPD_CHALLENGER_DIR=challenger, OPD_CHALLENGER_MODE="nonsense", OPD_CANARY_PERCENT=100) as client:
        assert client.app.state.pipeline.challenger is None


def test_api_follows_the_active_pointer_through_the_supervisor(deployed_model, tmp_path, monkeypatch):
    a = copy_model_dir(deployed_model / "champion", tmp_path / "a", "ver-a")
    b = copy_model_dir(deployed_model / "challenger", tmp_path / "b", "ver-b")
    pointer_file, audit = tmp_path / "ptr" / "active.json", tmp_path / "ops" / "log.jsonl"
    rollback.write_pointer_atomic(pointer_file, rollback.Pointer(active=str(b), previous=str(a)))
    with client_for(a, deployed_model / "challenger", tmp_path, monkeypatch, "v4", OPD_ACTIVE_POINTER=pointer_file) as client:
        monkeypatch.delenv("OPD_MODEL_DIR")                                # the explicit pointer wins over it anyway
        pipeline = client.app.state.pipeline
        assert pipeline.loaded.manifest.version == "ver-b"                 # started from the pointer, not OPD_MODEL_DIR
        rollback.rollback_to_previous(pointer_file, audit)                 # the CLI path
        supervise_once(client.app)                                         # one supervisor pass
        assert pipeline.loaded.manifest.version == "ver-a"
        assert client.get("/ready").json()["model_version"] == "ver-a"


def test_auto_rollback_pass_is_off_by_default_and_throttled(deployed_model, tmp_path, monkeypatch):
    a = copy_model_dir(deployed_model / "champion", tmp_path / "a", "ver-a")
    b = copy_model_dir(deployed_model / "challenger", tmp_path / "b", "ver-b")
    pointer_file = tmp_path / "active.json"
    rollback.write_pointer_atomic(pointer_file, rollback.Pointer(active=str(a), previous=str(b)))
    with client_for(a, b, tmp_path, monkeypatch, "v4", OPD_ACTIVE_POINTER=pointer_file, OPD_CHALLENGER_DIR=b,
                    OPD_CANARY_PERCENT=50) as client:
        assert auto_rollback_pass(client.app) is None                      # OPD_AUTO_ROLLBACK unset: never looks
        monkeypatch.setenv("OPD_AUTO_ROLLBACK", "1")
        monkeypatch.setattr(api_main, "PROJECT_ROOT", tmp_path)
        first = auto_rollback_pass(client.app, now=1000.0)
        assert first == {"acted": False, "reason": "no canary coverage alert"}
        assert auto_rollback_pass(client.app, now=1010.0) is None          # throttled to once a minute
        assert auto_rollback_pass(client.app, now=1061.0) is not None


def test_auto_pass_disables_the_canary_and_never_swaps_the_model(deployed_model, tmp_path, monkeypatch):
    a = copy_model_dir(deployed_model / "champion", tmp_path / "a", "ver-a")
    b = copy_model_dir(deployed_model / "challenger", tmp_path / "b", "ver-b")
    pointer_file = tmp_path / "active.json"
    rollback.write_pointer_atomic(pointer_file, rollback.Pointer(active=str(a), previous=str(b)))
    bad = {"alerts": [{"code": "coverage_low", "n": 200, "value": 0.5, "threshold": 0.7, "message": "x",
                       "slice": {"model_version": "ver-b", "arm": "challenger", "path": "primary", "level": "version",
                                 "key": None}}]}
    with client_for(a, b, tmp_path, monkeypatch, "v4", OPD_ACTIVE_POINTER=pointer_file, OPD_CHALLENGER_DIR=b,
                    OPD_CANARY_PERCENT=100) as client:
        pipeline = client.app.state.pipeline
        client.app.state.last_auto_check = -1e9                             # the app object is shared between tests
        client.app.state.supervisor.stop_event.set()                        # this test drives the passes itself
        client.app.state.supervisor.join(timeout=10)
        assert client.post("/predict", json=BODY).json()["model_version"] == "ver-b"
        monkeypatch.setenv("OPD_AUTO_ROLLBACK", "1")
        monkeypatch.setattr(api_main, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(api_main, "v4_monitor", lambda *args, **kwargs: bad)
        result = auto_rollback_pass(client.app, now=1000.0)
        assert result["acted"] is True and pipeline.canary_enabled is False
        pointer = rollback.read_pointer(pointer_file)
        assert (pointer.active, pointer.previous, pointer.canary_enabled) == (str(a), str(b), False)
        assert pipeline.loaded.manifest.version == "ver-a"                    # the model was not swapped
        assert client.post("/predict", json=BODY).json()["model_version"] == "ver-a"
        supervise_once(client.app)
        assert pipeline.canary_enabled is False and pipeline.loaded.manifest.version == "ver-a"
        (line,) = [json.loads(x) for x in (tmp_path / "results" / "ops" / "rollback_log.jsonl").read_text().splitlines()]
        assert line["action"] == "canary_disabled" and line["actor"] == "auto"
