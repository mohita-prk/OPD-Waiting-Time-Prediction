"""POST /lab/monitor: staff key, bounds and row cap, one panel shape on every tab, real source needs no scoring, report download."""

import hashlib
import json
import shutil

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

import app.api.lab as lab_module
import opd.lab.monitor as monitor_module
from app.api.main import app
from opd.lab.panel import PANEL_KEYS
from opd.serving.store import online_state, outcomes, prediction_log

API_KEY = "lab-monitor-key"
REAL_LABEL = ("Project labelled history, out-of-time rolling backtest (each month predicted from earlier months only). "
              "Not a real hospital's live data.")
RANDOM_LABEL = "synthetic: describes the model under these settings, not real life"
RANDOM = {"source": "random", "random": {"rows": 50}, "seed": 7}
SIMULATE = {"source": "simulate", "simulate": {"patients_per_day": 10, "history_days": 14, "horizon_days": 2}, "seed": 7}
REAL = {"source": "real"}
BLOCKS = {"data_drift", "target_drift", "concept_drift", "performance", "champion_challenger", "operational", "verdict"}


@pytest.fixture()
def client(deployed_model, tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    monkeypatch.setitem(lab_module.LAB["limits"], "latency_sample", 20)
    monkeypatch.setitem(lab_module.LAB["limits"], "action_sample", 4)
    with TestClient(app, headers={"X-API-Key": API_KEY}) as test_client:
        yield test_client


def production_counts(client) -> dict[str, int]:
    store = client.app.state.pipeline.store
    with store.engine.connect() as conn:
        return {t.name: int(conn.execute(select(func.count()).select_from(t)).scalar()) for t in (prediction_log, outcomes, online_state)}


# ----------------------------------------------------------------------------------------------- auth, bounds
@pytest.mark.parametrize("path", ["/lab/monitor", "/lab/monitor/report"])
def test_the_monitor_routes_need_the_staff_key(client, path):
    assert client.post(path, json=REAL, headers={"X-API-Key": ""}).status_code == 401
    assert client.post(path, json=REAL, headers={"X-API-Key": "wrong"}).status_code == 401
    assert TestClient(client.app).post(path, json=REAL).status_code == 401


@pytest.mark.parametrize("body", [
    {"source": "chaos"}, {"unknown": 1}, {"seed": -1}, {"seed": 2147483648},
    {"source": "random", "random": {"rows": 301}},                           # the monitor row cap (limits.monitor_rows_max)
    {"source": "random", "random": {"rows": 49}}, {"source": "random", "random": {"rows": "many"}},
    {"source": "random", "random": {"avg_queue": 4}}, {"source": "random", "random": {"noise_sd": 31}},
    {"source": "random", "random": {"wings": 4}}, {"source": "random", "random": {"seed": 3}},   # the seed is the request's
    {"source": "simulate", "simulate": {"patients_per_day": 100, "horizon_days": 4}},         # 100 x 4 = 400 > 300
    {"source": "simulate", "simulate": {"patients_per_day": 201}}, {"source": "simulate", "simulate": {"preset": "chaos"}},
    {"source": "simulate", "simulate": {"history_days": 13}}, {"source": "simulate", "simulate": {"rolling": True}},
])
def test_values_beyond_the_bounds_and_the_row_cap_are_422(client, body):
    assert client.post("/lab/monitor", json=body).status_code == 422
    assert client.post("/lab/monitor/report", json=body).status_code == 422


def test_the_row_cap_is_exactly_the_configured_limit(client):
    assert lab_module.LAB["limits"]["monitor_rows_max"] == 300
    config = client.get("/lab/config").json()
    assert config["limits"]["monitor_rows_max"] == 300 and config["monitor"]["rows_max"] == 300
    assert config["monitor"]["segment_flag_ratio"] == 1.5 and config["monitor"]["segment_min_n"] == 20
    ok = {"source": "simulate", "simulate": {"patients_per_day": 150, "horizon_days": 2, "history_days": 14}}   # 300: accepted by validation
    assert lab_module.MonitorBody(**ok).simulate.patients_per_day == 150


# ------------------------------------------------------------------------------------------ panels and labels
def test_every_tab_returns_the_same_panel_keys_and_the_monitor_fills_drift_champion_and_latency(client):
    real_tab = client.get("/lab/real").json()
    random_tab = client.post("/lab/random", json={"rows": 50, "seed": 7}).json()
    simulate_tab = client.post("/lab/simulate", json={"patients_per_day": 10, "history_days": 14, "horizon_days": 2,
                                                      "reveal": True, "seed": 7}).json()
    assert tuple(real_tab["panel"]) == tuple(random_tab["panel"]) == tuple(simulate_tab["panel"]) == PANEL_KEYS
    for body, label in ((REAL, REAL_LABEL), (RANDOM, RANDOM_LABEL), (SIMULATE, RANDOM_LABEL)):
        response = client.post("/lab/monitor", json=body)
        assert response.status_code == 200, response.text
        out = response.json()
        assert tuple(out["panel"]) == PANEL_KEYS
        assert {"panel", "label", "warnings", "run", "monitor"} <= set(out) and BLOCKS <= set(out["monitor"])
        assert out["label"] == label == out["panel"]["label"] and isinstance(out["warnings"], list)
        assert out["run"] == out["panel"]["run"] and len(out["run"]["run_id"]) == 12
        panel = out["panel"]
        assert set(panel["drift"]) == {"data_drift", "target_drift", "concept_drift"}
        assert panel["champion"]["decision"] in ("keep", "promote") and panel["champion"] == out["monitor"]["champion_challenger"]
        assert out["monitor"]["concept_drift"]["worst_segment"] is not None or out["monitor"]["n"] < 20
        verdict = out["monitor"]["verdict"]
        assert verdict["headline"] in ("KEEP the champion", "PROMOTE the challenger") and verdict["text"].startswith(verdict["headline"])
        record = out["monitor"]["champion_challenger"]["decision_record"]
        assert record["run_id"] == out["run"]["run_id"] and "timestamp" not in record and record["decision"] == panel["champion"]["decision"]
    scored = client.post("/lab/monitor", json=RANDOM).json()
    assert scored["panel"]["latency"]["n"] == 50 and scored["panel"]["latency"]["challenger"]["n"] == 50
    assert scored["monitor"]["operational"]["error_rate"] == 0 and scored["monitor"]["operational"]["health"]["ready"] is True
    assert scored["panel"]["source"] == "synthetic_lab" and scored["run"]["params"]["rows"] == 50


def test_the_real_source_needs_no_scoring(client, monkeypatch):
    def refuse(*args, **kwargs):
        raise RuntimeError("scoring must not run for the real source")

    monkeypatch.setattr(lab_module, "LabSession", refuse)
    monkeypatch.setattr(monitor_module, "LabSession", refuse)
    response = client.post("/lab/monitor", json=REAL)
    assert response.status_code == 200
    body = response.json()
    assert body["panel"]["n"] == 624 and body["monitor"]["operational"]["scored"] is False
    assert body["panel"]["latency"] is None and body["panel"]["source"] == "project_history"
    assert body["monitor"]["champion_challenger"]["versions"]["challenger"] == "plain_gbm (stored backtest)"


def test_the_real_source_is_deterministic_and_its_run_id_follows_the_settings(client):
    one, two = client.post("/lab/monitor", json=REAL).json(), client.post("/lab/monitor", json=REAL).json()
    assert one["monitor"] == two["monitor"] and one["run"] == two["run"]
    a = client.post("/lab/monitor", json=RANDOM).json()
    b = client.post("/lab/monitor", json={**RANDOM, "seed": 8}).json()
    assert a["run"]["run_id"] != b["run"]["run_id"] and a["run"]["seed"] == 7


def test_random_source_is_deterministic_apart_from_timings(client):
    one, two = client.post("/lab/monitor", json=RANDOM).json(), client.post("/lab/monitor", json=RANDOM).json()
    strip = lambda m: {k: v for k, v in m.items() if k != "operational"}  # noqa: E731 - timings differ run to run
    assert strip(one["monitor"]) == strip(two["monitor"]) and one["run"] == two["run"]


# --------------------------------------------------------------------------------------------------- failure
def test_a_missing_challenger_is_a_clear_404_for_scored_sources_and_the_real_source_still_works(client, tmp_path, monkeypatch):
    monkeypatch.setattr(lab_module, "_challenger_dir", lambda pipeline: tmp_path / "no-challenger-here")
    for body in (RANDOM, SIMULATE):
        response = client.post("/lab/monitor", json=body)
        assert response.status_code == 404 and "challenger" in response.json()["detail"].lower()
    empty = tmp_path / "empty-challenger"
    empty.mkdir()
    monkeypatch.setattr(lab_module, "_challenger_dir", lambda pipeline: empty)
    response = client.post("/lab/monitor", json=RANDOM)
    assert response.status_code == 404 and "could not be loaded" in response.json()["detail"]
    assert client.post("/lab/monitor", json=REAL).status_code == 200


def _set_dirs(client, monkeypatch, *, challenger, shadow):
    pipeline = client.app.state.pipeline
    monkeypatch.setattr(pipeline, "challenger_dir", challenger)
    monkeypatch.setattr(pipeline, "shadow_dir", shadow)
    return pipeline


def test_the_challenger_folder_is_the_configured_challenger_then_the_shadow_folder(client, deployed_model, tmp_path, monkeypatch):
    good, absent = deployed_model / "challenger", tmp_path / "absent"
    monkeypatch.setattr(lab_module, "PROJECT_ROOT", tmp_path / "root-without-models")      # the cfg fallback finds nothing
    pipeline = _set_dirs(client, monkeypatch, challenger=good, shadow=None)                 # only the challenger dir set -> used
    assert lab_module._challenger_dir(pipeline) == good
    assert client.post("/lab/monitor", json=RANDOM).status_code == 200
    _set_dirs(client, monkeypatch, challenger=good, shadow=absent)                          # both set -> the challenger wins
    assert lab_module._challenger_dir(pipeline) == good
    assert client.post("/lab/monitor", json=RANDOM).status_code == 200
    _set_dirs(client, monkeypatch, challenger=None, shadow=good)                            # only the shadow dir set -> the shadow
    assert lab_module._challenger_dir(pipeline) == good
    assert client.post("/lab/monitor", json=RANDOM).status_code == 200


def test_the_challenger_folder_falls_back_to_the_config_and_none_found_is_a_readable_404_without_a_path(client, deployed_model, tmp_path, monkeypatch):
    pipeline = _set_dirs(client, monkeypatch, challenger=None, shadow=None)
    assert lab_module._challenger_dir(pipeline) == lab_module.PROJECT_ROOT / pipeline.cfg["serving"]["shadow_dir"]
    monkeypatch.setattr(lab_module, "PROJECT_ROOT", tmp_path / "root-without-models")
    shutil.copytree(deployed_model / "champion", tmp_path / "lonely" / "champion")           # a loadable champion with no sibling
    monkeypatch.setattr(pipeline, "model_dir", tmp_path / "lonely" / "champion")
    for body in (RANDOM, SIMULATE):
        response = client.post("/lab/monitor", json=body)
        detail = response.json()["detail"]
        assert response.status_code == 404 and "No challenger model directory was found" in detail
        assert str(tmp_path) not in detail and "root-without-models" not in detail and "\\" not in detail


def _models_root(tmp_path, deployed_model, champion_name, challenger_name):
    """A folder holding copies of the test champion and challenger under the given names (a 'shipped image' layout)."""
    root = tmp_path / "shipped"
    shutil.copytree(deployed_model / "champion", root / champion_name)
    shutil.copytree(deployed_model / "challenger", root / challenger_name)
    return root


@pytest.mark.parametrize(("champion_name", "challenger_name"), [("champion_v4", "challenger_v4"), ("champion", "challenger")])
def test_the_challenger_is_the_sibling_of_the_champion_folder_when_nothing_is_configured(
        client, deployed_model, tmp_path, monkeypatch, champion_name, challenger_name):
    root = _models_root(tmp_path, deployed_model, champion_name, challenger_name)
    monkeypatch.setattr(lab_module, "PROJECT_ROOT", tmp_path / "root-without-models")
    pipeline = _set_dirs(client, monkeypatch, challenger=None, shadow=None)
    monkeypatch.setattr(pipeline, "model_dir", root / champion_name)
    assert lab_module._challenger_dir(pipeline) == root / challenger_name
    for body in (RANDOM, SIMULATE):
        response = client.post("/lab/monitor", json=body)
        assert response.status_code == 200
        assert response.json()["monitor"]["champion_challenger"]["versions"]["challenger"]


def test_a_configured_but_missing_or_manifestless_folder_falls_through_to_the_sibling(client, deployed_model, tmp_path, monkeypatch):
    root = _models_root(tmp_path, deployed_model, "champion_v4", "challenger_v4")
    (tmp_path / "no-manifest").mkdir()
    monkeypatch.setattr(lab_module, "PROJECT_ROOT", tmp_path / "root-without-models")
    pipeline = _set_dirs(client, monkeypatch, challenger=tmp_path / "no-manifest", shadow=tmp_path / "absent")
    monkeypatch.setattr(pipeline, "model_dir", root / "champion_v4")
    assert lab_module._challenger_dir(pipeline) == root / "challenger_v4"
    assert client.post("/lab/monitor", json=RANDOM).status_code == 200


def test_a_valid_configured_folder_wins_over_the_sibling(client, deployed_model, tmp_path, monkeypatch):
    root = _models_root(tmp_path, deployed_model, "champion_v4", "challenger_v4")
    configured = deployed_model / "challenger"
    pipeline = _set_dirs(client, monkeypatch, challenger=None, shadow=configured)
    monkeypatch.setattr(pipeline, "model_dir", root / "champion_v4")
    assert lab_module._challenger_dir(pipeline) == configured
    pipeline = _set_dirs(client, monkeypatch, challenger=configured, shadow=None)
    assert lab_module._challenger_dir(pipeline) == configured


def test_no_candidate_and_no_sibling_anywhere_is_a_404_without_a_path(client, deployed_model, tmp_path, monkeypatch):
    shutil.copytree(deployed_model / "champion", tmp_path / "alone" / "champion_v4")
    monkeypatch.setattr(lab_module, "PROJECT_ROOT", tmp_path / "root-without-models")
    pipeline = _set_dirs(client, monkeypatch, challenger=tmp_path / "absent-a", shadow=tmp_path / "absent-b")
    monkeypatch.setattr(pipeline, "model_dir", tmp_path / "alone" / "champion_v4")
    response = client.post("/lab/monitor", json=RANDOM)
    detail = response.json()["detail"]
    assert response.status_code == 404 and "No challenger model directory was found" in detail
    assert str(tmp_path) not in detail and "absent" not in detail and "\\" not in detail


def test_missing_data_files_are_reported_not_a_500(client, tmp_path, monkeypatch):
    monkeypatch.setattr(lab_module, "PROCESSED_DIR", tmp_path / "no-such-dir")
    body = client.post("/lab/monitor", json=REAL).json()
    assert body["monitor"]["data_drift"]["status"] == "unavailable" and body["monitor"]["target_drift"]["available"] is False
    assert any("not bundled" in w for w in body["warnings"])
    monkeypatch.setattr(lab_module, "BACKTEST_PATH", tmp_path / "nothing.csv")
    missing = client.post("/lab/monitor", json=REAL)
    assert missing.status_code == 404 and "not bundled" in missing.json()["detail"]


def test_no_model_loaded_is_503(tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'x.db').as_posix()}")
    monkeypatch.setenv("OPD_AUTH_DISABLED", "1")
    with TestClient(app) as bare:
        assert bare.post("/lab/monitor", json=REAL).status_code == 503


# ---------------------------------------------------------------------------------------------- report, isolation
def test_the_report_downloads_the_monitor_block_as_a_json_file(client):
    shown = client.post("/lab/monitor", json=REAL).json()
    response = client.post("/lab/monitor/report", json=REAL)
    assert response.status_code == 200 and response.headers["content-type"].startswith("application/json")
    disposition = response.headers["content-disposition"]
    assert disposition == f'attachment; filename="opd-lab-monitor-{shown["run"]["run_id"]}.json"'
    assert json.loads(response.text) == shown["monitor"]


def test_production_database_is_unchanged_by_monitor_calls(client):
    shown = client.post("/predict", json={"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
                                          "lab_tests_pending": 8, "distance_km": 12.4, "department": "General",
                                          "wing": "Old Wing"}).json()
    assert client.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 70}).status_code == 200
    before = production_counts(client)
    assert before["prediction_log"] == 1 and before["outcomes"] == 1
    for body in (REAL, RANDOM, SIMULATE):
        assert client.post("/lab/monitor", json=body).status_code == 200
    assert client.post("/lab/monitor/report", json=RANDOM).status_code == 200
    assert production_counts(client) == before
