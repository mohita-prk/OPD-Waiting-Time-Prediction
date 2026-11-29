"""POST /lab/simulate: staff key, bounds, the work cap, the label, the flat-forecast note, truth hidden until reveal."""

import hashlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

import app.api.lab as lab_module
from app.api.main import app
from opd.lab.panel import PANEL_KEYS
from opd.serving.store import online_state, outcomes, prediction_log

API_KEY = "lab-sim-key"
RANDOM_LABEL = "synthetic: describes the model under these settings, not real life"
SMALL = {"patients_per_day": 10, "history_days": 14, "horizon_days": 2, "seed": 9}


@pytest.fixture()
def client(deployed_model, tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    monkeypatch.setitem(lab_module.LAB["limits"], "action_sample", 4)           # keeps the what-if re-scoring short
    with TestClient(app, headers={"X-API-Key": API_KEY}) as test_client:
        yield test_client


def production_counts(client) -> dict[str, int]:
    store = client.app.state.pipeline.store
    with store.engine.connect() as conn:
        return {t.name: int(conn.execute(select(func.count()).select_from(t)).scalar())
                for t in (prediction_log, outcomes, online_state)}


def test_the_route_needs_the_staff_key(client):
    assert client.post("/lab/simulate", json=SMALL, headers={"X-API-Key": ""}).status_code == 401
    assert client.post("/lab/simulate", json=SMALL, headers={"X-API-Key": "wrong"}).status_code == 401
    assert TestClient(client.app).post("/lab/simulate", json=SMALL).status_code == 401


@pytest.mark.parametrize("body", [
    {"doctors": 0}, {"doctors": 11}, {"wings": 0}, {"wings": 4}, {"patients_per_day": 9}, {"patients_per_day": 201},
    {"avg_consult": 3}, {"avg_consult": 21}, {"preset": "chaos"}, {"history_days": 13}, {"history_days": 61},
    {"horizon_days": 0}, {"horizon_days": 15}, {"seed": -1}, {"rolling": "maybe"}, {"extra": 1},
])
def test_values_outside_the_bounds_are_a_422(client, body):
    assert client.post("/lab/simulate", json={**SMALL, **body}).status_code == 422


def test_the_work_cap_is_a_422_with_a_readable_message(client):
    response = client.post("/lab/simulate", json={"patients_per_day": 200, "horizon_days": 14})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "200 patients a day x 14 forecast days = 2800" in detail and "Reduce the forecast days" in detail


@pytest.mark.parametrize("days", [[], [3], [0], [1, 9]])
def test_days_must_be_a_non_empty_subset_of_the_horizon(client, days):
    response = client.post("/lab/simulate", json={**SMALL, "days": days})
    assert response.status_code == 422 and "days must be a non-empty list" in response.json()["detail"]


def test_the_answer_has_the_label_the_run_and_the_flat_forecast_note(client):
    response = client.post("/lab/simulate", json=SMALL)
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == RANDOM_LABEL and body["run"]["run_id"] and body["run"]["seed"] == 9
    assert "forecast" in body["flatness_note"] and "queue" in body["flatness_note"]
    assert body["selected_days"] == [1, 2] and [d["day"] for d in body["series"]] == [1, 2]
    assert set(body["action"]) >= {"add", "cut", "over_minutes", "sample_rows"}
    assert isinstance(body["warnings"], list) and "typical_state" in body and "summary" in body


def test_without_reveal_no_actual_value_is_sent(client):
    response = client.post("/lab/simulate", json={**SMALL, "reveal": False})
    assert "mean_actual" not in response.text and "wait_min" not in response.text
    body = response.json()
    assert body["panel"] is None and body["reveal"] is False


def test_with_reveal_the_actuals_and_the_panel_are_included(client):
    body = client.post("/lab/simulate", json={**SMALL, "reveal": True, "days": [2]}).json()
    assert body["reveal"] is True and all("mean_actual" in day for day in body["days"])
    assert set(body["panel"]) == set(PANEL_KEYS) and body["panel"]["n"] == 10          # only the selected day
    assert body["panel"]["run"]["run_id"] == body["run"]["run_id"]


def test_the_same_body_gives_the_same_run_id_and_production_is_untouched(client):
    before = production_counts(client)
    first = client.post("/lab/simulate", json={**SMALL, "rolling": True}).json()
    second = client.post("/lab/simulate", json={**SMALL, "rolling": True}).json()
    assert first["run"] == second["run"] and first["days"] == second["days"]
    assert production_counts(client) == before


def test_config_lists_the_simulate_controls_and_presets(client):
    simulate = client.get("/lab/config").json()["simulate"]
    assert [c["name"] for c in simulate["controls"]] == [
        "doctors", "wings", "patients_per_day", "avg_consult", "history_days", "horizon_days", "seed"]
    assert [p["id"] for p in simulate["presets"]] == ["calm", "busy", "surge", "new_wing_opens"]
    assert simulate["sim_rows_max"] == 600 and simulate["default_preset"] == "calm" and simulate["over_minutes"] == 60
