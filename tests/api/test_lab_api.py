"""/lab routes: staff key, bounds, one panel shape for both tabs, labels, CSV, graceful missing data, production untouched."""

import hashlib
import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

import app.api.lab as lab_module
from app.api.main import app
from opd.lab.config import load_lab_config
from opd.lab.panel import PANEL_KEYS
from opd.serving.store import online_state, outcomes, prediction_log

API_KEY = "lab-staff-key"
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}
SMALL = {"rows": 60, "seed": 11}
REAL_LABEL = ("Project labelled history, out-of-time rolling backtest (each month predicted from earlier months only). "
              "Not a real hospital's live data.")
RANDOM_LABEL = "synthetic: describes the model under these settings, not real life"


@pytest.fixture()
def client(deployed_model, tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(deployed_model / "champion"))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(deployed_model / "challenger"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    monkeypatch.setitem(lab_module.LAB["limits"], "latency_sample", 20)         # keeps the real tab's timing run short
    with TestClient(app, headers={"X-API-Key": API_KEY}) as test_client:
        yield test_client


def production_counts(client) -> dict[str, int]:
    store = client.app.state.pipeline.store
    with store.engine.connect() as conn:
        return {table.name: int(conn.execute(select(func.count()).select_from(table)).scalar())
                for table in (prediction_log, outcomes, online_state)}


# --------------------------------------------------------------------------------------------------- auth
@pytest.mark.parametrize("method, path, body", [
    ("get", "/lab/config", None), ("get", "/lab/real", None), ("post", "/lab/random", SMALL),
    ("post", "/lab/csv", {"tab": "real"}),
])
def test_every_lab_route_needs_the_staff_key(client, method, path, body):
    kwargs = {"json": body} if body is not None else {}
    assert getattr(client, method)(path, headers={"X-API-Key": ""}, **kwargs).status_code == 401
    assert getattr(client, method)(path, headers={"X-API-Key": "wrong"}, **kwargs).status_code == 401
    anonymous = TestClient(client.app)                                         # no key header at all
    assert getattr(anonymous, method)(path, **kwargs).status_code == 401


# ------------------------------------------------------------------------------------------------- config
def test_config_lists_the_eight_controls_limits_labels_and_data(client):
    config = client.get("/lab/config").json()
    assert [c["name"] for c in config["controls"]] == [
        "rows", "avg_queue", "noise_sd", "surge_share", "doctors_mean", "wings", "avg_consult", "seed"]
    for control in config["controls"]:
        assert {"label", "min", "max", "default", "step", "help", "type"} <= set(control)
    assert config["limits"]["rows_max"] == 1000 and config["labels"] == {"real": REAL_LABEL, "random": RANDOM_LABEL}
    assert config["data"] == {"real_backtest": {"available": True, "reason": None},
                              "reference": {"available": True, "reason": None}}
    assert {item["key"] for item in config["advanced"]} >= {"department_mix", "baseline_coefficients", "wait_clip_min"}


@pytest.mark.parametrize("profile, seconds", [("v3", 0.09), ("v4", 0.2)])
def test_config_names_the_seconds_per_predict_of_the_running_profile(client, monkeypatch, profile, seconds):
    pipeline = client.app.state.pipeline
    cfg = {key: value for key, value in pipeline.cfg.items() if key != "profile"}
    monkeypatch.setattr(pipeline, "cfg", {**cfg, "profile": "v4"} if profile == "v4" else cfg)
    assert client.get("/lab/config").json()["timing"] == {"seconds_per_predict": seconds, "profile": profile}


def test_the_declared_latency_sample_is_100_and_the_real_tab_respects_it(client, monkeypatch):
    assert load_lab_config()["limits"]["latency_sample"] == 100
    assert load_lab_config()["timing"]["seconds_per_predict"] == {"v3": 0.09, "v4": 0.2}
    monkeypatch.setitem(lab_module.LAB["limits"], "latency_sample", 100)
    latency = client.get("/lab/real").json()["panel"]["latency"]
    assert 0 < latency["n"] <= 100
    monkeypatch.setitem(lab_module.LAB["limits"], "latency_sample", 7)
    assert client.get("/lab/real").json()["panel"]["latency"]["n"] <= 7


def test_config_reports_missing_files_instead_of_failing(client, tmp_path, monkeypatch):
    monkeypatch.setattr(lab_module, "BACKTEST_PATH", tmp_path / "nothing.csv")
    monkeypatch.setattr(lab_module, "PROCESSED_DIR", tmp_path / "no-such-dir")
    response = client.get("/lab/config")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["real_backtest"]["available"] is False and "not bundled" in data["real_backtest"]["reason"]
    assert data["reference"]["available"] is False and "not bundled" in data["reference"]["reason"]
    real = client.get("/lab/real")
    assert real.status_code == 404 and "not bundled" in real.json()["detail"]          # readable, never a 500


def test_a_broken_backtest_file_is_reported_not_a_500(client, tmp_path, monkeypatch):
    broken = tmp_path / "broken.csv"
    broken.write_text("candidate,window\nhybrid_conformal_online,2026-04\n", encoding="utf-8")
    monkeypatch.setattr(lab_module, "BACKTEST_PATH", broken)
    assert client.get("/lab/config").json()["data"]["real_backtest"]["available"] is False
    assert client.get("/lab/real").status_code == 404


def test_real_tab_without_the_reference_history_still_answers_with_a_warning(client, tmp_path, monkeypatch):
    monkeypatch.setattr(lab_module, "PROCESSED_DIR", tmp_path / "no-such-dir")
    body = client.get("/lab/real").json()
    assert body["panel"]["latency"] is None and any("not bundled" in w for w in body["warnings"])
    assert body["panel"]["n"] == 624


# ---------------------------------------------------------------------------------------------- bounds
@pytest.mark.parametrize("change", [
    {"rows": 1001}, {"rows": 49}, {"avg_queue": 4}, {"avg_queue": 121}, {"noise_sd": 0.5}, {"noise_sd": 31},
    {"surge_share": 0.6}, {"doctors_mean": 11}, {"wings": 4}, {"avg_consult": 3}, {"seed": -5}, {"unknown": 1},
    {"rows": "many"},
])
def test_values_beyond_the_bounds_are_422(client, change):
    assert client.post("/lab/random", json={**SMALL, **change}).status_code == 422
    assert client.post("/lab/csv", json={**SMALL, **change}).status_code == 422


def test_csv_tab_must_be_real_or_random(client):
    assert client.post("/lab/csv", json={"tab": "monitor"}).status_code == 422


# --------------------------------------------------------------------------------------- panels and labels
def test_real_and_random_panels_have_identical_keys_and_both_carry_their_label(client):
    real = client.get("/lab/real")
    random = client.post("/lab/random", json=SMALL)
    assert real.status_code == 200 and random.status_code == 200
    real, random = real.json(), random.json()
    assert tuple(real["panel"]) == PANEL_KEYS == tuple(random["panel"])
    for body in (real, random):
        assert {"panel", "label", "warnings", "run"} <= set(body)
        assert body["label"] == body["panel"]["label"] and isinstance(body["warnings"], list)
        assert body["run"] == body["panel"]["run"] and len(body["run"]["run_id"]) == 12
        assert body["run"]["model_version"] == "test-1"
    assert real["label"] == REAL_LABEL and real["panel"]["source"] == "project_history"
    assert random["label"] == RANDOM_LABEL and random["panel"]["source"] == "synthetic_lab"
    assert {item["key"] for item in random["advanced"]} >= {"department_mix", "wait_clip_min"}


def test_real_panel_numbers_come_from_the_stored_backtest_not_from_the_scoring(client):
    data = pd.read_csv(lab_module.BACKTEST_PATH)
    stored = data[data["candidate"] == "hybrid_conformal_online"]
    body = client.get("/lab/real").json()
    regression = body["panel"]["regression"]
    error = stored["estimate"] - stored["actual"]
    assert regression["n"] == len(stored) == 624
    assert regression["mae"] == pytest.approx(error.abs().mean()) and regression["bias"] == pytest.approx(error.mean())
    assert regression["within_5"] == pytest.approx((error.abs() <= 5).mean())
    latency = body["panel"]["latency"]
    assert latency["n"] > 0 and latency["p50_ms"] > 0 and "never from this scoring" in latency["note"]
    assert body["panel"]["drift"] is None and body["panel"]["champion"] is None
    assert sum(body["panel"]["sure_unsure_wrong"]["overall"][k] for k in ("sure", "unsure", "wrong")) == 624
    assert body["panel"]["run"]["params"] == {"tab": "real", "candidate": "hybrid_conformal_online"}


def test_random_run_is_deterministic_and_the_run_id_follows_the_settings(client):
    one = client.post("/lab/random", json=SMALL).json()
    two = client.post("/lab/random", json=SMALL).json()
    other_seed = client.post("/lab/random", json={**SMALL, "seed": 12}).json()
    other_noise = client.post("/lab/random", json={**SMALL, "noise_sd": 9.0}).json()
    assert one["run"] == two["run"] and one["panel"]["regression"] == two["panel"]["regression"]
    assert one["panel"]["table"] == two["panel"]["table"]
    assert len({one["run"]["run_id"], other_seed["run"]["run_id"], other_noise["run"]["run_id"]}) == 3
    assert one["run"]["params"]["rows"] == 60 and one["run"]["seed"] == 11
    assert one["panel"]["n"] == 60 and one["panel"]["latency"]["n"] == 60 and one["panel"]["coverage"] is not None


def test_random_warnings_come_back_with_the_result(client):
    body = client.post("/lab/random", json={**SMALL, "avg_queue": 5, "wings": 1}).json()
    assert any("under 10 patients" in w for w in body["warnings"]) and any("One wing" in w for w in body["warnings"])
    assert any("Only 60 rows" in w for w in body["warnings"])
    assert body["label"] == RANDOM_LABEL                                          # the label is there with warnings too


# -------------------------------------------------------------------------------------------------- csv
def test_csv_of_the_random_tab(client):
    response = client.post("/lab/csv", json=SMALL)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"] and ".csv" in response.headers["content-disposition"]
    table = pd.read_csv(io.StringIO(response.text))
    assert len(table) == 60 and list(table.columns)[:2] == ["record_id", "date"]
    assert {"actual", "estimate", "error", "band"} <= set(table.columns)
    assert set(table["band"]) <= {"sure", "unsure", "wrong"}
    assert (table["error"] - (table["estimate"] - table["actual"])).abs().max() < 0.02    # rounding to 2 decimals only


def test_csv_of_the_real_tab(client):
    response = client.post("/lab/csv", json={"tab": "real"})
    assert response.status_code == 200 and "text/csv" in response.headers["content-type"]
    table = pd.read_csv(io.StringIO(response.text))
    assert len(table) == 624 and table["record_id"].iloc[0].startswith("R")


# ---------------------------------------------------------------------------------------------- isolation
def test_production_database_is_unchanged_by_lab_calls(client):
    shown = client.post("/predict", json=BODY).json()
    assert client.post("/feedback", json={"request_id": shown["request_id"], "actual_wait_min": 70}).status_code == 200
    before = production_counts(client)
    assert before["prediction_log"] == 1 and before["outcomes"] == 1 and before["online_state"] > 0
    assert client.get("/lab/config").status_code == 200
    assert client.get("/lab/real").status_code == 200
    assert client.post("/lab/random", json=SMALL).status_code == 200
    assert client.post("/lab/csv", json=SMALL).status_code == 200
    assert client.post("/lab/csv", json={"tab": "real"}).status_code == 200
    assert production_counts(client) == before


def test_lab_routes_say_503_when_no_model_is_loaded_but_config_still_works(tmp_path, monkeypatch):
    monkeypatch.setenv("OPD_MODEL_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'x.db').as_posix()}")
    monkeypatch.setenv("OPD_AUTH_DISABLED", "1")
    with TestClient(app) as bare:
        assert bare.get("/lab/config").status_code == 200
        assert bare.get("/lab/real").status_code == 503
        assert bare.post("/lab/random", json=SMALL).status_code == 503


# --------------------------------------------------------------------------- reference_dirs (image vs checkout)
def test_config_lists_the_reference_dirs_in_order():
    assert lab_module.LAB["reference_dirs"] == ["data/processed", "reference/processed"]
    assert lab_module.PROCESSED_DIR == lab_module.PROJECT_ROOT / "data" / "processed"
    assert lab_module.FALLBACK_REFERENCE_DIRS == [lab_module.PROJECT_ROOT / "reference" / "processed"]


def test_the_second_reference_dir_is_used_when_the_first_is_missing(client, tmp_path, monkeypatch):
    """The image copies the history to reference/processed because /app/data is mounted over at run time."""
    copy = tmp_path / "reference" / "processed"
    copy.mkdir(parents=True)
    for source in lab_module.PROCESSED_DIR.glob("*.csv"):
        (copy / source.name).write_bytes(source.read_bytes())
    monkeypatch.setattr(lab_module, "PROCESSED_DIR", tmp_path / "data" / "processed")          # the mounted-over folder: absent
    monkeypatch.setattr(lab_module, "FALLBACK_REFERENCE_DIRS", [copy])
    assert client.get("/lab/config").json()["data"]["reference"] == {"available": True, "reason": None}
    body = client.get("/lab/real").json()
    assert body["warnings"] == [] and body["panel"]["latency"] is not None


def test_an_empty_first_reference_dir_falls_through_to_the_second(client, tmp_path, monkeypatch):
    empty = tmp_path / "data" / "processed"
    empty.mkdir(parents=True)                                                                   # exists (mounted) but holds no csv
    monkeypatch.setattr(lab_module, "PROCESSED_DIR", empty)
    monkeypatch.setattr(lab_module, "FALLBACK_REFERENCE_DIRS", [lab_module.PROJECT_ROOT / "data" / "processed"])
    assert client.get("/lab/config").json()["data"]["reference"]["available"] is True


def test_when_both_reference_dirs_are_missing_the_lab_says_so_and_never_fails(client, tmp_path, monkeypatch):
    monkeypatch.setattr(lab_module, "PROCESSED_DIR", tmp_path / "a")
    monkeypatch.setattr(lab_module, "FALLBACK_REFERENCE_DIRS", [tmp_path / "b"])
    config = client.get("/lab/config")
    assert config.status_code == 200
    reference = config.json()["data"]["reference"]
    assert reference["available"] is False and "not bundled" in reference["reason"]
    real = client.get("/lab/real")
    assert real.status_code == 200 and any("not bundled" in w for w in real.json()["warnings"])    # no 500


def test_config_gives_the_simulate_tab_the_numbers_for_its_time_estimate(client):
    simulate = client.get("/lab/config").json()["simulate"]
    assert simulate["sim_rows_max"] == 600 and simulate["action_sample"] == 60
