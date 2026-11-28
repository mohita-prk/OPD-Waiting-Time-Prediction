"""HTTP: the V4 response carries exceedance, typed warnings and the disclaimer; the V3 response is byte-for-byte the old shape."""

import hashlib
import shutil

import joblib
import pytest
from fastapi.testclient import TestClient
from helpers import SMALL_HGB, linear_frame

from app.api.main import app
from opd.features.engineering import build_features
from opd.models.exceedance import ExceedanceModel
from opd.registry import manifest as manifest_io

API_KEY = "test-staff-key"
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}
V3_KEYS = {"request_id", "estimate", "range", "median", "baseline_minutes", "drivers", "model_version", "model_kind",
           "status", "warnings"}


def _client(champion_dir, shadow_dir, tmp_path, monkeypatch, profile):
    if profile:
        monkeypatch.setenv("OPD_PROFILE", profile)
    else:
        monkeypatch.delenv("OPD_PROFILE", raising=False)
    monkeypatch.setenv("OPD_MODEL_DIR", str(champion_dir))
    monkeypatch.setenv("OPD_SHADOW_DIR", str(shadow_dir))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    monkeypatch.setenv("OPD_OUTBOX", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("OPD_API_KEY_SHA256", hashlib.sha256(API_KEY.encode()).hexdigest())
    return TestClient(app, headers={"X-API-Key": API_KEY})


@pytest.fixture()
def with_exceedance(deployed_model, tmp_path):
    """The test champion plus a small exceedance model."""
    import json

    target = tmp_path / "champion_exc"
    shutil.copytree(deployed_model / "champion", target)
    frame = linear_frame()
    feats = build_features(frame)
    model = ExceedanceModel([60.0, 120.0], SMALL_HGB, use_calendar=False).fit_from_features(
        feats[:450], frame["wait_min"][:450], feats[450:], frame["wait_min"][450:])
    joblib.dump(model, target / "exceedance.joblib")
    data = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    data.update(exceedance="exceedance.joblib", exceedance_sha256=manifest_io.file_sha256(target / "exceedance.joblib"))
    (target / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return target


def test_v3_response_json_has_exactly_the_old_keys(deployed_model, tmp_path, monkeypatch):
    with _client(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, None) as client:
        body = client.post("/predict", json=BODY).json()
    assert set(body) == V3_KEYS and "exceedance" not in body and "disclaimer" not in body
    assert body["baseline_minutes"] is not None or "baseline_minutes" in body        # still present even when null


def test_v4_response_without_an_exceedance_model_says_unavailable(deployed_model, tmp_path, monkeypatch):
    with _client(deployed_model / "champion", deployed_model / "challenger", tmp_path, monkeypatch, "v4") as client:
        body = client.post("/predict", json=BODY).json()
    assert body["exceedance"] is None and "exceedance_unavailable" in body["warnings"]
    assert body["disclaimer"] == "Estimate, not a guarantee. Urgent cases are seen first, so your wait can be longer."
    assert V3_KEYS <= set(body)


def test_v4_response_with_an_exceedance_model_has_probabilities_and_the_feedback_path_works(
        deployed_model, with_exceedance, tmp_path, monkeypatch):
    with _client(with_exceedance, deployed_model / "challenger", tmp_path, monkeypatch, "v4") as client:
        body = client.post("/predict", json=BODY).json()
        assert set(body["exceedance"]) == {"gt_60", "gt_120"} and "exceedance_unavailable" not in body["warnings"]
        assert body["exceedance"]["gt_60"] >= body["exceedance"]["gt_120"]
        # a plausible wait right after: the V4 feedback checks (elapsed time) refuse it, exactly as before this change
        refused = client.post("/feedback", json={"request_id": body["request_id"], "actual_wait_min": 30})
        assert refused.status_code == 422
        recorded = client.post("/feedback", json={"request_id": body["request_id"], "actual_wait_min": 0})
        assert recorded.status_code == 200 and recorded.json()["recorded"] is True


def test_v3_ignores_an_exceedance_model_in_the_directory(deployed_model, with_exceedance, tmp_path, monkeypatch):
    with _client(with_exceedance, deployed_model / "challenger", tmp_path, monkeypatch, None) as client:
        assert set(client.post("/predict", json=BODY).json()) == V3_KEYS
