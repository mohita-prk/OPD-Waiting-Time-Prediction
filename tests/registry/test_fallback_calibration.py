"""The optional ``Manifest.fallback_calibration`` field and the helper that writes the fallback GLM's own calibration set."""

import json

import pandas as pd
from helpers import linear_frame

from opd.cli.train import FALLBACK_CALIBRATION_FILE, write_fallback_calibration
from opd.config import load_config
from opd.features.engineering import build_features
from opd.interfaces import Manifest
from opd.models.glm_fallback import GammaGLMFallback
from opd.models.hybrid import HybridModel
from opd.registry import manifest as manifest_io

OLD_MANIFEST = {
    "version": "2.0.0", "kind": "hybrid", "created_at": "2026-01-01T00:00:00Z", "artifact": "model.joblib",
    "artifact_sha256": "a" * 64, "data_sha256": "b" * 64, "metrics": {"mae": 5.0}, "feature_ranges": {},
    "calibration": "calibration_set.csv", "fallback": "fallback.joblib", "fallback_sha256": "c" * 64, "config": {},
    "environment": {"sklearn": "1.9.1"}, "gate_passed": True, "calibration_sha256": "d" * 64,
}


def test_a_manifest_written_before_v4_still_loads_and_has_no_fallback_calibration():
    manifest = Manifest.from_json(json.dumps(OLD_MANIFEST))                # no "fallback_calibration" key at all
    assert manifest.fallback_calibration is None and manifest.version == "2.0.0"


def test_the_field_round_trips_through_json():
    manifest = Manifest.from_json(json.dumps({**OLD_MANIFEST, "fallback_calibration": "calibration_fallback.csv"}))
    assert manifest.fallback_calibration == "calibration_fallback.csv"
    assert Manifest.from_json(manifest.to_json()) == manifest


def test_the_deployed_champion_manifest_still_loads():
    from opd.config import project_root

    manifest = manifest_io.read_manifest(project_root() / "models" / "champion")
    assert manifest.fallback_calibration is None                           # the current champion has none


def small_models():
    frame = linear_frame(n=300, seed=11)
    month = pd.to_datetime(frame["date"]).dt.month
    train, held = frame[month < 8].copy(), frame[month == 8].copy()
    glm = GammaGLMFallback().fit(build_features(train), train["wait_min"])
    return glm, train, held


def test_write_fallback_calibration_writes_the_glms_own_predictions(tmp_path):
    glm, _, held = small_models()
    cfg = load_config()
    name = write_fallback_calibration(tmp_path / "champion", glm, held, cfg)
    assert name == FALLBACK_CALIBRATION_FILE == "calibration_fallback.csv"
    written = pd.read_csv(tmp_path / "champion" / name)
    assert list(written.columns) == ["record_id", "wing", "department", "actual", "p10", "p50", "p90"]
    assert len(written) == len(held) and (written["p10"] <= written["p90"]).all()
    expected = glm.predict_quantiles(build_features(held))
    assert abs(written["p90"].to_numpy() - expected["p90"].to_numpy()).max() < 1e-6
    assert written["department"].tolist() == held["department"].tolist()


def test_write_model_dir_records_the_fallback_calibration_in_the_manifest(tmp_path):
    glm, train, held = small_models()
    cfg = load_config()
    features = build_features(train)
    model = HybridModel({"max_iter": 20, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
                         "l2_regularization": 1.0}, use_calendar=False).fit(features, train["wait_min"])
    directory = tmp_path / "model"
    directory.mkdir()
    name = write_fallback_calibration(directory, glm, held, cfg)
    manifest = manifest_io.write_model_dir(directory, model, kind="hybrid", version="t", data_sha256="0" * 8,
                                           metrics={}, ranges={}, fallback_model=glm, fallback_calibration=name)
    assert manifest.fallback_calibration == "calibration_fallback.csv"
    assert manifest_io.read_manifest(directory).fallback_calibration == "calibration_fallback.csv"
    # without the argument (or with a name whose file does not exist) the field stays empty
    plain = manifest_io.write_model_dir(tmp_path / "plain", model, kind="hybrid", version="t", data_sha256="0" * 8,
                                        metrics={}, ranges={})
    missing = manifest_io.write_model_dir(tmp_path / "missing", model, kind="hybrid", version="t", data_sha256="0" * 8,
                                          metrics={}, ranges={}, fallback_calibration="nope.csv")
    assert plain.fallback_calibration is None and missing.fallback_calibration is None
