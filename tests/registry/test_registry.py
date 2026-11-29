"""Model packaging, integrity checks and MLflow tracking (Harsh)."""

import dataclasses

import pandas as pd
import pytest
from helpers import make_synthetic_frame
from mlflow import MlflowClient

from opd.config import load_config
from opd.features.engineering import build_features
from opd.models.hybrid import HybridModel
from opd.registry import manifest as manifest_io
from opd.registry import tracking

SMALL = {"max_iter": 20, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
         "l2_regularization": 1.0}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    frame = make_synthetic_frame(n=200, seed=3)
    features = build_features(frame)
    model = HybridModel(SMALL, use_calendar=False).fit(features, frame["wait_min"])
    directory = tmp_path_factory.mktemp("model")
    manifest_io.write_model_dir(
        directory, model, kind="hybrid", version="2.0.0", data_sha256="abc123",
        metrics={"mae": 5.0}, ranges=manifest_io.feature_ranges(frame, ["patients_ahead"]))
    return directory, features


def test_manifest_describes_the_model(model_dir):
    directory, _ = model_dir
    manifest = manifest_io.read_manifest(directory)
    assert manifest.kind == "hybrid" and manifest.version == "2.0.0"
    assert manifest.artifact_sha256 == manifest_io.file_sha256(directory / manifest.artifact)
    assert manifest.feature_ranges["patients_ahead"][0] >= 0
    assert manifest.created_at.endswith("Z")


def test_model_loads_from_the_directory_alone_and_predicts(model_dir):
    directory, features = model_dir
    model, manifest = manifest_io.load_model_dir(directory)
    assert manifest.metrics == {"mae": 5.0}
    assert len(model.predict_quantiles(features.head(3))) == 3


def test_tampered_model_file_is_refused(model_dir, tmp_path):
    directory, _ = model_dir
    copy = tmp_path / "copy"
    copy.mkdir()
    for item in directory.iterdir():
        (copy / item.name).write_bytes(item.read_bytes())
    with (copy / "model.joblib").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(manifest_io.ModelIntegrityError):
        manifest_io.load_model_dir(copy)


def tracking_cfg(tmp_path):
    cfg = load_config()
    cfg["registry"] = {**cfg["registry"],
                       "tracking_uri": "sqlite:///tracking/mlflow.db",
                       "artifact_root": "tracking/artifacts"}
    return cfg


def test_training_session_logs_one_parent_and_child_runs_and_registers_an_alias(model_dir, tmp_path):
    directory, _ = model_dir
    cfg = tracking_cfg(tmp_path)
    info = tracking.log_training_session(
        cfg, run_name="test-session", params={"data_sha256": "abc", "nested": {"a": 1}},
        tags={"stage": "test"},
        candidates={"hybrid": {"mae": 6.0, "wing_mae": {"New Wing": 9.0}}, "hgb": {"mae": 8.0}},
        decision={"promote": True}, artifact_dirs={"champion": directory}, root=tmp_path)
    client = MlflowClient()
    runs = client.search_runs([info["experiment_id"]])
    assert len(runs) == 3                                   # one parent + two children
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == info["run_id"]]
    assert {r.data.tags["candidate"] for r in children} == {"hybrid", "hgb"}
    metrics = {r.data.tags["candidate"]: r.data.metrics for r in children}
    assert metrics["hybrid"]["wing_mae.New_Wing"] == 9.0

    registered = tracking.register_model(cfg, run_id=info["run_id"], artifact_path="champion",
                                         alias="champion")
    assert registered["version"] == 1
    version = client.get_model_version_by_alias(cfg["registry"]["registered_model"], "champion")
    assert int(version.version) == 1
    assert pd.notna(version.run_id)


def test_fallback_is_packaged_and_hash_checked(tmp_path):
    from opd.models.glm_fallback import GammaGLMFallback

    frame = make_synthetic_frame(n=200, seed=4)
    features = build_features(frame)
    glm = GammaGLMFallback().fit(features, frame["wait_min"])
    manifest = manifest_io.write_model_dir(
        tmp_path, glm, kind="glm_fallback", version="2.0.0", data_sha256="x", metrics={}, ranges={},
        fallback_model=glm)
    assert manifest.fallback == "fallback.joblib"
    assert len(manifest_io.load_fallback(tmp_path).predict_quantiles(features.head(2))) == 2
    with (tmp_path / "fallback.joblib").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(manifest_io.ModelIntegrityError):
        manifest_io.load_fallback(tmp_path)


# ------------------------------------------------------------------ v3: versions, gate flag, calibration hash
def _copy(directory, target):
    target.mkdir()
    for item in directory.iterdir():
        (target / item.name).write_bytes(item.read_bytes())
    return target


def _rewrite_manifest(directory, **changes):
    manifest = dataclasses.replace(manifest_io.read_manifest(directory), **changes)
    (directory / manifest_io.MANIFEST_NAME).write_text(manifest.to_json(), encoding="utf-8")


def test_manifest_records_the_libraries_and_the_gate_result(model_dir, tmp_path):
    directory, _ = model_dir
    environment = manifest_io.read_manifest(directory).environment
    assert set(environment) == {"python", "sklearn", "numpy", "pandas", "joblib"}
    assert environment == manifest_io.current_environment()
    frame = make_synthetic_frame(n=60, seed=1)
    model = HybridModel(SMALL, use_calendar=False).fit(build_features(frame), frame["wait_min"])
    manifest = manifest_io.write_model_dir(tmp_path / "gated", model, kind="hybrid", version="3.0.0", data_sha256="x",
                                           metrics={"mae": 1.0}, ranges={}, gate_passed=False)
    assert manifest.gate_passed is False and manifest_io.read_manifest(tmp_path / "gated").gate_passed is False


def test_version_mismatch_refused(model_dir, tmp_path):
    copy = _copy(model_dir[0], tmp_path / "other_sklearn")
    environment = dict(manifest_io.read_manifest(copy).environment, sklearn="0.0.1")
    _rewrite_manifest(copy, environment=environment)
    with pytest.raises(manifest_io.ModelIntegrityError, match="built with scikit-learn 0.0.1"):
        manifest_io.load_model_dir(copy)


def test_a_model_pickled_by_another_sklearn_is_refused_not_warned(monkeypatch, model_dir):
    """sklearn raises InconsistentVersionWarning when unpickling across versions; that must stop the load."""
    import warnings

    from sklearn.exceptions import InconsistentVersionWarning

    def fake_load(path):
        warnings.warn(InconsistentVersionWarning(estimator_name="X", current_sklearn_version="2", original_sklearn_version="1"), stacklevel=2)
        return object()

    monkeypatch.setattr(manifest_io.joblib, "load", fake_load)
    with pytest.raises(manifest_io.ModelIntegrityError, match="different scikit-learn"):
        manifest_io.load_model_dir(model_dir[0])


def test_manifests_from_before_v3_still_load(model_dir, tmp_path):
    copy = _copy(model_dir[0], tmp_path / "old")
    _rewrite_manifest(copy, environment={}, gate_passed=None, calibration_sha256=None)
    model, manifest = manifest_io.load_model_dir(copy)
    assert manifest.environment == {} and model is not None


def test_tampered_calibration_refused(tmp_path):
    from helpers import build_model_dir

    directory = tmp_path / "with_calibration"
    manifest = build_model_dir(directory)
    assert manifest.calibration_sha256 == manifest_io.file_sha256(directory / "calibration_set.csv")
    manifest_io.load_model_dir(directory)                                        # fine as built
    path = directory / "calibration_set.csv"
    path.write_text(path.read_text(encoding="utf-8") + "R9,Old Wing,50,1,1,1\n", encoding="utf-8")
    with pytest.raises(manifest_io.ModelIntegrityError, match="calibration_set.csv"):
        manifest_io.load_model_dir(directory)
    path.unlink()                                                                # a missing file is refused too
    with pytest.raises(manifest_io.ModelIntegrityError):
        manifest_io.load_model_dir(directory)


def test_the_package_version_comes_from_pyproject():
    import tomllib

    import opd
    from opd.config import project_root

    declared = tomllib.loads((project_root() / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert opd.__version__ == declared == "3.0.0"
