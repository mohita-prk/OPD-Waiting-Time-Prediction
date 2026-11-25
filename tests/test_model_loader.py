from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from app.api import model_loader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTERED_MODEL_NAME = "opd-pulse-waiting-time"


def configure_registry(monkeypatch, *, version=2, status="READY", source="models:/m-test"):
    model_version = SimpleNamespace(version=version, status=status, source=source)

    class FakeClient:
        def get_model_version_by_alias(self, name, alias):
            assert name == REGISTERED_MODEL_NAME
            assert alias == "champion"
            return model_version

    monkeypatch.setattr(model_loader.mlflow, "set_tracking_uri", lambda uri: None)
    monkeypatch.setattr(model_loader.mlflow, "MlflowClient", FakeClient)
    return model_version


def make_project_root(root: Path) -> Path:
    (root / "params.yaml").write_text(
        yaml.safe_dump({"mlflow": {"registered_model_name": REGISTERED_MODEL_NAME}}),
        encoding="utf-8",
    )
    return root


def make_valid_artifact(root: Path, experiment_id: str, model_id: str) -> Path:
    artifact_dir = root / "mlruns" / experiment_id / "models" / model_id / "artifacts"
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "MLmodel").write_text(
        yaml.safe_dump({"flavors": {"sklearn": {"pickled_model": "model.skops"}}}),
        encoding="utf-8",
    )
    (artifact_dir / "model.skops").write_bytes(b"test artifact")
    return artifact_dir


def test_champion_v2_loads_from_its_bundled_mlflow_artifact(monkeypatch):
    source = "models:/m-87e7bbfb316a4a66965ba135b81d0f4f"
    configure_registry(monkeypatch, source=source)
    actual_loader = model_loader.mlflow.sklearn.load_model
    loaded_paths = []

    def recording_loader(path):
        loaded_paths.append(Path(path))
        return actual_loader(path)

    monkeypatch.setattr(model_loader.mlflow.sklearn, "load_model", recording_loader)
    champion = model_loader.load_champion(PROJECT_ROOT)

    expected_artifact = (
        PROJECT_ROOT
        / "mlruns"
        / "1"
        / "models"
        / "m-87e7bbfb316a4a66965ba135b81d0f4f"
        / "artifacts"
    )
    prediction = champion.pipeline.predict(
        pd.DataFrame(
            [
                {
                    "patients_ahead": 20,
                    "doctors_on_duty": 4,
                    "arrival_hour": 10,
                    "avg_consult_min": 12.5,
                    "lab_tests_pending": 8,
                    "distance_km": 12.4,
                    "department": "General",
                    "wing": "Old Wing",
                }
            ]
        )
    )

    assert champion.version == 2
    assert champion.uri == f"models:/{REGISTERED_MODEL_NAME}@champion"
    assert loaded_paths == [expected_artifact]
    assert np.isfinite(prediction).all()


def test_missing_champion_artifact_directory_has_actionable_error(
    tmp_path, monkeypatch
):
    root = make_project_root(tmp_path)
    configure_registry(monkeypatch, source="models:/m-missing")

    with pytest.raises(RuntimeError, match="No valid bundled MLflow artifact directory"):
        model_loader.load_champion(root)


def test_ambiguous_champion_artifact_directories_are_rejected(
    tmp_path, monkeypatch
):
    root = make_project_root(tmp_path)
    configure_registry(monkeypatch, source="models:/m-duplicate")
    first = make_valid_artifact(root, "1", "m-duplicate")
    second = make_valid_artifact(root, "2", "m-duplicate")

    with pytest.raises(RuntimeError, match="expected exactly one") as error:
        model_loader.load_champion(root)

    assert str(first) in str(error.value)
    assert str(second) in str(error.value)


def test_registry_failure_has_actionable_error(monkeypatch):
    monkeypatch.setattr(model_loader.mlflow, "set_tracking_uri", lambda uri: None)

    class FailingClient:
        def get_model_version_by_alias(self, name, alias):
            raise OSError("database unavailable")

    monkeypatch.setattr(model_loader.mlflow, "MlflowClient", FailingClient)

    with pytest.raises(RuntimeError, match="Unable to resolve the champion alias") as error:
        model_loader.load_champion(PROJECT_ROOT)

    assert isinstance(error.value.__cause__, OSError)


def test_model_loading_failure_has_actionable_error(tmp_path, monkeypatch):
    root = make_project_root(tmp_path)
    configure_registry(monkeypatch, source="models:/m-load-failure")
    make_valid_artifact(root, "1", "m-load-failure")

    def fail_load(path):
        raise OSError("unsupported model artifact")

    monkeypatch.setattr(model_loader.mlflow.sklearn, "load_model", fail_load)

    with pytest.raises(RuntimeError, match="Failed to load champion version 2") as error:
        model_loader.load_champion(root)

    assert isinstance(error.value.__cause__, OSError)
