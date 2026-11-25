import mlflow
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from mp224.hgb_registry import HGB_SKOPS_TRUSTED_TYPES, register_hgb_challenger_in_tracking


def test_hgb_registry_uses_only_temporary_tracking(tmp_path):
    frame = pd.DataFrame(
        {
            "patients_ahead": [10, 20, 30],
            "doctors_on_duty": [2, 4, 6],
        }
    )
    pipeline = Pipeline([("model", HistGradientBoostingRegressor(random_state=42))])
    pipeline.fit(frame, [50.0, 60.0, 70.0])

    temp_database = tmp_path / "hgb_test.db"
    temp_uri = f"sqlite:///{temp_database.as_posix()}"
    assert temp_uri != "sqlite:///mlflow.db"
    artifact_root = tmp_path / "artifacts"
    MlflowClient(tracking_uri=temp_uri).create_experiment(
        "hgb-isolated-test", artifact_location=artifact_root.as_uri()
    )

    result = register_hgb_challenger_in_tracking(
        tracking_uri=temp_uri,
        experiment_name="hgb-isolated-test",
        registered_model_name="hgb-isolated-test-model",
        pipeline=pipeline,
        input_example=frame,
        metrics={"mae": 1.0},
        params={"model": "HistGradientBoostingRegressor"},
    )

    assert temp_database.is_file()
    assert result["run_id"]
    assert result["model_uri"].startswith("models:/")
    assert len(list(artifact_root.rglob("MLmodel"))) == 1
    assert HGB_SKOPS_TRUSTED_TYPES == [
        "numpy.dtype",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    ]
