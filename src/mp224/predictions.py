"""Generate holdout predictions from the MLflow champion model."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from mp224.features import PERMITTED_FEATURES, validate_features


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_params(project_root: Path) -> dict:
    with (project_root / "params.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def validate_holdout_predictions(
    holdout: pd.DataFrame,
    output: pd.DataFrame,
) -> dict:
    if len(output) != 250:
        raise ValueError(f"Expected 250 holdout predictions, found {len(output)}")
    if output.columns.tolist() != ["record_id", "prediction"]:
        raise ValueError("Holdout output must contain exactly record_id,prediction")
    if not holdout["record_id"].reset_index(drop=True).equals(
        output["record_id"].reset_index(drop=True)
    ):
        raise ValueError("Holdout record_id values differ or are out of order")

    predictions = pd.to_numeric(output["prediction"], errors="coerce")
    if predictions.isna().any():
        raise ValueError("Holdout predictions contain missing values")
    if not np.isfinite(predictions.to_numpy(dtype=float)).all():
        raise ValueError("Holdout predictions contain non-finite values")
    return {
        "prediction_count": len(output),
        "record_id_match": True,
        "prediction_columns": output.columns.tolist(),
    }


def generate_holdout_predictions(project_root: Path) -> dict:
    params = load_params(project_root)
    mlflow_config = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])

    client = mlflow.MlflowClient()
    champion = client.get_model_version_by_alias(
        mlflow_config["registered_model_name"],
        "champion",
    )

    holdout_path = (
        project_root
        / params["data"]["processed_dir"]
        / "holdout_features_cleaned.csv"
    )
    holdout = pd.read_csv(holdout_path)
    validate_features(holdout[PERMITTED_FEATURES])

    champion_uri = (
        f"models:/"
        f"{mlflow_config['registered_model_name']}@champion"
    )
    pipeline = mlflow.sklearn.load_model(champion_uri)
    predictions = pipeline.predict(holdout[PERMITTED_FEATURES])

    output = pd.DataFrame(
        {
            "record_id": holdout["record_id"].astype(str),
            "prediction": np.asarray(predictions, dtype=float),
        }
    )
    validation = validate_holdout_predictions(holdout, output)

    predictions_dir = project_root / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)
    output_path = predictions_dir / "holdout_predictions.csv"
    output.to_csv(output_path, index=False)

    return {
        "champion_version": int(champion.version),
        "champion_uri": champion_uri,
        "output_path": str(output_path),
        "prediction_count": validation["prediction_count"],
        "record_id_match": validation["record_id_match"],
        "prediction_columns": validation["prediction_columns"],
    }


if __name__ == "__main__":
    print(generate_holdout_predictions(get_project_root()))
