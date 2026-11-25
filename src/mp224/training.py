"""Train and evaluate OPD Pulse model v1."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from mp224.evaluation import calculate_mae, calculate_wing_mae
from mp224.features import PERMITTED_FEATURES, build_preprocessor, validate_features


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_params(project_root: Path) -> dict:
    with (project_root / "params.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def train_v1(project_root: Path) -> dict:
    params = load_params(project_root)
    processed_dir = project_root / params["data"]["processed_dir"]
    train_path = processed_dir / "train_cleaned.csv"
    later_path = processed_dir / "later_cleaned.csv"

    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)

    validate_features(train[PERMITTED_FEATURES])
    validate_features(later[PERMITTED_FEATURES])

    X = train[PERMITTED_FEATURES]
    y = train["wait_min"].astype(float)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=params["model"]["validation_fraction"],
        random_state=params["model"]["random_state"],
    )

    model = RandomForestRegressor(
        n_estimators=params["model"]["random_forest"]["n_estimators"],
        min_samples_leaf=params["model"]["random_forest"]["min_samples_leaf"],
        n_jobs=params["model"]["random_forest"]["n_jobs"],
        random_state=params["model"]["random_state"],
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )
    pipeline.fit(X_train, y_train)

    validation_predictions = pipeline.predict(X_validation)
    validation_mae = calculate_mae(y_validation, validation_predictions)

    later_predictions = pipeline.predict(later[PERMITTED_FEATURES])
    later_mae = calculate_mae(later["wait_min"], later_predictions)
    wing_mae = calculate_wing_mae(
        later["wing"],
        later["wait_min"],
        later_predictions,
    )

    train_sha = file_sha256(train_path)
    later_sha = file_sha256(later_path)

    os.chdir(project_root)
    mlflow_config = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_experiment(mlflow_config["experiment_name"])

    with mlflow.start_run(run_name="opd-pulse-v1") as run:
        mlflow.log_params(
            {
                "model": "RandomForestRegressor",
                "n_estimators": params["model"]["random_forest"]["n_estimators"],
                "min_samples_leaf": params["model"]["random_forest"]["min_samples_leaf"],
                "validation_fraction": params["model"]["validation_fraction"],
                "random_state": params["model"]["random_state"],
                "feature_count": len(PERMITTED_FEATURES),
            }
        )
        mlflow.log_param("feature_columns", json.dumps(PERMITTED_FEATURES))
        mlflow.log_param("preprocessing", "median imputation + standard scaling + one-hot encoding")
        mlflow.log_metric("validation_mae", validation_mae)
        mlflow.log_metric("later_mae", later_mae)
        for wing, mae in wing_mae.items():
            mlflow.log_metric(f"later_mae_{wing.lower().replace(' ', '_')}", mae)
        mlflow.log_param("data_sha256", train_sha)
        mlflow.log_param("later_data_sha256", later_sha)

        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=X_train.head(5),
            registered_model_name=mlflow_config["registered_model_name"],
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )

    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = models_dir / "v1_pipeline.joblib"
    joblib.dump(pipeline, artifact_path)

    result = {
        "model_version": "1",
        "run_id": run.info.run_id,
        "registered_model_name": mlflow_config["registered_model_name"],
        "model_uri": model_info.model_uri,
        "validation_mae": validation_mae,
        "later_mae": later_mae,
        "wing_mae": wing_mae,
        "data_sha256": train_sha,
        "later_data_sha256": later_sha,
        "artifact_path": str(artifact_path),
    }
    return result


if __name__ == "__main__":
    print(json.dumps(train_v1(get_project_root()), indent=2))
