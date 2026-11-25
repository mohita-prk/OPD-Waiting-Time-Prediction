"""Chronological v2 retraining, comparison, and champion selection."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from mp224.evaluation import calculate_mae, calculate_wing_mae
from mp224.features import PERMITTED_FEATURES, build_preprocessor
from mp224.monitoring import dataframe_sha256


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def split_later_chronologically(later: pd.DataFrame, training_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    sorted_later = later.copy()
    sorted_later["date"] = pd.to_datetime(sorted_later["date"], errors="raise")
    sorted_later = sorted_later.sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)
    split_index = int(len(sorted_later) * training_fraction)
    if split_index <= 0 or split_index >= len(sorted_later):
        raise ValueError("Later-data split must leave non-empty training and comparison partitions")
    return sorted_later.iloc[:split_index].copy(), sorted_later.iloc[split_index:].copy()


def calculate_percentage_improvement(v1_mae: float, v2_mae: float) -> float:
    if v1_mae <= 0:
        raise ValueError("V1 MAE must be positive for percentage improvement")
    return float((v1_mae - v2_mae) / v1_mae)


def verify_v1_later(project_root: Path) -> dict:
    params = yaml.safe_load((project_root / "params.yaml").read_text(encoding="utf-8"))
    processed_dir = project_root / params["data"]["processed_dir"]
    later = pd.read_csv(processed_dir / "later_cleaned.csv")
    v1_pipeline = joblib.load(project_root / "models" / "v1_pipeline.joblib")
    predictions = v1_pipeline.predict(later[PERMITTED_FEATURES])
    overall_mae = calculate_mae(later["wait_min"], predictions)
    wing_mae = calculate_wing_mae(later["wing"], later["wait_min"], predictions)

    mlflow_config = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_experiment(mlflow_config["experiment_name"])
    later_sha = dataframe_sha256(later)
    with mlflow.start_run(run_name="opd-pulse-v1-later-verification") as run:
        mlflow.log_param("data_sha256", later_sha)
        mlflow.log_param("model_version", "1")
        mlflow.log_param("evaluation_dataset", "later_cleaned.csv")
        mlflow.log_metric("later_mae", overall_mae)
        for wing, mae in wing_mae.items():
            mlflow.log_metric(
                f"later_mae_{wing.lower().replace(' ', '_')}",
                mae,
            )

    result = {
        "model_version": "1",
        "overall_later_mae": overall_mae,
        "wing_mae": wing_mae,
        "data_sha256": later_sha,
        "mlflow_run_id": run.info.run_id,
    }
    reports_dir = project_root / "reports"
    with (reports_dir / "v1_evaluation.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(result, handle, sort_keys=False)
    return result


def train_and_promote_v2(project_root: Path) -> dict:
    params = yaml.safe_load((project_root / "params.yaml").read_text(encoding="utf-8"))
    processed_dir = project_root / params["data"]["processed_dir"]
    train = pd.read_csv(processed_dir / "train_cleaned.csv")
    later = pd.read_csv(processed_dir / "later_cleaned.csv")

    first_later, final_later = split_later_chronologically(
        later,
        params["retraining"]["later_training_fraction"],
    )
    combined_train = pd.concat([train, first_later], ignore_index=True)

    v1_path = project_root / "models" / "v1_pipeline.joblib"
    v1_pipeline = joblib.load(v1_path)
    v1_predictions = v1_pipeline.predict(final_later[PERMITTED_FEATURES])
    v1_mae = calculate_mae(final_later["wait_min"], v1_predictions)

    model = RandomForestRegressor(
        n_estimators=params["model"]["random_forest"]["n_estimators"],
        min_samples_leaf=params["model"]["random_forest"]["min_samples_leaf"],
        n_jobs=params["model"]["random_forest"]["n_jobs"],
        random_state=params["model"]["random_state"],
    )
    v2_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )
    v2_pipeline.fit(combined_train[PERMITTED_FEATURES], combined_train["wait_min"].astype(float))
    v2_predictions = v2_pipeline.predict(final_later[PERMITTED_FEATURES])
    v2_mae = calculate_mae(final_later["wait_min"], v2_predictions)

    improvement_fraction = calculate_percentage_improvement(v1_mae, v2_mae)
    promoted = improvement_fraction >= params["retraining"]["promotion_mae_improvement_fraction"]

    mlflow_config = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_experiment(mlflow_config["experiment_name"])
    combined_sha = dataframe_sha256(combined_train)
    first_later_sha = dataframe_sha256(first_later)
    final_later_sha = dataframe_sha256(final_later)

    with mlflow.start_run(run_name="opd-pulse-v2") as run:
        mlflow.log_params(
            {
                "model": "RandomForestRegressor",
                "n_estimators": params["model"]["random_forest"]["n_estimators"],
                "min_samples_leaf": params["model"]["random_forest"]["min_samples_leaf"],
                "random_state": params["model"]["random_state"],
                "feature_count": len(PERMITTED_FEATURES),
                "later_training_fraction": params["retraining"]["later_training_fraction"],
                "promotion_threshold": params["retraining"]["promotion_mae_improvement_fraction"],
                "data_sha256": combined_sha,
                "later_first_70_sha256": first_later_sha,
                "later_last_30_sha256": final_later_sha,
            }
        )
        mlflow.log_metric("v1_final30_mae", v1_mae)
        mlflow.log_metric("v2_final30_mae", v2_mae)
        mlflow.log_metric("mae_improvement_fraction", improvement_fraction)
        mlflow.log_metric("mae_improved_percent", improvement_fraction * 100)

        model_info = mlflow.sklearn.log_model(
            v2_pipeline,
            name="model",
            input_example=combined_train[PERMITTED_FEATURES].head(5),
            registered_model_name=mlflow_config["registered_model_name"],
            skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"],
        )

    client = mlflow.MlflowClient()
    versions = client.search_model_versions(
        f"name='{mlflow_config['registered_model_name']}'"
    )
    v2_version = max((int(version.version) for version in versions), default=2)

    champion_version = v2_version if promoted else 1
    client.set_registered_model_alias(
        mlflow_config["registered_model_name"],
        "champion",
        str(champion_version),
    )

    v2_path = project_root / "models" / "v2_pipeline.joblib"
    joblib.dump(v2_pipeline, v2_path)

    result = {
        "later_total_rows": len(later),
        "first_70_rows": len(first_later),
        "last_30_rows": len(final_later),
        "v1_final30_mae": v1_mae,
        "v2_final30_mae": v2_mae,
        "mae_improvement_fraction": improvement_fraction,
        "mae_improvement_percent": improvement_fraction * 100,
        "promotion_threshold_fraction": params["retraining"]["promotion_mae_improvement_fraction"],
        "promoted": promoted,
        "champion_version": champion_version,
        "v2_version": v2_version,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "v2_artifact_path": str(v2_path),
        "data_sha256": combined_sha,
    }

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "retraining_report.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(result, handle, sort_keys=False)
    return result
