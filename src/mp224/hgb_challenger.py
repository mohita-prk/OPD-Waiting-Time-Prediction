"""Train and evaluate a HistGradientBoosting challenger without promotion or registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from mp224.features import PERMITTED_FEATURES, build_preprocessor


@dataclass
class HGBEvaluation:
    model: Pipeline
    overall_mae: float
    rmse: float
    r2: float
    bias: float
    wing_mae: dict[str, float]
    department_mae: dict[str, float]
    high_wait_mae: float
    first_70_rows: int
    last_30_rows: int


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_params(project_root: Path) -> dict:
    with (project_root / "params.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def split_later_chronologically(
    later: pd.DataFrame,
    training_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = later.copy()
    ordered["date"] = pd.to_datetime(ordered["date"], errors="raise")
    ordered = ordered.sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)
    split_index = int(len(ordered) * training_fraction)
    if split_index <= 0 or split_index >= len(ordered):
        raise ValueError("Chronological split must leave both partitions non-empty")
    return ordered.iloc[:split_index].copy(), ordered.iloc[split_index:].copy()


def build_hgb_pipeline(params: dict) -> Pipeline:
    config = params["hgb_challenger"]
    model = HistGradientBoostingRegressor(
        max_iter=config["max_iter"],
        learning_rate=config["learning_rate"],
        max_leaf_nodes=config["max_leaf_nodes"],
        l2_regularization=config["l2_regularization"],
        random_state=config["random_state"],
    )
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def train_and_evaluate_hgb(project_root: Path) -> HGBEvaluation:
    params = load_params(project_root)
    processed_dir = project_root / params["data"]["processed_dir"]
    train = pd.read_csv(processed_dir / "train_cleaned.csv")
    later = pd.read_csv(processed_dir / "later_cleaned.csv")

    first_later, final_later = split_later_chronologically(
        later,
        params["retraining"]["later_training_fraction"],
    )
    combined = pd.concat([train, first_later], ignore_index=True)

    pipeline = build_hgb_pipeline(params)
    pipeline.fit(
        combined[PERMITTED_FEATURES],
        combined["wait_min"].astype(float),
    )
    predictions = pipeline.predict(final_later[PERMITTED_FEATURES])
    actual = final_later["wait_min"].astype(float)

    mae = float(mean_absolute_error(actual, predictions))
    rmse = float(mean_squared_error(actual, predictions) ** 0.5)
    r2 = float(r2_score(actual, predictions))
    bias = float((predictions - actual.to_numpy()).mean())

    wing_mae: dict[str, float] = {}
    for wing in ["Old Wing", "New Wing", "Annexe"]:
        mask = final_later["wing"].eq(wing)
        wing_mae[wing] = float(
            mean_absolute_error(actual[mask], predictions[mask])
        )

    department_mae: dict[str, float] = {}
    for department in sorted(final_later["department"].unique()):
        mask = final_later["department"].eq(department)
        department_mae[department] = float(
            mean_absolute_error(actual[mask], predictions[mask])
        )

    high_wait_mask = actual.gt(140)
    high_wait_mae = float(
        mean_absolute_error(actual[high_wait_mask], predictions[high_wait_mask])
    )

    return HGBEvaluation(
        model=pipeline,
        overall_mae=mae,
        rmse=rmse,
        r2=r2,
        bias=bias,
        wing_mae=wing_mae,
        department_mae=department_mae,
        high_wait_mae=high_wait_mae,
        first_70_rows=len(first_later),
        last_30_rows=len(final_later),
    )


def save_hgb_challenger_artifact(project_root: Path, evaluation: HGBEvaluation) -> Path:
    artifact_dir = project_root / "models"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / "hgb_challenger.joblib"
    joblib.dump(evaluation.model, artifact_path)
    return artifact_path
