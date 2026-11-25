"""Explicit, isolated MLflow registration helpers for the HGB challenger."""

from __future__ import annotations

from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.pipeline import Pipeline


HGB_SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def register_hgb_challenger_in_tracking(
    *,
    tracking_uri: str,
    experiment_name: str,
    registered_model_name: str,
    pipeline: Pipeline,
    input_example: pd.DataFrame,
    metrics: dict[str, float],
    params: dict[str, object],
) -> dict[str, str]:
    """Register only in an explicitly supplied tracking URI.

    This function never sets a champion alias and must not be called with the
    project's real tracking URI during tests or normal API startup.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="opd-pulse-hgb-challenger") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            input_example=input_example,
            registered_model_name=registered_model_name,
            skops_trusted_types=HGB_SKOPS_TRUSTED_TYPES,
        )
    return {
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
    }
