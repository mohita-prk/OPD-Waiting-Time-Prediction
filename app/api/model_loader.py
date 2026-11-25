"""Load and verify the MLflow champion model without retraining."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.sklearn
import joblib
import yaml


@dataclass
class ChampionModel:
    pipeline: object
    version: int
    uri: str


def _model_id_from_source(
    source: str,
    registered_name: str,
    version: int,
) -> str:
    prefix = "models:/"
    if not isinstance(source, str) or not source.startswith(prefix):
        raise RuntimeError(
            f"Champion version {version} for '{registered_name}' has an unsupported "
            f"MLflow model source: {source!r}"
        )

    model_id = source[len(prefix):]
    if not re.fullmatch(r"m-[A-Za-z0-9_-]+", model_id):
        raise RuntimeError(
            f"Champion version {version} for '{registered_name}' has an invalid "
            f"MLflow model ID in source: {source!r}"
        )
    return model_id


def _is_valid_sklearn_artifact(artifact_dir: Path) -> bool:
    mlmodel_path = artifact_dir / "MLmodel"
    if not mlmodel_path.is_file():
        return False

    try:
        with mlmodel_path.open("r", encoding="utf-8") as handle:
            metadata = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError):
        return False

    flavors = metadata.get("flavors") if isinstance(metadata, dict) else None
    sklearn_flavor = flavors.get("sklearn") if isinstance(flavors, dict) else None
    model_file = (
        sklearn_flavor.get("pickled_model")
        if isinstance(sklearn_flavor, dict)
        else None
    )
    if not isinstance(model_file, str) or not model_file:
        return False

    model_path = artifact_dir / model_file
    try:
        model_path.resolve().relative_to(artifact_dir.resolve())
    except (OSError, RuntimeError, ValueError):
        return False
    return model_path.is_file()


def _find_model_artifact(project_root: Path, model_id: str) -> Path:
    mlruns_dir = project_root / "mlruns"
    candidates = []
    if mlruns_dir.is_dir():
        for experiment_dir in mlruns_dir.iterdir():
            candidate = experiment_dir / "models" / model_id / "artifacts"
            if experiment_dir.is_dir() and candidate.is_dir():
                candidates.append(candidate)
    candidates.sort(key=str)
    valid_candidates = [
        candidate for candidate in candidates if _is_valid_sklearn_artifact(candidate)
    ]

    if not valid_candidates:
        raise RuntimeError(
            f"No valid bundled MLflow artifact directory was found for champion "
            f"model ID '{model_id}' under '{mlruns_dir}'. Ensure its MLmodel file "
            "and sklearn model artifact are included in the application bundle."
        )
    if len(valid_candidates) != 1:
        paths = ", ".join(str(path) for path in valid_candidates)
        raise RuntimeError(
            f"Found {len(valid_candidates)} valid bundled MLflow artifact directories "
            f"for champion model ID '{model_id}'; expected exactly one: {paths}"
        )
    return valid_candidates[0]


def load_champion(project_root: Path) -> ChampionModel:
    with (project_root / "params.yaml").open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)

    mlflow_config = params["mlflow"]
    database_path = (project_root / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{database_path.as_posix()}")
    registered_name = mlflow_config["registered_model_name"]
    try:
        client = mlflow.MlflowClient()
        champion = client.get_model_version_by_alias(registered_name, "champion")
    except Exception as error:
        raise RuntimeError(
            f"Unable to resolve the champion alias for registered model "
            f"'{registered_name}' from MLflow."
        ) from error

    if int(champion.version) != 2:
        raise RuntimeError(
            f"Expected champion version 2, found version {champion.version}"
        )
    if champion.status.upper() != "READY":
        raise RuntimeError(
            f"Champion model version {champion.version} is not READY"
        )

    model_id = _model_id_from_source(
        champion.source,
        registered_name,
        int(champion.version),
    )
    artifact_dir = _find_model_artifact(project_root, model_id)
    uri = f"models:/{registered_name}@champion"
    try:
        pipeline = mlflow.sklearn.load_model(str(artifact_dir))
    except Exception as error:
        raise RuntimeError(
            f"Failed to load champion version {champion.version} (model ID "
            f"'{model_id}') from bundled MLflow artifacts at '{artifact_dir}'."
        ) from error
    return ChampionModel(pipeline=pipeline, version=int(champion.version), uri=uri)


def load_hgb_challenger(project_root: Path) -> ChampionModel:
    """Load the separate HGB challenger artifact for validation only.

    This function does not inspect or change the champion alias.
    """
    artifact_path = project_root / "models" / "hgb_challenger.joblib"
    if not artifact_path.is_file():
        raise RuntimeError("HGB challenger artifact is missing")
    pipeline = joblib.load(artifact_path)
    return ChampionModel(
        pipeline=pipeline,
        version=0,
        uri=f"joblib://{artifact_path.as_posix()}",
    )
