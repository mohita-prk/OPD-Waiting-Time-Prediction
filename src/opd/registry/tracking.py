"""MLflow experiment tracking and model registry.

One *parent* run per training session holds the data hashes, the chosen settings and the
decision; each candidate evaluated gets a *child* run with its metrics. Backtest windows are
logged as step metrics, not as separate runs, which keeps the run count low (DagsHub's free tier
caps private repositories at 100 experiments).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient

from opd.config import project_root


def _flat(metrics: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flat(value, f"{name}."))
        elif isinstance(value, (int, float)) and value == value:  # skips NaN
            out[name.replace(" ", "_")] = float(value)
    return out


def configure(cfg: dict, root: Path | None = None) -> str:
    """Point MLflow at the configured store (relative paths resolve inside the project)."""
    root = root or project_root()
    registry = cfg["registry"]
    uri = registry["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////") and ":" not in uri[10:]:
        db = (root / uri.removeprefix("sqlite:///")).resolve()
        db.parent.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(uri)
    return uri


def _experiment(cfg: dict, root: Path) -> str:
    artifact_root = (root / cfg["registry"]["artifact_root"]).resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient()
    name = cfg["registry"]["experiment"]
    existing = client.get_experiment_by_name(name)
    if existing is not None:
        return existing.experiment_id
    return client.create_experiment(name, artifact_location=artifact_root.as_uri())


def log_training_session(cfg: dict, *, run_name: str, params: dict, tags: dict,
                         candidates: dict[str, dict], decision: dict, artifact_dirs: dict[str, Path],
                         root: Path | None = None) -> dict:
    """Log a parent run with one child run per candidate and upload the model directories."""
    root = root or project_root()
    configure(cfg, root)
    experiment_id = _experiment(cfg, root)
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_name, tags=tags) as parent:
        mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
        mlflow.set_tag("promote", str(decision.get("promote")))
        for name, metrics in candidates.items():
            with mlflow.start_run(experiment_id=experiment_id, run_name=name, nested=True):
                mlflow.set_tag("candidate", name)
                mlflow.log_metrics(_flat(metrics))
        for label, directory in artifact_dirs.items():
            mlflow.log_artifacts(str(directory), artifact_path=label)
        return {"run_id": parent.info.run_id, "experiment_id": experiment_id,
                "artifact_uri": parent.info.artifact_uri}


def register_model(cfg: dict, *, run_id: str, artifact_path: str, alias: str,
                   description: str = "") -> dict:
    """Register ``artifact_path`` of a run as a new model version and point ``alias`` at it."""
    client = MlflowClient()
    name = cfg["registry"]["registered_model"]
    try:
        client.create_registered_model(name)
    except mlflow.exceptions.MlflowException:
        pass  # already exists
    run = client.get_run(run_id)
    version = client.create_model_version(name=name, source=f"{run.info.artifact_uri}/{artifact_path}",
                                          run_id=run_id, description=description)
    client.set_registered_model_alias(name, alias, version.version)
    return {"name": name, "version": int(version.version), "alias": alias}
