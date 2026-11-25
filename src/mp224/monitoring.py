"""PSI monitoring for OPD Pulse numeric features."""

from __future__ import annotations

import hashlib
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import yaml


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    bin_count: int = 10,
    epsilon: float = 1e-6,
) -> dict:
    """Calculate PSI using one fixed set of reference-derived bin boundaries."""
    reference_values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    current_values = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if reference_values.size == 0:
        raise ValueError("Reference feature contains no numeric values")
    if current_values.size == 0:
        raise ValueError("Current feature contains no numeric values")

    edges = np.histogram_bin_edges(reference_values, bins=bin_count)
    if np.unique(edges).size == 1:
        edges = np.linspace(edges[0] - 0.5, edges[0] + 0.5, bin_count + 1)

    reference_clipped = np.clip(reference_values, edges[0], edges[-1])
    current_clipped = np.clip(current_values, edges[0], edges[-1])
    reference_counts, _ = np.histogram(reference_clipped, bins=edges)
    current_counts, _ = np.histogram(current_clipped, bins=edges)

    reference_proportion = reference_counts / reference_counts.sum()
    current_proportion = current_counts / current_counts.sum()
    reference_proportion = np.clip(reference_proportion, epsilon, None)
    current_proportion = np.clip(current_proportion, epsilon, None)
    reference_proportion = reference_proportion / reference_proportion.sum()
    current_proportion = current_proportion / current_proportion.sum()

    terms = (current_proportion - reference_proportion) * np.log(
        current_proportion / reference_proportion
    )
    psi = float(terms.sum())
    return {
        "psi": psi,
        "bin_boundaries": [float(value) for value in edges],
        "reference_proportion": [float(value) for value in reference_proportion],
        "current_proportion": [float(value) for value in current_proportion],
    }


def dataframe_sha256(frame: pd.DataFrame) -> str:
    """Create a stable SHA-256 over canonical CSV bytes in memory."""
    payload = frame.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_monitoring(project_root: Path) -> dict:
    params = yaml.safe_load((project_root / "params.yaml").read_text(encoding="utf-8"))
    processed_dir = project_root / params["data"]["processed_dir"]
    train = pd.read_csv(processed_dir / "train_cleaned.csv")
    later = pd.read_csv(processed_dir / "later_cleaned.csv")

    monitoring = params["monitoring"]
    features = monitoring["numeric_features"]
    report: dict[str, dict] = {}
    for feature in features:
        report[feature] = calculate_psi(
            train[feature],
            later[feature],
            bin_count=monitoring["psi_bin_count"],
            epsilon=monitoring["psi_epsilon"],
        )

    mlflow_config = params["mlflow"]
    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_experiment(mlflow_config["experiment_name"])
    train_sha = dataframe_sha256(train)
    later_sha = dataframe_sha256(later)
    with mlflow.start_run(run_name="opd-pulse-psi-monitoring") as run:
        mlflow.log_param("data_sha256", train_sha)
        mlflow.log_param("later_data_sha256", later_sha)
        mlflow.log_param("psi_bin_count", monitoring["psi_bin_count"])
        for feature, result in report.items():
            mlflow.log_metric(f"psi_{feature}", result["psi"])

    output = {
        "reference": "data/processed/train_cleaned.csv",
        "current": "data/processed/later_cleaned.csv",
        "bin_count": monitoring["psi_bin_count"],
        "epsilon": monitoring["psi_epsilon"],
        "reference_data_sha256": train_sha,
        "current_data_sha256": later_sha,
        "mlflow_run_id": run.info.run_id,
        "features": report,
    }
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "psi_report.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(output, handle, sort_keys=False)
    return output
