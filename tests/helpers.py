"""Synthetic data generator shared by tests. The wait follows the queue formula with noise."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEPARTMENTS = ["General", "Orthopaedics", "Paediatrics"]
WINGS = ["Old Wing", "New Wing", "Annexe"]


def make_synthetic_frame(n: int = 480, seed: int = 0, months: int = 8) -> pd.DataFrame:
    """Labelled frame: wait is roughly patients x consult / doctors with log-normal noise.

    Dates cover ``months`` calendar months of 2026 starting in January, sorted by date.
    """
    rng = np.random.default_rng(seed)
    patients = rng.integers(0, 80, n)
    doctors = rng.integers(1, 11, n)
    consult = rng.uniform(4, 20, n).round(1)
    lab = rng.integers(0, 41, n)
    distance = rng.uniform(0.5, 40, n).round(1)
    hour = rng.integers(8, 18, n)
    wing = rng.choice(WINGS, n, p=[0.45, 0.25, 0.30])
    dept = rng.choice(DEPARTMENTS, n)
    days = np.sort(rng.integers(0, months * 30, n))
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(days, unit="D")
    base = np.maximum(patients, 1) * consult / doctors
    wing_factor = np.where(wing == "New Wing", 1.25, 1.0)
    wait = np.clip(base * wing_factor * np.exp(rng.normal(0, 0.15, n)) + 3, 1, 180)
    return pd.DataFrame(
        {
            "record_id": [f"R{i:05d}" for i in range(n)],
            "date": dates.strftime("%Y-%m-%d"),
            "patients_ahead": patients,
            "doctors_on_duty": doctors,
            "arrival_hour": hour,
            "avg_consult_min": consult,
            "lab_tests_pending": lab,
            "distance_km": distance,
            "department": dept,
            "wing": wing,
            "wait_min": wait.round(1),
        }
    )


SMALL_HGB = {"max_iter": 60, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15,
             "l2_regularization": 1.0}


def linear_frame(n: int = 600, seed: int = 0, months: int = 8) -> pd.DataFrame:
    """Waits that really are linear in the inputs (as in the project's data), patients 0-80."""
    frame = make_synthetic_frame(n=n, seed=seed, months=months)
    rng = np.random.default_rng(seed + 100)
    wing_shift = np.where(frame["wing"] == "New Wing", 5.0, 0.0)
    frame["wait_min"] = (20 + 0.8 * frame["patients_ahead"] - 3.0 * frame["doctors_on_duty"]
                         + 0.4 * frame["lab_tests_pending"] + wing_shift
                         + rng.normal(0, 4, n)).clip(1, 190).round(1)
    return frame


def build_model_dir(directory, kind: str = "hybrid", seed: int = 0):
    """Write a small but complete deployable model directory (model, fallback, calibration)."""
    from opd.features.engineering import build_features
    from opd.models.glm_fallback import GammaGLMFallback
    from opd.models.hybrid import HybridModel
    from opd.models.plain_gbm import PlainQuantileGBM
    from opd.registry import manifest as manifest_io

    frame = linear_frame(seed=seed)
    month = pd.to_datetime(frame["date"]).dt.month
    train, held = frame[month < 8], frame[month == 8]
    features = build_features(train)
    if kind == "hybrid":
        model = HybridModel(SMALL_HGB, use_calendar=False).fit(features, train["wait_min"])
    else:
        model = PlainQuantileGBM(SMALL_HGB, use_calendar=False).fit(features, train["wait_min"])
    glm = GammaGLMFallback().fit(features, train["wait_min"])
    quantiles = model.predict_quantiles(build_features(held))
    calibration = pd.DataFrame({"record_id": held["record_id"].to_numpy(), "wing": held["wing"].to_numpy(),
                                "actual": held["wait_min"].to_numpy(), **quantiles.to_dict("list")})
    directory.mkdir(parents=True, exist_ok=True)
    calibration.to_csv(directory / "calibration_set.csv", index=False)
    ranges = manifest_io.feature_ranges(train, ["patients_ahead", "doctors_on_duty", "arrival_hour",
                                                "avg_consult_min", "lab_tests_pending", "distance_km"])
    return manifest_io.write_model_dir(
        directory, model, kind=kind, version="test-1", data_sha256="0" * 8, metrics={"mae": 5.0},
        ranges=ranges, calibration="calibration_set.csv", fallback_model=glm)
