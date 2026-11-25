"""Feature preprocessing for OPD Pulse v1."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "patients_ahead",
    "doctors_on_duty",
    "arrival_hour",
    "avg_consult_min",
    "lab_tests_pending",
    "distance_km",
]

CATEGORICAL_FEATURES = ["department", "wing"]

PERMITTED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def validate_features(frame: pd.DataFrame) -> None:
    missing = [column for column in PERMITTED_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing prediction features: {missing}")

    forbidden = ["record_id", "date", "wait_min", "wait_min_original"]
    present = [column for column in forbidden if column in frame.columns]
    if present:
        raise ValueError(f"Forbidden model columns supplied: {present}")


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
