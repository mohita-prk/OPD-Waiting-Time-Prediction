"""Explain a prediction as minutes added or removed by each group of inputs.

The estimate is a sum, so the explanation is a sum too: a *typical visit* takes
``reference_minutes``, and each group of inputs (queue pressure, lab backlog, time, distance,
wing, department) adds or removes some minutes. The split is the exact Shapley value of each
group: every way of switching the groups from "typical" to "this patient" is evaluated (2^6 = 64
model calls, done in one batch) and each group gets its fair share of the change.

    typical visit + sum(group minutes) = the model's median for this patient     (exactly)
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from opd.data.schema import RAW_FEATURES
from opd.features.engineering import build_features

GROUPS: dict[str, dict] = {
    "queue": {"label": "Queue pressure (patients ahead, doctors, consultation time)",
              "columns": ["patients_ahead", "doctors_on_duty", "avg_consult_min"]},
    "lab": {"label": "Lab backlog", "columns": ["lab_tests_pending"]},
    "time": {"label": "Time of day and calendar", "columns": ["arrival_hour", "@calendar"]},
    "distance": {"label": "Distance from the hospital", "columns": ["distance_km"]},
    "wing": {"label": "Wing", "columns": ["wing"]},
    "department": {"label": "Department", "columns": ["department"]},
}
CALENDAR = ("day_of_week", "is_holiday")


def _mixed_features(raw_row: pd.Series, features_row: pd.Series, reference: dict, masks: np.ndarray,
                    names: list[str], build_kwargs: dict) -> pd.DataFrame:
    """One feature row per coalition: groups in the coalition come from the patient, the rest
    from the typical visit."""
    rows = []
    for mask in masks:
        values = {column: reference[column] for column in RAW_FEATURES}
        calendar = {c: reference[c] for c in CALENDAR}
        for bit, name in enumerate(names):
            if mask >> bit & 1:
                for column in GROUPS[name]["columns"]:
                    if column == "@calendar":
                        calendar = {c: float(features_row[c]) for c in CALENDAR}
                    else:
                        values[column] = raw_row[column]
        rows.append({**values, **{f"_{k}": v for k, v in calendar.items()}})
    frame = pd.DataFrame(rows)
    features = build_features(frame[list(RAW_FEATURES)], **build_kwargs)
    for column in CALENDAR:
        features[column] = frame[f"_{column}"].to_numpy(dtype=float)
    return features


def explain_median(model, raw_row: pd.Series, features_row: pd.Series, build_kwargs: dict) -> dict:
    """Shapley split of the hybrid model's median for one patient.

    ``model`` must be a ``HybridModel`` (it supplies ``predict_median`` and ``reference_``).
    """
    names = list(GROUPS)
    n = len(names)
    masks = np.arange(2**n)
    features = _mixed_features(raw_row, features_row, model.reference_, masks, names, build_kwargs)
    value = model.predict_median(features).to_numpy()

    shapley = np.zeros(n)
    for g in range(n):
        others = [i for i in range(n) if i != g]
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for subset in combinations(others, size):
                base = sum(1 << i for i in subset)
                shapley[g] += weight * (value[base | (1 << g)] - value[base])

    full = (1 << n) - 1
    return {
        "reference_minutes": float(value[0]),
        "median_minutes": float(value[full]),
        "groups": [{"key": name, "factor": GROUPS[name]["label"], "minutes": float(shapley[i])}
                   for i, name in enumerate(names)],
    }
