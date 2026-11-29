"""Column names, allowed categories and plausibility ranges (single source of truth)."""

from __future__ import annotations

TARGET = "wait_min"
ID_COLUMN = "record_id"
DATE_COLUMN = "date"

NUMERIC_FEATURES: tuple[str, ...] = (
    "patients_ahead",
    "doctors_on_duty",
    "arrival_hour",
    "avg_consult_min",
    "lab_tests_pending",
    "distance_km",
)
CATEGORICAL_FEATURES: tuple[str, ...] = ("department", "wing")
RAW_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

DEPARTMENTS: tuple[str, ...] = ("General", "Orthopaedics", "Paediatrics")
WINGS: tuple[str, ...] = ("Old Wing", "New Wing", "Annexe")
CATEGORIES: dict[str, tuple[str, ...]] = {"department": DEPARTMENTS, "wing": WINGS}

# Columns that may legitimately be missing in cleaned data (they are imputed inside the model).
NULLABLE_FEATURES: tuple[str, ...] = ("avg_consult_min", "lab_tests_pending")

# Hard plausibility limits (min, max), applied to cleaned data and to API requests. They are
# deliberately wider than anything seen in training: they catch unit mistakes (a distance in
# metres is ~1000x too large), not unusual days.
HARD_RANGES: dict[str, tuple[float, float]] = {
    "patients_ahead": (0, 300),
    "doctors_on_duty": (1, 30),
    "arrival_hour": (0, 23),
    "avg_consult_min": (0.5, 180),
    "lab_tests_pending": (0, 300),
    "distance_km": (0, 200),
    TARGET: (0.5, 600),
}

# Target (wait) range by data set. V4 uses 0-1440 for the clinic and for NHAMCS (a wait of 0 is real, and so is a
# wait of many hours). "v3_default" is the original HARD_RANGES wait range, which stays the default everywhere.
TARGET_RANGE_BY_DATASET: dict[str, tuple[float, float]] = {
    "clinic": (0.0, 1440.0),
    "nhamcs": (0.0, 1440.0),
    "v3_default": HARD_RANGES[TARGET],
}

# Never allowed as model inputs: identifiers, dates handled separately, and the target.
NON_FEATURE_COLUMNS: tuple[str, ...] = (ID_COLUMN, DATE_COLUMN, TARGET, "wait_min_original")
