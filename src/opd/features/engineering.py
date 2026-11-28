"""Feature engineering (one definition used by training, backtest and the API)."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from opd.data.schema import CATEGORICAL_FEATURES, DATE_COLUMN, NUMERIC_FEATURES
from opd.features.baseline import physics_baseline
from opd.features.calendar import is_holiday

CALENDAR_COLUMNS: tuple[str, ...] = ("day_of_week", "is_holiday")
ENGINEERED_COLUMNS: tuple[str, ...] = (
    "patients_per_doctor",
    "queue_load",
    "lab_pressure",
    "hour_sin",
    "hour_cos",
    *CALENDAR_COLUMNS,
)
FEATURE_COLUMNS: tuple[str, ...] = (
    *NUMERIC_FEATURES,
    *CATEGORICAL_FEATURES,
    *ENGINEERED_COLUMNS,
    "baseline_min",
)


DEFAULT_CLINIC_TIMEZONE = "Asia/Kolkata"


def today_local(tz: str = DEFAULT_CLINIC_TIMEZONE) -> pd.Timestamp:
    """Today's calendar date (midnight, no time zone) in the clinic's time zone ``tz``."""
    return pd.Timestamp(datetime.now(ZoneInfo(tz)).date())


def today_ist() -> pd.Timestamp:
    """Kept for callers of the old name: today in India (``today_local`` with the default zone)."""
    return today_local(DEFAULT_CLINIC_TIMEZONE)


def build_features(frame: pd.DataFrame, *, baseline_kind: str = "simple",
                   default_consult_min: float = 12.5,
                   reference_date: pd.Timestamp | None = None,
                   timezone: str = DEFAULT_CLINIC_TIMEZONE) -> pd.DataFrame:
    """Return the fixed feature schema ``FEATURE_COLUMNS`` for a cleaned raw frame.

    The frame never needs the target. If it has no usable ``date`` the ``reference_date`` (today
    in the clinic time zone ``timezone``, India by default) is used, which is what the API does for a request without
    a visit date.
    """
    columns: dict[str, np.ndarray] = {name: frame[name].to_numpy(dtype=float) for name in NUMERIC_FEATURES}
    for name in CATEGORICAL_FEATURES:
        columns[name] = frame[name].to_numpy()

    patients, hour = columns["patients_ahead"], columns["arrival_hour"]
    doctors = np.maximum(columns["doctors_on_duty"], 1.0)
    consult = np.where(np.isnan(columns["avg_consult_min"]), default_consult_min, columns["avg_consult_min"])
    columns["patients_per_doctor"] = patients / doctors
    columns["queue_load"] = patients * consult / doctors
    columns["lab_pressure"] = columns["lab_tests_pending"] / doctors
    columns["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    columns["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    if DATE_COLUMN in frame:
        dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
    else:
        dates = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns]")
    dates = dates.fillna(reference_date if reference_date is not None else today_local(timezone))
    columns["day_of_week"] = dates.dt.dayofweek.to_numpy(dtype=float)
    columns["is_holiday"] = is_holiday(dates).to_numpy(dtype=float)
    columns["baseline_min"] = physics_baseline(frame, baseline_kind, default_consult_min).to_numpy()
    return pd.DataFrame({name: columns[name] for name in FEATURE_COLUMNS}, index=frame.index)
