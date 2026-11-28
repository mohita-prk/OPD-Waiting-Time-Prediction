"""Features and physics baseline (Mohita)."""

import numpy as np
import pandas as pd
import pytest

from opd.data.schema import NON_FEATURE_COLUMNS
from opd.features.baseline import physics_baseline
from opd.features.calendar import is_holiday
from opd.features.engineering import FEATURE_COLUMNS, build_features


def row(**overrides):
    base = dict(patients_ahead=40, doctors_on_duty=4, arrival_hour=10, avg_consult_min=12.0,
                lab_tests_pending=8, distance_km=10.0, department="General", wing="Old Wing",
                date="2026-03-04")
    base.update(overrides)
    return pd.DataFrame([base])


def test_feature_schema_is_fixed_and_has_no_identifier_or_target(synthetic_frame):
    features = build_features(synthetic_frame)
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert not set(features.columns) & set(NON_FEATURE_COLUMNS)


def test_features_do_not_need_the_target(synthetic_frame):
    with_target = build_features(synthetic_frame)
    without = build_features(synthetic_frame.drop(columns=["wait_min", "record_id"]))
    pd.testing.assert_frame_equal(with_target, without)


def test_engineered_values():
    f = build_features(row(patients_ahead=40, doctors_on_duty=4, avg_consult_min=12.0,
                           lab_tests_pending=8, arrival_hour=6)).iloc[0]
    assert f["patients_per_doctor"] == 10
    assert f["queue_load"] == 120
    assert f["lab_pressure"] == 2
    assert f["hour_sin"] == pytest.approx(1.0)
    assert f["hour_cos"] == pytest.approx(0.0, abs=1e-12)
    assert f["day_of_week"] == 2          # 2026-03-04 is a Wednesday


def test_missing_values_do_not_break_features_or_baseline():
    f = build_features(row(avg_consult_min=np.nan, lab_tests_pending=np.nan)).iloc[0]
    assert np.isfinite(f["queue_load"]) and f["baseline_min"] > 0
    assert np.isnan(f["lab_pressure"])


def test_missing_date_uses_the_reference_date():
    frame = row().drop(columns="date")
    f = build_features(frame, reference_date=pd.Timestamp("2026-01-15")).iloc[0]
    assert f["is_holiday"] == 1            # Magh Bihu
    assert f["day_of_week"] == 3           # a Thursday


def test_holiday_calendar_flags_fixed_dates_only():
    dates = pd.Series(pd.to_datetime(["2026-01-26", "2026-08-15", "2026-03-04", None]))
    assert is_holiday(dates).tolist() == [1, 1, 0, 0]


@pytest.mark.parametrize("kind", ["simple", "erlang"])
def test_baseline_is_positive_and_monotone(kind):
    patients = np.arange(0, 301)
    sweep = pd.DataFrame({"patients_ahead": patients, "doctors_on_duty": 3,
                          "avg_consult_min": 10.0})
    values = physics_baseline(sweep, kind).to_numpy()
    assert (values > 0).all() and (np.diff(values) >= 0).all()   # more patients: never shorter

    doctors = pd.DataFrame({"patients_ahead": 60, "doctors_on_duty": np.arange(1, 31),
                            "avg_consult_min": 10.0})
    values = physics_baseline(doctors, kind).to_numpy()
    assert (np.diff(values) <= 0).all()                           # more doctors: never longer


def test_baseline_handles_zero_doctors_and_unknown_kind():
    assert physics_baseline(row(doctors_on_duty=0)).iloc[0] > 0
    with pytest.raises(ValueError, match="Unknown baseline"):
        physics_baseline(row(), kind="magic")


def test_baseline_scales_beyond_the_training_range():
    low = physics_baseline(row(patients_ahead=80)).iloc[0]
    high = physics_baseline(row(patients_ahead=160)).iloc[0]
    assert high == pytest.approx(2 * low)
