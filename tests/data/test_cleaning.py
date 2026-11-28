"""Cleaning rules (Mohita): each fault is injected at arbitrary positions and must be found."""

import numpy as np
import pandas as pd
import pytest
from helpers import make_synthetic_frame

from opd.config import load_config
from opd.data.cleaning import (
    build_cleaning_pipeline,
    clean,
    fix_distance_units,
    fix_target_typos,
    mark_stuck_runs,
    replace_sentinels,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_distance_in_metres_is_converted_and_counted():
    out, n = fix_distance_units(pd.Series([12.4, 12400.0, 8.0, 7800.0]), 100, 1000)
    assert n == 2
    assert out.tolist() == pytest.approx([12.4, 12.4, 8.0, 7.8])


def test_sentinels_become_nan():
    out, n = replace_sentinels(pd.Series([5.0, -999.0, 6.0]), [-999])
    assert n == 1 and np.isnan(out.iloc[1]) and out.iloc[0] == 5.0


def test_stuck_run_is_found_anywhere_and_short_runs_are_kept():
    values = [3, 4, 5] + [27] * 9 + [6, 6, 6, 7] + [1] * 8 + [2]
    out, n = mark_stuck_runs(pd.Series(values, dtype=float), min_run=8)
    assert n == 9 + 8
    assert out.iloc[3:12].isna().all()
    assert out.iloc[12:15].tolist() == [6, 6, 6]      # a run of three is normal
    assert out.iloc[:3].tolist() == [3, 4, 5]


def test_target_typos_are_divided_by_ten():
    out, n = fix_target_typos(pd.Series([70.0, 1300.0, 45.0]), 200, 10)
    assert n == 1 and out.tolist() == [70.0, 130.0, 45.0]


def test_pipeline_recovers_every_injected_fault_without_fixed_positions(cfg):
    truth = make_synthetic_frame(n=300, seed=7)
    truth["lab_tests_pending"] = (truth["lab_tests_pending"] % 20).astype(float)  # no long runs
    faulty = truth.copy()
    rng = np.random.default_rng(3)

    metres = rng.choice(len(faulty), 25, replace=False)
    faulty.loc[metres, "distance_km"] = faulty.loc[metres, "distance_km"] * 1000
    sentinel = rng.choice(len(faulty), 9, replace=False)
    faulty.loc[sentinel, "avg_consult_min"] = -999
    stuck_rows = np.arange(120, 133)                       # not rows 360-469: any place works
    faulty.loc[stuck_rows, "lab_tests_pending"] = 27
    # a typo is the true wait written 10x too large; only waits above 20 min can exceed the 200 threshold
    typos = rng.choice(np.flatnonzero(truth["wait_min"].to_numpy() > 25), 4, replace=False)
    faulty.loc[typos, "wait_min"] = truth.loc[typos, "wait_min"] * 10
    duplicates = faulty.iloc[[10, 11, 12]]
    faulty = pd.concat([faulty, duplicates], ignore_index=True)

    cleaned, report = clean(faulty, cfg, labelled=True, batch=True)

    # counts are taken before duplicates are dropped, so copies of faulty rows count too
    assert report.steps["units"] == int((faulty["distance_km"] > 100).sum()) >= 25
    assert report.steps["sentinels"] == int((faulty["avg_consult_min"] == -999).sum()) >= 9
    assert report.steps["stuck"] == 13
    assert report.steps["target"] == int((faulty["wait_min"] > 200).sum()) >= 4
    assert report.steps["duplicates"] == 3
    assert report.rows_after == len(truth)
    assert cleaned["distance_km"].to_numpy() == pytest.approx(truth["distance_km"].to_numpy())
    assert cleaned["avg_consult_min"].isna().sum() == 9
    assert cleaned["lab_tests_pending"].isna().sum() == 13
    # repaired values equal the true waits, not merely "below the threshold"
    assert cleaned.loc[typos, "wait_min"].to_numpy() == pytest.approx(truth.loc[typos, "wait_min"].to_numpy())


def test_api_cleaning_is_per_row_and_fixes_metres(cfg):
    pipeline = build_cleaning_pipeline(cfg, batch=False)
    row = pd.DataFrame({"distance_km": [12400.0], "avg_consult_min": [-999.0],
                        "lab_tests_pending": [27.0]})
    out = pipeline.transform(row)
    assert out["distance_km"].iloc[0] == pytest.approx(12.4)
    assert np.isnan(out["avg_consult_min"].iloc[0])
    assert out["lab_tests_pending"].iloc[0] == 27.0       # a single row cannot be a stuck run


def test_cleaning_does_not_modify_its_input(cfg):
    frame = make_synthetic_frame(n=50)
    snapshot = frame.copy()
    clean(frame, cfg, labelled=True)
    pd.testing.assert_frame_equal(frame, snapshot)
