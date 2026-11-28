"""V4 data layer: flag and quarantine instead of fix. Tiny hand-made frames only."""

import pandas as pd
import pytest

from opd.cli.prepare import QUARANTINE_V4_COLUMNS, quarantine_rows_v4
from opd.config import active_profile, is_v4, load_config
from opd.data.cleaning import (
    DistanceFlagger,
    SentinelRemover,
    StuckRunMarker,
    TargetFlagger,
    TargetTypoFixer,
    UnitFixer,
    build_cleaning_pipeline,
    clean,
)
from opd.data.schema import TARGET_RANGE_BY_DATASET
from opd.data.validation import validate_frame


@pytest.fixture()
def v4():
    return load_config(profile="v4")


@pytest.fixture()
def v3():
    return load_config(profile="v3")


def frame(waits, distances=None):
    n = len(waits)
    return pd.DataFrame({"record_id": [f"r{i}" for i in range(n)], "date": "2025-01-01",
                         "wait_min": [float(w) for w in waits],
                         "distance_km": [float(d) for d in (distances or [10.0] * n)],
                         "avg_consult_min": [12.0] * n, "lab_tests_pending": [float(i % 5) for i in range(n)]})


# --------------------------------------------------------------------------------------------- the profile
def test_default_profile_is_v3_and_config_is_unchanged(monkeypatch, v3):
    monkeypatch.delenv("OPD_PROFILE", raising=False)
    assert active_profile() == "v3" and not is_v4(v3)
    assert load_config() == v3
    assert v3["cleaning"]["target_typo_threshold"] == 200 and "target_action" not in v3["cleaning"]
    assert "profile" not in v3 and "max_feedback_age_h" not in v3["serving"]


def test_v4_profile_overlays_the_v4_constants_and_keeps_v3_keys(v4):
    assert is_v4(v4)
    assert v4["cleaning"]["target_action"] == "flag" and v4["cleaning"]["distance_action"] == "flag"
    assert v4["cleaning"]["target_typo_threshold"] == 200                   # V3 key kept
    assert v4["ranges"]["wait_min"] == [0, 1440] and v4["ranges"]["distance_km_api_max"] == 100
    assert v4["serving"]["max_feedback_age_h"] == 24 and v4["serving"]["cache_ttl_seconds"] == 5


def test_environment_variable_selects_the_profile_and_unknown_names_fail(monkeypatch):
    monkeypatch.setenv("OPD_PROFILE", "V4")
    assert is_v4(load_config())
    assert active_profile("v3") == "v3"                                      # an explicit argument wins
    with pytest.raises(ValueError, match="Unknown profile"):
        active_profile("v5")


def test_cached_config_is_a_copy(monkeypatch):
    from opd.config import cached_config

    monkeypatch.delenv("OPD_PROFILE", raising=False)
    first = cached_config()
    first["serving"]["alpha"] = 0.99
    assert cached_config()["serving"]["alpha"] == 0.2


def test_target_ranges_by_dataset_keep_the_v3_limits():
    assert TARGET_RANGE_BY_DATASET["clinic"] == (0.0, 1440.0) == TARGET_RANGE_BY_DATASET["nhamcs"]
    assert TARGET_RANGE_BY_DATASET["v3_default"] == (0.5, 600)


# ----------------------------------------------------------------------------------------------- flaggers
def test_target_flagger_keeps_300_and_flags_1500_without_changing_any_value():
    data = frame([0, 300, 1440, 1500, -1])
    out = TargetFlagger("wait_min", 0, 1440, drop=False).transform(data)
    pd.testing.assert_frame_equal(out, data)                                  # not one value changed
    flagger = TargetFlagger("wait_min", 0, 1440, drop=False)
    flagger.transform(data)
    assert flagger.n_changed_ == 2 and list(flagger.flags_.index) == [3, 4]
    assert set(flagger.flags_) == {"target_out_of_range"}


def test_target_flagger_with_drop_removes_only_the_flagged_rows():
    data = frame([10, 300, 1500])
    flagger = TargetFlagger("wait_min", 0, 1440)
    out = flagger.transform(data)
    assert out["wait_min"].tolist() == [10.0, 300.0]                          # 300 kept at 300
    assert len(flagger.flags_) == 1


def test_distance_flagger_never_divides_150_km():
    data = frame([10, 10, 10], distances=[12.4, 100, 150])
    flagger = DistanceFlagger("distance_km", 0, 100, drop=False)
    out = flagger.transform(data)
    assert out["distance_km"].tolist() == [12.4, 100.0, 150.0]                # 150 is NOT 0.15
    assert list(flagger.flags_.index) == [2] and flagger.flags_.iloc[0] == "distance_implausible"
    assert UnitFixer("distance_km", 100, 1000).transform(data)["distance_km"].iloc[2] == 0.15   # the V3 fix, for contrast


def test_flaggers_do_not_flag_missing_values_and_ignore_absent_columns():
    data = frame([5, 6])
    data.loc[0, "wait_min"] = float("nan")
    assert TargetFlagger("wait_min", 0, 1440).transform(data).shape[0] == 2
    assert DistanceFlagger("nope", 0, 100).transform(data).shape == data.shape
    one_sided = TargetFlagger("wait_min", None, None)
    assert one_sided.transform(frame([-5, 9999])).shape[0] == 2


def test_v3_profile_still_fixes_and_v4_flags(v3, v4):
    pipeline_v3 = build_cleaning_pipeline(v3, batch=True, labelled=True)
    assert isinstance(pipeline_v3.named_steps["units"], UnitFixer)
    assert isinstance(pipeline_v3.named_steps["target"], TargetTypoFixer)
    pipeline_v4 = build_cleaning_pipeline(v4, batch=True, labelled=True)
    assert isinstance(pipeline_v4.named_steps["units"], DistanceFlagger)
    assert isinstance(pipeline_v4.named_steps["target"], TargetFlagger)
    assert pipeline_v4.named_steps["units"].drop and not build_cleaning_pipeline(v4, batch=False).named_steps["units"].drop
    assert "target" not in build_cleaning_pipeline(v4, batch=True, labelled=False).named_steps


def test_typo_rule_can_be_switched_off_in_fix_mode(v3):
    cfg = {**v3, "cleaning": {**v3["cleaning"], "typo_rule_enabled": False}}
    assert "target" not in build_cleaning_pipeline(cfg, labelled=True).named_steps


# ----------------------------------------------------------------------------------------- clean() in V4
def test_clean_in_v4_quarantines_with_original_values_and_reason_codes(v4):
    data = frame([20, 300, 1500, 40], distances=[5, 150, 7, 8])
    out, report = clean(data, v4, labelled=True, batch=True)
    assert out["record_id"].tolist() == ["r0", "r3"]
    assert out["wait_min"].tolist() == [20.0, 40.0]
    quarantine = report.quarantine.set_index("record_id")
    assert set(quarantine.index) == {"r1", "r2"}
    assert quarantine.loc["r1", "reason_code"] == "distance_implausible"
    assert quarantine.loc["r1", "distance_km"] == 150.0                       # original, not 0.15
    assert quarantine.loc["r1", "wait_min"] == 300.0                          # 300 is in range; only the distance is flagged
    assert quarantine.loc["r2", "reason_code"] == "target_out_of_range"
    assert quarantine.loc["r2", "wait_min"] == 1500.0
    assert report.steps["units"] == 1 and report.steps["target"] == 1
    assert report.rows_before == 4 and report.rows_after == 2
    assert not report.quarantine["reason_code"].isna().any() and (report.quarantine["reason_code"] != "").all()


def test_300_minute_wait_survives_v4_cleaning_unflagged(v4):
    out, report = clean(frame([300, 301]), v4, labelled=True, batch=True)
    assert out["wait_min"].tolist() == [300.0, 301.0] and report.quarantine.empty


def test_every_value_change_in_v4_carries_a_reason_code(v4):
    data = frame([20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75])
    data["lab_tests_pending"] = 3.0                                          # a stuck sensor (run of 12)
    data.loc[2, "avg_consult_min"] = -999.0                                  # a sentinel
    original = data.copy()
    out, report = clean(data, v4, labelled=True, batch=True)
    pd.testing.assert_frame_equal(data, original)                            # the input is never modified in place
    assert set(report.changes["reason_code"]) == {"sentinel_value", "stuck_sensor"}
    assert report.changes["reason_code"].notna().all()
    changed = report.changes[report.changes["column"] == "avg_consult_min"].iloc[0]
    assert changed["original_value"] == -999.0 and pd.isna(changed["new_value"]) and changed["row"] == 2
    # every cell that differs between input and output is explained by a change row, or the row was quarantined
    differing = int((out["lab_tests_pending"].isna()).sum() + out["avg_consult_min"].isna().sum())
    assert differing == len(report.changes)
    assert out["wait_min"].tolist() == original["wait_min"].tolist()          # target and distance untouched


def test_v3_fixers_also_report_reason_codes(v3):
    data = frame([20, 700], distances=[5, 5000])
    out, report = clean(data, v3, labelled=True, batch=True)
    assert out["wait_min"].tolist() == [20.0, 70.0] and out["distance_km"].tolist() == [5.0, 5.0]
    assert set(report.changes["reason_code"]) == {"unit_mismatch", "target_typo_fixed"}
    assert report.quarantine.empty


def test_clean_with_flaggers_needs_a_unique_index(v4):
    data = frame([1, 2])
    data.index = [0, 0]
    with pytest.raises(ValueError, match="unique row index"):
        clean(data, v4, labelled=True)


def test_step_changes_start_empty_and_validate_accepts_a_wait_range_override():
    assert SentinelRemover().changes_.empty and StuckRunMarker().changes_.empty
    data = pd.DataFrame({"patients_ahead": [5], "doctors_on_duty": [2], "arrival_hour": [9], "avg_consult_min": [10.0],
                         "lab_tests_pending": [3], "distance_km": [4.0], "department": ["General"], "wing": ["Old Wing"],
                         "wait_min": [900.0]})
    assert ("wait_min", "out_of_range") in {(i.column, i.rule) for i in validate_frame(data, labelled=True)}
    assert validate_frame(data, labelled=True, wait_range=TARGET_RANGE_BY_DATASET["clinic"]) == []
    zero = data.assign(wait_min=0.0)
    assert validate_frame(zero, labelled=True) != []                          # V3: 0 minutes is out of range
    assert validate_frame(zero, labelled=True, wait_range=(0.0, 1440.0)) == []


# ---------------------------------------------------------------------------------------- prepare helpers
def test_quarantine_file_rows_carry_reason_codes_and_original_values(v4):
    data = frame([20, 1500, 30], distances=[5, 5, 150])
    _, report = clean(data, v4, labelled=True, batch=True)
    quarantine = quarantine_rows_v4({"labelled": report.quarantine, "holdout": pd.DataFrame()})
    assert list(quarantine.columns) == QUARANTINE_V4_COLUMNS
    assert sorted(zip(quarantine["record_id"], quarantine["original_value"], quarantine["reason_code"], strict=True)) == [
        ("r1", 1500.0, "target_out_of_range"), ("r2", 150.0, "distance_implausible")]
    assert set(quarantine["source"]) == {"labelled"}
    assert quarantine_rows_v4({}).empty


def test_v4_constants_are_part_of_the_frozen_tree(tmp_path):
    from opd.evaluation.ledger import FROZEN_GLOBS, tree_sha256

    assert "config/v4/*.yaml" in FROZEN_GLOBS
    (tmp_path / "config" / "v4").mkdir(parents=True)
    constants = tmp_path / "config" / "v4" / "data.yaml"
    constants.write_text("ranges: {wait_min: [0, 1440]}\n", encoding="utf-8")
    before = tree_sha256(tmp_path)
    constants.write_text("ranges: {wait_min: [0, 600]}\n", encoding="utf-8")
    assert tree_sha256(tmp_path) != before
