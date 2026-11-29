"""Synthetic data generator, fault injector and the cleaning check (Mohita). All data here is synthetic."""

import numpy as np
import pandas as pd
import pytest

from opd.config import load_config
from opd.data.cleaning import clean
from opd.data.schema import TARGET
from opd.data.synthetic import (
    check_cleaning,
    evaluation_overrides,
    generate_clean,
    inject_faults,
    load_synth_config,
)
from opd.data.validation import validate_frame
from opd.evaluation.backtest import ProtocolError, decision_backtest


@pytest.fixture(scope="module")
def synth():
    cfg = load_synth_config()
    truth = generate_clean(cfg)
    raw, log = inject_faults(truth, cfg)
    cleaned, _ = clean(raw, load_config(), labelled=True, batch=True)
    return cfg, truth, raw, log, cleaned


def test_generation_is_reproducible_and_seed_dependent():
    cfg = load_synth_config()
    pd.testing.assert_frame_equal(generate_clean(cfg), generate_clean(cfg))
    assert not generate_clean(cfg, seed=1).equals(generate_clean(cfg, seed=2))


def test_clean_data_is_valid_ordered_and_marked_synthetic(synth):
    _, truth, *_ = synth
    assert validate_frame(truth, labelled=True, unique_ids=True) == []
    assert truth["date"].is_monotonic_increasing and truth["record_id"].is_unique
    assert set(truth["source"]) == {"synthetic"} and len(truth) > 10_000


def test_the_regimes_behave_as_configured(synth):
    _, truth, *_ = synth
    month = pd.to_datetime(truth["date"]).dt.month
    mean = lambda months, wing=None: truth[month.isin(months) & ((truth["wing"] == wing) if wing else True)][TARGET].mean()  # noqa: E731
    assert mean([7, 8]) > mean([1, 2, 3, 4, 5, 6]) + 25                # the surge
    assert mean([7, 8], "New Wing") > mean([7, 8], "Old Wing") + 25    # New Wing penalty in the surge
    assert mean([9, 10], "New Wing") < mean([7, 8], "New Wing") - 20   # recovery
    paed = truth["department"] == "Paediatrics"
    shock = month.isin([11, 12])
    assert truth[paed & shock][TARGET].mean() - truth[paed & month.isin([9, 10])][TARGET].mean() > 10


def test_raw_copy_has_the_faults_and_validation_sees_them(synth):
    _, truth, raw, log, _ = synth
    assert len(raw) == len(truth) + int((log["fault"] == "duplicate_row").sum())
    assert set(log["fault"]) == {"unit_slip", "sentinel", "target_typo", "stuck_sensor", "duplicate_row"}
    assert set(log["record_id"]) <= set(raw["record_id"])
    rules = {i.rule for i in validate_frame(raw.drop_duplicates(), labelled=True, unique_ids=False)}
    assert "out_of_range" in rules                                      # metres and -999 are caught by validation


def test_cleaning_finds_every_injected_fault(synth):
    _, truth, raw, log, cleaned = synth
    result = check_cleaning(raw, truth, cleaned, log)
    for fault in ("unit_slip", "sentinel", "stuck_sensor", "target_typo", "duplicate_row"):
        assert result[fault]["injected"] > 0 and result[fault]["missed"] == 0, (fault, result[fault])
    assert result["false_positives"]["good_distances_changed"] == 0
    assert result["false_positives"]["good_lab_values_blanked"] == 0


def test_known_weakness_the_fixed_typo_threshold_changes_good_surge_waits(synth):
    """The typo rule divides every wait above 200 by 10. In a surge some real waits are above 200, so it damages
    them. This test documents the weakness with numbers; when the rule is made shift-aware, update it."""
    _, truth, raw, log, cleaned = synth
    result = check_cleaning(raw, truth, cleaned, log)["false_positives"]
    assert result["good_waits_above_200"] > 0
    assert result["good_waits_changed_by_typo_rule"] == result["good_waits_above_200"]


def test_cleaned_data_matches_the_truth_outside_the_faults(synth):
    _, truth, raw, log, cleaned = synth
    out = cleaned.drop_duplicates("record_id").set_index("record_id")
    ok = out.index.difference(sorted(set(log["record_id"])))
    for column in ("patients_ahead", "doctors_on_duty", "arrival_hour", "department", "wing"):
        assert (out.loc[ok, column].to_numpy() == truth.set_index("record_id").loc[ok, column].to_numpy()).all()
    assert not np.isnan(out.loc[ok, "distance_km"].to_numpy()).any()


def test_the_guard_protects_the_untouched_synthetic_months(synth):
    cfg, *_ = synth
    evaluation = evaluation_overrides(cfg)
    assert evaluation["select_until_month"] == 10 and evaluation["final_test_month"] == 11
    project = load_config()
    project["evaluation"].update(evaluation)
    for month in (11, 12):
        with pytest.raises(ProtocolError):
            decision_backtest({}, pd.DataFrame(), project, last_month=month)
