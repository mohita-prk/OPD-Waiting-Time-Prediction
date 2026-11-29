"""Stress replay harness (``opd.cli.stress_replay``): metric helpers and the six pass/fail criteria on tiny hand-computed
inputs, and one end-to-end ``--smoke`` run that checks the harness runs and writes the same keys a real run writes. The real
run is NOT executed here and no pass/fail of the smoke run is read as a result."""

import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from opd.cli import stress_replay as sr
from opd.config import project_root


# ------------------------------------------------------------------------------------------------ metric helpers
def test_coverage_counts_both_ends_as_inside():
    # 3 in [0, 5] yes; 16 in [10, 15] no; 20 in [20, 25] yes (lower end); 25 in [20, 25] yes (upper end)
    assert sr.coverage([0, 10, 20, 20], [5, 15, 25, 25], [3, 16, 20, 25]) == pytest.approx(3 / 4)


def test_mean_abs_error():
    assert sr.mean_abs_error([10, 20, 30], [12, 15, 30]) == pytest.approx((2 + 5 + 0) / 3)


def test_first_n_coverage_uses_only_the_first_n_masked_rows():
    hits = [1, 0, 1, 1, 0]
    mask = [False, True, True, False, True]
    assert sr.first_n_coverage(hits, mask, 2) == (pytest.approx(0.5), 2)          # rows 1, 2 -> hits 0, 1
    assert sr.first_n_coverage(hits, mask, 20) == (pytest.approx(1 / 3), 3)       # rows 1, 2, 4 -> 0, 1, 0
    assert sr.first_n_coverage(hits, [False] * 5, 20) == (None, 0)


def test_outcomes_until_rolling_first_time_needs_a_full_window():
    # window 4, target 0.75: windows ending at k=4 [0,0,1,1]=.5, k=5 [0,1,1,1]=.75 -> 5
    assert sr.outcomes_until_rolling([0, 0, 1, 1, 1, 1, 0, 1], window=4, target=0.75) == 5
    assert sr.outcomes_until_rolling([1, 1, 1, 1, 0, 0], window=4, target=0.75) == 4      # a full window is the minimum
    assert sr.outcomes_until_rolling([0] * 10, window=4, target=0.75) is None
    assert sr.outcomes_until_rolling([1, 1, 1], window=4, target=0.75) is None            # fewer outcomes than the window


def test_outcomes_until_rolling_sustained_is_from_when_it_stays_above():
    assert sr.outcomes_until_rolling_sustained([0, 0, 1, 1, 1, 1, 0, 1], window=4, target=0.75) == 5
    assert sr.outcomes_until_rolling_sustained([1, 1, 1, 1, 0, 0], window=4, target=0.75) is None      # ends below
    assert sr.outcomes_until_rolling_sustained([1, 1, 1, 0], window=4, target=0.75) == 4               # 3/4 = 0.75 counts
    assert sr.outcomes_until_rolling_sustained([1, 1], window=4, target=0.75) is None


def test_largest_relative_move_is_against_the_previous_value():
    assert sr.largest_relative_move([100, 90, 99]) == pytest.approx(0.10)           # |90-100|/100 and |99-90|/90, both 0.1
    assert sr.largest_relative_move([10, 12, 6]) == pytest.approx(0.5)              # 2/10 = 0.2 then 6/12 = 0.5
    assert sr.largest_relative_move([5.0]) is None
    assert sr.largest_relative_move([0.0, 0.0]) == 0.0
    assert math.isinf(sr.largest_relative_move([0.0, 1.0]))


def test_mean_of_last():
    assert sr.mean_of_last([1, 2, 3, 4], 2) == pytest.approx(3.5)
    assert sr.mean_of_last([1, 2], 20) == pytest.approx(1.5)
    assert sr.mean_of_last([], 20) is None


def test_cap_rows_is_even_deterministic_and_keeps_order():
    frame = pd.DataFrame({"x": range(100)})
    capped = sr.cap_rows(frame, 5)
    assert capped["x"].tolist() == [0, 25, 50, 74, 99]                              # linspace(0, 99, 5) rounded
    assert capped["x"].is_monotonic_increasing and capped.equals(sr.cap_rows(frame, 5))
    assert len(sr.cap_rows(frame, None)) == 100 and len(sr.cap_rows(frame, 200)) == 100


def test_make_body_keeps_a_missing_lab_value_missing_and_rounds_the_integers():
    row = pd.Series({"patients_ahead": 40.0, "doctors_on_duty": 4.0, "arrival_hour": 10.0, "avg_consult_min": 12.5,
                     "lab_tests_pending": float("nan"), "distance_km": 3.2, "department": "General", "wing": "Annexe",
                     "date": "2026-07-03"})
    body = sr.make_body(row, "site-new")
    assert body["patients_ahead"] == 40 and isinstance(body["patients_ahead"], int)
    assert math.isnan(body["lab_tests_pending"]) and body["site"] == "site-new" and body["visit_date"] == "2026-07-03"


# ------------------------------------------------------------------------------------------------ criteria
def test_criterion_1_band_boundaries_are_inclusive():
    assert sr.criterion_1({"S1": 0.75, "S2": 0.88})["pass"] is True
    assert sr.criterion_1({"S1": 0.7499})["pass"] is False
    assert sr.criterion_1({"S1": 0.8801})["pass"] is False
    result = sr.criterion_1({"S1": 0.80, "S2": 0.90})
    assert result["pass"] is False and result["result"] == "FAIL" and result["per_scenario"]["S2"]["pass"] is False


def test_criterion_2_gain_in_s1_s2_and_floor_everywhere():
    ok = sr.criterion_2({"S1": 0.60, "S2": 0.65, "S3": 0.9}, {"S1": 0.70, "S2": 0.75, "S3": 0.70})
    assert ok["pass"] is True                                   # gain exactly 0.10 in S1 and S2, floor exactly 0.70 in S3
    short = sr.criterion_2({"S1": 0.60, "S2": 0.60}, {"S1": 0.6999, "S2": 0.80})
    assert short["pass"] is False and short["per_scenario"]["S1"]["gain_ok"] is False
    low_floor = sr.criterion_2({"S1": 0.2, "S2": 0.2, "S4": 0.9}, {"S1": 0.8, "S2": 0.8, "S4": 0.6999})
    assert low_floor["pass"] is False and low_floor["per_scenario"]["S4"]["floor_ok"] is False
    # no gain is required outside S1 and S2: B below A in S4 is fine as long as it is >= 0.70
    assert sr.criterion_2({"S4": 0.95}, {"S4": 0.70})["pass"] is True


def test_criterion_3_mae_ratio_boundary():
    assert sr.criterion_3({"S1": 10.0}, {"S1": 10.5})["pass"] is True              # exactly 1.05 x
    assert sr.criterion_3({"S1": 10.0}, {"S1": 10.5001})["pass"] is False
    assert sr.criterion_3({"S1": 10.0, "S2": 8.0}, {"S1": 9.0, "S2": 8.4})["pass"] is True


def test_criterion_4_ten_percent_boundary():
    assert sr.criterion_4(0.10)["pass"] is True
    assert sr.criterion_4(0.1001)["pass"] is False
    assert sr.criterion_4(None)["pass"] is False
    assert sr.criterion_4(math.inf)["pass"] is False


def test_criterion_5_site_new_against_the_established_new_wing_rows():
    assert sr.criterion_5(0.70, 0.80, 20, 5)["pass"] is True                        # exactly 0.10 below
    assert sr.criterion_5(0.6999, 0.80, 20, 5)["pass"] is False
    assert sr.criterion_5(0.9, 0.5, 20, 5)["pass"] is True
    cannot = sr.criterion_5(0.9, None, 20, 0)
    assert cannot["pass"] is False and "cannot" in cannot["note"]
    assert sr.criterion_5(None, 0.5)["pass"] is False


def test_criterion_6_offset_decay_boundary():
    assert sr.criterion_6(0.10, 0.20)["pass"] is True                               # exactly 0.5 x the peak
    assert sr.criterion_6(0.1001, 0.20)["pass"] is False
    assert sr.criterion_6(0.0, 0.0)["pass"] is True
    assert sr.criterion_6(None, 0.2)["pass"] is False and sr.criterion_6(0.1, None)["pass"] is False


def _arm(coverage, worst, mae, **extra):
    return {"coverage": coverage, "worst_wing_coverage": worst, "mae": mae, **extra}


def test_evaluate_criteria_reads_the_right_numbers_and_all_pass():
    results = {s: {"A": _arm(0.8, 0.6, 10.0), "B": _arm(0.8, 0.75, 10.0)} for s in sr.SCENARIOS}
    results["S5"]["B"]["site_new"] = {"first20_coverage": 0.7, "first20_n": 20, "comparator_established_new_wing": 0.75,
                                      "comparator_n": 6}
    results["S6"]["B"]["probe"] = {"largest_relative_move": 0.05}
    results["S3"]["B"]["offset"] = {"new_wing_mean_abs_last20_recovery": 0.05, "new_wing_peak_abs_surge": 0.3}
    out = sr.evaluate_criteria(results)
    assert out["all_pass"] is True and [out[str(i)]["result"] for i in range(1, 7)] == ["PASS"] * 6
    assert out["4"]["text"].startswith("S6")
    results["S2"]["B"] = _arm(0.8, 0.65, 10.0)                                      # gain only 0.05 in S2 (A worst 0.6)
    results["S4"]["B"] = _arm(0.89, 0.75, 10.6)                                     # coverage too high and MAE 1.06 x
    again = sr.evaluate_criteria(results)
    assert [again[str(i)]["pass"] for i in range(1, 4)] == [False, False, False] and again["all_pass"] is False
    assert again["1"]["per_scenario"]["S4"]["pass"] is False and again["3"]["per_scenario"]["S4"]["pass"] is False


# ------------------------------------------------------------------------------------------------ end to end (smoke)
METRIC_KEYS = {"n", "coverage", "mae", "coverage_by_wing", "coverage_by_unit", "worst_wing_coverage",
               "outcomes_until_rolling30_075", "outcomes_until_rolling30_075_sustained", "share_out_of_support", "offset",
               "runtime_seconds"}


def test_arm_settings_halve_and_double_c_and_kappa_s_and_never_change_b():
    arms = sr.arm_settings({"kappa_s": 25, "c": 3.0})
    assert arms["A"] == {"enabled": False} and arms["B"] == {"enabled": True, "kappa_s": 25.0, "clip_c": 3.0}
    assert (arms["B_low"]["kappa_s"], arms["B_low"]["clip_c"]) == (12.5, 1.5)
    assert (arms["B_high"]["kappa_s"], arms["B_high"]["clip_c"]) == (50.0, 6.0)


def test_the_real_run_refuses_to_overwrite_and_smoke_refuses_the_real_folder(tmp_path):
    (tmp_path / sr.RESULTS_JSON).write_text("{}", encoding="utf-8")
    assert sr.main(["--out", str(tmp_path)]) == 5
    assert sr.main(["--smoke", "--out", str(project_root() / sr.DEFAULT_OUT)]) == 2


def test_smoke_runs_end_to_end_and_writes_the_keys_of_a_real_run(tmp_path):
    assert sr.main(["--smoke", "--out", str(tmp_path)]) == 0
    payload = json.loads((tmp_path / sr.RESULTS_JSON).read_text(encoding="utf-8"))
    assert set(payload) == {"criteria", "meta", "scenarios"}
    assert payload["meta"]["mode"] == "smoke"
    assert {"seeds", "versions", "constants", "runtime_seconds", "arms_per_scenario", "scenario_note"} <= set(payload["meta"])
    assert payload["meta"]["versions"]["hierarchy_r_sha256"] == hashlib.sha256(
        (project_root() / sr.HIERARCHY_R_FILE).read_bytes()).hexdigest()
    assert payload["meta"]["seeds"]["synth_seed"] and "model_random_state" in payload["meta"]["seeds"]
    assert set(payload["scenarios"]) == set(sr.SCENARIOS)
    for name, block in payload["scenarios"].items():
        assert {"description", "n_rows", "arms"} <= set(block) and set(block["arms"]) == {"A", "B"}
        for arm in block["arms"].values():
            assert METRIC_KEYS <= set(arm), (name, METRIC_KEYS - set(arm))
            assert 0.0 <= arm["coverage"] <= 1.0 and arm["mae"] >= 0.0
    assert "focus" in payload["scenarios"]["S1"]["arms"]["B"] and "site_new" in payload["scenarios"]["S5"]["arms"]["B"]
    assert "probe" in payload["scenarios"]["S6"]["arms"]["B"] and "surge_part" in payload["scenarios"]["S3"]["arms"]["B"]
    assert payload["scenarios"]["S6"]["arms"]["B"]["probe"]["n_feedbacks"] >= 5
    assert set(payload["criteria"]) == {"1", "2", "3", "4", "5", "6", "all_pass"}
    for i in "123456":
        assert payload["criteria"][i]["result"] in ("PASS", "FAIL") and payload["criteria"][i]["text"]
    assert (tmp_path / sr.RESULTS_JSON).read_text(encoding="utf-8") == json.dumps(
        payload, indent=2, sort_keys=True, allow_nan=False) + "\n"                   # sorted keys, no NaN
    text = (tmp_path / sr.RESULTS_MD).read_text(encoding="utf-8")
    assert "NOT A REAL CLINIC" in text and "Criteria, as declared before the run" in text
    for name in sr.SCENARIOS:
        assert f"### {name}:" in text
    assert np.isfinite(payload["meta"]["runtime_seconds"])
