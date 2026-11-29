"""V4-4 gating stress replay (``opd.cli.stress_replay_v44``): the criteria on hand-computed boundary values, the start gate,
the bound B, the scenario builders on a tiny synthetic year and the probe/move helpers. The smoke run and the gating run are
NOT executed here."""

import hashlib
import math

import numpy as np
import pandas as pd
import pytest

from opd.cli import stress_replay_v44 as v44
from opd.config import project_root

R, SIGMA, C = 0.6546527859653201, 0.09109657769764047, 3.0
B = v44.move_bound(R, SIGMA, C)


# ------------------------------------------------------------------------------------------------ the bound B
def test_bound_is_the_exact_formula_not_the_rounded_figure():
    k1 = 1.0 / (1.0 + 1.0 / R)
    assert B == pytest.approx(k1 * C * SIGMA, rel=1e-12)
    assert k1 == pytest.approx(0.3956436, abs=1e-7) and B == pytest.approx(0.1081253, abs=1e-6)
    assert B != 0.1081 and v44.PROBE_BOUND_FACTOR * B == pytest.approx(0.1351567, abs=1e-6)


def test_headline_width_coefficient_is_blend_times_p60_tilt():
    assert v44.HEADLINE_WIDTH_COEF == pytest.approx(0.25 * (2 * 0.6 - 1))


# ------------------------------------------------------------------------------------------------ criteria boundaries
def test_criterion_1_band_boundaries():
    assert v44.criterion_1({"S1'": 0.75, "S2'": 0.88})["pass"] is True
    assert v44.criterion_1({"S1'": 0.7499})["pass"] is False
    assert v44.criterion_1({"S1'": 0.8801})["pass"] is False
    out = v44.criterion_1({"S1'": 0.80, "S6'": 0.894})
    assert out["pass"] is False and out["result"] == "FAIL" and out["per_scenario"]["S6'"]["pass"] is False


def test_criterion_2_relative_requirement_is_capped_at_0_75_and_floor_is_0_70():
    assert v44.worst_wing_requirement(0.60) == pytest.approx(0.70)
    assert v44.worst_wing_requirement(0.70) == pytest.approx(0.75)         # 0.80 would exceed the cap
    assert v44.worst_wing_requirement(0.95) == 0.75
    # A's worst wing 0.60 -> B needs 0.70 (boundary passes), 0.6999 fails
    assert v44.criterion_2({"S1'": 0.60}, {"S1'": 0.70})["pass"] is True
    assert v44.criterion_2({"S1'": 0.60}, {"S1'": 0.6999})["pass"] is False
    # A's worst wing 0.791 -> would need 0.891 but the cap is 0.75: B 0.803 passes (the V4-3 S2 failure is gone by design)
    assert v44.criterion_2({"S2'": 0.791}, {"S2'": 0.803})["pass"] is True
    # A 0.70 -> needs min(0.80, 0.75) = 0.75: boundary passes, 0.7499 fails
    assert v44.criterion_2({"S3'": 0.70}, {"S3'": 0.75})["pass"] is True
    assert v44.criterion_2({"S3'": 0.70}, {"S3'": 0.7499})["pass"] is False
    # floor 0.70: A 0.30 -> needs 0.40 but B 0.6999 is below the floor
    low = v44.criterion_2({"S4'": 0.30}, {"S4'": 0.6999})
    assert low["pass"] is False and low["per_scenario"]["S4'"]["relative_ok"] is True
    assert low["per_scenario"]["S4'"]["floor_ok"] is False
    assert v44.criterion_2({"S4'": 0.30}, {"S4'": 0.70})["pass"] is True


def test_criterion_3a_median_mae_ratio_boundary():
    assert v44.criterion_3a({"S1'": 10.0}, {"S1'": 10.5})["pass"] is True              # exactly 1.05 x
    assert v44.criterion_3a({"S1'": 10.0}, {"S1'": 10.5001})["pass"] is False
    assert v44.criterion_3a({"S1'": 10.0, "S2'": 8.0}, {"S1'": 9.0, "S2'": 8.4})["pass"] is True    # 8.4 = 1.05 x 8


def test_criterion_3b_credits_the_wider_range_only_when_b_is_wider():
    assert v44.adjusted_headline_mae(10.6, 5.0, 7.0) == pytest.approx(10.6 - 0.05 * 2.0)
    assert v44.adjusted_headline_mae(10.6, 7.0, 5.0) == pytest.approx(10.6)                  # narrower B: no credit
    # raw ratio 1.06 fails alone; a Wbar gap of 2 minutes gives 0.10 back: 10.6 - 0.10 = 10.5 = exactly 1.05 x 10
    assert v44.criterion_3b({"S1'": 10.0}, {"S1'": 10.6}, {"S1'": 5.0}, {"S1'": 7.0})["pass"] is True
    assert v44.criterion_3b({"S1'": 10.0}, {"S1'": 10.6}, {"S1'": 5.0}, {"S1'": 6.9})["pass"] is False
    assert v44.criterion_3b({"S1'": 10.0}, {"S1'": 10.6}, {"S1'": 7.0}, {"S1'": 5.0})["pass"] is False
    assert v44.criterion_3b({"S1'": 10.0}, {"S1'": 10.5}, {"S1'": 5.0}, {"S1'": 5.0})["pass"] is True


def test_criterion_4a_bound_plus_1e_minus_9():
    assert v44.criterion_4a(B, B)["pass"] is True
    assert v44.criterion_4a(B + 1e-9, B)["pass"] is True                                  # exactly B + 1e-9
    assert v44.criterion_4a(B + 1.1e-9, B)["pass"] is False
    assert v44.criterion_4a(-0.0, B)["pass"] is True
    assert v44.criterion_4a(None, B)["pass"] is False and v44.criterion_4a(math.inf, B)["pass"] is False
    # the rounded 0.1081 would have been wrong: B itself is above it
    assert v44.criterion_4a(0.1081253, 0.1081)["pass"] is False


def test_criterion_4b_is_1_25_b():
    assert v44.criterion_4b(1.25 * B, B)["pass"] is True                                   # exactly 1.25 B
    assert v44.criterion_4b(1.25 * B + 1e-6, B)["pass"] is False
    assert v44.criterion_4b(None, B)["pass"] is False
    assert v44.criterion_4b(0.0, B)["pass"] is True


def test_criteria_5_and_6_boundaries():
    assert v44.sr.criterion_5(0.70, 0.80, 20, 5)["pass"] is True                       # exactly 0.10 below
    assert v44.sr.criterion_5(0.6999, 0.80, 20, 5)["pass"] is False
    assert v44.sr.criterion_6(0.10, 0.20)["pass"] is True                              # exactly 0.5 x the peak
    assert v44.sr.criterion_6(0.1001, 0.20)["pass"] is False


def _arm(coverage, worst, mae, median_mae, wbar, **extra):
    return {"coverage": coverage, "worst_wing_coverage": worst, "mae": mae, "mae_median": median_mae, "wbar": wbar, **extra}


def _all_pass_results():
    results = {s: {"A": _arm(0.80, 0.78, 10.0, 10.0, 6.0), "B": _arm(0.82, 0.80, 10.2, 10.2, 6.5)} for s in v44.GATING}
    results["S5'"]["B"]["site_new"] = {"first20_coverage": 0.7, "first20_n": 20, "comparator_established_new_wing": 0.75,
                                       "comparator_n": 6}
    results["S6'"]["B"]["moves"] = {"max_abs_total_offset_move": B}
    results["S6'"]["B"]["probe_log_ratio"] = {"max_over_probes": 0.9 * B}
    results["S3'"]["B"]["offset"] = {"new_wing_mean_abs_last20_recovery": 0.05, "new_wing_peak_abs_surge": 0.3}
    return results


def test_evaluate_criteria_all_pass_and_mechanical_decision():
    out = v44.evaluate_criteria(_all_pass_results(), B)
    assert out["all_pass"] is True and out["failed"] == []
    assert [out[k]["result"] for k in v44.CRITERIA_ORDER] == ["PASS"] * 8
    assert out["decision"] == v44.DECISION_PASS and "may be enabled by a dated config amendment" in out["decision"]


def test_evaluate_criteria_one_failure_means_flag_stays_off():
    results = _all_pass_results()
    results["S6'"]["B"]["probe_log_ratio"] = {"max_over_probes": 0.1351568 + 1e-6}
    results["S4'"]["B"]["coverage"] = 0.89
    out = v44.evaluate_criteria(results, B)
    assert out["all_pass"] is False and out["failed"] == ["1", "4b"]
    assert out["decision"] == v44.DECISION_FAIL and "stays off" in out["decision"] and "no V4-5" in out["decision"]
    assert out["1"]["per_scenario"]["S4'"]["pass"] is False


def test_evaluate_criteria_missing_numbers_fail_instead_of_passing():
    results = _all_pass_results()
    del results["S6'"]["B"]["moves"], results["S6'"]["B"]["probe_log_ratio"]
    out = v44.evaluate_criteria(results, B)
    assert out["4a"]["pass"] is False and out["4b"]["pass"] is False


# ------------------------------------------------------------------------------------------------ start gate
def test_start_gate_missing_file_and_hash_rules(tmp_path):
    (tmp_path / "docs").mkdir()
    missing = v44.start_gate(tmp_path, smoke=False)
    assert missing["ok"] is False and missing["sha256"] is None
    assert v44.start_gate(tmp_path, smoke=True)["ok"] is False                           # missing: refused even in smoke
    path = tmp_path / v44.AMENDMENT_FILE
    path.write_bytes(b"changed")
    digest = hashlib.sha256(b"changed").hexdigest()
    differs = v44.start_gate(tmp_path, smoke=False)
    assert differs["ok"] is False and differs["sha256"] == digest and differs["expected"] == v44.AMENDMENT_SHA256
    assert v44.start_gate(tmp_path, smoke=True)["ok"] is True                            # smoke may run on another text
    assert v44.start_gate(tmp_path, smoke=False, expected=digest)["ok"] is True


def test_main_exits_3_when_the_protocol_file_is_missing_or_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(v44, "AMENDMENT_FILE", "docs/does_not_exist_amendment.md")
    assert v44.main(["--out", str(tmp_path / "o")]) == 3
    monkeypatch.undo()
    monkeypatch.setattr(v44, "AMENDMENT_SHA256", "0" * 64)                              # registered hash no longer matches
    assert v44.main(["--out", str(tmp_path / "o")]) == 3
    assert not (tmp_path / "o").exists()


def test_the_real_protocol_file_has_the_registered_hash():
    path = project_root() / v44.AMENDMENT_FILE
    assert v44.file_sha256(path) == v44.AMENDMENT_SHA256 == "d48207993f9c5339c8d25b82b5fce6066c482f27a1357e7c9ab70505d6d3f47c"


def test_gating_run_refuses_to_overwrite_and_smoke_refuses_the_real_folder(tmp_path):
    (tmp_path / v44.RESULTS_JSON).write_text("{}", encoding="utf-8")
    assert v44.main(["--out", str(tmp_path)]) == 5
    assert v44.main(["--smoke", "--out", str(project_root() / v44.DEFAULT_OUT)]) == 2


def test_only_arms_a_and_b_exist():
    arms = v44.arm_settings({"kappa_s": 25, "c": 3.0})
    assert set(arms) == {"A", "B"} and arms["A"] == {"enabled": False}
    assert arms["B"] == {"enabled": True, "kappa_s": 25.0, "clip_c": 3.0}


# ------------------------------------------------------------------------------------------------ scenario builders
def test_new_site_flags_follow_the_stated_rules():
    flags = v44.new_site_flags(40, 30, 3)
    assert [i for i, f in enumerate(flags) if f] == [32, 35, 38]                      # every third row after the first 30
    old = v44.new_site_flags(50, 40, 2)
    assert [i for i, f in enumerate(old) if f] == [41, 43, 45, 47, 49]                # V4-3's rule: unchanged for July S5


@pytest.fixture(scope="module")
def tiny_specs():
    frames, info = v44.make_synth_frames(7, smoke=True)
    return frames, info, v44.build_synth_specs(frames, smoke=True)


def test_synth_frames_use_the_seed_and_rows_per_day_overrides(tiny_specs):
    frames, info, _ = tiny_specs
    assert info["synth_seed"] == 7 and set(frames) == {"base", "base5", "noisy"}
    smoke_rate = v44.SMOKE_ROWS_PER_DAY
    assert abs(len(frames["base"]) / 365 - smoke_rate) < 1.0 and abs(len(frames["noisy"]) / 365 - smoke_rate) < 1.0
    assert len(frames["base"]) == len(frames["noisy"])
    # the noisy year differs from the base year only in New Wing surge waits
    month = pd.to_datetime(frames["base"]["date"]).dt.month
    unchanged = ~((month.isin([7, 8])) & (frames["base"]["wing"] == "New Wing"))
    assert (frames["base"].loc[unchanged, "wait_min"].to_numpy() == frames["noisy"].loc[unchanged, "wait_min"].to_numpy()).all()


def test_gating_specs_have_the_declared_shapes(tiny_specs):
    _, _, specs = tiny_specs
    assert tuple(specs) == v44.GATING
    s3 = specs["S3'"]
    assert s3.scored_part == "recovery" and set(s3.rows["part"]) == {"surge", "recovery"}
    s5 = specs["S5'"].rows
    sites = s5["site"].tolist()
    assert sites[:32] == [v44.sr.DEFAULT_SITE] * 32 and sites[32] == v44.sr.NEW_SITE and sites[33] == v44.sr.DEFAULT_SITE
    assert all(b["site"] == s for b, s in zip(s5["body"], s5["site"], strict=True))
    assert specs["S5'"].focus == (v44.sr.NEW_SITE, "site", v44.sr.NEW_SITE)
    assert specs["S4'"].focus == ("Paediatrics", "department", "Paediatrics")
    s6 = specs["S6'"]
    assert s6.model == "synth_s6" and s6.rows["sent"].iloc[:5].tolist() == [0.0] * 5
    assert (s6.rows["sent"].iloc[5:] == s6.rows["actual"].iloc[5:]).all()          # only the first five are forced
    assert (s6.rows["sent"].iloc[:5] != s6.rows["actual"].iloc[:5]).any() or (s6.rows["actual"].iloc[:5] == 0).all()
    assert sorted(s6.probes) == ["wing:Annexe", "wing:New Wing", "wing:Old Wing"]
    for name, body in s6.probes.items():
        wing = name.split(":")[1]
        assert body["wing"] == wing and body in s6.rows["body"].tolist()
    assert all(specs[k].model == "synth" for k in ("S1'", "S2'", "S3'", "S4'", "S5'", "S7'"))


# ------------------------------------------------------------------------------------------------ helpers
def test_probe_log_ratios_take_the_max_over_probes_and_single_feedbacks():
    series = {"wing:A": [100.0, 100.0, 90.0, 92.0], "wing:B": [50.0, 55.0, 55.0]}
    out = v44.probe_log_ratios(series)
    assert out["by_probe"]["wing:A"]["max_abs_log_ratio"] == pytest.approx(abs(math.log(0.9)))
    assert out["by_probe"]["wing:A"]["n_feedbacks"] == 3 and out["by_probe"]["wing:A"]["argmax_feedback"] == 2
    assert out["by_probe"]["wing:B"]["max_abs_log_ratio"] == pytest.approx(math.log(1.1))
    assert out["max_over_probes"] == pytest.approx(abs(math.log(0.9)))
    assert v44.probe_log_ratios({"p": [1.0, 0.0]})["max_over_probes"] is None         # not computable: no pass
    assert v44.probe_log_ratios({})["max_over_probes"] is None


def test_move_summary_uses_absolute_values_and_ignores_arm_a_nones():
    out = v44.move_summary([0.01, -0.09, None, 0.05], 0.05)
    assert out["max_abs_total_offset_move"] == pytest.approx(0.09) and out["n_above_bound"] == 1
    assert out["n_feedbacks"] == 4 and out["n_with_total_offset_move"] == 3
    assert v44.move_summary([None, None], 0.1)["max_abs_total_offset_move"] is None


def test_extra_metrics_score_the_shown_median_and_wbar_on_the_scored_part_only():
    frame = pd.DataFrame({"part": ["surge", "recovery", "recovery"], "actual": [50.0, 20.0, 30.0],
                          "median": [40.0, 22.0, 27.0], "high": [60.0, 30.0, 33.0]})
    spec = v44.sr.Spec("S3", "x", "synth", frame, scored_part="recovery")
    out = v44.extra_metrics(frame, spec)
    assert out["mae_median"] == pytest.approx((2 + 3) / 2) and out["wbar"] == pytest.approx((8 + 6) / 2)
    whole = v44.extra_metrics(frame, v44.sr.Spec("S2", "x", "synth", frame))
    assert whole["mae_median"] == pytest.approx((10 + 2 + 3) / 3)


def test_strip_runtime_removes_only_runtime_keys():
    assert v44.strip_runtime({"a": 1, "runtime_seconds": 3.2, "b": [{"runtime_seconds": 1, "c": 2}]}) == {"a": 1, "b": [{"c": 2}]}


def test_render_markdown_states_the_decision_and_labels_the_july_checks_report_only():
    results = {k: {"A": _full_arm(), "B": _full_arm()} for k in v44.ALL_KEYS}
    results["S3'"]["B"]["offset"].update(new_wing_mean_abs_last20_recovery=0.05, new_wing_peak_abs_surge=0.3)
    results["S3'"]["A"]["offset"].update(new_wing_mean_abs_last20_recovery=0.05, new_wing_peak_abs_surge=0.3)
    results["S5'"]["B"]["site_new"] = results["S5'"]["A"]["site_new"] = _site_new()
    for arm in "AB":
        results["S6'"][arm]["probe_log_ratio"] = {"by_probe": {"wing:Annexe": {"max_abs_log_ratio": 0.01}}, "max_over_probes": 0.01}
    results["S6'"]["B"]["moves"]["max_abs_total_offset_move"] = B
    criteria = v44.evaluate_criteria(results, B)
    specs = {k: {"description": k, "n_rows": 1, "gating": k in v44.GATING, "arms": results[k]} for k in v44.ALL_KEYS}
    payload = v44.plain({"meta": _meta(), "scenarios": specs, "criteria": criteria})
    text = v44.render_markdown(payload)
    assert criteria["decision"] in text and "Report only: July real-schema regression checks (NOT gating)" in text
    assert "NOT A REAL CLINIC" in text and "### S1-July" in text and "### S6':" in text


def _full_arm():
    return {"n": 10, "coverage": 0.8, "mae": 5.0, "mae_median": 5.0, "wbar": 4.0, "worst_wing_coverage": 0.8,
            "coverage_by_wing": {"Annexe": {"n": 10, "coverage": 0.8}}, "share_out_of_support": 0.0,
            "offset": {"mean_last20_by_wing": {"Annexe": 0.0}},
            "focus": {"unit": "New Wing", "first20_coverage": 0.8, "first20_n": 10},
            "moves": {"max_abs_total_offset_move": 0.0}}


def _site_new():
    return {"first20_coverage": 0.9, "first20_n": 20, "comparator_established_new_wing": 0.8, "comparator_n": 5}


def _meta():
    return {"mode": "gating", "scenario_note": v44.SCENARIO_NOTE,
            "protocol": {"file": v44.AMENDMENT_FILE, "sha256": v44.AMENDMENT_SHA256, "registered_sha256": v44.AMENDMENT_SHA256,
                         "matches_registered": True},
            "hierarchy_r": {"file": v44.HIERARCHY_R_FILE, "sha256": "x"},
            "seeds": {"synth_seed": 20261204, "registered_synth_seed": 20261204, "is_registered_seed": True,
                      "model_random_state_synth": 43},
            "constants": {"r": R, "sigma": SIGMA, "c": C, "kappa_s": 25, "k1": 0.3956, "bound_B": B,
                          "probe_limit_1_25_B": 1.25 * B, "feedback_delay_rows": 5},
            "workers": 4, "runtime_seconds": 1.0, "determinism_check": None, "determinism_note": "n"}


def test_numpy_values_survive_plain():
    assert v44.plain({"a": np.float64(1.5), "b": np.int64(2), "c": float("nan")}) == {"a": 1.5, "b": 2, "c": None}
