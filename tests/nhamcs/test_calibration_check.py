"""The V4 calibration check (REAL DATA, US EDs, NHAMCS 2019, development). Logic tests use a tiny hand-made frame and need
no CDC files; the last test uses the real file and is skipped when it is not on this machine."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from opd.cli import v4_calibration_check as cc
from opd.data import nhamcs


def fake_frame(n_hospitals: int = 40, rows: int = 70, seed: int = 11) -> pd.DataFrame:
    """Invented visits: waits are lognormal and grow with a triage-dependent scale. Nothing here resembles real data."""
    rng = np.random.default_rng(seed)
    parts = []
    for h in range(n_hospitals):
        triage = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, np.nan], size=rows, p=[0.03, 0.1, 0.2, 0.3, 0.2, 0.12, 0.05])
        effect = rng.normal(0, 0.5)
        scale = 2.2 + effect + 0.12 * np.nan_to_num(triage, nan=3)
        wait = np.exp(scale + rng.normal(0, 1.0, rows)).round().astype(int)
        parts.append(pd.DataFrame({
            "hospital": 2000 + h, "region": h % 4 + 1, "metro": h % 2 + 1, "month": h % 12 + 1,
            "weekday": rng.integers(1, 8, rows), "arrival_hour": rng.integers(0, 24, rows), "age": rng.integers(0, 90, rows),
            "sex": rng.integers(1, 3, rows), "ambulance": rng.choice([1.0, 2.0, np.nan], size=rows), "triage": triage,
            "injury": rng.choice([1.0, 2.0, np.nan], size=rows), "weight": 1.0, "wait_min": wait}))
    frame = pd.concat(parts, ignore_index=True)
    frame["hospital"] = frame["hospital"].astype("Int64")
    frame.insert(0, "record_id", [f"F{i:05d}" for i in range(len(frame))])
    return frame


@pytest.fixture(scope="module")
def settings():
    s = cc.load_settings()
    s = copy.deepcopy(s)
    s["native"]["models"]["hgb"].update({"max_iter": 20, "min_samples_leaf": 5, "max_leaf_nodes": 5})
    s["evaluation"]["bootstrap"]["resamples"] = 200
    s["calibration"]["mondrian"]["min_group_n"] = 30          # the fake frame is small; the registered value is 100
    return s


@pytest.fixture(scope="module")
def result(settings):
    return cc.run(fake_frame(), settings)


# ------------------------------------------------------------------------------------------------------- guards
def test_only_2019_is_accepted_and_the_others_are_refused_before_any_file_is_opened(monkeypatch):
    assert cc.require_development_year(2019) == 2019
    for year in (2020, 2021, 2022, 2018):
        with pytest.raises(cc.Refused) as refused:
            cc.require_development_year(year)
        assert refused.value.code == 2 and "sealed" in str(refused.value)

    def explode(*args, **kwargs):
        raise AssertionError("a data file was touched")

    monkeypatch.setattr(nhamcs, "load_visits", explode)
    monkeypatch.setattr(nhamcs, "load_raw", explode)
    assert cc.main(["--year", "2022"]) == 2                    # refused, nothing read
    assert cc.main(["--year", "2020"]) == 2


def test_the_settings_come_from_the_registered_config_files(settings):
    real = cc.load_settings()
    assert real["evaluation"]["seed"] == 20261128 and real["evaluation"]["n_splits"] == 5
    assert real["evaluation"]["calibration_hospital_share"] == 0.25
    assert real["evaluation"]["bootstrap"] == {"kind": "hospital_cluster", "resamples": 10000, "seed": 20261128}
    assert real["calibration"]["mondrian"]["min_group_n"] == 100 and real["calibration"]["aci"]["gamma"] == 0.05
    assert real["acceptance"] == {"worst_group_coverage_min": 0.75, "share_below_floor_max": 0.10}
    assert real["endpoints"]["coverage_band"] == [0.78, 0.85] and real["endpoints"]["hospital_coverage_floor"] == 0.60


# ----------------------------------------------------------------------------------------------------------- logic
def test_the_interval_score_matches_its_definition():
    lo, hi, y = np.array([10.0, 10.0, 10.0]), np.array([20.0, 20.0, 20.0]), np.array([15.0, 5.0, 26.0])
    score = cc.interval_score(lo, hi, y, 0.2)
    assert score.tolist() == pytest.approx([10.0, 10.0 + 10 * 5, 10.0 + 10 * 6])


def test_wait_bands_follow_the_protocol_edges():
    edges = [[0, 15], [16, 60], [61, 200], [201, 1440]]
    labels = cc.wait_band(np.array([0, 15, 16, 60, 61, 200, 201, 1000]), edges).astype(str).tolist()
    assert labels == ["<= 15", "<= 15", "16-60", "16-60", "61-200", "61-200", "> 200", "> 200"]


def test_the_check_runs_on_a_tiny_frame_and_reports_everything(result):
    assert result["year"] == 2019 and result["data"]["synth_v2_used"] is False and result["data"]["sealed_years_read"] is False
    assert set(result["methods"]) == set(cc.METHODS) and len(result["folds"]) == 5
    for name, entry in result["methods"].items():
        cover = entry["marginal"]
        assert 0.0 <= cover["ci_low"] <= cover["coverage"] <= cover["ci_high"] <= 1.0, name
        assert {"mean", "median", "mean_ratio_vs_additive"} <= set(entry["width"])
        assert [b["slice"] for b in entry["by_true_wait_band"]] == ["<= 15", "16-60", "61-200", "> 200"]
        assert sum(b["n"] for b in entry["by_true_wait_band"]) == result["data"]["n_rows"]
        assert sum(t["n"] for t in entry["by_triage"]) == result["data"]["n_rows"]
        assert 0 <= entry["by_hospital"]["share_below_floor"] <= 1 and entry["by_hospital"]["median_rows_per_hospital"] > 0
        assert entry["interval_score"]["mean"] > 0
    assert result["methods"]["additive_cqr"]["width"]["mean_ratio_vs_additive"] == pytest.approx(1.0)


def test_calibration_widens_the_uncalibrated_range_and_the_log_range_is_wider_for_long_waits(result):
    m = result["methods"]
    assert m["additive_cqr"]["marginal"]["coverage"] >= m["raw"]["marginal"]["coverage"]
    assert m["pooled_log_cqr"]["marginal"]["coverage"] >= m["raw"]["marginal"]["coverage"]
    # the multiplicative margin puts its extra width on long waits: coverage of the longest band is not lower than (a)'s
    assert (m["pooled_log_cqr"]["by_true_wait_band"][-1]["coverage"] >= m["additive_cqr"]["by_true_wait_band"][-1]["coverage"] - 0.02)


def test_the_replay_counts_bound_hits_and_keeps_bounded_levels_inside_the_bounds(result):
    bounds = (result["settings"]["calibration"]["aci"]["alpha_t_min"], result["settings"]["calibration"]["aci"]["alpha_t_max"])
    for key in ("pooled_log_cqr", "mondrian_log_cqr"):
        r = result["aci_replay"][key]
        assert r["bounded"] is True and r["n_visits"] == result["data"]["n_rows"]
        assert bounds[0] - 1e-12 <= r["alpha_t_min_seen"] and r["alpha_t_max_seen"] <= bounds[1] + 1e-12
        assert r["bound_hits"] >= 0 and 0 <= r["coverage"] <= 1
    assert result["aci_replay"]["additive_cqr"]["bounded"] is False
    assert 0 <= result["aci_replay"]["mondrian_log_cqr"]["share_of_visits_on_group_path"] <= 1


def test_the_whole_check_is_deterministic(settings):
    frame = fake_frame(n_hospitals=25, rows=50, seed=3)
    one, two = cc.run(frame, settings), cc.run(frame, settings)
    for r in (one, two):
        r.pop("created_utc")
    assert json.dumps(one, sort_keys=True, default=float) == json.dumps(two, sort_keys=True, default=float)


def test_mondrian_uses_the_group_path_only_for_groups_with_enough_calibration_rows(settings):
    frame = fake_frame(n_hospitals=40, rows=70)
    train, test = frame[frame["hospital"] < 2030].copy(), frame[frame["hospital"] >= 2030].reset_index(drop=True)
    raw = cc.fit_raw_fold(train, test, settings)
    out = cc.calibrate_fold(raw, test, settings)
    counts = out["_group_n"]
    paths = np.array(out["_paths"])
    keys = cc.triage_keys(test)
    for group, n in counts.items():
        expected = "group" if n >= settings["calibration"]["mondrian"]["min_group_n"] else "pooled"
        assert set(paths[keys == group]) <= {expected}, group
    assert set(paths[~np.isin(keys, list(counts))]) <= {"pooled"}                      # a group with no calibration rows


# ----------------------------------------------------------------------------------------------------------- README
def test_the_readme_is_rendered_from_the_json_only_and_says_the_plain_things(result, tmp_path):
    cc.write_outputs(result, tmp_path)
    saved = json.loads((tmp_path / "calibration_check.json").read_text(encoding="utf-8"))
    text = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert text == cc.render_readme(saved)
    assert "REAL DATA" in text and "NHAMCS 2019" in text and "development data" in text.lower()
    assert "cannot be guaranteed" in text and "long TRUE wait" in text
    for header in ("Coverage by true-wait band", "Coverage by triage level", "Coverage by hospital", "ACI replay"):
        assert header in text
    assert "(c) MondrianCQR by triage" in text and "(a) V3 additive CQR" in text and "(b) pooled LogCQR" in text


def test_the_readme_stage_re_renders_from_the_json(result, tmp_path, monkeypatch):
    cc.write_outputs(result, tmp_path)
    (tmp_path / "README.md").unlink()
    monkeypatch.setattr(cc, "project_root", lambda: tmp_path.parent)
    assert cc.main(["--stage", "readme", "--version", "v1", "--out", tmp_path.name]) == 0
    assert (tmp_path / "README.md").is_file()


# ----------------------------------------------------------------------------------------------------- real 2019 file
@pytest.mark.skipif(not nhamcs.available(2019), reason="the CDC NHAMCS 2019 files are not on this machine")
def test_on_the_real_2019_file_the_frame_has_what_the_check_needs():
    frame = nhamcs.load_visits(year=2019, stage="development")
    assert {"hospital", "region", "triage", cc.TARGET} <= set(frame.columns)
    assert frame["hospital"].nunique() > 100 and (frame[cc.TARGET] >= 0).all()
    assert set(cc.triage_keys(frame.head(2000))) <= {"0", "1", "2", "3", "4", "5", "7", "unknown"}


# ======================================================================================================================
# Amendment V4-1: cross-conformal arm (d), S2-diag, verdicts
# ======================================================================================================================
V1_NUMBERS = {"criteria_7_4": {"worst_triage_group": {"coverage": 0.744, "slice": "7", "n": 613}, "marginal_coverage": 0.775,
                               "share_hospitals_below_floor": 0.149},
              "methods": {"mondrian_log_cqr": {"by_hospital": {"median_rows_per_hospital": 92.0}}}}


@pytest.fixture(scope="module")
def settings_v2(settings):
    s = copy.deepcopy(settings)
    s["design"]["diag_draws"] = 3                  # the registered value is 20; the tiny frame only needs the logic
    return s


@pytest.fixture(scope="module")
def result_v2(settings_v2):
    return cc.run_v2(fake_frame(n_hospitals=30, rows=50, seed=5), settings_v2)


def test_the_design_settings_come_from_the_registered_config():
    real = cc.load_settings()["design"]
    assert real["inner_n_splits"] == 5 and real["inner_seed"] == 20261128 and real["diag_draws"] == 20
    assert real["diag_seed_base"] == 20261128 and real["diag_control_arm"] is True and real["scheme"] == "cross_conformal_grouped"


def test_inner_grouped_folds_never_put_a_hospital_in_both_parts_and_cover_every_row_once():
    hospitals = np.repeat(np.arange(23), 7)
    folds = cc.inner_grouped_folds(hospitals, 5, 20261128)
    assert len(folds) == 5
    held_all = np.concatenate([held for _, held in folds])
    assert sorted(held_all.tolist()) == list(range(len(hospitals)))            # each row is held out exactly once
    for fit, held in folds:
        assert not set(hospitals[fit]) & set(hospitals[held])
        assert len(set(hospitals[held])) >= 4
    again = cc.inner_grouped_folds(hospitals, 5, 20261128)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again, strict=True))
    other = cc.inner_grouped_folds(hospitals, 5, 20261129)
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(folds, other, strict=True))


def test_cross_conformal_scores_come_only_from_out_of_fold_predictions(settings_v2, monkeypatch):
    calls = []

    def fake_fit(fit_rows, _settings):
        call = len(calls)
        calls.append(set(fit_rows["hospital"].astype("int64")))

        def predict(frame):
            return np.tile([call, call + 0.5, call + 1.0], (len(frame), 1)).astype(float)

        return predict

    monkeypatch.setattr(cc, "fit_quantile_model", fake_fit)
    frame = fake_frame(n_hospitals=30, rows=20, seed=2)
    train, test = frame[frame["hospital"] < 2024].copy(), frame[frame["hospital"] >= 2024].reset_index(drop=True)
    out = cc.fit_cross_conformal_fold(train, test, settings_v2)
    assert len(calls) == 6                                                      # 5 inner folds, then the refit on everything
    hospitals = train["hospital"].astype("int64").to_numpy()
    for i in range(len(train)):
        model = int(out["cal"][i, 0])
        assert 0 <= model < 5 and hospitals[i] not in calls[model]                # the model that scored a row never saw its hospital
    assert calls[5] == set(hospitals)                                           # the test fold's model is refit on ALL training hospitals
    assert np.all(out["test"][:, 0] == 5)
    assert out["n_cal_rows"] == len(train) and out["n_cal_hospitals"] == len(set(hospitals))
    assert sum(f["n_oof_rows"] for f in out["inner_folds"]) == len(train)
    assert np.array_equal(out["cal_y"], train[cc.TARGET].to_numpy(float))


def test_calibrate_arrays_is_the_same_as_calibrate_fold(settings_v2):
    frame = fake_frame(n_hospitals=30, rows=20, seed=2)
    train, test = frame[frame["hospital"] < 2024].copy(), frame[frame["hospital"] >= 2024].reset_index(drop=True)
    raw = cc.fit_raw_fold(train, test, settings_v2)
    one, two = cc.calibrate_fold(raw, test, settings_v2), cc.calibrate_arrays(raw, cc.triage_keys(test), settings_v2)
    for k in cc.METHODS:
        assert np.array_equal(one[k][0], two[k][0]) and np.array_equal(one[k][1], two[k][1])


def test_a_different_calibration_seed_holds_back_different_hospitals(settings_v2):
    frame = fake_frame(n_hospitals=30, rows=20, seed=2)
    base = settings_v2["evaluation"]["seed"]
    a = cc.nn.split_hospitals(frame, 0.25, base)[1]
    assert np.array_equal(a, cc.nn.split_hospitals(frame, 0.25, base)[1])
    assert not np.array_equal(a, cc.nn.split_hospitals(frame, 0.25, base + 1)[1])


def test_the_diag_draws_are_deterministic_by_seed_and_draw_zero_is_the_registered_design(result_v2, settings_v2):
    again = cc.run_v2(fake_frame(n_hospitals=30, rows=50, seed=5), settings_v2)
    one, two = result_v2["s2_diag"], again["s2_diag"]
    assert json.dumps(one, sort_keys=True, default=float) == json.dumps(two, sort_keys=True, default=float)
    assert [d["seed"] for d in one["draws"]] == [20261128, 20261129, 20261130] and one["draw0_matches_registered_seed"] is True
    hold = result_v2["holdout_design"]["methods"]
    assert one["draws"][0]["marginal_pooled_log_cqr"] == pytest.approx(hold["pooled_log_cqr"]["marginal"]["coverage"])
    assert one["draws"][0]["marginal_mondrian_log_cqr"] == pytest.approx(hold["mondrian_log_cqr"]["marginal"]["coverage"])
    assert len(one["per_fold_pairs"]) == 3 * 5 and {p["fold"] for p in one["per_fold_pairs"]} == {1, 2, 3, 4, 5}
    assert {"log_q_hat", "coverage_pooled_log_cqr", "coverage_mondrian_log_cqr"} <= set(one["per_fold_pairs"][0])
    s = one["summary_over_draws"]["pooled_log_cqr"]["marginal_coverage"]
    values = [d["marginal_pooled_log_cqr"] for d in one["draws"]]
    assert s["mean"] == pytest.approx(np.mean(values)) and s["sd"] == pytest.approx(np.std(values, ddof=1))
    assert s["min"] == min(values) and s["max"] == max(values)
    other = cc.nn.split_hospitals(fake_frame(n_hospitals=30, rows=50, seed=5), 0.25, 20261129)[1]
    assert not np.array_equal(other, cc.nn.split_hospitals(fake_frame(n_hospitals=30, rows=50, seed=5), 0.25, 20261128)[1])


def _exchangeable_raws(n_folds=5, n=3000, seed=1):
    """Raw quantiles of the true law of an iid sample: calibrating on one half and testing on the other is exchangeable."""
    rng = np.random.default_rng(seed)
    q = np.exp(2.5 + np.array([-1.2816, 0.0, 1.2816]))
    return [{"cal": np.tile(q, (n, 1)), "cal_y": np.round(np.exp(rng.normal(2.5, 1.0, n))),
             "cal_group": rng.choice(["1", "2", "3"], size=n), "test": np.tile(q, (3, 1))} for _ in range(n_folds)]


def test_the_control_arm_is_near_080_on_exchangeable_data_and_flags_a_defect_below_the_cutoff(settings_v2, monkeypatch):
    control = cc.control_arm(_exchangeable_raws(), settings_v2)
    assert set(control["coverage"]) == {"additive_cqr", "pooled_log_cqr", "mondrian_log_cqr"}
    for name, value in control["coverage"].items():
        assert 0.78 <= value <= 0.86, name
    assert control["below_cutoff"] is False and control["cutoff"] == cc.DIAG_CUTOFFS["control_below"] == 0.78
    assert len(control["per_fold"]) == 5 and control["n_test_rows"] == 5 * 3000
    # a defective calibration (ranges far too narrow) must be flagged by the control
    real = cc.calibrate_arrays

    def too_narrow(raw, groups, settings):
        out = real(raw, groups, settings)
        for k in ("additive_cqr", "pooled_log_cqr", "mondrian_log_cqr"):
            lo, hi = out[k]
            out[k] = (lo + 0.45 * (hi - lo), hi - 0.45 * (hi - lo))
        return out

    monkeypatch.setattr(cc, "calibrate_arrays", too_narrow)
    assert cc.control_arm(_exchangeable_raws(), settings_v2)["below_cutoff"] is True


def test_the_reading_rule_is_applied_literally():
    wide, ok = {"mean": 0.80, "sd": 0.02}, {"lowest_coverage": 0.80, "below_cutoff": False}
    assert cc.reading_rule({"lowest_coverage": 0.70, "below_cutoff": True}, wide)["outcome"] == "CONTROL_BELOW_080"
    assert cc.reading_rule(ok, wide)["outcome"] == "MEAN_NEAR_080_WIDE_SPREAD"
    assert cc.reading_rule(ok, {"mean": 0.775, "sd": 0.02})["outcome"] == "MEAN_NEAR_0775"
    assert cc.reading_rule(ok, {"mean": 0.80, "sd": 0.001})["outcome"] == "NO_RULE_MATCHED"
    assert cc.reading_rule({"lowest_coverage": 0.77, "below_cutoff": True}, {"mean": 0.775, "sd": 0.001})["outcome"] == "CONTROL_BELOW_080"


def test_the_verdict_needs_all_three_criteria_and_the_hospital_criterion_cannot_be_dropped(settings_v2):
    worst_ok, worst_bad = {"coverage": 0.76, "slice": "3", "n": 500}, {"coverage": 0.744, "slice": "0", "n": 581}
    all_met = cc.verdict_from_numbers(worst_ok, 0.80, 0.08, 90.0, settings_v2)
    assert all_met["verdict"] == "MET" and all_met["accepted"] is True and all_met["n_failed"] == 0
    only_hospitals = cc.verdict_from_numbers(worst_ok, 0.80, 0.149, 92.0, settings_v2)
    assert only_hospitals["accepted"] is False and only_hospitals["verdict"] == "NOT MET (1 of 3)"
    assert only_hospitals["hospitals_below_floor"]["met"] is False and only_hospitals["marginal_coverage"]["met"] is True
    v1_numbers = cc.verdict_from_numbers(worst_bad, 0.775, 0.149, 92.0, settings_v2)
    assert v1_numbers["verdict"] == "NOT MET (3 of 3)" and v1_numbers["n_criteria"] == 3
    assert cc.verdict_from_numbers(None, 0.80, 0.05, 90.0, settings_v2)["worst_triage_group"]["met"] is False   # no eligible group is no pass
    assert cc.verdict_from_numbers(worst_ok, 0.855, 0.05, 90.0, settings_v2)["marginal_coverage"]["met"] is False
    assert cc.verdict_from_numbers(worst_ok, 0.78, 0.10, 90.0, settings_v2)["accepted"] is True                 # boundaries are inclusive


def test_the_v2_run_reports_every_field_and_the_stage_flag_includes_all_three_criteria(result_v2):
    r = result_v2
    assert r["stage"] == "v4_calibration_check_v2" and r["amendment"] == "V4-1"
    assert set(r["holdout_design"]["methods"]) == set(cc.METHODS) and set(r["cross_conformal"]["methods"]) == set(cc.CC_ARMS)
    assert set(r["verdict_7_4"]["arms"]) == set(cc.ARMS_V2) and r["stage_accepted"]["includes_all_three_criteria"] is True
    acc, band = r["settings"]["acceptance"], r["settings"]["endpoints"]["coverage_band"]
    for arm, verdict in r["verdict_7_4"]["arms"].items():
        entry = {**r["holdout_design"]["methods"], **r["cross_conformal"]["methods"]}[arm]
        hospital_ok = entry["by_hospital"]["share_below_floor"] <= acc["share_below_floor_max"]
        group = entry["worst_triage_group"]
        group_ok = bool(group and group["coverage"] >= acc["worst_group_coverage_min"])
        marginal_ok = band[0] <= entry["marginal"]["coverage"] <= band[1]
        assert verdict["accepted"] == (hospital_ok and group_ok and marginal_ok) == r["stage_accepted"]["by_arm"][arm]
        assert verdict["verdict"] == ("MET" if verdict["accepted"] else f"NOT MET ({3 - sum((hospital_ok, group_ok, marginal_ok))} of 3)")
        assert entry["by_hospital"]["median_rows_per_hospital"] > 0 and entry["interval_score"]["mean"] > 0
        assert [b["slice"] for b in entry["by_true_wait_band"]] == ["<= 15", "16-60", "61-200", "> 200"] and entry["by_triage"][0]["n"] > 0
    assert r["stage_accepted"]["stage_accepted"] == any(r["stage_accepted"]["by_arm"][k] for k in cc.CC_ARMS)
    assert r["aci_replay"]["secondary_analysis"] is True and all(v["secondary_analysis"] for v in r["aci_replay"]["methods"].values())
    cf = r["cross_conformal"]["folds"]
    assert len(cf) == 5 and all(len(f["inner_folds"]) == 5 and f["n_training_hospitals"] > 20 for f in cf)
    assert r["holdout_design"]["methods"]["additive_cqr"]["width"]["mean_ratio_vs_additive"] == pytest.approx(1.0)
    assert r["data"]["sealed_years_read"] is False and r["data"]["synth_v2_used"] is False


def test_the_v1_verdict_is_read_from_the_saved_v1_json(settings_v2, result_v2):
    out = cc.v1_verdict(V1_NUMBERS, result_v2["holdout_design"]["methods"]["mondrian_log_cqr"], settings_v2)
    assert out["verdict"] == "NOT MET (3 of 3)" and "read, not rewritten" in out["source"]


def test_readme_v2_states_the_required_corrections_and_is_made_from_the_json_only(settings_v2, result_v2, tmp_path):
    result = copy.deepcopy(result_v2)
    result["verdict_7_4"]["v1_check"] = cc.v1_verdict(V1_NUMBERS, result["holdout_design"]["methods"]["mondrian_log_cqr"], settings_v2)
    cc.write_outputs_v2(result, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README_v2.md", "calibration_check_v2.json"]
    saved = json.loads((tmp_path / "calibration_check_v2.json").read_text(encoding="utf-8"))
    text = (tmp_path / "README_v2.md").read_text(encoding="utf-8")
    assert text == cc.render_readme_v2(saved)
    assert "V1 check verdict against 7.4: NOT MET (3 of 3)" in text
    assert "conditional on the fitted calibration draw" in text and "not comparable" in text and "39 V3 final hospitals" in text
    assert "SECONDARY analysis, not the 7.4 measure" in text and "Control arm" in text and "Reading rule, applied literally" in text
    assert "diagnostic" in text and str(cc.DIAG_CUTOFFS["control_below"]) in text and "Stage-level accepted flag" in text
    for header in ("Coverage by true-wait band", "Coverage by triage level", "Hospitals below the 0.60 coverage floor", "Side by side"):
        assert header in text
    for arm in cc.ARMS_V2:
        assert cc.NAMES_V2[arm] in text
    for line in text.splitlines():
        if line.startswith(("| arm | marginal coverage", "| calibration | replayed coverage")):
            assert "conditional on the fitted calibration draw" in line


def test_v1_files_are_never_overwritten(result, tmp_path, monkeypatch):
    cc.write_outputs(result, tmp_path)
    before = {name: (tmp_path / name).read_bytes() for name in ("calibration_check.json", "README.md")}
    with pytest.raises(cc.Refused) as refused:
        cc.write_outputs(result, tmp_path)
    assert refused.value.code == 5
    monkeypatch.setattr(cc, "project_root", lambda: tmp_path.parent)
    assert cc.main(["--version", "v1", "--out", tmp_path.name]) == 5
    assert cc.main(["--version", "v1", "--stage", "readme", "--out", tmp_path.name]) == 5
    assert {name: (tmp_path / name).read_bytes() for name in before} == before


def test_the_v2_run_needs_amendment_v4_1_in_the_ledger_first(tmp_path):
    from opd.evaluation import ledger

    (tmp_path / "docs").mkdir()
    doc = tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md"
    doc.write_text("protocol text", encoding="utf-8")
    with pytest.raises(cc.Refused) as refused:
        cc.require_amendment_recorded(tmp_path)
    assert refused.value.code == 6
    ledger.append("protocol_amended", sha256_of_protocol=ledger.file_sha256(doc), root=tmp_path,
                  reason="Amendment V4-1 (docs/EVALUATION_PROTOCOL_V4.md)")
    assert cc.require_amendment_recorded(tmp_path) == ledger.file_sha256(doc)
    doc.write_text("protocol text edited", encoding="utf-8")                      # the hash no longer matches the ledger
    with pytest.raises(cc.Refused):
        cc.require_amendment_recorded(tmp_path)


def test_v2_refuses_other_years_and_does_not_open_data(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("a data file was touched")

    monkeypatch.setattr(nhamcs, "load_visits", explode)
    assert cc.main(["--year", "2021", "--version", "v2"]) == 2
    assert cc.main(["--year", "2022"]) == 2


@pytest.mark.skipif(not nhamcs.available(2019), reason="the CDC NHAMCS 2019 files are not on this machine")
def test_on_the_real_2019_file_the_inner_folds_are_hospital_grouped():
    from sklearn.model_selection import GroupKFold

    frame = nhamcs.load_visits(year=2019, stage="development")
    hospitals = frame["hospital"].astype("int64").to_numpy()
    for tr, _ in GroupKFold(n_splits=5).split(frame, groups=hospitals):
        train_h = hospitals[tr]
        folds = cc.inner_grouped_folds(train_h, 5, 20261128)
        assert sorted(np.concatenate([h for _, h in folds]).tolist()) == list(range(len(train_h)))
        for fit, held in folds:
            assert not set(train_h[fit]) & set(train_h[held])
