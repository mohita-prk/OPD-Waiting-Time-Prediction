"""The V4 offset replay (REAL DATA, US EDs, NHAMCS 2019, development; Amendment V4-1 (iii), secondary analysis). Logic tests use a
tiny hand-made frame and need no CDC files; the last test uses the real file and is skipped when it is not on this machine."""

import copy
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from opd.cli import v4_calibration_check as cc
from opd.cli import v4_offset_replay as rp
from opd.data import nhamcs
from opd.evaluation import ledger


def fake_frame(n_hospitals: int = 40, rows: int = 70, seed: int = 11) -> pd.DataFrame:
    """Invented visits: waits are lognormal with a hospital effect. Nothing here resembles real data."""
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
    s = copy.deepcopy(rp.load_settings())
    s["native"]["models"]["hgb"].update({"max_iter": 20, "min_samples_leaf": 5, "max_leaf_nodes": 5})
    s["evaluation"]["bootstrap"]["resamples"] = 200
    s["calibration"]["mondrian"]["min_group_n"] = 30          # the fake frame is small; the registered value is 100
    return s


@pytest.fixture(scope="module")
def result(settings):
    return rp.run(fake_frame(), settings)


# ------------------------------------------------------------------------------------------------------- guards
def test_only_2019_is_accepted_and_the_others_are_refused_before_any_file_is_opened(monkeypatch):
    assert rp.require_development_year(2019) == 2019
    for year in (2020, 2021, 2022, 2018):
        with pytest.raises(rp.Refused) as refused:
            rp.require_development_year(year)
        assert refused.value.code == 2 and "sealed" in str(refused.value)

    def explode(*args, **kwargs):
        raise AssertionError("a file was touched")

    monkeypatch.setattr(nhamcs, "load_visits", explode)
    monkeypatch.setattr(nhamcs, "load_raw", explode)
    monkeypatch.setattr(rp, "project_root", explode)
    monkeypatch.setattr(ledger, "read", explode)
    for year in ("2020", "2021", "2022"):
        assert rp.main(["--year", year]) == 2                   # refused: no data file, no ledger and no root were touched


def test_the_settings_come_from_the_registered_config_files():
    s = rp.load_settings()
    assert s["serving"]["bias_lambda"] == 0.1 and s["verdict"]["min_relative_gain"] == 0.05
    assert s["evaluation"]["seed"] == 20261128 and s["evaluation"]["bootstrap"]["resamples"] == 10000
    assert s["calibration"]["mondrian"]["min_group_n"] == 100 and s["calibration"]["conformal_window"] == 300
    assert s["design"]["inner_n_splits"] == 5 and "src/opd/calibration/shrinkage.py" in s["sources"]


# ------------------------------------------------------------------------------------------------------- the offsets
def test_a_hospital_starts_cold_and_its_own_outcome_joins_after_its_range():
    residuals = np.array([0.8, 0.8, 0.8, 0.8])
    path = rp.offset_path(residuals, r=1.0, lam=0.1)
    assert path[0] == 0.0 and all(b > a for a, b in zip(path, path[1:], strict=False))
    assert path[1] == pytest.approx(0.5 * 0.8)                       # n = 1, k = 1/2, EWMA = the first residual
    assert rp.offset_path(residuals, r=0.0, lam=0.1).tolist() == [0.0] * 4
    assert rp.offset_path(np.array([]), r=1.0, lam=0.1).tolist() == []


def synthetic_fold(bias: float):
    """One calibration set with no bias and one test hospital whose waits are ``exp(bias)`` times too long for the model."""
    rng = np.random.default_rng(0)
    n = 800
    med = rng.uniform(10, 60, n)
    cal = np.column_stack([0.6 * med, med, 1.7 * med])
    y_cal = med * np.exp(rng.normal(0, 0.35, n))
    ccraw = {"cal": cal, "cal_y": y_cal, "cal_group": np.array(["3"] * n, dtype=object), "test": None}
    m = 120
    med_t = rng.uniform(10, 60, m)
    ccraw["test"] = np.column_stack([0.6 * med_t, med_t, 1.7 * med_t])
    test = pd.DataFrame({"hospital": pd.array([7] * m, dtype="Int64"), "triage": 3.0,
                         TARGET: med_t * np.exp(bias + rng.normal(0, 0.2, m))})
    return ccraw, test


TARGET = nhamcs.TARGET


def test_a_hospital_that_is_systematically_off_gets_its_range_pulled_towards_its_waits(settings):
    ccraw, test = synthetic_fold(bias=0.9)
    out = rp.replay_fold(ccraw, test, r=1.0, settings=settings, rng=np.random.default_rng(1))
    y = test[TARGET].to_numpy(float)
    inside = {a: (y >= out[f"{a}_lo"]) & (y <= out[f"{a}_hi"]) for a in ("i", "ii", "iii")}
    prior, offset = out["prior"], out["offset"]
    assert sorted(prior.tolist()) == list(range(len(y)))              # one visit index per visit
    assert offset[prior == 0].tolist() == [0.0]                       # the first visit of a hospital has offset exactly 0
    later = prior >= 20
    assert offset[later].mean() > 0.5                                 # the offset follows the bias (shrunk, a little below 0.9)
    assert inside["ii"][later].mean() > inside["i"][later].mean() + 0.3
    assert inside["iii"][later].mean() > inside["i"][later].mean() + 0.3
    first = prior == 0
    assert out["ii_lo"][first] == pytest.approx(out["i_lo"][first]) and out["ii_hi"][first] == pytest.approx(out["i_hi"][first])
    assert (out["med_offset"][later] > out["i_med"][later]).all()     # the shown median moves with the offset
    assert out["iii_hit"].dtype == bool and 0.02 <= out["iii_alpha"].min() and out["iii_alpha"].max() <= 0.5


def test_with_r_equal_to_zero_the_offset_arms_are_arm_i_and_arm_i_is_the_cross_conformal_mondrian(settings):
    frame = fake_frame().reset_index(drop=True)
    tr, te = next(iter(GroupKFold(n_splits=5).split(frame, groups=frame["hospital"].astype("int64"))))
    train, test = frame.iloc[tr], frame.iloc[te].reset_index(drop=True)
    ccraw = cc.fit_cross_conformal_fold(train, test, settings)
    out = rp.replay_fold(ccraw, test, r=0.0, settings=settings, rng=np.random.default_rng(2))
    assert (out["offset"] == 0.0).all()
    assert out["ii_lo"] == pytest.approx(out["i_lo"]) and out["ii_hi"] == pytest.approx(out["i_hi"])
    reference = cc.calibrate_fold(ccraw, test, settings)["mondrian_log_cqr"]            # V2 arm (d) Mondrian
    assert out["i_lo"] == pytest.approx(reference[0]) and out["i_hi"] == pytest.approx(reference[1])
    assert out["i_med"] == pytest.approx(ccraw["test"][:, 1])


# ------------------------------------------------------------------------------------------------------- r and leakage
def test_r_is_estimated_from_the_training_hospitals_only_never_the_test_hospitals(settings, monkeypatch):
    calls = []
    original = rp.variance_components

    def spy(unit_ids, residuals):
        calls.append(set(np.asarray(unit_ids).tolist()))
        return original(unit_ids, residuals)

    monkeypatch.setattr(rp, "variance_components", spy)
    frame = fake_frame(n_hospitals=30, rows=60, seed=5)
    rp.run(frame, settings)
    folds = list(GroupKFold(n_splits=5).split(frame, groups=frame["hospital"].astype("int64")))
    assert len(calls) == 6                                              # five folds, then the all-development estimate
    for (tr, te), used in zip(folds, calls[:5], strict=True):
        train_h, test_h = set(frame.iloc[tr]["hospital"].astype(int)), set(frame.iloc[te]["hospital"].astype(int))
        assert used == train_h and not used & test_h
    assert calls[5] == set(frame["hospital"].astype(int))                # the frozen value uses every development hospital


# ------------------------------------------------------------------------------------------------------- the result
def test_the_result_reports_every_requested_field(result, settings):
    r = result
    assert r["stage"] == "v4_offset_replay" and r["secondary_analysis"] is True and r["amendment"] == "V4-1 (iii)"
    assert r["data"]["sealed_years_read"] is False and r["data"]["synth_v2_used"] is False and "REAL DATA" in r["label"]
    assert set(r["arms"]) == set(rp.ARMS) and len(r["r"]["per_fold"]) == 5
    assert r["r"]["frozen_value_for_S5_S7"] == r["r"]["all_development"] >= 0.0
    n = r["data"]["n_rows"]
    for entry in r["arms"].values():
        assert entry["marginal"]["ci_low"] <= entry["marginal"]["coverage"] <= entry["marginal"]["ci_high"]
        assert entry["by_hospital"]["median_rows_per_hospital"] > 0 and 0 <= entry["by_hospital"]["share_below_floor"] <= 1
        assert entry["worst_triage_group"] is None or entry["worst_triage_group"]["n"] >= 30
        assert entry["interval_score"]["mean"] > 0 and entry["mae_minutes"]["ci_low"] <= entry["mae_minutes"]["ci_high"]
        assert [b["slice"] for b in entry["by_true_wait_band"]] == ["<= 15", "16-60", "61-200", "> 200"]
        assert [b["bin"] for b in entry["by_prior_visits_at_hospital"]] == ["0", "1-4", "5-19", "20+"]
        assert sum(b["n"] for b in entry["by_prior_visits_at_hospital"]) == n
        assert entry["against_7_4_numbers"]["hospital_criterion_met"] == (entry["by_hospital"]["share_below_floor"] <= 0.10)
    a1 = r["arms"]["i_static_no_offsets"]
    assert a1["width"]["mean_ratio_vs_arm_i"] == pytest.approx(1.0) and a1["paired_vs_arm_i"] is None
    for arm in rp.ARMS[1:]:
        c = r["arms"][arm]["paired_vs_arm_i"]
        assert c["verdict"] in ("BETTER", "WORSE", "NO DETECTABLE DIFFERENCE")
        assert c["delta"] == pytest.approx(r["arms"][arm]["mae_minutes"]["mean"] - a1["mae_minutes"]["mean"])
        better = c["ci_high"] < 0 and c["relative_improvement"] >= 0.05
        assert (c["verdict"] == "BETTER") == better and (c["verdict"] == "WORSE") == (c["ci_low"] > 0)
    assert r["arms"]["i_static_no_offsets"]["by_prior_visits_at_hospital"][0]["n"] == r["data"]["n_hospitals"]
    assert r["arms"]["iii_offsets_with_aci"]["aci"]["bound_hits"] >= 0
    assert r["hospital_criterion"] == {arm: r["arms"][arm]["against_7_4_numbers"]["hospital_criterion_met"] for arm in rp.ARMS}
    assert r["settings"]["evaluation"]["bootstrap"] == {"kind": "hospital_cluster", "resamples": 200, "seed": 20261128}
    assert any("exchangeable" in n for n in r["notes"]) and any("ONE deployment per site" in n for n in r["notes"])


def test_the_cold_start_row_of_the_prior_visit_table_has_no_offset(result):
    first = result["arms"]["ii_static_with_offsets"]["by_prior_visits_at_hospital"][0]
    assert first["bin"] == "0" and first["mean_abs_log_offset"] == 0.0
    assert result["arms"]["ii_static_with_offsets"]["by_prior_visits_at_hospital"][1]["mean_abs_log_offset"] >= 0.0
    assert result["offsets"]["share_of_visits_with_zero_offset"] >= result["data"]["n_hospitals"] / result["data"]["n_rows"] - 1e-9


# ------------------------------------------------------------------------------------------------------- the files
def test_the_readme_is_made_from_the_json_only_and_states_the_scope(result, tmp_path):
    paths = rp.write_outputs(result, tmp_path)
    saved = json.loads(paths["replay"].read_text(encoding="utf-8"))
    text = paths["readme"].read_text(encoding="utf-8")
    assert text == rp.render_readme(saved)
    for needle in ("REAL DATA: US emergency departments, CDC NHAMCS 2019, development data", "Amendment V4-1 (iii)",
                   "NOT the section 7.4 criterion", "exchangeable", "one deployment per site", "conditional on the fitted calibration draw",
                   "No cap on the offset is pre-registered", "prior visits seen at the hospital"):
        assert needle in text
    for arm in rp.ARMS:
        assert rp.ARM_SHORT[arm] in text
        met = saved["arms"][arm]["against_7_4_numbers"]["hospital_criterion_met"]
        assert f"{rp.ARM_SHORT[arm]}:" in text and (" MET " in text or " NOT MET " in text) and isinstance(met, bool)
    r_file = json.loads(paths["r"].read_text(encoding="utf-8"))
    assert r_file["r"] == saved["r"]["all_development"] and len(r_file["per_fold_r"]) == 5
    assert "development data only" in r_file["development_data_statement"] and "frozen" in r_file["frozen_for"]
    with pytest.raises(rp.Refused) as refused:                          # r is written once
        rp.write_outputs(result, tmp_path)
    assert refused.value.code == 5


def project_root_with_ledger(tmp_path, *, amended=True, registered=True):
    (tmp_path / "docs").mkdir(parents=True)
    doc = tmp_path / "docs" / "EVALUATION_PROTOCOL_V4.md"
    doc.write_text("protocol text", encoding="utf-8")
    digest = ledger.file_sha256(doc)
    if registered:
        ledger.append("protocol_registered_v4", sha256_of_protocol=digest, root=tmp_path)
    if amended:
        ledger.append("protocol_amended", sha256_of_protocol=digest, root=tmp_path, reason="Amendment V4-1")
    return tmp_path


def test_the_ledger_event_is_appended_only_at_the_end_and_old_entries_stay_a_prefix(result, tmp_path):
    root = project_root_with_ledger(tmp_path / "root")
    out = root / "results" / "v4"
    paths = rp.write_outputs(result, out)
    before = ledger.ledger_path(root).read_bytes()
    frozen = rp.freeze_in_ledger(root, result, paths)
    after = ledger.ledger_path(root).read_bytes()
    assert frozen["entries_before"] == 2 and frozen["entries_after"] == 3 and frozen["old_entries_byte_identical_prefix"] is True
    assert frozen["sha256_before"] != frozen["sha256_after"] and after.startswith(before[: before.rindex(b"]")].rstrip())
    entry = ledger.read(root)[-1]
    assert entry["event"] == "shrinkage_r_frozen" and entry["details"]["r"] == result["r"]["all_development"]
    assert entry["details"]["source_file_sha256"] == rp.sha256_bytes(paths["r"]) and "development data only" in entry["details"][
        "development_data_statement"]
    with pytest.raises(rp.Refused) as refused:
        rp.refuse_if_frozen(root, out)
    assert refused.value.code == 5


def run_main(monkeypatch, root, settings, frame, *, fail=False):
    monkeypatch.setattr(rp, "project_root", lambda: root)
    monkeypatch.setattr(cc, "project_root", lambda: root)
    monkeypatch.setattr(nhamcs, "available", lambda year: True)
    monkeypatch.setattr(nhamcs, "load_visits", lambda year, stage: frame)
    monkeypatch.setattr(rp, "load_settings", lambda root=None: settings)
    if fail:
        monkeypatch.setattr(rp, "run", lambda frame, settings: (_ for _ in ()).throw(RuntimeError("model fit failed")))
    return rp.main([])


def test_a_failed_run_writes_no_ledger_event_and_a_good_run_writes_one(settings, tmp_path, monkeypatch):
    root = project_root_with_ledger(tmp_path / "root")
    before = ledger.ledger_path(root).read_bytes()
    with pytest.raises(RuntimeError):
        run_main(monkeypatch, root, settings, fake_frame(n_hospitals=30, rows=60, seed=6), fail=True)
    assert ledger.ledger_path(root).read_bytes() == before and not (root / "results" / "v4").exists()
    monkeypatch.undo()
    assert run_main(monkeypatch, root, settings, fake_frame(n_hospitals=30, rows=60, seed=6)) == 0
    events = [e["event"] for e in ledger.read(root)]
    assert events == ["protocol_registered_v4", "protocol_amended", "shrinkage_r_frozen"]
    assert sorted(p.name for p in (root / "results" / "v4").iterdir()) == ["offset_replay.json", "offset_replay.md", "shrinkage_r.json"]
    monkeypatch.undo()
    assert run_main(monkeypatch, root, settings, fake_frame(n_hospitals=30, rows=60, seed=6)) == 5     # frozen once


def test_the_run_needs_amendment_v4_1_in_the_ledger_first(settings, tmp_path, monkeypatch):
    root = project_root_with_ledger(tmp_path / "root", amended=False)
    assert run_main(monkeypatch, root, settings, fake_frame(n_hospitals=30, rows=60, seed=6)) == 6
    assert not (root / "results" / "v4").exists()


@pytest.mark.skipif(not nhamcs.available(2019), reason="the CDC NHAMCS 2019 files are not on this machine")
def test_on_the_real_2019_file_the_outer_folds_are_hospital_grouped_and_r_is_computable():
    frame = nhamcs.load_visits(year=2019, stage="development")
    hospitals = frame["hospital"].astype("int64").to_numpy()
    assert len(np.unique(hospitals)) > 100
    for tr, te in GroupKFold(n_splits=5).split(frame, groups=hospitals):
        assert not set(hospitals[tr]) & set(hospitals[te])
    residuals = rp.log_residual(frame[TARGET].to_numpy(float), np.full(len(frame), frame[TARGET].median()))
    comp = rp.variance_components(hospitals, residuals)
    assert comp["n_units"] == len(np.unique(hospitals)) and comp["r"] >= 0.0
