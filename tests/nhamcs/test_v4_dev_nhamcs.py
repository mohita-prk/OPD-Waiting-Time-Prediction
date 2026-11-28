"""V4 S5b on NHAMCS 2019 (REAL DATA, US EDs, development): logic tests on a tiny invented frame (no CDC files needed); the last
test uses the real file and is skipped when it is not on this machine."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from opd.cli import v4_calibration_check as cc
from opd.cli import v4_dev as dev
from opd.data import nhamcs
from opd.evaluation import datasets, ledger


def fake_frame(n_hospitals: int = 40, rows: int = 70, seed: int = 11) -> pd.DataFrame:
    """Invented visits: waits are lognormal with a hospital effect. Nothing here resembles real data."""
    rng = np.random.default_rng(seed)
    parts = []
    for h in range(n_hospitals):
        triage = rng.choice([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, np.nan], size=rows, p=[0.03, 0.1, 0.2, 0.3, 0.2, 0.12, 0.05])
        scale = 2.2 + rng.normal(0, 0.5) + 0.12 * np.nan_to_num(triage, nan=3)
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


SMALL = {"max_iter": 20, "min_samples_leaf": 5, "max_leaf_nodes": 5}


@pytest.fixture(scope="module")
def settings():
    s = copy.deepcopy(dev.load_settings())
    s["native"]["models"]["hgb"].update(SMALL)
    s["candidates"]["by_dataset"]["nhamcs"]["hgb"].update(SMALL)
    s["evaluation"]["bootstrap"]["resamples"] = 100
    s["calibration"]["mondrian"]["min_group_n"] = 30          # the fake frame is small; the registered value is 100
    s["endpoints"]["group_min_n"] = 30
    return s


@pytest.fixture(scope="module")
def run(settings):
    return dev.run_nhamcs(fake_frame(), settings, r=0.6547)


# ---------------------------------------------------------------------------------------------------------- guards
def test_only_2019_is_accepted_and_sealed_years_are_refused_before_any_file_is_opened(monkeypatch):
    assert dev.require_development_year(2019) == 2019
    for year in (2020, 2021, 2022):
        with pytest.raises(dev.Refused) as refused:
            dev.require_development_year(year)
        assert refused.value.code == 2 and "sealed" in str(refused.value)

    def explode(*args, **kwargs):
        raise AssertionError("a file was touched")

    monkeypatch.setattr(nhamcs, "load_visits", explode)
    monkeypatch.setattr(nhamcs, "load_raw", explode)
    monkeypatch.setattr(dev, "project_root", explode)
    monkeypatch.setattr(ledger, "read", explode)
    for year in ("2020", "2021", "2022"):
        assert dev.main(["--year", year, "--stage", "run"]) == 2


def test_the_loader_and_the_dataset_guard_refuse_sealed_years_in_development(tmp_path):
    for year in (2020, 2021, 2022):
        with pytest.raises(ledger.FinalAccessError):
            nhamcs.load_visits(year=year, stage="development", ledger_root=tmp_path)
        with pytest.raises(ledger.FinalAccessError):
            nhamcs.load_visits(year=year, stage="final", ledger_root=tmp_path)        # not even final without protocol_registered_v4
        with pytest.raises(ledger.FinalAccessError):
            datasets.load_dataset(f"nhamcs{year}", stage="development", ledger_root=tmp_path)


# ---------------------------------------------------------------------------------------------------------- the run
def test_cross_conformal_raw_for_c1_is_exactly_the_calibration_check_input(settings):
    frame = fake_frame(n_hospitals=20, rows=50)
    train, test = frame.iloc[:700].reset_index(drop=True), frame.iloc[700:].reset_index(drop=True)
    mine = dev.cross_conformal_raw(train, test, dev.nhamcs_fit_fns(settings)["C1"], settings)
    theirs = cc.fit_cross_conformal_fold(train, test, settings)
    for key in ("cal", "cal_y", "cal_group", "test"):
        assert np.array_equal(mine[key], theirs[key])


def test_every_candidate_is_scored_on_identical_rows_with_paired_verdicts(run, settings):
    assert set(run["table"]) == {"B0", "C1_asis", "C1", "C2", "C3", "C4"}
    n = {k: m["mae_minutes"]["n_rows"] for k, m in run["metrics"].items()}
    assert len(set(n.values())) == 1 and run["data"]["n_rows"] == 40 * 70
    assert run["table"]["B0"]["vs_B0"] is None
    for k in ("C1_asis", "C1", "C2", "C3", "C4"):
        v = run["table"][k]["vs_B0"]
        assert v["verdict"] in (dev.BETTER, dev.WORSE, dev.NO_DIFFERENCE)
        assert v["verdict"] != dev.BETTER or (v["ci_high"] < 0 and v["relative_improvement"] >= 0.05)
    assert run["data"]["queue_features"] is False and run["data"]["sealed_years_read"] is False


def test_the_shared_layer_changes_only_the_range_not_the_median_and_c1_as_is_is_the_width_reference(run):
    for k in ("B0", "C1_asis", "C1", "C2", "C3", "C4"):
        assert run["metrics"][k]["width"]["mean"] > 0
    assert run["metrics"]["C1_asis"]["width"]["mean_ratio_vs_c1_as_is"] == pytest.approx(1.0)
    assert run["design"]["frozen_r"] == 0.6547


def test_every_slice_has_an_n_and_small_slices_are_labelled(run):
    for entry in run["metrics"].values():
        for table in (entry["groups"], entry["by_true_wait_band"], entry["extra_slices"]["region"]):
            for row in table:
                assert row["n"] > 0
                assert (row["n"] < 30) == row["note"].startswith("insufficient evidence")


def test_the_decision_in_the_result_is_the_mechanical_one_and_the_criteria_use_the_registered_thresholds(run):
    eligibility = {c: {"better_than_b0": run["table"][c]["vs_B0"]["verdict"] == dev.BETTER,
                       "criteria_met": run["table"][c]["criteria_7_4"]["all_met"]} for c in ("C1", "C3", "C2", "C4")}
    assert run["eligibility"] == eligibility
    again = dev.decide(["B0", "C1", "C3", "C2", "C4"], eligibility, lambda a, b: run["pairwise"][a][b]["verdict"])
    assert again == run["decision"]
    c = run["table"]["C2"]["criteria_7_4"]
    assert c["worst_group"]["threshold"] == 0.75 and c["marginal_coverage"]["band"] == [0.78, 0.85]
    assert c["units_below_floor"]["threshold"] == 0.10 and c["units_below_floor"]["floor"] == 0.60


def test_the_secondary_offset_replay_reports_mae_with_and_without_offsets_for_every_candidate(run):
    sec = run["secondary_offset_replay"]
    assert "SECONDARY" in sec["label"] and sec["r"] == 0.6547
    assert set(sec["table"]) == {"B0", "C1", "C2", "C3", "C4"}
    for s in sec["table"].values():
        assert s["paired_with_vs_without"]["verdict"] in (dev.BETTER, dev.WORSE, dev.NO_DIFFERENCE)
        assert s["mae_with_offsets"]["n_rows"] == s["mae_without_offsets"]["n_rows"]
        assert s["aci"]["bound_hits"] >= 0


def test_the_readme_is_rendered_from_the_json_files_with_the_labels_limits_and_decisions(run, settings, tmp_path, monkeypatch):
    from helpers import make_synthetic_frame

    from opd.config import load_config

    cfg = load_config()
    cfg["model"]["hgb"].update({"max_iter": 20, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15, "l2_regularization": 1.0})
    cfg["features"]["use_calendar"] = False
    s = copy.deepcopy(settings)
    s["candidates"]["by_dataset"]["clinic_synth_v2"]["hgb"].update(SMALL)
    s["synth"]["bootstrap"]["resamples"] = 100
    synth = dev.run_synth(make_synthetic_frame(n=1500, months=10), cfg, s)
    out = tmp_path / "dev"
    out.mkdir()
    dev.write_detail(out, "nhamcs", run)
    dev.write_detail(out, "synth_v2", synth)
    frozen_r = {"r": 0.6547, "file": "results/v4/shrinkage_r.json", "sha256": "0" * 64, "ledger_time_utc": "x"}
    fake_root = tmp_path / "proj"                                  # a tiny fake protocol document, independent of the real one
    (fake_root / "docs").mkdir(parents=True)
    (fake_root / dev.PROTOCOL_REL).write_text("tiny fake V4 protocol for the tests" + "\n", encoding="utf-8")
    monkeypatch.setattr(dev, "PROTOCOL_SHA256", ledger.file_sha256(fake_root / dev.PROTOCOL_REL))
    results = dev.build_results(fake_root, out, s, frozen_r)
    nn_path = out / dev.RESULTS
    nn_path.write_text(json.dumps(results), encoding="utf-8")
    text = dev.render_from_disk(out)
    assert dev.LABEL_NHAMCS in text and dev.LABEL_SYNTH in text
    assert "no queue feature exists on NHAMCS" in text and "Months 11-12 were not read" in text
    assert results["decision"]["nhamcs"]["outcome"] in text and results["decision"]["synth_v2"]["outcome"] in text
    assert "nan" not in text.lower().replace("insufficient", "") or "nan" in "".join(results["limits"]).lower()
    assert "SECONDARY" in text and "BETTER needs the CI entirely below zero" in text
    assert results["protocol"]["sha256"] == dev.PROTOCOL_SHA256
    assert results["datasets"]["nhamcs"]["detail_sha256"] == dev.sha256_file(out / dev.DETAIL["nhamcs"])
    for key in ("nhamcs", "synth_v2"):                       # the number in the README is the number in the JSON
        row = results["datasets"][key]["table"]["C3"]
        assert f"{row['mae_minutes']['mean']:.2f}" in text


@pytest.mark.skipif(not nhamcs.available(2019), reason="NHAMCS 2019 files are not on this machine")
def test_the_real_2019_file_loads_through_the_development_guard():
    frame = nhamcs.load_visits(year=2019, stage="development")
    assert frame["hospital"].nunique() == 195 and (frame["wait_min"] >= 0).all()
