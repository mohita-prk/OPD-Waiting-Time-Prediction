"""V4 S5b (candidate comparison on DEVELOPMENT data and the selection freeze): decision rule, verdicts, guards, freeze event and the
synth_v2 window logic, all on tiny hand-made frames. Real-file tests are skipped when the data is absent."""

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from helpers import make_synthetic_frame

from opd.cli import nhamcs_native as nn
from opd.cli import v4_dev as dev
from opd.config import load_config, project_root
from opd.evaluation import datasets, ledger
from opd.evaluation import significance as sig
from opd.evaluation.backtest import ProtocolError, decision_backtest, month_windows, prepare_frame

ORDER = ["B0", "C1", "C3", "C2", "C4"]
SMALL = {"max_iter": 30, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15, "l2_regularization": 1.0}


def elig(**kw):
    base = {c: {"better_than_b0": False, "criteria_met": False} for c in ORDER[1:]}
    for name, (a, b) in kw.items():
        base[name] = {"better_than_b0": a, "criteria_met": b}
    return base


def never(a, b):
    raise AssertionError("no pairwise verdict is needed")


# ------------------------------------------------------------------------------------------------- the decision rule
def test_nobody_eligible_means_b0_and_no_candidate_adopted():
    d = dev.decide(ORDER, elig(), never)
    assert d["chosen"] == "B0" and d["adopted"] is False and d["outcome"] == "no candidate adopted" and d["eligible"] == []
    assert any("no candidate adopted" in t for t in d["reasoning"])


def test_better_without_the_calibration_criteria_or_criteria_without_better_is_not_eligible():
    d = dev.decide(ORDER, elig(C1=(True, False), C3=(False, True), C2=(False, False)), never)
    assert d["outcome"] == "no candidate adopted" and d["chosen"] == "B0"


def test_the_simplest_eligible_is_chosen_in_the_order_b0_c1_c3_c2_c4():
    d = dev.decide(ORDER, elig(C2=(True, True), C3=(True, True)), lambda a, b: dev.NO_DIFFERENCE)
    assert d["eligible"] == ["C3", "C2"] and d["chosen"] == "C3" and d["adopted"] is True      # C3 is simpler than C2
    d = dev.decide(ORDER, elig(C4=(True, True)), never)
    assert d["chosen"] == "C4" and d["steps"] == []
    d = dev.decide(ORDER, elig(C1=(True, True), C4=(True, True)), lambda a, b: dev.WORSE)
    assert d["chosen"] == "C1"


def test_a_more_complex_eligible_candidate_replaces_the_choice_only_when_it_is_better_than_it():
    seen = []

    def pairwise(a, b):
        seen.append((a, b))
        return dev.BETTER if (a, b) == ("C2", "C3") else dev.NO_DIFFERENCE

    d = dev.decide(ORDER, elig(C3=(True, True), C2=(True, True), C4=(True, True)), pairwise)
    assert seen == [("C2", "C3"), ("C4", "C2")] and d["chosen"] == "C2"       # C4 is then judged against the new choice C2
    d = dev.decide(ORDER, elig(C3=(True, True), C2=(True, True)), lambda a, b: dev.WORSE)
    assert d["chosen"] == "C3" and d["steps"][0]["verdict_challenger_vs_choice"] == dev.WORSE


def test_eligibility_is_taken_from_the_table_by_the_verdict_and_all_three_criteria():
    table = {"B0": {}, "C1": {"vs_B0": {"verdict": dev.BETTER}, "criteria_7_4": {"all_met": True}},
             "C3": {"vs_B0": {"verdict": dev.NO_DIFFERENCE}, "criteria_7_4": {"all_met": True}}}
    assert dev.eligibility_from(table) == {"C1": {"better_than_b0": True, "criteria_met": True},
                                           "C3": {"better_than_b0": False, "criteria_met": True}}


# ------------------------------------------------------------------------------------------------- criteria and verdicts
@pytest.fixture(scope="module")
def settings():
    s = copy.deepcopy(dev.load_settings())
    s["candidates"]["by_dataset"]["clinic_synth_v2"]["hgb"].update(SMALL)
    s["synth"]["bootstrap"]["resamples"] = 200
    return s


def test_the_three_criteria_of_7_4_each_decide_and_all_must_hold(settings):
    good = dev.criteria_74({"slice": "1", "n": 500, "coverage": 0.75}, 0.78, 0.10, 90, settings, "triage group", "hospital")
    assert good["all_met"] and good["verdict"] == "MET"                                    # the thresholds are inclusive
    for worst, marginal, share, failed in (({"slice": "1", "n": 500, "coverage": 0.7499}, 0.80, 0.05, "worst_group"),
                                           ({"slice": "1", "n": 500, "coverage": 0.80}, 0.775, 0.05, "marginal_coverage"),
                                           ({"slice": "1", "n": 500, "coverage": 0.80}, 0.851, 0.05, "marginal_coverage"),
                                           ({"slice": "1", "n": 500, "coverage": 0.80}, 0.80, 0.1001, "units_below_floor"),
                                           (None, 0.80, 0.05, "worst_group")):
        c = dev.criteria_74(worst, marginal, share, 90, settings, "triage group", "hospital")
        assert not c["all_met"] and not c[failed]["met"] and c["verdict"] == "NOT MET (1 of 3)"


def test_a_verdict_is_better_only_with_the_ci_below_zero_and_a_five_percent_gain():
    y = np.full(40, 100.0)
    hospitals = np.repeat(np.arange(8), 5)
    boot = nn.ClusterBootstrap(hospitals, 500, 1)
    better = nn.compare(y - 10.0, y - 30.0, y, boot, 0.05)                    # error 10 vs 30: a clear gain
    assert better["verdict"] == dev.BETTER and better["relative_improvement"] > 0.05
    assert nn.compare(y - 30.0, y - 10.0, y, boot, 0.05)["verdict"] == dev.WORSE
    assert nn.compare(y - 10.0, y - 10.0, y, boot, 0.05)["verdict"] == dev.NO_DIFFERENCE
    small = nn.compare(y - 29.0, y - 30.0, y, boot, 0.05)                      # CI below zero but a 3% gain: not BETTER
    assert small["ci_high"] < 0 and small["relative_improvement"] < 0.05 and small["verdict"] == dev.NO_DIFFERENCE
    assert sig.verdict(-3.0, -1.0, 0.049, 0.05) == dev.NO_DIFFERENCE and sig.verdict(-3.0, 0.1, 0.5, 0.05) == dev.NO_DIFFERENCE


def test_the_day_block_bootstrap_has_the_mean_interface_and_is_paired_by_the_seed():
    dates = np.repeat(pd.date_range("2024-04-01", periods=30), 4)
    boot = dev.DayBoot(dates, 3, 300, 20261128)
    v = np.arange(120, dtype=float)
    a, b = boot.mean(v), boot.mean(v)
    assert a == b and a["ci_low"] <= a["mean"] <= a["ci_high"] and a["n_rows"] == 120


# --------------------------------------------------------------------------------------------------------------- guards
def test_final_synth_months_and_other_months_are_refused_before_any_read(settings):
    assert dev.development_months(settings) == list(range(1, 11))
    assert dev.require_development_months([4, 5, 10], settings) == [4, 5, 10]
    for bad in ([11], [12], [4, 11], [0], [13]):
        with pytest.raises(dev.Refused) as refused:
            dev.require_development_months(bad, settings)
        assert refused.value.code == 2


def test_the_dataset_guard_refuses_synth_v2_final_months_in_development():
    for months in ([11], [12], [10, 11]):
        with pytest.raises(ledger.FinalAccessError):
            datasets.load_dataset("synthetic_v2", stage="development", months=months)


def test_decision_backtest_refuses_to_read_month_11():
    frame = make_synthetic_frame(n=300, months=10)
    cfg = load_config()
    cfg["evaluation"].update({"final_test_month": 11, "select_until_month": 10})
    with pytest.raises(ProtocolError):
        decision_backtest({}, frame, cfg, first_month=10, last_month=11)


def test_main_refuses_sealed_nhamcs_years_with_exit_2():
    for year in ("2020", "2021", "2022"):
        assert dev.main(["--year", year]) == 2


def test_config_values_come_from_config_v4_only_and_the_source_names_no_other_config_file():
    s = dev.load_settings()
    root = project_root()
    cand = yaml.safe_load((root / "config/v4/candidates.yaml").read_text(encoding="utf-8"))
    ev = yaml.safe_load((root / "config/v4/evaluation.yaml").read_text(encoding="utf-8"))
    assert s["candidates"] == cand and s["synth"] == ev["synth_v2"] and s["order"] == cand["complexity_order"]
    assert s["synth"]["development_test_windows"] == [4, 5, 6, 7, 8, 9, 10]
    source = Path(dev.__file__).read_text(encoding="utf-8")
    assert set(re.findall(r"config/[A-Za-z0-9_./*]+\.yaml", source)) <= {
        "config/v4/evaluation.yaml", "config/v4/candidates.yaml", "config/v4/serving.yaml", "config/v4/data.yaml", "config/v4/*.yaml",
        "config/nhamcs_native.yaml"}


# ---------------------------------------------------------------------------------------------------- synth_v2 windows
def tiny_cfg():
    cfg = load_config()
    cfg["model"]["hgb"].update(SMALL)
    cfg["features"]["use_calendar"] = False
    cfg["evaluation"].update({"first_test_month": 4, "last_test_month": 10, "select_until_month": 10, "final_test_month": 11})
    return cfg


def test_windows_train_before_m_minus_1_calibrate_on_m_minus_1_and_test_on_m(settings):
    frame = prepare_frame(make_synthetic_frame(n=1500, months=10))
    windows = month_windows(frame, 4, 10)
    assert [w.name[-2:] for w in windows] == ["04", "05", "06", "07", "08", "09", "10"]
    for w in windows:
        m = int(w.name[-2:])
        assert set(frame.loc[w.train, "_month"]) <= set(range(1, m - 1)) and frame.loc[w.train, "_month"].max() < m - 1
        assert set(frame.loc[w.calibration, "_month"]) == {m - 1} and set(frame.loc[w.test, "_month"]) == {m}


@pytest.fixture(scope="module")
def synth_run(settings):
    frame = make_synthetic_frame(n=1500, months=10)
    return dev.run_synth(frame, tiny_cfg(), settings)


def test_the_synth_run_scores_windows_4_to_10_only_and_never_touches_months_11_12(synth_run, settings):
    assert synth_run["data"]["test_months"] == [4, 5, 6, 7, 8, 9, 10] and synth_run["data"]["months_11_12_touched"] is False
    assert synth_run["data"]["windows"][-1].endswith("-10") and len(synth_run["data"]["windows"]) == 7
    assert synth_run["wait_range_check"]["n_outside"] == 0


def test_the_synth_run_handles_a_final_month_in_the_frame_by_refusing_it(settings):
    frame = make_synthetic_frame(n=1500, months=12)
    assert pd.to_datetime(frame["date"]).dt.month.max() >= 11
    with pytest.raises(dev.Refused) as refused:
        dev.run_synth(frame, tiny_cfg(), settings)
    assert refused.value.code == 2
    bad = copy.deepcopy(settings)
    bad["synth"]["development_test_windows"] = [4, 5, 11]
    with pytest.raises(dev.Refused):
        dev.run_synth(make_synthetic_frame(n=1500, months=10), tiny_cfg(), bad)


def test_the_synth_table_has_every_candidate_on_identical_rows_and_a_mechanical_decision(synth_run):
    assert set(synth_run["table"]) == {"B0", "C1_asis", "C1", "C2", "C3", "C4", "PHYSICS"}
    n = {k: synth_run["metrics"][k]["mae_minutes"]["n_rows"] for k in synth_run["table"]}
    assert len(set(n.values())) == 1 and n["B0"] == synth_run["data"]["n_test_rows"]
    assert synth_run["table"]["PHYSICS"]["vs_B0"]["verdict"] in (dev.BETTER, dev.WORSE, dev.NO_DIFFERENCE)
    assert "marginal" not in synth_run["table"]["PHYSICS"]                                   # point estimate only
    again = dev.decide(ORDER, synth_run["eligibility"], lambda a, b: synth_run["pairwise"][a][b]["verdict"])
    assert again == synth_run["decision"] and synth_run["decision"]["outcome"] in {"no candidate adopted", *{f"{c} adopted" for c in ORDER[1:]}}
    assert set(synth_run["secondary_aci_table"]) == {"B0", "C1", "C2", "C3", "C4"}
    sens = synth_run["block_sensitivity_vs_B0"]["C2"]
    assert set(sens["runs"]) == {"1", "3", "7"} and sens["statement"].startswith("verdict")
    assert "SYNTHETIC" in synth_run["label"] and synth_run["data"]["queue_features"] is True


def test_the_synth_unit_and_group_partitions_are_the_same_nine_cells(synth_run):
    m = synth_run["metrics"]["C3"]
    assert m["units"]["n_hospitals"] == 9 and len(m["groups"]) == 9
    assert sum(g["n"] for g in m["groups"]) == synth_run["data"]["n_test_rows"]


def test_the_aci_arm_learns_after_the_feedback_delay_and_stays_inside_its_bounds(settings):
    cfg = tiny_cfg()
    ctx = dev.SynthContext(cfg, settings)
    frame = prepare_frame(make_synthetic_frame(n=900, months=6))
    train, cal, test = (frame[frame["_month"] < 4], frame[frame["_month"] == 4], frame[frame["_month"] == 5])
    cand = dev.SynthAciCandidate("B0", ctx, "B0_aci")
    cand.fit(train, cal)
    out = cand.predict_with_feedback(test.drop(columns=["wait_min"]), test["wait_min"])
    assert len(out) == len(test) and (out["p90"] >= out["p10"]).all()
    assert ctx.aci_log["B0_aci"]["0"] >= 0


# -------------------------------------------------------------------------------------------------------------- freeze
FAKE_PROTOCOL = "tiny fake V4 protocol document for the tests (independent of the real protocol file and its amendments)" + "\n"


def make_root(tmp_path: Path, decision: dict, monkeypatch) -> Path:
    root = tmp_path / "proj"
    (root / "docs").mkdir(parents=True)
    (root / dev.PROTOCOL_REL).write_text(FAKE_PROTOCOL, encoding="utf-8")
    monkeypatch.setattr(dev, "PROTOCOL_SHA256", ledger.file_sha256(root / dev.PROTOCOL_REL))
    (root / "config" / "v4").mkdir(parents=True)
    (root / "config" / "v4" / "evaluation.yaml").write_text("a: 1\n", encoding="utf-8")
    (root / "src" / "opd" / "models").mkdir(parents=True)
    (root / "src" / "opd" / "models" / "m.py").write_text("x = 1\n", encoding="utf-8")
    out = root / dev.OUT_DIR
    out.mkdir(parents=True)
    results = {"decision": decision, "frozen_r": {"sha256": "r" * 64},
               "settings": {"synth": copy.deepcopy(dev.load_settings()["synth"])}}
    (out / dev.RESULTS).write_text(json.dumps(results), encoding="utf-8")
    (out / dev.README).write_text("readme", encoding="utf-8")
    for name in dev.DETAIL.values():
        (out / name).write_text("{}", encoding="utf-8")
    ledger.append("protocol_registered", sha256_of_protocol="p" * 64, root=root)
    ledger.append("protocol_registered_v4", sha256_of_protocol=ledger.file_sha256(root / dev.PROTOCOL_REL), root=root)
    return root


DECISION = {"nhamcs": {"chosen": "B0", "adopted": False, "outcome": "no candidate adopted"},
            "synth_v2": {"chosen": "C3", "adopted": True, "outcome": "C3 adopted"}}


def test_the_freeze_event_has_the_v4_contents_and_keeps_the_old_entries_as_a_byte_identical_prefix(tmp_path, monkeypatch):
    root = make_root(tmp_path, DECISION, monkeypatch)
    before = ledger.ledger_path(root).read_bytes()
    out = dev.freeze_in_ledger(root, root / dev.OUT_DIR)
    after = ledger.ledger_path(root).read_bytes()
    assert out["old_entries_byte_identical_prefix"] is True and after.startswith(before[: before.rindex(b"]")].rstrip())
    assert out["entries_after"] == out["entries_before"] + 1
    entry = ledger.read(root)[-1]
    assert entry["event"] == "selection_frozen" and entry["sha256_of_protocol"] == dev.PROTOCOL_SHA256
    assert entry["sha256_frozen_tree"] == ledger.tree_sha256(root) and entry["months_read"] == list(range(1, 11))
    facts = json.loads(entry["reason"].split(": ", 1)[1])
    assert facts["chosen"]["nhamcs"]["candidate"] == "B0" and facts["chosen"]["nhamcs"]["outcome"] == "no candidate adopted"
    assert facts["chosen"]["synth_v2"]["candidate"] == "C3"
    assert facts["dev_results_sha256"] == dev.sha256_file(root / dev.OUT_DIR / dev.RESULTS)
    assert facts["frozen_tree_sha256"] == entry["sha256_frozen_tree"] and facts["protocol_sha256"] == dev.PROTOCOL_SHA256
    assert "NHAMCS 2019 development (REAL)" in facts["datasets"]["nhamcs"] and "SYNTHETIC" in facts["datasets"]["synth_v2"]


def test_a_second_freeze_is_refused_and_a_frozen_file_edit_is_seen_by_the_final_stage_check(tmp_path, monkeypatch):
    root = make_root(tmp_path, DECISION, monkeypatch)
    dev.freeze_in_ledger(root, root / dev.OUT_DIR)
    with pytest.raises(dev.Refused) as refused:
        dev.freeze_in_ledger(root, root / dev.OUT_DIR)
    assert refused.value.code == 5
    frozen = [e for e in ledger.read(root) if e["event"] == "selection_frozen"]
    assert ledger.tree_sha256(root) == frozen[-1]["sha256_frozen_tree"]                  # what final_test.py checks
    (root / "src" / "opd" / "models" / "m.py").write_text("x = 2\n", encoding="utf-8")
    assert ledger.tree_sha256(root) != frozen[-1]["sha256_frozen_tree"]                  # a later edit makes the final stage refuse


def test_the_freeze_refuses_a_changed_protocol_and_missing_results(tmp_path, monkeypatch):
    root = make_root(tmp_path, DECISION, monkeypatch)
    (root / dev.PROTOCOL_REL).write_text("changed", encoding="utf-8")
    with pytest.raises(dev.Refused) as refused:
        dev.freeze_in_ledger(root, root / dev.OUT_DIR)
    assert refused.value.code == 7
    root2 = make_root(tmp_path / "b", DECISION, monkeypatch)
    (root2 / dev.OUT_DIR / dev.RESULTS).unlink()
    with pytest.raises(dev.Refused) as refused:
        dev.freeze_in_ledger(root2, root2 / dev.OUT_DIR)
    assert refused.value.code == 2


def test_a_result_file_is_never_overwritten(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    dev.write_detail(out, "nhamcs", {"a": 1})
    with pytest.raises(dev.Refused) as refused:
        dev.write_detail(out, "nhamcs", {"a": 2})
    assert refused.value.code == 5 and json.loads((out / dev.DETAIL["nhamcs"]).read_text())["a"] == 1


def test_the_real_synth_v2_development_view_has_months_1_to_10_only(settings):
    if not (project_root() / "data" / "synth_v2" / "synthetic_v2_clean.csv").is_file():
        pytest.skip("synth_v2 data is not on this machine")
    frame, _ = dev.load_synth_development(settings, project_root())
    months = pd.to_datetime(frame["date"]).dt.month
    assert months.min() == 1 and months.max() == 10 and (frame["wait_min"].between(0, 1440)).all()
