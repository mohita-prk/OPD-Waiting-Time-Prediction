"""Selection rule 2.5 and the final-test refusals (Mohita). Small data; never the project's final months."""

import json

import numpy as np
import pandas as pd
import pytest
from helpers import linear_frame

from opd.cli import final_test, select
from opd.config import load_config
from opd.evaluation import ledger

SMALL = {"max_iter": 40, "learning_rate": 0.1, "max_leaf_nodes": 4, "min_samples_leaf": 15, "l2_regularization": 1.0}


@pytest.fixture(scope="module")
def cfg():
    config = load_config()
    config["model"]["hgb"].update(SMALL)
    config["features"]["use_calendar"] = False
    config["evaluation"]["bootstrap"] = {"block_days": 3, "reps": 300, "seed": 1}
    config["evaluation"]["aci_gammas"] = [0, 0.05]
    config["evaluation"].update({"first_test_month": 4, "last_test_month": 8, "select_until_month": 7, "final_test_month": 8})
    config["legacy"]["random_forest"]["n_estimators"] = 20
    return config


def windows(coverages: dict[str, list[float]]) -> pd.DataFrame:
    return pd.DataFrame([{"candidate": n, "window": f"2026-0{4 + i}", "coverage": c}
                         for n, cs in coverages.items() for i, c in enumerate(cs)])


def test_rule_2_5_picks_the_smallest_worst_coverage_gap_then_the_lower_mae():
    table = windows({"v2_g0": [0.80, 0.63], "v2_g0.05": [0.80, 0.76],
                     "refit_g0": [0.78, 0.74], "refit_g0.05": [0.79, 0.80]})
    pooled = {"v2_g0": {"mae": 6.0}, "v2_g0.05": {"mae": 6.2}, "refit_g0": {"mae": 5.0}, "refit_g0.05": {"mae": 5.4}}
    choice = select.choose(table, pooled, [0, 0.05])
    assert choice["per_recipe"]["v2"]["gamma"] == 0.05 and choice["per_recipe"]["refit"]["gamma"] == 0.05
    assert (choice["recipe"], choice["gamma"]) == ("refit", 0.05)        # refit_g0.05 has the lower MAE of the two picks


def test_ties_within_one_point_go_to_the_smaller_step():
    table = windows({"v2_g0": [0.79], "v2_g0.05": [0.80], "refit_g0": [0.79], "refit_g0.05": [0.80]})
    pooled = {n: {"mae": 5.0} for n in ("v2_g0", "v2_g0.05", "refit_g0", "refit_g0.05")}
    assert select.choose(table, pooled, [0, 0.05])["per_recipe"]["v2"]["gamma"] == 0        # gap 0.01 vs 0.00: a tie


def test_selection_only_reads_decision_months_and_returns_the_gate(cfg):
    result = select.run_selection(cfg, linear_frame(n=1000, seed=4, months=8))
    assert result["months"] == ["2026-04", "2026-05", "2026-06", "2026-07"]
    assert {"v2_g0", "refit_g0.05", "hgb", "prev_month_wing_mean", "train_median", "ridge_scaled"} <= set(result["per_candidate"])
    assert result["deployed"]["name"] in (result["chosen"]["name"], "v2_g0")
    assert result["gate"]["significance"]["verdict"] in ("BETTER", "WORSE", "NO DETECTABLE DIFFERENCE")


# ---------------------------------------------------------------------------------------- final test
@pytest.fixture()
def frozen_root(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "x.yaml").write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "EVALUATION_PROTOCOL.md").write_text("protocol", encoding="utf-8")
    return tmp_path


SELECTION = {"deployed": {"name": "v2_g0", "recipe": "v2", "gamma": 0.0}, "last_select_month_coverage": 0.8}


def freeze(root):
    ledger.append("selection_frozen", sha256_of_protocol="p" * 64, sha256_frozen_tree=ledger.tree_sha256(root), root=root)


def test_final_test_refuses_without_a_frozen_selection(cfg, frozen_root):
    with pytest.raises(final_test.FinalTestRefused) as refused:
        final_test.run_final_test(cfg, linear_frame(n=500, seed=1), [8], SELECTION, frozen_root / "out", root=frozen_root)
    assert refused.value.code == 2


def test_final_test_refuses_when_anything_changed_after_the_freeze(cfg, frozen_root):
    freeze(frozen_root)
    (frozen_root / "config" / "x.yaml").write_text("a: 2\n", encoding="utf-8")
    with pytest.raises(final_test.FinalTestRefused, match="changed since selection_frozen") as refused:
        final_test.run_final_test(cfg, linear_frame(n=500, seed=1), [8], SELECTION, frozen_root / "out", root=frozen_root)
    assert refused.value.code == 2


def test_final_test_runs_once_reads_only_the_final_month_and_refuses_a_second_run(cfg, frozen_root):
    freeze(frozen_root)
    frame = linear_frame(n=1000, seed=2, months=8)
    result = final_test.run_final_test(cfg, frame, [8], SELECTION, frozen_root / "out", root=frozen_root)
    assert {"criteria", "verdicts", "slices", "sensitivity", "models"} <= set(result)
    assert result["models"]["champion"]["n"] == int((pd.to_datetime(frame["date"]).dt.month == 8).sum())
    assert (frozen_root / "out" / "final_test.md").read_text(encoding="utf-8").startswith("# Final test")
    events = [e["event"] for e in ledger.read(frozen_root)]
    assert events == ["selection_frozen", "final_test_run"] and ledger.read(frozen_root)[-1]["months_read"] == [8]

    with pytest.raises(final_test.FinalTestRefused, match="already read") as second:
        final_test.run_final_test(cfg, frame, [8], SELECTION, frozen_root / "out", root=frozen_root)
    assert second.value.code == 3

    final_test.run_final_test(cfg, frame, [8], SELECTION, frozen_root / "out", root=frozen_root, rerun_reason="demo rerun")
    assert ledger.read(frozen_root)[-1]["reason"] == "real: demo rerun"      # the override is logged


def test_small_slices_are_labelled_insufficient_evidence_and_the_criteria_are_judged(cfg, frozen_root):
    freeze(frozen_root)
    result = final_test.run_final_test(cfg, linear_frame(n=800, seed=3, months=8), [8], SELECTION, frozen_root / "out", root=frozen_root)
    assert all(s["note"] for s in result["slices"]["wing"] + result["slices"]["department"] if s["n"] < 30)
    assert set(result["criteria"]) == {"a_not_worse_than_hgb", "b_better_than_previous_month_wing_mean",
                                       "c_coverage_in_band_and_last_select_month_ok", "d_no_wing_below_floor"}
    assert all(isinstance(c["pass"], bool) for c in result["criteria"].values())
    json.dumps(result, default=float)                                         # serialisable
    assert np.isfinite(result["models"]["champion"]["mae"])
