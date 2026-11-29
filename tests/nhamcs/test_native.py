"""Native-schema NHAMCS evaluation (REAL DATA, US EDs). Unit tests use a tiny hand-made frame and need no CDC files;
the last block uses the real file and is skipped when it is not on this machine."""

import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from opd.cli import nhamcs_native as nn
from opd.config import project_root
from opd.data import nhamcs

# --------------------------------------------------------------------------------------------------- tiny test data


def tiny_frame(n_hospitals: int = 32, rows: int = 24, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for h in range(n_hospitals):
        triage = rng.choice([1.0, 2.0, 3.0, 4.0, 5.0, np.nan], size=rows)
        effect = rng.normal(0, 0.6)
        wait = np.exp(2.3 + effect - 0.15 * np.nan_to_num(triage, nan=3) + rng.normal(0, 0.9, rows)).round().astype(int)
        parts.append(pd.DataFrame({
            "hospital": 1000 + h, "region": h % 4 + 1, "metro": h % 2 + 1, "month": h % 12 + 1,
            "weekday": rng.integers(1, 8, rows), "arrival_hour": rng.integers(0, 24, rows),
            "age": rng.integers(0, 90, rows), "sex": rng.integers(1, 3, rows),
            "ambulance": rng.choice([1.0, 2.0, np.nan], size=rows), "triage": triage,
            "injury": rng.choice([1.0, 2.0, np.nan], size=rows), "weight": 1.0, "wait_min": wait}))
    frame = pd.concat(parts, ignore_index=True)
    frame["hospital"] = frame["hospital"].astype("Int64")
    frame.insert(0, "record_id", [f"T{i:05d}" for i in range(len(frame))])
    return frame


@pytest.fixture(scope="module")
def frame():
    return tiny_frame()


def small_cfg(root=None) -> dict:
    cfg = nn.load_cfg(project_root())
    cfg = copy.deepcopy(cfg)
    cfg["cv"]["n_splits"] = 3
    cfg["models"]["hgb"].update({"max_iter": 15, "min_samples_leaf": 5, "max_leaf_nodes": 5})
    cfg["evaluation"]["bootstrap"]["reps"] = 200
    return cfg


def make_root(tmp_path, cfg: dict):
    """A tiny project root holding a protocol, its registered hash, a data.yaml and the files the freeze hashes."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "config").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "docs" / "P.md").write_text("protocol text", encoding="utf-8")
    (tmp_path / "config" / "data.yaml").write_text("cleaning:\n  target_typo_threshold: 200\n  target_typo_divisor: 10\n", encoding="utf-8")
    (tmp_path / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    cfg["paths"].update({"protocol": "docs/P.md", "out_dir": "out", "frozen_sources": ["src/code.py", "config/data.yaml"]})
    out = tmp_path / "out"
    out.mkdir()
    (out / "protocol_hash.json").write_text(json.dumps({"sha256": hashlib.sha256(b"protocol text").hexdigest()}), encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------------------------------- hospital-level split


def test_split_is_by_hospital_deterministic_and_stratified(frame):
    kept, held = nn.split_hospitals(frame, 0.2, 20261128)
    assert not set(kept) & set(held)
    assert set(kept) | set(held) == set(frame["hospital"].astype(int))
    again = nn.split_hospitals(frame, 0.2, 20261128)
    assert np.array_equal(kept, again[0]) and np.array_equal(held, again[1])
    assert not np.array_equal(held, nn.split_hospitals(frame, 0.2, 1)[1])
    per_region = frame.drop_duplicates("hospital").groupby("region")["hospital"].apply(lambda s: set(s.astype(int)))
    for _, ids in per_region.items():
        assert len(ids & set(held)) == round(0.2 * len(ids))               # 8 hospitals per region -> 2 held in each


def test_split_never_puts_one_hospitals_visits_in_both_parts(frame):
    dev, final, dev_ids, final_ids = nn._prepare(small_cfg(), frame)
    assert not set(dev["hospital"].astype(int)) & set(final["hospital"].astype(int))
    assert len(dev) + len(final) == len(frame) and len(final_ids) > 0
    assert nn.split_summary(frame, dev, final, dev_ids, final_ids)["overlap"] == 0


def test_a_region_with_one_hospital_holds_none():
    small = pd.DataFrame({"hospital": [1, 1, 2, 3, 3], "region": [1, 1, 2, 2, 2]})
    kept, held = nn.split_hospitals(small, 0.2, 5)
    assert len(held) == 0 and sorted(kept) == [1, 2, 3]


# ------------------------------------------------------------------------------------------------ cluster bootstrap


def test_cluster_bootstrap_resamples_whole_hospitals():
    values = np.array([0.0] * 5 + [10.0] * 5)
    groups = np.array([1] * 5 + [2] * 5)
    out = nn.cluster_bootstrap(values, groups, reps=2000, seed=3)
    assert out["mean"] == 5.0 and out["n_hospitals"] == 2 and out["n_rows"] == 10
    assert out["ci_low"] == 0.0 and out["ci_high"] == 10.0                  # two hospitals: a resample is all-0, mixed or all-10


def test_cluster_bootstrap_is_deterministic_and_wider_than_naive_for_clustered_values():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 25)
    values = np.repeat(rng.normal(0, 1, 40), 25) + rng.normal(0, 0.1, 1000)  # nearly all variance between hospitals
    a = nn.cluster_bootstrap(values, groups, reps=1000, seed=11)
    assert a == nn.cluster_bootstrap(values, groups, reps=1000, seed=11)
    naive = 1.96 * values.std() / np.sqrt(len(values))
    assert (a["ci_high"] - a["ci_low"]) / 2 > 3 * naive                      # ignoring clusters would be badly over-confident
    assert a["ci_low"] < a["mean"] < a["ci_high"]


def test_comparisons_are_paired_and_use_the_protocol_verdicts():
    groups = np.repeat(np.arange(20), 10)
    actual = np.full(200, 30.0)
    boot = nn.ClusterBootstrap(groups, 500, 1)
    good = nn.compare(np.full(200, 28.0), np.full(200, 20.0), actual, boot, 0.05)    # |2| vs |10|
    bad = nn.compare(np.full(200, 20.0), np.full(200, 28.0), actual, boot, 0.05)
    same = nn.compare(np.full(200, 28.0), np.full(200, 28.0), actual, boot, 0.05)
    assert good["verdict"] == "BETTER" and bad["verdict"] == "WORSE" and same["verdict"] == "NO DETECTABLE DIFFERENCE"
    assert good["relative_improvement"] == pytest.approx(0.8) and good["ci_half_width"] == 0.0


# ------------------------------------------------------------------------------------------------------ the verdict


def test_verdict_vocabulary_matches_the_protocol():
    assert nn.verdict(-3.0, -1.0, 0.10, 0.05) == "BETTER"
    assert nn.verdict(-3.0, -1.0, 0.04, 0.05) == "NO DETECTABLE DIFFERENCE"      # CI below zero but gain under 5%
    assert nn.verdict(-3.0, 0.5, 0.20, 0.05) == "NO DETECTABLE DIFFERENCE"       # CI touches zero
    assert nn.verdict(0.2, 3.0, -0.1, 0.05) == "WORSE"
    assert nn.verdict(-1.0, 0.0, 0.5, 0.05) == "NO DETECTABLE DIFFERENCE"        # upper bound exactly 0 is not "entirely below"


def test_select_candidate_prefers_the_simpler_one_within_the_tie():
    order = ["ridge_log", "hgb_point", "hgb_quantile", "hybrid_cqr"]
    assert nn.select_candidate({"ridge_log": 20.0, "hgb_point": 19.95, "hgb_quantile": 25.0, "hybrid_cqr": 21.0}, order, 0.1) == "ridge_log"
    assert nn.select_candidate({"ridge_log": 20.0, "hgb_point": 19.5, "hgb_quantile": 25.0, "hybrid_cqr": 21.0}, order, 0.1) == "hgb_point"


# -------------------------------------------------------------------------------------------------- cleaning-rule count


def test_the_typo_rule_is_counted_and_not_applied():
    wait = pd.Series([5, 15, 100, 201, 300, 650, 1440])
    out = nn.count_long_waits(wait, [200, 600], {"target_typo_threshold": 200, "target_typo_divisor": 10})
    assert out["over"] == {"200": 4, "600": 2} and out["n_valid_waits"] == 7 and out["max_wait_min"] == 1440
    assert out["typo_rule"]["would_alter_visits"] == 4 and out["typo_rule"]["applied"] is False
    assert out["typo_rule"]["share_of_all_waiting_minutes"] == pytest.approx((201 + 300 + 650 + 1440) / wait.sum())


# ------------------------------------------------------------------------------------------------------ the models


def test_fit_predict_returns_every_model_with_the_documented_columns(frame):
    cfg = small_cfg()
    dev, final, *_ = nn._prepare(cfg, frame)
    preds, info = nn.fit_predict(dev, final, cfg)
    assert set(preds) == set(nn.ALL_NAMES)
    for name, p in preds.items():
        assert len(p) == len(final) and p["estimate"].notna().all() and (p["estimate"] >= 0).all(), name
    for name in ("global_median", "median_by_triage", "hgb_quantile", "hybrid_cqr", "hybrid_raw"):
        assert (preds[name]["hi"] >= preds[name]["lo"]).all() and (preds[name]["lo"] >= 0).all(), name
    for name in ("global_mean", "ridge_log", "hgb_point"):
        assert preds[name]["lo"].isna().all()
    assert info["n_calibration_hospitals"] >= 1 and info["n_fit_hospitals"] >= 1
    # CQR only widens or narrows by one margin: the width differs from the raw range by 2 * q_hat unless clipped at 0
    assert not np.allclose(preds["hybrid_cqr"]["lo"], preds["hybrid_raw"]["lo"]) or info["q_hat_min"] == 0


def test_no_hospital_identity_or_weight_is_a_model_input(frame):
    cols = set(nn.make_features(frame).columns)
    assert not cols & {"hospital", "weight", "record_id", "arrival_minute_of_day", "wait_min"}


def test_unseen_triage_level_falls_back_to_the_global_median(frame):
    cfg = small_cfg()
    train = frame[frame["triage"].isin([1.0, 2.0, 3.0])].reset_index(drop=True)
    test = frame.head(5).copy()
    test["triage"] = 5.0
    preds, _ = nn.fit_predict(train, test, cfg)
    assert (preds["median_by_triage"]["estimate"] == preds["global_median"]["estimate"]).all()


# --------------------------------------------------------------------------------------- stages and final refusal


def test_dev_stage_never_reads_the_final_hospitals_and_final_runs_once(frame, tmp_path):
    cfg = small_cfg()
    root = make_root(tmp_path, cfg)
    result = nn.run_dev(cfg, frame, root)
    assert result["split"]["overlap"] == 0 and result["selection"]["selected"] in nn.CANDIDATES
    assert result["cleaning_rule_check"]["typo_rule"]["applied"] is False
    _, final, *_ = nn._prepare(cfg, frame)
    changed = frame.copy()
    changed.loc[changed["hospital"].isin(final["hospital"].unique()), "wait_min"] = 9999   # tamper with the final hospitals
    again = nn.run_dev(cfg, changed, root)
    for name in nn.ALL_NAMES:
        assert again["scores"][name]["mae"]["mean"] == result["scores"][name]["mae"]["mean"]
    nn.write_json(root / "out" / "dev_cv.json", result)

    first = nn.run_final(cfg, frame, root)
    out = root / "out"
    assert (out / "final_test.json").is_file() and (out / "final_test.md").is_file()
    assert first["selected_on_development"] == result["selection"]["selected"]
    assert first["protocol_sha256"] == result["protocol_sha256"] and set(first["source_sha256"]) == {"src/code.py", "config/data.yaml"}
    assert "S1_range_calibration" in first["success_criteria"] and first["split"]["overlap"] == 0

    before = (out / "final_test.json").read_text(encoding="utf-8")
    with pytest.raises(nn.Refused) as refusal:
        nn.run_final(cfg, frame, root)
    assert refusal.value.code == 3
    assert (out / "final_test.json").read_text(encoding="utf-8") == before        # untouched by the refusal

    rerun = nn.run_final(cfg, frame, root, rerun_reason="unit test of the override")
    assert rerun["rerun_reason"] == "unit test of the override"
    assert (out / "final_test.run1.json").read_text(encoding="utf-8") == before   # the first result is archived, not lost
    entries = json.loads((out / "ledger.json").read_text(encoding="utf-8"))
    assert [e["event"] for e in entries] == ["final_test_run", "final_test_run"]


def test_final_refuses_when_the_protocol_or_the_code_changed_or_dev_is_missing(frame, tmp_path):
    cfg = small_cfg()
    root = make_root(tmp_path, cfg)
    with pytest.raises(nn.Refused) as missing:
        nn.run_final(cfg, frame, root)
    assert missing.value.code == 2
    nn.write_json(root / "out" / "dev_cv.json", nn.run_dev(cfg, frame, root))
    (root / "src" / "code.py").write_text("x = 2\n", encoding="utf-8")            # a frozen source changed after dev
    with pytest.raises(nn.Refused) as changed_code:
        nn.run_final(cfg, frame, root)
    assert changed_code.value.code == 2
    (root / "src" / "code.py").write_text("x = 1\n", encoding="utf-8")
    (root / "docs" / "P.md").write_text("edited protocol", encoding="utf-8")      # protocol edited after registration
    with pytest.raises(nn.Refused) as changed_protocol:
        nn.run_final(cfg, frame, root)
    assert changed_protocol.value.code == 2 and not (root / "out" / "final_test.json").exists()


def test_reports_render_from_results(frame, tmp_path):
    cfg = small_cfg()
    root = make_root(tmp_path, cfg)
    dev = nn.run_dev(cfg, frame, root)
    nn.write_json(root / "out" / "dev_cv.json", dev)
    (root / "out" / "protocol_hash.json").write_text(json.dumps({"sha256": dev["protocol_sha256"], "registered_utc": "t"}), encoding="utf-8")
    md = nn.render_md(dev)
    assert "REAL DATA" in md and "## Comparisons" in md and "typo rule" in md
    nn.run_final(cfg, frame, root)
    readme = nn.render_readme(root / "out")
    assert "REAL DATA" in readme and "Does the 80% range stay calibrated" in readme and "typo rule" in readme


# -------------------------------------------------------------------------------------------------- real data (skipped)

real = pytest.mark.skipif(not nhamcs.available(), reason="NHAMCS 2019 files not found (see src/opd/data/nhamcs.py)")


@real
def test_real_split_and_the_assumption_counts():
    visits = nhamcs.load_visits()
    cfg = nn.load_cfg(project_root())
    dev, final, dev_ids, final_ids = nn._prepare(cfg, visits)
    assert len(dev_ids) + len(final_ids) == 195 and len(final_ids) == 39
    assert not set(dev["hospital"].astype(int)) & set(final["hospital"].astype(int))
    assert len(dev) + len(final) == 16_369
    cleaning = nn.yaml.safe_load((project_root() / "config" / "data.yaml").read_text(encoding="utf-8"))["cleaning"]
    counts = nn.count_long_waits(visits[nn.TARGET], cfg["cleaning_rule"]["count_thresholds"], cleaning)
    assert counts["over"] == {"200": 509, "600": 52} and counts["typo_rule"]["applied"] is False
    assert counts["max_wait_min"] == 1440


@real
def test_real_models_run_on_a_small_hospital_split():
    visits = nhamcs.load_visits()
    cfg = copy.deepcopy(nn.load_cfg(project_root()))
    cfg["models"]["hgb"]["max_iter"] = 40
    hospitals = np.sort(visits["hospital"].astype(int).unique())[:60]
    part = visits[visits["hospital"].astype(int).isin(hospitals)].reset_index(drop=True)
    keep, held = nn.split_hospitals(part, 0.25, 1)
    train, test = part[part["hospital"].astype(int).isin(keep)], part[part["hospital"].astype(int).isin(held)]
    preds, _ = nn.fit_predict(train, test, cfg)
    y = test[nn.TARGET].to_numpy(float)
    boot = nn.ClusterBootstrap(test["hospital"].astype(int).to_numpy(), 200, 1)
    rng = nn.score(preds["hybrid_cqr"], y, boot, cfg)["range"]
    assert 0.0 < rng["coverage"] <= 1.0 and rng["mean_width"] > 0
    assert nn.score(preds["median_by_triage"], y, boot, cfg)["mae"]["mean"] > 0


@real
def test_saved_results_are_consistent_if_present():
    out = project_root() / nn.load_cfg(project_root())["paths"]["out_dir"]
    if not (out / "dev_cv.json").is_file() or not (out / "final_test.json").is_file():
        pytest.skip("results not generated yet")
    dev = json.loads((out / "dev_cv.json").read_text(encoding="utf-8"))
    final = json.loads((out / "final_test.json").read_text(encoding="utf-8"))
    assert final["selected_on_development"] == dev["selection"]["selected"]
    assert final["protocol_sha256"] == dev["protocol_sha256"] == json.loads((out / "protocol_hash.json").read_text(encoding="utf-8"))["sha256"]
    assert dev["split"]["final_hospital_ids_sha256"] == final["split"]["final_hospital_ids_sha256"]
