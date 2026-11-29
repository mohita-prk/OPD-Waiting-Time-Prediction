"""Monitoring block: drift bands, segments, performance, champion vs challenger, health, verdict. Hand-checked numbers."""

import json
import math
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from opd.config import load_config
from opd.lab.config import load_lab_config
from opd.lab.generate import generate
from opd.lab.monitor import (
    ChallengerUnavailable,
    build_monitor,
    champion_challenger,
    clean,
    concept_drift,
    data_drift,
    gate_rule,
    health,
    new_wing_mask,
    open_challenger,
    real_frame,
    score_pair,
    score_rows,
    target_drift,
)
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store, online_state, outcomes, prediction_log

CFG = load_config()
LAB = load_lab_config()
FEATURES = CFG["monitoring"]["features"]
BODY = {"patients_ahead": 40, "doctors_on_duty": 4, "arrival_hour": 10, "avg_consult_min": 12.0,
        "lab_tests_pending": 8, "distance_km": 12.4, "department": "General", "wing": "Old Wing"}


# ----------------------------------------------------------------------------------------------------- helpers
def two_point(ones: int, n: int = 100) -> pd.Series:
    """``n`` values: ``ones`` of them 1, the rest 0 (so the PSI against 50/50 is a closed-form number)."""
    return pd.Series([1.0] * ones + [0.0] * (n - ones))


def feature_frame(**overrides: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({name: two_point(50) for name in FEATURES})
    frame["wing"] = ["Old Wing", "Annexe"] * 50
    frame["department"] = ["General", "Orthopaedics"] * 50
    for name, values in overrides.items():
        frame[name] = values
    return frame


def psi_binary(p: float) -> float:
    """PSI of (1-p, p) against (0.5, 0.5): the two-bin closed form the epsilon-padded bins reproduce to ~1e-5."""
    return (p - 0.5) * math.log(p / 0.5) + ((1 - p) - 0.5) * math.log((1 - p) / 0.5)


def error_frame(errors: np.ndarray, department: np.ndarray, n_days: int = 7) -> pd.DataFrame:
    """Rows with actual 50 and the given signed errors; every other attribute cycles so no other split is lopsided."""
    n = len(errors)
    i = np.arange(n)
    point = 50.0 + errors
    return pd.DataFrame({
        "record_id": [f"T{k:04d}" for k in i], "date": pd.Timestamp("2026-01-05") + pd.to_timedelta(i % n_days, unit="D"),
        "wing": np.array(["Old Wing", "Annexe", "New Wing"])[i % 3], "department": department,
        "patients_ahead": 20 + (i % 40), "actual": 50.0, "estimate": point, "p50": point, "p10": point - 20, "p90": point + 20})


def pair_frame(champion_error: float, challenger_error: float) -> pd.DataFrame:
    """20 days x 10 rows; Old Wing rows are over-predicted and Annexe rows under-predicted by the stated amounts; both ranges
    cover 80% of the rows (the 20% they miss are the rows with i % 5 == 0). The challenger has NO headline estimate (NaN)."""
    n = 200
    i = np.arange(n)
    sign = np.where(i % 2 == 0, 1.0, -1.0)
    actual = 50.0 + (i % 5) * 2.0
    miss = i % 5 == 0

    def range_of(point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return actual - 20, np.where(miss, actual - 1, actual + 20)

    champion, challenger = actual + champion_error * sign, actual + challenger_error * sign
    low, high = range_of(champion)
    ch_low, ch_high = range_of(challenger)
    return pd.DataFrame({
        "record_id": [f"P{k:04d}" for k in i], "date": pd.Timestamp("2026-02-01") + pd.to_timedelta(i // 10, unit="D"),
        "wing": np.where(i % 2 == 0, "Old Wing", "Annexe"), "department": np.where((i // 2) % 2 == 0, "General", "Orthopaedics"),
        "patients_ahead": 20 + (i % 40), "actual": actual, "estimate": champion, "p50": champion, "p10": low, "p90": high,
        "ch_estimate": np.nan, "ch_p50": challenger, "ch_p10": ch_low, "ch_p90": ch_high})


def monitor_of(frame: pd.DataFrame, **kwargs) -> dict:
    options = {"reference": None, "history": None, "facts": None, "serving_health": {"ready": True}, "versions": {"champion": "c"}}
    return build_monitor(frame, cfg=CFG, lab_cfg=LAB, **{**options, **kwargs})


# ----------------------------------------------------------------------------------------------------- data drift
def test_psi_of_a_frame_against_itself_is_zero_and_stable():
    frame = feature_frame()
    block = data_drift(frame, frame.copy(), CFG)
    assert block["available"] and block["thresholds"] == {"psi_warn": 0.1, "psi_alert": 0.25, "bins": 10}
    numeric = [row for row in block["features"] if row["kind"] == "numeric"]
    assert len(numeric) == len(FEATURES)
    assert all(row["psi"] == 0 and row["band"] == "stable" and row["status"] == "stable" for row in numeric)
    assert block["max_psi"] == 0 and block["status"] == "stable" and block["psi_alert_features"] == []


def test_psi_values_match_the_closed_form_and_the_bands_follow_the_config():
    """50/50 reference; current 70/30 -> PSI 0.2*ln(1.4) + 0.2*ln(5/3) = 0.16946 (warn); 75/25 -> 0.27465 (alert)."""
    assert psi_binary(0.7) == pytest.approx(0.169460, abs=1e-6) and psi_binary(0.75) == pytest.approx(0.274653, abs=1e-6)
    current = feature_frame(patients_ahead=two_point(70), doctors_on_duty=two_point(75))
    block = data_drift(feature_frame(), current, CFG)
    by_name = {row["feature"]: row for row in block["features"]}
    assert by_name["patients_ahead"]["psi"] == pytest.approx(0.169460, abs=1e-3) and by_name["patients_ahead"]["band"] == "warn"
    assert by_name["doctors_on_duty"]["psi"] == pytest.approx(0.274653, abs=1e-3) and by_name["doctors_on_duty"]["band"] == "alert"
    assert by_name["arrival_hour"]["psi"] == 0 and by_name["arrival_hour"]["band"] == "stable"
    assert block["max_psi_feature"] == "doctors_on_duty" and block["status"] == "alert"
    assert block["psi_alert_features"] == ["doctors_on_duty"] and block["psi_warn_features"] == ["patients_ahead"]


def test_a_shifted_frame_crosses_the_alert_band():
    reference = feature_frame()
    shifted = reference.assign(patients_ahead=reference["patients_ahead"] + 100)
    block = data_drift(reference, shifted, CFG)
    row = next(r for r in block["features"] if r["feature"] == "patients_ahead")
    assert row["psi"] >= CFG["monitoring"]["psi_alert"] and row["band"] == "alert" and block["status"] == "alert"
    assert row["test_flagged"] and "patients_ahead" in block["test_flagged_features"]       # the KS test agrees


def test_data_drift_says_why_when_it_cannot_run():
    assert data_drift(None, feature_frame(), CFG)["status"] == "unavailable"
    few = data_drift(feature_frame(), feature_frame().iloc[:10], CFG)
    assert few["status"] == "insufficient_data" and not few["available"] and "at least 30" in few["reason"]


def test_target_drift_is_the_psi_of_the_wait_distribution():
    block = target_drift(two_point(50), two_point(70), CFG)
    assert block["available"] and block["psi"] == pytest.approx(0.169460, abs=1e-3) and block["status"] == "warn"
    assert target_drift(None, two_point(70), CFG)["available"] is False


# --------------------------------------------------------------------------------------------------- concept drift
def segments_of(frame: pd.DataFrame) -> dict:
    point = frame["estimate"].to_numpy(dtype=float)
    return concept_drift(frame, median_queue=39.5, is_new=new_wing_mask(frame, None, 30), lab_cfg=LAB, point=point)


def test_the_worst_segment_is_reported_even_when_the_overall_mae_looks_fine():
    """180 General rows err 2, 20 Orthopaedics rows err 10: overall MAE = (180*2 + 20*10)/200 = 2.8, Orthopaedics = 10."""
    department = np.where(np.arange(200) % 10 == 0, "Orthopaedics", "General")
    errors = np.where(department == "Orthopaedics", 10.0, 2.0)
    block = segments_of(error_frame(errors, department))
    assert block["overall"]["mae"] == pytest.approx(2.8) and block["overall"]["n"] == 200
    worst = block["worst_segment"]
    assert worst["label"] == "Department: Orthopaedics" and worst["mae"] == pytest.approx(10.0) and worst["n"] == 20
    assert worst["ratio"] == pytest.approx(10 / 2.8) and worst["flagged"] and "Department: Orthopaedics" in block["flagged"]
    assert "Orthopaedics" in block["worst_note"]
    general = next(s for s in block["segments"] if s["name"] == "General")
    assert general["mae"] == pytest.approx(2.0) and general["bias"] == pytest.approx(2.0) and not general["flagged"]


def test_a_segment_is_flagged_only_above_one_and_a_half_times_the_overall_mae():
    """Two equal departments: errors 2 and 6 -> overall 4, line 6.0, so MAE exactly 6 is NOT flagged; errors 2 and 7 -> overall
    4.5, line 6.75, so 7 is flagged."""
    department = np.where(np.arange(200) % 2 == 0, "General", "Orthopaedics")
    edge = segments_of(error_frame(np.where(department == "Orthopaedics", 6.0, 2.0), department))
    assert edge["overall"]["mae"] == 4.0 and edge["flag_ratio"] == 1.5 == LAB["monitor"]["segment_flag_ratio"]
    assert edge["flagged"] == [] and edge["worst_segment"]["label"] == "Department: Orthopaedics"   # worst, but not flagged
    over = segments_of(error_frame(np.where(department == "Orthopaedics", 7.0, 2.0), department))
    assert over["overall"]["mae"] == 4.5 and over["flagged"] == ["Department: Orthopaedics"]


def test_a_segment_with_too_few_rows_is_never_the_worst_or_flagged():
    department = np.where(np.arange(200) < 19, "Orthopaedics", "General")           # 19 rows < segment_min_n (20)
    block = segments_of(error_frame(np.where(department == "Orthopaedics", 40.0, 1.0), department))
    small = next(s for s in block["segments"] if s["name"] == "Orthopaedics")
    assert small["n"] == 19 and small["mae"] == 40.0 and not small["enough"] and not small["flagged"]
    assert block["worst_segment"]["name"] != "Orthopaedics"
    tiny = segments_of(error_frame(np.full(10, 3.0), np.full(10, "General")))         # nothing reaches 20 rows
    assert tiny["worst_segment"] is None and "No segment has 20 or more rows" in tiny["worst_note"] and tiny["flagged"] == []


def test_segment_splits_follow_the_declared_definitions():
    frame = error_frame(np.full(60, 2.0), np.full(60, "General"), n_days=7)
    block = segments_of(frame)
    by_name = {s["name"]: s for s in block["segments"]}
    weekend_days = int(pd.to_datetime(frame["date"]).dt.dayofweek.isin([5, 6]).sum())
    assert by_name["weekend"]["n"] == weekend_days and by_name["weekday"]["n"] == 60 - weekend_days
    assert by_name["small_queue"]["n"] == int((frame["patients_ahead"] <= 39.5).sum())
    assert by_name["small_queue"]["n"] + by_name["large_queue"]["n"] == 60
    assert by_name["new_wing"]["n"] + by_name["known_wing"]["n"] == 60
    # a wing is new for a row until 30 rows of it are dated before the row (strictly): the first day's rows are always new
    mask = new_wing_mask(frame, None, 30)
    assert mask[pd.to_datetime(frame["date"]) == frame["date"].min()].all()
    history = pd.DataFrame({"record_id": [f"H{k}" for k in range(40)], "date": pd.Timestamp("2025-12-01"),
                            "wing": ["Old Wing", "Annexe", "New Wing", "Old Wing"] * 10})
    assert not new_wing_mask(frame, history, 10).any()                               # 10 earlier rows per wing: all known


# ------------------------------------------------------------------------------------- champion vs challenger
def test_a_challenger_only_three_percent_better_is_kept_out():
    """Champion MAE 10, challenger 9.7 (3% lower): the gate needs <= 9.5, so only mae_improvement fails -> keep."""
    out = champion_challenger(pair_frame(10.0, 9.7), CFG, drift=None, versions={"champion": "a", "challenger": "b"}, run_id="r1")
    assert out["decision"] == "keep" and out["champion"]["mae"] == pytest.approx(10.0)
    assert out["challenger"]["mae"] == pytest.approx(9.7) and out["champion"]["coverage"] == pytest.approx(0.8)
    assert out["gate"]["checks"] == {"mae_improvement": False, "no_wing_mae_regression": True,
                                     "no_department_mae_regression": True, "underestimation": True,
                                     "coverage_in_band": True, "mae_ci": True}
    assert out["significance"]["verdict"] == "NO DETECTABLE DIFFERENCE"             # a 3% gain is under the 5% bar
    assert out["significance"]["relative_improvement"] == pytest.approx(0.03) and out["significance"]["delta"] == pytest.approx(-0.3)
    assert out["decision_record"] == {"run_id": "r1", "versions": {"champion": "a", "challenger": "b"},
                                      "rule": out["rule"], "decision": "keep"}


def test_a_clearly_better_challenger_with_an_interval_below_zero_is_promoted():
    """Champion MAE 10, challenger 2: difference -8 on every row, so the interval is [-8, -8] (excludes zero), 80% lower."""
    out = champion_challenger(pair_frame(10.0, 2.0), CFG, drift=None, versions={"champion": "a", "challenger": "b"}, run_id="r2")
    sig = out["significance"]
    assert out["decision"] == "promote" and all(out["gate"]["checks"].values()) and out["gate"]["promote"]
    assert sig["verdict"] == "BETTER" and sig["ci_high"] < 0 and sig["delta"] == pytest.approx(-8.0)
    assert sig["relative_improvement"] == pytest.approx(0.8) and out["decision_record"]["decision"] == "promote"


def test_a_worse_challenger_is_kept_out_and_the_rule_quotes_the_config_thresholds():
    out = champion_challenger(pair_frame(10.0, 12.0), CFG, drift=None, versions={}, run_id=None)
    assert out["decision"] == "keep" and out["significance"]["verdict"] == "WORSE"
    gates, text = CFG["gates"], gate_rule(CFG)["text"]
    assert out["rule"] == text and out["thresholds"]["min_mae_improvement"] == gates["min_mae_improvement"] == 0.05
    for quoted in ("5% lower", "more than 5% worse", "2 percentage points", "between 70% and 90%", "3-day-block", "KEEP the champion"):
        assert quoted in text


def test_retrain_decision_comes_from_the_policy_and_the_runs_live_metrics():
    frame = pair_frame(10.0, 9.7)
    drift = {"status": "alert", "drifted_features": ["patients_ahead"], "alert_features": ["patients_ahead"]}
    flagged = champion_challenger(frame, CFG, drift=drift, versions={}, run_id=None)["retrain"]
    assert flagged["retrain"] and flagged["reasons"] == ["drift: 1 feature(s) flagged by the drift tests (patients_ahead)"]
    calm = champion_challenger(frame, CFG, drift=None, versions={}, run_id=None)["retrain"]
    assert calm["retrain"] is False and calm["reasons"] == []                       # coverage 80% >= 70%
    low = frame.assign(p90=frame["actual"] - 1, p10=frame["actual"] - 5)             # no row inside its range: coverage 0
    reasons = champion_challenger(low, CFG, drift=None, versions={}, run_id=None)["retrain"]["reasons"]
    assert reasons == ["live coverage 0% is below 70% (200 outcomes)"]


def test_the_decision_record_has_a_timestamp_only_when_a_clock_is_passed():
    frame = pair_frame(10.0, 9.7)
    plain = champion_challenger(frame, CFG, drift=None, versions={}, run_id="x")["decision_record"]
    stamped = champion_challenger(frame, CFG, drift=None, versions={}, run_id="x",
                                  clock=lambda: datetime(2026, 11, 29, 12, 0, tzinfo=UTC))["decision_record"]
    assert "timestamp" not in plain and stamped["timestamp"] == "2026-11-29T12:00:00+00:00"


# ---------------------------------------------------------------------------------------------- the whole block
def test_the_verdict_reads_keep_or_promote_with_why_and_what_to_watch():
    keep = monitor_of(pair_frame(10.0, 9.7))["verdict"]
    assert keep["headline"] == "KEEP the champion" and keep["decision"] == "keep" and keep["text"].startswith("KEEP the champion.")
    assert "3.0% lower" in keep["why"][0] and "(1 of 6 checks failed): the MAE is not low enough" in keep["why"][1]
    assert any(item.startswith("Worst segment:") for item in keep["watch"]) and "What to watch:" in keep["text"]
    assert any("Data drift was not checked" in item for item in keep["watch"])
    promote = monitor_of(pair_frame(10.0, 2.0))["verdict"]
    assert promote["headline"] == "PROMOTE the challenger" and "passes all 6 promotion checks" in promote["why"][1]


def test_the_monitor_block_has_every_section_and_the_performance_interval_brackets_the_mae():
    block = monitor_of(pair_frame(10.0, 9.7))
    assert {"data_drift", "target_drift", "concept_drift", "performance", "champion_challenger", "operational", "verdict"} <= set(block)
    perf = block["performance"]
    assert perf["mae"] == pytest.approx(10.0) and perf["ci_low"] <= perf["mae"] <= perf["ci_high"]
    assert perf["n_days"] == 20 and perf["block_days"] == 3 and perf["reps"] == 10000
    assert block["concept_drift"]["worst_segment"] is not None                       # always reported
    json.dumps(block, allow_nan=False)                                               # JSON-safe: no NaN, no numpy


def test_the_same_frame_gives_the_same_block_twice():
    frame = pair_frame(10.0, 9.7)
    assert monitor_of(frame) == monitor_of(frame.copy())


def test_clean_makes_values_json_safe():
    assert clean({"a": float("nan"), "b": np.float64(1.5), "c": [np.int64(2), float("inf")], "d": np.bool_(True)}) == {
        "a": None, "b": 1.5, "c": [2, None], "d": True}


def test_real_frame_matches_the_two_candidates_by_record_id_and_judges_a_missing_estimate_by_the_median():
    rows = []
    for candidate, estimate in (("champ", 12.0), ("chall", np.nan)):
        for k in range(3):
            rows.append({"candidate": candidate, "window": "2026-04", "record_id": f"R{k}", "date": f"2026-04-0{k + 1}",
                         "wing": "Old Wing", "department": "General", "patients_ahead": 10, "doctors_on_duty": 3,
                         "actual": 20.0, "p10": 10.0, "p50": 15.0 if candidate == "chall" else 12.0, "p90": 30.0, "estimate": estimate})
    rows.append({**rows[0], "candidate": "champ", "record_id": "R9"})                # scored by only one candidate
    reference = pd.DataFrame({"record_id": ["R0", "R1", "R2"], "arrival_hour": [8, 9, 10], "avg_consult_min": 12.0,
                              "lab_tests_pending": 5, "distance_km": 3.0, "patients_ahead": 10, "doctors_on_duty": 3})
    frame = real_frame(pd.DataFrame(rows), reference, "champ", "chall", "project_history")
    assert list(frame["record_id"]) == ["R0", "R1", "R2"] and frame["arrival_hour"].tolist() == [8, 9, 10]
    assert frame["ch_p50"].tolist() == [15.0] * 3 and frame["ch_estimate"].isna().all()
    out = champion_challenger(frame, CFG, drift=None, versions={}, run_id=None)
    assert out["champion"]["mae"] == pytest.approx(8.0) and out["challenger"]["mae"] == pytest.approx(5.0)   # |15-20|, |12-20|
    with pytest.raises(ValueError, match="no rows for candidate 'nobody'"):
        real_frame(pd.DataFrame(rows), None, "champ", "nobody", "project_history")


# --------------------------------------------------------------------------------------------- operations / health
def test_health_reports_not_ready_when_the_model_is_missing(tmp_path):
    empty = tmp_path / "empty-model-dir"
    empty.mkdir()
    pipeline = ServingPipeline(CFG, None, empty)
    pipeline.load()
    assert health(pipeline) == {"ready": False, "status": "unavailable", "model_version": None, "database": "unavailable"}
    with pytest.raises(ChallengerUnavailable, match="could not be loaded"):
        open_challenger(pipeline, empty)
    with pytest.raises(ChallengerUnavailable, match="No challenger model directory"):
        open_challenger(pipeline, tmp_path / "does-not-exist")
    with pytest.raises(ChallengerUnavailable):
        open_challenger(pipeline, None)


def test_health_of_a_loaded_pipeline(deployed_model, tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'h.db').as_posix()}")
    pipeline = ServingPipeline(CFG, store, deployed_model / "champion")
    pipeline.load()
    assert health(pipeline) == {"ready": True, "status": "ready", "model_version": "test-1", "database": "ok"}


def test_a_row_that_raises_is_counted_and_left_out():
    class Flaky:
        def score(self, frame: pd.DataFrame) -> pd.DataFrame:
            if frame.index[0] in (1, 3):
                raise RuntimeError("boom")
            return frame.assign(p10=1.0, p50=2.0, p90=3.0, estimate=2.0, request_id="x")

    scored, errors = score_rows(Flaky(), pd.DataFrame({"a": range(5)}))
    assert errors == 2 and list(scored.index) == [0, 2, 4]
    none, all_failed = score_rows(Flaky(), pd.DataFrame({"a": [1]}, index=[1]))
    assert len(none) == 0 and all_failed == 1


@pytest.fixture()
def production(tmp_path, deployed_model):
    store = Store(f"sqlite:///{(tmp_path / 'production.db').as_posix()}")
    pipeline = ServingPipeline(CFG, store, deployed_model / "champion")
    pipeline.load()
    shown = pipeline.predict({**BODY, "visit_date": None, "site": "default"}, "production-req-1")
    pipeline.feedback(shown["request_id"], 60.0)
    return pipeline


def counts(store: Store) -> dict[str, int]:
    with store.engine.connect() as conn:
        return {t.name: int(conn.execute(select(func.count()).select_from(t)).scalar()) for t in (prediction_log, outcomes, online_state)}


def test_scoring_with_both_models_leaves_the_production_store_untouched_and_measures_operations(production, deployed_model):
    frame, _ = generate({"rows": 50, "seed": 4}, lab_cfg=LAB)
    frame = frame.rename(columns={"wait_min": "actual"})
    before = counts(production.store)
    assert before["prediction_log"] == 1 and before["outcomes"] == 1
    scored, facts = score_pair(production, deployed_model / "challenger", frame)
    block = build_monitor(scored, cfg=CFG, lab_cfg=LAB, reference=None, history=None, facts=facts,
                          serving_health=health(production), versions={"champion": "c", "challenger": "d"})
    assert counts(production.store) == before
    assert len(scored) == 50 and {"ch_p10", "ch_p50", "ch_p90", "ch_estimate", "estimate"} <= set(scored.columns)
    ops = block["operational"]
    assert ops["scored"] and ops["errors"] == 0 and ops["error_rate"] == 0 and ops["rows_attempted"] == 50
    assert ops["latency"]["n"] == 50 and ops["latency"]["p50_ms"] > 0 and ops["latency"]["rows_per_s"] > 0
    assert ops["health"] == {"ready": True, "status": "ready", "model_version": "test-1", "database": "ok"}
    assert ops["challenger_health"]["ready"] and ops["challenger_latency"]["n"] == 50


def test_scoring_is_deterministic_apart_from_the_timings(production, deployed_model):
    frame, _ = generate({"rows": 50, "seed": 5}, lab_cfg=LAB)
    frame = frame.rename(columns={"wait_min": "actual"})
    one = score_pair(production, deployed_model / "challenger", frame)[0]
    two = score_pair(production, deployed_model / "challenger", frame)[0]
    pd.testing.assert_frame_equal(one, two)
    assert {k: v for k, v in monitor_of(one).items() if k != "operational"} == {
        k: v for k, v in monitor_of(two).items() if k != "operational"}
