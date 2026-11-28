"""V4 live monitor (plan S6): metrics per version / group / unit and typed alerts, each firing exactly at its threshold."""

import json
import math
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from ops_helpers import monitor_rows

from opd.config import load_config
from opd.serving.live_monitor import (
    ACI_STUCK,
    ALERT_CODES,
    BIAS_HIGH,
    COVERAGE_LOW,
    FEEDBACK_RATE_LOW,
    GROUP_COVERAGE_LOW,
    INSUFFICIENT,
    STALE_MODEL,
    UNDERESTIMATION_UP,
    v4_monitor,
    v4_monitor_report,
)
from opd.serving.store import Store

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def cfg():
    return load_config(profile="v4")


def report(rows, cfg, **kwargs):
    return v4_monitor_report(rows, cfg, now=NOW, **kwargs)


def codes(result, **slice_filter):
    return [a["code"] for a in result["alerts"]
            if all(a["slice"].get(k) == v for k, v in slice_filter.items())]


def with_window(cfg, window):
    return {**cfg, "serving": {**cfg["serving"], "live_window_outcomes": window}}


def test_thresholds_come_from_the_v4_serving_config(cfg):
    th = report(monitor_rows(1), cfg)["thresholds"]
    assert th == {"window_outcomes": 200, "coverage_floor": 0.70, "group_coverage_floor": 0.65, "group_min_n": 50,
                  "median_log_ratio": 0.2, "underestimate_rate_increase": 0.05, "feedback_rate_floor": 0.30,
                  "max_model_age_days": 90.0, "min_slice_n": 30}


# ------------------------------------------------------------------------------------------------- coverage_low
def test_coverage_low_fires_below_the_floor_not_at_it(cfg):
    assert COVERAGE_LOW not in codes(report(monitor_rows(100, inside=70), cfg))        # 0.70 exactly: no alert
    assert COVERAGE_LOW not in codes(report(monitor_rows(100, inside=71), cfg))
    below = report(monitor_rows(100, inside=69), cfg)                                   # 0.69
    alert = next(a for a in below["alerts"] if a["code"] == COVERAGE_LOW)
    assert alert["n"] == 100 and alert["value"] == pytest.approx(0.69) and alert["threshold"] == 0.70
    assert alert["slice"] == {"model_version": "v1", "arm": "champion", "path": "primary", "level": "version", "key": None}


def test_window_is_the_last_n_outcomes(cfg):
    old_bad = monitor_rows(100, inside=0, start=0)             # old outcomes all outside the range
    recent_good = monitor_rows(200, inside=200, start=1000, prefix="recent")
    result = report(pd.concat([old_bad, recent_good], ignore_index=True), cfg)
    entry = result["versions"][0]
    assert entry["n"] == 200 and entry["coverage"] == 1.0 and COVERAGE_LOW not in codes(result)


# ------------------------------------------------------------------------------------------- group_coverage_low
def test_group_coverage_low_needs_n_50_and_is_below_0_65(cfg):
    other = monitor_rows(100, wing="New Wing", prefix="other")                         # keeps the overall coverage high
    at_floor = report(pd.concat([monitor_rows(100, inside=65), other], ignore_index=True), cfg)
    assert GROUP_COVERAGE_LOW not in codes(at_floor)                                    # 0.65 exactly
    below = report(pd.concat([monitor_rows(100, inside=64), other], ignore_index=True), cfg)
    alert = next(a for a in below["alerts"] if a["code"] == GROUP_COVERAGE_LOW)
    assert alert["slice"]["level"] == "group" and alert["slice"]["key"] == "General|Old Wing" and alert["n"] == 100
    assert COVERAGE_LOW not in codes(below)                                             # the pooled coverage is fine


def test_group_with_49_outcomes_never_triggers_group_coverage_low(cfg):
    rows = pd.concat([monitor_rows(49, inside=0), monitor_rows(100, wing="New Wing", prefix="other")], ignore_index=True)
    result = report(rows, cfg)
    assert GROUP_COVERAGE_LOW not in codes(result)
    group = next(g for g in result["versions"][0]["groups"] if g["group"] == "General|Old Wing")
    assert group["n"] == 49 and group["status"] == "ok" and group["coverage"] == 0.0     # reported, but below the n=50 rule
    at_50 = report(pd.concat([monitor_rows(50, inside=0), monitor_rows(100, wing="New Wing", prefix="o")],
                             ignore_index=True), cfg)
    assert GROUP_COVERAGE_LOW in codes(at_50)


# --------------------------------------------------------------------------------------------------- bias_high
def _biased(log_ratio: float, n: int = 100, **kwargs):
    """Rows whose median log((estimate+1)/(actual+1)) is ``log_ratio`` (actual 50)."""
    return monitor_rows(n, estimate=51.0 * math.exp(log_ratio) - 1.0, **kwargs)


@pytest.mark.parametrize("sign", [1, -1])
def test_bias_high_fires_above_0_2_in_either_direction_not_at_it(cfg, sign):
    assert BIAS_HIGH not in codes(report(_biased(sign * 0.2), cfg))
    assert BIAS_HIGH not in codes(report(_biased(sign * 0.19), cfg))
    result = report(_biased(sign * 0.21), cfg)
    alert = next(a for a in result["alerts"] if a["code"] == BIAS_HIGH and a["slice"]["level"] == "version")
    assert alert["value"] == pytest.approx(sign * 0.21) and alert["n"] == 100


def test_bias_is_also_sliced_by_group_and_unit(cfg):
    rows = pd.concat([_biased(0.3, 40, wing="New Wing", site="east", prefix="biased"), monitor_rows(100, prefix="ok")],
                     ignore_index=True)
    result = report(rows, cfg)
    levels = {(a["slice"]["level"], a["slice"]["key"]) for a in result["alerts"] if a["code"] == BIAS_HIGH}
    assert levels == {("group", "General|New Wing"), ("unit", "east|New Wing|General")}


# -------------------------------------------------------------------------------------------- underestimation_up
def _two_windows(previous_under: int, current_under: int, window: int = 100) -> pd.DataFrame:
    previous = monitor_rows(window, under=previous_under, start=0, prefix="prev")
    current = monitor_rows(window, under=current_under, start=10_000, prefix="cur")
    return pd.concat([previous, current], ignore_index=True)


def test_underestimation_up_fires_at_plus_5_points_not_below(cfg):
    small = with_window(cfg, 100)
    assert UNDERESTIMATION_UP not in codes(report(_two_windows(5, 9), small))          # +4 points
    result = report(_two_windows(5, 10), small)                                         # +5 points: fires AT the threshold
    alert = next(a for a in result["alerts"] if a["code"] == UNDERESTIMATION_UP)
    assert alert["value"] == pytest.approx(0.05) and result["versions"][0]["previous_underestimation_rate"] == 0.05
    assert UNDERESTIMATION_UP in codes(report(_two_windows(0, 6), small))
    assert UNDERESTIMATION_UP not in codes(report(_two_windows(10, 5), small))         # going down is fine


def test_underestimation_needs_a_full_previous_window_of_the_same_size(cfg):
    small = with_window(cfg, 100)
    short_previous = pd.concat([monitor_rows(60, under=0, start=0, prefix="prev"),
                                monitor_rows(100, under=20, start=10_000, prefix="cur")], ignore_index=True)
    result = report(short_previous, small)
    assert UNDERESTIMATION_UP not in codes(result) and result["versions"][0]["previous_underestimation_rate"] is None


# ----------------------------------------------------------------------------------------------- feedback rate
def test_feedback_rate_low_is_outcomes_over_predictions_served_in_the_window(cfg):
    assert FEEDBACK_RATE_LOW not in codes(report(monitor_rows(100, answered=30), cfg))   # 0.30 exactly
    result = report(monitor_rows(100, answered=29), cfg)                                  # 0.29
    alert = next(a for a in result["alerts"] if a["code"] == FEEDBACK_RATE_LOW)
    assert alert["value"] == pytest.approx(0.29) and alert["n"] == 100
    entry = result["versions"][0]
    assert entry["feedback_rate"] == pytest.approx(0.29) and entry["n_served"] == 100 and entry["n_with_outcome"] == 29


def test_feedback_rate_alerts_even_when_there_are_too_few_outcomes_for_the_other_alerts(cfg):
    rows = monitor_rows(100, answered=10, inside=0)                  # 10 outcomes, all outside the range
    result = report(rows, cfg)
    assert codes(result) == [FEEDBACK_RATE_LOW]
    assert result["versions"][0]["status"] == INSUFFICIENT


def test_feedback_rate_is_not_judged_on_a_handful_of_predictions(cfg):
    assert codes(report(monitor_rows(10, answered=0), cfg)) == []


# --------------------------------------------------------------------------------------------- aci_stuck_at_bound
def test_aci_stuck_at_bound_needs_the_level_at_a_bound_and_enough_clipped_updates(cfg):
    def lookup(alpha, hits):
        return lambda version, groups: {g: (alpha, hits) for g in groups}

    rows = monitor_rows(100)
    assert ACI_STUCK not in codes(report(rows, cfg, aci=lookup(0.02, 4)))                # at the bound, but only 4 hits
    assert ACI_STUCK not in codes(report(rows, cfg, aci=lookup(0.03, 50)))               # many hits but no longer at a bound
    for alpha in (0.02, 0.5):
        result = report(rows, cfg, aci=lookup(alpha, 5))
        assert {a["slice"]["level"] for a in result["alerts"] if a["code"] == ACI_STUCK} == {"version", "group"}
    assert report(rows, cfg, aci=lookup(0.02, 5))["versions"][0]["aci"] == {"alpha_t": 0.02, "bound_hits": 5, "at_bound": True}


def test_aci_state_is_looked_up_under_the_versions_own_key(cfg):
    asked = []

    def lookup(version, groups):
        asked.append(version)
        return {g: (0.2, 0) for g in groups}

    rows = pd.concat([monitor_rows(40, version="v1"), monitor_rows(40, version="v2", prefix="b"),
                      monitor_rows(40, version="v1", kind="glm_fallback", prefix="c")], ignore_index=True)
    report(rows, cfg, aci=lookup)
    assert sorted(asked) == ["v1", "v1:fb", "v2"]


# ------------------------------------------------------------------------------------------------ stale_model
def test_stale_model_fires_when_older_than_90_days_not_at_90(cfg):
    ninety = (NOW - timedelta(days=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
    older = (NOW - timedelta(days=90, seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert STALE_MODEL not in codes(report(monitor_rows(0), cfg, model_created_at={"v1": ninety}))
    result = report(monitor_rows(0), cfg, model_created_at={"v1": older})
    alert = result["alerts"][0]
    assert alert["code"] == STALE_MODEL and alert["slice"]["model_version"] == "v1" and alert["threshold"] == 90.0
    assert result["models"][0]["stale"] is True


# ----------------------------------------------------------------------------- versions are never mixed, no n<30 alerts
def test_versions_and_arms_are_never_mixed(cfg):
    bad_v1 = monitor_rows(100, inside=10, version="v1")
    good_v2 = monitor_rows(100, inside=100, version="v2", prefix="b")
    result = report(pd.concat([bad_v1, good_v2], ignore_index=True), cfg)
    by_version = {v["model_version"]: v for v in result["versions"]}
    assert by_version["v1"]["coverage"] == pytest.approx(0.10) and by_version["v2"]["coverage"] == 1.0
    assert by_version["v1"]["n"] == 100 and by_version["v2"]["n"] == 100
    assert {a["slice"]["model_version"] for a in result["alerts"] if a["code"] == COVERAGE_LOW} == {"v1"}

    arms = pd.concat([monitor_rows(100, inside=100, version="v3", arm="champion"),
                      monitor_rows(100, inside=40, version="v3", arm="challenger", prefix="c")], ignore_index=True)
    result = report(arms, cfg)
    assert {(v["arm"], v["coverage"]) for v in result["versions"]} == {("champion", 1.0), ("challenger", 0.4)}
    assert [a["slice"]["arm"] for a in result["alerts"] if a["code"] == COVERAGE_LOW] == ["challenger"]


def test_slices_below_30_outcomes_are_insufficient_evidence_and_never_alert(cfg):
    rows = monitor_rows(29, inside=0, estimate=5.0)           # every outcome outside the range, hugely biased, told too short
    result = report(rows, cfg)
    entry = result["versions"][0]
    assert entry["status"] == INSUFFICIENT and entry["n"] == 29
    assert entry["coverage"] is None and entry["median_log_ratio"] is None and entry["underestimation_rate"] is None
    assert result["alerts"] == []
    assert entry["groups"][0]["status"] == INSUFFICIENT and entry["units"][0]["status"] == INSUFFICIENT
    firing = report(monitor_rows(30, inside=0, estimate=5.0), cfg)               # 30 is enough
    assert firing["versions"][0]["status"] == "ok" and {COVERAGE_LOW, BIAS_HIGH} <= set(codes(firing))


def test_a_small_group_inside_a_big_slice_is_insufficient_and_silent(cfg):
    rows = pd.concat([monitor_rows(200, prefix="big"),
                      monitor_rows(29, wing="Annexe", inside=0, estimate=5.0, prefix="small", start=1000)], ignore_index=True)
    result = report(rows, cfg)
    small = next(g for g in result["versions"][0]["groups"] if g["group"] == "General|Annexe")
    assert small["status"] == INSUFFICIENT and small["n"] == 29
    assert not [a for a in result["alerts"] if a["slice"]["key"] and "Annexe" in a["slice"]["key"]]


def test_alert_codes_are_the_typed_vocabulary(cfg):
    assert set(ALERT_CODES) == {"coverage_low", "group_coverage_low", "bias_high", "underestimation_up",
                                "feedback_rate_low", "aci_stuck_at_bound", "stale_model"}


def test_report_carries_no_request_ids_or_inputs(cfg):
    text = json.dumps(report(monitor_rows(60, inside=10, site="east"), cfg))
    assert "-00001" not in text and "request_id" not in text and "patients_ahead" not in text
    assert "east|Old Wing|General" in text                # unit and group names are aggregate keys, not identifiers


def test_empty_log_gives_an_empty_report(cfg):
    result = report(monitor_rows(0), cfg)
    assert result["versions"] == [] and result["alerts"] == [] and result["profile"] == "v4"


# --------------------------------------------------------------------------------------------- over the database
def test_v4_monitor_reads_the_database_and_its_aci_state(cfg, tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    for i in range(40):
        store.log_prediction({
            "request_id": f"req-{i:05d}", "created_at": f"2026-11-27T10:{i:02d}:00Z",
            "inputs": {"department": "General", "wing": "Old Wing", "v4_output": {}}, "wing": "Old Wing",
            "p10": 40.0, "p50": 50.0, "p90": 60.0, "estimate": 52.0, "p10_raw": 40.0, "p50_raw": 50.0, "p90_raw": 60.0,
            "bias_minutes": 0.0, "model_version": "m1", "model_kind": "hybrid"})
        if i < 35:
            store.record_outcome(f"req-{i:05d}", 50.0 if i < 30 else 90.0)
    result = v4_monitor(store, cfg, model_created_at={"m1": "2026-11-01T00:00:00Z"}, now=NOW)
    entry = result["versions"][0]
    assert entry["model_version"] == "m1" and entry["n"] == 35 and entry["coverage"] == pytest.approx(30 / 35)
    assert entry["n_served"] == 40 and entry["feedback_rate"] == pytest.approx(35 / 40)
    assert entry["aci"] == {"alpha_t": 0.2, "bound_hits": 0, "at_bound": False}     # no feedback through the pipeline yet
    assert result["models"][0]["stale"] is False
